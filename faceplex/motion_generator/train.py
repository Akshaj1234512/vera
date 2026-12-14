"""Train the Phase 8 generator and a conditioning-matched Phase 5-style MLP."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import Crops, normalize, sources
from .model import DIM, FRAMES, HE, REF, UNKNOWN, MotionGenerator, component_values, training_path
from ..speech_features.extract import DATA


ROOT = DATA/"phase8"
SEED = 1234


class MatchedMLP(nn.Module):
    """Phase 5's 128-wide GELU pair regressor supplied with the same conditioning."""

    def __init__(self):
        super().__init__()
        self.dialogue = nn.Linear(4*4096, 128, bias=False)
        self.motion = nn.Linear((FRAMES+2*REF)*len(HE), 128, bias=False)
        self.labels = nn.Linear((2*FRAMES)*7, 128, bias=False)
        self.pair_pos = nn.Embedding(4, 128)
        self.output = nn.Linear(128, 2*len(HE))

    def forward(self, speech, history, old_labels, persona, style, labels):
        context = torch.cat((history, persona, style), dim=1)[..., list(HE)]
        timing = torch.cat((old_labels, labels), dim=1)
        control = torch.cat((F.one_hot(timing[..., 0], 5),
                             timing[..., 1:2], timing[..., 2:3]/49), dim=-1)
        prepared = (self.dialogue(F.layer_norm(speech, (4096,)).flatten(1)) +
                    self.motion(context.flatten(1)) + self.labels(control.flatten(1).float()))
        pose = self.output(F.gelu(prepared[:, None] + self.pair_pos.weight)).reshape(-1, FRAMES, len(HE))
        x = pose.new_zeros((len(pose), FRAMES, DIM))
        x[..., list(HE)] = pose
        return x

    @torch.inference_mode()
    def rollout(self, speech, labels, persona, styles, neutral, enabled):
        n = len(speech)
        history = neutral.expand(1, FRAMES, DIM).clone()
        old = labels.new_zeros((1, FRAMES, 3))
        old[..., 0] = UNKNOWN
        frames = []
        for i in range(n):
            window = (torch.arange(4, device=speech.device)+i).clamp(max=n-1)
            indices = (torch.arange(FRAMES, device=speech.device)+2*i).clamp(max=2*n-1)
            current = labels[indices][None]
            pred = self(speech[window][None], history, old, persona[None], styles[i][None], current)
            emitted = torch.where(enabled, pred[:, :2], neutral)
            history = torch.cat((history[:, 2:], emitted), dim=1)
            old = torch.cat((old[:, 2:], current[:, :2]), dim=1)
            frames.append(emitted[0])
        return torch.cat(frames)


def masked_loss(pred, target, valid):
    values = (pred.float()-target).masked_fill(~valid, 0).square().sum(dim=(1, 2))
    count = valid.sum(dim=(1, 2))
    return (values / count.clamp_min(1)).sum() / (count > 0).sum().clamp_min(1)


def loss_terms(model, batch, device, rng=None):
    clean, valid, *context = (tensor.flatten(0, 1).to(device) for tensor in batch)
    with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
        if isinstance(model, MotionGenerator):
            noisy, time, target = training_path(clean, rng)
            output = model(noisy, time, *context)
            estimate = noisy + (1-component_values(time))*output.float()
        else:
            output = estimate = model(*context)
            target = clean
    return masked_loss(output, target, valid), masked_loss(estimate, clean, valid)


@torch.inference_mode()
def evaluate_crops(model, dataset, device):
    rng = torch.Generator(device=device).manual_seed(SEED+18)
    trials = [torch.stack(loss_terms(model, batch, device, rng))
              for batch in DataLoader(dataset, batch_size=8)]
    return torch.stack(trials).mean(dim=0).cpu().tolist()


def new_model(kind):
    return MatchedMLP() if kind == "mlp" else MotionGenerator()


def train(kind, steps, batch_size, out, device):
    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    tracks, references = sources()
    stats, _ = normalize(tracks, references)
    overfit = kind == "overfit"
    data = Crops(tracks, stats, "train", overfit=overfit)
    val = None if overfit else Crops(tracks, stats, "val")
    model = new_model(kind).to(device)
    lr = {"overfit": .00018, "flow": .00010, "mlp": .001}[kind]
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0, fused=device.type == "cuda")
    batches = DataLoader(data, batch_size=batch_size, shuffle=True,
                         generator=torch.Generator().manual_seed(SEED))
    pending = iter(batches)
    history = []

    def snapshot(step):
        model.eval()
        loss, clean = evaluate_crops(model, data, device) if overfit else evaluate_crops(model, val, device)
        row = dict(step=step, evaluation_loss=loss, evaluation_clean_mse=clean)
        history.append(row)
        print(json.dumps(row), flush=True)
        model.train()

    snapshot(0)
    started = perf_counter()
    train_loss = []
    for step in range(1, steps+1):
        batch = next(pending, None)
        if batch is None:
            pending = iter(batches)
            batch = next(pending)
        warmup = min(20, steps//5)
        factor = (step/max(warmup, 1) if step <= warmup else
                  .1 + .9*(1+math.cos(math.pi*(step-warmup)/max(steps-warmup, 1)))/2)
        optimizer.param_groups[0]["lr"] = lr*factor
        optimizer.zero_grad(set_to_none=True)
        loss, _ = loss_terms(model, batch, device)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        if step == 1:
            first_gradient = float(norm)
            if not first_gradient:
                raise ValueError("No gradient on the first supervised batch")
            if isinstance(model, MotionGenerator):
                grad = model.output[-1].weight.grad
                if grad[:100].any() or grad[103].any():
                    raise ValueError("Masked expression or jaw velocity received a direct gradient")
        optimizer.step()
        train_loss.append(loss.detach())
        if step % 25 == 0 or step == steps:
            snapshot(step)
            history[-1]["training_loss_since_last"] = float(torch.stack(train_loss).mean())
            train_loss.clear()
    elapsed = perf_counter()-started
    if overfit and history[-1]["evaluation_clean_mse"] >= .4 * history[0]["evaluation_clean_mse"]:
        raise RuntimeError("Small-set flow reconstruction did not improve by 60%")
    out.mkdir(parents=True, exist_ok=True)
    output = out/{"overfit": "overfit-flow.pt", "flow": "VERA-FacePlex-V1.pt", "mlp": "matched-mlp.pt"}[kind]
    train_names = sorted({track.name for track, _ in data.crops})
    torch.save(dict(kind=kind, stats=stats, weights=model.state_dict(), seed=SEED, train_names=train_names), output)
    report = dict(kind=kind, parameters=sum(p.numel() for p in model.parameters()), checkpoint=output.name,
                  steps=steps, batch_size=batch_size, peak_lr=lr, training_seconds=elapsed,
                  first_gradient_norm=first_gradient, train_crops=len(data),
                  validation_crops=len(val) if val else 0, train_tracks=train_names,
                  train_crops_by_source=dict(Counter(track.source for track, _ in data.crops)),
                  train_values_by_source={source: sum(int(t.valid.sum()) for t in tracks
                                       if t.source == source and t.name in train_names)
                                          for source in ("real", "semreact", "synthetic")},
                  jaw_expression_targets=0, history=history,
                  peak_cuda_allocated=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                  peak_cuda_reserved=torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0)
    (out/f"{kind}-training.json").write_text(json.dumps(report, indent=2)+"\n")


def load(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = new_model(payload["kind"])
    model.load_state_dict(payload["weights"], strict=True)
    return model.to(device).eval(), payload


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("overfit", "flow", "mlp"))
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    train(args.kind, args.steps, args.batch_size, args.out, torch.device(args.device))
