"""Train the phase-9 router and fine-tune V1 with the joint objective."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import ROOT, coverage_counts, load_tracks, routing_data
from .model import BehaviorRouter, LAMBDA_ROUTE
from ..motion_generator.data import Crops, normalize
from ..motion_generator.model import UNKNOWN, MotionGenerator
from ..motion_generator.train import ROOT as V1_ROOT, SEED, load, loss_terms


def route_objective(output, labels, class_weight):
    reaction, state = (x.float().repeat_interleave(2, dim=0) for x in output)
    labels = labels.flatten(0, 1)
    keep = labels[:, 0] != UNKNOWN
    behavior_loss = F.cross_entropy(reaction[keep], labels[keep, 0], weight=class_weight,
                                    reduction="sum") / class_weight[labels[keep, 0]].sum().clamp_min(1)
    state_loss = F.cross_entropy(state, labels[:, 1])
    return behavior_loss, state_loss


@torch.inference_mode()
def classification(router, speech, dataset, weights):
    x, y = dataset
    logits = router(x, speech)
    behavior, state = route_objective(logits, y, weights)
    valid = y[..., 0] != UNKNOWN
    predictions = [z.argmax(-1)[:, None] for z in logits]
    correct = predictions[0] == y[..., 0]
    recalls = [float(correct[y[..., 0] == c].float().mean()) for c in range(4) if (y[..., 0] == c).any()]
    return dict(behavior_ce=float(behavior), state_ce=float(state), behavior_accuracy=float(correct[valid].float().mean()),
                behavior_macro_recall=sum(recalls)/len(recalls),
                state_accuracy=float((predictions[1] == y[..., 1]).float().mean()))


def train(out, coverage, device, head_steps, joint_steps):
    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    motion, payload = load(V1_ROOT/"VERA-FacePlex-V1.pt", device)
    router = BehaviorRouter().to(device)
    tracks, references, style = load_tracks(coverage)
    stats, _ = normalize(tracks, references, payload["stats"])
    train_set, val_set = [tuple(x.to(device) for x in routing_data(tracks, split)) for split in ("train", "val")]
    train_x, train_y = train_set
    targets = train_y[..., 0]
    counts = torch.bincount(targets[targets != UNKNOWN], minlength=4).float()
    class_weight = counts.clamp_min(1).rsqrt()
    class_weight /= class_weight.mean()
    clips = Crops(tracks, stats, "train")
    dev_clips = Crops(tracks, stats, "val")
    stream = DataLoader(clips, batch_size=8, shuffle=True, generator=torch.Generator().manual_seed(SEED))
    cursor = iter(stream)
    report = []
    first = {}

    def log(stage, step, sums, elapsed):
        row = dict(stage=stage, step=step, elapsed_s=elapsed, training=sums,
                   train=classification(router, motion.speech, train_set, class_weight),
                   validation=classification(router, motion.speech, val_set, class_weight))
        if stage == "joint":
            rng = torch.Generator(device=device).manual_seed(SEED+41)
            with torch.inference_mode():
                losses = [float(loss_terms(motion, batch, device, rng)[0])
                          for batch in DataLoader(dev_clips, batch_size=8)]
            row["validation_flow"] = sum(losses)/len(losses)
        print(json.dumps(row), flush=True)
        report.append(row)

    log("head", 0, {}, 0)
    started = perf_counter()
    for stage, count in (("head", head_steps), ("joint", joint_steps)):
        joint = stage == "joint"
        motion.train(joint).requires_grad_(joint)
        groups = [dict(params=router.parameters(), base_lr=.0003 if joint else .001)]
        if joint:
            groups.append(dict(params=motion.parameters(), base_lr=.00005))
        optim = torch.optim.AdamW(groups, weight_decay=0, lr=.001, fused=device.type == "cuda")
        accum = []
        for step in range(1, count+1):
            draw = torch.randint(len(train_x), (128,), device=device)
            optim.zero_grad(set_to_none=True)
            r, s = route_objective(router(train_x[draw], motion.speech), train_y[draw], class_weight)
            if joint:
                batch = next(cursor, None)
                if batch is None:
                    cursor = iter(stream)
                    batch = next(cursor)
                flow, _ = loss_terms(motion, batch, device)
                objective = flow + LAMBDA_ROUTE*(r+s)
            else:
                flow = r.new_zeros(())
                objective = r+s
            objective.backward()
            if step == 1:
                first[stage] = dict(router_reaction_grad=float(router.reaction.weight.grad.norm()),
                                    router_state_grad=float(router.state.weight.grad.norm()),
                                    shared_projection_grad=(float(motion.speech.weight.grad.norm()) if joint else 0.))
                if joint and (not motion.speech.weight.grad.any() or motion.output[-1].weight.grad[:100].any()
                              or motion.output[-1].weight.grad[103].any()):
                    raise ValueError("The joint update must share gradients and preserve masked channels")
            params = [p for group in optim.param_groups for p in group["params"]]
            nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            warm = min(20, max(count//10, 1))
            scale = (step/warm if step <= warm else
                     .1+.9*(1+math.cos(math.pi*(step-warm)/max(count-warm, 1)))/2)
            for group in optim.param_groups:
                group["lr"] = group["base_lr"] * scale
            optim.step()
            accum.append(torch.stack((flow.detach(), r.detach(), s.detach(), objective.detach())))
            if step % 25 == 0 or step == count:
                averages = torch.stack(accum).mean(0).cpu().tolist()
                log(stage, step, dict(zip(("flow", "behavior_ce", "state_ce", "objective"), averages)),
                    perf_counter()-started)
                accum.clear()
        if not joint:
            log("joint", 0, {}, perf_counter()-started)
    elapsed = perf_counter()-started
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = dict(motion=motion.state_dict(), router=router.state_dict(), stats=stats,
                      references=references, seed=SEED, train_dialogues=sorted({t.session for t in tracks
                                                                                if t.split == "train"}))
    torch.save(checkpoint, out/"VERA-FacePlex-V2.pt")
    info = dict(router_parameters=sum(p.numel() for p in router.parameters()), motion_parameters=sum(p.numel()
                for p in motion.parameters()), joint_lambda=LAMBDA_ROUTE, first_gradients=first,
                coverage=coverage_counts(tracks), added_style=style, class_weights=class_weight.tolist(),
                head_steps=head_steps, joint_steps=joint_steps, motion_train_crops=len(clips),
                train_router_pairs=len(train_x), training_seconds=elapsed,
                peak_allocated=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                peak_reserved=torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0, history=report)
    (out/"training.json").write_text(json.dumps(info, indent=2)+"\n")


def load_v2(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    motion, router = MotionGenerator(), BehaviorRouter()
    motion.load_state_dict(payload["motion"], strict=True)
    router.load_state_dict(payload["router"], strict=True)
    return motion.eval().to(device), router.eval().to(device), payload


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--coverage", type=Path, default=ROOT/"coverage")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--head-steps", type=int, default=150)
    p.add_argument("--joint-steps", type=int, default=225)
    cfg = p.parse_args()
    train(cfg.out, cfg.coverage, torch.device(cfg.device), cfg.head_steps, cfg.joint_steps)
