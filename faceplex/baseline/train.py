"""Train VERA-FacePlex V0 using only masked head and gaze supervision."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import DATA, PILOT_INDEX, MotionDataset, load_pairs
from ..speech_features.extract import WIDTH, digest


NAME = "VERA-FacePlex V0 masked motion baseline"
OUTPUT = DATA / "phase5"
PILOT_CHECKPOINT = "VERA-FacePlex-V0-masked-motion.pt"
WIDTH_MLP = 128
BATCH_SIZE = 64
LR = 0.001
SEED = 0


class MotionMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.LayerNorm(WIDTH, elementwise_affine=False), nn.Linear(WIDTH, WIDTH_MLP),
                                     nn.GELU(), nn.Linear(WIDTH_MLP, 2 * 7))

    def forward(self, hidden):
        pose = self.network(hidden).unflatten(-1, (2, 7))
        motion = pose.new_zeros((*pose.shape[:-1], 108))
        motion[..., 100:103] = pose[..., :3]
        motion[..., 104:108] = pose[..., 3:]
        return motion


def masked_mse(prediction, target, valid):
    error = prediction[valid] - target[valid]
    return error.square().sum() / max(error.numel(), 1)


@torch.inference_mode()
def dataset_loss(model, dataset, device):
    prediction = model(dataset.features.to(device))
    valid = dataset.valid.to(device)
    return float(masked_mse(prediction, dataset.motion.to(device), valid))


def load_checkpoint(path, manifest):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["name"] != NAME or payload["index_sha256"] != digest(manifest):
        raise ValueError(f"{path}: checkpoint does not match the masked pilot")
    model = MotionMLP()
    model.load_state_dict(payload["weights"], strict=True)
    return model.eval(), payload


def train(args):
    torch.manual_seed(SEED)
    device = torch.device(args.device)
    gpu = device.type == "cuda"
    train_pairs = load_pairs(args.index, args.prepared, args.features, "train")
    if args.overfit:
        train_pairs = train_pairs[:1]
    dataset = MotionDataset(train_pairs)
    validation = None if args.overfit else MotionDataset(load_pairs(args.index, args.prepared, args.features, "val"))
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, generator=torch.Generator().manual_seed(SEED))

    if gpu:
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    model = MotionMLP().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    checkpoint = "overfit.pt" if args.overfit else PILOT_CHECKPOINT
    steps = 200 if args.overfit else 300
    history = []

    def log(step):
        row = dict(step=step, train_mse=dataset_loss(model, dataset, device))
        if validation is not None:
            row["validation_mse"] = dataset_loss(model, validation, device)
        history.append(row)
        print(json.dumps(row), flush=True)

    log(0)
    if gpu:
        torch.cuda.synchronize(device)
    begin = perf_counter()
    batches = iter(loader)
    first_grad = None
    for step in range(1, steps + 1):
        batch = next(batches, None)
        if batch is None:
            batches = iter(loader)
            batch = next(batches)
        x, y, valid = (t.to(device) for t in batch)
        optimizer.zero_grad(set_to_none=True)
        loss = masked_mse(model(x), y, valid)
        if not loss.isfinite():
            raise RuntimeError(f"Non-finite training loss at step {step}")
        loss.backward()
        if step == 1:
            grad = torch.cat([p.grad.flatten() for p in model.parameters()])
            if not grad.isfinite().all() or not grad.any():
                raise RuntimeError("First training batch must produce finite nonzero gradients")
            first_grad = float(grad.norm())
        optimizer.step()
        if step % 10 == 0:
            log(step)
    if gpu:
        torch.cuda.synchronize(device)
    elapsed = perf_counter() - begin
    if args.overfit and history[-1]["train_mse"] >= 0.05 * history[0]["train_mse"]:
        raise RuntimeError("Single-pair overfit did not reduce training MSE by at least 95%")

    args.out.mkdir(parents=True, exist_ok=True)
    weights = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    train_ids = [p.id for p in train_pairs]
    saved = args.out / checkpoint
    torch.save(dict(name=NAME, index_sha256=digest(args.index), weights=weights,
                    train_ids=train_ids, steps=steps, seed=SEED), saved)
    restored, _ = load_checkpoint(saved, args.index)
    with torch.inference_mode():
        torch.testing.assert_close(model(dataset.features[:8].to(device)).cpu(),
                                   restored.to(device)(dataset.features[:8].to(device)).cpu(), rtol=0, atol=0)
    report = dict(name=NAME, checkpoint=checkpoint, train_ids=train_ids,
                  parameters=sum(p.numel() for p in model.parameters()),
                  batch_size=BATCH_SIZE, learning_rate=LR, seed=SEED, steps=steps, history=history,
                  train_feature_rows=len(dataset), train_values=int(dataset.valid.sum()),
                  validation_values=int(validation.valid.sum()) if validation else 0,
                  first_batch_gradient_norm=first_grad, optimization_seconds=elapsed,
                  device=torch.cuda.get_device_name(device) if gpu else str(device),
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if gpu else None,
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if gpu else None)
    (args.out / ("overfit.json" if args.overfit else "training.json")).write_text(json.dumps(report, indent=2) + "\n")


def add_paths(parser):
    parser.add_argument("--index", type=Path, default=PILOT_INDEX)
    parser.add_argument("--prepared", type=Path, default=DATA / "phase2/prepared")
    parser.add_argument("--features", type=Path, default=DATA / "phase4/features")
    parser.add_argument("--out", type=Path, default=OUTPUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_paths(parser)
    parser.add_argument("--overfit", action="store_true")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
