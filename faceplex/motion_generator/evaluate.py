"""Compare rolling FacePlex, the matched MLP and the original V0 checkpoint."""

import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .data import controls, crossfade, normalize, sources
from .model import rollout
from .train import ROOT, load
from ..baseline.data import PILOT_INDEX
from ..baseline.train import OUTPUT as V0_ROOT, PILOT_CHECKPOINT, load_checkpoint
from ..semreact.gestures import TAGS


def predict(model, track, stats, device, *, seed=1234, labels=None, styles=None):
    tensors = (track.speech, track.labels if labels is None else labels, track.persona,
               track.styles if styles is None else styles, -stats["mean"]/stats["std"], stats["enabled"])
    tensors = tuple(t.to(device) for t in tensors)
    with torch.inference_mode(), torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
        if hasattr(model, "rollout"):
            prediction = model.rollout(*tensors)
        else:
            prediction = rollout(model, *tensors, seed=seed)
    motion = prediction.float().cpu() * stats["std"] + stats["mean"]
    if not motion.isfinite().all() or motion[:, ~stats["enabled"]].any():
        raise ValueError(f"Invalid prediction or non-neutral unsupported channel for {track.name}")
    return motion


def metrics(pred, target, valid):
    delta = (pred-target)[valid]
    if not delta.numel():
        return None
    three = valid[2:] & valid[1:-1] & valid[:-2]
    pred_acc = pred.diff(n=2, dim=0)[three] * 625
    truth_acc = target.diff(n=2, dim=0)[three] * 625
    return dict(values=int(delta.numel()), mse_rad2=float(delta.square().mean()),
                mae_deg=float(delta.abs().mean().rad2deg()),
                acceleration_rms_rad_s2=float(pred_acc.square().mean().sqrt()) if pred_acc.numel() else None,
                reference_acceleration_rms_rad_s2=float(truth_acc.square().mean().sqrt()) if truth_acc.numel() else None)


def combine(rows):
    return sum(r["mse_rad2"]*r["values"] for r in rows)/sum(r["values"] for r in rows) if rows else None


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def evaluate(root, device):
    generator, payload = load(root/"VERA-FacePlex-V1.pt", device)
    mlp, baseline = load(root/"matched-mlp.pt", device)
    stats = payload["stats"]
    if any(not torch.equal(v, baseline["stats"][k]) for k,v in stats.items()):
        raise ValueError("The comparator was trained with different normalization or masks")
    if payload["train_names"] != baseline["train_names"]:
        raise ValueError("The comparator was trained with different tracks")
    old, _ = load_checkpoint(V0_ROOT/PILOT_CHECKPOINT, PILOT_INDEX)
    tracks, references = sources()
    normalize(tracks, references, stats)
    review = root/"tracks"
    review.mkdir(exist_ok=True)
    aggregate = defaultdict(list)
    speeds = defaultdict(list)
    outputs = {}
    for track in (t for t in tracks if t.split in ("val", "test")):
        predictions = {}
        for kind, model in (("flow", generator), ("mlp", mlp)):
            sync(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            started = perf_counter()
            predictions[kind] = predict(model, track, stats, device)
            sync(device)
            speeds[kind].append(dict(pairs=len(track.speech), seconds=perf_counter()-started,
                                     peak_cuda_allocated=(torch.cuda.max_memory_allocated(device)
                                                          if device.type == "cuda" else 0)))
        if track.source == "real":
            with torch.inference_mode():
                predictions["v0"] = old(track.speech).flatten(0, 1)
        for kind, motion in predictions.items():
            by_slice = [("all", track.valid), ("speaking", track.valid & (track.labels[:, 1:2] == 1)),
                        ("listening_or_silent", track.valid & (track.labels[:, 1:2] == 0))]
            for window, mask in by_slice:
                result = metrics(motion, track.motion, mask)
                if result is not None:
                    aggregate[track.split, track.source, kind, window].append(result)
        filename = f"{track.split}-{track.name.replace('/', '-')}.npz"
        np.savez_compressed(review/filename, **{k: v.numpy() for k, v in predictions.items()})
        outputs[track.name] = filename
        basic = {key: metrics(track_motion, track.motion, track.valid)["mse_rad2"]
                 for key, track_motion in predictions.items()}
        print(track.split, track.name, basic, flush=True)
    sem = next(t for t in tracks if t.source == "semreact" and t.split == "test")
    with np.load(review/outputs[sem.name], allow_pickle=False) as cache:
        labeled = torch.from_numpy(cache["flow"])
    neutral_labels = controls(sem.labels[:, 1].numpy(), np.zeros(len(sem.labels), dtype=int))
    idle = predict(generator, sem, stats, device, labels=neutral_labels,
                   styles=crossfade(neutral_labels, (references-stats["mean"])/stats["std"]))
    change = (labeled[:, 100:103]-idle[:, 100:103])[sem.valid[:, 100:103]]
    labeled_probe = metrics(labeled, sem.motion, sem.valid)
    idle_probe = metrics(idle, sem.motion, sem.valid)
    controlled = dict(heldout=sem.name, labeled=labeled_probe, all_idle=idle_probe,
                      head_change_rms_deg=float(change.square().mean().sqrt().rad2deg()))

    synthetic = next(t for t in tracks if t.source == "synthetic")
    other = next(t for t in tracks if t.session == synthetic.session and t.role == 1)
    poses = [predict(generator, track, stats, device, seed=73) for track in (synthetic, other)]
    np.savez_compressed(review/"synthetic-duplex.npz", motion=np.stack([x.numpy() for x in poses]),
                        active=np.stack([t.labels[:, 1].numpy() for t in (synthetic, other)]))
    # Same cached speech and same fixed random noise for the four control inputs.
    n = 150
    diversity = []
    variant = []
    for reaction in range(len(TAGS)):
        label = np.zeros(n, dtype=int)
        label[26:76] = reaction
        ctrl = controls(sem.labels[:n, 1].numpy(), label)
        styles = crossfade(ctrl, (references-stats["mean"])/stats["std"])

        segment = replace(sem, speech=sem.speech[:n//2], labels=ctrl, styles=styles)
        variant.append(predict(generator, segment, stats, device))
    n = 200
    segment = replace(sem, speech=sem.speech[:n//2], labels=sem.labels[:n], styles=sem.styles[:n//2])
    for seed in (101, 102, 103):
        diversity.append(predict(generator, segment, stats, device, seed=seed))
    variants = torch.stack(diversity)[..., 100:103]
    differences = [(a-b).square().mean().sqrt() for i, a in enumerate(variants) for b in variants[i+1:]]
    controlled["three_seed_head_rms_pairwise_deg"] = float(torch.stack(differences).mean().rad2deg())
    controlled["forced_reaction_axis_rms_deg_from_idle"] = {
        tag: (variant[i][26:76, 100:103]-variant[0][26:76, 100:103]).square().mean(0).sqrt().rad2deg().tolist()
        for i, tag in enumerate(TAGS)
    }
    np.savez_compressed(review/"controlled.npz", gestures=np.stack([x.numpy() for x in variant]),
                        realizations=np.stack([x.numpy() for x in diversity]), idle=idle.numpy(), sem_id=sem.name)
    results = []
    for (split, source, kind, window), rows in aggregate.items():
        results.append(dict(split=split, source=source, model=kind, window=window,
                            pooled_mse_rad2=combine(rows), tracks=len(rows), values=sum(r["values"] for r in rows),
                            median_mae_deg=float(np.median([r["mae_deg"] for r in rows])),
                            median_acceleration_rad_s2=float(np.median([r["acceleration_rms_rad_s2"] for r in rows
                                                                       if r["acceleration_rms_rad_s2"] is not None])),
                            median_reference_acceleration_rad_s2=float(np.median([
                                r["reference_acceleration_rms_rad_s2"] for r in rows
                                if r["reference_acceleration_rms_rad_s2"] is not None]))))
    report = dict(tracks=outputs, results=results, probes=controlled,
                  inference={kind: dict(ms_per_pair=1000*sum(r["seconds"] for r in rows)/sum(r["pairs"] for r in rows),
                                        peak_allocated=max(r["peak_cuda_allocated"] for r in rows))
                             for kind, rows in speeds.items()})
    (root/"evaluation.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--device", default="cuda:0")
    cfg = parser.parse_args()
    evaluate(cfg.out, torch.device(cfg.device))
