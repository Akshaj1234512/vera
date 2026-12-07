"""Score the split policy against Rishabh's G under one frozen R, on held-out people.

Policies, all on gr-score's rows (intent-labeled retarget candidates of a held-out manifest):
  retarget_upper_bound   the human's own next 500 ms retargeted with zero latency (not deployable)
  streaming_retarget     every channel follows the retarget with --delay-frames latency
  hold                   the latest human frame retargeted and held (gr-score's "chunk hold")
  g                      Rishabh's G
  g_split                Rishabh's G for the slow channels, streaming retarget for the fast ones
  slow_g_split           G-slow (train.py) for the slow channels, streaming retarget for the fast ones
  full_g_retrained       control: train.py --policy full, i.e. the same trainer and frozen R as G-slow but
                         G plans all 27 channels; differs from slow_g_split only in the split

Metrics:
  macro_p_intent   R's mean P(intended meaning), averaged over profile x intent cells (as gr-score)
  top1             R's argmax equals the intended meaning
  range_5_95       per channel group, the 5-95 % range of positions under the full profile, in degrees
                   (neck, eyes, jaw) or millimetres (skin sliders); the retarget shows how much a
                   person actually moves, so closer to it is more expressive
  demo_mae         mean absolute error to the retarget under the full profile, slow vs fast channels
  smoothness       gr-train's chunk smoothness penalty (lower is smoother)

  RISHABH_CODE=... python evaluate.py TEST_MANIFEST --observer r.pt --g g.pt --slow-g g-slow.pt --out eval.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import planner
import trials as trial_io
from speech_ai.embodiment import CHANNELS, GROUPS, SCALE, UNITS
from speech_ai.gr_model import Generator
from speech_ai.gr_train import load_models, projected, smoothness


def load_slow(path: Path, policy: str = "split") -> Generator:
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("policy") != policy or (policy == "split" and tuple(data["fast_channels"]) != planner.FAST):
        raise ValueError(f"{path}: not a {policy}-policy G from train.py")
    model = Generator(data["context_dim"])
    model.load_state_dict(data["weights"])
    return model.eval()


def physical(motion: torch.Tensor) -> np.ndarray:
    """Normalized units -> degrees for hinge joints, millimetres for sliders."""
    values = motion.numpy() * SCALE
    factor = np.array([1000.0 if UNITS[c] == "m" else np.degrees(1.0) for c in CHANNELS], dtype=np.float32)
    return values * factor


def ranges(motion: torch.Tensor) -> dict:
    values = physical(motion).reshape(-1, len(CHANNELS))
    spread = np.percentile(values, 95, axis=0) - np.percentile(values, 5, axis=0)
    return {group: float(np.mean([spread[CHANNELS.index(c)] for c in names])) for group, names in GROUPS.items()}


def movement(motion: torch.Tensor, state: torch.Tensor) -> dict:
    """Mean |pose - starting pose| over the chunk, per group: how much the face actually moves.

    Unlike range_5_95 (which mostly reflects the pose each chunk starts in, so "hold" scores
    like the human), holding still scores 0 here.
    """
    moved = np.abs(physical(motion) - physical(state[:, :1].expand_as(motion))).mean(axis=(0, 1))
    return {group: float(np.mean([moved[CHANNELS.index(c)] for c in names])) for group, names in GROUPS.items()}


def demo_mae(motion: torch.Tensor, data: dict) -> dict:
    error = np.abs(physical(motion) - physical(data["robot"]))
    fast = planner.FAST_MASK.numpy().astype(bool)
    return {"slow": float(error[:, :, ~fast].mean()), "fast": float(error[:, :, fast].mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--observer", type=Path, required=True)
    ap.add_argument("--g", type=Path, required=True, help="Rishabh's G checkpoint (trained with the same R)")
    ap.add_argument("--slow-g", type=Path, help="G-slow checkpoint from train.py")
    ap.add_argument("--full-g", type=Path, help="control: train.py --policy full checkpoint (same trainer, no split)")
    ap.add_argument("--fast-lids", action="store_true", help="stream the eyelids too (FAST + LIDS)")
    ap.add_argument("--delay-frames", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.fast_lids:
        planner.set_fast(planner.FAST + planner.LIDS)
    labels, all_trials = trial_io.load(args.manifest)
    rows = trial_io.evaluation_rows(all_trials)
    data = trial_io.with_retarget(rows)
    g, observer, _ = load_models(args.g, args.observer)

    with torch.no_grad():
        policies = {
            "retarget_upper_bound": data["robot"],
            "streaming_retarget": planner.streaming_fast(data["robot"], data["state"], data["limits"], args.delay_frames),
            "hold": projected(data),
            "g": g(data["human"], data["context"], data["limits"], data["state"]),
            "g_split": planner.split_policy(g, data, args.delay_frames),
        }
        if args.slow_g:
            policies["slow_g_split"] = planner.split_policy(load_slow(args.slow_g), data, args.delay_frames)
        if args.full_g:
            control = load_slow(args.full_g, "full")
            policies["full_g_retrained"] = control(data["human"], data["context"], data["limits"], data["state"])

        intent = data["intent"]
        profiles = np.array([t.profile for t in rows])
        full = torch.as_tensor(profiles == "full")
        report = {"manifest": str(args.manifest.resolve()), "groups": sorted({t.group for t in rows}),
                  "chunks": int(len(rows)), "fast_channels": list(planner.FAST),
                  "delay_frames": args.delay_frames, "policies": {}}
        for name, motion in policies.items():
            probs = observer(motion, data["context"], data["limits"]).softmax(1)
            p_intent = probs.gather(1, intent[:, None]).flatten().numpy()
            cells = {f"{p} / {labels[i]}": float(p_intent[(profiles == p) & (intent.numpy() == i)].mean())
                     for p in sorted(set(profiles)) for i in sorted(set(intent.tolist()))
                     if ((profiles == p) & (intent.numpy() == i)).any()}
            report["policies"][name] = {
                "macro_p_intent": float(np.mean(list(cells.values()))),
                "top1": float((probs.argmax(1) == intent).float().mean()),
                "range_5_95_full": ranges(motion[full]),
                "movement_full": movement(motion[full], data["state"][full]),
                "demo_mae_full": demo_mae(motion[full], {"robot": data["robot"][full]}),
                "smoothness": float(smoothness(motion, data)),
                "cells": cells,
            }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nmovement (mean |pose - start| over the chunk, full profile)")
    groups = list(GROUPS)
    print(f"{'policy':22} " + " ".join(f"{g[:6]:>6}" for g in groups))
    for name, r in report["policies"].items():
        print(f"{name:22} " + " ".join(f"{r['movement_full'][g]:6.2f}" for g in groups))
    print()
    print(f"{'policy':22} {'P(intent)':>9} {'top1':>6} {'jaw':>6} {'mouth':>6} {'neck':>6} {'lids':>6} {'brows':>6} {'smooth':>8}")
    for name, r in report["policies"].items():
        rg = r["range_5_95_full"]
        print(f"{name:22} {r['macro_p_intent']:9.3f} {r['top1']:6.3f} {rg['jaw']:6.1f} {rg['mouth']:6.2f} "
              f"{rg['neck']:6.1f} {rg['lids']:6.2f} {rg['brows']:6.2f} {r['smoothness']:8.5f}")


if __name__ == "__main__":
    main()
