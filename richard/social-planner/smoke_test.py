"""Plumbing check on a tiny fake manifest (random motion, synthetic votes); no real data needed.

Writes trials in the exact layout speech_ai.gr_dataset.build produces, trains a short R and G with
Rishabh's gr-train, trains G-slow with train.py against that R, runs evaluate.py, and checks:
  1. the split policy's fast channels equal the delayed streaming retarget and its slow channels equal G's,
  2. every policy stays inside the capability ranges,
  3. delay 0 streaming reproduces the retarget upper bound on the fast channels.

  RISHABH_CODE=... python smoke_test.py
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

import planner
import trials as trial_io
from speech_ai.embodiment import CHANNELS, PROFILES
from speech_ai.gr_model import STEPS, capability
from speech_ai.gr_train import load_models, train
from speech_ai.human import HUMAN_CHANNELS, LABELS, observer_probabilities, retarget
from speech_ai.gr_dataset import constrain

HERE = Path(__file__).resolve().parent


def fake_manifest(out: Path, seed: int = 0, groups: int = 6, chunks: int = 12) -> Path:
    rng = np.random.default_rng(seed)
    rows, arrays = [], {k: [] for k in ("human", "human_valid", "context", "state_q", "robot_q")}
    limits = {p: capability(p) for p in PROFILES}
    for g in range(groups):
        for c in range(chunks):
            history = np.clip(rng.normal(0, 0.3, (STEPS, len(HUMAN_CHANNELS))), -1, 1)
            future = np.clip(history[-1] + rng.normal(0, 0.3, (STEPS, len(HUMAN_CHANNELS))), -1, 1)
            context = rng.normal(0, 1, 8)
            intent = LABELS[rng.integers(3)]
            pair = f"g{g}-c{c}"
            for profile, limit in limits.items():
                low, high, enabled = limit[:, 1], limit[:, 2], limit[:, 0]
                previous = retarget(history[-1])
                position = np.clip(previous, low, high) * enabled
                state = np.stack([position, np.zeros_like(position)])
                for kind in ("retarget", "damped"):
                    target = retarget(future)
                    if kind == "damped":
                        target = position + 0.35 * (target - position)
                    motion = constrain(target, limit, position)
                    votes = rng.multinomial(6, observer_probabilities(motion, position))
                    rows.append({"id": f"{pair}-{profile}-{kind}", "group": f"people-{g}", "origin": "fake",
                                 "file": "trials.npz", "index": len(arrays["human"]), "pair": pair,
                                 "profile": profile, "condition": kind, "intent": intent,
                                 "votes": {l: int(n) for l, n in zip(LABELS, votes) if n},
                                 "demonstration": kind == "retarget" and profile == "full"})
                    arrays["human"].append(history)
                    arrays["human_valid"].append(np.ones(STEPS))
                    arrays["context"].append(context)
                    arrays["state_q"].append(state)
                    arrays["robot_q"].append(motion)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "trials.npz", **{k: np.asarray(v, np.float32) for k, v in arrays.items()})
    (out / "manifest.json").write_text(json.dumps({"labels": list(LABELS), "synthetic": True, "trials": rows}))
    return out / "manifest.json"


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        dev, test = fake_manifest(tmp / "dev", 0), fake_manifest(tmp / "test", 1, groups=3)
        train(dev, tmp / "gr", 17, 2, 2, 3.0, 0.15)
        run = [sys.executable]
        subprocess.run(run + [str(HERE / "train.py"), str(dev), "--out", str(tmp / "slow"), "--observer",
                              str(tmp / "gr/r.pt"), "--epochs", "2", "--refine-epochs", "2"], check=True)
        subprocess.run(run + [str(HERE / "train.py"), str(dev), "--out", str(tmp / "full"), "--observer",
                              str(tmp / "gr/r.pt"), "--epochs", "2", "--refine-epochs", "2", "--policy", "full"],
                       check=True)
        subprocess.run(run + [str(HERE / "evaluate.py"), str(test), "--observer", str(tmp / "gr/r.pt"), "--g",
                              str(tmp / "gr/g.pt"), "--slow-g", str(tmp / "slow/g-slow.pt"),
                              "--full-g", str(tmp / "full/g-full.pt"), "--out", str(tmp / "eval.json")], check=True)
        report = json.loads((tmp / "eval.json").read_text())
        assert set(report["policies"]) == {"retarget_upper_bound", "streaming_retarget", "hold", "g",
                                           "g_split", "slow_g_split", "full_g_retrained"}

        subprocess.run(run + [str(HERE / "train.py"), str(dev), "--out", str(tmp / "lids"), "--observer",
                              str(tmp / "gr/r.pt"), "--epochs", "2", "--refine-epochs", "2", "--fast-lids"],
                       check=True)
        lids_eval = run + [str(HERE / "evaluate.py"), str(test), "--observer", str(tmp / "gr/r.pt"), "--g",
                           str(tmp / "gr/g.pt"), "--slow-g", str(tmp / "lids/g-slow.pt"), "--out",
                           str(tmp / "eval-lids.json")]
        assert subprocess.run(lids_eval, capture_output=True).returncode != 0, "lids G needs --fast-lids"
        subprocess.run(lids_eval + ["--fast-lids"], check=True)
        lids_report = json.loads((tmp / "eval-lids.json").read_text())
        assert set(lids_report["fast_channels"]) == set(planner.FAST + planner.LIDS)

        _, rows = trial_io.load(test)
        data = trial_io.with_retarget(trial_io.evaluation_rows(rows))
        g, _, _ = load_models(tmp / "gr/g.pt", tmp / "gr/r.pt")
        fast = planner.FAST_MASK.bool()
        with torch.no_grad():
            planned = g(data["human"], data["context"], data["limits"], data["state"])
            split = planner.split_policy(g, data, 1)
            stream = planner.streaming_fast(data["retarget_future"], data["state"], data["limits"], 1)
            assert torch.allclose(split[..., fast], stream[..., fast]), "fast channels must stream"
            assert torch.allclose(split[..., ~fast], planned[..., ~fast]), "slow channels must come from G"
            low, high = data["limits"][..., 1], data["limits"][..., 2]
            for motion in (split, stream, planned):
                assert (motion >= low[:, None] - 1e-5).all() and (motion <= high[:, None] + 1e-5).all()
            zero = planner.streaming_fast(data["retarget_future"], data["state"], data["limits"], 0)
            assert torch.allclose(zero[..., fast], data["robot"][..., fast], atol=1e-5), "delay 0 = upper bound"
        print(f"smoke test passed: {len(CHANNELS)} channels, {fast.sum().item()} fast, "
              f"{len(data['intent'])} held-out chunks")


if __name__ == "__main__":
    main()
