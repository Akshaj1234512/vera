"""Compose a suite arm from two finished arms: chosen channel groups from one, the rest from the other.

  python scripts/vera_compose_arm.py --base RUNS/heldout-a2f --take RUNS/pilot-head-face-suite \
      --groups neck,eyes,brows,lids,nose,chin --out RUNS/heldout-a2f+dyaplex-head

For every role in the base arm's per-role.json, the base control.npz is copied and the commanded channels of the
named groups (``vera_face_audit.GROUPS``) are replaced by the other arm's commands, interpolated onto the base arm's
session clock (``time_s - hold_s``). Audio (playback.wav) is linked from the base arm. This is an offline
composition of two recorded command streams, not a run of a combined runtime: the Samhita simulation and the
latency metrics in per-role.json are the base arm's and are marked stale. Use it for the neck-and-up audit and for
Kian renders (both read commanded targets).
"""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from vera_face_audit import GROUPS  # noqa: E402


def compose(base: Path, take: Path, groups, out: Path):
    rows = json.loads((base / "per-role.json").read_text())
    take_rows = {r["agent"]: r for r in json.loads((take / "per-role.json").read_text())}
    out.mkdir(parents=True, exist_ok=True)
    names = [n for g in groups for n in GROUPS[g]]
    for row in rows:
        agent = row["agent"]
        if agent not in take_rows or take_rows[agent]["start_s"] != row["start_s"]:
            raise SystemExit(f"{take}: {agent} has no run on the base arm's window")
        with np.load(base / agent / "control.npz", allow_pickle=True) as z:
            c = {k: z[k] for k in z.files}
        with np.load(take / agent / "control.npz", allow_pickle=True) as z:
            t2, q2, ch2 = z["time_s"] - float(z["hold_s"]), z["commanded_q"].astype(float), [str(x) for x in z["channels"]]
        t = c["time_s"] - float(c["hold_s"])
        ch = [str(x) for x in c["channels"]]
        q = c["commanded_q"].astype(float).copy()
        for n in names:
            q[:, ch.index(n)] = np.interp(t, t2, q2[:, ch2.index(n)])
        c["commanded_q"] = q.astype(c["commanded_q"].dtype)
        d = out / agent
        d.mkdir(exist_ok=True)
        np.savez(d / "control.npz", **c)
        wav = base / agent / "playback.wav"
        if wav.exists() and not (d / "playback.wav").exists():
            os.symlink(os.path.relpath(wav.resolve(), d), d / "playback.wav")
        row["metrics_stale"] = "offline composition: simulation and latency metrics are the base arm's"
    (out / "per-role.json").write_text(json.dumps(rows, indent=2) + "\n")
    (out / "composition.json").write_text(json.dumps(
        {"base": str(base), "take": str(take), "groups_from_take": list(groups), "channels_from_take": names},
        indent=2) + "\n")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True, help="arm that keeps every group not named")
    p.add_argument("--take", type=Path, required=True, help="arm whose named groups replace the base arm's")
    p.add_argument("--groups", required=True, help=f"comma-separated, from {', '.join(GROUPS)}")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    groups = [g.strip() for g in a.groups.split(",") if g.strip()]
    if not groups or any(g not in GROUPS for g in groups):
        p.error(f"--groups must name groups from {list(GROUPS)}")
    compose(a.base, a.take, groups, a.out)
    print(f"wrote {a.out} ({', '.join(groups)} from {a.take.name}, rest from {a.base.name})")


if __name__ == "__main__":
    main()
