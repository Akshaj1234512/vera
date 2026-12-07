"""Neck-and-up audit of frozen-suite arms: every Samhita channel group, against the observed human.

For each arm, role and channel group (neck, eyes, brows, lids, jaw, lips, mouth corners, cheeks, nose, chin) it
reports, on the session clock shared by all arms:
  use    mean 5-95 % commanded range as a fraction of each channel's joint range (how much the face moves)
  r      mean per-channel Pearson correlation with the reference arm's commands (does it move like this person)
for the whole window and for the robot's speaking and listening phases (the participants' annotated VAD). Two
timing checks that do not need the robot to copy this one person are added per arm:
  neck_speed  mean commanded neck yaw/pitch speed in deg/s (the person's in brackets): calm vs jittery or frozen
  jaw_voice   the suite's speaking-phase correlation of the realized jaw with the robot's own voice envelope
              (``realized_jaw_vs_audio_envelope_r`` in per-role.json; for a composed arm, the base arm's jaw)
The reference is the observed-human arm (``vera_face_suite.py --path observed-head-face``: the person's own
FAUs, head posture and gaze retargeted to the rig). Conversation means over the frozen roles are printed and saved.

  python scripts/vera_face_audit.py --prepared P --reference RUNS/heldout-observed-full --out audit.json ARM ...
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from speech_ai.embodiment import CHANNELS, SIM_LIMITS  # noqa: E402

GROUPS = {
    "neck": ("neck_yaw", "neck_pitch", "neck_roll"),
    "eyes": ("left_eye_yaw", "right_eye_yaw", "left_eye_pitch", "right_eye_pitch"),
    "brows": ("left_brow_raise", "right_brow_raise"),
    "lids": ("left_eyelid_close", "right_eyelid_close"),
    "jaw": ("jaw_open",),
    "lips": ("upper_lip_raise", "upper_lip_left", "upper_lip_right", "lower_lip_drop", "lower_lip_left",
             "lower_lip_right"),
    "corners": ("mouth_left_corner", "mouth_right_corner"),
    "cheeks": ("left_cheek_raise", "right_cheek_raise"),
    "nose": ("left_nostril_flare", "right_nostril_flare", "left_nose_wrinkle", "right_nose_wrinkle"),
    "chin": ("chin_protrude",),
}
assert sorted(c for g in GROUPS.values() for c in g) == sorted(CHANNELS)
SPAN = np.asarray(SIM_LIMITS[:, 2] - SIM_LIMITS[:, 1], dtype=float)


def session(run: Path):
    with np.load(run / "control.npz") as c:
        return c["time_s"] - float(c["hold_s"]), c["commanded_q"].astype(float)


def phases(prepared: Path, agent: str, partner: str, start: float, t: np.ndarray) -> dict:
    vad = [json.loads((prepared / "meta" / f"{fid}.json").read_text())["vad"] for fid in (agent, partner)]
    own, other = [np.logical_or.reduce([(start + t >= a) & (start + t < b) for a, b in v], axis=0) if v
                  else np.zeros(len(t), bool) for v in vad]
    live = t >= 0
    return {"all": live, "speaking": live & own & ~other, "listening": live & other & ~own}


def corr(a, b):
    if len(a) < 10 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def role_metrics(run: Path, ref: Path, prepared: Path, row: dict) -> dict:
    t, q = session(run)
    tr, qr = session(ref)
    href = np.stack([np.interp(t, tr, qr[:, i]) for i in range(qr.shape[1])], 1)
    out = {}
    for phase, mask in phases(prepared, row["agent"], row["partner"], row["start_s"], t).items():
        if mask.sum() < 20:
            continue
        for group, names in GROUPS.items():
            idx = [CHANNELS.index(n) for n in names]
            use = [np.ptp(np.percentile(q[mask, i], [5, 95])) / SPAN[i] for i in idx]
            human = [np.ptp(np.percentile(href[mask, i], [5, 95])) / SPAN[i] for i in idx]
            rs = [r for r in (corr(q[mask, i], href[mask, i]) for i in idx) if r is not None]
            out[f"{phase}.{group}"] = {"use": float(np.mean(use)), "human_use": float(np.mean(human)),
                                       "r": float(np.mean(rs)) if rs else None}
        neck = [CHANNELS.index(n) for n in ("neck_yaw", "neck_pitch")]
        dt = float(np.median(np.diff(t)))
        step = mask[1:] & mask[:-1]
        speed = [float(np.degrees(np.mean(np.linalg.norm(np.diff(x[:, neck], axis=0), axis=1)[step]) / dt))
                 for x in (q, href)]
        out[f"{phase}.neck_speed"] = {"use": speed[0], "human_use": speed[1], "r": None}
    jaw_voice = row.get("phase_metrics", {}).get("speaking", {}).get("realized_jaw_vs_audio_envelope_r")
    out["speaking.jaw_voice"] = {"use": jaw_voice, "human_use": None, "r": None}
    return out


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("arms", nargs="+", type=Path)
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--phase", default="all", choices=("all", "speaking", "listening"), help="phase to print")
    a = p.parse_args()
    ref_rows = {r["agent"]: r for r in json.loads((a.reference / "per-role.json").read_text())}
    table = {}
    for arm in a.arms:
        per_pair = {}
        for row in json.loads((arm / "per-role.json").read_text()):
            if row["agent"] not in ref_rows or row["start_s"] != ref_rows[row["agent"]]["start_s"]:
                raise ValueError(f"{arm}: {row['agent']} has no reference on the same window")
            for key, m in role_metrics(arm / row["agent"], a.reference / row["agent"], a.prepared, row).items():
                for k, v in m.items():
                    if v is not None:
                        per_pair.setdefault(f"{key}.{k}", {}).setdefault(row["pair"], []).append(v)
        table[arm.name] = {k: float(np.mean([np.mean(v) for v in pairs.values()])) for k, pairs in per_pair.items()}
    a.out.write_text(json.dumps({"reference": str(a.reference), "groups": GROUPS, "arms": table}, indent=2) + "\n")
    groups = list(GROUPS)
    print(f"phase={a.phase}: use = % of joint range moved (human in brackets); r = correlation with the person")
    print(f"{'arm':34s}" + "".join(f"{g:>14s}" for g in groups) + f"{'neck deg/s':>14s}{'jaw~voice':>11s}")
    for name, row in table.items():
        cells = []
        for g in groups:
            use, hu, r = (row.get(f"{a.phase}.{g}.{k}") for k in ("use", "human_use", "r"))
            cells.append("-" if use is None else f"{100 * use:3.0f}({100 * hu:2.0f}) {'  - ' if r is None else f'{r:4.2f}'}")
        sp, hs = row.get(f"{a.phase}.neck_speed.use"), row.get(f"{a.phase}.neck_speed.human_use")
        jv = row.get("speaking.jaw_voice.use")
        print(f"{name:34s}" + "".join(f"{c:>14s}" for c in cells)
              + ("             -" if sp is None else f"{sp:7.1f}({hs:4.1f})") + ("          -" if jv is None else f"{jv:11.2f}"))


if __name__ == "__main__":
    main()
