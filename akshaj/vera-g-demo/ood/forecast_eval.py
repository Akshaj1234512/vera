"""How well does G forecast the next 500 ms? Compared with 'hold the current pose'.

At each 500 ms boundary k (500 ms replanning, so commanded_q[k:k+10] is exactly G's plan):
  truth : the person's actual next 500 ms, retargeted to robot joints (the imitation target)
  G     : G's plan
  hold  : the retarget of the last valid frame before k, held for 500 ms
Errors are mean |.| in each joint's normalized range (0..1 = whole range), on frames with valid
tracking. skill = 1 - err(G)/err(hold): > 0 means G beats 'keep the current pose'.
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "/data/akshaj/vera-gr/rishabh")
from speech_ai.embodiment import CHANNELS, SCALE, SIM_LIMITS  # noqa: E402
from speech_ai.human import retarget  # noqa: E402

STEPS = 10
GROUPS = {"nod (neck pitch)": ["neck_pitch"], "turn (neck yaw)": ["neck_yaw"],
          "eyes": ["left_eye_yaw", "left_eye_pitch"], "brows": ["left_brow_raise", "right_brow_raise"],
          "eyelids": ["left_eyelid_close", "right_eyelid_close"], "jaw": ["jaw_open"],
          "mouth corners": ["mouth_left_corner", "mouth_right_corner"]}


def evaluate(stream: Path, run: Path):
    s = np.load(stream)
    human, valid = s["human"], s["human_valid"] > 0.5
    truth = np.clip(retarget(human), SIM_LIMITS[:, 1], SIM_LIMITS[:, 2])
    plan = np.load(run / "realized-motion.npz")["commanded_q"]
    n = min(len(truth), len(plan))
    hold = np.full_like(truth, np.nan)
    mask = np.zeros(n, bool)
    for k in range(STEPS, n - STEPS + 1, STEPS):
        past = np.flatnonzero(valid[k - STEPS:k])
        if not len(past):
            continue
        hold[k:k + STEPS] = truth[k - STEPS + past[-1]]
        mask[k:k + STEPS] = valid[k:k + STEPS]
    err = lambda x: np.abs((x[:n][mask] - truth[:n][mask]) / SCALE)
    eg, eh = err(plan), err(hold)
    out = {}
    for g, chans in GROUPS.items():
        idx = [CHANNELS.index(c) for c in chans]
        a, b = eg[:, idx].mean(), eh[:, idx].mean()
        out[g] = {"G": round(float(a), 4), "hold": round(float(b), 4), "skill": round(float(1 - a / b), 3)}
    return out, truth[:n], plan[:n], hold[:n], valid[:n]


def plot(name, truth, plan, hold, start, dur, path):
    t = (np.arange(len(truth)) + 1) * 0.05
    sel = (t >= start) & (t <= start + dur)
    rows = [("neck_pitch", "nod: neck pitch (deg, + up)", np.degrees),
            ("neck_yaw", "turn: neck yaw (deg)", np.degrees),
            ("left_brow_raise", "brow raise (mm)", lambda x: x * 1000),
            ("jaw_open", "jaw open (deg)", np.degrees)]
    fig, axes = plt.subplots(len(rows), 1, figsize=(12, 9), sharex=True)
    for ax, (ch, label, f) in zip(axes, rows):
        i = CHANNELS.index(ch)
        ax.plot(t[sel], f(truth[sel, i]), color="black", lw=2, label="what the person actually did (retargeted)")
        ax.plot(t[sel], f(hold[sel, i]), color="gray", ls="--", lw=1.2, label="'hold current pose' forecast")
        first = True
        for k in range(0, len(t), STEPS):
            seg = slice(k, k + STEPS)
            if not sel[k]:
                continue
            ax.plot(t[seg], f(plan[seg, i]), color="tab:orange", lw=2, label="G's 500 ms forecasts" if first else None)
            ax.axvline(t[k] - 0.05, color="tab:orange", alpha=0.12, lw=0.8)
            first = False
        ax.set_ylabel(label, fontsize=9)
        ax.grid(alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=8, ncol=3)
    axes[-1].set_xlabel("time (s); each orange segment is one forecast made at a faint vertical line")
    fig.suptitle(f"G forecasts vs. reality: {name}", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    O = Path("/data/akshaj/vera-g-demo")
    cases = {
        "Seamless P1007 (held-out, same dataset)": (Path("/data/rthakur/vera/data/seamless-motion/naturalistic-test/V00_S0908_I00000372_P1007/stream.npz"), O / "P1007-imit-full", 66, 20),
        "ViCo positive (new video, MediaPipe)": (O / "ood/positive-stream.npz", O / "ood/positive-imit500", 0, 20),
        "ViCo neutral (new video, MediaPipe)": (O / "ood/neutral-stream.npz", O / "ood/neutral-imit500", 0, 8),
        "ViCo negative (new video, MediaPipe)": (O / "ood/negative-stream.npz", O / "ood/negative-imit500", 0, 15),
    }
    report = {}
    for name, (stream, run, start, dur) in cases.items():
        report[name], truth, plan, hold, _ = evaluate(stream, run)
        tag = run.name.split("-imit")[0]
        plot(name, truth, plan, hold, start, dur, O / f"forecast-{tag}.png")
    (O / "forecast-report.json").write_text(json.dumps(report, indent=2))
    groups = list(GROUPS)
    print("skill = 1 - err(G)/err(hold); >0 means G beats 'keep current pose'\n")
    print("%-42s" % "", *["%15s" % g[:15] for g in groups])
    for name, r in report.items():
        print("%-42s" % name, *["%15s" % f"{r[g]['skill']:+.2f}" for g in groups])
    print("\nmean abs error, fraction of joint range (G / hold):")
    for name, r in report.items():
        print("%-42s" % name, *["%15s" % f"{r[g]['G']:.3f}/{r[g]['hold']:.3f}" for g in groups])
