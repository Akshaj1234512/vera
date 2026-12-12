"""Render targeted Phase 2 audit plots and a stereo listening copy."""

import argparse
import json
from pathlib import Path
import wave

import numpy as np

from .manifest import load_manifest
from .plots import plot, plt
from .verify import GROUPS, MANIFEST, read_pair
from .verify_source import strong_match


def head_angles(vectors):
    # Rodrigues rotation followed by an illustrative Z-Y-X decomposition.
    # R = Rz(roll) @ Ry(yaw) @ Rx(pitch).
    angles = np.linalg.norm(vectors, axis=-1, keepdims=True)
    x, y, z = (vectors / np.maximum(angles, 1e-12)).T
    c, s = np.cos(angles[:, 0]), np.sin(angles[:, 0])
    d = 1 - c
    return np.column_stack((np.arcsin(np.clip(y * s - z * x * d, -1, 1)),
                            np.arctan2(z * y * d + x * s, c + z * z * d),
                            np.arctan2(y * x * d + z * s, c + x * x * d)))


def plot_motion(root, samples, output):
    pairs = {sample["id"].split("_")[1]: read_pair(root, sample) for sample in samples}
    for label, key in (("normal-val", "S1304"), ("test-jumps", "S1320"), ("quiet-train", "S0032")):
        plot(pairs[key][0], output / f"{label}.png")
    _, data, _, records = pairs["S1304"]
    source = records[0]["motioncode"]
    time, motion = data["motion_time_s"], data["motion"][0]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    flat = np.concatenate([r[1]["motion"].reshape(-1, 108) for r in pairs.values()])
    for ax, (group, cols) in zip(axes.flat, GROUPS.items()):
        ax.hist(flat[:, cols].ravel(), bins=75, color="#296787")
        ax.set(title=group.capitalize(), ylabel="Count (log scale)", xlabel="Coefficient" if group == "expression" else "Component (rad)", yscale="log")
    fig.suptitle("Pilot motion distributions · 6 pairs, 4,800 speaker frames")
    fig.savefig(output / "motion-distributions.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, layout="constrained")
    axes[0].plot(time, head_angles(motion[:, 100:103]), lw=1)
    axes[0].legend(["Yaw (Y)", "Pitch (X)", "Roll (Z)"], ncols=3)
    axes[0].set_ylabel("Root angles (rad)")
    axes[1].plot(time, source[:, 103], lw=2, color="#144868", label="Raw jaw X")
    axes[1].plot(time, motion[:, 103], "--", lw=1, color="#ecad65", label="Prepared jaw X")
    axes[1].legend(ncols=2)
    axes[1].set_ylabel("Jaw X (rad)")
    expected = np.c_[source[:, :104], source[:, 106:108], source[:, 109:111]]
    for group, cols in GROUPS.items():
        axes[2].plot(time, np.max(np.abs(expected[:, cols] - motion[:, cols]), axis=1), label=group, lw=0.9)
    axes[2].legend(ncols=4)
    axes[2].set(xlabel="Seconds within clip", ylabel="Max absolute cast error")
    fig.suptitle("Improvised validation clip, speaker A · source versus prepared")
    fig.savefig(output / "original-vs-prepared.png", dpi=150)
    plt.close(fig)

    with wave.open(str(output / "validation-stereo.wav"), "wb") as wav:
        wav.setparams((2, 2, int(data["audio_rate"]), 0, "NONE", "not compressed"))
        wav.writeframes(np.rint(data["audio"].T * 32767).astype("<i2").tobytes())


def plot_offsets(rows, output):
    fig, (lag, score) = plt.subplots(1, 2, figsize=(11, 6), sharey=True, layout="constrained")
    for i, row in enumerate(rows):
        for j, match in enumerate(row["matches"]):
            y = i + (-.13 if j == 0 else .13)
            color = "#216869" if strong_match(match) else "#a8561c"
            lag.scatter(match["source_shift_ms"], y, color=color, marker="o" if j == 0 else "s")
            score.plot([match["opposite_score"], match["matching_score"]], [y, y], color=color, alpha=.6)
            score.scatter(match["matching_score"], y, color=color, marker="o" if j == 0 else "s")
            score.scatter(match["opposite_score"], y, color=color, marker="x")
    lag.axvline(0, color="#969a9a", lw=1, ls="--")
    score.axvline(.75, color="#969a9a", lw=1, ls="--")
    lag.set_yticks(range(len(rows)), [r["file_id"].rsplit("_", 1)[1] for r in rows])
    lag.invert_yaxis()
    lag.set(xlabel="Source match shift (ms)", title="Teal = strong assignment")
    score.set(xlabel="Pearson r · dot/square = assigned · × = partner", title="Two windows per track")
    fig.suptitle("Released audio compared with original Meta recordings")
    fig.savefig(output / "source-offsets.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/faceplex/phase2"))
    parser.add_argument("--output", type=Path, default=Path("data/faceplex/phase2/verification"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plot_motion(args.root, load_manifest(MANIFEST), args.output)
    source = json.loads((args.output / "meta-audio-comparison.json").read_text())
    plot_offsets(source, args.output)
