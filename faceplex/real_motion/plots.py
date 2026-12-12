"""Plot paired audio and 108-channel motion against the same conversation clock."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Patch


SPEAKING = "#c9e3fa"
LISTENING = "#f7ddb3"


def shade(axis, mask, fps, color):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    for start, end in edges.reshape(-1, 2):
        axis.axvspan(start / fps, end / fps, color=color, lw=0, zorder=0)


def plot(path: Path, output: Path):
    with np.load(path, allow_pickle=False) as data:
        motion, audio, speaking = data["motion"], data["audio"], data["speaking"]
        time, fps, rate = data["motion_time_s"], int(data["motion_fps"]), int(data["audio_rate"])
        keys, split, source_start = data["record_keys"], str(data["split"]), int(data["source_start_s"])

    duration = len(time) / fps
    fig, axes = plt.subplots(5, 2, figsize=(12, 9), sharex=True, sharey="row", layout="constrained")
    fig.suptitle(f"UniLS-Talk · {split} · {path.stem.split('_P####')[0]} · source offset {source_start} s", fontsize=14)
    ylabels = ("Audio amplitude", "Jaw X (rad)", "Head (rad)", "Eyes (rad)", "Expression change\n(RMS per frame)")
    for row, label in enumerate(ylabels):
        axes[row, 0].set_ylabel(label)

    for speaker in range(2):
        wave, jaw, head, eyes, expression = axes[:, speaker]
        identity = keys[speaker].rsplit("_", 3)[1]
        wave.set_title(f"Speaker {'AB'[speaker]} · {identity}")
        own, partner = speaking[speaker], speaking[1 - speaker]
        shade(wave, own, fps, SPEAKING)
        shade(wave, ~own & partner, fps, LISTENING)
        wave.plot(np.arange(audio.shape[1]) / rate, audio[speaker], color="#20252d", linewidth=0.45)

        track = motion[speaker]
        jaw.plot(time, track[:, 103], color="#263c60", linewidth=1.1)
        head.plot(time, track[:, 100:103], linewidth=1.0)
        eyes.plot(time, track[:, 104:108], linewidth=1.0)
        change = np.sqrt(np.mean(np.diff(track[:, :100], axis=0) ** 2, axis=1))
        expression.plot(time[1:], change, color="#263c60", linewidth=1.1)
        expression.set_xlabel("Seconds from start of clip")
        expression.set_xlim(0, duration)
        for axis in axes[:, speaker]:
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(axis="y", alpha=0.22)

    axes[0, 1].legend(handles=[Patch(color=SPEAKING, label="Speaking"), Patch(color=LISTENING, label="Listening")],
                      loc="upper right", fontsize=8, ncols=2)
    axes[2, 1].legend(("X", "Y", "Z"), loc="upper right", fontsize=8, ncols=3)
    axes[3, 1].legend(("Left X", "Left Y", "Right X", "Right Y"), loc="upper right", fontsize=8, ncols=2)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--output-dir", type=Path, default=Path("data/faceplex/phase2/plots"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path in args.inputs:
        plot(path, args.output_dir / f"{path.stem.replace('P####_', '')}.png")


if __name__ == "__main__":
    main()
