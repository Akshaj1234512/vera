"""Plot fixed-window PLRS controls and the controlled FLAME inverse fit."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_plrs(root, out):
    trial = json.loads((root/"plrs-audit.json").read_text())
    lags = [-400, -200, 0, 200, 400]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True, sharey=True)
    for axis, (name, data) in zip(axes.flat, trial["subjects"].items()):
        for key, label, color in [("published", "Posed FLAME", "#086d9c"), ("local_head", "Head-local FLAME", "#b66b1b")]:
            values = data[key]
            axis.plot(lags, [values[str(ms)]["fixed_aligned_rows"]["score"] for ms in lags],
                      label=label, color=color, marker="o", markersize=4)
            axis.scatter([535], [values["other"]["fixed_aligned_rows"]["score"]], marker="x", color=color)
        axis.axvline(0, color="0.65", lw=1)
        axis.axhline(0, color="0.8", lw=1)
        axis.grid(axis="y", alpha=.24)
        axis.set_title(name)
        axis.set_xticks(lags + [535], [str(x) for x in lags] + ["Partner"])
    for axis in axes[:, 0]:
        axis.set_ylabel("PLRS cosine")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("PLRS with a fixed set of facial motion windows")
    fig.supxlabel("Audio lag in ms (positive = later). Crosses use the partner’s track.", y=.080)
    fig.tight_layout(rect=(0, .11, 1, .95))
    fig.savefig(out/"plrs-timing.png", dpi=150)
    plt.close(fig)


def plot_fit(root, out):
    with np.load(root/"fit/control.npz", allow_pickle=False) as trial:
        time, target, fit, mesh = (trial[k] for k in ("time", "target_lips", "fit_lips", "point_error"))
    fig, (a, b) = plt.subplots(2, 1, figsize=(9, 5.0), sharex=True)
    a.plot(time, target[:, 1], color="#086d9c", label="Known geometry")
    a.plot(time, fit[:, 1], color="#b66b1b", linestyle="--", label="Inverse fit")
    a.axhspan(-.5, .5, color="0.8", alpha=.45)
    a.legend(frameon=False)
    a.set_ylabel("Central aperture (mm)")
    b.plot(time, np.abs(target[:, 1]-fit[:, 1]), label="Aperture error")
    b.plot(time, mesh, label="Whole-mesh RMS error")
    b.set_ylabel("Absolute error (mm)")
    b.set_xlabel("Time (seconds)")
    b.legend(frameon=False)
    fig.suptitle("Known FLAME 2020 motion fitted back to the same basis")
    fig.tight_layout()
    fig.savefig(out/"flame-fit-control.png", dpi=150)
    plt.close(fig)


def plot_multiface(root, out):
    with np.load(root/"review/multiface-traces.npz", allow_pickle=False) as trial:
        time, audio = trial["time"], trial["audio"]
        traces = {k: trial[k] for k in ("native", "UniLS", "Kian")}
    report = json.loads((root/"review/multiface-review.json").read_text())
    fig, (wave, lips) = plt.subplots(2, 1, figsize=(9, 5.3), sharex=True,
                                    gridspec_kw={"height_ratios": [1, 2]})
    wave.plot(np.arange(len(audio))/16000, audio, color="#425b72", linewidth=.55)
    wave.set_ylabel("Audio")
    for key, color in zip(traces, ("#187452", "#086d9c", "#b66b1b")):
        lips.plot(time, traces[key], label=key, color=color)
    lips.axhspan(-.5, .5, color="0.85", alpha=.5)
    for event in report["word_diagnostics"]:
        a, b = event["approximate_audio_interval_s"]
        wave.axvspan(a, b, color="0.84", alpha=.55)
        wave.text((a+b)/2, .95, event["word"], fontsize=9, ha="center", va="top",
                  transform=wave.get_xaxis_transform())
    lips.legend(frameon=False, ncol=3)
    lips.set_ylabel("Signed central gap (mm)")
    lips.set_xlabel("Time (seconds)")
    wave.set_xlim(0, report["reviewed_s"])
    fig.suptitle("Same-audio Multiface, UniLS and Kian comparison")
    fig.tight_layout()
    fig.savefig(out/"multiface-aperture.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plot_plrs(args.root, args.out)
    plot_fit(args.root, args.out)
    plot_multiface(args.root, args.out)
