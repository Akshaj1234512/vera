"""Render held-out router comparisons and quantitative review artifacts."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import ROOT, load_tracks
from ..motion_generator.model import UNKNOWN
from ..motion_generator.review import video
from ..semreact.gestures import TAGS
from ..simulator.motion import load_head


LABELS = (*TAGS, "unscored")
COLORS = ("#6b7786", "#2675a2", "#a65427", "#477f62")


def grouped(values):
    cuts = [0, *(i for i in range(1, len(values)) if values[i] != values[i-1]), len(values)]
    return [(a, b, values[a]) for a, b in zip(cuts, cuts[1:])]


def caption(kind, state, probability=None):
    msg = f"{LABELS[kind].capitalize()}  |  {'Speaking' if state else 'Listening'}"
    return msg if probability is None else f"{msg}  |  p={probability:.1f}"


def video_review(root, coverage, result):
    tracks, _, _ = load_tracks(coverage)
    by_id = {t.session: t for t in tracks if t.source == "semreact" and t.split == "test"}
    out = root/"review"
    out.mkdir(exist_ok=True)
    head = load_head()
    reports = {}
    with TemporaryDirectory(dir=out) as folder:
        scratch = Path(folder)
        for index, row in enumerate(result["tests"], 1):
            track = by_id[row["id"]]
            with np.load(root/"tracks"/row["path"], allow_pickle=False) as z:
                original = [caption(r, s) for r, s in z["recorded"][:, :2]]
                chosen = z["ticks"][:, 0]
                p = z["reaction_prob"][np.arange(len(chosen)), chosen]
                automatic = np.repeat([caption(r, s, prob) for (r, s, _), prob in zip(z["ticks"], p)], 2)
                idle = np.repeat([caption(0, s) for s in z["ticks"][:, 1]], 2)
                panels = [z[k] for k in ("v1_oracle", "v2_oracle", "v2_auto", "v2_idle")]
                path = out/f"router-conversation-{index:02d}.mp4"
                reports[path.stem] = video(head, panels, track.audio,
                    ["V1 with verified labels", "V2 with verified labels", "V2 automatic", "V2 all idle"],
                    [grouped(original), grouped(original), grouped(automatic), grouped(idle)], path, scratch)
                if index == 1:
                    path = out/"automatic-reaction-realizations.mp4"
                    reports[path.stem] = video(head, [z["v2_auto"], z["v2_second_seed"]], track.audio,
                        ["V2 automatic - seed 1234", "V2 automatic - seed 1235"],
                        [grouped(automatic), grouped(automatic)], path, scratch)
                print(row["id"], {k: v["frames"] for k, v in reports.items()}, flush=True)
    (out/"media.json").write_text(json.dumps(reports, indent=2)+"\n")


def confusion_plot(root, result):
    fig, axes = plt.subplots(1, 3, figsize=(11.7, 3.7), layout="constrained")
    cards = [("Validation reaction", "val", "confirmed"), ("Test reaction", "test", "confirmed"),
             ("Test speaking state", "test", "state")]
    for ax, (title, split, head) in zip(axes, cards):
        cm = np.array(result["classification"][split][head]["matrix"])
        names = TAGS if head == "confirmed" else ("listen", "speak")
        frac = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(frac, vmin=0, vmax=1, cmap="Blues")
        for i, j in np.ndindex(cm.shape):
            ax.text(j, i, str(cm[i, j]) if cm[i].sum() else "–", ha="center", va="center",
                    color="white" if frac[i, j] > .57 else "#183547")
        ax.set(xticks=range(len(names)), yticks=range(len(names)), xticklabels=names, yticklabels=names,
               title=title, xlabel="Predicted", ylabel="Verified")
    fig.suptitle("Causal router on held-out dialogues — 25 FPS frame counts")
    fig.savefig(root/"reaction-confusion.png", dpi=160)
    plt.close(fig)


def curves(root):
    runs = json.loads((root/"training.json").read_text())
    rows = runs["history"]
    boundary = runs["head_steps"]
    x = [r["step"]+(boundary if r["stage"] == "joint" else 0) for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.5), layout="constrained")
    for axis, field, title in zip(axes, ("behavior_macro_recall", "state_accuracy", "behavior_ce"),
                                  ("Reaction macro recall", "Speaking/listening accuracy", "Weighted reaction CE")):
        for split, color in (("train", "#2675a2"), ("validation", "#a65427")):
            axis.plot(x, [row[split][field] for row in rows], color=color, label=split.capitalize())
        axis.axvline(boundary, color="0.5", linestyle="--", linewidth=1)
        axis.set(title=title, xlabel="Optimizer step", ylabel="Cross-entropy" if field.endswith("ce") else "Fraction")
        axis.grid(alpha=.25)
    axes[0].legend(frameon=False)
    fig.suptitle("Router warm-up and the V2 joint pilot")
    fig.savefig(root/"router-training.png", dpi=160)
    plt.close(fig)


def timeline(root, result):
    rows = result["tests"]
    fig, axes = plt.subplots(len(rows), 2, figsize=(12, 3.4*len(rows)), squeeze=False, layout="constrained")
    for (prob, state), row in zip(axes, rows):
        with np.load(root/"tracks"/row["path"], allow_pickle=False) as z:
            t = np.arange(len(z["ticks"]))*.08
            frames = np.arange(len(z["recorded"]))/25
            for tag, color in enumerate(COLORS):
                prob.plot(t, z["reaction_prob"][:, tag], color=color, lw=1.1, label=TAGS[tag])
            raw = z["recorded"][:, 0]
            prob.fill_between(frames, 0, 1, where=(raw > 0) & (raw != UNKNOWN),
                              color="#d8e3df", alpha=.66, label="Verified reaction")
            accepted = z["ticks"][:, 0]
            state.step(t, accepted, where="post", color="#a65427", label="Confirmed")
            state.step(frames, np.where(raw == UNKNOWN, np.nan, raw), where="post",
                       color="#2675a2", label="Verified")
            state.step(t, z["ticks"][:, 1]+4, where="post", color="#477f62", alpha=.8, label="Predicted state")
            state.step(frames, z["recorded"][:, 1]+4, where="post", color="#6b7786", linestyle=":",
                       label="Recorded state")
        prob.set(title=f"{row['id']} — reaction probabilities", ylabel="Probability", xlabel="Time (s)")
        state.set(title="Confirmed labels and state", yticks=range(6), yticklabels=(*TAGS, "listen", "speak"),
                  xlabel="Time (s)")
    axes[0, 0].legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
    axes[0, 1].legend(frameon=False, fontsize=8, ncol=2)
    fig.savefig(root/"reaction-confidence.png", dpi=160)
    plt.close(fig)


def architecture(root):
    fig, ax = plt.subplots(figsize=(12.5, 5.1), layout="constrained")
    ax.set(xlim=(0, 13), ylim=(0, 6))
    ax.axis("off")

    def box(x, y, label, color="#e7f0f5"):
        ax.text(x, y, label, ha="center", va="center", fontsize=10, color="#17394a",
                bbox=dict(boxstyle="round,pad=.6", fc=color, ec="#5c7c89", lw=1))

    def edge(a, b):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color="#52778b", lw=1.25))

    box(1.5, 4.4, "Frozen PersonaPlex\n4096D at 12.5 Hz")
    box(4.6, 4.4, "Latest 25 causal states\nPool with shared projection")
    box(7.7, 4.4, "Router\nReaction and state heads")
    box(11.15, 4.4, "Two-tick reaction confirmation\nFrame phase • style crossfade", "#e4efe6")
    box(5.0, 1.85, "Four speech states\nOffline cached look-ahead")
    box(8.2, 1.85, "V2 motion transformer\nHistory, persona and style\nAsymmetric rolling flow", "#e4efe6")
    box(11.5, 1.85, "Two 108D motion frames\nKian's 27-actuator adaptor")
    for a, b in [((2.38, 4.4), (3.37, 4.4)), ((5.83, 4.4), (6.55, 4.4)), ((8.9, 4.4), (9.65, 4.4)),
                 ((2.32, 4.03), (4.1, 2.26)), ((6.24, 1.85), (7.07, 1.85)),
                 ((10.62, 4.0), (8.75, 2.39)), ((9.38, 1.85), (10.28, 1.85))]:
        edge(a, b)
    ax.set_title("VERA-FacePlex V2 causal behavior routing", loc="left", fontsize=18, color="#17394a")
    fig.savefig(root/"v2-architecture.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--coverage", type=Path, default=ROOT/"coverage")
    args = p.parse_args()
    result = json.loads((args.out/"evaluation.json").read_text())
    confusion_plot(args.out, result)
    curves(args.out)
    timeline(args.out, result)
    architecture(args.out)
    video_review(args.out, args.coverage, result)
