"""Render the Phase 8 comparisons on the existing calibrated Kian rig."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import sources
from .train import ROOT
from ..adaptor.pose_preview import pose_targets
from ..adaptor.render_pair import ffmpeg
from ..semreact.gestures import FPS, TAGS
from ..simulator.motion import Motion, load_head
from ..simulator.playback import record
from ..synthetic.review import PANEL, attach_audio


def plot(root):
    rows = {key: json.loads((root/f"{key}-training.json").read_text()) for key in ("overfit", "flow", "mlp")}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for ax, kind, title in zip(axes, rows, ("Flow overfit", "Flow mixed pilot", "Matched MLP")):
        history = rows[kind]["history"]
        steps = [r["step"] for r in history]
        ax.plot(steps[1:], [r["training_loss_since_last"] for r in history[1:]], color="#1f6897",
                label="Batch objective")
        ax.plot(steps, [r["evaluation_loss"] for r in history], color="#ae5c2c",
                label=("Fixed crops" if kind == "overfit" else "Held-out crops"))
        if kind == "overfit":
            ax.plot(steps, [r["evaluation_clean_mse"] for r in history], color="#47754b",
                    label="Clean-motion MSE")
        ax.set(xlabel="Optimizer step", title=title, ylabel="Normalized MSE")
        ax.grid(alpha=.25)
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(root/"training-loss.png", dpi=160)
    plt.close(fig)


def diagram(root):
    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    ax.set(xlim=(0, 12), ylim=(0, 5.1))
    ax.axis("off")
    color = "#0d374a"

    def box(x, y, text, face="#e7f0f5"):
        ax.text(x, y, text, ha="center", va="center", color=color, fontsize=10,
                bbox=dict(boxstyle="round,pad=.6", fc=face, ec="#557589", lw=1.0))

    def edge(start, end):
        ax.annotate("", xy=end, xytext=start,
                    arrowprops=dict(arrowstyle="->", shrinkA=0, shrinkB=0, lw=1.3, color="#4d7181"))

    box(1.3, 4.2, "8 noisy motion frames\n108D, 25 Hz")
    box(1.3, 2.8, "8 completed history frames\n100 persona + 100 style")
    box(1.3, 1.35, "Per-frame controls\nReaction, state and phase")
    box(4.0, 2.95, "Shared 108 → 512\nmotion projection")
    box(4.0, 1.0, "4 frozen PersonaPlex states\n4096 → 512 at 12.5 Hz")
    box(6.8, 2.95, "Motion self-attention\nthen joint speech attention\nthen feed-forward\n8 blocks, 8 heads", "#e3eee5")
    box(9.3, 2.95, "Two flow clocks\nHead/eyes and expression/jaw\nFour Euler calls per tick")
    box(10.95, 1.0, "Emit two 108D frames\nand roll the buffers")
    for start, end in (((2.35, 4.17), (3.05, 3.32)), ((2.62, 2.82), (3.08, 2.92)),
                       ((2.24, 1.35), (5.53, 2.62)), ((4.92, 2.95), (5.55, 2.95)),
                       ((5.58, 1.05), (6.13, 2.38)), ((7.88, 2.95), (8.08, 2.95)),
                       ((10.02, 2.52), (10.68, 1.38))):
        edge(start, end)
    ax.set_title("VERA-FacePlex V1 motion generator", loc="left", color=color, fontsize=18, pad=10)
    fig.savefig(root/"motion-generator.png", dpi=150)
    plt.close(fig)


def schedule_plot(root):
    fig, ax = plt.subplots(figsize=(8.5, 4.2), layout="constrained")
    calls = np.arange(5)
    clock = np.minimum(calls, 2) / 8
    for age, color in enumerate(("#bdd9e6", "#77aec7", "#3a86ab", "#145a85")):
        ax.plot(calls, clock + age/4, color=color, marker="o",
                label=f"Head and eyes, pair {4-age}")
    ax.plot(calls, calls/4, color="#a9552b", marker="D",
            label="Expression and jaw, first pair")
    ax.axvspan(2, 4, color="#ece7dd", alpha=.65)
    ax.set(xticks=calls, ylim=(-.04, 1.09), xlabel="Euler calls completed in one 80 ms tick",
           ylabel="Flow time", title="Asymmetric flow times during one rolling step")
    ax.grid(axis="y", color="#d7e0e3")
    ax.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, -.22))
    fig.savefig(root/"asymmetric-schedule.png", dpi=160)
    plt.close(fig)


def timed_caption(filters, captions, x, y):
    for start, end, title in captions:
        if end > start:
            filters.append(f"drawtext=text='{title}':x={x}:y={y}:fontsize=16:fontcolor=white:"
                           f"box=1:boxcolor=0x234a60@0.9:enable='gte(t,{start/FPS:.6f})*lt(t,{end/FPS:.6f})'")


def activity(own, peer):
    mode = np.where(own.astype(bool), 1, np.where(peer.astype(bool), 2, 0))
    edges = np.r_[0, np.flatnonzero(np.diff(mode)) + 1, len(mode)]
    return [(a, b, ("Quiet", "Speaking", "Listening")[mode[a]]) for a, b in zip(edges, edges[1:])]


def video(head, trajectories, audio, names, captions, path, scratch):
    if any(m.shape != (audio.shape[-1]//640, 108) or m[:, :100].any() or m[:, 103].any()
           for m in trajectories):
        raise ValueError("Review paths must share the 25 Hz clock with neutral mouth channels")
    lo, hi = head.model.actuator_ctrlrange.T
    q = [pose_targets(m, head) for m in trajectories]
    if any(not np.isfinite(x).all() or not ((lo <= x) & (x <= hi)).all() for x in q):
        raise ValueError("Invalid calibrated actuator command")
    raw, labeled = scratch/"raw.mp4", scratch/"labeled.mp4"
    record(head, [Motion(x, FPS) for x in q], raw, FPS, PANEL, None)
    filters = [f"drawtext=text='{name}':x={i*PANEL+10}:y=10:fontsize=17:"
               "fontcolor=white:box=1:boxcolor=black@0.75" for i, name in enumerate(names)]
    for i, group in enumerate(captions):
        timed_caption(filters, group, i*PANEL+10, 38)
    ffmpeg("-i", raw, "-an", "-filter_threads", 2, "-vf", ",".join(filters),
           "-c:v", "libx264", "-threads", 4, "-pix_fmt", "yuv420p", labeled)
    info = attach_audio([labeled], audio.T, path, scratch)
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", path, "-f", "null", "-"], check=True)
    return info


def run(root):
    report = json.loads((root/"evaluation.json").read_text())
    tracks, _ = sources()
    out = root/"review"
    out.mkdir(exist_ok=True)
    head = load_head()
    case = next(t for t in tracks if t.split == "test" and t.source == "real")
    partner = next(t for t in tracks if t.session == case.session and t.role != case.role)
    with np.load(root/"tracks"/report["tracks"][case.name], allow_pickle=False) as p:
        poses = [case.motion.masked_fill(~case.valid, 0).numpy(), p["v0"], p["mlp"], p["flow"]]
    real_state = activity(case.labels[:, 1].numpy(), partner.labels[:, 1].numpy())
    synthetic = next(t for t in tracks if t.source == "synthetic")
    with np.load(root/"tracks/synthetic-duplex.npz", allow_pickle=False) as mix:
        syn_pose, syn_own = mix["motion"], mix["active"]
    with np.load(root/"tracks/controlled.npz", allow_pickle=False) as audit:
        sem_id = audit["sem_id"].item()
        gestures, seeds = audit["gestures"], audit["realizations"]
    sem = next(t for t in tracks if t.name == sem_id)
    videos = [
        ("reference-vs-transformer", poses, case.audio,
         ["Masked reference", "Phase 5 V0 MLP", "Matched MLP", "FacePlex V1"], [real_state]),
        ("speaking-listening", syn_pose, synthetic.audio,
         ["FacePlex V1 - left audio", "FacePlex V1 - right audio"],
         [activity(own, peer) for own, peer in zip(syn_own, syn_own[::-1])]),
        ("controlled-reactions", gestures, sem.audio[:, :gestures.shape[1]*640],
         [f"Controlled {tag}" for tag in TAGS],
         [[(0, 26, "Idle"), (26, 76, f"{tag.capitalize()} label"), (76, gestures.shape[1], "Idle")]
          for tag in TAGS]),
        ("same-audio-realizations", seeds, sem.audio[:, :seeds.shape[1]*640],
         [f"Identical conditioning - seed {101+i}" for i in range(len(seeds))], []),
    ]
    media = {}
    with TemporaryDirectory(dir=out) as folder:
        for name, pose, audio, labels, captions in videos:
            media[name] = video(head, pose, audio, labels, captions, out/(name+".mp4"), Path(folder))
            print(name, media[name]["frames"], "frames", flush=True)
    (out/"media.json").write_text(json.dumps(media, indent=2)+"\n")
    plot(root)
    diagram(root)
    schedule_plot(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    run(args.out)
