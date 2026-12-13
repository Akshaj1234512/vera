"""Render analytic gestures and the labeled dialogue pilot on Kian's head."""

import argparse
from pathlib import Path
import subprocess
import textwrap
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .dialogues import ROOT
from .gestures import FPS, curve, parameters
from .pack import load_session
from .prepare import read_json, write_json
from ..adaptor.flame import Flame
from ..adaptor.physical import PhysicalAdaptor
from ..adaptor.pose_preview import pose_targets
from ..adaptor.render_pair import ffmpeg
from ..simulator.motion import Motion, load_head
from ..simulator.playback import record
from ..synthetic.review import PANEL, attach_audio


def overlay(path, out, names, sentences, events, scratch, variant_events=None):
    filters = []
    for i, name in enumerate(names):
        caption = scratch/f"panel-{i}.txt"
        caption.write_text(name)
        filters.append(f"drawtext=textfile='{caption}':fontsize=16:x={PANEL*i+9}:y=8:"
                       "fontcolor=white:box=1:boxcolor=black@0.75")
    for i, s in enumerate(sentences):
        if not s["text"]:
            continue
        path_text = scratch/f"sentence-{i}.txt"
        path_text.write_text(s["speaker"].capitalize()+"  "+textwrap.fill(s["text"], width=75))
        a, b = s["start_24k"]/24000, s["end_24k"]/24000
        filters.append(f"drawtext=textfile='{path_text}':fontsize=16:x=10:y=h-64:"
                       f"fontcolor=white:box=1:boxcolor=black@0.8:enable='between(t,{a:.6f},{b:.6f})'")
    sets = [("Reaction", events)] if variant_events is None else [("A", events), ("B", variant_events)]
    for j, (prefix, group) in enumerate(sets):
        for i, e in enumerate(group):
            state = "speaking trigger" if e["expected_own_speech"] else "listening trigger"
            a, b = e["onset_s"], e["end_s"]
            label = scratch/f"reaction-{j}-{i}.txt"
            label.write_text(f"{prefix}  {e['tag'].upper()} {e['intensity']} | {state} | {a:.2f} s")
            filters.append(f"drawtext=textfile='{label}':fontsize=16:x=10:y={34+25*j}:"
                           f"fontcolor=white:box=1:boxcolor=0x254851@0.95:enable='between(t,{a:.6f},{b:.6f})'")
    ffmpeg("-i", path, "-map", "0:v", "-filter_threads", 2, "-vf", ",".join(filters), "-c:v", "libx264",
           "-threads", 4, "-an", "-pix_fmt", "yuv420p", out)


def primitives(out, scratch):
    head = load_head()
    t = np.arange(100)/FPS
    fig, axes = plt.subplots(3, 1, figsize=(8.7, 6.2), sharex=True, layout="constrained")
    paths, audit = [], []
    cases = [("Nod", "pitch"), ("Shake", "yaw"), ("Tilt", "roll")]
    for i, (title, axis) in enumerate(cases):
        composed = []
        for intensity, tempo, gain in ((1, .91, .9), (3, 1.10, 1.1)):
            profile = parameters(title.lower(), intensity, np.random.default_rng(71+i),
                                 dict(tempo=tempo, expressivity=gain, blink_rate=1.))
            angle = curve(t-.48, profile)
            pose = np.zeros((len(t), 108), dtype=np.float32)
            pose[:, 100+profile["axis"]] = angle
            composed.append(pose_targets(pose, head))
            axes[i].plot(t, angle, label=f"Intensity {intensity}", color=("#32728f" if intensity == 1 else "#a35c2b"))
            audit.append(dict(intensity=intensity, **profile))
        paths.append(Motion(np.concatenate(composed), FPS))
        axes[i].set_ylabel(f"{axis} (rad)")
        axes[i].set_title(title, loc="left")
        axes[i].axhline(0, color="#d0d7dc", linewidth=.7)
    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("Time (s)")
    fig.savefig(out/"gesture-profiles.png", dpi=150)
    plt.close(fig)
    write_json(out/"primitive-parameters.json", audit)
    video = scratch/"primitives-silent.mp4"
    record(head, paths, video, FPS, PANEL, None)
    subtitles = [
        dict(text="Intensity 1 · lower expressivity", speaker="demo", start_24k=0, end_24k=95999),
        dict(text="Intensity 3 · higher expressivity", speaker="demo", start_24k=96000, end_24k=192000),
    ]
    overlay(video, out/"gesture-primitives.mp4", [f"{a} ({b})" for a, b in cases], subtitles, [], scratch)


def controls(adaptor, tracks):
    result = [adaptor.adapt(m) for m in tracks]
    lo, hi = adaptor.head.model.actuator_ctrlrange.T
    if any(not np.isfinite(q).all() or (q < lo - 1e-9).any() or (q > hi + 1e-9).any() for q in result):
        raise ValueError("Retargeted controls exceed Kian's limits")
    return result


def render(root, out):
    out.mkdir(parents=True, exist_ok=True)
    index = read_json(root/"pilot.json")
    selected = max(index["samples"], key=lambda s: sum(
        e["matching_frames"] for variant in s["events"] for e in variant))
    head = load_head()
    adaptor = PhysicalAdaptor(Flame(), head)
    all_clips, all_audio = [], []
    info = {}
    with TemporaryDirectory(dir=out, prefix=".review-") as folder:
        work = Path(folder)
        primitives(out, work)
        for row in index["samples"]:
            name = row["id"]
            meta, report, _, audio, _, motion = load_session(root/name)
            q = controls(adaptor, motion["motion"][0])
            render_path = work/"render.mp4"
            record(load_head(), [Motion(track, FPS) for track in q], render_path, FPS, PANEL, None)
            clip = work/f"{name}.mp4"
            overlay(render_path, clip, [f"{name} Avatar - left", "User - right"],
                    meta["sentences"], report["events"][0], work)
            all_clips.append(clip)
            all_audio.append(audio.T)
            if name == selected["id"]:
                base, alternate = controls(adaptor, [motion["base"][0], motion["motion"][1, 0]])
                record(load_head(), [Motion(track, FPS) for track in (base, q[0], alternate)],
                       render_path, FPS, PANEL, None)
                contrast = work/"contrast.mp4"
                overlay(render_path, contrast, ["Original UniLS", "Augmented A", "Augmented B"],
                        meta["sentences"], report["events"][0], work, report["events"][1])
                info["base-vs-augmented"] = {"id": name} | attach_audio(
                    [contrast], audio.T, out/"base-vs-augmented.mp4", work)
        info["semreact-conversations"] = attach_audio(
            all_clips, np.concatenate(all_audio), out/"semreact-conversations.mp4", work)
    for name in ("gesture-primitives", "base-vs-augmented", "semreact-conversations"):
        subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", out/f"{name}.mp4", "-f", "null", "-"], check=True)
    write_json(out/"media.json", info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    render(args.root, args.root/"review")


if __name__ == "__main__":
    main()
