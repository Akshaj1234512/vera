"""Reproduce the Phase 4.5 inspection from frozen Phase 3 geometry and physics traces."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..adaptor.lip_bottleneck import CENTRAL, DATA
from ..adaptor.render_flame import record as record_flame
from ..adaptor.render_lip_bottleneck import set_pose
from ..adaptor.render_lip_review import BLUE, FPS, GREEN, ORANGE, PANEL, RATE, compose, mouth_camera
from ..adaptor.render_pair import ffmpeg
from ..simulator.motion import Motion, load_head
from ..simulator.playback import record


CASES = [
    ("P0120A", 32, 260, 312, "phase2/verification/follow-up", "phase3/verification/integration-val", 0,
     "416:416:290:150", "validation-bilabial"),
    ("P0071", 0, 155, 252, "phase3/lip-closure", "phase3/verification/integration-test", 0,
     "416:416:295:156", "held-out-bilabials"),
]


def read_trace(data, participant):
    return np.load(next((data / "phase3/lip-bottleneck").glob(f"*_{participant}_*.npz")), allow_pickle=False)


def reviews(data, out):
    out.mkdir(parents=True, exist_ok=True)
    audit = json.loads((data / "phase3/lip-closure/source-lip-audit.json").read_text())
    metrics = []
    for excerpt in audit:
        for item in excerpt["frames"]:
            p = excerpt["participant"]
            metrics.append(dict(record=p, **item))
    (out / "native-frame-review.json").write_text(json.dumps(metrics, indent=2) + "\n")

    head = load_head()
    media = {}
    fig, axes = plt.subplots(len(CASES), 1, figsize=(10, 5.8), layout="constrained")
    with TemporaryDirectory(dir=out, prefix=".render-") as folder:
        work = Path(folder)
        for ax, (person, start, a, b, source_dir, mesh_dir, role, crop, name) in zip(axes, CASES):
            source_time = start + a / FPS
            duration = (b - a) / FPS
            with read_trace(data, person) as trace:
                section = slice(a, b)
                audio = trace["audio"][a * (RATE // FPS):b * (RATE // FPS)]
                flame_gap = trace["flame"][section].max(axis=1)
                commanded = trace["current_direct"][section, CENTRAL, 2].max(axis=1)
                physical = trace["current_rim"][section, CENTRAL, 2].max(axis=1)
                pose = trace["current_q"][section]
            events = [(row["source_time_s"] - source_time, row["word"]) for row in metrics
                      if row["record"] == person and row["human"] == "closed"
                      and source_time <= row["source_time_s"] < source_time + duration]
            markers = [(time, time, word) for time, word in events[::2]] if person == "P0071" else [
                (time, time, word) for time, word in events]
            t = np.arange(b-a) / FPS
            ax.plot(t, flame_gap, label="FLAME fit", color="#187957")
            ax.plot(t, commanded, label="Kian kinematic", color="#1983b7", ls="--")
            ax.plot(t, physical, label="Kian physical", color="#bc6600")
            ax.axhline(.5, color="grey", linewidth=.7)
            for x, _, word in markers:
                ax.axvline(x, color="#7652a5", alpha=.7, linewidth=1)
                ax.text(x + .025, .82, word, transform=ax.get_xaxis_transform(), color="#603593")
            twin = ax.twinx()
            blocks = audio.reshape(-1, RATE // FPS)
            twin.fill_between(t, blocks.min(1), blocks.max(1), color="#374151", alpha=.22)
            twin.set_ylabel("Audio amplitude")
            peak = max(.01, float(np.max(np.abs(audio))))
            twin.set_ylim(-peak, peak)
            ax.set(xlabel=f"Clip time (s), source start {source_time:g} s", ylabel="Central gap (mm)",
                   title=f"{person} · {name.replace('-', ' ')}", xlim=(0, duration))
            ax.legend(loc="upper right", ncol=3, fontsize=8)

            human = work / "source.mp4"
            ffmpeg("-ss", str(source_time), "-i", data/source_dir/f"{person}-sparse.mp4", "-t", str(duration),
                   "-an", "-vf", f"crop={crop},fps={FPS}", "-c:v", "libx264", "-threads", 2,
                   "-pix_fmt", "yuv420p", human)
            with np.load(data / mesh_dir / ["flame-a.npz", "flame-b.npz"][role], allow_pickle=False) as mesh:
                archive = dict(mesh)
            archive["vertices"] = archive["vertices"][a:b]
            np.savez(work/"flame.npz", **archive)
            flame_video = work/"flame.mp4"
            record_flame([work/"flame.npz"], flame_video, PANEL, mouth_closeup=True)
            kian = work/"kian.mp4"
            record(head, [Motion(pose, FPS)], kian, FPS, PANEL, None,
                   camera_setup=mouth_camera, advance_pose=set_pose)
            paths = [(human, ["Native video"], 0), (flame_video, ["UniLS-Talk FLAME"], 0),
                     (kian, ["Kian stock physics"], 0)]
            media[name] = compose(
                out/f"{name}.mp4", paths, [labels[0] for _, labels, _ in paths],
                [(flame_gap, "FLAME fit", GREEN), (commanded, "Kian kinematic", BLUE),
                 (physical, "Kian physical", ORANGE)],
                "Central aperture (mm) | Marks show native frames with visibly sealed lips",
                audio, work, markers,
            )
    fig.savefig(out/"aperture-and-audio.png", dpi=150)
    plt.close(fig)
    (out/"media.json").write_text(json.dumps(media, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=DATA/"phase45/review")
    args = parser.parse_args()
    reviews(args.data, args.out)


if __name__ == "__main__":
    main()
