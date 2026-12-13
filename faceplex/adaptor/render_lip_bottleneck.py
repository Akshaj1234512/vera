"""Render the frozen human, FLAME, kinematic and physics lip diagnostics."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from .lip_bottleneck import CENTRAL, DATA, OUTPUT, PREVIOUS
from .render_flame import record as record_flame
from .render_lip_review import BLUE, FPS, GREEN, ORANGE, PANEL, compose, mouth_camera
from .render_pair import ffmpeg
from ..simulator.motion import Motion, load_head
from ..simulator.playback import record


def set_pose(model, data, motion, seconds):
    order = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    data.qpos[order] = motion.targets[round(seconds * motion.fps)]
    mujoco.mj_forward(model, data)


def render_all(out):
    head = load_head()
    videos = out / "videos"
    videos.mkdir(exist_ok=True)
    src = next(out.glob("*_P0071_*.npz"))
    with np.load(src) as trace:
        first, last = 155, 252  # S1322 absolute video time 6.20 to 10.08 s.
        participant = trace["audio"][first * 640:last * 640]
        source = trace["flame"][first:last].max(1)
        gap = {k: trace[k][first:last, CENTRAL, 2].max(1) for k in trace.files if
               k.endswith("_rim") or k.endswith("_direct")}
        positions = {k: trace[k][first:last] for k in
                     ("q1", "original_q", "current_q", "bounded_q", "pd2_q", "zoh_q", "causal_q")}
    markers = ((.433, .467, "put /p/"), (3.233, 3.267, "booked /b/"))
    results = {}
    with TemporaryDirectory(dir=out, prefix=".render-") as tmp:
        work = Path(tmp)
        human = work / "human.mp4"
        ffmpeg("-ss", "6.2", "-i", PREVIOUS/"P0071-sparse.mp4", "-t", "3.88", "-an",
               "-vf", f"crop=416:416:295:156,fps={FPS}", "-c:v", "libx264",
               "-threads", 2, "-pix_fmt", "yuv420p", human)
        raw_mesh = DATA/"phase3/verification/integration-test/flame-a.npz"
        with np.load(raw_mesh) as a:
            mesh = dict(a)
        mesh["vertices"] = mesh["vertices"][first:last]
        np.savez(work/"flame.npz", **mesh)
        flame = work/"flame.mp4"
        record_flame([work/"flame.npz"], flame, PANEL, mouth_closeup=True)
        results["human-vs-flame-bilabials"] = compose(
            videos/"human-vs-flame-bilabials.mp4", [(human, ["Original human"], 0), (flame, ["FLAME 2020"], 0)],
            ["Original human", "FLAME 2020"], [(source, "FLAME gap", GREEN)],
            "Human-sealed frames marked below | FLAME aperture (mm)", participant, work, markers)
        specs = [
            ("kinematic-vs-physics-bilabials", ["q1", "current_q"],
             ["Kinematic positioning", "Stock physics"], ["current_direct", "current_rim"],
             "Same requested trajectory | Maximum central aperture (mm)", True),
            ("original-current-bounded-adaptor", ["original_q", "current_q", "bounded_q"],
             ["Original adaptor", "Current adaptor", "Bounded objective"],
             ["original_rim", "current_rim", "bounded_rim"],
             "All panels use stock physics | Maximum central aperture (mm)", False),
            ("jaw-control-experiments-rapid-speech", ["current_q", "pd2_q", "zoh_q", "causal_q"],
             ["Stock physics", "PD2 experiment", "Stock zero-order hold", "Causal feed-forward"],
             ["current_rim", "pd2_rim", "zoh_rim", "causal_rim"],
             "Isolated jaw experiments | Maximum central aperture (mm)", False),
        ]
        for name, keys, names, series, title, show_flame in specs:
            interim = work/"rig.mp4"
            record(head, [Motion(positions[k], FPS) for k in keys], interim, FPS, PANEL, None,
                   camera_setup=mouth_camera, advance_pose=set_pose)
            palette = (BLUE, ORANGE, "#ff9cce", "#c9acff")
            curves = [(gap[k], label, color) for k, label, color in zip(series, names, palette)]
            if show_flame:
                curves.insert(0, (source, "FLAME reference", GREEN))
            results[name] = compose(videos/(name+".mp4"), [(interim, names, 0)], names, curves, title,
                                    participant, work, markers)
        (out/"media.json").write_text(json.dumps(results, indent=2)+"\n")
        for key, info in results.items():
            print(videos/(key+".mp4"), info, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    render_all(parser.parse_args().out)


if __name__ == "__main__":
    main()
