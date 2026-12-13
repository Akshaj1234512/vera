"""Compare fitted and pretrained UniLS speech motion on the same native frame labels."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..adaptor.flame import Flame
from ..adaptor.lip_bottleneck import Geometry, replay
from ..adaptor.lip_geometry import CENTRAL, flame_lip_gap
from ..adaptor.physical import PhysicalAdaptor, read_shapes
from ..adaptor.render_lip_bottleneck import set_pose
from ..adaptor.render_lip_review import BLUE, FPS, GREEN, ORANGE, PANEL, RATE, compose, mouth_camera
from ..adaptor.render_pair import ffmpeg
from ..adaptor.verify_lip_closure import GAP, closed
from ..simulator.motion import Motion, load_head
from ..simulator.playback import record
from ..speech_features.extract import DATA, digest
from .review import CASES, read_trace


def find_record(root, participant):
    for path in root.glob("*/*.npz"):
        with np.load(path, allow_pickle=False) as pair:
            if f"_{participant}_" in pair["record_keys"][0]:
                return path
    raise FileNotFoundError(f"Missing prepared track for {participant} under {root}")


def compare(data, teacher, out):
    out.mkdir(parents=True, exist_ok=True)
    head, flame = load_head(), Flame(data/"models/flame2020")
    adaptor = PhysicalAdaptor(flame, head)
    geometry = Geometry(head, adaptor.robot_ids[[*range(8), 24]])
    native = json.loads((data/"phase3/lip-closure/source-lip-audit.json").read_text())
    trials = []
    with TemporaryDirectory(dir=out, prefix=".teacher-") as folder:
        work = Path(folder)
        for participant, start, a, b, source_dir, _, _, crop, name in CASES:
            source_roots = data/"phase2", data/"phase3/verification/raw-integration"
            source_root = source_roots[0 if participant == "P0120A" else 1]
            source = find_record(source_root/"prepared", participant)
            with np.load(source, allow_pickle=False) as pair:
                motion, audio, speaking = (pair[k][0] for k in ("motion", "audio", "speaking"))
                key = pair["record_keys"][0].item()
            shape, = read_shapes([key], source_root/"raw/records")
            with np.load(teacher/f"{source.stem}.npz", allow_pickle=False) as candidate:
                identity = json.loads(candidate["identity"].item())
                if identity["source_sha256"] != digest(source) or identity["record"] != key:
                    raise ValueError("Teacher audio timeline or participant does not match the frozen trace")
                motions = [motion, candidate["raw_motion"], candidate["preview_motion"]]
            assert all(x.shape == (400, 108) and np.isfinite(x).all() for x in motions)
            gaps = [flame_lip_gap(flame.landmarks(flame.decode(x, shape, global_pose=False))) * 1000
                    for x in motions]
            command = adaptor.adapt(motions[-1], shape)
            lo, hi = head.model.actuator_ctrlrange.T
            assert np.isfinite(command).all() and (lo - 1e-10 <= command).all() and (command <= hi + 1e-10).all()
            response = replay(head, geometry, command)
            assert not response["warnings"] and not response["contact_frames"]
            with read_trace(data, participant) as saved:
                np.testing.assert_array_equal(audio, saved["audio"])
                np.testing.assert_allclose(gaps[0], saved["flame"], rtol=0, atol=5e-5)
                fitted_rim = saved["current_rim"][:, CENTRAL]
                poses = [saved["current_q"][a:b], response["q"][a:b]]
            generated_rim = response["rim"][:, CENTRAL]
            widest = np.stack(gaps).max(-1)
            rows = []
            for excerpt in native:
                if excerpt["participant"] != participant:
                    continue
                for event in excerpt["frames"]:
                    n = round((event["prepared_time_s"] - start) * FPS)
                    rows.append(dict(
                        time_s=event["source_time_s"], frame=n, event=event["word"], human=event["human"],
                        source_gap_mm=widest[:, n].tolist(),
                        source_all_three_within_tolerance=(np.max(np.abs(np.stack(gaps)[:, n]), axis=1) <= GAP).tolist(),
                        kian_gap_mm=[float(rim[n, :, 2].max()) for rim in (fitted_rim, generated_rim)],
                        kian_closed=[bool(closed(rim[n])) for rim in (fitted_rim, generated_rim)],
                    ))
            t0, duration = start + a / FPS, (b-a) / FPS
            markers = []
            for row in rows:
                start_mark = row["time_s"] - t0
                if row["human"] == "closed" and not any(row["event"] == m[2] for m in markers):
                    markers.append((start_mark, start_mark, row["event"]))
            rig_video = work/"rig.mp4"
            record(head, [Motion(q, FPS) for q in poses], rig_video, FPS, PANEL, None,
                   camera_setup=mouth_camera, advance_pose=set_pose)
            human = work/"human.mp4"
            ffmpeg("-ss", str(t0), "-i", data/source_dir/f"{participant}-sparse.mp4", "-t", str(duration),
                   "-an", "-vf", f"crop={crop},fps={FPS}", "-c:v", "libx264", "-threads", 2,
                   "-pix_fmt", "yuv420p", human)
            labels = ["Native video", "Kian - UniLS-Talk fit", "Kian - pretrained UniLS"]
            curves = [(widest[0, a:b], "Fit FLAME", GREEN), (widest[2, a:b], "UniLS FLAME", BLUE),
                      (fitted_rim[a:b, :, 2].max(1), "Kian with fit", ORANGE),
                      (generated_rim[a:b, :, 2].max(1), "Kian with UniLS", "#f0a7df")]
            media = compose(out/f"teacher-{name}.mp4", [(human, labels[:1], 0), (rig_video, labels[1:], 0)],
                            labels, curves, "Same recorded audio | Central aperture (mm)",
                            audio[a*(RATE//FPS):b*(RATE//FPS)], work, markers)
            trials.append(dict(participant=participant, identity=identity, frames=rows, media=media,
                               speech_frames=int(speaking.sum()), motion_clock_error_ms=response["clock_error_ms"],
                               small_gap_speech_frames=(widest[:, speaking] <= GAP).sum(-1).tolist(),
                               mean_speech_gap_mm=widest[:, speaking].mean(-1).tolist()))
    report = dict(source_order=["UniLS-Talk fit", "UniLS raw", "UniLS preview"], samples=trials)
    (out/"teacher-comparison.json").write_text(json.dumps(report, indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--teacher", type=Path, default=DATA/"phase45/teacher")
    parser.add_argument("--out", type=Path, default=DATA/"phase45/review")
    args = parser.parse_args()
    compare(args.data, args.teacher, args.out)


if __name__ == "__main__":
    main()
