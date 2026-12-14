"""Make private, synchronized VOCASET, FLAME, UniLS and Kian review videos."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import wavfile

from ..adaptor.flame import Flame
from ..adaptor.lip_bottleneck import Geometry, replay
from ..adaptor.lip_geometry import CENTRAL
from ..adaptor.physical import PhysicalAdaptor
from ..adaptor.render_flame import record as record_flame
from ..adaptor.render_pair import ffmpeg
from ..adaptor.verify_media import probe
from ..adaptor.render_lip_bottleneck import set_pose
from ..adaptor.render_lip_review import BLUE, GREEN, ORANGE, PANEL, compose, mouth_camera
from ..simulator.motion import Motion, load_head
from ..simulator.playback import record
from .fit_registered import registered_template
from .vocaset import BILABIALS, FPS, RATE, SOURCE_FPS, clip_path, lip_separation, private_dir
from .vocaset_metrics import closed


def native_detail(flame, work, extracted, output, variant, row, event):
    """Expose a one-frame native closure that the 25 Hz sampling misses."""
    source = clip_path(work, row)/variant
    scan = extracted/"unposedcleaneddata"/row["subject"]/row["sentence"]
    contact = round(event["source_contact_s"]*SOURCE_FPS)
    a = max(0, (contact-13)//3*3)
    with np.load(source/"fit.npz", allow_pickle=False) as fit:
        b = min((len(fit["audio"])*SOURCE_FPS//RATE)//3*3, a+30)
        source_motion = fit["source_motion"][a:b]
        audio = fit["audio"][a*RATE//SOURCE_FPS:b*RATE//SOURCE_FPS]
        fitted = flame.decode(source_motion, fit["identity"])
        source25 = fit["original"][np.arange(a, b)*FPS//SOURCE_FPS]
    native = np.stack([registered_template(scan/f'{row["sentence"]}.{i+1:06}.ply', flame)
                       for i in range(a, b)])
    path = output/"vocaset-bilabial-native-detail.mp4"
    with TemporaryDirectory(dir=output) as tmp:
        workdir = Path(tmp)
        meshes = []
        for i, verts in enumerate((native, fitted, source25)):
            f = workdir/f"{i}.npz"
            np.savez(f, vertices=verts, faces=flame.faces, fps=SOURCE_FPS)
            meshes.append(f)
        raw, pcm = workdir/"native.mp4", workdir/"audio.wav"
        record_flame(meshes, raw, PANEL, mouth_closeup=True)
        wavfile.write(pcm, RATE, np.rint(audio*32767).astype(np.int16))
        labels = ["Native scan 60 FPS", "FLAME fit 60 FPS", "Native resampled to 25 FPS"]
        labels_filter = ",".join(
            f"drawtext=text='{label}':x={j*PANEL+10}:y=10:fontsize=18:fontcolor=white:box=1:boxcolor=black@0.7"
            for j, label in enumerate(labels))
        marked = (contact-a)/30
        stamp = (f"drawtext=text='Native /b/ contact frame':x=12:y=h-32:fontsize=18:fontcolor=yellow:"
                 f"box=1:boxcolor=black@0.7:enable='between(t,{marked-.005:.6f},{marked+.021:.6f})'")
        ffmpeg("-i", raw, "-i", pcm, "-vf", f"setpts=2*PTS,fps=30,{labels_filter},{stamp}",
               "-af", "apad,atempo=0.5", "-t", f"{(b-a)/30:.9f}", "-c:v", "libx264", "-threads", "2",
               "-c:a", "aac", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path)
    return dict(path=path.name, slow_factor=2, media=probe(path, b-a, 30, 1))


def render(work, variant, output, extracted):
    private_dir(output)
    flame, rig = Flame(), load_head()
    adaptor = PhysicalAdaptor(flame, rig)
    geometry = Geometry(rig, adaptor.robot_ids[[*range(8), 24]])
    metrics = json.loads((work/f"metrics-heldout-{variant}.json").read_text())["clips"]
    recordings = {(r["subject"], r["sentence"]): r for r in json.loads((work/"selection.json").read_text())}
    report = []
    for i, subject in enumerate(sorted({row["subject"] for row in metrics}), 1):
        row = max((r for r in metrics if r["subject"] == subject),
                  key=lambda r: sum(event["type"] == "closure" for event in r["events"]))
        source = clip_path(work, row)
        with np.load(source/variant/"fit.npz", allow_pickle=False) as fit:
            audio, original, fitted, pose, identity, native_gap, fitted_gap = (
                fit[k] for k in ("audio", "original", "fitted", "motion", "identity", "source_lips", "fitted_lips"))
        teacher = np.load(source/"teacher.npy", allow_pickle=False)
        unils = flame.decode(teacher, identity, global_pose=False)
        target = adaptor.adapt(pose, identity)
        physics = replay(rig, geometry, target)
        physical_gap = physics["rim"][:, CENTRAL][:, :, [2, 0]]
        kinematic_gap = np.stack([geometry.evaluate(frame)[0][CENTRAL][:, [2, 0]] for frame in target])
        names = ["VOCASET scan", "FLAME 2020 fit", "UniLS on same audio", "Kian with FLAME fit"]
        video_path = output/f"vocaset-speaker-{i:02d}-comparison.mp4"
        curves = [np.maximum(gap[:, 1, 0], 0)
                  for gap in (native_gap, fitted_gap, lip_separation(flame, unils), physical_gap)]
        annotations = recordings[row["subject"], row["sentence"]]["phones"]
        marker = [(a, b, phone) for phone, a, b in annotations if phone in BILABIALS and b-a >= .04]
        with TemporaryDirectory(dir=output) as temp:
            scratch = Path(temp)
            inputs = []
            for name, mesh in zip(("source", "flame", "teacher"), (original, fitted, unils)):
                path = scratch/f"{name}.npz"
                np.savez(path, vertices=mesh, faces=flame.faces, fps=FPS)
                inputs.append(path)
            mesh_path, rig_path = scratch/"meshes.mp4", scratch/"rig.mp4"
            record_flame(inputs, mesh_path, PANEL, mouth_closeup=True)
            record(rig, [Motion(physics["q"], FPS)], rig_path, FPS, PANEL, None,
                   camera_setup=mouth_camera, advance_pose=set_pose)
            media = compose(video_path, [(mesh_path, names[:3], 0), (rig_path, names[3:], 0)], names,
                            list(zip(curves, names, (GREEN, BLUE, "#f0a7df", ORANGE))),
                            "Recorded audio | Positive central aperture (mm)", audio, scratch, marker)
        native_closed = closed(native_gap)
        lo, hi = rig.model.actuator_ctrlrange.T
        report.append(dict(path=video_path.name, subject=subject, sentence=row["sentence"], media=media,
                           target_limits_valid=bool(((target >= lo-1e-9) & (target <= hi+1e-9)).all()),
                           native_close_frames=int(native_closed.sum()),
                           fit_close_frames_on_native_close=int((closed(fitted_gap) & native_closed).sum()),
                           kinematic_close_frames_on_native_close=int((closed(kinematic_gap) & native_closed).sum()),
                           physical_close_frames_on_native_close=int((closed(physical_gap) & native_closed).sum()),
                           physics_warnings=physics["warnings"], physics_contacts=int(physics["contact_frames"])))
        print({k: v for k, v in report[-1].items() if k not in ("subject", "sentence")}, flush=True)
    events = [(row, event) for row in metrics for event in row["events"] if event["type"] == "closure"]
    if events:
        detail = native_detail(flame, work, extracted, output, variant, *events[0])
        report.append(detail)
        print(detail, flush=True)
    (output/"media.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("variant", choices=("uniform", "mouth"))
    p.add_argument("out", type=Path)
    p.add_argument("--extracted", type=Path, required=True)
    cfg = p.parse_args()
    render(cfg.work, cfg.variant, cfg.out, cfg.extracted)
