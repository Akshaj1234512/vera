"""Review a public Multiface utterance against UniLS on exactly the same audio."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.linalg import orthogonal_procrustes

from ..adaptor.flame import Flame
from ..adaptor.lip_bottleneck import CENTRAL, Geometry, replay
from ..adaptor.lip_geometry import flame_lip_gap
from ..adaptor.physical import PhysicalAdaptor
from ..adaptor.render_flame import record as record_flame
from ..adaptor.render_lip_bottleneck import set_pose
from ..adaptor.render_lip_review import BLUE, GREEN, ORANGE, PANEL, compose, mouth_camera
from ..simulator.motion import Motion, load_head
from ..simulator.playback import record


# Native points chosen on the tracked inner rims in one open-mouth frame
# (053636), in approximate left, central and right stations. These are probes
# for this native topology and are separate from FLAME landmark correspondence.
NATIVE_UPPER = (3457, 3468, 4921)
NATIVE_LOWER = (3188, 4961, 4957)
# Approximate word spans from independent Whisper tiny.en on the full audio.
EVENTS = ((1.24, 1.60, "small"), (1.60, 2.02, "boy"), (2.02, 2.28, "put"),
          (2.54, 2.84, "worm"))


def load_native(source):
    identity = json.loads((source/"source.json").read_text())
    ids = np.array(identity["excerpt"])
    step = np.diff(ids)
    if len(ids) < 2 or not np.all(step == 3) or ids[0] != identity["first_frame"]:
        raise ValueError("Expected complete Multiface capture cadence")
    entries = [line.split() for line in (source/"topology.obj").read_text().splitlines()]
    obj = np.array([list(map(float, row[1:4])) for row in entries if row[0] == "v"])
    faces = np.array([[int(x.split("/")[0])-1 for x in row[1:]] for row in entries if row[0] == "f"])
    if (obj.shape != (7306, 3) or faces.ndim != 2 or faces.shape[1] != 3 or faces.min() != 0
            or faces.max() >= len(obj)):
        raise ValueError("Unexpected public Multiface topology")
    vertices = np.stack([np.fromfile(source/f"{frame:06}.bin", dtype="<f4").reshape(7306, 3)
                         for frame in ids])
    topology_frame = int((source/"topology-frame.txt").read_text().strip())
    subset, = vertices[ids == topology_frame]
    local, world = subset - subset.mean(axis=0, dtype=np.float64), obj - obj.mean(axis=0)
    rotation, _ = orthogonal_procrustes(local, world)
    check_error = float(np.sqrt(np.sum((local@rotation-world)**2, axis=-1).mean()))
    if np.linalg.det(rotation) < 0 or check_error > .01 or not np.isfinite(vertices).all():
        raise ValueError("Native binaries and public OBJ are not the same rigidly posed geometry")
    return vertices, faces, identity, check_error


def clock_sample(x, n):
    times = np.arange(n) * 30 / 25
    low = times.astype(int)
    if low[-1] + 1 >= len(x):
        raise ValueError("Native recording does not cover the requested 25 FPS clock")
    frac = (times-low).astype(x.dtype).reshape((n,)+(1,)*(x.ndim-1))
    return x[low] + frac*(x[low+1]-x[low])


def event_rows(curves):
    rows = []
    for start, end, name in EVENTS:
        # Include the short acoustic closure before a release recognized by ASR.
        a, b = round((start-.12)*25), round(end*25)
        result = {}
        for key, separation in curves.items():
            gap = separation[..., 0]
            samples = a + np.arange(b-a)
            best = samples[np.abs(gap[a:b]).max(axis=1).argmin()]
            near = np.max(np.abs(gap[best])) <= .5
            result[key] = dict(time_s=float(best/25), signed_gaps_mm=gap[best].tolist(),
                               three_station_near_zero=bool(near))
            depth = separation[best, :, 1]
            result[key].update(depth_gaps_mm=depth.tolist(),
                               meets_contact_proxy=bool(near and np.max(np.abs(depth)) <= 2))
        rows.append(dict(word=name, approximate_audio_interval_s=[start, end], search_interval_s=[a/25, b/25],
                         lowest_gap=result))
    return rows


def review(source, out):
    out.mkdir(parents=True, exist_ok=True)
    vertices, faces, info, obj_error = load_native(source)
    with np.load(source/"teacher.npz", allow_pickle=False) as track:
        motion, audio = track["motion"], track["audio"]
    n = len(motion)
    native = clock_sample(vertices, n)
    native_separation = (native[:, NATIVE_UPPER] - native[:, NATIVE_LOWER])[..., [1, 2]]
    flame = Flame()
    verts = flame.decode(motion, global_pose=False)
    landmarks = flame.landmarks(verts)
    flame_gap = 1000*flame_lip_gap(landmarks)
    flame_separation = np.stack([flame_gap, 1000*(landmarks[:, [61, 62, 63], 2] -
                                                 landmarks[:, [67, 66, 65], 2])], axis=-1)
    time = np.arange(n)/25
    audible = (time >= 1.10) & (time < 3.75)
    head = load_head()
    adaptor = PhysicalAdaptor(flame, head)
    simulation = replay(head, Geometry(head, adaptor.robot_ids[[*range(8), 24]]), adaptor.adapt(motion))
    kian_separation = simulation["rim"][:, CENTRAL][:, :, [2, 0]]
    subjects = {"native": native_separation, "UniLS": flame_separation, "Kian": kian_separation}
    traces = {key: s[:, 1, 0] for key, s in subjects.items()}
    results = dict(source={k: v for k, v in info.items() if k != "excerpt"}, frame_id_step=3,
                   obj_binary_rigid_rms_mm=obj_error, source_clock_s=len(vertices)/30,
                   reviewed_s=n/25, native_station_pairs=[list(x) for x in zip(NATIVE_UPPER, NATIVE_LOWER)],
                   native_topology_transfer="No validated Multiface-to-FLAME vertex correspondence",
                   comparison_window_s=[1.10, 3.75], approaches={
                       k: dict(central_gap_min_mm=float(traces[k][audible].min()),
                               central_gap_max_mm=float(traces[k][audible].max()),
                               spatial_closure_proxy_frames=int(((abs(v[..., 0]) <= .5).all(1) &
                                                                 (abs(v[..., 1]) <= 2).all(1) & audible).sum()),
                               band_frames=int(audible.sum())) for k, v in subjects.items()},
                   native_unils_zero_lag_central_r=float(np.corrcoef(traces["native"][audible], traces["UniLS"][audible])[0, 1]),
                   word_diagnostics=event_rows(subjects), kian_contacts=int(simulation["contact_frames"]),
                   kian_warnings=simulation["warnings"])
    with TemporaryDirectory(dir=out) as temp:
        work = Path(temp)
        np.savez(work/"native.npz", vertices=native*.001, faces=faces, fps=25)
        np.savez(work/"unils.npz", vertices=verts, faces=flame.faces, fps=25)
        meshes, rig = work/"meshes.mp4", work/"kian.mp4"
        record_flame([work/"native.npz", work/"unils.npz"], meshes, PANEL, mouth_closeup=True)
        record(head, [Motion(simulation["q"], 25)], rig, 25, PANEL, None,
               camera_setup=mouth_camera, advance_pose=set_pose)
        labels = ["Multiface tracked mesh", "Pretrained UniLS FLAME", "Kian with UniLS"]
        curves = [(np.maximum(traces[k], 0), k, color) for k, color in zip(subjects, (GREEN, BLUE, ORANGE))]
        results["media"] = compose(out/"multiface-vs-unils-vs-kian.mp4",
                                   [(meshes, labels[:2], 0), (rig, labels[2:], 0)], labels, curves,
                                   "Multiface single-speaker utterance | Positive central gap (mm)", audio, work, EVENTS)
    np.savez_compressed(out/"multiface-traces.npz", time=time, audio=audio, **traces)
    (out/"multiface-review.json").write_text(json.dumps(results, indent=2)+"\n")
    print(json.dumps({k: v for k, v in results.items() if k != "word_diagnostics"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    review(args.source, args.out)
