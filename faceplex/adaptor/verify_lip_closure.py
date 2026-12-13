"""Compare Phase 3 lip aperture against FLAME using actual Kian skin and playback."""

import argparse
import json
from pathlib import Path
import subprocess

import mujoco
import numpy as np

from .flame import Flame
from .lip_geometry import CENTRAL, CLOSED_GAP_M, LIP_SLIDES, LipRim, SIDE_STATIONS, flame_lip_gap
from .physical import PhysicalAdaptor, read_shapes
from .pose_preview import read_pair
from .rig_geometry import RigSurface
from .verify_pilot import best_delay, regress_geometry
from ..real_motion.verify_source import correlate
from ..simulator.demo import robot_contacts
from ..simulator.motion import Motion, load_head
from ..simulator.playback import advance, start


DATA = Path("data/faceplex")
FPS = 25
GAP = CLOSED_GAP_M * 1000
# Times are inspected 30 Hz source frames. Word labels come from the Meta
# transcript, while the visual states are assessed against the native video.
SOURCE_FRAMES = (
    ("P0120A", 43., ((43.033333, "month /m/", "closed"), (43.2, "month vowel", "open"))),
    ("P0320A", 45.55, ((45.8, "my", "slight opening"), (45.966667, "membership", "slight opening"),
                       (46.133333, "membership", "slight opening"), (46.3, "starting", "open"))),
    ("P0045", 236.4, ((236.5, "Mm /m/", "closed"), (236.8, "smile", "closed"))),
    ("P0071", 6.45, ((6.633333, "put /p/", "closed"), (6.666667, "put /p/", "closed"),
                     (6.733333, "put vowel", "open"))),
    ("P0071", 9.33, ((9.433333, "booked /b/", "closed"), (9.466667, "booked /b/", "closed"),
                     (9.566667, "booked vowel", "open"), (9.8, "smiling while speaking", "open"))),
)


def closed(sep):
    return ((sep[..., 2].max(axis=-1) <= GAP) & (sep[..., 2].min(axis=-1) >= -GAP)
            & (np.abs(sep[..., 0]).max(axis=-1) <= 2))


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return edges.reshape(-1, 2)


def measure(head, rim, controls):
    model, data = head.model, head.data
    pose = Motion(controls, FPS)
    indices = [head.jnt_qadr[name] for name in head.names]
    static = mujoco.MjData(model)
    start(head, pose)
    command, actual, joints = [], [], []
    contacts = 0
    for frame, values in enumerate(controls):
        static.qpos[indices] = values
        mujoco.mj_kinematics(model, static)
        command.append(rim.separation(static))
        advance(model, data, pose, frame / FPS)
        actual.append(rim.separation(data))
        joints.append(data.qpos[indices].copy())
        contacts += bool(robot_contacts(model, data))
    jaw = head.act_id["jaw"]
    report = dict(contact_frames=contacts,
                  warnings={mujoco.mjtWarning(i).name: w.number for i, w in enumerate(data.warning) if w.number},
                  jaw_lag=best_delay(controls[:, jaw], np.asarray(joints)[:, jaw], 1 / FPS, 6),
                  clock_error_ms=float(abs(data.time - (len(controls) - 1) / FPS) * 1000))
    return np.array([command, actual]) * 1000, np.asarray(joints), report


def score(sep, desired, source_closed, active):
    true = closed(sep)
    limited = source_closed & active
    intervals = runs(true)
    source_intervals = runs(source_closed)
    # Only compare overlapping events. Unmatched events are reported through recall.
    offsets = [40 * int(next(item[0] for item in intervals if item[0] < end and item[1] > begin) - begin)
               for begin, end in source_intervals
               if any(item[0] < end and item[1] > begin for item in intervals)]
    aperture = np.maximum(0, sep[:, :, 2])
    below = (sep[:, :, 2] < -GAP).any(axis=1)
    return dict(min_max_gap_mm=float(sep[:, :, 2].max(axis=1).min()),
                worst_station_gap_mm=float(sep[:, :, 2].min()),
                aperture_absolute_error_sum_mm=float(np.abs(aperture - desired).mean(axis=1).sum()),
                at_source_closed_max_gap_sum_mm=float(sep[source_closed, :, 2].max(axis=1).sum()),
                events=len(intervals), closed_frames=int(true.sum()), source_closed_hits=int((true & source_closed).sum()),
                active_source_closed_hits=int((true & limited).sum()),
                closed_with_source_open=int((true & ~source_closed).sum()),
                closure_durations_ms=(40 * np.diff(intervals, axis=1).ravel()).tolist(),
                matched_onset_errors_ms=offsets, seam_overlap_proxy_frames=int(below.sum()),
                seam_overlap_proxy_at_source_closure=int((below & source_closed).sum()))


def actuator_test(head, rim, adaptor, output):
    rate = 1 / head.model.opt.timestep
    j = head.act_id["jaw"]
    lip = [head.act_id[name] for name in LIP_SLIDES]
    base = head.model.key_ctrl[0].copy()
    channels = ("neutral", "jaw_min", "lips_only", "coordinated")
    qposes = np.tile(base, (len(channels), 1))
    qposes[1, j] = head.ctrl_range("jaw")[0]
    qposes[2, lip] = -.0003
    almost_closed = base.copy()
    almost_closed[j] = .025
    qposes[3] = adaptor.lip_contact.apply(almost_closed[None], np.zeros((1, 3)), adaptor.scale)[0]
    results = {}
    for name, pose in zip(channels, qposes):
        q = np.tile(base, (30, 1))
        q[2:] = pose
        sep, _, _ = measure(head, rim, q)
        results[name] = dict(held=sep[:, -1].tolist(), closed=closed(sep[:, -1]).tolist())
    opened = base.copy()
    opened[j] = .15
    durations = (.04, .08, .12, .20, .40)
    targets = np.repeat(opened[None], 184, axis=0)
    targets[:12] = base
    for n, hold in enumerate(durations):
        targets[25 + 32*n:25 + 32*n + round(hold * FPS)] = qposes[3]
    only = targets.copy()
    for n, hold in enumerate(durations):
        only[25 + 32*n:25 + 32*n + round(hold * FPS)] = base
    pulse_duration = np.zeros((2, len(durations)), dtype=int)
    min_gap = np.zeros_like(pulse_duration, dtype=float)
    onset = np.full_like(pulse_duration, -1)
    compared = []
    for i, seq in enumerate((only, targets)):
        sep, _, _ = measure(head, rim, seq)
        compared.append(sep)
        motion = Motion(seq, FPS)
        start(head, motion)
        sampled = []
        for frame in range(round(motion.duration * rate)):
            advance(head.model, head.data, motion, frame / rate)
            sampled.append(rim.separation(head.data) * 1000)
        actual_closed = closed(np.asarray(sampled))
        for n, hold in enumerate(durations):
            first = round((25 + 32*n) / FPS * rate)
            last = round(first + (hold + .16) * rate)
            pulse_duration[i, n] = int(round(actual_closed[first:last].sum() * 1000 / rate))
            min_gap[i, n] = np.asarray(sampled)[first:last, :, 2].max(1).min()
            hits = np.flatnonzero(actual_closed[first:last])
            if len(hits):
                onset[i, n] = round(hits[0] * 1000 / rate)
    results["pulses"] = dict(hold_ms=[round(1000 * s) for s in durations],
                             achieved_closure_duration_ms=pulse_duration.tolist(),
                             min_widest_gap_mm=min_gap.tolist(),
                             onset_after_target_frame_ms=onset.tolist())
    np.savez_compressed(output / "actuator-test.npz", before=only, after=targets, sep=np.array(compared))
    return results


def verify_source_frames(out, sources):
    """Join manually inspected native frames with the nearest prepared geometry."""
    report = []
    for participant, audio_start, frames in SOURCE_FRAMES:
        path = next(p for p in out.glob(f"V*_{participant}_*.npz") if not p.stem.endswith("-baseline"))
        source = next((p for root in sources if (p := root / f"{participant}-sparse.mp4").is_file()), None)
        if source is None:
            report.append({"participant": participant, "unavailable_source": True})
            continue
        start_s = int(path.stem.split("_")[-2])
        command = ["ffmpeg", "-nostdin", "-v", "fatal", "-ss", str(audio_start), "-i", str(source),
                   "-t", "0.6", "-map", "0:a:0", "-ar", "16000", "-ac", "1", "-f", "f32le", "pipe:1"]
        signal = np.frombuffer(subprocess.check_output(command), dtype="<f4")
        first = round((audio_start - start_s) * 16000)
        rows = []
        with np.load(path) as data:
            offset, r = correlate(signal, data["audio"][first-800:first+len(signal)+800])
            aperture = data["sep"][..., 2].max(axis=-1)
            source_gap = data["source"].max(axis=-1)
            for time, word, visible in frames:
                frame = round((time - start_s) * FPS)
                window = np.arange(frame - 2, frame + 3)
                rows.append(dict(source_time_s=time, word=word, human=visible, prepared_time_s=start_s + frame/FPS,
                                 raw_jaw_rad=float(data["motion"][frame, 103]), flame_gap_mm=float(source_gap[frame]),
                                 before_after_command_actual_mm=aperture[:, :, frame].tolist(),
                                 nearby_pts_s=(start_s + window/FPS).tolist(),
                                 nearby_flame_gap_mm=source_gap[window].tolist()))
        report.append(dict(participant=participant, audio_onset_s=audio_start, audio_offset_samples=int(offset-800),
                           audio_correlation=float(r), frames=rows))
    (out / "source-lip-audit.json").write_text(json.dumps(report, indent=2) + "\n")


def verify(pairs, out, raw, baseline_targets):
    out.mkdir(parents=True, exist_ok=True)
    head = load_head()
    flame = Flame()
    adapter = PhysicalAdaptor(flame, head)
    baseline = PhysicalAdaptor(flame, head, preserve_lip_contact=False)
    rim = LipRim(head.model)
    full_rim = LipRim(head.model, SIDE_STATIONS)
    rig = RigSurface(head)
    geometry_error = []
    rng = np.random.default_rng(9208)
    lower, upper = head.model.actuator_ctrlrange.T
    qpos = [head.jnt_qadr[name] for name in head.names]
    for q in rng.uniform(lower, upper, size=(12, len(lower))):
        rig.data.qpos[qpos] = q
        deformed = rig.points()[0]
        geometry_error.append(float(np.max(np.abs(rim.interpolate(deformed[rim.ids]) - rim.points(rig.data)))))
    lip_controls = [head.act_id[n] for n in LIP_SLIDES]
    other = sorted(set(range(len(lower))) - set(adapter.lip_contact.controls))
    report = {"surface_comparison_max_error_um": max(geometry_error) * 1e6,
              "actuators": actuator_test(head, rim, adapter, out), "tracks": []}
    assert report["surface_comparison_max_error_um"] < 1
    assert report["actuators"]["neutral"]["closed"] == [True, True]
    assert report["actuators"]["coordinated"]["closed"] == [True, True]
    for path in pairs:
        motion, audio, keys = read_pair(path)
        with np.load(path, allow_pickle=False) as prepared:
            speaking = prepared["speaking"]
        assert speaking.shape == motion.shape[:2] and speaking.dtype == bool
        shapes = read_shapes(keys, next(directory for directory in raw if (directory / f"{keys[0]}.npz").is_file()))
        for index, (x, shape, key) in enumerate(zip(motion, shapes, keys)):
            before = baseline.adapt(x, shape)
            local = flame.decode(x, shape, global_pose=False)
            lmk = flame.landmarks(local)
            source = flame_lip_gap(lmk)
            after = adapter.adapt(x, shape)
            np.testing.assert_array_equal(before[:, other], after[:, other])
            np.testing.assert_array_equal(before[source.max(1) >= .002], after[source.max(1) >= .002])
            assert (after >= lower).all() and (after <= upper).all() and np.isfinite(after).all()
            expected = baseline_targets / path.stem / f"speaker-{'ab'[index]}.npz"
            if not expected.is_file() and "S1322" in key:
                expected = baseline_targets.parent / "integration-test" / f"speaker-{'ab'[index]}.npz"
            baseline_delta = None
            if expected.is_file():
                original = np.load(expected)["targets"]
                baseline_delta = float(np.abs(original - before).max())
                np.testing.assert_allclose(original, before, atol=2e-5, rtol=0)
            src_closed = source.max(axis=1) <= CLOSED_GAP_M
            active = speaking[index]
            desired = np.maximum(0, source) * (adapter.scale * 1000)
            row = dict(record=key, split=path.parent.name, frames=len(x), source_closed=int(src_closed.sum()),
                       source_closed_active=int((src_closed & active).sum()), baseline_delta=baseline_delta)
            seps = []
            for label, q in (("before", before), ("after", after)):
                full_sep, joints, dynamics = measure(head, full_rim, q)
                sep = full_sep[:, :, CENTRAL]
                seps.append(sep)
                saturation = (np.isclose(q, lower, atol=1e-9) | np.isclose(q, upper, atol=1e-9))[:, lip_controls]
                row[label] = dict(command=score(sep[0], desired, src_closed, active),
                                  actual=score(sep[1], desired, src_closed, active), dynamics=dynamics,
                                  lip_saturated_frames=int(saturation.any(axis=1).sum()),
                                  side_overlap_frames=(full_sep[..., 2].min(axis=2) < -GAP).sum(axis=1).tolist(),
                                  full_rim_source_closed_hits=(closed(full_sep) & src_closed).sum(axis=1).tolist(),
                                  worst_full_rim_gap_mm=full_sep[..., 2].min(axis=(1, 2)).tolist(),
                                  jaw_tracking_mae_rad=float(np.abs(q[:, adapter.jaw_id] - joints[:, adapter.jaw_id]).mean()),
                                  outer_landmark_error_mm=regress_geometry(adapter, x, shape, q, 16)["full"])
            np.savez_compressed(out / f"{key}.npz", before=before, after=after, source=source * 1000,
                                sep=np.array(seps), lmk=lmk, audio=audio[index], motion=x)
            report["tracks"].append(row)
            print(key, row["source_closed"], *(row[k]["actual"]["source_closed_hits"] for k in ("before", "after")),
                  flush=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    for key in ("aperture_absolute_error_sum_mm", "seam_overlap_proxy_frames"):
        assert sum(row["after"]["actual"][key] for row in report["tracks"]) < sum(
            row["before"]["actual"][key] for row in report["tracks"]), key
    assert sum(row["after"]["side_overlap_frames"][0] for row in report["tracks"]) <= (
        sum(row["before"]["side_overlap_frames"][0] for row in report["tracks"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DATA / "phase3/lip-closure")
    parser.add_argument("--source-videos", type=Path, default=DATA / "phase3/lip-closure")
    args = parser.parse_args()
    previous = DATA / "phase3/verification"
    pairs = sorted((DATA / "phase2/prepared").glob("*/*.npz"))
    pairs += sorted((previous / "raw-integration/prepared/test").glob("*.npz"))
    verify(pairs, args.out, [DATA / "phase2/raw/records", previous / "raw-integration/raw/records"],
           previous / "pilot-targets")
    verify_source_frames(args.out, [args.source_videos, DATA / "phase2/verification/follow-up"])


if __name__ == "__main__":
    main()
