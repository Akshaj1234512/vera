"""Measure reconstructed geometry and real MuJoCo playback across the Phase 3 pilot."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .flame import Flame
from .physical import LIP, BROW, LID, LID_LOWER, PhysicalAdaptor, read_shapes
from .pose_preview import EYES, NECK, UNILS_TO_KIAN as C, pose_targets, read_pair, save_pair
from .rig_geometry import RigSurface
from ..real_motion.manifest import load_manifest
from ..simulator.demo import eye_covered, robot_contacts
from ..simulator.motion import Motion, load_head
from ..simulator.playback import advance, start


PHASE2 = Path("data/faceplex/phase2")
OUTPUT = Path("data/faceplex/phase3/verification")
REGIONS = {"lip": slice(0, 8), "brow": slice(8, 14), "lid": slice(14, 18),
           "cheek": slice(18, 20), "nose": slice(20, 24), "chin": slice(24, 25)}


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def best_delay(wanted, measured, dt, max_lag):
    offsets = np.arange(-max_lag, max_lag + 1)
    scores = []
    for lag in offsets:
        a = wanted[max(0, -lag):len(wanted) - max(0, lag)]
        b = measured[max(0, lag):len(wanted) - max(0, -lag)]
        scores.append(float(np.corrcoef(a, b)[0, 1]) if np.std(a) * np.std(b) > 1e-12 else -1)
    best = int(np.argmax(scores))
    return dict(delay_ms=float(offsets[best] * dt * 1000), correlation=scores[best])


def regress_geometry(adapter, frames, shape, targets, stride):
    ids = np.arange(0, len(frames), stride)
    decoded = adapter.flame.decode(np.vstack((np.zeros((1, 108)), frames[ids])), shape, global_pose=False)
    landmarks = adapter.flame.landmarks(decoded)[:, [*LIP, *BROW, *LID]]
    ref = np.concatenate((landmarks, decoded[:, adapter.extra_flame_ids]), axis=1) @ C.T
    desired = (ref[1:] - ref[:1]) * adapter.scale
    h = adapter.head
    rig = RigSurface(h)
    labels = {"neutral": (), "jaw_only": ["jaw"], "full": ["jaw", *adapter.expression_names]}
    result = {}
    for label, names in labels.items():
        qaddr = [h.jnt_qadr[n] for n in names]
        aid = [h.act_id[n] for n in names]
        evaluated = []
        for row in targets[ids]:
            rig.data.qpos[:] = h.model.key_qpos[0]
            rig.data.qpos[qaddr] = row[aid]
            evaluated.append(rig.points()[0][adapter.robot_ids] - adapter.neutral)
        actual = np.asarray(evaluated)
        error = actual - desired
        scores = {key: 1000 * rms(np.linalg.norm(error[:, sl], axis=2)) for key, sl in REGIONS.items()}
        opening = lambda p: (p[:, :3, 2] - p[:, 3:6, 2]).mean(axis=1)
        scores["outer_aperture_delta_mm"] = 1000 * rms(opening(actual) - opening(desired))
        scores["mouth_width_delta_mm"] = 1000 * rms((actual[:, 7, 1] - actual[:, 6, 1])
                                                     - (desired[:, 7, 1] - desired[:, 6, 1]))
        scores["negative_outer_aperture_frames"] = int((opening(actual + adapter.neutral) < 0).sum())
        result[label] = scores
    return result


def angle_error(a, b):
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), np.sum(a * b, axis=1)))


def distribution(x):
    return dict(rms=rms(x), p95=float(np.percentile(x, 95)), maximum=float(np.max(x)))


def physics(targets, source):
    head = load_head()
    h, data = head.model, head.data
    trajectory = Motion(targets, 25)
    start(head, trajectory)
    qaddrs = [head.jnt_qadr[n] for n in head.names]
    joints = h.actuator_trnid[:, 0]
    jlo, jhi = h.jnt_range[joints].T
    jtol = np.array([.0005 if head.units[n] == "m" else .01 for n in head.names])
    measured, forces, clocks, contact_frames = [], [], [], []
    for i in range(len(targets)):
        advance(h, data, trajectory, i / 25)
        measured.append(data.qpos[qaddrs].copy())
        forces.append(data.actuator_force.copy())
        clocks.append(data.time)
        if pairs := robot_contacts(h, data):
            contact_frames.append((i, pairs))
    measured, forces = np.asarray(measured), np.asarray(forces)
    difference = np.abs(measured - targets)
    exceed = np.maximum(jlo - measured, measured - jhi)
    force_limit = np.abs(h.actuator_forcerange).max(axis=1)
    warnings = {mujoco.mjtWarning(i).name: int(w.number) for i, w in enumerate(data.warning) if w.number}
    act = {n: dict(mae=float(difference[:, i].mean()), max_error=float(difference[:, i].max()),
                   normalized_p95=float(np.percentile(difference[:, i], 95) / (jhi[i] - jlo[i])),
                   joint_overrun=max(0., float(exceed[:, i].max())), max_force=float(np.abs(forces[:, i]).max()),
                   force_at_limit_frames=int((np.abs(forces[:, i]) >= force_limit[i] - 1e-9).sum()))
           for i, n in enumerate(head.names)}
    j = head.act_id["jaw"]
    neck = [head.act_id[n] for n in NECK]
    eye = [head.act_id[n] for n in EYES]
    head_wanted = Rotation.from_euler("ZYX", targets[:, neck])
    head_measured = Rotation.from_euler("ZYX", measured[:, neck])
    head_native = Rotation.from_matrix(C @ Rotation.from_rotvec(source[:, 100:103]).as_matrix() @ C.T)
    head_cmd_error = (head_native.inv() * head_wanted).magnitude()
    head_servo_error = (head_wanted.inv() * head_measured).magnitude()
    angular = dict(head_clipping_deg=distribution(np.degrees(head_cmd_error)),
                   head_servo_deg=distribution(np.degrees(head_servo_error)))
    for k, side in enumerate("lr"):
        selected = eye[2*k:2*k+2]
        ref = np.column_stack((source[:, 104+2*k:106+2*k], np.zeros(len(source))))
        wanted = Rotation.from_euler("ZY", targets[:, selected]).apply([1, 0, 0])
        actual = Rotation.from_euler("ZY", measured[:, selected]).apply([1, 0, 0])
        native = Rotation.from_rotvec(ref).apply([0, 0, 1]) @ C.T
        angular[f"gaze_{side}_clipping_deg"] = distribution(angle_error(native, wanted))
        angular[f"gaze_{side}_local_servo_deg"] = distribution(angle_error(wanted, actual))
        angular[f"gaze_{side}_world_servo_deg"] = distribution(
            angle_error(head_wanted.apply(wanted), head_measured.apply(actual)))
    return dict(finite=bool(np.isfinite(measured).all() and np.isfinite(forces).all()),
                contacts=contact_frames, warnings=warnings,
                soft_limit_violation_frames=int((exceed > jtol).any(axis=1).sum()),
                drift_ms=float(np.max(np.abs(clocks - np.arange(len(targets)) / 25)) * 1000),
                jaw_lag=best_delay(targets[:, j], measured[:, j], .04, 6), actuators=act, angular=angular)


def servo():
    head = load_head()
    model, data = head.model, head.data
    j = head.act_id["jaw"]
    index = head.jnt_qadr["jaw"]
    dt = model.opt.timestep
    report = {}
    for amplitude in (.1, .2, .35):
        mujoco.mj_resetDataKeyframe(model, data, 0)
        data.ctrl[j] = amplitude
        q = []
        for _ in range(200):
            mujoco.mj_step(model, data)
            q.append(data.qpos[index])
        pct = lambda f: float((np.flatnonzero(np.array(q) >= f * amplitude)[0] + 1) * dt * 1000)
        report[f"step_{amplitude}"] = dict(t50_ms=pct(.5), t90_ms=pct(.9))
        opened = float(data.qpos[index])
        data.ctrl[j] = 0
        closing = []
        for _ in range(200):
            mujoco.mj_step(model, data)
            closing.append(data.qpos[index])
        close_time = lambda f: float((np.flatnonzero(np.array(closing) <= (1-f) * opened)[0] + 1) * dt * 1000)
        report[f"step_{amplitude}"].update(close_t50_ms=close_time(.5), close_t90_ms=close_time(.9))
    for hz in (1., 2., 4.):
        mujoco.mj_resetDataKeyframe(model, data, 0)
        t = np.arange(1500) * dt
        target = .16 - .12 * np.cos(2 * np.pi * hz * t)
        q = []
        for value in target:
            data.ctrl[j] = value
            mujoco.mj_step(model, data)
            q.append(data.qpos[index])
        report[f"sine_{hz}_hz"] = dict(**best_delay(target[500:], np.array(q)[500:], dt, int(.12 / dt)),
                                       rmse_rad=rms(np.array(q)[500:] - target[500:]))
    return report


def controlled_expressions(adapter):
    """Use frozen FLAME landmark derivatives to make independent, signed geometry probes."""
    x = np.zeros((101, 108))
    x[1:, :100] = np.eye(100)
    mesh = adapter.flame.decode(x, global_pose=False)
    lmk = adapter.flame.landmarks(mesh) @ C.T
    deltas = lmk[1:] - lmk[:1]
    tests = {
        "smile": ([(48, 2), (54, 2)], [.004, .004]),
        "frown": ([(48, 2), (54, 2)], [-.004, -.004]),
        "asymmetric_smile": ([(48, 2), (54, 2)], [-.001, .004]),
        "brow_raise": ([(19, 2), (24, 2)], [.003, .003]),
        "blink": ([(37, 2), (38, 2), (43, 2), (44, 2)], [-.007] * 4),
        "squint": ([(37, 2), (38, 2), (43, 2), (44, 2)], [-.003] * 4),
        "upper_lip_raise": ([(50, 2), (51, 2), (52, 2)], [.003] * 3),
        "combined": ([(48, 2), (54, 2), (19, 2), (24, 2), (51, 2)], [.003, .002, .002, -.001, .003]),
    }
    output = {}
    h = adapter.head
    rig = RigSurface(h)
    ordered = [*LIP, *BROW, *LID]
    for name, (features, magnitude) in tests.items():
        design = np.vstack([deltas[:, idx, axis] for idx, axis in features])
        frame = np.zeros((1, 108))
        frame[0, :100] = np.linalg.lstsq(np.vstack((design, .00025 * np.eye(100))),
                                         np.r_[magnitude, np.zeros(100)], rcond=None)[0]
        if name == "combined":
            frame[0, 103] = .12
        q = adapter.adapt(frame)[0]
        ids = [ordered.index(i) for i, _ in features]
        axes = [a for _, a in features]
        result = adapter.flame.landmarks(adapter.flame.decode(frame, global_pose=False))[0] @ C.T
        for actuator in ["jaw", *adapter.expression_names]:
            rig.data.qpos[h.jnt_qadr[actuator]] = q[h.act_id[actuator]]
        measured = rig.points()[0][adapter.robot_ids] - adapter.neutral
        output[name] = dict(target_mm=((result - lmk[0])[[i for i, _ in features], axes] * adapter.scale * 1000).tolist(),
                            realized_mm=(measured[ids, axes] * 1000).tolist(),
                            lids_rad=[float(q[h.act_id[n]]) for n in ("eyelid_l", "eyelid_r")])
    # Target closure of the actual upper/lower gaps, rather than translating only the upper lid.
    eyelid = deltas[:, LID, 2] - deltas[:, LID_LOWER, 2]
    rest = lmk[0, LID, 2] - lmk[0, LID_LOWER, 2]
    probe = np.zeros((1, 108))
    probe[0, :100] = np.linalg.lstsq(eyelid.T, -1.1 * rest, rcond=None)[0]
    command = adapter.adapt(probe)[0]
    probe_mesh = adapter.flame.landmarks(adapter.flame.decode(probe))[0] @ C.T
    measured_gap = probe_mesh[list(LID), 2] - probe_mesh[list(LID_LOWER), 2]
    for n in h.names:
        rig.data.qpos[h.jnt_qadr[n]] = command[h.act_id[n]]
    rig.points()
    output["complete_blink"] = dict(reference_gap_over_neutral=(measured_gap / rest).tolist(),
                                    lids_rad=[float(command[h.act_id[n]]) for n in ("eyelid_l", "eyelid_r")],
                                    eye_covered=[bool(eye_covered(h.model, rig.data, side)) for side in "lr"])
    cheeks = mesh[:, adapter.extra_flame_ids[:2]] @ C.T
    change = cheeks[1:, :, 2] - cheeks[:1, :, 2]
    probe[0, :100] = np.linalg.lstsq(np.vstack((change.T, .00025 * np.eye(100))),
                                    np.r_[.004, .004, np.zeros(100)], rcond=None)[0]
    command = adapter.adapt(probe)[0]
    for n in h.names:
        rig.data.qpos[h.jnt_qadr[n]] = command[h.act_id[n]]
    displacement = rig.points()[0][adapter.robot_ids[18:20]] - adapter.neutral[18:20]
    output["cheek_raise"] = dict(realized_mm=(displacement[:, 2] * 1000).tolist())
    return output


def main():
    parse = argparse.ArgumentParser(description=__doc__)
    parse.add_argument("--root", type=Path, default=PHASE2)
    parse.add_argument("--manifest", type=Path, default=Path("faceplex/real_motion/pilot.json"))
    parse.add_argument("--output", type=Path, default=OUTPUT)
    args = parse.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    f = Flame()
    h = load_head()
    adapter = PhysicalAdaptor(f, h)
    design = ((adapter.response * adapter.weights) * adapter.travel[:, None, None]).reshape(19, -1).T
    singular = np.linalg.svd(design, compute_uv=False)
    q_checks = []
    per_pair = {}
    for pair in load_manifest(args.manifest):
        source = args.root / "prepared" / pair["split"] / (pair["id"] + ".npz")
        motion, audio, keys = read_pair(source)
        shaped = read_shapes(keys, args.root / "raw/records")
        pair_targets, rows = [], []
        for key, frames, shape in zip(keys, motion, shaped):
            target = adapter.adapt(frames, shape)
            q_checks.append(dict(key=key, finite=bool(np.isfinite(target).all()),
                                 shape=target.shape == (len(frames), len(h.names)),
                                 bounded=bool((target >= h.model.actuator_ctrlrange[:, 0] - 1e-12).all()
                                              and (target <= h.model.actuator_ctrlrange[:, 1] + 1e-12).all())))
            pair_targets.append(target)
            limits = np.isclose(target, h.model.actuator_ctrlrange[:, 0], atol=1e-8) | np.isclose(
                target, h.model.actuator_ctrlrange[:, 1], atol=1e-8)
            rows.append(dict(key=key, frames=len(frames), geometry=regress_geometry(adapter, frames, shape, target, 20),
                             physics=physics(target, frames), saturation_frames=dict(zip(h.names, limits.sum(axis=0).tolist()))))
        save_pair(args.output / "pilot-targets" / pair["id"], h, pair_targets, audio)
        per_pair[pair["id"]] = rows
        print(pair["id"], "completed", flush=True)

    # Time warm inference separately from initialization and rendering.
    latency = []
    for _ in range(20):
        before = perf_counter()
        adapter.adapt(np.zeros((1, 108)))
        latency.append(1000 * (perf_counter() - before))
    impossible = np.zeros((2, 108))
    impossible[:, 101] = [np.pi - 1e-3, np.pi + 1e-3]
    extreme_yaw_delta = abs(np.diff(pose_targets(impossible, h)[:, h.act_id["neck_yaw"]])[0])
    result = dict(results=per_pair, input_checks=q_checks, servo=servo(), synthetic=controlled_expressions(adapter),
                  unreachable_yaw_branch_jump_rad=float(extreme_yaw_delta),
                  conditioning=dict(rank=int(np.linalg.matrix_rank(design)), singular_values=singular.tolist()),
                  single_frame_ms=dict(median=float(np.median(latency)), p95=float(np.percentile(latency, 95))))
    (args.output / "pilot.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    physical = [track["physics"] for pair in per_pair.values() for track in pair]
    if (not all(r["finite"] and r["shape"] and r["bounded"] for r in q_checks)
            or not all(r["finite"] and not r["contacts"] and not r["warnings"]
                       and not r["soft_limit_violation_frames"] for r in physical)):
        raise SystemExit("One or more trajectory or physical validity checks failed. See pilot.json.")


if __name__ == "__main__":
    main()
