"""Measure scripted direction tracking from realized Samhita pupil geometry."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speech_ai.embodiment import CHANNELS, GROUPS, SIM_LIMITS, compile_rig, eye_axes


def direction_at(clock, cues):
    result = np.full((len(clock), 2), np.nan)
    for i, sec in enumerate(clock):
        seen = [row for row in cues if row['arrival_s'] <= sec + 1e-9]
        if not seen:
            continue
        row = max(seen, key=lambda x: x['source_s'])
        if row['valid'] and sec - row['source_s'] <= .20 + 1e-9:
            result[i] = row['yaw_rad'], row['pitch_rad']
    return result


def angle_error(axes, angles):
    yaw, pitch = angles.T
    wanted = np.column_stack((np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)))
    return np.degrees(np.arccos(np.clip(np.einsum('tcd,td->tc', axes, wanted), -1., 1.)))


def dwell_mask(clock, values, active):
    starts = np.r_[True, np.any(values[1:] != values[:-1], axis=1)]
    last = np.maximum.accumulate(np.where(starts, clock, 0.))
    return active & (clock - last >= .75 - 1e-8)


def percentiles(values):
    return dict(zip(('p50', 'p95', 'max'), np.percentile(values, [50, 95, 100]).tolist())) if len(values) else None


def reconstruct_axes(measured):
    import mujoco

    model = compile_rig()
    data = mujoco.MjData(model)
    addresses = np.array([model.joint(channel).qposadr[0] for channel in CHANNELS])
    axes = []
    for q in measured:
        data.qpos[addresses] = q
        mujoco.mj_kinematics(model, data)
        axes.append(eye_axes(model, data))
    return np.stack(axes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cues', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--baseline', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    cues = json.loads(args.cues.read_text())['cues']
    with np.load(args.run / 'control.npz') as ctrl, np.load(args.run / 'simulation.npz') as sim:
        nominal = ctrl['time_s']
        clock = ctrl['control_boundary_s'] if 'control_boundary_s' in ctrl.files else nominal
        active, q, realized, axes = ctrl['gaze_active'], ctrl['commanded_q'], sim['realized_q'], sim['eye_axis']
    target = direction_at(clock, cues)
    np.testing.assert_array_equal(active, np.isfinite(target).all(axis=1))
    settled = dwell_mask(clock, target, active)
    world_error = angle_error(axes, target)
    neck_eye = [CHANNELS.index(name) for name in (*GROUPS['neck'], *GROUPS['eyes'])]
    low, high, speed = SIM_LIMITS[:, 1:].astype(float).T
    dt = np.minimum(np.diff(clock), np.diff(nominal))
    assert np.isfinite(q).all() and np.isfinite(axes).all() and np.isfinite(realized).all()
    np.testing.assert_allclose(np.linalg.norm(axes, axis=-1), 1., atol=1e-6)
    position_count = np.count_nonzero((q < low - 1e-7) | (q > high + 1e-7))
    speed_count = np.count_nonzero(np.abs(np.diff(q, axis=0)) > speed * dt[:, None] + 1e-7)
    assert not position_count and not speed_count
    neutral_check = (clock >= 3.30) & (clock < 3.6)
    assert not active[neutral_check].any()
    neutral_error = angle_error(axes[neutral_check], np.zeros((np.count_nonzero(neutral_check), 2)))
    report = {'run': str(args.run), 'source': 'scripted direction; settled intervals start after 0.75 s in the same direction',
              'active_frames': int(active.sum()), 'settled_frames': int(settled.sum()),
              'settled_by_direction': [], 'all_active_angular_error_deg': percentiles(world_error[active]),
              'settled_angular_error_deg': percentiles(world_error[settled]), 'dropout_neutral_error_deg': percentiles(neutral_error),
              'position_violations': int(position_count), 'velocity_violations': int(speed_count)}
    for desired in np.unique(target[settled], axis=0):
        keep = settled & np.all(target == desired, axis=1)
        report['settled_by_direction'].append({'desired_yaw_pitch_deg': np.degrees(desired).tolist(),
                                              'frames': int(keep.sum()), 'angular_error_deg': percentiles(world_error[keep])})
    if args.baseline is not None:
        with np.load(args.baseline / 'control.npz') as base, np.load(args.baseline / 'simulation.npz') as sim:
            np.testing.assert_array_equal(nominal, base['time_s'])
            stable = sorted(set(range(len(CHANNELS))) - set(neck_eye))
            difference = abs(q[:, stable] - base['commanded_q'][:, stable])
            base_axes = reconstruct_axes(sim['realized_q'])
        report['baseline'] = {'source': str(args.baseline), 'max_nongaze_command_difference_native_units': float(difference.max()),
                              'settled_angular_error_deg': percentiles(angle_error(base_axes[settled], target[settled]))}
    with args.out.open('x') as f:
        json.dump(report, f, indent=2)
        f.write('\n')


if __name__ == '__main__':
    main()
