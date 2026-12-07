"""Measure Samhita command use and simulated dynamics on paired 60 Hz traces."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.vera_compare_replays import PHASES, boundary, compare, rows
from speech_ai.artifacts import file_digest
from speech_ai.embodiment import CHANNELS, GROUPS, RIG_PATH, SIM_LIMITS, UNITS

FPS = 60
LOW, HIGH, SPEED = SIM_LIMITS[:, 1:].astype(float).T
SPAN = HIGH - LOW
SCALE = np.array([180 / np.pi if UNITS[name] == 'rad' else 1e3 for name in CHANNELS])
DISPLAY = ['deg' if UNITS[name] == 'rad' else 'mm' for name in CHANNELS]
ARTICULATION = np.array([CHANNELS.index(name) for name in GROUPS['jaw'] + GROUPS['mouth']])


def load(path):
    with np.load(path / 'control.npz') as ctrl, np.load(path / 'simulation.npz') as sim:
        if tuple(ctrl['channels']) != CHANNELS or tuple(sim['channels']) != CHANNELS:
            raise ValueError(f'{path}: unexpected actuator names or order')
        if ctrl['units'].tolist() != [UNITS[name] for name in CHANNELS]:
            raise ValueError(f'{path}: unexpected physical units')
        t = ctrl['time_s']
        q, actual = ctrl['commanded_q'], sim['realized_q']
        aperture = sim['lip_aperture_m']
        own_active = ctrl['own_active']
        if (q.shape != actual.shape or q.shape != (len(t), len(CHANNELS))
                or aperture.shape != t.shape or own_active.shape != t.shape
                or not np.allclose(t, np.arange(len(t)) / FPS, atol=1e-8, rtol=0)
                or not np.allclose(sim['time_s'], t + 1 / FPS, atol=1e-8, rtol=0)
                or not all(np.isfinite(f).all() for f in (t, q, actual, aperture))):
            raise ValueError(f'{path}: invalid command or interval-end simulation trace')
        phase = np.repeat(ctrl['phases'], FPS // 20) if 'phases' in ctrl else None
        if phase is not None and phase.shape != t.shape:
            raise ValueError(f'{path}: invalid phase trace')
        return t, q, actual, aperture, own_active, phase


def masked_difference(x, mask, order):
    """Finite differences use adjacent samples that all belong to the measured phase."""
    if len(mask) <= order:
        return np.diff(x, n=order, axis=0)
    eligible = np.lib.stride_tricks.sliding_window_view(mask, order + 1).all(axis=1)
    return np.diff(x, n=order, axis=0)[eligible] * FPS ** order


def p95(values):
    return np.percentile(np.abs(values), 95, axis=0) if len(values) else None


def phase_metrics(bundles):
    # Concatenate derived samples, never the source trajectories of different recordings.
    active = [(q, a, lip, m) for q, a, lip, m in bundles if m.any()]
    if not active:
        return {'frames': 0, 'channels': {}}
    q, actual, aperture = (np.concatenate([v[i][v[3]] for v in active], axis=0) for i in range(3))
    errors = np.abs(q - actual) * SCALE
    # A neutral sample on a unilateral actuator is rest, not position saturation.
    low_non_neutral = (np.abs(q - LOW) <= 0.01 * SPAN) & (LOW < -0.01 * SPAN)
    high_non_neutral = (np.abs(q - HIGH) <= 0.01 * SPAN) & (HIGH > 0.01 * SPAN)
    d = {series: {order: np.concatenate([masked_difference(v[index], v[3], order) for v in active])
                  for order in (1, 2, 3)} for index, series in enumerate(('command', 'realized', 'lip_aperture'))}
    values = {'tracking_mae': errors.mean(0), 'tracking_p95': p95(errors),
              'command_span_pct': 100 * np.ptp(q, axis=0) / SPAN,
              'realized_span_pct': 100 * np.ptp(actual, axis=0) / SPAN,
              'command_min': q.min(0) * SCALE, 'command_max': q.max(0) * SCALE,
              'realized_min': actual.min(0) * SCALE, 'realized_max': actual.max(0) * SCALE,
              'nonneutral_position_endpoint_pct': 100 * (low_non_neutral | high_non_neutral).mean(0)}
    derivative_names = ('speed', 'acceleration', 'jerk')
    for series in ('command', 'realized'):
        for order, name in enumerate(derivative_names, start=1):
            derivatives = d[series][order]
            p = p95(derivatives)
            values[f'{series}_{name}_p95'] = p * SCALE if p is not None else None
    speed = d['command'][1]
    values['command_within_1pct_of_rate_limit_pct'] = (
        100 * (np.abs(speed) >= 0.99 * SPEED).mean(0) if len(speed) else None)
    return {
        'frames': len(q),
        'finite_difference_sample_counts': {str(i): len(d['command'][i]) for i in (1, 2, 3)},
        'aperture_mm': {key: float(x) for key, x in zip(('min', 'median', 'p95', 'max'),
                                                      np.percentile(aperture * 1000, (0, 50, 95, 100)))},
        'aperture_dynamics_p95': {
            key: float(p * 1e3) if (p := p95(d['lip_aperture'][order])) is not None else None
            for order, key in enumerate(derivative_names, start=1)},
        'channels': {name: {'unit': DISPLAY[i], **{k: float(v[i]) if v is not None else None for k, v in values.items()}}
                     for i, name in enumerate(CHANNELS)},
    }


def masks(t, phase, hold, duration):
    source = (t >= hold - 1e-8) & (t < hold + duration - 1e-8)
    trans = np.zeros(len(phase), dtype=bool)
    for i in np.flatnonzero(phase[1:] != phase[:-1]) + 1:
        trans[max(0, i - 3):i + 3] = True
    return {name: source & (phase == name) for name in PHASES} | {'transition': source & trans}


def tracking_lag(q, actual, mask):
    """Velocity correlation grid. Lag zero still pairs with the end of the command interval."""
    result = {}
    for name in ('jaw_open', 'upper_lip_raise', 'lower_lip_drop'):
        j = CHANNELS.index(name)
        if len(mask) < 14 or not mask.any() or np.ptp(q[mask, j]) < 0.01 * SPAN[j]:
            result[name] = None
            continue
        scores = []
        # Hold the support fixed for lags 0–12, so every score uses the same opportunities.
        keep = np.lib.stride_tricks.sliding_window_view(mask, 14).all(axis=1)
        ix = np.flatnonzero(keep)
        a, b = np.diff(q[:, j]), np.diff(actual[:, j])
        for k in range(13):
            if len(ix) < 30 or np.std(a[ix]) < 1e-10 or np.std(b[ix + k]) < 1e-10:
                continue
            scores.append((float(np.corrcoef(a[ix], b[ix + k])[0, 1]), k))
        if scores:
            score, k = max(scores, key=lambda x: x[0])
            result[name] = {'lag_ms_past_interval_end': 1e3 * k / FPS, 'correlation': score, 'samples': len(ix)}
        else:
            result[name] = None
    return result


def recovery(path):
    t, q, actual, aperture, own, _ = load(path)
    m = json.loads((path / 'metrics.json').read_text())
    tolerance = 0.10
    constrained = boundary(q, t)
    command_times = np.flatnonzero(own)
    data = []
    for time in m['cancellation_times_s']:
        start = int(np.searchsorted(t, time - 1e-9))
        later_playback = command_times[command_times >= start]
        endpoint = min(len(t), start + FPS, later_playback[0] if len(later_playback) else len(t))
        if endpoint - start < 3:
            raise ValueError(f'{path}: no uninterrupted neutral recovery window at {time}')
        entry = {'cancel_s': time, 'evaluated_s': (endpoint - start) / FPS,
                 'prior_command_jaw_deg': float(q[start-1, ARTICULATION[0]] * SCALE[ARTICULATION[0]]),
                 'lip_aperture_before_mm': float(aperture[start-1] * 1000)}
        for name, values, offset in (('command', q, 0), ('realized', actual, 1)):
            targets = np.abs(values[start:endpoint, ARTICULATION]) * SCALE[ARTICULATION]
            # Require three samples in tolerance and no excursion before the window ends.
            stable = np.logical_and.accumulate((targets <= tolerance)[::-1], axis=0)[::-1][:-2]
            neutral_by_channel = {}
            for j, channel in enumerate(ARTICULATION):
                eligible = np.flatnonzero(stable[:, j])
                neutral_by_channel[CHANNELS[channel]] = (
                    float((t[start + eligible[0]] + offset / FPS - time) * 1e3) if len(eligible) else None)
            settled = list(neutral_by_channel.values())
            entry[f'{name}_neutral_by_channel_ms'] = neutral_by_channel
            entry[f'{name}_stable_neutral_ms'] = max(settled) if all(x is not None for x in settled) else None
        data.append(entry)
    return {'trace': str(path), 'bounds': constrained,
            'neutral_tolerance_deg_or_mm': dict.fromkeys((CHANNELS[j] for j in ARTICULATION), tolerance),
            'minimum_consecutive_samples': 3, 'episodes': data}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--candidate', action='append', default=[], metavar='LABEL=PATH')
    p.add_argument('--interrupt', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    suite = rows(args.reference)
    runs = {'a2f-neutral': args.reference}
    for item in args.candidate:
        label, separator, path = item.partition('=')
        if not (label and separator and path) or label in runs:
            p.error(f'Expected a unique label and path, got {item}')
        runs[label] = Path(path)
    output = {'rig_sha256': file_digest(RIG_PATH), 'fps': FPS, 'arms': {},
              'lag_scope': 'signed velocity correlation on contiguous speaking+overlap, excluding holds',
              'transition_scope': 'one 50 ms block before and after a reference controller phase change'}
    for label, root in runs.items():
        matches = compare(args.reference, root)
        paths = {item['agent']: item for item in matches}
        arm = {'path': str(root), 'metadata': json.loads((root / 'aggregate.json').read_text()), 'roles': []}
        group = {name: [] for name in (*PHASES, 'transition')}
        for pair, agent, partner, start in suite:
            t, q, a, lip, _, _ = load(root / agent)
            _, _, _, _, _, phase = load(args.reference / agent)
            m = json.loads((args.reference / agent / 'metrics.json').read_text())
            if phase is None:
                raise ValueError(f'{args.reference / agent}: controller phase trace missing')
            record = {'pair': pair, 'agent': agent, 'partner': partner, 'start_s': start,
                      'admitted_robot_samples_matched': paths[agent]['matching_admitted_own_pcm_samples'],
                      'partner_capture_offset_ms': paths[agent]['partner_capture_offset_ms'],
                      'boundary': boundary(q, t), 'phases': {},
                      'control_sha256': file_digest(root / agent / 'control.npz'),
                      'simulation_sha256': file_digest(root / agent / 'simulation.npz')}
            by_phase = masks(t, phase, m['hold_s'], m['seconds_source'])
            for name, mask in by_phase.items():
                bundle = (q, a, lip, mask)
                record['phases'][name] = phase_metrics([bundle])
                group[name].append(bundle)
            record['active_velocity_tracking_lag'] = tracking_lag(q, a, by_phase['speaking'] | by_phase['overlap'])
            arm['roles'].append(record)
        arm['pooled_phases'] = {name: phase_metrics(items) for name, items in group.items()}
        output['arms'][label] = arm
    if args.interrupt:
        output['interruption'] = recovery(args.interrupt)
    with args.out.open('x') as f:
        json.dump(output, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
