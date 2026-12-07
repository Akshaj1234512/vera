"""Evaluate pause-rule nods on frozen VERA replay windows against a head-pitch proxy."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dyaplex.config import MOTION_FPS, UPPER_JOINTS
from dyaplex.face_data import write_json
from dyaplex.rotations import rotation_6d_to_axis_angle
from speech_ai.artifacts import file_digest
from speech_ai.embodiment import CHANNELS
from speech_ai.human import head_angles

PROMINENCE_DEG = 3.0
MAX_WIDTH_S = 1.2
TOLERANCE_S = 0.5
N_DRAWS = 256


def own_speaking(vad, t):
    active = np.zeros(len(t), dtype=bool)
    for begin, end in vad:
        active |= (t >= begin) & (t < end)
    return active


def reference_track(prepared, fid):
    path = prepared / 'parts' / 'upper' / f'{fid}.npy'
    mask_path = prepared / 'valid' / f'{fid}.npz'
    meta_path = prepared / 'meta' / f'{fid}.json'
    joints = [UPPER_JOINTS.index(joint) for joint in (12, 15)]
    upper = np.load(path, mmap_mode='r', allow_pickle=False)
    with np.load(mask_path, allow_pickle=False) as validity:
        valid = validity['body'].copy()
    if upper.shape != (len(valid), 6 * len(UPPER_JOINTS)):
        raise ValueError(f'{fid}: joint and validity arrays disagree')
    neck_head = upper.reshape(len(valid), len(UPPER_JOINTS), 6)[:, joints].astype(np.float64)
    valid &= np.isfinite(neck_head).all(axis=(1, 2))
    body = np.zeros((len(valid), 21, 3))
    body[np.ix_(valid, [11, 14])] = rotation_6d_to_axis_angle(neck_head[valid])
    pitch = head_angles(body)[:, 1]
    # Detect peaks within contiguous valid tracking spans, with context beyond the
    # frozen windows for reference extraction only. No interpolation across gaps.
    bounds = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    peaks = [lo + find_peaks(-pitch[lo:hi], prominence=PROMINENCE_DEG, width=(1, MAX_WIDTH_S * MOTION_FPS))[0]
             for lo, hi in bounds.reshape(-1, 2)]
    event_s = np.concatenate(peaks) / MOTION_FPS if peaks else np.empty(0)
    vad = json.loads(meta_path.read_text())['vad']
    event_s = event_s[~own_speaking(vad, event_s)]
    return valid, event_s, vad, {str(p.relative_to(prepared)): file_digest(p) for p in (path, mask_path, meta_path)}


def matched_events(predicted, expected, vad, start):
    if not len(predicted) or not len(expected):
        return np.empty(0)
    delta = predicted[:, None] - expected[None]
    within = (np.abs(delta) <= TOLERANCE_S + 1e-9) & ~own_speaking(vad, predicted + start)[:, None]
    # An invalid match costs more than all valid distances combined.
    penalty = 1 + min(delta.shape) * TOLERANCE_S
    row, col = linear_sum_assignment(np.where(within, np.abs(delta), penalty))
    return delta[row[within[row, col]], col[within[row, col]]]


def metrics(matches, predicted, expected):
    return {'matches': int(matches), 'predicted': int(predicted), 'reference': int(expected),
            'precision': matches / predicted if predicted else None,
            'recall': matches / expected if expected else None,
            'f1': 2 * matches / (predicted + expected) if predicted + expected else None}


def evaluate(run, prepared, row, window, rng):
    fid, start = row['agent'], row['start_s']
    seconds = window['seconds']
    if start != window['start_s']:
        raise ValueError(f'{fid}: replay start differs from suite')
    role = run / fid
    valid, refs, vad, hashes = reference_track(prepared, fid)
    expected = refs[(start <= refs) & (refs < start + seconds)] - start
    data = json.loads((role / 'metrics.json').read_text())
    if data['listener'] != 'pause' or data['seconds_source'] != seconds:
        raise ValueError(f'{fid}: expected production pause listener event logs for the same duration')
    hold = data['hold_s']
    with np.load(role / 'control.npz') as control, np.load(role / 'simulation.npz') as simulation:
        t = control['time_s'] - hold
        own = control['own_active']
        q = control['commanded_q'][:, CHANNELS.index('neck_pitch')]
        realized = simulation['realized_q'][:, CHANNELS.index('neck_pitch')]
        end_t = simulation['time_s'] - hold
    in_window = (t >= -1e-8) & (t < seconds - 1e-8)
    source_ix = np.floor((t + start) * MOTION_FPS + 1e-6).astype(int)
    covered = (source_ix >= 0) & (source_ix < len(valid))
    supported = in_window & covered & valid[np.clip(source_ix, 0, len(valid) - 1)]
    rng_domain = t[supported & ~own]
    scored, quiet, event_trace = [], [], []
    for event in data['listener_nods']:
        bottom = event['bottom_s'] - hold
        i = int(np.argmin(np.abs(t - bottom)))
        on_clock = abs(t[i] - bottom) < 1e-6
        j = np.searchsorted(t, event['start_s'] - hold - 1e-8)
        row_trace = {**event, 'bottom_source_s': bottom, 'scored': bool(on_clock and supported[i])}
        if row_trace['scored']:
            scored.append(bottom)
            if not own[i]:
                quiet.append(bottom)
            row_trace.update({'own_audio_active': bool(own[i]),
                              'own_metadata_vad_active': bool(own_speaking(vad, np.array([bottom + start]))[0]),
                              'neck_command_delta_deg': float(np.degrees(q[i] - q[j])),
                              'neck_realized_delta_deg': float(np.degrees(realized[i] - realized[j])),
                              'neck_realized_sample_source_s': float(end_t[i])})
        event_trace.append(row_trace)
    deltas = matched_events(np.asarray(quiet), expected, vad, start)
    random_hits = np.array([len(matched_events(rng.choice(rng_domain, len(scored), replace=False), expected, vad, start))
                            for _ in range(N_DRAWS)])
    return {'pair': row['pair'], 'agent': fid, 'partner': row['partner'], 'window_start_s': start,
            'valid_reference_duration_s': float(supported.sum() / 60), 'input_hashes': hashes,
            'reference_event_s': expected.tolist(), 'pause_event_trace': event_trace,
            'random_eligible_s': float(len(rng_domain) / 60), 'random_match_draws': random_hits.tolist(),
            'matched_offset_s': deltas.tolist(), 'pause': metrics(len(deltas), len(scored), len(expected)),
            'no_reaction': metrics(0, 0, len(expected))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite', type=Path, required=True)
    p.add_argument('--original-prepared', type=Path, required=True)
    p.add_argument('--pause-run', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    run = args.pause_run
    suite_hash = file_digest(args.suite)
    run_meta = json.loads((run / 'aggregate.json').read_text())
    if run_meta['suite_sha256'] != suite_hash:
        raise ValueError('Pause run must use the selected frozen suite')
    rng = np.random.default_rng(0)
    rows = json.loads((run / 'per-role.json').read_text())
    pairs = {row['pair']: row for row in json.loads(args.suite.read_text())['pairs']}
    out = [evaluate(run, args.original_prepared, row, pairs[row['pair']]['windows'][0]
                    if pairs[row['pair']]['split'] == 'test' else {'start_s': 15, 'seconds': 12}, rng) for row in rows]
    if not out:
        raise ValueError('No replay roles to evaluate')
    measures = [x['pause'] for x in out]
    counts = {k: sum(x[k] for x in measures) for k in ('matches', 'predicted', 'reference')}
    random_matches = np.sum([row['random_match_draws'] for row in out], axis=0)
    random_scores = [metrics(int(n), counts['predicted'], counts['reference']) for n in random_matches]
    random_aggregate = {}
    for name in ('precision', 'recall', 'f1'):
        values = [x[name] for x in random_scores if x[name] is not None]
        random_aggregate[name] = ({'mean': float(np.mean(values)), 'draw_p025_p975': np.quantile(values, [.025, .975]).tolist()}
                                  if values else None)
    write_json(args.out, {'suite_sha256': suite_hash, 'input_mode': 'A2F_duplex_recording_replay',
                         'provider': run_meta['provider'], 'paced': run_meta['paced'],
                         'label_source': 'automated SMPL-H local neck x head pitch dips during metadata own-voice silence',
                         'label_parameters': {'min_prominence_deg': PROMINENCE_DEG, 'max_width_s': MAX_WIDTH_S,
                                              'matching_tolerance_s': TOLERANCE_S},
                         'random': {'seed': 0, 'draws': N_DRAWS, 'domain': 'valid 60 Hz ticks without admitted robot playback',
                                    'uses_per_role_pause_event_count': True, **random_aggregate},
                         'pause': metrics(counts['matches'], counts['predicted'], counts['reference']),
                         'no_reaction': metrics(0, 0, counts['reference']), 'roles': out})


if __name__ == '__main__':
    main()
