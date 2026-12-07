"""Evaluate realized Samhita lip motion against the observed-FAU projection."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dyaplex.face_data import FAU, write_json
from speech_ai.artifacts import file_digest
from scripts.vera_compare_replays import PHASES, compare, rows
from scripts.vera_face_suite import correlation, suite_window
from scripts.vera_listener_eval import metrics, own_speaking

FPS = 60
MOTION_FPS = 25
MIN_DISTANCE = 7
MATCH_FRAMES = 6


def suite_roles(suite, split, root, allow_legacy=False):
    groups = [g for g in json.loads(suite.read_text())['pairs'] if g['split'] == split]
    expected = {(g['pair'], agent, partner, suite_window(g)['start_s'])
                for g in groups for agent, partner in g['role_orders']}
    selected = rows(root)
    if not expected or set(selected) != expected:
        raise ValueError(f'{root}: role orders or starts differ from the complete {split} manifest')
    metadata = json.loads((root / 'aggregate.json').read_text())
    fingerprint = metadata.get('suite_sha256')
    if fingerprint != file_digest(suite) and (fingerprint is not None or not allow_legacy):
        raise ValueError(f'{root}: different suite fingerprint')
    duration = {g['pair']: suite_window(g)['seconds'] for g in groups}
    for pair, agent, _, _ in expected:
        if json.loads((root / agent / 'metrics.json').read_text())['seconds_source'] != duration[pair]:
            raise ValueError(f'{root / agent}: playback duration differs from the manifest')
    return selected


def aperture(path, clock):
    with np.load(path / 'simulation.npz') as sim:
        if not np.allclose(sim['time_s'], clock + 1 / FPS):
            raise ValueError(f'{path}: realization must be on the interval-end clock')
        names = list(sim['landmark_names'])
        points = sim['landmarks_m']
        gap = np.linalg.norm(points[:, names.index('upper_lip')] - points[:, names.index('lower_lip')], axis=1)
        gap_mm = 1000 * (gap - gap[0])
        if not np.isfinite(gap_mm).all() or not np.allclose(gap_mm, 1000 * sim['lip_aperture_m'], atol=1e-6):
            raise ValueError(f'{path}: saved lip aperture differs from the physical landmark positions')
        return gap_mm


def projection(path, prepared, key):
    _, agent, partner, start = key
    source = json.loads((path / 'metrics.json').read_text())['source']
    if not source.get('reference_motion_as_input') or source['input_mode'] != 'observed_own_fau_proxy':
        raise ValueError(f'{path}: expected robot pose projected from archived observed face features')
    meta_paths = [prepared / 'meta' / f'{fid}.json' for fid in (agent, partner)]
    tags = [json.loads(meta.read_text()) for meta in meta_paths]
    if tags[0]['stats']['face_source'] != FAU:
        raise ValueError(f'{agent}: observed reference needs the FAU and jaw feature representation')
    valid_path = prepared / 'valid' / f'{agent}.npz'
    with np.load(path / 'control.npz') as c, np.load(valid_path) as v:
        clock, hold, active = c['time_s'], float(c['hold_s']), c['own_active']
        source_s = clock - hold + start
        ix = np.floor(source_s * MOTION_FPS + 1e-6).astype(int)
        mask = v['face']
        valid = ((clock >= hold - 1e-8) & (ix >= 0) & (ix < len(mask)) & c['face_available']
                 & mask[np.clip(ix, 0, len(mask) - 1)])
    own, other = [own_speaking(tag['vad'], source_s) for tag in tags]
    domains = dict(zip(PHASES, (own & ~other & active, own & other & active, ~own & other & ~active,
                               ~own & ~other & ~active)))
    return clock, hold, {name: valid & d for name, d in domains.items()}, aperture(path, clock), {
        file.name: file_digest(file) for file in (*meta_paths, valid_path)}


def peak_matches(reference, candidate):
    if not len(reference) or not len(candidate):
        return np.zeros(0, dtype=int)
    delta = candidate[:, None] - reference[None]
    close = np.abs(delta) <= MATCH_FRAMES
    cost = np.where(close, np.abs(delta), 1 + min(delta.shape) * MATCH_FRAMES)
    row, col = linear_sum_assignment(cost)
    match = close[row, col]
    return delta[row[match], col[match]]


def intervals(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def phase_score(observed, model, valid, prominence, clock, hold, use_events):
    if not valid.any():
        return {'frames': 0}
    consecutive = valid[1:] & valid[:-1]
    result = {'frames': int(valid.sum()), 'aperture_mae_mm': float(np.mean(np.abs(model[valid]-observed[valid]))),
              'aperture_r': correlation(model[valid], observed[valid]),
              'aperture_velocity_mae_mm_s': (float(FPS * np.mean(np.abs(np.diff(model-observed)[consecutive])))
                                              if consecutive.any() else None)}
    if use_events:
        refs, predicted, matched = [], [], []
        for lo, hi in intervals(valid):
            p = lo + find_peaks(observed[lo:hi], prominence=prominence, distance=MIN_DISTANCE)[0]
            q = lo + find_peaks(model[lo:hi], prominence=prominence, distance=MIN_DISTANCE)[0]
            refs.extend(p)
            predicted.extend(q)
            matched.extend(peak_matches(p, q))
        result |= metrics(len(matched), len(predicted), len(refs)) | {
            'reference_peak_source_s': (clock[np.asarray(refs, int)] - hold).tolist(),
            'predicted_peak_source_s': (clock[np.asarray(predicted, int)] - hold).tolist(),
            'matched_offset_ms': (np.asarray(matched) * (1000 / FPS)).tolist()}
    return result


def calibrate(args):
    selected = suite_roles(args.suite, 'val', args.projected)
    spans, fingerprints = {}, {}
    for key in selected:
        path = args.projected / key[1]
        _, _, mask, reference, source = projection(path, args.prepared, key)
        use = mask['speaking'] | mask['overlap']
        if np.count_nonzero(use) < FPS:
            raise ValueError(f'{key[1]}: insufficient projected voice-active calibration')
        spans[key[1]] = float(np.diff(np.percentile(reference[use], (10, 90)))[0])
        fingerprints[key[1]] = source | {name: file_digest(path / name) for name in ('control.npz', 'simulation.npz')}
    write_json(args.out, {'validation_suite_sha256': file_digest(args.suite), 'projection': str(args.projected),
                          'validation_pairs': sorted({key[0] for key in selected}), 'validation_active_spans_mm': spans,
                          'input_fingerprints': fingerprints,
                          'prominence_mm': max(.10, .20 * float(np.median(list(spans.values())))),
                          'prominence_rule': 'max(0.10 mm, 20% of median role p90 minus p10 projected aperture)',
                          'min_peak_separation_frames': MIN_DISTANCE, 'matching_tolerance_frames': MATCH_FRAMES,
                          'clock_hz': FPS})


def aggregate(results):
    a = {}
    for phase in PHASES:
        phase_rows = [r['phases'][phase] for r in results]
        scalars = ('aperture_mae_mm', 'aperture_r', 'aperture_velocity_mae_mm_s')
        groups = {key: [r['phases'][phase] for r in results if r['pair'] == key] for key in {r['pair'] for r in results}}
        a[phase] = {'frames': sum(r['frames'] for r in phase_rows), 'conversations': len(groups),
                    'continuous': {}}
        for name in scalars:
            per_pair = {}
            for pair, group_rows in sorted(groups.items()):
                values = [r[name] for r in group_rows if r.get(name) is not None]
                if values:
                    per_pair[pair] = float(np.mean(values))
            values = list(per_pair.values())
            a[phase]['continuous'][name] = {'by_conversation': per_pair, 'mean': float(np.mean(values)) if values else None,
                                            'range': [min(values), max(values)] if values else None}
        if phase in ('speaking', 'overlap'):
            counts = ('matches', 'predicted', 'reference')
            group_events = {pair: metrics(*(sum(r.get(k, 0) for r in xs) for k in counts)) for pair, xs in sorted(groups.items())}
            pooled = metrics(*(sum(r.get(k, 0) for r in phase_rows) for k in counts))
            offsets = [ms for r in phase_rows for ms in r.get('matched_offset_ms', [])]
            a[phase].update({'pooled_events': pooled, 'events_by_conversation': group_events,
                             'matched_median_offset_ms': float(np.median(offsets)) if offsets else None,
                             'matched_abs_p95_offset_ms': float(np.percentile(np.abs(offsets), 95)) if offsets else None})
    return a


def score(args):
    config = json.loads(args.config.read_text())
    if (config['matching_tolerance_frames'], config['min_peak_separation_frames'], config['clock_hz']) != (MATCH_FRAMES, MIN_DISTANCE, FPS):
        raise ValueError('Current detector differs from the frozen calibration')
    selected = suite_roles(args.suite, args.split, args.projected)
    if args.split == 'test' and (set(config['validation_pairs']) & {key[0] for key in selected}
                                  or set(config['validation_active_spans_mm']) & {key[1] for key in selected}):
        raise ValueError('Evaluation overlaps the calibration IDs')
    arms = {'A2F v3.0 CPU': args.a2f}
    for item in args.candidate:
        name, path = item.split('=', 1)
        if name in arms:
            raise ValueError(f'Duplicate method {name}')
        arms[name] = Path(path)
    a2f = json.loads((args.a2f / 'aggregate.json').read_text())
    if a2f.get('path', 'a2f') != 'a2f' or a2f['provider'] != 'cpu' or a2f.get('animation_affect_mode', 'off') != 'off':
        raise ValueError('Expected the released graph CPU arm with A2E off')
    for key in suite_roles(args.suite, args.split, args.a2f, allow_legacy=True):
        run = json.loads((args.a2f / key[1] / 'metrics.json').read_text())
        if run['provider'] != 'cpu' or run['identity'] != 'Claire' or run['a2e_requested']:
            raise ValueError(f'{args.a2f / key[1]}: inconsistent model and provider evidence')
    comparisons = {}
    for path in (args.projected, *arms.values()):
        if path != args.a2f:
            suite_roles(args.suite, args.split, path)
            comparisons[path] = {r['agent']: r for r in compare(args.a2f, path)}
    outputs = {name: [] for name in arms}
    for key in selected:
        pair, agent, partner, start = key
        clock, hold, domains, observed, hashes = projection(args.projected / agent, args.prepared, key)
        for name, root in arms.items():
            model = aperture(root / agent, clock)
            with np.load(root / agent / 'control.npz') as c:
                if float(c['hold_s']) != hold:
                    raise ValueError(f'{root / agent}: mismatched presentation hold')
            outputs[name].append({'pair': pair, 'agent': agent, 'partner': partner, 'start_s': start,
                                  'reference_fingerprints': hashes,
                                  'paired_pcm': {str(p): r[agent]['matching_admitted_own_pcm_samples'] for p, r in comparisons.items()},
                                  'phases': {phase: phase_score(observed, model, valid, config['prominence_mm'], clock, hold,
                                                                phase in ('speaking', 'overlap'))
                                             for phase, valid in domains.items()}})
    write_json(args.out, {'calibration_sha256': file_digest(args.config), 'suite_sha256': file_digest(args.suite),
                          'split': args.split, 'reference': str(args.projected), 'calibration': config,
                          'a2f_saved_suite_fingerprint': a2f.get('suite_sha256'),
                          'reference_kind': 'Samhita landmark aperture from projected observed FAU and jaw features',
                          'results': {name: {'input': str(arms[name]), 'roles': rs, 'aggregate': aggregate(rs)}
                                      for name, rs in outputs.items()}})


def main():
    p = ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='mode', required=True)
    calibration = sub.add_parser('calibrate')
    evaluation = sub.add_parser('score')
    for command in (calibration, evaluation):
        for flag in ('suite', 'prepared', 'projected', 'out'):
            command.add_argument('--' + flag, type=Path, required=True)
    evaluation.add_argument('--config', type=Path, required=True)
    evaluation.add_argument('--a2f', type=Path, required=True)
    evaluation.add_argument('--candidate', action='append', default=[])
    evaluation.add_argument('--split', choices=('val', 'test'), default='test')
    a = p.parse_args()
    (calibrate if a.mode == 'calibrate' else score)(a)


if __name__ == '__main__':
    main()
