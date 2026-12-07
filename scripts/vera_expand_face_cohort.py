"""Select exact archived train/validation audio IDs for a larger face-v1 pilot."""

import argparse
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dyaplex import config as C
from dyaplex.data import vad_labels
from dyaplex.face_data import FAU, write_json
from dyaplex.layout import FACE
from dyaplex.prepare import load_meta, load_valid
from speech_ai.artifacts import file_digest

PHASES = ('silence', 'a_only', 'b_only', 'overlap')
OFFICIAL = {'train': 'train', 'val': 'dev', 'test': 'test'}


def group_keys(ids):
    first = ids[0].rsplit('_', 1)[0]
    if any(fid.rsplit('_', 1)[0] != first for fid in ids):
        raise ValueError(f'Participant IDs do not share a source conversation: {ids}')
    vendor, session, interaction = first.split('_')
    people = {vendor + '_' + re.fullmatch(r'.*_P(\d+)[A-Za-z]*', fid)[1] for fid in ids}
    if len(people) != 2:
        raise ValueError(f'A dyad requires two distinct participant IDs: {ids}')
    return vendor + '_' + session, interaction, people


def coverage(prepared, ids):
    role = []
    for fid in ids:
        meta = load_meta(prepared, fid)
        valid = load_valid(prepared, fid)['face']
        if meta['stats']['face_source'] != FAU or len(valid) != meta['frames25']:
            raise ValueError(f'{fid}: inconsistent proxy source or validity length')
        mid = np.load(prepared / 'parts/face' / f'{fid}.npy', mmap_mode='r', allow_pickle=False)
        if mid.shape != (len(valid), 6 + C.EXPRESSION_DIM) or not np.isfinite(mid[valid]).all():
            raise ValueError(f'{fid}: incompatible or nonfinite face features')
        valid_token = valid[:2 * (len(valid) // 2)].reshape(-1, 2).all(1)
        vad = vad_labels(meta['vad'], len(valid_token))
        role.append((valid_token, vad))
    n = min(len(valid) for valid, _ in role)
    joint = role[0][0][:n] & role[1][0][:n]
    phase = role[0][1][:n] + 2 * role[1][1][:n]
    valid_phase = np.bincount(phase[joint], minlength=4)
    # Use the face-pilot chunk and motion window lengths when counting valid targets.
    window = C.CONFIGS['face-pilot']['tower'].window_tokens // FACE.step
    counts = []
    for valid, _ in role:
        chunks = [valid[i:min(i + 64, n)] for i in range(0, n, 64)]
        windows = np.concatenate([np.convolve(c, np.ones(window, int), 'valid') for c in chunks if len(c) >= window])
        counts.append({'nonempty_targets': int((windows > 0).sum()), 'all_targets_valid': int((windows == window).sum())})
    return {'token_frames': n, 'face_valid_token_frames_per_role': [int(v[:n].sum()) for v, _ in role],
            'joint_valid_token_frames': int(joint.sum()), 'phase_frames': dict(zip(PHASES, valid_phase.tolist())),
            'role_windows': counts}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared', type=Path, required=True)
    p.add_argument('--frozen-suite', type=Path, required=True)
    p.add_argument('--official-filelist', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--add-train', type=int, default=6)
    p.add_argument('--add-val', type=int, default=2)
    p.add_argument('--raw-audio-budget-mib', type=int, default=800)
    a = p.parse_args()
    if a.out.exists() or min(a.add_train, a.add_val) < 0 or a.raw_audio_budget_mib <= 0:
        p.error('Use a fresh selection path, nonnegative counts and a positive audio budget')
    suite = json.loads(a.frozen_suite.read_text())
    manifest = a.prepared / 'manifest.csv'
    if file_digest(manifest) != suite['source_manifest_sha256']:
        raise ValueError('The supplied archive does not match the frozen suite')
    with a.official_filelist.open() as file:
        official = {x['file_id']: x for x in csv.DictReader(file) if x['label'] == 'naturalistic'}
    with manifest.open() as file:
        archive = {row['pair']: row for row in csv.DictReader(file)}

    def verified(row):
        return (row['label'] == 'naturalistic' and row['face_codec_ok'] == row['audio_ok'] == row['kept'] == 'True'
                and all(official.get(row[k], {}).get('split') == OFFICIAL[row['split']] for k in ('a', 'b')))

    selected = [row['pair'] for row in suite['pairs']]
    used_people, used_sessions, used_prompts = set(), set(), set()

    def assign(row):
        session, prompt, people = group_keys([row['a'], row['b']])
        if session in used_sessions or used_people & people:
            raise ValueError(f'Participant or session repeats in selection: {row["pair"]}')
        used_people.update(people)
        used_sessions.add(session)
        used_prompts.add(prompt)
        return session, prompt

    cov = {}
    for row in suite['pairs']:
        record = archive[row['pair']]
        if not verified(record) or [record['a'], record['b']] != row['participants']:
            raise ValueError(f'Frozen role audit failed for {row["pair"]}')
        assign(record)
        cov[row['pair']] = coverage(a.prepared, row['participants'])
    base_count = len(selected)
    added, used_budget = [], 0
    for split, target in [('train', a.add_train), ('val', a.add_val)]:
        if not target:
            continue
        split_budget = a.raw_audio_budget_mib * 2**20 * target / (a.add_train + a.add_val)
        candidates = {}
        for key, row in archive.items():
            if row['split'] != split or key in selected or not verified(row):
                continue
            session, prompt, people = group_keys([row['a'], row['b']])
            s = coverage(a.prepared, [row['a'], row['b']])
            if min(x['all_targets_valid'] for x in s['role_windows']) < 64:
                continue
            candidates[key] = (session, prompt, people, s)
        phases = np.sum([list(cov[key]['phase_frames'].values()) for key in selected if archive[key]['split'] == split], axis=0)
        for _ in range(target):
            eligible = []
            for key, (session, prompt, people, s) in candidates.items():
                budget = int(2 * 192000 * int(archive[key]['frames25']) / 25 + 256)
                if session not in used_sessions and prompt not in used_prompts and not used_people & people and (
                        budget <= split_budget / target):
                    gain = np.asarray(list(s['phase_frames'].values()))
                    score = float(np.log1p(gain / np.maximum(phases, 15 * C.TOKEN_HZ)).sum() / np.sqrt(budget / 2**20))
                    eligible.append((score, key, budget, gain))
            if not eligible:
                raise ValueError(f'Could not select {target} additional {split} pairs within budget and identity constraints')
            _, key, budget, gain = sorted(eligible, key=lambda x: (-x[0], x[1]))[0]
            _, _, _, stats = candidates.pop(key)
            row = archive[key]
            session, prompt = assign(row)
            phases += gain
            used_budget += budget
            selected.append(key)
            cov[key] = stats
            ids = [row['a'], row['b']]
            added.append({'pair': key, 'session': session, 'prompt': prompt, 'participants': ids,
                          'split': split, 'official_split': OFFICIAL[split], 'role_orders': [ids, ids[::-1]],
                          'duration_s': int(row['frames25']) / C.MOTION_FPS, 'windows': [], 'face_source': FAU,
                          'modalities': ['recorded audio', 'archived face FAU/jaw proxy', 'metadata VAD', 'metadata words']})
    suite['expansion'] = {'parent_suite_sha256': file_digest(a.frozen_suite),
                          'official_filelist_sha256': file_digest(a.official_filelist),
                          'verified_identity_scope': 'distinct public participant identifiers within vendor and source session',
                          'selection': 'deterministic phase coverage gain per square root of raw bytes, with one equal audio allowance per added pair',
                          'raw_audio_estimated_bytes': used_budget, 'raw_audio_budget_mib': a.raw_audio_budget_mib,
                          'initial_pairs': base_count, 'new_pairs': len(added), 'coverage': cov}
    suite['pairs'] += added
    write_json(a.out, suite)
    print(json.dumps({'initial_pairs': base_count, 'new_pairs': len(added), 'raw_audio_estimated_bytes': used_budget,
                      'new_ids': [row['participants'] for row in added]}, indent=2))


if __name__ == '__main__':
    main()
