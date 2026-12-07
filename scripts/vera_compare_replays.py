"""Verify identity of frozen-suite stimuli and compare runs on the common VERA rig."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dyaplex.face_data import write_json
from speech_ai.embodiment import SIM_LIMITS


PHASES = ('speaking', 'overlap', 'listening', 'silence')


def rows(root):
    return {(x['pair'], x['agent'], x['partner'], x['start_s']): x
            for x in json.loads((root / 'per-role.json').read_text())}


def playback(root, agent):
    data, sr = sf.read(root / agent / 'playback.wav', dtype='int16', always_2d=True)
    if sr != 16000 or data.shape[1] != 2:
        raise ValueError('Expected 16 kHz two-channel playback')
    return data


def boundary(q, t):
    low, high, speed = SIM_LIMITS[:, 1:].astype(np.float64).T
    return {'range_violations': int(((q < low - 1e-7) | (q > high + 1e-7)).sum()),
            'velocity_violations': int((np.abs(np.diff(q, axis=0)) > np.diff(t)[:, None] * speed + 1e-7).sum()),
            'finite': bool(np.isfinite(q).all())}


def compare(reference, candidate):
    a, b = rows(reference), rows(candidate)
    if a.keys() != b.keys() or not a:
        raise ValueError('The two runs do not have the same role, participant and window keys')
    report = []
    for key in a:
        pair, agent, partner, start = key
        ra, rb = a[key], b[key]
        phases = {}
        for phase in PHASES:
            pa, pb = ra['phase_metrics'].get(phase, {}), rb['phase_metrics'].get(phase, {})
            if pa.get('reference_valid_frames') != pb.get('reference_valid_frames'):
                raise ValueError(f'{agent} has different {phase} reference frames')
            phases[phase] = {'reference': pa, 'candidate': pb}
        with np.load(reference / agent / 'control.npz') as r, np.load(candidate / agent / 'control.npz') as c:
            if not np.array_equal(r['time_s'], c['time_s']):
                raise ValueError(f'{agent} has different command clocks')
            active = np.repeat(r['own_active'].reshape(-1, 3).all(1), 800)
            bounds = {'reference': boundary(r['commanded_q'], r['time_s']),
                      'candidate': boundary(c['commanded_q'], c['time_s'])}
        x, y = playback(reference, agent), playback(candidate, agent)
        checked = int(active.sum())
        if x.shape != y.shape or len(x) != len(active) or not checked or not np.array_equal(x[active, 0], y[active, 0]):
            raise ValueError(f'{agent} admitted robot PCM differs')
        # A2F's paced microphone surrogate admits each completed block at the next
        # tick. Projected tracks retain the source WAV order for their demo playback.
        shifted = [(0, int(np.count_nonzero(x[:, 1] != y[:, 1]))),
                   (50, int(np.count_nonzero(x[800:, 1] != y[:-800, 1]))),
                   (-50, int(np.count_nonzero(x[:-800, 1] != y[800:, 1])))]
        offset_ms, differences = min(shifted, key=lambda item: item[1])
        if differences:
            raise ValueError(f'{agent} captured partner PCM differs even after accounting for one capture block')
        report.append({'pair': pair, 'agent': agent, 'partner': partner, 'start_s': start, 'phases': phases,
                       'boundary': bounds, 'matching_admitted_own_pcm_samples': checked,
                       'partner_capture_offset_ms': offset_ms,
                       'whole_playback_pcm_identical': bool(np.array_equal(x, y))})
    return report


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--candidate', type=Path, action='append', required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    result = {'reference': str(a.reference), 'compared': {}}
    for candidate in a.candidate:
        result['compared'][str(candidate)] = {'roles': compare(a.reference, candidate),
                                             'evidence': json.loads((candidate / 'aggregate.json').read_text())}
    write_json(a.out, result)


if __name__ == '__main__':
    main()
