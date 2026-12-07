"""Measure Samhita mouth travel and calibrate a coordinated envelope baseline."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'nvidia-audio2face-audio2emotion')]
from rig import Rig, CHANNELS, LOW, HIGH
from dyaplex.face_data import write_json
from speech_ai.artifacts import file_digest
from speech_ai.embodiment import GROUPS, RIG_PATH, UNITS
from speech_ai.human import HUMAN_CHANNELS, RETARGET

FPS = 60
STEPS = 45
GAIN_GRID = (0., .25, .50, .75, 1.)
JAW_RAD = np.radians(20.)
LEGACY = ROOT / 'nvidia-audio2face-audio2emotion' / 'results' / 'capabilities.json'


def rig_fingerprint():
    return {f.name: file_digest(f) for f in (RIG_PATH, RIG_PATH.with_name('human_head_skin.skn'))}


def measure(out):
    rig = Rig()
    zero = np.zeros(len(CHANNELS))
    rest = rig.simulate(np.tile(zero, (30, 1)), FPS)['landmarks'][-1]
    upper, lower = (rig.landmark_names.index(label) for label in ('upper_lip', 'lower_lip'))
    rest_gap = np.linalg.norm(rest[upper] - rest[lower])
    names, inputs, trajectories, landmarks = [], [], [], []
    one_at_a_time, coordinated = {}, []

    def trial(label, q):
        d = rig.simulate(np.tile(q, (STEPS, 1)), FPS)
        pos, final = d['measured'][-1], d['landmarks'][-1]
        if not d['report']['finite']:
            raise ValueError(f'{label}: nonfinite simulation')
        names.append(label)
        inputs.append(q)
        trajectories.append(d['measured'])
        landmarks.append(d['landmarks'])
        return {'target': q.tolist(), 'last_realized_q': pos.tolist(),
                'displacement_mm': dict(zip(rig.landmark_names, (1000 * np.linalg.norm(final - rest, axis=1)).tolist())),
                'lip_aperture_change_mm': float(1000 * (np.linalg.norm(final[upper] - final[lower]) - rest_gap)),
                'lip_vertical_displacement_mm': (1000 * (final - rest)[[upper, lower], 2]).tolist()}

    for i, name in enumerate(CHANNELS):
        if name in GROUPS['neck'] or name in GROUPS['eyes']:
            continue
        for end in (LOW[i], HIGH[i]):
            if abs(end) > 1e-9:
                target = zero.copy()
                target[i] = end
                tag = f'{name}@{end:+.3f}'
                one_at_a_time[tag] = trial(tag, target)
    jaw = CHANNELS.index('jaw_open')
    lips = RETARGET[[HUMAN_CHANNELS.index(n) for n in ('upper_lip_raiser', 'lower_lip_depressor')]].sum(0)
    lips[jaw] = 0
    for gain in GAIN_GRID:
        q = np.clip(gain * lips, LOW, HIGH).astype(float)
        q[jaw] = JAW_RAD
        coordinated.append({'lip_gain': gain, **trial(f'coordinated@{gain:g}', q)})
    old = json.loads(LEGACY.read_text())['rig_landmark_displacement_mm_at_full_range']
    delta = [abs(known - one_at_a_time[tag]['displacement_mm'][point])
             for tag in old.keys() & one_at_a_time.keys() for point, known in old[tag].items()]
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / 'trials.npz', trial=names, time_s=(np.arange(STEPS) + 1)/FPS, channels=CHANNELS,
                        units=[UNITS[c] for c in CHANNELS], target_q=inputs, realized_q=trajectories,
                        landmark_names=rig.landmark_names, landmarks_m=landmarks, neutral_landmarks_m=rest)
    write_json(out / 'travel.json', {'rig_sha256': rig_fingerprint(), 'fps': FPS, 'held_s': STEPS/FPS,
                                    'neutral_gap_mm': float(1000 * rest_gap), 'single_actuator_trials': one_at_a_time,
                                    'coordinated_trials_at_20_deg_jaw': coordinated,
                                    'legacy_mapped_displacements': len(delta),
                                    'legacy_max_abs_displacement_difference_mm': max(delta)})


def calibrate(measurement, validation, out):
    obj = json.loads(measurement.read_text())
    if obj['rig_sha256'] != rig_fingerprint():
        raise ValueError('Travel measurements were made with a different rig')
    spans = json.loads(validation.read_text())['validation_active_spans_mm']
    target = float(np.median(list(spans.values())))
    sweep = obj['coordinated_trials_at_20_deg_jaw']
    travel = np.asarray([row['lip_aperture_change_mm'] for row in sweep])
    if np.any(np.diff(travel) <= 0) or not travel[0] < target < travel[-1]:
        raise ValueError('Development aperture span is outside the characterized coordinated range')
    gains = [row['lip_gain'] for row in sweep]
    g = float(np.interp(target, travel, gains))
    q = np.asarray(sweep[-1]['target']) * g
    q[CHANNELS.index('jaw_open')] = JAW_RAD
    write_json(out, {'method': 'loudness-lips', 'channels': list(CHANNELS), 'rig_sha256': obj['rig_sha256'],
                     'target_q': q.tolist(), 'jaw_open_deg': 20, 'rms_full_open_dbfs': -18,
                     'lip_gain': g, 'development_target_aperture_mm': target,
                     'travel_sha256': file_digest(measurement), 'development_sha256': file_digest(validation)})


def main():
    p = ArgumentParser(description=__doc__)
    sp = p.add_subparsers(dest='mode', required=True)
    measure_cmd = sp.add_parser('measure')
    fit = sp.add_parser('calibrate')
    fit.add_argument('--travel', type=Path, required=True)
    fit.add_argument('--development', type=Path, required=True)
    for sub in (measure_cmd, fit):
        sub.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.mode == 'measure':
        measure(a.out)
    else:
        calibrate(a.travel, a.development, a.out)


if __name__ == '__main__':
    main()
