"""Compare paired Audio2Face traces and verify the animation-control media clock."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speech_ai.artifacts import file_digest
from speech_ai.embodiment import CHANNELS, SIM_LIMITS

FPS = 60


def tracks(path):
    with np.load(path / 'control.npz') as c, np.load(path / 'simulation.npz') as s:
        if list(c['channels']) != list(CHANNELS) or list(s['channels']) != list(CHANNELS):
            raise ValueError(f'{path}: unexpected Samhita actuator order')
        if not np.allclose(s['time_s'], c['time_s'] + 1 / FPS):
            raise ValueError(f'{path}: simulation samples must be at actuator interval end')
        return {key: c[key] for key in ('time_s', 'commanded_q', 'own_active', 'phases')} | {
            'realized_q': s['realized_q'], 'lip_aperture_m': s['lip_aperture_m']}


def condition_rows(metrics, frames):
    weights = np.full((frames, 10), np.nan)
    for block in metrics['animation_controls']:
        first, count = block['playback_frame'], block['frames']
        changes = block.get('changes', [{'offset': 0, 'weights': block['weights']}])
        offsets = [c['offset'] for c in changes]
        if offsets[0] != 0 or offsets != sorted(set(offsets)) or offsets[-1] >= count:
            raise ValueError('Invalid offsets in applied animation control trace')
        for row, stop in zip(changes, offsets[1:] + [count]):
            weights[first + row['offset']:first + stop] = row['weights']
    return weights


def compare(path, ref, waveform_hash, first_cue):
    x = tracks(path)
    meta = json.loads((path / 'metrics.json').read_text())
    for name in ('time_s', 'own_active', 'phases'):
        if not np.array_equal(x[name], ref[name]):
            raise ValueError(f'{path}: comparison clock or phase differs')
    if file_digest(path / 'playback.wav') != waveform_hash or meta['a2e_requested']:
        raise ValueError(f'{path}: comparison needs paired PCM and A2E off')
    d = x['commanded_q'] - ref['commanded_q']
    first_command = np.flatnonzero(np.max(np.abs(d), axis=1) > 1e-8)
    w = condition_rows(meta, len(d))
    first_control = np.flatnonzero(np.any(np.nan_to_num(w) > 0, axis=1))
    d_jaw = np.abs(np.rad2deg(d[:, CHANNELS.index('jaw_open')]))
    d_lip = 1000 * np.abs(x['lip_aperture_m'] - ref['lip_aperture_m'])
    low, high, speed = SIM_LIMITS[:, 1:].astype(float).T
    q = x['commanded_q']
    position = int(np.count_nonzero((q < low - 1e-8) | (q > high + 1e-8)))
    velocity = int(np.count_nonzero(np.abs(np.diff(q, axis=0)) * FPS > speed + 1e-6))
    return {'first_nonzero_control_frame': int(first_control[0]), 'first_changed_command_frame': int(first_command[0]),
            'lead_before_cue_ms': 1000 * (first_cue - int(first_command[0])) / FPS,
            'max_pre_cue_command_delta_native': float(np.max(np.abs(d[:first_cue]))),
            'max_pre_cue_realized_lip_delta_mm': float(np.max(d_lip[:first_cue])),
            'per_phase_deltas': {name: {'frames': int(mask.sum()), 'jaw_delta_p95_deg': float(np.percentile(d_jaw[mask], 95)),
                                        'realized_lip_delta_p95_mm': float(np.percentile(d_lip[mask], 95))}
                                 for name in sorted(set(x['phases']))
                                 if (mask := np.repeat(x['phases'] == name, FPS // 20)).any()},
            'peak_mouth_corner_command_delta_mm': 1000 * float(np.max(np.abs(d[:, CHANNELS.index('mouth_right_corner')]))),
            'peak_brow_command_delta_mm': 1000 * float(np.max(np.abs(d[:, CHANNELS.index('left_brow_raise')]))),
            'position_violations': position, 'velocity_violations': velocity}, w


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('neutral', 'legacy', 'aligned', 'neutral-regression', 'paced-reset', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--cue-s', type=float, default=2.20)
    p.add_argument('--reset-cue-s', type=float, default=5.60)
    a = p.parse_args()
    ref = tracks(a.neutral)
    pcm_sha = file_digest(a.neutral / 'playback.wav')
    waveform, rate = sf.read(a.neutral / 'playback.wav')
    hold = json.loads((a.neutral / 'metrics.json').read_text())['hold_s']
    cue = round((a.cue_s + hold) * FPS)
    legacy, _ = compare(a.legacy, ref, pcm_sha, cue)
    fixed, weights = compare(a.aligned, ref, pcm_sha, cue)
    neutral = tracks(a.neutral_regression)
    if file_digest(a.neutral_regression / 'playback.wav') != pcm_sha or not all(
            np.array_equal(x, neutral[name]) for name, x in ref.items()):
        raise ValueError('The no-affect control path changed')
    if (fixed['first_changed_command_frame'] != cue or fixed['first_nonzero_control_frame'] != cue
            or fixed['max_pre_cue_realized_lip_delta_mm'] != 0 or fixed['position_violations'] or fixed['velocity_violations']):
        raise ValueError('The aligned animation path failed its timing or rig contract')
    paced = json.loads((a.paced_reset / 'metrics.json').read_text())
    frame = round((a.reset_cue_s + paced['hold_s']) * FPS)
    last_epoch = max(window['epoch'] for window in paced['animation_controls'])
    latest = {**paced, 'animation_controls': [w for w in paced['animation_controls'] if w['epoch'] == last_epoch]}
    after_reset = condition_rows(latest, len(tracks(a.paced_reset)['time_s']))
    first_sad = np.flatnonzero(np.nan_to_num(after_reset[:, -1]) > 0)
    if (not len(first_sad) or first_sad[0] != frame or np.any(np.nan_to_num(after_reset[:, 6]))):
        raise ValueError('A stale joy cue crossed the cancellation epoch or sadness began off its clock')
    with a.out.open('x') as f:
        json.dump({'paired_pcm_sha256': pcm_sha, 'paired_pcm_samples': len(waveform), 'sample_rate': rate,
                   'scheduled_cue_playback_frame': cue, 'held_output_s': hold,
                   'neutral_regression_bit_exact': True, 'legacy': legacy, 'aligned': fixed,
                   'aligned_nonzero_controls_frames': int(np.count_nonzero(np.any(np.nan_to_num(weights) > 0, axis=1))),
                   'paced_cancellation': {'last_epoch': last_epoch, 'first_sadness_frame': int(first_sad[0]),
                                          'stale_joy_frames_in_last_epoch': 0, **{key: paced[key] for key in (
                                              'late_over_5ms', 'speaking_frames', 'speaking_face_missing', 'peak_rss_mib',
                                              'cancellation_times_s', 'cancelled_audio_blocks', 'min_face_lead_s')}}}, f, indent=2)
        f.write('\n')


if __name__ == '__main__':
    main()
