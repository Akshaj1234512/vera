"""Inject known playback echo into the partner channel and audit matched VERA replays."""
import argparse
from pathlib import Path
import json
import sys

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'nvidia-audio2face-audio2emotion')]
from duplex import ART, FPS, HOP, HZ, SR, SUBFRAMES
from speech_ai.artifacts import file_digest
from speech_ai.embodiment import CHANNELS, SIM_LIMITS


def pcm(path, channels):
    x, rate = sf.read(path, dtype='float32', always_2d=True)
    if rate != SR or x.shape[1] != channels or not np.isfinite(x).all():
        raise ValueError(f'{path}: expected finite {SR} Hz PCM with {channels} channels')
    return x


def inject(a):
    ref = pcm(a.reference / 'playback.wav', 2)
    partner = pcm(a.partner, 1)[:, 0]
    with np.load(a.reference / 'control.npz') as z:
        held = round(float(z['hold_s']) * HZ) * HOP
    # Duplex replay gives the partner one capture block of extra delay.
    admitted = slice(held + HOP, held + len(partner))
    if not np.array_equal(ref[admitted, 1], partner[:-HOP]):
        raise ValueError('The clean partner wave does not match the reference presentation schedule')
    echo = np.zeros(len(ref), np.float32)
    taps = [(696, .28), (1076, -.11)]
    for lag, gain in taps:
        echo[lag:] += gain * ref[:-lag, 0]
    recorded = np.zeros_like(echo)
    recorded[admitted] = echo[admitted.start - HOP:admitted.stop - HOP]
    noisy = partner.copy()
    noisy[:-HOP] += recorded[admitted]
    if np.max(np.abs(noisy)) > 1:
        raise ValueError('Synthetic echo exceeds PCM range')
    a.out.mkdir(parents=True, exist_ok=False)
    sf.write(a.out / 'partner-with-echo.wav', noisy, SR, subtype='FLOAT')
    np.save(a.out / 'echo-on-presentation-clock.npy', recorded, allow_pickle=False)
    meta = {'source_playback_sha256': file_digest(a.reference / 'playback.wav'), 'clean_partner_sha256': file_digest(a.partner),
            'sample_rate': SR, 'hold_samples': held, 'capture_offset_samples': HOP,
            'echo_taps': [{'delay_samples': delay, 'delay_ms': 1000 * delay / SR, 'gain': gain} for delay, gain in taps],
            'injected_peak': float(np.max(np.abs(recorded))), 'mode': 'synthetic known impulse response'}
    (a.out / 'stimulus.json').write_text(json.dumps(meta, indent=2) + '\n')


def tracks(path):
    with np.load(path / 'control.npz') as z, np.load(path / 'simulation.npz') as sim:
        return {key: z[key] for key in ('time_s', 'own_active', 'phases', 'commanded_q', 'face_available')} | {
            'realized_q': sim['realized_q'], 'aperture_m': sim['lip_aperture_m']}


def audit(a):
    meta = json.loads((a.stimulus / 'stimulus.json').read_text())
    ref, test = (pcm(run / 'playback.wav', 2) for run in (a.reference, a.test))
    ref_q, test_q = (tracks(run) for run in (a.reference, a.test))
    if (meta['source_playback_sha256'] != file_digest(a.reference / 'playback.wav')
            or ref.shape != test.shape or not np.array_equal(ref[:, 0], test[:, 0])
            or not np.array_equal(ref_q['time_s'], test_q['time_s'])
            or not np.array_equal(ref_q['own_active'], test_q['own_active'])):
        raise ValueError('Replay comparison needs identical actual robot PCM and control clock')
    expected = np.load(a.stimulus / 'echo-on-presentation-clock.npy', allow_pickle=False)
    first = meta['hold_samples'] + HOP
    observed = test[:, 1] - ref[:, 1]
    if np.max(np.abs(observed[first:] - expected[first:])) > 1.05 / 32768 or np.any(observed[:first]):
        raise ValueError('Recorded microphone difference does not match the injected echo')
    clean, candidate = ref_q['phases'], test_q['phases']
    changed = {f'{before} to {after}': int(np.count_nonzero((clean == before) & (candidate == after)))
               for before, after in sorted(set(zip(clean, candidate))) if before != after}
    # Exclude the existing rate-limited decay after the digital speech stops.
    silent = np.convolve(test_q['own_active'], np.ones(13, int), 'full')[:len(test_q['own_active'])] == 0
    commands, realized = test_q['commanded_q'], test_q['realized_q']
    limits = SIM_LIMITS[:, 1:].astype(float)
    pos = (commands < limits[:, 0] - 1e-8) | (commands > limits[:, 1] + 1e-8)
    rate = np.abs(np.diff(commands, axis=0)) * FPS > limits[:, 2] + 1e-6
    jaw = CHANNELS.index('jaw_open')
    results = {
        'role_clock_matched': True, 'same_robot_pcm_samples': len(test),
        'echo_injected_rms': float(np.sqrt(np.mean(observed ** 2))), 'reference_phase_seconds': {
            name: np.count_nonzero(clean == name) / HZ for name in sorted(set(clean))},
        'phase_changes_50ms_blocks': changed, 'partner_phase_match_fraction': float(np.mean(clean == candidate)),
        'matched_nonplayback_settled_frames': int(silent.sum()),
        'settled_nonplayback_frames_by_reference_phase': {
            name: int(np.count_nonzero(silent & (np.repeat(clean, SUBFRAMES) == name))) for name in sorted(set(clean))},
        'settled_nonplayback_frames_with_detectable_echo': int(np.count_nonzero(silent & np.repeat(
            np.max(np.abs(observed.reshape(-1, HOP)), axis=1) > 1 / 32768, SUBFRAMES))),
        'settled_max_articulation_command_native': float(np.max(np.abs(commands[silent][:, ART]))),
        'settled_max_realized_jaw_deg': float(np.max(np.abs(np.rad2deg(realized[silent, jaw])))),
        'jaw_command_max_delta_deg': float(np.max(np.abs(np.rad2deg(commands[:, jaw] - ref_q['commanded_q'][:, jaw])))),
        'realized_lip_max_delta_mm': float(1000 * np.max(np.abs(test_q['aperture_m'] - ref_q['aperture_m']))),
        'active_face_misses': [int(np.count_nonzero(x['own_active'] & ~x['face_available'])) for x in (ref_q, test_q)],
        'position_violations': int(pos.sum()), 'velocity_violations': int(rate.sum()),
    }
    conditioned_path = a.test / 'partner-processed.wav'
    if conditioned_path.is_file():
        processed = pcm(conditioned_path, 1)[:, 0]
        residual = processed - ref[:, 1]
        results['echo_residual_rms'] = float(np.sqrt(np.mean(residual ** 2)))
        results['echo_residual_max'] = float(np.max(np.abs(residual)))
        results['echo_suppression_db'] = float(20 * np.log10(results['echo_injected_rms'] / max(results['echo_residual_rms'], 1e-12)))
    with a.out.open('x') as out:
        json.dump(results, out, indent=2)
        out.write('\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='mode', required=True)
    stimulus = sub.add_parser('inject')
    stimulus.add_argument('--partner', type=Path, required=True)
    check = sub.add_parser('audit')
    check.add_argument('--test', type=Path, required=True)
    check.add_argument('--stimulus', type=Path, required=True)
    for parser in (stimulus, check):
        parser.add_argument('--reference', type=Path, required=True)
        parser.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    (inject if a.mode == 'inject' else audit)(a)


if __name__ == '__main__':
    main()
