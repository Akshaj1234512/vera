"""Compare two A2F paced replays at the same source-relative playback clock."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speech_ai.embodiment import CHANNELS, GROUPS


def read_run(run):
    metrics = json.loads((run / 'metrics.json').read_text())
    if metrics['input_mode'] != 'wall_clock_paced_replay':
        raise ValueError('Expected wall-clock paced replays')
    hold = metrics['hold_s']
    audio, rate = sf.read(run / 'playback.wav', dtype='int16', always_2d=True)
    if rate != 16000 or audio.shape[1] != 2:
        raise ValueError('Expected replay robot and partner audio at 16 kHz')
    with np.load(run / 'control.npz') as control, np.load(run / 'simulation.npz') as sim:
        start = round(hold * 60)
        data = {k: control[k][start:] for k in ('time_s', 'own_active', 'face_ready_s', 'commanded_q', 'command_emitted_s')}
        data['realized_q'] = sim['realized_q'][start:]
        data['lip_mm'] = sim['lip_aperture_m'][start:] * 1000
    data['audio'] = audio[round(hold * rate):]
    data['common_clock_s'] = data['time_s'] - hold
    return data, metrics


def errors(values):
    values = np.abs(values)
    return {'mean': float(np.mean(values)), 'p95': float(np.percentile(values, 95)), 'max': float(np.max(values))}


def timing(data, active, count):
    ready, deadline = data['face_ready_s'][:count], data['time_s'][:count]
    missing_at_emit = active & ~np.isfinite(ready)
    after_deadline = active & (ready > deadline)
    command_lag = data['command_emitted_s'][:count] - deadline
    return {'ready_frames': int(np.count_nonzero(active & np.isfinite(ready))),
            'missing_speaking_at_command': int(missing_at_emit.sum()),
            'speaking_ready_after_deadline': int(after_deadline.sum()),
            'speaking_miss_source_s': data['common_clock_s'][:count][missing_at_emit | after_deadline].tolist(),
            'command_late_over_5ms': int(np.count_nonzero(command_lag > .005)),
            'command_lag_ms_p50_p95_p99': (1000 * np.percentile(command_lag, [50, 95, 99])).tolist()}


def plot_lead(path, runs, active, count):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True, sharey=True, layout='constrained')
    for ax, (data, metrics) in zip(axes, runs):
        source = data['common_clock_s'][:count]
        lead = 1000 * (data['time_s'][:count] - data['face_ready_s'][:count])
        ready = active & np.isfinite(lead)
        missing = active & ~ready
        ax.scatter(source[ready], lead[ready], s=8, color='#175489', linewidths=0, label='Face ready')
        if missing.any():
            ax.scatter(source[missing], np.full(missing.sum(), -20), marker='x', s=19, color='#ba361e',
                       label='Face missing at command')
        ax.axhline(0, color='#50565c', linestyle='--', linewidth=.8)
        label = 'Prefetched noise' if metrics.get('noise_prefetch') else 'Inline noise'
        ax.set_title(f'{label} · {metrics["hold_s"]:.2f} s hold', loc='left', fontsize=11)
        ax.set_ylabel('Face lead (ms)')
        ax.spines[['top', 'right']].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper right', ncols=len(handles), frameon=False, fontsize=9)
    axes[-1].set_xlabel('Source-relative robot playback (s)')
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--candidate', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--trim-tail-s', type=float, default=0.)
    p.add_argument('--plot', type=Path, help='Save a plot of speaking-frame lead times')
    a = p.parse_args()
    ref, ref_info = read_run(a.reference)
    candidate, candidate_info = read_run(a.candidate)
    count = min(len(ref['time_s']), len(candidate['time_s'])) - round(a.trim_tail_s * 60)
    if not 0 <= a.trim_tail_s or count < 1:
        p.error('Trim must retain at least one source-relative frame')
    samples = round(count * 16000 / 60)
    np.testing.assert_allclose(ref['common_clock_s'][:count], candidate['common_clock_s'][:count], rtol=0, atol=1e-6)
    np.testing.assert_array_equal(ref['audio'][:samples], candidate['audio'][:samples])
    active = ref['own_active'][:count]
    np.testing.assert_array_equal(active, candidate['own_active'][:count])
    if not active.any():
        raise ValueError('No shared active robot playback')
    jaw = CHANNELS.index('jaw_open')
    lips = [CHANNELS.index(name) for name in GROUPS['mouth']]
    report = {'reference': str(a.reference), 'candidate': str(a.candidate), 'compared_source_frames': count,
              'same_pcm_samples_per_channel': samples, 'speaking_frames': int(active.sum()),
              'reference_timing': timing(ref, active, count), 'candidate_timing': timing(candidate, active, count),
              'active_commanded_jaw_difference_deg': errors(np.degrees(ref['commanded_q'][:count, jaw] -
                                                                      candidate['commanded_q'][:count, jaw])[active]),
              'active_commanded_mouth_difference_mm': errors(1000 * (ref['commanded_q'][:count, lips] -
                                                                     candidate['commanded_q'][:count, lips])[active]),
              'active_realized_lip_aperture_difference_mm': errors((ref['lip_mm'][:count] - candidate['lip_mm'][:count])[active]),
              'reference_hold_s': ref_info['hold_s'], 'candidate_hold_s': candidate_info['hold_s'],
              'providers': [ref_info['provider'], candidate_info['provider']]}
    with a.out.open('x') as file:
        json.dump(report, file, indent=2)
        file.write('\n')
    if a.plot:
        plot_lead(a.plot, ((ref, ref_info), (candidate, candidate_info)), active, count)


if __name__ == '__main__':
    main()
