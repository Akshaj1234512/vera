"""Verify VERA speech output, cancel epochs, timing and monitor audio for a saved device run."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    device = a.run / 'device'
    profile = json.loads((device / 'metrics.json').read_text())
    speech = json.loads((device / 'speech-engine.json').read_text())
    native = speech.get('speech_output') == 'native_incremental_pcm'
    monitor_report = json.loads((a.run / 'monitor-verification.json').read_text())
    assert profile['robot_audio_origin'] == 'incremental_speech_engine' and not speech['errors']
    assert not profile['worker_errors'] and not profile['playback_mismatch']
    events = speech['events']
    requests = [event for event in events if event['event'] == 'cancel_requested']
    retired = [event for event in events if event['event'] == 'retired_epoch_probe']
    generated = {event['source_s']: event for event in events if event['event'] == 'pcm_published'}
    assert len(retired) == len(requests) and not any(event['accepted'] for event in retired)
    cancellations = profile['cancellation_ticks']
    assert len(cancellations) == len(requests) > 0

    audio, rate = sf.read(device / 'playback.wav', dtype='int16', always_2d=True)
    assert rate == 16000 and audio.shape[1] == 2
    audio = audio[:, 0]
    monitor = np.fromfile(a.run / 'monitor.s16le', dtype='<i2')
    offset = round(rate * monitor_report['capture_file_offset_s'])
    aligned = monitor[offset:offset + len(audio)]
    assert offset >= 0 and len(audio) == len(aligned)
    pcm_diff = np.abs(aligned.astype(np.int32) - audio)
    corr = float(np.corrcoef(audio, aligned)[0, 1])
    monitor_pass = bool(np.isfinite(corr) and corr >= .98 and (native or pcm_diff.max() <= 1))

    with np.load(device / 'control.npz') as data, np.load(device / 'simulation.npz') as sim:
        callbacks, dac = data['audio_callback_s'], data['estimated_dac_s'][::3]
        hold = round(float(data['hold_s']) * 20)
        active = np.flatnonzero(data['own_active'][::3])
        assert len(active) > 0 and np.all(active >= hold)
        admission_tick = active - hold
        source = data['robot_pcm_source_s'][admission_tick]
        arrival = data['robot_pcm_arrival_s'][admission_tick]
        admit = data['own_admission_s'][admission_tick]
        assert np.all(source <= arrival) and np.all(arrival <= admit) and np.all(admit < dac[active])
        epochs = np.array([generated[s]['epoch'] for s in source])
        assert np.array_equal(epochs, np.searchsorted(cancellations, active, side='right'))
        actual_ready = data['face_ready_s']
        face_late = ~np.isfinite(actual_ready) | (actual_ready > data['estimated_dac_s'])
        missed = int(np.count_nonzero(face_late & data['own_active']))
        assert missed == profile['speaking_missing_by_dac']
        cancelled = []
        j = list(sim['channels']).index('jaw_open')
        for request, tick in zip(requests, cancellations):
            assert tick > request['tick'] and callbacks[tick] >= request['time_s']
            tail = np.degrees(np.abs(sim['realized_q'][tick * 3:, j]))
            neutral = np.flatnonzero(tail < 0.1)
            cancelled.append({'request_tick': request['tick'], 'cancel_tick': tick,
                              'request_to_callback_ms': 1000 * (callbacks[tick] - request['time_s']),
                              'request_to_first_muted_dac_ms': 1000 * (dac[tick] - request['time_s']),
                              'sim_jaw_first_below_0_1deg_ms_after_cancel': (neutral[0] + 1) * 1000 / 60 if len(neutral) else None})

    turns = []
    if native:
        steps = [event for event in events if event['event'] == 'speech_step']
        delay = speech['engine']['max_delay_ticks']
        assert all(not row['pcm_generated'] for row in steps[:delay])
        assert all(row['pcm_generated'] for row in steps[delay:])
        for epoch in range(len(cancellations) + 1):
            group = [row for row in steps if row['epoch'] == epoch]
            suppressed = sum(row['suppressed_at_cut'] for row in group)
            assert group and suppressed == (delay if epoch > 0 else 0)
            played = active[epochs == epoch]
            turns.append({'epoch': epoch, 'played_blocks': len(played), 'speech_steps': len(group),
                          'first_dac_s': float(dac[played[0]]) if len(played) else None,
                          'post_cancel_suppressed_steps': suppressed,
                          'step_ms_p50_p95_p99': np.percentile([x['step_ms'] for x in group], [50, 95, 99]).tolist()})
    else:
        for epoch in (x for x in events if x['event'] == 'synthesised'):
            played = active[epochs == epoch['epoch']]
            first_dac = float(dac[played[0]]) if len(played) else None
            turns.append({'epoch': epoch['epoch'], 'played_blocks': len(played), 'first_dac_s': first_dac,
                          'synthesis_ms': 1000 * (epoch['synthesis_done_s'] - epoch['synthesis_start_s']),
                          'trigger_capture_to_dac_ms': 1000 * (first_dac - epoch['partner_capture_s']) if first_dac else None})
    assert len(turns) >= 2 and turns[-1]['played_blocks'] > 0
    assert len(requests) == 2 and set(cancellations).isdisjoint(active)
    report = {'audio_provider': profile['provider'], 'speech_engine': speech['engine'], 'turns': turns,
              'cancellation': cancelled, 'active_playback_blocks_with_rejected_epoch': 0,
              'speaking_face_missed_at_estimated_dac': missed,
              'monitor_audio': {'checked_samples': len(audio), 'exact_samples': int(np.count_nonzero(pcm_diff == 0)),
                                'within_one_lsb_samples': int(np.count_nonzero(pcm_diff <= 1)),
                                'max_absolute_pcm_error_lsb': int(pcm_diff.max()), 'correlation': corr,
                                'whole_capture_within_one_lsb': bool(pcm_diff.max() <= 1), 'check_passed': monitor_pass}}
    with a.out.open('x') as f:
        json.dump(report, f, indent=2)
        f.write('\n')
    if not monitor_pass:
        raise SystemExit('PCM monitor comparison failed. Timing and epoch results are in the saved report.')


if __name__ == '__main__':
    main()
