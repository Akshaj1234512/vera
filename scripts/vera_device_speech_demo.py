"""Drive the released A2F graph with locally synthesized replies over PortAudio."""

import argparse
import io
import json
from pathlib import Path
import subprocess
import sys
from threading import Thread

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'nvidia-audio2face-audio2emotion'))
from device_duplex import SpeechBridge, run_device
from duplex import HOP, SR, ZERO
from vera import Activity


REPLIES = (
    'I can hear you. I will finish this thought, and then wait for your next question.',
    'I heard you come in. I can pause here and give you the floor.',
    'I am listening again. Please continue when you are ready.',
)


def synthesise(text):
    audio = subprocess.run(['espeak', '--stdout', '-v', 'en-us', '-s', '150', text],
                           check=True, stdout=subprocess.PIPE, timeout=4).stdout
    wave, rate = sf.read(io.BytesIO(audio), dtype='float32')
    divisor = np.gcd(SR, rate)
    wave = resample_poly(wave, SR // divisor, rate // divisor)
    return np.pad(np.clip(wave, -1, 1), (0, -len(wave) % HOP)).reshape(-1, HOP)


def respond(bridge, requests, trace):
    """One reply per epoch, prompted by a consecutive run of partner voice."""
    vad = Activity(hang_s=0.1)
    epoch, voice_run, cursor, reply = -1, 0, 0, None
    while not bridge.closed:
        item = bridge.receive(0.25)
        if item is None:
            continue
        if item.epoch != epoch:
            if epoch >= 0:
                retired = bridge.publish(epoch, ZERO, bridge.now())
                trace.append({'event': 'retired_epoch_probe', 'tick': item.tick, 'epoch': epoch, 'accepted': retired})
                if retired:
                    raise RuntimeError('Retired speech was accepted')
            epoch, voice_run, cursor, reply = item.epoch, 0, 0, None
        if item.tick in requests:
            bridge.request_cancel()
            trace.append({'event': 'cancel_requested', 'tick': item.tick, 'epoch': epoch, 'time_s': bridge.now()})
            continue
        voice_run = voice_run + 1 if vad.push(item.partner.samples) else 0
        if reply is None and voice_run >= 3:
            start = bridge.now()
            reply = synthesise(REPLIES[min(epoch, len(REPLIES) - 1)])
            trace.append({'event': 'synthesised', 'epoch': epoch, 'tick': item.tick,
                          'partner_capture_s': item.partner.source_s, 'partner_arrival_s': item.partner.arrival_s,
                          'synthesis_start_s': start, 'synthesis_done_s': bridge.now(), 'blocks': len(reply)})
        if reply is not None and cursor < len(reply):
            emitted = bridge.now()
            if bridge.publish(epoch, reply[cursor], emitted):
                trace.append({'event': 'pcm_published', 'tick': item.tick, 'epoch': epoch,
                              'block': cursor, 'source_s': emitted})
                cursor += 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seconds', type=float, default=13)
    a = p.parse_args()
    bridge = SpeechBridge(capacity=8)
    trace, errors = [], []

    def produce():
        try:
            respond(bridge, {89, 101}, trace)
        except Exception as error:
            errors.append(repr(error))

    producer = Thread(target=produce, name='vera-local-speech-demo')
    producer.start()
    try:
        report = run_device(None, a.out, device=('pulse', 'pulse'), device_label='private-pulseaudio-virtual-loopback',
                            input_latency=.10, output_latency=.10, hold=1.30, speech=bridge, duration_s=a.seconds,
                            warm_start=True)
    finally:
        bridge.close()
        producer.join()
    version = subprocess.run(['espeak', '--version'], capture_output=True, check=True, text=True).stdout.strip()
    (a.out / 'speech-engine.json').write_text(json.dumps({'engine': version, 'dialogue': 'local VAD-triggered canned replies',
                                                          'errors': errors, 'events': trace}, indent=2) + '\n')
    if errors:
        raise RuntimeError(errors[0])
    if not report['speaking_frames'] or len(report['cancellation_ticks']) != 2:
        raise RuntimeError('Expected generated playback and two speech-engine interruptions')
    print(json.dumps({k: v for k, v in report.items() if k != 'simulation'}, indent=2))


if __name__ == '__main__':
    main()
