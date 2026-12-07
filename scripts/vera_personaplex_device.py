"""Route a local PersonaPlex worker into A2F and the VERA PortAudio controller."""

import argparse
import json
import os
from pathlib import Path
import select
import struct
import subprocess
import sys
from threading import Thread
import time

import numpy as np
from scipy.signal import firwin, upfirdn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'nvidia-audio2face-audio2emotion'))
from device_duplex import SpeechBridge, run_device
from duplex import HOP, ZERO
from speech_ai.gaze import DirectionTrack


class CausalRate:
    """Small rational input/output FIR with state across aligned block boundaries."""

    def __init__(self, up, down):
        self.up, self.down = up, down
        rate = max(up, down)
        self.taps = (up * firwin(20 * rate + 1, 1 / rate)).astype(np.float32)
        self.history = np.zeros(down * ((len(self.taps) - 1 + up * down - 1) // (up * down)), np.float32)

    def reset(self):
        self.history.fill(0)

    def push(self, pcm):
        if len(pcm) % self.down:
            raise ValueError('PCM blocks must land on the rational filter phase grid')
        window = np.concatenate((self.history, pcm))
        resampled = upfirdn(self.taps, window, up=self.up, down=self.down)
        start = len(self.history) * self.up // self.down
        self.history[:] = window[-len(self.history):]
        return resampled[start:start + len(pcm) * self.up // self.down]


class SpeechWorker:
    """Bounded request/response framing across the independent inference venvs."""

    def __init__(self, command, log):
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                     cwd=ROOT, bufsize=0)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        finally:
            self.proc.stdout.close()

    def read(self, size, deadline):
        data = bytearray()
        fd = self.proc.stdout.fileno()
        while len(data) < size:
            remaining = deadline - time.perf_counter()
            if remaining <= 0 or not select.select([fd], [], [], remaining)[0]:
                raise TimeoutError('Timed out waiting for PersonaPlex output')
            chunk = os.read(fd, size - len(data))
            if not chunk:
                raise RuntimeError('PersonaPlex closed the PCM pipe. See its worker log.')
            data.extend(chunk)
        return data

    def ready(self):
        deadline = time.perf_counter() + 180
        size, = struct.unpack('<I', self.read(4, deadline))
        if not 0 < size <= 65536:
            raise ValueError('Invalid PersonaPlex activation record')
        return json.loads(self.read(size, deadline))

    def step(self, pcm):
        assert pcm.shape == (1920,)
        payload = memoryview(pcm.astype('<f4', copy=False)).cast('B')
        while payload:
            count = self.proc.stdin.write(payload)
            if not count:
                raise IOError('PersonaPlex PCM pipe rejected input')
            payload = payload[count:]
        deadline = time.perf_counter() + 2
        key = self.read(1, deadline)
        if key == b'N':
            return None
        if key != b'P':
            raise ValueError('Invalid PersonaPlex PCM response')
        return np.frombuffer(self.read(1920 * 4, deadline), dtype='<f4')


def respond(bridge, speech, delay, events, cancel_ticks):
    inbound, outbound = CausalRate(3, 2), CausalRate(2, 3)
    epoch, last_tick = -1, None
    while not bridge.closed:
        item = bridge.receive(.25)
        if item is None:
            continue
        if item.epoch != epoch:
            if epoch >= 0:
                accepted = bridge.publish(epoch, ZERO, bridge.now())
                events.append({'event': 'retired_epoch_probe', 'tick': item.tick, 'epoch': epoch, 'accepted': accepted})
                if accepted:
                    raise RuntimeError('Retired speech was accepted')
            mute = delay if epoch >= 0 else 0
            epoch, last_tick = item.epoch, None
            inbound.reset()
            outbound.reset()
            captured = ready = np.zeros(0, np.float32)
        gap = last_tick is not None and item.tick != last_tick + 1
        last_tick = item.tick
        if item.tick in cancel_ticks or gap:
            bridge.request_cancel()
            events.append({'event': 'cancel_requested', 'epoch': epoch, 'tick': item.tick, 'time_s': bridge.now(),
                           'reason': 'scripted_demo' if item.tick in cancel_ticks else 'input_gap'})
            continue
        captured = np.concatenate((captured, inbound.push(item.partner.samples)))
        if len(captured) >= 1920:
            t0 = bridge.now()
            dec = speech.step(captured[:1920])
            captured = captured[1920:]
            events.append({'event': 'speech_step', 'tick': item.tick, 'epoch': epoch,
                           'capture_s': item.partner.source_s, 'done_s': bridge.now(),
                           'step_ms': 1000 * (bridge.now() - t0), 'pcm_generated': dec is not None,
                           'suppressed_at_cut': bool(mute)})
            if mute:
                mute -= 1
            elif dec is not None:
                ready = np.concatenate((ready, outbound.push(dec)))
        if len(ready) > 3 * HOP:
            raise RuntimeError('Speech playback chunks failed to drain within their fixed bound')
        if len(ready) >= HOP:
            stamp = bridge.now()
            if bridge.publish(epoch, np.clip(ready[:HOP], -1, 1), stamp):
                ready = ready[HOP:]
                events.append({'event': 'pcm_published', 'tick': item.tick, 'epoch': epoch, 'source_s': stamp})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--voice', type=Path, required=True)
    p.add_argument('--speech-python', type=Path, default=Path('.venv-gpu/bin/python'))
    p.add_argument('--tokenizer-dir', type=Path, help='local copy of the two hash-verified PersonaPlex tokenizers')
    p.add_argument('--speech-device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--input-device', default='pulse')
    p.add_argument('--output-device', default='pulse')
    p.add_argument('--device-label', default='unspecified')
    p.add_argument('--seconds', type=float, default=13)
    p.add_argument('--hold', type=float, default=1.30)
    p.add_argument('--input-latency', type=float, default=.10)
    p.add_argument('--output-latency', type=float, default=.10)
    p.add_argument('--prompt', help='Use a local system prompt instead of the pinned example prompt')
    p.add_argument('--cancel-at', type=float, action='append', default=[])
    p.add_argument('--auto-barge-in', action='store_true', help='Cancel on sustained partner overlap at the next callback')
    p.add_argument('--affect-mode', choices=('off', 'raw', 'calibrated'), default='off')
    p.add_argument('--gaze-cues', type=Path, help='Optional directions on the Samhita base-frame session clock')
    p.add_argument('--echo-calibration', type=Path, help='Optional calibrated playback-to-microphone impulse response')
    p.add_argument('--fixture', action='store_true')
    a = p.parse_args()
    if a.out.exists() or not a.voice.is_file():
        p.error('Out must be fresh and voice must be a local WAV')
    if a.fixture and a.speech_device != 'cpu' or not a.fixture and a.speech_device != 'cuda':
        p.error('Use CPU for the fixture or a single masked CUDA device for the released speech model')
    command = [str(a.speech_python.absolute()), '-m', 'dyaplex.pcm_speech', '--voice', str(a.voice.resolve()),
               '--device', a.speech_device, *(['--fixture'] if a.fixture else [])]
    if a.prompt is not None:
        command += ['--prompt', a.prompt]
    if a.tokenizer_dir is not None:
        command += ['--tokenizer-dir', str(a.tokenizer_dir.resolve())]
    bridge = SpeechBridge(capacity=8)
    events, errors = [], []
    worker_log = a.out.with_name(a.out.name + '-speech-worker.log')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with worker_log.open('xb') as log, SpeechWorker(command, log) as speech:
        manifest = speech.ready()
        speech_startup_s = time.perf_counter() - start
        if (manifest['rate'], manifest['hop']) != (24000, 1920):
            raise ValueError('Incompatible worker rate or hop')

        def produce():
            try:
                respond(bridge, speech, manifest['max_delay_ticks'], events, {round(t * 20) for t in a.cancel_at})
            except Exception as error:
                errors.append(repr(error))
                bridge.request_cancel()

        producer = Thread(target=produce, name='vera-personaplex-pcm')
        producer.start()
        def device_id(text):
            return int(text) if text.isdecimal() else text

        try:
            stats = run_device(None, a.out, device=(device_id(a.input_device), device_id(a.output_device)),
                               device_label=a.device_label, input_latency=a.input_latency, output_latency=a.output_latency,
                               hold=a.hold, speech=bridge, duration_s=a.seconds, warm_start=True, affect_mode=a.affect_mode,
                               gaze=DirectionTrack(a.gaze_cues) if a.gaze_cues is not None else None,
                               echo_path=a.echo_calibration, auto_barge_in=a.auto_barge_in)
        finally:
            bridge.close()
            producer.join()
    report = {'engine': manifest, 'events': events, 'errors': errors, 'speech_output': 'native_incremental_pcm',
              'speech_startup_s': speech_startup_s, 'resample_delay_ms_roundtrip': 1.25, 'hold_s': stats['hold_s']}
    (a.out / 'speech-engine.json').write_text(json.dumps(report, indent=2) + '\n')
    if errors:
        raise RuntimeError(errors[0])
    if speech.proc.returncode:
        raise RuntimeError(f'PersonaPlex worker exited with code {speech.proc.returncode}')


if __name__ == '__main__':
    main()
