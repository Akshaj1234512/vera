"""Run VERA from a PortAudio input and output pair using callback presentation timestamps."""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
from queue import Empty, Full, Queue
import resource
from threading import Condition, Event
import time

import numpy as np
import soundfile as sf

from a2f import load_audio
from duplex import (AudioChunk, BargeIn, Duplex, EXPERIMENTAL_RIGHT_PAD_MS, FaceWorker, FPS, HOP, HZ,
                    ROBOT_RMS_GATE, SR, SUBFRAMES, ZERO, load_affect, minimum_face_hold, percentiles, robot_audio_rms)
from echo import PlaybackEcho
from rig import CHANNELS, UNITS, Rig, lip_aperture
from stream import StreamingFace
from vera import parse_dialogue
from speech_ai.gaze import DirectionTrack, GazeController
from speech_ai.playback import PlaybackSlots


@dataclass(frozen=True)
class CallbackBlock:
    tick: int
    adc_first_s: float
    callback_s: float
    dac_first_s: float
    mic: np.ndarray
    playback: np.ndarray
    status: str
    cancelled: bool
    auto_cancelled: bool = False


@dataclass(frozen=True)
class SpeechInput:
    tick: int
    epoch: int
    partner: AudioChunk
    cancelled: bool


class SpeechBridge:
    """Bounded, session-local exchange with an independently running speech engine.

    The producer receives timestamped 16 kHz microphone blocks with ``receive``.
    It supplies completed 800-sample robot PCM blocks with ``publish`` and can
    request cancellation at the next audio callback. All times are session seconds.
    """

    def __init__(self, capacity=8):
        if capacity < 1:
            raise ValueError('Speech bridge capacity must be positive')
        self.capacity = capacity
        self.changed = Condition()
        self.inputs, self.outputs = deque(), deque()
        self.origin = None
        self.closed = self.cancel = False
        self.epoch, self.last_source = 0, -1.0
        self.stats = dict(input_overflows=0, stale_outputs=0, output_overflows=0, retired_outputs=0,
                          published=0, taken=0, input_high_water=0, output_high_water=0)

    def now(self):
        if self.origin is None:
            raise RuntimeError('Waiting for the device session clock')
        return time.perf_counter() - self.origin

    def receive(self, timeout):
        with self.changed:
            self.changed.wait_for(lambda: self.inputs or self.closed, timeout=timeout)
            return self.inputs.popleft() if self.inputs else None

    def publish(self, epoch, samples, source_s):
        """Return False for backpressure or retired output. Producers retain the turn epoch."""
        samples = np.asarray(samples, dtype=np.float32)
        if samples.shape != (HOP,) or not np.isfinite(samples).all():
            raise ValueError('Speech engine output must be finite mono 16 kHz PCM in 50 ms blocks')
        with self.changed:
            arrival = self.now()
            if not 0 <= source_s <= arrival:
                raise ValueError('Speech output source time must precede its arrival')
            if self.closed or self.cancel or epoch != self.epoch or source_s <= self.last_source:
                self.stats['stale_outputs'] += 1
                return False
            if len(self.outputs) >= self.capacity:
                self.stats['output_overflows'] += 1
                return False
            self.outputs.append(AudioChunk(source_s, arrival, samples.copy()))
            self.last_source = source_s
            self.stats['published'] += 1
            self.stats['output_high_water'] = max(self.stats['output_high_water'], len(self.outputs))
            return True

    def request_cancel(self):
        with self.changed:
            if not self.closed:
                self.cancel = True

    def _retire(self, epoch):
        if epoch > self.epoch:
            self.epoch, self.last_source = epoch, -1.0
            self.stats['retired_outputs'] += len(self.outputs)
            self.outputs.clear()
            self.inputs.clear()

    def callback_cancel(self, scripted=False):
        with self.changed:
            cancel = scripted or self.cancel
            if cancel:
                self.cancel = False
                self._retire(self.epoch + 1)
            return cancel

    def exchange(self, message, admission):
        with self.changed:
            self._retire(message.epoch)
            if message.epoch != self.epoch:
                # The callback already advanced to a newer generation epoch.
                return None
            if len(self.inputs) >= self.capacity:
                self.stats['input_overflows'] += 1
                self.inputs.popleft()
            self.inputs.append(message)
            self.stats['input_high_water'] = max(self.stats['input_high_water'], len(self.inputs))
            self.changed.notify()
            if self.outputs and self.outputs[0].arrival_s <= admission:
                self.stats['taken'] += 1
                return self.outputs.popleft()
            return None

    def close(self):
        with self.changed:
            self.closed = True
            self.inputs.clear()
            self.changed.notify_all()


class PlaybackTransport(PlaybackSlots):
    def __init__(self, capacity):
        super().__init__(capacity, empty=ZERO)


def run_device(own, out, *, device, hold=1.25, input_latency=0.03, output_latency=0.08,
               partner_age=0.15, provider='cpu', a2e_enabled=False, threads=4, profile='full',
               listener='none', cancel=(), dialogue=(), device_label='unspecified', affect_mode=None, warm_start=False,
               speech=None, duration_s=None, gaze=None, prefetch_noise=False, echo_path=None, auto_barge_in=False,
               right_pad_ms=0, signal_first_callback=False, reuse_silent_start=False):
    import sounddevice as sd

    if not math.isfinite(partner_age) or partner_age <= 0:
        raise ValueError('partner age must be positive and finite')
    mode = affect_mode or ('calibrated' if a2e_enabled else 'off')
    min_hold = minimum_face_hold(hold, right_pad_ms, mode)
    echo = PlaybackEcho(echo_path, SR, HOP) if echo_path is not None else None
    if speech is None:
        n = len(own) // HOP
    else:
        if own is not None or duration_s is None or not math.isfinite(duration_s) or duration_s <= 0:
            raise ValueError('Engine mode requires a bounded duration and no robot WAV')
        n = round(duration_s * HZ)
    if n < 1:
        raise ValueError('Expected at least one complete 50 ms robot PCM block')
    out.mkdir(parents=True, exist_ok=False)
    startup = time.perf_counter()
    a2e, calibration = load_affect(mode, provider, threads)
    rig = Rig()
    face = StreamingFace(rig=rig, seed=0, provider=provider, threads=threads, right_pad_ms=right_pad_ms,
                         reuse_silent_start=reuse_silent_start)
    a2f_warm_s = face.warm_start() if warm_start else 0.0
    startup = time.perf_counter() - startup
    transport = PlaybackTransport(math.ceil(hold * HZ) + 2)
    worker = FaceWorker(face, a2e, calibration, paced=True, prefetch_noise=prefetch_noise)
    engine = Duplex(worker, hold, profile, listener=listener, transport=transport, gaze=GazeController() if gaze else None,
                    minimum_hold_s=min_hold)
    ticks = n + engine.hold
    cancellations = {round(s * HZ) for s in cancel}
    labels = {round(s * HZ): label for s, label in dialogue}
    events = Queue(maxsize=16)
    stopped = []
    callback_tick = 0
    drain_ticks, drain_status = 0, []
    drained = Event()
    start = time.perf_counter()
    if speech is not None:
        speech.origin = start
    adc_age = []
    callbacks, output_times, admitted, sent, captured, dropouts = [], [], [], [], [], []
    commanded, ready, control_clock, emitted, phase = [], [], [], [], []
    generation_s, admission_arrival_s, cancellations_seen, gaze_active = [], [], [], []
    processed_partner, echo_ignored = [], 0
    barge = BargeIn() if auto_barge_in else None
    cancel_requested = Event()
    barge_events, barge_applied, suppressed = [], [], 0

    def callback(inputs, output, frames, clocks, status):
        nonlocal callback_tick
        if frames != HOP:
            stopped.append(f'Unexpected callback frame count {frames}')
            output.fill(0)
            drained.set()
            raise sd.CallbackAbort
        if callback_tick >= ticks:
            # Keep the device streaming silence long enough to present buffered speech.
            output.fill(0)
            if status:
                drain_status.append((callback_tick, str(status)))
            if callback_tick >= ticks + drain_ticks:
                drained.set()
                raise sd.CallbackStop
            callback_tick += 1
            return
        now = time.perf_counter() - start
        input_time = now + (clocks.inputBufferAdcTime - clocks.currentTime)
        output_time = now + (clocks.outputBufferDacTime - clocks.currentTime)
        auto_cancel = cancel_requested.is_set()
        if auto_cancel:
            cancel_requested.clear()
        cancel_now = auto_cancel or callback_tick in cancellations
        if speech is not None:
            cancel_now = speech.callback_cancel(cancel_now)
        block = transport.take(callback_tick, cancel_now)
        output[:, 0] = block
        event = CallbackBlock(callback_tick, input_time, now, output_time, inputs[:, 0].copy(), block,
                              str(status), cancel_now, auto_cancel)
        try:
            events.put_nowait(event)
        except Full:
            stopped.append('Audio callback queue full')
            raise sd.CallbackAbort
        callback_tick += 1

    try:
        with sd.Stream(device=device, channels=1, samplerate=SR, blocksize=HOP, dtype='float32',
                       latency=(input_latency, output_latency), callback=callback) as stream:
            negotiated_latency = stream.latency
            drain_ticks = math.ceil(negotiated_latency[1] * HZ - 1e-8) + 1
            for tick in range(ticks):
                try:
                    packet = events.get(timeout=2)
                except Empty as error:
                    raise RuntimeError(stopped[0] if stopped else 'Timed out waiting for the audio device') from error
                if packet.tick != tick or not np.isfinite([packet.adc_first_s, packet.dac_first_s]).all():
                    raise RuntimeError('Audio callback clock discontinuity')
                if tick == 0 and signal_first_callback:
                    marker = out / 'audio-callback-ready.json'
                    pending_marker = marker.with_suffix('.tmp')
                    pending_marker.write_text(json.dumps({'audio_callback_s': packet.callback_s,
                                                           'estimated_dac_s': packet.dac_first_s}) + '\n')
                    pending_marker.replace(marker)
                adc_end = packet.adc_first_s + HOP / SR
                adc_age.append(packet.callback_s - adc_end)
                callbacks.append(packet.callback_s)
                output_times.append(packet.dac_first_s)
                sent.append(packet.playback)
                captured.append(packet.mic)
                if packet.status:
                    dropouts.append((tick, packet.status))
                admitted_at = time.perf_counter() - start
                admitted.append(admitted_at)
                # Audio supplied by the callback has already arrived, even when an ALSA plugin
                # estimates capture completion later. Keep both clocks for the report.
                capture_end = max(0.0, min(adc_end, packet.callback_s))
                filtered = packet.mic
                if echo is not None:
                    if packet.status or adc_end > packet.callback_s:
                        echo_ignored += 1
                    else:
                        filtered = echo.remove(filtered, packet.adc_first_s)
                    if not packet.status:
                        echo.record(packet.dac_first_s, packet.playback)
                    processed_partner.append(filtered)
                partner = AudioChunk(capture_end, packet.callback_s, filtered)
                label = labels.get(tick)
                if barge:
                    event = barge.observe(None if packet.status else partner, bool(np.any(packet.playback)),
                                          admitted_at, partner_age)
                    if event is not None:
                        barge_events.append({'event': event, 'tick': tick, 'capture_end_s': capture_end,
                                             'decision_s': time.perf_counter() - start})
                    if event == 'requested':
                        cancel_requested.set()
                    if packet.auto_cancelled:
                        barge_applied.append({'tick': tick, 'callback_s': packet.callback_s,
                                              'estimated_dac_s': packet.dac_first_s})
                if speech is None:
                    x = own[tick * HOP:(tick + 1) * HOP] if tick < n else ZERO
                    generated = AudioChunk(admitted_at, admitted_at, x)
                elif tick < n:
                    message = SpeechInput(tick, engine.epoch + int(packet.cancelled), partner, packet.cancelled)
                    generated = speech.exchange(message, admitted_at)
                else:
                    generated = None
                if barge:
                    allowed = barge.allow(generated)
                    if allowed is None:
                        if generated is not None:
                            suppressed += int(robot_audio_rms(generated.samples) > ROBOT_RMS_GATE)
                        if barge.suspended:
                            label = None
                    generated = allowed
                if packet.cancelled:
                    cancellations_seen.append(tick)
                generation_s.append(generated.source_s if generated is not None else np.nan)
                admission_arrival_s.append(generated.arrival_s if generated is not None else np.nan)
                played = AudioChunk(packet.callback_s, packet.callback_s, packet.playback)
                _, state = engine.begin_tick(generated, partner, packet.cancelled, label, played,
                                             admission_s=admitted_at, partner_max_age_s=partner_age)
                phase.append(state)
                for j in range(SUBFRAMES):
                    presentation = packet.dac_first_s + j / FPS
                    time.sleep(max(0.0, start + presentation - time.perf_counter()))
                    boundary = time.perf_counter() - start
                    q, motion_ready, _ = engine.frame(tick * SUBFRAMES + j, start, control_time_s=boundary,
                                                      direction=gaze.arrived(boundary) if gaze else None)
                    control_clock.append(boundary)
                    commanded.append(q)
                    ready.append(motion_ready)
                    emitted.append(time.perf_counter() - start)
                    gaze_active.append(engine.sink.gaze.active if gaze else False)
            if not drained.wait(drain_ticks / HZ + 2):
                raise RuntimeError('Timed out waiting for the audio device to drain')
            if stopped:
                raise RuntimeError(stopped[0])
    finally:
        if speech is not None:
            speech.close()
        worker.close()

    clock = np.arange(len(commanded)) / FPS
    actual_clock = (np.array(output_times)[:, None] + np.arange(SUBFRAMES) / FPS).ravel()
    commanded, emitted, ready = np.asarray(commanded), np.asarray(emitted), np.asarray(ready)
    own_active = np.repeat(np.any(np.asarray(sent) != 0, axis=1), SUBFRAMES)
    allowed_dt = np.minimum(np.diff(control_clock), 1 / FPS)
    travel = np.abs(np.diff(commanded, axis=0))
    speed_count = int(np.count_nonzero(travel > allowed_dt[:, None] * engine.sink.speed + 1e-7))
    position_count = int(np.count_nonzero((commanded < engine.sink.low - 1e-7) | (commanded > engine.sink.high + 1e-7)))
    lateness = emitted - actual_clock
    lead = actual_clock - ready
    face_available = np.isfinite(lead)
    sim = rig.simulate(commanded, FPS, measure_gaze=gaze is not None)
    np.savez_compressed(out / 'control.npz', time_s=clock, commanded_q=commanded,
                        channels=CHANNELS, units=[UNITS[j] for j in CHANNELS],
                        estimated_dac_s=actual_clock, audio_callback_s=callbacks, adc_block_age_s=adc_age,
                        own_admission_s=admitted, control_boundary_s=control_clock,
                        robot_pcm_source_s=generation_s, robot_pcm_arrival_s=admission_arrival_s,
                        command_emitted_s=emitted, face_ready_s=ready, phases=phase,
                        own_active=own_active, face_available=face_available, hold_s=engine.hold / HZ, gaze_active=gaze_active)
    np.savez_compressed(out / 'simulation.npz', time_s=clock + 1 / FPS, realized_q=sim['measured'],
                        channels=CHANNELS, landmarks_m=sim['landmarks'], landmark_names=rig.landmark_names,
                        lip_aperture_m=lip_aperture(sim['landmarks']), **({'eye_axis': sim['eye_axis']} if gaze else {}))
    sf.write(out / 'playback.wav', np.stack((np.concatenate(sent), np.concatenate(captured)), axis=1), SR)
    if echo is not None:
        sf.write(out / 'partner-processed.wav', np.concatenate(processed_partner), SR, subtype='FLOAT')
    has_speech = np.any(np.asarray(sent[engine.hold:]) != 0, axis=1)
    source_to_dac = np.asarray(output_times)[engine.hold:] - np.asarray(generation_s)[:n]
    report = {'mode': 'portaudio_duplex', 'device_label': device_label, 'device': device, 'provider': provider,
              'placement': getattr(face.m.session, 'placement', None),
              'clock': 'PortAudio backend ADC and DAC estimates in perf_counter session seconds',
              'profile': profile, 'ort_threads': threads, 'startup_s': startup, 'a2f_warm_start_s': a2f_warm_s,
              'hold_s': engine.hold / HZ,
              'a2f_experimental_right_pad_ms': right_pad_ms,
              'a2f_max_window_lookahead_ms': face.max_window_lookahead_ms,
              'a2f_silent_start_cache': reuse_silent_start, 'a2f_silent_start_cache_hits': face.silent_start_hits,
              'negotiated_latency_s': negotiated_latency, 'partner_max_age_s': partner_age,
              'silent_drain_blocks': drain_ticks, 'silent_drain_audio_status': drain_status,
              'source_s': n / HZ, 'a2e_enabled': a2e is not None, 'animation_affect_mode': mode,
              'a2e_release': a2e.provenance if a2e is not None else None,
              'noise_prefetch': prefetch_noise, 'face_job_queue_high_water': worker.max_jobs,
              'inline_noise_ms': percentiles(1000 * np.array(face.noise_s)),
              'prefetched_noise_ms': percentiles(1000 * np.array(face.prefetch_s)),
              'window_compute_ms': percentiles(1000 * np.array(face.compute_s)),
              'animation_controls': list(worker.profile['animation_controls']),
              'a2e_applications': list(worker.profile['affect_events']),
              'listener': listener, 'listener_nods': list(engine.listener_nods),
              'gaze_source': gaze.source if gaze else None,
              'echo_calibration': {'path': str(echo_path), 'ignored_callback_blocks': echo_ignored,
                                   **echo.stats} if echo is not None else None,
              'frames': len(clock), 'speaking_frames': int(own_active.sum()),
              'speaking_missing_by_command': int((own_active & ~face_available).sum()),
              'speaking_missing_by_dac': int((own_active & (~face_available | (lead < 0))).sum()),
              'late_over_5ms': int((lateness > .005).sum()),
              'longest_late_frames': int(np.diff(np.flatnonzero(np.r_[True, lateness <= .005, True])).max() - 1),
              'command_minus_dac_ms': percentiles(1000 * lateness),
              'speaking_face_lead_at_dac_ms': percentiles(1000 * lead[own_active]),
              'command_from_adc_capture_ms': percentiles(1000 * (emitted[::SUBFRAMES] - callbacks + adc_age)),
              'adc_block_age_ms': percentiles(1000 * np.array(adc_age)), 'audio_status': dropouts,
              'adc_end_estimated_after_callback_blocks': int(np.count_nonzero(np.asarray(adc_age) < 0)),
              'scheduled_own_admission_to_dac_ms': percentiles(1000 * (np.asarray(output_times)[engine.hold:] -
                                                                      np.asarray(admitted)[:n])),
              'robot_audio_origin': 'incremental_speech_engine' if speech is not None else 'recorded_robot_wav',
              'active_robot_pcm_source_to_dac_ms': percentiles(1000 * source_to_dac[has_speech]),
              'speech_bridge': dict(speech.stats) if speech is not None else None,
              'cancellation_ticks': cancellations_seen,
              'barge_in': None if barge is None else {'settings': barge.settings(), 'events': barge_events,
                                                     'applied': barge_applied, 'suppressed_robot_speech_blocks': suppressed},
              'phase_seconds': {value: phase.count(value) / HZ for value in sorted(set(phase))},
              'input_rejected': engine.drop_input, 'playback_receipts_rejected': engine.drop_playback,
              'playback_mismatch': engine.playback_mismatch,
              'transport_rejected': engine.transport_rejected,
              'transport_rejections_by_reason': transport.rejection_counts(),
              'command_position_violations': position_count, 'command_slew_violations': speed_count,
              'canceled_blocks': engine.cancelled_blocks, 'worker_errors': list(worker.profile['errors']),
              'host_peak_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
              'simulation': sim['report']}
    (out / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('own', type=Path, help='Robot audio provided to the controller one block per audio callback')
    p.add_argument('--input-device', required=True)
    p.add_argument('--output-device', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device-label', default='unspecified')
    p.add_argument('--signal-first-callback', action='store_true', help='Write the device-ready marker after the first audio callback')
    p.add_argument('--provider', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--hold', type=float, default=1.25)
    p.add_argument('--start', type=float, default=0)
    p.add_argument('--seconds', type=float)
    p.add_argument('--gain', type=float, default=1)
    p.add_argument('--input-latency', type=float, default=0.03)
    p.add_argument('--output-latency', type=float, default=0.08)
    p.add_argument('--partner-max-age', type=float, default=0.15)
    p.add_argument('--profile', default='full')
    p.add_argument('--listener', choices=('none', 'pause'), default='none')
    p.add_argument('--a2e', action='store_true')
    p.add_argument('--affect-mode', choices=('off', 'raw', 'calibrated'), help='Audio2Emotion input to A2F motion')
    p.add_argument('--warm-start', action='store_true', help='Warm A2F before opening the audio device')
    p.add_argument('--reuse-silent-start', action='store_true', help='Reuse the neutral left-padding state across utterances')
    p.add_argument('--prefetch-noise', action='store_true', help='Prepare seeded noise outside the next window deadline')
    p.add_argument('--experimental-right-pad-ms', type=int, choices=EXPERIMENTAL_RIGHT_PAD_MS, default=0,
                   help='Zero unavailable right-context samples while retaining the standard center crop')
    p.add_argument('--gaze-cues', type=Path, help='Optional directions on the Samhita base-frame session clock')
    p.add_argument('--echo-calibration', type=Path, help='Optional calibrated playback-to-microphone impulse response')
    p.add_argument('--cancel-at', action='append', type=float, default=[], help='Cancel immediately at device session time')
    p.add_argument('--auto-barge-in', action='store_true', help='Cancel on sustained partner overlap at the next callback')
    p.add_argument('--dialogue')
    a = p.parse_args()
    lo = round(SR * a.start)
    hi = None if a.seconds is None else lo + round(SR * a.seconds)
    audio = np.clip(a.gain * load_audio(a.own)[lo:hi], -1, 1).astype(np.float32)
    name = lambda value: int(value) if value.isdecimal() else value
    metrics = run_device(audio, a.out, device=(name(a.input_device), name(a.output_device)),
                         provider=a.provider, a2e_enabled=a.a2e, affect_mode=a.affect_mode, threads=a.threads, hold=a.hold,
                         input_latency=a.input_latency, output_latency=a.output_latency,
                         partner_age=a.partner_max_age, profile=a.profile, cancel=a.cancel_at,
                         dialogue=parse_dialogue(a.dialogue), device_label=a.device_label, listener=a.listener,
                         warm_start=a.warm_start, gaze=DirectionTrack(a.gaze_cues) if a.gaze_cues is not None else None,
                         prefetch_noise=a.prefetch_noise, echo_path=a.echo_calibration, auto_barge_in=a.auto_barge_in,
                         right_pad_ms=a.experimental_right_pad_ms, signal_first_callback=a.signal_first_callback,
                         reuse_silent_start=a.reuse_silent_start)
    print(json.dumps({k: v for k, v in metrics.items() if k != 'simulation'}, indent=2))


if __name__ == '__main__':
    main()
