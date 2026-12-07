"""Present paired native DyaPlex speech and motion through a PortAudio device."""
from dataclasses import dataclass
import json
from queue import Empty, Full, Queue
import resource
from threading import Event, Thread
import time

import numpy as np

from speech_ai.embodiment import CHANNELS, UNITS
from speech_ai.face_clock import FaceTarget
from speech_ai.playback import PCM_ARTICULATION, ROBOT_RMS_GATE, PlaybackSlots, robot_audio_rms


@dataclass(frozen=True)
class Output:
    pcm: np.ndarray
    q: np.ndarray
    motion_frame: int
    epoch: int
    ready_s: float


@dataclass(frozen=True)
class Callback:
    tick: int
    adc_s: float
    dac_s: float
    received_s: float
    mic: np.ndarray
    output: Output | None
    epoch: int
    cancel: bool
    resume: bool
    status: str


def run_device(engine, out, sink, profile, source, *, device, seconds, cancellations=(), resumes=(),
               gaze=None, hold_blocks=4, latency=.18, partner_face=None):
    """Process captured PCM incrementally and use only the callback's chosen pair for motion."""
    import sounddevice as sd
    import soundfile as sf
    from .live_face import save_simulation

    if not 1 <= hold_blocks <= 10 or not np.isfinite([seconds, latency]).all() or seconds < .08 or latency <= 0:
        raise ValueError('Device replay needs a valid duration, audio latency and one to ten hold blocks')
    dt = engine.hop / engine.rate
    n = int(seconds / dt + 1e-9)
    if any(not 0 <= tick < n for tick in set(cancellations) | set(resumes)):
        raise ValueError('Device cancellation and resume times must fall within input duration')
    inference_ticks = n + engine.gen.max_delay
    # Keep the stream open with silence while the backend drains its final audio buffers.
    drain_blocks = int(np.ceil(latency / dt)) + 3
    total_ticks = inference_ticks + hold_blocks + drain_blocks
    # Only the callback selects a PCM block. Its face target travels in the same slot.
    slots = PlaybackSlots(hold_blocks + 2)
    processing, actual = Queue(maxsize=6), Queue(maxsize=16)
    ready, stopped = Event(), Event()
    results, errors = [], []   # bounded by the requested session duration
    progress = 0
    zero = np.zeros(engine.hop, np.float32)
    start_wall = time.perf_counter()

    def process():
        try:
            with engine:
                ready.set()
                last_capture = -1.0
                while not stopped.is_set():
                    try:
                        pkt = processing.get(timeout=.10)
                    except Empty:
                        continue
                    capture = max(0.0, min(pkt.adc_s + dt, pkt.received_s))
                    fallback = capture <= last_capture or pkt.adc_s + dt > pkt.received_s
                    if fallback:
                        capture = pkt.received_s
                    last_capture = capture
                    pcm = pkt.mic if pkt.tick < n and not pkt.status else zero
                    cue = {}
                    admission = pkt.received_s
                    ingress_s = None
                    if partner_face is not None and pkt.tick < n:
                        before_ingress = time.perf_counter()
                        cue = partner_face.poll(capture, start_wall)
                        after_ingress = time.perf_counter()
                        admission = after_ingress - start_wall
                        ingress_s = after_ingress - before_ingress
                    result = engine.push(pcm, capture, admission, cancel=pkt.cancel, resume=pkt.resume, **cue)
                    now = time.perf_counter() - start_wall
                    start_tick, accepted = pkt.tick + hold_blocks, None
                    if result['pcm'] is not None:
                        block = Output(np.clip(result['pcm'], -1, 1), result['face_q'],
                                       result['presented_motion_frame'], pkt.epoch, now)
                        accepted = slots.publish(start_tick, block, pkt.epoch)
                    results.append({'capture_tick': pkt.tick, 'capture_s': capture, 'capture_clock_fallback': fallback,
                                    'ready_s': now, 'compute_s': result['compute_s'], 'face_decode_s': result['face_decode_s'],
                                    'epoch': pkt.epoch,
                                    'proposed_playback_tick': start_tick, 'published': accepted,
                                    'decoded_audio': result['decoded_audio'], 'motion_frame': result['presented_motion_frame'],
                                    'speech_source_motion_frame': result['speech_source_motion_frame'],
                                    'partner_face_valid': result['partner_face_valid'],
                                    'partner_source_s': cue.get('partner_source_s'),
                                    'partner_arrival_s': cue.get('partner_arrival_s'), 'admission_s': admission,
                                    'partner_ingress_s': ingress_s,
                                    'partner_codes': cue['partner_codes'].tolist() if result['partner_face_valid'] else None,
                                    'suppressed_frame': result['blocked_motion_frame']})
        except Exception as exc:
            errors.append(repr(exc))
            stopped.set()
            ready.set()

    def callback(inputs, output, frames, times, status):
        nonlocal progress
        output.fill(0)
        if stopped.is_set():
            raise sd.CallbackAbort
        if progress == total_ticks:
            raise sd.CallbackStop
        if frames != engine.hop:
            errors.append(f'Unexpected callback size {frames}')
            raise sd.CallbackAbort
        now = time.perf_counter() - start_wall
        adc = now + times.inputBufferAdcTime - times.currentTime
        dac = now + times.outputBufferDacTime - times.currentTime
        if not np.isfinite([adc, dac]).all():
            errors.append('Nonfinite PortAudio capture or playback clock')
            raise sd.CallbackAbort
        cancel = progress in cancellations
        value = slots.take(progress, cancel)
        out_bad = status.output_underflow or status.output_overflow
        if out_bad:
            value = None
        if value is not None:
            output[:, 0] = value.pcm
        pkt = Callback(progress, adc, dac, now, inputs[:, 0].copy(), value, slots.epoch,
                       cancel, progress in resumes, str(status))
        try:
            actual.put_nowait(pkt)
            if progress < inference_ticks:
                processing.put_nowait(pkt)
        except Full:
            output.fill(0)
            errors.append('Device input or presentation queue exhausted')
            stopped.set()
            raise sd.CallbackAbort
        progress += 1

    def receive(timeout):
        try:
            return actual.get(timeout=timeout)
        except Empty as exc:
            raise RuntimeError(errors[-1] if errors else 'Timed out waiting for the PortAudio callback') from exc

    worker = Thread(target=process, name='vera-dyaplex')
    worker.start()
    packets, commands, used, emission, gaze_active, robot_voice = [], [], [], [], [], []
    try:
        if not ready.wait(timeout=60) or errors:
            raise RuntimeError(errors[-1] if errors else 'Timed out warming DyaPlex streaming state')
        startup = time.perf_counter() - start_wall
        with sd.Stream(device=device, channels=1, samplerate=engine.rate, blocksize=engine.hop,
                       dtype='float32', latency=(latency, latency), callback=callback) as stream:
            negotiated_latency = stream.latency
            current = receive(3)
            packets.append(current)
            origin = max(0.0, current.dac_s)
            deadlines = origin + np.arange(int(np.ceil(total_ticks * dt * 20 - 1e-9))) / 20
            for deadline in deadlines:
                time.sleep(max(0.0, start_wall + deadline - time.perf_counter()))
                emitted = time.perf_counter() - start_wall
                # Do not use a later callback or future presentation interval.
                while packets[-1].dac_s <= deadline and packets[-1].tick + 1 < total_ticks:
                    try:
                        new = actual.get_nowait()
                    except Empty:
                        break
                    if new.dac_s <= packets[-1].dac_s:
                        raise RuntimeError('Playback timestamps have moved backwards')
                    packets.append(new)
                previous = current.tick
                if packets[-1].dac_s <= deadline:
                    current = packets[-1]
                elif len(packets) > 1 and packets[-2].dac_s <= deadline:
                    current = packets[-2]
                value = current.output
                target = None
                tick = -1
                active = False
                if current.cancel and current.tick != previous:
                    sink.invalidate()
                if value is not None and current.dac_s <= deadline < current.dac_s + dt:
                    sub = int(deadline - current.dac_s >= .04)
                    target = FaceTarget(current.dac_s + sub * .04, value.ready_s, value.q[sub])
                    active = robot_audio_rms(value.pcm.reshape(2, -1)[sub]) > ROBOT_RMS_GATE
                    tick = current.tick
                else:
                    sink.invalidate()
                q, valid = sink.step(emitted, target, max_step_s=.05, direction=gaze.arrived(emitted) if gaze else None,
                                     articulation_active=active)
                commands.append(q)
                used.append(tick if valid else -1)
                gaze_active.append(sink.gaze.active if gaze else False)
                robot_voice.append(active)
                emission.append(time.perf_counter() - start_wall)
            while len(packets) < total_ticks:
                packets.append(receive(3))
    finally:
        stopped.set()
        worker.join(timeout=8)
    if worker.is_alive() or errors:
        raise RuntimeError(errors[-1] if errors else 'Device inference worker did not terminate')

    emission = np.asarray(emission)
    clock = np.arange(len(commands)) / 20
    rendered = np.concatenate([p.output.pcm if p.output is not None else zero for p in packets])
    captured = np.concatenate([p.mic for p in packets])
    sf.write(out / 'duplex.wav', np.column_stack((rendered, captured)), engine.rate)
    np.savez_compressed(out / 'control.npz', time_s=clock, commanded_q=commands, channels=CHANNELS,
                        units=[UNITS[j] for j in CHANNELS], command_emitted_s=emission, estimated_dac_s=deadlines,
                        playback_block_tick=used, gaze_active=gaze_active, playback_own_active=robot_voice)
    save_simulation(out, profile, clock, commands, gaze is not None)
    frames = [{'tick': p.tick, 'adc_first_s': p.adc_s, 'dac_first_s': p.dac_s, 'callback_s': p.received_s,
               'epoch': p.epoch, 'cancel': p.cancel, 'resume': p.resume, 'status': p.status,
               'motion_frame': p.output.motion_frame if p.output is not None else None,
               'ready_s': p.output.ready_s if p.output is not None else None} for p in packets]
    report = {**source, 'mode': 'portaudio_duplex', 'clock': 'PortAudio backend ADC and DAC estimates in session seconds',
              'partner_face': {'mode': 'absent'} if partner_face is None else {**partner_face.source, 'counts': partner_face.stats},
              'articulation_gate': PCM_ARTICULATION, 'robot_rms_gate': ROBOT_RMS_GATE,
              'face_decoder': engine.face_decoder.implementation,
              'profile': profile, 'device': device, 'startup_s': startup, 'negotiated_latency_s': negotiated_latency,
              'seconds_input': n * dt, 'hold_blocks': hold_blocks, 'output_drain_blocks': drain_blocks,
              'speech_token_delay': engine.gen.max_delay,
              'ticks_played_with_face': sum(p.output is not None for p in packets),
              'produced_pairs_rejected_by_callback_slots': sum(row['published'] is False for row in results),
              'peak_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
              'command_minus_dac_ms_p50_p95_p99': np.percentile(1000 * (emission - deadlines), (50, 95, 99)).tolist(),
              'commands_over_5ms': int(np.count_nonzero(emission - deadlines > .005)),
              'capture_and_playback': frames, 'inference': results}
    (out / 'device.json').write_text(json.dumps(report, indent=2) + '\n')
    return report
