"""Clocked two-channel VERA replay with the same incremental controller used by a live caller."""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
from queue import Empty, Full, Queue
import resource
from threading import Thread
import time

import numpy as np
import soundfile as sf

from a2f import load_audio
from echo import PlaybackEcho
from rig import CHANNELS, Rig, UNITS, lip_aperture
from speech_ai.embodiment import GROUPS
from speech_ai.face_clock import FaceSink, FaceTarget
from speech_ai.gaze import DirectionTrack, GazeController
from speech_ai.playback import ROBOT_RMS_GATE, robot_audio_rms
from stream import StreamingFace
from vera import Activity, Blinks, EmotionPolicy, Head, RuleListener, load_calibration
import emotion as EM

SR, FPS, HZ = 16000, 60, 20
HOP, SUBFRAMES = SR // HZ, FPS // HZ
EXPERIMENTAL_RIGHT_PAD_MS = (0, 50, 100, 150, 200)
ART = np.array([CHANNELS.index(j) for j in (*GROUPS['jaw'], *GROUPS['mouth'])])
ZERO = np.zeros(HOP, np.float32)


@dataclass(frozen=True)
class AudioChunk:
    source_s: float  # end of capture / generation on the session clock
    arrival_s: float
    samples: np.ndarray

    def admitted(self, now, max_age=0.15):
        if (0 <= self.source_s <= self.arrival_s <= now + 1e-8 and now - self.source_s <= max_age
                and self.samples.shape == (HOP,) and np.isfinite(self.samples).all()):
            return self.samples.astype(np.float32, copy=True)
        return None


class AudioAdmission:
    """Accept source blocks once, in timestamp order, on one session channel."""

    def __init__(self):
        self.last_source_s = -1.0

    def take(self, chunk, now, max_age=0.15):
        if chunk is None or chunk.source_s <= self.last_source_s:
            return None
        pcm = chunk.admitted(now, max_age)
        if pcm is not None:
            self.last_source_s = chunk.source_s
        return pcm


class BargeIn:
    """Causal sustained overlap gate. Missing microphone blocks never authorize a restart."""

    min_db = -42.0
    active_blocks = 5
    quiet_blocks = 5
    window_blocks = 7

    def __init__(self):
        self.activity = Activity(hang_s=0)
        self.capture = AudioAdmission()
        self.overlap = deque(maxlen=self.window_blocks)
        self.quiet = 0
        self.suspended = False
        self.release_s = 0.0

    def observe(self, partner, playing, now, max_age=0.15):
        pcm = self.capture.take(partner, now, max_age)
        if pcm is None:
            self.quiet = 0
            self.overlap.clear()
            return None
        active = self.activity.push(pcm) and self.activity.db >= self.min_db
        if self.suspended:
            self.quiet = 0 if active else self.quiet + 1
            if self.quiet >= self.quiet_blocks:
                self.suspended = False
                self.release_s = now
                return 'released'
        else:
            self.overlap.append(playing and active)
            if playing and active and sum(self.overlap) >= self.active_blocks:
                self.suspended = True
                self.quiet = 0
                self.overlap.clear()
                return 'requested'
        return None

    def allow(self, generated):
        return generated if (generated is not None and not self.suspended
                             and generated.source_s >= self.release_s) else None

    def settings(self):
        return {key: getattr(self, key) for key in ('min_db', 'active_blocks', 'quiet_blocks', 'window_blocks')}


class FaceWorker:
    def __init__(self, face, a2e=None, calibration=None, paced=False, seed=0, *, prefetch_noise=False):
        self.face, self.a2e, self.calibration = face, a2e, calibration
        self.seed, self.epoch = seed, -1
        self.minimum_epoch = 0
        self.paced = paced
        self.prefetch_noise = prefetch_noise
        self.max_jobs = 0
        self.pending = None
        self.executor = ThreadPoolExecutor(1) if paced and a2e is not None else None
        self.jobs, self.results = Queue(maxsize=32), Queue(maxsize=32)
        self.profile = {'a2e': deque(maxlen=2048), 'errors': deque(maxlen=32),
                        'affect_events': deque(maxlen=2048), 'animation_controls': deque(maxlen=2048)}
        if a2e is not None:
            if a2e.rate != SR or set(a2e.emotions) != set(EM.A2E_EMOTIONS) or len(a2e.emotions) != len(EM.A2E_EMOTIONS):
                raise ValueError('A2E metadata does not match the animation policy sample rate and channels')
            self.affect_order = [a2e.emotions.index(name) for name in EM.A2E_EMOTIONS]
        if paced:
            self.thread = Thread(target=self._work, name='vera-a2f', daemon=False)
            self.thread.start()

    def _work(self):
        while (job := self.jobs.get()) is not None:
            if job[0] < self.minimum_epoch:
                continue
            try:
                result = self._run(job)
                self.results.put_nowait(result)
                if self.prefetch_noise and job[0] >= self.minimum_epoch:
                    # Publish the completed window first. The next window's
                    # noise depends on the seed only, so it can use lookahead time.
                    self.face.prefetch_noise()
            except Exception as error:
                self.profile['errors'].append(str(error))

    def submit(self, job):
        if not self.paced:
            self.results.put_nowait(self._run(job))
            return True
        try:
            self.jobs.put_nowait(job)
            self.max_jobs = max(self.max_jobs, self.jobs.qsize())
            return True
        except Full:
            self.profile['errors'].append('face input queue full')
            return False

    def invalidate_before(self, epoch):
        self.minimum_epoch = epoch

    def _infer_affect(self, x, strength):
        start = time.perf_counter()
        z = np.asarray(self.a2e.session.run(None, {self.a2e.input_name: x[None]})[0]).reshape(1, -1)
        self.profile['a2e'].append(time.perf_counter() - start)
        if z.shape[1] != len(self.affect_order) or not np.isfinite(z).all():
            raise ValueError('A2E produced an invalid animation-control vector')
        return EM.a2f_weights(z[:, self.affect_order], calibration=self.calibration, strength=strength)[0]

    def _run(self, job):
        epoch, play_tick, tick, audio, label, active = job
        if epoch != self.epoch:
            self.face.reset(self.seed)
            self.epoch, self.origin = epoch, play_tick * SUBFRAMES
            self.policy = EmotionPolicy()
            self.audio = np.zeros(0, np.float32)
            self.updated = self.submitted = -1000
        if label is not None:
            self.policy.dialogue = None if label == 'neutral' else label
        if self.a2e is not None:
            n = self.a2e.buffer_len
            self.audio = np.concatenate((self.audio, audio))[-n:]
            if self.pending is not None and self.pending[0].done():
                future, old_epoch, at = self.pending
                self.pending = None
                try:
                    update = future.result()
                    if old_epoch == epoch and tick - at <= HZ and active:
                        self.policy.set_own(update)
                        self.updated = tick
                        self.profile['affect_events'].append((epoch, at / HZ, tick / HZ, 'applied'))
                    else:
                        self.profile['affect_events'].append((old_epoch, at / HZ, tick / HZ, 'stale'))
                except Exception as error:
                    self.policy.own.fill(0)
                    self.profile['errors'].append(f'affect: {error}')
            if active and self.pending is None and tick - self.submitted >= 21:
                x = np.pad(self.audio, (n - len(self.audio), 0))
                self.submitted = tick
                if self.executor:
                    self.pending = self.executor.submit(self._infer_affect, x, self.policy.strength), epoch, tick
                else:
                    self.policy.set_own(self._infer_affect(x, self.policy.strength))
                    self.updated = tick
                    self.profile['affect_events'].append((epoch, tick / HZ, tick / HZ, 'applied'))
            if tick - self.updated > 2 * HZ:
                self.policy.own.fill(0)
        if self.a2e is None:
            self.policy.a2e_weight = 0
        self.policy.state = 'speaking' if active else 'idle'
        controls = self.policy.step(1 / HZ)
        start = self.origin + self.face.frames_out
        frames = self.face.push(audio, emotion_frames=np.repeat(controls[None], SUBFRAMES, axis=0))
        if len(frames):
            applied = self.face.last_output_emotion
            if len(applied) != len(frames):
                raise RuntimeError('Animation controls and completed motion have different frame counts')
            edges = np.r_[0, 1 + np.flatnonzero(np.any(applied[1:] != applied[:-1], axis=1))]
            self.profile['animation_controls'].append({'playback_frame': start, 'frames': len(frames),
                                                        'epoch': epoch, 'input_tick': tick, 'weights': applied[-1].tolist(),
                                                        'changes': [{'offset': int(j), 'weights': applied[j].tolist()} for j in edges]})
        return epoch, start, frames, time.perf_counter()

    def close(self):
        if self.paced:
            self.jobs.put(None)
            self.thread.join()
        if self.executor:
            self.executor.shutdown(wait=True, cancel_futures=True)


class Duplex:
    """Schedule generated audio and corresponding targets, with independent partner and playback inputs.

    A device caller may supply its actual played block to begin_tick. The replay uses
    the scheduled block as the playback surrogate. Cancel is applied before admitting
    the new proposed block in the same tick, so immediate restart uses a fresh epoch.
    """
    def __init__(self, worker, hold_s=0.95, profile='full', seed=0, listener='none', transport=None, gaze=None, *,
                 minimum_hold_s=0.75):
        if not minimum_hold_s <= hold_s <= 2.0:
            raise ValueError(f'hold must be within {minimum_hold_s:g}–2.0 seconds')
        self.worker, self.hold, self.sink = worker, round(hold_s * HZ), FaceSink(profile, gaze=gaze)
        self.head, self.blinks = Head(FPS, seed), Blinks(FPS, seed=seed)
        self.transport = transport
        self.partner_vad = Activity(hang_s=0.10)
        self.generated_input = AudioAdmission()
        self.partner_input = AudioAdmission()
        self.playback_input = AudioAdmission()
        self.rule = RuleListener(seed=seed) if listener == 'pause' else None
        self.listener_nods = deque(maxlen=2048)
        self.tick, self.epoch, self.frames = 0, 0, {}
        self.audio, self.label = {}, None
        self.phase = 'silence'
        self.played = ZERO
        self.drop_input = self.cancelled_blocks = self.playback_mismatch = 0
        self.drop_playback = 0
        self.transport_rejected = 0

    def _discard_future(self):
        self.cancelled_blocks += sum(bool(np.any(x)) for x in self.audio.values())
        self.epoch += 1
        self.worker.invalidate_before(self.epoch)
        if self.transport is not None:
            self.transport.invalidate_before(self.epoch)
        self.frames.clear()
        self.audio.clear()
        self.label = None
        self.sink.invalidate()

    def begin_tick(self, generated, partner, cancel=False, label=None, played=None, *,
                   admission_s=None, partner_max_age_s=0.15):
        k, now = self.tick, self.tick / HZ
        admission = now if admission_s is None else admission_s
        if cancel:
            self._discard_future()
        x = self.generated_input.take(generated, admission)
        y = self.partner_input.take(partner, admission, partner_max_age_s)
        self.drop_input += int(generated is not None and x is None) + int(partner is not None and y is None)
        x = ZERO if x is None else x
        # Robot channel is known digital speech. Gate quiet noise, with no microphone path into A2F.
        active = robot_audio_rms(x) > ROBOT_RMS_GATE
        x = x if active else ZERO
        play_tick = k + self.hold
        if label is not None:
            self.label = label
        submitted = self.worker.submit((self.epoch, play_tick, k, x, self.label, active))
        if not submitted:
            self._discard_future()  # a lost input block cannot shift the media clock
        elif self.transport is None or self.transport.publish(play_tick, x, self.epoch):
            self.audio[play_tick] = x
        else:
            # The callback may already have processed a cancel the controller has yet to read.
            self.transport_rejected += 1
        scheduled = self.audio.pop(k, ZERO)
        self.played = scheduled if played is None else self.playback_input.take(played, admission)
        if self.played is None:
            self.drop_playback += 1
            self.played = ZERO
        self.articulate = bool(np.any(self.played)) and np.array_equal(scheduled, self.played)
        self.own_active = bool(np.any(self.played))
        self.playback_mismatch += int(self.own_active and not self.articulate)
        self.partner_active = self.partner_vad.push(ZERO if y is None else y)
        self.phase = ('interrupted' if cancel else 'overlap' if self.own_active and self.partner_active else
                      'speaking' if self.own_active else 'listening' if self.partner_active else 'silence')
        if self.rule:
            depth = self.rule.push(self.partner_active, self.own_active)
            if depth is not None:
                start = round((now + self.rule.delay) * FPS)
                bottom = self.head.nod(start, depth)
                self.listener_nods.append({'decision_s': now, 'start_s': start / FPS, 'bottom_s': bottom / FPS,
                                           'offset_depth_deg': depth})
        self.tick += 1
        return self.played, self.phase

    def frame(self, k, start_wall, *, control_time_s=None, direction=None):
        while True:
            try:
                epoch, first, block, ready = self.worker.results.get_nowait()
            except Empty:
                break
            if epoch == self.epoch:
                horizon = (self.tick + self.hold + 2) * SUBFRAMES
                self.frames.update({i: (q, ready) for i, q in enumerate(block, first) if k <= i < horizon})
        result = self.frames.pop(k, None)
        q = self.sink.neutral.copy() if result is None else result[0].copy()
        if not self.articulate:
            q[ART] = self.sink.neutral[ART]
        if self.own_active or self.partner_active or self.head.pending:
            q[:3] = self.head.frame(k, self.own_active)
        q = self.blinks.apply(k, q)
        sec = k / FPS if control_time_s is None else control_time_s
        limited, valid = self.sink.step(sec, FaceTarget(sec, sec, q), max_step_s=1 / FPS, direction=direction)
        ready = np.nan if result is None else result[1] - start_wall
        return limited, ready, valid


def percentiles(ms):
    a = np.asarray(ms, float)
    a = a[np.isfinite(a)]
    return dict(zip(('p50', 'p95', 'p99', 'max'), np.percentile(a, (50, 95, 99, 100)).tolist())) if len(a) else None


def load_affect(mode, provider, threads):
    """Set up the licensed model solely as A2F's animation-control input."""
    if mode == 'off':
        return None, None
    if mode not in ('raw', 'calibrated'):
        raise ValueError(f'Unknown Audio2Emotion animation mode: {mode}')
    from a2e import Audio2Emotion

    calibration = load_calibration() if mode == 'calibrated' else None
    if mode == 'calibrated' and calibration is None:
        raise FileNotFoundError('Calibrated A2E requires the VERA animation calibration')
    return Audio2Emotion(provider=provider, threads=threads), calibration


def minimum_face_hold(hold, right_pad_ms, mode):
    if right_pad_ms not in EXPERIMENTAL_RIGHT_PAD_MS or (right_pad_ms and mode != 'off'):
        raise ValueError('Experimental right padding supports 50 ms steps through 200 ms with A2E off')
    min_hold = (750 - right_pad_ms) / 1000
    if not min_hold <= hold <= 2.0:
        raise ValueError(f'hold must be within {min_hold:g}–2.0 seconds')
    return min_hold


def replay(own, partner, out, *, hold=0.95, paced=False, cancel=(), dialogue=(), provider='cpu', threads=4,
           profile='full', seed=0, animate_affect=False, listener='none', render=False, affect_mode=None, warm_start=False,
           gaze=None, prefetch_noise=False, echo_path=None, auto_barge_in=False, right_pad_ms=0, reuse_silent_start=False):
    if prefetch_noise and not paced:
        raise ValueError('Noise prefetch requires the paced face worker')
    mode = affect_mode or ('calibrated' if animate_affect else 'off')
    min_hold = minimum_face_hold(hold, right_pad_ms, mode)
    echo = PlaybackEcho(echo_path, SR, HOP) if echo_path is not None else None
    out.mkdir(parents=True, exist_ok=False)
    startup = time.perf_counter()
    a2e, calibration = load_affect(mode, provider, threads)
    rig = Rig()
    face = StreamingFace(rig=rig, seed=seed, provider=provider, threads=threads, right_pad_ms=right_pad_ms,
                         reuse_silent_start=reuse_silent_start)
    a2f_warm_s = face.warm_start(seed) if warm_start else 0.0
    startup = time.perf_counter() - startup
    worker = FaceWorker(face, a2e, calibration, paced, seed, prefetch_noise=prefetch_noise)
    engine = Duplex(worker, hold, profile, seed, listener, gaze=GazeController() if gaze else None,
                    minimum_hold_s=min_hold)
    n = min(len(own), len(partner)) // HOP
    if n < 1:
        worker.close()
        raise ValueError('Replay requires at least one complete 50 ms block per channel')
    own, partner = own[:n * HOP].reshape(n, HOP), partner[:n * HOP].reshape(n, HOP)
    cancelled = {round(s * HZ) + engine.hold for s in cancel}
    labels = {round(s * HZ): name for s, name in dialogue}
    barge = BargeIn() if auto_barge_in else None
    barge_events, suppressed = [], 0
    target, ready, emitted, phases, played, captured, tick_ms, begin = [], [], [], [], [], [], [], []
    gaze_active, processed_partner = [], []
    start_wall = time.perf_counter()
    try:
        for tick in range(n + engine.hold):
            now = tick / HZ
            if paced:
                time.sleep(max(0, start_wall + now - time.perf_counter()))
            arrival = time.perf_counter() - start_wall
            begin.append(arrival)
            delayed = tick - engine.hold
            y = partner[delayed - 1] if 0 < delayed <= n else ZERO
            filtered = echo.remove(y, now - HOP / SR) if echo is not None and 0 < delayed <= n else y
            x = own[tick] if tick < n else ZERO
            t0 = time.perf_counter()
            generated, partner_chunk = AudioChunk(now, now, x), AudioChunk(now, now, filtered)
            label = labels.get(tick)
            if barge:
                on = tick not in cancelled and bool(np.any(engine.audio.get(tick, ZERO)))
                event = barge.observe(partner_chunk, on, now)
                if event is not None:
                    barge_events.append({'event': event, 'tick': tick, 'capture_end_s': now,
                                         'decision_s': arrival if paced else now})
                if event == 'requested':
                    cancelled.add(tick)
                generated = barge.allow(generated)
                if generated is None:
                    label = None
                    suppressed += int(robot_audio_rms(x) > ROBOT_RMS_GATE)
            sound, phase = engine.begin_tick(generated, partner_chunk, tick in cancelled, label)
            if echo is not None:
                echo.record(now, sound)
                processed_partner.append(filtered)
            tick_ms.append(1000 * (time.perf_counter() - t0))
            phases.append(phase)
            played.append(sound)
            captured.append(y)
            for k in range(tick * SUBFRAMES, (tick + 1) * SUBFRAMES):
                deadline = k / FPS
                if paced:
                    time.sleep(max(0, start_wall + deadline - time.perf_counter()))
                q, model_ready, valid = engine.frame(k, start_wall, direction=gaze.arrived(deadline) if gaze else None)
                gaze_active.append(engine.sink.gaze.active if gaze else False)
                target.append(q)
                ready.append(model_ready)
                emitted.append(time.perf_counter() - start_wall)
    finally:
        worker.close()
    wall = time.perf_counter() - start_wall
    target, ready, emitted = np.asarray(target), np.asarray(ready), np.asarray(emitted)
    clock = np.arange(len(target)) / FPS
    active = np.repeat(np.any(np.asarray(played) != 0, axis=1), SUBFRAMES)
    available = np.isfinite(ready)
    # All accepted frames and the exact cancelled playback are captured before simulation/rendering.
    waveform = np.stack((np.concatenate(played), np.concatenate(captured)), axis=1)
    sf.write(out / 'playback.wav', waveform, SR)
    if echo is not None:
        sf.write(out / 'partner-processed.wav', np.concatenate(processed_partner), SR, subtype='FLOAT')
    np.savez_compressed(out / 'control.npz', time_s=clock, commanded_q=target, channels=CHANNELS,
                        units=[UNITS[j] for j in CHANNELS], face_ready_s=ready, command_emitted_s=emitted,
                        scheduled_playback_s=np.arange(len(played)) / HZ, input_wall_s=begin,
                        own_active=active, phases=phases, face_available=available, hold_s=engine.hold / HZ,
                        gaze_active=gaze_active)
    t0 = time.perf_counter()
    sim = rig.simulate(target, FPS, measure_gaze=gaze is not None)
    sim_s = time.perf_counter() - t0
    measured, landmarks = sim['measured'], sim['landmarks']
    np.savez_compressed(out / 'simulation.npz', time_s=clock + 1 / FPS, realized_q=measured, landmarks_m=landmarks,
                        landmark_names=rig.landmark_names, lip_aperture_m=lip_aperture(landmarks), channels=CHANNELS,
                        **({'eye_axis': sim['eye_axis']} if gaze else {}))
    late = (emitted - clock) > 0.005 if paced else np.zeros(len(clock), bool)
    misses = np.diff(np.flatnonzero(np.r_[True, ~late, True])).max() - 1
    report = {'seconds_source': n / HZ, 'seconds_display': len(clock) / FPS, 'hold_s': engine.hold / HZ,
              'input_mode': 'wall_clock_paced_replay' if paced else 'deterministic_replay',
              'provider': provider, 'placement': getattr(face.m.session, 'placement', None), 'ort_threads': threads,
              'identity': 'Claire', 'seed': seed, 'profile': profile, 'a2e_requested': a2e is not None,
              'a2e_release': a2e.provenance if a2e is not None else None,
              'animation_affect_mode': mode, 'animation_controls': list(worker.profile['animation_controls']),
              'a2e_inferences': len(worker.profile['a2e']), 'a2e_applications': list(worker.profile['affect_events']),
              'listener': listener, 'listener_nods': list(engine.listener_nods), 'startup_s': startup,
              'gaze_source': gaze.source if gaze else None,
              'echo_calibration': {'path': str(echo_path), **echo.stats} if echo is not None else None,
              'a2f_warm_start_s': a2f_warm_s,
              'a2f_silent_start_cache': reuse_silent_start, 'a2f_silent_start_cache_hits': face.silent_start_hits,
              'a2f_experimental_right_pad_ms': right_pad_ms,
              'a2f_max_window_lookahead_ms': face.max_window_lookahead_ms,
              'control_wall_s': wall, 'simulation_s': sim_s, 'peak_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
              'neural_ms': percentiles(1000 * np.array(face.neural_s)), 'retarget_ms': percentiles(1000 * np.array(face.retarget_s)),
              'window_compute_ms': percentiles(1000 * np.array(face.compute_s)), 'noise_prefetch': prefetch_noise,
              'inline_noise_ms': percentiles(1000 * np.array(face.noise_s)),
              'prefetched_noise_ms': percentiles(1000 * np.array(face.prefetch_s)),
              'inline_noise_windows': len(face.noise_s), 'prefetched_noise_windows': len(face.prefetch_s),
              'face_job_queue_high_water': worker.max_jobs,
              'tick_ms': percentiles(tick_ms), 'affect_ms': percentiles(1000 * np.array(worker.profile['a2e'])),
              'source_input_to_scheduled_playback_ms': 1000 * engine.hold / HZ,
              'emission_minus_scheduled_playback_ms': percentiles(1000 * (emitted - clock)) if paced else None,
              'late_over_5ms': int(late.sum()) if paced else None, 'longest_late_stall_frames': int(misses) if paced else None,
              'speaking_frames': int(active.sum()), 'speaking_face_missing': int((active & ~available).sum()),
              'phase_seconds': {name: phases.count(name) / HZ for name in sorted(set(phases))},
              'cancellation_times_s': sorted(k / HZ for k in cancelled), 'cancelled_audio_blocks': engine.cancelled_blocks,
              'barge_in': None if barge is None else {'settings': barge.settings(), 'events': barge_events,
                                                     'suppressed_robot_speech_blocks': suppressed},
              'audio_inputs_dropped': engine.drop_input, 'playback_mismatch': engine.playback_mismatch, 'worker_errors': list(worker.profile['errors']),
              'min_face_lead_s': float(np.min(clock[active & available] - ready[active & available])) if paced and (active & available).any() else None,
              'lip_p99_mm': float(np.percentile(lip_aperture(landmarks), 99) * 1000),
              'max_commanded_jaw_deg_during_nonplayback': float(np.degrees(target[~active, ART[0]]).max(initial=0.0)),
              'max_tracking_jaw_error_rad': float(np.max(np.abs(measured[:, ART[0]] - target[:, ART[0]]))),
              'simulation': sim['report']}
    (out / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    if render:
        t0 = time.perf_counter()
        try:
            rig.simulate(target, FPS, video=out / 'replay.mp4', audio=out / 'playback.wav', size=320)
            report['render_s'] = time.perf_counter() - t0
        except Exception as error:
            report['render_error'] = repr(error)
        (out / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    from vera import parse_dialogue

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('own', type=Path)
    p.add_argument('partner', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--start', type=float, default=0)
    p.add_argument('--seconds', type=float)
    p.add_argument('--gain', type=float, default=1)
    p.add_argument('--hold', type=float, default=0.95)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--provider', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--profile', default='full')
    p.add_argument('--listener', choices=('none', 'pause'), default='none')
    p.add_argument('--dialogue')
    p.add_argument('--cancel', type=float, action='append', default=[])
    p.add_argument('--auto-barge-in', action='store_true', help='Cancel once on sustained partner overlap')
    p.add_argument('--paced', action='store_true')
    p.add_argument('--render', action='store_true')
    p.add_argument('--a2e', action='store_true')
    p.add_argument('--affect-mode', choices=('off', 'raw', 'calibrated'), help='Audio2Emotion input to A2F motion')
    p.add_argument('--warm-start', action='store_true', help='Warm A2F on silence before starting the session clock')
    p.add_argument('--reuse-silent-start', action='store_true', help='Reuse the neutral left-padding state across utterances')
    p.add_argument('--prefetch-noise', action='store_true', help='Prepare seeded noise outside the next window deadline')
    p.add_argument('--experimental-right-pad-ms', type=int, choices=EXPERIMENTAL_RIGHT_PAD_MS, default=0,
                   help='Zero unavailable right-context samples while retaining the standard center crop')
    p.add_argument('--gaze-cues', type=Path, help='Optional directions on the Samhita base-frame session clock')
    p.add_argument('--echo-calibration', type=Path, help='Optional calibrated playback-to-microphone impulse response')
    a = p.parse_args()
    lo, hi = int(a.start * SR), None if a.seconds is None else int((a.start + a.seconds) * SR)
    own, partner = (np.clip(load_audio(path)[lo:hi] * a.gain, -1, 1) for path in (a.own, a.partner))
    report = replay(own, partner, a.out, hold=a.hold, paced=a.paced, cancel=a.cancel,
                    dialogue=parse_dialogue(a.dialogue), provider=a.provider, threads=a.threads, profile=a.profile,
                    listener=a.listener, render=a.render, animate_affect=a.a2e, affect_mode=a.affect_mode,
                    warm_start=a.warm_start, gaze=DirectionTrack(a.gaze_cues) if a.gaze_cues is not None else None,
                    prefetch_noise=a.prefetch_noise, echo_path=a.echo_calibration, auto_barge_in=a.auto_barge_in,
                    right_pad_ms=a.experimental_right_pad_ms, reuse_silent_start=a.reuse_silent_start)
    print(json.dumps({k: v for k, v in report.items() if k != 'simulation'}, indent=2))


if __name__ == '__main__':
    main()
