"""Streaming A2F-3D -> Samhita rig: push audio chunks, get 60 fps rig targets as soon as they exist.

    .venv/bin/python stream.py check  speech.wav            # streamed == offline? + per-frame latency
    .venv/bin/mjpython stream.py live --mic                 # microphone -> live MuJoCo viewer
    .venv/bin/mjpython stream.py live --file speech.wav     # file played in real time -> live viewer
    .venv/bin/python stream.py realtime --mic --seconds 15  # headless: mic at wall-clock pace -> synced video
    .venv/bin/python stream.py realtime --mic --a2e         # + live Audio2Emotion driving the A2F emotion input

The engine is the offline pipeline made incremental: the GRU latents, skin smoothing filters,
saccade clock, blendshape solver warm start and landmark retarget smoothing all carry across chunks,
so streamed output matches offline output (checked by ``check``). Latency is structural: a frame is
computed when the 1 s window that holds it is complete, i.e. 0.27-0.75 s after its audio, plus
~90 ms of compute per 0.5 s window on the M4 CPU. ``live --mic`` feeds the microphone to A2F;
remember A2F lip-syncs whatever it hears (results/robustness.json), so it mouths room speech too.
"""

from __future__ import annotations

import argparse
from collections import deque
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

import pipeline as P
import retarget as RT
from a2f import BlendshapeSolver, box_lstsq, load_audio
from rig import CHANNELS, Rig


class StreamingFace:
    def __init__(self, identity: str = "Claire", emotion=None, method: str = "landmark", rig: Rig | None = None,
                 seed: int = 0, jaw_gain: float = 2.5, a2e: bool = False, provider: str = "cpu", threads: int = 0,
                 right_pad_ms: int = 0, reuse_silent_start: bool = False):
        self.m = P.model(identity, provider, threads)
        self.right_pad_samples = self.m.rate * right_pad_ms // 1000
        if (right_pad_ms < 0 or right_pad_ms % 50
                or self.right_pad_samples > self.m.buffer - self.m.target_offset - self.m.stride):
            raise ValueError('Experimental right padding must use 50 ms steps within the model right context')
        self.rig = rig or Rig()
        self.emotion = P.emotion_vector(emotion) if not isinstance(emotion, np.ndarray) else emotion
        self.method, self.jaw_gain = method, jaw_gain
        self.solver = BlendshapeSolver(self.m.dir, identity) if method != "landmark" else None
        self.identity_vec = np.zeros((1, len(self.m.identities)), np.float32)
        self.identity_vec[0, self.m.identities.index(identity)] = 1
        self.eye_rest = P.eye_rest(identity, provider, threads)
        self.sets = RT.a2f_landmark_vertices()
        self.lm = P.retargeter("landmark", self.rig) if method == "landmark" else None
        self.a2e = None
        if a2e:
            import a2e as A2E

            self.a2e = A2E.Audio2Emotion(provider=provider, threads=threads)
            self.manual_emotion = self.emotion.copy()
        self.compute_s = deque(maxlen=2048)
        self.neural_s = deque(maxlen=2048)
        self.noise_s = deque(maxlen=2048)
        self.prefetch_s = deque(maxlen=2048)
        self.retarget_s = deque(maxlen=2048)
        self.a2e_frames = deque(maxlen=2048)
        self.reuse_silent_start = reuse_silent_start
        self.silent_start_cache = None
        self.silent_start_hits = 0
        self.reset(seed)

    @property
    def max_window_lookahead_ms(self):
        return 1000 * (self.m.buffer - self.m.target_offset - self.right_pad_samples) / self.m.rate

    def warm_start(self, seed: int = 0) -> float:
        """Prime the resident graph and solvers before opening the session clock."""
        if self.window or len(self.audio) != self.m.pad_left:
            raise RuntimeError("Warm-start before admitting conversation audio")
        started = time.perf_counter()
        self.reset(seed)
        n = max(self.m.stride, self.m.buffer + self.m.stride - self.m.pad_left)
        self.push(np.zeros(n, dtype=np.float32))
        self.reset(seed)
        self.compute_s.clear()
        self.neural_s.clear()
        self.noise_s.clear()
        self.prefetch_s.clear()
        self.retarget_s.clear()
        self.a2e_frames.clear()
        self.silent_start_hits = 0
        if self.a2e is not None:
            self.emotion = self.manual_emotion.copy()
        return time.perf_counter() - started

    def reset(self, seed: int = 0) -> None:
        """Reset the utterance clocks and recurrent/filter state, keeping frozen sessions resident."""
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.next_noise = None
        self.audio = np.zeros(self.m.pad_left, np.float32)
        self.audio_start = self.window = self.frames_out = 0
        self.emotion_start = 0
        self.emotion_track = None
        self.last_output_emotion = np.empty((0, len(self.m.emotions)), np.float32)
        self.latents = np.zeros((self.m.steps, self.m.layers, 1, self.m.latent), np.float32)
        self.post_state = self.solver_state = self.lm_state = None
        self.solver_prev = np.zeros(self.solver.n) if self.solver else None
        self.lm_prev = np.zeros(len(self.lm.vars)) if self.lm else None
        self.a2e_next, self.a2e_state = 0, {}

    def set_emotion(self, emotion) -> None:
        self.emotion = P.emotion_vector(emotion) if not isinstance(emotion, np.ndarray) else emotion

    def _sample_noise(self):
        m = self.m
        return self.rng.standard_normal((1, m.steps + 1, m.frames_per_window, sum(m.sizes)), dtype=np.float32)

    def prefetch_noise(self):
        """Generate one future window's deterministic noise on the face worker thread."""
        if self.next_noise is None:
            started = time.perf_counter()
            self.next_noise = self._sample_noise()
            self.prefetch_s.append(time.perf_counter() - started)

    def _network_window(self, start, prefix, emotion):
        m = self.m
        noise_start = time.perf_counter()
        if self.next_noise is None:
            noise = self._sample_noise()
            self.noise_s.append(time.perf_counter() - noise_start)
        else:
            noise, self.next_noise = self.next_noise, None
        local = start - self.audio_start
        # Always mask the same suffix so larger caller chunks cannot reveal extra future audio.
        audio_window = self.audio[local:local + prefix]
        if self.right_pad_samples:
            audio_window = np.pad(audio_window, (0, self.right_pad_samples))
        neural_start = time.perf_counter()
        pred, self.latents = m.session.run(None, {"window": audio_window[None],
                                                  "identity": self.identity_vec, "emotion": emotion,
                                                  "input_latents": self.latents, "noise": noise})
        self.neural_s.append(time.perf_counter() - neural_start)
        return pred

    def push(self, chunk: np.ndarray, final: bool = False, *, emotion_frames=None) -> np.ndarray:
        """Return completed targets. Optional emotion frames share the admitted audio's media clock."""
        m = self.m
        chunk = np.asarray(chunk, np.float32)
        if emotion_frames is not None:
            new = np.asarray(emotion_frames, np.float32)
            count, remainder = divmod(len(chunk) * m.center, m.stride)
            received = self.audio_start + len(self.audio) - m.pad_left
            if (self.a2e is not None or remainder or new.shape != (count, len(m.emotions)) or not np.isfinite(new).all()
                    or self.emotion_track is None and (received or not count)):
                raise ValueError('Frame-specific animation controls must cover each audio block from session start')
            self.emotion_track = new.copy() if self.emotion_track is None else np.concatenate((self.emotion_track, new))
        elif self.emotion_track is not None and len(chunk):
            raise ValueError('Expected animation controls for every admitted audio block')
        self.audio = np.concatenate([self.audio, chunk * m.params.input_strength])
        if final:
            self.audio = np.concatenate([self.audio, np.zeros(2 * m.buffer, np.float32)])
        spf = m.stride / m.center
        if self.a2e is not None:
            self._update_emotion()
        outs, effective = [], []
        prefix = m.buffer - self.right_pad_samples
        while self.audio_start + len(self.audio) >= self.window * m.stride + prefix:
            start = self.window * m.stride
            t0 = time.perf_counter()
            m0 = int(round((start - m.pad_left + m.target_offset) / spf))
            if self.emotion_track is None:
                emo = np.broadcast_to(self.emotion, (1, m.center, len(m.emotions))).astype(np.float32)
            else:
                offsets = np.arange(m0, m0 + m.center) - self.emotion_start
                emo = self.emotion_track[np.clip(offsets, 0, len(self.emotion_track) - 1)][None]
            keep = [j for j in range(m.center) if m0 + j >= self.frames_out]
            # A reset starts with fixed zero audio and latents. Only reuse that exact neutral
            # first window if every output frame would be discarded.
            cacheable = (self.reuse_silent_start and self.window == 0 and m.pad_left >= m.buffer
                         and not keep and self.a2e is None and not np.any(emo.view(np.uint32)))
            cache = self.silent_start_cache
            if cacheable and cache is not None and cache[0] == self.seed and self.next_noise is None:
                _, latents, rng_state = cache
                self.latents = latents.copy()
                self.rng.bit_generator.state = rng_state
                self.silent_start_hits += 1
                pred = None
            else:
                pred = self._network_window(start, prefix, emo)
                if cacheable:
                    self.silent_start_cache = (self.seed, self.latents.copy(), self.rng.bit_generator.state)
            if keep:
                solve_start = time.perf_counter()
                outs.append(self._frames(pred[0, m.left + keep[0]:m.left + keep[-1] + 1]))
                effective.append(emo[0, keep[0]:keep[-1] + 1])
                self.retarget_s.append(time.perf_counter() - solve_start)
                self.frames_out = m0 + keep[-1] + 1
            self.compute_s.append(time.perf_counter() - t0)
            self.window += 1
        retain = self.window * m.stride
        if self.a2e is not None:
            retain = min(retain, max(0, m.pad_left + self.a2e_next - self.a2e.buffer_len))
        if retain > self.audio_start:
            self.audio = self.audio[retain - self.audio_start:].copy()
            self.audio_start = retain
        if self.emotion_track is not None:
            next_frame = int(round((self.window * m.stride - m.pad_left + m.target_offset) / spf))
            trim = min(max(0, next_frame - self.emotion_start), len(self.emotion_track) - 1)
            if trim:
                self.emotion_track = self.emotion_track[trim:].copy()
                self.emotion_start += trim
        self.last_output_emotion = np.vstack(effective) if effective else np.empty((0, len(m.emotions)), np.float32)
        return np.vstack(outs) if outs else np.zeros((0, len(CHANNELS)))

    def _update_emotion(self) -> None:
        e = self.a2e
        received = self.audio_start + len(self.audio) - self.m.pad_left
        stride = int(round(e.rate * (e.skip + 1) / e.frame_rate))
        while received >= self.a2e_next:
            end = self.m.pad_left + self.a2e_next
            window = self.audio[max(0, end - e.buffer_len) - self.audio_start:end - self.audio_start] if self.a2e_next else np.zeros(0, np.float32)
            window = np.concatenate([np.zeros(e.buffer_len - len(window), np.float32), window])
            t0 = time.perf_counter()
            logits = np.asarray(e.session.run(None, {e.input_name: window[None]})[0]).reshape(1, -1)
            frames, self.a2e_state = e.postprocess(np.repeat(logits, e.skip + 1, 0), tuple(P.EMOTIONS), self.a2e_state)
            self.compute_s.append(time.perf_counter() - t0)
            self.a2e_frames.append(frames[-1])
            self.emotion = frames[-1] + self.manual_emotion
            self.a2e_next += stride

    def _frames(self, raw: np.ndarray) -> np.ndarray:
        m = self.m
        res = m.postprocess(raw, state=self.post_state)
        self.post_state = res.timing["state"]
        if self.method == "landmark":
            feats = RT.a2f_features(res.skin, m.neutral_skin, self.sets)
            q = self._landmark(feats)
            return RT.assemble(q, q[:, RT.channel("jaw_open")], RT.eyes_to_rig(res.eyes, self.eye_rest), 1.0)
        weights = np.zeros((len(raw), 52), np.float32)
        frames = res.skin.reshape(len(raw), -1)[:, self.solver.rows].astype(np.float64) - self.solver.neutral
        for t in range(len(raw)):
            b = frames[t] @ self.solver.D + self.solver.temporal * self.solver.scale * self.solver_prev
            upper = np.ones(self.solver.n)
            x, self.solver_state = box_lstsq(self.solver.A, b, np.zeros(self.solver.n), upper, self.solver_state)
            if self.solver.cancel:
                for i, j in self.solver.cancel:
                    upper[j if x[i] >= x[j] else i] = 1e-10
                x, _ = box_lstsq(self.solver.A, b, np.zeros(self.solver.n), upper)
            self.solver_prev = x
            weights[t, self.solver.active] = x
        weights = weights * self.solver.multipliers + self.solver.offsets
        jaw, eyes4 = RT.jaw_angle(res.jaw), RT.eyes_to_rig(res.eyes, self.eye_rest)
        face = RT.direct_method(weights) if self.method == "direct" else RT.au_method(weights)
        return RT.assemble(face, jaw, eyes4, self.jaw_gain)

    def _landmark(self, feats: np.ndarray) -> np.ndarray:
        lm = self.lm
        goal = lm.target(feats)
        lo, hi = RT.LOW[lm.vars], RT.HIGH[lm.vars]
        span = np.maximum(np.abs(lo), np.abs(hi))
        scale = np.where(np.abs(lm.cap_up) > 0, np.abs(lm.cap_up), 1e-3)
        A = np.vstack([lm.J * (lm.w / scale)[:, None], np.diag(lm.reg / span), np.diag(lm.smooth / span)])
        q = np.zeros((len(feats), len(CHANNELS)))
        for t in range(len(feats)):
            b = np.concatenate([goal[t] * lm.w / scale, np.zeros(len(span)), lm.smooth / span * self.lm_prev])
            x, self.lm_state = box_lstsq(A, b, lo, hi, self.lm_state)
            self.lm_prev = x
            q[t, lm.vars] = x
        return q


def check(wav: Path, chunk_ms: float = 100.0, identity: str = "Claire", provider: str = "cpu", threads: int = 0, out: Path | None = None) -> dict:
    """Stream a file in chunks and compare with the offline pipeline; measure when each frame appears."""
    import json

    rig = Rig()
    samples = load_audio(wav)
    offline = P.targets(P.analyze(wav, identity, provider=provider, threads=threads), "landmark", rig)
    face = StreamingFace(identity, rig=rig, provider=provider, threads=threads)
    hop = int(16000 * chunk_ms / 1000)
    frames, ready_at = [], []
    for k in range(0, len(samples), hop):
        block = face.push(samples[k:k + hop])
        frames.append(block)
        ready_at += [min(k + hop, len(samples)) / 16000] * len(block)  # audio time when the frame became available
    frames.append(face.push(np.zeros(0), final=True))
    streamed = np.vstack(frames)[: len(offline)]
    n = min(len(streamed), len(ready_at))
    lag = np.array(ready_at[:n]) - np.arange(n) / face.m.fps  # how far behind its own audio each frame is
    report = {"frames": len(offline), "streamed_frames": len(streamed),
              "max_abs_diff_vs_offline": float(np.abs(streamed - offline[: len(streamed)]).max()),
              "structural_latency_s": {"min": float(lag.min()), "mean": float(lag.mean()), "max": float(lag.max())},
              "compute_ms_per_window": {"mean": 1e3 * float(np.mean(face.compute_s)),
                                        "max": 1e3 * float(np.max(face.compute_s))},
              "chunk_ms": chunk_ms, "provider": provider, "threads": threads,
              "placement": getattr(face.m.session, "placement", None)}
    print(json.dumps(report, indent=1))
    if out is not None:
        out.write_text(json.dumps(report, indent=2) + "\n")
    return report


def realtime(mic: bool, wav: Path | None, seconds: float, out: Path, identity: str = "Claire",
             emotion: str | None = None, method: str = "landmark", chunk_ms: float = 50.0, a2e: bool = False) -> dict:
    """Headless real-time run: audio arrives at wall-clock pace (mic or file), the engine runs in a
    worker thread, and every frame's wall-clock delay behind its audio is logged. Then the captured
    audio and targets are rendered to a synced video (out/realtime.mp4) and results/realtime.json."""
    import json
    import subprocess

    import soundfile as sf

    import experiments as EX

    rig = Rig()
    face = StreamingFace(identity, emotion, method, rig, a2e=a2e)
    hop = int(16000 * chunk_ms / 1000)
    audio_q: queue.Queue = queue.Queue()
    captured, frames, delays = [], [], []
    t_start = time.perf_counter()
    if mic:
        import sounddevice as sd

        stream = sd.InputStream(samplerate=16000, channels=1, blocksize=hop, dtype="float32",
                                callback=lambda data, *_: audio_q.put(data[:, 0].copy()))
        stream.start()
    else:
        samples = load_audio(wav)[: int(seconds * 16000)]

        def feed():
            for k in range(0, len(samples), hop):
                time.sleep(max(0.0, t_start + (k + hop) / 16000 - time.perf_counter()))
                audio_q.put(samples[k:k + hop])
        threading.Thread(target=feed, daemon=True).start()
    received = 0
    while received < seconds * 16000:
        try:
            chunk = audio_q.get(timeout=2.0)
        except queue.Empty:
            break
        captured.append(chunk)
        received += len(chunk)
        new = face.push(chunk)
        now = time.perf_counter() - t_start
        for _ in new:
            delays.append(now - len(frames) / face.m.fps)
            frames.append(_)
    if mic:
        stream.stop()
    tail = face.push(np.zeros(0), final=True)
    frames += list(tail)
    audio = np.concatenate(captured)
    out.mkdir(parents=True, exist_ok=True)
    sf.write(out / "realtime.wav", audio, 16000)
    q = np.array(frames)[: int(len(audio) / 16000 * face.m.fps)]
    rig.simulate(q, face.m.fps, video=out / "realtime.mp4", audio=out / "realtime.wav")
    d = np.array(delays)
    report = {"source": "mic" if mic else str(wav), "a2e": a2e, "seconds": len(audio) / 16000, "frames": len(q),
              "wall_delay_s": {"mean": float(d.mean()), "p95": float(np.percentile(d, 95)), "max": float(d.max())},
              "compute_ms_per_window_mean": 1e3 * float(np.mean(face.compute_s)), "kept_up": bool(d.max() < 1.2),
              "video": str(out / "realtime.mp4")}
    print(json.dumps(report, indent=1))
    if a2e:
        report["a2e_emotion_mean"] = dict(zip(P.EMOTIONS, np.mean(face.a2e_frames, 0).round(3).tolist()))
    name = "realtime_a2e.json" if a2e else "realtime.json"
    (Path(__file__).resolve().parent / "results" / name).write_text(json.dumps(report, indent=2) + "\n")
    return report


def live(mic: bool, wav: Path | None, identity: str, emotion: str | None, method: str, chunk_ms: float = 50.0,
         mute: bool = False, seconds: float | None = None, a2e: bool = False) -> None:
    """Real-time loop: audio thread -> StreamingFace -> rig targets replayed in a MuJoCo passive viewer."""
    import mujoco
    import mujoco.viewer

    rig = Rig()
    face = StreamingFace(identity, emotion, method, rig, a2e=a2e)
    hop = int(16000 * chunk_ms / 1000)
    audio_q: queue.Queue = queue.Queue()
    targets: queue.Queue = queue.Queue()
    stop = threading.Event()

    def producer():
        import sounddevice as sd

        if mic:

            with sd.InputStream(samplerate=16000, channels=1, blocksize=hop, dtype="float32",
                                callback=lambda data, *_: audio_q.put(data[:, 0].copy())):
                stop.wait()
        else:
            samples = load_audio(wav)
            if not mute:
                sd.play(samples, 16000)
            t0 = time.perf_counter()
            for k in range(0, len(samples), hop):
                time.sleep(max(0.0, t0 + k / 16000 - time.perf_counter()))
                audio_q.put(samples[k:k + hop])
            time.sleep(1.0)
            audio_q.put(None)

    def worker():
        while not stop.is_set():
            chunk = audio_q.get()
            if chunk is None:
                for q in face.push(np.zeros(0), final=True):
                    targets.put(q)
                break
            for q in face.push(chunk):
                targets.put(q)

    threading.Thread(target=producer, daemon=True).start()
    threading.Thread(target=worker, daemon=True).start()
    m, d = rig.model, rig.data
    current = np.zeros(len(CHANNELS))
    with mujoco.viewer.launch_passive(m, d) as viewer:
        viewer.cam.lookat[:] = (0.07, 0.0, 0.465)
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.3, 180.0, -4.0
        frame_dt, next_t = 1 / face.m.fps, time.perf_counter()
        began = time.perf_counter()
        while viewer.is_running() and (seconds is None or time.perf_counter() - began < seconds):
            try:
                current = targets.get_nowait()
            except queue.Empty:
                pass
            d.ctrl[rig.act] = np.clip(current, RT.LOW, RT.HIGH)
            end = d.time + frame_dt
            while d.time < end:
                mujoco.mj_step(m, d)
            viewer.sync()
            next_t += frame_dt
            time.sleep(max(0.0, next_t - time.perf_counter()))
    stop.set()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check"); c.add_argument("audio", type=Path); c.add_argument("--chunk-ms", type=float, default=100)
    c.add_argument("--provider", choices=("cpu", "cuda", "coreml"), default="cpu")
    c.add_argument("--threads", type=int, default=4)
    c.add_argument("--out", type=Path)
    lv = sub.add_parser("live"); lv.add_argument("--mic", action="store_true"); lv.add_argument("--file", type=Path)
    lv.add_argument("--mute", action="store_true", help="do not play the file aloud"); lv.add_argument("--seconds", type=float)
    lv.add_argument("--a2e", action="store_true", help="live Audio2Emotion (causal window)")
    for p in (lv,):
        p.add_argument("--identity", default="Claire"); p.add_argument("--emotion"); p.add_argument("--method", default="landmark")
    rt = sub.add_parser("realtime"); rt.add_argument("--mic", action="store_true"); rt.add_argument("--file", type=Path)
    rt.add_argument("--seconds", type=float, default=10.0); rt.add_argument("--out", type=Path, default=Path("outputs/realtime"))
    rt.add_argument("--identity", default="Claire"); rt.add_argument("--emotion"); rt.add_argument("--method", default="landmark")
    rt.add_argument("--a2e", action="store_true", help="live Audio2Emotion (causal window) drives the A2F emotion input")
    a = ap.parse_args()
    if a.cmd == "check":
        check(a.audio, a.chunk_ms, provider=a.provider, threads=a.threads, out=a.out)
    elif a.cmd == "realtime":
        realtime(a.mic, a.file, a.seconds, a.out, a.identity, a.emotion, a.method, a2e=a.a2e)
    else:
        if not a.mic and not a.file:
            sys.exit("live needs --mic or --file")
        live(a.mic, a.file, a.identity, a.emotion, a.method, mute=a.mute, seconds=a.seconds, a2e=a.a2e)
