"""VERA's face from NVIDIA's two networks: Audio2Face-3D v3.0 + Audio2Emotion v3.0, speaking and listening.

One causal engine for a full-duplex conversation (robot TTS channel + partner microphone channel):

    robot TTS ──► A2F-3D (streaming, lip sync) ─────────────────────────┐
         └────► A2E (calibrated, when the robot speaks) ──┐             │
    partner mic ─► A2E (calibrated, when the partner speaks) ─► EmotionPolicy ─► A2F emotion input
         └────► voice activity ─► listener nods (rule or learned)      │
    dialogue state (optional label from the dialogue manager) ──┘      ▼
                                       head motion + blinks ──► 27 rig targets at 60 fps

Timing (the same contract as the robot): at wall time w the partner audio is known up to w, and the
robot's own TTS up to w + HOLD (TTS is generated ahead and played HOLD late, so the A2F face, which
needs up to 0.93 s of lookahead, is ready when its sound plays). Every frame is displayed at its own
audio time. Anything driven by the partner (nods, listening expression) only uses partner audio up to
the wall time at which it is applied, so the simulation never sees the future.

    .venv/bin/python vera.py conversation robot.wav partner.wav --out outputs/vera     # rendered video + json
    .venv/bin/python vera.py conversation robot.wav partner.wav --dialogue 0:happy,12.5:sympathetic
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import emotion as EM
import pipeline as P
from rig import CHANNELS, HIGH, LOW, Rig, channel
from stream import StreamingFace

HERE = Path(__file__).resolve().parent
SR = 16000
STEP_S = 0.05                      # engine tick (audio chunk) = speech_ai's 20 Hz front end
HOLD_S = 0.95                      # TTS playback hold (measured max A2F frame delay 0.93 s, results/README)
A2E_EVERY_S = 31 / 30              # one A2E inference per SDK stride
A2E_TO_A2F = {"angry": "anger", "disgust": "disgust", "fear": "fear", "happy": "joy", "sad": "sadness"}
# Listening: what the robot would show for the partner's detected emotion (happy mirrored, negative emotions
# answered with mild concern, anger never copied). OFF by default (mirror_gain 0): on 40 held-out Seamless
# listeners, the partner's A2E predicts the listener's measured smile no better than partner loudness
# (r 0.05-0.10, CI includes 0; results/listening_face.json), while the partner's *measured face* does
# (r 0.23 [0.11, 0.34]). Real listening expression follows what the listener sees, so it needs a camera.
MIRROR = {"happy": {"joy": 1.0}, "sad": {"sadness": 0.6, "grief": 0.2}, "angry": {"sadness": 0.3},
          "fear": {"sadness": 0.3, "amazement": 0.2}, "disgust": {}}
CALIBRATION = HERE / "results" / "a2e_calibration.json"


def load_calibration(path: Path = CALIBRATION) -> EM.Calibration | None:
    if not Path(path).exists():
        return None
    d = json.loads(Path(path).read_text())["calibration"]
    return EM.Calibration(np.array(d["bias"], np.float32), float(d["temperature"]), float(d.get("gate", 0.0)))


class Activity:
    """Causal voice activity at 20 Hz: adaptive floor (slow-rising minimum), +15 dB, 0.5 s hangover."""

    def __init__(self, margin_db: float = 15.0, hang_s: float = 0.5):
        self.floor, self.margin, self.hang = None, margin_db, int(hang_s / STEP_S)
        self.since = 10 ** 6
        self.db = -100.0

    def push(self, chunk: np.ndarray) -> bool:
        db = 10 * np.log10(np.mean(np.square(chunk, dtype=np.float64)) + 1e-10)
        self.db = db
        if self.floor is None:
            self.floor = db
        # floor tracks quiet frames quickly and loud frames slowly (rises 1 dB/s at most)
        self.floor = db if db < self.floor else self.floor + min(db - self.floor, 1.0 * STEP_S)
        self.floor = max(self.floor, -80.0)
        if db >= max(self.floor + self.margin, -60.0):
            self.since = 0
        else:
            self.since += 1
        return self.since <= self.hang


class EmotionPolicy:
    """A2F emotion input [10] from dialogue state + calibrated A2E on whoever is talking, smoothed."""

    def __init__(self, a2e_weight: float = 0.5, mirror_gain: float = 0.0, strength: float = 0.6, tau_s: float = 1.0):
        self.a2e_weight, self.mirror_gain, self.strength, self.tau = a2e_weight, mirror_gain, strength, tau_s
        self.dialogue: str | None = None
        self.own = np.zeros(len(P.EMOTIONS), np.float32)       # A2F vector from A2E on the robot's voice
        self.partner_p = None                                   # calibrated A2E probabilities of the partner
        self.value = np.zeros(len(P.EMOTIONS), np.float32)
        self.state = "idle"

    def set_own(self, weights_a2e_order: np.ndarray) -> None:
        v = np.zeros(len(P.EMOTIONS), np.float32)
        for i, e in enumerate(EM.A2E_EMOTIONS):
            if e in A2E_TO_A2F:
                v[P.EMOTIONS.index(A2E_TO_A2F[e])] = weights_a2e_order[i]
        self.own = v

    def listening_target(self) -> np.ndarray:
        v = np.zeros(len(P.EMOTIONS), np.float32)
        if self.partner_p is None:
            return v
        for i, e in enumerate(EM.A2E_EMOTIONS):
            for name, w in MIRROR.get(e, {}).items():
                v[P.EMOTIONS.index(name)] += self.partner_p[i] * w
        return v * self.mirror_gain * self.strength / 0.6

    def target(self) -> np.ndarray:
        d = EM.dialogue_vector(self.dialogue, self.strength) if self.dialogue else None
        if self.state == "speaking":
            return EM.blend(self.own[None], d, self.a2e_weight)[0] if d is not None else self.own
        if self.state == "listening":
            listen = self.listening_target()
            return np.clip(0.5 * d + 0.5 * listen, 0, 1) if d is not None else listen
        return 0.5 * d if d is not None else np.zeros(len(P.EMOTIONS), np.float32)

    def step(self, dt: float) -> np.ndarray:
        a = 1 - np.exp(-dt / self.tau)
        self.value = ((1 - a) * self.value + a * self.target()).astype(np.float32)
        return self.value


class Head:
    """Causal neck motion at 60 fps: OU drift with speaking / listening amplitudes measured on Seamless
    speakers (behavior.HUMAN_STD_DEG), loudness-onset nods while speaking, scheduled listener nods."""

    def __init__(self, fps: float, seed: int = 0):
        from behavior import HUMAN_STD_DEG, nod_kernel

        self.fps, self.rng = fps, np.random.default_rng(seed)
        self.std, self.kernel = HUMAN_STD_DEG, nod_kernel
        self.taus = np.array([5.5, 3.0, 4.0])
        self.ou = np.zeros(3)
        self.smooth = np.zeros(3)
        self.pending: list[tuple[int, np.ndarray]] = []      # (start frame, pitch offsets in degrees)
        self.loud_hist: list[float] = []
        self.last_onset = -10 ** 6

    def nod(self, frame: int, depth_deg: float, duration: float = 0.6) -> int:
        """Schedule the neck offset and return its nominal bottom frame."""
        kernel = self.kernel(self.fps, depth_deg, duration)
        self.pending.append((frame, kernel))
        return frame + int(np.argmin(kernel))

    def speaking_onset(self, frame: int, db: float, prev_db: float) -> None:
        """Loudness-rise nods while speaking (threshold: running 90th percentile of rises, 1.2 s refractory)."""
        rise = (db - prev_db) / STEP_S
        self.loud_hist = (self.loud_hist + [rise])[-600:]
        if len(self.loud_hist) > 40 and rise > np.percentile(self.loud_hist, 90) and frame - self.last_onset > 1.2 * self.fps:
            self.last_onset = frame
            self.nod(frame, 0.4 * self.std["speak"][1], 0.5)

    def frame(self, k: int, speaking: bool) -> np.ndarray:
        a = np.exp(-1 / (self.fps * self.taus))
        self.ou = a * self.ou + np.sqrt(1 - a * a) * self.rng.standard_normal(3)
        deg = self.ou * (self.std["speak"] if speaking else self.std["listen"])
        for start, kern in self.pending:
            if start <= k < start + len(kern):
                deg[1] += kern[k - start]
        self.pending = [(s, kk) for s, kk in self.pending if k < s + len(kk)]
        b = 1 - np.exp(-1 / (self.fps * 0.05))
        self.smooth += b * (deg - self.smooth)
        return np.clip(np.radians(self.smooth), LOW[:3], HIGH[:3])


class RuleListener:
    """behavior.listening_nods made causal: a nod 0.2 s after the partner pauses >= 0.25 s following
    >= 1.2 s of speech. (results/listening_eval.json: this rule does not beat random timing.)"""

    def __init__(self, min_turn_s=1.2, pause_s=0.25, delay_s=0.2, depth_deg=4.0, seed=0):
        self.min_turn, self.pause, self.delay, self.depth = min_turn_s, pause_s, delay_s, depth_deg
        self.run, self.silent = 0.0, 0.0
        self.rng = np.random.default_rng(seed + 7)

    def push(self, partner_active: bool, own_active: bool, features=None) -> float | None:
        """Returns a nod depth (deg) to start ``delay_s`` from now, or None."""
        if partner_active:
            self.run = self.run + STEP_S if self.silent < self.pause else STEP_S
            self.silent = 0.0
            return None
        self.silent += STEP_S
        if self.run >= self.min_turn and abs(self.silent - self.pause) < STEP_S / 2 and not own_active:
            self.run = 0.0
            return self.depth * self.rng.uniform(0.7, 1.2)
        return None


class Blinks:
    def __init__(self, fps: float, rate_per_min: float = 17.0, seed: int = 0):
        self.fps, self.rng = fps, np.random.default_rng(seed + 101)
        self.mean_gap = max(60.0 / rate_per_min - 1.5, 0.1)
        self.next = int((1.5 + self.rng.exponential(self.mean_gap)) * fps)
        self.shape = np.concatenate([np.linspace(0, 1, int(0.08 * fps)), np.ones(max(1, int(0.04 * fps))),
                                     np.linspace(1, 0, int(0.15 * fps))])
        self.lids = [channel("left_eyelid_close"), channel("right_eyelid_close")]

    def apply(self, k: int, q: np.ndarray) -> np.ndarray:
        if k >= self.next + len(self.shape):
            self.next = k + int((1.5 + self.rng.exponential(self.mean_gap)) * self.fps)
        if self.next <= k < self.next + len(self.shape):
            s = self.shape[k - self.next]
            for c in self.lids:
                q[c] = min(q[c], LOW[c] * s + q[c] * (1 - s))
        return q


class VeraEngine:
    def __init__(self, identity: str = "Claire", rig: Rig | None = None, calibration=CALIBRATION,
                 use_a2e: bool = True, listener=None, policy: EmotionPolicy | None = None, hold_s: float = HOLD_S,
                 seed: int = 0, a2e_every_s: float = A2E_EVERY_S, async_a2e: bool = False, a2e_threads: int = 3,
                 provider: str = "cpu", threads: int = 0):
        self.rig = rig or Rig()
        self.face = StreamingFace(identity, None, "landmark", self.rig, seed=seed, provider=provider, threads=threads)
        self.fps = self.face.m.fps
        self.hold = int(round(hold_s / STEP_S))
        self.a2e_every = a2e_every_s
        self.policy = policy or EmotionPolicy()
        self.cal = load_calibration(calibration) if calibration is not None else None
        self.a2e = None
        if use_a2e:
            import a2e as A2E
            self.a2e = A2E.Audio2Emotion(provider=provider, threads=a2e_threads if async_a2e else threads)
            self.a2e_len = self.a2e.buffer_len
        self.pending = None
        self.pool = None
        if use_a2e and async_a2e:
            from concurrent.futures import ThreadPoolExecutor
            self.pool = ThreadPoolExecutor(1)
        self.own_buf = np.zeros(0, np.float32)
        self.partner_buf = np.zeros(0, np.float32)
        self.own_vad, self.partner_vad = Activity(), Activity()
        self.listener = listener or RuleListener(seed=seed)
        self.head, self.blinks = Head(self.fps, seed), Blinks(self.fps, seed=seed)
        self.own_active_hist: list[bool] = []    # by own-audio step index
        self.own_db: list[float] = []
        self.partner_active_hist: list[bool] = []
        self.last_a2e = -10.0
        self.step_i = 0                         # wall step count (partner time)
        self.own_steps = 0
        self.face_frames: list[np.ndarray] = []
        self.log = {"state": [], "emotion": [], "a2e_calls": 0, "a2e_s": 0.0, "nods": [], "compute_s": [],
                    "a2e_source": [], "a2e_result_delay_s": []}

    # ------------------------------------------------------------------ inputs
    def _a2e_window(self, buf: np.ndarray) -> np.ndarray:
        window = buf[-self.a2e_len:]
        return np.concatenate([np.zeros(self.a2e_len - len(window), np.float32), window])

    def _a2e_run(self, window: np.ndarray) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        z = np.asarray(self.a2e.session.run(None, {self.a2e.input_name: window[None]})[0]).reshape(1, -1)
        return z, time.perf_counter() - t0

    def _a2e_apply(self, kind: str, z: np.ndarray, secs: float, wall: float) -> None:
        self.log["a2e_calls"] += 1
        self.log["a2e_s"] += secs
        self.log["a2e_source"].append((round(wall, 2), kind))
        if kind == "own":
            self.policy.set_own(EM.a2f_weights(z, calibration=self.cal, strength=self.policy.strength)[0])
        else:
            pp = EM.softmax(self.cal.apply(z) if self.cal is not None else z)[0]
            if self.cal is not None and self.cal.gate > 0:
                pp = np.where(pp >= self.cal.gate, pp, 0)      # react only to confident partner emotion
            self.policy.partner_p = pp

    def _a2e_tick(self, wall: float, upcoming_speech: bool, partner_active: bool) -> None:
        """One A2E call per stride on whichever channel talks. Async mode runs it in a worker thread
        (ONNX Runtime releases the GIL) so a 0.4 s inference never stalls the A2F frame loop; its result
        is applied on the first tick after it finishes."""
        if self.pending is not None:
            if not self.pending[0].done():
                return
            fut, kind, t_submit = self.pending
            z, secs = fut.result()
            self._a2e_apply(kind, z, secs, t_submit)
            self.log["a2e_result_delay_s"].append(round(wall - t_submit, 3))
            self.pending = None
        if wall - self.last_a2e < self.a2e_every - 1e-9:
            return
        kind = "own" if upcoming_speech else ("partner" if partner_active and self.policy.mirror_gain > 0 else None)
        if kind is None:
            return
        window = self._a2e_window(self.own_buf if kind == "own" else self.partner_buf)
        self.last_a2e = wall
        if self.pool is None:
            z, secs = self._a2e_run(window)
            self._a2e_apply(kind, z, secs, wall)
        else:
            self.pending = (self.pool.submit(self._a2e_run, window), kind, wall)

    def prime(self, own_chunk: np.ndarray) -> None:
        """TTS generated before wall time 0 (the first HOLD of the robot's audio)."""
        self.own_buf = np.concatenate([self.own_buf, own_chunk])
        self.own_active_hist.append(self.own_vad.push(own_chunk))
        self.own_db.append(self.own_vad.db)
        self.face_frames += list(self.face.push(own_chunk))

    def push(self, own_chunk: np.ndarray, partner_chunk: np.ndarray, dialogue: str | None = None) -> None:
        """One 50 ms wall tick: ``own_chunk`` is TTS audio HOLD ahead of ``partner_chunk``. Face frames
        accumulate in ``face_frames`` (own-audio time); neck and lids are composed at display time."""
        t0 = time.perf_counter()
        if dialogue is not None:
            self.policy.dialogue = None if dialogue == "neutral" else dialogue
        self.own_buf = np.concatenate([self.own_buf, own_chunk])
        self.partner_buf = np.concatenate([self.partner_buf, partner_chunk])
        self.own_active_hist.append(self.own_vad.push(own_chunk) if len(own_chunk) else False)
        self.own_db.append(self.own_vad.db)
        partner_active = self.partner_vad.push(partner_chunk)
        self.partner_active_hist.append(partner_active)
        wall = self.step_i * STEP_S
        speaking_now = self.own_active_hist[self.step_i]          # display time == wall
        upcoming_speech = any(self.own_active_hist[self.step_i:])  # TTS queued within HOLD
        self.policy.state = "speaking" if upcoming_speech else ("listening" if partner_active else "idle")
        # A2E on whoever talks (one network call per SDK stride, never both channels: CPU budget)
        if self.a2e is not None:
            self._a2e_tick(wall, upcoming_speech, partner_active)
        emo = self.policy.step(STEP_S)
        self.face.set_emotion(emo)          # takes effect in A2F windows fed from now on (own time wall + HOLD)
        depth = self.listener.push(partner_active, speaking_now, self)
        if depth is not None:               # decided at wall, starts at wall + delay (display time)
            self.head.nod(int(round((wall + getattr(self.listener, "delay", 0.2)) * self.fps)), depth)
            self.log["nods"].append(round(wall, 2))
        if speaking_now:
            self.head.speaking_onset(int(round(wall * self.fps)), self.own_db[self.step_i], self.own_db[self.step_i - 1]
                                     if self.step_i else -100.0)
        self.log["state"].append(self.policy.state)
        self.log["emotion"].append(emo.copy())
        self.face_frames += list(self.face.push(own_chunk))
        self.step_i += 1
        self.log["compute_s"].append(time.perf_counter() - t0)

    def display(self, k: int, face_q: np.ndarray) -> np.ndarray:
        """Display frame k (time k / fps): face from A2F + neck + blinks, using only decisions made by then."""
        step = min(int(k / self.fps / STEP_S), len(self.own_active_hist) - 1)
        q = face_q.copy()
        q[:3] = self.head.frame(k, bool(self.own_active_hist[step]))
        return self.blinks.apply(k, q)

    def finish(self) -> None:
        self.face_frames += list(self.face.push(np.zeros(0, np.float32), final=True))


def parse_dialogue(spec: str | None) -> list[tuple[float, str]]:
    if not spec:
        return []
    return sorted((float(t), lab) for t, lab in (item.split(":") for item in spec.split(",")))


def conversation(own: np.ndarray, partner: np.ndarray, out: Path, dialogue=(), identity: str = "Claire",
                 listener=None, use_a2e: bool = True, calibration=CALIBRATION, render: bool = True,
                 title: str = "VERA: A2F-3D + A2E", seed: int = 0, size: int = 480, a2e_every_s: float = A2E_EVERY_S,
                 mirror_gain: float = 0.0, realtime: bool = False, provider: str = "cpu", threads: int = 0) -> dict:
    """realtime: pace the 50 ms ticks on the wall clock, run A2E in a worker thread, and check every
    A2F frame against its display deadline (frame k must exist by wall time k / fps)."""
    """Run the engine over a recorded two-channel conversation exactly as it would run live, then render."""
    n = min(len(own), len(partner))
    own, partner = own[:n].astype(np.float32), partner[:n].astype(np.float32)
    eng = VeraEngine(identity, calibration=calibration if use_a2e else None, use_a2e=use_a2e, listener=listener, seed=seed,
                     a2e_every_s=a2e_every_s, policy=EmotionPolicy(mirror_gain=mirror_gain), async_a2e=realtime, provider=provider, threads=threads)
    hop = int(STEP_S * SR)
    dlg = list(dialogue)
    for j in range(eng.hold):                      # TTS generated ahead of wall time 0 (during the hold)
        eng.prime(own[j * hop:(j + 1) * hop])
    ready = [0.0] * len(eng.face_frames)           # wall time at which each face frame existed
    t_start = time.perf_counter()
    for i in range(int(np.ceil(n / hop))):
        wall = i * STEP_S
        if realtime:
            time.sleep(max(0.0, t_start + wall + STEP_S - time.perf_counter()))   # chunk complete at its end
        label = None
        while dlg and dlg[0][0] <= wall:
            label = dlg.pop(0)[1]
        lo = (i + eng.hold) * hop
        eng.push(own[lo:lo + hop] if lo < n else np.zeros(hop, np.float32), partner[i * hop:(i + 1) * hop], label)
        now = time.perf_counter() - t_start
        ready += [now] * (len(eng.face_frames) - len(ready))
    eng.finish()
    wall_s = time.perf_counter() - t_start
    q = np.array([eng.display(k, f) for k, f in enumerate(eng.face_frames[: int(n / SR * eng.fps)])])
    out.mkdir(parents=True, exist_ok=True)
    report = {"seconds": n / SR, "frames": len(q), "realtime_factor": wall_s / (n / SR),
              "a2e_calls": eng.log["a2e_calls"], "a2e_s": eng.log["a2e_s"],
              "state_share": {s: eng.log["state"].count(s) / len(eng.log["state"]) for s in ("speaking", "listening", "idle")},
              "nods_at_s": eng.log["nods"], "a2e_sources": eng.log["a2e_source"], "emotion_mean": dict(zip(P.EMOTIONS, np.mean(eng.log["emotion"], 0).round(3).tolist())),
              "compute_ms_per_tick": {"mean": 1e3 * float(np.mean(eng.log["compute_s"])),
                                      "p99": 1e3 * float(np.percentile(eng.log["compute_s"], 99))},
              "realtime": realtime}
    if realtime:
        k = np.arange(min(len(ready), len(q)))
        slack = k / eng.fps - np.array(ready[:len(k)])            # > 0: ready before it must be shown
        report["display_deadline"] = {"frames": int(len(k)), "missed": int((slack < 0).sum()),
                                      "missed_fraction": float((slack < 0).mean()),
                                      "slack_s_min": float(slack.min()), "slack_s_p5": float(np.percentile(slack, 5)),
                                      "slack_s_median": float(np.median(slack))}
        if eng.log["a2e_result_delay_s"]:
            report["a2e_result_delay_s"] = {"mean": float(np.mean(eng.log["a2e_result_delay_s"])),
                                            "max": float(np.max(eng.log["a2e_result_delay_s"]))}
    np.savez_compressed(out / "vera.npz", targets=q, fps=eng.fps, emotion=np.array(eng.log["emotion"]),
                        state=np.array(eng.log["state"]), nods=np.array(eng.log["nods"]))
    if render:
        report["video"] = str(render_video(q, eng, own, partner, out, title, size))
    (out / "vera.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def render_video(q: np.ndarray, eng: VeraEngine, own, partner, out: Path, title: str, size: int) -> Path:
    import soundfile as sf

    sf.write(out / "mix.wav", np.stack([own, partner], 1) * 0.9, SR)   # robot left, partner right
    emo, states = np.array(eng.log["emotion"]), eng.log["state"]
    overlay = Overlay(title, emo, states, eng.log["nods"], own, partner, eng.fps, size)
    video = out / "vera.mp4"
    eng.rig.simulate(q, eng.fps, video=video, audio=out / "mix.wav", size=size, overlay=overlay)
    return video


class Overlay:
    """Side panel: state, A2F emotion input, both waveforms with a cursor, nod markers."""
    W = 360

    def __init__(self, title, emo, states, nods, own, partner, fps, size):
        from matplotlib import get_data_path
        from PIL import ImageFont
        font = str(Path(get_data_path()) / "fonts/ttf/DejaVuSans.ttf")
        self.f12, self.f14 = ImageFont.truetype(font, 12), ImageFont.truetype(font, 14)
        self.title, self.emo, self.states, self.nods, self.fps, self.size = title, emo, states, nods, fps, size
        self.waves = []
        for x in (own, partner):
            hop = max(1, len(x) // self.W)
            w = np.array([np.abs(x[i * hop:(i + 1) * hop]).max() if i * hop < len(x) else 0 for i in range(self.W)])
            self.waves.append(w / max(w.max(), 1e-6))
        self.dur = len(own) / SR

    def __call__(self, t, rgb):
        if rgb is None:
            return self.size + self.W
        from PIL import Image, ImageDraw
        canvas = Image.new("RGB", (self.size + self.W, self.size), "#0b1220")
        canvas.paste(Image.fromarray(rgb), (0, 0))
        d = ImageDraw.Draw(canvas)
        x0, y = self.size + 12, 8
        sec = t / self.fps
        i = min(int(sec / STEP_S), len(self.states) - 1)
        d.text((x0, y), self.title, font=self.f14, fill="#f8fafc"); y += 22
        color = {"speaking": "#5eead4", "listening": "#fbbf24", "idle": "#94a3b8"}[self.states[i]]
        d.text((x0, y), f"t = {sec:5.1f} s   state: {self.states[i]}", font=self.f12, fill=color); y += 20
        d.text((x0, y), "A2F emotion input (from A2E + policy)", font=self.f12, fill="#a5b7ce"); y += 16
        for j, name in enumerate(P.EMOTIONS):
            v = float(self.emo[i, j])
            d.text((x0, y), name, font=self.f12, fill="#e2e8f0")
            d.rectangle((x0 + 110, y + 3, x0 + 330, y + 12), fill="#1f2a3a")
            d.rectangle((x0 + 110, y + 3, x0 + 110 + 220 * min(v / 0.6, 1), y + 12), fill="#f472b6")
            y += 14
        recent = [n for n in self.nods if 0 <= sec - n < 1.0]
        d.text((x0, y + 4), "listener nod" if recent else "", font=self.f14, fill="#fbbf24")
        for row, (w, label) in enumerate(zip(self.waves, ("robot (TTS)", "partner (mic)"))):
            base = self.size - 110 + row * 55
            d.text((self.size + 8, base - 26), label, font=self.f12, fill="#a5b7ce")
            for k, a in enumerate(w):
                d.line((self.size + k, base - 18 * a, self.size + k, base + 18 * a), fill="#334155" if row else "#155e75")
        cx = self.size + sec / self.dur * self.W
        d.line((cx, self.size - 140, cx, self.size - 30), fill="#f8fafc")
        return np.asarray(canvas)


def main(argv=None):
    from a2f import load_audio

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    cv = sub.add_parser("conversation", help="robot TTS wav + partner wav -> VERA face video and json")
    cv.add_argument("robot", type=Path)
    cv.add_argument("partner", type=Path)
    cv.add_argument("--start", type=float, default=0.0)
    cv.add_argument("--seconds", type=float, default=None)
    cv.add_argument("--dialogue", help="time:label,... labels: " + ", ".join(EM.DIALOGUE))
    cv.add_argument("--no-a2e", action="store_true")
    cv.add_argument("--raw-a2e", action="store_true", help="uncalibrated A2E (NVIDIA's raw outputs)")
    cv.add_argument("--identity", default="Claire")
    cv.add_argument("--listener", default="rule", help="rule | path to a learned listener checkpoint")
    cv.add_argument("--no-video", action="store_true")
    cv.add_argument("--a2e-every", type=float, default=A2E_EVERY_S, help="seconds between A2E inferences (SDK: 31/30)")
    cv.add_argument("--title", default="VERA: A2F-3D + A2E")
    cv.add_argument("--realtime", action="store_true", help="wall-clock pacing, async A2E, display-deadline check")
    cv.add_argument("--mirror", type=float, default=0.0, help="listening: react to the partner's A2E emotion "
                    "(off by default: not supported by data, results/listening_face.json)")
    cv.add_argument("--no-gate", action="store_true", help="robot channel is clean TTS: skip the bleed gate "
                    "(default gates a recorded human channel, behavior.gate_own_voice, so it looks like TTS)")
    cv.add_argument("--out", type=Path, default=HERE / "outputs" / "vera")
    cv.add_argument("--provider", choices=("cpu", "cuda", "coreml"), default="cpu")
    cv.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    own, partner = load_audio(a.robot), load_audio(a.partner)
    s0 = int(a.start * SR)
    s1 = s0 + int(a.seconds * SR) if a.seconds else None
    own, partner = own[s0:s1], partner[s0:s1]
    if not a.no_gate:
        from behavior import gate_own_voice
        own = gate_own_voice(own, partner)
    listener = None
    if a.listener != "rule":
        import listener as LS
        listener = LS.LearnedListener.load(a.listener)
    rep = conversation(own, partner, a.out, parse_dialogue(a.dialogue), a.identity, listener,
                       use_a2e=not a.no_a2e, calibration=None if a.raw_a2e else CALIBRATION, render=not a.no_video,
                       title=a.title, a2e_every_s=a.a2e_every, mirror_gain=a.mirror, realtime=a.realtime,
                       provider=a.provider, threads=a.threads)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
