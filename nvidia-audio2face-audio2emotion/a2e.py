"""Audio2Emotion v3.0 (NVIDIA, wav2vec2-based classifier) -> A2F-3D's 10-emotion conditioning track.

Network: NVIDIA's ``network.onnx`` from huggingface.co/nvidia/Audio2Emotion-v3.0 (gated; licensed
only for use with Audio2Face, not as a standalone emotion recognizer). Python port of the SDK path
(audio2emotion-sdk @1ca0f02):

* windowing  executor_classifier_core.cpp: window = buffer_len samples centered on the target
             (start = target - buffer_len/2, zero-padded), one inference every
             (inferences_to_skip + 1) frames at frame_rate. The SDK sample uses buffer_len 60000
             (3.75 s), 30 fps, skip 30 -> one inference per 31/30 s.
* post       postprocess.cpp: logits * emotion_contrast -> softmax -> zero unmapped -> keep the
             max_emotions largest -> scatter into A2F order via emotion_correspondence -> blend with
             the previous output (live_blend_coef) -> optional preferred emotion -> transition
             smoothing (fixed_dt / transition_smoothing) -> * emotion_strength.
* frames     executor.cpp: each inference is followed by post-processing of all (skip + 1) frames,
             so blending and transition smoothing advance at frame_rate (fixed_dt 0.033).
* sampling   emotion_accumulator / animated_tensor: linear interpolation between keyframes,
             clamped at the ends, at each A2F frame time.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "models" / "Audio2Emotion-v3.0"
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
from speech_ai.model_assets import A2E_RUNTIME_ASSETS, verify_a2e  # noqa: E402


def model_directory(model_dir=None):
    return Path(model_dir or os.environ.get('VERA_A2E_MODEL_DIR') or MODEL_DIR).expanduser()


def available(model_dir: Path | None = None) -> bool:
    return all((model_directory(model_dir) / name).is_file() for name in A2E_RUNTIME_ASSETS)


class Audio2Emotion:
    def __init__(self, model_dir: Path | None = None, provider: str = "cpu", buffer_len: int = 60000,
                 frame_rate: float = 30.0, inferences_to_skip: int = 30, calibration=None, threads: int = 0,
                 **post_overrides):
        """calibration: emotion.Calibration (or a path to its JSON) applied to the logits before the SDK
        post-processing; None keeps NVIDIA's raw outputs (the SDK behaviour)."""
        from ort_session import create

        self.dir = model_directory(model_dir)
        self.provenance = verify_a2e(self.dir)
        self.info = json.loads((self.dir / "network_info.json").read_text())
        cfg = json.loads((self.dir / "model_config.json").read_text())
        self.post = dict(cfg["post_processing_config"])
        self.post.update(post_overrides)
        self.emotions = tuple(self.info["emotions"])
        self.rate = int(self.info["audio_params"]["samplerate"])
        self.buffer_len, self.frame_rate, self.skip = buffer_len, frame_rate, inferences_to_skip
        t0 = time.perf_counter()
        self.session = create(self.dir / "network.onnx", provider, threads)
        self.load_s = time.perf_counter() - t0
        self.input_name = self.session.get_inputs()[0].name
        if calibration is not None and not hasattr(calibration, "apply"):
            from emotion import Calibration
            calibration = Calibration.load(calibration)
        self.calibration = calibration

    def logits(self, audio: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
        """Raw network outputs at the SDK's inference times. Returns (times_s [K], logits [K, 6], timing)."""
        audio = np.asarray(audio, np.float32) * float(self.post.get("input_strength", 1.0))
        stride = self.rate * (self.skip + 1) / self.frame_rate
        half = self.buffer_len // 2
        padded = np.concatenate([np.zeros(half, np.float32), audio, np.zeros(self.buffer_len, np.float32)])
        times, outs, secs = [], [], []
        k = 0
        while True:
            target = int(round(k * stride))
            if target >= len(audio) and k > 0:
                break
            window = padded[target:target + self.buffer_len][None]
            t0 = time.perf_counter()
            outs.append(np.asarray(self.session.run(None, {self.input_name: window})[0]).reshape(-1))
            secs.append(time.perf_counter() - t0)
            times.append(target / self.rate)
            k += 1
        return np.array(times), np.array(outs), {"inferences": k, "network_s_total": float(np.sum(secs)),
                                                 "network_s_mean": float(np.mean(secs))}

    def postprocess(self, logits: np.ndarray, a2f_emotions: tuple[str, ...], state: dict | None = None):
        """Per-frame post-processing. Returns [n, 10] (or ([n, 10], state) when ``state`` is passed, to resume)."""
        p = self.post
        spec = p["emotion_correspondence"]  # {a2e emotion: a2f index (-1 = unmapped)} or a list in a2e order
        corr = np.array([spec.get(e, -1) for e in self.emotions] if isinstance(spec, dict) else spec, int)
        n_out = int(p.get("output_emotion_length", len(a2f_emotions)))
        begin = np.array(p.get("beginning_emotion", np.zeros(n_out)), np.float32)
        preferred = np.array(p.get("preferred_emotion", np.zeros(n_out)), np.float32)
        resume = state is not None
        state = state or {}
        out, prev, prev_blend = [], state.get("prev"), state.get("prev_blend")
        a2f = state.get("a2f", begin).copy()  # the SDK's working buffer persists across frames
        if self.calibration is not None:
            logits = self.calibration.apply(logits)
        for z in logits:
            x = z * p["emotion_contrast"]
            x = np.exp(x - x.max()); x /= x.sum()
            if self.calibration is not None and getattr(self.calibration, "gate", 0) > 0:
                x = np.where(x >= self.calibration.gate, x, 0)   # VERA: neutral unless A2E is confident
            x[corr == -1] = 0
            if p["max_emotions"] < len(x):
                x[np.argsort(x)[:len(x) - int(p["max_emotions"])]] = 0
            for i, j in enumerate(corr):
                if j >= 0:
                    a2f[j] = x[i]
            source = begin if prev is None else prev
            a2f = (1 - p["live_blend_coef"]) * a2f + p["live_blend_coef"] * source
            prev = a2f.copy()
            if p.get("enable_preferred_emotion"):
                a2f = (1 - p["preferred_emotion_strength"]) * a2f + p["preferred_emotion_strength"] * preferred
            if prev_blend is not None:
                w = min(p["fixed_dt"] / max(p["transition_smoothing"], 1e-3), 1.0)
                a2f = w * a2f + (1 - w) * prev_blend
            prev_blend = a2f.copy()
            out.append(a2f * p["emotion_strength"])
        out = np.array(out, np.float32).reshape(-1, n_out)
        if resume:
            return out, {"prev": prev, "prev_blend": prev_blend, "a2f": a2f}
        return out

    def track(self, audio: np.ndarray, a2f_emotions: tuple[str, ...], fps: float, n_frames: int) -> dict:
        """Per-A2F-frame emotion vectors [n_frames, 10] plus the raw keyframes for inspection."""
        times, logits, timing = self.logits(audio)
        # The SDK post-processes every output frame (executor.cpp: 1 inference + the skipped frames, each
        # re-using that inference), so the blending / smoothing runs at frame_rate, not per inference.
        reps = self.skip + 1
        logits_f = np.repeat(logits, reps, axis=0)
        times = (times[:, None] + np.arange(reps)[None] / self.frame_rate).reshape(-1)
        keep = times < len(audio) / self.rate
        keys = self.postprocess(logits_f, a2f_emotions)[keep]
        times = times[keep]
        t = np.arange(n_frames) / fps
        per_frame = np.stack([np.interp(t, times, keys[:, j]) for j in range(keys.shape[1])], 1)
        cal = self.calibration.apply(logits) if self.calibration is not None else logits
        probs = np.exp(cal - cal.max(1, keepdims=True)); probs /= probs.sum(1, keepdims=True)
        return {"emotion": per_frame.astype(np.float32), "key_times": times, "key_a2f": keys,
                "key_probs": probs, "a2e_emotions": self.emotions, "timing": timing}
