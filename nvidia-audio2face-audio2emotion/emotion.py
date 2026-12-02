"""Emotion for VERA's face: Audio2Emotion v3.0 calibrated, combined with dialogue state, fed to A2F-3D.

Why this exists (results/a2e_bias.json): raw A2E says "sad" for 50-55% of everyday speech, so in
conversation it would make the robot's face mildly sad most of the time. This module

* caches raw A2E logits on labeled acted speech (RAVDESS) and on real conversation (Seamless,
  together with the speaker's own measured facial action units at the same moments),
* fits a calibration: a per-emotion logit offset b and a temperature T, applied before the SDK
  post-processing (softmax(T * (z + b))), on RAVDESS actors 1-12 and checked on actors 13-24,
* gives VERA one emotion policy that combines both NVIDIA models: A2F's emotion input is the
  dialogue state's emotion (when the dialogue manager supplies one) blended with calibrated A2E on
  the voice that is driving the face, with neutral (A2E's unmapped class) as the default.

RAVDESS (Livingstone & Russo 2018, CC BY-NC-SA 4.0, zenodo.org/records/1188976): 24 actors,
2 statements, 8 emotions, 2 intensities. File name 03-01-EE-II-SS-RR-AA.wav; EE: 01 neutral,
02 calm, 03 happy, 04 sad, 05 angry, 06 fearful, 07 disgust, 08 surprised. Calm is scored as
neutral; surprised has no A2E class and is only used for the "how often is it called sad" counts.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RAVDESS = HERE / "data" / "ravdess"
CACHE = HERE / "cache" / "a2e_logits"
A2E_EMOTIONS = ("angry", "disgust", "fear", "happy", "neutral", "sad")
RAVDESS_CODES = {1: "neutral", 2: "calm", 3: "happy", 4: "sad", 5: "angry", 6: "fearful", 7: "disgust", 8: "surprised"}
RAVDESS_TO_A2E = {"neutral": "neutral", "calm": "neutral", "happy": "happy", "sad": "sad", "angry": "angry",
                  "fearful": "fear", "disgust": "disgust"}  # surprised: no A2E class
SR = 16000


def centered_window(audio: np.ndarray, length: int = 60000) -> np.ndarray:
    """A short clip centered in one A2E input window, zero padded (the SDK pads the same way)."""
    audio = np.asarray(audio, np.float32)[:length]
    out = np.zeros(length, np.float32)
    start = (length - len(audio)) // 2
    out[start:start + len(audio)] = audio
    return out


def extract_ravdess(model, root: Path = RAVDESS) -> Path:
    from a2f import load_audio

    files = sorted(root.glob("Actor_*/*.wav"))
    rows, logits = [], []
    for k, f in enumerate(files):
        parts = [int(p) for p in f.stem.split("-")]
        audio = load_audio(f)
        z = model.session.run(None, {model.input_name: centered_window(audio, model.buffer_len)[None]})[0]
        logits.append(np.asarray(z).reshape(-1))
        rows.append((parts[2], parts[3], parts[4], parts[6], len(audio) / SR))
        if (k + 1) % 200 == 0:
            print(f"ravdess {k + 1}/{len(files)}", flush=True)
    rows = np.array(rows, np.float64)
    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / "ravdess.npz"
    np.savez(out, logits=np.array(logits, np.float32), emotion=rows[:, 0].astype(int), intensity=rows[:, 1].astype(int),
             statement=rows[:, 2].astype(int), actor=rows[:, 3].astype(int), seconds=rows[:, 4],
             files=np.array([f.name for f in files]))
    return out


def extract_conversation(model, folders: list[Path], name: str, max_s: float = 180.0, stride_s: float = 2.0) -> Path:
    """A2E logits every ``stride_s`` on each participant's own audio, with that participant's measured
    facial AUs (speech_ai human channels, 30 Hz) averaged over the same 3.75 s window and own-voice activity."""
    import sys
    from a2f import load_audio
    sys.path.insert(0, str(HERE.parent))
    from behavior import activity

    keys = ("logits", "time", "speaker", "au", "voice")
    acc = {k: [] for k in keys}
    au_names = None
    for i, folder in enumerate(folders):
        audio = load_audio(folder / "audio-16k.wav")[: int(max_s * SR)]
        teacher = np.load(folder / "teacher.npz")
        human, valid = teacher["human"], teacher["human_valid"] > 0
        au_names = [str(c) for c in teacher["channels"]][5:]
        _, act = activity(audio)  # 20 Hz
        half = model.buffer_len // 2
        padded = np.concatenate([np.zeros(half, np.float32), audio, np.zeros(half, np.float32)])
        for t in np.arange(half / SR, len(audio) / SR - half / SR, stride_s):
            s = int(t * SR)
            window = padded[s:s + model.buffer_len]  # centered on t (padded offset == half)
            z = np.asarray(model.session.run(None, {model.input_name: window[None]})[0]).reshape(-1)
            a, b = int((t - half / SR) * 30), int((t + half / SR) * 30)
            ok = valid[a:b]
            au = human[a:b][ok, 5:].mean(0) if ok.sum() > 10 else np.full(human.shape[1] - 5, np.nan)
            voice = act[int((t - half / SR) * 20):int((t + half / SR) * 20)].mean()
            for k, v in zip(keys, (z, t, i, au, voice)):
                acc[k].append(v)
        print(f"{name} {i + 1}/{len(folders)} {folder.name}", flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / f"{name}.npz"
    np.savez(out, **{k: np.array(v, np.float32) for k, v in acc.items()}, au_names=np.array(au_names),
             speakers=np.array([f.name for f in folders]))
    return out


# --------------------------------------------------------------------------- calibration
def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


@dataclass
class Calibration:
    """p = softmax(temperature * (logits + bias)); identity when bias = 0, temperature = 1.
    gate: after the softmax, emotions with calibrated probability below ``gate`` are dropped (the face
    stays neutral unless A2E is confident); 0 disables it."""
    bias: np.ndarray
    temperature: float = 1.0
    gate: float = 0.0

    def apply(self, logits: np.ndarray) -> np.ndarray:
        """Calibrated logits, to pass to Audio2Emotion.postprocess (which applies emotion_contrast = 1)."""
        return self.temperature * (np.asarray(logits) + self.bias)

    def to_json(self) -> dict:
        return {"emotions": list(A2E_EMOTIONS), "bias": [float(b) for b in self.bias],
                "temperature": float(self.temperature), "gate": float(self.gate)}

    @classmethod
    def load(cls, path: Path) -> "Calibration":
        d = json.loads(Path(path).read_text())
        d = d.get("calibration", d)          # a bare calibration or results/a2e_calibration.json
        assert tuple(d["emotions"]) == A2E_EMOTIONS
        return cls(np.array(d["bias"], np.float32), float(d["temperature"]), float(d.get("gate", 0.0)))

    @classmethod
    def identity(cls) -> "Calibration":
        return cls(np.zeros(len(A2E_EMOTIONS), np.float32), 1.0)


def fit_calibration(logits: np.ndarray, labels: np.ndarray, weights: np.ndarray | None = None,
                    l2: float = 1e-3, fit_temperature: bool = True) -> Calibration:
    """Maximum likelihood bias (+ temperature) on labeled logits; class-balanced by default.

    Only 6 (+1) parameters, so it cannot learn anything about the audio: it only moves the decision
    boundaries of NVIDIA's classifier. Balanced weights keep a frequent class from buying accuracy.
    """
    from scipy.optimize import minimize

    labels = np.asarray(labels, int)
    if weights is None:
        counts = np.bincount(labels, minlength=len(A2E_EMOTIONS)).astype(float)
        weights = (1.0 / np.maximum(counts, 1))[labels]
    weights = weights / weights.sum()

    def loss(theta):
        b, t = theta[:6], (np.exp(theta[6]) if fit_temperature else 1.0)
        z = t * (logits + b)
        z = z - z.max(1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(1, keepdims=True))
        return -(weights * logp[np.arange(len(labels)), labels]).sum() + l2 * (b ** 2).sum()

    theta = minimize(loss, np.zeros(7), method="L-BFGS-B").x
    bias = theta[:6] - theta[:6].mean()  # softmax is shift invariant; center for readability
    return Calibration(bias.astype(np.float32), float(np.exp(theta[6])) if fit_temperature else 1.0)


def scores(probs: np.ndarray, labels: np.ndarray) -> dict:
    pred = probs.argmax(1)
    per_class = {A2E_EMOTIONS[c]: float((pred[labels == c] == c).mean()) for c in np.unique(labels)}
    confusion = np.zeros((6, 6), int)
    for y, p in zip(labels, pred):
        confusion[y, p] += 1
    return {"accuracy": float((pred == labels).mean()), "balanced_accuracy": float(np.mean(list(per_class.values()))),
            "recall": per_class, "nll": float(-np.log(probs[np.arange(len(labels)), labels] + 1e-9).mean()),
            "predicted_share": {e: float((pred == i).mean()) for i, e in enumerate(A2E_EMOTIONS)},
            "confusion_rows_true_cols_pred": confusion.tolist()}


# --------------------------------------------------------------------------- VERA's emotion policy
A2F_EMOTIONS = ("amazement", "anger", "cheekiness", "disgust", "fear", "grief", "joy", "outofbreath", "pain", "sadness")
# Dialogue-state labels a dialogue manager / LLM can emit -> A2F emotion vector (A2F accepts these directly).
DIALOGUE = {"neutral": {}, "happy": {"joy": 1.0}, "amused": {"joy": 0.7, "cheekiness": 0.5},
            "surprised": {"amazement": 1.0}, "interested": {"amazement": 0.4, "joy": 0.3},
            "sad": {"sadness": 1.0}, "sympathetic": {"sadness": 0.4, "grief": 0.2},
            "angry": {"anger": 1.0}, "afraid": {"fear": 1.0}, "disgusted": {"disgust": 1.0}}


def dialogue_vector(label: str | None, strength: float = 0.6) -> np.ndarray:
    v = np.zeros(len(A2F_EMOTIONS), np.float32)
    for name, w in DIALOGUE.get(label or "neutral", {}).items():
        v[A2F_EMOTIONS.index(name)] = w * strength
    return v


def blend(a2e_track: np.ndarray | None, dialogue: np.ndarray | None, a2e_weight: float = 0.5) -> np.ndarray:
    """Per-frame A2F emotion [n, 10]: dialogue state sets the target, calibrated A2E adds the voice's
    moment-to-moment colour. With no dialogue label, A2E alone (calibrated); with neither, neutral."""
    if a2e_track is None and dialogue is None:
        raise ValueError("need an A2E track or a dialogue vector")
    if a2e_track is None:
        return np.asarray(dialogue, np.float32)[None]
    if dialogue is None:
        return a2e_track
    return np.clip((1 - a2e_weight) * dialogue[None] + a2e_weight * a2e_track, 0, 1).astype(np.float32)


# --------------------------------------------------------------------------- analysis helpers
def a2f_weights(logits: np.ndarray, contrast: float = 1.0, max_emotions: int = 6, strength: float = 0.6,
                calibration: Calibration | None = None) -> np.ndarray:
    """Per-inference A2E -> A2F emotion weights in A2E order (neutral column = 0), as the SDK's
    post-processing computes them before temporal blending: softmax(contrast * z), neutral unmapped
    (zeroed, not renormalized), keep the max_emotions largest, times emotion_strength."""
    z = calibration.apply(logits) if calibration is not None else np.asarray(logits)
    p = softmax(contrast * z)
    if calibration is not None and calibration.gate > 0:
        p = np.where(p >= calibration.gate, p, 0)
    p[:, A2E_EMOTIONS.index("neutral")] = 0
    if max_emotions < 6:
        drop = np.argsort(p, 1)[:, :6 - max_emotions]
        np.put_along_axis(p, drop, 0, 1)
    return p * strength


def ravdess_labels(d) -> tuple[np.ndarray, np.ndarray]:
    """(mask of clips with an A2E class, A2E label index) for a cached RAVDESS npz."""
    names = [RAVDESS_CODES[int(e)] for e in d["emotion"]]
    mask = np.array([n in RAVDESS_TO_A2E for n in names])
    labels = np.array([A2E_EMOTIONS.index(RAVDESS_TO_A2E[n]) if n in RAVDESS_TO_A2E else -1 for n in names])
    return mask, labels


def face_effect(logits, labels, names, **kw) -> dict:
    """What reaches A2F: on neutral/calm clips any emotion weight is spurious; on emotional clips the
    weight on the correct emotion is signal and weight on other emotions is wrong colour."""
    w = a2f_weights(logits, **kw)
    neutral = np.isin(names, ("neutral", "calm"))
    emo = (~neutral) & (labels >= 0)
    correct = w[emo, labels[emo]]
    wrong = w[emo].sum(1) - correct
    return {"spurious_on_neutral_total": float(w[neutral].sum(1).mean()),
            "spurious_on_neutral_max": float(w[neutral].max(1).mean()),
            "signal_correct_emotion": float(correct.mean()), "wrong_emotions": float(wrong.mean()),
            "signal_to_spurious": float(correct.mean() / max(w[neutral].sum(1).mean(), 1e-6)),
            "sad_weight_on_neutral": float(w[neutral, A2E_EMOTIONS.index("sad")].mean())}
