"""Audio -> (A2E) -> A2F-3D -> robot-independent features -> Samhita rig targets, with caching.

``analyze`` runs the NVIDIA models once per (audio, identity, emotion, seed, params) and caches a
compact result (blendshapes, jaw, eyes, landmark features, frontal skin) under cache/a2f/.
``targets`` turns a cached result into [T, 27] rig joint targets at 60 fps with one retarget method.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

import a2e as A2E
import retarget as RT
from a2f import ARKIT, MODEL_DIR, Audio2Face3D, BlendshapeSolver, FaceParams, load_audio

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache" / "a2f"
EMOTIONS = ("amazement", "anger", "cheekiness", "disgust", "fear", "grief", "joy", "outofbreath", "pain", "sadness")
METHODS = ("au", "direct", "landmark", "geometry")
_MODELS: dict = {}
_LANDMARK_SETS = None


def emotion_vector(spec: str | dict | None) -> np.ndarray:
    """'joy:0.8,amazement:0.3' / {'joy': 0.8} / None -> A2F's 10-dim emotion vector."""
    v = np.zeros(len(EMOTIONS), np.float32)
    if not spec:
        return v
    items = spec.items() if isinstance(spec, dict) else (p.split(":") for p in spec.split(","))
    for name, value in items:
        v[EMOTIONS.index(name.strip())] = float(value)
    return v


def model(identity: str, provider: str = "cpu", threads: int = 0, **params) -> Audio2Face3D:
    key = (identity, provider, threads, tuple(sorted(params.items())))
    if key not in _MODELS:
        base = FaceParams.from_json(MODEL_DIR / f"model_config_{identity}.json", **params)
        _MODELS[key] = Audio2Face3D(identity, provider=provider, params=base, threads=threads)
    return _MODELS[key]


def eye_rest(identity: str, provider: str = "cpu", threads: int = 0) -> np.ndarray:
    path = CACHE / f"eye_rest_{identity}_{provider}.npy"
    if not path.exists():
        m = model(identity, provider, threads)
        raw, _ = m.run_network(np.zeros(3 * 16000, np.float32))
        rest = m.postprocess(raw, use_saccades=False).eyes.mean(0)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, rest)
    return np.load(path)


def analyze(audio: str | Path | np.ndarray, identity: str = "Claire", emotion=None, seed: int = 0,
            use_a2e: bool = False, provider: str = "cpu", tag: str | None = None, refresh: bool = False,
            a2e_calibration: str | None = None, threads: int = 0, **params) -> dict:
    """Run A2F-3D (and A2E if requested and available) and return the cached compact result."""
    global _LANDMARK_SETS
    if isinstance(audio, (str, Path)):
        samples, name = load_audio(audio), str(audio)
    else:
        samples, name = np.asarray(audio, np.float32), tag or "array"
    emo = emotion_vector(emotion) if not isinstance(emotion, np.ndarray) else emotion
    digest = hashlib.sha1(samples.tobytes() + json.dumps([identity, emo.tolist(), seed, use_a2e, provider, sorted(params.items())]
                                                    + ([Path(a2e_calibration).read_text()] if use_a2e and a2e_calibration else []))
                          .encode()).hexdigest()[:16]
    path = CACHE / f"{identity}-{digest}.npz"
    if path.exists() and not refresh:
        with np.load(path, allow_pickle=False) as z:
            out = {k: z[k] for k in z.files}
        out["meta"] = json.loads(str(out["meta"]))
        return out
    m = model(identity, provider, threads, **params)
    n_frames = int(np.floor((len(samples) - 1) * m.fps / m.rate)) + 1
    meta = {"audio": name, "identity": identity, "seed": seed, "params": params, "emotion_input": emo.tolist(),
            "a2e": None, "audio_s": len(samples) / m.rate,
            "a2e_calibration": str(a2e_calibration) if use_a2e and a2e_calibration else None}
    if use_a2e:
        if not A2E.available():
            raise RuntimeError("Audio2Emotion v3.0 weights are not downloaded (gated repo; accept its license first)")
        key = ("a2e", provider, str(a2e_calibration))
        if key not in _MODELS:
            _MODELS[key] = A2E.Audio2Emotion(provider=provider, calibration=a2e_calibration, threads=threads)
        emo_model = _MODELS[key]
        track = emo_model.track(samples, m.emotions, m.fps, n_frames)
        emotion_track = track["emotion"] + emo[None]  # manual vector acts as an additive bias
        meta["a2e"] = {"timing": track["timing"], "key_times": track["key_times"].tolist(),
                       "key_probs": track["key_probs"].tolist(), "a2e_emotions": list(track["a2e_emotions"])}
    else:
        emotion_track = np.broadcast_to(emo, (n_frames, len(EMOTIONS))).copy()
    raw, timing = m.run_network(samples, emotion_track, seed)
    result = m.postprocess(raw, timing)
    import time

    t0 = time.perf_counter()
    weights = BlendshapeSolver(m.dir, identity).solve(result.skin)
    timing["solve_s_total"] = time.perf_counter() - t0
    if _LANDMARK_SETS is None:
        _LANDMARK_SETS = RT.a2f_landmark_vertices()
    bs = np.load(MODEL_DIR / f"bs_skin_{identity}.npz")
    frontal = bs["frontalMask"]
    meta["timing"] = timing
    out = {"fps": np.float32(m.fps), "blendshapes": weights, "jaw": RT.jaw_angle(result.jaw).astype(np.float32),
           "eyes": result.eyes.astype(np.float32), "eye_rest": eye_rest(identity, provider, threads).astype(np.float32),
           "features": RT.a2f_features(result.skin, m.neutral_skin, _LANDMARK_SETS),
           "frontal": frontal, "frontal_skin": result.skin[:, frontal].astype(np.float32),
           "emotion": emotion_track.astype(np.float32), "meta": np.array(json.dumps(meta))}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    out["meta"] = meta
    return out


_RETARGETERS: dict = {}


def retargeter(kind: str, rig, identity: str = "Claire", **kw):
    key = (kind, identity, tuple(sorted(kw.items())))
    if key not in _RETARGETERS:
        if kind == "landmark":
            lm = RT.LandmarkRetarget(rig, **kw)
            saved = json.loads((HERE / "results" / "retarget_compare.json").read_text())["landmark_calibration"]
            lm.scale_up = np.array([saved["up_cm"][name] for name in RT.FEATURES])
            lm.scale_down = np.array([saved["down_cm"][name] for name in RT.FEATURES])
            _RETARGETERS[key] = lm
        elif kind == "geometry":
            _RETARGETERS[key] = RT.GeometryRetarget(rig, identity, **kw)
    return _RETARGETERS[key]


def corpus_features() -> np.ndarray:
    """A2F landmark features over the calibration corpus (experiments.corpus_items), cached."""
    path = HERE / "cache" / "calibration_features.npy"
    if path.exists():
        return np.load(path)
    import experiments

    feats = [analyze(wav, identity, emo)["features"] for _, wav, identity, emo in experiments.corpus_items()]
    allf = np.vstack(feats)
    np.save(path, allf)
    return allf


def targets(result: dict, method: str, rig, jaw_gain: float = 2.5, eye_gain: float = 1.0, gain: float = 1.0,
            head: np.ndarray | None = None, **kw) -> np.ndarray:
    """Cached A2F result -> [T, 27] rig targets at the A2F frame rate (60 fps)."""
    eyes4 = RT.eyes_to_rig(result["eyes"], result["eye_rest"])
    w = result["blendshapes"]
    if method == "au":
        q = RT.assemble(RT.au_method(w, gain), result["jaw"], eyes4, jaw_gain, eye_gain)
    elif method == "direct":
        q = RT.assemble(RT.direct_method(w, gain), result["jaw"], eyes4, jaw_gain, eye_gain)
    elif method == "landmark":
        lm = retargeter("landmark", rig, **kw)
        q = lm(result["features"] * gain)
        q = RT.assemble(q, q[:, RT.channel("jaw_open")], eyes4, 1.0, eye_gain)  # jaw solved from chin/aperture
    elif method == "geometry":
        geo = retargeter("geometry", rig, result["meta"]["identity"], **kw)
        neutral = np.load(MODEL_DIR / f"model_data_{result['meta']['identity']}.npz")["neutral_skin"]
        skin = np.repeat(neutral[None], len(w), 0)
        skin[:, result["frontal"]] = result["frontal_skin"]
        q = geo(skin, neutral, np.clip(jaw_gain * result["jaw"], 0, None), gain=gain)
        q = RT.assemble(q, np.clip(jaw_gain * result["jaw"], 0, None), eyes4, 1.0, eye_gain)
    else:
        raise ValueError(f"method must be one of {METHODS}")
    if head is not None:
        q[:, :3] = head
    return q


def top_blendshapes(w: np.ndarray, k: int = 8) -> list[str]:
    return [ARKIT[i] for i in np.argsort(-w.mean(0))[:k]]
