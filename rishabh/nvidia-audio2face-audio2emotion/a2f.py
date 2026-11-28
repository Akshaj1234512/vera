"""Audio2Face-3D v3.0 (NVIDIA, diffusion, multi-identity) run with ONNX Runtime on CPU/CoreML.

The network is NVIDIA's released ``network.onnx`` (huggingface.co/nvidia/Audio2Face-3D-v3.0), run
unmodified. Everything around it is a Python port of the Audio2Face-3D SDK (github.com/NVIDIA/
Audio2Face-3D-SDK @1ca0f02), because the SDK itself needs CUDA + TensorRT and this runs on a Mac:

* windowing   executor_diffusion_core.cpp GetProgressParameters: 1 s windows of 16 kHz audio,
              starting at -padding_left, stride 0.5 s; of the 60 frames per window the center 30
              (frames 15..44) are kept, so output is 60 fps and frame m lands on t = m / 60 s.
* state       the GRU latents [2 steps, 2 layers, B, 256] are carried window to window.
* noise       N(0, 1) of shape [B, steps + 1, 60, 88831], fresh per window (curand in the SDK).
* skin        multitrack_animator_cuda.cu ComputeSkinPostProcessing: strength, blink / lip-open
              offsets, two-pole exponential smoothing split by a lower-face mask, face strengths.
* jaw         ComputeJawTransformKernel: rigid Kabsch fit of 5 jaw points -> 4x4 transform.
* eyes        ComputeEyesRotation: network angles * strength + saccade table * strength + offset.
* blendshapes blendshape_solver.cpp / blendshape_solver_base.cpp: masked (frontalMask) least
              squares onto the 52 ARKit shapes with L1 / L2 / symmetry / temporal terms, box
              [0, 1] (bvls), cancel pairs, multipliers and offsets, config from bs_skin_config.

Known SDK detail reproduced as-is: the temporal term adds ``TemporalReg * 100 * s`` to the system
matrix but only ``TemporalReg * s * w_prev`` to the right-hand side (blendshape_solver.cpp), so it
acts mostly as extra damping toward zero rather than a pure pull toward the previous frame.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "models" / "Audio2Face-3D-v3.0"
ARKIT = ("eyeBlinkLeft", "eyeLookDownLeft", "eyeLookInLeft", "eyeLookOutLeft", "eyeLookUpLeft", "eyeSquintLeft",
         "eyeWideLeft", "eyeBlinkRight", "eyeLookDownRight", "eyeLookInRight", "eyeLookOutRight", "eyeLookUpRight",
         "eyeSquintRight", "eyeWideRight", "jawForward", "jawLeft", "jawRight", "jawOpen", "mouthClose", "mouthFunnel",
         "mouthPucker", "mouthLeft", "mouthRight", "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft",
         "mouthFrownRight", "mouthDimpleLeft", "mouthDimpleRight", "mouthStretchLeft", "mouthStretchRight",
         "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthPressLeft", "mouthPressRight",
         "mouthLowerDownLeft", "mouthLowerDownRight", "mouthUpperUpLeft", "mouthUpperUpRight", "browDownLeft",
         "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight", "cheekPuff", "cheekSquintLeft",
         "cheekSquintRight", "noseSneerLeft", "noseSneerRight", "tongueOut")


def _slice(x: np.ndarray, start: int, n: int) -> np.ndarray:
    """x[start:start+n] with zeros outside the array."""
    out = np.zeros(n, np.float32)
    lo, hi = max(start, 0), min(start + n, len(x))
    if hi > lo:
        out[lo - start:hi - start] = x[lo:hi]
    return out


def load_audio(path: str | Path, rate: int = 16000) -> np.ndarray:
    """Any audio file -> mono float32 at ``rate`` (ffmpeg resampling, as the SDK sample expects 16 kHz)."""
    import subprocess

    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(rate),
                          "-f", "f32le", "pipe:1"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


_SESSIONS: dict = {}


def _session(path: Path, provider: str):
    key = (str(path), provider)
    if key not in _SESSIONS:
        _SESSIONS[key] = _new_session(path, provider)
    return _SESSIONS[key]


def _new_session(path: Path, provider: str):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = {"cpu": ["CPUExecutionProvider"],
                 "coreml": [("CoreMLExecutionProvider", {"MLComputeUnits": "ALL"}), "CPUExecutionProvider"]}[provider]
    return ort.InferenceSession(str(path), options, providers=providers)


@dataclass
class FaceParams:
    """The SDK's per-identity animator parameters (model_config_<identity>.json), all tweakable."""

    input_strength: float = 1.0
    upper_face_smoothing: float = 0.001
    lower_face_smoothing: float = 0.006
    upper_face_strength: float = 1.0
    lower_face_strength: float = 1.0
    face_mask_level: float = 0.6
    face_mask_softness: float = 0.0085
    skin_strength: float = 1.0
    blink_strength: float = 1.0
    blink_offset: float = 0.0
    lower_teeth_strength: float = 1.0
    lower_teeth_height_offset: float = 0.0
    lower_teeth_depth_offset: float = 0.0
    lip_open_offset: float = 0.0
    tongue_strength: float = 1.3
    tongue_height_offset: float = 0.0
    tongue_depth_offset: float = 0.0
    eyeballs_strength: float = 1.0
    saccade_strength: float = 0.6
    right_eye_rot_x_offset: float = 0.0
    right_eye_rot_y_offset: float = 0.0
    left_eye_rot_x_offset: float = 0.0
    left_eye_rot_y_offset: float = 0.0
    eyelid_open_offset: float = 0.0
    eye_saccade_seed: float = 0.0

    @classmethod
    def from_json(cls, path: Path, **overrides) -> "FaceParams":
        values = json.loads(path.read_text())["config"]
        known = {k: float(v) for k, v in values.items() if k in cls.__dataclass_fields__}
        return cls(**{**known, **overrides})


@dataclass
class A2FResult:
    fps: float
    skin: np.ndarray           # [T, 24002, 3] posed skin vertices (after SDK skin post-processing)
    skin_delta_raw: np.ndarray  # [T, 72006] raw network skin deltas
    jaw: np.ndarray            # [T, 4, 4] rigid jaw transform (column-major rows like the SDK output)
    jaw_points: np.ndarray     # [T, 5, 3] posed jaw points
    eyes: np.ndarray           # [T, 2, 2] (right, left) x (rot_x, rot_y), SDK units (degrees)
    blendshapes: np.ndarray | None = None  # [T, 52] ARKit weights in ARKIT order
    timing: dict = field(default_factory=dict)

    @property
    def times(self) -> np.ndarray:
        return np.arange(len(self.skin)) / self.fps


class Audio2Face3D:
    def __init__(self, identity: str = "Claire", model_dir: Path = MODEL_DIR, provider: str = "cpu",
                 params: FaceParams | None = None):
        self.dir = Path(model_dir)
        self.info = json.loads((self.dir / "network_info.json").read_text())
        p, a = self.info["params"], self.info["audio_params"]
        self.emotions = tuple(p["emotions"])
        self.identities = tuple(p["identities"])
        if identity not in self.identities:
            raise ValueError(f"identity must be one of {self.identities}")
        self.identity = identity
        self.sizes = (p["skin_size"], p["tongue_size"], p["jaw_size"], p["eyes_size"])
        self.steps, self.layers, self.latent = p["num_diffusion_steps"], p["num_gru_layers"], p["gru_latent_dim"]
        self.left, self.right, self.center = (p["num_frames_left_truncate"], p["num_frames_right_truncate"],
                                              p["num_frames_center"])
        self.frames_per_window = self.left + self.right + self.center
        self.buffer, self.pad_left, self.rate = a["buffer_len"], a["padding_left"], a["samplerate"]
        self.stride = self.buffer * self.center // self.frames_per_window          # 8000 samples
        self.target_offset = self.buffer * self.left // self.frames_per_window     # 4000 samples
        self.fps = self.rate * self.center / self.stride                           # 60
        self.params = params or FaceParams.from_json(self.dir / f"model_config_{identity}.json")
        data = np.load(self.dir / f"model_data_{identity}.npz")
        self.neutral_skin = data["neutral_skin"].astype(np.float32)
        self.neutral_jaw = data["neutral_jaw"].astype(np.float32)
        self.eye_close_delta = data["eye_close_pose_delta"].reshape(-1).astype(np.float32)
        self.lip_open_delta = data["lip_open_pose_delta"].reshape(-1).astype(np.float32)
        self.saccade = data["saccade_rot_matrix"].astype(np.float32)
        y = self.neutral_skin[:, 1]
        level, soft = self.params.face_mask_level, self.params.face_mask_softness
        mask = 1 / (1 + np.exp(-(level - (y - y.min()) / (y.max() - y.min())) / soft))
        self.lower_mask = np.repeat(mask, 3).astype(np.float32)  # 1 = lower face
        t0 = time.perf_counter()
        self.session = _session(self.dir / "network.onnx", provider)
        self.load_s = time.perf_counter() - t0
        self.provider = provider

    # ------------------------------------------------------------------ network
    def run_network(self, audio: np.ndarray, emotion: np.ndarray | None = None, seed: int = 0,
                    noise_scale: float = 1.0, crop_shift: int = 0) -> tuple[np.ndarray, dict]:
        """Raw network output [T, 88831] at 60 fps for mono 16 kHz ``audio``.

        ``emotion``: None (neutral), a [10] vector, or [T, 10] per output frame (A2F's 10 emotions).
        ``crop_shift`` (experimental, not SDK behavior): keep window frames 15+k..44+k instead of
        15..44 and shift the windows earlier by k frames, cutting lookahead by k/60 s.
        """
        audio = np.asarray(audio, dtype=np.float32) * self.params.input_strength
        total = int(np.floor((len(audio) - 1) * self.fps / self.rate)) + 1  # frames with target < len(audio)
        if emotion is None:
            emotion = np.zeros(len(self.emotions), dtype=np.float32)
        emotion = np.asarray(emotion, dtype=np.float32)
        per_frame = np.broadcast_to(emotion, (total, len(self.emotions))) if emotion.ndim == 1 else emotion
        if len(per_frame) < total:
            per_frame = np.vstack([per_frame, np.repeat(per_frame[-1:], total - len(per_frame), 0)])
        rng = np.random.default_rng(seed)
        identity = np.zeros((1, len(self.identities)), dtype=np.float32)
        identity[0, self.identities.index(self.identity)] = 1
        latents = np.zeros((self.steps, self.layers, 1, self.latent), dtype=np.float32)
        out = np.zeros((total, sum(self.sizes)), dtype=np.float32)
        padded = np.concatenate([np.zeros(self.pad_left, np.float32), audio, np.zeros(2 * self.buffer, np.float32)])
        spf = self.stride / self.center  # samples per output frame (266.67)
        window, written, seconds = 0, 0, []
        while written < total:
            start = window * self.stride - self.pad_left - int(round(crop_shift * spf))  # may be < 0
            first = start + self.target_offset + crop_shift * spf  # target sample of the first kept frame
            m0 = int(round(first / spf))                   # global frame index of center frame 0
            frames = [m0 + j for j in range(self.center)]
            keep = [(j, m) for j, m in enumerate(frames) if 0 <= m < total]
            emo = np.zeros((1, self.center, len(self.emotions)), dtype=np.float32)
            for j, m in enumerate(frames):
                emo[0, j] = per_frame[min(max(m, 0), total - 1)]
            noise = (rng.standard_normal((1, self.steps + 1, self.frames_per_window, sum(self.sizes)),
                                         dtype=np.float32) * noise_scale)
            t0 = time.perf_counter()
            pred, latents = self.session.run(None, {
                "window": _slice(padded, start + self.pad_left, self.buffer)[None],
                "identity": identity, "emotion": emo, "input_latents": latents, "noise": noise})
            seconds.append(time.perf_counter() - t0)
            for j, m in keep:
                out[m] = pred[0, self.left + crop_shift + j]
                written = max(written, m + 1)
            window += 1
        timing = {"windows": window, "network_s_mean": float(np.mean(seconds)), "network_s_max": float(np.max(seconds)),
                  "network_s_total": float(np.sum(seconds)), "audio_s": len(audio) / self.rate,
                  "realtime_factor": float(np.sum(seconds)) / max(len(audio) / self.rate, 1e-9),
                  "provider": self.provider}
        return out, timing

    # ------------------------------------------------------------------ SDK post-processing
    def postprocess(self, raw: np.ndarray, timing: dict | None = None, state: dict | None = None) -> A2FResult:
        """``state`` (returned in result.timing['state']) continues smoothing / saccades across chunks."""
        p = self.params
        skin_n, tongue_n, jaw_n, eyes_n = self.sizes
        skin_raw = raw[:, :skin_n]
        jaw_raw = raw[:, skin_n + tongue_n:skin_n + tongue_n + jaw_n]
        eyes_raw = raw[:, skin_n + tongue_n + jaw_n:]
        dt = 1 / self.fps
        a_low = 1 - 0.5 ** (dt / p.lower_face_smoothing) if p.lower_face_smoothing > 0 else -1
        a_up = 1 - 0.5 ** (dt / p.upper_face_smoothing) if p.upper_face_smoothing > 0 else -1
        neutral = self.neutral_skin.reshape(-1)
        skin = np.empty_like(skin_raw)
        state = state or {}
        l1, l2, u1, u2 = (state.get(k) for k in ("l1", "l2", "u1", "u2"))
        start = state.get("frame", 0)
        extra = self.eye_close_delta * (-p.eyelid_open_offset + p.blink_offset * p.blink_strength) + \
            self.lip_open_delta * p.lip_open_offset
        for t in range(len(raw)):
            delta = p.skin_strength * skin_raw[t] + extra
            if l1 is None or a_low <= 0:
                l1 = delta.copy(); l2 = delta.copy()
            else:
                l1 += (delta - l1) * a_low; l2 += (l1 - l2) * a_low
            if u1 is None or a_up <= 0:
                u1 = delta.copy(); u2 = delta.copy()
            else:
                u1 += (delta - u1) * a_up; u2 += (u1 - u2) * a_up
            skin[t] = neutral + u2 * p.upper_face_strength * (1 - self.lower_mask) + \
                l2 * p.lower_face_strength * self.lower_mask
        # jaw: Kabsch fit of the 5 posed jaw points to the neutral ones (SDK ComputeJawTransformKernel)
        offset = np.array([0.0, p.lower_teeth_height_offset, p.lower_teeth_depth_offset], np.float32)
        target = self.neutral_jaw[None] + jaw_raw.reshape(-1, 5, 3) * p.lower_teeth_strength + offset
        src = self.neutral_jaw - self.neutral_jaw.mean(0)
        jaw = np.zeros((len(raw), 4, 4), np.float32)
        for t in range(len(raw)):
            tm = target[t].mean(0)
            h = src.T @ (target[t] - tm)
            u, _, vt = np.linalg.svd(h)
            r = vt.T @ u.T
            if np.linalg.det(r) < 0:
                vt[-1] *= -1
                r = vt.T @ u.T
            jaw[t, :3, :3] = r
            jaw[t, :3, 3] = tm - r @ self.neutral_jaw.mean(0)
            jaw[t, 3, 3] = 1
        # eyes: SDK ComputeEyesRotation (saccade table assumed authored at 30 fps)
        offsets = np.array([[p.right_eye_rot_x_offset, p.right_eye_rot_y_offset],
                            [p.left_eye_rot_x_offset, p.left_eye_rot_y_offset]], np.float32)
        live = (p.eye_saccade_seed + (start + np.arange(len(raw))) * dt * 30.0) % len(self.saccade)
        sacc = self.saccade[live.astype(int)]  # [T, 2]
        eyes = offsets[None] + eyes_raw.reshape(-1, 2, 2) * p.eyeballs_strength + p.saccade_strength * sacc[:, None, :]
        timing = dict(timing or {})
        timing["state"] = {"l1": l1, "l2": l2, "u1": u1, "u2": u2, "frame": start + len(raw)}
        return A2FResult(fps=self.fps, skin=skin.reshape(len(raw), -1, 3), skin_delta_raw=skin_raw, jaw=jaw,
                         jaw_points=target, eyes=eyes, timing=timing)

    def __call__(self, audio: np.ndarray, emotion=None, seed: int = 0, solve: bool = True) -> A2FResult:
        raw, timing = self.run_network(audio, emotion, seed)
        result = self.postprocess(raw, timing)
        if solve:
            t0 = time.perf_counter()
            result.blendshapes = BlendshapeSolver(self.dir, self.identity).solve(result.skin)
            result.timing["solve_s_total"] = time.perf_counter() - t0
        return result


class BlendshapeSolver:
    """SDK skin blendshape solve: posed vertices -> 52 ARKit weights (CPU path, bvls)."""

    def __init__(self, model_dir: Path = MODEL_DIR, identity: str = "Claire", overrides: dict | None = None):
        data = np.load(Path(model_dir) / f"bs_skin_{identity}.npz")
        cfg = json.loads((Path(model_dir) / f"bs_skin_config_{identity}.json").read_text())["blendshape_params"]
        cfg.update(overrides or {})
        names = [n.decode() for n in data["poseNames"]][1:]
        assert tuple(names) == ARKIT, names
        neutral = data["neutral"].reshape(-1).astype(np.float64)
        deltas = np.stack([data[n].reshape(-1) for n in names], 1).astype(np.float64)
        mask = data["frontalMask"] if "frontalMask" in data.files else None
        rows = np.stack([3 * mask, 3 * mask + 1, 3 * mask + 2], 1).reshape(-1) if mask is not None else slice(None)
        self.active = np.array(cfg["bsSolveActivePoses"], bool)
        self.multipliers = np.array(cfg["bsWeightMultipliers"], np.float64)
        self.offsets = np.array(cfg["bsWeightOffsets"], np.float64)
        idx = np.flatnonzero(self.active)
        self.rows, self.neutral, self.D = rows, neutral[rows], deltas[rows][:, idx]
        n = len(idx)

        def pairs(values):
            groups = {}
            for k, v in enumerate(np.array(values)[idx]):
                groups.setdefault(int(v), []).append(k)
            return [tuple(g) for key, g in groups.items() if key >= 0 and len(g) == 2]

        self.cancel = pairs(cfg["bsSolveCancelPoses"])
        sym = np.zeros((0, n))
        for a, b in pairs(cfg["bsSolveSymmetryPoses"]):
            row = np.zeros((1, n)); row[0, a], row[0, b] = 1, -1
            sym = np.vstack([sym, row])
        bb = np.linalg.norm(data["neutral"].max(0) - data["neutral"].min(0))
        s = (bb / cfg.get("templateBBSize", 54.7)) ** 2
        self.scale, self.temporal = s, cfg["strengthTemporalSmoothing"]
        self.A = (self.D.T @ self.D + cfg["strengthL1regularization"] ** 2 * 0.25 * s * np.ones((n, n))
                  + cfg["strengthL2regularization"] * 10 * s * np.eye(n) + self.temporal * 100 * s * np.eye(n)
                  + cfg["strengthSymmetry"] * 10 * s * sym.T @ sym)
        self.n = n

    def solve(self, skin: np.ndarray, exact: bool = False) -> np.ndarray:
        """``exact`` uses scipy's bvls every frame (reference); default is a warm-started active set."""
        frames = skin.reshape(len(skin), -1)[:, self.rows].astype(np.float64) - self.neutral
        ATb = frames @ self.D
        prev = np.zeros(self.n)
        state = None
        out = np.zeros((len(skin), len(ARKIT)))
        lower = np.zeros(self.n)
        for t in range(len(skin)):
            b = ATb[t] + self.temporal * self.scale * prev
            upper = np.ones(self.n)
            x, state = box_lstsq(self.A, b, lower, upper, state, exact)
            if self.cancel:
                for i, j in self.cancel:
                    upper[j if x[i] >= x[j] else i] = 1e-10
                x, _ = box_lstsq(self.A, b, lower, upper, None, exact)
            prev = x
            out[t, self.active] = x
        return (out * self.multipliers + self.offsets).astype(np.float32)


def box_lstsq(A: np.ndarray, b: np.ndarray, lo: np.ndarray, hi: np.ndarray, state=None, exact: bool = False):
    """min |A x - b|^2 s.t. lo <= x <= hi (the SDK's bvls objective), warm-started active set.

    ``state`` is the previous frame's bound pattern (-1 lower, +1 upper, 0 free). Falls back to
    scipy's bvls if the active set does not settle, so the result is always the exact optimum.
    """
    if exact:
        from scipy.optimize import lsq_linear

        x = lsq_linear(A, b, bounds=(lo, hi), method="bvls", tol=1e-10).x
        return x, np.where(x <= lo + 1e-9, -1, np.where(x >= hi - 1e-9, 1, 0))
    n = A.shape[1]
    bound = np.zeros(n, int) if state is None else state.copy()
    G, g0 = A.T @ A, A.T @ b
    for _ in range(4 * n):
        x = np.where(bound < 0, lo, np.where(bound > 0, hi, 0.0))
        free = bound == 0
        if free.any():
            rhs = g0[free] - G[np.ix_(free, ~free)] @ x[~free]
            x[free] = np.linalg.solve(G[np.ix_(free, free)], rhs)
        low_viol, high_viol = free & (x < lo - 1e-12), free & (x > hi + 1e-12)
        if low_viol.any() or high_viol.any():
            bound[low_viol], bound[high_viol] = -1, 1
            continue
        grad = G @ x - g0  # KKT: at lower bound need grad >= 0, at upper need grad <= 0
        release = ((bound < 0) & (grad < -1e-10)) | ((bound > 0) & (grad > 1e-10))
        if not release.any():
            return np.clip(x, lo, hi), bound
        worst = np.argmax(np.where(release, np.abs(grad), -1))
        bound[worst] = 0
    return box_lstsq(A, b, lo, hi, None, exact=True)
