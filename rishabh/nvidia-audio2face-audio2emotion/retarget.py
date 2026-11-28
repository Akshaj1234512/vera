"""Audio2Face-3D output -> Samhita rig joint targets [T, 27] (physical units), three ways.

* ``au``        ARKit-52 -> VERA's robot-independent 21-channel human space (head, gaze, 16 FACS
                AUs; speech_ai.human) -> the existing G/R "projected DyaPlex" retarget RETARGET.
                Reuses the exact map the G/R baseline and DyaPlex export use; symmetric by design.
* ``direct``    ARKit-52 -> each actuator by a hand-written semantic map that keeps left/right.
* ``geometry``  no blendshapes: NVIDIA's predicted skin vertex motion is matched, per frame, by the
                rig's own skin. The A2F neutral face is aligned to Samhita's skin (similarity +
                ICP), every influenced rig skin vertex gets its nearest A2F vertex, and a bounded,
                regularized least squares picks the slider positions whose linear-blend-skinning
                displacement best reproduces the A2F displacement (after subtracting the jaw's).

Jaw and eyes are common to all three: jaw_open from the A2F rigid jaw pitch; eyes from the A2F
eye rotations minus a per-identity rest pose measured on silence. A2F has no head motion, so neck
channels stay at 0 unless a separate head-motion component fills them (see behavior.py).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from a2f import ARKIT, MODEL_DIR
from rig import CHANNELS, HIGH, LOW, channel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speech_ai.human import AUS, HUMAN_CHANNELS, RETARGET  # noqa: E402

HERE = Path(__file__).resolve().parent
A = {n: i for i, n in enumerate(ARKIT)}


def _pair(name):  # mean of the Left / Right pair
    return lambda w: 0.5 * (w[:, A[name + "Left"]] + w[:, A[name + "Right"]])


# ARKit -> FACS AU (the 16 AUs of speech_ai.human), standard ARKit/FACS correspondences.
ARKIT_TO_AU = {
    "inner_brow_raiser": lambda w: w[:, A["browInnerUp"]],
    "outer_brow_raiser": _pair("browOuterUp"),
    "brow_lowerer": _pair("browDown"),
    "upper_lid_raiser": _pair("eyeWide"),
    "cheek_raiser": _pair("cheekSquint"),
    "lid_tightener": _pair("eyeSquint"),
    "nose_wrinkler": _pair("noseSneer"),
    "upper_lip_raiser": _pair("mouthUpperUp"),
    "lip_corner_puller": _pair("mouthSmile"),
    "lip_corner_depressor": _pair("mouthFrown"),
    "lower_lip_depressor": _pair("mouthLowerDown"),
    "chin_raiser": lambda w: w[:, A["mouthShrugLower"]],
    "lip_puckerer": lambda w: w[:, A["mouthPucker"]],
    "lip_stretcher": _pair("mouthStretch"),
    "jaw_drop": lambda w: w[:, A["jawOpen"]],
    "eyes_closed": _pair("eyeBlink"),
}
assert tuple(ARKIT_TO_AU) == AUS


def arkit_to_human(w: np.ndarray, gaze: np.ndarray | None = None) -> np.ndarray:
    """[T, 52] ARKit -> [T, 21] VERA human channels (head 0, gaze from A2F eyes if given)."""
    human = np.zeros((len(w), len(HUMAN_CHANNELS)), np.float32)
    for k, name in enumerate(AUS):
        human[:, 5 + k] = ARKIT_TO_AU[name](w)
    if gaze is not None:
        human[:, 3:5] = gaze
    return human


# direct: actuator <- sum(weight * ARKit), in actuator physical units. L/R kept separate.
_DIRECT = {
    "left_brow_raise": {"browOuterUpLeft": 0.006, "browInnerUp": 0.004, "browDownLeft": -0.004},
    "right_brow_raise": {"browOuterUpRight": 0.006, "browInnerUp": 0.004, "browDownRight": -0.004},
    "left_eyelid_close": {"eyeBlinkLeft": -0.012, "eyeSquintLeft": -0.003, "eyeWideLeft": 0.001},
    "right_eyelid_close": {"eyeBlinkRight": -0.012, "eyeSquintRight": -0.003, "eyeWideRight": 0.001},
    "mouth_left_corner": {"mouthSmileLeft": 0.007, "mouthFrownLeft": -0.006, "mouthDimpleLeft": 0.002},
    "mouth_right_corner": {"mouthSmileRight": 0.007, "mouthFrownRight": -0.006, "mouthDimpleRight": 0.002},
    "upper_lip_raise": {"mouthUpperUpLeft": 0.0025, "mouthUpperUpRight": 0.0025, "mouthShrugUpper": 0.002,
                        "mouthRollUpper": -0.002},
    "upper_lip_left": {"mouthUpperUpLeft": 0.004, "mouthSmileLeft": 0.001},
    "upper_lip_right": {"mouthUpperUpRight": 0.004, "mouthSmileRight": 0.001},
    "lower_lip_drop": {"mouthLowerDownLeft": -0.003, "mouthLowerDownRight": -0.003, "mouthRollLower": 0.002,
                       "mouthShrugLower": 0.002},
    "lower_lip_left": {"mouthLowerDownLeft": -0.005, "mouthShrugLower": 0.001},
    "lower_lip_right": {"mouthLowerDownRight": -0.005, "mouthShrugLower": 0.001},
    "left_cheek_raise": {"cheekSquintLeft": 0.006, "mouthSmileLeft": 0.002, "cheekPuff": 0.002},
    "right_cheek_raise": {"cheekSquintRight": 0.006, "mouthSmileRight": 0.002, "cheekPuff": 0.002},
    "left_nostril_flare": {"noseSneerLeft": 0.004}, "right_nostril_flare": {"noseSneerRight": 0.004},
    "left_nose_wrinkle": {"noseSneerLeft": 0.005}, "right_nose_wrinkle": {"noseSneerRight": 0.005},
    "chin_protrude": {"mouthShrugLower": 0.004, "mouthPucker": 0.004, "jawForward": 0.003},
}
DIRECT = np.zeros((len(ARKIT), len(CHANNELS)), np.float32)
for _robot, _terms in _DIRECT.items():
    for _shape, _weight in _terms.items():
        DIRECT[A[_shape], channel(_robot)] = _weight


# ----------------------------------------------------------------------------- jaw / eyes
def jaw_angle(jaw: np.ndarray) -> np.ndarray:
    """A2F rigid jaw transform [T,4,4] -> opening angle (rad, + = open) about the face's left-right axis."""
    return Rotation.from_matrix(jaw[:, :3, :3]).as_euler("xyz")[:, 0]


def eyes_to_rig(eyes: np.ndarray, rest: np.ndarray) -> np.ndarray:
    """A2F eyes [T, (right, left), (rot_x, rot_y)] degrees -> rig [T, 4] (L yaw, R yaw, L pitch, R pitch) rad.

    Convention (derived from A2F's right-handed y-up, z-forward frame, not verified on video):
    rot_x + rotates the gaze down, rot_y + toward the character's left. Rig: eye yaw + = look left
    (axis +z), eye pitch + = look up (axis -y).
    """
    d = np.radians(eyes - rest[None])
    return np.column_stack([d[:, 1, 1], d[:, 0, 1], -d[:, 1, 0], -d[:, 0, 0]])


def assemble(face: np.ndarray, jaw: np.ndarray, eyes4: np.ndarray, jaw_gain: float = 2.5,
             eye_gain: float = 1.0) -> np.ndarray:
    """Put jaw and eyes into a [T,27] target whose face channels are already set."""
    q = face.copy()
    q[:, channel("jaw_open")] = np.clip(jaw_gain * jaw, 0, None)
    for k, name in enumerate(("left_eye_yaw", "right_eye_yaw", "left_eye_pitch", "right_eye_pitch")):
        q[:, channel(name)] = eye_gain * eyes4[:, k]
    return q


# ----------------------------------------------------------------------------- methods
def au_method(w: np.ndarray, gain: float = 1.0) -> np.ndarray:
    human = arkit_to_human(w)
    q = (gain * human) @ RETARGET
    q[:, channel("jaw_open")] = 0  # jaw from the A2F jaw transform instead of jaw_drop / lip AU
    return q


def direct_method(w: np.ndarray, gain: float = 1.0) -> np.ndarray:
    return gain * (w @ DIRECT)


class GeometryRetarget:
    """Optimization-based retarget through Samhita's skin (linear blend skinning of the slider bones)."""

    SLIDERS = tuple(c for c in CHANNELS if not c.startswith(("neck", "left_eye_", "right_eye_")) and c != "jaw_open")

    def __init__(self, rig, identity: str = "Claire", n_points: int = 4000, seed: int = 0,
                 smooth: float = 0.0, reg: float = 0.02, cache: Path | None = None):
        import mujoco

        m = rig.model
        self.identity = identity
        verts = m.skin_vert.reshape(-1, 3).astype(np.float64)
        bodies = list(m.skin_bonebodyid)
        nbone = m.skin_bonenum[0]
        weights = np.zeros((len(verts), nbone))
        for b in range(nbone):
            a, n = m.skin_bonevertadr[b], m.skin_bonevertnum[b]
            weights[m.skin_bonevertid[a:a + n], b] = m.skin_bonevertweight[a:a + n]
        weights /= np.maximum(weights.sum(1, keepdims=True), 1e-9)
        slider_idx = [channel(c) for c in self.SLIDERS]
        cols = []
        for c in slider_idx:
            body = rig.joint_body[c]
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, CHANNELS[c])
            axis = m.jnt_axis[jid]
            cols.append(weights[:, bodies.index(body)][:, None] * axis[None])  # [V,3] per unit slide
        jaw_b = bodies.index(rig.joint_body[channel("jaw_open")])
        influence = sum(np.abs(c).sum(1) for c in cols) + weights[:, jaw_b]
        rng = np.random.default_rng(seed)
        face = np.flatnonzero((influence > 0.02) & (verts[:, 0] > 0.05))
        pick = rng.choice(face, size=min(n_points, len(face)), replace=False)
        self.rig_points = verts[pick]
        self.J = np.stack([c[pick] for c in cols], 2)  # [P, 3, S]
        self.jaw_w = weights[pick, jaw_b]
        jaw_body = m.body(rig.joint_body[channel("jaw_open")])
        self.jaw_pivot = m.body_pos[jaw_body.id] + m.body_pos[m.body("head").id]
        self.slider_idx = slider_idx
        self.reg, self.smooth = reg, smooth
        self._align(identity)

    def _align(self, identity: str):
        """Similarity from the A2F neutral face (cm, x=left, y=up, z=fwd) into rig world (m, x=fwd, y=left, z=up)."""
        from scipy.spatial import cKDTree

        data = np.load(MODEL_DIR / f"model_data_{identity}.npz")
        bs = np.load(MODEL_DIR / f"bs_skin_{identity}.npz")
        neutral = data["neutral_skin"].astype(np.float64)
        frontal = bs["frontalMask"]
        axes = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], np.float64)  # rig = axes @ a2f

        def peak(name, k=30):
            mag = np.linalg.norm(bs[name], axis=1)
            return neutral[np.argsort(-mag)[:k]].mean(0)

        # Landmarks: eyelids (blink peak) and mouth corners (smile peak) vs the rig's bones.
        src = np.array([peak("eyeBlinkLeft"), peak("eyeBlinkRight"), peak("mouthSmileLeft"), peak("mouthSmileRight")])
        dst = np.array([[0.078, 0.03, 0.511], [0.078, -0.03, 0.511], [0.083, 0.032, 0.431], [0.083, -0.032, 0.431]])
        src = src @ axes.T * 0.01
        s, R, t = _umeyama(src, dst)
        pts = neutral[frontal] @ axes.T * 0.01
        tree = cKDTree(self.rig_points)
        for _ in range(30):  # ICP (similarity) of the A2F frontal face onto the sampled rig skin
            moved = s * pts @ R.T + t
            dist, nn = tree.query(moved)
            keep = dist < np.percentile(dist, 80)
            s, R, t = _umeyama(pts[keep], self.rig_points[nn[keep]])
        self.icp_residual_mm = float(np.median(dist) * 1000)
        self.scale, self.R, self.t, self.axes = s, R, t, axes
        moved_all = s * (neutral @ axes.T * 0.01) @ R.T + t
        dist, self.a2f_index = cKDTree(moved_all).query(self.rig_points)
        self.corr_dist_mm = float(np.median(dist) * 1000)
        self.lin = s * R @ axes * 0.01  # A2F delta (cm) -> rig delta (m)

    def __call__(self, skin: np.ndarray, neutral: np.ndarray, jaw_open: np.ndarray, gain: float = 1.0) -> np.ndarray:
        """Posed A2F skin [T,V,3] + rig jaw angle [T] -> [T,27] targets (sliders + jaw)."""
        from scipy.optimize import lsq_linear

        d = (skin[:, self.a2f_index] - neutral[self.a2f_index][None]) @ self.lin.T * gain  # [T,P,3] rig metres
        rel = self.rig_points - self.jaw_pivot
        q = np.zeros((len(skin), len(CHANNELS)))
        S = len(self.slider_idx)
        Jm = self.J.reshape(-1, S)
        span = np.maximum(np.abs(LOW[self.slider_idx]), np.abs(HIGH[self.slider_idx]))
        lam = self.reg * np.sqrt(len(self.rig_points)) * np.diag(1 / span) * 1e-3
        prev = np.zeros(S)
        for t in range(len(skin)):
            theta = jaw_open[t]
            rot = Rotation.from_rotvec([0, theta, 0]).as_matrix()
            jaw_disp = self.jaw_w[:, None] * (rel @ rot.T - rel)
            target = (d[t] - jaw_disp).reshape(-1)
            A = np.vstack([Jm, lam] + ([np.eye(S) * self.smooth] if self.smooth else []))
            b = np.concatenate([target, np.zeros(S)] + ([self.smooth * prev] if self.smooth else []))
            x = lsq_linear(A, b, bounds=(LOW[self.slider_idx], HIGH[self.slider_idx]), method="bvls").x
            prev = x
            q[t, self.slider_idx] = x
            q[t, channel("jaw_open")] = theta
        return q

    def fit_error(self, skin, neutral, q, gain=1.0) -> dict:
        """How much of A2F's (scaled) vertex motion the rig reproduces: residual / target, per frame."""
        d = (skin[:, self.a2f_index] - neutral[self.a2f_index][None]) @ self.lin.T * gain
        rel = self.rig_points - self.jaw_pivot
        errs, mags = [], []
        for t in range(len(skin)):
            rot = Rotation.from_rotvec([0, q[t, channel("jaw_open")], 0]).as_matrix()
            pred = np.einsum("pcs,s->pc", self.J, q[t, self.slider_idx]) + self.jaw_w[:, None] * (rel @ rot.T - rel)
            errs.append(np.linalg.norm(pred - d[t], axis=1).mean())
            mags.append(np.linalg.norm(d[t], axis=1).mean())
        errs, mags = np.array(errs), np.array(mags)
        return {"residual_mm": float(errs.mean() * 1e3), "target_mm": float(mags.mean() * 1e3),
                "relative_residual": float(errs.sum() / max(mags.sum(), 1e-12))}


# ----------------------------------------------------------------------------- landmark features
FEATURES = ("aperture", "upper_lip", "lower_lip", "mouth_left", "mouth_right", "brow_left", "brow_right",
            "lid_left", "lid_right", "chin")


def a2f_landmark_vertices(model_dir: Path = MODEL_DIR) -> dict:
    """Vertex sets for the landmarks on the A2F mesh (all three identities share topology).

    Picked from Mark's blendshapes: lip centers are the front-most centerline vertices that move
    with mouthLowerDown / not with jawOpen (1469 / 14304, checked on all three identities).
    """
    d = np.load(Path(model_dir) / "bs_skin_Mark.npz")
    n = d["neutral"]

    def top(score, k):
        return np.argsort(-score)[:k]

    def near(v, r=0.35):
        return np.flatnonzero(np.linalg.norm(n - n[v], axis=1) < r)

    mag = lambda name: np.linalg.norm(d[name], axis=1)  # noqa: E731
    below = n[:, 1] < n[1469, 1] - 1.5
    return {
        "upper_lip": near(14304), "lower_lip": near(1469),
        "mouth_left": top(mag("mouthSmileLeft"), 10), "mouth_right": top(mag("mouthSmileRight"), 10),
        "brow_left": top(mag("browOuterUpLeft") + mag("browDownLeft"), 15),
        "brow_right": top(mag("browOuterUpRight") + mag("browDownRight"), 15),
        "lid_left": top(mag("eyeBlinkLeft"), 15), "lid_right": top(mag("eyeBlinkRight"), 15),
        "chin": top(mag("jawOpen") * below * (np.abs(n[:, 0]) < 1.0), 10),
    }


def a2f_features(skin: np.ndarray, neutral: np.ndarray, sets: dict) -> np.ndarray:
    """[T, V, 3] posed A2F skin -> [T, 10] vertical landmark displacements (cm, + = up; aperture + = open)."""
    dy = {k: (skin[:, v, 1] - neutral[v, 1]).mean(1) for k, v in sets.items()}
    out = np.column_stack([dy["upper_lip"] - dy["lower_lip"]] + [dy[f] for f in FEATURES[1:]])
    return out.astype(np.float32)


def rig_features(landmarks: np.ndarray, rest: np.ndarray, names: tuple) -> np.ndarray:
    """[T, 9, 3] rig skin landmarks -> [T, 10] vertical displacements (m), same feature order."""
    z = {n: landmarks[:, i, 2] - rest[i, 2] for i, n in enumerate(names)}
    return np.column_stack([z["upper_lip"] - z["lower_lip"]] + [z[f] for f in FEATURES[1:]])


class LandmarkRetarget:
    """Normalized landmark matching: each A2F feature, as a fraction of its own range, becomes the
    same fraction of what Samhita's rig can physically do for that feature; sliders + jaw are then
    solved through the rig's landmark Jacobian (bounded, regularized, temporally smoothed)."""

    def __init__(self, rig, gain: float = 0.85, reg: float = 0.05, smooth: float = 1.0,  # results/smoothing_sweep.json
                 weights: dict | None = None):
        mj, m, d = rig.mj, rig.model, rig.data
        self.vars = [c for c in range(len(CHANNELS)) if not CHANNELS[c].startswith(("neck", "left_eye_", "right_eye_"))]
        mj.mj_resetData(m, d)
        mj.mj_kinematics(m, d)
        self.rest = rig.skin_landmarks()
        base = rig_features(self.rest[None], self.rest, rig.landmark_names)[0]
        J = np.zeros((len(FEATURES), len(self.vars)))
        for k, c in enumerate(self.vars):
            step = 0.5 * (HIGH[c] if HIGH[c] > 0 else LOW[c])
            mj.mj_resetData(m, d)
            d.qpos[rig.qadr[c]] = step
            mj.mj_kinematics(m, d)
            J[:, k] = (rig_features(rig.skin_landmarks()[None], self.rest, rig.landmark_names)[0] - base) / step
        mj.mj_resetData(m, d)
        self.J = J
        lo, hi = LOW[self.vars], HIGH[self.vars]
        # Capability: the most each feature can move up / down using only actuators that help it.
        contrib_hi = np.where(J > 0, J * hi, J * lo)
        contrib_lo = np.where(J > 0, J * lo, J * hi)
        self.cap_up = np.clip(contrib_hi, 0, None).sum(1)
        self.cap_down = np.clip(contrib_lo, None, 0).sum(1)
        self.gain, self.reg, self.smooth = gain, reg, smooth
        w = {"aperture": 3.0, "mouth_left": 1.5, "mouth_right": 1.5}
        w.update(weights or {})
        self.w = np.array([w.get(f, 1.0) for f in FEATURES])
        self.scale_up = self.scale_down = None

    def calibrate(self, features: np.ndarray, pct: float = 99.0) -> dict:
        """Per-feature range of A2F motion over a corpus (cm) used for normalization."""
        self.scale_up = np.maximum(np.percentile(features, pct, axis=0), 1e-3)
        self.scale_down = np.minimum(np.percentile(features, 100 - pct, axis=0), -1e-3)
        return {"up_cm": dict(zip(FEATURES, self.scale_up.round(4).tolist())),
                "down_cm": dict(zip(FEATURES, self.scale_down.round(4).tolist())),
                "rig_cap_up_mm": dict(zip(FEATURES, (self.cap_up * 1e3).round(3).tolist())),
                "rig_cap_down_mm": dict(zip(FEATURES, (self.cap_down * 1e3).round(3).tolist()))}

    def target(self, features: np.ndarray) -> np.ndarray:
        norm = np.where(features > 0, features / self.scale_up, -features / self.scale_down)
        norm = np.clip(norm, -1.5, 1.5)
        return self.gain * np.where(norm > 0, norm * self.cap_up, norm * np.abs(self.cap_down))

    def __call__(self, features: np.ndarray) -> np.ndarray:
        goal = self.target(features)
        lo, hi = LOW[self.vars], HIGH[self.vars]
        span = np.maximum(np.abs(lo), np.abs(hi))
        S = len(self.vars)
        scale = np.where(np.abs(self.cap_up) > 0, np.abs(self.cap_up), 1e-3)  # feature-wise normalization
        Jn = self.J * (self.w / scale)[:, None]
        R = np.diag(self.reg / span)
        q = np.zeros((len(features), len(CHANNELS)))
        prev = np.zeros(S)
        from a2f import box_lstsq

        state = None
        for t in range(len(features)):
            A = np.vstack([Jn, R, np.diag(self.smooth / span)])
            b = np.concatenate([goal[t] * self.w / scale, np.zeros(S), self.smooth / span * prev])
            x, state = box_lstsq(A, b, lo, hi, state)
            prev = x
            q[t, self.vars] = x
        return q


def _umeyama(src: np.ndarray, dst: np.ndarray):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / (xs ** 2).sum(1).mean()
    return s, R, mu_d - s * R @ mu_s
