"""Robot heads in a shared face space.

Each robot is described per joint by its VISUAL EFFECT: P[j] = the 21 human face channels (DyaPlex space,
normalized) that move when joint j moves by +1 normalized unit, plus its normalized range and speed.
Perceived face of a robot pose q (normalized joints):  vis = q @ P   (clipped to [-1, 1]).

Base rig: Samhita's 27-joint head (Rishabh's embodiment), whose visual effects are the pseudo-inverse of the
hand-written human->robot retarget. Kian's 11-joint head is a subset of it. Random robots are sampled from it.
"""
import sys
import json
import numpy as np

sys.path.insert(0, "/data/akshaj/vera-gr/rishabh")
from speech_ai.embodiment import CHANNELS, GROUPS, SIM_LIMITS, SCALE   # noqa: E402
from speech_ai.human import HUMAN_CHANNELS, RETARGET_NORM            # noqa: E402

H = len(HUMAN_CHANNELS)          # 21
J_BASE = len(CHANNELS)           # 27
P_BASE = np.linalg.pinv(RETARGET_NORM).astype(np.float32)        # [27, 21] joint -> face effect
LO = (SIM_LIMITS[:, 1] / SCALE).astype(np.float32)
HI = (SIM_LIMITS[:, 2] / SCALE).astype(np.float32)
VMAX = (SIM_LIMITS[:, 3] / SCALE).astype(np.float32)             # normalized units per second
KIAN = ["neck_yaw", "neck_pitch", "left_eye_yaw", "right_eye_yaw", "left_eye_pitch", "right_eye_pitch",
        "left_brow_raise", "right_brow_raise", "left_eyelid_close", "right_eyelid_close", "jaw_open"]


def robot(joints, P=None, lo=None, hi=None, vmax=None, name=""):
    idx = [CHANNELS.index(j) for j in joints]
    return {"name": name, "joints": list(joints),
            "P": (P_BASE[idx] if P is None else P).astype(np.float32),
            "lo": (LO[idx] if lo is None else lo).astype(np.float32),
            "hi": (HI[idx] if hi is None else hi).astype(np.float32),
            "vmax": (VMAX[idx] if vmax is None else vmax).astype(np.float32)}


def named(name):
    allj = list(CHANNELS)
    drop = {"full": [], "kian": [j for j in allj if j not in KIAN],
            "no-brows": list(GROUPS.get("brows", [])), "no-neck": list(GROUPS.get("neck", [])),
            "no-eyes": list(GROUPS.get("eyes", [])), "no-mouth": list(GROUPS.get("mouth", [])) + list(GROUPS.get("jaw", []))}[name]
    return robot([j for j in allj if j not in drop], name=name)


def random_robot(rng):
    """Disable joint groups / single joints, shrink ranges, cap speeds, perturb visual gains."""
    keep = np.ones(J_BASE, bool)
    for g, js in GROUPS.items():
        if rng.random() < 0.3:
            keep[[CHANNELS.index(j) for j in js]] = False
    keep &= rng.random(J_BASE) > 0.1
    if keep.sum() < 3:
        keep[rng.choice(J_BASE, 3, replace=False)] = True
    idx = np.flatnonzero(keep)
    P = P_BASE[idx] * np.where(rng.random((len(idx), 1)) < 0.5, rng.uniform(0.7, 1.3, (len(idx), 1)), 1)
    rs = np.where(rng.random(len(idx)) < 0.5, rng.uniform(0.4, 1.0, len(idx)), 1)
    vs = np.where(rng.random(len(idx)) < 0.5, rng.uniform(0.3, 1.0, len(idx)), 1)
    return robot([CHANNELS[i] for i in idx], P=P, lo=LO[idx] * rs, hi=HI[idx] * rs, vmax=VMAX[idx] * vs, name="random")


def direct(h, r):
    """Robot-agnostic direct mapping: least-squares joint pose whose visual effect best matches h, clipped."""
    q = h @ np.linalg.pinv(r["P"])
    return np.clip(q, r["lo"], r["hi"])


if __name__ == "__main__":
    print("groups:", {g: len(v) for g, v in GROUPS.items()})
    covered = np.abs(P_BASE).sum(0) > 1e-6
    print("face channels the full rig can show:", int(covered.sum()), "/", H,
          "missing:", [HUMAN_CHANNELS[i] for i in np.flatnonzero(~covered)])
    k = named("kian"); vis = np.abs(k["P"]).sum(0) > 1e-6
    print("kian shows", int(vis.sum()), "channels; cannot show:", [HUMAN_CHANNELS[i] for i in np.flatnonzero(~vis)])
    rng = np.random.default_rng(0)
    print("random robot sizes:", [len(random_robot(rng)["joints"]) for _ in range(10)])


# ---------------------------------------------------------------- v1+: rest face, synthetic robots (v3)
# REST FACE h0: what a robot at its rest pose shows. Face channels are median-centred, but a relaxed face
# (mouth closed, lids open) sits below the median for one-sided action units, so every joint's 0 maps to h0.
#   visible(q) = clip(h0 + effect(q)),   direct(h) = least squares on (h - h0)
import os as _os
_H0 = "/data/akshaj/g-adapter/h0.npy"


def rest_face():
    if _os.path.exists(_H0):
        return np.load(_H0)
    import data as _D
    m = np.concatenate([it["m"][it["v"]] for it in _D.load("train")])
    h0 = np.percentile(m, 10, axis=0).astype(np.float32)   # closed mouth / jaw: 10th percentile
    h0[:5] = 0.0                                         # head and gaze rest straight ahead
    # brows, eyelids, cheeks and the rest of the face rest at the TYPICAL face (median = 0): a 10th-percentile
    # rest pinned Kian's brows at their lower limit (brow_lowerer's 10th percentile is far below a normal face)
    MOUTH_ONLY = ["jaw_drop", "lower_lip_depressor", "upper_lip_raiser", "lip_corner_puller", "lip_corner_depressor",
                  "lip_puckerer", "lip_stretcher", "chin_raiser"]
    for i, c in enumerate(HUMAN_CHANNELS):
        if c not in MOUTH_ONLY:
            h0[i] = 0.0
    np.save(_H0, h0)
    return h0


BROW = [HUMAN_CHANNELS.index(c) for c in ("inner_brow_raiser", "outer_brow_raiser", "brow_lowerer")]
LID = [HUMAN_CHANNELS.index(c) for c in ("upper_lid_raiser", "lid_tightener", "eyes_closed")]


def synthetic_joint(rng, exclude_brow_lid=False):
    """A joint whose visible effect mixes 1-3 face channels (coupled joints), with a random range, speed and
    nonlinearity gamma (effect = sign(q)|q|^gamma * e)."""
    while True:
        k = rng.choice([1, 1, 2, 3])
        ch = rng.choice(H, k, replace=False)
        if exclude_brow_lid and set(ch) & set(BROW) and set(ch) & set(LID):
            continue                                      # held-out family: brow+lid coupled joints
        e = np.zeros(H, np.float32)
        e[ch] = rng.uniform(0.4, 1.0, k) * rng.choice([-1, 1], k)
        lo, hi = (-rng.uniform(0.3, 1.0), rng.uniform(0.3, 1.0)) if rng.random() < 0.6 else (0.0, rng.uniform(0.4, 1.0))
        return e, np.float32(lo), np.float32(hi), np.float32(rng.uniform(1.5, 8.0)), np.float32(rng.uniform(0.7, 1.4))


def synthetic_robot(rng, exclude_brow_lid=True):
    """v3 sampler: half based on the 27-joint rig (subsets, ranges, speeds, gains), half fully synthetic (3-40 joints)."""
    if rng.random() < 0.5:
        r = random_robot(rng); r["gamma"] = np.ones(len(r["joints"]), np.float32); return r
    n = int(rng.integers(3, 41)); js = [synthetic_joint(rng, exclude_brow_lid) for _ in range(n)]
    return {"name": "synthetic", "joints": [f"s{i}" for i in range(n)], "P": np.stack([j[0] for j in js]),
            "lo": np.array([j[1] for j in js]), "hi": np.array([j[2] for j in js]),
            "vmax": np.array([j[3] for j in js]), "gamma": np.array([j[4] for j in js])}


def heldout_robots(rng, n=6):
    """Families never seen in v3 training: heads whose brow joints also move the eyelids (coupled brow+lid)."""
    out = []
    for _ in range(n):
        r = synthetic_robot(rng, exclude_brow_lid=False)
        e = np.zeros(H, np.float32); e[rng.choice(BROW)] = rng.uniform(0.5, 1.0); e[rng.choice(LID)] = rng.uniform(0.3, 0.8) * rng.choice([-1, 1])
        r["P"] = np.concatenate([r["P"][: max(2, len(r["P"]) - 2)], np.stack([e, e * np.float32(0.9)])]).astype(np.float32)
        k = len(r["P"]); r["joints"] = [f"h{i}" for i in range(k)]
        for key, val in (("lo", -0.6), ("hi", 0.8), ("vmax", 4.0), ("gamma", 1.1)):
            r[key] = np.concatenate([np.asarray(r[key])[: k - 2], np.full(2, val, np.float32)]).astype(np.float32)
        r["name"] = "heldout-brow+lid"
        out.append(r)
    return out


# ---------------------------------------------------------------- v5: realistic robots
# Built only from real joint types (the 27-joint rig), in practical head templates, with moderate variation.
FEATURES = {
    "neck": ["neck_yaw", "neck_pitch"], "neck_roll": ["neck_roll"],
    "eyes": ["left_eye_yaw", "right_eye_yaw", "left_eye_pitch", "right_eye_pitch"],
    "lids": ["left_eyelid_close", "right_eyelid_close"], "brows": ["left_brow_raise", "right_brow_raise"],
    "jaw": ["jaw_open"], "corners": ["mouth_left_corner", "mouth_right_corner"],
    "upper_lip": ["upper_lip_raise", "upper_lip_left", "upper_lip_right"],
    "lower_lip": ["lower_lip_drop", "lower_lip_left", "lower_lip_right"],
    "cheeks": ["left_cheek_raise", "right_cheek_raise"],
    "chin": ["chin_protrude"]}      # no nose joints: nostrils / nose wrinkle are not practical robot joints
TEMPLATES = [  # (probability, always, sometimes(p))
    (0.15, ["neck", "eyes", "jaw"], {"lids": 0.5}),
    (0.30, ["neck", "eyes", "lids", "brows", "jaw"], {"neck_roll": 0.3}),
    (0.30, ["neck", "eyes", "lids", "brows", "jaw", "corners"], {"upper_lip": 0.5, "lower_lip": 0.5, "cheeks": 0.5, "neck_roll": 0.5}),
    (0.25, list(FEATURES), {}),
]
LINKABLE = {"eyes": [("left_eye_yaw", "right_eye_yaw"), ("left_eye_pitch", "right_eye_pitch")],
            "lids": [("left_eyelid_close", "right_eyelid_close")], "brows": [("left_brow_raise", "right_brow_raise")]}
CORE = {"jaw", "eyes", "neck"}


def _row(j):
    return P_BASE[CHANNELS.index(j)].copy()


def realistic_robot(rng, exclude=True, couple_brow_lid=False):
    while True:
        u, acc = rng.random(), 0.0
        for p, always, some in TEMPLATES:
            acc += p
            if u <= acc: break
        feats = list(always) + [f for f, q in some.items() if rng.random() < q]
        feats = [f for f in feats if f in CORE or rng.random() > 0.15]          # occasional missing feature
        if "jaw" not in feats or not ({"eyes", "neck"} & set(feats)):
            continue
        joints, P, lo, hi, vm = [], [], [], [], []
        for f in feats:
            js = list(FEATURES[f])
            if f in LINKABLE and rng.random() < 0.3:                             # one motor drives both sides
                for a, b in LINKABLE[f]:
                    js.remove(a); js.remove(b)
                    i = CHANNELS.index(a)
                    joints.append(a + "+" + b); P.append(_row(a) + _row(b)); lo.append(LO[i]); hi.append(HI[i]); vm.append(VMAX[i])
            for j in js:
                i = CHANNELS.index(j); joints.append(j); P.append(_row(j)); lo.append(LO[i]); hi.append(HI[i]); vm.append(VMAX[i])
        P = np.stack(P).astype(np.float32); n = len(joints)
        for k, j in enumerate(joints):                                          # plausible couplings only
            if j.startswith("left_cheek") or j.startswith("right_cheek"):
                if rng.random() < 0.3: P[k] += 0.5 * _row("mouth_left_corner" if "left" in j else "mouth_right_corner")
            if j == "jaw_open" and rng.random() < 0.3: P[k] += 0.4 * _row("lower_lip_drop")
            if couple_brow_lid and "brow" in j: P[k] += 0.6 * _row(j.replace("brow_raise", "eyelid_close").split("+")[0])
        lo = np.array(lo) * rng.uniform(0.75, 1.25, n); hi = np.array(hi) * rng.uniform(0.75, 1.25, n)   # keeps one-sidedness
        r = {"name": "realistic", "joints": joints, "P": P * rng.uniform(0.8, 1.2, (n, 1)).astype(np.float32),
             "lo": lo.astype(np.float32), "hi": hi.astype(np.float32),
             "vmax": (np.array(vm) * rng.uniform(0.7, 1.3, n)).astype(np.float32), "gamma": rng.uniform(0.9, 1.1, n).astype(np.float32)}
        if exclude and sorted(joints) == sorted(KIAN):                         # Kian's exact layout is held out
            continue
        return r


def heldout_realistic(rng, n=4):
    """Never trained on: heads whose brow motor also moves the eyelid."""
    out = []
    while len(out) < n:
        r = realistic_robot(rng, exclude=False, couple_brow_lid=True)
        if any("brow" in j for j in r["joints"]):
            r["name"] = "HELDOUT real brow+lid"; out.append(r)
    return out


# ---------------------------------------------------------------- v6: only joints that exist in Kian's simulated head
# Kian's MuJoCo head has 11 actuators: neck yaw/pitch, eye yaw/pitch (L/R), eyelids (L/R), brows (L/R), jaw.
KIAN_FEATURES = {"neck_yaw": ["neck_yaw"], "neck_pitch": ["neck_pitch"],
                 "eye_yaw": ["left_eye_yaw", "right_eye_yaw"], "eye_pitch": ["left_eye_pitch", "right_eye_pitch"],
                 "lids": ["left_eyelid_close", "right_eyelid_close"], "brows": ["left_brow_raise", "right_brow_raise"],
                 "jaw": ["jaw_open"]}
DROP_P = {"neck_yaw": 0.2, "neck_pitch": 0.2, "eye_yaw": 0.1, "eye_pitch": 0.2, "lids": 0.3, "brows": 0.3}
PAIRED = {"eye_yaw", "eye_pitch", "lids", "brows"}
# held-out layouts (never trained on): full Kian, Kian without neck, without brows, without brows and neck
HELDOUT_KIAN = {"kian-full": [], "kian-no-neck": ["neck_yaw", "neck_pitch"], "kian-no-brows": ["brows"],
                "kian-no-brows-no-neck": ["brows", "neck_yaw", "neck_pitch"]}


def _kian_build(feats, linked, rng=None, vary=True):
    joints, P, lo, hi, vm = [], [], [], [], []
    for f in feats:
        js = KIAN_FEATURES[f]
        if f in linked:                                      # one motor drives both sides
            a, b = js; i = CHANNELS.index(a)
            joints.append(a + "+" + b); P.append(_row(a) + _row(b)); lo.append(LO[i]); hi.append(HI[i]); vm.append(VMAX[i])
        else:
            for j in js:
                i = CHANNELS.index(j); joints.append(j); P.append(_row(j)); lo.append(LO[i]); hi.append(HI[i]); vm.append(VMAX[i])
    n = len(joints); P = np.stack(P).astype(np.float32); lo, hi, vm = np.array(lo), np.array(hi), np.array(vm)
    g = np.ones(n, np.float32)
    if vary:
        lo, hi = lo * rng.uniform(0.75, 1.25, n), hi * rng.uniform(0.75, 1.25, n)
        vm = vm * rng.uniform(0.7, 1.3, n); P = P * rng.uniform(0.85, 1.15, (n, 1)); g = rng.uniform(0.9, 1.1, n)
    return {"name": "kian-variant", "joints": joints, "P": P.astype(np.float32), "lo": lo.astype(np.float32),
            "hi": hi.astype(np.float32), "vmax": vm.astype(np.float32), "gamma": g.astype(np.float32)}


def _signature(feats, linked):
    return (tuple(sorted(feats)), tuple(sorted(linked)))


_HELD_SIGS = {_signature([f for f in KIAN_FEATURES if f not in d], []) for d in HELDOUT_KIAN.values()}


def kian_robot(rng):
    """A practical variant of Kian's head: subset of its 11 actuators (jaw always; eyes or neck), optional linked
    left/right motors, moderate limit/speed/strength variation. Held-out layouts are rejected."""
    while True:
        feats = ["jaw"] + [f for f in KIAN_FEATURES if f != "jaw" and rng.random() > DROP_P[f]]
        if not ({"eye_yaw", "neck_yaw", "neck_pitch"} & set(feats)):
            continue
        linked = [f for f in feats if f in PAIRED and rng.random() < 0.3]
        if _signature(feats, linked) in _HELD_SIGS:
            continue
        return _kian_build(feats, linked, rng)


def kian_heldout(name):
    return dict(_kian_build([f for f in KIAN_FEATURES if f not in HELDOUT_KIAN[name]], [], vary=False), name=name)


# ---------------------------------------------------------------- v6 (final): Kian's OWN actuator model
# Ranges = Kian's MuJoCo ctrlrange (simulation/head.xml). Visual effect of one Kian unit = the face change of the
# equivalent motion through play_on_kian.py's mapping (signs and scales). Speeds ~ Kian's servos.
#   name: (equivalent rig joint, rig units per Kian unit, lo, hi, max speed per s)
KIAN_ACT = {
    "neck_yaw":    ("neck_yaw",           1.0,            -1.40, 1.40, 2.0),
    "neck_pitch":  ("neck_pitch",        -1.0,            -0.50, 0.50, 2.0),
    "eye_yaw_l":   ("left_eye_yaw",       1.0,            -0.60, 0.60, 6.0),
    "eye_yaw_r":   ("right_eye_yaw",      1.0,            -0.60, 0.60, 6.0),
    "eye_pitch_l": ("left_eye_pitch",    -1.0,            -0.45, 0.45, 6.0),
    "eye_pitch_r": ("right_eye_pitch",   -1.0,            -0.45, 0.45, 6.0),
    "eyelid_l":    ("left_eyelid_close", -0.012 / 0.78,   -0.15, 0.80, 8.0),
    "eyelid_r":    ("right_eyelid_close", -0.012 / 0.78,  -0.15, 0.80, 8.0),
    "brow_l":      ("left_brow_raise",    0.010 / 0.032,  -0.016, 0.032, 0.32),
    "brow_r":      ("right_brow_raise",   0.010 / 0.032,  -0.016, 0.032, 0.32),
    "jaw":         ("jaw_open",           1.0,            -0.02, 0.45, 3.0),
}
KIAN_FEATURES = {"neck_yaw": ["neck_yaw"], "neck_pitch": ["neck_pitch"], "eye_yaw": ["eye_yaw_l", "eye_yaw_r"],
                 "eye_pitch": ["eye_pitch_l", "eye_pitch_r"], "lids": ["eyelid_l", "eyelid_r"],
                 "brows": ["brow_l", "brow_r"], "jaw": ["jaw"]}
KIAN_ACTUATORS = list(KIAN_ACT)


def _kian_joint(name):
    """Normalized Kian joint (q_n = q / max|range|): visual effect row, lo, hi, vmax in normalized units."""
    rig, k, lo, hi, v = KIAN_ACT[name]
    m = max(abs(lo), abs(hi)); i = CHANNELS.index(rig)
    return P_BASE[i] * (k * m / SCALE[i]), lo / m, hi / m, v / m, m


def _kian_build(feats, linked, rng=None, vary=True):
    joints, P, lo, hi, vm = [], [], [], [], []
    for f in feats:
        js = KIAN_FEATURES[f]
        if f in linked:
            (ea, la, ha, va, _), (eb, _, _, _, _) = _kian_joint(js[0]), _kian_joint(js[1])
            joints.append("+".join(js)); P.append(ea + eb); lo.append(la); hi.append(ha); vm.append(va)
        else:
            for j in js:
                e, l, h, v, _ = _kian_joint(j); joints.append(j); P.append(e); lo.append(l); hi.append(h); vm.append(v)
    n = len(joints); P = np.stack(P).astype(np.float32); lo, hi, vm = np.array(lo), np.array(hi), np.array(vm)
    g = np.ones(n, np.float32)
    if vary:      # ranges can shrink by up to 25% but never exceed Kian's real limits
        lo, hi = np.maximum(lo * rng.uniform(0.75, 1.25, n), lo), np.minimum(hi * rng.uniform(0.75, 1.25, n), hi)
        vm = vm * rng.uniform(0.7, 1.3, n); P = P * rng.uniform(0.85, 1.15, (n, 1)); g = rng.uniform(0.9, 1.1, n)
    return {"name": "kian-variant", "joints": joints, "P": P.astype(np.float32), "lo": lo.astype(np.float32),
            "hi": hi.astype(np.float32), "vmax": vm.astype(np.float32), "gamma": g.astype(np.float32)}


def kian_to_actuators(q_norm, joints):
    """Normalized adapter output -> Kian actuator commands (MuJoCo units), expanding linked joints."""
    out = {}
    for k, j in enumerate(joints):
        for a in j.split("+"):
            out[a] = q_norm[..., k] * _kian_joint(a)[4]
    return out


# ---------------------------------------------------------------- calibrated Kian (render-then-track, calib/kian_calibration.json)
USE_CALIB = False
_CAL = None


def _calibrated_row(name):
    global _CAL
    if _CAL is None:
        _CAL = json.load(open("/data/akshaj/g-adapter/calib/kian_calibration.json"))["actuators"]
    e = np.array(_CAL[name]["effect"], np.float32)
    if name.startswith("eyelid"):
        # MediaPipe barely scores Kian's synthetic eyelid closing as a blink (it reads it as gaze-down); the renders
        # show the eyes closing, so keep the hand-model's eyes-closed component for the eyelids.
        rig, k, lo, hi, v = KIAN_ACT[name]; m = max(abs(lo), abs(hi)); i = CHANNELS.index(rig)
        hand = P_BASE[i] * (k * m / SCALE[i]); ec = HUMAN_CHANNELS.index("eyes_closed")
        e[ec] = hand[ec]
    return e


_kian_joint_hand = _kian_joint


def _kian_joint(name):                                    # noqa: F811  (calibrated effects when USE_CALIB)
    e, lo, hi, v, m = _kian_joint_hand(name)
    return (_calibrated_row(name) if USE_CALIB else e), lo, hi, v, m
