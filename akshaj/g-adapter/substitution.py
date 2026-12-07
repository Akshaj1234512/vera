"""Behaviour substitution on top of the cloned G.

G (behaviour-cloned adapter, K-free) stays exactly as it is: it reproduces the person's expression as closely as the
robot's joints allow. Substitution only acts on what G CANNOT show: the part of the person's expression that needed
a joint this robot lacks (a nod with no neck, a brow flash with no brows). When the person isn't doing that, the
substitution is zero and the robot is exactly G.

  missing signal  s_k(t)  = transient of the person's channel k (head nod, head turn, brow raise): the channel minus
                            its causal 1 s average, so slow posture is ignored and only gestures pass
  substitute      dq_j(t) = sum_k  theta[k->j] * 0.25 * range_j * s_k(t - lag_k) / std_k      on joints j the robot HAS
  robot           q(t)    = speed/range-limited( q_G(t) + dq(t) )

theta is small (one gain per link below) and is learned from PEOPLE's pairwise choices (prefs.py), not from a model.
Positive gain = the intuitive substitute (nod -> eyelids close / eyes dip; brow raise -> eyes widen / eyes or head
lift; head turn -> eyes turn). Negative gain on the same link is the reversed control.
"""
import numpy as np
import robots as RB

FPS = 20
CH = {c: i for i, c in enumerate(RB.HUMAN_CHANNELS)}
# source signals, signed so that + means: nod = head goes DOWN, turn = head turns (Kian's +yaw), brow = brows go UP
SOURCES = {
    "nod":  lambda h: -h[:, CH["head_pitch"]],
    "turn": lambda h: h[:, CH["head_yaw"]],
    "brow": lambda h: h[:, CH["inner_brow_raiser"]] + h[:, CH["outer_brow_raiser"]] - h[:, CH["brow_lowerer"]],
}
NEEDS = {"nod": ["neck_pitch"], "turn": ["neck_yaw"], "brow": ["brow_l", "brow_r"]}     # source is missing if these are
# links: (source, target actuators, direction in actuator units that is the intuitive substitute)
#   Kian: eyelid + = close, eye_pitch + = down, neck_pitch + = nod down, brow + = raise, eye_yaw + = same as neck_yaw
LINKS = {
    "nod->lids":       ("nod",  ["eyelid_l", "eyelid_r"], +1),
    "nod->eyes_down":  ("nod",  ["eye_pitch_l", "eye_pitch_r"], +1),
    "nod->brows":      ("nod",  ["brow_l", "brow_r"], +1),
    "turn->eyes":      ("turn", ["eye_yaw_l", "eye_yaw_r"], +1),
    "brow->lids_open": ("brow", ["eyelid_l", "eyelid_r"], -1),
    "brow->eyes_up":   ("brow", ["eye_pitch_l", "eye_pitch_r"], -1),
    "brow->head_up":   ("brow", ["neck_pitch"], -1),
}
LINK_NAMES = list(LINKS)
STD = {"nod": 0.05, "turn": 0.08, "brow": 0.25}      # overwritten by calibrate(); typical transient size
# Natural-gaze limit (eyecal/, 2026-11-24): looking up past -0.30 rad hides most of the iris on Kian (at the -0.45
# joint limit only the whites show). Up-glances like thinking are fine; this only stops the eye-roll.
GAZE_LIMITS = {"eye_pitch_l": (-0.30, None), "eye_pitch_r": (-0.30, None)}


def transient(x, win_s=1.0):
    """x minus its causal moving average over win_s (gestures pass, posture and drift don't)."""
    n = int(win_s * FPS); c = np.cumsum(np.concatenate([[0.0], x]))
    idx = np.arange(1, len(x) + 1); lo = np.maximum(0, idx - n)
    return x - (c[idx] - c[lo]) / (idx - lo)


def calibrate(human_list):
    """Set STD from real motion (list of [T,21] arrays) so gain 1 = a typical gesture."""
    for k, f in SOURCES.items():
        STD[k] = float(np.concatenate([transient(f(h)) for h in human_list]).std() + 1e-6)
    return dict(STD)


def missing_sources(joints):
    return [k for k, need in NEEDS.items() if not any(j in joints for j in need)]


def active_links(joints):
    """Links usable on this layout: source missing AND target present."""
    miss = missing_sources(joints)
    return [n for n, (src, tg, _) in LINKS.items() if src in miss and all(t in joints for t in tg)]


def apply(kq, names, human, joints, theta, lags=None):
    """kq [T, 11] Kian actuator trajectory from G (names = actuator order), human [T, 21] the person's motion,
    joints = actuators this layout has, theta {link: gain}. Returns substituted [T, 11]."""
    lags = lags or {}
    out = kq.astype(np.float64).copy()
    dq = np.zeros_like(out)
    for link in active_links(joints):
        g = theta.get(link, 0.0)
        if g == 0: continue
        src, tg, sign = LINKS[link]
        s = transient(SOURCES[src](human)) / STD[src]
        lag = int(round(lags.get(src, 0.0) * FPS))
        s = np.roll(s, lag); s[:max(lag, 0)] = 0
        for t in tg:
            _, _, lo, hi, _ = RB.KIAN_ACT[t]
            dq[:, names.index(t)] += sign * g * 0.25 * (hi - lo) * s
    # speed and range limits of Kian's servos, closed loop from G's start pose
    for j, nm in enumerate(names):
        if not dq[:, j].any(): continue
        _, _, lo, hi, v = RB.KIAN_ACT[nm]
        glo, ghi = GAZE_LIMITS.get(nm, (None, None))
        lo = max(lo, glo) if glo is not None else lo; hi = min(hi, ghi) if ghi is not None else hi
        target = np.clip(out[:, j] + dq[:, j], lo, hi); q = target[0]
        for t in range(len(target)):
            q = q + np.clip(target[t] - q, -v / FPS, v / FPS); out[t, j] = q
    return out.astype(np.float32)
