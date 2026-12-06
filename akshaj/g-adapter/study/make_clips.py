"""Rating-study clips: Kian expressing communicative functions on different layouts (face only, 2.5 s, no audio).
Designed strategies use only the actuators a layout has; random gestures add coverage for training R.
Writes clips/<id>.npz (Kian actuator commands) and clips.json (what each clip is, never shown to raters)."""
import json
import numpy as np

NAMES = ["neck_yaw", "neck_pitch", "eye_yaw_l", "eye_yaw_r", "eye_pitch_l", "eye_pitch_r", "eyelid_l", "eyelid_r", "brow_l", "brow_r", "jaw"]
LO = dict(neck_yaw=-1.4, neck_pitch=-0.5, eye_yaw_l=-0.6, eye_yaw_r=-0.6, eye_pitch_l=-0.45, eye_pitch_r=-0.45,
          eyelid_l=-0.15, eyelid_r=-0.15, brow_l=-0.016, brow_r=-0.016, jaw=-0.02)
HI = dict(neck_yaw=1.4, neck_pitch=0.5, eye_yaw_l=0.6, eye_yaw_r=0.6, eye_pitch_l=0.45, eye_pitch_r=0.45,
          eyelid_l=0.8, eyelid_r=0.8, brow_l=0.032, brow_r=0.032, jaw=0.45)
LAYOUTS = {"full": [], "no-neck": ["neck_yaw", "neck_pitch"], "no-brows": ["brow_l", "brow_r"],
           "no-brows-no-neck": ["brow_l", "brow_r", "neck_yaw", "neck_pitch"]}
FPS, DUR = 20, 2.5
T = np.arange(int(FPS * DUR)) / FPS
# directions (from test renders): neck_pitch + = head down; eye_pitch + = look up; eyelid + = close; brow + = raise; jaw + = open
GROUP = {"neck_pitch": ["neck_pitch"], "neck_yaw": ["neck_yaw"], "eye_pitch": ["eye_pitch_l", "eye_pitch_r"],
         "eye_yaw": ["eye_yaw_l", "eye_yaw_r"], "lids": ["eyelid_l", "eyelid_r"], "brows": ["brow_l", "brow_r"], "jaw": ["jaw"],
         "brow_l": ["brow_l"], "brow_r": ["brow_r"]}


def bump(c, w):                       # smooth raised-cosine pulse centred at c (s), full width w (s)
    x = (T - c) / (w / 2)
    return np.where(np.abs(x) < 1, 0.5 * (1 + np.cos(np.pi * x)), 0.0)


def hold(a, b, ramp=0.2):             # smooth plateau from a to b (s)
    up = np.clip((T - a) / ramp, 0, 1); dn = np.clip((b - T) / ramp, 0, 1)
    return 0.5 * (1 - np.cos(np.pi * np.minimum(up, dn)))


# function -> strategy -> (required groups, [(group, amplitude, shape)])
S = {
 "agreeing": {
   "neck nod":   (["neck_pitch"], [("neck_pitch", 0.12, lambda: bump(0.9, 0.45) + bump(1.5, 0.45))]),
   "gaze nod":   (["eye_pitch"],  [("eye_pitch", -0.22, lambda: bump(0.9, 0.45) + bump(1.5, 0.45)), ("lids", 0.25, lambda: bump(0.9, 0.45) + bump(1.5, 0.45))]),
   "slow blink": (["lids"],       [("lids", 0.75, lambda: bump(1.2, 0.7)), ("eye_pitch", -0.1, lambda: bump(1.2, 0.7))]),
   "jaw nod":    (["jaw"],        [("jaw", 0.08, lambda: bump(0.9, 0.4) + bump(1.5, 0.4)), ("lids", 0.2, lambda: bump(0.9, 0.4) + bump(1.5, 0.4))])},
 "listening": {
   "lean in":    (["neck_pitch"], [("neck_pitch", 0.07, lambda: hold(0.4, 2.3, 0.5)), ("neck_yaw", 0.08, lambda: hold(0.4, 2.3, 0.5)), ("lids", -0.1, lambda: hold(0.4, 2.3))]),
   "wide eyes":  (["lids"],       [("lids", -0.15, lambda: hold(0.3, 2.4)), ("brows", 0.012, lambda: hold(0.3, 2.4))]),
   "small gaze nod": (["eye_pitch"], [("eye_pitch", -0.1, lambda: bump(1.2, 0.6)), ("lids", 0.15, lambda: bump(1.2, 0.6))])},
 "surprised": {
   "full":       (["lids", "jaw"], [("brows", 0.032, lambda: hold(0.7, 2.2, 0.12)), ("lids", -0.15, lambda: hold(0.7, 2.2, 0.12)),
                                    ("jaw", 0.2, lambda: hold(0.75, 2.0, 0.15)), ("neck_pitch", -0.08, lambda: hold(0.7, 2.2, 0.15))]),
   "eyes + jaw": (["lids", "jaw"], [("lids", -0.15, lambda: hold(0.7, 2.2, 0.12)), ("jaw", 0.25, lambda: hold(0.75, 2.0, 0.15))]),
   "head back":  (["neck_pitch"], [("neck_pitch", -0.12, lambda: hold(0.7, 2.2, 0.15)), ("lids", -0.15, lambda: hold(0.7, 2.2, 0.12))])},
 "emphasizing": {
   "head beat":  (["neck_pitch"], [("neck_pitch", 0.1, lambda: bump(1.0, 0.3) + 0.7 * bump(1.7, 0.3))]),
   "brow flash": (["brows"],      [("brows", 0.03, lambda: bump(1.0, 0.4) + 0.7 * bump(1.7, 0.4))]),
   "squeeze beat": (["lids", "jaw"], [("lids", 0.4, lambda: bump(1.0, 0.3) + 0.7 * bump(1.7, 0.3)), ("jaw", 0.12, lambda: bump(1.0, 0.3) + 0.7 * bump(1.7, 0.3))]),
   "gaze beat":  (["eye_pitch"],  [("eye_pitch", -0.15, lambda: bump(1.0, 0.3) + 0.7 * bump(1.7, 0.3))])},
 "doubtful": {
   "head turn":  (["neck_yaw"],   [("neck_yaw", 0.25, lambda: hold(0.6, 2.3, 0.4)), ("lids", 0.3, lambda: hold(0.6, 2.3))]),
   "gaze aside": (["eye_yaw"],    [("eye_yaw", 0.3, lambda: hold(0.6, 2.3, 0.25)), ("eye_pitch", 0.15, lambda: hold(0.6, 2.3, 0.25)), ("lids", 0.2, lambda: hold(0.6, 2.3))]),
   "one brow":   (["brows"],      [("brow_l", 0.03, lambda: hold(0.6, 2.3)), ("brow_r", -0.012, lambda: hold(0.6, 2.3)), ("lids", 0.2, lambda: hold(0.6, 2.3))]),
   "furrow":     (["brows"],      [("brows", -0.016, lambda: hold(0.6, 2.3)), ("lids", 0.3, lambda: hold(0.6, 2.3)), ("eye_yaw", 0.15, lambda: hold(0.6, 2.3))])},
 "thinking": {
   "look up":       (["eye_pitch"], [("eye_pitch", 0.28, lambda: hold(0.6, 1.9, 0.25)), ("lids", -0.05, lambda: hold(0.6, 1.9))]),
   "look up-aside": (["eye_pitch", "eye_yaw"], [("eye_pitch", 0.22, lambda: hold(0.6, 1.9, 0.25)), ("eye_yaw", -0.25, lambda: hold(0.6, 1.9, 0.25))]),
   "head up + eyes up": (["neck_pitch"], [("neck_pitch", -0.08, lambda: hold(0.6, 1.9, 0.35)), ("eye_pitch", 0.18, lambda: hold(0.6, 1.9, 0.25))])},
 "neutral": {
   "still":      ([], []),
   "still + blink": (["lids"], [("lids", 0.8, lambda: bump(1.2, 0.25))])},
}


def build(layout, parts, rng, jitter=True):
    have = [n for n in NAMES if n not in LAYOUTS[layout]]
    q = np.zeros((len(T), len(NAMES)), np.float32)
    used = []
    for grp, amp, shape in parts:
        js = [j for j in GROUP[grp] if j in have]
        if not js: continue
        a = amp * (rng.uniform(0.8, 1.2) if jitter else 1.0)
        sh = shape()
        if jitter:                                         # small timing jitter
            sh = np.interp(T - rng.uniform(-0.12, 0.12), T, sh)
        for j in js:
            q[:, NAMES.index(j)] += a * sh; used.append(j)
    for k, n in enumerate(NAMES):
        q[:, k] = np.clip(q[:, k], LO[n], HI[n])
    return q, sorted(set(used))


def random_gesture(layout, rng):
    have = [g for g in ("neck_pitch", "neck_yaw", "eye_pitch", "eye_yaw", "lids", "brows", "jaw")
            if all(j not in LAYOUTS[layout] for j in GROUP[g])]
    parts = []
    for _ in range(rng.integers(1, 4)):
        g = rng.choice(have); j = GROUP[g][0]
        amp = rng.uniform(-1, 1) * 0.6 * (HI[j] if rng.random() < 0.5 else -LO[j])
        c, w = rng.uniform(0.6, 1.9), rng.uniform(0.2, 1.0)
        kind = rng.random()
        parts.append((g, amp, (lambda c=c, w=w: bump(c, w)) if kind < 0.6 else (lambda c=c, w=w: hold(c - w / 2, c + w / 2))))
    return parts


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    meta = []
    for layout in LAYOUTS:
        have_groups = {g for g, js in GROUP.items() if all(j not in LAYOUTS[layout] for j in js)}
        for fn, strategies in S.items():
            for sname, (req, parts) in strategies.items():
                if not set(req) <= have_groups: continue
                q, used = build(layout, parts, rng)
                if fn != "neutral" and not used: continue
                cid = f"c{len(meta):03d}"
                np.savez_compressed(f"clips/{cid}.npz", time_s=(np.arange(len(T)) + 1) / FPS, kian_names=np.array(NAMES), kian_q=q)
                meta.append(dict(id=cid, layout=layout, intended=fn, strategy=sname, actuators=used, kind="designed"))
        for _ in range(12):
            q, used = build(layout, random_gesture(layout, rng), rng, jitter=False)
            cid = f"c{len(meta):03d}"
            np.savez_compressed(f"clips/{cid}.npz", time_s=(np.arange(len(T)) + 1) / FPS, kian_names=np.array(NAMES), kian_q=q)
            meta.append(dict(id=cid, layout=layout, intended="random", strategy="random", actuators=used, kind="random"))
    json.dump(meta, open("clips.json", "w"), indent=1)
    from collections import Counter
    print(len(meta), "clips;", dict(Counter(m["layout"] for m in meta)), dict(Counter(m["intended"] for m in meta)))
