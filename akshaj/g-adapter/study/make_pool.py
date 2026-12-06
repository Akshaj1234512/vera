"""Clip pool across many Kian variants: 25 layouts (4 named + 21 random practical variants), each with 7 designed
gestures (random subset of what the layout can do) + 3 random movements = 250 clips.
A variant = which actuator groups exist, which left/right pairs share one motor, and per-actuator range scaling.
Writes pool/<id>.npz and pool_meta.json (layout, intended meaning, strategy) for the expert review mode."""
import json
import numpy as np
import make_clips as M

GROUPS7 = ["neck_yaw", "neck_pitch", "eye_yaw", "eye_pitch", "lids", "brows", "jaw"]
DROP_P = {"neck_yaw": 0.25, "neck_pitch": 0.25, "eye_yaw": 0.1, "eye_pitch": 0.2, "lids": 0.3, "brows": 0.35}
LABEL = {"neck_yaw": "neck turn", "neck_pitch": "neck nod", "eye_yaw": "eyes left/right", "eye_pitch": "eyes up/down",
         "lids": "eyelids", "brows": "brows", "jaw": "jaw"}
NAMED = {"full Kian": [], "no neck": ["neck_yaw", "neck_pitch"], "no brows": ["brows"], "no brows or neck": ["brows", "neck_yaw", "neck_pitch"]}


def layout_actuators(missing):
    gone = [j for g in missing for j in M.GROUP[g]]
    return [n for n in M.NAMES if n not in gone]


def random_layout(rng):
    while True:
        missing = [g for g in GROUPS7 if g != "jaw" and rng.random() < DROP_P[g]]
        if {"eye_yaw", "neck_yaw", "neck_pitch"} - set(missing):
            linked = [g for g in ("eye_yaw", "eye_pitch", "lids", "brows") if g not in missing and rng.random() < 0.3]
            scale = {n: float(rng.uniform(0.75, 1.0)) for n in M.NAMES}
            return missing, linked, scale


def render_q(missing, linked, scale, parts, rng, jitter=True):
    M.LAYOUTS["_tmp"] = [j for g in missing for j in M.GROUP[g]]
    q, used = M.build("_tmp", parts, rng, jitter)
    for k, n in enumerate(M.NAMES):                                # variant's reduced range
        q[:, k] = np.clip(q[:, k], M.LO[n] * scale[n], M.HI[n] * scale[n])
    for g in linked:                                               # one motor drives both sides
        a, b = M.GROUP[g]; ia, ib = M.NAMES.index(a), M.NAMES.index(b)
        q[:, ib] = q[:, ia]
    return q, used


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    layouts = [(name, miss, [], {n: 1.0 for n in M.NAMES}) for name, miss in NAMED.items()]
    for i in range(21):
        miss, linked, scale = random_layout(rng)
        layouts.append((f"variant {i + 1}", miss, linked, scale))
    meta, n = [], 0
    for name, miss, linked, scale in layouts:
        have = {g for g in GROUPS7 if g not in miss}
        has = {g for g, js in M.GROUP.items() if all(j in layout_actuators(miss) for j in js)}
        options = [(fn, s, req, parts) for fn, strat in M.S.items() for s, (req, parts) in strat.items() if set(req) <= has and fn != "neutral" or (fn == "neutral" and s == "still")]
        pick = rng.choice(len(options), size=min(7, len(options)), replace=False)
        desc = ("missing: " + ", ".join(LABEL[g] for g in miss)) if miss else "all actuators"
        if linked: desc += "; one motor for both " + ", ".join(LABEL[g] for g in linked)
        for k in pick:
            fn, s, req, parts = options[k]
            q, used = render_q(miss, linked, scale, parts, rng)
            cid = f"p{n:03d}"; n += 1
            np.savez_compressed(f"pool/{cid}.npz", time_s=(np.arange(len(M.T)) + 1) / M.FPS, kian_names=np.array(M.NAMES), kian_q=q)
            meta.append(dict(id=cid, layout=name, layout_desc=desc, intended=fn, strategy=s))
        for _ in range(3):
            parts = M.random_gesture("_tmp" if M.LAYOUTS.setdefault("_tmp", []) is not None else "full", rng) if False else None
            M.LAYOUTS["_tmp"] = [j for g in miss for j in M.GROUP[g]]
            q, used = render_q(miss, linked, scale, M.random_gesture("_tmp", rng), rng, jitter=False)
            cid = f"p{n:03d}"; n += 1
            np.savez_compressed(f"pool/{cid}.npz", time_s=(np.arange(len(M.T)) + 1) / M.FPS, kian_names=np.array(M.NAMES), kian_q=q)
            meta.append(dict(id=cid, layout=name, layout_desc=desc, intended="random", strategy="random movement"))
    json.dump(meta, open("pool_meta.json", "w"), indent=1)
    from collections import Counter
    print(len(meta), "clips over", len(layouts), "layouts;", dict(Counter(m["intended"] for m in meta)))
