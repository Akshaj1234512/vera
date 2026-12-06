"""Seamless windows: intended face motion (21 ch, 20 Hz) + both people's speech features, fully valid only."""
import random
import sys
import numpy as np
sys.path.insert(0, "/data/akshaj/dyaplex-lite")
import common as C  # noqa: E402

PAST, AHEAD, T = 10, 4, 40           # adapter context: 0.5 s past, 0.2 s ahead; rollout/observer window: 2 s


def load(split):
    items = []
    for p in C.pairs(split):
        if p["agent_valid"].mean() < 0.9:
            continue
        sp = np.concatenate([p["agent_speech"], p["partner_speech"]], 1)
        items.append({"m": p["agent_motion"], "v": p["agent_valid"] > 0.5, "sp": sp.astype(np.float16)})
    return items


def windows(items, n, rng, length):
    """n random fully valid windows of `length` frames: motion [n, length, 21], speech [n, length, 1538]."""
    ms, ss = [], []
    while len(ms) < n:
        it = rng.choice(items)
        s = rng.randrange(0, len(it["m"]) - length)
        if it["v"][s:s + length].all():
            ms.append(it["m"][s:s + length]); ss.append(it["sp"][s:s + length])
    return np.stack(ms).astype(np.float32), np.stack(ss).astype(np.float32)
