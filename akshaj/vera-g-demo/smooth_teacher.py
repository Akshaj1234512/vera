"""Light smoothing of DyaPlex-lite motion for the no-G demo: head (3) and gaze (2) channels only.
Mouth, lids and the other face channels are left untouched so syllables and blinks stay sharp.
usage: smooth_teacher.py IN.npz OUT.npz [--head-sigma 2.5] [--gaze-sigma 1.5]   (sigmas in 20 Hz frames)"""
import argparse
import numpy as np
from scipy.ndimage import gaussian_filter1d
ap = argparse.ArgumentParser()
ap.add_argument("inp"); ap.add_argument("out")
ap.add_argument("--head-sigma", type=float, default=2.5); ap.add_argument("--gaze-sigma", type=float, default=1.5)
a = ap.parse_args()
z = dict(np.load(a.inp, allow_pickle=True)); h = z["human"].copy()
# Neutral-pose correction: DyaPlex-lite drifts (e.g. head ~9 deg down on average, eyes up to compensate).
# Remove the slow offset (30 s moving mean) from head and gaze; nods, turns and glances are kept.
from scipy.ndimage import uniform_filter1d
h[:, 0:5] -= uniform_filter1d(h[:, 0:5], size=600, axis=0, mode="nearest")
# DyaPlex-lite also drifts into a frown (brow channels far from a real person's average): same slow-offset removal
h[:, 5:8] -= uniform_filter1d(h[:, 5:8], size=600, axis=0, mode="nearest")
h[:, 0:3] = gaussian_filter1d(h[:, 0:3], a.head_sigma, axis=0, mode="nearest")
h[:, 3:5] = gaussian_filter1d(h[:, 3:5], a.gaze_sigma, axis=0, mode="nearest")
z["human"] = np.clip(h, -1, 1).astype(np.float32)
np.savez_compressed(a.out, **z)
print("smoothed", a.out)
