"""Which texture-row convention does MuJoCo use for the blush? Render blush on/off from the front,
project the cheek patch vertices into the image and correlate rendered redness with per-vertex alpha
under both conventions (row = v, or row = 1 - v). Also dumps per-vertex sim blush data."""
import sys, json
from pathlib import Path
import numpy as np
import mujoco

TH = Path.home() / "vera-repo/samhita_sim/thermochromic"
sys.path.insert(0, str(TH))
from build_cheek_skins import read_skn as _rs  # noqa
read_skn = lambda p: _rs(p)[:3]
from blush import MAX_ALPHA  # noqa

OUT = Path(__file__).resolve().parent
m = mujoco.MjModel.from_xml_path(str(TH.parent / "robotic_head_rig_thermochromic.xml"))
d = mujoco.MjData(m); mujoco.mj_forward(m, d)
W, H = 800, 800
r = mujoco.Renderer(m, H, W)
cam = mujoco.MjvCamera(); cam.lookat[:] = [0.05, 0.0, 0.452]; cam.distance, cam.azimuth, cam.elevation = 0.24, 180.0, 0.0


def shot(alpha):
    for s in "lr":
        m.mat_rgba[m.material(f"blush_{s}").id, 3] = alpha
    r.update_scene(d, cam); return r.render().astype(float)


off, on = shot(0.0), shot(MAX_ALPHA)
red = (on[..., 0] - off[..., 0]) - ((on[..., 1] - off[..., 1]) + (on[..., 2] - off[..., 2])) / 2
# camera projection (azimuth 180, elevation 0: looking along +x, from x = lookat - dist? MuJoCo: camera at lookat - dist*forward)
fovy = m.vis.global_.fovy
az, el = np.radians(cam.azimuth), np.radians(cam.elevation)
fwd = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
pos = cam.lookat - cam.distance * fwd
up = np.array([0, 0, 1.0]); right = np.cross(fwd, up); right /= np.linalg.norm(right); up = np.cross(right, fwd)
f = (H / 2) / np.tan(np.radians(fovy) / 2)


def proj(P):
    q = P - pos; z = q @ fwd
    return np.stack([W / 2 + f * (q @ right) / z, H / 2 - f * (q @ up) / z], 1)


img = np.array(__import__("PIL.Image", fromlist=["Image"]).open(TH / "assets/blush.png")) if False else None
# read texture alpha via the same PNG reader the analysis uses
sys.path.insert(0, str(OUT))
from io_utils import read_png_alpha  # noqa
alpha_tex = read_png_alpha(TH / "assets/blush.png"); T = alpha_tex.shape[0]
res = {}
for s in "lr":
    V, UV, F = read_skn(TH / f"assets/cheek_{s}.skn")
    xy = proj(V).round().astype(int)
    ok = (xy[:, 0] >= 0) & (xy[:, 0] < W) & (xy[:, 1] >= 0) & (xy[:, 1] < H)
    rv = red[xy[ok, 1], xy[ok, 0]]
    ij = np.clip((UV * T).astype(int), 0, T - 1)
    a_A = alpha_tex[ij[:, 1], ij[:, 0]]            # build script's convention
    a_B = alpha_tex[T - 1 - ij[:, 1], ij[:, 0]]    # flipped rows
    cA = np.corrcoef(rv, a_A[ok])[0, 1]; cB = np.corrcoef(rv, a_B[ok])[0, 1]
    print(f"cheek_{s}: corr(redness, alpha) row=v: {cA:.3f}   row=1-v: {cB:.3f}")
    res[s] = dict(V=V, UV=UV, F=F, aA=a_A, aB=a_B, cA=cA, cB=cB)
np.savez(OUT / "sim_blush.npz", **{f"{s}_{k}": v for s in res for k, v in res[s].items()})
print("max redness", red.max())
