#!/usr/bin/env python3
"""Render front / side / 3-4 views of an MJCF model to PNG (headless, EGL).

Usage: MUJOCO_GL=egl render_static.py --model sim/assets/serviceable/static.xml \
                                      --outdir sim/out --prefix static
Writes <outdir>/<prefix>_front.png, _side.png, _34.png. Visual geoms only
(group 1); pass --collision to also draw the convex hulls (group 3).
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import repo_paths as P  # noqa: E402  (sibling tool: default paths)

# Face looks toward -y, +z up, +x = robot's left.
# MuJoCo free camera: azimuth 90 looks along +y (i.e. from in front of the face).
VIEWS = {"front": (90.0, -5.0), "side": (180.0, -5.0), "34": (135.0, -18.0)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=P.STATIC, type=Path)
    ap.add_argument("--outdir", default=P.OUT, type=Path)
    ap.add_argument("--prefix", default="static")
    ap.add_argument("--width", type=int, default=1200)
    ap.add_argument("--height", type=int, default=1200)
    ap.add_argument("--collision", action="store_true")
    a = ap.parse_args()

    m = mujoco.MjModel.from_xml_path(str(a.model))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    print(f"loaded {a.model}: nbody={m.nbody} ngeom={m.ngeom} nmesh={m.nmesh}")

    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[1] = 1
    if a.collision:
        opt.geomgroup[3] = 1

    # Frame the whole model from the visual geoms' AABBs.
    vis = m.geom_group == 1
    lo = (d.geom_xpos[vis] - m.geom_rbound[vis, None]).min(0)
    hi = (d.geom_xpos[vis] + m.geom_rbound[vis, None]).max(0)
    centre = 0.5 * (lo + hi)
    extent = float(np.linalg.norm(hi - lo))

    a.outdir.mkdir(parents=True, exist_ok=True)
    with mujoco.Renderer(m, a.height, a.width) as r:
        for name, (az, el) in VIEWS.items():
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = centre
            cam.azimuth, cam.elevation = az, el
            cam.distance = 0.75 * extent
            r.update_scene(d, camera=cam, scene_option=opt)
            out = a.outdir / f"{a.prefix}_{name}.png"
            Image.fromarray(r.render()).save(out)
            print(f"wrote {out}")


if __name__ == "__main__":
    main()
