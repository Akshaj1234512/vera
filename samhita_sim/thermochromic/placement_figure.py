"""Figure: as-designed CAD TC inlay / heater vs. the blush on Samhita's face (media/placement_cad_vs_sim.png).

White dots: CAD TC inlay (50 x 36 mm) and heater (40 x 26 mm) where the Fusion assembly puts them.
Green dots: the same inlay moved to where the simulated blush now sits (the CAD change to make).
Run after build_cheek_skins.py:  python placement_figure.py
"""
import json
from pathlib import Path

import mujoco
import numpy as np

from blush import MAX_ALPHA
from blush_demo import _write_png
from build_cheek_skins import HEATER_SEMI_CAD, INLAY_MARGIN_CAD, RIG_DIR, SRC_SKIN, read_skn

HERE = Path(__file__).resolve().parent
info = json.loads((HERE / "assets/build_info.json").read_text())
place = json.loads((HERE / "cheek_placement.json").read_text())
k = place["sim_scale_vs_cad"]
V = read_skn(SRC_SKIN)[0]


def outline(c, a, b, semi, n=48):
    """Ellipse in the tangent plane at c, each point snapped to the nearest face vertex."""
    pts = []
    near = V[np.linalg.norm(V - c, axis=1) < 0.05]
    for th in np.linspace(0, 2 * np.pi, n, endpoint=False):
        q = c + semi[0] * np.cos(th) * a + semi[1] * np.sin(th) * b
        pts.append(near[np.argmin(np.linalg.norm(near - q, axis=1))])
    return pts


marks = []
for ch, side in zip(info["cheeks"], ("left", "right")):
    n = np.array(ch["normal"])
    cad_c = np.array(ch["cad_inlay_centre"])
    ua = np.array(place[side]["major_axis"], float); ua -= (ua @ n) * n; ua /= np.linalg.norm(ua)
    va = np.cross(n, ua)
    inlay = ((HEATER_SEMI_CAD[0] + INLAY_MARGIN_CAD) * k, (HEATER_SEMI_CAD[1] + INLAY_MARGIN_CAD) * k)
    heater = (HEATER_SEMI_CAD[0] * k, HEATER_SEMI_CAD[1] * k)
    marks += [(p, (1, 1, 1, 1)) for p in outline(cad_c, ua, va, inlay)]
    marks += [(p, (0.75, 0.75, 0.75, 1)) for p in outline(cad_c, ua, va, heater, 36)]
    marks += [(p, (0.2, 0.9, 0.3, 1)) for p in outline(np.array(ch["centre"]), np.array(ch["long_axis"]), np.array(ch["up_axis"]), inlay)]

m = mujoco.MjModel.from_xml_path(str(RIG_DIR / "robotic_head_rig_thermochromic.xml"))
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
for s in "lr":
    m.mat_rgba[m.material(f"blush_{s}").id, 3] = MAX_ALPHA
r = mujoco.Renderer(m, 900, 800)
ims = []
for az in (180.0, 215.0):
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.05, 0.0, 0.452]
    cam.distance, cam.azimuth, cam.elevation = 0.24, az, -3.0
    r.update_scene(d, cam)
    for p, col in marks:
        g = r.scene.geoms[r.scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.0007, 0, 0]), np.asarray(p, float),
                            np.eye(3).ravel(), np.array(col, np.float32))
        r.scene.ngeom += 1
    ims.append(r.render())
_write_png(HERE / "media/placement_cad_vs_sim.png", np.hstack(ims))
print("wrote media/placement_cad_vs_sim.png")
