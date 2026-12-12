"""Recover the original supplier axes and tab centrelines in millimetres."""

import json
from pathlib import Path
import numpy as np

repo = Path(__file__).resolve().parents[1]
ref = repo.parent / "vera-full-servo-face"
if not (ref / "mechanisms.json").exists():
    ref = repo
spec = json.loads((ref / "mechanisms.json").read_text())
mesh = np.load(ref / "review/assembly.npz")
routes = json.loads((repo / "source/mounting-routes.json").read_text())


def fixture(name):
    m = spec["motors"][name]
    u = np.array(m["axis"])
    p = np.array(m["center"])
    tag = "yaw cradle rib" if name.startswith("Gaze pitch") else "mounting rib"
    labels = [name + " - " + tag + " " + i for i in ("1", "2")]
    if name.startswith("Brow"):
        sg = 1 if name.endswith("L") else -1
        x = np.array([-sg, 0.0, 0.0])
    elif name.startswith("Blink"):
        sg = 1 if name.endswith("L") else -1
        x = np.array([u[1] * sg, -u[0] * sg, 0.0])
    else:
        x = np.array([0.0, -1.0, 0.0])
    x -= u * np.dot(x, u)
    x /= np.linalg.norm(x)
    z = np.cross(x, u)
    r = np.column_stack((x, u, z))
    origin = p - x * 5.7 - u * (15 if name == "Jaw" else 12.6)
    return origin, r, labels


def case(name):
    return name + " - Hitec " + spec["motors"][name]["model"] + " stator"
