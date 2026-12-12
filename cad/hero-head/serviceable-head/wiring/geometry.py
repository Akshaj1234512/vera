from pathlib import Path
import sys, json, ctypes, subprocess, tempfile
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates

HERE = Path(__file__).resolve().parent
stock = HERE.parents[1] / "vera-full-servo-face"
D = HERE.parent if (HERE.parent / "review/assembly.npz").exists() else stock
sys.path.insert(0, str(D / "source"))
from poses import frames, at

spec = json.loads((D / "mechanisms.json").read_text())
added = (
    json.loads((HERE / "manifest.json").read_text())
    if (HERE / "manifest.json").is_file()
    else {}
)
groups = {n: g for g, ns in spec["groups"].items() for n in ns if n not in added}
motors = spec["motors"]
axis = {j["name"]: j for j in spec["joints"]}
raw = dict(np.load(D / "review/assembly.npz"))
inputs = [D / "review/assembly.npz"]
if D == stock:
    for patch in (HERE.parent / "review/mounts.npz", HERE / "liners.npz"):
        if patch.exists():
            raw.update(np.load(patch))
            inputs.append(patch)
cache = Path(tempfile.gettempdir()) / "vera-wire-routing"
cache.mkdir(exist_ok=True)
lib = cache / "voxel.so"
if not lib.exists() or lib.stat().st_mtime < (HERE / "grid.cpp").stat().st_mtime:
    subprocess.run(
        [
            "c++",
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            str(HERE / "grid.cpp"),
            "-o",
            str(lib),
        ],
        check=True,
    )
native = ctypes.CDLL(str(lib))
origin = np.array([-54.0, -56.0, -62.0])
pitch = 0.8
shape = (136, 170, 159)


def ix(p):
    return (np.asarray(p) - origin) / pitch


def pos(x):
    return np.asarray(x) * pitch + origin


def ptr(a):
    return ctypes.c_void_p(a.ctypes.data)


def draw(mask, vertices, faces):
    p = np.ascontiguousarray(ix(vertices), dtype="d")
    f = np.ascontiguousarray(faces, dtype="i")
    native.raster(ptr(mask), *shape, ptr(p), ptr(f), len(f))


def lookup(field, points):
    return map_coordinates(field, ix(points).T, order=1, cval=0.0)


def state(k):
    return frames(spec, {n: np.interp(k, [0, 1], axis[n]["limits"]) for n in motors})


def sweep():
    states = [state(t) for t in np.linspace(0, 1, 5)]
    for yaw in (-15, 0, 15):
        for tilt in (-11, 0, 11):
            states.append(
                frames(
                    spec,
                    {
                        n + s: v
                        for s in "LR"
                        for n, v in [("Gaze yaw ", yaw), ("Gaze pitch ", tilt)]
                    },
                )
            )
    return states


def stator(n):
    return n + " - Hitec " + motors[n]["model"] + " stator"


def table():
    mask = np.zeros(shape, dtype="u1")
    moving = {
        n: np.zeros(shape, dtype="u1") for n in ("Gaze yaw L", "Gaze yaw R", "Jaw")
    }
    states = sweep()
    for n, g in groups.items():
        v, f = raw[n + " v"], raw[n + " f"]
        if (
            not len(f)
            or np.any(v.min(0) > pos(shape) + 6)
            or np.any(v.max(0) < origin - 6)
        ):
            continue
        mats = np.unique(np.round([s[g] for s in states], 8), axis=0)
        for m in mats:
            draw(moving.get(g, mask), v @ m[:3, :3].T + m[:3, 3], f)
    np.savez_compressed(cache / "sweep.npz", static=mask, **moving)


def fields(ignore=None):
    c = cache / "sweep.npz"
    if not c.exists() or c.stat().st_mtime < max(p.stat().st_mtime for p in inputs):
        table()
    m = np.load(c)
    full = np.bitwise_or.reduce([m[k] for k in m.files if k != ignore])
    if ignore:
        for n in spec["groups"][ignore]:
            draw(full, raw[n + " v"], raw[n + " f"])
    return distance_transform_edt(full == 0).astype("f") * pitch


def basis(n):
    m = motors[n]
    u = np.array(m["axis"])
    p = np.array(m["center"])
    x = np.array([0, -1.0, 0])
    if n.startswith("Blink"):
        sg = 1 if n.endswith("L") else -1
        x = np.array([u[1] * sg, -u[0] * sg, 0.0])
    elif n.startswith("Brow"):
        x = np.array([-1.0 if n.endswith("L") else 1.0, 0, 0])
    x = x - u * (u @ x)
    x /= np.linalg.norm(x)
    return p - 5.7 * x - (15 if n == "Jaw" else 12.6) * u, np.array(
        [x, u, np.cross(x, u)]
    )


def outlets(n):
    c, B = basis(n)
    h, w = (14.0, 13.19) if n == "Jaw" else (11.0, 10.0)
    y = -11.75 if n == "Jaw" else -10.23
    yield "OEM end", c + np.array([w, y, 0]) @ B, B[0]
