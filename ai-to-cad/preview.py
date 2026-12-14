import sys
import json
import ctypes as ct
import subprocess
from pathlib import Path
import cv2
import numpy as np

cad = Path("../cad/hero-head/serviceable-head")
sys.path.insert(0, str(cad / "source"))
from poses import frames  # noqa: E402

spec = json.loads((cad / "mechanisms.json").read_text())
stem = Path("outputs/test-Claire-neutral-landmark")
d = np.load(stem.with_suffix(".npz"))
q, w = d["targets"], d["blendshapes"]
if (
    d["fps"] != 60
    or q.shape != (360, 27)
    or w.shape != (360, 52)
    or not (np.isfinite(q).all() and np.isfinite(w).all())
):
    raise ValueError("Expected six seconds of finite landmark output at 60 Hz")
names = list(spec["motors"])
lim = {j["name"]: j["limits"] for j in spec["joints"]}
levels = {}
for i, s in enumerate("LR"):
    levels["Gaze yaw " + s] = np.degrees(q[:, 3 + i])
    levels["Gaze pitch " + s] = -np.degrees(q[:, 5 + i])
    levels["Blink " + s] = 52 * w[:, 7 * i]
    levels["Brow " + s] = (1 - 2 * i) * 4 * (w[:, 44 + i] - w[:, 41 + i])
    levels["Corner " + s] = 3 * (w[:, 23 + i] - w[:, 25 + i]).clip(0, 1)
levels["Jaw"] = 18 * np.clip(w[:, 17] - w[:, 18], 0, 1)
rounding = 0.55 * w[:, 20] + 0.45 * w[:, 19]
for part, roll in [("Upper lip", 32), ("Lower lip", 31)]:
    levels[part] = lim[part][1] * rounding * (1 - w[:, roll])
X = np.array([levels[k] for k in names]).T
lo, hi = np.array([lim[k] for k in names]).T
if not np.all((X >= lo) & (X <= hi)):
    raise ValueError("CAD joint out of range")
np.savetxt(
    "cad-motion.csv",
    np.c_[np.arange(len(X)) / 60, X],
    delimiter=",",
    fmt="%.7f",
    header="time_s,"
    + ",".join(
        k + ("_mm" if k.startswith(("Upper", "Lower", "Corner")) else "_deg")
        for k in names
    ),
    comments="",
)
print(dict(zip(names, X.max(0).round(3).tolist())), flush=True)
poses = [frames(spec, dict(zip(names, x))) for x in X]
if not np.isfinite([list(p.values()) for p in poses]).all():
    raise ValueError("Invalid transform")
a = np.load(cad / "review/assembly.npz")
draw = ct.CDLL("./raster.dylib").draw
draw.argtypes = [
    ct.c_void_p,
    ct.c_void_p,
    ct.c_int,
    ct.c_void_p,
    ct.c_void_p,
    ct.c_int,
    ct.c_int,
    ct.c_int,
]
draw.restype = None
bg = np.full((960, 960, 3), (44, 33, 25), np.uint8)
depth = np.full((960, 960), 1e6, np.float32)


def paint(item, M, im, z, x):
    v, f, color, g, n = item
    pts = v @ M[:3, :3].astype("f").T + M[:3, 3].astype("f")
    if n in ("Upper_cheeks_nose_and_lip", "Mandibular_plate_and_lower_lip"):
        # Approximate skin response around the bond lands, before jaw transformation.
        upper = n.startswith("Upper")
        dx, dy, dz = v.T
        mask = np.clip((-dy - 41) / 17, 0, 1)

        def fall(u, h):
            return np.exp(-(((dx - u) / 11) ** 2) - ((dz - h) / 6) ** 2) * mask

        delta = x["Upper lip" if upper else "Lower lip"] * fall(
            0, -55 if upper else -63
        )
        pts -= delta[:, None] * M[:3, 1].astype("f")
        for s, side in [("L", 1), ("R", -1)]:
            pts[:, 2] += x["Corner " + s] * fall(side * 27, -56)
    p = np.ascontiguousarray(
        np.stack([480 + 3.86 * pts[:, 0], 457 - 3.86 * pts[:, 2], 3.86 * pts[:, 1]], 1),
        dtype="f",
    )
    draw(
        p.ctypes.data,
        f.ctypes.data,
        len(f),
        z.ctypes.data,
        im.ctypes.data,
        960,
        960,
        color,
    )


dynamic = []
for g, parts in spec["groups"].items():
    for n in parts:
        if "Clear_corneal" in n or n + " v" not in a:
            continue
        color = 0x647384
        if any(
            k in n
            for k in [
                "Crown_sector",
                "Forehead",
                "forehead",
                "cheeks",
                "Mandibular",
                "Chin_service",
                "Zygomatic",
                "lid_margin",
                "Blink shutter",
                "Hollow optical",
                "Mandible_side",
            ]
        ):
            color = 0xE9E7DD
        if any(
            k in n
            for k in ["brow_insert", "Pupil", "Limbus", "Nostril", "Oral", "liner"]
        ):
            color = 0x202533
        if "Iris_" in n:
            color = 0x488A98
        item = (a[n + " v"], np.ascontiguousarray(a[n + " f"], dtype="i"), color, g, n)
        if g == "Head chassis" and n != "Upper_cheeks_nose_and_lip":
            paint(item, np.eye(4), bg, depth, {})
        elif "_" in n or n.startswith(
            (
                "Blink shutter",
                "Hollow optical",
                "Optic fork",
                "Lip corner",
                "Upper lip bond",
                "Lower lip bond",
            )
        ):
            dynamic.append(item)
cap = cv2.VideoCapture(str(stem.with_suffix(".mp4")))
out = subprocess.Popen(
    "ffmpeg -loglevel error -y -f rawvideo -pix_fmt bgr24 -s 960x560 -r 30 -i - -i test.wav -c:v libx264 -crf 16 -pix_fmt yuv420p -c:a aac -movflags +faststart comparison.mp4".split(),
    stdin=subprocess.PIPE,
)
for i in range(0, len(X), 2):
    im, z = bg.copy(), depth.copy()
    for item in dynamic:
        paint(item, poses[i][item[3]], im, z, dict(zip(names, X[i])))
    ok, frame = cap.read()
    if not ok:
        raise ValueError("Incomplete reference video")
    panel = np.full((560, 960, 3), (31, 23, 17), np.uint8)
    panel[46:526, :480] = frame[:, :480]
    panel[46:526, 480:] = cv2.resize(im, (480, 480), interpolation=cv2.INTER_AREA)
    for txt, u in [
        ("01    Audio2Face  /  MuJoCo", 20),
        ("02    VERA  /  CAD kinematics", 500),
    ]:
        cv2.putText(panel, txt, (u, 31), 0, 0.7, (242, 237, 226), 1, cv2.LINE_AA)
    cv2.putText(
        panel,
        "244   /   Speech sample     %.2f s" % (i / 60),
        (20, 549),
        0,
        0.49,
        (204, 198, 188),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        "13 controls    /    Approximate skin    /    Fixed neck",
        (500, 549),
        0,
        0.49,
        (197, 222, 133),
        1,
        cv2.LINE_AA,
    )

    out.stdin.write(panel.tobytes())
out.stdin.close()
sys.exit(out.wait())
