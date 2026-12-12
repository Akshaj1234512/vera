"""Give Kian's head every face channel Samhita has: lips, mouth corners, cheeks, nose, chin and neck roll.

    .venv/bin/python simulation/tools/add_face_bones.py        (from the repo root; a few seconds)

Input  (read-only): simulation/head.xml, simulation/assets/scan_face.skn, simulation/assets/scan_mouth.skn
Output:             simulation/head_full.xml, simulation/assets/scan_face_full.skn, simulation/assets/scan_mouth_full.skn

head.xml moves the scanned face with four skin bones (head, jaw, brow_l, brow_r), so only the jaw, lids, eyes, brows
and neck show. This adds small bodies with one slide joint each, children of the head (upper lip, mouth corners,
cheeks, nose) or of the jaw (lower lip, chin), placed on landmarks found on the skin. Each new bone takes skin weight
from its parent bone with a smooth, compact falloff around its landmark, so a vertex there moves by that fraction of
the joint's travel and the total weight per vertex is unchanged. The inner-lip skin gets the same treatment, so inner
and outer lips stay together. Joint names, signs and ranges match Samhita's channels (metres), so Samhita commands
drive them 1:1 (speech_ai.kian maps them). A neck_roll hinge is added at the neck-pitch pivot (the base of the head link), so the chin stays on the neck.

Signs (head frame: +x forward, +y robot's left, +z up), as in Samhita's rig:
  mouth_*_corner  + = pull back/up/out (smile), - = down        upper_lip_raise / _left / _right  + = up
  lower_lip_drop / _left / _right  + = down                       *_cheek_raise  + = up/forward
  *_nostril_flare  + = out                                         *_nose_wrinkle  + = up
  chin_protrude  + = forward/up                                     neck_roll  + = left ear up (about +x, as Samhita)
"""
from __future__ import annotations

import re
import struct
from pathlib import Path

import numpy as np

SIM = Path(__file__).resolve().parent.parent
ASSETS = SIM / "assets"
JAW_POS = np.array([0.008, 0.0, -0.012])      # head.xml body jaw pos (head frame)


def read_skn(path: Path):
    b = path.read_bytes()
    nv, nt, nf, nb = struct.unpack_from("4i", b, 0)
    o = 16
    v = np.frombuffer(b, np.float32, 3 * nv, o).reshape(nv, 3).copy(); o += 12 * nv
    t = np.frombuffer(b, np.float32, 2 * nt, o).reshape(nt, 2).copy(); o += 8 * nt
    f = np.frombuffer(b, np.int32, 3 * nf, o).reshape(nf, 3).copy(); o += 12 * nf
    bones = []
    for _ in range(nb):
        name = b[o:o + 40].split(b"\0")[0].decode(); o += 40
        pos = np.frombuffer(b, np.float32, 3, o).copy(); o += 12
        quat = np.frombuffer(b, np.float32, 4, o).copy(); o += 16
        n = struct.unpack_from("i", b, o)[0]; o += 4
        ids = np.frombuffer(b, np.int32, n, o).copy(); o += 4 * n
        w = np.frombuffer(b, np.float32, n, o).copy(); o += 4 * n
        dense = np.zeros(nv, np.float64)
        dense[ids] = w
        bones.append({"name": name, "pos": pos, "quat": quat, "w": dense})
    if o != len(b):
        raise ValueError(f"{path}: trailing bytes")
    return v, t, f, bones


def write_skn(path: Path, v, t, f, bones):
    bones = [b for b in bones if (b["w"] > 1e-6).any()]          # e.g. the inner mouth has no cheek or nose skin
    out = [struct.pack("4i", len(v), len(t), len(f), len(bones)), v.astype(np.float32).tobytes(),
           t.astype(np.float32).tobytes(), f.astype(np.int32).tobytes()]
    for bone in bones:
        ids = np.flatnonzero(bone["w"] > 1e-6).astype(np.int32)
        out += [bone["name"].encode().ljust(40, b"\0"), np.asarray(bone["pos"], np.float32).tobytes(),
                np.asarray(bone["quat"], np.float32).tobytes(), struct.pack("i", len(ids)), ids.tobytes(),
                bone["w"][ids].astype(np.float32).tobytes()]
    path.write_bytes(b"".join(out))


def front(v, mask):
    """Most forward (max x) skin point among the masked vertices."""
    idx = np.flatnonzero(mask)
    if not len(idx):
        raise ValueError("landmark search found no vertices")
    return v[idx[np.argmax(v[idx, 0])]].astype(float)


def landmarks(v):
    """Face landmarks on the scan, in the head frame. The stomion is head.xml's MOUTH_PT (0.0945, 0, -0.0505)."""
    zs = -0.0505
    near = lambda y0, z0, dy, dz: (np.abs(v[:, 1] - y0) < dy) & (np.abs(v[:, 2] - z0) < dz)
    corner = front(v, near(0.0245, zs, 0.0015, 0.0025))
    corner[1] = 0.0245
    nose_tip = front(v, near(0.0, -0.022, 0.003, 0.012))
    out = {
        "upper_lip": front(v, near(0.0, zs + 0.006, 0.003, 0.003)),
        "upper_lip_l": front(v, near(0.012, zs + 0.005, 0.002, 0.003)),
        "lower_lip": front(v, near(0.0, zs - 0.007, 0.003, 0.003)),
        "lower_lip_l": front(v, near(0.012, zs - 0.006, 0.002, 0.003)),
        "corner_l": corner,
        "cheek_l": front(v, near(0.038, zs + 0.027, 0.003, 0.004)),
        "ala_l": front(v, near(0.016, nose_tip[2] - 0.004, 0.002, 0.003)),
        "nose_side_l": front(v, near(0.011, nose_tip[2] + 0.018, 0.002, 0.003)),
        "chin": front(v, near(0.0, -0.083, 0.004, 0.004)),
    }
    for k in [k for k in out if k.endswith("_l")]:
        out[k[:-2] + "_r"] = out[k] * [1, -1, 1]
    return out


def unit(*x):
    x = np.asarray(x, float)
    return x / np.linalg.norm(x)


# bone name, joint (Samhita channel), parent bone, landmark, slide axis, range (m), falloff radius (m), y-limit
def channels(lm):
    spec = [
        ("upper_lip", "upper_lip_raise", "head", lm["upper_lip"], unit(0.25, 0, 1), (-0.004, 0.005), 0.013),
        ("upper_lip_l", "upper_lip_left", "head", lm["upper_lip_l"], unit(0.2, 0, 1), (-0.004, 0.005), 0.009),
        ("upper_lip_r", "upper_lip_right", "head", lm["upper_lip_r"], unit(0.2, 0, 1), (-0.004, 0.005), 0.009),
        ("corner_l", "mouth_left_corner", "head", lm["corner_l"], unit(-0.45, 0.55, 0.7), (-0.006, 0.007), 0.016),
        ("corner_r", "mouth_right_corner", "head", lm["corner_r"], unit(-0.45, -0.55, 0.7), (-0.006, 0.007), 0.016),
        ("cheek_l", "left_cheek_raise", "head", lm["cheek_l"], unit(0.35, 0, 1), (-0.002, 0.008), 0.020),
        ("cheek_r", "right_cheek_raise", "head", lm["cheek_r"], unit(0.35, 0, 1), (-0.002, 0.008), 0.020),
        ("ala_l", "left_nostril_flare", "head", lm["ala_l"], unit(0, 1, 0.15), (0.0, 0.006), 0.008),
        ("ala_r", "right_nostril_flare", "head", lm["ala_r"], unit(0, -1, 0.15), (0.0, 0.006), 0.008),
        ("nose_side_l", "left_nose_wrinkle", "head", lm["nose_side_l"], unit(0.2, 0, 1), (-0.003, 0.005), 0.009),
        ("nose_side_r", "right_nose_wrinkle", "head", lm["nose_side_r"], unit(0.2, 0, 1), (-0.003, 0.005), 0.009),
        ("lower_lip", "lower_lip_drop", "jaw", lm["lower_lip"], unit(0.15, 0, -1), (-0.006, 0.004), 0.013),
        ("lower_lip_l", "lower_lip_left", "jaw", lm["lower_lip_l"], unit(0.1, 0, -1), (-0.005, 0.004), 0.009),
        ("lower_lip_r", "lower_lip_right", "jaw", lm["lower_lip_r"], unit(0.1, 0, -1), (-0.005, 0.004), 0.009),
        ("chin", "chin_protrude", "jaw", lm["chin"], unit(1, 0, 0.35), (-0.002, 0.008), 0.016),
    ]
    return spec


def falloff(v, center, radius):
    d2 = np.sum((v - center) ** 2, axis=1) / radius ** 2
    return np.where(d2 < 1, (1 - d2) ** 2, 0.0)


def rebind(v, bones, spec):
    """Move weight from each new bone's parent to it, capping the total taken from a parent at 1 per vertex."""
    by_name = {b["name"]: b for b in bones}
    new = []
    for parent in ("head", "jaw"):
        rows = [s for s in spec if s[2] == parent]
        frac = np.stack([falloff(v, s[3], s[6]) for s in rows])
        total = frac.sum(0)
        frac /= np.maximum(total, 1.0)                    # overlapping bones share, never exceed the parent
        base = by_name[parent]["w"].copy()
        for s, f in zip(rows, frac):
            # bind pose: the new body's origin (its landmark) in the head (skin) frame, unrotated
            new.append({"name": s[0], "pos": s[3].astype(np.float32), "quat": np.array([1, 0, 0, 0], np.float32),
                        "w": base * f})
        by_name[parent]["w"] = base * (1 - frac.sum(0))
    return bones + new


def body_xml(s, offset, indent):
    name, joint, _, at, axis, (lo, hi), _ = s
    p = at - offset
    return (f'{indent}<body name="{name}" pos="{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}" gravcomp="1">\n'
            f'{indent}  <inertial pos="0 0 0" mass="5e-5" diaginertia="1e-10 1e-10 1e-10"/>\n'
            f'{indent}  <joint name="{joint}" class="face" axis="{axis[0]:.3f} {axis[1]:.3f} {axis[2]:.3f}" '
            f'range="{lo} {hi}"/>\n{indent}</body>\n')


def main():
    xml = (SIM / "head.xml").read_text()
    face = read_skn(ASSETS / "scan_face.skn")
    mouth = read_skn(ASSETS / "scan_mouth.skn")
    lm = landmarks(face[0])
    spec = channels(lm)
    for name, skin in (("scan_face_full.skn", face), ("scan_mouth_full.skn", mouth)):
        v, t, f, bones = skin
        write_skn(ASSETS / name, v, t, f, rebind(v, bones, spec))

    head_bodies = "".join(body_xml(s, np.zeros(3), " " * 12) for s in spec if s[2] == "head")
    jaw_bodies = "".join(body_xml(s, JAW_POS, " " * 14) for s in spec if s[2] == "jaw")
    out = xml.replace('<site name="head_center" size="0.004" rgba="1 0 0 0" group="4"/>\n',
                      '<site name="head_center" size="0.004" rgba="1 0 0 0" group="4"/>\n'
                      '            <joint name="neck_roll" class="neck" pos="-0.0135 0 -0.1" axis="1 0 0" range="-0.35 0.35"/>\n'
                      '            <!-- face bones from tools/add_face_bones.py (lips, corners, cheeks, nose) -->\n'
                      + head_bodies, 1)
    out = out.replace('<site name="chin_tip" pos="0.079 0 -0.08" size="0.003" rgba="1 0 0 0" group="4"/>\n',
                      '<site name="chin_tip" pos="0.079 0 -0.08" size="0.003" rgba="1 0 0 0" group="4"/>\n'
                      + jaw_bodies, 1)
    out = out.replace('    <default class="eyelid">',
                      '    <default class="face">\n'
                      '      <!-- skin-bone slides for lips, corners, cheeks, nose and chin (metres, as Samhita).\n'
                      '           Light and stiff (about 24 Hz, critically damped) so head motion does not shake the\n'
                      '           lips: a 5 m/s^2 head acceleration moves them about 0.2 mm. -->\n'
                      '      <joint type="slide" damping="0.006" armature="4e-5" actuatorgravcomp="true"/>\n'
                      '      <position kp="2" kv="0.02" forcerange="-0.2 0.2" inheritrange="1"/>\n'
                      '    </default>\n    <default class="eyelid">', 1)
    out = out.replace('file="scan_face.skn"', 'file="scan_face_full.skn"').replace('file="scan_mouth.skn"',
                                                                                  'file="scan_mouth_full.skn"')
    acts = '    <position name="neck_roll"  class="neck"   joint="neck_roll"/>\n' + "".join(
        f'    <position name="{s[1]}" class="face" joint="{s[1]}"/>\n' for s in spec)
    out = out.replace("  </actuator>", acts + "  </actuator>", 1)
    out = re.sub(r"<mujoco model=\"([^\"]*)\"", r'<mujoco model="\1-full-face"', out, count=1)
    out = out.replace("<!--", "<!-- head_full.xml: generated by tools/add_face_bones.py from head.xml; do not edit.\n", 1)
    for needle in ("neck_roll", "scan_face_full.skn", 'class="face"'):
        if needle not in out:
            raise RuntimeError(f"head.xml layout changed: could not insert {needle}")
    (SIM / "head_full.xml").write_text(out)
    for k, p in lm.items():
        print(f"{k:12s} {np.round(p, 4)}")


if __name__ == "__main__":
    main()
