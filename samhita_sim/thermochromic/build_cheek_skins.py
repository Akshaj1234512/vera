"""Build the thermochromic cheek overlay for Samhita's head rig.

Inputs (never modified):
    ../robotic_head_rig.xml       Samhita's rig (27 joints / 27 actuators, skinned face)
    ../human_head_skin.skn        Samhita's face skin (vertices, triangles, 21 bone weights)
    cheek_placement.json          cheek centres/axes from the Fusion CAD (cad_cheek_placement.py)
Outputs:
    assets/cheek_l.skn, assets/cheek_r.skn   cheek patches cut from the face skin
    assets/blush.png                         RGBA blush texture (soft elliptical fall-off)
    ../robotic_head_rig_thermochromic.xml    Samhita's rig + the two cheek skins/materials

Each patch reuses the face skin's own vertices, triangles and bone weights (head, jaw,
cheek-raise, mouth-corner bones...), so it deforms exactly like the face for every
expression and follows the neck. Skins are visual only: no bodies, joints, actuators,
mass or collision are added.

Placement: a natural flush sits on the cheekbone under the outer half of each eye, which on
Samhita's face is ~12 mm higher than where the CAD heater is today (see README.md). The patch is
the size of the CAD TC inlay (heater 40 x 26 mm + 5 mm = 50 x 36 mm, scaled by the sim/CAD ratio
~0.92), centred on that natural position; build_info.json records the offset from the as-designed
inlay and how much of the colour still falls inside it. The texture is a soft, desaturated rose
spread along the cheekbone that fades to exactly zero at the patch edge and below the lower lid.

Run from samhita_sim/thermochromic/ (numpy only, ~1 min):
    python build_cheek_skins.py
"""

from __future__ import annotations

import json
import re
import struct
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RIG_DIR = HERE.parent
SRC_XML = RIG_DIR / "robotic_head_rig.xml"
SRC_SKIN = RIG_DIR / "human_head_skin.skn"
OUT_XML = RIG_DIR / "robotic_head_rig_thermochromic.xml"
ASSETS = HERE / "assets"

HEATER_SEMI_CAD = (0.020, 0.013)    # m, 40 x 26 mm heater ellipse (CAD HEATER_pad)
INLAY_MARGIN_CAD = 0.005            # TC inlay extends 5 mm beyond the heater (CAD TC_inlay)

# Where a natural flush sits on Samhita's face (relative to her eye centres, sim metres):
# under the OUTER half of each eye, on the cheekbone.
BLUSH_BELOW_EYE = 0.024             # centre 24 mm below the eye centre (eyeball radius 13.5 mm)
BLUSH_OUTSIDE_EYE = 0.011           # ... and 11 mm lateral of it (outer half of the eye)
BLUSH_TILT_DEG = 12.0               # long axis follows the cheekbone: lateral end rises
LID_CLEARANCE = 0.0115              # colour gone by 11.5 mm below the eye centre (lower lid)
LID_FADE = 0.007                    # ... fading over the 5 mm below that (a safety net: the
                                    #     gaussian is already faint there)

# Colour: a desaturated rose, not paint-pink. Shape: soft core spread along the cheekbone.
BLUSH_RGB = (255, 100, 150)
# gaussian sigma / patch semi-axis: wider toward the temple than the nose, tighter upward (eye)
SPREAD_LATERAL, SPREAD_MEDIAL, SPREAD_UP, SPREAD_DOWN = 0.56, 0.42, 0.34, 0.46
TEX_SIZE = 256

# Lighting of the thermochromic model only (Samhita's original XML is untouched):
#  * her key light's shadow map self-shadows the 800k-vertex face into jagged diagonal streaks
#    (right cheek, eyes, neck): that light's shadow is turned off;
#  * the headlight over-exposes ~47 % of the face to clipped cyan-white; there a rose overlay can't
#    add red and only removes cyan, which reads as a yellow/cream smudge. A softer headlight
#    (5 % clipped) lets the blush read as rose at every intensity;
#  * the face material is made less glossy so it reads as skin rather than lacquer.
NATURAL_LIGHTING = True
FACE_SPECULAR, FACE_SHININESS = 0.35, 0.40
INFLATE = 0.0002                    # m; patch floats 0.2 mm above the face (no z-fighting, no shadow acne)


# --------------------------------------------------------------------------- .skn I/O
def read_skn(path: Path):
    b = Path(path).read_bytes()
    nv, nt, nf, nb = struct.unpack_from("4i", b, 0)
    o = 16
    V = np.frombuffer(b, np.float32, 3 * nv, o).reshape(-1, 3).astype(np.float64); o += 12 * nv
    UV = np.frombuffer(b, np.float32, 2 * nt, o).reshape(-1, 2).copy(); o += 8 * nt
    F = np.frombuffer(b, np.int32, 3 * nf, o).reshape(-1, 3).copy(); o += 12 * nf
    bones = []
    for _ in range(nb):
        name = b[o:o + 40].split(b"\0")[0].decode(); o += 40
        pos = np.frombuffer(b, np.float32, 3, o).copy(); o += 12
        quat = np.frombuffer(b, np.float32, 4, o).copy(); o += 16
        (vc,) = struct.unpack_from("i", b, o); o += 4
        vid = np.frombuffer(b, np.int32, vc, o).copy(); o += 4 * vc
        w = np.frombuffer(b, np.float32, vc, o).copy(); o += 4 * vc
        bones.append(dict(name=name, pos=pos, quat=quat, vid=vid, w=w))
    if o != len(b):
        raise ValueError(f"{path}: {len(b) - o} trailing bytes")
    return V, UV, F, bones


def write_skn(path: Path, V, UV, F, bones) -> None:
    out = [struct.pack("4i", len(V), len(UV), len(F), len(bones)),
           np.asarray(V, np.float32).tobytes(), np.asarray(UV, np.float32).tobytes(),
           np.asarray(F, np.int32).tobytes()]
    for bn in bones:
        out += [bn["name"].encode().ljust(40, b"\0"), np.asarray(bn["pos"], np.float32).tobytes(),
                np.asarray(bn["quat"], np.float32).tobytes(), struct.pack("i", len(bn["vid"])),
                np.asarray(bn["vid"], np.int32).tobytes(), np.asarray(bn["w"], np.float32).tobytes()]
    path.write_bytes(b"".join(out))


def write_png_rgba(path: Path, img: np.ndarray) -> None:
    h, w, _ = img.shape
    raw = b"".join(b"\0" + img[i].tobytes() for i in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


# --------------------------------------------------------------------------- geometry
def vertex_normals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n = np.zeros_like(V)
    for k in range(3):
        for a in range(3):
            n[:, a] += np.bincount(F[:, k], weights=fn[:, a], minlength=len(V))
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)


def largest_component(F):
    parent = np.arange(F.max() + 1)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b, c in F:
        for x, y in ((a, b), (b, c)):
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[rx] = ry
    roots = np.array([find(a) for a in F[:, 0]])
    vals, counts = np.unique(roots, return_counts=True)
    return F[roots == vals[np.argmax(counts)]]


def snap_to_cheek(V, N, y0, z0):
    """Outermost forward-facing skin vertex at (y0, z0): the cheek surface point seen from the front."""
    cand = np.flatnonzero((np.hypot(V[:, 1] - y0, V[:, 2] - z0) < 0.0012) & (N[:, 0] > 0.2))
    return V[cand[np.argmax(V[cand, 0])]]


def cheek_frame(V, N, c, tilt_rad):
    """Tangent frame at c: a = blush long axis (forward/medial, tilted so the lateral end rises
    along the cheekbone), b = up, n = outward normal. Identical (mirrored) on both sides."""
    disc = np.linalg.norm(V - c, axis=1) < 0.006
    n = N[disc].mean(0); n /= np.linalg.norm(n)
    u0 = np.array([1.0, 0.0, 0.0]) - n[0] * n; u0 /= np.linalg.norm(u0)       # forward, in tangent plane
    v0 = np.cross(n, u0)
    if v0[2] < 0:
        v0 = -v0
    a = np.cos(tilt_rad) * u0 - np.sin(tilt_rad) * v0                          # -a = back and UP
    b = np.cross(n, a)
    if b[2] < 0:
        b = -b
    return a, b, n


def cheek_patch(V, F, N, bones, c, a, b, n, semi, side):
    dv = V - c
    s, t, h = dv @ a, dv @ b, dv @ n
    rho = np.hypot(s / semi[0], t / semi[1])
    keep = (rho <= 1.0) & (np.abs(h) < 0.015) & (N @ n > 0.2)
    faces = largest_component(F[keep[F].all(1)])
    used = np.unique(faces)
    remap = -np.ones(len(V), np.int64); remap[used] = np.arange(len(used))
    uv = np.stack([s[used] / (2 * semi[0]) + 0.5, t[used] / (2 * semi[1]) + 0.5], 1)
    new_bones = []
    for bn in bones:
        m = remap[bn["vid"]] >= 0
        if m.any():
            new_bones.append(dict(name=bn["name"], pos=bn["pos"], quat=bn["quat"],
                                  vid=remap[bn["vid"][m]], w=bn["w"][m]))
    info = dict(side=side, centre=c.round(5).tolist(), normal=n.round(3).tolist(), long_axis=a.round(3).tolist(),
                up_axis=b.round(3).tolist(), nvert=int(len(used)), nface=int(len(faces)),
                bones=[bn["name"] for bn in new_bones])
    return V[used], uv, remap[faces], new_bones, info


def blush_texture(semi, lid_line):
    """Soft flush in patch coordinates (s along the cheekbone, + = toward the nose; t up).

    Gaussian-like core spread along the cheekbone (wider toward the temple than toward the nose),
    reaching exactly 0 at the patch edge, so there is no visible boundary. `lid_line(s)` is the
    t above which the colour must be gone (lower eyelid guard)."""
    g = (np.arange(TEX_SIZE) + 0.5) / TEX_SIZE * 2 - 1
    X, Y = np.meshgrid(g, g)                       # X = s / semi_s, Y = t / semi_t; row 0 = t = -semi
    S, T = X * semi[0], Y * semi[1]
    sig_s = np.where(S < 0, SPREAD_LATERAL, SPREAD_MEDIAL) * semi[0]
    sig_t = np.where(T > 0, SPREAD_UP, SPREAD_DOWN) * semi[1]
    core = np.exp(-0.5 * ((S / sig_s) ** 2 + (T / sig_t) ** 2))
    rho = np.hypot(X, Y)
    edge = 1 - _smooth(np.clip((rho - 0.20) / 0.80, 0, 1))          # forces 0 at the patch boundary
    t_lid = lid_line(S)
    lid = 1 - _smooth(np.clip((T - (t_lid - LID_FADE)) / LID_FADE, 0, 1))
    alpha = core * edge * lid
    alpha /= alpha.max()
    img = np.zeros((TEX_SIZE, TEX_SIZE, 4), np.uint8)
    img[..., :3] = BLUSH_RGB
    img[..., 3] = np.round(255 * alpha).astype(np.uint8)
    return img


def _smooth(x):
    return x * x * (3 - 2 * x)


# --------------------------------------------------------------------------- XML
def write_xml() -> None:
    """Samhita's rig plus the cheek texture/materials/skins; optionally the lighting fix."""
    src = SRC_XML.read_text()
    rel = ASSETS.relative_to(RIG_DIR).as_posix()
    spec = f'specular="{FACE_SPECULAR}" shininess="{FACE_SHININESS}"' if NATURAL_LIGHTING else 'specular="0.78" shininess="0.72"'
    add = f"""
    <!-- ===== Thermochromic cheek blush (added by thermochromic/build_cheek_skins.py) =====
         Visual only. Cheek patches cut from human_head_skin.skn with the same bone weights; a soft
         flush texture on the cheekbones, inside a CAD-sized TC-inlay footprint (see README.md).
         Material alpha 0 = normal face colour; thermochromic/blush_demo.py raises it as each
         cheek blushes. -->
    <texture name="blush" type="2d" file="{rel}/blush.png" nchannel="4"/>
    <material name="blush_l" texture="blush" rgba="1 1 1 0" {spec}/>
    <material name="blush_r" texture="blush" rgba="1 1 1 0" {spec}/>
    <skin name="cheek_l" file="{rel}/cheek_l.skn" material="blush_l" inflate="{INFLATE}"/>
    <skin name="cheek_r" file="{rel}/cheek_r.skn" material="blush_r" inflate="{INFLATE}"/>
"""
    if src.count("</asset>") != 1:
        raise SystemExit("unexpected rig XML: need exactly one </asset>")
    out = src.replace("</asset>", add + "  </asset>", 1)
    if NATURAL_LIGHTING:
        for old, new in (
            ('<material name="shell" rgba="0.48 0.56 0.63 1" specular="0.78" shininess="0.72"/>',
             f'<material name="shell" rgba="0.48 0.56 0.63 1" specular="{FACE_SPECULAR}" shininess="{FACE_SHININESS}"/>'
             '  <!-- thermochromic build: less glossy (original 0.78 / 0.72) -->'),
            ('<headlight ambient="0.38 0.40 0.44" diffuse="0.72 0.74 0.78" specular="0.55 0.58 0.62"/>',
             '<headlight ambient="0.30 0.31 0.34" diffuse="0.50 0.51 0.54" specular="0.30 0.31 0.33"/>'
             '  <!-- thermochromic build: softer (original over-exposes ~half the face to white) -->'),
            ('dir="-0.3 0.4 -0.8" diffuse="0.95 0.95 0.98" castshadow="true"/>',
             'dir="-0.3 0.4 -0.8" diffuse="0.95 0.95 0.98" castshadow="false"/>'
             '  <!-- thermochromic build: shadow off (it self-shadows the face into streaks) -->'),
        ):
            if out.count(old) != 1:
                raise SystemExit(f"unexpected rig XML, cannot apply lighting fix: {old}")
            out = out.replace(old, new)
    out = re.sub(r'<mujoco model="([^"]+)"', r'<mujoco model="\1_thermochromic"', out, count=1)
    header = ("<!-- GENERATED by samhita_sim/thermochromic/build_cheek_skins.py from robotic_head_rig.xml.\n"
              "     Do not edit by hand: edit the original rig or the build script, then re-run it. -->\n")
    OUT_XML.write_text(header + out)


def eye_centres():
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(SRC_XML))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return {s: d.body(f"{name}_eye").xpos.copy() for s, name in (("l", "left"), ("r", "right"))}


def sample_alpha(img, uv):
    ij = np.clip((uv * TEX_SIZE).astype(int), 0, TEX_SIZE - 1)
    return img[ij[:, 1], ij[:, 0], 3] / 255.0


def main() -> None:
    place = json.loads((HERE / "cheek_placement.json").read_text())
    k = place["sim_scale_vs_cad"]            # sim size / CAD size, ~0.92
    assert 0.5 < k < 1.5, k
    # the overlay patch = the CAD TC-inlay footprint (heater 40 x 26 mm + 5 mm), at sim scale
    semi = ((HEATER_SEMI_CAD[0] + INLAY_MARGIN_CAD) * k, (HEATER_SEMI_CAD[1] + INLAY_MARGIN_CAD) * k)
    V, UV, F, bones = read_skn(SRC_SKIN)
    N = vertex_normals(V, F)
    nose = np.argmax(V[:, 0])
    if N[nose, 0] < 0:
        N = -N
    eyes = eye_centres()
    ASSETS.mkdir(exist_ok=True)
    tilt = np.radians(BLUSH_TILT_DEG)
    infos, frames = [], {}
    for side, short in (("left", "l"), ("right", "r")):
        e = eyes[short]
        sgn = np.sign(e[1])
        c = snap_to_cheek(V, N, e[1] + sgn * BLUSH_OUTSIDE_EYE, e[2] - BLUSH_BELOW_EYE)
        a, b, n = cheek_frame(V, N, c, tilt)
        frames[short] = (c, a, b, n, e)
    # lower-lid guard in texture coordinates: z(s, t) = c_z + s a_z + t b_z must stay below the lid
    c, a, b, n, e = frames["l"]
    z_lid = e[2] - LID_CLEARANCE
    img = blush_texture(semi, lambda S: (z_lid - c[2] - S * a[2]) / b[2])
    write_png_rgba(ASSETS / "blush.png", img)
    for side, short in (("left", "l"), ("right", "r")):
        c, a, b, n, e = frames[short]
        Vp, uv, Fp, bp, info = cheek_patch(V, F, N, bones, c, a, b, n, semi, side)
        write_skn(ASSETS / f"cheek_{short}.skn", Vp, uv, Fp, bp)
        # compare with the as-designed CAD inlay (cheek_placement.json, snapped onto the skin)
        cad = np.asarray(place[side]["centre"])
        nc = np.asarray(place[side]["normal"], float); nc = nc if nc[0] >= 0 else -nc; nc /= np.linalg.norm(nc)
        d = V - cad; al = d @ nc
        cand = np.flatnonzero((np.linalg.norm(d - np.outer(al, nc), axis=1) < 0.0015) & (np.abs(al) < 0.03) & (N @ nc > 0.3))
        cad_c = V[cand[np.argmax(al[cand])]]
        ua = np.asarray(place[side]["major_axis"], float); ua -= (ua @ n) * n; ua /= np.linalg.norm(ua)
        va = np.cross(n, ua)
        w = sample_alpha(img, uv)
        dd = Vp - cad_c
        inside = np.hypot(dd @ ua / semi[0], dd @ va / semi[1]) <= 1.0
        delta = c - cad_c
        info.update(cad_inlay_centre=cad_c.round(5).tolist(),
                    move_vs_cad_mm=dict(up=round(float(1e3 * delta[2]), 1), outward=round(float(1e3 * (abs(c[1]) - abs(cad_c[1]))), 1),
                                        forward=round(float(1e3 * delta[0]), 1)),
                    move_vs_cad_mm_at_cad_scale=dict(up=round(float(1e3 * delta[2] / k), 1),
                                                     outward=round(float(1e3 * (abs(c[1]) - abs(cad_c[1])) / k), 1),
                                                     forward=round(float(1e3 * delta[0] / k), 1)),
                    blush_within_cad_inlay_pct=round(100 * float((w * inside).sum() / w.sum()), 1),
                    below_eye_mm=round(float(1e3 * (e[2] - c[2])), 1), outside_eye_mm=round(float(1e3 * (abs(c[1]) - abs(e[1]))), 1))
        infos.append(info)
        print(f"cheek_{short}: centre {info['centre']}, {info['nvert']} verts; vs CAD inlay {info['move_vs_cad_mm']} mm "
              f"(CAD scale {info['move_vs_cad_mm_at_cad_scale']}); blush inside current CAD inlay {info['blush_within_cad_inlay_pct']} %")
    (ASSETS / "build_info.json").write_text(json.dumps(dict(inlay_semi_axes_m=semi, tilt_deg=BLUSH_TILT_DEG,
                                                            blush_rgb=BLUSH_RGB, natural_lighting=NATURAL_LIGHTING,
                                                            cheeks=infos), indent=2) + "\n")
    write_xml()
    print("wrote", OUT_XML)


if __name__ == "__main__":
    main()
