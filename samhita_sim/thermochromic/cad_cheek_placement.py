"""Derive the thermochromic cheek placement on Samhita's face from the Fusion CAD package.

Reads (read-only) cad/thermochromic/VERA_head_v5_thermochromic_assembly.f3z and writes
cheek_placement.json next to this script. The .f3z is never modified: it is unpacked into
a temporary directory.

What it does
 1. Unpacks the .f3z and, inside it, the P01_silicone_face design and the assembly design
    (VERA_head_v5_thermochromic_assembly). Their entries are zstd-compressed, so this needs
    `bsdtar` (libarchive with zstd); macOS /usr/bin/unzip cannot read them.
 2. Reads vertex positions straight from the Autodesk ShapeManager binary BReps (.smb/.smbh,
    "ASM BinaryFile8"): every `point` entity is followed by a position record
    (tag 0x13 + 3 little-endian doubles, cm).
      - P01_silicone_face: 7,088 vertices of the faceted face body.
      - CHEEK_THERMO_L/R placement bodies (TC inlay, heater, thermistor, lead exit): the two
        mirrored spline BReps in the assembly's Breps.BlobParts (*.smbh, ~1.1 MB each).
 3. Places P01 in the assembly frame. Surface fitting alone is ambiguous (a patch can slide
    along the face), so P01 is anchored by its eye openings: the robot's eyeball transforms
    are read from the assembly's OGS scene graph (mirrored float32 4x4 matrices, ~(+/-3.2,
    3.6, 14.1) cm), and P01's eye-opening centres are found from its geometry. That fixes x and z;
    depth (y) is then fitted so the cheek bodies lie on P01's surface (the inlay is cast
    flush with the skin). Check: the cheek bodies then sit on the skin with a ~2.6 mm median,
    as good as a free 6-DOF fit.
 4. Registers P01 to Samhita's skin (human_head_skin.skn): similarity ICP (rotation,
    translation, uniform scale). Result: the sim head is ~0.91 x the CAD face.
 5. Maps the cheek bodies into the sim frame and reports, per side, the centre, the
    in-surface major axis (heater ellipse long axis) and the surface normal.

Run (from samhita_sim/thermochromic/; ~3 min, numpy only):
    python cad_cheek_placement.py

Limits: the occurrence transforms inside the .f3d design stream are not decoded. P01's
placement comes from the eye anchor plus fitting (assumption: the CHEEK_THERMO and eyeball
geometry are in assembly coordinates, which the CAD notes support: connector Z 105 mm, grommets
Z 100 mm), so expect a few mm of uncertainty in the cheek position.
Do the same for the P01 -> Samhita registration (median 2 mm, p90 ~5 mm). An export from
Fusion (STEP/OBJ in one assembly frame) would remove this step.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
F3Z = REPO / "cad" / "thermochromic" / "VERA_head_v5_thermochromic_assembly.f3z"
SKIN = HERE.parent / "human_head_skin.skn"
ASSEMBLY_F3D = "6974cf33-c815-493a-b6ab-752878caf049.f3d"      # VERA_head_v5_thermochromic_assembly
P01_F3D_GLOB = "P01_silicone_face-*.f3d"
CHEEK_MIN_BYTES = 1_000_000                                    # the two CHEEK_THERMO .smbh blobs

sys.path.insert(0, str(HERE))
from build_cheek_skins import read_skn  # noqa: E402


# ------------------------------------------------------------------ ShapeManager binary
def sab_points(path: Path) -> np.ndarray:
    b = path.read_bytes()
    out = []
    for m in re.finditer(b"point", b):
        j = b.find(b"\x13", m.end(), m.end() + 64)
        if j > 0:
            out.append(np.frombuffer(b, "<f8", 3, j + 1))
    P = np.array(out)
    return np.unique(P[np.all(np.abs(P) < 100, 1)].round(5), axis=0)


def eyeball_candidates(world: bytes) -> list[np.ndarray]:
    """Mirrored pairs of eye-like transforms in the assembly's OGS scene graph (float32 4x4,
    column-major): rotation [[0,0,1],[0,-1,0],[1,0,0]], translation (+/-x, y > 0, z), |x| 2.5-4 cm.
    The assembly has two such pairs (eyeballs ~z 14.1 and a pair ~z 16.5); main() keeps the one
    that best puts the cheek bodies on P01's skin."""
    a = np.frombuffer(world[: len(world) // 4 * 4], "<f4")
    hits = []
    for i in np.flatnonzero(a == 1.0):
        if i < 15:
            continue
        v = a[i - 15:i + 1].astype(np.float64)
        if v[3] or v[7] or v[11]:
            continue
        R = np.stack([v[0:3], v[4:7], v[8:11]], 1)
        t = v[12:15]
        if np.allclose(R, [[0, 0, 1], [0, -1, 0], [1, 0, 0]], atol=1e-3) and 2.5 < abs(t[0]) < 4 and t[1] > 0:
            hits.append(t)
    H = np.unique(np.round(hits, 3), axis=0)
    pairs = []
    for l in H[H[:, 0] < 0]:
        for r in H[H[:, 0] > 0]:
            if abs(l[0] + r[0]) < 0.2 and abs(l[2] - r[2]) < 0.2 and abs(l[1] - r[1]) < 0.2:
                pairs.append(np.array([l, r]))
    if not pairs:
        raise SystemExit("no mirrored eye transforms found in the OGS scene graph")
    return pairs


def p01_eye_openings(P: np.ndarray) -> np.ndarray:
    """Centres (x, z) of P01's two eye openings: largest empty disc near each eye."""
    out = []
    for sx in (-1, 1):
        reg = P[(np.abs(P[:, 0] - sx * 3.0) < 2.2) & (np.abs(P[:, 2]) < 1.8)]
        reg = reg[reg[:, 1] > np.median(reg[:, 1]) - 1.5]
        best = max(((np.min(np.hypot(reg[:, 0] - cx, reg[:, 2] - cz)), cx, cz)
                    for cx in np.arange(sx * 3.0 - 1.2, sx * 3.0 + 1.21, 0.05)
                    for cz in np.arange(-1.4, 1.41, 0.05)))
        out.append((best[1], best[2]))
    return np.array(out)


def unpack(archive: Path, dest: Path) -> None:
    bsdtar = shutil.which("bsdtar")
    if bsdtar is None:
        raise SystemExit("bsdtar (libarchive with zstd) is required to unpack Fusion .f3d entries")
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run([bsdtar, "-xf", str(archive), "-C", str(dest)], check=True)


# ------------------------------------------------------------------ registration helpers
def nn(src, tgt, chunk=256):
    idx = np.empty(len(src), int)
    d = np.empty(len(src))
    t2 = (tgt ** 2).sum(1)
    for i in range(0, len(src), chunk):
        s = src[i:i + chunk]
        D = (s ** 2).sum(1)[:, None] - 2 * s @ tgt.T + t2[None]
        j = D.argmin(1)
        idx[i:i + chunk] = j
        d[i:i + chunk] = np.sqrt(np.maximum(D[np.arange(len(s)), j], 0))
    return idx, d


def fit(A, B, scale):
    ca, cb = A.mean(0), B.mean(0)
    U, S, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    s = (S * np.diag(D)).sum() / ((A - ca) ** 2).sum() if scale else 1.0
    return s, R, cb - s * R @ ca


def icp(src, tgt, s, R, t, scale, iters=40, keep_pct=85):
    """Rigid (scale=False, requires s == 1) or similarity ICP of src onto tgt."""
    assert scale or s == 1.0
    for _ in range(iters):
        j, d = nn(s * src @ R.T + t, tgt)
        k = d < np.percentile(d, keep_pct)
        s, R, t = fit(src[k], tgt[j[k]], scale)
    j, d = nn(s * src @ R.T + t, tgt)
    return s, R, t, d


def main() -> None:
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        unpack(F3Z, tmp / "f3z")
        p01_f3d = next((tmp / "f3z").glob(P01_F3D_GLOB))
        unpack(p01_f3d, tmp / "p01")
        unpack(tmp / "f3z" / ASSEMBLY_F3D, tmp / "asm")
        P01 = sab_points(next((tmp / "p01").rglob("*.smb")))
        eye_pairs = eyeball_candidates(next((tmp / "asm").rglob("OGS/DefaultScene/world")).read_bytes())
        blobs = sorted(p for p in (tmp / "asm").rglob("*.smbh") if p.stat().st_size > CHEEK_MIN_BYTES)
        cheeks = [sab_points(p) for p in blobs]
    if len(cheeks) != 2:
        raise SystemExit(f"expected 2 CHEEK_THERMO BReps, found {len(cheeks)}")
    cheeks.sort(key=lambda Q: Q[:, 0].mean())            # CAD -X first (= CAD left)
    print(f"P01: {len(P01)} vertices; cheek bodies: {[len(c) for c in cheeks]} vertices")

    # 3. assembly -> P01 local (translation): x, z from the eye anchor, y from surface contact
    C = np.vstack(cheeks)
    eo = p01_eye_openings(P01)
    trials = []
    for eyes_asm in eye_pairs:
        tx = eo[:, 0].mean() - eyes_asm[:, 0].mean()
        tz = eo[:, 1].mean() - eyes_asm[:, 2].mean()
        ty = min(np.arange(-8, 8.001, 0.05), key=lambda y: np.median(nn(C + [tx, y, tz], P01)[1]))
        t = np.array([tx, ty, tz])
        d = nn(C + t, P01)[1]
        trials.append((np.median(d), t, d, eyes_asm))
        print(f"  eye-pair candidate z={eyes_asm[:, 2].mean():.2f} cm -> cheek bodies on P01 surface: "
              f"median {10 * np.median(d):.2f} mm")
    _, t_ap, d_ap, eyes_asm = min(trials, key=lambda x: x[0])
    R_ap = np.eye(3)
    print(f"eyeballs (assembly, cm) {np.round(eyes_asm, 2).tolist()}; P01 eye openings (x, z) {np.round(eo, 2).tolist()}")
    print(f"P01 placement t = {np.round(t_ap, 2)} cm; cheek bodies on P01 surface: median {10 * np.median(d_ap):.2f} mm")

    # 4. P01 (cm) -> Samhita skin (m), similarity
    V = read_skn(SKIN)[0]
    T = V[rng.choice(len(V), 40000, replace=False)]
    Pd = P01[rng.choice(len(P01), min(4000, len(P01)), replace=False)]
    cands = []
    for R0 in (np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.]]), np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.]])):
        s0 = 0.0095
        cands.append(icp(Pd, T, s0, R0, T.mean(0) - s0 * R0 @ Pd.mean(0), scale=True))
    s, R_ps, t_ps, d_ps = min(cands, key=lambda c: np.median(c[3]))
    print(f"P01 -> Samhita: scale {s:.4f} (sim = {100 * s:.3f} x CAD), median {1e3 * np.median(d_ps):.2f} mm, "
          f"p90 {1e3 * np.percentile(d_ps, 90):.2f} mm")

    # 5. cheeks into the sim frame
    out = dict(source=str(F3Z.relative_to(REPO)), sim_scale_vs_cad=float(100 * s),
               eye_anchor_assembly_cm=np.round(eyes_asm, 3).tolist(), p01_in_assembly_cm=np.round(-t_ap, 3).tolist(),
               fit=dict(cheek_on_p01_median_mm=float(10 * np.median(d_ap)),
                        p01_to_samhita_median_mm=float(1e3 * np.median(d_ps)),
                        p01_to_samhita_p90_mm=float(1e3 * np.percentile(d_ps, 90))))
    for Q, cad_side in zip(cheeks, ("cad_left_minus_x", "cad_right_plus_x")):
        S = s * (Q @ R_ap.T + t_ap) @ R_ps.T + t_ps
        c = S.mean(0)
        _, _, Vt = np.linalg.svd(S - c, full_matrices=False)
        major = Vt[0] * np.sign(Vt[0][0] or 1.0)
        side = "left" if c[1] > 0 else "right"            # robot's left = +y in the rig
        out[side] = dict(cad_body=cad_side, centre=c.round(5).tolist(), major_axis=major.round(4).tolist(),
                         normal=Vt[2].round(4).tolist())
        print(f"{side:5s} ({cad_side}): centre {np.round(c, 4)} major {np.round(major, 2)}")
    (HERE / "cheek_placement.json").write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", HERE / "cheek_placement.json")


if __name__ == "__main__":
    main()
