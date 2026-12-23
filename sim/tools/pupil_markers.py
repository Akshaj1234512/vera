"""Visual-only pupil markers for the two eyes (shared by build_mjcf.py and run_face_c.py).

The CAD pupil (Pupil_*) sits behind the clear corneal lens and does not read in renders,
so each eye gets a thin closed spherical-cap mesh over the pupil that follows the lens front
surface 0.01-0.04 mm proud of it. A flat disc would either sink into the curved lens at its
rim or poke through the closed blink shutter, which clears the lens by only ~0.1 mm.
"""
import math

import numpy as np

EYES = ("Gaze pitch L", "Gaze pitch R")
PUPIL_RGBA = (0.05, 0.05, 0.05, 1.0)


def pupil_caps(mech, npz, r0=0.01, r1=0.04, n_ring=6, n_seg=32):
    """{Gaze pitch group: (V world [m] (N,3), F int32 (M,3), lens sphere R [mm], cap radius [mm])}.
    Parts are looked up in mechanisms.json groups (never by name prefix alone)."""
    out = {}
    for grp in EYES:
        parts = mech["groups"][grp]
        pup = [p for p in parts if p.startswith("Pupil")]
        lens = [p for p in parts if p.startswith("Clear_corneal_lens")]
        assert len(pup) == 1 and len(lens) == 1, (grp, pup, lens)
        v = npz[pup[0] + " v"].astype(float)
        c = v.mean(0)
        n = np.linalg.svd(v - c)[2][-1]
        if n[1] > 0:                      # face looks toward -y
            n = -n
        rad = 0.75 * np.linalg.norm((v - c) - np.outer((v - c) @ n, n), axis=1).max()
        # least-squares sphere through the lens front surface near the pupil axis
        lv = npz[lens[0] + " v"].astype(float)
        rel = lv - c
        along = rel @ n
        perp = np.linalg.norm(rel - np.outer(along, n), axis=1)
        sel = (perp < 2.0 * rad) & (along > along.max() - 2.0)
        P = lv[sel]
        A = np.c_[2 * P, np.ones(len(P))]
        sol = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)[0]
        ctr = sol[:3]
        R = math.sqrt(sol[3] + ctr @ ctr)
        axis = c - ctr
        axis /= np.linalg.norm(axis)
        e1 = np.cross(axis, [0.0, 0.0, 1.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(axis, e1)
        th = math.asin(min(rad / R, 0.9))
        verts, faces = [], []
        for layer, off in enumerate((r1, r0)):     # outer, inner
            rr = R + off
            verts.append(ctr + rr * axis)
            for i in range(1, n_ring + 1):
                t = th * i / n_ring
                for j in range(n_seg):
                    ph = 2 * math.pi * j / n_seg
                    verts.append(ctr + rr * (math.cos(t) * axis + math.sin(t) * (math.cos(ph) * e1 + math.sin(ph) * e2)))
        per = 1 + n_ring * n_seg
        idx = lambda L, i, j: L * per + (0 if i == 0 else 1 + (i - 1) * n_seg + j % n_seg)  # noqa: E731
        for L in (0, 1):
            for j in range(n_seg):
                f = (idx(L, 0, 0), idx(L, 1, j), idx(L, 1, j + 1))
                faces.append(f if L == 0 else f[::-1])
                for i in range(1, n_ring):
                    a_, b_, c_, d_ = idx(L, i, j), idx(L, i + 1, j), idx(L, i + 1, j + 1), idx(L, i, j + 1)
                    q = [(a_, b_, c_), (a_, c_, d_)]
                    faces += q if L == 0 else [t[::-1] for t in q]
        for j in range(n_seg):                     # rim wall joining the two caps
            a_, b_, c_, d_ = idx(0, n_ring, j), idx(1, n_ring, j), idx(1, n_ring, j + 1), idx(0, n_ring, j + 1)
            faces += [(a_, b_, c_), (a_, c_, d_)]
        out[grp] = (np.array(verts) / 1000.0, np.array(faces, dtype=np.int32), R, rad)
    return out
