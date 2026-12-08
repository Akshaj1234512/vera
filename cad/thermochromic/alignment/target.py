"""Target heater/inlay placement from the mapped sim blush, overlap metrics, lid clearance, skin thickness,
and registration sensitivity. Writes target.json."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
SP = HERE.parent
reg = np.load(HERE / "reg.npz"); Pv, Pf = reg["Pv"], reg["Pf"]
A, B, C = Pv[Pf[:, 0]], Pv[Pf[:, 1]], Pv[Pf[:, 2]]
FN = np.cross(B - A, C - A); FN /= np.linalg.norm(FN, axis=1, keepdims=True) + 1e-15
cent = (A + B + C) / 3; ctree = cKDTree(cent)
LID_SIM_M, LID_FADE_SIM_M = 0.0115, 0.007
s = float(reg["s"]); k_cad = 1 / (100 * s)   # CAD/sim size ratio
LID = LID_SIM_M * 100 * k_cad                # cm below sim eye centre, CAD scale
HEATER = (2.0, 1.3); INLAY = (2.5, 1.8)


RAD = np.max([np.linalg.norm(X - cent, axis=1) for X in (A, B, C)], 0)


def ray_hits(o, dvec, maxlen=1.5):
    """All intersections of ray o + t d (0<t<maxlen) with P01 triangles (Moller-Trumbore);
    candidates = triangles whose bounding sphere touches the segment (P01 has facets up to 6 cm)."""
    dvec = dvec / np.linalg.norm(dvec)
    w_ = cent - o; tt_ = np.clip(w_ @ dvec, 0, maxlen)
    dist = np.linalg.norm(w_ - np.outer(tt_, dvec), axis=1)
    cand = np.flatnonzero(dist <= RAD + 1e-6); out = []
    e1 = B[cand] - A[cand]; e2 = C[cand] - A[cand]
    h = np.cross(dvec, e2); a_ = (e1 * h).sum(1)
    ok = np.abs(a_) > 1e-12; f = np.where(ok, 1 / np.where(ok, a_, 1), 0)
    sv = o - A[cand]; u = f * (sv * h).sum(1)
    q = np.cross(sv, e1); v = f * (q @ dvec); tt = f * (e2 * q).sum(1)
    m = ok & (u >= 0) & (u <= 1) & (v >= 0) & (u + v <= 1) & (tt > 1e-6) & (tt < maxlen)
    for j, t_ in zip(cand[m], tt[m]):
        out.append((t_, FN[j] @ dvec))
    return sorted(out)


def boundary_edges():
    E = np.sort(np.vstack([Pf[:, [0, 1]], Pf[:, [1, 2]], Pf[:, [2, 0]]]), 1)
    u, c = np.unique(E, axis=0, return_counts=True)
    return u[c == 1]


BE = boundary_edges()
BP = np.unique(BE.ravel())


def frame_coords(P, c, a, b):
    d = P - c; return d @ a, d @ b


def metrics(X, w, c, a, b, semi):
    sa, sb_ = frame_coords(X, c, a, b)
    inside = (sa / semi[0]) ** 2 + (sb_ / semi[1]) ** 2 <= 1
    return inside, float(100 * w[inside].sum() / w.sum())


def vertex_area(X, side):
    X = np.load(HERE / f"blush_cad_{'L' if side == 'l' else 'R'}.npz")['Xraw']
    # per-vertex area weights of the sim patch mapped to CAD (use patch triangles)
    sb = np.load(HERE / "sim_blush.npz"); F = sb[f"{side}_F"]
    a = np.linalg.norm(np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]), axis=1) / 2
    va = np.zeros(len(X))
    for kk in range(3): np.add.at(va, F[:, kk], a / 3)
    return va


out = {}
for side, ss in (("L", "l"), ("R", "r")):
    D = np.load(HERE / f"blush_cad_{side}.npz")
    X, alpha, c, a, b, n, eye = D["X"], D["alpha"], D["c"], D["a"], D["b"], D["n"], D["eye"]
    va = vertex_area(X, ss)
    w = alpha * va                                           # colour weight (alpha x area)
    # orthonormalise the sim frame in CAD
    n = n / np.linalg.norm(n); a = a - (a @ n) * n; a /= np.linalg.norm(a); b = np.cross(n, a)
    if b[2] < 0: b = -b
    # equal-area sim region: alpha threshold whose region area equals the heater area
    harea = np.pi * HEATER[0] * HEATER[1]
    order = np.argsort(-alpha); cum = np.cumsum(va[order])
    thr = alpha[order][np.searchsorted(cum, harea)]
    sim_reg = alpha >= thr
    o = {}
    for nm, cc in (("patch_centre", c),):
        ins_h, pct_h = metrics(X, w, cc, a, b, HEATER)
        ins_i, pct_i = metrics(X, w, cc, a, b, INLAY)
        inter = va[ins_h & sim_reg].sum(); uni = va[ins_h | sim_reg].sum()
        o[nm] = dict(colour_in_heater_pct=pct_h, colour_in_inlay_pct=pct_i, IoU_heater_vs_equal_area_sim_region=float(inter / uni),
                     sim_alpha_threshold_equal_area=float(thr))
    # centroid / principal axes of the equal-area sim region (in the tangent frame)
    sa, sbb = frame_coords(X[sim_reg], c, a, b); ww = va[sim_reg]
    m0 = np.array([(ww * sa).sum(), (ww * sbb).sum()]) / ww.sum()
    cov = np.cov(np.vstack([sa, sbb]), aweights=ww); ev, evec = np.linalg.eigh(cov)
    ang = np.degrees(np.arctan2(evec[1, 1], evec[0, 1])); ang = (ang + 90) % 180 - 90
    o["sim_region_centroid_offset_from_patch_centre_mm"] = (10 * m0).round(2).tolist()
    o["sim_region_major_axis_vs_long_axis_deg"] = float(ang)
    o["sim_region_equiv_ellipse_mm"] = (2 * 10 * 2 * np.sqrt(ev[::-1])).round(1).tolist()   # full axes (2*2sigma)
    # lid line (sim guard) and P01 eye-opening boundary
    z_lid = eye[2] - LID
    bp = Pv[BP]; near = bp[(np.abs(bp[:, 0] - eye[0]) < 1.6) & (np.abs(bp[:, 2] - eye[2]) < 1.6) & (bp[:, 1] > eye[1] - 1.0)]
    # boundary points below the eye: the lower-lid edge of P01's eye opening
    below = near[near[:, 2] < eye[2]]
    o["sim_lid_guard_z_cm"] = float(z_lid)
    o["p01_eye_opening_lowest_z_cm"] = float(below[:, 2].min()) if len(below) else None
    o["p01_eye_opening_pts"] = int(len(below))
    # extreme points of heater / inlay ellipses (on the tangent plane, then onto the skin height)
    th = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    for nm2, semi in (("heater", HEATER), ("inlay", INLAY)):
        E = c + np.outer(semi[0] * np.cos(th), a) + np.outer(semi[1] * np.sin(th), b)
        o[f"{nm2}_top_z_cm"] = float(E[:, 2].max())
        d_lid = None
        if len(below):
            dd = np.linalg.norm(E[:, None, :] - below[None], axis=2).min()
            d_lid = float(10 * dd)
        o[f"{nm2}_min_dist_to_eye_opening_mm"] = d_lid
    # skin thickness along -n over a grid inside the heater
    th_vals = []
    for u_ in np.linspace(-0.9, 0.9, 7):
        for v_ in np.linspace(-0.9, 0.9, 5):
            if u_ ** 2 + v_ ** 2 > 1: continue
            p = c + 2.0 * u_ * a + 1.3 * v_ * b + 0.3 * n
            h = ray_hits(p, -n, 2.0)
            if len(h) >= 2: th_vals.append(10 * (h[1][0] - h[0][0]))
    o["skin_thickness_under_heater_mm"] = dict(min=float(min(th_vals)), median=float(np.median(th_vals)), max=float(max(th_vals)), n=len(th_vals))
    o["frame"] = dict(c=c.round(4).tolist(), a=a.round(4).tolist(), b=b.round(4).tolist(), n=n.round(4).tolist(), eye=eye.round(4).tolist())
    out[side] = o
json.dump(out, open(HERE / "target.json", "w"), indent=1)
print(json.dumps(out, indent=1))
