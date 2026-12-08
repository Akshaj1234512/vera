"""Map the simulated blush (per-vertex alpha on Samhita's cheek patches) into the CAD assembly frame,
compare it with the current CAD heater/inlay, and derive the target heater/inlay pose.

CAD frame: cm, X = robot's right(+)/left(-), Y = forward, Z = up.  CAD side L (-X) = sim left (+y).
"""
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
SP = HERE.parent
reg = np.load(HERE / "reg.npz")
s, R, t, Pv, Pf = float(reg["s"]), reg["R"], reg["t"], reg["Pv"], reg["Pf"]
sb = np.load(HERE / "sim_blush.npz")
cad = json.load(open(SP / "cad_export.json"))
build = json.load(open(Path.home() / "vera-repo/samhita_sim/thermochromic/assets/build_info.json"))
eyes_sim = json.load(open(SP / "sim_eyes.json"))

to_cad = lambda X: (np.asarray(X) - t) @ R / s          # sim m -> CAD cm
dir_cad = lambda v: np.asarray(v) @ R                    # sim dir -> CAD dir

# P01 triangle geometry for closest-point projection
A, B, C = Pv[Pf[:, 0]], Pv[Pf[:, 1]], Pv[Pf[:, 2]]
FN = np.cross(B - A, C - A); FN /= np.linalg.norm(FN, axis=1, keepdims=True) + 1e-15
cent = (A + B + C) / 3
ctree = cKDTree(cent)


def closest_on_tri(p, a, b, c):
    # Ericson, Real-Time Collision Detection 5.1.5
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = ab @ ap, ac @ ap
    if d1 <= 0 and d2 <= 0: return a
    bp = p - b; d3, d4 = ab @ bp, ac @ bp
    if d3 >= 0 and d4 <= d3: return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0: return a + d1 / (d1 - d3) * ab
    cp = p - c; d5, d6 = ab @ cp, ac @ cp
    if d6 >= 0 and d5 <= d6: return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0: return a + d2 / (d2 - d6) * ac
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0: return b + (d4 - d3) / ((d4 - d3) + (d5 - d6)) * (c - b)
    den = 1 / (va + vb + vc); v = vb * den; w = vc * den
    return a + ab * v + ac * w


def project(P, outward_hint=None, k=12):
    """Closest point on P01 for each point; restricted to faces whose normal agrees with outward_hint."""
    out = np.empty_like(P); fidx = np.empty(len(P), int)
    _, J = ctree.query(P, k=k)
    BIG = np.flatnonzero(np.max([np.linalg.norm(X - cent, axis=1) for X in (A, B, C)], 0) > 0.8)
    for i, p in enumerate(P):
        best = (1e9, None, -1)
        for j in list(J[i]) + list(BIG):
            if outward_hint is not None and FN[j] @ outward_hint < 0.2:
                continue
            q = closest_on_tri(p, A[j], B[j], C[j]); dd = np.linalg.norm(q - p)
            if dd < best[0]: best = (dd, q, j)
        if best[1] is None:
            j = J[i][0]; best = (0, closest_on_tri(p, A[j], B[j], C[j]), j)
        out[i] = best[1]; fidx[i] = best[2]
    return out, fidx


def mesh_nodes(key):
    return np.array(cad[key][0]).reshape(-1, 3)


report = {}
for side, ss, sgn in (("L", "l", -1), ("R", "r", 1)):
    ch = build["cheeks"][0 if ss == "l" else 1]
    Vs, alpha = sb[f"{ss}_V"], sb[f"{ss}_aA"]
    Xc = to_cad(Vs)
    n_sim = dir_cad(ch["normal"])                       # outward, CAD
    Xs, fi = project(Xc, n_sim)
    off = np.linalg.norm(Xs - Xc, axis=1)
    # sim patch frame in CAD
    c_sim = to_cad(ch["centre"]); a = dir_cad(ch["long_axis"]); b = dir_cad(ch["up_axis"]); n = n_sim
    c_on, _ = project(c_sim[None], n); c_on = c_on[0]
    eye_c = to_cad(eyes_sim["left" if ss == "l" else "right"])
    g = mesh_nodes(f"R_eye_globe_{side}:1"); eye_cadg = (g.min(0) + g.max(0)) / 2
    # alpha-weighted stats
    w = alpha / alpha.sum()
    cen = (w[:, None] * Xs).sum(0)
    # current CAD heater ellipse (vertical plane through origin, horizontal normal; see sketch dump)
    u_old = np.array([-0.7771, -0.6293, 0.0]) if side == "L" else np.array([0.7771, -0.6293, 0.0])
    v_old = np.array([0, 0, 1.0])
    H = mesh_nodes(f"{side}_HEATER_pad"); I = mesh_nodes(f"{side}_TC_inlay")
    c_old_line = np.array([-0.2123 if side == "L" else 0.2123, -0.1719, 10.1])
    hc = (H.min(0) + H.max(0)) / 2

    def inside(P, c0, u, v, ra, rb):
        d = P - c0
        return (d @ u / ra) ** 2 + (d @ v / rb) ** 2 <= 1

    in_old_h = inside(Xs, c_old_line, u_old, v_old, 2.0, 1.3)
    in_old_i = inside(Xs, c_old_line, u_old, v_old, 2.5, 1.8)
    # old heater centre on skin: line through c_old_line along plane normal -> closest skin point
    nrm_old = np.cross(u_old, v_old)
    # sample the old heater footprint centre on skin = mean of heater nodes, projected
    hc_on, _ = project(hc[None], None); hc_on = hc_on[0]
    rep = dict(
        n_vertices=int(len(Xs)), sim_to_P01_surface_mm=dict(median=float(10 * np.median(off)), p90=float(10 * np.percentile(off, 90))),
        sim_patch_centre_cad=c_on.round(3).tolist(), sim_alpha_centroid_cad=cen.round(3).tolist(),
        sim_long_axis_cad=a.round(4).tolist(), sim_up_axis_cad=b.round(4).tolist(), sim_normal_cad=n.round(4).tolist(),
        sim_eye_cad=eye_c.round(3).tolist(), cad_eye_globe=eye_cadg.round(3).tolist(),
        old_heater_centre_cad=hc_on.round(3).tolist(),
        old_alpha_in_heater_pct=float(100 * w[in_old_h].sum()), old_alpha_in_inlay_pct=float(100 * w[in_old_i].sum()),
        tilt_of_sim_long_axis_deg=float(np.degrees(np.arcsin(abs(a[2])))),
    )
    d = c_on - hc_on
    rep["move_old_to_sim_mm"] = dict(dX=float(10 * d[0]), dY=float(10 * d[1]), dZ=float(10 * d[2]),
                                     medial=float(-10 * d[0] * sgn), dist=float(10 * np.linalg.norm(d)))
    # axis angle between old major axis (projected to the surface tangent) and sim long axis
    uo = u_old - (u_old @ n) * n; uo /= np.linalg.norm(uo)
    ang = np.degrees(np.arctan2(np.cross(uo, a) @ n, uo @ a))
    if ang > 90: ang -= 180
    if ang < -90: ang += 180
    rep["inplane_rotation_old_to_sim_deg"] = float(ang)
    rep["normal_angle_old_plane_vs_sim_deg"] = float(np.degrees(np.arccos(abs(np.cross(u_old, v_old) @ n))))
    report[side] = rep
    np.savez(HERE / f"blush_cad_{side}.npz", Xraw=Xc, X=Xs, alpha=alpha, c=c_on, a=a, b=b, n=n, eye=eye_c)

json.dump(report, open(HERE / "map_report.json", "w"), indent=1)
print(json.dumps(report, indent=1))
