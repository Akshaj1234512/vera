"""Compute every CAD target for option A (world/assembly coords, cm) -> fusion_targets.json."""
import json
import numpy as np
exec(open('target.py').read().split('out = {}')[0])

T = json.load(open(HERE / 'target.json')); O = json.load(open(HERE / 'options.json'))
cad = json.load(open(SP / 'cad_export.json'))
HEAT = (2.0, 1.3); TRIM_MARGIN = 0.1; LID_MARGIN = 0.05; LID_HEATER_GAP = 0.2


def front_hit(o, d, maxlen=6.0):
    h = ray_hits(o, d, maxlen)
    f = [t_ for t_, dn in h if dn < 0]
    return o + f[0] * d if f else None


def proj_plane(p, Np):            # plane contains the world Z axis (cheek_view_plane)
    return p - (p @ Np) * Np


out = {}
for side, sgn in (('L', -1), ('R', 1)):
    fr = T[side]['frame']; c, a, b, n, eye = (np.array(fr[k]) for k in ('c', 'a', 'b', 'n', 'eye'))
    step = np.array(O[side]['step']); su = step[:, 0]; sv = np.nan_to_num(step[:, 1], nan=3.0)
    stepf = lambda u: np.interp(u, su, sv)
    z_lid = T[side]['sim_lid_guard_z_cm']
    vlid = lambda u: (z_lid - c[2] - u * a[2]) / b[2]
    trimf = lambda u: np.minimum(stepf(u) - TRIM_MARGIN, vlid(u) - LID_HEATER_GAP)
    # ---- plane: horizontal part of the sim normal
    Np = np.array([n[0], n[1], 0.0]); Np /= np.linalg.norm(Np)
    ang = np.degrees(np.arctan2(Np[1], Np[0])) % 360
    # ---- heater ellipse (tangent frame), projected into the plane
    def ell_plane(cc, ra, rb):
        A_ = ra * a - (ra * a @ Np) * Np; B_ = rb * b - (rb * b @ Np) * Np
        U, S, Vt = np.linalg.svd(np.stack([A_, B_], 1), full_matrices=False)
        maj = U[:, 0] * np.sign(U[:, 0] @ a)
        return dict(centre=proj_plane(cc, Np).tolist(), major_dir=maj.tolist(), r_major=float(S[0]), r_minor=float(S[1]))
    heater = ell_plane(c, *HEAT)
    # ---- trimmed heater outline (u, v) and its centroid
    g = np.mgrid[-2.1:2.1:0.005, -1.4:1.4:0.005].reshape(2, -1).T
    gi = ((g[:, 0] / HEAT[0]) ** 2 + (g[:, 1] / HEAT[1]) ** 2 <= 1) & (g[:, 1] <= trimf(g[:, 0]))
    hc_uv = g[gi].mean(0); h_area = gi.sum() * 0.005 ** 2
    # vtop_heater = max(g[gi][np.abs(g[gi][:, 0] - u0) < 0.01][:, 1].max() for u0 in np.arange(-1.9, 1.91, 0.1))
    # ---- trim cut profile: polyline along step - margin, closed far above (in the plane)
    us = np.arange(-2.6, 2.61, 0.2)
    trim_pts = [proj_plane(c + u * a + trimf(u) * b, Np).tolist() for u in us]
    trim_cap = [proj_plane(c + 2.6 * a + 3.0 * b, Np).tolist(), proj_plane(c - 2.6 * a + 3.0 * b, Np).tolist()]
    # ---- inlay steps: semi-major 2.0+0.1k, bottom margin 0.1k, top = highest heater point + margin, limited by lid line
    z_lid = T[side]['sim_lid_guard_z_cm']
    th = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    hv = g[gi]; heater_top = hv[:, 1].max()
    inlay = []
    for k in range(1, 6):
        ra = 2.0 + 0.1 * k; bottom = -(1.3 + 0.1 * k)
        def geom(top):
            rb = (top - bottom) / 2; dv = (top + bottom) / 2
            E = c + np.outer(ra * np.cos(th), a) + np.outer(dv + rb * np.sin(th), b)
            cont = ((hv[:, 0] / ra) ** 2 + ((hv[:, 1] - dv) / rb) ** 2).max()
            return rb, dv, E[:, 2].max(), cont
        tops = np.arange(0.5, 2.2, 0.005)
        ok_lid = [tp for tp in tops if geom(tp)[2] <= z_lid - LID_MARGIN]
        ok_cont = [tp for tp in tops if geom(tp)[3] <= 1.0]
        print('   step', k, 'max top under lid %.3f' % max(ok_lid) if ok_lid else 'none', ' min top containing heater %.3f' % min(ok_cont) if ok_cont else 'none')
        if not ok_cont:
            raise SystemExit(f'{side} inlay step {k}: cannot contain heater')
        top = min(ok_cont) + 0.06 * k; rb, dv = geom(top)[:2]
        best = (top, rb, dv)
        top, rb, dv = best
        e = ell_plane(c + dv * b, ra, rb); e.update(k=k, top_v=float(top), dv=float(dv), rb=float(rb), zmax=float(geom(top)[2]))
        inlay.append(e)
    # ---- skin sample grid: 8 rows (bottom->top), 13 points (medial -> lateral), on P01's outer surface
    v_rows = np.linspace(-2.3, 1.85, 8)
    rows = []
    for v in v_rows:
        # u half-span: inlay outer ellipse chord at v + 0.45 cm, at least 1.2
        e5 = inlay[-1]; rb5 = e5['rb']; dv5 = e5['dv']
        q = 1 - ((v - dv5) / rb5) ** 2
        half = (2.5 * np.sqrt(max(q, 0)) if q > 0 else 0) + 0.45
        e5 = inlay[-1]; vlo = v - (v_rows[1] - v_rows[0]); vhi = v + (v_rows[1] - v_rows[0])
        vv = np.linspace(vlo, vhi, 41); qq = 1 - ((vv - e5['dv']) / e5['rb']) ** 2
        half = max(2.5 * np.sqrt(np.clip(qq, 0, None)).max() + 0.45, 1.0)
        row = []
        for u in np.linspace(half, -half, 13):
            p0 = c + u * a + v * b
            hit = front_hit(p0 + 3.0 * n, -n)
            if hit is None or np.linalg.norm(hit - p0) > 2.5:
                raise SystemExit(f"{side}: bad skin sample u={u:.2f} v={v:.2f} hit={hit} p0={p0} n={n} c={c}")
            row.append(hit.tolist())
        rows.append(row)
    # ---- old heater frame (ellipse centre line from the current sketch, hits the skin)
    Np_old = np.array([-0.6293, 0.7771, 0.0]) if side == 'L' else np.array([0.6293, 0.7771, 0.0])
    cl = np.array([-0.2123 if side == 'L' else 0.2123, -0.1719, 10.1])
    o_old = front_hit(cl + 9.0 * Np_old, -Np_old, 9.0)
    a_old = np.array([0.7771, 0.6293, 0.0]) if side == 'L' else np.array([-0.7771, 0.6293, 0.0])
    b_old = np.array([0, 0, 1.0])
    F_old = np.stack([a_old, b_old, Np_old], 1); F_new = np.stack([a, b, n], 1)
    Rm = F_new @ F_old.T
    o_new = front_hit(c + hc_uv[0] * a + hc_uv[1] * b + 1.5 * n, -n)   # trimmed-heater centroid on the skin
    tvec = o_new - Rm @ o_old
    M = np.eye(4); M[:3, :3] = Rm; M[:3, 3] = tvec
    th_old = np.array([-4.342 if side == 'L' else 4.274, 4.928 if side == 'L' else 4.843, 10.1])
    lead_old = np.array([-5.311 if side == 'L' else 5.231, 3.373 if side == 'L' else 3.273, 9.45])
    tube_old = {'L': [[-5.173, 3.202, 9.45], [-5.4, 1.4, 10.4], [-5.55, 0.4, 10.5], [-5.6, -0.4, 10.5]],
                'R': [[5.097, 3.108, 9.45], [5.4, 1.4, 10.4], [5.55, 0.4, 10.5], [5.6, -0.4, 10.5]]}[side]
    tube_start = M[:3, :3] @ np.array(tube_old[0]) + tvec
    out[side] = dict(
        plane_angle_deg=float(ang), plane_normal=Np.tolist(), heater=heater, inlay=inlay,
        trim_pts=trim_pts, trim_cap=trim_cap, rows=rows, move_matrix=M.tolist(),
        heater_centroid_uv_mm=(10 * hc_uv).round(2).tolist(), heater_area_cm2=float(h_area), heater_top_v_mm=float(10 * heater_top),
        old_skin_centre=o_old.tolist(), new_skin_centre=o_new.tolist(),
        thermistor_old=th_old.tolist(), thermistor_new=(Rm @ th_old + tvec).tolist(),
        thermistor_depth_old_mm=float(10 * ((o_old - th_old) @ Np_old)),
        lead_old=lead_old.tolist(), lead_new=(Rm @ lead_old + tvec).tolist(),
        tube_start_new=tube_start.tolist(), tube_old=tube_old,
        rot_deg=float(np.degrees(np.arccos((np.trace(Rm) - 1) / 2))), z_lid=z_lid,
    )
    print(side, 'plane', round(ang, 2), 'heater', {k: np.round(v, 3).tolist() if isinstance(v, list) else round(v, 3) for k, v in heater.items()})
    print('   heater area %.2f cm2, centroid uv mm %s, top v %.1f mm' % (h_area, (10 * hc_uv).round(1), 10 * heater_top))
    print('   inlay steps (top_v mm, rb, dv):', [(round(10 * e['top_v'], 1), round(e['rb'], 3), round(e['dv'], 3)) for e in inlay])
    print('   rows v:', np.round(v_rows, 2), ' old skin centre', o_old.round(3), ' new', o_new.round(3), ' rot %.1f deg' % out[side]['rot_deg'])
    print('   thermistor depth old %.2f mm; new thermistor %s; lead new %s; tube start new %s' % (out[side]['thermistor_depth_old_mm'], np.round(out[side]['thermistor_new'], 3), np.round(out[side]['lead_new'], 3), tube_start.round(3)))
json.dump(out, open(HERE / 'fusion_targets.json', 'w'), indent=1)
