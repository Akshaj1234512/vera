"""Final CAD-vs-MuJoCo alignment from geometry re-exported from Fusion (mine_mesh.json = after,
cad_export.json = before). Footprints are rasterised in the sim blush tangent frame (projection along the
sim surface normal); the sim blush is the per-vertex alpha of the MuJoCo cheek skins mapped into CAD."""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; SP = HERE.parent
exec(open(HERE / 'target.py').read().split('out = {}')[0])          # vertex_area, ray helpers, P01
T = json.load(open(HERE / 'target.json')); EO = json.load(open(HERE / 'eyeopen.json'))
after = json.load(open(SP / 'mine_mesh.json')); before = json.load(open(SP / 'cad_export.json'))
RES = 0.005   # cm raster


def raster(mesh, c, a, b):
    V = np.array(mesh[0]).reshape(-1, 3); F = np.array(mesh[1]).reshape(-1, 3)
    uv = np.stack([(V - c) @ a, (V - c) @ b], 1)
    lo = uv.min(0) - RES; hi = uv.max(0) + RES
    nx, ny = np.ceil((hi - lo) / RES).astype(int)
    occ = np.zeros((nx, ny), bool)
    gx = lo[0] + (np.arange(nx) + 0.5) * RES; gy = lo[1] + (np.arange(ny) + 0.5) * RES
    for t in F:
        p = uv[t]; mn = p.min(0); mx = p.max(0)
        i0, i1 = np.searchsorted(gx, mn[0]), np.searchsorted(gx, mx[0]); j0, j1 = np.searchsorted(gy, mn[1]), np.searchsorted(gy, mx[1])
        if i1 <= i0 or j1 <= j0: continue
        X, Y = np.meshgrid(gx[i0:i1], gy[j0:j1], indexing='ij')
        d = (p[1, 1] - p[2, 1]) * (p[0, 0] - p[2, 0]) + (p[2, 0] - p[1, 0]) * (p[0, 1] - p[2, 1])
        if abs(d) < 1e-14: continue
        l1 = ((p[1, 1] - p[2, 1]) * (X - p[2, 0]) + (p[2, 0] - p[1, 0]) * (Y - p[2, 1])) / d
        l2 = ((p[2, 1] - p[0, 1]) * (X - p[2, 0]) + (p[0, 0] - p[2, 0]) * (Y - p[2, 1])) / d
        occ[i0:i1, j0:j1] |= (l1 >= -1e-9) & (l2 >= -1e-9) & (l1 + l2 <= 1 + 1e-9)
    return dict(occ=occ, lo=lo, gx=gx, gy=gy)


def inside(R, uv):
    i = np.floor((uv[:, 0] - R['lo'][0]) / RES).astype(int); j = np.floor((uv[:, 1] - R['lo'][1]) / RES).astype(int)
    ok = (i >= 0) & (j >= 0) & (i < R['occ'].shape[0]) & (j < R['occ'].shape[1])
    out = np.zeros(len(uv), bool); out[ok] = R['occ'][i[ok], j[ok]]; return out


def footprint_stats(R):
    I, Jn = np.nonzero(R['occ']); u = R['gx'][I]; v = R['gy'][Jn]
    area = len(I) * RES ** 2
    cu, cv = u.mean(), v.mean()
    ev, evec = np.linalg.eigh(np.cov(np.vstack([u, v])))
    ang = np.degrees(np.arctan2(evec[1, 1], evec[0, 1])); ang = (ang + 90) % 180 - 90
    return area, np.array([cu, cv]), ang, (u.min(), u.max(), v.min(), v.max())


report = {}
for side, ss in (('L', 'l'), ('R', 'r')):
    fr = T[side]['frame']; c, a, b, n = (np.array(fr[k]) for k in ('c', 'a', 'b', 'n'))
    D = np.load(HERE / f'blush_cad_{side}.npz'); X, alpha = D['Xraw'], D['alpha']
    va = vertex_area(X, ss); w = alpha * va; uvX = np.stack([(X - c) @ a, (X - c) @ b], 1)
    # sim colour region equal to heater area, sim colour centroid and principal axis (area-weighted by colour)
    sim_c = (w[:, None] * uvX).sum(0) / w.sum()
    cov = np.cov(uvX.T, aweights=w); ev, evec = np.linalg.eigh(cov)
    sim_ang = np.degrees(np.arctan2(evec[1, 1], evec[0, 1])); sim_ang = (sim_ang + 90) % 180 - 90
    rep = {}
    for tag, src, hk, ik in (('before', before, f'{side}_HEATER_pad', f'{side}_TC_inlay'),
                             ('after', after, f'CHEEK_THERMO_{side}:1|HEATER_pad', f'CHEEK_THERMO_{side}:1|TC_inlay')):
        RH = raster(src[hk], c, a, b); RI = raster(src[ik], c, a, b)
        inH = inside(RH, uvX); inI = inside(RI, uvX)
        area, hc, hang, ext = footprint_stats(RH)
        order = np.argsort(-alpha); cum = np.cumsum(va[order]); thr = alpha[order][min(np.searchsorted(cum, area), len(order) - 1)]
        simreg = alpha >= thr
        iou = va[inH & simreg].sum() / va[inH | simreg].sum()
        # heater world centroid (mesh area-weighted) and offset vs sim patch centre / colour centroid, in mm
        rep[tag] = dict(colour_over_heater_pct=round(100 * w[inH].sum() / w.sum(), 1),
                        colour_over_inlay_pct=round(100 * w[inI].sum() / w.sum(), 1),
                        IoU_heater_vs_equal_area_sim_region=round(float(iou), 3),
                        heater_footprint_area_cm2=round(float(area), 2),
                        heater_centroid_minus_sim_colour_centroid_mm=dict(along_cheekbone=round(10 * float(hc[0] - sim_c[0]), 1), up=round(10 * float(hc[1] - sim_c[1]), 1),
                                                                         dist=round(10 * float(np.linalg.norm(hc - sim_c)), 1)),
                        heater_axis_minus_sim_colour_axis_deg=round(float(((hang - sim_ang) + 90) % 180 - 90), 1),
                        heater_extent_mm=dict(u=[round(10 * ext[0], 1), round(10 * ext[1], 1)], v=[round(10 * ext[2], 1), round(10 * ext[3], 1)]),
                        sim_colour_outside_inlay_pct=round(100 * w[~inI].sum() / w.sum(), 2))
    # eyelid clearance: inlay / heater to P01's eye-opening lower edge (ray-cast edge points), and vs the sim lid guard line
    edge = np.array(EO[side]['edge'])
    Iv = np.array(after[f'CHEEK_THERMO_{side}:1|TC_inlay'][0]).reshape(-1, 3); Hv = np.array(after[f'CHEEK_THERMO_{side}:1|HEATER_pad'][0]).reshape(-1, 3)
    dI = np.linalg.norm(Iv[:, None] - edge[None], axis=2).min(); dH = np.linalg.norm(Hv[:, None] - edge[None], axis=2).min()
    z_lid = T[side]['sim_lid_guard_z_cm']
    rep['eyelid'] = dict(inlay_to_P01_eye_opening_edge_mm=round(10 * float(dI), 1), heater_to_P01_eye_opening_edge_mm=round(10 * float(dH), 1),
                         heater_top_below_sim_lid_cutoff_mm=round(10 * float(z_lid - Hv[:, 2].max()), 1),
                         inlay_top_vs_sim_lid_cutoff_mm=round(10 * float(z_lid - Iv[:, 2].max()), 1))
    # skin under the as-built heater: thickness along -n at heater mesh sample points (sparse)
    sel = Hv[np.linspace(0, len(Hv) - 1, 120).astype(int)]
    th = []
    for p in sel:
        q = p + 1.0 * n; h = ray_hits(q, -n, 2.5)
        fr_ = [t_ for t_, dn in h if dn < 0]; ex = [t_ for t_, dn in h if dn > 0]
        if fr_ and ex: th.append(10 * (min(ex) - min(fr_)))
    th = np.array(th)
    rep['skin_thickness_under_heater_mm'] = dict(min=round(float(th.min()), 2), p5=round(float(np.percentile(th, 5)), 2), median=round(float(np.median(th)), 2))
    report[side] = rep
json.dump(report, open(HERE / 'final_alignment.json', 'w'), indent=1)
print(json.dumps(report, indent=1))
