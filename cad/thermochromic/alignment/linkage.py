"""Exact four-bar sweep for the link rods and cranks (replaces the conservative bound in motion_check.py)."""
import json, glob
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
exec(open('motion_check.py').read().split("mine_trees = ")[0])          # meshes, joints, rot/T helpers, POSES for outputs
mine_trees = {k: cKDTree(nodes(v)) for k, v in mine.items()}
mind = lambda P: {k: float(t.query(P)[0].min()) for k, t in mine_trees.items()}

def rigid_from_pins(A0, B0, A1, B1):
    """minimal rotation taking segment A0B0 to A1B1 (link roll unconstrained -> minimal)."""
    u0 = (B0 - A0) / np.linalg.norm(B0 - A0); u1 = (B1 - A1) / np.linalg.norm(B1 - A1)
    v = np.cross(u0, u1); s = np.linalg.norm(v); c = u0 @ u1
    if s < 1e-12: R = np.eye(3)
    else:
        K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]) / s
        ang = np.arctan2(s, c); R = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
    return lambda P: (P - A0) @ R.T + A1

# output pose samples per linkage: (label, T_output(world), T_frame(world)) ; T_frame = nested yaw for eye pitch
LINKS = []
for s in 'LR':
    yaws = np.linspace(-15, 15, 7)
    LINKS.append((f'eye_yaw_{s}', [(f'yaw {y:+.0f}', T_rot(f'OUTPUT__eye_yaw_{s}', deg(y)), lambda P: P) for y in yaws]))
    LINKS.append((f'eye_pitch_{s}', [(f'yaw {y:+.0f} pitch {p:+.0f}', T_rot(f'OUTPUT__eye_pitch_{s}', deg(p)), T_rot(f'OUTPUT__eye_yaw_{s}', deg(y)))
                                     for y in yaws for p in np.linspace(-12, 12, 7)]))
    LINKS.append((f'blink_{s}', [(f'blink {b:.0f}', T_rot(f'OUTPUT__blink_{s}', deg(b)), lambda P: P) for b in np.linspace(-55, 0, 23)]))
    for f in ('brow', 'corner'):
        LINKS.append((f'face_{f}_{s}', [(f'slide {10*d:+.1f}', T_slide(f'OUTPUT__face_{f}_{s}', d), lambda P: P) for d in np.linspace(-0.2, 0.2, 17)]))
for f in ('upper_lip', 'lower_lip'):
    LINKS.append((f'face_{f}', [(f'slide {10*d:+.1f}', T_slide(f'OUTPUT__face_{f}', d), lambda P: P) for d in np.linspace(-0.2, 0.2, 17)]))
LINKS.append(('jaw', [(f'jaw {a:.0f}', T_rot('OUTPUT__jaw', deg(a)), lambda P: P) for a in np.linspace(-18, 0, 19)]))

groups_pts = {}
for key, v in others.items():
    grp, occ, _ = key.split('|'); groups_pts.setdefault(grp, []).append((occ, nodes(v)))

res = []; info = {}
for base, poses in LINKS:
    pa, pb, mot = J['PIN_A__' + base], J['PIN_B__' + base], J['MOTOR__' + base]
    A0, B0 = np.array(pa['origin']), np.array(pb['origin']); L = np.linalg.norm(B0 - A0)
    lg = 'VERA_rigid__' + (base if not base.startswith('jaw') else 'jaw') + '_link'
    cg = 'VERA_rigid__' + base + '_crank'
    alphas = np.radians(np.arange(-180, 180, 0.25)); prev = 0.0; arange = []; maxres = 0
    for label, To, Tf in poses:
        B1 = To(B0[None])[0]
        Ac = np.array([T_rot('MOTOR__' + base, a)(A0[None])[0] for a in alphas])
        err = np.abs(np.linalg.norm(Ac - B1, axis=1) - L)
        cand = np.flatnonzero(err < max(err.min() * 1.5, 1e-4) + 0.002)
        # pick the branch closest to the previous crank angle
        k = cand[np.argmin(np.abs(np.angle(np.exp(1j * (alphas[cand] - prev)))))]; a = alphas[k]; prev = a
        maxres = max(maxres, err[k]); arange.append(np.degrees(a))
        A1 = Ac[k]; Tl = rigid_from_pins(A0, B0, A1, B1); Tc = T_rot('MOTOR__' + base, a)
        for g, T in ((lg, Tl), (cg, Tc)):
            for occ, P in groups_pts.get(g, []):
                d = mind(Tf(T(P)))
                for mk, dv in d.items(): res.append((dv, mk, occ, g, label + f' (crank {np.degrees(a):+.0f})'))
    info[base] = dict(link_len_mm=round(10 * L, 2), crank_range_deg=(round(min(arange), 1), round(max(arange), 1)), max_len_residual_mm=round(10 * maxres, 3))
    print(base, info[base])
out = {}
print('=== links + cranks (exact four-bar over the output range) ===')
for mk in mine:
    c = sorted([r for r in res if r[1] == mk])[:2]
    out[mk] = [(round(10 * r[0], 2), r[2], r[4]) for r in c]
    print(f'{mk:50s}', [(f'{10 * r[0]:.1f} mm', r[2], r[4]) for r in c])
json.dump(dict(info=info, closest=out), open('linkage_report.json', 'w'), indent=1)
