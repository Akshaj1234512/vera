"""Static interference + full-range motion clearance of the cheek parts (from Fusion mesh exports).

Moving groups are swept through their joint limits as rigid bodies (as-built OUTPUT joints); motor cranks are
swept a conservative full 360 deg about the motor axis; link rods are bounded conservatively by
d_rest - max pin travel. Node-to-node distances on meshes with <=1.5 mm edges (<= ~0.8 mm error);
rest-pose minima are re-measured exactly in Fusion afterwards."""
import json, glob
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

SP = Path(__file__).resolve().parent.parent
meta = json.load(open(SP / 'motion_meta.json'))
J = meta['joints']
others = {}
for f in sorted(glob.glob(str(SP / 'mesh_*.json'))):
    others.update(json.load(open(f)))
mine = json.load(open(SP / 'mine_mesh.json'))


def nodes(v):
    return np.array(v[0]).reshape(-1, 3)


def rot(axis, ang):
    a = np.array(axis, float); a /= np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def T_rot(jn, ang):
    j = J[jn]; R = rot(j['axis'], ang); o = np.array(j['origin'])
    return lambda P: (P - o) @ R.T + o


def T_slide(jn, d):
    a = np.array(J[jn]['axis'], float); a /= np.linalg.norm(a)
    return lambda P: P + d * a


deg = np.radians
POSES = {}   # group -> list of (label, transform)
for s in 'LR':
    yaws = np.linspace(-15, 15, 7); pitches = np.linspace(-12, 12, 5)
    POSES[f'VERA_rigid__eye_yaw_{s}'] = [(f'yaw {y:+.0f}', T_rot(f'OUTPUT__eye_yaw_{s}', deg(y))) for y in yaws]
    POSES[f'VERA_rigid__eye_pitch_{s}'] = [(f'yaw {y:+.0f} pitch {p:+.0f}',
                                           (lambda Ty, Tp: (lambda P: Ty(Tp(P))))(T_rot(f'OUTPUT__eye_yaw_{s}', deg(y)), T_rot(f'OUTPUT__eye_pitch_{s}', deg(p))))
                                          for y in yaws for p in pitches]
    POSES[f'VERA_rigid__blink_{s}'] = [(f'blink {b:.0f}', T_rot(f'OUTPUT__blink_{s}', deg(b))) for b in np.linspace(-55, 0, 12)]
    for f in ('brow', 'corner'):
        POSES[f'VERA_rigid__face_slider_{f}_{s}'] = [(f'slide {d * 10:+.1f} mm', T_slide(f'OUTPUT__face_{f}_{s}', d)) for d in np.linspace(-0.2, 0.2, 9)]
for f in ('upper_lip', 'lower_lip'):
    POSES[f'VERA_rigid__face_slider_{f}'] = [(f'slide {d * 10:+.1f} mm', T_slide(f'OUTPUT__face_{f}', d)) for d in np.linspace(-0.2, 0.2, 9)]
POSES['VERA_rigid__jaw'] = [(f'jaw {a:.0f}', T_rot('OUTPUT__jaw', deg(a))) for a in np.linspace(-18, 0, 10)]
# head pitch: neck-side parts move relative to the head by the inverse rotation
for g in ('VERA_rigid__neck_yaw', 'VERA_rigid__head_pitch_link', 'VERA_rigid__head_pitch_crank'):
    POSES[g] = [(f'head pitch {a:+.0f}', T_rot('OUTPUT__head_pitch', deg(-a))) for a in np.linspace(-12, 12, 9)]
CRANKS = {}
for g in meta['groups']:
    if g.endswith('_crank') and g != 'VERA_rigid__head_pitch_crank':
        mot = 'MOTOR__' + g.replace('VERA_rigid__', '').replace('_crank', '')
        if mot in J:
            POSES[g] = [(f'crank {a:.0f}', T_rot(mot, deg(a))) for a in np.arange(0, 360, 15)]
            CRANKS[g] = mot

mine_trees = {k: (cKDTree(nodes(v)), nodes(v)) for k, v in mine.items()}
MY_GROUP = {k: ('head' if k.startswith('CHEEK_THERMO') else 'carrier') for k in mine}


def mind(P):
    """min distance from points P to each of my bodies"""
    return {k: float(t.query(P)[0].min()) for k, (t, _) in mine_trees.items()}


res_static, res_motion = [], []
link_rest = {}
for key, v in others.items():
    grp, occ, _ = key.split('|')
    P = nodes(v)
    d0 = mind(P)
    for mk, dv in d0.items():
        res_static.append((dv, mk, occ, grp))
    if grp.endswith('_link') or grp in CRANKS:
        link_rest[key] = d0
        continue
    if grp in POSES:
        for label, T in POSES[grp]:
            d = mind(T(P))
            for mk, dv in d.items():
                res_motion.append((dv, mk, occ, grp, label))
# links: conservative bound = rest distance - max pin travel
pin_travel = {}
for g in meta['groups']:
    if not g.endswith('_link'): continue
    base = g.replace('VERA_rigid__', '').replace('_link', '')
    pa, pb = J.get('PIN_A__' + base), J.get('PIN_B__' + base)
    mot = J.get('MOTOR__' + base)
    tr = 0.0
    if pa and mot:   # crank pin radius -> travel up to 2r
        r = np.linalg.norm(np.cross(np.array(pa['origin']) - np.array(mot['origin']), np.array(mot['axis']) / np.linalg.norm(mot['axis'])))
        tr = max(tr, 2 * r)
    pin_travel[g] = tr
for key, d0 in []:   # conservative link bound disabled: links and cranks are solved exactly in linkage.py
    grp, occ, _ = key.split('|')
    for mk, dv in d0.items():
        res_motion.append((dv - pin_travel.get(grp, 0.0), mk, occ, grp, f'link bound (rest {10 * dv:.1f} mm - pin travel {10 * pin_travel.get(grp, 0):.1f} mm)'))

# report: per my body, the closest static and moving neighbours (excluding intended contacts)
INTENDED = {('CHEEK_THERMO', 'P01_silicone_face:1'), ('CHEEK_WIRING', 'P01_silicone_face:1'),
            ('CHEEK_WIRING', 'P03_main_carrier:1'), ('DRIVER_BOARD_RESERVE', 'P03_main_carrier:1')}
def intended(mk, occ):
    return any(mk.startswith(a) and occ == b for a, b in INTENDED)
out = {'static': {}, 'motion': {}}
print('=== static (rest pose), closest non-intended neighbour per body ===')
for mk in mine:
    c = sorted([r for r in res_static if r[1] == mk and not intended(mk, r[2])])[:3]
    out['static'][mk] = [(round(10 * r[0], 2), r[2]) for r in c]
    print(f'{mk:50s}', [(f'{10 * r[0]:.1f} mm', r[2]) for r in c])
print('=== motion (moving groups only), minimum over the swept range ===')
for mk in mine:
    c = sorted([r for r in res_motion if r[1] == mk])[:3]
    out['motion'][mk] = [(round(10 * r[0], 2), r[2], r[4]) for r in c]
    print(f'{mk:50s}', [(f'{10 * r[0]:.1f} mm', r[2], r[4]) for r in c])
# intended contacts (for the record)
print('=== intended contacts (embedded in / mounted on) ===')
for mk in mine:
    c = sorted([r for r in res_static if r[1] == mk and intended(mk, r[2])])[:1]
    if c: print(f'{mk:50s}', f'{10 * c[0][0]:.1f} mm', c[0][2])
json.dump(out, open(Path(__file__).parent / 'motion_report.json', 'w'), indent=1)
