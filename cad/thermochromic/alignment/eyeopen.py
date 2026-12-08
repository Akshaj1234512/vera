"""Ray-cast P01 from the front to map the eye opening and the skin thickness around the new heater sites."""
import json, sys
from pathlib import Path
import numpy as np
sys.argv=['x']; exec(open('target.py').read().split('out = {}')[0])   # reuse helpers (no side effects before 'out = {}')
T = json.load(open(HERE/'target.json'))
res = {}
for side in 'LR':
    fr = T[side]['frame']; c, a, b, n, eye = (np.array(fr[k]) for k in ('c','a','b','n','eye'))
    # eye opening: rays along -n through a grid in the (a,b) plane around the eye; no hit with a front-facing tri = opening
    opening = []
    for zz in np.arange(eye[2]-2.0, eye[2]+0.01, 0.05):
        for xx in np.arange(eye[0]-1.8, eye[0]+1.81, 0.1):
            o = np.array([xx, eye[1]+3.0, zz]); h = ray_hits(o, np.array([0,-1.0,0]), 4.5)
            front = [t_ for t_, dn in h if dn < 0]
            if not front or (o[1]-front[0]) < eye[1]-1.2: opening.append((xx, zz))
    op = np.array(opening)
    # lowest opening z per x column, in the eye neighbourhood
    low = {}
    for xx, zz in op:
        if abs(xx-eye[0]) < 1.6: low[round(xx,2)] = min(low.get(round(xx,2), 99), zz)
    lowpts = np.array(sorted(low.items()))
    # 3D points of the lower edge: front-surface hit just below the lowest opening z
    edge = []
    for xx, zz in lowpts:
        o = np.array([xx, eye[1]+3.0, zz-0.05]); h = ray_hits(o, np.array([0,-1.0,0]), 4.5)
        front = [t_ for t_, dn in h if dn < 0]
        if front: edge.append(o + front[0]*np.array([0,-1.0,0]))
    edge = np.array(edge)
    # thickness map over inlay footprint
    th = []
    for u_ in np.linspace(-1, 1, 11):
        for v_ in np.linspace(-1, 1, 9):
            if u_**2+v_**2 > 1: continue
            p = c + 2.5*u_*a + 1.8*v_*b + 0.3*n; h = ray_hits(p, -n, 2.0)
            if len(h) >= 2: th.append((u_, v_, 10*(h[1][0]-h[0][0]), *(p - 0.3*n)))
    th = np.array(th)
    res[side] = dict(edge=edge.tolist(), th=th.tolist())
    print(side, 'eye-opening lower edge: min z %.2f at x %.2f; z range %.2f..%.2f (eye z %.2f)' % (edge[:,2].min(), edge[edge[:,2].argmin(),0], edge[:,2].min(), edge[:,2].max(), eye[2]))
    print('  thickness (mm) grid: u along long axis (+ = medial/forward), v up')
    for v_ in np.linspace(1, -1, 9):
        row = th[np.isclose(th[:,1], v_)]
        print('   v=%+.2f ' % v_ + ' '.join('%4.1f' % r[2] for r in row))
json.dump(res, open(HERE/'eyeopen.json','w'))
