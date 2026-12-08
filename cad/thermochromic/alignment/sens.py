import json
import numpy as np
from scipy.spatial import cKDTree
from io_utils import read_skn
from register import fit
from pathlib import Path
reg = np.load('reg.npz'); s, R, t, Pv = float(reg['s']), reg['R'], reg['t'], reg['Pv']
Vs = read_skn(Path.home()/'vera-repo/samhita_sim/human_head_skin.skn')[0]; tree = cKDTree(Vs)
b = json.load(open(Path.home()/'vera-repo/samhita_sim/thermochromic/assets/build_info.json'))
T = json.load(open('target.json'))
def centres(s_, R_, t_):
    return {k: ((np.array(ch['centre']) - t_) @ R_ / s_) for k, ch in zip('LR', b['cheeks'])}
base = centres(s, R, t)
for name, mask in [('mid-face (Z 8-16 cm, front half)', (Pv[:,2] > 8) & (Pv[:,2] < 16) & (Pv[:,1] > 2)),
                   ('cheeks+eyes only', (Pv[:,2] > 9) & (Pv[:,2] < 15.5) & (np.abs(Pv[:,0]) > 1.5) & (Pv[:,1] > 2))]:
    P = Pv[mask]; s2, R2, t2 = s, R, t
    for _ in range(40):
        d, j = tree.query(s2 * P @ R2.T + t2); k = d < np.percentile(d, 80); s2, R2, t2 = fit(P[k], Vs[j[k]])
    d, _ = tree.query(s2 * P @ R2.T + t2)
    c2 = centres(s2, R2, t2)
    print(f'{name}: n={mask.sum()} scale {100*s2:.4f} med {1e3*np.median(d):.2f} mm; centre shift vs global (mm) L {np.round(10*(c2["L"]-base["L"]),2)} R {np.round(10*(c2["R"]-base["R"]),2)}')
