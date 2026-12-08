import json
import numpy as np
exec(open('target.py').read().split('out = {}')[0])
T = json.load(open(HERE/'target.json')); O = json.load(open(HERE/'options.json'))
res = {}
for side, ss in (('L','l'),('R','r')):
    fr = T[side]['frame']; c, a, b, n = (np.array(fr[k]) for k in ('c','a','b','n'))
    step = np.array(O[side]['step']); su = step[:,0]; sv = np.nan_to_num(step[:,1], nan=3.0)
    D = np.load(HERE/f'blush_cad_{side}.npz'); X, alpha = D['Xraw'], D['alpha']
    va = vertex_area(X, ss); w = alpha*va; xa, xb = (X-c)@a, (X-c)@b
    vs = np.interp(xa, su, sv)
    g = np.mgrid[-3:3:0.01, -2:2:0.01].reshape(2,-1).T
    for (W,Hh,dv,mg) in [(2.0,1.3,0,0.1),(2.2,1.3,0,0.1),(2.2,1.3,-0.1,0.1),(2.2,1.4,-0.2,0.1),(2.4,1.4,-0.2,0.1),(2.2,1.3,0,0.05)]:
        ins = (((xa/W)**2 + ((xb-dv)/Hh)**2) <= 1) & (xb <= vs - mg)
        gi = (((g[:,0]/W)**2 + ((g[:,1]-dv)/Hh)**2) <= 1) & (g[:,1] <= np.interp(g[:,0], su, sv) - mg)
        area = gi.sum()*1e-4
        order = np.argsort(-alpha); cum = np.cumsum(va[order]); thr = alpha[order][min(np.searchsorted(cum, va[ins].sum()), len(order)-1)]
        simreg = alpha >= thr
        iou = va[ins & simreg].sum()/va[ins | simreg].sum()
        ctr = g[gi].mean(0)
        res.setdefault((W,Hh,dv,mg), []).append((100*w[ins].sum()/w.sum(), iou, area, ctr))
for k, v in res.items():
    W,Hh,dv,mg = k
    print(f'{20*W:.0f}x{20*Hh:.0f} shift {10*dv:+.0f} trim step-{10*mg:.1f}mm: cover {v[0][0]:.1f}/{v[1][0]:.1f} %  IoU {v[0][1]:.3f}/{v[1][1]:.3f}  planar area {v[0][2]:.2f}/{v[1][2]:.2f} cm2  centroid(mm) {np.round(10*v[0][3],1)} / {np.round(10*v[1][3],1)}')
