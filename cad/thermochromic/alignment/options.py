import json, sys
from pathlib import Path
import numpy as np
exec(open('target.py').read().split('out = {}')[0])
T = json.load(open(HERE/'target.json')); EO = json.load(open(HERE/'eyeopen.json'))
res = {}
for side, ss in (('L','l'),('R','r')):
    fr = T[side]['frame']; c, a, b, n, eye = (np.array(fr[k]) for k in ('c','a','b','n','eye'))
    # step contour: for u in [-2.6, 2.6] cm, smallest v>0 where thickness < 2.5 mm
    step = []
    for u in np.arange(-2.6, 2.61, 0.2):
        vstep = None
        for v in np.arange(0.0, 2.2, 0.05):
            p = c + u*a + v*b + 0.4*n; h = ray_hits(p, -n, 2.0)
            if len(h) < 2: continue
            if 10*(h[1][0]-h[0][0]) < 2.5: vstep = v; break
        step.append((u, vstep))
    step = np.array([(u, v if v is not None else np.nan) for u, v in step])
    edge = np.array(EO[side]['edge']); eu, ev = (edge-c)@a, (edge-c)@b
    D = np.load(HERE/f'blush_cad_{side}.npz'); X, alpha = D['Xraw'], D['alpha']
    va = vertex_area(X, ss); w = alpha*va; xa, xb = (X-c)@a, (X-c)@b
    vs = np.interp(xa, step[:,0], np.nan_to_num(step[:,1], nan=9))
    print(f'== {side}: thickness<2.5mm step, v (mm above heater centre) vs u (mm along long axis, + = medial):')
    print('   ' + ' '.join(f'{10*u:+.0f}:{10*v:.1f}' for u, v in step))
    print('   eye-opening lower edge, v (mm) vs u:', ' '.join(f'{10*u:+.0f}:{10*v:.1f}' for u, v in sorted(zip(eu, ev)) if abs(u) < 2.6))
    print(f'   sim colour above the step: {100*w[xb > vs].sum()/w.sum():.1f} %')
    harea = np.pi*2.0*1.3
    order = np.argsort(-alpha); cum = np.cumsum(va[order]); thr = alpha[order][np.searchsorted(cum, harea)]; simreg = alpha >= thr
    opts = {}
    def score(name, inside):
        area = va[inside].sum()*0  # placeholder
        inter = va[inside & simreg].sum(); uni = va[inside | simreg].sum()
        opts[name] = dict(colour_in_pct=round(100*w[inside].sum()/w.sum(),1), IoU=round(inter/uni,3),
                          in_thin_skin_area_cm2=round(float(va[inside & (xb > vs)].sum()),2), area_cm2=round(float(va[inside].sum()),2))
    ell = lambda ra, rb, dv=0.0, du=0.0: ((xa-du)/ra)**2 + ((xb-dv)/rb)**2 <= 1
    score('A_40x26_at_sim_pose', ell(2.0,1.3))
    score('B_40x26_trimmed_at_step-1mm', ell(2.0,1.3) & (xb <= vs-0.1))
    score('C_40x22_down2mm', ell(2.0,1.1,-0.2))
    score('D_44x22_down2mm', ell(2.2,1.1,-0.2))
    score('E_42x24_down1.5mm_trim', ell(2.1,1.2,-0.15) & (xb <= vs-0.1))
    score('OLD_cad_heater', np.zeros(len(X),bool))
    for k_, v_ in opts.items(): print('  ', k_, v_)
    res[side] = dict(step=step.tolist(), opts=opts)
json.dump(res, open(HERE/'options.json','w'), indent=1)
