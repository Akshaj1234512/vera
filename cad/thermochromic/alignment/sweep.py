import json
import numpy as np
exec(open('target.py').read().split('out = {}')[0])
T = json.load(open(HERE/'target.json')); O = json.load(open(HERE/'options.json'))
rows = {}
for side, ss in (('L','l'),('R','r')):
    fr = T[side]['frame']; c, a, b, n = (np.array(fr[k]) for k in ('c','a','b','n'))
    step = np.array(O[side]['step']); su = step[:,0]; sv = np.nan_to_num(step[:,1], nan=3.0)
    D = np.load(HERE/f'blush_cad_{side}.npz'); X, alpha = D['Xraw'], D['alpha']
    va = vertex_area(X, ss); w = alpha*va; xa, xb = (X-c)@a, (X-c)@b
    vs = np.interp(xa, su, sv)
    for W in (2.0, 2.2):
        for Hh in (1.0, 1.1, 1.2, 1.3):
            for dv in (0.0, -0.1, -0.2, -0.3, -0.4):
                th = np.linspace(0, 2*np.pi, 720)
                eu, ev = W*np.cos(th), dv + Hh*np.sin(th)
                margin = float(10*np.min(np.interp(eu, su, sv) - ev))      # mm between heater edge and thin-wall step (>0 = clear)
                ins = ((xa/W)**2 + ((xb-dv)/Hh)**2) <= 1
                harea = np.pi*W*Hh
                order = np.argsort(-alpha); cum = np.cumsum(va[order]); thr = alpha[order][min(np.searchsorted(cum, harea), len(order)-1)]
                simreg = alpha >= thr
                iou = va[ins & simreg].sum()/va[ins | simreg].sum()
                rows.setdefault((W,Hh,dv), []).append((100*w[ins].sum()/w.sum(), iou, margin))
print(' W  x  H   shift | cover L/R %   IoU L/R     wall margin L/R mm | area cm2')
for (W,Hh,dv), v in rows.items():
    (cl, il, ml), (cr, ir, mr) = v
    flag = '  <- clear' if min(ml, mr) >= 1.0 else ''
    print(f'{20*W:3.0f} x {20*Hh:3.0f} {10*dv:+4.0f}mm | {cl:5.1f} {cr:5.1f}  {il:.3f} {ir:.3f}   {ml:+5.1f} {mr:+5.1f}   | {np.pi*W*Hh:4.2f}{flag}')
