"""Figure: MuJoCo blush colour (Samhita, mapped into CAD) vs CAD heater / inlay footprints, before and after
the 2026-12-08 re-placement, in each cheek's blush tangent frame (u along the cheekbone, v up). Uses the
same inputs and raster as final_alignment.py."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation

HERE = Path(__file__).resolve().parent
src = (HERE / 'final_alignment.py').read_text().split('report = {}')[0]
exec(src)
R_ = json.load(open(HERE / 'final_alignment.json'))

fig, axs = plt.subplots(1, 2, figsize=(12, 5.6))
for ax, (side, ss) in zip(axs, (('R', 'r'), ('L', 'l'))):          # robot's right cheek on the viewer's left
    fr = T[side]['frame']; c, a, b = (np.array(fr[k]) for k in ('c', 'a', 'b'))
    D = np.load(HERE / f'blush_cad_{side}.npz'); X, alpha = D['Xraw'], D['alpha']
    uv = 10 * np.stack([(X - c) @ a, (X - c) @ b], 1)                       # mm
    sgn = -np.sign(a[0])                                                    # viewer's right = robot's left (-X), as seen from the front
    m = np.linalg.norm(uv, axis=1) < 40
    tri = Triangulation(sgn * uv[m, 0], uv[m, 1])
    tc = ax.tricontourf(tri, alpha[m], levels=np.linspace(0.02, 1, 12), cmap='RdPu')
    for tag, srcm, hk, ik, col in (('before', before, f'{side}_HEATER_pad', f'{side}_TC_inlay', '#6b6b6b'),
                                   ('after', after, f'CHEEK_THERMO_{side}:1|HEATER_pad', f'CHEEK_THERMO_{side}:1|TC_inlay', '#1f1f1f')):
        for key, ls in ((hk, '-'), (ik, ':')):
            Rr = raster(srcm[key], c, a, b)
            ax.contour(sgn * 10 * Rr['gx'], 10 * Rr['gy'], Rr['occ'].T.astype(float), levels=[0.5],
                       colors=col, linewidths=2.2 if tag == 'after' else 1.3, linestyles=ls)
    zl = 10 * (T[side]['sim_lid_guard_z_cm'] - c[2]) / b[2]
    ax.axhline(zl, color='#257de0', lw=1, ls='--')
    ax.text(-30, zl + 0.6, 'sim eyelid colour cutoff (approx.)', color='#257de0', fontsize=8)
    r = R_[side]['after']; r0 = R_[side]['before']
    ax.set_title(f"Robot's {'right' if side == 'R' else 'left'} cheek (CAD {side})\nblush colour over heater "
                 f"{r0['colour_over_heater_pct']:.0f} % → {r['colour_over_heater_pct']:.1f} %, "
                 f"IoU {r0['IoU_heater_vs_equal_area_sim_region']:.2f} → {r['IoU_heater_vs_equal_area_sim_region']:.2f}",
                 fontsize=9.5, loc='left')
    ax.set_aspect('equal'); ax.set_xlim(-32, 32); ax.set_ylim(-34, 20)
    ax.set_xlabel('mm along the cheekbone (as seen from the front)'); ax.set_ylabel('mm up the cheek')
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
from matplotlib.lines import Line2D
h = [Line2D([], [], color='#1f1f1f', lw=2.2), Line2D([], [], color='#1f1f1f', lw=2.2, ls=':'),
     Line2D([], [], color='#6b6b6b', lw=1.3), Line2D([], [], color='#6b6b6b', lw=1.3, ls=':')]
fig.legend(h, ['heater, now (top trimmed)', 'TC inlay, now', 'heater, 2026-12-07', 'TC inlay, 2026-12-07'],
           loc='lower center', ncol=4, frameon=False, fontsize=9)
cax = fig.add_axes([0.9, 0.25, 0.015, 0.55]); cb = fig.colorbar(tc, cax=cax, ticks=[0.02, 0.25, 0.5, 0.75, 1.0]); cb.set_label('MuJoCo blush colour (alpha)')
fig.suptitle('VERA cheek blush: CAD heater/inlay vs MuJoCo blush on Samhita\'s face (registered, CAD scale)', x=0.02, ha='left', fontsize=11)
fig.subplots_adjust(bottom=0.16, top=0.84, wspace=0.18, left=0.06, right=0.87)
fig.savefig(HERE / 'cad_vs_sim_blush.png', dpi=150)
print('saved')
