"""1D transient heat conduction through the VERA cheek layer stack.

Stack (outside -> in):
    0.5 mm thermochromic (TC) silicone   | pigment; its outer face is the visible skin surface
    0.3 mm heater layer                  | uniform volumetric heat source P / (A * 0.3 mm)
    2.5 mm insulating silicone           | rest of the skin
All layers: k = 0.2 W/m K, rho = 1100 kg/m3, c = 1300 J/kg K (heater layer assumed silicone-like).

Boundaries:
    outside: natural convection to 25 C air, h_out = 10 W/m2 K
    inside : the skin's inner face looks into the ~15-25 mm air gap of the head; modelled as
             convection to 35 C head-interior air, h_in = 10 W/m2 K (a fixed 35 C wall is run as a
             sensitivity case).

Method: cell-centred finite volumes, implicit (backward) Euler, 0.025 mm cells; dt = 1 ms for the
first 45 s, 20 ms for the slow cool-down out to 400 s.
Start: steady state with the heater off.

Protocols
    constant power P (3.3, 4.95, 7.4, 9.9 W = 0.49-1.46 W/cm2): on until the pigment top reaches 45 C, then off.
        Reported: time to 38 C and 45 C, peak surface (overshoot after switch-off), peak heater
        temperature, cool-down time after switch-off to below each pigment's recolor point
        (threshold - 5 C hysteresis: 38 -> 33 C, 45 -> 40 C), the switch-off temperature that would
        keep the peak at 45 C, and the steady-state surface temperature if never switched off.
    overdrive-then-hold: 9.9 W until the pigment top reaches 42.0 C, then a PI controller holds the
        surface at 43.5 C (inside the ~42-45 C pigment band; power clamped 0-9.9 W) for 5 s or 30 s,
        then off. Reported: hold power and the fade time from power-off to below 40 C. The
        controller is given the surface temperature directly (idealised; on the robot it is
        estimated from the thermistor under the heater).

Heater area: 6.76 cm2, the as-built left heater (40 x 26 mm ellipse with its top trimmed, 2026-12-08;
right 6.69 cm2). The model is 1D, so results depend only on power per area: the powers and PI gains
are the 2026-12-07 values (12 W on 8.2 cm2, kp 2.0, ki 1.5) scaled by 6.76 / 8.2, which keeps the
same W/cm2 and gives the same temperatures and times.

Run:  python3 cheek_stack_model.py   -> writes cheek_stack_curves.png and cheek_stack_results.md
"""
from pathlib import Path

import numpy as np
from scipy.linalg import lu_factor, lu_solve

# ---------------- parameters ----------------
K, RHO, C = 0.2, 1100.0, 1300.0
L_TC, L_HEAT, L_INS = 0.5e-3, 0.3e-3, 2.5e-3
AREA = 6.76e-4                     # m2 (6.76 cm2 trimmed heater, left; right 6.69 cm2)
AREA_OLD = 8.2e-4                  # m2, untrimmed 40 x 26 mm ellipse (2026-12-07 model)
POWERS = (3.3, 4.95, 7.4, 9.9)     # W: 4 / 6 / 9 / 12 W on 8.2 cm2 at the same W/cm2
P_MAX = 9.9                        # W, overdrive (1.46 W/cm2)
H_OUT, T_AIR = 10.0, 25.0
H_IN, T_IN = 10.0, 35.0
DX = 0.025e-3
DT = 1e-3            # s, used for t < T_FINE
DT_COARSE = 2e-2     # s, slow cool-down after that
T_FINE = 45.0        # s (covers the heat-up, switch-off overshoot and the whole 30 s hold)
T_END = 400.0        # s, long enough for the slow full cool-down
T_MILD, T_STRONG, HYST = 38.0, 45.0, 5.0
OD_SWITCH, OD_SETPOINT, OD_HOLDS = 42.0, 43.5, (5.0, 30.0)   # overdrive cut, hold setpoint (C), hold times (s)
OUT = Path(__file__).resolve().parent

N_TC, N_H, N_INS = round(L_TC / DX), round(L_HEAT / DX), round(L_INS / DX)
N = N_TC + N_H + N_INS
HEAT = np.zeros(N)
HEAT[N_TC:N_TC + N_H] = 1.0 / (AREA * L_HEAT)   # W/m3 per W of heater power


def build(h_in, dirichlet_in=False, dt=None):
    """Return LU of the implicit system matrix and boundary vectors for a given inner boundary."""
    cap = RHO * C * DX / (dt or DT)
    g = K / DX                                    # conductance between cell centres
    g_out = 1.0 / (DX / 2 / K + 1.0 / H_OUT)      # centre of cell 0 -> outside air
    g_in = (K / (DX / 2)) if dirichlet_in else 1.0 / (DX / 2 / K + 1.0 / h_in)
    A = np.zeros((N, N))
    for i in range(N):
        A[i, i] = cap
        if i > 0:
            A[i, i] += g; A[i, i - 1] = -g
        if i < N - 1:
            A[i, i] += g; A[i, i + 1] = -g
    A[0, 0] += g_out
    A[-1, -1] += g_in
    b_bc = np.zeros(N)
    b_bc[0] = g_out * T_AIR
    b_bc[-1] = g_in * T_IN
    return lu_factor(A), b_bc, cap, g_out


def surface_temp(T, g_out):
    """Outer face temperature from the first cell (flux continuity)."""
    gs = K / (DX / 2)
    return (gs * T[0] + H_OUT * T_AIR) / (gs + H_OUT)


def steady(power, h_in=H_IN, dirichlet_in=False):
    g = K / DX
    g_out = 1.0 / (DX / 2 / K + 1.0 / H_OUT)
    g_in = (K / (DX / 2)) if dirichlet_in else 1.0 / (DX / 2 / K + 1.0 / h_in)
    A = np.zeros((N, N)); b = HEAT * power * DX
    for i in range(N):
        if i > 0:
            A[i, i] += g; A[i, i - 1] = -g
        if i < N - 1:
            A[i, i] += g; A[i, i + 1] = -g
    A[0, 0] += g_out; b[0] += g_out * T_AIR
    A[-1, -1] += g_in; b[-1] += g_in * T_IN
    return np.linalg.solve(A, b)


def simulate(power_fn, t_end, h_in=H_IN, dirichlet_in=False):
    """power_fn(t, Ts, state) -> W. Returns arrays t, surface T, heater max T, power.
    Steps of DT for the first T_FINE seconds (switching transients), DT_COARSE after (slow cool-down)."""
    fine = build(h_in, dirichlet_in, DT)
    coarse = build(h_in, dirichlet_in, DT_COARSE)
    T = steady(0.0, h_in, dirichlet_in)
    g_out = fine[3]
    ts, Ts, Th, Ps = [0.0], [surface_temp(T, g_out)], [T[N_TC:N_TC + N_H].max()], [0.0]
    state = {}
    t = 0.0
    while t < t_end - 1e-12:
        lu, b_bc, cap, _ = fine if t < T_FINE else coarse
        dt = DT if t < T_FINE else DT_COARSE
        t += dt
        p = power_fn(t, Ts[-1], state)
        T = lu_solve(lu, cap * T + b_bc + HEAT * p * DX)
        ts.append(t); Ts.append(surface_temp(T, g_out)); Th.append(T[N_TC:N_TC + N_H].max()); Ps.append(p)
    return np.array(ts), np.array(Ts), np.array(Th), np.array(Ps)


def first_cross(t, y, level, start=0.0, rising=True):
    m = (t >= start) & ((y >= level) if rising else (y < level))
    idx = np.argmax(m)
    return t[idx] if m.any() else np.nan


def constant_power_run(P, cutoff=T_STRONG, t_end=T_END, **kw):
    def fn(t, Ts, s):
        if s.get('off'):
            return 0.0
        if Ts >= cutoff:
            s['off'] = t
            return 0.0
        return P
    state_holder = {}

    def wrapped(t, Ts, s):
        p = fn(t, Ts, s)
        state_holder.update(s)
        return p
    t, Ts, Th, Ps = simulate(wrapped, t_end, **kw)
    return t, Ts, Th, Ps, state_holder.get('off', np.nan)


def cutoff_for_peak(P, target=T_STRONG, **kw):
    """Bisection on the switch-off surface temperature so the overshoot peak equals target."""
    lo, hi = 30.0, target
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        _, Ts, _, _, _ = constant_power_run(P, cutoff=mid, t_end=25.0, **kw)
        if Ts.max() > target:
            hi = mid
        else:
            lo = mid
    return lo


def overdrive_hold(p_max=P_MAX, switch=OD_SWITCH, setpoint=OD_SETPOINT, hold=30.0, t_end=T_END,
                   kp=2.0 * AREA / AREA_OLD, ki=1.5 * AREA / AREA_OLD):
    def fn(t, Ts, s):
        if 'hold_start' not in s:
            if Ts < switch:
                return p_max
            s['hold_start'] = t; s['i'] = 0.0
        if t - s['hold_start'] > hold:
            s.setdefault('off', t)
            return 0.0
        e = setpoint - Ts
        s['i'] += e * DT
        p = kp * e + ki * s['i']
        if p > p_max or p < 0:                     # anti-windup: undo integration when saturated
            s['i'] -= e * DT
        return float(min(max(p, 0.0), p_max))
    holder = {}

    def wrapped(t, Ts, s):
        p = fn(t, Ts, s)
        holder.update(s)
        return p
    t, Ts, Th, Ps = simulate(wrapped, t_end)
    return t, Ts, Th, Ps, holder


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    base = steady(0.0)
    lu, b_bc, cap, g_out = build(H_IN)
    T0 = surface_temp(base, g_out)
    rows, curves = [], {}
    for P in POWERS:
        t, Ts, Th, Ps, t_off = constant_power_run(P)
        i_pk = np.argmax(Ts)
        rows.append(dict(
            P=P, q=P / AREA / 1e4,
            t38=first_cross(t, Ts, T_MILD), t45=first_cross(t, Ts, T_STRONG), t_off=t_off,
            peak=Ts.max(), t_peak_after_off=t[i_pk] - t_off, heater_peak=Th.max(),
            cool40=first_cross(t, Ts, T_STRONG - HYST, start=t[i_pk], rising=False) - t_off,
            cool33=first_cross(t, Ts, T_MILD - HYST, start=t[i_pk], rising=False) - t_off,
            cut_for_45=cutoff_for_peak(P),
            ss=surface_temp(steady(P), g_out), ss_heater=steady(P)[N_TC:N_TC + N_H].max(),
        ))
        curves[f'{P:g} W'] = (t, Ts, Ps)

    ods = []
    for hold in OD_HOLDS:
        t, Ts, Th, Ps, st = overdrive_hold(hold=hold)
        hs, off = st['hold_start'], st['off']
        m_all = (t > hs) & (t <= off)
        m_late = (t >= off - min(5.0, hold) / 2) & (t <= off)   # last half of a 5 s hold / last 2.5 s
        ods.append(dict(
            hold=hold, t38=first_cross(t, Ts, T_MILD), t_switch=hs, peak=Ts.max(), heater_peak=Th.max(),
            p_hold=Ps[m_all].mean(), p_end=Ps[m_late].mean(),
            hold_T=(Ts[m_all].min(), Ts[m_all].max()),
            t45=first_cross(t, Ts, T_STRONG),
            cool40=first_cross(t, Ts, 40.0, start=off, rising=False) - off,
            cool33=first_cross(t, Ts, T_MILD - HYST, start=off, rising=False) - off))
        curves[f'{P_MAX:g} W overdrive, hold {OD_SETPOINT:g} °C for {hold:g} s'] = (t, Ts, Ps)

    # sensitivity: fixed 35 C inner wall (worst case for losing heat inward)
    sens = {}
    for P in (POWERS[1], POWERS[3]):
        tt, TT, _, _, _ = constant_power_run(P, dirichlet_in=True)
        sens[P] = (first_cross(tt, TT, T_MILD), first_cross(tt, TT, T_STRONG), TT.max())

    # ---------------- table ----------------
    f = lambda x, d=2: '—' if np.isnan(x) else f'{x:.{d}f}'
    lines = [
        '# Cheek stack transient model — results',
        '',
        f'Heater area {AREA * 1e4:.2f} cm² (trimmed 40 × 26 mm ellipse, left cheek; right 6.69 cm²).',
        f'Baseline surface temperature, heater off (steady state): **{T0:.1f} °C**.',
        'Protocol: constant power until the pigment top reaches 45 °C, then power off.',
        '',
        '| Heater power | Flux (W/cm²) | t to 38 °C (s) | t to 45 °C (s) | Peak surface (°C) | Peak after off (s) | Peak heater (°C) | Cool to < 40 °C (s) | Cool to < 33 °C (s) | Switch-off temp for 45 °C peak | Steady state if never off: surface / heater (°C) |',
        '|---|---|---|---|---|---|---|---|---|---|---|',
    ]
    for r in rows:
        lines.append(f"| {r['P']:g} W | {r['q']:.2f} | {f(r['t38'])} | {f(r['t45'])} | {f(r['peak'],1)} | "
                     f"{f(r['t_peak_after_off'])} | {f(r['heater_peak'],1)} | {f(r['cool40'],1)} | {f(r['cool33'],1)} | "
                     f"{f(r['cut_for_45'],1)} °C | {r['ss']:.0f} / {r['ss_heater']:.0f} |")
    lines += [
        '',
        f'**Overdrive-then-hold** ({P_MAX:g} W until the surface reaches {OD_SWITCH:g} °C, PI hold at '
        f'{OD_SETPOINT:g} °C, then off):',
        '',
        '| Hold time | t to 38 °C (s) | t to cut temp, switch to hold (s) | Surface during hold (°C) | Peak surface (°C) | Peak heater (°C) | Mean hold power (W) | Hold power at end of hold (W) | Reaches 45 °C? | Fade to < 40 °C after off (s) | Cool to < 33 °C after off (s) |',
        '|---|---|---|---|---|---|---|---|---|---|---|',
    ]
    for od in ods:
        reach45 = 'no' if np.isnan(od['t45']) else f"yes, at {od['t45']:.2f} s"
        lines.append(f"| {od['hold']:g} s | {f(od['t38'])} | {f(od['t_switch'])} | "
                     f"{od['hold_T'][0]:.1f}–{od['hold_T'][1]:.1f} | {f(od['peak'],1)} | {f(od['heater_peak'],1)} | "
                     f"{f(od['p_hold'])} | {f(od['p_end'])} | {reach45} | {f(od['cool40'],1)} | {f(od['cool33'],1)} |")
    lines += [
        '',
        '"Hold power at end of hold" = mean power over the last 2.5 s of the hold. For the 30 s hold this '
        'is the settled holding power (still drifting down slowly as the skin warms). The 5 s hold never '
        f'settles: after the {OD_SWITCH:g} °C cut the surface overshoots to {ods[0]["peak"]:.1f} °C, the '
        'controller sits at 0 W until the surface falls back below the setpoint (~2.5 s), and the end of '
        'the hold is the recovery from that undershoot. The mean over the whole hold includes this settling.',
        '',
        'Sensitivity, inner face held at 35 °C instead of convection to 35 °C air:',
        '',
        '| Power | t to 38 °C (s) | t to 45 °C (s) | Peak surface (°C) |',
        '|---|---|---|---|',
    ]
    for P, (a, b, c) in sens.items():
        lines.append(f'| {P:g} W | {f(a)} | {f(b)} | {f(c,1)} |')
    lines += ['', 'Model: 1D, uniform silicone properties, no lateral spreading, no contact resistance, '
              'no radiation beyond h_out = 10 W/m²K. See cheek_stack_model.py for details.']
    (OUT / 'cheek_stack_results.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))

    # ---------------- plot ----------------
    colors = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']   # reference categorical slots 1-5
    ink, ink2, grid = '#1f1f1f', '#6b6b6b', '#e6e6e6'
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': ink2, 'axes.labelcolor': ink,
                         'xtick.color': ink2, 'ytick.color': ink2})
    fig, (ax, axp, axl) = plt.subplots(3, 1, figsize=(10, 10),
                                       gridspec_kw={'height_ratios': [3, 1.2, 2], 'hspace': 0.35})
    t_max = 40.0
    # the two overdrive cases are one protocol: same colour (slot 5), dashed = 5 s hold, solid = 30 s hold
    styles = [(colors[0], '-'), (colors[1], '-'), (colors[2], '-'), (colors[3], '-'), (colors[4], '--'), (colors[4], '-')]
    for (name, (t, Ts, Ps)), (col, ls) in zip(curves.items(), styles):
        m = t <= t_max
        ax.plot(t[m], Ts[m], color=col, lw=2, ls=ls, label=name)
        axp.plot(t[m], Ps[m], color=col, lw=2, ls=ls, label=name)
        axl.plot(t, Ts, color=col, lw=2, ls=ls, label=name)
        if 'overdrive' in name:
            off = t[np.nonzero(Ps > 0)[0][-1]]
            ax.annotate(f'hold {name.split()[-2]} s', (off, np.interp(off, t, Ts)), xytext=(4, 6),
                        textcoords='offset points', fontsize=8.5, color=ink)
        else:
            i = np.argmax(Ts)
            ax.annotate(name, (t[i], Ts[i]), xytext=(4, 4), textcoords='offset points', fontsize=8.5, color=ink)
    for a, xr in ((ax, t_max), (axl, T_END)):
        for lvl, txt in ((T_STRONG, '45 °C strong threshold / surface limit'), (T_MILD, '38 °C mild threshold'),
                         (T_STRONG - HYST, '40 °C strong recolors'), (T_MILD - HYST, '33 °C mild recolors')):
            a.axhline(lvl, color=ink2, lw=0.8, ls='--' if lvl in (T_STRONG, T_MILD) else ':')
            a.text(xr, lvl + 0.25, txt, ha='right', va='bottom', fontsize=8, color=ink2)
    ax.set_ylabel('Skin surface (pigment top), °C')
    ax.set_title(f'VERA cheek stack, 1D transient model: heat until 45 °C then off; overdrive cuts at '
                 f'{OD_SWITCH:g} °C, holds {OD_SETPOINT:g} °C',
                 loc='left', fontsize=11, color=ink)
    ax.legend(loc='lower right', frameon=False, fontsize=8.5)
    axp.set_ylabel('Heater power, W'); axp.set_xlabel('Time, s (first 40 s)'); axp.set_ylim(-0.5, P_MAX + 1)
    axl.set_ylabel('Skin surface, °C'); axl.set_xlabel('Time, s (full cool-down)')
    axl.set_title('Cool-down: the whole 3.3 mm skin has warmed and loses heat slowly (time constant ~4 min)',
                  loc='left', fontsize=10, color=ink)
    for a in (ax, axp):
        a.set_xlim(0, t_max)
    axl.set_xlim(0, T_END)
    for a in (ax, axp, axl):
        a.grid(color=grid, lw=0.6)
        a.spines['top'].set_visible(False); a.spines['right'].set_visible(False)
    fig.savefig(OUT / 'cheek_stack_curves.png', dpi=150, bbox_inches='tight')
    print('saved', OUT / 'cheek_stack_curves.png')


if __name__ == '__main__':
    main()
