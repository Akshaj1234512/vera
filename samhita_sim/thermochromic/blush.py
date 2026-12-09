"""Thermochromic cheek blush for the VERA MuJoCo head: thermal model -> cheek colour.

This is a VISUALIZATION of the team's preliminary thermal model
(cad/thermochromic/cheek_stack_model.py), not a validated physical simulation.

Pipeline, per cheek (left and right are fully independent):

    blush on/off + intensity
      -> heater controller   (12 W overdrive, then PI hold at the setpoint, 43.5 C at full intensity;
                              a look-ahead limit caps the power so the surface peak expected after
                              switching off stays <= 44.8 C, so the overdrive ends earlier when the
                              cheek is still warm and repeated blushes never pass 45 C)
      -> 1D cheek-stack thermal model (same stack, materials and boundaries as
                              cheek_stack_model.py; numpy port, coarser grid, see `CheekStack`)
      -> surface temperature
      -> visible blush fraction  (smoothstep over VIS_BAND = 38.5 .. 43.5 C)
      -> alpha of the cheek's material (`blush_l` / `blush_r` in robotic_head_rig_thermochromic.xml, via model.mat_rgba)

Timing this gives at full intensity (checked by `blush_demo.py --headless`):
    activation -> visible blush starts ~1.8 s, full (90 %) blush ~2.2 s       (target ~2 s)
    switch-off after a short blush (3-5 s from activation) -> back to skin colour
    in ~6-7 s (5.9 s after 5 s, 7.3 s after 3 s: a 3 s blush ends at the overshoot peak)
    (target ~6 s). Long holds fade more slowly (~9.5 s after 8 s), as the model predicts.
These follow from the model's own numbers: 38 C at 1.56 s, cut at 2.11 s, and surface
below 40 C 6.1 s after power-off following a 5 s hold.

About VIS_BAND: the spec's pigment clears at ~42-45 C. With no hysteresis that band would
fade in under 1 s after power-off, and the model has no colour model of its own. The visible
band here therefore runs from just above the model's "mild" 38 C threshold up to the 43.5 C
hold setpoint. That is a visualization choice that reproduces the ~2 s / ~6 s behaviour from
the thermal results (38.5 C was picked from 38.0-39.5 C so a 3-5 s blush fades in ~6 s).
Change VIS_BAND to try other pigment assumptions.

Intensity: as in the spec, blush intensity is the hold setpoint's position inside the
visible band (partial clearing of the pigment), not a separate colour scale. The hold
setpoint never exceeds 43.5 C (surface limit 45 C; the model's overshoot peak is 44.9 C).

`--timing simple` (in blush_demo.py) swaps the thermal model for a plain ramp: linear rise
over RAMP_RISE_S and linear fade over RAMP_FADE_S. Use it when you want an even, gradual
fade-in rather than the thermal model's ~1.6 s heat-soak delay.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

# ------------------------- thermal model (cheek_stack_model.py) ------------------------- #
K, RHO, C = 0.2, 1100.0, 1300.0                 # silicone: W/mK, kg/m3, J/kgK (all layers)
L_TC, L_HEAT, L_INS = 0.5e-3, 0.3e-3, 2.5e-3    # thermochromic / heater / insulating silicone (m)
AREA = 8.2e-4                                   # heater area, m2 (40 x 26 mm ellipse)
H_OUT, T_AIR = 10.0, 25.0                       # outside: convection to 25 C air
H_IN, T_IN = 10.0, 35.0                         # inside: convection to 35 C head air
DX = 0.05e-3                                    # 0.05 mm cells (reference model: 0.025 mm)
DT = 5e-3                                       # 5 ms implicit Euler (reference: 1 ms)

# ------------------------- controller (design spec) ------------------------------------- #
P_MAX = 12.0                 # W per cheek, overdrive
SETPOINT_MAX = 43.5          # C, hold setpoint at full intensity (inside the pigment band)
KP, KI = 2.0, 1.5            # PI gains, as in cheek_stack_model.overdrive_hold
T_CEILING = 44.8             # C: predicted surface peak never exceeds this (surface limit 45 C)
OVERSHOOT_ALLOW = 1.4        # C above the setpoint the predicted peak may reach (keeps the fast rise)
HORIZON_S = 4.0              # s, look-ahead for the peak after switching off

# ------------------------- colour ------------------------------------------------------- #
VIS_BAND = (38.5, 43.5)      # C: surface temperature for 0 % .. 100 % visible blush
MAX_ALPHA = 0.25             # material alpha at full blush (keep < 1: alpha 1 renders opaque
                             # and ignores the texture's soft edge)
RAMP_RISE_S, RAMP_FADE_S = 2.0, 6.0   # --timing simple


def _smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


class CheekStack:
    """1D transient conduction through one cheek (numpy port of cheek_stack_model.py).

    Cell-centred finite volumes, implicit Euler; the step matrix is inverted once.
    At DX = 0.05 mm, DT = 5 ms it matches the reference (0.025 mm, 1 ms) to within 0.01 s
    on t(38 C), t(cut), and the fade time, and 0.02 C on the peak.
    """

    def __init__(self):
        n_tc, n_h, n_ins = (round(L / DX) for L in (L_TC, L_HEAT, L_INS))
        n = n_tc + n_h + n_ins
        self.heat = np.zeros(n)
        self.heat[n_tc:n_tc + n_h] = DX / (AREA * L_HEAT)          # W -> W/m2 per cell
        self.cap = RHO * C * DX / DT
        g = K / DX
        g_out = 1.0 / (DX / 2 / K + 1.0 / H_OUT)
        g_in = 1.0 / (DX / 2 / K + 1.0 / H_IN)
        cond = np.diag(np.full(n, 2 * g)) - g * np.eye(n, k=1) - g * np.eye(n, k=-1)
        cond[0, 0] += g_out - g
        cond[-1, -1] += g_in - g
        self.b = np.zeros(n)
        self.b[0], self.b[-1] = g_out * T_AIR, g_in * T_IN
        self.step_inv = np.linalg.inv(cond + self.cap * np.eye(n))
        self.T_cool = np.linalg.solve(cond, self.b)                 # steady state, heater off
        self.T = self.T_cool.copy()
        # Look-ahead: surface k steps ahead if power p is applied for one step and then switched off,
        #   s_k = R[k] @ T + c[k] + p * g[k]   (the model is linear)
        A, c0, h = self.step_inv * self.cap, self.step_inv @ self.b, self.step_inv @ self.heat
        gs = K / (DX / 2)
        r, u = np.zeros(n), np.zeros(n)
        r[0] = gs / (gs + H_OUT)
        N = round(HORIZON_S / DT)
        self.R, self.c, self.g = np.zeros((N, n)), np.zeros(N), np.zeros(N)
        for k in range(N):
            self.g[k] = r @ h
            r, u = r @ A, A @ u + c0
            self.R[k], self.c[k] = r, gs / (gs + H_OUT) * u[0] + H_OUT * T_AIR / (gs + H_OUT)

    def max_safe_power(self, ceiling: float) -> float:
        """Largest power for the next step after which switching off keeps the surface <= ceiling.

        Uses the whole temperature profile, so heat already stored in the heater and skin (warm
        starts, repeated blushes) is accounted for. After such a step, 0 W is always still safe."""
        f = self.R @ self.T + self.c
        if f.max() >= ceiling:
            return 0.0
        return float(min(P_MAX, np.min((ceiling - f) / self.g)))

    def step(self, power: float) -> None:
        self.T = self.step_inv @ (self.cap * self.T + self.b + self.heat * power)

    @property
    def surface(self) -> float:
        gs = K / (DX / 2)
        return float((gs * self.T[0] + H_OUT * T_AIR) / (gs + H_OUT))


@dataclass
class CheekState:
    on: bool = False
    intensity: float = 1.0        # 0..1
    blush: float = 0.0            # visible fraction 0..1
    power: float = 0.0            # W (thermal mode)
    phase: str = "off"            # off / overdrive / hold / cooling


class Cheek:
    """One cheek: heater controller + thermal stack (or simple ramp) -> visible blush."""

    def __init__(self, timing: str = "thermal"):
        if timing not in ("thermal", "simple"):
            raise ValueError(timing)
        self.timing = timing
        self.s = CheekState()
        self.stack = CheekStack() if timing == "thermal" else None
        self._i = 0.0
        self._t_acc = 0.0

    # -- thermal-mode helpers --
    @property
    def setpoint(self) -> float:
        lo, hi = VIS_BAND
        return min(lo + self.s.intensity * (hi - lo), SETPOINT_MAX)

    @property
    def surface_temp(self) -> float:
        return self.stack.surface if self.stack is not None else float("nan")

    def set_on(self, on: bool) -> None:
        if on and not self.s.on and self.stack is not None:
            self._i = 0.0
            self.s.phase = "overdrive" if self.stack.surface < self.setpoint else "hold"
        self.s.on = on
        if not on:
            self.s.phase = "cooling" if self.s.blush > 1e-3 else "off"

    def _controller(self) -> float:
        if not self.s.on:
            return 0.0
        ts, sp = self.stack.surface, self.setpoint
        p_safe = self.stack.max_safe_power(min(T_CEILING, sp + OVERSHOOT_ALLOW))
        if self.s.phase == "overdrive":
            if p_safe >= P_MAX - 1e-9:
                return P_MAX
            self.s.phase, self._i = "hold", 0.0     # the limit starts to bite: end of overdrive
        e = sp - ts
        self._i += e * DT
        p = KP * e + KI * self._i
        if p > p_safe or p < 0:              # anti-windup
            self._i -= e * DT
        return float(min(max(p, 0.0), p_safe))

    def advance(self, dt: float) -> None:
        if self.timing == "simple":
            target = self.s.intensity if self.s.on else 0.0
            d = target - self.s.blush
            rate = (1.0 / RAMP_RISE_S) if d > 0 else (1.0 / RAMP_FADE_S)
            self.s.blush += float(np.clip(d, -rate * dt, rate * dt))
        else:
            self._t_acc += dt
            while self._t_acc >= DT:
                self._t_acc -= DT
                self.s.power = self._controller()
                self.stack.step(self.s.power)
            lo, hi = VIS_BAND
            self.s.blush = _smoothstep((self.stack.surface - lo) / (hi - lo))
        if not self.s.on and self.s.phase == "cooling" and self.s.blush <= 1e-3:
            self.s.phase = "off"


class CheekBlush:
    """Left + right cheeks bound to the `blush_l` / `blush_r` materials of robotic_head_rig_thermochromic.xml.

    Drive it from the simulation loop with sim time, e.g.
        blush = CheekBlush(model)
        blush.set("both", True)            # start blushing
        ...each frame: blush.update(data.time)
    Colour is written to model.mat_rgba; geometry, joints and physics are never touched.
    """

    SIDES = ("l", "r")

    def __init__(self, model: mujoco.MjModel, timing: str = "thermal"):
        self.model = model
        self.timing = timing
        self.cheeks = {s: Cheek(timing) for s in self.SIDES}
        self.mat = {}
        for s in self.SIDES:
            mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, f"blush_{s}")
            if mid < 0:
                raise KeyError(f"material 'blush_{s}' not found: is this robotic_head_rig_thermochromic.xml?")
            self.mat[s] = mid
        self._t_last: float | None = None
        self.apply()

    def _sides(self, which: str):
        return self.SIDES if which == "both" else (which,)

    def set(self, which: str, on: bool) -> None:
        for s in self._sides(which):
            self.cheeks[s].set_on(on)

    def toggle(self, which: str) -> None:
        sides = self._sides(which)
        on = not all(self.cheeks[s].s.on for s in sides)
        self.set(which, on)

    def set_intensity(self, value: float, which: str = "both") -> None:
        for s in self._sides(which):
            self.cheeks[s].s.intensity = float(np.clip(value, 0.0, 1.0))

    def update(self, t: float) -> None:
        """Advance both cheeks to sim time t and push the colours to the model."""
        if self._t_last is None or t < self._t_last:      # first call or sim reset
            self._t_last = t
        dt, self._t_last = t - self._t_last, t
        for c in self.cheeks.values():
            c.advance(dt)
        self.apply()

    def apply(self) -> None:
        for s, c in self.cheeks.items():
            self.model.mat_rgba[self.mat[s], 3] = MAX_ALPHA * c.s.blush

    def status(self) -> dict[str, CheekState]:
        return {s: c.s for s, c in self.cheeks.items()}
