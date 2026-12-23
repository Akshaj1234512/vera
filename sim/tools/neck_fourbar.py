#!/usr/bin/env python3
"""Closed-form solve of the two neck four-bars (poses.py does not cover the neck).

  yaw:   Neck base (ground) -- Yaw servo -> Yaw motor crank -- Yaw horn pin -> Yaw pushrod
         -- Yaw output pin -> Yaw table -- Yaw table pivot -> ground
  pitch: Yaw table (ground) -- Pitch servo -> Pitch motor crank -- Pitch horn pin -> Pitch pushrod
         -- Pitch output pin -> Pitch carrier -- Pitch hinge -> ground

Everything comes from the neutral pin centres/axes in mechanisms.json (global frame, mm).
All four joints of a loop must have parallel axes (asserted), so the loop is planar in the
plane normal to that axis. For output angle theta (right-hand rule about the output axis), the
output pin B(theta) is known; the horn pin A is a circle-circle intersection (centre = servo,
radius = crank; centre = B, radius = pushrod). Of the two intersections the one on the same
side of line servo->B as at neutral is taken (sign sigma); this is the assembly branch, and it
can only change where the two circles are tangent (crank and pushrod collinear), so a fixed
sigma is continuous from neutral.

Reported per linkage, as functions of theta:
  crank   = Yaw/Pitch servo joint angle (crank relative to ground)
  pushrod = Yaw/Pitch output pin joint angle (pushrod relative to the output body) -- the
            pushrod's tree joint in bodies.json
  horn    = horn pin angle (pushrod relative to crank), the loop-closing pin, info only
  mu      = transmission angle, between pushrod and output rocker (the servo drives through the
            pushrod into the rocker); quality = min(mu, 180 - mu)
  gamma   = angle between crank and pushrod; 0/180 = branch point (output extreme, toggle)

Feasible output range = the largest interval around 0 where the linkage assembles on the
neutral branch AND min(mu, 180-mu) >= --mu-min (default 30 deg). Edges are found by a 0.01 deg
scan plus bisection. The joint range used by build_mjcf.py is that interval intersected with
the placeholder (yaw +-30, pitch +-20 deg; unknown, awaiting Xingrui), rounded inward to 0.1 deg,
and with MARGIN_LIMIT_DEG (pitch lower limit -16.0 deg, margin from the branch point).

Also fits, over the used range and parametrised by the crank (servo) angle phi,
theta = P(phi) and pushrod = Q(phi) with the lowest degree 1..4 (MuJoCo polycoef limit) whose
max error < FIT_TOL_RAD, else 4 (see FourBar.fit for why not crank = f(theta)), and reports the
kinematic horn-pin gap: horn pin from the crank side vs from the pushrod side, with theta and
pushrod taken from the fits.

Usage:
  neck_fourbar.py --mech cad/hero-head/serviceable-head/mechanisms.json \
      [--out sim/out/neck_fourbar.json] [--mu-min 30]
Idempotent (pure function of mechanisms.json). numpy only. build_mjcf.py imports solve_all().
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import repo_paths as P  # noqa: E402  (sibling tool: default paths)

# output joint -> its loop (joint names in mechanisms.json)
FOURBARS = {
    "Yaw table pivot": dict(servo="Yaw servo", horn="Yaw horn pin", out_pin="Yaw output pin"),
    "Pitch hinge": dict(servo="Pitch servo", horn="Pitch horn pin", out_pin="Pitch output pin"),
}
# PLACEHOLDER neck ranges (unknown, awaiting Xingrui; NOTES.md Ask #1)
PLACEHOLDER_RANGE_DEG = {"Yaw table pivot": (-30.0, 30.0), "Pitch hinge": (-20.0, 20.0)}
# Design margin limits (decided 2026-12-22): pitch lower limit -16.0 deg keeps 1.85 deg from the
# -17.85 deg branch point. At -17.8 gravity pushed the output past the branch point
# (peak -17.865), where output = P(crank) has no solution, and the horn pin opened to 0.040 mm.
MARGIN_LIMIT_DEG = {"Pitch hinge": (-16.0, None)}
MU_MIN_DEG = 30.0
FIT_TOL_RAD = 1e-9
SCAN_STEP_DEG = 0.01
SCAN_MAX_DEG = 180.0


def _perp(v):
    return np.array([-v[1], v[0]])


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _ang(v):
    return math.atan2(v[1], v[0])


def _wrap(x):
    return (x + math.pi) % (2 * math.pi) - math.pi


def _vang(a, b):
    """unsigned angle between 2D vectors [deg]"""
    c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


class FourBar:
    def __init__(self, mech, output):
        js = {j["name"]: j for j in mech["joints"]}
        names = FOURBARS[output]
        jo, js_, jh, jp = js[output], js[names["servo"]], js[names["horn"]], js[names["out_pin"]]
        # topology: servo and output share the ground; crank = servo child = horn parent;
        # pushrod = horn child = out_pin child; rocker = output child = out_pin parent
        assert js_["parent"] == jo["parent"], output
        assert js_["child"] == jh["parent"], output
        assert jh["child"] == jp["child"], output
        assert jp["parent"] == jo["child"], output
        assert not any(j["linear"] for j in (jo, js_, jh, jp)), output
        a = np.asarray(jo["axis"], float)
        a /= np.linalg.norm(a)
        for j in (js_, jh, jp):
            aj = np.asarray(j["axis"], float)
            aj /= np.linalg.norm(aj)
            assert abs(abs(aj @ a) - 1.0) < 1e-9, f"{j['name']} axis not parallel to {output}"
            # all joints here have the SAME axis sign, so joint angles = planar angles
            assert aj @ a > 0, f"{j['name']} axis antiparallel to {output}"
        e1 = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(a, e1)                                 # e1 x e2 = a: CCW = +rotation about a
        self.axis, self.e1, self.e2 = a, e1, e2
        self.origin3 = np.asarray(jo["center"], float)
        P = lambda j: np.array([(np.asarray(j["center"], float) - self.origin3) @ e1,
                                (np.asarray(j["center"], float) - self.origin3) @ e2])
        self.O, self.S, self.A0, self.B0 = P(jo), P(js_), P(jh), P(jp)
        self.output, self.names = output, names
        self.ground_body, self.crank_body = jo["parent"], js_["child"]
        self.rocker_body, self.pushrod_body = jo["child"], jh["child"]
        self.g = float(np.linalg.norm(self.S - self.O))       # ground
        self.r = float(np.linalg.norm(self.A0 - self.S))      # crank
        self.R = float(np.linalg.norm(self.B0 - self.O))      # rocker (output)
        self.l = float(np.linalg.norm(self.A0 - self.B0))     # pushrod
        self.sigma = 1.0 if _cross(self.B0 - self.S, self.A0 - self.S) > 0 else -1.0
        # axial offsets (out of plane) of the pins, info only
        self.axial_mm = {j["name"]: float((np.asarray(j["center"], float) - self.origin3) @ a)
                         for j in (jo, js_, jh, jp)}

    def B(self, th):
        c, s = math.cos(th), math.sin(th)
        v = self.B0 - self.O
        return self.O + np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])

    def h2(self, th):
        """squared half-chord of the circle intersection (< 0: does not assemble)"""
        d = float(np.linalg.norm(self.B(th) - self.S))
        if d == 0:
            return -1.0
        aa = (self.r ** 2 - self.l ** 2 + d ** 2) / (2 * d)
        return self.r ** 2 - aa ** 2

    def solve(self, th):
        """theta [rad] -> dict(A, B, crank, pushrod, horn [rad], mu, gamma [deg]) or None"""
        B = self.B(th)
        dv = B - self.S
        d = float(np.linalg.norm(dv))
        u = dv / d
        aa = (self.r ** 2 - self.l ** 2 + d ** 2) / (2 * d)
        h2 = self.r ** 2 - aa ** 2
        if h2 < 0:
            return None
        A = self.S + aa * u + self.sigma * math.sqrt(h2) * _perp(u)
        crank = _wrap(_ang(A - self.S) - _ang(self.A0 - self.S))
        rod_abs = _wrap(_ang(A - B) - _ang(self.A0 - self.B0))
        mu = _vang(A - B, B - self.O)
        gamma = _vang(A - self.S, B - A)
        return dict(A=A, B=B, crank=crank, pushrod=_wrap(rod_abs - th),
                    horn=_wrap(rod_abs - crank), mu=mu, mu_q=min(mu, 180.0 - mu), gamma=gamma)

    def ok(self, th, mu_min):
        s = self.solve(th)
        return s is not None and s["mu_q"] >= mu_min

    def edge(self, sign, pred):
        """largest |theta| (deg, signed) from 0 in direction sign with pred true all the way"""
        step = math.radians(SCAN_STEP_DEG)
        k = 0
        while k * SCAN_STEP_DEG < SCAN_MAX_DEG and pred(sign * (k + 1) * step):
            k += 1
        if k * SCAN_STEP_DEG >= SCAN_MAX_DEG:
            return sign * SCAN_MAX_DEG, False
        lo, hi = k * step, (k + 1) * step
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if pred(sign * mid) else (lo, mid)
        return sign * math.degrees(lo), True

    def report(self, mu_min):
        s0 = self.solve(0.0)
        assert np.allclose(s0["A"], self.A0, atol=1e-9), "neutral does not reproduce the CAD horn pin"
        asm_lo, asm_lo_b = self.edge(-1, lambda t: self.solve(t) is not None)
        asm_hi, asm_hi_b = self.edge(+1, lambda t: self.solve(t) is not None)
        mu_lo, _ = self.edge(-1, lambda t: self.ok(t, mu_min))
        mu_hi, _ = self.edge(+1, lambda t: self.ok(t, mu_min))
        ph = PLACEHOLDER_RANGE_DEG[self.output]
        # used range: placeholder clamped to feasible, rounded inward to 0.1 deg
        lo = max(ph[0], math.ceil(mu_lo * 10 - 1e-9) / 10)
        hi = min(ph[1], math.floor(mu_hi * 10 + 1e-9) / 10)
        ml = MARGIN_LIMIT_DEG.get(self.output, (None, None))
        if ml[0] is not None:
            lo = max(lo, ml[0])
        if ml[1] is not None:
            hi = min(hi, ml[1])
        L = sorted([self.g, self.r, self.R, self.l])
        grashof = L[0] + L[3] <= L[1] + L[2]
        return dict(
            output=self.output, joints=self.names, ground_body=self.ground_body,
            crank_body=self.crank_body, pushrod_body=self.pushrod_body, rocker_body=self.rocker_body,
            axis=self.axis.tolist(),
            lengths_mm=dict(ground=self.g, crank=self.r, rocker=self.R, pushrod=self.l),
            grashof=bool(grashof), shortest="crank" if L[0] == self.r else "other",
            branch_sigma=self.sigma, axial_offsets_mm=self.axial_mm,
            neutral=dict(mu_deg=s0["mu"], gamma_deg=s0["gamma"]),
            assembly_range_deg=[asm_lo, asm_hi], assembly_edge_found=[asm_lo_b, asm_hi_b],
            mu_min_deg=mu_min, feasible_range_deg=[mu_lo, mu_hi],
            placeholder_range_deg=list(ph), margin_limit_deg=list(ml), used_range_deg=[lo, hi],
            clamped=bool(lo > ph[0] or hi < ph[1]),
        )

    def table(self, lo_deg, hi_deg, step=1.0):
        rows = []
        for t in np.arange(lo_deg, hi_deg + 1e-9, step):
            s = self.solve(math.radians(t))
            rows.append(dict(theta_deg=float(t), crank_deg=math.degrees(s["crank"]),
                             pushrod_deg=math.degrees(s["pushrod"]), horn_deg=math.degrees(s["horn"]),
                             mu_deg=s["mu"], gamma_deg=s["gamma"]))
        return rows

    def output_for_crank(self, ph, lo_deg, hi_deg):
        """exact theta [rad] for crank angle ph [rad], theta in [lo, hi] (crank is monotone in
        theta on the neutral branch, asserted by the caller): bisection."""
        a, b = math.radians(lo_deg), math.radians(hi_deg)
        fa = self.solve(a)["crank"] - ph
        if abs(fa) < 1e-15:
            return a
        for _ in range(100):
            mid = 0.5 * (a + b)
            fm = self.solve(mid)["crank"] - ph
            if fm == 0:
                return mid
            if (fm > 0) == (fa > 0):
                a, fa = mid, fm
            else:
                b = mid
        return 0.5 * (a + b)

    def horn_gap(self, ph, th, rod):
        """|horn pin from the crank side - from the pushrod side| [mm] for joint angles
        crank ph, output th, pushrod rod (relative to the output) [rad]"""
        rot = lambda v, t: np.array([math.cos(t) * v[0] - math.sin(t) * v[1],
                                     math.sin(t) * v[0] + math.cos(t) * v[1]])
        Ac = self.S + rot(self.A0 - self.S, ph)
        Ap = self.B(th) + rot(self.A0 - self.B0, th + rod)
        return float(np.linalg.norm(Ac - Ap))

    def fit(self, lo_deg, hi_deg, n=401):
        """Quartic fits parametrised by the CRANK angle phi (the servo):
             output theta = P(phi),  pushrod = Q(phi)      [rad -> rad, ascending a0..a4]
        A fit in theta (crank = f(theta)) is poor: near a branch point d(crank)/d(theta) -> inf
        (square-root singularity), so a quartic misses by 0.6 deg (yaw) / 7 deg (pitch). theta(phi)
        and pushrod(phi) are smooth through a toggle. Least squares on Chebyshev-distributed phi
        (near-minimax) over the crank interval that maps to [lo, hi], with a0 = 0 (exact at
        neutral). Also returns the kinematic
        horn-pin gap the fits imply, and the theta-parametrised error for comparison."""
        th_lo, th_hi = math.radians(lo_deg), math.radians(hi_deg)
        ths_u = np.linspace(th_lo, th_hi, 2001)
        ph_u = np.array([self.solve(t)["crank"] for t in ths_u])
        dph = np.diff(ph_u)
        assert (dph > 0).all() or (dph < 0).all(), f"{self.output}: crank not monotone over the range"
        a, b = float(ph_u.min()), float(ph_u.max())
        k = np.arange(n)
        xs = 0.5 * (a + b) + 0.5 * (b - a) * np.cos((2 * k + 1) * np.pi / (2 * n))
        ths = np.array([self.output_for_crank(x, lo_deg, hi_deg) for x in xs])
        rods = np.array([self.solve(t)["pushrod"] for t in ths])
        out = dict(crank_joint=self.names["servo"], crank_domain_deg=[math.degrees(a), math.degrees(b)])
        for key, jn, y in (("output", self.output, ths), ("pushrod", self.names["out_pin"], rods)):
            # constrained through neutral (a0 = 0: crank 0 <-> output 0, pushrod 0), so the
            # all-zero qpos is exactly loop-consistent
            for deg in range(1, 5):
                V = np.stack([xs ** i for i in range(1, deg + 1)], axis=1)
                c = np.concatenate([[0.0], np.linalg.lstsq(V, y, rcond=None)[0]])
                err = float(np.abs(np.polynomial.polynomial.polyval(xs, c) - y).max())
                if err < FIT_TOL_RAD:
                    break
            coef = [float(v) for v in c] + [0.0] * (4 - deg)
            out[key] = dict(joint1=jn, joint2=self.names["servo"], coef=coef, degree=deg)
        # check on a dense uniform phi grid against the exact solve
        pv = lambda c, x: sum(ak * x ** i for i, ak in enumerate(c))
        dense = np.linspace(a, b, 2001)
        e_th = e_rod = gap = 0.0
        for x in dense:
            t_ex = self.output_for_crank(x, lo_deg, hi_deg)
            r_ex = self.solve(t_ex)["pushrod"]
            t_f, r_f = pv(out["output"]["coef"], x), pv(out["pushrod"]["coef"], x)
            e_th, e_rod = max(e_th, abs(t_f - t_ex)), max(e_rod, abs(r_f - r_ex))
            gap = max(gap, self.horn_gap(x, t_f, r_f))
        out["output"].update(max_err_rad=e_th, max_err_deg=math.degrees(e_th),
                             range_deg=[lo_deg, hi_deg])
        rr = [self.solve(t)["pushrod"] for t in ths_u]
        out["pushrod"].update(max_err_rad=e_rod, max_err_deg=math.degrees(e_rod),
                              range_deg=[math.degrees(min(rr)), math.degrees(max(rr))])
        out["horn_pin_gap_mm"] = gap
        b4 = np.polyfit(ths_u, ph_u, 4)
        out["theta_param_quartic_crank_err_deg"] = math.degrees(float(np.abs(np.polyval(b4, ths_u) - ph_u).max()))
        out["samples"] = n
        return out


def solve_all(mech, mu_min=MU_MIN_DEG):
    """{output: dict(report, fits, table)} for both neck four-bars."""
    res = {}
    for out in FOURBARS:
        fb = FourBar(mech, out)
        rep = fb.report(mu_min)
        lo, hi = rep["used_range_deg"]
        f_lo, f_hi = rep["feasible_range_deg"]
        res[out] = dict(report=rep, fits=fb.fit(lo, hi),
                        table=fb.table(math.ceil(f_lo), math.floor(f_hi)))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mech", default=P.MECH, type=Path, help="mechanisms.json")
    ap.add_argument("--out", type=Path, help="write the full result as JSON here")
    ap.add_argument("--mu-min", type=float, default=MU_MIN_DEG, help="min transmission angle [deg]")
    a = ap.parse_args()
    res = solve_all(json.loads(a.mech.read_text()), a.mu_min)
    for out, r in res.items():
        p = r["report"]
        L = p["lengths_mm"]
        print(f"\n== {out}: {p['joints']['servo']} -> {p['crank_body']} -> {p['pushrod_body']} -> {p['rocker_body']}")
        print(f"   ground {L['ground']:.3f}  crank {L['crank']:.3f}  rocker {L['rocker']:.3f}  "
              f"pushrod {L['pushrod']:.3f} mm   Grashof {p['grashof']} (shortest: {p['shortest']})")
        print(f"   neutral: mu {p['neutral']['mu_deg']:.2f} deg, crank-pushrod {p['neutral']['gamma_deg']:.2f} deg")
        print(f"   assembles on neutral branch: {p['assembly_range_deg'][0]:+.2f} .. {p['assembly_range_deg'][1]:+.2f} deg"
              + ("" if all(p["assembly_edge_found"]) else f"  (no edge within +-{SCAN_MAX_DEG:g})"))
        print(f"   + transmission >= {p['mu_min_deg']:g} deg:  {p['feasible_range_deg'][0]:+.2f} .. "
              f"{p['feasible_range_deg'][1]:+.2f} deg")
        print(f"   placeholder {p['placeholder_range_deg'][0]:+g} .. {p['placeholder_range_deg'][1]:+g}  ->  used "
              f"{p['used_range_deg'][0]:+g} .. {p['used_range_deg'][1]:+g} deg"
              + ("   ** CLAMPED **" if p["clamped"] else ""))
        F = r["fits"]
        print(f"   crank ({F['crank_joint']}) over the used range: {F['crank_domain_deg'][0]:+.2f} .. "
              f"{F['crank_domain_deg'][1]:+.2f} deg ({F['crank_domain_deg'][1] - F['crank_domain_deg'][0]:.1f} deg of servo travel)")
        for k in ("output", "pushrod"):
            f = F[k]
            print(f"   fit {f['joint1']:17s} = P({f['joint2']}) degree {f['degree']}  max err {f['max_err_deg']:.2g} deg  "
                  f"range {f['range_deg'][0]:+.2f} .. {f['range_deg'][1]:+.2f} deg")
        print(f"   kinematic horn-pin gap from the fits: {F['horn_pin_gap_mm']:.2g} mm   "
              f"(a quartic crank(theta) instead would miss by {F['theta_param_quartic_crank_err_deg']:.2g} deg)")
        print(f"   {'theta':>6s} {'crank':>8s} {'pushrod':>8s} {'horn':>8s} {'mu':>7s} {'gamma':>7s}  [deg]")
        for row in r["table"]:
            if row["theta_deg"] % 5 == 0 or row is r["table"][0] or row is r["table"][-1]:
                print(f"   {row['theta_deg']:+6.0f} {row['crank_deg']:+8.2f} {row['pushrod_deg']:+8.2f} "
                      f"{row['horn_deg']:+8.2f} {row['mu_deg']:7.2f} {row['gamma_deg']:7.2f}")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1) + "\n")
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
