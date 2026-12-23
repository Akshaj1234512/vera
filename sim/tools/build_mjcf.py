#!/usr/bin/env python3
"""Build the dynamic MJCF of the sim face from Xingrui's CAD (serviceable head, 16 DoF).

Inputs: bodies.json (export_meshes.py manifest: spanning tree, body frames at
tree-parent joint centres, mesh files), mechanisms.json (joint axes/limits,
motor crank radii), linked-joints.json (range each facial output reaches).

Model:
  * The 16 driven OUTPUT joints are actuated tree joints (hinge, or slide for the
    4 lip/corner sliders).
  * Facial linkages (Blink L/R, Jaw, Corner L/R, Upper lip, Lower lip): every
    passive group gets its tree joint back as an unactuated hinge (servo horns =
    motor joints, Jaw crank = Jaw input, rods/links/couplers = their tree pin).
    Each is slaved to its output by <equality><joint polycoef> (quartic at most),
    fitted to poses.py frames() sampled over the output's range (--samples). The
    loop-closing pins are NOT modelled (they would overconstrain the loop); each
    gets a pair of sites (group 5, one per body) so the loop closure can be checked.
  * Neck four-bars (yaw: Yaw servo crank + Yaw pushrod; pitch: Pitch servo crank +
    Pitch pushrod): solved in closed form by neck_fourbar.py (sibling module). The crank
    and pushrod get unactuated hinges at their tree joints (Yaw/Pitch servo, Yaw/Pitch
    output pin). Couplings are parametrised by the CRANK: output = P(crank) and
    pushrod = Q(crank) (a quartic crank(output) cannot follow the branch-point
    singularity). The output joint stays the actuated one. Neck output ranges = the
    placeholders clamped to the four-bar's feasible range (neck_fourbar.py). The horn
    pins are the loop-closing pins (sites, like the facial ones).
  * Mass/inertia from the per-part convex hulls (group 3, density placeholder),
    visual meshes are massless. No contacts at all.
  * Position actuators in joint coordinates, ctrlrange = joint range.
  * Visual extras (mass 0, no contacts, physics unchanged): a pupil marker on each eye
    (pupil_markers.py, from the Pupil_* / Clear_corneal_lens_* parts in --assembly), so gaze
    reads in every render; and the 32 unplaced V5 neck parts (export_meshes.py --unplaced,
    NOTES.md Ask Xingrui #9) as separate geoms "<group> unplaced vis" in GEOM_GROUP_UNPLACED,
    so renders can hide them.
  * kp and joint damping are tuned here by simulation so a full-range step
    settles (2 % band) in ~--settle s with no overshoot (zeta = 1 on the
    linear plant). Armature has a floor value, raised per joint where needed to
    keep gravity sag under SAG_FRAC of range. All three are placeholders (no
    servo data).

Usage:
  MUJOCO_GL=egl build_mjcf.py --bodies sim/assets/serviceable/meshes/bodies.json \
      --mech cad/hero-head/serviceable-head/mechanisms.json \
      --linked cad/hero-head/serviceable-head/review/linked-joints.json \
      --poses cad/hero-head/serviceable-head/source/poses.py \
      --assembly cad/hero-head/serviceable-head/review/assembly.npz \
      --out sim/faces/face_c_serviceable.xml [--neck-mu-min 30]
Idempotent: the tuning is deterministic, so reruns give the same file.
Also writes <out stem>.tuning.json next to the XML (gains + linkage fits).
poses.py is exec'd from its source text (no import), so no __pycache__ is written
into the read-only CAD tree.
"""
import argparse
import colorsys
import json
import math
import os
import sys
import types
from pathlib import Path
from xml.sax.saxutils import quoteattr as q

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neck_fourbar  # noqa: E402  (sibling tool)
import pupil_markers  # noqa: E402  (sibling tool)
import repo_paths as P  # noqa: E402  (sibling tool: default paths)

GEOM_GROUP_UNPLACED = 2   # unplaced V5 neck meshes (visual only); HeadEnv hides this group by default

# ---- the 16 driven output joints (action-space channels), in channel order ----
NECK = ["Yaw table pivot", "Pitch hinge", "Neck roll servo"]
FACIAL = ["Gaze yaw L", "Gaze yaw R", "Gaze pitch L", "Gaze pitch R",
          "Brow L", "Brow R", "Blink L", "Blink R", "Jaw",
          "Corner L", "Corner R", "Upper lip", "Lower lip"]
CHANNELS = NECK + FACIAL

# ---- facial linkages: output -> passive tree joints (each the tree parent joint of its group) ----
LINKAGES = {"Blink L": ["Blink L motor", "Blink L crank pin"],
            "Blink R": ["Blink R motor", "Blink R crank pin"],
            "Jaw": ["Jaw motor", "Jaw motor rod pin", "Jaw input", "Jaw crank pin"]}
for _n in ("Corner L", "Corner R", "Upper lip", "Lower lip"):
    LINKAGES[_n] = [_n + " motor", _n + " crank pin"]
# loop-closing pins left out of the model (checked via sites instead), per output
LOOP_PINS = {"Blink L": ["Blink L rocker pin"], "Blink R": ["Blink R rocker pin"],
             "Jaw": ["Jaw rocker rod pin", "Jaw output pin"],
             "Corner L": ["Corner L output pin"], "Corner R": ["Corner R output pin"],
             "Upper lip": ["Upper lip output pin"], "Lower lip": ["Lower lip output pin"],
             "Yaw table pivot": ["Yaw horn pin"], "Pitch hinge": ["Pitch horn pin"]}
FIT_TOL_RAD = 1e-9        # lowest polynomial degree (1..4) whose max fit error is below this
# Equality softness for the linkage couplings. With MuJoCo's default (solref 0.02 1,
# solimp 0.9 0.95) gravity on the near-massless passive bodies opened the loop-closing
# pins by up to 3.6 mm in the sweep. solref 0.002 = 2 x timestep (MuJoCo's floor) alone
# left 0.047 mm on a full-range step (tol 0.05); solimp dmax 0.999 brings it to 0.007 mm.
# Tied to TIMESTEP: re-tune if the timestep changes. See NOTES.md "Facial linkages".
TIMESTEP = 0.001
EQ_SOLREF = (2 * TIMESTEP, 1.0)
EQ_SOLIMP = (0.99, 0.999, 0.001)

# ---- placeholders (each also gets an XML comment and a NOTES.md line) ----
# Neck yaw +-30 / pitch +-20 deg (unknown): defined in neck_fourbar.PLACEHOLDER_RANGE_DEG,
# clamped there to the four-bar's feasible range.
DENSITY = 1240.0          # kg/m^3, PLA
# Armature = reflected servo inertia at the output. Not a servo spec. Floor value
# (kg m^2, rotary; slides use ARMATURE_ROT / r^2 with r = slider crank radius from
# mechanisms.json). With the settle-time constraint kp = I wn^2, stiffness is set by
# inertia, so a joint whose gravity torque would sag it more than SAG_FRAC of its
# range gets its armature raised until kp >= tau_g_max / (SAG_FRAC * range).
ARMATURE_ROT = 1e-4
SAG_FRAC = 0.005
ZETA0 = 1.0               # initial damping ratio guess for the tuner


def rgba(i, chassis):
    if chassis:
        return "0.78 0.78 0.80 1"
    r, g, b = colorsys.hsv_to_rgb((i * 0.618034) % 1.0, 0.55, 0.9)
    return f"{r:.3f} {g:.3f} {b:.3f} 1"


def facial_range(linked, name):
    """(lo, hi) of the 'expected' column (deg or mm) over the isolated samples."""
    rows = linked["isolated"][name]
    vals = [r[1] for r in rows]
    return min(vals), max(vals)


def g(x):
    return f"{x:.6g}"


def load_poses(path):
    """Exec poses.py from source into a fresh module (no import, no bytecode written)."""
    mod = types.ModuleType("poses")
    mod.__file__ = str(path)
    exec(compile(Path(path).read_text(), str(path), "exec"), mod.__dict__)
    return mod


def rel_angle(poses, Tp, Tc, j):
    """Angle [rad] of child relative to parent about joint j's axis, plus the residual
    max|T_rel - spin(center, axis, angle)| (mm / unitless): ~0 iff T_rel is a pure
    rotation about that joint."""
    T = np.linalg.inv(Tp) @ Tc
    R = T[:3, :3]
    a = np.asarray(j["axis"], float)
    a = a / np.linalg.norm(a)
    w = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    th = math.atan2(w @ a, 0.5 * (np.trace(R) - 1.0))
    res = float(np.abs(T - poses.spin(j["center"], a, math.degrees(th))).max())
    return th, res


def fit_couplings(poses, mech, linked, n):
    """For each facial linkage output, sample poses.frames over the output range and fit
    q_passive = poly(q_output) in MuJoCo joint units (rad; slider outputs in m).
    Returns {output: [dict(joint, coef (ascending, a0..a4), degree, max_err_rad, ...)]}."""
    js = {j["name"]: j for j in mech["joints"]}
    out = {}
    for c, passive in LINKAGES.items():
        lo, hi = facial_range(linked, c)
        xs = np.linspace(lo, hi, n)               # poses.py levels: deg, or mm for sliders
        ang = {p: np.empty(n) for p in passive}
        resid = {p: 0.0 for p in passive}
        for i, x in enumerate(xs):
            G = poses.frames(mech, {c: float(x)})
            for p in passive:
                j = js[p]
                ang[p][i], r = rel_angle(poses, G[j["parent"]], G[j["child"]], j)
                resid[p] = max(resid[p], r)
        linear = bool(js[c]["linear"])
        # fit in native units (deg->rad for hinges; mm for sliders, well conditioned),
        # then rescale to joint units: q = sum b_k s^k, s[mm] = 1000 x[m] -> a_k = b_k 1000^k
        xfit = xs if linear else np.radians(xs)
        scale = 1000.0 if linear else 1.0
        fits = []
        for p in passive:
            y = ang[p]
            for deg in range(1, 5):
                b = np.polyfit(xfit, y, deg)
                err = float(np.abs(np.polyval(b, xfit) - y).max())
                if err < FIT_TOL_RAD:
                    break
            b = b[::-1]                            # ascending
            coef = [float(b[k] * scale ** k) if k < len(b) else 0.0 for k in range(5)]
            fits.append(dict(joint=p, joint1=p, joint2=c, coef=coef, degree=deg, max_err_rad=err,
                             max_err_deg=math.degrees(err), pure_rotation_residual=resid[p],
                             range_deg=[math.degrees(y.min()), math.degrees(y.max())],
                             samples=n))
        out[c] = fits
    return out


def poly(coef, x):
    return sum(a * x ** k for k, a in enumerate(coef))


def dpoly(coef, x):
    return sum(k * a * x ** (k - 1) for k, a in enumerate(coef) if k)


def neck_couplings(neck):
    """neck_fourbar.solve_all() -> {output: [equality dicts]}: output = P(crank), pushrod = Q(crank)."""
    out = {}
    for c, r in neck.items():
        F = r["fits"]
        dom = [math.radians(v) for v in F["crank_domain_deg"]]
        out[c] = [dict(F["output"], joint=F["output"]["joint2"], crank_domain_rad=dom, samples=F["samples"]),
                  dict(F["pushrod"], joint=F["pushrod"]["joint1"], samples=F["samples"])]
    return out


def passive_joints(c, fits):
    """the unactuated hinges of output c's linkage (every equality joint except c), in order"""
    out = []
    for f in fits:
        for jn in (f["joint1"], f["joint2"]):
            if jn != c and jn not in out:
                out.append(jn)
    return out


def linkage_state(c, fits, x):
    """Loop-consistent passive joint values for output c at x, and their derivatives:
    {joint: (q, dq/dx)}. Equalities are joint1 = poly(joint2). If one has joint1 = c
    (neck: output = P(crank)), the crank is found by inverting P (bisection on its domain,
    P monotone there: asserted in neck_fourbar) and the rest follow from the crank."""
    st = {}
    for f in fits:
        if f["joint1"] == c:
            a, b = f["crank_domain_rad"]
            fa = poly(f["coef"], a) - x
            for _ in range(100):
                mid = 0.5 * (a + b)
                fm = poly(f["coef"], mid) - x
                if (fm > 0) == (fa > 0):
                    a, fa = mid, fm
                else:
                    b = mid
            ph = 0.5 * (a + b)
            st[f["joint2"]] = (ph, 1.0 / dpoly(f["coef"], ph))
    for f in fits:
        if f["joint2"] == c:
            st[f["joint1"]] = (poly(f["coef"], x), dpoly(f["coef"], x))
        elif f["joint1"] != c:
            ph, dph = st[f["joint2"]]
            st[f["joint1"]] = (poly(f["coef"], ph), dpoly(f["coef"], ph) * dph)
    return st


def build_xml(man, mech, linked, out, gains, couplings, neck, pupils):
    """gains: {joint: (kp, damping, armature or None)}; couplings: fit_couplings() +
    neck_couplings() output; neck: neck_fourbar.solve_all(); pupils: pupil_markers.pupil_caps().
    Returns (xml text, joint info)."""
    bodies = man["bodies"]
    joints = {j["name"]: j for j in mech["joints"]}
    motors = mech["motors"]
    meshdir = os.path.relpath(Path(man["_dir"]).resolve(), out.resolve().parent)
    kids = {}
    for gname, b in bodies.items():
        kids.setdefault(b["parent_group"], []).append(gname)

    # joint info for every channel
    info = {}
    child_of = {}
    for c in CHANNELS:
        j = joints[c]
        b = bodies[j["child"]]
        assert b["parent_joint"] == c, f"{c} is not the tree parent joint of {j['child']}"
        ctr = np.array(j["center"]) / 1000.0
        assert np.allclose(ctr, b["pos_m"], atol=1e-9), f"{c}: body frame not at joint centre"
        linear = bool(j["linear"])
        if c in neck:
            rp = neck[c]["report"]
            lo, hi = rp["used_range_deg"]
            ph, fe = rp["placeholder_range_deg"], rp["feasible_range_deg"]
            src = (f"PLACEHOLDER {ph[0]:+g}..{ph[1]:+g} deg (unknown, awaiting Xingrui), "
                   + ("CLAMPED to" if rp["clamped"] else "within")
                   + f" the four-bar's feasible {fe[0]:+.2f}..{fe[1]:+.2f} deg"
                   f" (neutral branch, transmission >= {rp['mu_min_deg']:g} deg; neck_fourbar.py)"
                   + ("" if rp["margin_limit_deg"] == [None, None] else
                      f", design margin limit {rp['margin_limit_deg']} deg (neck_fourbar.MARGIN_LIMIT_DEG)"))
        elif c in NECK:
            lo, hi = j["limits"]
            src = "mechanisms.json limits"
        else:
            lo, hi = facial_range(linked, c)
            src = "linked-joints.json isolated (expected column)"
        if linear:
            r_m = motors[c]["crank_radius"] / 1000.0
            arm = ARMATURE_ROT / r_m ** 2
            rng = (lo / 1000.0, hi / 1000.0)
            unit = "mm"
        else:
            arm = ARMATURE_ROT
            rng = (math.radians(lo), math.radians(hi))
            unit = "deg"
        if gains[c][2] is not None:
            arm = gains[c][2]
        info[c] = dict(body=j["child"], axis=j["axis"], linear=linear, range=rng,
                       range_native=(lo, hi), unit=unit, src=src, armature=arm)
        child_of[j["child"]] = c

    # passive linkage joints: group -> (joint, output)
    passive_of = {}
    for c, fits in couplings.items():
        for pj in passive_joints(c, fits):
            j = joints[pj]
            b = bodies[j["child"]]
            assert b["parent_joint"] == pj, f"{pj} is not the tree parent joint of {j['child']}"
            assert np.allclose(np.array(j["center"]) / 1000.0, b["pos_m"], atol=1e-9), \
                f"{pj}: body frame not at joint centre"
            assert not j["linear"]
            passive_of[j["child"]] = (pj, c)
    # loop-closing pins: one site per side, at the pin centre (body frames have identity orientation)
    sites = {}
    for c, pins in LOOP_PINS.items():
        assert c in couplings
        for pn in pins:
            assert pn in man["loop_joints"], pn
            j = joints[pn]
            for side, grp in (("parent", j["parent"]), ("child", j["child"])):
                loc = np.array(j["center"]) / 1000.0 - np.array(bodies[grp]["pos_m"])
                sites.setdefault(grp, []).append((f"{pn} @{side}", loc))

    L = []
    A = L.append
    A('<mujoco model="vera_face_c_serviceable">')
    A("  <!-- Generated by sim/tools/build_mjcf.py. Do not edit by hand. -->")
    A("  <!-- Sim face from Xingrui's CAD: serviceable head, 16 driven output DoF. Units: m, kg, s, rad. -->")
    A("  <!-- Facial linkage groups (servo horns, Jaw crank, rods/links/couplers) have unactuated hinges")
    A("       slaved to their output by joint equalities (polynomial fit to poses.py). Loop-closing pins")
    A("       are not modelled; sites '<pin> @parent' / '<pin> @child' (group 5) mark them on both bodies.")
    A("       Neck four-bars (servo crank + pushrod, yaw and pitch) likewise, from sim/tools/neck_fourbar.py;")
    A("       their couplings are parametrised by the crank (output = P(crank), pushrod = Q(crank)). -->")
    A(f'  <compiler angle="radian" meshdir={q(meshdir)}/>')
    A(f'  <option timestep="{g(TIMESTEP)}" gravity="0 0 -9.81">')
    A('    <flag contact="disable"/>')
    A("  </option>")
    A('  <visual><global offwidth="1920" offheight="1200"/>'
      '<headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5"/></visual>')
    A("  <default>")
    A('    <default class="visual"><geom type="mesh" group="1" contype="0" conaffinity="0" mass="0"/></default>')
    A("    <!-- V5 neck parts whose STEP placement was never applied (all stacked at (0, 16.5, -140) mm;")
    A("         NOTES.md Ask Xingrui #9). Visual only, own geom group so renders can hide them. -->")
    A(f'    <default class="visual_unplaced"><geom type="mesh" group="{GEOM_GROUP_UNPLACED}" contype="0" '
      'conaffinity="0" mass="0"/></default>')
    A(f"    <!-- PLACEHOLDER density {DENSITY:g} kg/m^3 (PLA) on per-part convex hulls. Hulls of concave parts")
    A("         (shells, rings) fill their cavities, so masses are overestimated. -->")
    A('    <default class="inertial"><geom type="mesh" group="3" contype="0" conaffinity="0" '
      f'density="{DENSITY:g}" rgba="0.9 0.3 0.3 0.3"/></default>')
    A("  </default>")
    A("  <asset>")
    for gname, b in bodies.items():
        # visual meshes are not watertight: shell inertia only so they compile (mass is 0 anyway)
        if b["visual"]:
            A(f'    <mesh name={q(b["slug"] + "_vis")} file={q(b["visual"])} inertia="shell"/>')
        if b.get("visual_unplaced"):
            A(f'    <mesh name={q(b["slug"] + "_unplaced_vis")} file={q(b["visual_unplaced"])} inertia="shell"/>')
        for cfile in b["collision"]:
            A(f'    <mesh name={q(cfile[:-4])} file={q(cfile)} inertia="exact"/>')
    A("    <!-- pupil markers (pupil_markers.py): thin spherical caps on the corneal lens, body frame -->")
    for grp, (V, F, R, rad) in pupils.items():
        V = V - np.array(bodies[grp]["pos_m"])
        A(f'    <mesh name={q(bodies[grp]["slug"] + "_pupil_marker")} inertia="shell"'
          f' vertex="{" ".join(f"{x:.9g}" for x in V.ravel())}"'
          f' face="{" ".join(str(int(i)) for i in F.ravel())}"/>')
    A("  </asset>")
    A("  <worldbody>")
    A('    <light name="key" pos="0.3 -0.6 0.5" dir="-0.3 0.6 -0.5" directional="true" diffuse="0.6 0.6 0.6"/>')
    A('    <light name="fill" pos="-0.4 -0.3 0.2" dir="0.4 0.3 -0.2" directional="true" diffuse="0.25 0.25 0.25"/>')
    order = list(bodies)

    def emit(gname, ppos, depth):
        b = bodies[gname]
        pos = [x - y for x, y in zip(b["pos_m"], ppos)]
        ind = "  " * depth
        pj = b["parent_joint"] or "root"
        moving = gname in child_of
        passive = gname in passive_of
        # every group has a joint now (16 outputs + 16 facial + 4 neck passives + root = 37)
        assert moving or passive or b["parent_joint"] is None, f"{gname} would be welded"
        tag = ("" if moving or b["parent_joint"] is None else
               f" (passive, coupled to {passive_of[gname][1]})")
        A(f"{ind}<!-- {gname}: frame at {pj} centre{tag} -->")
        A(f'{ind}<body name={q(gname)} pos="{g(pos[0])} {g(pos[1])} {g(pos[2])}">')
        if moving:
            c = child_of[gname]
            ji = info[c]
            kp, damp, _ = gains[c]
            lo, hi = ji["range_native"]
            A(f"{ind}  <!-- range {lo:g}..{hi:g} {ji['unit']} from {ji['src']} -->")
            A(f"{ind}  <!-- PLACEHOLDER armature {ji['armature']:.4g}"
              f"{' kg' if ji['linear'] else ' kg m^2'} (floor, or raised to cap gravity sag) and damping {damp:.4g}"
              f"{' N s/m' if ji['linear'] else ' N m s/rad'} (tuned for critical damping). No servo data. -->")
            ax = ji["axis"]
            A(f'{ind}  <joint name={q(c)} type="{"slide" if ji["linear"] else "hinge"}" pos="0 0 0" '
              f'axis="{g(ax[0])} {g(ax[1])} {g(ax[2])}" limited="true" '
              f'range="{g(ji["range"][0])} {g(ji["range"][1])}" '
              f'armature="{g(ji["armature"])}" damping="{g(damp)}"/>')
        if passive:
            jn, _ = passive_of[gname]
            ax = joints[jn]["axis"]
            A(f"{ind}  <!-- passive, coupled to {passive_of[gname][1]} by equality. PLACEHOLDER armature 0, damping 0"
              " (pin friction unknown; servo reflected inertia sits on the output joint). -->")
            A(f'{ind}  <joint name={q(jn)} type="hinge" pos="0 0 0" axis="{g(ax[0])} {g(ax[1])} {g(ax[2])}" '
              f'armature="0" damping="0"/>')
        for sn, loc in sites.get(gname, []):
            A(f'{ind}  <site name={q(sn)} pos="{loc[0]:.9g} {loc[1]:.9g} {loc[2]:.9g}" size="0.0005" group="5"/>')
        col = rgba(order.index(gname), gname == "Head chassis")
        if b["visual"]:
            A(f'{ind}  <geom class="visual" name={q(gname + " vis")} mesh={q(b["slug"] + "_vis")} rgba="{col}"/>')
        if b.get("visual_unplaced"):
            A(f'{ind}  <geom class="visual_unplaced" name={q(gname + " unplaced vis")} '
              f'mesh={q(b["slug"] + "_unplaced_vis")} rgba="{col}"/>')
        if gname in pupils:
            pc = " ".join(f"{x:g}" for x in pupil_markers.PUPIL_RGBA)
            A(f'{ind}  <geom class="visual" name={q(gname + " pupil marker")} '
              f'mesh={q(b["slug"] + "_pupil_marker")} rgba="{pc}"/>')
        for cfile, part in zip(b["collision"], b["collision_parts"]):
            A(f'{ind}  <geom class="inertial" name={q(gname + " | " + part)} mesh={q(cfile[:-4])}/>')
        for k in kids.get(gname, []):
            emit(k, b["pos_m"], depth + 1)
        A(f"{ind}</body>")

    for r in kids[None]:
        A("    <!-- Neck base is the root and is fixed to the world (no free joint). -->")
        emit(r, [0.0, 0.0, 0.0], 2)
    A("  </worldbody>")
    A("  <equality>")
    A("    <!-- joint1 = a0 + a1 q + a2 q^2 + a3 q^3 + a4 q^4, q = joint2 (rad, or m for sliders).")
    A("         Facial: joint1 = passive, joint2 = output, fitted to poses.py frames() over the output range.")
    A("         Neck: joint2 = servo crank, joint1 = output or pushrod, fitted to the neck_fourbar.py closed")
    A("         form over the crank interval that maps to the output range. Loop-closing pins are")
    A("         implied by these couplings, not modelled (they would overconstrain each loop). -->")
    A(f"    <!-- solref {g(EQ_SOLREF[0])} {g(EQ_SOLREF[1])} (2 x timestep, the floor) and solimp "
      f"{' '.join(g(x) for x in EQ_SOLIMP)}: tuned so loop-closing")
    A("         pins stay within 0.05 mm (default 0.02 1 / 0.9 0.95 opened them by up to 3.6 mm). -->")
    sr = (f' solref="{g(EQ_SOLREF[0])} {g(EQ_SOLREF[1])}" '
          f'solimp="{" ".join(g(x) for x in EQ_SOLIMP)}"')
    for c, fits in couplings.items():
        for f in fits:
            pc = " ".join(f"{a:.12g}" for a in f["coef"])
            A(f'    <joint name={q("couple " + f["joint1"])} joint1={q(f["joint1"])} joint2={q(f["joint2"])} '
              f'polycoef="{pc}"{sr}/>  <!-- degree {f["degree"]}, max fit err {f["max_err_deg"]:.2g} deg -->')
    A("  </equality>")
    A("  <actuator>")
    A("    <!-- Position servos in joint coordinates (rad or m), ctrlrange = joint range.")
    A("         PLACEHOLDER kp, tuned for a ~0.1 s, no-overshoot full-range step. No force limits:")
    A("         no servo torque specs are available, so none are invented. -->")
    for c in CHANNELS:
        ji = info[c]
        kp = gains[c][0]
        A(f'    <position name={q(c)} joint={q(c)} kp="{g(kp)}" ctrllimited="true" '
          f'ctrlrange="{g(ji["range"][0])} {g(ji["range"][1])}"/>'
          f'  <!-- kp in {"N/m" if ji["linear"] else "N m/rad"} -->')
    A("  </actuator>")
    A("</mujoco>")
    return "\n".join(L) + "\n", info


# ------------------------------------------------------------------ tuning
def set_output(m, d, jid, x, cpl):
    """Put output joint jid at x and its passive joints loop-consistent (linkage_state).
    cpl = (output name, equality fits, [(passive joint, qadr, dofadr)])."""
    d.qpos[m.jnt_qposadr[jid]] = x
    c, fits, pj = cpl
    st = linkage_state(c, fits, x)
    for jn, qadr, _ in pj:
        d.qpos[qadr] = st[jn][0]


def step_response(m, d, jid, aid, lo, hi, cpl, T=0.6):
    """Hold all actuators at 0 (clipped), joint at lo, command hi. Returns t, q."""
    import mujoco
    mujoco.mj_resetData(m, d)
    set_output(m, d, jid, lo, cpl)
    d.ctrl[:] = np.clip(0.0, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])
    d.ctrl[aid] = hi
    n = int(round(T / m.opt.timestep))
    qs = np.empty(n)
    adr = m.jnt_qposadr[jid]
    for i in range(n):
        mujoco.mj_step(m, d)
        qs[i] = d.qpos[adr]
    return (np.arange(n) + 1) * m.opt.timestep, qs


def metrics(t, q, lo, hi):
    step = hi - lo
    qf = q[-1]
    err = np.abs(q - qf)
    out = np.nonzero(err > 0.02 * abs(step))[0]
    ts = t[out[-1]] if len(out) else 0.0
    over = max(0.0, np.max((q - qf) * np.sign(step))) / abs(step) * 100.0
    return ts, over, qf


def tune(xml_path, man, mech, linked, out, settle, couplings, neck, pupils, iters=12):
    import mujoco
    gains = {c: (1.0, 0.1, None) for c in CHANNELS}
    text, info = build_xml(man, mech, linked, out, gains, couplings, neck, pupils)
    xml_path.write_text(text)
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    # body inertia at neutral: diagonal of the joint-space mass matrix minus armature
    M = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d, M)
    wn0 = 5.8 / settle   # critically damped 2 % settling ~ 5.8/wn
    state = {}
    cpls = {}
    for c in CHANNELS:
        fits = couplings.get(c, [])
        pj = []
        for jn in passive_joints(c, fits):
            ji = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
            pj.append((jn, m.jnt_qposadr[ji], m.jnt_dofadr[ji]))
        cpls[c] = (c, fits, pj)

    def jac(c, dof, x):
        """d(qvel)/d(output velocity) for output c at x: 1 on the output, dq/dx on its passives."""
        J = np.zeros(m.nv)
        J[dof] = 1.0
        st = linkage_state(c, cpls[c][1], x)
        for jn, _, pd in cpls[c][2]:
            J[pd] = st[jn][1]
        return J

    for c in CHANNELS:
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, c)
        dof = m.jnt_dofadr[jid]
        arm0 = info[c]["armature"]
        # inertia seen by the output through its linkage (passive armature is 0): J^T M J
        J0 = jac(c, dof, 0.0)
        I_body = J0 @ M @ J0 - m.dof_armature[dof]
        # worst gravity torque over the range (others at neutral), mapped to the output
        lo, hi = info[c]["range"]
        tg = 0.0
        for x in np.linspace(lo, hi, 9):
            mujoco.mj_resetData(m, d)
            set_output(m, d, jid, x, cpls[c])
            mujoco.mj_forward(m, d)
            tg = max(tg, abs(jac(c, dof, x) @ d.qfrc_bias))
        kp_sag = tg / (SAG_FRAC * (hi - lo))
        arm = max(arm0, kp_sag / wn0 ** 2 - I_body)
        arm = float(f"{arm:.2g}")
        m.dof_armature[dof] = arm
        state[c] = dict(jid=jid, aid=mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, c),
                        I=I_body + arm, I_body=I_body, armature=arm, tau_g=tg,
                        sag_raised=arm > arm0, wn=wn0, zeta=ZETA0)

    def apply():
        for c, s in state.items():
            kp = s["I"] * s["wn"] ** 2
            b = 2 * s["zeta"] * s["I"] * s["wn"]
            m.actuator_gainprm[s["aid"], 0] = kp
            m.actuator_biasprm[s["aid"], 1] = -kp
            m.dof_damping[m.jnt_dofadr[s["jid"]]] = b

    # Tune on the linear plant: joint limits off, so gravity pressing a joint
    # into its (soft) limit is not mistaken for overshoot. Verified with limits on below.
    limited = m.jnt_limited.copy()
    m.jnt_limited[:] = 0
    log = {}
    for _ in range(iters):
        apply()
        done = True
        for c, s in state.items():
            lo, hi = info[c]["range"]
            t, qq = step_response(m, d, s["jid"], s["aid"], lo, hi, cpls[c])
            ts, over, qf = metrics(t, qq, lo, hi)
            log[c] = dict(ts=ts, overshoot_pct=over, q_final=qf)
            if over > 0.1:
                s["zeta"] *= 1.15
                done = False
            if abs(ts - settle) > 0.05 * settle:
                s["wn"] *= max(0.5, min(2.0, ts / settle))
                done = False
        if done:
            break
    apply()
    gains = {}
    for c, s in state.items():
        kp = float(f"{s['I'] * s['wn'] ** 2:.3g}")
        b = float(f"{2 * s['zeta'] * s['I'] * s['wn']:.3g}")
        gains[c] = (kp, b, s["armature"])
    # final verification with the rounded values, limits on, both directions
    m.jnt_limited[:] = limited
    for c, s in state.items():
        m.actuator_gainprm[s["aid"], 0] = gains[c][0]
        m.actuator_biasprm[s["aid"], 1] = -gains[c][0]
        m.dof_damping[m.jnt_dofadr[s["jid"]]] = gains[c][1]
    res = {}
    for c, s in state.items():
        lo, hi = info[c]["range"]
        t, qu = step_response(m, d, s["jid"], s["aid"], lo, hi, cpls[c])
        ts_u, ov_u, qf_hi = metrics(t, qu, lo, hi)
        t, qd = step_response(m, d, s["jid"], s["aid"], hi, lo, cpls[c])
        ts_d, ov_d, qf_lo = metrics(t, qd, hi, lo)
        res[c] = dict(I_body=s["I_body"], I_eff=s["I"], tau_g_max=s["tau_g"],
                      armature_raised_for_sag=bool(s["sag_raised"]),
                      wn=s["wn"], zeta=s["zeta"], kp=gains[c][0],
                      damping=gains[c][1], armature=s["armature"],
                      settle_up_s=ts_u, settle_down_s=ts_d,
                      overshoot_up_pct=ov_u, overshoot_down_pct=ov_d,
                      err_hi=qf_hi - hi, err_lo=qf_lo - lo, linear=info[c]["linear"])
    body_mass = {m.body(i).name: float(m.body_mass[i]) for i in range(1, m.nbody)}
    return gains, res, body_mass


def kinematic_pin_check(xml_path, info, couplings, n=41):
    """Max |site @parent - site @child| [mm] per loop-closing pin, with each linkage output
    swept over its range (others at 0) and its passives set by linkage_state."""
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    res = {}
    for c, pins in LOOP_PINS.items():
        fits = couplings[c]
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, c)
        pj = [(jn, m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)], None)
              for jn in passive_joints(c, fits)]
        sid = [(pn, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, pn + " @parent"),
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, pn + " @child")) for pn in pins]
        lo, hi = info[c]["range"]
        for x in np.linspace(lo, hi, n):
            mujoco.mj_resetData(m, d)
            set_output(m, d, jid, x, (c, fits, pj))
            mujoco.mj_kinematics(m, d)
            for pn, s0, s1 in sid:
                res[pn] = max(res.get(pn, 0.0), 1000.0 * float(np.linalg.norm(d.site_xpos[s0] - d.site_xpos[s1])))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bodies", default=P.BODIES, type=Path, help="bodies.json from export_meshes.py")
    ap.add_argument("--mech", default=P.MECH, type=Path, help="mechanisms.json")
    ap.add_argument("--linked", default=P.LINKED, type=Path, help="review/linked-joints.json")
    ap.add_argument("--poses", default=P.POSES, type=Path, help="source/poses.py (exec'd, not imported)")
    ap.add_argument("--assembly", default=P.ASSEMBLY, type=Path, help="review/assembly.npz (pupil markers)")
    ap.add_argument("--samples", type=int, default=101, help="poses.py samples per output for the fits (>= 50)")
    ap.add_argument("--out", default=P.MODEL, type=Path, help="output MJCF")
    ap.add_argument("--settle", type=float, default=0.1, help="target 2%% settling time [s]")
    ap.add_argument("--neck-mu-min", type=float, default=neck_fourbar.MU_MIN_DEG,
                    help="min neck four-bar transmission angle [deg] for the feasible range")
    a = ap.parse_args()

    man = json.loads(a.bodies.read_text())
    man["_dir"] = str(a.bodies.parent)
    mech = json.loads(a.mech.read_text())
    linked = json.loads(a.linked.read_text())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.samples < 50:
        ap.error("--samples must be >= 50")

    couplings = fit_couplings(load_poses(a.poses), mech, linked, a.samples)
    print(f"linkage couplings (poses.py, {a.samples} samples per output)")
    print(f"{'output':10s} {'passive joint':20s} {'deg':>3s} {'max fit err [deg]':>17s} "
          f"{'rot. residual':>13s}  passive range [deg]")
    for c, fits in couplings.items():
        for f in fits:
            assert f["pure_rotation_residual"] < 1e-9, f"{f['joint']}: not a pure rotation about its axis"
            print(f"{c:10s} {f['joint']:20s} {f['degree']:3d} {f['max_err_deg']:17.3g} "
                  f"{f['pure_rotation_residual']:13.2g}  {f['range_deg'][0]:+.3f}..{f['range_deg'][1]:+.3f}")

    neck = neck_fourbar.solve_all(mech, a.neck_mu_min)
    print(f"\nneck four-bars (neck_fourbar.py, closed form; transmission >= {a.neck_mu_min:g} deg)")
    for c, r in neck.items():
        rp, F = r["report"], r["fits"]
        print(f"{c:16s} feasible {rp['feasible_range_deg'][0]:+.2f}..{rp['feasible_range_deg'][1]:+.2f}  "
              f"placeholder {rp['placeholder_range_deg'][0]:+g}..{rp['placeholder_range_deg'][1]:+g}  "
              f"used {rp['used_range_deg'][0]:+g}..{rp['used_range_deg'][1]:+g} deg"
              + ("  CLAMPED" if rp["clamped"] else ""))
        for k in ("output", "pushrod"):
            f = F[k]
            print(f"   {f['joint1']:17s} = P({f['joint2']}), degree {f['degree']}, max fit err {f['max_err_deg']:.2g} deg")
        print(f"   kinematic horn-pin gap from the fits {F['horn_pin_gap_mm']:.2g} mm")
    couplings.update(neck_couplings(neck))

    pupils = pupil_markers.pupil_caps(mech, np.load(a.assembly))
    for grp, (_, _, R, rad) in pupils.items():
        print(f"pupil marker {grp}: cap radius {rad:.2f} mm on lens sphere R = {R:.2f} mm")
    gains, res, body_mass = tune(a.out, man, mech, linked, a.out, a.settle, couplings, neck, pupils)
    text, info = build_xml(man, mech, linked, a.out, gains, couplings, neck, pupils)
    a.out.write_text(text)
    kin = kinematic_pin_check(a.out, info, couplings)
    print("\nkinematic loop closure (qpos = output + loop-consistent passives, 41 samples per output)")
    for pn, v in kin.items():
        print(f"   {pn:22s} max {v:.2g} mm")
    tj = a.out.with_suffix(".tuning.json")
    tj.write_text(json.dumps(dict(settle_target_s=a.settle, joints=res, couplings=couplings,
                                  neck_fourbar={c: r["report"] for c, r in neck.items()},
                                  kinematic_pin_gap_mm=kin,
                                  eq_solref=EQ_SOLREF, eq_solimp=EQ_SOLIMP,
                                  body_mass_kg=body_mass,
                                  total_mass_kg=sum(body_mass.values())), indent=1) + "\n")
    print(f"wrote {a.out} and {tj}")
    print(f"total mass {sum(body_mass.values()):.3f} kg (PLACEHOLDER density {DENSITY:g})")
    hdr = (f"{'joint':16s} {'I_eff':>9s} {'armature':>9s} {'kp':>9s} {'damping':>9s} {'zeta':>5s} "
           f"{'ts up/dn [s]':>13s} {'over% up/dn':>12s} {'ss err lo/hi':>20s}")
    print(hdr)
    for c, r in res.items():
        u = 1000.0 if r["linear"] else 180 / math.pi
        un = "mm" if r["linear"] else "deg"
        print(f"{c:16s} {r['I_eff']:9.3g} {r['armature']:9.3g} {r['kp']:9.3g} {r['damping']:9.3g} "
              f"{r['zeta']:5.2f} {r['settle_up_s']:6.3f}/{r['settle_down_s']:.3f} "
              f"{r['overshoot_up_pct']:5.2f}/{r['overshoot_down_pct']:<5.2f} "
              f"{r['err_lo'] * u:+8.3f}/{r['err_hi'] * u:+.3f} {un}")


if __name__ == "__main__":
    main()
