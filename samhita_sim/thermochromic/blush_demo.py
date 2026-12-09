"""Thermochromic cheek blush on Samhita's head rig: interactive demo, validation, capture.

Model: ../robotic_head_rig_thermochromic.xml = Samhita's robotic_head_rig.xml (27 joints /
27 actuators, unchanged) + two visual-only cheek skins placed from the Fusion assembly
VERA_head_v5_thermochromic_assembly (see README.md). The cheek colour is a VISUALIZATION of
the preliminary thermal model in cad/thermochromic (see blush.py), not a validated
physical simulation.

Usage (from samhita_sim/thermochromic/; on macOS the viewer needs `mjpython`):
    mjpython blush_demo.py              # interactive viewer
    mjpython blush_demo.py --motion     # ... with expressions/neck/eyes playing
    python   blush_demo.py --headless   # validation (incl. rendered-pixel check)
    python   blush_demo.py --shots DIR    # front/3-4 stills: off, both, left, right
    python   blush_demo.py --record out.mp4   # demo video
    add --timing simple for a plain 2 s rise / 6 s fade instead of the thermal model

Viewer keys (letters belong to the MuJoCo viewer, so the blush uses digits/arrows):
    9 blush on/off (both)   7 / 8 left / right cheek only (robot's left = +y)
    Up / Down intensity +/- 10 %    6 start/stop scripted motion (expressions, neck, eyes)
The viewer's Control panel sliders still drive all 27 actuators when the scripted motion is off.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
RIG_DIR = HERE.parent
MODEL_PATH = RIG_DIR / "robotic_head_rig_thermochromic.xml"
ORIGINAL_PATH = RIG_DIR / "robotic_head_rig.xml"
sys.path.insert(0, str(RIG_DIR))
sys.path.insert(0, str(HERE))
from blush import VIS_BAND, Cheek, CheekBlush  # noqa: E402
from demo_expressions import EXPRESSIONS  # noqa: E402  (Samhita's expression table)

KEY_UP, KEY_DOWN = 265, 264
KEY_6, KEY_7, KEY_8, KEY_9 = 54, 55, 56, 57
SIDE_NAME = {"l": "left ", "r": "right"}


# --------------------------------------------------------------------------- motion
def min_jerk(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s ** 3 * (10 - 15 * s + 6 * s * s)


class Motion:
    """Smooth scripted motion over Samhita's actuators: her expressions + neck + eyes.

    keyframes: list of (time, {actuator: target}); unspecified actuators return to 0.
    Targets between keyframes are blended with a minimum-jerk profile.
    """

    def __init__(self, model: mujoco.MjModel, keyframes):
        self.model = model
        self.ids = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(model.nu)}
        missing = {a for _, k in keyframes for a in k} - set(self.ids)
        if missing:
            raise KeyError(f"actuators not in model: {sorted(missing)}")
        self.times = [t for t, _ in keyframes]
        self.poses = []
        for _, k in keyframes:
            v = np.zeros(model.nu)
            for a, x in k.items():
                lo, hi = model.actuator_ctrlrange[self.ids[a]]
                v[self.ids[a]] = np.clip(x, lo, hi)
            self.poses.append(v)
        self.duration = self.times[-1]

    def sample(self, t: float) -> np.ndarray:
        if t <= self.times[0]:
            return self.poses[0].copy()
        for i in range(1, len(self.times)):
            if t <= self.times[i]:
                t0, t1 = self.times[i - 1], self.times[i]
                return self.poses[i - 1] + (self.poses[i] - self.poses[i - 1]) * min_jerk((t - t0) / (t1 - t0))
        return self.poses[-1].copy()


def expression_tour(model) -> Motion:
    """Every expression in demo_expressions.EXPRESSIONS, with neck and gaze moves mixed in."""
    keys, t = [(0.0, {})], 0.6
    looks = [dict(neck_yaw=0.35, left_eye_yaw=0.2, right_eye_yaw=0.2),
             dict(neck_yaw=-0.35, neck_pitch=0.15, left_eye_yaw=-0.2, right_eye_yaw=-0.2),
             dict(neck_roll=0.2, neck_pitch=-0.15, left_eye_pitch=0.15, right_eye_pitch=0.15),
             dict(neck_yaw=0.2, neck_roll=-0.15),
             dict(neck_yaw=-0.2, neck_pitch=-0.1),
             dict()]
    for i, (name, expr) in enumerate(EXPRESSIONS.items()):
        pose = dict(expr)
        pose.update(looks[i % len(looks)])
        keys += [(t + 0.6, pose), (t + 1.6, pose)]
        t += 1.6
    keys += [(t + 0.8, {})]
    return Motion(model, keys)


# --------------------------------------------------------------------------- model checks
def require_thermochromic(model) -> None:
    for s in "lr":
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SKIN, f"cheek_{s}") < 0:
            raise SystemExit("This is not robotic_head_rig_thermochromic.xml (no cheek skins). "
                             "Build it with build_cheek_skins.py; there is no fallback model.")


def status_text(blush: CheekBlush, motion: bool | None = None) -> tuple[str, str]:
    left, right = ["Thermochromic blush"], [blush.timing + " timing"]
    for s, c in blush.cheeks.items():
        st = c.s
        left.append(f"{SIDE_NAME[s]} cheek")
        temp = "" if blush.timing == "simple" else f"  {c.surface_temp:4.1f} C  {st.power:4.1f} W"
        right.append(f"{'ON ' if st.on else 'off'} {st.phase:<9} blush {100 * st.blush:3.0f}%{temp}")
    left.append("intensity")
    right.append(f"{100 * blush.cheeks['l'].s.intensity:.0f}%")
    if motion is not None:
        left.append("motion")
        right.append("playing" if motion else "sliders")
    left += ["keys", "note"]
    right += ["9 both  7 left  8 right  Up/Down intensity  6 motion",
              "visualization of the PRELIMINARY thermal model, not validated"]
    return "\n".join(left), "\n".join(right)


# --------------------------------------------------------------------------- interactive
def run_interactive(model, data, timing: str, motion: bool) -> None:
    import mujoco.viewer

    mujoco.mj_resetData(model, data)
    show = expression_tour(model)
    blush = CheekBlush(model, timing)
    state = {"motion": motion, "t0": data.time}
    pending: list[int] = []

    def on_key(key: int) -> None:          # GUI thread: only queue the key
        pending.append(key)

    print("Keys: 9 both cheeks, 7 left, 8 right, Up/Down intensity, 6 motion. Close the window to quit.")
    with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
        viewer.cam.lookat[:] = [0.05, 0.0, 0.46]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.5, 200.0, -6.0
        wall0, sim0 = time.perf_counter(), data.time
        last_text = -1.0
        while viewer.is_running():
            frame0 = time.perf_counter()
            with viewer.lock():
                while pending:
                    k = pending.pop(0)
                    if k == KEY_9:
                        blush.toggle("both")
                    elif k == KEY_7:
                        blush.toggle("l")
                    elif k == KEY_8:
                        blush.toggle("r")
                    elif k in (KEY_UP, KEY_DOWN):
                        step = 0.1 if k == KEY_UP else -0.1
                        blush.set_intensity(round(blush.cheeks["l"].s.intensity + step, 2))
                    elif k == KEY_6:
                        state["motion"] = not state["motion"]
                        state["t0"] = data.time
                        if not state["motion"]:
                            data.ctrl[:] = 0.0
                if data.time < sim0:                                  # viewer reset (Backspace)
                    wall0, sim0 = time.perf_counter(), data.time
                if state["motion"]:
                    data.ctrl[:] = show.sample((data.time - state["t0"]) % show.duration)
                target = sim0 + (time.perf_counter() - wall0)
                if target - data.time > 0.1:                          # fell behind: resync, don't catch up
                    wall0, sim0 = time.perf_counter(), data.time
                    target = data.time + 1 / 60
                while data.time < target:
                    mujoco.mj_step(model, data)
                blush.update(data.time)
                texts = status_text(blush, state["motion"])
            # set_texts() waits for the GUI thread, so it must run OUTSIDE viewer.lock()
            # (inside the lock it deadlocks: frozen window / spinning wheel). It also waits for a
            # redraw of the 800k-vertex face, so refresh the text at 10 Hz, not every frame.
            if frame0 - last_text >= 0.1:
                viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, *texts))
                last_text = frame0
            viewer.sync()
            dt = 1 / 60 - (time.perf_counter() - frame0)
            if dt > 0:
                time.sleep(dt)


# --------------------------------------------------------------------------- headless validation
def _first(ts, ys, pred):
    idx = np.flatnonzero(pred(np.asarray(ys)))
    return float(ts[idx[0]]) if idx.size else float("nan")


def timing_run(model, timing, hold_s, intensity=1.0, t_end=20.0, dt=0.01):
    b = CheekBlush(model, timing)
    b.set_intensity(intensity)
    b.update(0.0)
    b.set("both", True)
    out = []
    for t in np.arange(dt, t_end, dt):
        if hold_s is not None and abs(t - hold_s) < dt / 2:
            b.set("both", False)
        b.update(t)
        out.append((t, b.cheeks["l"].s.blush, b.cheeks["r"].s.blush, b.cheeks["l"].surface_temp))
    for s in b.SIDES:
        model.mat_rgba[b.mat[s], 3] = 0.0
    return np.array(out)


def reblush_peak(hold_s: float, off_s: float, dt: float = 0.005) -> float:
    c = Cheek("thermal")
    c.set_on(True)
    t, peak = 0.0, 0.0
    for _ in range(int((hold_s + off_s + 10.0) / dt)):
        t += dt
        if abs(t - hold_s) < dt / 2:
            c.set_on(False)
        if abs(t - hold_s - off_s) < dt / 2:
            c.set_on(True)
        c.advance(dt)
        if t > hold_s + off_s:
            peak = max(peak, c.surface_temp)
    return peak


def repeat_peak(on_s: float, off_s: float, n: int, dt: float = 0.005) -> float:
    """Peak surface over n back-to-back blushes (on_s on, off_s off), then 10 s of cooling."""
    c = Cheek("thermal")
    peak, period = 0.0, on_s + off_s
    for k in range(int((n * period + 10.0) / dt)):
        t = k * dt
        c.set_on(t < n * period and (t % period) < on_s)
        c.advance(dt)
        peak = max(peak, c.surface_temp)
    return peak


def compare_with_original(model) -> list[str]:
    """Differences in joints / actuators / bodies between this model and Samhita's original."""
    orig = mujoco.MjModel.from_xml_path(str(ORIGINAL_PATH))
    diffs = []
    for what, n in (("njnt", "njnt"), ("nu", "nu"), ("nbody", "nbody"), ("nq", "nq"), ("ngeom", "ngeom")):
        if getattr(model, n) != getattr(orig, n):
            diffs.append(f"{what}: {getattr(orig, n)} -> {getattr(model, n)}")
    fields = ["jnt_type", "jnt_range", "jnt_axis", "jnt_pos", "dof_damping", "dof_armature",
              "actuator_gainprm", "actuator_biasprm", "actuator_ctrlrange", "actuator_forcerange",
              "body_mass", "body_inertia", "body_pos", "geom_size", "geom_contype", "geom_conaffinity",
              "skin_vertnum"]
    for f in fields:
        a, b = getattr(orig, f), getattr(model, f)
        if f == "skin_vertnum":
            a, b = a[:1], b[:1]                    # original face skin must be unchanged
        if a.shape != b.shape or not np.array_equal(a, b):
            diffs.append(f)
    for i in range(orig.nu):
        if mujoco.mj_id2name(orig, mujoco.mjtObj.mjOBJ_ACTUATOR, i) != mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i):
            diffs.append(f"actuator {i} name")
    return diffs


EYE_GEOMS = [f"{s}_eye_{p}" for s in ("left", "right") for p in ("sclera", "iris", "pupil")]
EYE_MATERIALS = ("eye_white", "iris", "pupil")


def eye_appearance_diffs(model) -> list[str]:
    """Eye geoms/materials must be exactly Samhita's (the blush may only touch blush_l / blush_r)."""
    orig = mujoco.MjModel.from_xml_path(str(ORIGINAL_PATH))
    diffs = []
    for name in EYE_MATERIALS:
        for f in ("mat_rgba", "mat_specular", "mat_shininess", "mat_emission", "mat_reflectance", "mat_texid"):
            if not np.array_equal(getattr(orig, f)[orig.material(name).id], getattr(model, f)[model.material(name).id]):
                diffs.append(f"{name}.{f}")
    for g in EYE_GEOMS:
        for f in ("geom_rgba", "geom_matid", "geom_size", "geom_pos"):
            o, m = getattr(orig, f)[orig.geom(g).id], getattr(model, f)[model.geom(g).id]
            if f == "geom_matid":
                o, m = orig.material(o).name, model.material(m).name
            if not np.array_equal(o, m):
                diffs.append(f"{g}.{f}")
    return diffs


def blush_effect(model, data, renderer, cam, blush: CheekBlush):
    """Render the current blush state and the same frame with the blush forced off.

    Returns (blushed pixels in image-left / image-right halves, max colour change on the eyes).
    A pixel counts as blushed if its redness (R - (G+B)/2) rose by more than 6/255."""
    renderer.update_scene(data, cam)
    on = renderer.render().astype(int)
    saved = {s: model.mat_rgba[blush.mat[s], 3] for s in blush.SIDES}
    for s in blush.SIDES:
        model.mat_rgba[blush.mat[s], 3] = 0.0
    renderer.update_scene(data, cam)
    off = renderer.render().astype(int)
    renderer.enable_segmentation_rendering()
    renderer.update_scene(data, cam)
    seg = renderer.render()[..., 0]
    renderer.disable_segmentation_rendering()
    for s in blush.SIDES:
        model.mat_rgba[blush.mat[s], 3] = saved[s]
    red = lambda im: im[..., 0] - 0.5 * (im[..., 1] + im[..., 2])
    blushed = red(on) - red(off) > 6
    w = blushed.shape[1]
    eye = np.isin(seg, [model.geom(g).id for g in EYE_GEOMS])
    eye_change = int(np.abs(on - off)[eye].max()) if eye.any() else 0
    return (int(blushed[:, : w // 2].sum()), int(blushed[:, w // 2:].sum())), eye_change, int(eye.sum())


def run_headless(model, timing: str, render_check: bool = True) -> bool:
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")

    print(f"Model: {MODEL_PATH.name}: {model.njnt} joints, {model.nu} actuators, {model.nskin} skins")
    print("Same rig as Samhita's original:")
    diffs = compare_with_original(model)
    check("joints, actuators, bodies, masses, gains, face skin identical to robotic_head_rig.xml",
          not diffs, ", ".join(diffs))
    ed = eye_appearance_diffs(model)
    check("eye geoms + materials (sclera, iris, pupil) identical to Samhita's", not ed, ", ".join(ed))
    face = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SKIN, 0)
    check("base face is Samhita's human_head_skin (799,742 verts)", face == "head_skin" and model.skin_vertnum[0] == 799742,
          f"{face}, {model.skin_vertnum[0]} verts")
    check("default cheek alpha 0 (normal face colour)",
          all(model.mat_rgba[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, f"blush_{s}"), 3] == 0 for s in "lr"))

    print(f"Timing ({timing}):")
    for hold in (3.0, 5.0):
        a = timing_run(model, timing, hold)
        t, bl = a[:, 0], a[:, 1]
        t10, t90 = _first(t, bl, lambda y: y >= 0.1), _first(t, bl, lambda y: y >= 0.9)
        after = t > hold
        gone = _first(t[after], bl[after], lambda y: y < 0.02) - hold
        if hold == 3.0:
            check("activation: 90 % blush in ~2 s (1.5-3.0 s)", 1.5 <= t90 <= 3.0, f"10 % at {t10:.2f} s, 90 % at {t90:.2f} s")
        check(f"fade after a {hold:g} s blush: skin colour again in ~6 s (4-9 s)", 4.0 <= gone <= 9.0,
              f"{gone:.2f} s after switch-off")
        if timing == "thermal":
            check(f"surface <= 45 C ({hold:g} s blush)", a[:, 3].max() <= 45.0, f"peak {a[:, 3].max():.2f} C")
    if timing == "thermal":
        peak = reblush_peak(5.0, 15.0)
        check("surface <= 45 C, re-blush 15 s after a 5 s blush (cheek still warm)", peak <= 45.0, f"peak {peak:.2f} C")
        for on_s, off_s, n in ((3.0, 3.0, 10), (5.0, 1.0, 10), (1.0, 0.5, 20)):
            peak = repeat_peak(on_s, off_s, n)
            check(f"surface <= 45 C, {n} repeated blushes: on {on_s:g} s / off {off_s:g} s", peak <= 45.0, f"peak {peak:.2f} C")
    a = timing_run(model, timing, None, intensity=0.5, t_end=15.0)
    check("intensity 50 % settles near half blush (0.35-0.65)", 0.35 <= a[-1, 1] <= 0.65, f"{a[-1, 1]:.2f}")

    print("Independence + physics with Samhita's expressions, neck and eyes moving:")
    traj = {}
    show = expression_tour(model)
    for with_blush in (False, True):
        data = mujoco.MjData(model)
        b = CheekBlush(model, timing) if with_blush else None
        qs, alpha_r_while_left_only = [], []
        for i in range(int(show.duration / model.opt.timestep)):
            data.ctrl[:] = show.sample(data.time)
            mujoco.mj_step(model, data)
            if b is not None and i % 10 == 0:
                b.set("l", data.time < 6.0)                # left only for the first 6 s
                b.set("r", 8.0 < data.time < 13.0)
                b.update(data.time)
                if data.time < 6.0:
                    alpha_r_while_left_only.append(model.mat_rgba[b.mat["r"], 3])
            if i % 50 == 0:
                qs.append(data.qpos.copy())
        traj[with_blush] = np.array(qs)
        if b is not None:
            for s in "lr":
                model.mat_rgba[b.mat[s], 3] = 0.0
            check("left-only phase: right cheek stays at skin colour", max(alpha_r_while_left_only) == 0.0)
    check(f"joint trajectories identical with/without blush ({show.duration:.0f} s, all 27 DOF)",
          np.array_equal(traj[False], traj[True]))

    if render_check:
        print("Rendered pixels (front camera, mid-expression; blushed = redness up vs. same frame without blush):")
        data = mujoco.MjData(model)
        r = mujoco.Renderer(model, 480, 640)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.05, 0.0, 0.455]
        cam.distance, cam.azimuth, cam.elevation = 0.45, 180.0, -3.0
        b = CheekBlush(model, timing)
        tour = expression_tour(model)
        mujoco.mj_forward(model, data)
        r.update_scene(data, cam)
        r.render()                                                 # warm-up: first frame differs slightly
        samples, eye_changes = {}, []
        schedule = [(0.5, None, "off"), (1.0, ("both", True), None), (3.5, None, "on (2.5 s)"),
                    (4.0, ("both", False), None), (4.0 + 1.0, None, "1 s after off"),
                    (4.0 + 9.0, None, "9 s after off"), (13.5, ("l", True), None), (16.5, None, "left only"),
                    (16.5, ("l", False), None), (26.5, ("r", True), None), (29.5, None, "right only")]
        t = 0.0
        for at, action, label in schedule:
            while t < at:
                data.ctrl[:] = tour.sample(min(t, 3.0))            # hold an expression pose
                mujoco.mj_step(model, data)
                t = data.time
                b.update(t)
            if action:
                b.set(*action)
            if label:
                samples[label], ec, neye = blush_effect(model, data, r, cam, b)
                eye_changes.append(ec)
        for k, v in samples.items():
            print(f"    {k:<14} blushed pixels  image-left {v[0]:6d}  image-right {v[1]:6d}")
        on, off0 = samples["on (2.5 s)"], samples["off"]
        check("blush visibly appears on both cheeks when activated", sum(off0) == 0 and min(on) > 200,
              f"{off0} -> {on} blushed pixels (image-left, image-right)")
        gone = samples["9 s after off"]
        check("blush visibly fades after deactivation", sum(gone) <= 0.01 * sum(on),
              f"{sum(samples['1 s after off'])} at 1 s, {sum(gone)} at 9 s")
        # the camera faces the robot, so the robot's LEFT cheek is on the image RIGHT
        lo, ro = samples["left only"], samples["right only"]
        check("left-only blush appears on the robot's left cheek only", lo[1] > 200 and lo[0] == 0, f"{lo}")
        check("right-only blush appears on the robot's right cheek only", ro[0] > 200 and ro[1] == 0, f"{ro}")
        check("eyes: rendered colour unchanged by the blush (<= 3/255, GPU rounding)", max(eye_changes) <= 3,
              f"max change {max(eye_changes)}/255 over {neye} eye pixels")
        for s in "lr":
            model.mat_rgba[b.mat[s], 3] = 0.0
    print("VALIDATION", "PASSED" if ok else "FAILED")
    return ok


# --------------------------------------------------------------------------- video + screenshots
VIDEO_EVENTS = [
    (0.0, None, "Samhita's face, cheeks at rest (normal face colour)"),
    (1.0, ("both", True), "Blush ON, both cheeks: 12 W overdrive, then hold"),
    (4.5, None, "Blush holds while expressions, neck and eyes move"),
    (9.0, ("both", False), "Blush OFF after a short blush: fades back"),
    (17.0, ("l", True), "LEFT cheek only (independent control)"),
    (21.0, ("l", False), "Left OFF: fades back"),
    (29.0, ("r", True), "RIGHT cheek only"),
    (33.0, ("intensity", 0.45), "Both cheeks at 45 % intensity"),
    (33.0, ("l", True), None),
    (38.0, ("both", False), "Both OFF: fade back to the normal face colour"),
    (48.0, None, "end"),
]


def video_motion(model) -> Motion:
    E = EXPRESSIONS
    k = [(0.0, {}), (4.0, {}),
         (5.0, dict(E["smile"], neck_yaw=0.35, left_eye_yaw=0.2, right_eye_yaw=0.2)),
         (6.2, dict(E["surprised"], neck_yaw=-0.3, neck_pitch=0.1)),
         (7.4, dict(E["squint"], neck_roll=0.15)),
         (8.6, {}),
         (10.0, dict(E["disgust"], neck_pitch=-0.15)),
         (11.5, dict(E["frown"], neck_yaw=0.25, left_eye_pitch=0.15, right_eye_pitch=0.15)),
         (13.0, dict(E["smile"])), (15.0, {}),
         (18.5, dict(E["smile"], neck_yaw=-0.3)), (20.5, dict(neck_yaw=0.3)), (22.5, {}),
         (24.5, dict(E["surprised"])), (26.5, {}),
         (30.5, dict(E["smile"], neck_yaw=0.3)), (32.5, {}), (35.0, dict(E["squint"], neck_yaw=-0.2)),
         (37.0, {}), (48.0, {})]
    return Motion(model, k)


class OffscreenRenderer:
    def __init__(self, model, width, height):
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, height)
        self.gl = mujoco.GLContext(width, height)
        self.gl.make_current()
        self.scn = mujoco.MjvScene(model, maxgeom=2000)
        self.con = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_100)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.con)
        self.opt, self.pert = mujoco.MjvOption(), mujoco.MjvPerturb()
        self.rect = mujoco.MjrRect(0, 0, width, height)
        self.buf = np.empty((height, width, 3), np.uint8)
        self.model = model

    def frame(self, data, cam, overlay=None, figure=None):
        mujoco.mjv_updateScene(self.model, data, self.opt, self.pert, cam, mujoco.mjtCatBit.mjCAT_ALL, self.scn)
        mujoco.mjr_render(self.rect, self.scn, self.con)
        if figure is not None:
            mujoco.mjr_figure(figure[0], figure[1], self.con)
        for font, grid, a, b in overlay or []:
            mujoco.mjr_overlay(font, grid, self.rect, a, b, self.con)
        mujoco.mjr_readPixels(self.buf, None, self.rect, self.con)
        return np.flipud(self.buf).copy()


def _write_png(path: Path, img: np.ndarray) -> None:
    import struct
    import zlib
    h, w, _ = img.shape
    raw = b"".join(b"\0" + img[i].tobytes() for i in range(h))

    def chunk(tag, d):
        return struct.pack(">I", len(d)) + tag + d + struct.pack(">I", zlib.crc32(tag + d) & 0xFFFFFFFF)

    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def record(model, out: Path, timing: str, shots: Path | None, width=1280, height=720, fps=30) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("ffmpeg not found on PATH (needed for --record)")
    data = mujoco.MjData(model)
    motion = video_motion(model)
    blush = CheekBlush(model, timing)
    ren = OffscreenRenderer(model, width, height)
    cams = {}
    for name, az in (("three_quarter", 215.0), ("front", 180.0)):
        c = mujoco.MjvCamera()
        c.lookat[:] = [0.04, 0.0, 0.46]
        c.distance, c.azimuth, c.elevation = 0.32, az, -4.0
        cams[name] = c
    fig = mujoco.MjvFigure()
    mujoco.mjv_defaultFigure(fig)
    fig.title = b"cheek surface temperature (C)" if timing == "thermal" else b"blush level"
    fig.flg_extend = 0
    fig.range[0][:] = (-10.0, 0.0)
    fig.range[1][:] = (28.0, 46.0) if timing == "thermal" else (0.0, 1.0)
    fig.gridsize[:] = (3, 4)
    fig.figurergba[:] = (0.1, 0.1, 0.12, 0.6)
    fig.linergb[0][:] = (1.0, 0.45, 0.5)
    fig.linergb[1][:] = (0.5, 0.75, 1.0)
    fig.linergb[2][:] = (0.7, 0.7, 0.7)
    fig.linename[0], fig.linename[1] = b"left", b"right"
    fig_rect = mujoco.MjrRect(width - 430, 20, 410, 260)
    hist = []

    proc = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
                             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out)], stdin=subprocess.PIPE)
    events, caption = list(VIDEO_EVENTS), ""
    duration = VIDEO_EVENTS[-1][0]
    steps = round(1 / fps / model.opt.timestep)
    for frame in range(int(duration * fps)):
        t = frame / fps
        while events and events[0][0] <= t:
            _, action, cap = events.pop(0)
            caption = caption if cap in ("end", None) else cap
            if action:
                if action[0] == "intensity":
                    blush.set_intensity(action[1])
                else:
                    blush.set(*action)
        for _ in range(steps):
            data.ctrl[:] = motion.sample(data.time)
            mujoco.mj_step(model, data)
        blush.update(data.time)
        cl, cr = blush.cheeks["l"], blush.cheeks["r"]
        val = (lambda c: c.surface_temp) if timing == "thermal" else (lambda c: c.s.blush)
        hist.append((data.time, val(cl), val(cr)))
        h = [p for p in hist if p[0] >= data.time - 10.0]
        for k in (0, 1):
            fig.linepnt[k] = len(h)
            for i, p in enumerate(h):
                fig.linedata[k][2 * i], fig.linedata[k][2 * i + 1] = p[0] - data.time, p[1 + k]
        if timing == "thermal":
            pts = [(-10, VIS_BAND[0]), (0, VIS_BAND[0]), (0, VIS_BAND[1]), (-10, VIS_BAND[1]), (-10, VIS_BAND[0])]
            fig.linepnt[2] = len(pts)
            for i, (x, y) in enumerate(pts):
                fig.linedata[2][2 * i], fig.linedata[2][2 * i + 1] = x, y
            fig.linename[2] = b"visible band"
        overlay = [(mujoco.mjtFont.mjFONT_BIG, mujoco.mjtGridPos.mjGRID_TOPLEFT, caption, f"t = {t:4.1f} s"),
                   (mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, *status_text(blush))]
        img = ren.frame(data, cams["three_quarter"], overlay, (fig_rect, fig))
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise SystemExit("ffmpeg failed")
    ren.gl.free()
    print(f"wrote {out} ({duration:.0f} s, {width}x{height} @ {fps} fps, {timing} timing)")
    if shots:
        screenshots(model, shots, timing)


SHOT_CASES = {"off": (), "both": ("l", "r"), "left_only": ("l",), "right_only": ("r",)}


def screenshots(model, out: Path, timing: str = "thermal", width=800, height=900) -> None:
    """Front + three-quarter stills, neutral pose, each blush case at steady state (full intensity)."""
    out.mkdir(parents=True, exist_ok=True)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    r = mujoco.Renderer(model, height, width)
    views = {}
    for name, az in (("front", 180.0), ("three_quarter", 215.0), ("three_quarter_right", 145.0)):
        c = mujoco.MjvCamera()
        c.lookat[:] = [0.05, 0.0, 0.455]
        c.distance, c.azimuth, c.elevation = 0.27, az, -3.0
        views[name] = c
    r.update_scene(data, views["front"])
    r.render()                                         # warm-up frame
    for case, sides in SHOT_CASES.items():
        b = CheekBlush(model, timing)
        for s in sides:
            b.set(s, True)
        for i in range(1, 801):                        # 8 s: past the overdrive, settled in the hold
            b.update(0.01 * i)
        for vname, cam in views.items():
            r.update_scene(data, cam)
            _write_png(out / f"{case}_{vname}.png", r.render())
    for s in "lr":
        model.mat_rgba[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, f"blush_{s}"), 3] = 0.0
    print(f"wrote {len(views) * len(SHOT_CASES)} screenshots to {out} (blush at full intensity, steady state)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--headless", action="store_true", help="validate (timing, independence, rig unchanged, pixels)")
    g.add_argument("--record", metavar="OUT.mp4", help="render the demo video (needs ffmpeg)")
    p.add_argument("--shots", metavar="DIR", help="save front/three-quarter stills: off, both, left only, right only")
    p.add_argument("--no-render-check", action="store_true", help="with --headless: skip the rendered-pixel check")
    p.add_argument("--motion", action="store_true", help="interactive: start with scripted motion playing")
    p.add_argument("--timing", choices=("thermal", "simple"), default="thermal")
    p.add_argument("--model", default=str(MODEL_PATH))
    args = p.parse_args()
    model = mujoco.MjModel.from_xml_path(args.model)
    require_thermochromic(model)
    if args.headless:
        sys.exit(0 if run_headless(model, args.timing, not args.no_render_check) else 1)
    if args.record:
        record(model, Path(args.record), args.timing, Path(args.shots) if args.shots else None)
        return
    if args.shots:
        screenshots(model, Path(args.shots), args.timing)
        return
    run_interactive(model, mujoco.MjData(model), args.timing, args.motion)


if __name__ == "__main__":
    main()
