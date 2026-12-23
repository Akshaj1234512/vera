"""HeadEnv: the serviceable VERA head (sim face from Xingrui's CAD) behind a 16-channel normalised action space.

Channels (fixed order, see CHANNELS):
  bipolar  [-1, 1], 0 = neutral: neck_yaw, neck_pitch, neck_roll, eye_yaw_L/R, eye_pitch_L/R, brow_L/R
  unipolar [0, 1],  0 = rest:    blink_L/R, jaw, lip_upper, lip_lower, corner_L/R

Semantic signs (both sides alike):
  neck_yaw, eye_yaw  +1 = turn toward the robot's left (+x)
  neck_pitch, eye_pitch +1 = up (+z)
  neck_roll +1 = tilt toward the robot's left (crown moves +x)
  brow +1 = raise (brow tip moves up)    blink 1 = closed    jaw 1 = open
  corner 1 = full stroke (corner moves up)    lip 1 = full stroke (lip moves out, -y)

The joint sign for each channel is found from geometry when the env is built, not from names:
a small positive joint value is applied (kinematics only) and the world displacement of a probe
point on the moving body is projected on the semantic direction (PROBES). The signs are stored
in `env.signs`, the details in `env.sign_check`.

Mapping (piecewise linear about the joint's neutral, joint value 0):
  bipolar:  u = sign * c;  joint = u * hi if u >= 0 else -u * lo
            so c = +1 goes to the joint limit in the semantic + direction and c = -1 to the other
            limit, which keeps c = 0 at neutral when the range is asymmetric (neck pitch).
  unipolar: joint = c * (hi if sign > 0 else lo)   (rest = joint 0, which must be a range end)

Slew-rate limit (default on): the servo target each actuator sees moves toward the commanded
joint value by at most rate * 1 ms per physics step, rate = (hi - lo) / slew_time, i.e. a
full-range move takes slew_time. PLACEHOLDER slew_time = 0.1 s (DEFAULT_SLEW_TIME_S), chosen to
match the tuned ~0.1 s settle time; no servo speed specs are available (NOTES.md Ask Xingrui #8).
Override with HeadEnv(slew_time=...) (seconds, or {channel: seconds}); None or 0 turns it off.

Coordinates: the model is in metres; +x = robot's left, -y = out of the face, +z = up.
Headless rendering: set MUJOCO_GL=egl before importing mujoco (done here if unset).
"""
from __future__ import annotations

import math
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "faces" / "face_c_serviceable.xml"

# (channel, output joint/actuator, kind)
CHANNELS = (
    ("neck_yaw", "Yaw table pivot", "bipolar"),
    ("neck_pitch", "Pitch hinge", "bipolar"),
    ("neck_roll", "Neck roll servo", "bipolar"),
    ("eye_yaw_L", "Gaze yaw L", "bipolar"),
    ("eye_yaw_R", "Gaze yaw R", "bipolar"),
    ("eye_pitch_L", "Gaze pitch L", "bipolar"),
    ("eye_pitch_R", "Gaze pitch R", "bipolar"),
    ("blink_L", "Blink L", "unipolar"),
    ("blink_R", "Blink R", "unipolar"),
    ("brow_L", "Brow L", "bipolar"),
    ("brow_R", "Brow R", "bipolar"),
    ("jaw", "Jaw", "unipolar"),
    ("lip_upper", "Upper lip", "unipolar"),
    ("lip_lower", "Lower lip", "unipolar"),
    ("corner_L", "Corner L", "unipolar"),
    ("corner_R", "Corner R", "unipolar"),
)
CHANNEL_NAMES = tuple(c for c, _, _ in CHANNELS)

X, Z, Y = np.eye(3)[0], np.eye(3)[2], np.eye(3)[1]
# channel -> (probe point, semantic + direction in world coordinates, what it means)
PROBES = {
    "neck_yaw": ("chin", X, "chin moves toward the robot's left (+x)"),
    "neck_pitch": ("chin", Z, "chin moves up (+z)"),
    "neck_roll": ("crown", X, "crown moves toward the robot's left (+x)"),
    "eye_yaw_L": ("iris_L", X, "iris centre moves +x"),
    "eye_yaw_R": ("iris_R", X, "iris centre moves +x"),
    "eye_pitch_L": ("iris_L", Z, "iris centre moves up (+z)"),
    "eye_pitch_R": ("iris_R", Z, "iris centre moves up (+z)"),
    "blink_L": ("lid_edge_L", -Z, "lid edge moves down over the iris"),
    "blink_R": ("lid_edge_R", -Z, "lid edge moves down over the iris"),
    "brow_L": ("brow_tip_L", Z, "brow tip moves up (+z)"),
    "brow_R": ("brow_tip_R", Z, "brow tip moves up (+z)"),
    "jaw": ("chin", -Z, "chin moves down (-z)"),
    "lip_upper": ("upper_lip", -Y, "upper lip moves out of the face (-y)"),
    "lip_lower": ("lower_lip", -Y, "lower lip moves out of the face (-y)"),
    "corner_L": ("corner_L", Z, "mouth corner moves up (+z)"),
    "corner_R": ("corner_R", Z, "mouth corner moves up (+z)"),
}
# L/R pairs and the R command that mirrors an L command (x -> -x): yaw is "toward +x" on both
# sides, so a mirrored yaw needs the opposite command; every other pair takes the same command.
MIRROR_PAIRS = (("eye_yaw_L", "eye_yaw_R", -1.0), ("eye_pitch_L", "eye_pitch_R", 1.0),
                ("blink_L", "blink_R", 1.0), ("brow_L", "brow_R", 1.0), ("corner_L", "corner_R", 1.0))
# bodies of the neck chain (left out of the camera framing; their V5 meshes are mostly unplaced)
NECK_BODIES = {"Neck base", "Yaw table", "Yaw motor crank", "Yaw pushrod",
               "Pitch carrier", "Pitch motor crank", "Pitch pushrod"}
# PLACEHOLDER: seconds for a full-range move of every channel (no servo speed data; matches the
# tuned ~0.1 s settle). See NOTES.md "Placeholder physical values".
DEFAULT_SLEW_TIME_S = 0.1
GEOM_GROUP_VISUAL = 1
GEOM_GROUP_UNPLACED = 2     # build_mjcf.GEOM_GROUP_UNPLACED: the 32 unplaced V5 neck meshes
SIGN_MIN_COSINE = 0.5       # probe motion must be mostly along the semantic axis
# name -> (bodies to frame at neutral ("skull" = all but the neck chain), azimuth, elevation,
# margin, follow the head). Whole-head views are fixed in the world, so neck motion shows;
# close-ups keep their look-at point fixed to the Head chassis (the view direction stays fixed).
CAMERAS = {
    "front": ("skull", 90.0, -5.0, 1.25, False),
    "three_quarter": ("skull", 125.0, -12.0, 1.2, False),
    "side": ("skull", 180.0, 0.0, 1.2, False),
    "eyes": ({"Gaze pitch L", "Gaze pitch R", "Gaze yaw L", "Gaze yaw R", "Blink L", "Blink R",
              "Brow L", "Brow R"}, 90.0, -5.0, 1.25, True),
    "mouth": ({"Upper lip", "Lower lip", "Corner L", "Corner R", "Jaw"}, 90.0, -5.0, 1.15, True),
}


class HeadEnv:
    """MuJoCo head (sim face from Xingrui's CAD) driven by 16 normalised channels.

    env = HeadEnv(control_dt=1/30)
    pos = env.reset()
    pos = env.step({"jaw": 0.5, "eye_yaw_L": 0.3, "eye_yaw_R": 0.3})   # or a length-16 vector
    rgb = env.render("front")

    step() holds each channel's command until it is given again (a dict may name only some
    channels; a vector sets all 16). Commands are clipped to [-1, 1] / [0, 1]. Each step advances
    the physics by control_dt (1 ms physics steps; the k-th step ends at round(k*control_dt/1ms)
    physics steps after reset, so non-integer rates do not drift).
    The servo targets are slew-rate limited (see the module docstring; slew_time=None turns it off).
    """

    channel_names = CHANNEL_NAMES

    def __init__(self, model_path: str | Path | None = None, control_dt: float = 0.02,
                 settle_s: float = 0.3, slew_time: float | dict | None = DEFAULT_SLEW_TIME_S):
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL
        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)
        if control_dt < self.model.opt.timestep:
            raise ValueError(f"control_dt {control_dt} < physics timestep {self.model.opt.timestep}")
        self.control_dt = float(control_dt)
        self.settle_s = float(settle_s)
        m = self.model
        self._jid, self._aid, self._qadr = [], [], []
        self.channel_info = []
        for c, jn, kind in CHANNELS:
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
            a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, jn)
            if j < 0 or a < 0:
                raise ValueError(f"{self.model_path}: no joint/actuator {jn!r} for channel {c}")
            if m.actuator_trnid[a, 0] != j:
                raise ValueError(f"actuator {jn!r} does not drive joint {jn!r}")
            lo, hi = (float(x) for x in m.jnt_range[j])
            if not lo <= 0.0 <= hi:
                raise ValueError(f"{c}: neutral (joint 0) outside the range {lo}..{hi}")
            self._jid.append(j)
            self._aid.append(a)
            self._qadr.append(int(m.jnt_qposadr[j]))
            linear = m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE
            self.channel_info.append(dict(channel=c, joint=jn, kind=kind, lo=lo, hi=hi, linear=bool(linear),
                                          unit="m" if linear else "rad"))
        self._probes = self._make_probes()
        self.signs, self.sign_check = self._find_signs()
        for ci in self.channel_info:
            s = self.signs[ci["channel"]]
            ci["sign"] = s
            if ci["kind"] == "bipolar":
                if not ci["lo"] < 0.0 < ci["hi"]:
                    raise ValueError(f"{ci['channel']}: bipolar channel needs lo < 0 < hi")
                ci["at_minus1"], ci["at_plus1"] = (ci["lo"], ci["hi"]) if s > 0 else (ci["hi"], ci["lo"])
            else:
                full = ci["hi"] if s > 0 else ci["lo"]
                if full == 0.0:
                    raise ValueError(f"{ci['channel']}: the semantic + direction ({PROBES[ci['channel']][2]}) "
                                     f"leaves the joint range {ci['lo']}..{ci['hi']}")
                ci["at_0"], ci["at_1"] = 0.0, full
        self._lo_c = np.array([-1.0 if ci["kind"] == "bipolar" else 0.0 for ci in self.channel_info])
        self.set_slew_time(slew_time)
        self._cams = None
        self._renderers = {}
        self.reset()

    # ------------------------------------------------------------------ mapping
    def to_joint(self, channels) -> np.ndarray:
        """normalised channel values (16,) -> joint targets (rad or m)."""
        c = np.clip(np.asarray(channels, float), self._lo_c, 1.0)
        q = np.empty(len(CHANNELS))
        for i, ci in enumerate(self.channel_info):
            if ci["kind"] == "bipolar":
                u = ci["sign"] * c[i]
                q[i] = u * ci["hi"] if u >= 0 else -u * ci["lo"]
            else:
                q[i] = c[i] * ci["at_1"]
        return q

    def from_joint(self, q) -> np.ndarray:
        """joint values (16,) (rad or m) -> normalised channel values (not clipped)."""
        q = np.asarray(q, float)
        c = np.empty(len(CHANNELS))
        for i, ci in enumerate(self.channel_info):
            if ci["kind"] == "bipolar":
                u = q[i] / ci["hi"] if q[i] >= 0 else -q[i] / ci["lo"]
                c[i] = ci["sign"] * u
            else:
                c[i] = q[i] / ci["at_1"]
        return c

    # ------------------------------------------------------------------ API
    def set_slew_time(self, slew_time):
        """Seconds for a full-range move: one float for all channels, {channel: seconds} (channels
        not named keep DEFAULT_SLEW_TIME_S), or None / 0 for no limit. Sets self.slew_time
        {channel: s or None} and self.slew_rate (joint units/s, inf = unlimited)."""
        if isinstance(slew_time, dict):
            unknown = set(slew_time) - set(CHANNEL_NAMES)
            if unknown:
                raise KeyError(f"unknown channels {sorted(unknown)}")
            per = {c: slew_time.get(c, DEFAULT_SLEW_TIME_S) for c in CHANNEL_NAMES}
        else:
            per = {c: slew_time for c in CHANNEL_NAMES}
        self.slew_time, rate = {}, []
        for ci in self.channel_info:
            t = per[ci["channel"]]
            if t is not None and t < 0:
                raise ValueError(f"{ci['channel']}: slew_time must be >= 0")
            self.slew_time[ci["channel"]] = float(t) if t else None
            rate.append((ci["hi"] - ci["lo"]) / t if t else np.inf)
        self.slew_rate = np.array(rate)
        self._max_dq = self.slew_rate * self.model.opt.timestep

    def reset(self) -> np.ndarray:
        """Neutral pose, all commands at 0, then settle_s of physics so gravity sag is settled.
        Returns the normalised channel positions."""
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        self.command = np.zeros(len(CHANNELS))
        d.ctrl[:] = 0.0
        d.ctrl[self._aid] = self.to_joint(self.command)   # the slewed servo targets start at neutral
        for _ in range(int(round(self.settle_s / m.opt.timestep))):
            mujoco.mj_step(m, d)
        if not np.isfinite(d.qpos).all():
            raise FloatingPointError("non-finite state while settling at neutral")
        self._k = 0
        self._n_phys = 0
        return self.positions()

    def step(self, action) -> np.ndarray:
        """Apply a command (dict channel -> value, or a length-16 vector in CHANNELS order),
        advance control_dt, return the normalised channel positions (16,)."""
        if isinstance(action, dict):
            unknown = set(action) - set(CHANNEL_NAMES)
            if unknown:
                raise KeyError(f"unknown channels {sorted(unknown)}; channels are {CHANNEL_NAMES}")
            for k, v in action.items():
                self.command[CHANNEL_NAMES.index(k)] = float(v)
        else:
            a = np.asarray(action, float).ravel()
            if a.shape != (len(CHANNELS),):
                raise ValueError(f"action must have {len(CHANNELS)} values, got shape {np.shape(action)}")
            self.command[:] = a
        if not np.isfinite(self.command).all():
            raise ValueError("non-finite command")
        self.command = np.clip(self.command, self._lo_c, 1.0)
        m, d = self.model, self.data
        goal = self.to_joint(self.command)
        aid = self._aid
        self._k += 1
        target = int(round(self._k * self.control_dt / m.opt.timestep))
        for _ in range(target - self._n_phys):
            cur = d.ctrl[aid]
            err = goal - cur
            # lands exactly on goal once within reach (no rounding drift; slew off = plain goal)
            d.ctrl[aid] = np.where(np.abs(err) <= self._max_dq, goal,
                                   cur + np.clip(err, -self._max_dq, self._max_dq))
            mujoco.mj_step(m, d)
        self._n_phys = target
        return self.positions()

    def servo_targets(self) -> np.ndarray:
        """Current (slew-limited) servo targets as normalised channel values."""
        return self.from_joint(self.data.ctrl[self._aid])

    def positions(self) -> np.ndarray:
        """Current normalised channel positions (from the output joints; not clipped)."""
        return self.from_joint(self.data.qpos[self._qadr])

    def joint_positions(self) -> dict:
        """{channel: output joint position in deg or mm}."""
        return {ci["channel"]: self.data.qpos[a] * (1000.0 if ci["linear"] else 180.0 / math.pi)
                for ci, a in zip(self.channel_info, self._qadr)}

    @property
    def time(self) -> float:
        """seconds since reset (excludes the settle)."""
        return self._n_phys * self.model.opt.timestep

    def probe_points(self) -> dict:
        """{probe name: world position [m]} of the sign probes in the current state."""
        d = self.data
        return {n: d.xpos[b] + d.xmat[b].reshape(3, 3) @ p for n, (b, p) in self._probes.items()}

    def render(self, camera="front", width: int = 960, height: int = 600,
               show_unplaced_neck: bool = False) -> np.ndarray:
        """RGB frame (height, width, 3) uint8. camera: a preset name (CAMERAS: front,
        three_quarter, side, eyes, mouth), a camera name in the model, or a mujoco.MjvCamera.
        show_unplaced_neck: draw the 32 V5 neck meshes that are not at their joints (NOTES.md
        Ask Xingrui #9; pending a re-export). Hidden by default."""
        m = self.model
        if width > m.vis.global_.offwidth or height > m.vis.global_.offheight:
            raise ValueError(f"max render size is {m.vis.global_.offwidth}x{m.vis.global_.offheight}")
        key = (height, width)
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(m, height, width)
        r = self._renderers[key]
        opt = mujoco.MjvOption()
        opt.geomgroup[:] = 0
        opt.geomgroup[GEOM_GROUP_VISUAL] = 1
        opt.geomgroup[GEOM_GROUP_UNPLACED] = int(bool(show_unplaced_neck))
        if isinstance(camera, str):
            if camera in CAMERAS:
                camera = self._preset_camera(camera, width, height)
            elif mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, camera) < 0:
                raise KeyError(f"unknown camera {camera!r}; presets are {sorted(CAMERAS)}")
        r.update_scene(self.data, camera=camera, scene_option=opt)
        return r.render()

    def close(self):
        for r in self._renderers.values():
            r.close()
        self._renderers = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------------ internals
    def _vis_verts(self, d, geom_name):
        m = self.model
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        if g < 0:
            raise ValueError(f"{self.model_path}: no geom {geom_name!r}")
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
        return d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T

    def _make_probes(self):
        """{probe: (body id, point in body frame)} chosen on the neutral-pose geometry."""
        m = self.model
        d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d)
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731
        pts = {}
        jaw = self._vis_verts(d, "Jaw vis")
        pts["chin"] = ("Jaw", jaw[np.argmin(jaw[:, 2])])                      # lowest jaw point
        hc = self._vis_verts(d, "Head chassis vis")
        pts["crown"] = ("Head chassis", hc[np.argmax(hc[:, 2])])              # highest skull point
        for s in "LR":
            iris = self._vis_verts(d, f"Gaze pitch {s} pupil marker").mean(0)
            pts[f"iris_{s}"] = (f"Gaze pitch {s}", iris)
            lid = self._vis_verts(d, f"Blink {s} vis")
            pts[f"lid_edge_{s}"] = (f"Blink {s}", lid[np.argmin(np.linalg.norm(lid - iris, axis=1))])
            # brow tip: the brow point farthest from its hinge axis
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"Brow {s}")
            brow = self._vis_verts(d, f"Brow {s} vis")
            r = brow - d.xanchor[j]
            dist = np.linalg.norm(r - np.outer(r @ d.xaxis[j], d.xaxis[j]), axis=1)
            pts[f"brow_tip_{s}"] = (f"Brow {s}", brow[np.argmax(dist)])
            pts[f"corner_{s}"] = (f"Corner {s}", d.xpos[bid(f"Corner {s}")].copy())
        pts["upper_lip"] = ("Upper lip", d.xpos[bid("Upper lip")].copy())
        pts["lower_lip"] = ("Lower lip", d.xpos[bid("Lower lip")].copy())
        out = {}
        for n, (b, w) in pts.items():
            i = bid(b)
            out[n] = (i, d.xmat[i].reshape(3, 3).T @ (w - d.xpos[i]))
        return out

    def _find_signs(self):
        """Apply a small positive value to each output joint (kinematics only, others at 0)
        and project the probe's world displacement on the semantic direction."""
        m = self.model
        d = mujoco.MjData(m)
        signs, check = {}, {}
        for i, ci in enumerate(self.channel_info):
            c = ci["channel"]
            probe, direction, meaning = PROBES[c]
            b, p = self._probes[probe]
            delta = 1e-5 if ci["linear"] else 1e-3
            pos = []
            for q in (0.0, delta):
                d.qpos[:] = 0.0
                d.qpos[self._qadr[i]] = q
                mujoco.mj_kinematics(m, d)
                pos.append(d.xpos[b] + d.xmat[b].reshape(3, 3) @ p)
            disp = pos[1] - pos[0]
            n = float(np.linalg.norm(disp))
            if n == 0.0:
                raise ValueError(f"{c}: probe {probe} does not move with {ci['joint']}")
            cos = float(disp @ direction) / n
            if abs(cos) < SIGN_MIN_COSINE:
                raise ValueError(f"{c}: probe {probe} moves mostly off the semantic axis "
                                 f"(cos {cos:+.2f}); cannot decide the sign")
            signs[c] = 1.0 if cos > 0 else -1.0
            check[c] = dict(probe=probe, meaning=meaning, joint=ci["joint"], joint_delta=delta,
                            displacement_per_unit=(disp / delta).tolist(), cosine=cos, sign=signs[c])
        return signs, check

    def _preset_camera(self, name, width, height):
        if self._cams is None:
            self._cams = {}
            m = self.model
            d = mujoco.MjData(m)
            mujoco.mj_kinematics(m, d)
            self._cam_d = d
        key = (name, width, height)
        if key not in self._cams:
            m, d = self.model, self._cam_d
            bodies, az, el, margin, follow = CAMERAS[name]
            if bodies == "skull":
                bodies = {m.body(i).name for i in range(1, m.nbody)} - NECK_BODIES
            lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
            for g in range(m.ngeom):
                if (m.geom_group[g] == GEOM_GROUP_VISUAL and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
                        and m.body(m.geom_bodyid[g]).name in bodies):
                    mid = m.geom_dataid[g]
                    v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                    w = d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T
                    lo, hi = np.minimum(lo, w.min(0)), np.maximum(hi, w.max(0))
            cam = _fit_camera(m, lo, hi, az, el, width, height, margin)
            hc = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "Head chassis")
            local = d.xmat[hc].reshape(3, 3).T @ (cam.lookat - d.xpos[hc]) if follow else None
            self._cams[key] = (cam, hc, local)
        cam, hc, local = self._cams[key]
        if local is not None:
            d = self.data
            cam.lookat[:] = d.xpos[hc] + d.xmat[hc].reshape(3, 3) @ local
        return cam


def _fit_camera(m, lo, hi, az, el, W, H, margin):
    """Free camera at azimuth/elevation looking at the box centre, far enough that the box fits."""
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    c = 0.5 * (lo + hi)
    cam.lookat[:] = c
    cam.azimuth, cam.elevation = az, el
    tv = math.tan(math.radians(m.vis.global_.fovy) / 2)
    th = tv * W / H
    a, e = math.radians(az), math.radians(el)
    fwd = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    right = np.cross(fwd, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                        for z in (lo[2], hi[2])]) - c
    hr, hu = np.abs(corners @ right).max(), np.abs(corners @ up).max()
    cam.distance = margin * max(hr / th, hu / tv) + 0.5 * np.abs(corners @ fwd).max()
    return cam
