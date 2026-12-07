"""Kian's VERA head (``simulation/head.xml``, from the ``simulation`` branch) driven by Samhita-rig commands.

Every VERA policy in this repo (A2F, G/R, DyaPlex, observed human) emits 27 Samhita channels in physical
units. Samhita's skin barely moves: its lips part ~2 mm at most and a 20 degree jaw changes the gap by 0.3 mm.
Kian's head has 11 actuators but a scanned face whose lips open ~80 mm per radian of jaw (16 mm at 11.5
degrees), and a heavier, visibly turning neck, so the same commands read as speech and head motion.

Mapping (same as ``akshaj/vera-g-demo/play_on_kian.py``):

  Samhita                              Kian
  neck_yaw (+ = robot's left)       -> neck_yaw (same sign)
  neck_pitch (+ = look up)          -> neck_pitch (+ = nod down, negated)
  neck_roll                         -> dropped (no joint)
  *_eye_yaw / *_eye_pitch           -> eye_yaw_* (same) / eye_pitch_* (negated)
  *_brow_raise (-4..+10 mm)         -> brow_* (-0.016..+0.032 rad), scaled per side of zero
  *_eyelid_close (-12 mm = shut)    -> eyelid_* (0.78 rad = shut), scaled
  jaw_open (rad)                    -> jaw (rad, 1:1)
  lips, corners, cheeks, nose, chin -> dropped on head.xml; 1:1 (metres) on head_full.xml

``head_full.xml`` (built by ``simulation/tools/add_face_bones.py``) adds the 16 channels head.xml lacks: neck_roll
and 15 skin bones for the lips, mouth corners, cheeks, nose and chin, named and signed as Samhita's channels.
``Kian(full=True)`` / ``from_samhita(..., full=True)`` drive all 27 channels, everything from the neck up.

Use commanded targets (control.npz ``commanded_q``), not Samhita's realized joints, so the motion is not
filtered through two simulated servos.
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KIAN_XML = ROOT / "simulation" / "head.xml"
FULL_XML = ROOT / "simulation" / "head_full.xml"
ACTUATORS = ("neck_yaw", "neck_pitch", "jaw", "eyelid_l", "eyelid_r", "eye_yaw_l", "eye_pitch_l",
             "eye_yaw_r", "eye_pitch_r", "brow_l", "brow_r")
FACE_CHANNELS = ("upper_lip_raise", "upper_lip_left", "upper_lip_right", "mouth_left_corner", "mouth_right_corner",
                 "left_cheek_raise", "right_cheek_raise", "left_nostril_flare", "right_nostril_flare",
                 "left_nose_wrinkle", "right_nose_wrinkle", "lower_lip_drop", "lower_lip_left", "lower_lip_right",
                 "chin_protrude")
FULL_ACTUATORS = ACTUATORS + ("neck_roll",) + FACE_CHANNELS


def ensure_full_model() -> Path:
    """Build head_full.xml and its skins from head.xml if they are missing or older than the tool or inputs."""
    sim = ROOT / "simulation"
    outs = [FULL_XML, sim / "assets" / "scan_face_full.skn", sim / "assets" / "scan_mouth_full.skn"]
    ins = [sim / "tools" / "add_face_bones.py", KIAN_XML, sim / "assets" / "scan_face.skn",
           sim / "assets" / "scan_mouth.skn"]
    if all(o.exists() for o in outs) and min(o.stat().st_mtime for o in outs) >= max(i.stat().st_mtime for i in ins):
        return FULL_XML
    import sys
    subprocess.run([sys.executable, str(ins[0])], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    return FULL_XML


def _scaled(x, neg_src, pos_src, neg_dst, pos_dst):
    return np.where(x >= 0, x / pos_src * pos_dst, x / neg_src * neg_dst)


def from_samhita(q: np.ndarray, channels, full: bool = False) -> np.ndarray:
    """Map Samhita commands ``q`` [T, 27] with channel names ``channels`` to Kian targets [T, 11], or to all 27
    head_full.xml actuators (``FULL_ACTUATORS`` order) when ``full``."""
    q = np.asarray(q, np.float64)
    c = {str(n): q[:, i] for i, n in enumerate(channels)}
    out = {
        "neck_yaw": c["neck_yaw"],
        "neck_pitch": -c["neck_pitch"],
        "jaw": c["jaw_open"],
        "eyelid_l": np.clip(-c["left_eyelid_close"] / 0.012, -0.1, 1) * 0.78,
        "eyelid_r": np.clip(-c["right_eyelid_close"] / 0.012, -0.1, 1) * 0.78,
        "eye_yaw_l": c["left_eye_yaw"],
        "eye_pitch_l": -c["left_eye_pitch"],
        "eye_yaw_r": c["right_eye_yaw"],
        "eye_pitch_r": -c["right_eye_pitch"],
        "brow_l": _scaled(c["left_brow_raise"], 0.004, 0.010, 0.016, 0.032),
        "brow_r": _scaled(c["right_brow_raise"], 0.004, 0.010, 0.016, 0.032),
    }
    if full:
        # same axis (+x forward) and sign as Samhita; face slides share Samhita's names, signs and metres
        out.update({n: c[n] for n in ("neck_roll",) + FACE_CHANNELS})
    return np.stack([out[a] for a in (FULL_ACTUATORS if full else ACTUATORS)], 1)


class Kian:
    """MuJoCo model of Kian's head with a still camera, so head motion is visible against the background."""

    def __init__(self, xml: Path | None = None, full: bool = False):
        import mujoco

        self.mj = mujoco
        self.full = full
        xml = Path(xml) if xml is not None else (ensure_full_model() if full else KIAN_XML)
        self.actuators = FULL_ACTUATORS if full else ACTUATORS
        self.model = mujoco.MjModel.from_xml_path(str(xml))
        self.data = mujoco.MjData(self.model)
        ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in self.actuators]
        if min(ids) < 0:
            raise ValueError(f"{xml} lacks one of the actuators {self.actuators}")
        self.act = np.array(ids)
        self.low, self.high = self.model.actuator_ctrlrange[self.act].T
        joints = self.model.actuator_trnid[self.act, 0]
        self.qadr = self.model.jnt_qposadr[joints]

    def camera(self, name: str = "front", zoom: float = 1.6):
        """A free camera at the named XML camera's place, aimed at the head's rest pose. The XML cameras track
        the head body, which would cancel the neck motion we want to see."""
        mj, m, d = self.mj, self.model, self.data
        mj.mj_resetData(m, d)
        mj.mj_forward(m, d)
        pos = d.cam_xpos[mj.mj_name2id(m, mj.mjtObj.mjOBJ_CAMERA, name)].copy()
        look = d.xpos[mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "head")].copy()
        f = (look - pos) / np.linalg.norm(look - pos)
        cam = mj.MjvCamera()
        cam.type = mj.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = look
        cam.distance = float(np.linalg.norm(look - pos)) / zoom
        cam.azimuth = float(np.degrees(np.arctan2(f[1], f[0])))
        cam.elevation = float(np.degrees(np.arcsin(f[2])))
        return cam

    def simulate(self, targets: np.ndarray, fps: float, video: Path | None = None, size: int = 480,
                 camera: str = "front", render_fps: int = 25, overlay=None, zoom: float = 1.6) -> dict:
        """Drive the head with ``targets`` [T, 11] (or [T, 27] when ``full``) sampled at ``fps``; optionally write
        a silent MP4.

        ``overlay(rgb) -> rgb`` may annotate each rendered frame. Returns realized joint positions at the target
        timestamps, in ``self.actuators`` order.
        """
        mj, m, d = self.mj, self.model, self.data
        wanted = np.clip(np.asarray(targets, np.float64), self.low, self.high)
        cam = self.camera(camera, zoom) if video is not None else None
        mj.mj_resetData(m, d)
        d.qpos[self.qadr] = wanted[0]  # start at the first pose, not at rest
        d.ctrl[self.act] = wanted[0]
        mj.mj_forward(m, d)
        measured = np.zeros_like(wanted)
        renderer = pipe = scratch = None
        if video is not None:
            video = Path(video)
            video.parent.mkdir(parents=True, exist_ok=True)
            scratch = TemporaryDirectory(dir=video.parent, prefix=".render-")
            renderer = mj.Renderer(m, height=size, width=size)
            silent = Path(scratch.name) / "v.mp4"
            pipe = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                     "-s", f"{size}x{size}", "-r", str(render_fps), "-i", "pipe:0", "-c:v", "libx264",
                                     "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p", str(silent)],
                                    stdin=subprocess.PIPE)
        frames = 0
        try:
            for t in range(len(wanted)):
                d.ctrl[self.act] = wanted[t]
                while d.time < (t + 1) / fps - 1e-9:
                    if pipe is not None and d.time + 1e-9 >= frames / render_fps:
                        renderer.update_scene(d, camera=cam)
                        rgb = renderer.render()
                        pipe.stdin.write(np.ascontiguousarray(rgb if overlay is None else overlay(rgb)).tobytes())
                        frames += 1
                    mj.mj_step(m, d)
                measured[t] = d.qpos[self.qadr]
        finally:
            if pipe is not None:
                pipe.stdin.close()
                if pipe.wait():
                    raise RuntimeError("ffmpeg failed while encoding the Kian render")
                silent.replace(video)
                scratch.cleanup()
                renderer.close()
        return {"measured": measured, "frames": frames}
