"""Samhita's skinned MuJoCo head (rig/robotic_head_rig.xml) as the target for A2F motion.

Reused read-only from VERA: ``speech_ai.embodiment`` (rig path, 27 channel names, ranges, speed
limits, gravity-compensated compile). The rig file is loaded unmodified; the only load-time change
is the gravity compensation that embodiment.compile_rig documents (stands in for servo holding torque).

``simulate`` streams 60 Hz joint targets through per-channel speed limits into the position
actuators at the rig's 2 ms physics step and returns the measured joint trajectory, so every
metric reflects what the simulated robot actually did, not what was commanded.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root (read-only import of speech_ai)
from speech_ai.embodiment import CHANNELS, GROUPS, RANGES, RIG_PATH, SCALE, SIM_LIMITS, UNITS, compile_rig, eye_axes  # noqa: E402

LOW = SIM_LIMITS[:, 1].astype(np.float64)
HIGH = SIM_LIMITS[:, 2].astype(np.float64)
SPEED = SIM_LIMITS[:, 3].astype(np.float64)
CAMERAS = {
    "front": {"lookat": (0.07, 0.0, 0.465), "distance": 0.30, "azimuth": 180.0, "elevation": -4.0},
    "three_quarter": {"lookat": (0.06, 0.0, 0.47), "distance": 0.42, "azimuth": 162.0, "elevation": -6.0},  # G/R demo view
    "mouth": {"lookat": (0.085, 0.0, 0.43), "distance": 0.20, "azimuth": 180.0, "elevation": -2.0},
}


def channel(name: str) -> int:
    return CHANNELS.index(name)


class Rig:
    def __init__(self):
        import mujoco

        self.mj = mujoco
        self.model = compile_rig()
        self.data = mujoco.MjData(self.model)
        joints = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, c) for c in CHANNELS]
        self.qadr = np.array([self.model.jnt_qposadr[j] for j in joints])
        self.vadr = np.array([self.model.jnt_dofadr[j] for j in joints])
        self.act = np.array([next(a for a in range(self.model.nu) if self.model.actuator_trnid[a, 0] == j)
                             for j in joints])
        self.joint_body = np.array([self.model.jnt_bodyid[j] for j in joints])
        self._landmarks()

    LANDMARK_BONES = {"upper_lip": "upper_lip_center_bone", "lower_lip": "lower_lip_center_bone",
                      "mouth_left": "mouth_left_corner_bone", "mouth_right": "mouth_right_corner_bone",
                      "brow_left": "left_brow_bone", "brow_right": "right_brow_bone",
                      "lid_left": "left_eyelid_bone", "lid_right": "right_eyelid_bone", "chin": "chin_bone"}

    def _landmarks(self):
        """One skin surface vertex per bone: the front-most vertex within 4 mm (y, z) of the bone."""
        m = self.model
        verts = m.skin_vert.reshape(-1, 3)
        self.bone_bodies = list(m.skin_bonebodyid)
        nb = m.skin_bonenum[0]
        idx = []
        for name, body in self.LANDMARK_BONES.items():
            pos = m.skin_bonebindpos[self.bone_bodies.index(m.body(body).id)]
            near = np.flatnonzero(np.linalg.norm(verts[:, 1:] - pos[1:], axis=1) < 0.004)
            idx.append(near[np.argmax(verts[near, 0])])
        self.landmark_names = tuple(self.LANDMARK_BONES)
        self.landmark_idx = np.array(idx)
        w = np.zeros((len(idx), nb))
        for b in range(nb):
            a, n = m.skin_bonevertadr[b], m.skin_bonevertnum[b]
            ids, ws = m.skin_bonevertid[a:a + n], m.skin_bonevertweight[a:a + n]
            for k, v in enumerate(idx):
                hit = np.flatnonzero(ids == v)
                if len(hit):
                    w[k, b] = ws[hit[0]]
        self.landmark_w = w / w.sum(1, keepdims=True)
        self.landmark_bind = verts[self.landmark_idx].astype(np.float64)

    def skin_landmarks(self) -> np.ndarray:
        """Current world positions of the landmark vertices (MuJoCo's linear blend skinning)."""
        from scipy.spatial.transform import Rotation

        m, d = self.model, self.data
        out = np.zeros((len(self.landmark_idx), 3))
        for b, body in enumerate(self.bone_bodies):
            wb = self.landmark_w[:, b]
            if not wb.any():
                continue
            bind_r = Rotation.from_quat(m.skin_bonebindquat[b][[1, 2, 3, 0]])
            cur_r = Rotation.from_quat(d.xquat[body][[1, 2, 3, 0]])
            local = bind_r.inv().apply(self.landmark_bind - m.skin_bonebindpos[b])
            out += wb[:, None] * (cur_r.apply(local) + d.xpos[body])
        return out

    def simulate(self, targets: np.ndarray, fps: float, video: Path | None = None, audio: Path | None = None,
                 camera: str = "front", size: int = 480, overlay=None, render_fps: int = 30, measure_gaze=False,
                 *, shadows=True, reflections=True) -> dict:
        """Drive the rig with ``targets`` [T, 27] (physical units) sampled at ``fps``.

        Returns measured qpos [T, 27] at the target timestamps plus constraint statistics.
        ``overlay(frame_index_in_targets, rgb_image) -> rgb_image`` may annotate rendered frames.
        """
        mj, m, d = self.mj, self.model, self.data
        mj.mj_resetData(m, d)
        mj.mj_forward(m, d)
        total_steps = 0
        dt = m.opt.timestep
        wanted_raw = np.asarray(targets, np.float64)
        wanted = np.clip(wanted_raw, LOW, HIGH)
        current = np.zeros(len(CHANNELS))
        measured = np.zeros_like(wanted)
        landmarks = np.zeros((len(wanted), len(self.landmark_idx), 3))
        axes = np.empty((len(wanted), 2, 3)) if measure_gaze else None
        rate_limited = np.zeros(len(CHANNELS))
        renderer = pipe = scratch = None
        if video is not None:
            video = Path(video)
            video.parent.mkdir(parents=True, exist_ok=True)
            scratch = TemporaryDirectory(dir=video.parent, prefix=".render-")
            renderer = mj.Renderer(m, height=size, width=size)
            cam = mj.MjvCamera()
            cam.type = mj.mjtCamera.mjCAMERA_FREE
            spec = CAMERAS[camera]
            cam.lookat[:] = spec["lookat"]
            cam.distance, cam.azimuth, cam.elevation = spec["distance"], spec["azimuth"], spec["elevation"]
            silent = Path(scratch.name) / "v.mp4"
            width = size if overlay is None else overlay(None, None)
            pipe = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                     "-s", f"{width}x{size}", "-r", str(render_fps), "-i", "pipe:0", "-c:v", "libx264",
                                     "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p", str(silent)],
                                    stdin=subprocess.PIPE)
        frames_out = 0
        for t in range(len(wanted)):
            while d.time < (t + 1) / fps - 1e-9:  # time-based, so any fps stays in sync with audio
                if pipe is not None and d.time + 1e-9 >= frames_out / render_fps:
                    renderer.update_scene(d, camera=cam)
                    if not shadows:
                        renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
                    if not reflections:
                        renderer.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = False
                    rgb = renderer.render()
                    if overlay is not None:
                        rgb = overlay(min(t, len(wanted) - 1), rgb)
                    pipe.stdin.write(np.ascontiguousarray(rgb).tobytes())
                    frames_out += 1
                step = np.clip(wanted[t] - current, -SPEED * dt, SPEED * dt)
                rate_limited += np.abs(step) < np.abs(wanted[t] - current) - 1e-12
                current += step
                d.ctrl[self.act] = current
                mj.mj_step(m, d)
                total_steps += 1
            measured[t] = d.qpos[self.qadr]
            landmarks[t] = self.skin_landmarks()
            if axes is not None:
                mj.mj_kinematics(m, d)
                axes[t] = eye_axes(m, d)
        report ={"frames": len(wanted), "fps": fps, "finite": bool(np.isfinite(measured).all()),
                  "range_clipped_fraction": dict(zip(CHANNELS, np.round(
                      ((wanted_raw < LOW - 1e-9) | (wanted_raw > HIGH + 1e-9)).mean(0), 4).tolist())),
                  "rate_limited_fraction": dict(zip(CHANNELS, np.round(rate_limited / max(total_steps, 1), 4)
                                                    .tolist()))}
        if pipe is not None:
            pipe.stdin.close()
            pipe.wait()
            renderer.close()
            mux = ["-i", str(audio), "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-shortest"] if audio else []
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(silent), *mux, "-c:v", "copy",
                            "-movflags", "+faststart", str(video)], check=True)
            scratch.cleanup()
            report["video"] = str(video)
        return {"measured": measured, "commanded": wanted, "landmarks": landmarks, "report": report,
                **({"eye_axis": axes} if axes is not None else {})}


def lip_aperture(landmarks: np.ndarray, names=tuple(Rig.LANDMARK_BONES)) -> np.ndarray:
    """Measured upper-to-lower lip-center distance on the deformed rig skin, minus its rest value (m)."""
    gap = np.linalg.norm(landmarks[:, names.index("upper_lip")] - landmarks[:, names.index("lower_lip")], axis=1)
    return gap - gap[0]
