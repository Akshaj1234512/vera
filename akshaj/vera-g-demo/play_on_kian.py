"""Play Rishabh's G output (27 joints on Samhita's rig) on Kian's VERA head (11 joints).

G was trained for Samhita's rig, so it runs there closed-loop first (gr-replay writes
realized-motion.npz). This script maps the realized joint motion onto Kian's head:

  Samhita (G output)              -> Kian head.xml
  neck_yaw  (+ = robot's left)    -> neck_yaw   (same sign)
  neck_pitch (+ = look up)        -> neck_pitch (+ = nod down, so negated)
  neck_roll                       -> (no joint, dropped)
  *_eye_yaw  (+ = left)           -> eye_yaw_*  (same sign)
  *_eye_pitch (+ = up)            -> eye_pitch_* (+ = down, so negated)
  *_brow_raise (m, -4..+10 mm)    -> brow_* (rad, -0.016..+0.032), scaled by fraction of range
  *_eyelid_close (m, -12 mm=shut) -> eyelid_* (rad, 0.78 = shut), scaled
  jaw_open (rad)                  -> jaw (rad, same sign)
  mouth, lips, cheeks, nose, chin -> (no joints on Kian's head, dropped)

Modes:
  viewer : interactive MuJoCo viewer (needs DISPLAY), plays in real time, optional --loop
  video  : offscreen MP4 of Kian's head next to the human's video, with both speakers' audio
"""

import argparse
import subprocess
import tempfile
import time
from pathlib import Path

import mujoco
import numpy as np

HEAD_XML = Path("/data/akshaj/vera/simulation/head.xml")


JAW = {"gate": None, "from": None, "closed": -0.034, "gain": 1.8, "lead_s": 0.0, "source": "robot_q"}


def kian_targets(motion: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    z = np.load(motion, allow_pickle=True)
    t = z["time_s"]
    if "kian_names" in z:                     # already Kian actuator commands (deploy_kian.py): use as-is
        return t, {str(n): z["kian_q"][:, i] for i, n in enumerate(z["kian_names"])}
    # source "commanded_q" avoids running the motion through two simulated servos (rig + Kian)
    q = {str(c): z[JAW["source"]][:, i] for i, c in enumerate(z["channels"])}

    def scaled(x, neg_src, pos_src, neg_dst, pos_dst):
        return np.where(x >= 0, x / pos_src * pos_dst, x / neg_src * neg_dst)

    out = {
        "neck_yaw": q["neck_yaw"],
        "neck_pitch": -q["neck_pitch"],
        "eye_yaw_l": q["left_eye_yaw"],
        "eye_yaw_r": q["right_eye_yaw"],
        "eye_pitch_l": -q["left_eye_pitch"],
        "eye_pitch_r": -q["right_eye_pitch"],
        "brow_l": scaled(q["left_brow_raise"], 0.004, 0.010, 0.016, 0.032),
        "brow_r": scaled(q["right_brow_raise"], 0.004, 0.010, 0.016, 0.032),
        "eyelid_l": np.clip(-q["left_eyelid_close"] / 0.012, -0.1, 1) * 0.78,
        "eyelid_r": np.clip(-q["right_eyelid_close"] / 0.012, -0.1, 1) * 0.78,
        "jaw": q["jaw_open"],
    }
    if JAW["from"] is not None:
        # Jaw straight from the generated 21-channel motion: re-zeroed at the CLOSED level (the normalized
        # channel is median-centred, so clipping at 0 shut the jaw for half of every sentence), scaled to
        # Kian's 0..0.45 rad jaw, and shifted earlier by lead_s to cancel Kian's jaw-servo delay.
        d = np.load(JAW["from"], allow_pickle=True)
        ch = [str(c) for c in d["channels"]]
        raw = 0.32 * d["human"][:, ch.index("jaw_drop")] + 0.06 * d["human"][:, ch.index("lower_lip_depressor")]
        jaw = np.clip((raw - JAW["closed"]) * JAW["gain"], 0, 0.45)
        if JAW["gate"] is not None:
            # The robot knows when its OWN voice is silent: ease the jaw closed in pauses between phrases.
            import wave
            with wave.open(str(JAW["gate"])) as wf:
                sr, ch_n = wf.getframerate(), wf.getnchannels()
                w = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float32) / 32768
            w = w[::ch_n]
            hop = sr // 50                                                     # 20 ms frames
            n = len(w) // hop
            db = 20 * np.log10(np.sqrt(np.mean(w[:n * hop].reshape(n, hop) ** 2, 1)) + 1e-6)
            g = np.clip((db + 50) / 10, 0, 1)                                  # -50 dB -> closed, -40 dB -> free
            g = np.array([g[max(0, k - 4):k + 3].max() for k in range(n)])     # ~80 ms hang-over, 40 ms pre-open
            g = np.convolve(g, np.ones(3) / 3, "same")
            jaw = jaw * np.interp(d["time_s"], np.arange(n) * hop / sr, g)
        out["jaw"] = np.interp(t + JAW["lead_s"], d["time_s"], jaw)
    return t, out


class Player:
    def __init__(self, motion: Path, start: float, duration: float | None):
        self.model = mujoco.MjModel.from_xml_path(str(HEAD_XML))
        self.data = mujoco.MjData(self.model)
        t, targets = kian_targets(motion)
        end = t[-1] if duration is None else min(t[-1], start + duration)
        keep = (t >= start) & (t <= end)
        self.t = t[keep] - start
        self.targets = {k: v[keep] for k, v in targets.items()}
        self.act = {k: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, k) for k in self.targets}
        self.length = float(self.t[-1])

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.set_ctrl(0.0)
        for name, aid in self.act.items():  # start at the first pose
            jid = self.model.actuator_trnid[aid, 0]
            self.data.qpos[self.model.jnt_qposadr[jid]] = self.data.ctrl[aid]
        mujoco.mj_forward(self.model, self.data)

    def set_ctrl(self, s: float):
        for name, aid in self.act.items():
            lo, hi = self.model.actuator_ctrlrange[aid]
            self.data.ctrl[aid] = np.clip(np.interp(s, self.t, self.targets[name]), lo, hi)

    def step_to(self, s: float):
        self.set_ctrl(s)
        while self.data.time < s:
            mujoco.mj_step(self.model, self.data)


def run_viewer(p: Player, loop: bool, label: str):
    import mujoco.viewer

    with mujoco.viewer.launch_passive(p.model, p.data) as v:
        while v.is_running():
            p.reset()
            wall0 = time.perf_counter()
            while v.is_running():
                s = time.perf_counter() - wall0
                if s > p.length:
                    break
                with v.lock():
                    p.step_to(s)
                    try:
                        v.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT, label, f"t = {s:5.1f} / {p.length:.0f} s"))
                    except Exception:
                        pass
                v.sync()
                time.sleep(0.005)
            if not loop:
                while v.is_running():
                    time.sleep(0.05)
                break


def fixed_camera(p: Player, name: str) -> mujoco.MjvCamera:
    """A still camera at the named camera's position, aimed at the head's REST pose (the XML cameras use
    mode="targetbody" and swing with the head, which makes the background move)."""
    mujoco.mj_forward(p.model, p.data)
    cid = mujoco.mj_name2id(p.model, mujoco.mjtObj.mjOBJ_CAMERA, name)
    pos = p.data.cam_xpos[cid].copy()
    look = p.data.xpos[mujoco.mj_name2id(p.model, mujoco.mjtObj.mjOBJ_BODY, "head")].copy()
    f = (look - pos) / np.linalg.norm(look - pos)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = look
    cam.distance = float(np.linalg.norm(look - pos))
    cam.azimuth = float(np.degrees(np.arctan2(f[1], f[0])))
    cam.elevation = float(np.degrees(np.arcsin(f[2])))
    return cam


SIZE = (720, 720)   # (width, height) of the robot render; --size overrides


def run_video(p: Player, out: Path, human_video: Path | None, audio: list[Path], start: float, camera: str):
    fps, (W, H) = 25, SIZE
    r = mujoco.Renderer(p.model, height=H, width=W)
    frames = int(p.length * fps)
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "head.mp4"
        enc = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
                                "-pix_fmt", "yuv420p", str(raw)], stdin=subprocess.PIPE)
        p.reset()
        view = fixed_camera(p, camera[:-len("_fixed")]) if camera.endswith("_fixed") else camera
        for i in range(frames):
            p.step_to(i / fps)
            r.update_scene(p.data, camera=view)
            enc.stdin.write(r.render().tobytes())
        enc.stdin.close()
        enc.wait()

        cmd = ["ffmpeg", "-loglevel", "error", "-y"]
        inputs, n = [], 0
        if human_video:
            cmd += ["-ss", str(start), "-t", str(p.length), "-i", str(human_video)]
            n += 1
        cmd += ["-i", str(raw)]
        head_idx = n
        n += 1
        audio_idx = []
        for a in audio:
            cmd += ["-ss", str(start), "-t", str(p.length), "-i", str(a)]
            audio_idx.append(n)
            n += 1
        filt = []
        if human_video:
            filt.append(f"[0:v]fps={fps},setpts=PTS-STARTPTS,scale={W}:{H}:force_original_aspect_ratio=decrease,"
                        f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,setsar=1[hv];"
                        f"[{head_idx}:v]fps={fps},setpts=PTS-STARTPTS,setsar=1[rv];[hv][rv]hstack=inputs=2:shortest=1[v]")
        else:
            filt.append(f"[{head_idx}:v]fps={fps},setpts=PTS-STARTPTS[v]")
        if audio_idx:
            filt.append("".join(f"[{i}:a]asetpts=PTS-STARTPTS[a{i}];" for i in audio_idx)
                        + "".join(f"[a{i}]" for i in audio_idx)
                        + f"amix=inputs={len(audio_idx)}:normalize=0:duration=shortest,loudnorm=I=-16:TP=-1.5:LRA=11[a]")
        cmd += ["-filter_complex", ";".join(filt), "-map", "[v]"]
        if audio_idx:
            cmd += ["-map", "[a]", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "160k"]
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(fps), "-t", str(p.length), str(out)]
        subprocess.run(cmd, check=True)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("motion", type=Path, help="realized-motion.npz from gr-replay")
    ap.add_argument("--mode", choices=["viewer", "video"], default="viewer")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--size", default="720x720", help="robot render size WIDTHxHEIGHT")
    ap.add_argument("--source", choices=["robot_q", "commanded_q"], default="robot_q")
    ap.add_argument("--jaw-from", type=Path, help="generated 21-channel motion to drive the jaw directly")
    ap.add_argument("--jaw-closed", type=float, default=-0.034)
    ap.add_argument("--jaw-gain", type=float, default=1.8)
    ap.add_argument("--jaw-lead-ms", type=float, default=0.0)
    ap.add_argument("--jaw-gate", type=Path, help="the robot's own speech WAV: close the jaw when it is silent")
    ap.add_argument("--duration", type=float)
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--human-video", type=Path)
    ap.add_argument("--audio", type=Path, nargs="*", default=[])
    ap.add_argument("--camera", default="front", help="XML camera name; add _fixed for a still camera (e.g. front_fixed)")
    a = ap.parse_args()
    global SIZE
    SIZE = tuple(int(v) for v in a.size.lower().split("x"))
    JAW.update({"gate": a.jaw_gate, "from": a.jaw_from, "closed": a.jaw_closed, "gain": a.jaw_gain, "lead_s": a.jaw_lead_ms / 1000,
                "source": a.source})
    p = Player(a.motion, a.start, a.duration)
    if a.mode == "viewer":
        run_viewer(p, a.loop, a.label or a.motion.parent.name)
    else:
        run_video(p, a.out, a.human_video, a.audio, a.start, a.camera)


if __name__ == "__main__":
    main()
