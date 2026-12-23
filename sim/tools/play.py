#!/usr/bin/env python3
"""Drive the simulated VERA head (sim face from Xingrui's CAD) from a channel trajectory and write an mp4.

Input: a (T, 16) array of normalised channel values, one row per video frame, as
  .npy  float array, columns in HeadEnv channel order (see sim/README.md), or
  .csv  comma-separated; an optional header row naming the channels (any order, a subset is
        allowed: missing channels stay at 0). Without a header, 16 columns in channel order.
Bipolar channels (neck, eye yaw/pitch, brow) take [-1, 1], 0 = neutral; unipolar channels (blink,
jaw, lips, corners) take [0, 1], 0 = rest. Values outside are clipped (with a warning).

Each row is held for 1/--fps s of simulated time, then one frame is rendered, so the video
lasts T/fps s. Full dynamics: servo targets are slew-rate limited (PLACEHOLDER: full range in
--slew-time s, default 0.1; 0 = off) and the servos then settle in ~0.1 s, so the head lags
fast commands.

Usage:
  MUJOCO_GL=egl play.py traj.npy --fps 30 [--out sim/out/traj.mp4] [--audio speech.wav]
      [--camera front|three_quarter|side|eyes|mouth] [--width 960 --height 600]
      [--show-unplaced-neck] [--slew-time 0.1] [--positions-out reached.npy] [--model sim/faces/face_c_serviceable.xml]
With --audio, the audio track is muxed in (AAC) and cut to the video length.
Overwrites --out. Needs ffmpeg on PATH.
"""
import argparse
import os
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
SIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM))
import numpy as np  # noqa: E402

from vera_sim.head_env import CAMERAS, CHANNEL_NAMES, CHANNELS, DEFAULT_SLEW_TIME_S, HeadEnv  # noqa: E402

LO = np.array([-1.0 if kind == "bipolar" else 0.0 for _, _, kind in CHANNELS])   # lower bound per channel


def load_trajectory(path: Path) -> np.ndarray:
    """(T, 16) float array in channel order."""
    if path.suffix == ".npy":
        a = np.load(path)
    elif path.suffix == ".csv":
        lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
        if not lines:
            raise ValueError(f"{path}: empty")
        first = [x.strip() for x in lines[0].split(",")]
        try:
            [float(x) for x in first]
            header = None
        except ValueError:
            header = first
            lines = lines[1:]
        rows = np.array([[float(x) for x in ln.split(",")] for ln in lines], float).reshape(len(lines), -1)
        if header is None:
            a = rows
        else:
            unknown = [h for h in header if h not in CHANNEL_NAMES]
            if unknown:
                raise ValueError(f"{path}: unknown channels {unknown}; channels are {list(CHANNEL_NAMES)}")
            if len(set(header)) != len(header):
                raise ValueError(f"{path}: repeated channel in header")
            if rows.shape[1] != len(header):
                raise ValueError(f"{path}: {rows.shape[1]} columns but {len(header)} header names")
            a = np.zeros((len(rows), len(CHANNEL_NAMES)))
            for k, h in enumerate(header):
                a[:, CHANNEL_NAMES.index(h)] = rows[:, k]
    else:
        raise ValueError(f"{path}: expected .npy or .csv")
    a = np.asarray(a, float)
    if a.ndim != 2 or a.shape[1] != len(CHANNEL_NAMES):
        raise ValueError(f"{path}: expected shape (T, {len(CHANNEL_NAMES)}), got {a.shape}")
    if len(a) == 0:
        raise ValueError(f"{path}: no frames")
    if not np.isfinite(a).all():
        raise ValueError(f"{path}: contains NaN/inf")
    return a


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trajectory", type=Path, help="(T, 16) .npy or .csv of channel values")
    ap.add_argument("--fps", type=float, required=True, help="rows (= video frames) per second")
    ap.add_argument("--out", type=Path, help="output .mp4 (default: sim/out/<trajectory name>.mp4)")
    ap.add_argument("--audio", type=Path, help="audio file to mux in (any format ffmpeg reads)")
    ap.add_argument("--camera", default="front", help=f"one of {sorted(CAMERAS)} or a model camera")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=600)
    ap.add_argument("--show-unplaced-neck", action="store_true",
                    help="draw the 32 V5 neck meshes that are not at their joints (hidden by default)")
    ap.add_argument("--slew-time", type=float, default=DEFAULT_SLEW_TIME_S,
                    help="seconds for a full-range move (slew-rate limit; PLACEHOLDER, 0 = off)")
    ap.add_argument("--positions-out", type=Path, help="also save the reached (T, 16) channel positions (.npy)")
    ap.add_argument("--model", type=Path, help="MJCF (default: sim/faces/face_c_serviceable.xml)")
    a = ap.parse_args(argv)
    if a.fps <= 0:
        ap.error("--fps must be > 0")
    if a.width % 2 or a.height % 2:
        ap.error("--width and --height must be even (yuv420p)")
    if a.audio and not a.audio.exists():
        ap.error(f"--audio {a.audio} not found")
    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg not found on PATH")

    traj = load_trajectory(a.trajectory)
    clipped = (traj < LO) | (traj > 1.0)
    if clipped.any():
        bad = [CHANNEL_NAMES[i] for i in np.nonzero(clipped.any(0))[0]]
        warnings.warn(f"{int(clipped.sum())} values outside the channel range were clipped ({', '.join(bad)})")
    T = len(traj)
    if a.out is None:
        a.out = SIM / "out" / (a.trajectory.stem + ".mp4")
    a.out.parent.mkdir(parents=True, exist_ok=True)

    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{a.width}x{a.height}", "-r", f"{a.fps:g}", "-i", "-"]
    if a.audio:
        cmd += ["-i", str(a.audio), "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "160k"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-t", f"{T / a.fps:.6f}", str(a.out)]

    reached = np.empty_like(traj)
    if a.slew_time < 0:
        ap.error("--slew-time must be >= 0")
    with HeadEnv(model_path=a.model, control_dt=1.0 / a.fps, slew_time=a.slew_time or None) as env:
        ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        try:
            for t in range(T):
                reached[t] = env.step(traj[t])
                ff.stdin.write(env.render(a.camera, a.width, a.height,
                                          show_unplaced_neck=a.show_unplaced_neck).tobytes())
        finally:
            ff.stdin.close()
            rc = ff.wait()
    if rc:
        sys.exit(f"ffmpeg failed (exit {rc})")
    if a.positions_out:
        np.save(a.positions_out, reached)
    print(f"wrote {a.out}: {T} frames at {a.fps:g} fps ({T / a.fps:.2f} s)"
          + (f", audio {a.audio}" if a.audio else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
