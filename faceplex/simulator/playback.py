"""View or record one or more named actuator trajectories on Kian's head."""

import argparse
from math import ceil
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time


def start(head, motion):
    """Initialize at the recorded first pose so a clip can start mid-gesture."""
    import mujoco

    mujoco.mj_resetDataKeyframe(head.model, head.data, 0)
    first = motion.targets[0]
    head.data.ctrl[:] = first
    for name, actuator_id in head.act_id.items():
        head.data.qpos[head.jnt_qadr[name]] = first[actuator_id]
    mujoco.mj_forward(head.model, head.data)


def advance(model, data, motion, seconds):
    import mujoco

    while data.time + model.opt.timestep / 2 < seconds:
        data.ctrl[:] = motion.sample(data.time)
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)


def set_camera(camera, data):
    import mujoco

    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = (0.05, 0.0, data.body("head").xpos[2] - 0.014)
    camera.distance = 0.45
    camera.azimuth = 175
    camera.elevation = -2


def view(head, motion):
    import mujoco.viewer

    with mujoco.viewer.launch_passive(head.model, head.data) as viewer:
        with viewer.lock():
            set_camera(viewer.cam, head.data)
            viewer.opt.geomgroup[3] = 0
            start(head, motion)
        beginning = time.perf_counter()
        while viewer.is_running():
            elapsed = time.perf_counter() - beginning
            with viewer.lock():
                advance(head.model, head.data, motion, min(elapsed, motion.duration))
            viewer.sync()
            if elapsed >= motion.duration:
                break
            time.sleep(1 / 120)


def record(head, motions, output, fps, size, audio, *, camera_setup=set_camera, advance_pose=advance):
    import mujoco
    import numpy as np

    from .demo import HeadController

    heads = [head] + [HeadController(head.model, mujoco.MjData(head.model)) for _ in motions[1:]]
    camera = mujoco.MjvCamera()
    camera_setup(camera, head.data)
    option = mujoco.MjvOption()
    option.geomgroup[3] = 0
    for instance, motion in zip(heads, motions):
        start(instance, motion)

    frame_count = max(len(motion.targets) if motion.fps == fps else ceil(motion.duration * fps)
                      for motion in motions)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".render-") as scratch:
        temporary = Path(scratch) / "render.mp4"
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{size * len(motions)}x{size}", "-r", str(fps), "-i", "pipe:0"]
        if audio is not None:
            cmd += ["-i", str(audio), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac",
                    "-af", "asetpts=PTS-STARTPTS,apad"]
        cmd += ["-t", f"{frame_count / fps:.9f}", "-c:v", "libx264", "-preset", "fast",
                "-threads", "4", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary)]
        with mujoco.Renderer(head.model, height=size, width=size) as renderer:
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
                try:
                    for frame in range(frame_count):
                        images = []
                        for instance, motion in zip(heads, motions):
                            advance_pose(instance.model, instance.data, motion, frame / fps)
                            renderer.update_scene(instance.data, camera=camera, scene_option=option)
                            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
                            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
                            images.append(renderer.render())
                        encoder.stdin.write(np.concatenate(images, axis=1).tobytes())
                except BrokenPipeError as exc:
                    raise RuntimeError("ffmpeg stopped while encoding the recording") from exc
                encoder.stdin.close()
                if encoder.wait():
                    raise RuntimeError("ffmpeg failed to encode the recording")
        temporary.replace(output)


def print_actuators(head):
    print(f"{'actuator':25} {'joint':25} {'unit':4} {'minimum':>8} {'maximum':>8}  positive axis (x,y,z)")
    for name, actuator_id in head.act_id.items():
        model = head.model
        joint = model.actuator_trnid[actuator_id, 0]
        low, high = head.ctrl_range(name)
        axis = ", ".join(f"{value:.3g}" for value in model.jnt_axis[joint])
        print(f"{name:25} {model.joint(joint).name:25} {head.units[name]:4} {low:8g} {high:8g}  {axis}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motion", nargs="*", type=Path, help="NPZ trajectory files, in left-to-right order")
    parser.add_argument("--actuators", action="store_true", help="list actuator names, units, limits, and axes")
    parser.add_argument("--output", type=Path, help="record to this MP4 instead of opening a viewer")
    parser.add_argument("--audio", type=Path, help="prerecorded audio to add to the MP4")
    parser.add_argument("--fps", type=int, default=25, help="recording frame rate (default: 25)")
    parser.add_argument("--size", type=int, default=480, help="even pixel width and height per panel (default: 480)")
    args = parser.parse_args()

    if args.actuators and (args.motion or args.output or args.audio):
        parser.error("--actuators lists the rig only")
    if not args.motion and not args.actuators:
        parser.error("provide a motion file or use --actuators")
    if args.output is None and (len(args.motion) > 1 or args.audio):
        parser.error("comparison and audio playback require --output MP4")
    if args.output is not None:
        if args.output.suffix.lower() != ".mp4" or args.fps <= 0 or args.size <= 0 or args.size % 2:
            parser.error("recording needs an .mp4 output, positive fps, and positive even panel size")
        inputs = args.motion + ([args.audio] if args.audio else [])
        if any(path.resolve() == args.output.resolve() for path in inputs):
            parser.error("output must have a different path from the inputs")
        if shutil.which("ffmpeg") is None:
            parser.error("ffmpeg is required to record an MP4")
        if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
            os.environ.setdefault("MUJOCO_GL", "egl")

    from .motion import load_head, load_motion

    try:
        head = load_head()
        if args.actuators:
            print_actuators(head)
            return
        motions = [load_motion(path, head) for path in args.motion]
        if args.output is None:
            view(head, motions[0])
        else:
            if args.audio is not None and not args.audio.is_file():
                raise FileNotFoundError(args.audio)
            record(head, motions, args.output, args.fps, args.size, args.audio)
            print(f"Saved {args.output} | Left to right: {', '.join(path.stem for path in args.motion)}")
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
