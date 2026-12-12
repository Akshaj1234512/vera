"""Record a prepared pair as FLAME, Kian, and a synchronized comparison."""

import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import wave

import numpy as np

from .pose_preview import EYES, NECK
from .render_flame import record as record_flame
from ..simulator.motion import Motion, load_head, load_motion
from ..simulator.playback import record as record_kian


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", *map(str, args)], check=True)


def render_pair(source, size=360):
    audio = source / "conversation.wav"
    head = load_head()
    motions = [load_motion(source / f"speaker-{name}.npz", head) for name in ("a", "b")]
    if motions[0].fps != motions[1].fps or motions[0].duration != motions[1].duration:
        raise ValueError("Both Kian trajectories must share a frame rate and duration")
    with TemporaryDirectory(prefix=".flame-render-", dir=source) as work:
        silent = Path(work) / "flame.mp4"
        record_flame([source / "flame-a.npz", source / "flame-b.npz"], silent, size)
        ffmpeg("-i", silent, "-i", audio, "-map", "0:v:0", "-map", "1:a:0",
               "-c:v", "copy", "-c:a", "aac", "-movflags", "+faststart",
               "-t", f"{motions[0].duration:.9f}", source / "flame.mp4")
    record_kian(head, motions, source / "kian.mp4", int(motions[0].fps), size, audio)
    layout = (
        f"[0:v]split=2[fa0][fb0];[1:v]split=2[ka0][kb0];"
        f"[fa0]crop={size}:{size}:0:0[fa];[fb0]crop={size}:{size}:{size}:0[fb];"
        f"[ka0]crop={size}:{size}:0:0[ka];[kb0]crop={size}:{size}:{size}:0[kb];"
        "[fa][ka][fb][kb]hstack=inputs=4,"
        + ",".join(f"drawtext=text='{label}':fontsize=18:fontcolor=white:box=1:boxcolor=black@0.6:"
                   f"x=({size * (2 * i + 1)}-tw)/2:y=h-30"
                   for i, label in enumerate(("FLAME A", "Kian A", "FLAME B", "Kian B"))) + "[out]"
    )
    ffmpeg("-i", source / "flame.mp4", "-i", source / "kian.mp4", "-filter_complex", layout,
           "-map", "[out]", "-map", "1:a:0", "-c:a", "copy", "-c:v", "libx264", "-preset", "fast",
           "-threads", 4, "-pix_fmt", "yuv420p", "-movflags", "+faststart", source / "flame-vs-kian.mp4")


def group_demo(source, size):
    head = load_head()
    motion = load_motion(source / "speaker-a.npz", head)
    targets = motion.targets[50:162]
    if len(targets) != 112 or motion.fps != 25:
        raise ValueError("The group demo expects a 25 fps pair containing the 2.00–6.48 s excerpt")
    lip = [name for name in head.names if "lip" in name or "mouth" in name or name == "chin_protrude"]
    groups = {"Jaw": ("jaw",), "Jaw and lips": ("jaw", *lip),
              "Lids and brows": ("eyelid_l", "eyelid_r", "brow_l", "brow_r"),
              "Head and gaze": NECK + EYES, "Full": head.names}
    motions = []
    for names in groups.values():
        ids = [head.act_id[name] for name in names]
        values = np.tile(head.model.key_ctrl[0], (len(targets), 1))
        values[:, ids] = targets[:, ids]
        motions.append(Motion(values, motion.fps))
    with TemporaryDirectory(prefix=".group-render-", dir=source) as work:
        temp = Path(work)
        with wave.open(str(source / "conversation.wav"), "rb") as original:
            original.setpos(50 * 640)
            stereo = np.frombuffer(original.readframes(112 * 640), dtype="<i2").reshape(-1, 2)
        audio = temp / "speaker.wav"
        with wave.open(str(audio), "wb") as file:
            file.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            file.writeframes(stereo[:, 0].tobytes())
        record_kian(head, motions, temp / "groups.mp4", int(motion.fps), size, audio)
        labels = ",".join(f"drawtext=text='{name}':fontsize=16:fontcolor=white:box=1:boxcolor=black@0.6:"
                          f"x=({size * (2 * i + 1)}-tw)/2:y=h-26" for i, name in enumerate(groups))
        ffmpeg("-i", temp / "groups.mp4", "-vf", labels, "-c:a", "copy", "-c:v", "libx264",
               "-threads", 4, "-movflags", "+faststart", source / "actuator-groups.mp4")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="output directory from physical.py")
    parser.add_argument("--size", default=360, type=int, help="even pixel width and height per panel")
    parser.add_argument("--groups", action="store_true", help="render only the validation actuator comparison")
    args = parser.parse_args()
    if args.size <= 0 or args.size % 2:
        parser.error("panel size must be positive and even")
    if args.groups:
        group_demo(args.directory, args.size)
    else:
        render_pair(args.directory, args.size)


if __name__ == "__main__":
    main()
