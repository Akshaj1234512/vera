"""Render the robot conversation demo.

Left : the real interviewer (anchor) only. Frames where the anchor is not on camera show her
       last on-camera frame, dimmed, labelled "interviewer off camera" (the real guest is never shown).
Right: Kian's head driven by G <- DyaPlex-lite generated motion (no recording of the guest used).
Audio: anchor questions + the robot's PersonaPlex voice. Captions: who says what.

usage: render_conversation.py REALIZED_MOTION.npz OUT.mp4 [--start S --duration D --label TEXT]
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
FPS, H, W = 25, 720, 720


def srt_time(t):
    h, r = divmod(max(t, 0), 3600)
    m, s = divmod(r, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int(round((s % 1) * 1000)):03d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("motion", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=411.0)
    ap.add_argument("--label", default="Robot (own generated face + own PersonaPlex voice)")
    a = ap.parse_args()
    s0, s1 = a.start, a.start + a.duration

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # --- interviewer panel
        am = np.load(HERE / "anchor_motion.npz")
        visible, vfps = am["human_valid"] > 0.5, float(am["fps"])
        cap = cv2.VideoCapture(str(HERE / "interview.mp4"))
        cap.set(cv2.CAP_PROP_POS_MSEC, s0 * 1000)
        writer = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                   "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                                   str(tmp / "anchor.mp4")], stdin=subprocess.PIPE)
        last = np.zeros((H, W, 3), np.uint8)
        src_t = s0
        frame = None
        for k in range(int(a.duration * FPS)):
            t = s0 + k / FPS
            while src_t <= t:
                ok, frame = cap.read()
                if not ok:
                    break
                src_t += 1 / vfps
            i = min(int(t * vfps), len(visible) - 1)
            if frame is not None and visible[i]:
                h, w = frame.shape[:2]
                crop = frame[:, (w - h) // 2:(w + h) // 2]
                last = cv2.resize(crop, (W, H))
                img = last
            else:
                img = (last * 0.45).astype(np.uint8)
                cv2.putText(img, "interviewer off camera", (150, 380), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            writer.stdin.write(img.tobytes())
        writer.stdin.close(); writer.wait()

        # --- robot panel
        subprocess.run([sys.executable, "/data/akshaj/vera-g-demo/play_on_kian.py", str(a.motion), "--mode", "video",
                        "--start", str(s0), "--duration", str(a.duration), "--out", str(tmp / "robot.mp4")], check=True,
                       env={"MUJOCO_GL": "egl", "PATH": "/usr/bin:/bin"})

        # --- captions (times relative to s0)
        lines = []
        for s in json.loads((HERE / "segments.json").read_text()):
            if s["speaker"] == "anchor" and s["end"] > s0 and s["start"] < s1:
                lines.append((s["start"], s["end"], "INTERVIEWER: " + s["text"]))
        for s in json.loads((HERE / "robot_transcript.json").read_text()):
            if s["end"] > s0 and s["start"] < s1:
                words, chunk = s["text"].split(), 14
                pieces = [" ".join(words[j:j + chunk]) for j in range(0, len(words), chunk)]
                span = (s["end"] - s["start"]) / max(1, len(pieces))
                for j, p in enumerate(pieces):
                    lines.append((s["start"] + j * span, s["start"] + (j + 1) * span, "ROBOT: " + p))
        lines.sort()
        srt = "".join(f"{n + 1}\n{srt_time(b - s0)} --> {srt_time(e - s0)}\n{txt}\n\n" for n, (b, e, txt) in enumerate(lines))
        (tmp / "captions.srt").write_text(srt)

        font = subprocess.run(["fc-match", "-f", "%{file}", "DejaVuSans-Bold"], capture_output=True, text=True).stdout
        lab = lambda t: (f"drawtext=fontfile={font}:text='{t}':x=(w-tw)/2:y=20:fontsize=28:fontcolor=white:"
                         "box=1:boxcolor=black@0.6:boxborderw=10")
        filt = (f"[0:v]setsar=1,{lab('Interviewer (real PBS video)')}[l];"
                f"[1:v]fps={FPS},setsar=1,{lab(a.label)}[r];[l][r]hstack[v0];"
                f"[v0]subtitles={tmp / 'captions.srt'}:force_style='FontSize=16,MarginV=18,Outline=2'[v];"
                f"[2:a][3:a]amix=inputs=2:normalize=0,loudnorm=I=-16:TP=-1.5:LRA=11[a]")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(tmp / "anchor.mp4"), "-i", str(tmp / "robot.mp4"),
                        "-ss", str(s0), "-t", str(a.duration), "-i", str(HERE / "anchor_only.wav"),
                        "-ss", str(s0), "-t", str(a.duration), "-i", str(HERE / "robot_reply16k.wav"),
                        "-filter_complex", filt, "-map", "[v]", "-map", "[a]", "-ar", "48000", "-ac", "2",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "libopus", "-b:a", "128k", "-shortest",
                        "-movflags", "+faststart", str(a.out)], check=True)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
