"""Render the turn-taking conversation (conv_timeline.json) side by side.

Left : the real anchor. Real frames where she is on camera; otherwise her nearest real frame held with a
       slow zoom (the real guest is never shown). Small "listening" tag while the robot answers.
Right: Kian's head driven by the robot's own generated motion (DyaPlex-lite -> G).
Audio: anchor questions + robot's PersonaPlex answers. Captions for both.
usage: render_turns.py REALIZED_MOTION.npz OUT.mp4 [--label TEXT]
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

I = Path(__file__).parent.parent
FPS, H, W = 25, 720, 720


def srt_time(t):
    h, r = divmod(max(t, 0), 3600)
    m, s = divmod(r, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int(round((s % 1) * 1000)) % 1000:03d}"


def captions(tl):
    lines = []
    for t in tl["turns"]:
        for c in t["anchor_captions"]:
            lines.append((c["start"], c["end"], "INTERVIEWER: " + c["text"]))
        chunk, start = [], None
        words = t["robot_words"]
        for k, (wt, w) in enumerate(words):
            if start is None:
                start = wt
            chunk.append(w)
            nxt = words[k + 1][0] if k + 1 < len(words) else None
            if nxt is None or len("".join(chunk)) > 70 or nxt - wt > 1.2:
                end = min(wt + 0.6, nxt) if nxt else wt + 0.8
                lines.append((start, end, "ROBOT:" + "".join(chunk)))
                chunk, start = [], None
    lines.sort()
    return "".join(f"{n + 1}\n{srt_time(b)} --> {srt_time(e)}\n{txt}\n\n" for n, (b, e, txt) in enumerate(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("motion", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--label", default="Robot (own voice + own generated face)")
    a = ap.parse_args()
    tl = json.loads((I / "conv_timeline.json").read_text())
    dur, vfps = tl["duration"], tl["vfps"]
    src, hold = np.array(tl["frame_src"]), np.array(tl["frame_hold"])
    answering = np.zeros(len(src), bool)
    for t in tl["turns"]:
        answering[int(round((t["offset"] + t["q_len"]) * vfps)):int(round((t["offset"] + t["window"]) * vfps))] = True

    # decode only the source frames we need, once, in order
    need = set(src.tolist())
    cap = cv2.VideoCapture(str(I / "interview.mp4"))
    frames, k = {}, 0
    while len(frames) < len(need):
        ok, fr = cap.read()
        if not ok:
            break
        if k in need:
            h, w = fr.shape[:2]
            frames[k] = cv2.resize(fr[:, (w - h) // 2:(w + h) // 2], (W, H))
        k += 1

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        wr = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                               "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                               str(tmp / "anchor.mp4")], stdin=subprocess.PIPE)
        held_since = None
        for n in range(int(dur * FPS)):
            j = min(int(n / FPS * vfps), len(src) - 1)
            img = frames[src[j]]
            if hold[j]:
                held_since = n if held_since is None else held_since
                z = 1 + min(0.08, 0.004 * (n - held_since) / FPS)        # slow push-in so it never looks frozen
                c = int(W / z)
                o = (W - c) // 2
                img = cv2.resize(img[o:o + c, o:o + c], (W, H))
            else:
                held_since = None
            if answering[j]:
                img = img.copy()
                cv2.putText(img, "listening", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            wr.stdin.write(np.ascontiguousarray(img).tobytes())
        wr.stdin.close(); wr.wait()

        subprocess.run([sys.executable, "/data/akshaj/vera-g-demo/play_on_kian.py", str(a.motion), "--mode", "video",
                        "--start", "0", "--duration", str(dur), "--out", str(tmp / "robot.mp4")], check=True,
                       env={"MUJOCO_GL": "egl", "PATH": "/usr/bin:/bin"})
        (tmp / "captions.srt").write_text(captions(tl))
        font = subprocess.run(["fc-match", "-f", "%{file}", "DejaVuSans-Bold"], capture_output=True, text=True).stdout
        lab = lambda t: (f"drawtext=fontfile={font}:text='{t}':x=(w-tw)/2:y=20:fontsize=26:fontcolor=white:"
                         "box=1:boxcolor=black@0.6:boxborderw=10")
        filt = (f"[0:v]setsar=1,{lab('Interviewer (real PBS video)')}[l];"
                f"[1:v]fps={FPS},setpts=PTS-STARTPTS,setsar=1,{lab(a.label)}[r];[l][r]hstack[v0];"
                f"[v0]subtitles={tmp / 'captions.srt'}:force_style='FontSize=16,MarginV=18,Outline=2'[v];"
                f"[2:a][3:a]amix=inputs=2:normalize=0,loudnorm=I=-16:TP=-1.5:LRA=11[a]")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(tmp / "anchor.mp4"), "-i", str(tmp / "robot.mp4"),
                        "-i", str(I / "conv_anchor_24k.wav"), "-i", str(I / "conv_robot_24k.wav"),
                        "-filter_complex", filt, "-map", "[v]", "-map", "[a]", "-ar", "48000", "-ac", "2",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-t", str(dur),
                        "-movflags", "+faststart", str(a.out)], check=True)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
