"""Render the solo news-presenter demo: the robot full-frame with a news banner, captions and its own voice.

usage: render_news.py REALIZED_MOTION.npz ROBOT_WAV WORDS.json OUT.mp4 --motion GEN_MOTION.npz [--start S --duration D]
WORDS.json: [[time_s, word], ...] (PersonaPlex text tokens on the same clock as ROBOT_WAV)
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HEADLINE = "U.S. and Iran announce deal: what it means for the Strait of Hormuz"


def ts(t):
    h, r = divmod(max(t, 0), 3600)
    m, s = divmod(r, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int(round((s % 1) * 1000)) % 1000:03d}"


def captions(words, start, dur):
    out, cur, st = [], "", None
    words = [(t - start, w) for t, w in words if start <= t < start + dur]
    for k, (t, w) in enumerate(words):
        st = t if st is None else st
        cur += w
        nxt = words[k + 1][0] if k + 1 < len(words) else None
        if nxt is None or len(cur) > 64 or nxt - t > 1.0:
            out.append((st, min(t + 0.6, nxt) if nxt else t + 0.8, cur.strip()))
            cur, st = "", None
    return "".join(f"{n + 1}\n{ts(b)} --> {ts(e)}\n{x}\n\n" for n, (b, e, x) in enumerate(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("realized", type=Path)
    ap.add_argument("wav", type=Path)
    ap.add_argument("words", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--motion", type=Path, required=True, help="DyaPlex-lite generated motion (drives the jaw)")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--duration", type=float, required=True)
    a = ap.parse_args()
    words = json.loads(a.words.read_text())
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        subprocess.run([sys.executable, "/data/akshaj/vera-g-demo/play_on_kian.py", str(a.realized), "--mode", "video",
                        "--start", str(a.start), "--duration", str(a.duration), "--out", str(tmp / "robot.mp4"),
                        "--camera", "front_fixed", "--source", "commanded_q", "--jaw-from", str(a.motion),
                        "--jaw-lead-ms", "100", "--jaw-gate", str(a.wav), "--size", "1280x720"], check=True,
                       env={"MUJOCO_GL": "egl", "PATH": "/usr/bin:/bin"})
        (tmp / "c.srt").write_text(captions(words, a.start, a.duration))
        font = subprocess.run(["fc-match", "-f", "%{file}", "DejaVuSans-Bold"], capture_output=True, text=True).stdout
        reg = subprocess.run(["fc-match", "-f", "%{file}", "DejaVuSans"], capture_output=True, text=True).stdout
        (tmp / "head.txt").write_text(HEADLINE)
        filt = ("[0:v]fps=25,setpts=PTS-STARTPTS,"
                # lower-third banner
                "drawbox=x=0:y=560:w=1280:h=70:color=0x1f6f78@0.92:t=fill,"
                "drawbox=x=0:y=560:w=170:h=70:color=0xc2683a@1:t=fill,"
                f"drawtext=fontfile={font}:text='LIVE':x=50:y=580:fontsize=30:fontcolor=white,"
                f"drawtext=fontfile={font}:textfile={tmp / 'head.txt'}:x=195:y=581:fontsize=26:fontcolor=white,"
                f"drawtext=fontfile={reg}:text='AI-generated presenter - speech, face and head motion are all generated (long pauses shortened)':"
                "x=24:y=24:fontsize=18:fontcolor=white:box=1:boxcolor=black@0.45:boxborderw=8,"
                f"subtitles={tmp / 'c.srt'}:force_style='FontSize=15,MarginV=12,Outline=2'[v];"
                "[1:a]loudnorm=I=-16:TP=-1.5:LRA=11[a]")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(tmp / "robot.mp4"),
                        "-ss", str(a.start), "-t", str(a.duration), "-i", str(a.wav), "-filter_complex", filt,
                        "-map", "[v]", "-map", "[a]", "-ar", "48000", "-ac", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-b:a", "160k", "-t", str(a.duration), "-movflags", "+faststart", str(a.out)], check=True)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
