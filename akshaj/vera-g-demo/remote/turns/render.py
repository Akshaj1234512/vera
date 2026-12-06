"""Render the Zoom-style conversation: left = the real host (her tile, always real video), right = the robot.
usage: render.py REALIZED_MOTION.npz OUT.mp4"""
import json, subprocess, sys, tempfile
from pathlib import Path
import cv2, numpy as np
R = Path(__file__).parent.parent; FPS, H, W = 25, 720, 720
TILE = (180, 540, 640 + 140, 640 + 500)          # square crop of the host's (right) Zoom tile
def ts(t):
    h, r = divmod(max(t, 0), 3600); m, s = divmod(r, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int(round((s % 1) * 1000)) % 1000:03d}"
def lines_from(words, who, gap=1.0, maxlen=70):
    out, cur, st = [], "", None
    for k, (t, w, e) in enumerate(words):
        st = t if st is None else st; cur += w
        nxt = words[k + 1][0] if k + 1 < len(words) else None
        if nxt is None or len(cur) > maxlen or nxt - e > gap:
            out.append((st, (min(e + 0.5, nxt) if nxt else e + 0.8), f"{who}: {cur.strip()}")); cur, st = "", None
    return out
def main():
    motion, outp = Path(sys.argv[1]), Path(sys.argv[2])
    tl = json.loads((R / "conv_timeline.json").read_text()); dur, vfps = tl["duration"], tl["vfps"]
    src = tl["frame_src"]
    lines = []
    for t in tl["turns"]:
        lines += lines_from([(w["start"], w["word"], w["end"]) for w in t["host_words"]], "HOST")
        rw = t["robot_words"]; lines += lines_from([(a, w, a + 0.3) for a, w in rw], "ROBOT")
    lines.sort()
    srt = "".join(f"{n + 1}\n{ts(b)} --> {ts(e)}\n{x}\n\n" for n, (b, e, x) in enumerate(lines))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cap = cv2.VideoCapture(str(R / "interview.mp4")); last = -10; fr = None
        wr = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                               "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(tmp / "host.mp4")],
                              stdin=subprocess.PIPE)
        for n in range(int(dur * FPS)):
            s = src[min(int(n / FPS * vfps), len(src) - 1)]
            if s != last:
                if s != last + 1:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, s)
                ok, f = cap.read()
                if ok: fr = f
                last = s
            y0, y1, x0, x1 = TILE
            wr.stdin.write(np.ascontiguousarray(cv2.resize(fr[y0:y1, x0:x1], (W, H), interpolation=cv2.INTER_CUBIC)).tobytes())
        wr.stdin.close(); wr.wait()
        subprocess.run([sys.executable, "/data/akshaj/vera-g-demo/play_on_kian.py", str(motion), "--mode", "video",
                        "--start", "0", "--duration", str(dur), "--out", str(tmp / "robot.mp4")] + sys.argv[3:], check=True,
                       env={"MUJOCO_GL": "egl", "PATH": "/usr/bin:/bin"})
        (tmp / "c.srt").write_text(srt)
        font = subprocess.run(["fc-match", "-f", "%{file}", "DejaVuSans-Bold"], capture_output=True, text=True).stdout
        lab = lambda t: (f"drawtext=fontfile={font}:text='{t}':x=(w-tw)/2:y=20:fontsize=26:fontcolor=white:"
                         "box=1:boxcolor=black@0.6:boxborderw=10")
        filt = (f"[0:v]setsar=1,{lab('Host (real Zoom video)')}[l];[1:v]fps={FPS},setpts=PTS-STARTPTS,setsar=1,"
                f"{lab('Robot (own voice + own face)')}[r];[l][r]hstack[v0];"
                f"[v0]subtitles={tmp / 'c.srt'}:force_style='FontSize=16,MarginV=18,Outline=2'[v];"
                f"[2:a][3:a]amix=inputs=2:normalize=0,loudnorm=I=-16:TP=-1.5:LRA=11[a]")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(tmp / "host.mp4"), "-i", str(tmp / "robot.mp4"),
                        "-i", str(R / "conv_host_24k.wav"), "-i", str(R / "conv_robot_24k.wav"), "-filter_complex", filt,
                        "-map", "[v]", "-map", "[a]", "-ar", "48000", "-ac", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-b:a", "160k", "-t", str(dur), "-movflags", "+faststart", str(outp)], check=True)
    print("wrote", outp)
main()
