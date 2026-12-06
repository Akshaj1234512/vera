"""Interview demo: real host (left) | baseline B0 (middle) | adapter G (right), with captions and audio.
usage: compose_interview.py B0.mp4 G.mp4 OUT.mp4 "Configuration label" """
import json, subprocess, sys, tempfile
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, "/data/akshaj/vera-g-demo/remote/turns")
R = Path("/data/akshaj/vera-g-demo/remote"); FPS, S = 25, 640
TILE = (180, 540, 640 + 140, 640 + 500)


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


def host_video(path):
    tl = json.loads((R / "conv_timeline.json").read_text()); dur, vfps, src = tl["duration"], tl["vfps"], tl["frame_src"]
    cap = cv2.VideoCapture(str(R / "interview.mp4")); last, fr = -10, None
    wr = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{S}x{S}", "-r", str(FPS),
                           "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
    for n in range(int(dur * FPS)):
        s = src[min(int(n / FPS * vfps), len(src) - 1)]
        if s != last:
            if s != last + 1: cap.set(cv2.CAP_PROP_POS_FRAMES, s)
            ok, f = cap.read(); fr = f if ok else fr; last = s
        y0, y1, x0, x1 = TILE
        wr.stdin.write(np.ascontiguousarray(cv2.resize(fr[y0:y1, x0:x1], (S, S), interpolation=cv2.INTER_CUBIC)).tobytes())
    wr.stdin.close(); wr.wait()
    lines = []
    for t in tl["turns"]:
        lines += lines_from([(w["start"], w["word"], w["end"]) for w in t["host_words"]], "HOST")
        lines += lines_from([(a, w, a + 0.3) for a, w in t["robot_words"]], "ROBOT")
    lines.sort()
    return dur, "".join(f"{n + 1}\n{ts(b)} --> {ts(e)}\n{x}\n\n" for n, (b, e, x) in enumerate(lines))


def main():
    b0, g, out, label = sys.argv[1:5]
    host = Path("/data/akshaj/g-adapter/deploy/host.mp4"); srt = Path("/data/akshaj/g-adapter/deploy/captions.srt")
    if not host.exists():
        dur, text = host_video(host); srt.write_text(text)
    dur = json.loads((R / "conv_timeline.json").read_text())["duration"]
    font = subprocess.run(["fc-match", "-f", "%{file}", "DejaVuSans-Bold"], capture_output=True, text=True).stdout
    lab = lambda t, y=14, sz=22: (f"drawtext=fontfile={font}:text='{t}':x=(w-tw)/2:y={y}:fontsize={sz}:fontcolor=white:"
                                  "box=1:boxcolor=black@0.6:boxborderw=8")
    filt = (f"[0:v]setsar=1,{lab('Host (real Zoom video)')}[h];"
            f"[1:v]fps={FPS},scale={S}:{S},setsar=1,{lab('Baseline: DyaPlex direct')},{lab(label, 52, 18)}[b];"
            f"[2:v]fps={FPS},scale={S}:{S},setsar=1,{lab('G adapter (K-combo)')},{lab(label, 52, 18)}[g];"
            f"[h][b][g]hstack=3[v0];[v0]subtitles={srt}:force_style='FontSize=15,MarginV=14,Outline=2'[v];"
            f"[3:a][4:a]amix=inputs=2:normalize=0,loudnorm=I=-16:TP=-1.5:LRA=11[a]")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(host), "-i", b0, "-i", g,
                    "-i", str(R / "conv_host_24k.wav"), "-i", str(R / "conv_robot_24k.wav"), "-filter_complex", filt,
                    "-map", "[v]", "-map", "[a]", "-ar", "48000", "-ac", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "160k", "-t", str(dur), "-movflags", "+faststart", out], check=True)
    print("wrote", out)


main()
