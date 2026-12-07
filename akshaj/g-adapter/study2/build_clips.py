"""Render study clips for moments.json.
single clips: moment x config (full / no-neck / no-brows / no-brows-no-neck) x method (B0 baseline / G=K-combo)
pair clips  : moment x config, B0 and G side by side (random left/right)
Each clip: 8 s (5 s context with captions, 3 s 'rate this part'), both speakers' real audio.
Random file names; the mapping to conditions is kept only in conditions.json (never published)."""
import json, random, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, "/data/akshaj/vera-gr/rishabh")
from speech_ai.human import HUMAN_CHANNELS

ROOT = Path("/data/akshaj/dyaplex-full/data"); HERE = Path(__file__).parent
W = HERE / "work"; OUT = HERE / "clips"; W.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
FPS, CTX, DUR = 20, 5.0, 8.0
CONFIGS = ["kian-full", "kian-no-neck", "kian-no-brows", "kian-no-brows-no-neck"]
METHODS = {"B0": "B0", "G": "K-combo"}
PY = "/data/akshaj/vera-g-demo/a2f/.venv/bin/python"; KPY = "/data/akshaj/vera/.venv/bin/python"
FONT = subprocess.run(["fc-match", "-f", "%{file}", "DejaVuSans-Bold"], capture_output=True, text=True).stdout
rng = random.Random(11)
moments = json.load(open(HERE / "moments.json"))


def prep(m):
    folder = ROOT / m["label"] / "test"
    z = np.load(folder / m["agent"] / "stream.npz")
    a, n = int((m["t"] - CTX) * FPS), int(DUR * FPS)
    np.savez(W / f"{m['id']}_motion.npz", time_s=np.arange(n) / FPS, channels=np.array(HUMAN_CHANNELS), human=z["human"][a:a + n].astype(np.float32),
             human_valid=z["human_valid"][a:a + n])
    wa, sr = sf.read(folder / m["agent"] / "audio-16k.wav", dtype="float32"); wp, _ = sf.read(folder / m["partner"] / "audio-16k.wav", dtype="float32")
    s0, s1 = int((m["t"] - CTX) * sr), int((m["t"] - CTX + DUR) * sr)
    sf.write(W / f"{m['id']}_robot.wav", wa[s0:s1], sr)
    mix = wa[s0:s1] + wp[s0:s1]; mix = mix / max(1e-3, np.abs(mix).max()) * 0.8
    sf.write(W / f"{m['id']}_mix.wav", mix, sr)
    import textwrap
    lines = [textwrap.fill(l, 44, subsequent_indent="   ") for l in m["context_lines"]] or ["(no words in the last few seconds)"]
    (W / f"{m['id']}_caption.txt").write_text("\n".join(lines))


def run(cmd, env=None, cwd=None):
    subprocess.run(cmd, check=True, capture_output=True, env=env, cwd=cwd)


def main():
    for m in moments: prep(m)
    # 1. robot motion on each configuration with each method (Kian actuator commands)
    jobs = [(m["id"], c, k) for m in moments for c in CONFIGS for k in METHODS]
    for mid, c, k in jobs:
        if (W / f"{mid}_{c}_{k}.npz").exists(): continue          # resume
        run([PY, "/data/akshaj/g-adapter/deploy_kian.py", str(W / f"{mid}_motion.npz"), str(W / f"{mid}_robot.wav"), c, METHODS[k],
             str(W / f"{mid}_{c}_{k}.npz")], env={"CUDA_VISIBLE_DEVICES": "0", "PATH": "/usr/bin:/bin", "HOME": "/home/akshaj"},
            cwd="/data/akshaj/g-adapter")
    # 2. render Kian (8 s, fixed camera) and crop to the face
    def render(job):
        mid, c, k = job; base = W / f"{mid}_{c}_{k}"
        if Path(f"{base}_face.mp4").exists() and Path(f"{base}_face.mp4").stat().st_size > 10000: return   # resume
        run([KPY, "/data/akshaj/vera-g-demo/play_on_kian.py", f"{base}.npz", "--mode", "video", "--start", "0", "--duration", str(DUR - 0.05),
             "--camera", "front_fixed", "--out", f"{base}_raw.mp4"], env={"MUJOCO_GL": "egl", "MUJOCO_EGL_DEVICE_ID": "6", "PATH": "/usr/bin:/bin"})
        run(["ffmpeg", "-loglevel", "error", "-y", "-i", f"{base}_raw.mp4", "-vf", "crop=320:400:200:150", "-an", "-c:v", "libx264", "-crf", "20", f"{base}_face.mp4"])
    with ThreadPoolExecutor(3) as ex: list(ex.map(render, jobs))
    # 3. compose: captions during context, 'rate this part' during the reaction, real audio
    def overlay(mid, label_txt=""):
        cap = W / f"{mid}_caption.txt"
        return (f"drawtext=fontfile={FONT}:textfile={cap}:x=10:y=h-th-12:fontsize=13:fontcolor=white:line_spacing=4:box=1:boxcolor=black@0.6:boxborderw=6:enable='lt(t,{CTX})',"
                f"drawtext=fontfile={FONT}:text='RATE THIS PART':x=(w-tw)/2:y=10:fontsize=16:fontcolor=white:box=1:boxcolor=0x2a6f73@0.9:boxborderw=6:enable='gte(t,{CTX})',"
                f"drawbox=x=0:y=0:w=iw:h=ih:color=0x2a6f73:t=6:enable='gte(t,{CTX})'")
    conditions, singles, pairs = {}, [], []
    names = rng.sample(range(10000), len(jobs) + len(moments) * len(CONFIGS))
    for i, (mid, c, k) in enumerate(jobs):
        cid = f"s{names[i]:04d}"; base = W / f"{mid}_{c}_{k}"
        run(["ffmpeg", "-loglevel", "error", "-y", "-i", f"{base}_face.mp4", "-i", str(W / f"{mid}_mix.wav"), "-filter_complex",
             f"[0:v]{overlay(mid)}[v]", "-map", "[v]", "-map", "1:a", "-c:v", "libx264", "-crf", "26", "-preset", "slow", "-c:a", "aac", "-b:a", "64k",
             "-shortest", "-movflags", "+faststart", str(OUT / f"{cid}.mp4")])
        conditions[cid] = dict(kind="single", moment=mid, config=c, method=k); singles.append(cid)
    j = len(jobs)
    for m in moments:
        for c in CONFIGS:
            cid = f"p{names[j]:04d}"; j += 1
            left, right = ("B0", "G") if rng.random() < 0.5 else ("G", "B0")
            a, b = W / f"{m['id']}_{c}_{left}_face.mp4", W / f"{m['id']}_{c}_{right}_face.mp4"
            run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(a), "-i", str(b), "-i", str(W / f"{m['id']}_mix.wav"), "-filter_complex",
                 f"[0:v]drawtext=fontfile={FONT}:text='A':x=12:y=12:fontsize=26:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=6[l];"
                 f"[1:v]drawtext=fontfile={FONT}:text='B':x=w-tw-12:y=12:fontsize=26:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=6[r];"
                 f"[l][r]hstack[h];[h]{overlay(m['id'])}[v]", "-map", "[v]", "-map", "2:a", "-c:v", "libx264", "-crf", "26", "-preset", "slow",
                 "-c:a", "aac", "-b:a", "64k", "-shortest", "-movflags", "+faststart", str(OUT / f"{cid}.mp4")])
            conditions[cid] = dict(kind="pair", moment=m["id"], config=c, left=left, right=right); pairs.append(cid)
    json.dump(conditions, open(HERE / "conditions.json", "w"), indent=1)
    # what the page needs: ids per kind and each moment's situation-free grouping (no condition info)
    json.dump({"singles": singles, "pairs": pairs, "moment_of": {cid: v["moment"] for cid, v in conditions.items()}},
              open(OUT / "study.json", "w"))
    print(len(singles), "single clips,", len(pairs), "pair clips")


if __name__ == "__main__":
    main()
