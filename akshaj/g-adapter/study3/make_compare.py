"""Side-by-side demo of policy v1 on NEW moments (not in the rated set):
  [Full head: G]  [Limited head: G only]  [Limited head: G + learned substitution v1]
The full head has every joint, so substitution never activates there: it is the reference for what the person did.
4 segments x 8 s: nod on no-neck, nod on no-brows-no-neck, brow on no-brows, brow on no-brows-no-neck."""
import json, random, subprocess, sys, textwrap
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, "/data/akshaj/g-adapter"); sys.path.insert(0, str(Path(__file__).parent))
import substitution as S, robots as RB
import build_round1 as B                                    # prep / run / paths / fonts

HERE = Path(__file__).parent; W = HERE / "compare_work"; W.mkdir(exist_ok=True); B.W = W
S.STD.update(json.load(open(HERE / "std.json")))
pol = json.load(open(HERE / "policy_v1.json"))["policy"]
used = {m["inter"] for m in json.load(open(HERE / "moments.json"))}
LAB = {"kian-full": "Full head", "kian-no-neck": "No neck", "kian-no-brows": "No brows", "kian-no-brows-no-neck": "No brows, no neck"}

# new moments: same criteria as the rated set, different conversations
rng = random.Random(23); picks = {"nod": [], "brow": []}
for label in ("naturalistic", "improvised"):
    folder = B.ROOT / label / "test"
    rows = json.load(open(folder / "streams.json"))["streams"]; rng.shuffle(rows)
    for row in rows:
        if row["interaction"] in used: continue
        try: z = np.load(folder / row["agent"] / "stream.npz")
        except Exception: continue
        h, v = z["human"].astype(np.float32), z["human_valid"] > 0.5
        for k in picks:
            if len(picks[k]) >= 2: continue
            s = S.transient(S.SOURCES[k](h)) / S.STD[k]
            for t in range(100, len(h) - 60, 40):
                if v[t - 100:t + 60].mean() > 0.97 and s[t + 5:t + 55].max() > 3.0:
                    picks[k].append(dict(label=label, agent=row["agent"], partner=row["partner"], t=t / 20, inter=row["interaction"],
                                         gesture=k, id=f"new_{k}{len(picks[k])}", context_lines=[])); used.add(row["interaction"]); break
segs = [(picks["nod"][0], "kian-no-neck"), (picks["nod"][1], "kian-no-brows-no-neck"),
        (picks["brow"][0], "kian-no-brows"), (picks["brow"][1], "kian-no-brows-no-neck")]

from faster_whisper import WhisperModel
wm = WhisperModel("large-v3", device="cuda", compute_type="float16")
for m, _ in segs:
    folder = B.ROOT / m["label"] / "test"; lines = []
    for who, name in (("Robot", m["agent"]), ("Partner", m["partner"])):
        w, sr = sf.read(folder / name / "audio-16k.wav", dtype="float32")
        seg, _ = wm.transcribe(w[int((m["t"] - 5) * sr):int(m["t"] * sr)], language="en", vad_filter=True)
        lines += [(s_.start, who, s_.text.strip()) for s_ in seg if s_.text.strip()]
    lines.sort(); m["context_lines"] = [f"{who}: {t}" for _, who, t in lines][-3:]
    B.prep(m)
del wm

jobs = []
for m, lay in segs:
    for L in ("kian-full", lay):
        g = W / f"{m['id']}_{L}_G.npz"
        if not g.exists():
            B.run([B.PY, "/data/akshaj/g-adapter/deploy_kian.py", str(W / f"{m['id']}_motion.npz"), str(W / f"{m['id']}_robot.wav"), L, "K-free", str(g)],
                  env={"CUDA_VISIBLE_DEVICES": "5", "PATH": "/usr/bin:/bin", "HOME": "/home/akshaj"}, cwd="/data/akshaj/g-adapter")
    r = RB.kian_heldout(lay); act = set(RB.kian_to_actuators(np.zeros((1, len(r["joints"]))), r["joints"]).keys())
    z = np.load(W / f"{m['id']}_{lay}_G.npz"); names = [str(x) for x in z["kian_names"]]
    kq = S.apply(z["kian_q"], names, np.load(W / f"{m['id']}_motion.npz")["human"], act, pol)
    np.savez_compressed(W / f"{m['id']}_{lay}_v1.npz", time_s=z["time_s"], kian_names=z["kian_names"], kian_q=kq, layout=np.array(lay), method=np.array("v1"))
    on = [l for l in S.active_links(act) if l in pol]
    print(m["id"], lay, "substitutes active:", on, "| max change vs G:", float(np.abs(kq - z["kian_q"]).max().round(3)))
    jobs += [(m, "kian-full", "G"), (m, lay, "G"), (m, lay, "v1")]


def render(j):
    m, L, k = j; base = W / f"{m['id']}_{L}_{k}"
    if Path(f"{base}_face.mp4").exists(): return
    B.run(["nice", "-n", "10", B.KPY, "/data/akshaj/vera-g-demo/play_on_kian.py", f"{base}.npz", "--mode", "video", "--start", "0",
           "--duration", "7.95", "--camera", "front_fixed", "--out", f"{base}_raw.mp4"], env={"MUJOCO_GL": "egl", "MUJOCO_EGL_DEVICE_ID": "6", "PATH": "/usr/bin:/bin"})
    B.run(["ffmpeg", "-loglevel", "error", "-y", "-i", f"{base}_raw.mp4", "-vf", "crop=320:400:200:150", "-an", "-c:v", "libx264", "-crf", "20", f"{base}_face.mp4"])
with ThreadPoolExecutor(3) as ex: list(ex.map(render, jobs))

F = B.FONT; parts = []
for i, (m, lay) in enumerate(segs):
    tag = lambda t: f"drawtext=fontfile={F}:text='{t}':x=(w-tw)/2:y=10:fontsize=15:fontcolor=white:box=1:boxcolor=black@0.65:boxborderw=5"
    cap = W / f"{m['id']}_caption.txt"
    gest = "nods" if m["gesture"] == "nod" else "raises brows"
    title = W / f"{m['id']}_title.txt"; title.write_text(f"The person {gest} here  |  {LAB[lay]}")
    out = W / f"seg{i}.mp4"
    B.run(["ffmpeg", "-loglevel", "error", "-y",
           "-i", str(W / f"{m['id']}_kian-full_G_face.mp4"), "-i", str(W / f"{m['id']}_{lay}_G_face.mp4"), "-i", str(W / f"{m['id']}_{lay}_v1_face.mp4"),
           "-i", str(W / f"{m['id']}_mix.wav"), "-filter_complex",
           f"[0:v]{tag('Full head (reference)')}[a];[1:v]{tag(LAB[lay] + ' - G only')}[b];[2:v]{tag(LAB[lay] + ' - G + learned')}[c];"
           f"[a][b][c]hstack=3,pad=iw:ih+40:0:40:color=0x1d2a30,"
           f"drawtext=fontfile={F}:textfile={title}:x=(w-tw)/2:y=10:fontsize=17:fontcolor=white,"
           f"drawtext=fontfile={F}:textfile={cap}:x=10:y=h-th-12:fontsize=13:fontcolor=white:line_spacing=4:box=1:boxcolor=black@0.6:boxborderw=6:enable='lt(t,5)',"
           f"drawbox=x=0:y=40:w=iw:h=ih-40:color=0x2a6f73:t=5:enable='gte(t,5)'[v]",
           "-map", "[v]", "-map", "3:a", "-c:v", "libx264", "-crf", "22", "-c:a", "aac", "-b:a", "96k", "-shortest", str(out)])
    parts.append(out)
(W / "list.txt").write_text("".join(f"file '{p}'\n" for p in parts))
B.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(W / "list.txt"), "-c", "copy", str(HERE / "POLICY-V1-COMPARE.mp4")])
print("wrote", HERE / "POLICY-V1-COMPARE.mp4")
