"""Round 1 of the substitution study: G vs G + one substitute, same moment, same robot, side by side.
Candidates per (moment, layout), only links that replace the joint the person actually used in that moment:
  G               cloned adapter only (theta = 0)
  <link> x1, x2   one substitute at a typical / large gain
  all x1          every substitute for that gesture together
  reversed        all of them with the opposite sign (control: should lose if raters see the substitute's meaning)
Pairs: every candidate vs G. Random left/right, random file names; mapping kept in conditions.json (never published).
Load limits: 3 EGL renders at a time, nice 10, one GPU."""
import json, random, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, "/data/akshaj/g-adapter")
import substitution as S, robots as RB

HERE = Path(__file__).parent; ROOT = Path("/data/akshaj/dyaplex-full/data")
W = HERE / "work"; OUT = HERE / "clips"; W.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
FPS, CTX, DUR = 20, 5.0, 8.0
PY = "/data/akshaj/vera-g-demo/a2f/.venv/bin/python"; KPY = "/data/akshaj/vera/.venv/bin/python"
FONT = subprocess.run(["fc-match", "-f", "%{file}", "DejaVuSans-Bold"], capture_output=True, text=True).stdout
LAYOUTS = {"nod": ["kian-no-neck", "kian-no-brows-no-neck"], "brow": ["kian-no-brows", "kian-no-brows-no-neck"]}
S.STD.update(json.load(open(HERE / "std.json")))
rng = random.Random(17)
moments = json.load(open(HERE / "moments.json"))
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None          # build only the first N moments (quick check)


def run(cmd, env=None, cwd=None):
    subprocess.run(cmd, check=True, capture_output=True, env=env, cwd=cwd)


def prep(m):
    folder = ROOT / m["label"] / "test"; z = np.load(folder / m["agent"] / "stream.npz")
    a, n = int((m["t"] - CTX) * FPS), int(DUR * FPS)
    np.savez(W / f"{m['id']}_motion.npz", time_s=np.arange(n) / FPS, human=z["human"][a:a + n].astype(np.float32),
             human_valid=z["human_valid"][a:a + n])
    wa, sr = sf.read(folder / m["agent"] / "audio-16k.wav", dtype="float32"); wp, _ = sf.read(folder / m["partner"] / "audio-16k.wav", dtype="float32")
    s0, s1 = int((m["t"] - CTX) * sr), int((m["t"] - CTX + DUR) * sr)
    sf.write(W / f"{m['id']}_robot.wav", wa[s0:s1], sr)
    mix = wa[s0:s1] + wp[s0:s1]; sf.write(W / f"{m['id']}_mix.wav", mix / max(1e-3, np.abs(mix).max()) * 0.8, sr)
    import textwrap
    lines = [textwrap.fill(l, 44, subsequent_indent="   ") for l in m["context_lines"]] or ["(no words in the last few seconds)"]
    (W / f"{m['id']}_caption.txt").write_text("\n".join(lines))


def candidate_set(m, layout):
    joints = [j for j in RB.KIAN_ACT if j in RB.kian_heldout(layout)["joints"]] if False else None
    r = RB.kian_heldout(layout); act = set()
    for j in r["joints"]:
        act |= set(RB.kian_to_actuators(np.zeros((1, len(r["joints"]))), r["joints"]).keys())
    links = [l for l in S.active_links(act) if S.LINKS[l][0] in (m["gesture"], "turn")]
    main = [l for l in links if S.LINKS[l][0] == m["gesture"]]
    c = {"G": {}}
    for l in main:
        c[f"{l} x1"] = {l: 1.0}; c[f"{l} x2"] = {l: 2.0}
    c["all x1"] = {l: 1.0 for l in links}; c["reversed"] = {l: -1.0 for l in links}
    return act, c


def main():
    ms = moments[:LIMIT] if LIMIT else moments
    for m in ms: prep(m)
    jobs = []                                                       # (moment, layout, cand name, theta, actuators)
    for m in ms:
        for lay in LAYOUTS[m["gesture"]]:
            g = W / f"{m['id']}_{lay}_G.npz"
            if not g.exists():
                run([PY, "/data/akshaj/g-adapter/deploy_kian.py", str(W / f"{m['id']}_motion.npz"), str(W / f"{m['id']}_robot.wav"),
                     lay, "K-free", str(g)], env={"CUDA_VISIBLE_DEVICES": "5", "PATH": "/usr/bin:/bin", "HOME": "/home/akshaj"},
                    cwd="/data/akshaj/g-adapter")
            act, cs = candidate_set(m, lay)
            for name, theta in cs.items(): jobs.append((m, lay, name, theta, act))
    # substitute on top of G (pure numpy), one npz per candidate
    for m, lay, name, theta, act in jobs:
        f = W / f"{m['id']}_{lay}_{name.replace(' ', '_')}.npz"
        z = np.load(W / f"{m['id']}_{lay}_G.npz"); names = [str(x) for x in z["kian_names"]]
        human = np.load(W / f"{m['id']}_motion.npz")["human"]
        kq = S.apply(z["kian_q"], names, human, act, theta)
        np.savez_compressed(f, time_s=z["time_s"], kian_names=z["kian_names"], kian_q=kq, layout=np.array(lay), method=np.array(name))

    def render(job):
        m, lay, name, _, _ = job; base = W / f"{m['id']}_{lay}_{name.replace(' ', '_')}"
        if Path(f"{base}_face.mp4").exists() and Path(f"{base}_face.mp4").stat().st_size > 10000: return
        run(["nice", "-n", "10", KPY, "/data/akshaj/vera-g-demo/play_on_kian.py", f"{base}.npz", "--mode", "video", "--start", "0",
             "--duration", str(DUR - 0.05), "--camera", "front_fixed", "--out", f"{base}_raw.mp4"],
            env={"MUJOCO_GL": "egl", "MUJOCO_EGL_DEVICE_ID": "6", "PATH": "/usr/bin:/bin"})
        run(["ffmpeg", "-loglevel", "error", "-y", "-i", f"{base}_raw.mp4", "-vf", "crop=320:400:200:150", "-an", "-c:v", "libx264",
             "-crf", "20", f"{base}_face.mp4"])
    with ThreadPoolExecutor(3) as ex: list(ex.map(render, jobs))

    def overlay(mid):
        cap = W / f"{mid}_caption.txt"
        return (f"drawtext=fontfile={FONT}:textfile={cap}:x=10:y=h-th-12:fontsize=13:fontcolor=white:line_spacing=4:box=1:boxcolor=black@0.6:boxborderw=6:enable='lt(t,{CTX})',"
                f"drawtext=fontfile={FONT}:text='COMPARE THIS PART':x=(w-tw)/2:y=10:fontsize=16:fontcolor=white:box=1:boxcolor=0x2a6f73@0.9:boxborderw=6:enable='gte(t,{CTX})',"
                f"drawbox=x=0:y=0:w=iw:h=ih:color=0x2a6f73:t=6:enable='gte(t,{CTX})'")
    conditions, pairs = {}, []
    others = [j for j in jobs if j[2] != "G"]
    names = rng.sample(range(10000), len(others))
    for k, (m, lay, name, theta, _) in enumerate(others):
        cid = f"q{names[k]:04d}"; sub, g = f"{m['id']}_{lay}_{name.replace(' ', '_')}", f"{m['id']}_{lay}_G"
        left, right = (sub, g) if rng.random() < 0.5 else (g, sub)
        run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(W / f"{left}_face.mp4"), "-i", str(W / f"{right}_face.mp4"), "-i", str(W / f"{m['id']}_mix.wav"),
             "-filter_complex",
             f"[0:v]drawtext=fontfile={FONT}:text='A':x=12:y=12:fontsize=26:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=6[l];"
             f"[1:v]drawtext=fontfile={FONT}:text='B':x=w-tw-12:y=12:fontsize=26:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=6[r];"
             f"[l][r]hstack[h];[h]{overlay(m['id'])}[v]", "-map", "[v]", "-map", "2:a", "-c:v", "libx264", "-crf", "26", "-preset", "slow",
             "-c:a", "aac", "-b:a", "64k", "-shortest", "-movflags", "+faststart", str(OUT / f"{cid}.mp4")])
        conditions[cid] = dict(moment=m["id"], gesture=m["gesture"], layout=lay, candidate=name, theta=theta,
                               sub_side="A" if left == sub else "B")
        pairs.append(cid)
    json.dump(conditions, open(HERE / "conditions.json", "w"), indent=1)
    json.dump({"pairs": pairs, "moment_of": {c: v["moment"] for c, v in conditions.items()}}, open(OUT / "study.json", "w"))
    print(len(jobs), "candidate clips,", len(pairs), "pairs")


if __name__ == "__main__":
    main()
