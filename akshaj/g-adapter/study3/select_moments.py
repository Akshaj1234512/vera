"""Pick moments for the substitution study from Seamless TEST conversations (people never trained on).
Each moment = 5 s context + 3 s reaction for one participant (the 'robot'). We need moments where the person does
something the limited robot can't: a clear NOD (for no-neck robots) or a clear BROW flash (for no-brows robots).
Calibrates substitution.STD on the same data. Writes moments.json and std.json."""
import json, random, sys
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, "/data/akshaj/g-adapter"); sys.path.insert(0, "/data/akshaj/g-adapter/study2")
import substitution as S

ROOT = Path("/data/akshaj/dyaplex-full/data"); HERE = Path(__file__).parent
FPS, CTX, REA = 20, 5.0, 3.0; N_EACH = 12
rng = random.Random(5)


def act(wav, sr, n):
    hop = sr // FPS; m = min(n * hop, len(wav)); db = np.full(n, -100.0)
    x = wav[:m - m % hop].reshape(-1, hop); db[:len(x)] = 20 * np.log10(np.sqrt((x ** 2).mean(1)) + 1e-6)
    thr = max(np.percentile(db[:len(x)], 30) + 12, -45)
    return np.convolve(db > thr, np.ones(5) / 5, "same") > 0.4


streams = []
for label in ("naturalistic", "improvised"):
    folder = ROOT / label / "test"
    for row in json.load(open(folder / "streams.json"))["streams"]:
        try:
            z = np.load(folder / row["agent"] / "stream.npz")
        except Exception:
            continue
        streams.append((label, row, z["human"].astype(np.float32), z["human_valid"] > 0.5))
print(len(streams), "test streams")
std = S.calibrate([h[v] for _, _, h, v in streams[:400] if v.mean() > 0.9])
json.dump(std, open(HERE / "std.json", "w")); print("gesture std", std)

cands = {"nod": [], "brow": []}
for label, row, h, v in streams:
    n = len(h); c, r = int(CTX * FPS), int(REA * FPS)
    sig = {k: S.transient(S.SOURCES[k](h)) / S.STD[k] for k in cands}
    for t in range(c, n - r, 40):
        if v[t - c:t + r].mean() < 0.97: continue
        for k in cands:
            peak = sig[k][t + 5:t + r - 5]                        # the gesture must be inside the rated 3 s
            if peak.max() > 2.5:
                cands[k].append(dict(label=label, agent=row["agent"], partner=row["partner"], t=t / FPS,
                                     inter=row["interaction"], gesture=k, peak=float(peak.max())))
print({k: len(x) for k, x in cands.items()})

chosen, used = [], set()
for k in ("nod", "brow"):
    items = cands[k]; rng.shuffle(items); m = 0
    for it in items:
        if it["inter"] in used: continue
        folder = ROOT / it["label"] / "test"
        wa, sr = sf.read(folder / it["agent"] / "audio-16k.wav", dtype="float32")
        wp, _ = sf.read(folder / it["partner"] / "audio-16k.wav", dtype="float32")
        n = int((it["t"] + REA) * FPS) + 1; A, P = act(wa, sr, n), act(wp, sr, n)
        a0 = int(it["t"] * FPS)
        it["robot_talking"] = float(A[a0:a0 + 60].mean()); it["partner_talking"] = float(P[a0:a0 + 60].mean())
        used.add(it["inter"]); chosen.append(dict(it, id=f"{k}{m:02d}")); m += 1
        if m == N_EACH: break

from faster_whisper import WhisperModel
wm = WhisperModel("large-v3", device="cuda", compute_type="float16")
for m in chosen:
    folder = ROOT / m["label"] / "test"; lines = []
    for who, name in (("Robot", m["agent"]), ("Partner", m["partner"])):
        w, sr = sf.read(folder / name / "audio-16k.wav", dtype="float32")
        seg, _ = wm.transcribe(w[int((m["t"] - CTX) * sr):int(m["t"] * sr)], language="en", vad_filter=True)
        lines += [(s.start, who, s.text.strip()) for s in seg if s.text.strip()]
    lines.sort(); m["context_lines"] = [f"{who}: {text}" for _, who, text in lines][-3:]
json.dump(chosen, open(HERE / "moments.json", "w"), indent=1)
for m in chosen:
    print(m["id"], f"peak {m['peak']:.1f} robot-talk {m['robot_talking']:.2f} partner-talk {m['partner_talking']:.2f} |",
          " / ".join(m["context_lines"])[:120])
