"""Pick 30 real conversational moments (6 per situation) from Seamless TEST conversations (people never trained on).
A moment = 5 s context + 3 s reaction for one participant ("the robot"). Situations from voice activity:
listening, after-question (partner's turn just ended), speaking, turn-start (robot about to speak), pause.
Transcribes each moment's context (both speakers) with Whisper. Writes moments.json."""
import json, random
from pathlib import Path
import numpy as np, soundfile as sf

ROOT = Path("/data/akshaj/dyaplex-full/data")
FPS, CTX, REA = 20, 5.0, 3.0
rng = random.Random(3)


def act(wav, sr, n):
    hop = sr // FPS; m = min(n * hop, len(wav))
    db = np.full(n, -100.0)
    x = wav[:m - m % hop].reshape(-1, hop)
    db[:len(x)] = 20 * np.log10(np.sqrt((x ** 2).mean(1)) + 1e-6)
    thr = max(np.percentile(db[:len(x)], 30) + 12, -45)
    a = db > thr
    return np.convolve(a, np.ones(5) / 5, "same") > 0.4                       # smooth 0.25 s


cands = {s: [] for s in ("listening", "after-question", "speaking", "turn-start", "pause")}
for label in ("naturalistic", "improvised"):
    folder = ROOT / label / "test"
    for row in json.load(open(folder / "streams.json"))["streams"]:
        a, p = folder / row["agent"], folder / row["partner"]
        try:
            z = np.load(a / "stream.npz"); human, valid = z["human"], z["human_valid"] > 0.5
            wa, sr = sf.read(a / "audio-16k.wav", dtype="float32"); wp, _ = sf.read(p / "audio-16k.wav", dtype="float32")
        except Exception:
            continue
        n = len(human); A, Pp = act(wa, sr, n), act(wp, sr, n)
        c, r = int(CTX * FPS), int(REA * FPS)
        for t in range(c, n - r, 40):                                         # every 2 s
            if valid[t - c:t + r].mean() < 0.95: continue
            Ac, Ar, Pc, Pr = A[t - c:t], A[t:t + r], Pp[t - c:t], Pp[t:t + r]
            item = dict(label=label, agent=row["agent"], partner=row["partner"], t=t / FPS, inter=row["interaction"])
            if Pr.mean() > 0.7 and Ar.mean() < 0.1: cands["listening"].append(item)
            elif Ar.mean() > 0.7 and Ac.mean() > 0.5: cands["speaking"].append(item)
            elif Pc.mean() > 0.5 and Pc[-20:].mean() < 0.3 and Pc[-40:-20].mean() > 0.5 and Ar[:20].mean() < 0.2 and Pr.mean() < 0.3:
                cands["after-question"].append(item)
            elif Ac[-20:].mean() < 0.1 and Pc.mean() > 0.4 and Ar[:30].mean() > 0.5: cands["turn-start"].append(item)
            elif Ar.mean() < 0.1 and Pr.mean() < 0.1: cands["pause"].append(item)
print({k: len(v) for k, v in cands.items()})
chosen, used = [], set()
for s, items in cands.items():
    rng.shuffle(items); k = 0
    for it in items:
        if it["inter"] in used: continue
        used.add(it["inter"]); chosen.append(dict(it, situation=s, id=f"m{len(chosen):02d}")); k += 1
        if k == 6: break

from faster_whisper import WhisperModel
wm = WhisperModel("large-v3", device="cuda", compute_type="float16")
for m in chosen:
    folder = ROOT / m["label"] / "test"
    lines = []
    for who, name in (("Robot", m["agent"]), ("Partner", m["partner"])):
        w, sr = sf.read(folder / name / "audio-16k.wav", dtype="float32")
        seg, _ = wm.transcribe(w[int((m["t"] - CTX) * sr):int(m["t"] * sr)], language="en", vad_filter=True)
        for s in seg:
            if s.text.strip(): lines.append((s.start, who, s.text.strip()))
    lines.sort()
    m["context_lines"] = [f"{who}: {text}" for _, who, text in lines][-3:]
json.dump(chosen, open("moments.json", "w"), indent=1)
for m in chosen: print(m["id"], m["situation"], "|", " / ".join(m["context_lines"])[:150])
