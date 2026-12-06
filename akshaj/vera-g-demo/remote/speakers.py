"""Assign each word to the tile whose mouth is moving, then group into turns. Writes segments.json
(speaker: interviewer/guest) with the interviewer = whoever speaks first (the host's intro)."""
import json, numpy as np
z = np.load("tiles_raw.npz"); fps = float(z["fps"]); names = list(z["names"])
J = [names.index(n) for n in ("jawOpen", "mouthLowerDownLeft", "mouthLowerDownRight", "mouthUpperUpLeft", "mouthUpperUpRight", "mouthFunnel")]
act = {}
for k in ("left", "right"):
    m = z[f"{k}_bs"][:, J].sum(1)
    d = np.abs(np.diff(m, prepend=m[0]))                       # mouth movement speed
    a = np.convolve(d, np.ones(8) / 8, "same")
    act[k] = (a - np.median(a)) / (np.percentile(a, 90) - np.median(a) + 1e-6)
words = json.load(open("words.json"))
lab = []
for w in words:
    a, b = int(w["start"] * fps), max(int(w["start"] * fps) + 1, int(w["end"] * fps))
    lab.append(float(act["left"][a:b].mean() - act["right"][a:b].mean()))
lab = np.array(lab)
# smooth over neighbouring words (speakers change rarely), keep sharp at long pauses
sm = np.array([lab[max(0, i - 3):i + 4].mean() for i in range(len(lab))])
spk = np.where(sm > 0, "left", "right")
turns = []
for w, s in zip(words, spk):
    if turns and turns[-1]["tile"] == s and w["start"] - turns[-1]["end"] < 2.0:
        turns[-1]["end"] = w["end"]; turns[-1]["text"] += w["word"]
    else:
        turns.append(dict(tile=str(s), start=w["start"], end=w["end"], text=w["word"]))
host = turns[0]["tile"]
for t in turns:
    t["speaker"] = "interviewer" if t["tile"] == host else "guest"
    t["text"] = t["text"].strip()
json.dump(turns, open("segments.json", "w"), indent=1)
print("host tile:", host)
for t in turns:
    if t["start"] < 700: print(f"{t['start']:7.1f}-{t['end']:7.1f} {t['speaker'][:5]:5s} {t['text'][:110]}")
