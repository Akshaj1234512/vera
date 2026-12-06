"""Cut each anchor question (full turn) from anchor_only_24k.wav and pad with silence for the robot's answer."""
import json, numpy as np, soundfile as sf
segs = json.load(open("segments.json"))
turns = []
for x in segs:
    if x["start"] >= 411: break
    if turns and turns[-1]["sp"] == x["speaker"]:
        turns[-1]["end"] = x["end"]; turns[-1]["text"] += " " + x["text"]
    else:
        turns.append(dict(sp=x["speaker"], start=x["start"], end=x["end"], text=x["text"]))
qs = [t for t in turns if t["sp"] == "anchor"]
wav, sr = sf.read("anchor_only_24k.wav", dtype="float32")
for i, q in enumerate(qs):
    a, b = int(max(0, q["start"] - 0.2) * sr), int((q["end"] + 0.3) * sr)
    pad = 12 if i == len(qs) - 1 else 40
    x = np.concatenate([wav[a:b], np.zeros(pad * sr, np.float32)])
    sf.write(f"turns/q{i}.wav", x, sr)
    q.update(cut_start=a / sr, cut_end=b / sr, q_len=(b - a) / sr)
json.dump(qs, open("turns/questions.json", "w"), indent=1)
print(len(qs), [round(q["q_len"], 1) for q in qs])
