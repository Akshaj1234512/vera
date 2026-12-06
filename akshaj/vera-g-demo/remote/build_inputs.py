"""Interviewer-side inputs for the remote (Zoom) interview. The interviewer is the RIGHT tile, always on camera.
- questions.json: the 6 questions (source times) + the guest's real answer window after each (used only to show
  the interviewer's real LISTENING footage while the robot answers; the guest's audio/video are never used)
- interviewer_motion.npz: her 21 G channels for every frame (same normalization as the PBS anchor_inputs.py)
- turns/q{i}.wav: question audio at 24 kHz + silence for the robot's answer"""
import json, sys
import numpy as np, soundfile as sf, scipy.signal as ss
from scipy.spatial.transform import Rotation
sys.path.insert(0, "/data/akshaj/vera-g-demo/ood"); sys.path.insert(0, "/data/akshaj/vera-gr/rishabh")
from extract_face import AU_FROM_BLENDSHAPES
from speech_ai.human import AUS, HEAD_SCALE_DEG, HUMAN_CHANNELS, _robust
Q = [(2.6, 39.9, 41.5, 80.0), (91.9, 101.8, 105.0, 182.5), (185.5, 198.4, 198.7, 227.9), (232.1, 241.5, 242.4, 306.0),
     (310.0, 316.9, 318.1, 440.0), (561.0, 565.0, 579.6, 644.0)]          # (q_start, q_end, listen_start, listen_end)
words = json.load(open("words.json"))
qs = []
for a, b, ls, le in Q:
    qs.append(dict(start=a, end=b, listen_start=ls, listen_end=le,
                   text="".join(w["word"] for w in words if a - 0.1 <= w["start"] <= b).strip()))
wav, sr = sf.read("audio16k.wav", dtype="float32")
w24 = ss.resample_poly(wav, 3, 2).astype(np.float32)
for i, q in enumerate(qs):
    x = w24[int((q["start"] - 0.2) * 24000):int((q["end"] + 0.3) * 24000)]
    x = np.concatenate([x, np.zeros(40 * 24000, np.float32)])
    sf.write(f"turns/q{i}.wav", x, 24000)
    q.update(cut_start=q["start"] - 0.2, q_len=len(x) / 24000 - 40)
json.dump(qs, open("turns/questions.json", "w"), indent=1)
for q in qs: print(round(q["q_len"], 1), q["text"][:120])

z = np.load("tiles_raw.npz"); fps = float(z["fps"]); names = list(z["names"])
ok, B, R = z["right_ok"], z["right_bs"], z["right_R"]
b = {nm: B[:, j] for j, nm in enumerate(names)}
ang = np.zeros((len(ok), 3))
ang[ok] = Rotation.from_matrix(R[ok]).as_euler("YXZ", degrees=True)
ang[:, 1] *= -1
head = np.clip((ang - np.median(ang[ok], 0)) / HEAD_SCALE_DEG, -1, 1)
gaze = np.column_stack([(b["eyeLookOutLeft"] + b["eyeLookInRight"] - b["eyeLookInLeft"] - b["eyeLookOutRight"]) / 2,
                        (b["eyeLookUpLeft"] + b["eyeLookUpRight"] - b["eyeLookDownLeft"] - b["eyeLookDownRight"]) / 2])
g = np.clip((gaze - np.median(gaze[ok], 0)) / (2.5 * np.std(gaze[ok], 0) + 1e-6), -1, 1)
aus = _robust(np.column_stack([AU_FROM_BLENDSHAPES[a](b) for a in AUS]), ok)
human = np.column_stack([head, g, aus]).astype(np.float32); human[~ok] = 0
np.savez_compressed("interviewer_motion.npz", time_s=np.arange(len(ok)) / fps, channels=np.array(HUMAN_CHANNELS),
                    human=human, human_valid=ok.astype(np.float32), fps=fps)
print("motion", human.shape, "std", human.std(0).round(2))
