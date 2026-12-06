"""Build the interviewer-side inputs for the robot conversation.

1. anchor_only.wav : the anchor's speech on the original timeline, guest answers silenced
                     (from segments.json), cut to the interview [0, END_S).
2. anchor_motion.npz: the anchor's 21 G channels (time_s, channels, human, human_valid) from
                     MediaPipe, valid only on frames where the on-screen face is the anchor
                     (identified by the brightness of the clothing just below the chin:
                     her white jacket vs. his dark suit). Same normalization as extract_face.py.
"""

import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import soundfile as sf
from scipy.spatial.transform import Rotation

HERE = Path(__file__).parent
sys.path.insert(0, "/data/akshaj/vera-g-demo/ood")
sys.path.insert(0, "/data/akshaj/vera-gr/rishabh")
from extract_face import AU_FROM_BLENDSHAPES, MODEL  # noqa: E402
from speech_ai.human import AUS, HEAD_SCALE_DEG, HUMAN_CHANNELS, _robust  # noqa: E402

END_S = 411.0   # after this: PBS donation card

# ---- 1. anchor-only audio
segs = json.loads((HERE / "segments.json").read_text())
wav, sr = sf.read(HERE / "audio16k.wav", dtype="float32")
wav = wav[:int(END_S * sr)]
keep = np.zeros(len(wav), bool)
for s in segs:
    if s["speaker"] == "anchor" and s["start"] < END_S:
        keep[int(max(0, s["start"] - 0.15) * sr):int(min(END_S, s["end"] + 0.15) * sr)] = True
sf.write(HERE / "anchor_only.wav", np.where(keep, wav, 0), sr)
print(f"anchor speech {keep.mean() * END_S:.0f} s of {END_S:.0f} s")

# ---- 2. anchor face motion
cap = cv2.VideoCapture(str(HERE / "interview.mp4"))
fps = cap.get(cv2.CAP_PROP_FPS)
opts = mp.tasks.vision.FaceLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)), running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_faces=1, output_face_blendshapes=True, output_facial_transformation_matrixes=True)
rows, names = [], None
with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as lm:
    i = 0
    while i < END_S * fps:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(round(i * 1000 / fps)))
        i += 1
        if not r.face_blendshapes:
            rows.append(None)
            continue
        p = np.array([[q.x, q.y] for q in r.face_landmarks[0]]) * [frame.shape[1], frame.shape[0]]
        x0, x1 = p[:, 0].min(), p[:, 0].max()
        chin, top = p[152, 1], p[10, 1]
        h = chin - top
        y0, y1 = int(min(frame.shape[0] - 2, chin + 0.6 * h)), int(min(frame.shape[0] - 1, chin + 1.4 * h))
        torso = frame[y0:y1 + 1, int(max(0, x0)):int(min(frame.shape[1], x1))]
        lum = float(cv2.cvtColor(torso, cv2.COLOR_BGR2GRAY).mean()) if torso.size else np.nan
        names = [c.category_name for c in r.face_blendshapes[0]]
        rows.append({"bs": [c.score for c in r.face_blendshapes[0]],
                     "R": np.array(r.facial_transformation_matrixes[0])[:3, :3], "lum": lum,
                     "face_h": h / frame.shape[0]})
n = len(rows)
lum = np.array([r["lum"] if r else np.nan for r in rows])
ok = ~np.isnan(lum)
# 2-means on torso luminance: bright cluster = anchor (white jacket)
c = np.percentile(lum[ok], [20, 80])
for _ in range(30):
    lab = np.abs(lum[ok, None] - c[None]).argmin(1)
    c = np.array([lum[ok][lab == k].mean() for k in range(2)])
anchor = np.zeros(n, bool)
anchor[ok] = np.abs(lum[ok, None] - c[None]).argmin(1) == int(np.argmax(c))
# Check against who is talking
t = np.arange(n) / fps
speaking = np.zeros(n, bool)
for s in segs:
    if s["speaker"] == "anchor":
        speaking |= (t >= s["start"]) & (t < s["end"])
print(f"torso luminance centers {c.round(1)}; anchor on screen {anchor.mean():.0%} of frames; "
      f"anchor on screen while she speaks {anchor[speaking].mean():.0%}, while guest speaks {anchor[~speaking & ok].mean():.0%}")

B = np.zeros((n, len(names)))
for k, r in enumerate(rows):
    if r and anchor[k]:
        B[k] = r["bs"]
b = {nm: B[:, j] for j, nm in enumerate(names)}
angles = np.zeros((n, 3))
idx = np.flatnonzero(anchor)
angles[idx] = Rotation.from_matrix(np.stack([rows[k]["R"] for k in idx])).as_euler("YXZ", degrees=True)
angles[:, 1] *= -1          # MediaPipe pitch sign flipped in every clip checked by extract_face.py
rest = np.median(angles[anchor], 0)
head = np.clip((angles - rest) / HEAD_SCALE_DEG, -1, 1)
gaze = np.column_stack([
    (b["eyeLookOutLeft"] + b["eyeLookInRight"] - b["eyeLookInLeft"] - b["eyeLookOutRight"]) / 2,
    (b["eyeLookUpLeft"] + b["eyeLookUpRight"] - b["eyeLookDownLeft"] - b["eyeLookDownRight"]) / 2])
g = gaze - np.median(gaze[anchor], 0)
g = np.clip(g / (2.5 * np.std(g[anchor], 0) + 1e-6), -1, 1)
aus = _robust(np.column_stack([AU_FROM_BLENDSHAPES[a](b) for a in AUS]), anchor)
human = np.column_stack([head, g, aus]).astype(np.float32)
human[~anchor] = 0
np.savez_compressed(HERE / "anchor_motion.npz", time_s=t, channels=np.array(HUMAN_CHANNELS), human=human,
                    human_valid=anchor.astype(np.float32), fps=fps)
print("wrote anchor_motion.npz", n, "frames")
