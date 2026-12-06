"""Classify every source frame inside the anchor's question windows into shots:
anchor shot (show real), guest shot (contains the guest's face -> hide), other (B-roll/wide/graphics -> show real).
Also finds quiet 'listening' clips of the anchor (on camera, not speaking, mouth closed) for the robot's answer turns.
Writes shots.json."""
import json, sys
import cv2, numpy as np, soundfile as sf, mediapipe as mp
sys.path.insert(0, "/data/akshaj/vera-g-demo/ood")
from extract_face import MODEL
I = "/data/akshaj/vera-g-demo/interview"
am = np.load(f"{I}/anchor_motion.npz"); vis = am["human_valid"] > 0.5; fps = float(am["fps"]); N = len(vis)
qs = json.load(open("questions.json"))
cap = cv2.VideoCapture(f"{I}/interview.mp4")
opts = mp.tasks.vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
                                             running_mode=mp.tasks.vision.RunningMode.VIDEO, num_faces=2)
faces = np.zeros(N, int); hist = np.zeros((N, 48), np.float32)
with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as lm:
    for k in range(N):
        ok, fr = cap.read()
        if not ok: break
        small = cv2.resize(fr, (160, 90))
        hist[k] = np.concatenate([cv2.calcHist([small], [c], None, [16], [0, 256]).reshape(-1) for c in range(3)]) / (160 * 90)
        if k % 2 == 0:
            r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)), int(k * 1000 / fps))
            faces[k] = len(r.face_landmarks)
        else:
            faces[k] = faces[k - 1]
# shot boundaries from colour-histogram jumps
d = np.r_[0, np.abs(np.diff(hist, axis=0)).sum(1)]
cuts = [0] + [k for k in range(1, N) if d[k] > 0.5] + [N]
label = np.empty(N, object)
shots = []
for a, b in zip(cuts, cuts[1:]):
    if b - a < 1: continue
    v, f = vis[a:b].mean(), (faces[a:b] > 0).mean()
    kind = "anchor" if v > 0.4 else ("guest" if f > 0.3 else "other")
    label[a:b] = kind; shots.append((a, b, kind, round(v, 2), round(f, 2)))
# quiet listening clips: anchor shot, not speaking, low jaw/lip activity, >= 1.5 s
w, sr = sf.read(f"{I}/anchor_only.wav", dtype="float32")
segs = json.load(open(f"{I}/segments.json"))
t = np.arange(N) / fps
speak = np.zeros(N, bool)
for s in segs:
    if s["speaker"] == "anchor": speak |= (t >= s["start"] - 0.2) & (t < s["end"] + 0.1)
ch = list(am["channels"]); mouth = np.abs(am["human"][:, [ch.index("jaw_drop"), ch.index("lower_lip_depressor")]]).sum(1)
quiet = (label == "anchor") & vis & ~speak
runs, k = [], 0
while k < N:
    if quiet[k]:
        j = k
        while j < N and quiet[j]: j += 1
        if j - k >= 30: runs.append((k + 3, j - 3, float(mouth[k:j].mean())))
        k = j
    else: k += 1
print("shots:", len(shots), {kd: round(sum(b - a for a, b, kk, *_ in shots if kk == kd) / fps, 1) for kd in ("anchor", "guest", "other")}, "s")
print("quiet listening runs (s):", [(round(a / fps, 1), round((b - a) / fps, 1), round(m, 2)) for a, b, m in runs])
json.dump(dict(label=[str(x) for x in label], shots=shots, quiet=runs), open("shots.json", "w"))
