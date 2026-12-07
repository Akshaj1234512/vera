"""Variance-match the audio->face output on VALIDATION sessions only.
gain_j = std(real_j) / std(pred_j) for channels with val r >= 0.2; others gain 1 (left near-still).
Applied to the P1007 (test) prediction to make audio-stream-cal.npz."""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
import train as T

items = T.load("naturalistic-dev")
rep = json.loads((T.OUT / "report.json").read_text())
val = [it for it in items if it["session"] in set(rep["val_sessions"])]
model = T.Audio2Face().cuda(); model.load_state_dict(torch.load(T.OUT / "audio2face.pt")); model.eval()
names = json.loads((T.OUT / "channels.json").read_text())
P = np.concatenate([T.predict(model, it)[it["valid"] > .5] for it in val])
R = np.concatenate([it["human"][it["valid"] > .5] for it in val])
r = np.array([np.corrcoef(P[:, j], R[:, j])[0, 1] for j in range(21)])
mu_p, mu_r = P.mean(0), R.mean(0)
gain = np.where(r >= 0.2, R.std(0) / (P.std(0) + 1e-6), 1.0)
cal = {"gain": dict(zip(names, gain.round(2).tolist())), "val_r": dict(zip(names, r.round(2).tolist()))}
(T.OUT / "calibration.json").write_text(json.dumps(cal, indent=1))
print({n: (round(float(g), 2), round(float(x), 2)) for n, g, x in zip(names, gain, r) if x >= 0.2})
s = dict(np.load(T.OUT / "P1007-audio-stream.npz", allow_pickle=True))
p = np.load(T.OUT / "pred/V00_S0908_I00000372_P1007.npy")
p = np.clip(mu_r + (p - mu_p) * gain, -1, 1).astype(np.float32)
real = np.load("/data/rthakur/vera/data/seamless-motion/naturalistic-test/V00_S0908_I00000372_P1007/stream.npz")
v = real["human_valid"] > .5
for j in (19, 15, 13):
    print(names[j], "real std %.3f  calibrated std %.3f  r %.2f" % (real["human"][v, j].std(), p[v, j].std(), np.corrcoef(p[v, j], real["human"][v, j])[0, 1]))
s["human"] = p
s["teacher_source"] = np.array("audio2face_from_respondent_voice_only_variance_matched_on_val")
np.savez_compressed(T.OUT / "P1007-audio-stream-cal.npz", **s)
