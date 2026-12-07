"""Deploy on Kian's head: DyaPlex-lite motion -> (B0 direct | B1 direct+smooth | a trained G) -> Kian's 11 actuators.
The intended motion is cleaned the same way for every method: mouth channels rest (closed) whenever the robot's
own voice is silent. Output npz (time_s, kian_names, kian_q) is rendered by play_on_kian.py directly in Kian units.
usage: deploy_kian.py MOTION.npz ROBOT_16K.wav LAYOUT METHOD OUT.npz [--no-ahead] [--abs]
  LAYOUT: kian-full | kian-no-neck | kian-no-brows | kian-no-brows-no-neck ; METHOD: B0 | B1 | <G tag>"""
import argparse, sys
import numpy as np, soundfile as sf, torch
import data as D, robots as RB, adapter as A

ap = argparse.ArgumentParser()
ap.add_argument("motion"); ap.add_argument("wav"); ap.add_argument("layout"); ap.add_argument("method"); ap.add_argument("out")
ap.add_argument("--no-ahead", action="store_true"); ap.add_argument("--abs", action="store_true")
a = ap.parse_args()
A.setup(rest=True, ahead=not a.no_ahead, resid=not a.abs)
h0 = RB.rest_face()
h = np.load(a.motion)["human"].astype(np.float32); T = len(h)
# silence gating of mouth channels from the robot's own voice (20 Hz)
w, sr = sf.read(a.wav, dtype="float32"); hop = sr // 20; n = min(T, len(w) // hop)
db = 20 * np.log10(np.sqrt(np.mean(w[:n * hop].reshape(n, hop) ** 2, 1)) + 1e-6)
g = np.clip((db + 50) / 10, 0, 1); g = np.array([g[max(0, k - 2):k + 2].max() for k in range(n)])
g = np.convolve(np.pad(g, (0, T - n)), np.ones(3) / 3, "same")
MOUTH = [RB.HUMAN_CHANNELS.index(c) for c in ("jaw_drop", "lower_lip_depressor", "upper_lip_raiser", "lip_corner_puller",
                                               "lip_corner_depressor", "lip_puckerer", "lip_stretcher", "chin_raiser")]
h[:, MOUTH] = h0[MOUTH] + (h[:, MOUTH] - h0[MOUTH]) * g[:, None]
r = RB.kian_heldout(a.layout)
P, lo, hi, vmax, mask, gam = A.batch_robots([r])
pad = np.concatenate([np.repeat(h[:1], D.PAST, 0), h, np.repeat(h[-1:], D.AHEAD + 1, 0)])
hp = torch.from_numpy(pad).cuda()[None]
model = None
if a.method not in ("B0", "B1"):
    model = A.AdapterG().cuda(); model.load_state_dict(torch.load(f"adapter_{a.method}.pt")); model.eval()
with torch.no_grad():
    pinv = torch.linalg.pinv(P)
    qdir = torch.maximum(torch.minimum((hp - A.H0) @ pinv, hi[:, None]), lo[:, None]) * mask[:, None]
    q = qdir[:, D.PAST - 1].clone(); qd = torch.zeros_like(q); ema = q.clone(); traj = []
    for t in range(D.PAST, D.PAST + T):
        target = qdir[:, t]
        if a.method == "B1":
            ema = 0.35 * qdir[:, t] + 0.65 * ema; target = ema
        if model is not None:
            if A.CFG["ahead"]:
                hw, qa = hp[:, t - D.PAST + 1:t + D.AHEAD + 1], qdir[:, t + 1:t + 1 + D.AHEAD]
            else:
                hw = torch.cat([hp[:, t - D.PAST + 1:t + 1], hp[:, t:t + 1].expand(-1, D.AHEAD, -1)], 1); qa = qdir[:, t:t + 1].expand(-1, D.AHEAD, -1)
            o = model(hw, P, lo, hi, vmax, mask, q, qd, qdir[:, t], qa.transpose(1, 2), gam)
            target = target + o if A.CFG["resid"] else o / 0.6
        step = torch.maximum(torch.minimum(target - q, vmax * A.DT), -vmax * A.DT)
        nq = torch.maximum(torch.minimum(q + step, hi), lo) * mask
        qd, q = (nq - q) / A.DT, nq
        traj.append(q[0, :len(r["joints"])].cpu().numpy())
traj = np.stack(traj)
act = RB.kian_to_actuators(traj, r["joints"])
names = list(RB.KIAN_ACT)
kq = np.stack([act.get(nm, np.zeros(T)) for nm in names], 1).astype(np.float32)   # missing actuators stay at rest
np.savez_compressed(a.out, time_s=(np.arange(T) + 1) * 0.05, kian_names=np.array(names), kian_q=kq,
                    layout=np.array(a.layout), method=np.array(a.method))
print(f"{a.method} on {a.layout}: wrote {a.out} ({T / 20:.0f} s); actuator std", dict(zip(names, kq.std(0).round(3))))
