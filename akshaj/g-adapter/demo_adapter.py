"""Run direct mapping and the adapter on a real generated conversation for a given (possibly restricted) robot,
and write realized-motion files that play_on_kian.py can render.
usage: demo_adapter.py MOTION.npz OUT_PREFIX --drop neck_yaw,neck_pitch,left_brow_raise,right_brow_raise"""
import argparse
import numpy as np
import torch
import data as D
import robots as RB
import adapter as A
from observer import load_observer

ap = argparse.ArgumentParser()
ap.add_argument("motion"); ap.add_argument("out")
ap.add_argument("--drop", default="")
a = ap.parse_args()
drop = [d for d in a.drop.split(",") if d]
joints = [j for j in RB.KIAN if j not in drop]
r = RB.robot(joints, name="kian-locked")
h = np.load(a.motion)["human"].astype(np.float32)                     # [T, 21] at 20 Hz
T = len(h)
pad = np.concatenate([np.repeat(h[:1], D.PAST, 0), h, np.repeat(h[-1:], D.AHEAD + 1, 0)])
model = A.AdapterG().cuda(); model.load_state_dict(torch.load("adapter_g.pt")); model.eval()
P, lo, hi, vmax, mask = A.batch_robots([r])
hp = torch.from_numpy(pad).cuda()[None]
pinv = torch.linalg.pinv(P)
qdir = torch.maximum(torch.minimum(hp @ pinv, hi[:, None]), lo[:, None]) * mask[:, None]
out = {}
with torch.no_grad():
    for adapt in (False, True):
        q = qdir[:, D.PAST - 1].clone(); qd = torch.zeros_like(q); traj = []
        for t in range(D.PAST, D.PAST + T):
            target = qdir[:, t]
            if adapt:
                target = target + model(hp[:, t - D.PAST + 1:t + D.AHEAD + 1], P, lo, hi, vmax, mask, q, qd, qdir[:, t],
                                        qdir[:, t + 1:t + 1 + D.AHEAD].transpose(1, 2))
            step = torch.maximum(torch.minimum(target - q, vmax * A.DT), -vmax * A.DT)
            nq = torch.maximum(torch.minimum(q + step, hi), lo) * mask
            qd, q = (nq - q) / A.DT, nq
            traj.append(q[0, :len(joints)].cpu().numpy())
        out[adapt] = np.stack(traj)
# per-joint behaviour and meaning score over 2 s windows (judge = independent observer)
Rj = load_observer("judge")
want = torch.from_numpy(h).cuda()
def score(q):
    vis = A.visible(torch.from_numpy(q).cuda()[None], P[:, :len(joints)])[0]
    n = (T // D.T) * D.T
    return (Rj(vis[:n].reshape(-1, D.T, 21)) * Rj(want[:n].reshape(-1, D.T, 21))).sum(-1).mean().item()
print(f"robot: Kian minus {drop} ({len(joints)} joints)")
print(f"judge meaning score: direct {score(out[False]):.3f} -> adapter {score(out[True]):.3f}")
print(f"{'joint':20s} {'direct std':>10s} {'adapter std':>11s} {'mean |change|':>13s}")
for k, j in enumerate(joints):
    print(f"{j:20s} {out[False][:, k].std():10.3f} {out[True][:, k].std():11.3f} {np.abs(out[True][:, k] - out[False][:, k]).mean():13.3f}")
# write realized-motion files in the 27-joint layout (radians) for the renderer
for adapt, tag in ((False, "direct"), (True, "adapter")):
    full = np.zeros((T, RB.J_BASE), np.float32)
    for k, j in enumerate(joints):
        idx = RB.CHANNELS.index(j); full[:, idx] = out[adapt][:, k] * RB.SCALE[idx]
    np.savez_compressed(f"{a.out}-{tag}.npz", time_s=(np.arange(T) + 1) * 0.05, channels=np.array(RB.CHANNELS),
                        robot_q=full, commanded_q=full)
print("wrote", a.out + "-direct.npz", a.out + "-adapter.npz")
