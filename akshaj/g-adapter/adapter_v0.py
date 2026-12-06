"""New G: an embodiment adapter.  joints = direct mapping + learned correction, for ANY robot head.

Per 50 ms step t, inputs:
  intended motion  h[t-9 .. t+4]          DyaPlex-lite's 21 face channels, 0.5 s past + 0.2 s ahead
  one token per joint j:                   visual effect P[j] (21), range lo/hi, max speed,
                                           current position q, velocity, direct-mapping target now and next 0.2 s
Output: a target per joint = q_direct + delta, then the hard safety layer (range + speed from the current pose).
The robot is a SET of joint tokens, so the same network drives a 9-joint or a 27-joint head.

Training (randomized robots, real Seamless motion), closed-loop rollouts of 2 s:
  L = L_meaning + lam_d * L_direct + lam_t * L_temporal
  L_meaning  = 1 - cos(R(robot's visible face), R(intended face))     R = frozen proxy observer
  L_direct   = mean (q - q_direct)^2   (stay close to direct mapping; zero correction when it already works)
  L_temporal = mean joint acceleration^2
usage: adapter.py train [steps] | adapter.py eval
"""
import random
import sys
import numpy as np
import torch
from torch import nn
import data as D
import robots as RB
from observer import load_observer

JMAX, DT, DM = RB.J_BASE, 0.05, 128
LAM_D, LAM_T = 0.2, 50.0


def batch_robots(rs):
    B = len(rs)
    P = np.zeros((B, JMAX, 21), np.float32); lo = np.zeros((B, JMAX), np.float32); hi = np.zeros_like(lo)
    vmax = np.zeros_like(lo); mask = np.zeros((B, JMAX), bool)
    for b, r in enumerate(rs):
        n = len(r["joints"])
        P[b, :n], lo[b, :n], hi[b, :n], vmax[b, :n], mask[b, :n] = r["P"], r["lo"], r["hi"], r["vmax"], True
    t = lambda x: torch.from_numpy(x).cuda()
    return t(P), t(lo), t(hi), t(vmax), t(mask)


class AdapterG(nn.Module):
    def __init__(self):
        super().__init__()
        self.joint = nn.Sequential(nn.Linear(21 + 3 + 2 + 1 + D.AHEAD, DM), nn.GELU(), nn.Linear(DM, DM))
        self.motion = nn.Linear(21, DM)
        self.pos = nn.Parameter(torch.randn(1, D.PAST + D.AHEAD, DM) * 0.02)
        layer = nn.TransformerDecoderLayer(DM, 4, 2 * DM, 0.0, batch_first=True, norm_first=True)
        self.body = nn.TransformerDecoder(layer, 3)
        self.out = nn.Linear(DM, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)       # starts as exact direct mapping

    def forward(self, hwin, P, lo, hi, vmax, mask, q, qd, qdir_now, qdir_ahead):
        tok = self.joint(torch.cat([P, lo[..., None], hi[..., None], vmax[..., None], q[..., None], qd[..., None],
                                    qdir_now[..., None], qdir_ahead], -1))
        mem = self.motion(hwin) + self.pos
        x = self.body(tok, mem, tgt_key_padding_mask=~mask)
        return torch.tanh(self.out(x)[..., 0]) * 0.6


def rollout(model, h, P, lo, hi, vmax, mask, adapt=True):
    """h [B, PAST+T+AHEAD, 21] -> joint trajectory [B, T, JMAX] (closed loop through the safety layer)."""
    pinv = torch.linalg.pinv(P)                                    # [B, 21, J]
    qdir = torch.maximum(torch.minimum(h @ pinv, hi[:, None]), lo[:, None]) * mask[:, None]
    q = qdir[:, D.PAST - 1]; qd = torch.zeros_like(q); out = []
    for t in range(D.PAST, D.PAST + D.T):
        target = qdir[:, t]
        if adapt:
            target = target + model(h[:, t - D.PAST + 1:t + D.AHEAD + 1], P, lo, hi, vmax, mask, q, qd, qdir[:, t],
                                    qdir[:, t + 1:t + 1 + D.AHEAD].transpose(1, 2))
        step = torch.maximum(torch.minimum(target - q, vmax * DT), -vmax * DT)
        nq = torch.maximum(torch.minimum(q + step, hi), lo) * mask
        qd, q = (nq - q) / DT, nq
        out.append(q)
    return torch.stack(out, 1), qdir[:, D.PAST:D.PAST + D.T]


def visible(q, P):
    return torch.clamp(torch.einsum("btj,bjh->bth", q, P), -1, 1)


def losses(model, R, h, rb, adapt=True):
    P, lo, hi, vmax, mask = rb
    q, qdir = rollout(model, h, P, lo, hi, vmax, mask, adapt)
    want = h[:, D.PAST:D.PAST + D.T]
    meaning = 1 - (R(visible(q, P)) * R(want)).sum(-1)
    m = mask[:, None].float()
    direct = (((q - qdir) ** 2) * m).sum((1, 2)) / (m.sum((1, 2)) + 1e-6)
    acc = q[:, 2:] - 2 * q[:, 1:-1] + q[:, :-2]
    temporal = ((acc ** 2) * m).sum((1, 2)) / (m.sum((1, 2)) * acc.shape[1] + 1e-6)
    return meaning, direct, temporal, q


def sample_robots(rng, nrng, B):
    rs = []
    for _ in range(B):
        u = rng.random()
        rs.append(RB.named("full") if u < 0.15 else RB.named("kian") if u < 0.25 else RB.random_robot(nrng))
    return rs


def train(steps):
    torch.manual_seed(0); rng = random.Random(0); nrng = np.random.default_rng(0)
    R = load_observer("critic")
    tr = D.load("train"); print(f"{len(tr)} train streams", flush=True)
    model = AdapterG().cuda()
    print(f"adapter params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps, pct_start=0.05)
    for step in range(1, steps + 1):
        h, _ = D.windows(tr, 128, rng, D.PAST + D.T + D.AHEAD)
        h = torch.from_numpy(h).cuda()
        rb = batch_robots(sample_robots(rng, nrng, 128))
        mean_, dir_, tmp_, _ = losses(model, R, h, rb)
        loss = (mean_ + LAM_D * dir_ + LAM_T * tmp_).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if step % 250 == 0:
            with torch.no_grad():
                m0, _, _, _ = losses(model, R, h, rb, adapt=False)
            print(f"step {step} loss {loss.item():.4f} meaning {mean_.mean().item():.4f} (direct mapping {m0.mean().item():.4f}) "
                  f"dist-from-direct {dir_.mean().item():.4f} accel {tmp_.mean().item():.6f}", flush=True)
            torch.save(model.state_dict(), "adapter_g.pt")


@torch.no_grad()
def evaluate():
    torch.manual_seed(1)
    Re, Rt = load_observer("judge"), load_observer("critic")
    model = AdapterG().cuda(); model.load_state_dict(torch.load("adapter_g.pt")); model.eval()
    dv = D.load("dev"); rng = random.Random(3); nrng = np.random.default_rng(3)
    h, _ = D.windows(dv, 512, rng, D.PAST + D.T + D.AHEAD); h = torch.from_numpy(h).cuda()
    print("held-out people (dev). meaning = cos(R(robot face), R(intended face)), higher is better; R_judge was NOT used in training")
    print(f"{'robot':10s} {'joints':>6s} | {'direct judge':>13s} {'adapter judge':>14s} | {'direct critic':>14s} {'adapter critic':>15s} | {'change':>7s} {'accel ratio':>11s}")
    configs = [("full", None), ("kian", None), ("no-brows", None), ("no-neck", None), ("no-eyes", None), ("no-mouth", None)] + \
              [("random", RB.random_robot(nrng)) for _ in range(8)]
    for name, rr in configs:
        r = rr if rr is not None else RB.named(name)
        rb = batch_robots([r] * len(h))
        res = {}
        for adapt in (False, True):
            q, qdir = rollout(model, h, *rb, adapt=adapt)
            want = h[:, D.PAST:D.PAST + D.T]; vis = visible(q, rb[0])
            acc = (q[:, 2:] - 2 * q[:, 1:-1] + q[:, :-2]).abs().mean().item()
            res[adapt] = ((Re(vis) * Re(want)).sum(-1).mean().item(), (Rt(vis) * Rt(want)).sum(-1).mean().item(), q, acc)
        change = (res[True][2] - res[False][2]).abs().mean().item()
        print(f"{name:10s} {len(r['joints']):6d} | {res[False][0]:13.3f} {res[True][0]:14.3f} | {res[False][1]:14.3f} {res[True][1]:15.3f} | "
              f"{change:7.3f} {res[True][3] / (res[False][3] + 1e-9):11.2f}")


if __name__ == "__main__":
    train(int(sys.argv[2]) if len(sys.argv) > 2 else 6000) if sys.argv[1] == "train" else evaluate()
