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

JMAX, DT, DM = 40, 0.05, 128
CFG = {"tag": "v0", "critic": "critic", "judge": "judge", "robots": "v0", "lam_d": 0.2, "lam_t": 50.0, "rest": False,
       "ahead": True, "resid": True, "lam_m": 1.0, "ctx": False, "calib": False}
H0 = torch.zeros(21)


def setup(**kw):
    global H0
    CFG.update(kw)
    H0 = torch.from_numpy(RB.rest_face()) if CFG["rest"] else torch.zeros(21)
    H0 = H0.cuda()
    RB.USE_CALIB = CFG["calib"]


def batch_robots(rs):
    B = len(rs)
    P = np.zeros((B, JMAX, 21), np.float32); lo = np.zeros((B, JMAX), np.float32); hi = np.zeros_like(lo)
    vmax = np.zeros_like(lo); mask = np.zeros((B, JMAX), bool); gam = np.ones((B, JMAX), np.float32)
    for b, r in enumerate(rs):
        n = len(r["joints"])
        P[b, :n], lo[b, :n], hi[b, :n], vmax[b, :n], mask[b, :n] = r["P"], r["lo"], r["hi"], r["vmax"], True
        gam[b, :n] = r.get("gamma", np.ones(n, np.float32))
    t = lambda x: torch.from_numpy(x).cuda()
    return t(P), t(lo), t(hi), t(vmax), t(mask), t(gam)


class AdapterG(nn.Module):
    def __init__(self):
        super().__init__()
        self.joint = nn.Sequential(nn.Linear(21 + 3 + 2 + 1 + D.AHEAD + 1, DM), nn.GELU(), nn.Linear(DM, DM))
        self.motion = nn.Linear(21, DM)
        self.ctx = nn.Sequential(nn.LayerNorm(2 * 769), nn.Linear(2 * 769, DM)) if CFG["ctx"] else None
        self.pos = nn.Parameter(torch.randn(1, D.PAST + D.AHEAD, DM) * 0.02)
        layer = nn.TransformerDecoderLayer(DM, 4, 2 * DM, 0.0, batch_first=True, norm_first=True)
        self.body = nn.TransformerDecoder(layer, 3)
        self.out = nn.Linear(DM, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)       # starts as exact direct mapping

    def forward(self, hwin, P, lo, hi, vmax, mask, q, qd, qdir_now, qdir_ahead, gam, spwin=None):
        tok = self.joint(torch.cat([P, lo[..., None], hi[..., None], vmax[..., None], q[..., None], qd[..., None],
                                    qdir_now[..., None], qdir_ahead, gam[..., None]], -1))
        mem = self.motion(hwin) + self.pos
        if self.ctx is not None and spwin is not None:              # x_t: what is being said, by whom
            mem = torch.cat([mem, self.ctx(spwin) + self.pos], 1)
        x = self.body(tok, mem, tgt_key_padding_mask=~mask)
        return torch.tanh(self.out(x)[..., 0]) * 0.6


def rollout(model, h, P, lo, hi, vmax, mask, gam=None, adapt=True, smooth=False, sp=None):
    """h [B, PAST+T+AHEAD, 21] -> joint trajectory [B, T, JMAX] (closed loop through the safety layer).
    adapt=False: direct mapping (baseline B0); smooth=True: direct mapping low-passed (control B1)."""
    pinv = torch.linalg.pinv(P)                                    # [B, 21, J]
    qdir = torch.maximum(torch.minimum((h - H0) @ pinv, hi[:, None]), lo[:, None]) * mask[:, None]
    q = qdir[:, D.PAST - 1]; qd = torch.zeros_like(q); out = []; ema = qdir[:, D.PAST - 1]
    for t in range(D.PAST, D.PAST + D.T):
        target = qdir[:, t]
        if smooth:
            ema = 0.35 * qdir[:, t] + 0.65 * ema; target = ema
        if adapt:
            if CFG["ahead"]:
                hw, qa = h[:, t - D.PAST + 1:t + D.AHEAD + 1], qdir[:, t + 1:t + 1 + D.AHEAD]
            else:                                                  # no lookahead: future replaced by the present
                hw = torch.cat([h[:, t - D.PAST + 1:t + 1], h[:, t:t + 1].expand(-1, D.AHEAD, -1)], 1)
                qa = qdir[:, t:t + 1].expand(-1, D.AHEAD, -1)
            spw = sp[:, t - D.PAST + 1:t + D.AHEAD + 1] if sp is not None else None
            out_ = model(hw, P, lo, hi, vmax, mask, q, qd, qdir[:, t], qa.transpose(1, 2),
                         gam if gam is not None else torch.ones_like(lo), spw)
            target = target + out_ if CFG["resid"] else out_ / 0.6     # G-abs: absolute joint targets
        step = torch.maximum(torch.minimum(target - q, vmax * DT), -vmax * DT)
        nq = torch.maximum(torch.minimum(q + step, hi), lo) * mask
        qd, q = (nq - q) / DT, nq
        out.append(q)
    return torch.stack(out, 1), qdir[:, D.PAST:D.PAST + D.T]


def visible(q, P, gam=None):
    """What a person sees: rest face + each joint's (possibly nonlinear) visual effect."""
    if gam is not None:
        q = torch.sign(q) * (q.abs() + 1e-8) ** gam[:, None]
    return torch.clamp(H0 + torch.einsum("btj,bjh->bth", q, P), -1, 1)


def losses(model, R, h, rb, adapt=True, sp=None):
    P, lo, hi, vmax, mask, gam = rb
    q, qdir = rollout(model, h, P, lo, hi, vmax, mask, gam, adapt, sp=sp)
    want = h[:, D.PAST:D.PAST + D.T]
    meaning = 1 - (R(visible(q, P, gam)) * R(want)).sum(-1)
    m = mask[:, None].float()
    direct = (((q - qdir) ** 2) * m).sum((1, 2)) / (m.sum((1, 2)) + 1e-6)
    acc = q[:, 2:] - 2 * q[:, 1:-1] + q[:, :-2]
    temporal = ((acc ** 2) * m).sum((1, 2)) / (m.sum((1, 2)) * acc.shape[1] + 1e-6)
    return meaning, direct, temporal, q


def sample_robots(rng, nrng, B):
    rs = []
    for _ in range(B):
        u = rng.random()
        if CFG["robots"] == "v6":
            rs.append(RB.kian_robot(nrng))
        elif CFG["robots"] == "v5":
            rs.append(RB.named("full") if u < 0.05 else RB.realistic_robot(nrng))
        elif CFG["robots"] == "v3":
            rs.append(RB.named("full") if u < 0.05 else RB.named("kian") if u < 0.1 else RB.synthetic_robot(nrng))
        else:
            rs.append(RB.named("full") if u < 0.15 else RB.named("kian") if u < 0.25 else RB.random_robot(nrng))
    return rs


def train(steps):
    torch.manual_seed(0); rng = random.Random(0); nrng = np.random.default_rng(0)
    R = load_observer(CFG["critic"])
    tr = D.load("train"); print(f"{len(tr)} train streams", flush=True)
    model = AdapterG().cuda()
    print(f"adapter params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps, pct_start=0.05)
    for step in range(1, steps + 1):
        h, sp = D.windows(tr, 128, rng, D.PAST + D.T + D.AHEAD)
        sp = torch.from_numpy(sp).cuda() if CFG["ctx"] else None
        h = torch.from_numpy(h).cuda()
        rb = batch_robots(sample_robots(rng, nrng, 128))
        mean_, dir_, tmp_, _ = losses(model, R, h, rb, sp=sp)
        loss = (CFG["lam_m"] * mean_ + CFG["lam_d"] * dir_ + CFG["lam_t"] * tmp_).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if step % 250 == 0:
            with torch.no_grad():
                m0, _, _, _ = losses(model, R, h, rb, adapt=False)
            print(f"step {step} loss {loss.item():.4f} meaning {mean_.mean().item():.4f} (direct mapping {m0.mean().item():.4f}) "
                  f"dist-from-direct {dir_.mean().item():.4f} accel {tmp_.mean().item():.6f}", flush=True)
            torch.save(model.state_dict(), f"adapter_{CFG['tag']}.pt")


@torch.no_grad()
def evaluate():
    import probes as PR
    torch.manual_seed(1)
    Re, Rt = load_observer(CFG["judge"]), load_observer(CFG["critic"])
    cues = PR.load_probes()
    model = AdapterG().cuda(); model.load_state_dict(torch.load(f"adapter_{CFG['tag']}.pt")); model.eval()
    dv = D.load("dev"); rng = random.Random(3); nrng = np.random.default_rng(3)
    h, sp = D.windows(dv, 512, rng, D.PAST + D.T + D.AHEAD + PR.FUT)
    SPW = torch.from_numpy(sp[:, :D.PAST + D.T + D.AHEAD]).cuda() if CFG["ctx"] else None
    labels = PR.labels(sp[:, D.PAST:])
    h = torch.from_numpy(h[:, :D.PAST + D.T + D.AHEAD]).cuda()
    want = h[:, D.PAST:D.PAST + D.T]
    full_acc = PR.accuracy(cues, want, labels)
    lines = [f"[{CFG['tag']}] held-out people. judge = cos(R_judge(robot face), R_judge(intended face)); R_judge never used in training.",
             "cue retention = how much of each conversational cue a detector trained on real faces still finds on the robot",
             "  (0 = no better than a blank face, 1 = as detectable as on the full human face); cues: " + ", ".join(PR.NAMES),
             f"{'robot':18s} {'joints':>6s} | {'judge direct':>12s} {'judge adapter':>13s} | {'cues direct':>16s} {'cues adapter':>17s} | {'change':>6s} {'smooth x':>8s}"]
    blank = PR.accuracy(cues, H0.expand_as(want).contiguous(), labels)
    if CFG["robots"] == "v6":
        configs = [("HELDOUT " + n, RB.kian_heldout(n)) for n in RB.HELDOUT_KIAN] + [("kian variant", RB.kian_robot(nrng)) for _ in range(6)]
        return _eval_configs(model, Re, cues, h, want, full_acc, blank, configs, lines, labels, SPW)
    configs = [(n, RB.named(n)) for n in ("full", "kian", "no-brows", "no-neck", "no-eyes", "no-mouth")]
    configs += [("kian-locked", RB.robot([j for j in RB.KIAN if j not in ("neck_yaw", "neck_pitch", "left_brow_raise", "right_brow_raise")]))]
    configs += [("random", RB.random_robot(nrng)) for _ in range(4)] + [("synthetic", RB.synthetic_robot(nrng)) for _ in range(4)]
    configs += [("HELDOUT brow+lid", r) for r in RB.heldout_robots(nrng, 4)]
    configs += [("realistic", RB.realistic_robot(nrng)) for _ in range(4)] + [("HELDOUT real brow+lid", r) for r in RB.heldout_realistic(nrng, 4)]
    return _eval_configs(model, Re, cues, h, want, full_acc, blank, configs, lines, labels, SPW)


def _eval_configs(model, Re, cues, h, want, full_acc, blank, configs, lines, labels, SPW=None):
    import probes as PR
    summary = {"direct": [], "adapter": []}
    for name, r in configs:
        rb = batch_robots([r] * len(h)); res = {}
        q1, _ = rollout(model, h, *rb[:5], rb[5], adapt=False, smooth=True)
        smooth_judge = (Re(visible(q1, rb[0], rb[5])) * Re(want)).sum(-1).mean().item()
        for adapt in (False, True):
            q, _ = rollout(model, h, *rb[:5], rb[5], adapt=adapt, sp=SPW if adapt else None)
            vis = visible(q, rb[0], rb[5])
            acc = (q[:, 2:] - 2 * q[:, 1:-1] + q[:, :-2]).abs().mean().item()
            ret = PR.retention(PR.accuracy(cues, vis, labels), full_acc, blank)
            res[adapt] = ((Re(vis) * Re(want)).sum(-1).mean().item(), ret, q, acc)
        change = (res[True][2] - res[False][2]).abs().mean().item()
        summary["direct"].append(res[False][0]); summary["adapter"].append(res[True][0])
        fmt = lambda r: "/".join(f"{x:.2f}" for x in r[:2])
        summary.setdefault("smooth", []).append(smooth_judge)
        lines.append(f"{name:24s} {len(r['joints']):3d} | B0 {res[False][0]:.3f}  B1 {smooth_judge:.3f}  G {res[True][0]:.3f} | "
                     f"cues(speak/listen) B0 {fmt(res[False][1])}  G {fmt(res[True][1])} | change {change:.3f} smoother x{res[False][3] / (res[True][3] + 1e-9):.1f}")
    wins = sum(a > d for a, d in zip(summary["adapter"], summary["direct"]))
    held = [i for i, (n, _) in enumerate(configs) if n.startswith("HELDOUT")]
    lines.append(f"G beats B0 on {wins}/{len(configs)} robots; mean judge B0 {np.mean(summary['direct']):.3f}  B1 {np.mean(summary['smooth']):.3f}  G {np.mean(summary['adapter']):.3f}")
    if held:
        lines.append(f"held-out Kian layouts only: B0 {np.mean([summary['direct'][i] for i in held]):.3f}  B1 {np.mean([summary['smooth'][i] for i in held]):.3f}  G {np.mean([summary['adapter'][i] for i in held]):.3f}")
    text = "\n".join(lines); print(text)
    open(f"results_{CFG['tag']}.txt", "w").write(text + "\n")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "eval", "both"])
    ap.add_argument("--tag", default="v0"); ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--critic", default="critic"); ap.add_argument("--judge", default="judge")
    ap.add_argument("--robots", default="v0"); ap.add_argument("--lam-d", type=float, default=0.2)
    ap.add_argument("--rest", action="store_true")
    ap.add_argument("--no-ahead", action="store_true"); ap.add_argument("--abs", action="store_true")
    ap.add_argument("--lam-m", type=float, default=1.0)
    ap.add_argument("--ctx", action="store_true", help="give G conversation context x_t (both speakers' speech)")
    ap.add_argument("--calib", action="store_true", help="use Kian's render-then-track calibrated actuator effects")
    a = ap.parse_args()
    setup(tag=a.tag, critic=a.critic, judge=a.judge, robots=a.robots, lam_d=a.lam_d, rest=a.rest,
          ahead=not a.no_ahead, resid=not a.abs, lam_m=a.lam_m, ctx=a.ctx, calib=a.calib)
    if a.mode in ("train", "both"):
        train(a.steps)
    if a.mode in ("eval", "both"):
        evaluate()
