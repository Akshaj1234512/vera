"""Preference-based RL on top of the behaviour-cloned adapter: let a limited robot head find its OWN ways to say
what a person would have said with their face, judged by people in conversational context.

Pieces (all capability-conditioned: one network for every Kian actuator layout):
  pi_theta  stochastic G.  target = direct mapping + mu_theta(...) + sigma_theta(...) * eps
            eps is SMOOTH noise (gesture-scale, ~0.3 s), so exploration looks like a nod/blink/brow flash, not jitter.
            Initialised from the BC adapter (K-free), which stays frozen as the reference pi_BC.
  R_phi     ensemble of reward models trained on pairwise choices (Bradley-Terry). Input = what the rater saw and
            heard: the ROBOT's actuator trajectory + which joints it has (P, range, speed) + both speakers' speech.
            It never sees the human face it came from, so it can reward a substitution that looks nothing like it.
  objective max  E[ mean_k R_k - kappa * std_k R_k ]                    (pessimistic: unexplored = not trusted)
                 - beta  * KL(pi_theta || pi_BC)                         (stay near natural behaviour)
                 - lam_c * relu(cue_floor - cue retention)              (don't erase speaking/listening signals)
                 - lam_t * jerk
            optimised with reparameterised (pathwise) policy gradients through the closed-loop safety layer.
  queries   per moment x layout: sample candidates from pi_theta at several noise scales; ask people about the pairs
            where the ensemble disagrees most (plus one anchor pair vs direct mapping per moment).

usage:
  rl.py simulate [--rounds 3]   end-to-end test with SIMULATED raters (judge2 plays the human); plumbing check only
  rl.py fit PAIRS.json          fit R_phi on real human pairs                       (round k, step 1)
  rl.py train --tag T           improve pi_theta against R_phi                      (round k, step 2)
  rl.py propose MOMENTS.json    candidates + query pairs for the next rating round  (round k, step 3)
"""
import argparse, json, math, random, sys
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import adapter as A
import data as D
import robots as RB
from observer import load_observer

DEV = "cuda"
SIG0 = 0.15          # exploration scale at init, normalised joint units (fraction of each joint's range)
SMOOTH = 6           # noise kernel std in frames (0.3 s)
K_ENS = 5


# ------------------------------------------------------------------ policy
class PolicyG(A.AdapterG):
    """AdapterG + a per-joint log-std head. Same inputs; mean starts as the BC adapter."""
    def __init__(self):
        super().__init__()
        self.logstd = nn.Linear(A.DM, 1)
        nn.init.zeros_(self.logstd.weight); nn.init.constant_(self.logstd.bias, math.log(SIG0))

    def forward(self, hwin, P, lo, hi, vmax, mask, q, qd, qdir_now, qdir_ahead, gam, spwin=None):
        tok = self.joint(torch.cat([P, lo[..., None], hi[..., None], vmax[..., None], q[..., None], qd[..., None],
                                    qdir_now[..., None], qdir_ahead, gam[..., None]], -1))
        mem = self.motion(hwin) + self.pos
        if self.ctx is not None and spwin is not None:
            mem = torch.cat([mem, self.ctx(spwin) + self.pos], 1)
        x = self.body(tok, mem, tgt_key_padding_mask=~mask)
        mu = torch.tanh(self.out(x)[..., 0]) * 0.6
        logstd = self.logstd(x)[..., 0].clamp(math.log(0.02), math.log(0.5))
        return mu, logstd


def smooth_noise(B, T, J, gen=None):
    """Unit-variance, temporally smooth noise [B, T, J] (Gaussian kernel, std SMOOTH frames)."""
    k = torch.arange(-3 * SMOOTH, 3 * SMOOTH + 1, device=DEV, dtype=torch.float32)
    k = torch.exp(-0.5 * (k / SMOOTH) ** 2); k = k / k.norm()
    w = torch.randn(B * J, 1, T + len(k) - 1, device=DEV, generator=gen)
    return F.conv1d(w, k[None, None]).view(B, J, T).transpose(1, 2)


def rollout_pi(pi, bc, h, rb, eps=None, scale=1.0, mean_only=False):
    """Closed-loop rollout. Returns q [B,T,J], qdir, and per-step (mu, logstd, mu_bc) for the KL term."""
    P, lo, hi, vmax, mask, gam = rb
    B = h.shape[0]
    pinv = torch.linalg.pinv(P)
    qdir = torch.maximum(torch.minimum((h - A.H0) @ pinv, hi[:, None]), lo[:, None]) * mask[:, None]
    q = qdir[:, D.PAST - 1]; qd = torch.zeros_like(q); out, mus, lss, mbs = [], [], [], []
    if eps is None and not mean_only:
        eps = smooth_noise(B, D.T, A.JMAX)
    for i, t in enumerate(range(D.PAST, D.PAST + D.T)):
        hw, qa = h[:, t - D.PAST + 1:t + D.AHEAD + 1], qdir[:, t + 1:t + 1 + D.AHEAD].transpose(1, 2)
        mu, ls = pi(hw, P, lo, hi, vmax, mask, q, qd, qdir[:, t], qa, gam)
        with torch.no_grad():
            mb = bc(hw, P, lo, hi, vmax, mask, q, qd, qdir[:, t], qa, gam)
        a = mu if mean_only else mu + scale * ls.exp() * eps[:, i]
        target = qdir[:, t] + a
        step = torch.maximum(torch.minimum(target - q, vmax * A.DT), -vmax * A.DT)
        nq = torch.maximum(torch.minimum(q + step, hi), lo) * mask
        qd, q = (nq - q) / A.DT, nq
        out.append(q); mus.append(mu); lss.append(ls); mbs.append(mb)
    st = lambda x: torch.stack(x, 1)
    return st(out), qdir[:, D.PAST:D.PAST + D.T], st(mus), st(lss), st(mbs)


def kl_to_bc(mu, ls, mb, mask):
    """KL(N(mu, s) || N(mu_bc, SIG0)) per sample, averaged over valid joints and time."""
    s0 = math.log(SIG0)
    kl = (s0 - ls) + (torch.exp(2 * ls) + (mu - mb) ** 2) / (2 * SIG0 ** 2) - 0.5
    m = mask[:, None].float()
    return (kl * m).sum((1, 2)) / (m.sum((1, 2)) + 1e-6)


# ------------------------------------------------------------------ reward model (what a rater saw + heard)
class RewardNet(nn.Module):
    def __init__(self, dm=96):
        super().__init__()
        self.static = nn.Sequential(nn.Linear(21 + 3, dm), nn.GELU(), nn.Linear(dm, dm))   # which joint this is
        self.dyn = nn.Sequential(nn.Linear(dm + 2, dm), nn.GELU(), nn.Linear(dm, dm))      # what it did
        self.sp = nn.Sequential(nn.LayerNorm(1538), nn.Linear(1538, dm))
        self.gru = nn.GRU(2 * dm, dm, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Linear(2 * dm, dm), nn.GELU(), nn.Linear(dm, 1))

    def forward(self, q, rb, sp):                      # q [B,T,J], sp [B,T,1538] -> [B]
        P, lo, hi, vmax, mask, gam = rb
        s = self.static(torch.cat([P, lo[..., None], hi[..., None], vmax[..., None]], -1))         # [B,J,dm]
        vel = torch.cat([torch.zeros_like(q[:, :1]), q[:, 1:] - q[:, :-1]], 1) / A.DT
        x = self.dyn(torch.cat([s[:, None].expand(-1, q.shape[1], -1, -1), q[..., None], vel[..., None] * 0.1], -1))
        m = mask[:, None, :, None].float()
        face = (x * m).sum(2) / (m.sum(2) + 1e-6)                                                 # [B,T,dm]
        y = self.gru(torch.cat([face, self.sp(sp)], -1))[0].mean(1)
        return 3 * torch.tanh(self.head(y)[..., 0] / 3)          # bounded: no reward can be pushed to infinity


class Ensemble(nn.Module):
    def __init__(self, k=K_ENS):
        super().__init__()
        self.nets = nn.ModuleList(RewardNet() for _ in range(k))

    def forward(self, q, rb, sp):                      # -> [K, B]
        return torch.stack([n(q, rb, sp) for n in self.nets])


def fit_reward(ens, data, steps=1500, lr=3e-4, seed=0, val=None):
    """data: list of (qa [T,J], qb [T,J], rb tuple (unbatched), sp [T,1538], y) with y = 1 if a preferred.
    Each member gets its own bootstrap resample (deep-ensemble disagreement); keep the step with the best
    held-out agreement (early stopping), since a reward model that overfits is exactly what RL exploits."""
    import copy
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(ens.parameters(), lr=lr, weight_decay=1e-2)
    n = len(data); boots = [torch.randint(0, n, (n,), generator=g) for _ in ens.nets]
    best, best_state = -1, None
    for step in range(1, steps + 1):
        loss = 0
        for k, net in enumerate(ens.nets):
            idx = boots[k][torch.randint(0, n, (64,), generator=g)]
            qa, qb, rb, sp, y = collate([data[i] for i in idx])
            logit = net(qa, rb, sp) - net(qb, rb, sp)
            loss = loss + F.binary_cross_entropy_with_logits(logit, y)
        opt.zero_grad(); loss.backward(); opt.step()
        if val and step % 100 == 0:
            accv = pref_accuracy(ens, val)
            if accv > best:
                best, best_state = accv, copy.deepcopy(ens.state_dict())
    if best_state is not None:
        ens.load_state_dict(best_state)
    return loss.item() / len(ens.nets), best


def collate(items):
    qa = torch.stack([x[0] for x in items]); qb = torch.stack([x[1] for x in items])
    rb = tuple(torch.stack([x[2][i] for x in items]) for i in range(6))
    sp = torch.stack([x[3] for x in items]); y = torch.tensor([float(x[4]) for x in items], device=DEV)
    return qa, qb, rb, sp, y


def pref_accuracy(ens, data):
    with torch.no_grad():
        qa, qb, rb, sp, y = collate(data)
        p = (ens(qa, rb, sp) - ens(qb, rb, sp)).mean(0) > 0
        return (p.float() == y).float().mean().item()


# ------------------------------------------------------------------ policy improvement
def train_policy(pi, bc, ens, tr, steps, kl_target=0.5, kappa=1.0, lam_c=5.0, lam_t=50.0, seed=0, log=print):
    """Pathwise policy gradient on the pessimistic ensemble reward, measured RELATIVE to the BC policy on the same
    window and robot (so the reward's arbitrary scale cancels).  beta adapts to keep KL(pi||BC) near kl_target
    (a trust region: the policy may only move as far as the reward model has evidence)."""
    import probes as PR
    cues = PR.load_probes(); cues.train()            # cuDNN GRU backward needs train mode (no dropout)
    for p in ens.parameters(): p.requires_grad_(False)
    for p in cues.parameters(): p.requires_grad_(False)
    rng = random.Random(seed); nrng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(pi.parameters(), lr=1e-4, weight_decay=0.01)
    beta = 1.0
    for step in range(1, steps + 1):
        hw, sp = D.windows(tr, 64, rng, D.PAST + D.T + D.AHEAD + PR.FUT)
        labels = PR.labels(sp[:, D.PAST:]); h = torch.from_numpy(hw[:, :D.PAST + D.T + D.AHEAD]).to(DEV)
        spT = torch.from_numpy(sp[:, D.PAST:D.PAST + D.T]).to(DEV)
        rb = A.batch_robots(A.sample_robots(rng, nrng, 64))
        q, qdir, mu, ls, mb = rollout_pi(pi, bc, h, rb)
        with torch.no_grad():
            qb, _ = A.rollout(bc, h, *rb[:5], rb[5], adapt=True)
            rbc = ens(qb, rb, spT)
        adv = ens(q, rb, spT) - rbc                                   # [K, B]: better than BC, per member
        score = adv.mean(0) - kappa * adv.std(0)
        kl = kl_to_bc(mu, ls, mb, rb[4])
        cue_loss = cue_penalty(cues, A.visible(q, rb[0], rb[5]), A.visible(qb, rb[0], rb[5]), labels)
        m = rb[4][:, None].float(); acc = q[:, 2:] - 2 * q[:, 1:-1] + q[:, :-2]
        jerk = ((acc ** 2) * m[:, :1]).sum((1, 2)) / (m[:, :1].sum((1, 2)) * acc.shape[1] + 1e-6)
        loss = (-score + beta * kl + lam_t * jerk).mean() + lam_c * cue_loss
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(pi.parameters(), 1.0); opt.step()
        k = kl.mean().item()
        beta = beta * 1.5 if k > 2 * kl_target else beta / 1.5 if k < kl_target / 2 else beta
        beta = min(max(beta, 1e-3), 1e3)
        if step % 100 == 0:
            log(f"  pi step {step}: reward vs BC {adv.mean().item():+.3f} (ens std {adv.std(0).mean().item():.3f}) "
                f"KL {k:.3f} beta {beta:.3g} sigma {ls.exp().mean().item():.3f} cue {cue_loss.item():.3f}")
    for p in ens.parameters(): p.requires_grad_(True)


def cue_penalty(cues, vis, vis_bc, labels, margin=0.05):
    """Per cue (speaking, listening, turn-start): the real-face detector's loss on the RL face may not exceed its
    loss on the BC face by more than `margin` nats. New expressions are allowed; losing a conversational signal is not."""
    logits = cues(vis)
    with torch.no_grad():
        lb = cues(vis_bc)
    pen = 0
    for k in range(labels.shape[1]):
        ok = labels[:, k] >= 0
        if ok.sum() < 4:
            continue
        b = F.binary_cross_entropy_with_logits(logits[ok, k], labels[ok, k])
        b0 = F.binary_cross_entropy_with_logits(lb[ok, k], labels[ok, k])
        pen = pen + F.relu(b - b0 - margin)
    return pen if torch.is_tensor(pen) else vis.sum() * 0


# ------------------------------------------------------------------ candidates and query selection
def candidates(pi, bc, h, rb, n, scales=(0.0, 0.5, 1.0, 2.0)):
    """n stochastic candidates per window (cycling exploration scales; scale 0 = policy mean), plus direct mapping."""
    outs = []
    with torch.no_grad():
        for i in range(n):
            q, *_ = rollout_pi(pi, bc, h, rb, scale=scales[i % len(scales)], mean_only=scales[i % len(scales)] == 0)
            outs.append(q)
        q0, _ = A.rollout(None, h, *rb[:5], rb[5], adapt=False)
    return torch.stack(outs, 1), q0                      # [B, n, T, J], [B, T, J]


def select_pairs(ens, cands, rb, sp, per_window=2):
    """BALD-style: pick the candidate pairs where ensemble members disagree most about which is better."""
    B, n = cands.shape[:2]
    with torch.no_grad():
        r = torch.stack([ens(cands[:, i], rb, sp) for i in range(n)], -1)        # [K, B, n]
    pairs = []
    for b in range(B):
        best = []
        for i in range(n):
            for j in range(i + 1, n):
                p = torch.sigmoid(r[:, b, i] - r[:, b, j])                       # each member's P(i > j)
                pm = p.mean()
                ent = lambda x: -(x * torch.log(x + 1e-6) + (1 - x) * torch.log(1 - x + 1e-6))
                bald = ent(pm) - ent(p).mean()                                     # mutual information
                best.append((bald.item(), i, j))
        best.sort(reverse=True)
        pairs.append([(i, j) for _, i, j in best[:per_window]])
    return pairs


# ------------------------------------------------------------------ evaluation (simulation)
@torch.no_grad()
def eval_layouts(pi, bc, judge, cues, h, sp, labels, tag):
    import probes as PR
    want = h[:, D.PAST:D.PAST + D.T]
    full = PR.accuracy(cues, want, labels); blank = PR.accuracy(cues, A.H0.expand_as(want).contiguous(), labels)
    rows = []
    for name in RB.HELDOUT_KIAN:
        rb = A.batch_robots([RB.kian_heldout(name)] * len(h))
        q0, _ = A.rollout(None, h, *rb[:5], rb[5], adapt=False)
        q1, _ = A.rollout(bc, h, *rb[:5], rb[5], adapt=True)
        q2, *_ = rollout_pi(pi, bc, h, rb, mean_only=True)
        res = []
        for q in (q0, q1, q2):
            vis = A.visible(q, rb[0], rb[5])
            j = (judge(vis) * judge(want)).sum(-1).mean().item()
            ret = PR.retention(PR.accuracy(cues, vis, labels), full, blank)
            res.append((j, ret[0], ret[1]))
        dev = (q2 - q1).abs().sum(-1).mean().item() / max(1, len(RB.kian_heldout(name)["joints"]))
        rows.append(f"  {name:22s} judge B0 {res[0][0]:.3f}  BC {res[1][0]:.3f}  RL {res[2][0]:.3f} | "
                    f"cues RL {res[2][1]:.2f}/{res[2][2]:.2f} | RL-vs-BC change {dev:.3f}")
    return f"[{tag}]\n" + "\n".join(rows)


def simulate(rounds, pairs_per_round, pi_steps, seed=0):
    """Full loop with a SIMULATED rater: P(a > b) = sigmoid((judge2(a) - judge2(b)) / temp). Checks the machinery
    (reward fit, pessimism, KL, query selection) before real people are asked. Not evidence about people."""
    import probes as PR
    torch.manual_seed(seed); rng = random.Random(seed); nrng = np.random.default_rng(seed)
    A.setup(tag="K-free", critic="critic2", judge="judge2", robots="v6", lam_d=0.05, rest=True)
    oracle, cues = load_observer("judge2"), PR.load_probes()
    tr, dv = D.load("train"), D.load("dev")
    bc = A.AdapterG().to(DEV); bc.load_state_dict(torch.load("adapter_K-free.pt")); bc.eval()
    pi = PolicyG().to(DEV); pi.load_state_dict(torch.load("adapter_K-free.pt"), strict=False)
    ens = Ensemble().to(DEV)
    hv, spv = D.windows(dv, 384, random.Random(3), D.PAST + D.T + D.AHEAD + PR.FUT)
    labv = PR.labels(spv[:, D.PAST:]); hv = torch.from_numpy(hv[:, :D.PAST + D.T + D.AHEAD]).to(DEV)
    print(eval_layouts(pi, bc, oracle, cues, hv, None, labv, "round 0 (RL = BC init)"), flush=True)
    data, held = [], []

    def rate(qa, qb, rb, h):                       # the simulated person
        want = h[:, D.PAST:D.PAST + D.T]
        sa = (oracle(A.visible(qa, rb[0], rb[5])) * oracle(want)).sum(-1)
        sb = (oracle(A.visible(qb, rb[0], rb[5])) * oracle(want)).sum(-1)
        return (torch.rand_like(sa) < torch.sigmoid((sa - sb) / 0.02)).float()

    for rd in range(1, rounds + 1):
        new = 0
        while new < pairs_per_round:
            hw, sp = D.windows(tr, 64, rng, D.PAST + D.T + D.AHEAD)
            h = torch.from_numpy(hw).to(DEV); spT = torch.from_numpy(sp[:, D.PAST:D.PAST + D.T]).to(DEV)
            rb = A.batch_robots(A.sample_robots(rng, nrng, 64))
            C, q0 = candidates(pi, bc, h, rb, 6)
            C = torch.cat([C, q0[:, None]], 1)                                   # direct mapping is always a candidate
            sel = select_pairs(ens, C, rb, spT) if rd > 1 else [[tuple(rng.sample(range(C.shape[1]), 2)) for _ in range(2)] for _ in range(64)]
            for b, prs in enumerate(sel):
                for i, j in prs:
                    y = rate(C[b:b + 1, i], C[b:b + 1, j], tuple(x[b:b + 1] for x in rb), h[b:b + 1])[0].item()
                    item = (C[b, i], C[b, j], tuple(x[b] for x in rb), spT[b], y)
                    (held if rng.random() < 0.1 else data).append(item); new += 1
        ens = Ensemble().to(DEV)
        loss, _ = fit_reward(ens, data, seed=rd, val=held)
        print(f"round {rd}: {len(data)} train pairs, {len(held)} held-out pairs | R fit loss {loss:.3f} | "
              f"R agrees with held-out simulated choices {pref_accuracy(ens, held):.1%}", flush=True)
        train_policy(pi, bc, ens, tr, pi_steps, seed=rd)
        torch.save(pi.state_dict(), f"rl_sim_round{rd}.pt")
        print(eval_layouts(pi, bc, oracle, cues, hv, None, labv, f"round {rd}"), flush=True)
        print(eval_layouts(pi, bc, load_observer("critic2"), cues, hv, None, labv, f"round {rd}, scored by critic2 (never used to label)"), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["simulate"])
    ap.add_argument("--rounds", type=int, default=3); ap.add_argument("--pairs", type=int, default=1500)
    ap.add_argument("--pi-steps", type=int, default=600)
    a = ap.parse_args()
    if a.mode == "simulate":
        simulate(a.rounds, a.pairs, a.pi_steps)
