"""DyaPlex-lite motion tower: GENERATES the agent's own head/face motion tokens.

Per 10 Hz step s the causal transformer sees
  - the agent's own motion codes up to s-1 (what it has done so far)
  - the partner's motion codes at s (dropped out 30% in training -> works off-camera)
  - agent speech and partner speech features at s (HuBERT; agent speech = what the robot says)
and a depth head samples the agent's K codes for step s one band at a time (RQ-Transformer
style). Sampling (temperature, top-k) makes it generate, not average.
"""

import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402
import tokenizer as TK  # noqa: E402

D, LAYERS, HEADS, CTX = 512, 8, 8, 300           # 30 s context at 10 Hz
K, V = TK.K, TK.CODES


class MotionTower(nn.Module):
    def __init__(self):
        super().__init__()
        self.agent_emb = nn.Embedding(K * V, D)
        self.partner_emb = nn.Embedding(K * V, D)
        self.start = nn.Parameter(torch.zeros(D))          # "no previous agent motion"
        self.partner_missing = nn.Parameter(torch.zeros(D))
        self.agent_invalid = nn.Parameter(torch.zeros(D))
        self.speech = nn.Sequential(nn.Linear(4 * C.SPEECH_DIM, D), nn.GELU(), nn.Linear(D, D))
        self.pos = nn.Embedding(CTX, D)
        layer = nn.TransformerEncoderLayer(D, HEADS, 4 * D, dropout=0.1, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.body = nn.TransformerEncoder(layer, LAYERS)
        self.norm = nn.LayerNorm(D)
        self.depth_emb = nn.Embedding(K * V, D)
        self.depth = nn.ModuleList(nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D), nn.GELU(), nn.Linear(D, V))
                                   for _ in range(K))
        self.register_buffer("offset", torch.arange(K) * V, persistent=False)

    def context(self, agent_prev, agent_prev_ok, partner, partner_ok, agent_sp, partner_sp):
        """agent_prev/partner [B,S,K] codes; *_ok [B,S] bool; *_sp [B,S,2*769] (two 20 Hz frames)."""
        B, S, _ = partner.shape
        a = self.agent_emb(agent_prev + self.offset).sum(2)
        a = torch.where(agent_prev_ok[..., None], a, self.agent_invalid)
        a[:, 0] = self.start
        p = self.partner_emb(partner + self.offset).sum(2)
        p = torch.where(partner_ok[..., None], p, self.partner_missing)
        x = a + p + self.speech(torch.cat([agent_sp, partner_sp], -1)) + self.pos(torch.arange(S, device=a.device))
        mask = torch.ones(S, S, dtype=torch.bool, device=a.device).triu(1)
        return self.norm(self.body(x, mask=mask, is_causal=True))

    def logits(self, h, codes):
        """Teacher-forced depth logits [B,S,K,V] given the true codes [B,S,K]."""
        out, acc = [], h
        for k in range(K):
            out.append(self.depth[k](acc))
            acc = acc + self.depth_emb(codes[..., k] + k * V)
        return torch.stack(out, 2)

    @torch.no_grad()
    def sample_step(self, h, temperature=1.0, top_k=50):
        """h [B,D] -> sampled codes [B,K]."""
        acc, codes = h, []
        for k in range(K):
            lg = self.depth[k](acc) / temperature
            if top_k:
                v, _ = lg.topk(top_k, -1)
                lg = lg.masked_fill(lg < v[:, -1:], -math.inf)
            c = torch.multinomial(lg.softmax(-1), 1)[:, 0]
            codes.append(c)
            acc = acc + self.depth_emb(c + k * V)
        return torch.stack(codes, 1)


def speech_steps(x):            # [T, 769] (20 Hz) -> [T/2, 1538] (two frames per 10 Hz step)
    return x.reshape(-1, C.STRIDE * x.shape[-1])


def tokenize_all(items, tok):
    """Add 10 Hz codes and step validity to each pair."""
    for it in items:
        with torch.no_grad():
            for who in ("agent", "partner"):
                m = torch.from_numpy(it[f"{who}_motion"][None]).cuda()
                it[f"{who}_codes"] = tok.encode(m)[0].cpu().numpy()
                v = it[f"{who}_valid"].reshape(-1, C.STRIDE).min(1)
                it[f"{who}_ok"] = v > 0.5
        it["agent_sp"] = speech_steps(it["agent_speech"])
        it["partner_sp"] = speech_steps(it["partner_speech"])
    return items


def batch(items, n, rng, train=True):
    keys = ("agent_codes", "agent_ok", "partner_codes", "partner_ok", "agent_sp", "partner_sp")
    out = {k: [] for k in keys}
    for _ in range(n):
        it = rng.choice(items)
        s = rng.randrange(0, max(1, len(it["agent_codes"]) - CTX))
        for k in keys:
            out[k].append(it[k][s:s + CTX])
    t = {k: torch.from_numpy(np.stack(v)).cuda() for k, v in out.items()}
    if train:
        B, S = t["partner_ok"].shape
        drop_partner = torch.rand(B, 1, device="cuda") < 0.3
        t["partner_ok"] = t["partner_ok"] & ~drop_partner
        for k in ("agent_sp", "partner_sp"):
            t[k] = t[k] * (torch.rand(B, 1, 1, device="cuda") > 0.1)
    return t


def loss_on(model, t):
    prev = torch.roll(t["agent_codes"], 1, 1)
    prev_ok = torch.roll(t["agent_ok"], 1, 1)
    h = model.context(prev, prev_ok, t["partner_codes"], t["partner_ok"], t["agent_sp"], t["partner_sp"])
    lg = model.logits(h, t["agent_codes"])
    ce = F.cross_entropy(lg.reshape(-1, V), t["agent_codes"].reshape(-1), reduction="none").view(*lg.shape[:3])
    m = t["agent_ok"][..., None].float()
    return (ce * m).sum() / (m.sum() * 1 + 1e-6) / K


def main():
    torch.manual_seed(0)
    rng = random.Random(0)
    tok = TK.Tokenizer().cuda()
    tok.load_state_dict(torch.load(C.ROOT / "tokenizer.pt"))
    tok.eval()
    long = lambda items: [p for p in items if len(p["agent_motion"]) > 2 * C.STRIDE * CTX]
    train = tokenize_all(long(C.pairs("train")), tok)
    val = tokenize_all(long(C.pairs("dev")), tok)
    print(f"train {len(train)} pairs, val {len(val)}", flush=True)
    model = MotionTower().cuda()
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M", flush=True)
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 30000
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps, pct_start=0.05)
    vrng = random.Random(1)
    vb = [batch(val, 16, vrng, train=False) for _ in range(8)]
    best = 1e9
    for step in range(1, steps + 1):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = loss_on(model, batch(train, 32, rng))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if step % 1000 == 0:
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                vl = float(np.mean([loss_on(model, b).item() for b in vb]))
            model.train()
            print(f"step {step} train {loss.item():.3f} val {vl:.3f}", flush=True)
            if vl < best:
                best = vl
                torch.save(model.state_dict(), C.ROOT / "motion.pt")


if __name__ == "__main__":
    main()
