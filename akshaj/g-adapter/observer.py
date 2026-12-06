"""Proxy R (self-supervised observer): embeds 2 s of face motion so that it matches the conversational speech
context it happened in (InfoNCE, motion <-> both speakers' HuBERT features). Two variants:
  r_train.pt (transformer, seed 0)  -> used in the adapter's meaning loss
  r_eval.pt  (GRU, seed 1)          -> used only to evaluate, so the adapter cannot game its own critic
The motion encoder sees only the 21 visible face channels (neutral = 0), never which robot produced them.
usage: observer.py {train,eval} [steps]"""
import random
import sys
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import data as D

D_EMB = 128


class MotionEncoder(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.inp = nn.Linear(21, 128)
        if kind == "transformer":
            self.pos = nn.Parameter(torch.randn(1, D.T, 128) * 0.02)
            self.body = nn.TransformerEncoder(nn.TransformerEncoderLayer(128, 4, 256, 0.1, batch_first=True, norm_first=True), 3)
        else:
            self.body = nn.GRU(128, 128, num_layers=2, batch_first=True, bidirectional=True)
            self.proj = nn.Linear(256, 128)
        self.out = nn.Linear(128, D_EMB)

    def forward(self, m):                       # [B, T, 21] -> [B, D_EMB] unit vectors
        x = self.inp(m)
        if self.kind == "transformer":
            x = self.body(x + self.pos[:, :x.shape[1]])
        else:
            x = self.proj(self.body(x)[0])
        return F.normalize(self.out(x.mean(1)), dim=-1)


class SpeechEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * 1538, 512), nn.GELU(), nn.Linear(512, D_EMB))

    def forward(self, s):                       # [B, T, 1538] -> [B, D_EMB]
        return F.normalize(self.net(torch.cat([s.mean(1), s.std(1)], -1)), dim=-1)


def train(which, steps):
    seed, kind = {"train": (0, "transformer"), "eval": (1, "gru"), "judge": (2, "gru"),
                  "critic2": (10, "gru"), "judge2": (11, "gru")}[which]
    whole_face = which.endswith("2")      # v2: the embedding must also reconstruct what EVERY face region did
    torch.manual_seed(seed); rng = random.Random(seed)
    tr, dv = D.load("train"), D.load("dev")
    print(f"R_{which}: {kind}, {len(tr)} train streams, {len(dv)} dev streams", flush=True)
    me, se = MotionEncoder(kind).cuda(), SpeechEncoder().cuda()
    temp = nn.Parameter(torch.tensor(np.log(1 / 0.07), dtype=torch.float32, device="cuda"))
    stats_head = nn.Linear(D_EMB, 63).cuda()            # per-channel mean, std and speed of the 2 s window
    opt = torch.optim.AdamW(list(me.parameters()) + list(se.parameters()) + list(stats_head.parameters()) + [temp],
                            lr=3e-4, weight_decay=0.05)
    vm, vs = D.windows(dv, 1024, random.Random(7), D.T)
    vm, vs = torch.from_numpy(vm).cuda(), torch.from_numpy(vs).cuda()
    for step in range(1, steps + 1):
        m, s = D.windows(tr, 512, rng, D.T)
        m, s = torch.from_numpy(m).cuda(), torch.from_numpy(s).cuda()
        m = m + 0.02 * torch.randn_like(m)
        zm, zs = me(m), se(s)
        logits = zm @ zs.T * temp.exp().clamp(max=100)
        y = torch.arange(len(m), device="cuda")
        loss = (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2
        if whole_face:
            st = torch.cat([m.mean(1), m.std(1), (m[:, 1:] - m[:, :-1]).abs().mean(1) * 10], -1)
            loss = loss + 2.0 * F.mse_loss(stats_head(zm), st)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 500 == 0:
            me.eval(); se.eval()
            with torch.no_grad():
                acc = []
                for k in range(0, 1024, 256):
                    l = me(vm[k:k + 256]) @ se(vs[k:k + 256]).T
                    acc.append((l.argmax(1) == torch.arange(256, device="cuda")).float().mean().item())
            me.train(); se.train()
            print(f"step {step} loss {loss.item():.3f} dev top-1 of 256 = {np.mean(acc):.3f} (chance 0.004)", flush=True)
    torch.save({"kind": kind, "state": me.state_dict()}, f"r_{which}.pt")


class Combo(nn.Module):
    """Several observers at once: cos(Combo(a), Combo(b)) = weighted mean of each observer's cosine."""
    def __init__(self, parts):
        super().__init__()
        self.parts = nn.ModuleList(m for m, _ in parts); self.w = [w for _, w in parts]

    def forward(self, m):
        tot = sum(self.w)
        return torch.cat([p(m) * (w / tot) ** 0.5 for p, w in zip(self.parts, self.w)], -1)


def load_observer(which):
    if "+" in which:                                         # e.g. "critic2+r3*2" -> weighted combination
        parts = []
        for tok in which.split("+"):
            name, w = (tok.split("*") + ["1"])[:2]
            parts.append((load_observer(name), float(w)))
        return Combo(parts)
    ck = torch.load(f"/data/akshaj/g-adapter/r_{which}.pt")
    if ck["kind"] == "r3":                                   # human-perception observer (CREMA-D votes)
        import r3
        me = r3.R3(); me.load_state_dict(ck["state"])
        me = me.cuda().requires_grad_(False)
        me.train()                                           # cuDNN GRU backward needs train mode...
        for mod in me.modules():
            if isinstance(mod, nn.Dropout): mod.p = 0.0      # ...so switch dropout off explicitly
        me.gru.dropout = 0.0
        return me
    me = MotionEncoder(ck["kind"]); me.load_state_dict(ck["state"])
    me = me.cuda().requires_grad_(False)
    # cuDNN can only backpropagate through a GRU in train mode; this GRU has no dropout, so train mode is identical.
    return me.train() if ck["kind"] == "gru" else me.eval()


if __name__ == "__main__":
    train(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4000)
