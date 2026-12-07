"""Causal part-aware RVQ-VAE for G's 21 channels (DyaPlex-style tokenizer, scaled down).

Parts: head (5: head yaw/pitch/roll, gaze yaw/pitch) and face (16 action units).
20 Hz frames -> 10 Hz tokens (2x temporal downsampling, causal encoder and decoder).
Each part: Q residual quantizers x CODES entries (EMA codebooks, dead-code restart).
Codes per 10 Hz step: 2 parts x Q = K codes. Band k uses vocabulary [k*CODES, (k+1)*CODES).
"""

import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402

Q, CODES, DIM, WIDTH = 4, 512, 64, 256
PARTS = {"head": C.HEAD, "face": C.FACE}
K = Q * len(PARTS)


class CausalConv(nn.Conv1d):
    def __init__(self, cin, cout, k, stride=1, dilation=1):
        super().__init__(cin, cout, k, stride=stride, dilation=dilation)
        self.left = (k - 1) * dilation

    def forward(self, x):
        return super().forward(F.pad(x, (self.left, 0)))


class Res(nn.Module):
    def __init__(self, w, d):
        super().__init__()
        self.a, self.b = CausalConv(w, w, 3, dilation=d), CausalConv(w, w, 1)

    def forward(self, x):
        return x + self.b(F.gelu(self.a(F.gelu(x))))


class EMAQuantizer(nn.Module):
    def __init__(self, n=CODES, d=DIM, decay=0.99):
        super().__init__()
        self.decay = decay
        self.register_buffer("embed", torch.randn(n, d) * 0.1)
        self.register_buffer("count", torch.ones(n))
        self.register_buffer("sum", self.embed.clone())

    def forward(self, z):                       # z [N, d]
        d = (z.pow(2).sum(1, keepdim=True) - 2 * z @ self.embed.T + self.embed.pow(2).sum(1)[None])
        idx = d.argmin(1)
        q = self.embed[idx]
        if self.training:
            with torch.no_grad():
                onehot = F.one_hot(idx, self.embed.shape[0]).float()
                self.count.mul_(self.decay).add_(onehot.sum(0), alpha=1 - self.decay)
                self.sum.mul_(self.decay).add_(onehot.T @ z, alpha=1 - self.decay)
                n = self.count.sum()
                count = (self.count + 1e-5) / (n + self.embed.shape[0] * 1e-5) * n
                self.embed.copy_(self.sum / count[:, None])
                dead = self.count < 1e-2
                if dead.any():                  # restart unused codes from random encoder outputs
                    pick = z[torch.randint(0, len(z), (int(dead.sum()),), device=z.device)]
                    self.embed[dead] = pick
                    self.sum[dead] = pick
                    self.count[dead] = 1.0
        return q, idx


class Part(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.enc = nn.Sequential(CausalConv(dims, WIDTH, 3), Res(WIDTH, 1), Res(WIDTH, 2),
                                 CausalConv(WIDTH, WIDTH, 4, stride=2), Res(WIDTH, 1), Res(WIDTH, 2),
                                 CausalConv(WIDTH, DIM, 1))
        self.quant = nn.ModuleList(EMAQuantizer() for _ in range(Q))
        self.dec_in = CausalConv(DIM, WIDTH, 3)
        self.dec = nn.Sequential(Res(WIDTH, 1), Res(WIDTH, 2), Res(WIDTH, 4), CausalConv(WIDTH, WIDTH, 3),
                                 Res(WIDTH, 1), Res(WIDTH, 2), CausalConv(WIDTH, dims, 1))

    def encode(self, x):                        # x [B, T, dims] -> z [B, T/2, DIM]
        z = self.enc(x.transpose(1, 2))[..., ::1]
        return z.transpose(1, 2)

    def quantize(self, z):
        B, S, D = z.shape
        r, total, idx = z.reshape(-1, D), 0, []
        for q in self.quant:
            qq, i = q(r)
            total = total + qq
            r = r - qq
            idx.append(i.view(B, S))
        return total.view(B, S, D), torch.stack(idx, -1)

    def lookup(self, idx):                      # idx [B, S, Q] -> [B, S, DIM]
        return sum(q.embed[idx[..., k]] for k, q in enumerate(self.quant))

    def decode(self, zq):                       # [B, S, DIM] -> [B, 2S, dims]
        h = self.dec_in(zq.transpose(1, 2))
        h = h.repeat_interleave(C.STRIDE, dim=2)
        return torch.tanh(self.dec(h)).transpose(1, 2)


class Tokenizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.parts = nn.ModuleDict({n: Part(s.stop - s.start) for n, s in PARTS.items()})

    def forward(self, x):
        out, commit, codes = torch.zeros_like(x), 0, []
        for n, s in PARTS.items():
            z = self.parts[n].encode(x[..., s])
            zq, idx = self.parts[n].quantize(z)
            commit = commit + F.mse_loss(z, zq.detach())
            zq = z + (zq - z).detach()
            out[..., s] = self.parts[n].decode(zq)
            codes.append(idx)
        return out, commit, torch.cat(codes, -1)

    @torch.no_grad()
    def encode(self, x):                        # [B, T, 21] -> codes [B, T/2, K] (band-local ids)
        return torch.cat([self.parts[n].quantize(self.parts[n].encode(x[..., s]))[1] for n, s in PARTS.items()], -1)

    @torch.no_grad()
    def decode(self, codes):                    # [B, S, K] -> [B, 2S, 21]
        out = []
        for j, n in enumerate(PARTS):
            out.append(self.parts[n].decode(self.parts[n].lookup(codes[..., j * Q:(j + 1) * Q])))
        return torch.cat(out, -1)


def loss_fn(pred, x, valid):
    m = valid[..., None]
    l1 = (m * (pred - x).abs()).sum() / (m.sum() * x.shape[-1] + 1e-6)
    mv = (valid[:, 1:] * valid[:, :-1])[..., None]
    vel = (mv * ((pred[:, 1:] - pred[:, :-1]) - (x[:, 1:] - x[:, :-1])).abs()).sum() / (mv.sum() * x.shape[-1] + 1e-6)
    return l1, vel


def main():
    torch.manual_seed(0)
    rng = random.Random(0)
    train = [p for p in C.pairs("train", with_speech=False) if len(p["agent_motion"]) > 200]
    val = C.pairs("dev", with_speech=False)
    print(f"train {len(train)} streams ({sum(len(p['agent_motion']) for p in train) / 20 / 3600:.1f} h), "
          f"val {len(val)}", flush=True)
    W = 80                                      # 4 s windows
    model = Tokenizer().cuda()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-4, weight_decay=1e-4)
    steps = 20000
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, total_steps=steps)
    for step in range(1, steps + 1):
        xs, vs = [], []
        for _ in range(128):
            it = rng.choice(train)
            k = rng.randrange(0, len(it["agent_motion"]) - W) // 2 * 2
            xs.append(it["agent_motion"][k:k + W]); vs.append(it["agent_valid"][k:k + W])
        x, v = torch.from_numpy(np.stack(xs)).cuda(), torch.from_numpy(np.stack(vs)).cuda()
        pred, commit, _ = model(x)
        l1, vel = loss_fn(pred, x, v)
        loss = l1 + 0.5 * vel + 0.25 * commit
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if step % 1000 == 0:
            model.eval()
            with torch.no_grad():
                errs = []
                for it in val:
                    x = torch.from_numpy(it["agent_motion"][None]).cuda()
                    v = torch.from_numpy(it["agent_valid"][None]).cuda()
                    errs.append(loss_fn(model.decode(model.encode(x)), x, v)[0].item())
                used = [len(torch.unique(model.encode(torch.from_numpy(np.concatenate([i["agent_motion"] for i in val[:8]]))[None].cuda())[0, :, k])) for k in range(K)]
            model.train()
            print(f"step {step} train l1 {l1.item():.4f} vel {vel.item():.4f} commit {commit.item():.4f} | "
                  f"val recon l1 {np.mean(errs):.4f} | codes used/band {used}", flush=True)
    torch.save(model.state_dict(), C.ROOT / "tokenizer.pt")


if __name__ == "__main__":
    main()
