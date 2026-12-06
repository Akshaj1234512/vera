"""Audio -> face: predict a person's 21 G input channels from speech alone.

Inputs per 50 ms frame: HuBERT features + log loudness of
  own voice     (what the robot will say; NON-causal, ~1.5 s lookahead: TTS audio is known ahead)
  partner voice (the human talking to the robot; CAUSAL, past/present only)
Target: the person's measured channels from stream.npz (Seamless), masked by validity.
Train: naturalistic-dev minus 3 held-out sessions (val). Test: naturalistic-test (never used to fit).
"""

import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path("/data/rthakur/vera/data/seamless-motion")
FEATS = Path(__file__).with_name("feats")
OUT = Path(__file__).parent
VAL_SESSIONS = 3
WINDOW = 200          # 10 s training crops
SEED = 0


def session(name):
    return name.rsplit("_", 1)[0]


def load(split):
    folders = {p.name: p for p in (ROOT / split).glob("V00_*")}
    items = []
    for name, folder in sorted(folders.items()):
        if not (folder / "stream.npz").exists():
            continue
        partners = [n for n in folders if session(n) == session(name) and n != name]
        s = np.load(folder / "stream.npz")
        human, valid = s["human"].astype(np.float32), s["human_valid"].astype(np.float32)
        n = len(human)
        own = np.load(FEATS / f"{name}.npz")
        def feat(npz):
            x = np.concatenate([npz["speech"].astype(np.float32), npz["rms"][:, None]], 1)
            out = np.zeros((n, x.shape[1]), np.float32)
            out[:min(n, len(x))] = x[:n]
            return out
        partner = feat(np.load(FEATS / f"{partners[0]}.npz")) if partners else np.zeros((n, 769), np.float32)
        items.append({"name": name, "session": session(name), "own": feat(own), "partner": partner,
                      "human": human, "valid": valid})
    return items


class Block(nn.Module):
    def __init__(self, width, dilation, causal):
        super().__init__()
        self.pad = (4 * dilation, 0) if causal else (2 * dilation, 2 * dilation)
        self.conv = nn.Conv1d(width, width, 5, dilation=dilation)
        self.norm = nn.GroupNorm(8, width)

    def forward(self, x):
        return x + torch.nn.functional.gelu(self.norm(self.conv(nn.functional.pad(x, self.pad))))


class Audio2Face(nn.Module):
    def __init__(self, width=256, out=21):
        super().__init__()
        dil = (1, 2, 4, 8, 1, 2, 4, 8)   # receptive field ~ +-1.5 s (own) / 3 s back (partner)
        self.own_in = nn.Conv1d(769, width, 1)
        self.partner_in = nn.Conv1d(769, width, 1)
        self.own = nn.Sequential(*[Block(width, d, causal=False) for d in dil])
        self.partner = nn.Sequential(*[Block(width, d, causal=True) for d in dil])
        self.head = nn.Sequential(nn.Conv1d(2 * width, width, 1), nn.GELU(), nn.Conv1d(width, out, 1))
        self.drop = nn.Dropout(0.1)

    def forward(self, own, partner):          # [B, T, 769] each -> [B, T, 21]
        a = self.own(self.drop(self.own_in(own.transpose(1, 2))))
        b = self.partner(self.drop(self.partner_in(partner.transpose(1, 2))))
        return torch.tanh(self.head(torch.cat([a, b], 1))).transpose(1, 2)


def loss_fn(pred, target, valid):
    m = valid[..., None]
    l1 = (m * (pred - target).abs()).sum() / (m.sum() * pred.shape[-1] + 1e-6)
    mv = (valid[:, 1:] * valid[:, :-1])[..., None]
    vel = (mv * ((pred[:, 1:] - pred[:, :-1]) - (target[:, 1:] - target[:, :-1])).abs()).sum() / (mv.sum() * pred.shape[-1] + 1e-6)
    return l1 + 0.5 * vel


def batch(items, size, rng):
    own, partner, human, valid = [], [], [], []
    for _ in range(size):
        it = rng.choice(items)
        k = rng.randrange(0, len(it["human"]) - WINDOW)
        for lst, key in ((own, "own"), (partner, "partner"), (human, "human"), (valid, "valid")):
            lst.append(it[key][k:k + WINDOW])
    return [torch.from_numpy(np.stack(x)).cuda() for x in (own, partner, human, valid)]


@torch.inference_mode()
def predict(model, it):
    model.eval()
    p = model(torch.from_numpy(it["own"][None]).cuda(), torch.from_numpy(it["partner"][None]).cuda())[0].cpu().numpy()
    model.train()
    return p


def scores(items, preds):
    """Per-channel Pearson r and L1 vs. predicting the person's neutral (0), on valid frames."""
    from_names = json.loads((OUT / "channels.json").read_text())
    r, l1, l1_zero = [], [], []
    for it, p in zip(items, preds):
        v = it["valid"] > 0.5
        r.append([np.corrcoef(p[v, j], it["human"][v, j])[0, 1] if it["human"][v, j].std() > 1e-6 else np.nan
                  for j in range(21)])
        l1.append(np.abs(p[v] - it["human"][v]).mean(0))
        l1_zero.append(np.abs(it["human"][v]).mean(0))
    r, l1, l1_zero = np.nanmean(r, 0), np.mean(l1, 0), np.mean(l1_zero, 0)
    return {name: {"r": round(float(a), 3), "l1": round(float(b), 3), "l1_neutral": round(float(c), 3)}
            for name, a, b, c in zip(from_names, r, l1, l1_zero)}


def main():
    import sys
    sys.path.insert(0, "/data/akshaj/vera-gr/rishabh")
    from speech_ai.human import HUMAN_CHANNELS
    (OUT / "channels.json").write_text(json.dumps(list(HUMAN_CHANNELS)))
    rng = random.Random(SEED)
    torch.manual_seed(SEED)
    dev = load("naturalistic-dev")
    sessions = sorted({it["session"] for it in dev})
    val_s = set(random.Random(SEED).sample(sessions, VAL_SESSIONS))
    train = [it for it in dev if it["session"] not in val_s]
    val = [it for it in dev if it["session"] in val_s]
    test = load("naturalistic-test")
    print(f"train {len(train)} streams, val {len(val)}, test {len(test)}", flush=True)
    model = Audio2Face().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    steps = 4000
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
    best = (1e9, None)
    for step in range(1, steps + 1):
        own, partner, human, valid = batch(train, 32, rng)
        loss = loss_fn(model(own, partner), human, valid)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 250 == 0:
            with torch.inference_mode():
                model.eval()
                vl = np.mean([loss_fn(model(*(torch.from_numpy(it[k][None]).cuda() for k in ("own", "partner"))),
                                      torch.from_numpy(it["human"][None]).cuda(),
                                      torch.from_numpy(it["valid"][None]).cuda()).item() for it in val])
                model.train()
            print(f"step {step} train {loss.item():.4f} val {vl:.4f}", flush=True)
            if vl < best[0]:
                best = (vl, {k: v.detach().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[1])
    torch.save(best[1], OUT / "audio2face.pt")
    report = {"val_loss": best[0], "val_sessions": sorted(val_s),
              "val": scores(val, [predict(model, it) for it in val]),
              "test": scores(test, [predict(model, it) for it in test])}
    (OUT / "report.json").write_text(json.dumps(report, indent=2))
    pred_dir = OUT / "pred"
    pred_dir.mkdir(exist_ok=True)
    for it in test:
        np.save(pred_dir / f"{it['name']}.npy", predict(model, it))
    print(json.dumps(report["test"], indent=1))


if __name__ == "__main__":
    main()
