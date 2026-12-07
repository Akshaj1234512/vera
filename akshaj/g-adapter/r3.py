"""R3: observer grounded in REAL human perception (CREMA-D face-only crowd votes).
Input: 2 s (40 frames) of G's 21 face channels. Output: distribution over what people perceived from the face
(anger, disgust, fear, happy, neutral, sad). As a meaning critic it returns sqrt(p), so cos(R3(a), R3(b)) is the
Bhattacharyya overlap of the two perceived-emotion distributions (1 = people would read them the same).
Split by actor: 71 train / 10 val / 10 test."""
import random
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

EMO = ["anger", "disgust", "fear", "happy", "neutral", "sad"]
W = 40


class R3(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(21, 96)
        self.gru = nn.GRU(96, 96, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.out = nn.Sequential(nn.Linear(192, 96), nn.GELU(), nn.Dropout(0.2), nn.Linear(96, 6))

    def logits(self, m):
        return self.out(self.gru(self.inp(m))[0].mean(1))

    def forward(self, m):                                    # critic interface: unit vector sqrt(p)
        return torch.sqrt(self.logits(m).softmax(-1) + 1e-8)


def crop(m, rng, center=False):
    if len(m) < W:
        m = np.concatenate([m, np.repeat(m[-1:], W - len(m), 0)])
    s = (len(m) - W) // 2 if center else rng.randrange(0, len(m) - W + 1)
    return m[s:s + W]


def main():
    torch.manual_seed(0); rng = random.Random(0)
    z = np.load("crema/crema.npz", allow_pickle=True)
    motion, votes, actor = z["motion"], z["votes"], z["actor"]
    keep = votes.sum(1) >= 4
    actors = sorted(set(actor)); random.Random(1).shuffle(actors)
    split = {a: ("test" if i < 10 else "val" if i < 20 else "train") for i, a in enumerate(actors)}
    idx = {s: [i for i in range(len(actor)) if keep[i] and split[actor[i]] == s] for s in ("train", "val", "test")}
    print({k: len(v) for k, v in idx.items()}, "clips; mean clip length", np.mean([len(m) for m in motion]) / 20, "s")
    target = votes / np.maximum(votes.sum(1, keepdims=True), 1)
    model = R3().cuda(); opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=0.01)

    def evaluate(split_name):
        model.eval()
        with torch.no_grad():
            ii = idx[split_name]
            x = torch.from_numpy(np.stack([crop(motion[i], rng, center=True) for i in ii]).astype(np.float32)).cuda()
            p = model.logits(x).softmax(-1).cpu().numpy()
        model.train()
        t = target[ii]; maj = t.argmax(1)
        acc = (p.argmax(1) == maj).mean()
        kl = (t * (np.log(t + 1e-6) - np.log(p + 1e-6))).sum(1).mean()
        bc = np.sqrt(p * t).sum(1).mean()
        # human ceiling: how often one random rater agrees with the majority of the others
        hum = []
        for i in ii:
            v = votes[i].astype(int)
            for e in range(6):
                for _ in range(v[e]):
                    rest = v.copy(); rest[e] -= 1
                    if rest.sum() > 0: hum.append(e == rest.argmax())
        return acc, kl, bc, np.mean(hum), np.bincount(maj, minlength=6) / len(maj)

    best = -1
    for step in range(1, 4001):
        b = rng.sample(idx["train"], 128)
        x = torch.from_numpy(np.stack([crop(motion[i], rng) for i in b]).astype(np.float32)).cuda()
        x = x + 0.02 * torch.randn_like(x)
        loss = -(torch.from_numpy(target[b]).cuda() * model.logits(x).log_softmax(-1)).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 500 == 0:
            acc, kl, bc, hum, _ = evaluate("val")
            print(f"step {step} loss {loss.item():.3f} | val: majority-vote accuracy {acc:.3f} (one human rater {hum:.3f}), "
                  f"KL {kl:.3f}, overlap {bc:.3f}", flush=True)
            if acc > best:
                best = acc; torch.save({"kind": "r3", "state": model.state_dict()}, "r_r3.pt")
    model.load_state_dict(torch.load("r_r3.pt")["state"])
    acc, kl, bc, hum, prior = evaluate("test")
    print(f"TEST (unseen actors): majority-vote accuracy {acc:.3f} vs one human rater {hum:.3f} vs always-'{EMO[prior.argmax()]}' {prior.max():.3f}; "
          f"KL {kl:.3f}; distribution overlap {bc:.3f}")


if __name__ == "__main__":
    main()
