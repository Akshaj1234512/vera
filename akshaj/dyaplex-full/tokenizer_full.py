"""Retrain DyaPlex-lite's motion tokenizer (causal part-aware RVQ-VAE) on ALL Seamless motion (pack/)."""
import json, random, sys
import numpy as np, torch
sys.path.insert(0, "/data/akshaj/dyaplex-lite")
import tokenizer as TK

M = np.load("pack/motion.npy", mmap_mode="r"); V = np.load("pack/valid.npy", mmap_mode="r")
idx = json.load(open("index.json"))
tr = [s for s in idx["train"]]; dv = idx["dev"]
w = np.array([s["n"] for s in tr], float); w /= w.sum()
W, B, STEPS = 80, 256, 20000


def batch(rng, streams, probs):
    xs, vs = [], []
    while len(xs) < B:
        s = streams[rng.choice(len(streams), p=probs)]
        k = (rng.integers(0, s["n"] - W) // 2) * 2 + s["start"]
        xs.append(M[k:k + W]); vs.append(V[k:k + W])
    return torch.from_numpy(np.stack(xs).astype(np.float32)).cuda(), torch.from_numpy(np.stack(vs).astype(np.float32)).cuda()


torch.manual_seed(0); rng = np.random.default_rng(0)
model = TK.Tokenizer().cuda()
LR = 2e-4                                                  # run 1 (5e-4) diverged at the LR peak
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=STEPS)
best = 1e9
dw = np.array([s["n"] for s in dv], float); dw /= dw.sum()
vb = [batch(np.random.default_rng(1), dv, dw) for _ in range(8)]
print(f"train {len(tr)} streams ({sum(s['n'] for s in tr) / 20 / 3600:.0f} h), dev {len(dv)}", flush=True)
for step in range(1, STEPS + 1):
    x, v = batch(rng, tr, w)
    pred, commit, _ = model(x)
    l1, vel = TK.loss_fn(pred, x, v)
    loss = l1 + 0.5 * vel + 0.25 * commit
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
    if step % 1000 == 0:
        model.eval()
        with torch.no_grad():
            err = np.mean([TK.loss_fn(model.decode(model.encode(x)), x, v)[0].item() for x, v in vb])
        model.train()
        print(f"step {step} train l1 {l1.item():.4f} | dev recon l1 {err:.4f}", flush=True)
        if err < best:                                      # keep the BEST checkpoint, not the last
            best = err; torch.save(model.state_dict(), "tokenizer.pt")
print(f"best dev recon l1 {best:.4f} saved to tokenizer.pt", flush=True)
