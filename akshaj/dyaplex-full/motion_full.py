"""Train a larger DyaPlex-lite motion tower on ALL Seamless data.
Same architecture family as dyaplex-lite/motion.py (causal transformer over 10 Hz motion codes, conditioned on both
speakers' HuBERT features and the partner's motion, depth head samples K codes), scaled to D=768, 12 layers.
Streams data from pack/ (motion in RAM) and feats_npy/ (memory-mapped speech)."""
import json, sys, math
import numpy as np, torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
sys.path.insert(0, "/data/akshaj/dyaplex-lite")
import motion as MT
import tokenizer as TK
MT.D, MT.LAYERS, MT.HEADS = 768, 12, 12                        # larger tower (lite was 512 / 8 / 8)
CTX, STRIDE = MT.CTX, 2
WIN = CTX * STRIDE                                             # 600 frames = 30 s at 20 Hz
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 60000
B = 32


class Windows(Dataset):
    def __init__(self, split, n_items, seed):
        self.idx = json.load(open("index.json"))
        self.s = [s for s in self.idx[split] if s["n"] > WIN + 2]
        self.by_name = {s["agent"]: s for sp in self.idx.values() for s in sp}
        self.w = np.array([s["n"] for s in self.s], float); self.w /= self.w.sum()
        self.n_items, self.seed = n_items, seed
        self.M = self.V = None
        bad = {l.strip().split("/")[-1][:-4] for l in open("bad_npy.txt") if l.strip()}   # 5 truncated feature files
        self.s = [s for s in self.s if s["agent"] not in bad and s["partner"] not in bad]
        self.w = np.array([s["n"] for s in self.s], float); self.w /= self.w.sum()

    def __len__(self): return self.n_items

    def __getitem__(self, i):
        if self.M is None:
            self.M = np.load("pack/motion.npy", mmap_mode="r"); self.V = np.load("pack/valid.npy", mmap_mode="r")
        rng = np.random.default_rng((self.seed, i)) if self.seed is not None else np.random.default_rng()
        for _ in range(20):
            s = self.s[rng.choice(len(self.s), p=self.w)]
            p = self.by_name.get(s["partner"])
            n = min(s["n"], p["n"]) if p else s["n"]
            if n <= WIN + 2: continue
            k = int(rng.integers(0, n - WIN) // 2 * 2)
            am, av = self.M[s["start"] + k:s["start"] + k + WIN], self.V[s["start"] + k:s["start"] + k + WIN]
            if p:
                pm, pv = self.M[p["start"] + k:p["start"] + k + WIN], self.V[p["start"] + k:p["start"] + k + WIN]
            else:
                pm, pv = np.zeros_like(am), np.zeros_like(av)
            try:
                sa = np.load(f"feats_npy/{s['agent']}.npy", mmap_mode="r")[k:k + WIN]
                sp = np.load(f"feats_npy/{s['partner']}.npy", mmap_mode="r")[k:k + WIN]
            except (FileNotFoundError, ValueError):
                continue
            if len(sa) < WIN or len(sp) < WIN: continue
            return (np.asarray(am, np.float32), np.asarray(av, np.float32), np.asarray(pm, np.float32), np.asarray(pv, np.float32),
                    np.asarray(sa, np.float32), np.asarray(sp, np.float32))
        raise RuntimeError("no valid window")


def to_batch(tok, data, train):
    am, av, pm, pv, sa, sp = (x.cuda(non_blocking=True) for x in data)
    with torch.no_grad():
        ac, pc = tok.encode(am), tok.encode(pm)
    t = {"agent_codes": ac, "agent_ok": av.view(av.shape[0], -1, STRIDE).min(2).values > 0.5,
         "partner_codes": pc, "partner_ok": pv.view(pv.shape[0], -1, STRIDE).min(2).values > 0.5,
         "agent_sp": sa.reshape(sa.shape[0], CTX, -1), "partner_sp": sp.reshape(sp.shape[0], CTX, -1)}
    if train:
        Bn = ac.shape[0]
        t["partner_ok"] = t["partner_ok"] & ~(torch.rand(Bn, 1, device="cuda") < 0.3)
        for k in ("agent_sp", "partner_sp"):
            t[k] = t[k] * (torch.rand(Bn, 1, 1, device="cuda") > 0.1)
    return t


def main():
    torch.manual_seed(0)
    tok = TK.Tokenizer().cuda(); tok.load_state_dict(torch.load("tokenizer.pt")); tok.eval()
    model = MT.MotionTower().cuda()
    import os
    START = int(os.environ.get("RESUME_STEP", "0"))           # resume after an interrupted run (weights only)
    if START:
        model.load_state_dict(torch.load(os.environ["RESUME_FROM"])); print(f"resumed weights at step {START}", flush=True)
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M", flush=True)
    dl = DataLoader(Windows("train", (STEPS - START) * B, None), batch_size=B, num_workers=6, pin_memory=True, persistent_workers=True)
    val = [b for _, b in zip(range(16), DataLoader(Windows("dev", 16 * B, 7), batch_size=B, num_workers=2))]
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1)
    if START:                                                  # short re-warmup, then cosine over the remaining steps
        rem = STEPS - START
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4 * (0.5 * (1 + math.cos(math.pi * START / STEPS))), total_steps=rem, pct_start=0.01)
    else:
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=STEPS, pct_start=0.03)
    best = 1e9
    for step, data in enumerate(dl, START + 1):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = MT.loss_on(model, to_batch(tok, data, True))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if step % 2000 == 0 or step == STEPS:
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                vl = float(np.mean([MT.loss_on(model, to_batch(tok, b, False)).item() for b in val]))
            model.train()
            print(f"step {step} train {loss.item():.3f} val {vl:.3f}", flush=True)
            if vl < best:
                best = vl; torch.save(model.state_dict(), "motion.pt")
        if step >= STEPS: break


if __name__ == "__main__":
    main()
