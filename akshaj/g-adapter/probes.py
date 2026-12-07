"""Interpretable cue detectors: small GRUs trained on REAL human faces (Seamless train) to detect conversational
cues from 2 s of face motion. On a robot we ask how much of each cue is still detectable from its visible face.
Cues (labels from audio, never from the face):
  speaking   - this person is talking in the window
  listening  - the partner is talking in the window (listener behaviour: nods, brows, gaze)
  turn-start - this person is silent now and starts talking within the next second
usage: probes.py   (trains and saves probes.pt)"""
import random
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import data as D

NAMES = ["speaking", "listening", "turn-start"]
FUT = 20                                            # 1 s of future audio for the turn-start label
A_RMS, P_RMS = 768, 768 + 769
TH = {"a": None, "p": None}


def labels(sp):                                     # sp [n, T + FUT, 1538] -> [n, 3] (0/1, -1 = undefined)
    a, p = sp[:, :, A_RMS], sp[:, :, P_RMS]
    ta, tp = np.load("/data/akshaj/g-adapter/probe_thresholds.npy")
    act_a, act_p = a > ta, p > tp
    now_a, now_p = act_a[:, :D.T].mean(1), act_p[:, :D.T].mean(1)
    y = np.full((len(sp), 3), -1.0, np.float32)
    y[:, 0] = np.where(now_a > 0.6, 1, np.where(now_a < 0.15, 0, -1))
    y[:, 1] = np.where(now_p > 0.6, 1, np.where(now_p < 0.15, 0, -1))
    quiet_end = act_a[:, D.T - 10:D.T].mean(1) < 0.1
    starts = act_a[:, D.T:D.T + FUT].mean(1) > 0.4
    y[:, 2] = np.where(quiet_end, np.where(starts, 1, 0), -1)
    return torch.from_numpy(y).cuda()


class Probe(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(21, 64, batch_first=True, bidirectional=True)
        self.out = nn.Linear(128, 3)

    def forward(self, m):
        return self.out(self.gru(m)[0].mean(1))


def balanced_acc(logits, y):
    out = []
    for k in range(3):
        ok = y[:, k] >= 0
        if ok.sum() < 4:
            out.append(float("nan")); continue
        pred = logits[ok, k] > 0; yy = y[ok, k] > 0.5
        tpr = (pred & yy).sum() / yy.sum().clamp(min=1); tnr = (~pred & ~yy).sum() / (~yy).sum().clamp(min=1)
        out.append(((tpr + tnr) / 2).item())
    return out


@torch.no_grad()
def accuracy(probe, faces, y):
    probe.train()                                   # cuDNN GRU; no dropout, so identical to eval
    return balanced_acc(probe(faces), y)


def retention(acc, full, blank):
    return [max(0.0, (a - b) / (f - b)) if f - b > 0.02 else float("nan") for a, f, b in zip(acc, full, blank)]


def load_probes():
    p = Probe().cuda(); p.load_state_dict(torch.load("/data/akshaj/g-adapter/probes.pt")); return p


def train():
    torch.manual_seed(0); rng = random.Random(0)
    tr, dv = D.load("train"), D.load("dev")
    a = np.concatenate([it["sp"][:, A_RMS].astype(np.float32) for it in tr])
    np.save("/data/akshaj/g-adapter/probe_thresholds.npy", np.array([np.percentile(a, 60), np.percentile(a, 60)], np.float32))
    probe = Probe().cuda(); opt = torch.optim.AdamW(probe.parameters(), 1e-3, weight_decay=0.01)
    vm, vs = D.windows(dv, 2048, random.Random(7), D.T + FUT)
    vy = labels(vs); vm = torch.from_numpy(vm[:, :D.T]).cuda()
    for step in range(1, 3001):
        m, s = D.windows(tr, 256, rng, D.T + FUT)
        y = labels(s); m = torch.from_numpy(m[:, :D.T]).cuda()
        lg = probe(m); ok = y >= 0
        loss = F.binary_cross_entropy_with_logits(lg[ok], y[ok])
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 500 == 0:
            print(f"step {step} loss {loss.item():.3f} dev balanced acc {dict(zip(NAMES, np.round(balanced_acc(probe(vm), vy), 3)))}", flush=True)
    torch.save(probe.state_dict(), "/data/akshaj/g-adapter/probes.pt")


if __name__ == "__main__":
    train()
