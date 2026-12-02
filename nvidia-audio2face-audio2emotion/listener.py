"""Learned listener nods for VERA: when should the robot nod while the partner talks?

The rule (behavior.listening_nods: nod after a pause that follows >= 1.2 s of speech) does not beat
random timing against real listeners (results/listening_eval.json). This trains a small causal model
on real Seamless Interaction listeners instead.

* Ground truth: the listener's own head-pitch dips (>= 3 deg prominence, <= 1.2 s wide) while the
  listener is silent: exactly listening_eval's definition. Time = bottom of the dip.
* Input (20 Hz, causal): the partner's loudness above its running floor, pitch, pitch confidence and
  voice activity, the partner's current speech-run and pause lengths, and whether the listener (the
  robot) is speaking. Nothing from the listener's own motion.
* Target at decision time t: a nod bottom in [t + 0.2, t + 0.7] s, so a nod started at t + 0.2 s
  (the engine's reaction delay) bottoms out in that window.
* Model: 1-layer GRU (hidden 48) + linear, class-weighted BCE. Splits are person-disjoint by the
  dataset's own splits: train = Seamless naturalistic/train pairs, val = naturalistic/dev, test =
  naturalistic/test (the 4 listening_eval pairs plus 30 more downloaded pairs).
* Decoding: nod when p > threshold, 1.2 s refractory; the threshold is set on val so the predicted
  nod rate equals the human rate there. Scored on test with listening_eval's tolerance (0.5 s) against
  the rule and against random times at the same count.

    .venv/bin/python listener.py build      # cache features + labels per listener
    .venv/bin/python listener.py train      # -> cache/listener/model.pt + results/listener_eval.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
CACHE = HERE / "cache" / "listener"
STEP = 0.05
SOURCES = {"naturalistic-dev": "val", "naturalistic-test": "test", "dyaplex-laptop": None}  # None: source.json
FEATURES = ("partner_db_above_floor", "partner_log_f0", "partner_f0_conf", "partner_active", "partner_run_s",
            "partner_pause_s", "listener_active")
LOOK = (0.2, 0.7)


def nod_bottoms(teacher: Path, own_active20: np.ndarray, max_s: float | None = None) -> np.ndarray:
    from scipy.signal import find_peaks

    z = np.load(teacher)
    t, valid = z["time_s"], z["human_valid"] > 0
    keep = valid if max_s is None else valid & (t < max_s)
    pitch = z["human"][:, 1] * 30.0
    silent = ~own_active20[np.minimum((t / STEP).astype(int), len(own_active20) - 1)] & keep
    peaks, _ = find_peaks(-np.where(keep, pitch, np.nan).astype(float), prominence=3.0, width=(1, 36))
    return t[peaks[silent[peaks]]], silent


def features(partner: np.ndarray, own: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causal 20 Hz features [n, 7]; also the listener's and partner's activity (vera.Activity)."""
    from speech_ai.audio import track_features
    from vera import Activity

    hop = int(16000 * STEP)
    n = min(len(partner), len(own)) // hop
    f = track_features(partner[: n * hop], 16000, n, -200.0)       # db, f0, conf, active (fixed threshold)
    pa, la = Activity(), Activity()
    p_act = np.array([pa.push(partner[i * hop:(i + 1) * hop]) for i in range(n)])
    floor = []
    pa2 = Activity()
    for i in range(n):
        pa2.push(partner[i * hop:(i + 1) * hop])
        floor.append(pa2.floor)
    l_act = np.array([la.push(own[i * hop:(i + 1) * hop]) for i in range(n)])
    run, pause = np.zeros(n), np.zeros(n)
    r = s = 0.0
    for i in range(n):
        if p_act[i]:
            r = r + STEP if s < 0.25 else STEP
            s = 0.0
        else:
            s += STEP
        run[i], pause[i] = r, s
    x = np.column_stack([np.clip((f[:, 0] - np.array(floor)) / 30.0, -1, 3), np.where(f[:, 1] > 0, np.log(np.maximum(f[:, 1], 1)) - 5, 0),
                         f[:, 2], p_act, np.minimum(run, 10) / 5, np.minimum(pause, 5) / 2, l_act]).astype(np.float32)
    return x, l_act, p_act


def build(max_s: float | None = None) -> dict:
    from a2f import load_audio
    from speech_ai.seamless import convert

    CACHE.mkdir(parents=True, exist_ok=True)
    index, seen = [], set()
    for src, fixed_split in SOURCES.items():
        root = ROOT / "data" / "seamless-motion" / src
        if not root.exists():
            continue
        dirs = {d.name: d for d in root.iterdir() if (d / "audio-16k.wav").exists()}
        groups = {}
        for name in dirs:
            groups.setdefault(name.rsplit("_", 1)[0], []).append(name)
        for key, members in sorted(groups.items()):
            if len(members) != 2:
                continue
            for listener, speaker in (members, members[::-1]):
                if listener in seen:                           # same person in two download folders
                    continue
                seen.add(listener)
                d = dirs[listener]
                if fixed_split is None and not ((d / "source.json").exists() and (dirs[speaker] / "source.json").exists()):
                    continue                                   # still downloading
                split = fixed_split or {"dev": "val"}.get(json.loads((d / "source.json").read_text())["split"],
                                                          json.loads((d / "source.json").read_text())["split"])
                out = CACHE / f"{listener}.npz"
                if not out.exists():
                    try:
                        if not (d / "teacher.npz").exists():
                            convert(d)
                        own, partner = load_audio(d / "audio-16k.wav"), load_audio(dirs[speaker] / "audio-16k.wav")
                        if max_s:
                            own, partner = own[: int(max_s * 16000)], partner[: int(max_s * 16000)]
                        x, l_act, _ = features(partner, own)
                        bottoms, silent30 = nod_bottoms(d / "teacher.npz", l_act, max_s)
                        t = np.arange(len(x)) * STEP + STEP          # decision at the end of each frame
                        y = np.array([np.any((bottoms >= ti + LOOK[0]) & (bottoms <= ti + LOOK[1])) for ti in t], np.float32)
                        silent20 = np.interp(t, np.arange(len(silent30)) / 30.0, silent30.astype(float)) > 0.5
                        np.savez(out, x=x, y=y, bottoms=bottoms, silent=silent20, listener_active=l_act)
                    except Exception as error:  # noqa: BLE001 - missing features for this person
                        print("skip", listener, str(error)[:120])
                        continue
                index.append({"listener": listener, "partner": speaker, "split": split, "source": src})
        print(src, len(index), flush=True)
    (CACHE / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    counts = {s: sum(r["split"] == s for r in index) for s in ("train", "val", "test")}
    print(counts)
    return counts


def _load(split: str) -> list[dict]:
    index = json.loads((CACHE / "index.json").read_text())
    out = []
    for r in index:
        if r["split"] == split and (CACHE / f"{r['listener']}.npz").exists():
            z = np.load(CACHE / f"{r['listener']}.npz")
            out.append({**r, **{k: z[k] for k in z.files}})
    return out


class Net:
    """Thin wrapper so the engine can import without torch at module load."""

    def __init__(self, hidden: int = 48, layers: int = 1):
        import torch

        self.torch = torch
        self.hidden, self.layers = hidden, layers
        self.gru = torch.nn.GRU(len(FEATURES), hidden, num_layers=layers, batch_first=True)
        self.head = torch.nn.Linear(hidden, 1)

    def parameters(self):
        return list(self.gru.parameters()) + list(self.head.parameters())

    def __call__(self, x, h=None):
        o, h = self.gru(x, h)
        return self.head(o)[..., 0], h

    def state_dict(self):
        return {"gru": self.gru.state_dict(), "head": self.head.state_dict()}

    def load_state_dict(self, d):
        self.gru.load_state_dict(d["gru"])
        self.head.load_state_dict(d["head"])


def predict(net: Net, x: np.ndarray) -> np.ndarray:
    torch = net.torch
    with torch.no_grad():
        logit, _ = net(torch.from_numpy(x)[None])
    return torch.sigmoid(logit)[0].numpy()


def decode(p: np.ndarray, thr: float, silent: np.ndarray, refractory_s: float = 1.2) -> np.ndarray:
    """Nod bottom times: decision at frame end + 0.2 s start + 0.25 s to the bottom of the nod kernel."""
    times, last = [], -1e9
    for i, v in enumerate(p):
        t = (i + 1) * STEP
        if v > thr and t - last >= refractory_s and silent[i]:
            times.append(t + 0.45)
            last = t
    return np.array(times)


def score(pred: np.ndarray, human: np.ndarray, tol: float = 0.5) -> np.ndarray:
    hit = sum(np.any(np.abs(human - x) <= tol) for x in pred)
    found = sum(np.any(np.abs(pred - h) <= tol) for h in human) if len(pred) else 0
    return np.array([hit, len(pred), found, len(human)], float)


def prf(c: np.ndarray) -> dict:
    p, r = c[0] / max(c[1], 1), c[2] / max(c[3], 1)
    return {"precision": float(p), "recall": float(r), "f1": float(2 * p * r / max(p + r, 1e-9)),
            "predicted": int(c[1]), "human": int(c[3])}


def rule_times(item: dict) -> np.ndarray:
    """vera.RuleListener on the same causal features (partner run/pause), same decoding offsets."""
    from vera import RuleListener

    rl = RuleListener()
    out = []
    for i in range(len(item["x"])):
        if rl.push(bool(item["x"][i, 3]), bool(item["listener_active"][i])) is not None and item["silent"][i]:
            out.append((i + 1) * STEP + 0.45)
    return np.array(out)


def train(epochs: int = 30, seed: int = 0, chunk: int = 600, hidden: int = 48, layers: int = 1,
          out_name: str = "listener_eval.json") -> dict:
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, va, te = _load("train"), _load("val"), _load("test")
    print("listeners train/val/test", len(tr), len(va), len(te))
    pos = np.mean(np.concatenate([d["y"][d["silent"]] for d in tr]))
    net = Net(hidden, layers)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    w_pos = torch.tensor((1 - pos) / pos)

    def batches():
        segs = []
        for d in tr:
            for s in range(0, len(d["x"]) - chunk, chunk // 2):
                segs.append((d, s))
        rng.shuffle(segs)
        for k in range(0, len(segs), 32):
            b = segs[k:k + 32]
            x = torch.from_numpy(np.stack([d["x"][s:s + chunk] for d, s in b]))
            y = torch.from_numpy(np.stack([d["y"][s:s + chunk] for d, s in b]))
            m = torch.from_numpy(np.stack([d["silent"][s:s + chunk] for d, s in b]).astype(np.float32))
            yield x, y, m

    def val_loss(data):
        tot, n = 0.0, 0.0
        for d in data:
            p = np.clip(predict(net, d["x"]), 1e-6, 1 - 1e-6)
            m = d["silent"]
            tot += -(w_pos.item() * d["y"][m] * np.log(p[m]) + (1 - d["y"][m]) * np.log(1 - p[m])).sum()
            n += m.sum()
        return tot / max(n, 1)

    best, best_state, history = 1e9, None, []
    for ep in range(epochs):
        for x, y, m in batches():
            logit, _ = net(x)
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(logit, y, pos_weight=w_pos, reduction="none") * m).sum() / m.sum()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        vl = val_loss(va)
        history.append({"epoch": ep, "train_loss": float(loss.detach()), "val_loss": float(vl)})
        print(history[-1], flush=True)
        if vl < best:
            best, best_state = vl, {k: {kk: vv.clone() for kk, vv in v.items()} for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    # threshold on val: predicted count == human count
    pv = [(predict(net, d["x"]), d) for d in va]
    human_val = sum(len(d["bottoms"]) for d in va)
    grid = np.quantile(np.concatenate([p for p, _ in pv]), np.linspace(0.5, 0.999, 120))
    counts = [sum(len(decode(p, g, d["silent"])) for p, d in pv) for g in grid]
    thr = float(grid[int(np.argmin(np.abs(np.array(counts) - human_val)))])
    val_c = sum((score(decode(p, thr, d["silent"]), d["bottoms"]) for p, d in pv), np.zeros(4))
    # test
    res = {"learned": np.zeros(4), "rule": np.zeros(4), "random_at_learned_count": np.zeros(4),
           "random_at_rule_count": np.zeros(4), "random_at_human_count": np.zeros(4)}
    per = {}
    for d in te:
        p = predict(net, d["x"])
        L, R = decode(p, thr, d["silent"]), rule_times(d)
        res["learned"] += score(L, d["bottoms"])
        res["rule"] += score(R, d["bottoms"])
        sil_t = (np.nonzero(d["silent"])[0] + 1) * STEP + 0.45
        for name, k in (("random_at_learned_count", len(L)), ("random_at_rule_count", len(R)),
                        ("random_at_human_count", len(d["bottoms"]))):
            acc = np.zeros(4)
            for s in range(20):
                r = np.random.default_rng(s).choice(sil_t, size=min(k, len(sil_t)), replace=False) if k else np.array([])
                acc += score(np.sort(r), d["bottoms"])
            res[name] += acc / 20
        per[d["listener"]] = {"human": len(d["bottoms"]), "learned": len(L), "rule": len(R), "source": d["source"]}
    # operating curve on test: at each threshold, learned vs random at the same per-listener counts
    curve = []
    pt = [(predict(net, d["x"]), d) for d in te]
    for thr_k in np.quantile(np.concatenate([p for p, _ in pt]), [0.9, 0.95, 0.97, 0.98, 0.99, 0.995]):
        lc, rc = np.zeros(4), np.zeros(4)
        for p, d in pt:
            L = decode(p, thr_k, d["silent"])
            lc += score(L, d["bottoms"])
            sil_t = (np.nonzero(d["silent"])[0] + 1) * STEP + 0.45
            for s_ in range(20):
                r = np.random.default_rng(s_).choice(sil_t, size=min(len(L), len(sil_t)), replace=False) if len(L) else np.array([])
                rc += score(np.sort(r), d["bottoms"]) / 20
        curve.append({"threshold": float(thr_k), "learned": prf(lc), "random_same_counts": prf(rc)})
    out = {"curve_test": curve, "splits": {"train": len(tr), "val": len(va), "test": len(te)},
           "train_hours": float(sum(len(d["x"]) for d in tr) * STEP / 3600),
           "positive_rate_train": float(pos), "threshold": thr, "val": prf(val_c),
           "test": {k: prf(v) for k, v in res.items()}, "history": history, "per_listener": per,
           "protocol": "listening_eval: nod = head-pitch dip >= 3 deg, <= 1.2 s, listener silent; tol 0.5 s; "
                       "random = same count, uniform over the listener's silent frames, mean of 20 draws"}
    CACHE.mkdir(parents=True, exist_ok=True)
    import torch as T
    T.save({"state": net.state_dict(), "threshold": thr, "features": FEATURES, "hidden": hidden, "layers": layers},
           CACHE / ("model.pt" if out_name == "listener_eval.json" else out_name.replace(".json", ".pt")))
    (HERE / "results" / out_name if out_name == "listener_eval.json" else CACHE / out_name).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"val": out["val"], "test": out["test"]}, indent=1))
    return out


class LearnedListener:
    """Drop-in for vera.RuleListener: same push() contract, streaming GRU state."""

    delay = 0.2

    def __init__(self, net: Net, threshold: float, depth_deg: float = 4.0, seed: int = 0):
        from vera import Activity

        self.net, self.thr, self.depth = net, threshold, depth_deg
        self.h = None
        self.run = self.pause = 0.0
        self.last = -1e9
        self.t = 0.0
        self.floor = Activity()
        self.rng = np.random.default_rng(seed + 7)

    @classmethod
    def load(cls, path: Path = CACHE / "model.pt") -> "LearnedListener":
        import torch

        ck = torch.load(path, weights_only=False)
        net = Net(ck.get("hidden", 48), ck.get("layers", 1))
        net.load_state_dict(ck["state"])
        return cls(net, ck["threshold"])

    def push(self, partner_active: bool, own_active: bool, engine=None) -> float | None:
        from speech_ai.audio import frame_features

        chunk = engine.partner_buf[-int(16000 * STEP):] if engine is not None else np.zeros(int(16000 * STEP), np.float32)
        f, _ = frame_features(chunk, len(chunk), 16000, False, -200.0)
        self.floor.push(chunk)
        if partner_active:
            self.run = self.run + STEP if self.pause < 0.25 else STEP
            self.pause = 0.0
        else:
            self.pause += STEP
        x = np.array([[np.clip((f[0] - self.floor.floor) / 30.0, -1, 3), np.log(max(f[1], 1)) - 5 if f[1] > 0 else 0, f[2],
                       float(partner_active), min(self.run, 10) / 5, min(self.pause, 5) / 2, float(own_active)]], np.float32)
        torch = self.net.torch
        with torch.no_grad():
            logit, self.h = self.net(torch.from_numpy(x)[None], self.h)
        p = float(torch.sigmoid(logit)[0, 0])
        self.t += STEP
        if p > self.thr and self.t - self.last >= 1.2 and not own_active:
            self.last = self.t
            return self.depth * self.rng.uniform(0.7, 1.2)
        return None


if __name__ == "__main__":
    globals()[sys.argv[1]]()
