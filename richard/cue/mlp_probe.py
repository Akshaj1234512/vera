"""Nonlinear check: does a small neural network find listener-cue information in PersonaPlex
that the linear probes (probe_layers.py) missed?

Same chunks, labels and person-disjoint protocol as the linear probes. For audio+motion and for
audio+motion+each PersonaPlex layer, a 2-layer MLP (hidden size and weight decay chosen by 5-fold
GroupKFold CV on dev) is trained with class-balanced cross-entropy and early stopping on a held-out
group of the training people. The selected setting is then trained on all of dev (3 seeds, averaged)
and scored once on the test split, with a paired bootstrap CI of the gain over audio+motion.

PersonaPlex inputs are PCA-256 (fit on the training fold only), which keeps most of the variance
while leaving the MLP a manageable input size.

  python richard/cue/mlp_probe.py data/dev.npz data/dev-layers.npz data/test.npz data/test-layers.npz \
      --out results/mlp.json [--quick]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch import nn

from probe import load, paired_bootstrap, scores, take

PP_COMPONENTS = 256
HIDDEN = (64, 256)
WEIGHT_DECAY = (1e-4, 1e-2)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def design(train, test, use_pp):
    blocks_tr, blocks_te = [train["audio"], train["motion"]], [test["audio"], test["motion"]]
    if use_pp:
        pca = PCA(PP_COMPONENTS, random_state=0).fit(train["pp"].astype(np.float32))
        blocks_tr.append(pca.transform(train["pp"].astype(np.float32)))
        blocks_te.append(pca.transform(test["pp"].astype(np.float32)))
    scaler = StandardScaler().fit(np.hstack(blocks_tr))
    return (scaler.transform(np.hstack(blocks_tr)).astype(np.float32),
            scaler.transform(np.hstack(blocks_te)).astype(np.float32))


def ack_auroc(y, proba):
    return scores(y, proba)["ack_auroc"]


def train_mlp(x, y, groups, hidden, weight_decay, seed, max_epochs=60, patience=8):
    """Early-stops on one held-out slice of the training people (never on the evaluation fold)."""
    torch.manual_seed(seed)
    fit, val = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(x, y, groups))
    model = nn.Sequential(nn.Linear(x.shape[1], hidden), nn.ReLU(), nn.Dropout(0.3),
                          nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.3),
                          nn.Linear(hidden, 3)).to(DEVICE)
    counts = np.bincount(y[fit], minlength=3)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(len(fit) / (3 * np.maximum(counts, 1)),
                                                      dtype=torch.float32, device=DEVICE))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=weight_decay)
    xf, yf = torch.tensor(x[fit], device=DEVICE), torch.tensor(y[fit], device=DEVICE)
    xv = torch.tensor(x[val], device=DEVICE)
    rng = np.random.default_rng(seed)
    best, best_state, stale = -1.0, None, 0
    for _ in range(max_epochs):
        model.train()
        for batch in np.array_split(rng.permutation(len(fit)), max(1, len(fit) // 256)):
            opt.zero_grad()
            loss_fn(model(xf[batch]), yf[batch]).backward()
            opt.step()
        score = ack_auroc(y[val], predict(model, xv))
        if score > best:
            best, best_state, stale = score, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    return model


def predict(model, x):
    model.eval()
    with torch.no_grad():
        x = x if torch.is_tensor(x) else torch.tensor(x, device=DEVICE)
        return torch.softmax(model(x), 1).cpu().numpy()


def fit_predict(train, test, use_pp, hidden, weight_decay, seeds):
    xtr, xte = design(train, test, use_pp)
    return np.mean([predict(train_mlp(xtr, train["label"], train["group"], hidden, weight_decay, s), xte)
                    for s in seeds], 0)


def evaluate(dev, test, use_pp, folds, settings, test_seeds):
    cv = {}
    for hidden, wd in settings:
        cv[f"hidden={hidden},wd={wd}"] = float(np.mean([
            ack_auroc(dev["label"][te], fit_predict(take(dev, tr), take(dev, te), use_pp, hidden, wd, [0]))
            for tr, te in folds]))
    best = max(cv, key=cv.get)
    hidden, wd = (v.split("=")[1] for v in best.split(","))
    proba = fit_predict(dev, test, use_pp, int(hidden), float(wd), test_seeds)
    return {"cv_ack_auroc": cv, "selected": best, "selected_cv_ack_auroc": cv[best],
            "test": {m: float(v) for m, v in scores(test["label"], proba).items()}}, proba


def main():
    ap = argparse.ArgumentParser()
    for name in ("dev", "dev_layers", "test", "test_layers"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--quick", action="store_true", help="smoke test: 1 setting, 2 layers, 1 test seed")
    args = ap.parse_args()
    dev, test = load(args.dev), load(args.test)
    with np.load(args.dev_layers) as d, np.load(args.test_layers) as t:
        all_names = [str(n) for n in d["names"]]
        dev_pp, test_pp = d["pp"], t["pp"]
    names = list(all_names)
    settings = [(h, w) for h in HIDDEN for w in WEIGHT_DECAY]
    test_seeds = [0, 1, 2]
    if args.quick:
        settings, names, test_seeds = settings[:1], names[-2:], [0]
    folds = list(GroupKFold(5).split(dev["label"], groups=dev["group"]))

    base, base_proba = evaluate(dev, test, False, folds, settings, test_seeds)
    print(f"audio+motion  cv {base['selected_cv_ack_auroc']:.3f}  test {base['test']['ack_auroc']:.3f}"
          f"  ({base['selected']})", flush=True)
    report = {"device": DEVICE, "pp_components": PP_COMPONENTS, "test_seeds": test_seeds,
              "baseline_audio+motion": base, "layers": {}}
    for name in names:
        j = all_names.index(name)
        dev_l, test_l = {**dev, "pp": dev_pp[:, j]}, {**test, "pp": test_pp[:, j]}
        result, proba = evaluate(dev_l, test_l, True, folds, settings, test_seeds)
        result["test_ack_auroc_gain_ci95"] = paired_bootstrap(test["label"], base_proba, proba, 1000, 0)
        report["layers"][name] = result
        print(f"+{name:6} cv {result['selected_cv_ack_auroc']:.3f}  test {result['test']['ack_auroc']:.3f}"
              f"  ({result['selected']})  gain CI {np.round(result['test_ack_auroc_gain_ci95'], 3)}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
