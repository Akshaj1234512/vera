"""Linear probes: which inputs predict the listener's next-500 ms acknowledgment?

Feature sets (all known at the boundary, nothing from the future):
  audio   last 500 ms of the 8 audio features (both speakers' level, pitch, voicing, activity)
  motion  the person's own last 500 ms of motion (21 channels + validity)
  pp      PersonaPlex state, mean over the last 7 frames, PCA-reduced (fit on the training fold only)

Model: standardized multinomial logistic regression, class-balanced.
Evaluation is person-disjoint: 5-fold GroupKFold over the dev people groups, then train on all of
dev and test on the held-out test split (never used for any choice).

Metrics:
  ack_auroc  any acknowledgment (neutral or enthusiastic) vs none, from P(ack); chance 0.5
  ack_ap     average precision for any ack; chance = the ack base rate
  macro_auroc  one-vs-rest AUROC over the 3 labels
  bal_acc    balanced accuracy of the argmax label; chance 0.333

  python richard/cue/probe.py data/dev.npz data/test.npz --out results.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

SETS = {
    "audio": ("audio",),
    "motion": ("motion",),
    "pp": ("pp",),
    "audio+motion": ("audio", "motion"),
    "audio+pp": ("audio", "pp"),
    "audio+motion+pp": ("audio", "motion", "pp"),
}


def load(path):
    d = np.load(path)
    return {k: d[k] for k in ("audio", "motion", "pp_mean", "label", "group")}


def features(train, test, parts, k, seed):
    blocks_tr, blocks_te = [], []
    for part in parts:
        if part == "pp":
            pca = PCA(k, random_state=seed).fit(train["pp_mean"].astype(np.float32))
            blocks_tr.append(pca.transform(train["pp_mean"].astype(np.float32)))
            blocks_te.append(pca.transform(test["pp_mean"].astype(np.float32)))
        else:
            blocks_tr.append(train[part]); blocks_te.append(test[part])
    scaler = StandardScaler().fit(np.hstack(blocks_tr))
    return scaler.transform(np.hstack(blocks_tr)), scaler.transform(np.hstack(blocks_te))


def scores(y, proba):
    ack = (y > 0).astype(int)
    p_ack = proba[:, 1:].sum(1)
    return {"ack_auroc": roc_auc_score(ack, p_ack), "ack_ap": average_precision_score(ack, p_ack),
            "macro_auroc": roc_auc_score(y, proba, multi_class="ovr", average="macro"),
            "bal_acc": balanced_accuracy_score(y, proba.argmax(1)), "ack_rate": float(ack.mean())}


def fit_predict(train, test, parts, k, c, seed):
    xtr, xte = features(train, test, parts, k, seed)
    model = LogisticRegression(C=c, class_weight="balanced", max_iter=3000)
    model.fit(xtr, train["label"])
    return model.predict_proba(xte)


def take(d, idx):
    return {k: v[idx] for k, v in d.items()}


def paired_bootstrap(y, pa, pb, n, seed):
    """95% CI of ack-AUROC(b) - ack-AUROC(a) over resampled test chunks."""
    rng = np.random.default_rng(seed)
    ack = (y > 0).astype(int)
    sa, sb = pa[:, 1:].sum(1), pb[:, 1:].sum(1)
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if ack[i].min() == ack[i].max():
            continue
        diffs.append(roc_auc_score(ack[i], sb[i]) - roc_auc_score(ack[i], sa[i]))
    return [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dev", type=Path)
    ap.add_argument("test", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--components", type=int, default=64)
    ap.add_argument("--C", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    dev, test = load(args.dev), load(args.test)
    report = {"components": args.components, "C": args.C, "cv": {}, "test": {}}

    folds = list(GroupKFold(5).split(dev["label"], groups=dev["group"]))
    for name, parts in SETS.items():
        per_fold = [scores(dev["label"][te], fit_predict(take(dev, tr), take(dev, te), parts, args.components, args.C, args.seed))
                    for tr, te in folds]
        report["cv"][name] = {m: [float(np.mean([f[m] for f in per_fold])), float(np.std([f[m] for f in per_fold]))]
                              for m in per_fold[0]}
        print(f"cv   {name:18}", {m: round(v[0], 3) for m, v in report["cv"][name].items()}, flush=True)

    probs = {}
    for name, parts in SETS.items():
        probs[name] = fit_predict(dev, test, parts, args.components, args.C, args.seed)
        report["test"][name] = {m: float(v) for m, v in scores(test["label"], probs[name]).items()}
        print(f"test {name:18}", {m: round(v, 3) for m, v in report["test"][name].items()}, flush=True)

    report["test_ack_auroc_gain_ci95"] = {
        "pp_over_audio": paired_bootstrap(test["label"], probs["audio"], probs["audio+pp"], 1000, args.seed),
        "pp_over_audio+motion": paired_bootstrap(test["label"], probs["audio+motion"], probs["audio+motion+pp"], 1000, args.seed),
    }
    print("gain CI", report["test_ack_auroc_gain_ci95"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
