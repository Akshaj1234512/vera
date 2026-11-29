"""Is the PersonaPlex result just overfitting? Sweep PCA size and regularization, choosing on dev CV only.

For audio+motion (baseline) and audio+motion+pp, every (components, C) pair is scored by 5-fold
person-disjoint CV on dev. The best setting of each is then evaluated once on the held-out test split.

  python richard/cue/sweep.py data/dev.npz data/test.npz --out sweep.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from probe import SETS, fit_predict, load, paired_bootstrap, scores, take

COMPONENTS = (4, 16, 64, 256)
CS = (0.001, 0.01, 0.1, 1.0)


def cv(dev, folds, parts, k, c):
    return float(np.mean([scores(dev["label"][te], fit_predict(take(dev, tr), take(dev, te), parts, k, c, 0))["ack_auroc"]
                          for tr, te in folds]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dev", type=Path)
    ap.add_argument("test", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    dev, test = load(args.dev), load(args.test)
    folds = list(GroupKFold(5).split(dev["label"], groups=dev["group"]))
    grid = {"audio+motion": [(None, c) for c in CS],
            "audio+motion+pp": [(k, c) for k in COMPONENTS for c in CS]}
    report = {"cv_ack_auroc": {}, "selected": {}, "test": {}}
    for name, settings in grid.items():
        results = {}
        for k, c in settings:
            results[f"k={k},C={c}"] = cv(dev, folds, SETS[name], k or 1, c)
            print(f"cv {name:16} k={k} C={c}: {results[f'k={k},C={c}']:.3f}", flush=True)
        best = max(results, key=results.get)
        report["cv_ack_auroc"][name] = results
        report["selected"][name] = {"setting": best, "cv_ack_auroc": results[best]}
    probs = {}
    for name in grid:
        k, c = (v.split("=")[1] for v in report["selected"][name]["setting"].split(","))
        k = 1 if k == "None" else int(k)
        probs[name] = fit_predict(dev, test, SETS[name], k, float(c), 0)
        report["test"][name] = {m: float(v) for m, v in scores(test["label"], probs[name]).items()}
        print(f"test {name:16} {report['selected'][name]['setting']}:",
              {m: round(v, 3) for m, v in report["test"][name].items()}, flush=True)
    report["test_ack_auroc_gain_ci95"] = paired_bootstrap(test["label"], probs["audio+motion"], probs["audio+motion+pp"], 1000, 0)
    print("gain CI (pp over audio+motion):", report["test_ack_auroc_gain_ci95"])
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
