"""Which PersonaPlex layer carries listener-cue information? Same probes as sweep.py, one per layer.

For each layer (and the audio+motion baseline), (PCA size, C) is chosen by 5-fold person-disjoint
CV on dev, then scored once on the held-out test split, with a paired bootstrap CI of the gain
over audio+motion. "pp alone" probes are reported too, to show how much cue information a layer has
by itself.

  python richard/cue/probe_layers.py data/dev.npz data/dev-layers.npz data/test.npz data/test-layers.npz \
      --out results/layers.json --workers 8
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from probe import SETS, fit_predict, load, paired_bootstrap, scores, take

COMPONENTS = (4, 16, 64)
CS = (0.0001, 0.001, 0.01, 0.1)


def with_layer(base, layers, j):
    return {**base, "pp_mean": layers["pp"][:, j]}


def select(dev, parts, settings):
    folds = list(GroupKFold(5).split(dev["label"], groups=dev["group"]))
    cv = {f"k={k},C={c}": float(np.mean([scores(dev["label"][te], fit_predict(take(dev, tr), take(dev, te),
                                                                              parts, k, c, 0))["ack_auroc"]
                                         for tr, te in folds]))
          for k, c in settings}
    best = max(cv, key=cv.get)
    k, c = (v.split("=")[1] for v in best.split(","))
    return cv, best, int(k), float(c)


def run(job):
    name, j, paths = job
    dev, test = load(paths[0]), load(paths[2])
    if j is not None:
        dev_layers, test_layers = np.load(paths[1]), np.load(paths[3])
        dev, test = with_layer(dev, dev_layers, j), with_layer(test, test_layers, j)
    out = {}
    sets = {"audio+motion": [(1, c) for c in CS]} if j is None else \
        {"pp": [(k, c) for k in COMPONENTS for c in CS], "audio+motion+pp": [(k, c) for k in COMPONENTS for c in CS]}
    for set_name, settings in sets.items():
        cv, best, k, c = select(dev, SETS[set_name], settings)
        proba = fit_predict(dev, test, SETS[set_name], k, c, 0)
        out[set_name] = {"cv_ack_auroc": cv, "selected": best, "selected_cv_ack_auroc": cv[best],
                         "test": {m: float(v) for m, v in scores(test["label"], proba).items()}, "proba": proba}
    print(name, {s: round(v["test"]["ack_auroc"], 3) for s, v in out.items()}, flush=True)
    return name, out


def main():
    ap = argparse.ArgumentParser()
    for name in ("dev", "dev_layers", "test", "test_layers"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    paths = (args.dev, args.dev_layers, args.test, args.test_layers)
    names = [str(n) for n in np.load(args.dev_layers)["names"]]
    jobs = [("baseline", None, paths)] + [(n, j, paths) for j, n in enumerate(names)]
    with ProcessPoolExecutor(args.workers) as pool:
        results = dict(pool.map(run, jobs))
    y = load(args.test)["label"]
    base = results.pop("baseline")["audio+motion"]
    report = {"baseline_audio+motion": {k: v for k, v in base.items() if k != "proba"}, "layers": {}}
    for name, out in results.items():
        gain = paired_bootstrap(y, base["proba"], out["audio+motion+pp"]["proba"], 1000, 0)
        report["layers"][name] = {s: {k: v for k, v in r.items() if k != "proba"} for s, r in out.items()}
        report["layers"][name]["test_ack_auroc_gain_ci95"] = gain
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"baseline audio+motion test {base['test']['ack_auroc']:.3f} ({base['selected']})")
    for name, r in report["layers"].items():
        print(f"{name:6} pp {r['pp']['test']['ack_auroc']:.3f}  +pp {r['audio+motion+pp']['test']['ack_auroc']:.3f}"
              f" ({r['audio+motion+pp']['selected']})  gain CI {np.round(r['test_ack_auroc_gain_ci95'], 3)}")


if __name__ == "__main__":
    main()
