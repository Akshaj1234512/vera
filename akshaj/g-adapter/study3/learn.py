"""Policy improvement from human pairwise choices (round 1 -> policy v1).
Utility of a substitution setting theta (gains per link), relative to plain G:
    U(theta) = sum_l  a_l * g_l  -  b_l * g_l^2           (b_l >= 0: too strong can hurt)
Each answer compares theta vs G (theta = 0): P(sub preferred) = sigmoid(U(theta)); ties count as 0.5.
Fit = MAP logistic regression with a Gaussian prior (shrinks toward 'no effect' when data are thin).
Uncertainty = bootstrap over answers. Learned policy = argmax_g U per link on a grid g in [0, 2.0] (max rated)
(a link is switched on only if the bootstrap says it helps in >= 80% of resamples).
Writes policy_v1.json."""
import json, glob, sys
import numpy as np
sys.path.insert(0, "/data/akshaj/g-adapter")
import substitution as S

c = json.load(open("conditions.json")); L = S.LINK_NAMES
X, y = [], []
for f in glob.glob("ratings_pull/ratings3/*.json"):
    for k, v in json.load(open(f)).get("pairs", {}).items():
        if k.endswith("_repeat"): continue
        cc = c[k]; s = cc["sub_side"]
        lab = 0.5 if v["better"] == "same" else float(v["better"] == s)
        g = np.array([cc["theta"].get(l, 0.0) for l in L])
        X.append(np.concatenate([g, -g ** 2])); y.append(lab)
X, y = np.array(X), np.array(y)
print(len(y), "answers")


def fit(X, y, prior=1.0, steps=3000, lr=0.1):
    w = np.zeros(X.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-X @ w))
        grad = X.T @ (p - y) / len(y) + w / (prior * len(y))
        w -= lr * grad
        w[len(L):] = np.maximum(w[len(L):], 0)           # b_l >= 0
    return w


w = fit(X, y)
rng = np.random.default_rng(0); grid = np.linspace(0, 2.0, 21)          # never beyond the largest gain people rated
boots = [fit(X[i], y[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(300))]
policy, rows = {}, []
for j, l in enumerate(L):
    a, b = w[j], w[len(L) + j]; n = int((X[:, j] != 0).sum())
    u = a * grid - b * grid ** 2; gbest = float(grid[u.argmax()])
    helps = np.mean([max(bw[j] * grid - bw[len(L) + j] * grid ** 2) > 0.05 for bw in boots])
    pwin = 1 / (1 + np.exp(-u.max()))
    rows.append((l, n, a, b, gbest, pwin, helps))
    if helps >= 0.8 and gbest > 0: policy[l] = round(gbest, 2)
print(f"{'link':18s} {'n':>3s} {'a':>6s} {'b':>6s} {'best gain':>9s} {'P(win) at best':>14s} {'helps (bootstrap)':>17s}")
for l, n, a, b, g, p, h in rows:
    print(f"{l:18s} {n:3d} {a:6.2f} {b:6.2f} {g:9.2f} {p:14.2f} {h:17.0%}")
print("learned policy v1 (links switched on, gain):", policy)
json.dump({"policy": policy, "n_answers": int(len(y)), "raters": len(glob.glob('ratings_pull/ratings3/*.json')),
           "fit": {l: dict(a=float(a), b=float(b), best_gain=g, p_win=float(p), helps=float(h), n=n) for l, n, a, b, g, p, h in rows}},
          open("policy_v1.json", "w"), indent=1)
