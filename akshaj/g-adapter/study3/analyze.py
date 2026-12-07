"""Decode ratings3 against the hidden conditions; per-substitute win rates vs G (tie = half), repeat consistency."""
import json, glob, collections
c = json.load(open("conditions.json"))
rows = []
for f in glob.glob("ratings_pull/ratings3/*.json"):
    uid = f.split("/")[-1][:-5]; d = json.load(open(f))
    for k, v in d.get("pairs", {}).items():
        cid = k.replace("_repeat", ""); cc = c[cid]; s = cc["sub_side"]
        sc = lambda x: 0.5 if x == "same" else (1.0 if x == s else 0.0)
        rows.append(dict(uid=uid, key=k, rep=k.endswith("_repeat"), fit=sc(v["better"]), nat=sc(v["natural"]), text=v.get("text", ""), **cc))
print(f"{len(rows)} answers from {len({r['uid'] for r in rows})} raters")
main = [r for r in rows if not r["rep"]]
g = collections.defaultdict(list)
for r in main:
    name = r["candidate"].rsplit(" ", 1)
    g[(r["gesture"], r["candidate"])].append(r)
print(f"\n{'gesture':6s} {'substitute':22s} {'n':>3s} {'fits (sub win)':>14s} {'natural':>8s}   layouts")
for k in sorted(g):
    rs = g[k]; f = sum(r["fit"] for r in rs) / len(rs); n = sum(r["nat"] for r in rs) / len(rs)
    print(f"{k[0]:6s} {k[1]:22s} {len(rs):3d} {f:14.2f} {n:8.2f}   " + ",".join(sorted({r['layout'].replace('kian-','') for r in rs})))
real = [r for r in main if r["candidate"] != "reversed"]; rev = [r for r in main if r["candidate"] == "reversed"]
print(f"\nall substitutes: fits {sum(r['fit'] for r in real)/len(real):.2f} (n={len(real)}) | reversed controls: fits {sum(r['fit'] for r in rev)/max(1,len(rev)):.2f} (n={len(rev)})")
reps = [r for r in rows if r["rep"]]
for r in reps:
    o = next(x for x in main if x["key"] == r["key"].replace("_repeat", "") and x["uid"] == r["uid"])
    print(f"repeat {r['key']}: first fits {o['fit']}, repeat fits {r['fit']} | natural {o['nat']} -> {r['nat']}")
agree = sum(r["fit"] == r["nat"] for r in main); print(f"fits == natural on {agree}/{len(main)} answers")
for r in main:
    if r["text"]: print("note:", r["candidate"], r["layout"], "|", r["text"])
