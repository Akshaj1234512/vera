"""Pack the full Seamless data for streaming training.
- index.json: every (agent, partner) stream per split (train/dev/test, both labels) with frame counts
- pack/motion.npy [N,21] float16 and pack/valid.npy [N] uint8 for all agents, back to back (offsets in index.json)
- feats_npy/<participant>.npy [n, 769] float16 = HuBERT(768) + log RMS, memory-mappable slices
Streams need >= 400 frames and speech features for both people."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT, FE, OUT = Path("/data/akshaj/dyaplex-full/data"), Path("/data/akshaj/dyaplex-full/feats"), Path("/data/akshaj/dyaplex-full")
(OUT / "feats_npy").mkdir(exist_ok=True)


def conv(name):
    src, dst = FE / f"{name}.npz", OUT / "feats_npy" / f"{name}.npy"
    if dst.exists(): return True
    if not src.exists(): return False
    try:
        z = np.load(src)
        np.save(dst, np.concatenate([z["speech"].astype(np.float16), z["rms"][:, None].astype(np.float16)], 1))
        return True
    except Exception:                                    # truncated (e.g. written during a reboot): skip, redo later
        dst.unlink(missing_ok=True)
        with open("bad_feats.txt", "a") as f: f.write(name + "\n")
        return False


def load_stream(args):
    folder, row = args
    try:
        z = np.load(folder / row["agent"] / "stream.npz")
        return z["human"].astype(np.float16), (z["human_valid"] > 0.5).astype(np.uint8)
    except Exception:
        return np.zeros((0, 21), np.float16), np.zeros(0, np.uint8)


if __name__ == "__main__":
    rows = []
    for f in sorted(ROOT.glob("*/*/streams.json")):
        label, split = f.parts[-3], f.parts[-2]
        for r in json.load(open(f))["streams"]:
            rows.append((f.parent, dict(r, label=label, split=split)))
    names = sorted({r["agent"] for _, r in rows} | {r["partner"] for _, r in rows})
    with ProcessPoolExecutor(8) as ex:
        ok = dict(zip(names, ex.map(conv, names, chunksize=64)))
    rows = [(f, r) for f, r in rows if ok.get(r["agent"]) and ok.get(r["partner"])]
    with ProcessPoolExecutor(8) as ex:
        loaded = list(ex.map(load_stream, rows, chunksize=32))
    keep = [(fr, m) for fr, m in zip(rows, loaded) if len(m[0]) >= 400]
    motion = np.concatenate([m[0] for _, m in keep]); valid = np.concatenate([m[1] for _, m in keep])
    np.save(OUT / "pack" / "motion.npy", motion); np.save(OUT / "pack" / "valid.npy", valid)
    index, off = {"train": [], "dev": [], "test": []}, 0
    for (f, r), (m, _) in keep:
        index[r["split"]].append(dict(agent=r["agent"], partner=r["partner"], label=r["label"], session=r["session"], start=off, n=len(m)))
        off += len(m)
    json.dump(index, open(OUT / "index.json", "w"))
    hours = {k: sum(x["n"] for x in v) / 20 / 3600 for k, v in index.items()}
    print({k: len(v) for k, v in index.items()}, "streams; hours", {k: round(h, 1) for k, h in hours.items()}, "; motion", motion.shape)
