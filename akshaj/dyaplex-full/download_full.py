"""Download ALL Seamless Interaction pairs where both participants have face/gaze movement features
(features + 16 kHz audio only, no video), for train/dev/test of both labels (improvised, naturalistic).
Uses Rishabh's per-participant downloader unchanged. Resumable: skips participants already complete.
usage: download_full.py [threads]"""
import csv, collections, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
sys.path.insert(0, "/data/akshaj/vera-gr/rishabh")
from speech_ai.seamless import download

ROOT = Path("/data/akshaj/dyaplex-full/data")
rows = list(csv.DictReader(open("/data/akshaj/dyaplex-lite/data/train/filelist.csv")))
jobs = []
for label in ("naturalistic", "improvised"):
    for split in ("test", "dev", "train"):              # small splits first so evaluation data is ready early
        rs = [r for r in rows if r["label"] == label and r["split"] == split]
        mov = {r["file_id"] for r in rs if r["has_imitator_movement"] == "1"}
        by = collections.defaultdict(list)
        for r in rs: by[r["file_id"].rsplit("_", 1)[0]].append(r["file_id"])
        for k, v in sorted(by.items()):
            if len(v) == 2 and set(v) <= mov:
                for fid in v: jobs.append((label, split, fid))
print(f"{len(jobs)} participants to fetch", flush=True)


def done(label, split, fid):
    f = ROOT / label / split / fid
    return (f / "audio-16k.wav").is_file() and (f / "smplh_body_pose.npy").is_file()


def one(job):
    label, split, fid = job
    if done(*job): return "skip"
    for attempt in range(3):
        try:
            download(label, split, fid, ROOT / label / split); return "ok"
        except Exception as e:                           # noqa: BLE001
            err = e; time.sleep(2 * (attempt + 1))
    return f"fail {fid}: {err}"


t0, n_ok, n_fail = time.time(), 0, 0
with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 48) as ex:
    futs = [ex.submit(one, j) for j in jobs]
    for i, f in enumerate(as_completed(futs), 1):
        r = f.result()
        n_ok += r in ("ok", "skip"); n_fail += r.startswith("fail")
        if r.startswith("fail"): print(r, flush=True)
        if i % 500 == 0:
            rate = i / (time.time() - t0)
            print(f"{i}/{len(jobs)} done ({n_fail} failed), {rate:.1f}/s, ETA {(len(jobs) - i) / rate / 3600:.1f} h", flush=True)
print(f"finished: {n_ok} ok, {n_fail} failed", flush=True)
