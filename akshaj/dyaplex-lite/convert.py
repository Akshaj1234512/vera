"""Resumable, parallel conversion of downloaded Seamless folders -> stream.npz + streams.json.
Uses Rishabh's convert() (21 channels) and prepare_stream() (20 Hz alignment + G audio features)."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, "/data/akshaj/vera-gr/rishabh")
ROOT = Path(__file__).parent / "data" / "train"


def work(job):
    from speech_ai.gr_data import prepare_stream
    from speech_ai.seamless import convert
    agent, partner = ROOT / job[0], ROOT / job[1]
    stream = agent / "stream.npz"
    try:
        if not (agent / "teacher.npz").exists():
            convert(agent)
        if not stream.exists():
            prepare_stream(partner / "audio-16k.wav", agent / "audio-16k.wav", False, agent / "teacher.npz", None, stream)
        return {"stream": str(stream.relative_to(ROOT)), "agent": job[0], "partner": job[1],
                "interaction": job[0].rsplit("_", 1)[0], "session": job[0].rsplit("_", 2)[0]}
    except Exception as e:  # noqa: BLE001
        return {"skip": job[0], "error": str(e)[:120]}


def main():
    folders = sorted(p.name for p in ROOT.glob("V00_*") if (p / "audio-16k.wav").exists())
    by = {}
    for f in folders:
        by.setdefault(f.rsplit("_", 1)[0], []).append(f)
    jobs = [(a, b) for v in by.values() if len(v) == 2 for a, b in (v, v[::-1])]
    print(f"{len(jobs)} agent/partner jobs from {len(by)} interactions", flush=True)
    rows, skips = [], []
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 16) as pool:
        for i, r in enumerate(pool.map(work, jobs, chunksize=2)):
            (skips if "skip" in r else rows).append(r)
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(jobs)} ok={len(rows)} skipped={len(skips)}", flush=True)
    (ROOT / "streams.json").write_text(json.dumps({"label": "naturalistic", "split": "train",
                                                   "license": "CC-BY-NC 4.0 (Seamless Interaction)",
                                                   "streams": rows, "skipped": skips}, indent=1))
    print(f"done: {len(rows)} streams, {len(skips)} skipped", flush=True)


if __name__ == "__main__":
    main()
