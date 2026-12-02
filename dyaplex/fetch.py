"""Bulk Seamless Interaction download into the per-participant FeatureLayout (no video).

For laptop-scale DyaPlex runs: everything `prepare` / `build-streams` read (SMPL-H, both movement
versions, VAD, transcript, 16 kHz audio), fetched from the same URLs as the dataset's own downloader.
Each participant folder gets ``source.json`` ({"label", "split"}) so one root can mix splits.

    python -m dyaplex fetch-pairs --split train --pairs 150 --out data/seamless-motion/dyaplex-laptop
"""

from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess

import numpy as np

from .data import BASE

FEATURES = ("smplh/body_pose", "smplh/global_orient", "smplh/left_hand_pose", "smplh/right_hand_pose",
            "smplh/translation", "smplh/is_valid", "movement_v4/FAUValue", "movement_v4/gaze_encodings",
            "movement_v4/is_valid", "movement/FAUValue", "movement/gaze_encodings", "movement/is_valid")
FILELIST = "https://raw.githubusercontent.com/facebookresearch/seamless_interaction/main/assets/filelist.csv"


def choose(filelist: Path, label: str, split: str, n_pairs: int, seed: int, skip_sessions=()) -> list[tuple[str, list[str]]]:
    """Two-participant interactions with movement for both, at most one per session (diverse speakers)."""
    rows = [r for r in csv.DictReader(filelist.open()) if r["label"] == label and r["split"] == split]
    moving = {r["file_id"] for r in rows if r["has_imitator_movement"] == "1"}
    groups: dict[str, list[str]] = {}
    for r in rows:
        groups.setdefault(r["file_id"].rsplit("_", 1)[0], []).append(r["file_id"])
    keys = sorted(k for k, v in groups.items() if len(v) == 2 and set(v) <= moving)
    out, sessions = [], set(skip_sessions)
    for key in np.random.default_rng(seed).permutation(keys).tolist():
        session = key.split("_")[1]
        if session in sessions:
            continue
        out.append((key, sorted(groups[key])))
        sessions.add(session)
        if len(out) >= n_pairs:
            break
    return out


def fetch_participant(label: str, split: str, file_id: str, root: Path) -> dict:
    from speech_ai.sources import fetch

    folder = root / file_id
    folder.mkdir(parents=True, exist_ok=True)
    missing = []
    for feature in FEATURES:
        try:
            fetch(f"{BASE}/{label}/{split}/{feature}/{file_id}.npy", folder / f"{feature.replace('/', '_')}.npy")
        except subprocess.CalledProcessError:
            if feature.startswith("smplh"):
                raise
            missing.append(feature)
    for kind in ("vad", "transcript"):
        try:
            fetch(f"{BASE}/{label}/{split}/metadata/{kind}/{file_id}.jsonl", folder / f"{kind}.jsonl")
        except (subprocess.CalledProcessError, ValueError):
            missing.append(kind)
    wav = folder / "audio-16k.wav"
    if not wav.is_file():
        original = folder / "audio-orig.wav"
        fetch(f"{BASE}/{label}/{split}/audio/{file_id}.wav", original)
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(original), "-ac", "1", "-ar", "16000",
                        "-c:a", "pcm_s16le", str(wav)], check=True)
        original.unlink()
    (folder / "source.json").write_text(json.dumps({"label": label, "split": split, "missing": missing}) + "\n")
    return {"file_id": file_id, "missing": missing}


def run(out: Path, label: str, split: str, n_pairs: int, seed: int = 0, workers: int = 6, skip_sessions=(),
        log=print) -> dict:
    from speech_ai.sources import fetch

    out.mkdir(parents=True, exist_ok=True)
    filelist = out / "filelist.csv"
    fetch(FILELIST, filelist)
    chosen = choose(filelist, label, split, n_pairs, seed, skip_sessions)
    log(f"{len(chosen)} {label}/{split} pairs -> {out}")
    done, failed = [], []
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(fetch_participant, label, split, fid, out): (key, fid)
                   for key, fids in chosen for fid in fids}
        for k, fut in enumerate(as_completed(futures)):
            key, fid = futures[fut]
            try:
                done.append(fut.result())
            except Exception as error:  # keep going; prepare drops incomplete pairs
                failed.append({"file_id": fid, "error": str(error)[:200]})
            if (k + 1) % 20 == 0:
                log(f"  {k + 1}/{len(futures)} participants ({len(failed)} failed)")
    index = {"label": label, "split": split, "seed": seed, "pairs": [k for k, _ in chosen],
             "participants_ok": len(done), "failed": failed}
    (out / f"fetch-{label}-{split}.json").write_text(json.dumps(index, indent=1) + "\n")
    return index
