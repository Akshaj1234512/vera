"""Validate a SemReact session and construct diagnostic 100-frame style references."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .dialogues import ROOT
from .gestures import TAGS, compose, speech_flags
from .prepare import read_json, write_json
from ..baseline.data import Pair
from ..speech_features.extract import cached, digest


def load_session(folder):
    audio_path, motion_path = folder/"audio.npz", folder/"motion.npz"
    meta, report = read_json(folder/"timing.json"), read_json(folder/"motion.json")
    identity, features, _ = cached(folder/"features.safetensors")
    src, frames = identity["source"], meta["frames"]
    if (src["id"] != meta["id"] or src["split"] != meta["split"] or src["frames"] != frames
            or src["records"] != [meta["id"]+"/agent", meta["id"]+"/user"]
            or src["sha256"] != digest(audio_path) or report["audio_sha256"] != src["sha256"]
            or report["motion_sha256"] != digest(motion_path)):
        raise ValueError(f"{folder}: source or cache identity mismatch")
    with np.load(audio_path, allow_pickle=False) as source:
        audio, pcm, times, own = (source[k] for k in ("audio", "audio_24k", "motion_time_s", "own_speech"))
    with np.load(motion_path, allow_pickle=False) as artifact:
        motion = dict(artifact)
    if (audio.shape != (2, frames*640) or pcm.shape != (2, frames*960) or own.shape != (2, frames)
            or (np.count_nonzero(audio, axis=0) > 1).any() or (np.count_nonzero(pcm, axis=0) > 1).any()
            or not np.isfinite(audio).all() or not np.isfinite(pcm).all()
            or not np.array_equal(times, np.arange(frames)/25)
            or not np.array_equal(times, motion["motion_time_s"])
            or not np.array_equal(own, speech_flags(meta["sentences"], frames))):
        raise ValueError(f"{folder}: audio clock, role or speaking flags are invalid")
    for s in meta["sentences"]:
        role = 0 if s["speaker"] == "agent" else 1
        a, b = s["start_24k"], s["end_24k"]
        if not 0 <= a < b <= frames*960 or not pcm[role, a:b].any() or pcm[1-role, a:b].any():
            raise ValueError(f"{folder}: sentence {s['text']!r} does not match its audio channel")
    valid = motion["motion_valid"]
    if motion["motion"].shape != (2, 2, frames, 108) or valid.dtype != bool or valid.any():
        raise ValueError(f"{folder}: expected diagnostic 108D motion and blocked raw motion supervision")

    for i, events in enumerate(report["events"]):
        if any(b["onset_s"]-a["onset_s"] < 1.2-1e-8 for a, b in zip(events, events[1:])):
            raise ValueError("Successive gesture onsets are closer than 1.2 seconds")
        expected = compose(motion["base"][0], own[0], meta["sentences"], events)
        np.testing.assert_array_equal(motion["motion"][i, 0], expected["motion"])
        np.testing.assert_array_equal(motion["motion"][i, 1], motion["base"][1])
        for name in ("reaction", "reaction_valid", "phase", "gesture_delta", "gesture_delta_valid"):
            np.testing.assert_array_equal(motion[name][i], expected[name])
        np.testing.assert_array_equal(motion["motion"][i, :, :, :100], motion["base"][:, :, :100])
    return meta, report, features, audio, own, motion


def phase5_pair(folder, variant=0):
    meta, _, features, audio, _, motion = load_session(folder)
    frames = features["motion_index"]
    name = meta["id"]
    pair = Pair(name, meta["split"], [name+"/agent", name+"/user"], audio, features["hidden"].float(),
                torch.from_numpy(motion["motion"][variant])[:, frames],
                torch.from_numpy(motion["motion_valid"][variant])[:, frames])
    return pair


def build_bank(root):
    directory = root/"styles"
    directory.mkdir(parents=True, exist_ok=True)
    entries, summaries = {}, []
    for folder in sorted(p for p in root.glob("semreact-*") if (p/"motion.json").is_file()):
        meta, report, _, _, own, motion = load_session(folder)
        normal_motion = motion["motion"][:, 0, :, 100:103]
        summaries.append(dict(
            id=meta["id"], split=meta["split"], seconds=meta["seconds"], frames=meta["frames"],
            sha256={name: digest(folder/name) for name in ("dialogue.json", "audio.npz", "motion.npz", "features.safetensors")},
            verified_triggers=[s for s in meta["sentences"] if s["verified"] != "idle"],
            events=report["events"], max_head_step_rad=float(np.linalg.norm(np.diff(normal_motion, axis=1), axis=-1).max()),
            clipping_coordinates=int(motion["clipped_head"].sum()),
            reaction_valid_frames=[int(x.sum()) for x in motion["reaction_valid"]],
            valid_head_delta_frames=[int(x.any(axis=-1).sum()) for x in motion["gesture_delta_valid"]],
        ))
        if meta["split"] != "train":
            continue
        for variant in range(2):
            for state in ("listening", "speaking"):
                state_mask = own[0] if state == "speaking" else ~own[0]
                for tag_id, tag in enumerate(TAGS):
                    chosen = (motion["reaction"][variant] == tag_id) & motion["reaction_valid"][variant] & state_mask
                    count = np.convolve(chosen.astype(int), np.ones(100, dtype=int), mode="valid")
                    start = int(np.argmax(count))
                    key = f"{state}-{tag}"
                    if count[start] <= entries.get(key, {}).get("matching_frames", 0):
                        continue
                    cut = slice(start, start+100)
                    filename = key + ".npz"
                    np.savez(directory/filename, motion=motion["motion"][variant, 0, cut].astype(np.float32),
                             motion_valid=motion["motion_valid"][variant, 0, cut],
                             gesture_delta_valid=motion["gesture_delta_valid"][variant, cut],
                             reaction=motion["reaction"][variant, cut], own_speech=own[0, cut])
                    entries[key] = dict(path=filename, source=meta["id"], state=state, reaction=tag,
                                        variant=variant, start_frame=start, matching_frames=int(count[start]))
    missing = [f"{state}-{tag}" for state in ("listening", "speaking") for tag in TAGS
               if f"{state}-{tag}" not in entries]
    source = "synthetic analytic proxy; CCDb-HG/SMIRK real style bank unavailable"
    write_json(directory/"index.json", dict(source=source, entries=entries, missing=missing))
    write_json(root/"pilot.json", dict(source="Qwen and Kokoro with frozen UniLS and analytic gestures",
                                      lip_sync_supervision="blocked", style_bank="styles/index.json",
                                      real_style_bank="unavailable", samples=summaries))
    print(len(summaries), "verified sessions", len(entries), "synthetic style cells", "missing", missing, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    build_bank(parser.parse_args().out)


if __name__ == "__main__":
    main()
