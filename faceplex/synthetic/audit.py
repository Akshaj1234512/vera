"""Check decoded speech and compare geometry near independently timestamped words."""

import argparse
import json
from pathlib import Path
import re

import numpy as np
import torch

from .selfplay import ROOT
from ..adaptor.flame import Flame
from ..adaptor.lip_geometry import flame_lip_gap
from ..baseline.data import Pair
from ..speech_features.extract import DATA, cached, digest


ASR = DATA/"models/whisper-tiny-en"
ASR_REVISION = "87c7102498dcde7456f24cfd30239ca606ed9063"


def load_pair(folder):
    """Return the Phase 5 Pair layout without adding a source to its training split."""
    selection = json.loads((folder/"selection.json").read_text())
    identity, features, _ = cached(folder/"features.safetensors")
    native_id, native, _ = cached(folder/"native.safetensors")
    audio_path = folder/"audio.npz"
    source = identity["source"]
    if (source != native_id["source"] or selection["source_id"] != source["id"]
            or selection["audio_sha256"] != source["sha256"] or digest(audio_path) != source["sha256"]):
        raise ValueError(f"{folder}: mismatched audio, motion, or cached features")
    with np.load(audio_path, allow_pickle=False) as archive:
        audio, time, speaking = archive["audio"], archive["motion_time_s"], archive["speaking"]
    with np.load(folder/"motion.npz", allow_pickle=False) as archive:
        motion, mask = archive["motion"], archive["motion_valid"]
        if archive["fps"].item() != 25 or not np.array_equal(archive["motion_time_s"], time):
            raise ValueError("Motion and audio timelines disagree")
    frames = source["frames"]
    if (not np.array_equal(time, np.arange(frames)/25) or audio.shape != (2, frames*640)
            or motion.shape != (2, frames, 108) or mask.shape != motion.shape or mask.dtype != bool
            or speaking.shape != (2, frames) or speaking.dtype != bool or selection["eligible"] or mask.any()
            or not np.isfinite(audio).all() or not np.isfinite(motion).all()):
        raise ValueError("Synthetic diagnostic pair has invalid data or training eligibility")
    if (torch.equal(native["mimi_codes"][0], native["mimi_codes"][1])
            or not torch.equal(native["peer_codes"][:, 1:], native["mimi_codes"].flip(0)[:, :-1])):
        raise ValueError("Native speaker streams did not cross-feed independently")

    grid = features["motion_index"]
    return Pair(source["id"], "synthetic_diagnostic", source["records"], audio, features["hidden"].float(),
                torch.from_numpy(motion)[:, grid, :], torch.from_numpy(mask)[:, grid, :]), speaking, selection


def aperture_audit(folder, pair, speaking, selection, asr, flame):
    result = []
    for role, (audio, active, row) in enumerate(zip(pair.audio, speaking, selection["rows"])):
        speech = asr({"raw": audio, "sampling_rate": 16000}, return_timestamps="word")
        events = []
        with np.load(folder/f"candidates-{role}.npz", allow_pickle=False) as file:
            all_motion = file["motion"]
        best = row["selected_index"]
        if (all_motion.shape != (12, len(active), 108)
                or len(set(row["seeds"])) != 12 or len(row["scores"]) != 12):
            raise ValueError("Expected twelve independently seeded UniLS candidates per role")
        chosen = all_motion[0 if best is None else best]
        np.testing.assert_array_equal(chosen, pair.motion[role].flatten(0, 1).numpy())
        gaps = [flame_lip_gap(flame.landmarks(flame.decode(track, global_pose=False))) * 1000
                for track in (all_motion[0], chosen)]
        for word in speech["chunks"]:
            text = re.sub("[^a-z]", "", word["text"].lower())
            start, _ = word["timestamp"]
            if start is None or not text.startswith(("b", "m", "p")) or text.startswith(("ph", "ps")):
                continue
            frame = round(start * 25)
            lo, hi = max(0, frame-2), min(len(active), frame+3)
            if lo >= hi:
                continue
            events.append(dict(word=text, onset_s=float(start), range=[lo, hi],
                               minimum_widest_gap_mm=[float(g[lo:hi].max(1).min()) for g in gaps],
                               clean_central_gap=[bool((np.abs(g[lo:hi]) <= .5).all(1).any()) for g in gaps]))
        result.append(dict(role=role, asr_text=speech["text"], events=events,
                           active_small_gap_frames=[int((g[active].max(1) <= .5).sum()) for g in gaps],
                           active_clean_gap_frames=[int((np.abs(g[active]) <= .5).all(1).sum()) for g in gaps],
                           jaw_range_rad=[[float(t[:, 103].min()), float(t[:, 103].max())]
                                          for t in (all_motion[0], chosen)]))
    return result


def main():
    from transformers import pipeline

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="+")
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--asr", type=Path, default=ASR)
    args = parser.parse_args()
    asr = pipeline("automatic-speech-recognition", model=str(args.asr), device=-1)
    flame = Flame()
    for name in args.ids:
        folder = args.out/name
        pair, speaking, selection = load_pair(folder)
        readings = aperture_audit(folder, pair, speaking, selection, asr, flame)
        report = dict(source_id=name, asr_model="openai/whisper-tiny.en", asr_revision=ASR_REVISION,
                      active_threshold_rms=.01, readings=readings)
        (folder/"audit.json").write_text(json.dumps(report, indent=2)+"\n")
        print(name, "ASR", [r["asr_text"] for r in readings], flush=True)


if __name__ == "__main__":
    main()
