"""Combine frozen Phase 8 inputs with whole-dialogue coverage additions."""

from pathlib import Path

import numpy as np
import torch

from .model import causal_pool
from ..motion_generator.data import Track, controls, semantic_motion, sources
from ..motion_generator.model import DIM, REF, UNKNOWN
from ..semreact.gestures import TAGS
from ..semreact.pack import load_session
from ..speech_features.extract import DATA


ROOT = DATA/"phase9"


def load_tracks(coverage):
    tracks, original = sources()
    references = original.clone()
    style_counts = {"speaking-tilt": 0}
    for folder in sorted(coverage.glob("coverage-*")):
        if not (folder/"features.safetensors").is_file():
            continue
        meta, _, features, audio, own, arrays = load_session(folder)
        split = "val" if meta["split"] == "validation" else meta["split"]
        for variant in range(2 if split == "train" else 1):
            valid = arrays["reaction_valid"][variant]
            labels = np.where(valid, arrays["reaction"][variant], UNKNOWN)
            motion, mask = semantic_motion(arrays, variant)
            track = Track(meta["id"], f'{meta["id"]}/{variant}', "semreact", split, 0, audio,
                          features["hidden"][0].float(), motion, mask, controls(own[0], labels))
            if len(track.motion) != 2*len(track.speech) or track.motion.shape[1] != DIM:
                raise ValueError("Coverage clips must share the 25 and 12.5 Hz clocks")
            tracks.append(track)
            if split == "train":
                good = (labels == TAGS.index("tilt")) & own[0] & mask.any(dim=-1).numpy()
                strength = np.convolve(good.astype(int), np.ones(REF, dtype=int), mode="valid")
                best = int(np.argmax(strength))
                n = int(strength[best])
                if n > style_counts["speaking-tilt"]:
                    references[5 + TAGS.index("tilt")] = motion[best:best+REF]
                    style_counts["speaking-tilt"] = n
    splits = {}
    for t in tracks:
        if splits.setdefault(t.session, t.split) != t.split:
            raise ValueError(f"Dialogue split leakage for {t.session}")
        if t.valid[:, :100].any() or t.valid[:, 103].any():
            raise ValueError("Jaw or expression supervision was accidentally enabled")
    return tracks, references, style_counts


def routing_data(tracks, split):
    """Both motion frames share a speech-state row and retain independent masks."""
    subset = [t for t in tracks if t.source == "semreact" and t.split == split]
    histories = torch.cat([causal_pool(t.speech) for t in subset])
    labels = torch.cat([t.labels[:, :2].reshape(-1, 2, 2) for t in subset])
    return histories, labels


def coverage_counts(tracks):
    out = {}
    for split in ("train", "val", "test"):
        subset = [t for t in tracks if t.source == "semreact" and t.split == split]
        frames = torch.cat([t.labels[:, :2] for t in subset])
        out[split] = dict(dialogues=len({t.session for t in subset}), realizations=len(subset), frames=len(frames),
                          totals_by_state={state: {tag: int(((frames[:, 0] == j) & (frames[:, 1] == i)).sum())
                                                   for j, tag in enumerate((*TAGS, "masked"))}
                                           for i, state in enumerate(("listening", "speaking"))})
    return out
