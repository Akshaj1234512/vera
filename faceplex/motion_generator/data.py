"""Use the frozen pilot splits and preserve source-specific supervision."""

from dataclasses import dataclass
import json
from zlib import crc32

import numpy as np
import torch
from torch.utils.data import Dataset

from .model import DIM, FRAMES, REF, UNKNOWN
from ..baseline.data import load_pairs
from ..semreact.gestures import TAGS
from ..semreact.pack import load_session
from ..speech_features.extract import DATA
from ..synthetic.audit import load_pair


@dataclass
class Track:
    session: str
    name: str
    source: str
    split: str
    role: int
    audio: np.ndarray
    speech: torch.Tensor
    motion: torch.Tensor
    valid: torch.Tensor
    labels: torch.Tensor
    persona: torch.Tensor = None
    styles: torch.Tensor = None


def controls(speaking, behavior):
    # The paper's phase tracks elapsed 25 Hz frames. Idle and unknown stay at 0.
    phase = np.zeros(len(behavior), dtype=np.int64)
    for i in range(1, len(phase)):
        if behavior[i] not in (0, UNKNOWN) and behavior[i] == behavior[i-1]:
            phase[i] = min(phase[i-1] + 1, 49)
    return torch.from_numpy(np.stack((behavior, speaking, phase), axis=-1).astype(np.int64))


def real_tracks(root, split):
    prepared = root/"phase2/prepared"
    paths = (root/"phase45/pilot/pilot.json", prepared, root/"phase4/features")
    for pair in load_pairs(*paths, split):
        with np.load(prepared/split/(pair.id+".npz"), allow_pickle=False) as data:
            speaking = data["speaking"]
        for role in (0, 1):
            mask = pair.valid[role].flatten(0, 1)
            if mask.any():
                yield Track(pair.id, f"{pair.id}/{role}", "real", split, role, pair.audio,
                            pair.features[role], pair.motion[role].flatten(0, 1), mask,
                            controls(speaking[role], np.full(mask.shape[0], UNKNOWN)))


def semantic_motion(arrays, variant):
    delta = torch.from_numpy(arrays["gesture_delta"][variant])
    mask = torch.from_numpy(arrays["gesture_delta_valid"][variant])
    motion = delta.new_zeros((len(delta), DIM))
    valid = torch.zeros_like(motion, dtype=torch.bool)
    motion[:, 100:103], valid[:, 100:103] = delta, mask
    return motion.masked_fill(~valid, 0), valid


def sources(root=DATA):
    tracks = [t for split in ("train", "val", "test") for t in real_tracks(root, split)]
    sem = root/"phase7"
    manifest = json.loads((sem/"pilot.json").read_text())
    bank = json.loads((sem/manifest["style_bank"]).read_text())["entries"]
    references = torch.zeros((10, REF, DIM))
    for row in manifest["samples"]:
        meta, _, features, audio, own, arrays = load_session(sem/row["id"])
        split = "val" if row["split"] == "validation" else row["split"]
        if meta["split"] != row["split"]:
            raise ValueError("SemReact split mismatch")
        for variant in range(2 if split == "train" else 1):
            labels = np.where(arrays["reaction_valid"][variant], arrays["reaction"][variant], UNKNOWN)
            motion, valid = semantic_motion(arrays, variant)
            tracks.append(Track(row["id"], f'{row["id"]}/{variant}', "semreact", split, 0, audio,
                                features["hidden"][0].float(), motion, valid, controls(own[0], labels)))
        if split == "train":
            for cell in bank.values():
                if cell["source"] == row["id"]:
                    motion, _ = semantic_motion(arrays, cell["variant"])
                    start = cell["start_frame"]
                    idx = 5 * int(cell["state"] == "speaking") + TAGS.index(cell["reaction"])
                    references[idx] = motion[start:start+REF]
    for folder in sorted((root/"phase6").glob("synthetic-*")):
        pair, own, _ = load_pair(folder)
        for role in (0, 1):
            mask = pair.valid[role].flatten(0, 1)
            tracks.append(Track(pair.id, f"{pair.id}/{role}", "synthetic", "diagnostic", role, pair.audio,
                                pair.features[role], pair.motion[role].flatten(0, 1), mask,
                                controls(own[role], np.full(mask.shape[0], UNKNOWN))))
    for track in tracks:
        assert len(track.motion) == 2*len(track.speech) == len(track.labels)
        assert track.audio.shape[-1] == 640*len(track.motion)
        assert not track.valid[:, :100].any() and not track.valid[:, 103].any()
    return tracks, references


def crossfade(labels, references):
    """Blend the style clip across four 80 ms steps after a label change."""
    keys = (labels[::2, 1] * 5 + labels[::2, 0]).tolist()
    previous = current = references[keys[0]]
    step = 4
    clips = []
    for i, key in enumerate(keys):
        if i and keys[i-1] != key:
            previous, current = clips[-1], references[key]
            step = 0
        clips.append(torch.lerp(previous, current, step/4))
        step = min(4, step+1)
    return torch.stack(clips)


def normalize(tracks, references, stats=None):
    train = [t for t in tracks if t.split == "train"]
    if stats is None:
        motion = torch.cat([t.motion for t in train])
        valid = torch.cat([t.valid for t in train])
        count = valid.sum(dim=0)
        mean = motion.masked_fill(~valid, 0).sum(dim=0)/count.clamp_min(1)
        std = (((motion-mean).square().masked_fill(~valid, 0).sum(dim=0)/count.clamp_min(1))
               .sqrt().clamp_min(.015))
        stats = dict(mean=mean, std=torch.where(count > 0, std, 1.), enabled=count > 0)
    mean, std, enabled = (stats[k] for k in ("mean", "std", "enabled"))
    zero = -mean/std
    for t in tracks:
        pool = [p for p in train if p.session != t.session and p.source == "real"]
        ref = pool[crc32(t.name.encode()) % len(pool)]
        t.persona = (ref.motion[:REF].masked_fill(~ref.valid[:REF], 0)-mean)/std
        t.styles = crossfade(t.labels, (references-mean)/std)
    return stats, zero


class Crops(Dataset):
    """Each item contains two separate eight-frame targets with recorded history."""

    def __init__(self, tracks, stats, split, *, overfit=False):
        self.stats = stats
        self.crops = []
        for t in tracks:
            if t.split != split:
                continue
            for start in range(FRAMES, len(t.motion)-2*FRAMES+1, 4 if split == "train" else 16):
                if t.valid[start:start+2*FRAMES].any():
                    self.crops.append((t, start))
        if overfit:
            self.crops = [(t, start) for t, start in self.crops if t is tracks[0] and start in (32, 96, 160, 224)]
        if not self.crops:
            raise ValueError(f"No supervised crops in {split}")

    def __len__(self):
        return len(self.crops)

    def __getitem__(self, index):
        t, start = self.crops[index]
        parts = []
        motion = (t.motion.masked_fill(~t.valid, 0)-self.stats["mean"])/self.stats["std"]
        for a in (start, start+FRAMES):
            history, target = slice(a-FRAMES, a), slice(a, a+FRAMES)
            half = a//2
            parts.append((motion[target], t.valid[target], t.speech[half:half+4], motion[history],
                          t.labels[history], t.persona, t.styles[half], t.labels[target]))
        return tuple(torch.stack(both) for both in zip(*parts))
