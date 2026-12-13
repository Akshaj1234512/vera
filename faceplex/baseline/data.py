"""Load Phase 4.5-approved motion and frozen PersonaPlex features."""

from dataclasses import dataclass
import json

import numpy as np
import torch
from torch.utils.data import Dataset

from ..data_quality.prepare import SCHEMA, masks
from ..real_motion.manifest import load_manifest
from ..speech_features.extract import DATA, PILOT, cached, digest, read_sample


PILOT_INDEX = DATA / "phase45/pilot/pilot.json"
TRAIN_IDS = (
    "V00_S0030_I00000128_P####_start_0224",
    "V00_S0033_I00000135_P####_start_0160",
)


@dataclass
class Pair:
    id: str
    split: str
    records: list[str]
    audio: np.ndarray
    features: torch.Tensor
    motion: torch.Tensor
    valid: torch.Tensor


def load_pairs(index_path, prepared, features, split):
    index = json.loads(index_path.read_text())
    if (index["schema"] != SCHEMA or index["lip_sync_supervision"] != "blocked"
            or index["source_manifest_sha256"] != digest(PILOT)):
        raise ValueError("Expected the frozen Phase 4.5 masked pilot")
    frozen = load_manifest(PILOT)
    rows = {row["id"]: row for row in index["samples"]}
    if len(rows) != len(index["samples"]) or set(rows) != {item["id"] for item in frozen}:
        raise ValueError("Phase 4.5 index differs from the frozen pilot")
    pairs = []
    for item in frozen:
        if item["split"] != split or (split == "train" and item["id"] not in TRAIN_IDS):
            continue
        row = rows[item["id"]]
        source = prepared / row["source"]
        feature = features / row["features"]
        mask_path = index_path.parent / row["mask"]
        for key, path in (("source", source), ("features", feature), ("mask", mask_path)):
            if digest(path) != row[f"{key}_sha256"]:
                raise ValueError(f"Unexpected {key} hash for {item['id']}")
        sample = read_sample(source, item)
        identity, tensors, _ = cached(feature)
        expected_source = (item["id"], split, item["records"], row["source_sha256"])
        if (tuple(identity["source"][key] for key in ("id", "split", "records", "sha256")) != expected_source
                or row["split"] != split or row["records"] != item["records"]
                or identity["data_quality"] != row["data_quality"]
                or any(identity.get(key) != value for key, value in index["model"].items())):
            raise ValueError(f"Wrong split, role, model or source for {item['id']}")

        with np.load(mask_path, allow_pickle=False) as archive:
            valid = archive["motion_valid"]
        expected, _ = masks(item, sample["speaking"])
        if valid.dtype != bool or not np.array_equal(valid, expected["motion_valid"]):
            raise ValueError(f"Mask does not match the verified policy for {item['id']}")
        # The cache supplies the ordering as well as an explicit final-frame padding mask.
        frames = tensors["motion_index"]
        motion = torch.from_numpy(sample["motion"])[:, frames, :]
        valid = torch.from_numpy(valid)[:, frames, :] & tensors["motion_valid"][None, ..., None]
        pairs.append(Pair(item["id"], split, item["records"], sample["audio"],
                          tensors["hidden"].float(), motion, valid))
    if not pairs:
        raise ValueError(f"No approved pairs in the {split} split")
    return pairs


class MotionDataset(Dataset):
    """Each item is one role's feature and its two motion targets on the cache clock."""

    def __init__(self, pairs):
        self.features = torch.cat([p.features.flatten(0, 1) for p in pairs])
        self.motion = torch.cat([p.motion.flatten(0, 1) for p in pairs])
        self.valid = torch.cat([p.valid.flatten(0, 1) for p in pairs])
        keep = self.valid.any(dim=(1, 2))
        self.features, self.motion, self.valid = self.features[keep], self.motion[keep], self.valid[keep]
        if not len(self.features):
            raise ValueError("Dataset has no valid motion supervision")

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        return self.features[index], self.motion[index], self.valid[index]
