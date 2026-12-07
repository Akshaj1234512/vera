"""Load Rishabh's G/R trial manifests and attach each trial's streaming source for the fast channels.

Every chunk is stored once per (capability profile, candidate). The "retarget" candidate's robot
motion is the human's own next 500 ms retargeted onto the rig, which is what a frame-rate follower
would track; variant candidates (eye dip, brow flash, damped, jerky) share it through their pair.
"""

import torch

import planner  # noqa: F401  (sets up the import path to Rishabh's code)
from speech_ai.gr_data import load_manifest, split_groups
from speech_ai.gr_train import batch


def with_retarget(trials: list) -> dict[str, torch.Tensor]:
    source = {(t.pair, t.profile): t.robot for t in trials if t.condition == "retarget"}
    missing = [t.id for t in trials if (t.pair, t.profile) not in source]
    if missing:
        raise ValueError(f"{len(missing)} trials have no retarget candidate in their pair, e.g. {missing[0]}")
    data = batch(trials)
    data["retarget_future"] = torch.stack([torch.as_tensor(source[(t.pair, t.profile)]) for t in trials])
    return data


def load(manifest, seed: int | None = None):
    """All trials of a manifest, or its train/validation/test groups when ``seed`` is given
    (the same person-disjoint split gr-train uses with that seed)."""
    labels, trials = load_manifest(manifest)
    if seed is None:
        return labels, trials
    return labels, split_groups(trials, seed)


def evaluation_rows(trials: list) -> list:
    """The rows gr-score's intent table uses: intent-labeled retarget candidates."""
    return [t for t in trials if t.intent >= 0 and t.condition in (None, "retarget")]
