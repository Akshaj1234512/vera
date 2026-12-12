"""Select reproducible, participant-disjoint pairs from the UniLS-Talk release."""

from pathlib import Path
import json
import re


DATASET = "xg-chu/UniLSTalkDataset"
REVISION = "87ca0ed6899bc601d05ccdea4a956708cf5ac2c1"
FPS = 25
SPLITS = ("train", "val", "test")
RECORD = re.compile(r"(V\d+_S\d+_I\d+)_(P\d+)[A-Z]*_(\d+)_(\d+)")


def record_info(key):
    match = RECORD.fullmatch(key)
    if not match:
        raise ValueError(f"Invalid UniLS-Talk participant key: {key!r}")
    conversation, speaker, start, end = match.groups()
    return conversation, speaker, int(start), int(end)


def pair_info(sample):
    first, second = sample["records"]
    left, right = record_info(first), record_info(second)
    conversation, _, start, end = left
    if (conversation, start, end) != (right[0], right[2], right[3]) or left[1] == right[1]:
        raise ValueError(f"Pair does not share one conversation and window: {sample['id']}")
    if sample["id"] != f"{conversation}_P####_start_{start:04d}" or sample["frames"] != (end - start) * FPS or end <= start:
        raise ValueError(f"Pair index and window disagree: {sample['id']}")
    return conversation, {left[1], right[1]}, start


def check_samples(samples):
    owners = {"conversation": {}, "speaker": {}}
    seen = set()
    for sample in samples:
        split, sample_id = sample["split"], sample["id"]
        if split not in SPLITS or sample_id in seen:
            raise ValueError(f"Invalid split or duplicate pair: {sample_id}")
        seen.add(sample_id)
        conversation, speakers, _ = pair_info(sample)
        for kind, keys in (("conversation", (conversation,)), ("speaker", speakers)):
            for key in keys:
                if owners[kind].setdefault(key, split) != split:
                    raise ValueError(f"{kind} {key} is in more than one split")


def load_manifest(path: Path):
    manifest = json.loads(path.read_text())
    if (manifest["dataset"], manifest["revision"]) != (DATASET, REVISION):
        raise ValueError("Manifest does not reference the pinned UniLS-Talk release")
    check_samples(manifest["samples"])
    return manifest["samples"]


def select_samples(index, quotas, previous=()):
    """Prefer complete 16-second windows and reserve all published evaluation IDs from training."""
    split_speakers = {
        split: {record_info(key)[1] for records in index[split].values() for key in records[:2]}
        for split in SPLITS
    }
    split_conversations = {
        split: {record_info(records[0])[0] for records in index[split].values()}
        for split in SPLITS
    }
    samples = list(previous)
    check_samples(samples)
    used_speakers, used_conversations = set(), set()
    eval_speakers = split_speakers["val"] | split_speakers["test"]
    eval_conversations = split_conversations["val"] | split_conversations["test"]
    for sample in samples:
        conversation, speakers, _ = pair_info(sample)
        split, sample_id = sample["split"], sample["id"]
        if index[split].get(sample_id) != [*sample["records"], sample["frames"]]:
            raise ValueError(f"Frozen pair {sample_id} does not match the pinned index for {split}")
        if split == "train" and (speakers & eval_speakers or conversation in eval_conversations):
            raise ValueError(f"Frozen training pair {sample_id} uses an upstream evaluation ID")
        used_conversations.add(conversation)
        used_speakers.update(speakers)

    for split in SPLITS:
        count = sum(sample["split"] == split for sample in samples)
        if count > quotas[split]:
            raise ValueError(f"Requested fewer {split} pairs than are already frozen")
        reserved_speakers = eval_speakers if split == "train" else set()
        reserved_conversations = eval_conversations if split == "train" else set()
        for sample_id, (left, right, frames) in sorted(index[split].items()):
            if count == quotas[split]:
                break
            if frames != 16 * FPS:
                continue
            sample = dict(id=sample_id, split=split, records=[left, right], frames=frames)
            try:
                conversation, speakers, _ = pair_info(sample)
            except ValueError:
                continue
            if conversation in used_conversations or conversation in reserved_conversations:
                continue
            if speakers & (used_speakers | reserved_speakers):
                continue
            samples.append(sample)
            used_conversations.add(conversation)
            used_speakers.update(speakers)
            count += 1
        if count != quotas[split]:
            raise ValueError(f"Only found {count} eligible {split} pairs")
    check_samples(samples)
    return samples
