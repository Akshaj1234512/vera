"""Build a conservative Phase 4.5 supervision manifest over the verified Phase 2/4 pilot."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from ..real_motion.manifest import DATASET, FPS, REVISION, load_manifest, record_info
from ..speech_features.extract import (
    CODE_REVISION, DATA, MIMI_SHA256, MODEL_REPO, MODEL_REVISION, MODEL_SHA256, PILOT,
    ROLES, cached, digest, flags, read_sample,
)


SCHEMA = "phase45-weak-motion-v1"
HEAD = slice(100, 103)
GAZE = slice(104, 108)
# Ranges are half-open and use the original 25 Hz timeline of the indexed clip.
EXCLUSIONS = {
    "V00_S1320_I00000211_P1125_0080_0096": [("gaze", 366, 374, "gaze jump and missed blink")],
    "V00_S1304_I00001187_P0320A_0032_0048": [("head", 200, 202, "largest head step in the pilot")],
}


def masks(item, speaking):
    """Keep weak fitted head/gaze targets and released turn labels on explicit masks."""
    motion = np.zeros((*speaking.shape, 108), dtype=bool)
    turn_valid = np.ones_like(speaking, dtype=bool)
    if flags(item).get("quiet_pair"):
        turn_valid[:] = False
    else:
        motion[..., HEAD] = True
        motion[..., GAZE] = True

    exclusions = []
    for role, record in enumerate(item["records"]):
        for group, first, stop, reason in EXCLUSIONS.get(record, ()):
            motion[role, first:stop, HEAD if group == "head" else GAZE] = False
            exclusions.append(dict(record=record, group=group, first=first, stop=stop, reason=reason))
    return dict(motion_valid=motion, turn_valid=turn_valid, speaking=speaking,
                listening=~speaking & speaking[::-1], overlap=speaking & speaking[::-1]), exclusions


def save_atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        pending = Path(temp.name)
        try:
            writer(temp)
            temp.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def build(prepared, features, out, manifest):
    if out.resolve() in (prepared.resolve(), features.resolve()):
        raise ValueError("Write Phase 4.5 masks to a separate output directory")
    rows = []
    for item in load_manifest(manifest):
        root = Path(item["split"]) / item["id"]
        motion_relative = root.with_suffix(".npz")
        feature_relative = root.with_suffix(".safetensors")
        source, cache = prepared / motion_relative, features / feature_relative
        sample = read_sample(source, item)
        identity, tensors, _ = cached(cache)
        source_sha = digest(source)
        data_quality = flags(item)
        expected_source = dict(
            dataset=DATASET, dataset_revision=REVISION, path=motion_relative.as_posix(), sha256=source_sha,
            id=item["id"], split=item["split"], records=item["records"], frames=item["frames"],
            participants=[record_info(record)[1] for record in item["records"]],
            conversation=sample["conversation"], source_start_s=sample["start"],
            reaction_labels=sample["reaction_labels"] is not None,
        )
        expected_model = dict(model=MODEL_REPO, model_revision=MODEL_REVISION, model_sha256=MODEL_SHA256,
                              mimi_sha256=MIMI_SHA256, nvidia_code_revision=CODE_REVISION,
                              motion_fps=FPS, speech_fps=FPS/2, roles=[list(role) for role in ROLES])
        if (identity["source"] != expected_source or identity["data_quality"] != data_quality
                or any(identity.get(key) != val for key, val in expected_model.items())):
            raise ValueError(f"{cache}: provenance, speaker roles, or quality flags differ from the prepared sample")

        arrays, exclusions = masks(item, sample["speaking"])
        mask_file = out / motion_relative
        save_atomic(mask_file, lambda file: np.savez_compressed(file, **arrays))
        valid, turn = arrays["motion_valid"], arrays["turn_valid"]
        rows.append(dict(
            id=item["id"], split=item["split"], seconds=item["frames"]/FPS, frames=item["frames"],
            speech_frames=len(tensors["target_time_s"]), records=item["records"], data_quality=data_quality,
            source=motion_relative.as_posix(), source_sha256=source_sha, features=feature_relative.as_posix(),
            features_sha256=digest(cache), mask=motion_relative.as_posix(), mask_sha256=digest(mask_file),
            exclusions=exclusions, supervision_counts=dict(
                head=int(valid[..., HEAD.start].sum()), gaze=int(valid[..., GAZE.start].sum()),
                jaw=int(valid[..., 103].sum()), expression=int(valid[..., 0].sum()),
                speaking=int((turn & arrays["speaking"]).sum()),
                listening=int((turn & arrays["listening"]).sum()),
                overlap=int((turn & arrays["overlap"]).sum()), turn_valid=int(turn.sum()),
            ),
        ))

    index = dict(schema=SCHEMA, lip_sync_supervision="blocked", motion_quality="weak fitted head/gaze",
                 model=expected_model, source_manifest_sha256=digest(manifest), samples=rows)
    save_atomic(out / "pilot.json", lambda file: file.write((json.dumps(index, indent=2) + "\n").encode()))
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=PILOT)
    parser.add_argument("--prepared", type=Path, default=DATA / "phase2/prepared")
    parser.add_argument("--features", type=Path, default=DATA / "phase4/features")
    parser.add_argument("--out", type=Path, default=DATA / "phase45/pilot")
    args = parser.parse_args()
    result = build(args.prepared, args.features, args.out, args.manifest)
    print(f"{len(result['samples'])} conversations indexed in {args.out / 'pilot.json'}")


if __name__ == "__main__":
    main()
