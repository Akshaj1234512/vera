"""Fetch a small UniLS-Talk manifest and prepare aligned 108-channel conversations."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import BadZipFile

import numpy as np

from .lmdb_range import RangeLMDB
from .manifest import DATASET, FPS, REVISION, SPLITS, check_samples, load_manifest, pair_info, select_samples


AUDIO_RATE = 16000
SAMPLES_PER_FRAME = AUDIO_RATE // FPS
BASE_URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/SeamlessInteractionTalk"
LMDB_SIZE = 129_722_454_016
INDEX_FILE = "seamless_interaction_pairs.json"
INDEX_SIZE = 11_786_520
INDEX_SHA256 = "3031386daf0fe172b026afbd51d8dedfad0d523d1433df7400689bc18e942426"
MOTION_COLUMNS = [*range(104), 106, 107, 109, 110]
CHANNELS = ([f"expression_{i:03}" for i in range(100)]
            + ["head_rotvec_x", "head_rotvec_y", "head_rotvec_z", "jaw_rotvec_x",
               "eye_left_rotvec_x", "eye_left_rotvec_y", "eye_right_rotvec_x", "eye_right_rotvec_y"])


def load_index(root: Path):
    path = root / "raw" / INDEX_FILE
    if path.is_file():
        payload = path.read_bytes()
    else:
        with urlopen(f"{BASE_URL}/{INDEX_FILE}?download=true", timeout=30) as response:
            payload = response.read(INDEX_SIZE + 1)
    if len(payload) != INDEX_SIZE or sha256(payload).hexdigest() != INDEX_SHA256:
        raise ValueError("Pair index does not match the pinned release")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    return json.loads(payload)


def fetch(samples, root: Path, max_mib: int):
    check_samples(samples)
    folder = root / "raw" / "records"
    folder.mkdir(parents=True, exist_ok=True)
    keys = dict.fromkeys(key for sample in samples for key in sample["records"])
    pending = [key for key in keys if not (folder / f"{key}.npz").exists()]
    if not pending:
        print(f"All {len(keys)} requested records are cached")
        return
    source = RangeLMDB(f"{BASE_URL}/data_lmdb/data.mdb", LMDB_SIZE, max_mib * 2**20)
    for key in pending:
        payload = source.get(key)
        with NamedTemporaryFile(dir=folder, delete=False) as temporary:
            temporary.write(payload)
        Path(temporary.name).replace(folder / f"{key}.npz")
        print(f"{key}: {len(payload):,} bytes", flush=True)
    print(f"Fetched {len(pending)} records for {len(samples)} pairs, using {source.transferred:,} LMDB range bytes")


def load_record(path: Path):
    try:
        with path.open("rb") as file, np.load(file, allow_pickle=False) as record:
            motion = record["motioncode"]
            audio = record["audio"]
            mask = record["speech_mask"]
            expected_rates = {"motion_fps": FPS, "fps": FPS, "audio_rate": AUDIO_RATE,
                              "audio_sample_rate": AUDIO_RATE, "sample_rate": AUDIO_RATE}
            for field, expected in expected_rates.items():
                if field in record:
                    value = record[field]
                    if value.ndim != 0 or value.dtype.kind not in "iuf" or value.item() != expected:
                        raise ValueError(f"incompatible {field}, expected {expected}")
    except (OSError, ValueError, TypeError, KeyError, BadZipFile, EOFError) as exc:
        raise ValueError(f"Cannot use raw record {path}: {exc}") from exc
    if motion.ndim != 2 or motion.shape[1] != 112 or audio.ndim != 1 or mask.ndim != 1:
        raise ValueError(f"Unexpected motion, audio, or speech-mask shape in {path}")
    if not (motion.dtype.kind in "iuf" and audio.dtype.kind in "iuf" and mask.dtype.kind in "biuf"):
        raise ValueError(f"Unexpected motion, audio, or speech-mask dtype in {path}")
    if not (np.isfinite(motion).all() and np.isfinite(audio).all() and np.isin(mask, (0, 1)).all()
            and np.max(np.abs(motion.astype(np.float64)), initial=0) <= np.finfo(np.float32).max
            and np.all((audio >= -1) & (audio <= 1))):
        raise ValueError(f"Unusable motion, audio, or speech-mask values in {path}")
    return motion, audio, mask


def prepare(samples, root: Path):
    check_samples(samples)
    for sample in samples:
        _, _, start = pair_info(sample)
        raw = root / "raw" / "records"
        records = [load_record(raw / f"{key}.npz") for key in sample["records"]]
        source_lengths = np.array([[len(field) for field in record] for record in records])
        frames = sample["frames"]
        audio_samples = frames * SAMPLES_PER_FRAME
        expected = [frames, audio_samples, frames]
        if not np.all(source_lengths == expected):
            raise ValueError(f"{sample['id']}: expected motion/audio/mask lengths {expected} for both speakers, "
                             f"got {source_lengths.tolist()}")
        motion = np.stack([motion[:, MOTION_COLUMNS] for motion, _, _ in records]).astype(np.float32)
        audio = np.stack([audio for _, audio, _ in records]).astype(np.float32)
        speech = np.stack([mask for _, _, mask in records]).astype(bool)
        folder = root / "prepared" / sample["split"]
        folder.mkdir(parents=True, exist_ok=True)
        destination = folder / f"{sample['id']}.npz"
        with NamedTemporaryFile(dir=folder, delete=False) as temporary:
            staged = Path(temporary.name)
        try:
            with staged.open("wb") as file:
                np.savez_compressed(file, motion=motion, audio=audio, speaking=speech, channels=CHANNELS,
                                    motion_time_s=np.arange(frames, dtype=np.float64) / FPS, motion_fps=FPS,
                                    audio_rate=AUDIO_RATE, source_start_s=start, source_lengths=source_lengths,
                                    indexed_frames=sample["frames"], record_keys=sample["records"], split=sample["split"])
            staged.replace(destination)
        finally:
            staged.unlink(missing_ok=True)
        print(f"{destination} | {frames} frames, {frames / FPS:g} s, {audio_samples} samples per speaker")


def inspect(paths):
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            motion, audio, speaking = data["motion"], data["audio"], data["speaking"]
            frames = motion.shape[1]
            only = [int((speaking[i] & ~speaking[1 - i]).sum()) for i in range(2)]
            overlap = int((speaking[0] & speaking[1]).sum())
            print(f"{path.name}: {motion.shape} motion @ {int(data['motion_fps'])} Hz, "
                  f"{audio.shape} audio @ {int(data['audio_rate'])} Hz, {frames / FPS:g} s; "
                  f"single-speaker seconds A={only[0] / FPS:g}, B={only[1] / FPS:g}; "
                  f"overlap={overlap / FPS:g}; source start={int(data['source_start_s'])} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/faceplex/phase2"))
    sub = parser.add_subparsers(dest="command", required=True)
    select = sub.add_parser("select", help="write a manifest using the pinned upstream pair index")
    select.add_argument("output", type=Path)
    select.add_argument("--extend", type=Path, help="preserve an existing manifest's pairs")
    for split, default in zip(SPLITS, (3, 1, 2)):
        select.add_argument(f"--{split}", type=int, default=default)
    for action in ("fetch", "prepare"):
        command = sub.add_parser(action)
        command.add_argument("--manifest", type=Path, default=Path(__file__).with_name("pilot.json"))
        if action == "fetch":
            command.add_argument("--max-mib", type=int, default=64)
    report = sub.add_parser("inspect")
    report.add_argument("paths", type=Path, nargs="*")
    args = parser.parse_args()

    if args.command == "select":
        quotas = {split: getattr(args, split) for split in SPLITS}
        if any(value < 0 for value in quotas.values()) or not sum(quotas.values()):
            parser.error("split counts must be nonnegative and select at least one pair")
        prior = load_manifest(args.extend) if args.extend else []
        samples = select_samples(load_index(args.root), quotas, prior)
        with args.output.open("x") as file:
            json.dump(dict(dataset=DATASET, revision=REVISION, samples=samples), file, indent=2)
            file.write("\n")
    elif args.command == "inspect":
        paths = args.paths or sorted((args.root / "prepared").glob("*/*.npz"))
        if not paths:
            parser.error("No prepared conversations found")
        inspect(paths)
    elif args.command == "fetch":
        if args.max_mib <= 0:
            parser.error("--max-mib must be positive")
        fetch(load_manifest(args.manifest), args.root, args.max_mib)
    else:
        prepare(load_manifest(args.manifest), args.root)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(str(exc)) from None
