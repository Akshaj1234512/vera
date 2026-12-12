"""Numerically verify the Phase 2 pilot, with an optional bounded fresh-source run."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from .manifest import DATASET, REVISION, SPLITS, load_manifest, record_info, select_samples
from .prepare import load_index


MANIFEST = Path(__file__).with_name("pilot.json")
GROUPS = {"expression": slice(0, 100), "head": slice(100, 103), "jaw": slice(103, 104), "eyes": slice(104, 108)}


def correlation(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 1 and a.std() > 0 and b.std() > 0 else None


def track_stats(x, audio, own, partner):
    delta = np.diff(x, axis=0)
    rms = np.sqrt(np.mean(audio.reshape(-1, 640).astype(float) ** 2, axis=1))
    level = 20 * np.log10(np.maximum(rms, 1e-8))
    listening = partner & ~own
    jaw = x[:, 103]
    cross = []
    for lag in range(-10, 11):
        # Positive lag means the jaw follows the audio. No circular shift at clip edges.
        a = level[max(0, -lag):len(level) - max(0, lag)]
        b = jaw[max(0, lag):len(level) - max(0, -lag)]
        cross.append(correlation(a, b))
    candidates = [(corr, (i - 10) * 40) for i, corr in enumerate(cross) if corr is not None]
    best, lag = max(candidates, default=(None, None))
    head_delta = np.linalg.norm(delta[:, 100:103], axis=1)
    eye_delta = np.linalg.norm(delta[:, 104:108], axis=1)
    return dict(speaking_frames=int(own.sum()), listening_frames=int(listening.sum()),
                no_speech_frames=int((~own & ~partner).sum()), overlap_frames=int((own & partner).sum()),
                mask_transitions=int(np.count_nonzero(np.diff(own))),
                jaw_audio_r=correlation(jaw, level), jaw_partner_audio_r=None,
                jaw_mask_r=correlation(jaw, own), audio_mask_r=correlation(level, own),
                best_jaw_audio_lag_ms=lag, best_jaw_audio_r=best,
                jaw_median_speaking=float(np.median(jaw[own])) if own.any() else None,
                jaw_median_listening=float(np.median(jaw[listening])) if listening.any() else None,
                maximum_head_step_rad=float(head_delta.max()), maximum_eye_step_rad=float(eye_delta.max()),
                maximum_jaw_step_rad=float(np.max(np.abs(delta[:, 103]))),
                maximum_expression_rms_step=float(np.sqrt(np.mean(delta[:, :100] ** 2, axis=1)).max()),
                peak=float(np.max(np.abs(audio))), rms=float(np.sqrt(np.mean(audio.astype(float) ** 2))),
                exact_zero_audio_fraction=float(np.mean(audio == 0)), clipped_samples=int(np.sum(np.abs(audio) >= 1)),
                repeated_adjacent_frames=int(np.sum(np.all(delta == 0, axis=1))),
                duplicate_frames=int(len(x) - len(np.unique(x, axis=0))),
                inactive_channels=np.flatnonzero(np.ptp(x, axis=0) == 0).tolist())


def read_pair(root, sample):
    path = root / "prepared" / sample["split"] / (sample["id"] + ".npz")
    with np.load(path, allow_pickle=False) as archive:
        data = {k: archive[k] for k in archive.files}
    keys = sample["records"]
    raw_paths = [root / "raw" / "records" / (k + ".npz") for k in keys]
    records = []
    for raw in raw_paths:
        with np.load(raw, allow_pickle=False) as archive:
            records.append({k: archive[k] for k in archive.files})
    return path, data, raw_paths, records


def profile(root, samples):
    rows, motion_all = [], []
    seen = {key: set() for key in ("records", "pairs", "motion_tracks", "waveforms")}
    totals = Counter()
    for sample in samples:
        path, d, raw_paths, records = read_pair(root, sample)
        keys = sample["records"]
        f = sample["frames"]
        x, a, s, time = (d[k] for k in ("motion", "audio", "speaking", "motion_time_s"))
        # Reference extraction follows the published slices independently of prepare.MOTION_COLUMNS.
        expected = np.stack([np.c_[r["motioncode"][:, :104], r["motioncode"][:, 106:108], r["motioncode"][:, 109:111]]
                             for r in records])
        raw_audio = np.stack([r["audio"] for r in records])
        raw_masks = np.stack([r["speech_mask"] for r in records])
        raw_hashes = {sha256(p.read_bytes()).hexdigest() for p in raw_paths}
        payload = sha256(x.tobytes() + a.tobytes() + s.tobytes()).hexdigest()
        stats = [track_stats(x[i], a[i], s[i], s[1 - i]) for i in range(2)]
        for i, statement in enumerate(stats):
            partner_level = 20 * np.log10(np.maximum(np.sqrt(np.mean(a[1 - i].reshape(-1, 640) ** 2, axis=1)), 1e-8))
            statement["jaw_partner_audio_r"] = correlation(x[i, :, 103], partner_level)
        checks = dict(
            raw_schema=all(set(r) == {"shapecode", "motioncode", "audio", "speech_mask"}
                           and r["shapecode"].shape == (1, 300) and r["motioncode"].shape == (f, 112)
                           and r["audio"].shape == (f * 640,) and r["speech_mask"].shape == (f,) for r in records),
            shapes=x.shape == (2, f, 108) and a.shape == (2, f * 640) and s.shape == (2, f) and f > 0,
            finite=all(np.isfinite(v).all() for r in records for v in r.values()) and np.isfinite(x).all() and np.isfinite(a).all(),
            types=x.dtype == a.dtype == np.float32 and s.dtype == np.bool_ and time.dtype == np.float64
                  and all(r["motioncode"].dtype == np.float64 and r["audio"].dtype == np.float16
                          and r["speech_mask"].dtype == np.float64 for r in records),
            metadata=d["record_keys"].tolist() == keys and str(d["split"]) == sample["split"]
                     and int(d["source_start_s"]) == record_info(keys[0])[2] and int(d["indexed_frames"]) == f
                     and np.array_equal(d["source_lengths"], [[f, f * 640, f]] * 2) and len(set(d["channels"])) == 108,
            exact_motion=np.array_equal(x, expected.astype(np.float32)),
            exact_audio=np.array_equal(a, raw_audio), exact_masks=np.array_equal(s, raw_masks),
            timeline=int(d["motion_fps"]) == 25 and int(d["audio_rate"]) == 16000 and len(time) == f
                     and np.array_equal(time, np.arange(f) / 25) and np.allclose(time * 16000, np.arange(f) * 640, atol=1e-10),
            waveform_bounds=all(t["clipped_samples"] == 0 for t in stats),
            unique_frames=all(t["duplicate_frames"] == 0 for t in stats),
            active_channels=all(not t["inactive_channels"] for t in stats),
        )
        fingerprints = {"records": raw_hashes, "pairs": {payload},
                        "motion_tracks": {sha256(track.tobytes()).hexdigest() for track in x},
                        "waveforms": {sha256(track.tobytes()).hexdigest() for track in a}}
        for name, hashes in fingerprints.items():
            checks[f"unique_{name}"] = len(hashes) == (1 if name == "pairs" else 2) and not hashes & seen[name]
            seen[name].update(hashes)
        checks = {name: bool(ok) for name, ok in checks.items()}
        motion_all.append(x.reshape(-1, 108))
        totals.update({sample["split"]: 1})
        rows.append(dict(id=sample["id"], split=sample["split"], frames=f, max_time_error_s=float(np.max(np.abs(time - np.arange(f) / 25))),
                         max_audio_error=float(np.max(np.abs(a - raw_audio))),
                         max_motion_quantization=float(np.max(np.abs(x - expected))), checks=checks,
                         bytes=path.stat().st_size, tracks=stats))
    flat = np.concatenate(motion_all)
    groups = {name: dict(min=float(flat[:, sl].min()), max=float(flat[:, sl].max()),
                         percentiles=np.percentile(flat[:, sl], [1, 5, 50, 95, 99]).tolist()) for name, sl in GROUPS.items()}
    checks = {name: dict(passed=sum(bool(row["checks"][name]) for row in rows),
                         failed=sum(not row["checks"][name] for row in rows)) for name in rows[0]["checks"]}
    return dict(splits=dict(totals), groups=groups, tracks=rows, per_pair_checks=checks)


def run_cli(root, action, manifest):
    subprocess.run([sys.executable, "-m", "faceplex.real_motion.prepare", "--root", str(root), action, "--manifest", str(manifest)], check=True)


def checksums(paths):
    return {path.name: sha256(path.read_bytes()).hexdigest() for path in paths}


def published_overlaps(index):
    sets = {}
    for split in SPLITS:
        identities = [record_info(k) for keys in index[split].values() for k in keys[:2]]
        sets[split] = ({c for c, _, _, _ in identities}, {s for _, s, _, _ in identities})
    return {f"{a}-{b}": dict(conversations=len(sets[a][0] & sets[b][0]), participant_ids=len(sets[a][1] & sets[b][1]))
            for a, b in combinations(SPLITS, 2)}


def fresh_run(root, samples, expanded, output):
    with TemporaryDirectory(prefix="fresh-", dir=output) as temporary:
        scratch = Path(temporary)
        manifest = scratch / "manifest.json"
        manifest.write_text(json.dumps(dict(dataset=DATASET, revision=REVISION, samples=expanded)))
        run_cli(scratch, "fetch", manifest)
        fetched = checksums((scratch / "raw/records").glob("*.npz"))
        existing = checksums(root / "raw/records" / f"{key}.npz" for sample in samples for key in sample["records"])
        assert all(fetched[k] == value for k, value in existing.items())
        run_cli(scratch, "prepare", manifest)
        report = profile(scratch, expanded)
        first = checksums((scratch / "prepared").glob("*/*.npz"))
        run_cli(scratch, "prepare", manifest)
        assert checksums((scratch / "prepared").glob("*/*.npz")) == first
        assert checksums((scratch / "raw/records").glob("*.npz")) == fetched
        old_prepared = checksums(root / "prepared" / sample["split"] / f"{sample['id']}.npz" for sample in samples)
        assert all(first[k] == digest for k, digest in old_prepared.items())
        fresh = next(row for row in expanded if row not in samples)
        path = scratch / "prepared" / fresh["split"] / (fresh["id"] + ".npz")
        from .plots import plot
        plot(path, output / "fresh-sample.png")
        return dict(fresh=fresh, raw_refetched=len(fetched), identical_pilot_processed=len(old_prepared),
                    repeated_outputs=len(first), full_profile=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/faceplex/phase2"))
    parser.add_argument("--output", type=Path, default=Path("data/faceplex/phase2/verification"))
    parser.add_argument("--fresh", action="store_true", help="refetch the six pairs plus one new pair to a temporary directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    samples = load_manifest(MANIFEST)
    index = load_index(args.root)
    quotas = {"train": 3, "val": 1, "test": 2}
    assert select_samples(index, quotas) == samples
    expanded = select_samples(index, {**quotas, "train": 4}, samples)
    assert all(row in expanded for row in samples) and len(expanded) == 7
    report = profile(args.root, samples)
    report["published_split_overlap"] = published_overlaps(index)
    report["selection_reproduced"] = True
    report["frozen_eval_unchanged_after_expansion"] = True
    if args.fresh:
        report["fresh_run"] = fresh_run(args.root, samples, expanded, args.output)
    (args.output / "pilot-metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["per_pair_checks"], indent=2))
    print(f"Wrote {args.output / 'pilot-metrics.json'}")
    audited = [report]
    if args.fresh:
        audited.append(report["fresh_run"]["full_profile"])
    if any(counts["failed"] for run in audited for counts in run["per_pair_checks"].values()):
        raise SystemExit("One or more Phase 2 integrity checks failed")


if __name__ == "__main__":
    main()
