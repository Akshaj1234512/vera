"""Trace original media and native FLAME timing without changing source timestamps."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from .check_sync import ANCHORS, WINDOWS, reference_points
from .pose_preview import read_pair
from ..real_motion.verify_source import correlate


ROOT = Path("data/faceplex/phase2")
FOLLOWUP = ROOT / "verification/follow-up"
PREPARED = ROOT / "prepared/val/V00_S1304_I00001187_P####_start_0032.npz"
OUTPUT = Path("data/faceplex/phase3/verification")
# Source-only, manually inspected frames from the problematic P0320A window.
# Ambiguous frames were skipped. These are a diagnostic check, not a benchmark.
MANUAL_APERTURE = ((45., "open"), (45 + 4/30, "open"), (45 + 16/30, "closed"),
                   (45 + 24/30, "nearly closed"), (45 + 44/30, "narrow"))


def mouth_signals(points):
    corners = points[:, 54] - points[:, 48]
    width = np.linalg.norm(corners, axis=1)
    normal = np.column_stack((-corners[:, 1], corners[:, 0])) / width[:, None]
    anchor_width = np.linalg.norm(points[:, 45] - points[:, 36], axis=1)
    def gap(lower, upper):
        difference = points[:, lower].mean(axis=1) - points[:, upper].mean(axis=1)
        return np.sum(difference * normal, axis=1) / width
    inner = gap([65, 66, 67], [61, 62, 63])
    return {"inner_gap": np.maximum(inner, 0), "signed_inner_gap": inner,
            "outer_gap": gap([56, 57, 58], [50, 51, 52]), "width_over_face": width / anchor_width}


def paired_correlation(a, b):
    if min(a.std(), b.std()) < 1e-10:
        return np.nan
    return np.corrcoef(a, b)[0, 1]


def summarize(time, fitted, time_reference, reference):
    shifts = np.linspace(-.4, .4, 21)
    aligned = np.stack([np.interp(time + delay, time_reference, reference) for delay in shifts])
    scores = np.array([paired_correlation(fitted, row) for row in aligned])
    if not np.isfinite(scores).any():
        return dict(unavailable="constant channel")
    winner = int(np.nanargmax(scores))
    rng = np.random.default_rng(48)
    n = len(time)
    blocks = 8  # 320 ms at 25 Hz, preserve short-range serial dependence.
    count = int(np.ceil(n / blocks))
    resamples = rng.integers(0, n - blocks + 1, size=(200, count, 1)) + np.arange(blocks)
    resamples = resamples.reshape(200, -1)[:, :n]
    rs, lags = [], []
    for subset in resamples:
        values = np.array([paired_correlation(fitted[subset], row[subset]) for row in aligned])
        if np.isfinite(values).any():
            rs.append(values[10])
            lags.append(1000 * shifts[np.nanargmax(values)])
    return dict(r0=float(scores[10]), best_r=float(scores[winner]), best_ms=float(1000 * shifts[winner]),
                r0_block_resample_95=np.nanpercentile(rs, [2.5, 97.5]).tolist(),
                best_lag_ms_block_resample_95=np.percentile(lags, [2.5, 97.5]).tolist())


def source_aac(source_dir, original_audio):
    tests = (("P0120A", 0, 35), ("P0120A", 0, 44), ("P0320A", 1, 37), ("P0320A", 1, 45))
    results = []
    for name, track, start in tests:
        file = source_dir / f"{name}-sparse.mp4"
        p = subprocess.run(["ffmpeg", "-v", "fatal", "-ss", str(start), "-i", str(file), "-map", "0:a:0",
                            "-t", "1.5", "-ar", "16000", "-ac", "1", "-f", "f32le", "pipe:1"],
                           check=True, stdout=subprocess.PIPE)
        expected = (start - 32) * 16000 + 4000
        mode = original_audio[track, expected:expected + 16000]
        offset, score = correlate(mode, np.frombuffer(p.stdout, dtype="<f4"))
        assert len(p.stdout) == 24000 * 4 and score > .99
        results.append(dict(key=name, start=start, offset_samples=int(offset - 4000), correlation=score))
    return results


def measure_window(time, points, source_time, human):
    xy = np.column_stack([np.interp(time, source_time, a) for a in
                          human[:, :, :2].reshape(len(human), -1).T]).reshape(-1, 68, 2)
    centered = points - points[:, ANCHORS].mean(axis=1, keepdims=True)
    ref_centers = xy[:, ANCHORS].mean(axis=1, keepdims=True)
    b = xy - ref_centers
    camera = np.linalg.lstsq(centered[:, ANCHORS].reshape(-1, 3), b[:, ANCHORS].reshape(-1, 2), rcond=None)[0]
    projected = centered @ camera + ref_centers
    frontal = points[:, :, :2] * [1., -1.]
    f = frontal - frontal[:, ANCHORS].mean(axis=1, keepdims=True)
    fa, ba = f[:, ANCHORS], b[:, ANCHORS]
    u, s, vt = np.linalg.svd(fa.transpose(0, 2, 1) @ ba)
    similarity = f @ (u @ vt) * (s.sum(axis=1) / (fa**2).sum(axis=(1, 2)))[:, None, None] + ref_centers
    human_signals = mouth_signals(human[..., :2])
    comparisons = {}
    for name, pixel in (("fitted", projected), ("frontal", frontal), ("similarity", similarity)):
        signals = mouth_signals(pixel)
        checks = {key: summarize(time, value, source_time, human_signals[key]) for key, value in signals.items()}
        checks["lip_velocity"] = summarize(time[1:], np.diff(signals["signed_inner_gap"]) * 25,
                                            source_time[1:], np.diff(human_signals["signed_inner_gap"]) * 30)
        comparisons[name] = checks
    return comparisons, mouth_signals(projected), human_signals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-output", type=Path, default=OUTPUT / "integration-val")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    motion, audio, _ = read_pair(PREPARED)
    with np.load(PREPARED, allow_pickle=False) as source:
        activity = source["speaking"]
        src_time = source["motion_time_s"] + source["source_start_s"]
    summary, curves, visual_checks = [], [], []
    for track, key, lo, hi in WINDOWS:
        with np.load(args.model_output / f"flame-{'ab'[track]}.npz", allow_pickle=False) as file:
            points = file["landmarks"]
            assert len(points) == len(src_time) == len(motion[track]) and int(file["fps"]) == 25
        roi = (src_time >= lo) & (src_time < hi)
        ref_time, human = reference_points(key, lo - .2, hi + .2)
        cameras, fit, real = measure_window(src_time[roi], points[roi], ref_time, human)
        own = activity[track, roi]
        levels = np.sqrt(np.mean(audio[track].reshape(-1, 640).astype(float)**2, axis=1))[roi]
        human_inner = np.interp(src_time[roi], ref_time, real["inner_gap"])
        r = paired_correlation(levels, human_inner)
        summary.append(dict(key=key, start=lo, end=hi, frames=int(roi.sum()), own_vad_frames=int(own.sum()),
                            partner_vad_frames=int(activity[1-track, roi].sum()),
                            human_aperture_to_audio_r=float(r), cameras=cameras))
        curves.append((src_time[roi], fit, ref_time, real, levels, own))
        if key == "P0320A" and lo == 45:
            for t, label in MANUAL_APERTURE:
                visual_checks.append(dict(source_time_s=t, visual_aperture=label,
                                          meta_gap=float(np.interp(t, ref_time, real["inner_gap"])),
                                          flame_gap=float(np.interp(t, src_time[roi], fit["inner_gap"]))))
    result = dict(source_aac=source_aac(FOLLOWUP, audio), windows=summary, negative_visual_checks=visual_checks)
    (args.output / "sync.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(4, 2, figsize=(12, 11), layout="constrained")
    for i, (time, fit, reference_t, real, level, active) in enumerate(curves):
        for j, key in enumerate(("inner_gap", "width_over_face")):
            axis = axes[i, j]
            axis.plot(time, np.interp(time, reference_t, real[key]), label="Original")
            axis.plot(time, fit[key], label="FLAME")
            axis.set(xlabel="Original media time (s)",
                     title=f"{summary[i]['key']} · {'Relative inner aperture' if j == 0 else 'Relative mouth width'}")
            for t in time[active]:
                axis.axvspan(t, t + .04, alpha=.04, color="green", linewidth=0)
        audio_axis = axes[i, 0].twinx()
        audio_axis.fill_between(time, level, color="grey", alpha=.18)
        audio_axis.set_ylabel("Audio RMS")
    axes[0, 0].legend()
    fig.savefig(args.output / "sync-metrics.png", dpi=130)
    for item in summary:
        print(item["key"], item["start"], item["own_vad_frames"], item["human_aperture_to_audio_r"],
              item["cameras"]["fitted"]["inner_gap"], flush=True)


if __name__ == "__main__":
    main()
