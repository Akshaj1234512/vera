"""Measure held-out VOCASET source, FLAME fit and same-audio teacher motion."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from ..adaptor.flame import Flame
from .vocaset import BILABIALS, FPS, SOURCE_FPS, VOWELS, clip_path, lip_separation, mouth_region


SHIFTS = (-400, -200, 0, 200, 400)


def closed(gap):
    return (np.abs(gap[..., 0]) <= .5).all(-1) & (np.abs(gap[..., 1]) <= 2).all(-1)


def closest(mask, fps, start, end, anchor):
    time = np.arange(len(mask))/fps
    eligible = np.flatnonzero(mask & (time >= start) & (time <= end))
    if len(eligible):
        return int(eligible[np.argmin(np.abs(time[eligible]-anchor))])
    return None


def release(mask, index, fps):
    end = np.flatnonzero(~mask[index+1:])
    return (index+1+end[0])/fps if len(end) else None


def acoustic_probe(gap, phones):
    use = [(p, a, b) for p, a, b in phones if p in BILABIALS and b-a >= .04]
    rows = {}
    for lag in SHIFTS:
        hit, separation = 0, []
        for _, a, b in use:
            a, b = a+lag/1000, b+lag/1000
            center_times = np.arange(len(gap))/SOURCE_FPS
            phase = (center_times >= a-.05) & (center_times <= b+.03)
            if not np.any(phase):
                continue
            hit += int(closed(gap[phase]).any())
            separation.append(float(np.abs(gap[phase, 1, 0]).min()))
        rows[str(lag)] = dict(events=len(separation), hits=hit, median_center_min_mm=median(separation))
    return rows


def median(x):
    return float(np.median(x)) if len(x) else None


def event_table(row, native60, native25, fit25, teacher=None):
    native = closed(native60)
    paths = {"source25": native25, "fit": fit25}
    if teacher is not None:
        paths["teacher"] = teacher
    counts = {key: Counter() for key in paths}
    events = []
    for phone, begin, end in row["phones"]:
        mid = (begin+end)/2
        if end-begin < .04:
            continue
        if phone in BILABIALS:
            src = closest(native, SOURCE_FPS, begin-.05, end+.03, mid)
            if src is None:
                continue
            when = src/SOURCE_FPS
            source_release = release(native, src, SOURCE_FPS)
            event = dict(phone=phone, type="closure", audio_s=[begin, end], source_contact_s=when,
                         source_release_s=source_release)
            for name, gap in paths.items():
                mask = closed(gap)
                match = closest(mask, FPS, when-.06, when+.06, when)
                event[name] = None if match is None else match/FPS
                counts[name]["closure_hits"] += int(match is not None)
                if match is not None and source_release is not None:
                    lift = release(mask, match, FPS)
                    if lift is not None:
                        event[f"{name}_release_error_ms"] = (lift-source_release)*1000
            events.append(event)
        elif phone in VOWELS:
            idx = round(mid*SOURCE_FPS)
            if idx >= len(native60) or native60[idx, 1, 0] < 3:
                continue
            event = dict(phone=phone, type="opening", audio_s=[begin, end], source_aperture_s=mid)
            idx = round(mid*FPS)
            for name, gap in paths.items():
                hit = idx < len(gap) and gap[idx, 1, 0] >= 3
                counts[name]["open_hits"] += int(hit)
                event[name] = bool(hit)
            events.append(event)
    return {name: dict(count) for name, count in counts.items()}, events


def classify(gap, native, speech):
    pred, original = closed(gap), closed(native)
    return dict(speech_frames=int(speech.sum()), contact_frames=int((pred & speech).sum()),
                false_seals_on_native_open=int((pred & speech & (native[:, 1, 0] >= 3)).sum()),
                excessive_overlap=int(((gap[..., 0] < -.5).any(axis=-1) & speech).sum()),
                native_closed_frames=int((original & speech).sum()),
                center_mae_mm=median(np.abs(gap[speech, 1, 0]-native[speech, 1, 0])),
                aperture_r=float(np.corrcoef(gap[speech, 1, 0], native[speech, 1, 0])[0, 1]))


def jaw_identifiability(flame, identity):
    """Measure how much local jaw displacement is outside the expression span."""
    isolated = np.zeros((2, 108), dtype=np.float32)
    isolated[1, 103] = .001
    basis = flame.model.shapedirs.numpy()[..., 300:]
    neutral, opened = flame.decode(isolated, identity)
    delta = (opened - neutral) / .001
    result = {}
    for name, ids in (("mesh", slice(None)), ("mouth", mouth_region(flame))):
        design = basis[ids].reshape(-1, 100).astype(np.float64)
        jaw = delta[ids].ravel().astype(np.float64)
        expression, *_ = np.linalg.lstsq(design, jaw, rcond=1e-6)
        result[name] = float(np.linalg.norm(jaw-design@expression)/np.linalg.norm(jaw))
    return result


def report(work, variant, split):
    flame = Flame()
    rows, identifiability = [], {}
    for row in json.loads((work/"selection.json").read_text()):
        if row["split"] != split:
            continue
        folder = clip_path(work, row)/variant
        with np.load(folder/"fit.npz", allow_pickle=False) as z:
            native60, native, fitted = (z[k] for k in ("source_lips60", "source_lips", "fitted_lips"))
            t, motion, identity, mouth_rms, mesh_rms = (z[k] for k in ("time", "motion", "identity", "mouth_rms", "mesh_rms"))
            chin = flame.landmarks(z["original"])[:, 8, 1]
        if row["subject"] not in identifiability:
            identifiability[row["subject"]] = jaw_identifiability(flame, identity)
        speech = np.zeros(len(t), dtype=bool)
        for p, a, b in row["phones"]:
            if p not in ("SIL", "<sil>"):
                speech |= (t >= a) & (t < b)
        teacher = None
        teacher_file = clip_path(work, row)/"teacher.npy"
        if teacher_file.is_file():
            # A shared identity makes the measured head-local geometry comparable.
            teacher_motion = np.load(teacher_file, allow_pickle=False)
            if teacher_motion.shape != motion.shape:
                raise ValueError("Unexpected same-audio UniLS clock")
            teacher = lip_separation(flame, flame.decode(teacher_motion, identity, global_pose=False))
        behaviors = {"fit": classify(fitted, native, speech)}
        if teacher is not None:
            behaviors["teacher"] = classify(teacher, native, speech)
        counts, events = event_table(row, native60, native, fitted, teacher)
        details = json.loads((folder/"fit.json").read_text())
        jaw = motion[:, 103]
        result = dict(**details, median_mouth_rms_mm=median(mouth_rms), median_mesh_rms_mm=median(mesh_rms),
                      center_mae_mm=median(np.abs(native[:, 1, 0]-fitted[:, 1, 0])), verification=behaviors,
                      events=events, event_hits=counts, native_phone_shift=acoustic_probe(native60, row["phones"]),
                      jaw_range_rad=[float(jaw.min()), float(jaw.max())],
                      jaw_to_lower_chin_r=float(np.corrcoef(jaw, -chin)[0, 1]),
                      jaw_limit_frames=[int(np.isclose(jaw, bound, atol=.0001).sum()) for bound in (0., .4)],
                      fit_expression_abs_max=float(np.max(np.abs(motion[:, :100]))))
        for key, value in (("mouth_error", mouth_rms), ("aperture_error", np.abs(native[:, 1, 0]-fitted[:, 1, 0]))):
            result[key] = value.tolist()
        rows.append(result)
    subjects = []
    for speaker in sorted({row["subject"] for row in rows}):
        picked = [row for row in rows if row["subject"] == speaker]
        subjects.append(dict(subject=speaker, clips=len(picked),
                             jaw_direction_residual_fraction=identifiability[speaker],
                             mouth_rms_mm=median(sum((r["mouth_error"] for r in picked), [])),
                             aperture_mae_mm=median(sum((r["aperture_error"] for r in picked), []))))
    events = [e for row in rows for e in row["events"]]
    closures = [e for e in events if e["type"] == "closure"]
    openings = [e for e in events if e["type"] == "opening"]
    counts = Counter(e["phone"] for e in closures)
    matched = [abs(e["fit"]-e["source_contact_s"])*1000 for e in closures if e["fit"] is not None]
    releases = [abs(e["fit_release_error_ms"]) for e in closures if "fit_release_error_ms" in e]
    geometry_ok = all(s["mouth_rms_mm"] <= 1 and s["aperture_mae_mm"] <= .75 for s in subjects)
    coverage_ok = len(subjects) >= 2 and all(s["clips"] >= 3 for s in subjects) and all(counts[p] >= 2 for p in BILABIALS)
    event_ok = (bool(closures and openings) and len(matched)/len(closures) >= .9
                and sum(e["fit"] for e in openings)/len(openings) >= .9)
    timing_ok = bool(matched and releases) and median(matched) <= 40 and median(releases) <= 40
    result = dict(split=split, variant=variant, subjects=subjects, raw_closures=dict(counts),
                  closure_frames_found=len(matched), openings=len(openings),
                  openings_found=int(sum(e["fit"] for e in openings)),
                  contact_error_ms=dict(n=len(matched), median=median(matched), worst=max(matched, default=None)),
                  release_error_ms=dict(n=len(releases), median=median(releases), worst=max(releases, default=None)),
                  geometry_gate=geometry_ok, native_reference_coverage_gate=coverage_ok,
                  closure_opening_gate=event_ok, event_timing_gate=timing_ok, clips=rows)
    (work/f"metrics-{split}-{variant}.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(dict(result, clips=len(rows))), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("variant", choices=("uniform", "mouth"))
    parser.add_argument("--split", choices=("calibration", "heldout"), default="heldout")
    cfg = parser.parse_args()
    report(cfg.work, cfg.variant, cfg.split)
