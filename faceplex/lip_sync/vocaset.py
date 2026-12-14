"""Prepare a speaker-held-out VOCASET pilot and fit its registered scans."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
import os
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
import torch

from ..adaptor.flame import Flame
from .fit_registered import fit_motion, point_rms_mm, registered_template


CALIBRATION = "FaceTalk_170728_03272_TA"
HELD_OUT = ("FaceTalk_170731_00024_TA", "FaceTalk_170809_00138_TA")
BILABIALS = ("M", "B", "P")
SOURCE_FPS = 60
FPS, RATE = 25, 16000
VOWELS = set("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split())


def private_dir(path):
    os.umask(0o077)
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.is_symlink() or path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o077:
        raise PermissionError(f"Expected an owner-only directory: {path}")
    return path


def native_audio(path):
    rate, x = wavfile.read(path)
    if rate != 22000 or x.dtype != np.int16 or x.ndim != 1 or len(x) == 0:
        raise ValueError(f"Expected the original mono 22 kHz VOCASET WAV: {path}")
    return len(x)/rate, resample_poly(x.astype(np.float32)/32768, 8, 11).clip(-1., 1.)


def forced_phones(audio, sentence):
    from pocketsphinx import Decoder

    words = re.findall(r"[a-z]+(?:'[a-z]+)?", sentence.lower())
    decoder = Decoder(samprate=RATE, loglevel="FATAL")
    if not words or any(decoder.lookup_word(word) is None for word in words):
        return None
    pcm = np.rint(audio*32767).astype("<i2").tobytes()
    decoder.set_align_text(" ".join(words))
    try:
        for detailed in (False, True):
            if detailed:
                decoder.set_alignment()
            decoder.start_utt()
            decoder.process_raw(pcm, full_utt=True)
            decoder.end_utt()
        phones = [(phone.name, phone.start/100, (phone.start+phone.duration)/100)
                  for word in decoder.get_alignment() for phone in word]
    except (RuntimeError, ValueError):
        return None
    if not phones or phones[-1][2] > len(audio)/RATE+.01:
        return None
    return phones


def prepare(archives, extracted, work):
    """Select with audio and ZIP metadata before opening held-out scan geometry."""
    private_dir(work)
    numbers = defaultdict(list)
    with ZipFile(archives/"unposedcleaneddata.zip") as z:
        for name in z.namelist():
            if name.endswith(".ply"):
                subject, sentence, frame = name.split("/")
                numbers[subject, sentence].append(int(frame.split(".")[1]))
    selection = []
    for subject in (CALIBRATION, *HELD_OUT):
        sentences = (extracted/"sentencestext"/f"{subject}.txt").read_text().splitlines()
        eligible = []
        for (who, sentence_id), ids in sorted(numbers.items()):
            if who != subject or sorted(ids) != list(range(1, len(ids)+1)):
                continue
            native_s, mono = native_audio(extracted/"audio"/subject/f"{sentence_id}.wav")
            duration = len(ids)/SOURCE_FPS
            if abs(duration-native_s) > .07:
                continue
            phones = forced_phones(mono, sentences[int(sentence_id[-2:])-1])
            if not phones:
                continue
            counts = Counter(p for p, a, b in phones if p in BILABIALS and b-a >= .04)
            if sum(counts.values()) < 2:
                continue
            eligible.append(dict(subject=subject, sentence=sentence_id, frames=len(ids), audio_duration_s=native_s,
                                 phones=phones, counts=dict(counts), split=("calibration" if subject == CALIBRATION else "heldout")))
        count = 2 if subject == CALIBRATION else 3

        def coverage(samples):
            counts = Counter()
            for clip in samples:
                counts.update(clip["counts"])
            # Balance all three phones first, then favor varied clips with useful events.
            return min(counts[p] for p in BILABIALS), sum(min(counts[p], 7) for p in BILABIALS)

        if len(eligible) < count:
            raise ValueError(f"Too few usable phone-aligned recordings for {subject}")
        selection.extend(max(combinations(eligible, count), key=coverage))
    (work/"selection.json").write_text(json.dumps(selection, indent=2)+"\n")
    print("Audio-selected pilot:", [(row["split"], row["sentence"], row["frames"], row["counts"]) for row in selection], flush=True)


def mouth_region(flame):
    neutral = flame.model.v_template.numpy()
    lips = flame.landmarks(neutral)[48:68]
    return np.flatnonzero(np.linalg.norm(neutral[:, None]-lips, axis=-1).min(axis=1) <= .015)


def lip_separation(flame, vertices):
    points = flame.landmarks(vertices)
    return (1000*(points[..., [61, 62, 63], :] - points[..., [67, 66, 65], :]))[..., [1, 2]]


def sample_at(values, times):
    pos = times*SOURCE_FPS
    low = np.floor(pos).astype(int)
    high = np.minimum(low+1, len(values)-1)
    if low.min() < 0 or low.max() >= len(values):
        raise ValueError("Requested presentation time is outside the native recording")
    mix = (pos-low).astype(np.float32).reshape((-1,) + (1,)*(values.ndim-1))
    return values[low] + mix*(values[high]-values[low])


def clip_path(work, row):
    return work/"clips"/f'{row["subject"]}_{row["sentence"]}'


def fit_clip(flame, extracted, work, row, variant):
    subject, sentence = row["subject"], row["sentence"]
    source = extracted/"unposedcleaneddata"/subject/sentence
    neutral = registered_template(extracted/"templates"/f"{subject}.ply", flame)
    if not .19 < np.ptp(neutral[:, 0]) < .27:
        raise ValueError(f"Unexpected source orientation or units for {subject}")
    vertices = np.stack([registered_template(source/f"{sentence}.{frame:06}.ply", flame)
                         for frame in range(1, row["frames"]+1)])
    region = mouth_region(flame)
    # Use the native frame clock for fitting. Crop each output to the common
    # whole-frame interval, preserving time zero and the original samples.
    audio_s, audio = native_audio(extracted/"audio"/subject/f"{sentence}.wav")
    frames = min((len(vertices)*FPS)//SOURCE_FPS, (len(audio)*FPS)//RATE)
    times = np.arange(frames)/FPS
    estimates = []
    for chunk in np.array_split(vertices, (len(vertices)+79)//80):
        estimates.append(fit_motion(flame, chunk, neutral, mouth_vertices=(region if variant == "mouth" else None)))
    motion = np.concatenate([item[0] for item in estimates])
    identity = estimates[0][1]
    estimate60 = flame.decode(motion, identity)
    motion25 = sample_at(motion, times)
    orig25 = sample_at(vertices, times)
    estimate25 = flame.decode(motion25, identity)
    close = [lip_separation(flame, mesh) for mesh in (vertices, estimate60, orig25, estimate25)]
    errors = [point_rms_mm(orig25[:, region], estimate25[:, region]),
              point_rms_mm(orig25, estimate25)]
    folder = private_dir(clip_path(work, row)/variant)
    np.savez_compressed(folder/"fit.npz", audio=audio[:frames*640], motion=motion25, source_motion=motion,
                        identity=identity, original=orig25, fitted=estimate25, source_lips60=close[0],
                        fitted_lips60=close[1], source_lips=close[2], fitted_lips=close[3],
                        mouth_rms=errors[0], mesh_rms=errors[1], time=times)
    fit_report = dict(subject=subject, sentence=sentence, split=row["split"], fit=variant,
                      source_frames=len(vertices), frames=frames, duration_s=frames/FPS,
                      audio_duration_s=audio_s, native_motion_duration_s=len(vertices)/SOURCE_FPS,
                      mouth_vertices=int(len(region)), shape_norm=float(np.linalg.norm(identity)),
                      optimizer=[item[2] for item in estimates])
    (folder/"fit.json").write_text(json.dumps(fit_report, indent=2)+"\n")
    print(row["split"], sentence, variant, "mouth RMS", round(float(np.median(errors[0])), 3),
          "central gap MAE", round(float(np.median(np.abs(close[2][:, 1, 0]-close[3][:, 1, 0]))), 3), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    sub = parser.add_subparsers(dest="mode", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("archives", type=Path)
    prep.add_argument("extracted", type=Path)
    fit = sub.add_parser("fit")
    fit.add_argument("extracted", type=Path)
    fit.add_argument("--split", required=True, choices=("calibration", "heldout"))
    fit.add_argument("--variant", required=True, choices=("uniform", "mouth"))
    cfg = parser.parse_args()
    torch.set_num_threads(2)
    if cfg.mode == "prepare":
        prepare(cfg.archives, cfg.extracted, cfg.work)
    else:
        flame = Flame()
        for row in json.loads((cfg.work/"selection.json").read_text()):
            if row["split"] == cfg.split:
                fit_clip(flame, cfg.extracted, cfg.work, row, cfg.variant)


if __name__ == "__main__":
    main()
