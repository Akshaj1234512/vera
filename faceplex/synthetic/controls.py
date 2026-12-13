"""Check PLRS sensitivity to source audio and the authors' audio window convention."""

import json

import numpy as np
import torch

from .select import PLRS_ROOT, audio_windows, fbank, load_plrs, score
from .selfplay import ROOT
from ..adaptor.flame import Flame
from ..speech_features.extract import DATA


FLOOR = .01


def native_windows(audio, speaking):
    count = len(audio)*30//(5*16000)
    audio = audio * np.repeat(speaking, 640)
    bounds = np.rint(np.arange(count+1)*5*16000/30).astype(int)
    blocks = [audio[a:b] for a, b in zip(bounds[:-1], bounds[1:])]
    keep = np.array([np.sqrt((wav*wav).mean()) > FLOOR for wav in blocks])
    mels = [fbank(torch.from_numpy(wav)) for wav, use in zip(blocks, keep) if use]
    return count, keep, torch.stack(mels)[:, None] if mels else None


def main():
    scorer, flame = load_plrs(PLRS_ROOT, "cpu"), Flame()
    pilot = ROOT/"synthetic-001"
    real = DATA/"phase2/prepared/val/V00_S1304_I00001187_P####_start_0032.npz"
    cases = [
        ("synthetic-001 selected", pilot/"audio.npz", pilot/"motion.npz"),
        ("S1304 fit (gated peak 0.5)", real, real),
    ]
    results = {}
    for label, audio_path, motion_path in cases:
        with np.load(audio_path, allow_pickle=False) as source:
            audio, speaking = source["audio"], source["speaking"]
        with np.load(motion_path, allow_pickle=False) as source:
            motion = source["motion"]
        if audio_path == motion_path:
            peak = (np.abs(audio) * np.repeat(speaking, 640, axis=1)).max(1, keepdims=True)
            audio = audio * (.5 / np.maximum(peak, 1e-8))
        results[label] = []
        for role, (a, sp, face) in enumerate(zip(audio, speaking, motion)):
            delayed = np.pad(a[:-6400], (6400, 0))
            delayed_speech = np.pad(sp[:-10], (10, 0))
            windows = {
                "published_aligned": audio_windows(a, sp, FLOOR),
                "native_16khz_aligned": native_windows(a, sp),
                "published_partner_audio": audio_windows(audio[1-role], speaking[1-role], FLOOR),
                "published_audio_delayed_400ms": audio_windows(delayed, delayed_speech, FLOOR),
            }
            result = dict(role=role, **{name: score(scorer, flame, face, value, "cpu")
                                        for name, value in windows.items()})
            results[label].append(result)
            print(label, result, flush=True)
    (ROOT/"review").mkdir(exist_ok=True)
    (ROOT/"review/plrs-controls.json").write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    main()
