"""Run the existing frozen speech models on VOCASET as a single-speaker source."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..data_quality.unils_probe import MODEL_DIR, load
from ..speech_features.extract import (DEFAULT_MIMI, DEFAULT_MODEL, Extractor, cached,
                                       digest, save_cache, timelines)
from .vocaset import FPS, RATE, clip_path, native_audio, private_dir


@torch.inference_mode()
def generate_teacher(work, extracted, device):
    model = load(MODEL_DIR, torch.device(device))
    for row in json.loads((work/"selection.json").read_text()):
        _, audio = native_audio(extracted/"audio"/row["subject"]/(row["sentence"]+".wav"))
        frames = min(len(audio)//640, row["frames"]*FPS//60)
        speech = audio[:frames*640]
        # UniLS is a two-channel model. This zero channel represents missing
        # partner input for this diagnostic, with no second-person supervision.
        pair = np.stack([speech*(.5/np.max(np.abs(speech))), np.zeros_like(speech)])
        torch.manual_seed(0)
        pred = model.inference(audio=torch.from_numpy(pair).to(device)[None], tau=1., cfg=1.5)
        motion = pred["pred_motion_code"][0].cpu().numpy()
        if motion.shape != (frames, 108) or not np.isfinite(motion).all():
            raise ValueError("Invalid teacher output on the common VOCASET clock")
        dest = private_dir(clip_path(work, row))
        np.save(dest/"teacher.npy", motion)
        print(row["split"], row["sentence"], "teacher frames", frames, flush=True)


def cache_diagnostic(work, variant, device):
    """Write one provenance-checked diagnostic cache, with all supervision disabled."""
    from moshi.utils.compile import no_compile

    row = next(row for row in json.loads((work/"selection.json").read_text()) if row["split"] == "heldout")
    folder = clip_path(work, row)/variant
    source = folder/"fit.npz"
    with np.load(source, allow_pickle=False) as sample:
        audio, motion, t = (sample[k] for k in ("audio", "motion", "time"))
    if (len(audio) != len(motion)*RATE//FPS or motion.shape[1] != 108
            or not np.array_equal(t, np.arange(len(motion))/FPS)):
        raise ValueError("Invalid VOCASET diagnostic clock")
    extractor = Extractor(DEFAULT_MODEL, DEFAULT_MIMI, device)
    with no_compile():
        tensors, run = extractor.extract(np.stack([audio, np.zeros_like(audio)]))
    key = dict(id=f'{row["subject"]}_{row["sentence"]}', split="diagnostic_heldout", frames=len(motion),
               sha256=digest(source), target_slots=[True, False], context="single speaker; partner absent")
    identity = extractor.identity | {"source": key, "data_quality": {"training_eligible": False,
                                      "lip_sync_supervision": "blocked", "speaker_activity_valid": False}}
    clock = timelines(len(motion))
    tensors.update(clock, target_slots=torch.tensor([True, False]),
                   supervision=torch.zeros((2, len(motion), 108), dtype=torch.bool))
    path = folder/"diagnostic.safetensors"
    save_cache(path, identity, tensors, run)
    _, reloaded, _ = cached(path, expected_identity=identity)
    if reloaded["supervision"].any() or reloaded["target_slots"].tolist() != [True, False]:
        raise ValueError("A diagnostic cache cannot carry positive supervision")
    info = dict(shape=list(reloaded["hidden"].shape), dtype=str(reloaded["hidden"].dtype),
                file_bytes=path.stat().st_size, feature_fps=12.5, mask_entries_on=0, **run)
    (folder/"diagnostic.json").write_text(json.dumps(info, indent=2)+"\n")
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--device", default="cuda:0")
    sub = parser.add_subparsers(dest="mode", required=True)
    teacher = sub.add_parser("teacher")
    teacher.add_argument("extracted", type=Path)
    cache = sub.add_parser("diagnostic-cache")
    cache.add_argument("variant", choices=("uniform", "mouth"))
    cfg = parser.parse_args()
    private_dir(cfg.work)
    if cfg.mode == "teacher":
        generate_teacher(cfg.work, cfg.extracted, cfg.device)
    else:
        cache_diagnostic(cfg.work, cfg.variant, cfg.device)
