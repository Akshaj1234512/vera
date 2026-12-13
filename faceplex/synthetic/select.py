"""Generate twelve UniLS candidates per role and rank with the published PLRS model."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
import torchaudio

from .selfplay import ROOT
from ..adaptor.flame import Flame
from ..data_quality.unils_probe import SOURCE_REVISION, UNILS_SHA, WAV2VEC_SHA, load as load_unils
from ..speech_features.extract import DATA, digest


PLRS_ROOT = DATA / "models/plrs"
PLRS_REVISION = "2bf9d3bb197c1c32b74e9a9f739e35f4bd64e0c1"
PLRS_SHA = "edfa384fb1d76d9bc76cd19a092dc9a76be618d6dd7b6c0cc4e9918ba7428fcc"
CANDIDATES = 12


def load_plrs(root, device):
    source = root/"source"
    weight = root/"model_eval.pth"
    if not weight.is_file():
        raise FileNotFoundError(f"Get the published PLRS evaluation checkpoint and put it at {weight}")
    if digest(weight) != PLRS_SHA:
        raise ValueError("Expected the verified official model_eval.pth")
    revision = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
    if revision != PLRS_REVISION or subprocess.check_output(["git", "-C", source, "status", "--porcelain",
                                                             "--untracked-files=no"], text=True).strip():
        raise ValueError("Expected the pinned clean PLRS source")
    sys.path.insert(0, str(source.resolve()))
    from src.model.modeling import speech_mesh_rep

    model = speech_mesh_rep(depth=10, depth_audio=10)
    # This exact, hash-pinned official training snapshot includes a NumPy scalar
    # and argparse metadata in addition to the model tensors.
    model.load_state_dict(torch.load(weight, map_location="cpu", mmap=True, weights_only=False)["model"], strict=True)
    return model.to(device).eval().requires_grad_(False)


def vertices_at_30hz(vertices, count):
    pos = np.arange(count, dtype=np.float64) * (25/30)
    lo = np.minimum(pos.astype(int), len(vertices)-1)
    hi = np.minimum(lo+1, len(vertices)-1)
    mix = (pos-lo).astype(np.float32)[:, None, None]
    return vertices[lo] + mix * (vertices[hi] - vertices[lo])


def fbank(wav):
    mel = torchaudio.compliance.kaldi.fbank(
        (wav - wav.mean())[None], htk_compat=True, sample_frequency=16000, frame_length=8,
        use_energy=False, window_type="hanning", num_mel_bins=128, dither=0., frame_shift=10,
    )
    return (mel + 4.2677393) / (4.5689974 * 2)


def audio_windows(audio, speaking, rms_floor):
    """Use the original 19200 Hz window grid and published fbank preprocessing."""
    waveform = torch.from_numpy(audio * np.repeat(speaking, 640))[None]
    waveform = torchaudio.functional.resample(waveform, 16000, 19200)
    blocks = waveform.unfold(-1, 3200, 3200)[0]
    selected = blocks.square().mean(-1).sqrt() > rms_floor
    entries = [fbank(wav) for wav in blocks[selected]]
    return len(blocks), selected.numpy(), torch.stack(entries)[:, None] if entries else None


@torch.inference_mode()
def score(model, flame, motion, windows, device):
    count, keep, mels = windows
    if mels is None:
        return None
    vertices = vertices_at_30hz(flame.decode(motion), count*5).reshape(count, 5, 5023*3)
    mesh = torch.from_numpy(vertices[keep])
    scores = []
    for vertex_batch, audio_batch in zip(mesh.split(32), mels.split(32)):
        mesh_embedding, audio_embedding = model(vertex_batch.to(device), audio_batch.to(device))
        scores.append((mesh_embedding * audio_embedding).sum(-1).cpu())
    result = torch.cat(scores)
    if not bool(result.isfinite().all()) or (result.abs() > 1.00001).any():
        raise ValueError("Invalid normalized PLRS scores")
    return float(result.mean())


def select(scores, minimum):
    ranked = [i for i, score in enumerate(scores) if score is not None and np.isfinite(score)]
    if not ranked:
        return None, False
    best = max(ranked, key=lambda i: scores[i])
    return best, scores[best] > minimum


@torch.inference_mode()
def process(folder, teacher, scorer, flame, device, rms_floor, min_plrs):
    audio_path = folder/"audio.npz"
    audio_id = digest(audio_path)
    with np.load(audio_path, allow_pickle=False) as source:
        audio, speaking = source["audio"], source["speaking"]
    frames = audio.shape[-1]//640
    history = json.loads((folder/"selfplay.json").read_text())
    if (history["audio_sha256"] != audio_id or audio.shape != (2, frames*640)
            or speaking.shape != (2, frames) or speaking.dtype != bool):
        raise ValueError(f"{folder}: the input audio or timeline is inconsistent")
    if (folder/"selection.json").exists():
        raise FileExistsError(f"{folder}: candidate selection already exists")

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    rows, motion = [], []
    generation_s = scoring_s = 0.
    seed_stream = np.random.default_rng(history["seed"])
    seeds = seed_stream.choice(2**31-1, size=(2, CANDIDATES), replace=False).tolist()
    for role, primary in enumerate(audio):
        pair = torch.from_numpy(audio[[role, 1-role]]).to(device)[None]
        windows = audio_windows(primary, speaking[role], rms_floor)
        candidates, scores = [], []
        for seed in seeds[role]:
            torch.manual_seed(seed)
            t = perf_counter()
            prediction = teacher.inference(audio=pair, tau=1.0, cfg=1.5)["pred_motion_code"][0].cpu().numpy()
            generation_s += perf_counter()-t
            if prediction.shape != (frames, 108) or not np.isfinite(prediction).all():
                raise ValueError("UniLS returned invalid 25 FPS motion")
            t = perf_counter()
            scores.append(score(scorer, flame, prediction, windows, device))
            scoring_s += perf_counter()-t
            candidates.append(prediction)
        best, passes = select(scores, min_plrs)
        rows.append(dict(role=role, seeds=seeds[role], scores=scores, selected_index=best,
                         pilot_score_pass=passes, active_windows=int(windows[1].sum()), windows=windows[0]))
        motion.append(candidates[best if best is not None else 0])
        np.savez_compressed(folder/f"candidates-{role}.npz", motion=candidates)
    motion = np.stack(motion)
    np.savez_compressed(folder/"motion.npz", motion=motion, motion_valid=np.zeros_like(motion, dtype=bool),
                        fps=25, motion_time_s=np.arange(frames)/25, score_pass=[r["pilot_score_pass"] for r in rows])
    report = dict(source_id=folder.name, audio_sha256=audio_id, rms_floor=rms_floor, minimum_plrs=min_plrs,
                  thresholds="replication pilot; FacePlex values unpublished", rows=rows, eligible=False,
                  teacher_revision=SOURCE_REVISION, teacher_sha256=UNILS_SHA, encoder_sha256=WAV2VEC_SHA,
                  plrs_revision=PLRS_REVISION, plrs_sha256=PLRS_SHA, uniLS_seconds=generation_s,
                  plrs_seconds=scoring_s, total_s=perf_counter()-started,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    (folder/"selection.json").write_text(json.dumps(report, indent=2)+"\n")
    print(folder.name, json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="+")
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rms-floor", type=float, required=True)
    parser.add_argument("--min-plrs", type=float, required=True)
    args = parser.parse_args()
    if not 0 < args.rms_floor < 1 or not -1 < args.min_plrs < 1:
        parser.error("Expected valid pilot RMS and PLRS thresholds")
    device = torch.device(args.device)
    teacher = load_unils(DATA/"models/unils", device)
    scorer = load_plrs(PLRS_ROOT, device)
    flame = Flame()
    for name in args.ids:
        process(args.out/name, teacher, scorer, flame, device, args.rms_floor, args.min_plrs)


if __name__ == "__main__":
    main()
