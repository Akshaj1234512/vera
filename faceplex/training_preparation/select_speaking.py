"""Rank speaking-motion candidates with geometric and fixed-clock audio controls."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from .generate import ROOT
from ..adaptor.flame import Flame
from ..data_quality.unils_probe import MODEL_DIR, load
from ..lip_sync.plrs_audit import embedded
from ..lip_sync.vocaset import lip_separation
from ..speech_features.extract import digest
from ..synthetic.select import PLRS_ROOT, audio_windows, load_plrs, vertices_at_30hz


def motion_quality(motion, gap, active):
    delta = np.linalg.norm(np.diff(motion[:, 100:103], axis=0, prepend=motion[:1, 100:103]), axis=1)
    eyes = np.linalg.norm(np.diff(motion[:, 104:108], axis=0, prepend=motion[:1, 104:108]), axis=1)
    pose = (np.abs(motion[:, 100:103]).max(1) <= .85) & (delta <= .15)
    gaze = (np.abs(motion[:, 104:108]).max(1) <= .85) & (eyes <= .18)
    central = gap[:, 1, 0]
    good = active.any() and (~active).any()
    contrast = float(np.median(central[active]) - np.median(central[~active])) if good else 0.
    return dict(usable=float((pose & gaze).mean()), onset_aperture_contrast_mm=contrast,
                overlap_fraction=float((gap[..., 0] < -1.5).any(1).mean()),
                aperture_step95_mm=float(np.quantile(np.abs(np.diff(central)), .95)),
                head_step95_rad=float(np.quantile(delta, .95)),
                gaze_step95_rad=float(np.quantile(eyes, .95))), pose, gaze


def ranked(row):
    # The lag controls use the exact same audio windows and RMS gate. Absolute
    # PLRS is a weak tie-breaker, not a threshold that certifies articulation.
    return (2.0*row["usable"] + .12*np.clip(row["onset_aperture_contrast_mm"], -5, 5)
            - row["overlap_fraction"] - .06*row["aperture_step95_mm"]
            + .30*row["lag_margin"] + .08*row["plrs"])


@torch.inference_mode()
def process(folder, teacher, scorer, flame, device, count):
    audio_by_role = folder/"audio.npz"
    meta = json.loads((folder/"selfplay.json").read_text())
    if digest(audio_by_role) != meta["audio_sha256"]:
        raise ValueError("Unexpected self-play input provenance")
    with np.load(audio_by_role, allow_pickle=False) as raw:
        audio, active = raw["audio"], raw["speaking"]
    start = perf_counter()
    selected, masks, reports = [], [], []
    for role in range(2):
        windows = audio_windows(audio[role], active[role], .01)
        rows, trajectory, eligibility = [], [], []
        # Retain the same audio block selection at both shifted motion offsets.
        _, keep, mel = windows
        indices = np.flatnonzero(keep)
        common = (indices >= 3) & (indices < len(keep)-3)
        fixed = np.zeros(len(keep), dtype=bool)
        fixed[indices[common]] = True
        sound = (embedded(scorer.encoder_audio, mel[common], device)
                 if mel is not None and common.any() else None)
        indices = np.flatnonzero(fixed)

        # The pinned teacher only supports batch size one. Its deterministic
        # audio encoder is identical across a role's independently seeded draws.
        seed = meta["seed"]*41+role*17
        wave = torch.from_numpy(audio[[role,1-role]]).to(device)[None]
        encoder, memo = teacher.audio_encoder.forward, {}
        def reuse(chunk):
            key = chunk.detach().cpu().numpy().tobytes()
            if key not in memo:
                memo[key] = encoder(chunk)
            return memo[key]
        with patch.object(teacher.audio_encoder, "forward", side_effect=reuse):
            motion = []
            for i in range(count):
                torch.manual_seed(seed+i)
                motion.append(teacher.inference(audio=wave, tau=1., cfg=1.5)["pred_motion_code"][0].cpu().numpy())
        if np.asarray(motion).shape != (count, active.shape[-1], 108) or not np.isfinite(motion).all():
            raise ValueError("Invalid UniLS candidates")
        for proposal in motion:
            xyz = flame.decode(proposal, global_pose=False)
            stats, pose, gaze = motion_quality(proposal, lip_separation(flame, xyz), active[role])
            if sound is not None:
                # Same audio embeddings and fixed evaluated blocks for all offsets.
                # Interpolate at the five 30 Hz positions before grouping like PLRS.
                mesh = vertices_at_30hz(flame.decode(proposal), len(keep)*5)
                positions = indices[:,None]*5 + np.arange(5)[None]
                batches = [torch.from_numpy(mesh.reshape(-1,5023*3)[positions+shift])
                           for shift in (0, -12, 12)]
                original, left, right = [(embedded(scorer.encoder,b,device)*sound).sum(-1).mean().item()
                                         for b in batches]
            else:
                original, left, right = 0., None, None
            stats["plrs"] = original
            stats["shift_scores"] = [left, right]
            stats["lag_margin"] = original-max(left,right) if sound is not None else 0.
            stats["rank_score"] = float(ranked(stats))
            trajectory.append(proposal)
            eligibility.append((pose,gaze))
            rows.append(stats)
        best = max(range(count), key=lambda i: rows[i]["rank_score"])
        pose,gaze = eligibility[best]
        talking = active[role].mean()
        good = bool(.10<=talking<=.90 and rows[best]["usable"]>=.80 and active.all(0).mean()<.5)
        valid = np.zeros_like(trajectory[best], dtype=bool)
        if good:
            valid[:, 100:103],valid[:,104:108] = pose[:,None],gaze[:,None]
        selected.append(trajectory[best])
        masks.append(valid)
        reports.append(dict(role=role, best=best, eligible_weak=good, seed=seed,
                            active_fraction=float(talking), candidates=rows))
    np.savez_compressed(folder/"selected.npz", motion=np.stack(selected), motion_valid=np.stack(masks))
    result = dict(rows=reports, seconds=perf_counter()-start, count=count, audio_sha256=meta["audio_sha256"],
                  output_sha256=digest(folder/"selected.npz"), supervision="weak synthetic head and gaze only")
    (folder/"selected.json").write_text(json.dumps(result,indent=2)+"\n")
    print(folder.name, round(result["seconds"],2), [r["eligible_weak"] for r in reports], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT/"speaking")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--start", type=int, default=1)
    p.add_argument("--watch", action="store_true")
    p.add_argument("--replication-count", type=int, default=5)
    a = p.parse_args()
    device=torch.device(a.device)
    teacher = load(MODEL_DIR, device)
    scorer = load_plrs(PLRS_ROOT, device)
    flame = Flame()
    from time import sleep
    for i in range(a.start,a.limit+1):
        folder=a.root/f"speaking-{i:03d}"
        if (folder/"selected.json").exists():
            continue
        while a.watch and not (folder/"selfplay.json").exists():
            sleep(5)
        if (folder/"selfplay.json").exists():
            process(folder, teacher, scorer, flame, device, 12 if i<=a.replication_count else 4)
