"""Reload the Phase 5 checkpoints and compare masked motion on Kian's head."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import wave

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .data import MotionDataset, load_pairs
from .train import PILOT_CHECKPOINT, add_paths, load_checkpoint, masked_mse
from ..adaptor.pose_preview import EYES, NECK, pose_targets
from ..adaptor.render_pair import ffmpeg
from ..adaptor.verify_media import decode_audio, probe
from ..real_motion.manifest import record_info
from ..real_motion.prepare import AUDIO_RATE, FPS
from ..real_motion.verify_source import correlate
from ..simulator.motion import Motion, load_head
from ..simulator.playback import record


PANEL = 416


def loss_plot(out):
    fig, plots = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True, layout="constrained")
    for ax, name, title in zip(plots, ("overfit", "training"), ("S0030 overfit", "S0030 + S0033 pilot")):
        history = json.loads((out/f"{name}.json").read_text())["history"]
        steps = [row["step"] for row in history]
        ax.semilogy(steps, [row["train_mse"] for row in history], label="Train", color="#176ab0")
        if "validation_mse" in history[0]:
            ax.semilogy(steps, [row["validation_mse"] for row in history], label="Validation", color="#c16824")
        ax.set(title=title, xlabel="Optimizer step")
        ax.grid(alpha=.25)
        ax.legend()
    plots[0].set_ylabel("Masked motion MSE (rad²)")
    fig.savefig(out/"training-loss.png", dpi=160)
    plt.close(fig)


def errors(pred, target, valid, mean):
    results = dict(valid_values=int(valid.sum()),
                   mse=float(masked_mse(pred, target, valid)),
                   neutral_mse=float(masked_mse(torch.zeros_like(target), target, valid)),
                   train_mean_mse=float(masked_mse(mean.expand_as(target), target, valid)))
    for name, group in (("head", slice(100, 103)), ("gaze", slice(104, 108))):
        p, y, keep = [x[..., group].numpy() for x in (pred, target, valid)]
        results[f"{name}_component_mae_deg"] = float(np.rad2deg(np.abs(p[keep] - y[keep]).mean()))
        correlations = []
        for spk_a, spk_b, tracked in zip(p, y, keep):
            for channel in range(spk_a.shape[-1]):
                selected = tracked[:, channel]
                a, b = spk_a[selected, channel], spk_b[selected, channel]
                if len(a) > 1 and a.std() > 0 and b.std() > 0:
                    correlations.append(np.corrcoef(a, b)[0, 1])
        results[f"{name}_mean_track_correlation"] = float(np.mean(correlations))
    return results


def render_grid(pair, predicted, out, archive):
    head = load_head()
    # Apply the same masks to the review panels. The saved network motion itself
    # never uses a held-out validity mask and always leaves jaw/expression neutral.
    valid = pair.valid.flatten(1, 2)
    reference = pair.motion.flatten(1, 2).masked_fill(~valid, 0).numpy()
    preview = predicted.masked_fill(~valid, 0).numpy()
    reference_q = np.stack([pose_targets(track, head) for track in reference])
    predicted_q = np.stack([pose_targets(track, head) for track in preview])
    static = [i for i, name in enumerate(head.names) if name not in NECK + EYES]
    lo, hi = head.model.actuator_ctrlrange.T
    for q in (reference_q, predicted_q):
        assert np.isfinite(q).all() and (lo <= q).all() and (q <= hi).all()
        np.testing.assert_array_equal(q[..., static], np.broadcast_to(head.model.key_ctrl[0, static], q[..., static].shape))
    np.savez_compressed(archive, motion=predicted.numpy(), fps=FPS, record_keys=pair.records,
                        reference_controls=reference_q, prediction_controls=predicted_q, actuators=head.names)

    panels = [Motion(q, FPS) for ref, mlp in zip(reference_q, predicted_q) for q in (ref, mlp)]
    columns = out.with_suffix(".strip.mp4")
    record(head, panels, columns, FPS, PANEL, None)
    session = pair.id.split("_")[1]
    people = [record_info(key)[1] for key in pair.records]
    labels = [f"{session} {person}   {kind}" for person in people for kind in ("Reference", "V0 MLP")]
    filters = [f"[0:v]crop={PANEL}:{PANEL}:{i*PANEL}:0,drawtext=text='{label}':fontsize=18:"
               f"fontcolor=white:box=1:boxcolor=black@0.72:x=10:y=10[v{i}]" for i, label in enumerate(labels)]
    filters += ["[v0][v1]hstack[top]", "[v2][v3]hstack[bottom]", "[top][bottom]vstack[grid]"]
    ffmpeg("-filter_complex_threads", 2, "-i", columns, "-filter_complex", ";".join(filters), "-map", "[grid]",
           "-c:v", "libx264", "-threads", 4, "-pix_fmt", "yuv420p", out)


def mux_and_verify(clips, audio, out, scratch):
    playlist = scratch / "clips.txt"
    playlist.write_text("".join(f"file '{path.name}'\n" for path in clips))
    wav = scratch / "conversation.wav"
    with wave.open(str(wav), "wb") as file:
        file.setparams((2, 2, AUDIO_RATE, 0, "NONE", "not compressed"))
        file.writeframes(np.rint(audio.T * 32767).astype("<i2").tobytes())
    ffmpeg("-f", "concat", "-safe", 1, "-i", playlist, "-i", wav, "-map", "0:v:0", "-map", "1:a:0",
           "-c:v", "copy", "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", out)
    summary = probe(out, audio.shape[1] * FPS // AUDIO_RATE, FPS, 2)
    subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", out, "-f", "null", "-"], check=True)
    decoded = decode_audio(out, 2)
    matches = []
    for index in range(len(clips)):
        base = index * 16 * AUDIO_RATE
        for ch in range(2):
            for at in (1, 6, 11):
                n = max(range(base + at * AUDIO_RATE, base + (at+3) * AUDIO_RATE, 4000),
                        key=lambda i: np.mean(audio[ch, i:i + 6400] ** 2))
                lag, corr = correlate(audio[ch, n:n+6400], decoded[n-96:n+6496, ch])
                if abs(lag - 96) > 1 or corr < .96:
                    raise ValueError(f"Audio mismatch in {out} at {n/AUDIO_RATE:g} s")
                matches.append(dict(speaker=ch, sample=n, offset_samples=lag - 96, correlation=corr))
    summary["audio_anchors"] = matches
    return summary


@torch.inference_mode()
def review(args):
    overfit, overfit_info = load_checkpoint(args.out/"overfit.pt", args.index)
    model, info = load_checkpoint(args.out/PILOT_CHECKPOINT, args.index)
    train, val, test = [load_pairs(args.index, args.prepared, args.features, split)
                        for split in ("train", "val", "test")]
    assert [p.id for p in train] == info["train_ids"] and [train[0].id] == overfit_info["train_ids"]
    ds = MotionDataset(train)
    mean = ds.motion.masked_fill(~ds.valid, 0).sum(dim=(0, 1)) / ds.valid.sum(dim=(0, 1)).clamp_min(1)
    report = {}
    comparisons = [
        ("overfit-comparison", overfit, train[:1]),
        ("reference-vs-mlp", model, val),
        ("held-out-mlp-prediction", model, test),
    ]
    for name, network, pairs in comparisons:
        results, clips = [], []
        with TemporaryDirectory(dir=args.out, prefix=".render-") as folder:
            scratch = Path(folder)
            for i, pair in enumerate(pairs):
                pred = network(pair.features).flatten(1, 2)
                target, valid = pair.motion.flatten(1, 2), pair.valid.flatten(1, 2)
                if pred.shape != target.shape or not pred.isfinite().all():
                    raise ValueError(f"Invalid prediction for {pair.id}")
                assert torch.count_nonzero(pred[..., :100]) == torch.count_nonzero(pred[..., 103]) == 0
                results.append(dict(id=pair.id, split=pair.split, **errors(pred, target, valid, mean)))
                clip = scratch / f"pair-{i}.mp4"
                render_grid(pair, pred, clip, args.out/f"{name}-{i}.npz")
                clips.append(clip)
            media = mux_and_verify(clips, np.concatenate([p.audio for p in pairs], axis=1),
                                   args.out/f"{name}.mp4", scratch)
        report[name] = dict(pairs=results, media=media)
        print(name, results, flush=True)
    loss_plot(args.out)
    (args.out/"evaluation.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_paths(parser)
    review(parser.parse_args())


if __name__ == "__main__":
    main()
