"""Render the diagnostic speech variants and save the frozen pilot index."""

import argparse
import json
from pathlib import Path
from statistics import mean, median
import subprocess
from tempfile import TemporaryDirectory
import wave

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .audit import load_pair
from .selfplay import ROOT
from ..adaptor.flame import Flame
from ..adaptor.lip_geometry import flame_lip_gap
from ..adaptor.physical import PhysicalAdaptor, read_shapes
from ..adaptor.render_flame import record as record_flame
from ..adaptor.render_lip_review import BLUE, GREEN, ORANGE, PANEL, compose, mouth_camera
from ..adaptor.render_pair import ffmpeg
from ..adaptor.verify_media import decode_audio, probe
from ..real_motion.verify_source import correlate
from ..simulator.motion import Motion, load_head
from ..simulator.playback import record
from ..speech_features.extract import digest


FPS, RATE = 25, 16000


def wav_file(path, audio):
    audio = np.asarray(audio).reshape(len(audio), -1)
    with wave.open(str(path), "wb") as out:
        out.setparams((audio.shape[1], 2, RATE, 0, "NONE", "not compressed"))
        out.writeframes(np.rint(audio * 32767).astype("<i2").tobytes())


def label(path, names, out):
    filters = [f"drawtext=text='{name.replace(chr(39), '')}':x={PANEL*i+8}:y=8:fontsize=17:"
               "fontcolor=white:box=1:boxcolor=black@0.72" for i, name in enumerate(names)]
    ffmpeg("-i", path, "-map", "0:v", "-filter_threads", 2, "-vf", ",".join(filters), "-c:v", "libx264",
           "-threads", 4, "-an", "-pix_fmt", "yuv420p", out)


def attach_audio(clips, audio, out, scratch):
    wav = scratch/"audio.wav"
    wav_file(wav, audio)
    inputs = [arg for clip in clips for arg in ("-i", clip)]
    ffmpeg("-filter_complex_threads", 2, *inputs, "-i", wav,
           "-filter_complex", "".join(f"[{i}:v]" for i in range(len(clips))) +
           f"concat=n={len(clips)}:v=1:a=0,setpts=N/({FPS}*TB)[video]",
           "-map", "[video]", "-map", f"{len(clips)}:a", "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-threads", 4, "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", out)
    channels = 1 if audio.ndim == 1 else audio.shape[1]
    report = probe(out, len(audio)//640, FPS, channels)
    decoded = decode_audio(out, channels)
    anchors, silent = [], 0
    for ch, track in enumerate(audio.reshape(len(audio), channels).T):
        for section in np.array_split(np.arange(1600, len(track)-4800, 640), 3):
            start = max(section, key=lambda i: np.mean(track[i:i+3200]**2))
            anchor = track[start:start+3200]
            # Codec noise can dominate correlation in a near-silent source window.
            if np.sqrt(np.mean(anchor**2)) < .001:
                if np.mean(decoded[start+640:start+2560, ch]**2) > .005**2:
                    raise ValueError(f"Unexpected decoded audio in silent {out.name}, channel {ch}")
                silent += 1
                continue
            offset, r = correlate(anchor, decoded[start-96:start+3296, ch])
            if abs(offset-96) > 1 or r < .96:
                raise ValueError(f"Audio mux failed for {out.name}, channel {ch}")
            anchors.append(dict(channel=ch, offset_samples=offset-96, correlation=r))
    report["audio_anchors"] = anchors
    report["silent_windows_checked"] = silent
    return report


def mesh_file(flame, path, motion, shape=None):
    np.savez(path, vertices=flame.decode(motion, shape), faces=flame.faces, fps=FPS)
    return path


def gap(flame, motion, shape=None):
    xyz = flame.decode(motion, shape, global_pose=False)
    return flame_lip_gap(flame.landmarks(xyz)).max(1)*1000


def visuals(root, out):
    folder = root/"synthetic-001"
    pair, _, _ = load_pair(folder)
    meta = json.loads((folder/"selfplay.json").read_text())
    audit = json.loads((folder/"audit.json").read_text())
    selected = pair.motion.flatten(1, 2).numpy()
    audio = pair.audio
    flame, head = Flame(), load_head()
    adaptor = PhysicalAdaptor(flame, head)
    q = [adaptor.adapt(motion) for motion in selected]
    report = {}
    with TemporaryDirectory(dir=out, prefix=".render-") as scratch:
        tmp = Path(scratch)
        rig = tmp/"rig.mp4"
        record(head, [Motion(x, FPS) for x in q], rig, FPS, PANEL, None)
        dual = tmp/"dual.mp4"
        label(rig, ["Maya - left channel", "Ben - right channel"], dual)
        report["selected-conversation"] = attach_audio([dual], audio.T, out/"selected-conversation.mp4", tmp)

        # Two fixed ASR-reviewed excerpts show that a score gain can lose a clean closure.
        sections = [(0, 128, 194), (1, 101, 167)]
        clips, audio_parts = [], []
        for role, first, last in sections:
            with np.load(folder/f"candidates-{role}.npz", allow_pickle=False) as archive:
                seed0 = archive["motion"][0]
            tracks = [seed0[first:last], selected[role, first:last]]
            paths = [mesh_file(flame, tmp/f"flame-{i}.npz", m) for i, m in enumerate(tracks)]
            flame_video = tmp/"flame.mp4"
            record_flame(paths, flame_video, PANEL, mouth_closeup=True)
            record(load_head(), [Motion(q[role][first:last], FPS)], rig, FPS, PANEL, None, camera_setup=mouth_camera)
            mono = audio[role, first*640:last*640]
            events = [(x["onset_s"]-first/FPS, x["onset_s"]-first/FPS, x["word"])
                      for x in audit["readings"][role]["events"] if first/FPS <= x["onset_s"] < last/FPS]
            labels = ["Single seed FLAME", "PLRS winner FLAME", "PLRS winner Kian"]
            clip = tmp/f"seed-role-{role}.mp4"
            compose(clip, [(flame_video, labels[:2], 0), (rig, labels[2:], 0)], labels,
                    [(gap(flame, m), n, c) for m, n, c in zip(tracks, ("Seed 0", "Selected"), (BLUE, GREEN))],
                    f"{meta['voices'][role]} | Central aperture (mm) | Marks show approximate word onsets",
                    mono, tmp, events)
            clips.append(clip)
            audio_parts.append(mono)
        report["single-vs-selected-flame"] = attach_audio(clips, np.concatenate(audio_parts),
                                                         out/"single-vs-selected-flame.mp4", tmp)

        (real_path,) = [p for p in (root.parent/"phase3/lip-closure").glob("*_P0120A_*.npz")
                        if not p.stem.endswith("-baseline")]
        shape, = read_shapes([real_path.stem], root.parent/"phase2/raw/records")
        with np.load(real_path, allow_pickle=False) as real:
            example = real["motion"], real["after"], real["audio"]
        sources = [
            ("Synthetic UniLS winner", selected[0], q[0], audio[0], None, 128, 194),
            ("Real UniLS-Talk fit", *example, shape, 260, 326),
        ]
        clips, audio_parts = [], []
        for title, motion, controls, sound, identity, a, b in sources:
            path = mesh_file(flame, tmp/"real-or-synth.npz", motion[a:b], identity)
            record_flame([path], flame_video, PANEL, mouth_closeup=True)
            record(load_head(), [Motion(controls[a:b], FPS)], rig, FPS, PANEL, None, camera_setup=mouth_camera)
            mono = sound[a*640:b*640]
            names = [title + " FLAME", "Kian stock physics"]
            clip = tmp/f"source-{len(clips)}.mp4"
            compose(clip, [(flame_video, names[:1], 0), (rig, names[1:], 0)], names,
                    [(gap(flame, motion[a:b], identity), "FLAME aperture", ORANGE)],
                    "Central aperture (mm) | Each excerpt uses its own audio", mono, tmp)
            clips.append(clip)
            audio_parts.append(mono)
        report["synthetic-vs-unils-talk"] = attach_audio(clips, np.concatenate(audio_parts),
                                                        out/"synthetic-vs-unils-talk.mp4", tmp)
    for name in report:
        subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(out/f"{name}.mp4"), "-f", "null", "-"], check=True)
    (out/"media.json").write_text(json.dumps(report, indent=2)+"\n")


def summarize(root, out):
    rows = []
    for folder in sorted(root.glob("synthetic-*")):
        pair, _, selection = load_pair(folder)
        audio = json.loads((folder/"selfplay.json").read_text())
        audit = json.loads((folder/"audit.json").read_text())
        files = {name: digest(folder/name)
                 for name in ("audio.npz", "motion.npz", "features.safetensors", "native.safetensors")}
        rows.append(dict(id=pair.id, split=pair.split, seconds=audio["seconds"], source_audio=audio,
                         selection=selection, audit=audit, file_sha256=files,
                         full_bytes=sum(p.stat().st_size for p in folder.iterdir() if p.is_file()),
                         packed_bytes=sum(p.stat().st_size for p in folder.iterdir()
                                          if p.is_file() and not p.name.startswith("candidates-"))))
    summary = dict(source="PersonaPlex self-play and pretrained UniLS", functional_layout="Phase 5 Pair",
                   lip_sync_supervision="blocked", conversations=rows)
    (out/"pilot.json").write_text(json.dumps(summary, indent=2)+"\n")
    labels, single, best = [], [], []
    for row in rows:
        for role in row["selection"]["rows"]:
            labels.append(f"{row['id'][-3:]} {'AB'[role['role']]}")
            single.append(role["scores"][0])
            best.append(role["scores"][role["selected_index"]] if role["selected_index"] is not None else np.nan)
    roles = [role for row in rows for role in row["selection"]["rows"]]
    readings = [reading for row in rows for reading in row["audit"]["readings"]]
    events = [event for reading in readings for event in reading["events"]]
    audio_runs = [row["source_audio"] for row in rows]
    timing = sum(audio["generation_s"] + audio["phase4"]["mimi_s"] + audio["phase4"]["temporal_s"]
                 for audio in audio_runs) + sum(row["selection"]["total_s"] for row in rows)
    packed = sum(row["packed_bytes"] for row in rows)
    full = sum(row["full_bytes"] for row in rows)
    finite = [(a, b) for a, b in zip(single, best) if a is not None and np.isfinite(b)]
    results = dict(
        conversations=len(rows), seconds=sum(row["seconds"] for row in rows), candidates=sum(len(r["scores"]) for r in roles),
        mean_single_plrs=mean(a for a, _ in finite) if finite else None,
        mean_best_plrs=mean(b for _, b in finite) if finite else None, passes=sum(r["pilot_score_pass"] for r in roles),
        bilabial_onsets=len(events), clean_onsets=[sum(e["clean_central_gap"][i] for e in events) for i in range(2)],
        median_onset_gap_mm=[median(e["minimum_widest_gap_mm"][i] for e in events) for i in range(2)] if events else [],
        speaking_clean_frames=[sum(r["active_clean_gap_frames"][i] for r in readings) for i in range(2)],
        concurrent_audio_frames=[audio["overlap_frames"] for audio in audio_runs],
        source_audio_seconds=sum(audio["generation_s"] for audio in audio_runs), measured_compute_seconds=timing,
        peak_selfplay_bytes=max(audio["peak_allocated_bytes"] for audio in audio_runs), full_bytes=full, packed_bytes=packed,
        estimates=[dict(conversations=n, gpu_hours=timing*n/len(rows)/3600,
                        packed_gib=packed*n/len(rows)/1024**3, all_candidates_gib=full*n/len(rows)/1024**3)
                   for n in (100, 1000, 5000)],
    )
    (out/"results.json").write_text(json.dumps(results, indent=2)+"\n")
    fig, ax = plt.subplots(figsize=(9, 4.4), layout="constrained")
    x = np.arange(len(labels))
    for k, (a, b) in enumerate(zip(single, best)):
        if a is not None:
            ax.plot([k, k], [a, b], color="#bfcbd3", linewidth=1.6)
    ax.scatter(x, single, color="#396889", label="First seed")
    ax.scatter(x, best, color="#138368", label="Best of 12")
    cutoffs = {row["selection"]["minimum_plrs"] for row in rows}
    if len(cutoffs) == 1:
        ax.axhline(next(iter(cutoffs)), color="#9c4826", linestyle="--", label="Pilot cutoff")
    ax.set(xticks=x, xticklabels=labels, ylabel="PLRS cosine similarity", xlabel="Conversation and role")
    ax.grid(axis="y", alpha=.2)
    ax.legend(loc="upper right")
    fig.savefig(out/"selection.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--media-only", action="store_true")
    args = parser.parse_args()
    out = args.root/"review"
    out.mkdir(parents=True, exist_ok=True)
    if not args.summarize_only:
        visuals(args.root, out)
    if not args.media_only:
        summarize(args.root, out)


if __name__ == "__main__":
    main()
