"""Watch an existing Kian replay beside the cached PersonaPlex feature timeline."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from .extract import DATA, cached, digest, read_sample
from ..adaptor.render_pair import ffmpeg
from ..adaptor.verify_media import decode_audio, probe
from ..real_motion.prepare import AUDIO_RATE
from ..real_motion.verify_source import correlate


COLORS = ("#005a9c", "#ad4700")
PLOT_LEFT, PLOT_RIGHT = .105, .94


def plot(path, sample, meta, tensors, participant):
    h = tensors["hidden"].float().numpy()
    codes = tensors["mimi_codes"].numpy()
    speech_clock = tensors["target_time_s"].numpy()
    motion_clock = tensors["motion_time_s"].numpy().ravel()[:sample["motion"].shape[1]]
    duration = sample["audio"].shape[1] / AUDIO_RATE
    audio_clock = np.arange(sample["audio"].shape[1]) / AUDIO_RATE
    names = meta["source"]["participants"]
    p = names[participant]
    fig, ax = plt.subplots(8, 1, sharex=True, figsize=(12, 11.8),
                           gridspec_kw={"height_ratios": [1, 1, 1, 1, 1.2, 1, 1, 1.15]})
    fig.subplots_adjust(left=PLOT_LEFT, right=PLOT_RIGHT, bottom=.052, top=.948, hspace=.27)
    fig.suptitle(f'{meta["source"]["conversation"]} · {meta["source"]["split"]} · clip time',
                 ha="left", x=PLOT_LEFT, y=.981, fontsize=14)
    for i in range(2):
        ax[i].plot(audio_clock, sample["audio"][i], lw=.65, color=COLORS[i], rasterized=True)
        ax[i].set_ylabel(f"{names[i]}\nPCM")
        ax[2].fill_between(motion_clock, i, i + .7, where=sample["speaking"][i], color=COLORS[i],
                           step="post", alpha=.69)
    ax[2].set(yticks=[.35, 1.35], yticklabels=names, ylim=(-.1, 1.85), ylabel="Speaking")
    overlap = sample["speaking"].all(axis=0)
    ax[2].fill_between(motion_clock, 1.78, 1.86, where=overlap, color="#6d3691", step="post")
    ax[2].text(.99, .92, "Overlap", color="#6d3691", ha="right", transform=ax[2].transAxes, fontsize=8)
    ax[3].eventplot([motion_clock, speech_clock], lineoffsets=[0, 1], linelengths=.46,
                    colors=["#5c6a72", "#005a9c"], linewidths=.7)
    ax[3].set(yticks=[0, 1], yticklabels=["Motion 25 Hz", "Mimi 12.5 Hz"], ylim=(-.45, 1.45))
    ax[3].set_title("Tick marks are interval starts. Mimi emits a token row after each 80 ms input block.",
                    fontsize=9, loc="left")
    magnitudes = np.sqrt(np.mean(h**2, axis=-1))
    changes = np.sqrt(np.mean(np.diff(h, axis=1)**2, axis=-1))
    # Show change separately from level so the shared BOS trace remains visible.
    change_axis = ax[4].twinx()
    for role in range(2):
        ax[4].plot(speech_clock, magnitudes[role], lw=1, color=COLORS[role], label=f"{names[role]} self")
        change_axis.plot(speech_clock[1:], changes[role], lw=.65, ls="--", alpha=.5, color=COLORS[role])
        ax[5].plot(motion_clock, sample["motion"][role, :, 103], lw=.9, color=COLORS[role], label=names[role])
    ax[4].set_ylabel("Hidden RMS")
    change_axis.set_ylabel("Step RMS", fontsize=8)
    change_axis.tick_params(labelsize=7)
    ax[4].legend(fontsize=7, ncol=2, loc="upper right")
    ax[5].set_ylabel("Jaw x\nrad")
    ax[5].legend(fontsize=7, ncol=2, loc="upper right")
    for place, channels, names_ in ((6, range(100, 103), ("x", "y", "z")),
                                     (7, range(104, 108), ("left x", "left y", "right x", "right y"))):
        for channel, label in zip(channels, names_):
            ax[place].plot(motion_clock, sample["motion"][participant, :, channel], lw=1, label=label)
        ax[place].legend(fontsize=7, ncol=len(names_), loc="upper right")
    ax[6].set_ylabel(f"{p} head\nrotvec rad")
    ax[7].set_ylabel(f"{p} gaze\nrotvec rad")
    ax[7].set(xlabel="Time from start of clip (s)", xlim=(0, duration))
    for row in ax:
        row.grid(axis="x", alpha=.24)
        row.tick_params(axis="both", labelsize=8)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return dict(frames=len(motion_clock), tokens=len(speech_clock),
                token_ranges=[[int(track.min()), int(track.max())] for track in codes],
                hidden_rms_ranges=np.stack((magnitudes.min(1), magnitudes.max(1)), axis=1).tolist(),
                speaking_frames=sample["speaking"].sum(axis=1).tolist(), overlap_frames=int(overlap.sum()))


def compare_audio(video, source):
    decoded = decode_audio(video, 2)
    offsets = []
    for i, channel in enumerate(source):
        # Split into a few windows and find one strong anchor per third of the clip.
        starts = range(96, len(channel) - 4800 - 96, 1600)
        for candidates in np.array_split(list(starts), 3):
            index = max(candidates, key=lambda j: np.sum(channel[j:j+4800]**2))
            position, corr = correlate(channel[index:index+4800], decoded[index-96:index+4896, i])
            if abs(position - 96) > 1 or corr < .96:
                raise ValueError(f"{video}: audio does not match prepared speaker {i} on the same clock")
            offsets.append(dict(speaker_index=i, offset_samples=position-96, correlation=corr))
    return offsets


def replay(video, figure, audio, frames, participants, output):
    reference = probe(video, frames, 25, 2)
    comparison = compare_audio(video, audio)
    image = Image.open(figure).convert("RGB")
    width, height = image.size
    height -= height % 2
    with TemporaryDirectory(dir=output.parent, prefix=".timeline-") as temp:
        timeline = Path(temp) / "cursor.mp4"
        cmd = ["ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{width}x{height}", "-r", "25", "-i", "pipe:0", "-an", "-c:v", "libx264",
               "-threads", "3", "-pix_fmt", "yuv420p", str(timeline)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            for frame in range(frames):
                canvas = image.crop((0, 0, width, height))
                cursor = round(width * (PLOT_LEFT + (PLOT_RIGHT - PLOT_LEFT) * frame / frames))
                draw = ImageDraw.Draw(canvas)
                draw.line((cursor, round(height*.052), cursor, round(height*.948)), fill="#6d3691", width=2)
                encoder.stdin.write(canvas.tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("Unable to encode the timeline cursor")
        labels = ",".join(f"drawtext=text='{name}':x=({2*i+1}*w/4-tw/2):y=12:"
                          "fontsize=20:fontcolor=white:box=1:boxcolor=black@0.6"
                          for i, name in enumerate(participants))
        ffmpeg("-i", video, "-i", timeline, "-filter_complex_threads", 2, "-filter_complex",
               f"[0:v]scale={width}:-2,{labels}[face];[face][1:v]vstack=inputs=2[stack]",
               "-map", "[stack]", "-map", "0:a:0", "-c:a", "copy", "-c:v", "libx264", "-threads", 4,
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", output)
    result = probe(output, frames, 25, 2)
    return dict(input=reference, output=result, input_audio_matches=comparison,
                output_audio_matches=compare_audio(output, audio))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--prepared", type=Path, default=DATA / "phase2/prepared")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--participant", type=int, choices=(0, 1), default=0, help="track for head and gaze plots")
    parser.add_argument("--kian", type=Path, help="existing Phase 3 stereo MP4 of the same complete conversation")
    args = parser.parse_args()
    meta, tensors, _ = cached(args.cache)
    source = args.prepared / meta["source"]["path"]
    if digest(source) != meta["source"]["sha256"]:
        raise ValueError(f"{source} has changed since this cache was written")
    sample = read_sample(source, meta["source"])
    args.out.mkdir(parents=True, exist_ok=True)
    figure = args.out / "timeline.png"
    report = plot(figure, sample, meta, tensors, args.participant)
    if args.kian:
        report["replay"] = replay(args.kian, figure, sample["audio"], report["frames"],
                                  meta["source"]["participants"],
                                  args.out / "kian-feature-timeline.mp4")
    (args.out / "inspection.json").write_text(json.dumps(report, indent=2) + "\n")
    print(args.out.resolve(), json.dumps(report))


if __name__ == "__main__":
    main()
