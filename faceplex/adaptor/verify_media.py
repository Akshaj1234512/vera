"""Exercise Phase 1 playback and confirm Phase 3 frame and audio timestamps."""

import argparse
import json
from pathlib import Path
import subprocess
import wave

import numpy as np

from ..real_motion.verify_source import correlate
from ..simulator.motion import Motion, load_head
from ..simulator.playback import record


DEFAULT_OUTPUT = Path("data/faceplex/phase3/verification")


def probe(path, frames, fps, channels):
    media = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
                                               "stream=codec_type,start_time,duration,channels,r_frame_rate",
                                               "-of", "json", str(path)]))
    timestamps = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames", "-show_entries",
         "frame=best_effort_timestamp_time", "-of", "json", str(path)]))
    streams = {row["codec_type"]: row for row in media["streams"]}
    grid = np.array([float(row["best_effort_timestamp_time"]) for row in timestamps["frames"]])
    duration = frames / fps
    assert len(grid) == frames and np.unique(grid).size == frames
    np.testing.assert_allclose(grid, np.arange(frames) / fps, atol=1e-6, rtol=0)
    for kind in ("video", "audio"):
        assert float(streams[kind]["start_time"]) == 0
        assert abs(float(streams[kind]["duration"]) - duration) < 1e-6
    assert streams["audio"]["channels"] == channels
    return dict(frames=len(grid), fps=fps, duration_s=duration, audio_channels=channels,
                clock_error_s=float(np.max(np.abs(grid - np.arange(frames) / fps))))


def decode_audio(path, channels):
    decoded = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0",
                                       "-ar", "16000", "-f", "f32le", "pipe:1"])
    return np.frombuffer(decoded, dtype="<f4").reshape(-1, channels)


def conversation_audio(path, wav):
    with wave.open(str(wav), "rb") as reader:
        assert (reader.getframerate(), reader.getnchannels(), reader.getnframes()) == (16000, 2, 256000)
        source = np.frombuffer(reader.readframes(256000), dtype="<i2").reshape(-1, 2) / 32768.
    decoded = decode_audio(path, 2)
    matches = []
    for channel in range(2):
        for start_seconds, end_seconds in ((.1, 5), (5, 10), (10, 15.6)):
            start = max(range(int(start_seconds * 16000), int(end_seconds * 16000), 8000),
                        key=lambda i: np.mean(source[i:i + 6400, channel] ** 2))
            offset, r = correlate(source[start:start + 6400, channel], decoded[start-96:start+6496, channel])
            assert abs(offset - 96) <= 1 and r > .96
            matches.append(dict(channel=channel, start_sample=start, offset_samples=offset - 96, r=r))
    return matches


def synthetic(output):
    """Stereo chirps mark source frames; Kian also has timed jaw steps in each panel."""
    h = load_head()
    n, fps, samples_per_frame = 112, 25, 640
    signal = np.zeros((n * samples_per_frame, 2))
    event_frames = ((12, 42, 108), (20, 62, 105))
    target = np.tile(h.model.key_ctrl[0], (n, 1))
    chin = h.act_id["jaw"]
    t = np.arange(960) / 16000
    for channel in range(2):
        for i, frame in enumerate(event_frames[channel]):
            phase = 2 * np.pi * ((400 + channel * 200 + i * 140) * t + 3000 * t**2)
            offset = frame * samples_per_frame
            signal[offset:offset + len(t), channel] = .65 * np.sin(phase) * np.hanning(len(t))
    target[12:24, chin] = .24
    target[42:55, chin] = .30
    target[103:111, chin] = .18
    half = target.copy()
    half[:, chin] *= .5
    wav = output / "synthetic-timing.wav"
    with wave.open(str(wav), "wb") as file:
        file.setparams((2, 2, 16000, 0, "NONE", "not compressed"))
        file.writeframes(np.rint(signal * 32767).astype("<i2").tobytes())
    result = {}
    for video_fps, expected_frames in ((25, 112), (30, 135)):
        file = output / f"synthetic-timing-{video_fps}fps.mp4"
        record(h, [Motion(target, fps), Motion(half, fps)], file, video_fps, 220, wav)
        report = probe(file, expected_frames, video_fps, 2)
        decoded = decode_audio(file, 2)
        anchors = []
        for channel, frames in enumerate(event_frames):
            for frame in frames:
                start = frame * samples_per_frame
                best, corr = correlate(signal[start:start + 960, channel], decoded[start-160:start+1120, channel])
                opposite = np.max(np.abs(decoded[start:start+960, 1 - channel]))
                assert abs(best - 160) <= 1 and corr > .98 and opposite < .08
                anchors.append(dict(channel=channel, frame=frame, offset_samples=best - 160,
                                    r=corr, max_opposite_channel_amplitude=float(opposite)))
        report["audio_anchors"] = anchors
        raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(file), "-an",
                                       "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"])
        pixels = np.frombuffer(raw, dtype=np.uint8).reshape(expected_frames, 220, 440).astype(np.int16)
        delta = np.mean(np.abs(pixels - pixels[0]), axis=(1, 2))
        threshold = max(.10, float(np.max(delta[:video_fps * 10 // 25])) * 2)
        first_visual_change = int(np.flatnonzero(delta > threshold)[0])
        report["first_visual_change_s"] = first_visual_change / video_fps
        assert .44 <= first_visual_change / video_fps <= .68
        result[str(video_fps)] = report
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result = {"synthetic": synthetic(args.output), "media": {}}
    phase3 = args.output.parent
    for folder in (args.output / "integration-val", args.output / "integration-test", phase3 / "validation",
                   phase3 / "test"):
        for label in ("flame", "kian", "flame-vs-kian"):
            file = folder / f"{label}.mp4"
            result["media"][str(file)] = probe(file, 400, 25, 2)
            result["media"][str(file)]["audio_anchors"] = conversation_audio(file, folder / "conversation.wav")
    for path, frames in (("validation/actuator-groups.mp4", 112), ("validation/human-vs-flame-vs-kian.mp4", 112),
                         ("eye-review/p1125-eye-source-vs-fit.mp4", 30)):
        file = phase3 / path
        result["media"][str(file)] = probe(file, frames, 25, 1)
    (args.output / "media.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Synthetic 25 and 30 fps tests and", len(result["media"]), "conversation videos passed")


if __name__ == "__main__":
    main()
