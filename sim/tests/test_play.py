"""tools/play.py: trajectory in, mp4 (optionally with audio) out."""
import json
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

PLAY = Path(__file__).resolve().parents[1] / "tools" / "play.py"
pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                                reason="needs ffmpeg/ffprobe")


def streams(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,duration,nb_frames",
                          "-of", "json", str(path)], check=True, capture_output=True, text=True).stdout
    return {s["codec_type"]: s for s in json.loads(out)["streams"]}


def run(*args):
    return subprocess.run([sys.executable, str(PLAY), *map(str, args)], check=True, capture_output=True, text=True)


def test_npy_to_mp4(tmp_path):
    traj = np.zeros((20, 16))
    traj[:, 11] = np.linspace(0, 1, 20)                    # jaw opens
    np.save(tmp_path / "t.npy", traj)
    run(tmp_path / "t.npy", "--fps", 20, "--out", tmp_path / "a.mp4", "--width", 320, "--height", 240,
        "--positions-out", tmp_path / "reached.npy")
    s = streams(tmp_path / "a.mp4")
    assert int(s["video"]["nb_frames"]) == 20 and "audio" not in s
    reached = np.load(tmp_path / "reached.npy")
    assert reached.shape == (20, 16) and reached[-1, 11] > 0.5


def test_csv_with_header_and_audio(tmp_path):
    rows = ["jaw,eye_yaw_L,eye_yaw_R"] + [f"{0.5 * (i % 2)},0.3,0.3" for i in range(15)]
    (tmp_path / "t.csv").write_text("\n".join(rows) + "\n")
    with wave.open(str(tmp_path / "a.wav"), "wb") as w:      # 2 s of silence, longer than the video
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\0\0" * 16000)
    run(tmp_path / "t.csv", "--fps", 15, "--out", tmp_path / "b.mp4", "--audio", tmp_path / "a.wav",
        "--width", 320, "--height", 240)
    s = streams(tmp_path / "b.mp4")
    assert int(s["video"]["nb_frames"]) == 15
    assert float(s["audio"]["duration"]) == pytest.approx(1.0, abs=0.05)   # cut to the video


def test_rejects_bad_shape(tmp_path):
    np.save(tmp_path / "bad.npy", np.zeros((5, 15)))
    with pytest.raises(subprocess.CalledProcessError) as e:
        run(tmp_path / "bad.npy", "--fps", 10, "--out", tmp_path / "x.mp4")
    assert "expected shape" in e.value.stderr
