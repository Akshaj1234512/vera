"""The open_teacher sine adapter satisfies the machine-checked teacher contract."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from speech_ai.audio import extract, load_tracks, write_wav
from speech_ai.gr_data import load_teacher
from speech_ai.gr_model import CHANNELS

from open_teacher.sine import JAW, write_teacher

RATE = 24000
SECONDS = 2.0


def synth_wav(path: Path, freq: float) -> None:
    t = np.arange(int(RATE * SECONDS)) / RATE
    write_wav(path, 0.3 * np.sin(2 * np.pi * freq * t), RATE)


class SineTeacherTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.partner, self.agent = root / "partner.wav", root / "agent.wav"
        synth_wav(self.partner, 220)
        synth_wav(self.agent, 330)
        self.out = root / "teacher.npz"
        write_teacher(self.partner, self.agent, False, self.out)

    def tearDown(self):
        self.tmp.cleanup()

    def test_pipeline_loader_accepts_the_file(self):
        source = load_teacher(self.out, None)
        self.assertEqual(source.values.shape[1], len(CHANNELS))
        self.assertTrue(source.valid.all())

    def test_timestamps_match_the_canonical_audio_clock(self):
        audio = extract(*load_tracks(self.partner, self.agent, False))
        with np.load(self.out) as data:
            np.testing.assert_array_equal(data["time_s"], audio.time_s)

    def test_only_jaw_moves_and_it_is_sinusoidal(self):
        freq, amplitude = 4.0, 0.5
        with np.load(self.out) as data:
            human = data["human"]
            for k, name in enumerate(CHANNELS):
                if k == JAW:
                    continue
                self.assertTrue((human[:, k] == 0).all(), f"{name} should be motionless")
            time_s = data["time_s"]
            expected = 0.5 + amplitude * np.sin(2 * np.pi * freq * time_s)
            np.testing.assert_allclose(human[:, JAW], expected, atol=1e-6)
            self.assertTrue((np.abs(human) <= 1).all())

    def test_negative_control_loader_rejects_wrong_channel_order(self):
        with np.load(self.out) as data:
            corrupted = dict(data.items())
        channels = list(corrupted["channels"])
        channels[0], channels[1] = channels[1], channels[0]
        corrupted["channels"] = np.array(channels)
        bad = Path(self.tmp.name) / "corrupted.npz"
        np.savez_compressed(bad, **corrupted)
        with self.assertRaises(ValueError):
            load_teacher(bad, None)


if __name__ == "__main__":
    unittest.main()
