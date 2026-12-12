"""Phase 2 synthetic regression tests. Real-data checks live in verify.py."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from .manifest import check_samples, select_samples
from .prepare import AUDIO_RATE, SAMPLES_PER_FRAME, prepare
from .verify_plots import head_angles
from .verify_source import correlate


def pair(session=1, start=5, seconds=1, split="train", speakers=("P0001", "P0002")):
    conversation = f"V00_S{session:04}_I00000001"
    return dict(id=f"{conversation}_P####_start_{start:04}", split=split, frames=seconds * 25,
                records=[f"{conversation}_{s}_{start:04}_{start + seconds:04}" for s in speakers])


class PreparationTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "raw/records").mkdir(parents=True)

    def raw_path(self, sample, speaker):
        return self.root / "raw/records" / (sample["records"][speaker] + ".npz")

    def out_path(self, sample):
        return self.root / "prepared" / sample["split"] / (sample["id"] + ".npz")

    def fixture(self, sample, change=None):
        for i in range(2):
            f = sample["frames"]
            motion = np.tile((np.arange(112) + i * 10) / 1000, (f, 1))
            audio, mask = np.zeros(f * SAMPLES_PER_FRAME), np.zeros(f)
            indices = [0, f // 2 + i, f - 1]
            motion[indices, 103] = (0.125, 0.25, 0.375)
            audio[np.array(indices) * SAMPLES_PER_FRAME + i * 11] = (0.125, 0.25, 0.375)
            mask[indices] = 1
            fields = dict(motioncode=motion, audio=audio, speech_mask=mask)
            if change is not None and i == 1:
                change(fields)
            np.savez(self.raw_path(sample, i), **fields)

    def reject(self, change, message):
        sample = pair()
        self.fixture(sample, change)
        with self.assertRaisesRegex(ValueError, message):
            prepare([sample], self.root)
        self.assertFalse(self.out_path(sample).exists())

    def test_one_second_with_begin_end_and_speaker_specific_impulses(self):
        sample = pair()
        self.fixture(sample)
        prepare([sample], self.root)
        with np.load(self.out_path(sample), allow_pickle=False) as result:
            self.assertEqual(result["motion"].shape, (2, 25, 108))
            self.assertEqual(result["audio"].shape, (2, 16000))
            self.assertEqual(int(result["source_start_s"]), 5)
            np.testing.assert_array_equal(result["motion_time_s"], np.arange(25) / 25)
            for i, middle in enumerate((12, 13)):
                np.testing.assert_array_equal(np.flatnonzero(result["audio"][i]),
                                              np.array([0, middle, 24]) * 640 + i * 11)
                np.testing.assert_array_equal(np.flatnonzero(result["speaking"][i]), [0, middle, 24])
                np.testing.assert_array_equal(result["motion"][i, [0, middle, 24], 103], [0.125, 0.25, 0.375])
                expected = (np.array([106, 107, 109, 110]) + i * 10) / 1000
                np.testing.assert_array_equal(result["motion"][i, 0, 104:], expected.astype(np.float32))
            self.assertEqual((result["speaking"][0] & result["speaking"][1]).sum(), 2)
            self.assertTrue(result["speaking"][0, 12] and not result["speaking"][1, 12])
            self.assertTrue(result["speaking"][1, 13] and not result["speaking"][0, 13])

    def test_longer_41_second_conversation(self):
        sample = pair(seconds=41)
        self.fixture(sample)
        prepare([sample], self.root)
        with np.load(self.out_path(sample)) as output:
            self.assertEqual(output["audio"].shape, (2, 41 * AUDIO_RATE))
            self.assertEqual(output["motion"].shape, (2, 1025, 108))
            self.assertEqual(output["motion_time_s"][-1], 40.96)

    def test_silent_audio_retained(self):
        sample = pair()
        self.fixture(sample, lambda f: f.update(audio=np.zeros(16000), speech_mask=np.zeros(25)))
        prepare([sample], self.root)
        with np.load(self.out_path(sample)) as output:
            self.assertFalse(np.any(output["audio"][1]))
            self.assertFalse(np.any(output["speaking"][1]))

    def test_missing_audio(self):
        self.reject(lambda f: f.pop("audio"), "audio")

    def test_missing_motion_columns(self):
        self.reject(lambda f: f.update(motioncode=f["motioncode"][:, :111]), "shape")

    def test_missing_mask(self):
        self.reject(lambda f: f.pop("speech_mask"), "speech_mask")

    def test_short_audio_by_one_sample(self):
        self.reject(lambda f: f.update(audio=f["audio"][:-1]), "expected motion/audio/mask")

    def test_long_audio_by_one_sample(self):
        self.reject(lambda f: f.update(audio=np.r_[f["audio"], 0]), "expected motion/audio/mask")

    def test_missing_last_motion_frame(self):
        self.reject(lambda f: f.update(motioncode=f["motioncode"][:-1]), "expected motion/audio/mask")

    def test_empty_motion(self):
        self.reject(lambda f: f.update(motioncode=f["motioncode"][:0]), "expected motion/audio/mask")

    def test_unexpected_audio_rate(self):
        self.reject(lambda f: f.update(audio_rate=24000), "incompatible audio_rate")

    def test_unexpected_frame_rate(self):
        self.reject(lambda f: f.update(motion_fps=30), "incompatible motion_fps")

    def test_invalid_audio_shape(self):
        self.reject(lambda f: f.update(audio=f["audio"].reshape(-1, 1)), "shape")

    def test_non_numeric_motion(self):
        self.reject(lambda f: f.update(motioncode=f["motioncode"].astype(str)), "dtype")

    def test_audio_outside_pcm_range(self):
        self.reject(lambda f: f["audio"].fill(1.01), "Unusable")

    def test_corrupt_record_has_path_and_preserves_old_output(self):
        sample = pair()
        self.fixture(sample)
        prepare([sample], self.root)
        original = self.out_path(sample).read_bytes()
        broken = self.raw_path(sample, 1)
        broken.write_bytes(b"PK\x03\x04truncated")
        with self.assertRaisesRegex(ValueError, broken.name):
            prepare([sample], self.root)
        self.assertEqual(self.out_path(sample).read_bytes(), original)

    def test_nonfinite_data(self):
        def invalid(f):
            f["motioncode"][0, 0] = np.nan
            f["audio"][0] = np.inf
        self.reject(invalid, "Unusable")

    def test_float32_overflow(self):
        self.reject(lambda f: f["motioncode"].fill(1e39), "Unusable")

    def test_repeat_multi_pair_and_no_raw_writes(self):
        first, second = pair(), pair(session=2, speakers=("P0003", "P0004"))
        self.fixture(first)
        self.fixture(second, lambda f: f["motioncode"].fill(0.875))
        raw = {p: p.read_bytes() for p in (self.root / "raw/records").glob("*.npz")}
        prepare([first, second], self.root)
        prior = {p: p.read_bytes() for p in (self.root / "prepared/train").glob("*.npz")}
        prepare([second, first], self.root)
        for p, contents in {**raw, **prior}.items():
            self.assertEqual(p.read_bytes(), contents)
        with np.load(self.out_path(second)) as result:
            self.assertTrue(np.all(result["motion"][1] == 0.875))

    def test_interrupted_write_keeps_completed_output_clean_and_is_retryable(self):
        first, second = pair(), pair(session=2, speakers=("P0003", "P0004"))
        self.fixture(first)
        self.fixture(second)
        real_save = np.savez_compressed

        def interrupted(file, **fields):
            if fields["record_keys"] == second["records"]:
                file.write(b"partial output")
                raise KeyboardInterrupt
            return real_save(file, **fields)

        with patch("faceplex.real_motion.prepare.np.savez_compressed", side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt):
                prepare([first, second], self.root)
        folder = self.out_path(first).parent
        self.assertEqual(list(folder.iterdir()), [self.out_path(first)])
        before = self.out_path(first).read_bytes()
        prepare([first, second], self.root)
        self.assertEqual(self.out_path(first).read_bytes(), before)
        self.assertTrue(self.out_path(second).exists())


class ManifestTest(unittest.TestCase):
    def test_duplicate_pair(self):
        sample = pair()
        with self.assertRaisesRegex(ValueError, "duplicate pair"):
            check_samples([sample, sample])

    def test_original_conversation_in_two_splits(self):
        with self.assertRaisesRegex(ValueError, "conversation"):
            check_samples([pair(), pair(start=7, split="test", speakers=("P0003", "P0004"))])

    def test_participant_alias_leak(self):
        with self.assertRaisesRegex(ValueError, "speaker P0001"):
            check_samples([pair(), pair(session=2, split="test", speakers=("P0001A", "P0003"))])

    def test_wrong_released_split_cannot_be_frozen_on_extension(self):
        sample = pair(split="test")
        index = {"train": {}, "val": {}, "test": {sample["id"]: [*sample["records"], sample["frames"]]}}
        with self.assertRaisesRegex(ValueError, "does not match the pinned index"):
            select_samples(index, {"train": 1, "val": 0, "test": 0}, [{**sample, "split": "train"}])

    def test_paired_window_offsets_must_match(self):
        sample = pair()
        sample["records"][1] = pair(start=6)["records"][1]
        with self.assertRaisesRegex(ValueError, "does not share"):
            check_samples([sample])

    def test_waveform_lag_estimator_detects_known_offset(self):
        rng = np.random.default_rng(72)
        tone = rng.standard_normal(1000)
        result = correlate(tone, np.r_[rng.standard_normal(43), 2 * tone + 0.2, rng.standard_normal(53)])
        self.assertEqual(result[0], 43)
        self.assertAlmostEqual(result[1], 1.0)

    def test_illustrative_head_angles_keep_axis_and_sign(self):
        rotation_vectors = np.array([[0, 0, 0], [-0.2, 0, 0], [0, 0.35, 0], [0, 0, -0.4]])
        np.testing.assert_allclose(head_angles(rotation_vectors), rotation_vectors[:, [1, 0, 2]], atol=1e-12)
