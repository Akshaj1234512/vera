"""head-face-v1: DyaPlex face-v1 plus neck/head-only codes, so the tower also plans neck posture (no arms)."""
from argparse import Namespace
from dataclasses import replace
import unittest

import numpy as np
import torch

from dyaplex import config as C, layout
from dyaplex.generate import Session
from dyaplex.rig import head_channels
from dyaplex.rotations import axis_angle_to_6d
from dyaplex.tower import MotionTower
from dyaplex.train_tower import configs


class HeadFace(unittest.TestCase):
    def codes(self, rng, frames):
        head = rng.integers(C.PART_BAND["head"], C.PART_BAND["head"] + C.CODEBOOK_SIZE, (frames, 2))
        face = rng.integers(C.PART_BAND["face"], C.PART_BAND["face"] + C.CODEBOOK_SIZE, (frames, 4))
        return np.concatenate((head, face), 1)

    def test_layout_round_trip_and_bands(self):
        spec = layout.HEAD_FACE
        self.assertEqual((spec.codes, spec.step), (6, 14))
        self.assertEqual(C.PART_DIM["head"], 14)          # neck 6D + head 6D + gaze yaw/pitch
        self.assertEqual(C.K, 22)                       # reference layout unchanged
        self.assertEqual(layout.REFERENCE.parts, C.PARTS)
        rng = np.random.default_rng(0)
        a, b = self.codes(rng, 5), self.codes(rng, 5)
        self.assertTrue(layout.in_band(a, spec))
        self.assertFalse(layout.in_band(a[:, ::-1], spec))
        seq = layout.interleave(a, b, spec)
        np.testing.assert_array_equal(layout.deinterleave(seq, spec)[1], b)
        labels, bands = layout.targets(seq, "all", "B", spec)
        self.assertEqual((labels >= 0).sum(), 30)
        self.assertEqual(set(bands[labels >= 0]), {C.band_index("head"), C.band_index("face")})

    def test_frame_valid_needs_body_and_face(self):
        body, face = np.array([1, 1, 0, 0], bool), np.array([1, 0, 1, 0], bool)
        np.testing.assert_array_equal(layout.frame_valid(layout.HEAD_FACE, body, face), [1, 0, 0, 0])
        np.testing.assert_array_equal(layout.frame_valid(layout.FACE, body, face), face)

    def test_override_keeps_motion_window_in_frames(self):
        args = Namespace(config="face-pilot", motion_layout="head-face-v1", variant=None, ablation="none",
                         iterations=None, batch_size=None, state_offset=0)
        _, tower, _ = configs(args)
        base = C.FACE_PILOT["tower"]
        self.assertEqual(tower.motion_layout, "head-face-v1")
        self.assertEqual(tower.window_tokens // layout.HEAD_FACE.step, base.window_tokens // layout.FACE.step)
        with self.assertRaises(ValueError):
            configs(Namespace(**{**vars(args), "motion_layout": "reference"}))

    def test_tower_samples_in_band_rollout(self):
        cfg = replace(C.FACE_FIXTURE["tower"], motion_layout="head-face-v1", window_tokens=56)
        torch.manual_seed(0)
        model = MotionTower(cfg).eval()
        rng = np.random.default_rng(1)
        partner = self.codes(rng, 6)
        speech = [torch.randn(1, len(partner), cfg.speech_dim) for _ in range(cfg.layers)]
        session = Session(model, speech, C.SampleConfig(), seed=0)
        agent = np.stack([session.step_frame(row if f != 2 else None, partner_missing=f == 2)[1]
                          for f, row in enumerate(partner)])
        self.assertEqual(agent.shape, (6, 6))
        self.assertTrue(layout.in_band(agent, layout.HEAD_FACE))

    def test_head_part_is_the_neck_and_head_columns(self):
        upper = np.arange(len(C.UPPER_JOINTS) * 6)
        np.testing.assert_array_equal(upper[list(C.HEAD_COLS)], np.r_[18:24, 36:42])  # joints 12 and 15

    def test_head_decode_turns_neck_rotation_into_head_yaw(self):
        frames = 50
        aa = np.zeros((frames, len(C.HEAD_JOINTS), 3))
        yaw = np.radians(np.linspace(-10, 10, frames))
        aa[:, C.HEAD_JOINTS.index(12), 1] = yaw          # SMPL y is up: rotation about y turns the head
        gaze = np.column_stack((np.linspace(-0.5, 0.5, frames), np.full(frames, 2.0)))
        raw = np.column_stack((axis_angle_to_6d(aa).reshape(frames, -1), gaze))
        self.assertEqual(raw.shape[1], C.PART_DIM["head"])
        stats = {"mean": np.zeros(raw.shape[1]), "std": np.ones(raw.shape[1])}
        head, fields = head_channels(raw, stats)
        self.assertEqual(head.shape, (frames, 5))
        np.testing.assert_allclose(head[:, 3], gaze[:, 0], atol=1e-6)
        np.testing.assert_allclose(head[:, 4], 1.0)       # gaze clipped to the [-1, 1] channel range
        np.testing.assert_allclose(fields["head_deg"][:, 0], np.degrees(yaw), atol=1e-6)
        np.testing.assert_allclose(fields["head_deg"][:, 1:], 0, atol=1e-6)
        self.assertGreater(head[-1, 0], head[0, 0])


if __name__ == "__main__":
    unittest.main()


class HeadSmoothing(unittest.TestCase):
    def test_causal_low_pass_keeps_steps_and_removes_jitter(self):
        from dyaplex.rig import smooth_head
        x = np.zeros((100, 5), np.float32)
        x[50:] = 0.5
        y = smooth_head(x)
        np.testing.assert_array_equal(y[:50], 0)                       # causal: nothing before the step
        self.assertGreater(y[-1, 0], 0.49)                             # settles on the step
        self.assertLess(y[51, 0], y[51, 3])                            # neck slower than the eyes
        jitter = np.random.default_rng(0).choice([-0.2, 0.2], (200, 5)).astype(np.float32)
        self.assertLess(np.abs(np.diff(smooth_head(jitter), axis=0)).mean(), 0.5 * np.abs(np.diff(jitter, axis=0)).mean())


class MissingGaze(unittest.TestCase):
    def test_participant_without_gaze_gets_neutral_gaze_and_no_head_part(self):
        import tempfile
        from pathlib import Path
        from dyaplex.prepare import has_part, load_part
        with tempfile.TemporaryDirectory() as tmp:
            prepared = Path(tmp)
            (prepared / "parts" / "upper").mkdir(parents=True)
            (prepared / "parts" / "gaze").mkdir()
            upper = np.random.default_rng(0).normal(size=(10, C.PART_DIM["upper"])).astype(np.float16)
            np.save(prepared / "parts" / "upper" / "a.npy", upper)
            np.save(prepared / "parts" / "upper" / "b.npy", upper)
            np.save(prepared / "parts" / "gaze" / "a.npy", np.ones((10, C.GAZE_DIM), np.float32))
            self.assertTrue(has_part(prepared, "head", "a"))
            self.assertFalse(has_part(prepared, "head", "b"))
            head = load_part(prepared, "head", "b")
            self.assertEqual(head.shape, (10, C.PART_DIM["head"]))
            np.testing.assert_array_equal(head[:, -C.GAZE_DIM:], 0)
            np.testing.assert_array_equal(head[:, :-C.GAZE_DIM], upper[:, list(C.HEAD_COLS)])
