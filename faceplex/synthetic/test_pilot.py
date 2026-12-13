"""Focused checks on cross-feeding, PLRS selection and training exclusion."""

from unittest import TestCase

import numpy as np
import torch

from .audit import load_pair
from .select import audio_windows, select, vertices_at_30hz
from .selfplay import ROOT, exchange
from ..baseline.data import MotionDataset


class SmallPipelineTests(TestCase):
    def test_causal_exchange(self):
        class Stub:
            step_index = 0

            def step(self, incoming):
                self.last_hidden = torch.zeros(2, 4096)
                self.step_index += 1
                return torch.cat((torch.zeros(2, 1, 1, dtype=torch.long), incoming.flip(0) + self.step_index), 1)

        silence = torch.zeros(2, 8, 1, dtype=torch.long)
        silence[1] = 2
        codes, text, hidden, peer = exchange(Stub(), silence, 4)
        self.assertEqual(hidden.shape, (2, 4, 4096))
        self.assertEqual(text.shape, (2, 4))
        torch.testing.assert_close(peer[:, :, :1], silence)
        torch.testing.assert_close(peer[:, :, 1:], codes.flip(0)[:, :, :-1])

    def test_window_clock_and_threshold(self):
        frame = np.arange(5, dtype=np.float32).reshape(-1, 1, 1)
        np.testing.assert_allclose(vertices_at_30hz(frame, 6).ravel(), [0, 5/6, 10/6, 2.5, 20/6, 4])
        total, active, mels = audio_windows(np.zeros(16000, dtype=np.float32), np.ones(25, dtype=bool), .01)
        self.assertEqual(total, 6)
        self.assertFalse(active.any())
        self.assertIsNone(mels)
        self.assertEqual(select([None, -.01, .22, .22], .22), (2, False))
        self.assertEqual(select([.25, .12], .22), (0, True))
        self.assertEqual(select([None, None], .22), (None, False))

    def test_real_pilot_layout_remains_diagnostic(self):
        pair, _, selection = load_pair(ROOT/"synthetic-001")
        self.assertEqual(pair.features.shape, (2, 300, 4096))
        self.assertEqual(pair.motion.shape, (2, 300, 2, 108))
        self.assertFalse(pair.valid.any() or selection["eligible"])
        with self.assertRaisesRegex(ValueError, "no valid motion supervision"):
            MotionDataset([pair])
