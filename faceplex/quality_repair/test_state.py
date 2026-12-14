"""Invariants for stereo speech-state inference in prerecorded conversations."""

import unittest

import numpy as np

from .state import speaking_frames, repair_router_state


class SpeakerStateTests(unittest.TestCase):
    def test_own_role_and_silence_independent(self):
        pcm = np.zeros((2, 100 * 640), dtype=np.float32)
        pcm[0, 15*640:31*640] = .02
        pcm[1, 65*640:81*640] = .05
        a = speaking_frames(pcm, role=0)
        b = speaking_frames(pcm, role=1)
        self.assertTrue(a[20])
        self.assertFalse(b[20])
        self.assertFalse(a[75])
        self.assertTrue(b[75])
        self.assertFalse(a[45])
        self.assertFalse(b[45])

    def test_semantics_preserved_and_frame_clocks_validated(self):
        pcm = np.zeros((2, 20 * 640), dtype=np.float32)
        pcm[0, 6*640:9*640] = .05
        ticks = np.arange(30).reshape(10, 3)
        original = ticks.copy()
        actual = repair_router_state(ticks, pcm)
        np.testing.assert_array_equal(actual[:, 0], original[:, 0])
        np.testing.assert_array_equal(actual[:, 2], original[:, 2])
        self.assertEqual(actual[3,1],1)
        np.testing.assert_array_equal(ticks, original)
        with self.assertRaises(ValueError):
            speaking_frames(pcm[:, :-1])


if __name__ == "__main__":
    unittest.main()
