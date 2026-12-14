"""Focused invariants for Phase 10B offline head stabilization."""

import unittest

import numpy as np

from .head import stabilize_pose


class StabilizationTests(unittest.TestCase):
    def test_reduces_jitter_without_affecting_mouth_or_original(self):
        n = 125
        motion = np.zeros((n, 108), dtype=np.float64)
        t = np.arange(n) / 25
        motion[:, 100] = 0.16 * np.sin(2 * np.pi * 0.7 * t)
        motion[:, 101] = 0.04 * (-1.) ** np.arange(n)
        motion[:, 104] = 0.03 * (-1.) ** np.arange(n)
        motion[:, 103] = np.linspace(0, .18, n)
        motion[:, 0] = np.linspace(-1, 1, n)
        original = motion.copy()
        after = stabilize_pose(motion)
        np.testing.assert_array_equal(motion, original)
        np.testing.assert_array_equal(after[:, :100], original[:, :100])
        np.testing.assert_array_equal(after[:, 103], original[:, 103])
        self.assertLess(np.max(np.abs(np.diff(after[:, 101]))), .3 * np.max(np.abs(np.diff(motion[:, 101]))))
        self.assertGreater(np.ptp(after[:, 100]), .90 * np.ptp(original[:, 100]))

    def test_nonfinite_rejected_and_disabled_is_identity(self):
        x = np.zeros((10, 108))
        np.testing.assert_array_equal(x, stabilize_pose(x, sigma_frames=0))
        x[2, 0] = np.nan
        with self.assertRaises(ValueError):
            stabilize_pose(x)


if __name__ == "__main__":
    unittest.main()
