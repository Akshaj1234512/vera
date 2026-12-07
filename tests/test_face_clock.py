import unittest

import numpy as np

from speech_ai.face_clock import FaceSink, FaceTarget
from speech_ai.embodiment import CHANNELS
from speech_ai.gaze import DirectionCue, GazeController


class FaceClock(unittest.TestCase):
    def test_future_late_invalid_slew_and_reset(self):
        sink = FaceSink('fixed-neck-pitch')
        q = np.ones(27)
        self.assertFalse(sink.step(0.00, FaceTarget(0.00, 0.02, q))[1])
        posed, fresh = sink.step(0.04, FaceTarget(0.00, 0.02, q))
        self.assertTrue(fresh)
        self.assertEqual(posed[1], 0)
        self.assertAlmostEqual(posed[0], 0.08)
        stale, fresh = sink.step(0.16, FaceTarget(0.03, 0.18, q))
        self.assertFalse(fresh)
        np.testing.assert_array_equal(stale, sink.neutral)
        self.assertFalse(sink.step(0.18, FaceTarget(0.18, 0.18, q * np.nan))[1])
        sink.reset()
        self.assertFalse(sink.step(0.0)[1])

    def test_direction_is_causal_and_does_not_change_articulation(self):
        cue = DirectionCue(.05, .15, .25, -.2)
        active = FaceSink('fixed-neck', gaze=GazeController())
        plain = FaceSink('fixed-neck')
        jaw = CHANNELS.index('jaw_open')
        eye = CHANNELS.index('left_eye_yaw')
        target = np.zeros(len(CHANNELS))
        target[jaw] = .1
        for step in range(14):
            sec = step / 20
            sample = FaceTarget(sec, sec, target)
            q, _ = active.step(sec, sample, direction=cue)
            self.assertEqual(q[jaw], plain.step(sec, sample)[0][jaw])
            np.testing.assert_array_equal(q[:3], 0)
            self.assertEqual(active.gaze.active, .15 <= sec <= .25)
            if sec < .15:
                self.assertEqual(q[eye], 0)
            if sec == .25:
                self.assertGreater(q[eye], .08)
        self.assertLess(q[eye], .02)
        active.reset()
        self.assertFalse(active.gaze.active)
        np.testing.assert_array_equal(active.step(0)[0], 0)
