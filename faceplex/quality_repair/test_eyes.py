"""Behavior checks for the opt-in Kian procedural blink baseline."""

import unittest

import numpy as np

from .eyes import blink_envelope, add_physical_blinks


class BlinkTests(unittest.TestCase):
    def test_deterministic_smooth_with_idle_intervals(self):
        a,t=blink_envelope(1000,seed=35)
        b,u=blink_envelope(1000,seed=35)
        np.testing.assert_array_equal(a,b)
        self.assertEqual(t,u)
        self.assertGreater(len(t),2)
        self.assertGreater(np.count_nonzero(a==0),900)
        self.assertLessEqual(float(a.max()),.8)
        self.assertLessEqual(float(np.max(np.abs(np.diff(a)))),.8)

    def test_changes_only_eye_lid_channels(self):
        from ..simulator.motion import load_head
        head=load_head()
        raw=np.tile(head.model.key_ctrl[0],(500,1))
        after,times=add_physical_blinks(raw,head,seed=70)
        other=[i for i in range(head.model.nu) if i not in [head.act_id['eyelid_l'],head.act_id['eyelid_r']]]
        np.testing.assert_array_equal(after[:,other],raw[:,other])
        self.assertGreater(len(times),0)
        self.assertTrue(np.all(after<=head.model.actuator_ctrlrange[:,1]))
        self.assertTrue(np.all(after>=head.model.actuator_ctrlrange[:,0]))


if __name__ == "__main__":
    unittest.main()
