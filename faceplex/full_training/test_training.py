"""Exercise geometry-mask and event timing invariants for Phase 10B."""

import unittest

import numpy as np
import torch

from .evaluate import event_match, segments
from .losses import closure_loss, gap_targets
from ..refinement.geometry import Mouth


class FullTrainingTests(unittest.TestCase):
    def test_open_and_close_targets_mask_unreliable_frames(self):
        class Geometry:
            aperture=staticmethod(Mouth.aperture)
        reference=torch.zeros((1,4,29,3))
        reference[0,1,[22,23,24],1]=5.
        reference[0,2,[22,23,24],1]=5.
        reference[0,3,[22,23,24],2]=3.
        valid=torch.tensor([[True,True,False,True]])
        _,close,opened=gap_targets(Geometry,reference,valid)
        self.assertEqual(close.tolist(),[[True,False,False,False]])
        self.assertEqual(opened.tolist(),[[False,True,False,False]])
        candidate=reference.clone()
        candidate[0,0,[22,23,24],1]=4.
        candidate[0,2,[22,23,24],1]=12.
        candidate.requires_grad_()
        error=closure_loss(Geometry,candidate,reference,valid)
        self.assertGreater(float(error),0.)
        error.backward()
        self.assertTrue(candidate.grad[0,0].any())
        self.assertFalse(candidate.grad[0,2].any())

    def test_does_not_treat_a_single_frame_as_a_sustained_closure(self):
        self.assertEqual(segments(np.array([False,True,False,True,True,False])),[(3,5)])

    def test_event_uses_each_prediction_at_most_once(self):
        result=event_match([(10,14),(14,17)],[(11,16)])
        self.assertEqual(len(result),1)
        self.assertEqual(result[0]["close_delta_ms"],40)
        self.assertEqual(result[0]["release_delta_ms"],80)


if __name__=="__main__":
    unittest.main()
