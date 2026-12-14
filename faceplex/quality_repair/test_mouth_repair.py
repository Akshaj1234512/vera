"""Focused invariants for the experimental aperture correction."""
import unittest
import torch

from faceplex.refinement.geometry import Mouth
from .mouth_repair import active_level, gaps, normalize, solve, speech_gate


class MouthRepairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.geo=Mouth()

    def test_gain_tracks_amplitude_without_inventing_speech(self):
        audio=torch.sin(torch.arange(640*20)*.1)*.14
        normalized,gain=normalize(audio,.024)
        self.assertLess(gain,1.)
        self.assertAlmostEqual(active_level(normalized),.024,places=5)
        silent,gain=normalize(torch.zeros_like(audio),.024)
        self.assertEqual(gain,1.)
        self.assertEqual(float(speech_gate(silent).max()),0.)

    def test_geometry_solver_tracks_aperture_and_bounds(self):
        p=torch.zeros(8,101)
        target=torch.tensor([.5,1.,3.,5.,8.,12.,15.,.5])
        gate=torch.ones(8)
        out=solve(self.geo,p,target,gate)
        actual=gaps(self.geo,out)
        torch.testing.assert_close(actual[:,1],target,rtol=0,atol=.12)
        self.assertGreaterEqual(float(out[:,100].min()),0.)
        self.assertLessEqual(float(out[:,100].max()),.201)
        self.assertGreaterEqual(float(actual.min()),-.51)

    def test_silence_discards_expressions_and_remains_nearly_closed(self):
        torch.manual_seed(3)
        p=torch.randn(8,101).clamp(-3,3)
        out=solve(self.geo,p,torch.full((8,),.5),torch.zeros(8))
        self.assertEqual(float(out[:,:100].abs().max()),0.)
        self.assertLess(float(gaps(self.geo,out)[:,1].max()),1.)


if __name__=="__main__":
    unittest.main()
