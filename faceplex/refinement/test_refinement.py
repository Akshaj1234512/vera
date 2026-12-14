"""Focused checks for geometry, acoustic timing and causal reaction controls."""

import unittest

import numpy as np
import torch

from .articulation import context
from .geometry import Mouth, audio_features
from .routing import controls
from ..adaptor.flame import DEFAULT_MODELS, Flame


class RefinementTests(unittest.TestCase):
    @unittest.skipUnless((DEFAULT_MODELS/"unils/assets/flame_2020.pt").is_file(),"FLAME 2020 asset required")
    def test_mouth_value_and_gradient_parity(self):
        torch.manual_seed(197)
        full=Flame()
        reduced=Mouth(full)
        shape=torch.randn(8,300)*.2
        pose=torch.randn(8,101)*.35
        pose[:,100]=torch.linspace(.005,.32,8)
        pose.requires_grad_()
        actual=reduced.vertices(shape,pose)
        reference=full.model(shape=shape,expression=pose[:,:100],jaw_pose=pose[:,100:])[:,reduced.indices]
        torch.testing.assert_close(actual,reference,atol=1e-7,rtol=1e-6)
        weight=torch.randn_like(actual)
        d1,=torch.autograd.grad((actual*weight).sum(),pose)
        d2,=torch.autograd.grad((reference*weight).sum(),pose)
        torch.testing.assert_close(d1,d2,atol=2e-6,rtol=1e-4)

    def test_acoustic_prefix_and_target_rate(self):
        audio=torch.randn(40*640)
        changed=audio.clone()
        changed[20*640:]=0
        a,b=(context(audio_features(wave)) for wave in (audio,changed))
        self.assertEqual(a.shape,(40,432))
        torch.testing.assert_close(a[:18],b[:18])
        self.assertFalse(torch.equal(a[20:],b[20:]))

    def test_reaction_filter_is_causal_and_bounded(self):
        a=np.tile([.1,.8,.05,.05],(100,1))
        state=np.zeros(100,dtype=int)
        cfg=dict(thresholds=[.6,.6,.6],confirm=2,minimum=3,maximum=8,cooldown=3)
        expected=controls(a,state,**cfg)
        changed=a.copy()
        changed[30:]=[.9,.03,.03,.04]
        observed=controls(changed,state,**cfg)
        np.testing.assert_array_equal(expected[:30],observed[:30])
        self.assertEqual(expected[0,0],0)
        self.assertEqual(expected[1,0],1)
        self.assertEqual(expected[9,0],0)
        self.assertLessEqual(expected[:,2].max(),14)


if __name__=="__main__":
    unittest.main()
