"""Independent checks on split, audio gain, shape targets, and output bounds."""
import unittest
import numpy as np
import torch

from faceplex.refinement.geometry import Mouth
from .viseme_data import manifest, VAL_IDS, EXTRA_TRAIN_IDS, AUDIT_IDS
from .viseme_model import normalize_audio, gate_audio, canonical_target, oral_landmarks, TemporalViseme, infer


class TemporalVisemeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.geo=Mouth()

    def test_split_speaker_and_text_disjoint(self):
        train,val=manifest()
        self.assertFalse({r["subject"] for r in train}&{r["subject"] for r in val})
        self.assertFalse({r["sentence"] for r in train}&{r["sentence"] for r in val})
        self.assertFalse(set(VAL_IDS)&set(EXTRA_TRAIN_IDS))
        self.assertFalse(set(AUDIT_IDS)&set(VAL_IDS+EXTRA_TRAIN_IDS))

    def test_gain_invariance_and_silence(self):
        x=.04*torch.sin(torch.arange(12800)*.08)
        a,_=normalize_audio(x)
        b,_=normalize_audio(x*4)
        torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-7)
        z,_=normalize_audio(torch.zeros_like(x))
        self.assertEqual(float(gate_audio(z).max()),0.)

    def test_shape_normalization_preserves_native_aperture(self):
        shape=torch.randn(1,300)*.2
        pose=torch.zeros(3,101)
        pose[:,100]=torch.tensor([.04,.10,.16])
        template=self.geo.vertices(shape,torch.zeros(1,101))[0]
        mesh=self.geo.vertices(shape.expand(3,-1),pose)
        target,native=canonical_target(self.geo,mesh,template)
        torch.testing.assert_close(self.geo.aperture(target),native,rtol=0,atol=1e-5)

    def test_temporal_inference_is_bounded_and_silent(self):
        model=TemporalViseme().eval()
        x=torch.zeros(25,1174); prior=torch.zeros(25,101)
        p=infer(model,self.geo,x,prior,torch.zeros(25),dict(bias=1.,closure=.9,threshold=.35))
        self.assertTrue(torch.isfinite(p).all())
        self.assertLessEqual(float(p[:,100].max()),.201)
        self.assertGreaterEqual(float(p[:,100].min()),0.)
        self.assertLess(float(self.geo.aperture(oral_landmarks(self.geo,p))[:,1].max()),1.)

    def test_physical_correction_changes_only_oral_controls_within_bounds(self):
        from faceplex.adaptor.flame import Flame
        from faceplex.adaptor.physical import PhysicalAdaptor
        from faceplex.adaptor.lip_bottleneck import Geometry
        from faceplex.simulator.motion import load_head
        from .viseme_physical import bounded_correction
        rig=load_head()
        adaptor=PhysicalAdaptor(Flame(),rig)
        geom=Geometry(rig,adaptor.robot_ids[[*range(8),24]])
        p=torch.zeros(5,101)
        p[:,100]=torch.tensor([.04,.12,.16,.07,.04])
        q=adaptor.adapt(Mouth.motion(p).numpy())
        q[:,rig.act_id["neck_yaw"]]=np.linspace(-.1,.1,len(q))
        original=q.copy()
        target=self.geo.aperture(oral_landmarks(self.geo,p)).numpy().clip(0)*adaptor.scale
        repaired=bounded_correction(geom,q,target,strength=1.,close_strength=1.,tau=.025,preview=1,offset=2.)
        keep=np.ones(q.shape[1],dtype=bool);keep[geom.controls]=False
        np.testing.assert_array_equal(q,original)
        np.testing.assert_array_equal(repaired[:,keep],q[:,keep])
        low,high=rig.model.actuator_ctrlrange.T
        self.assertTrue(np.isfinite(repaired).all())
        self.assertTrue((repaired>=low-1e-7).all() and (repaired<=high+1e-7).all())


if __name__=="__main__":
    unittest.main()
