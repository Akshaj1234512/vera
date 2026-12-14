"""Differentiable head-local FLAME oral geometry with an exact jaw-only skinning path."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..adaptor.flame import Flame
from ..lip_sync.vocaset import mouth_region


ROOT = Path("data/faceplex/phase10a2")
VOCA = ROOT.parent/"phase75/vocaset-derived"
LIPS = slice(9,29)


class Mouth(nn.Module):
    def __init__(self, flame=None):
        super().__init__()
        flame = flame or Flame()
        model = flame.model
        if model.parents.tolist()!=[-1,0,1,1,1]:
            raise ValueError("The reduced FLAME path requires the original five-joint hierarchy")
        near = mouth_region(flame)
        oral = near[::max(1,len(near)//160)]
        neutral = model.v_template.detach().numpy()
        # Include chin and outer/inner lips. A sparse upper-face sample limits
        # incidental expression outside the region with speech supervision.
        landmarks = flame.landmark_faces[np.r_[4:13,48:68]]
        anchors = np.flatnonzero(neutral[:,1]>flame.landmarks(neutral)[33,1])[::19]
        indices = np.unique(np.r_[oral, anchors, landmarks.ravel()])
        self.indices = indices
        registrations = {
            "template":model.v_template[indices], "basis":model.shapedirs[indices],
            "pose":model.posedirs[9:18].reshape(9,5023,3)[:,indices],
            "joint_template":model.J_regressor[2]@model.v_template,
            "joint_basis":torch.einsum("v,vcd->cd",model.J_regressor[2],model.shapedirs),
            "jaw_weight":model.lbs_weights[indices,2,None],
            "lm_ids":torch.from_numpy(np.searchsorted(indices,landmarks)),
            "lm_weights":torch.from_numpy(flame.weights[np.r_[4:13,48:68]]).float(),
            "oral":torch.from_numpy(np.searchsorted(indices,oral)),
            "anchors":torch.from_numpy(np.searchsorted(indices,anchors)),
            "g":torch.eye(3),
        }
        for name,value in registrations.items():
            self.register_buffer(name,value)

    def vertices(self, shape, pose):
        beta = torch.cat((shape,pose[..., :100]),dim=-1)
        x = torch.einsum("...d,vcd->...vc",beta,self.basis)+self.template
        joint = torch.einsum("...d,cd->...c",beta,self.joint_basis)+self.joint_template
        a = pose[...,100]
        c,s = a.cos(),a.sin()
        one,zero=torch.ones_like(a),torch.zeros_like(a)
        rot=torch.stack((one,zero,zero,zero,c,-s,zero,s,c),dim=-1).unflatten(-1,(3,3))
        x=x+torch.einsum("...d,dvc->...vc",(rot-self.g).flatten(-2),self.pose)
        delta=x-joint[...,None,:]
        return x + self.jaw_weight*torch.einsum("...ij,...vj->...vi",rot-self.g,delta)

    def landmarks(self, vertices):
        return (vertices[...,self.lm_ids,:]*self.lm_weights[...,None]).sum(-2)

    @staticmethod
    def aperture(landmarks):
        return landmarks[..., [22,23,24],1]-landmarks[..., [28,27,26],1]

    @staticmethod
    def motion(pred):
        return torch.cat((pred[...,:100],pred.new_zeros((*pred.shape[:-1],3)),
                          pred[...,100:],pred.new_zeros((*pred.shape[:-1],4))),dim=-1)


def audio_features(audio):
    """48 log-mel bands at 25 Hz with a window centered on each mesh timestamp."""
    wave = torch.as_tensor(audio,dtype=torch.float32)
    if wave.ndim != 1 or len(wave)<640:
        raise ValueError("Expected one 16 kHz mono audio track")
    end=len(wave)//640*640
    windows=torch.nn.functional.pad(wave[:end],(320,0)).unfold(0,640,640)
    spectrum=torch.fft.rfft(windows*torch.hann_window(640,device=wave.device)).abs().square()/640
    freq=torch.linspace(0,8000,321,device=wave.device)
    mel=2595*torch.log10(1+freq/700)
    marks=torch.linspace(2595*np.log10(1+50/700),2595*np.log10(1+7600/700),50,device=wave.device)
    bands=torch.minimum((mel-marks[:-2,None])/(marks[1:-1,None]-marks[:-2,None]),
                        (marks[2:,None]-mel)/(marks[2:,None]-marks[1:-1,None])).clamp_min(0)
    return torch.log((spectrum@bands.T).clamp_min(1e-8))
