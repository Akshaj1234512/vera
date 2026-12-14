"""Motion flow, causal event classification and verified geometry supervision."""

import torch
from torch import nn
from torch.nn import functional as F

from ..behavior_router.model import LAMBDA_ROUTE
from ..motion_generator.model import component_values, training_path
from ..motion_generator.train import masked_loss
from ..refinement.articulation import objective as oral_objective
from ..training_preparation.train import derivative_terms


def balanced_average(values, mask):
    return (values*mask).sum()/mask.sum().clamp_min(1)


def gap_targets(geo, landmarks, valid):
    signed=geo.aperture(landmarks)
    upper,lower=landmarks[..., [22,23,24],:],landmarks[..., [28,27,26],:]
    good_depth=((upper-lower)[...,2].abs()<=2.5).all(-1)
    near=(signed.max(-1).values<=1.5)&(signed.min(-1).values>=-.5)&good_depth&valid
    opened=(signed[...,1]>=3.)&valid
    return signed,near,opened


def closure_loss(geo, predicted, reference, valid):
    """Give observed low apertures and release transitions their own weight."""
    ref,near,opened=gap_targets(geo,reference,valid)
    gap=geo.aperture(predicted)
    err=F.smooth_l1_loss(gap,ref,reduction="none",beta=.7).mean(-1)
    closed=balanced_average(err,near)
    opening=balanced_average(F.relu(torch.minimum(ref[...,1],ref.new_tensor(4.))-gap[...,1]),opened)
    active=near[:,1:]&opened[:,:-1] | opened[:,1:]&near[:,:-1]
    speed=F.smooth_l1_loss(gap[...,1].diff(dim=1),ref[...,1].diff(dim=1),reduction="none",beta=.7)
    transitions=balanced_average(speed,active)
    penetration=balanced_average(F.relu(-.5-gap).mean(-1),valid)
    return .85*closed+.40*opening+.50*transitions+.25*penetration


def articulation_loss(model,geo,batch,strength):
    # The existing neutral-relative geometry loss still trains the full
    # oral motion. Contact is only a targeted auxiliary signal.
    x,ref,valid,shape,zero,template=batch
    pose=model(x)
    effective=geo.vertices(shape[:,None].expand(*pose.shape[:-1],300),pose)-zero[:,None]+template[:,None]
    lm=geo.landmarks(effective)*1000
    truth=geo.landmarks(ref)*1000
    ordinary=oral_objective(model,geo,batch,prediction=pose,registered=effective)
    closure=closure_loss(geo,lm,truth,valid)
    return ordinary+strength*closure,coverage(geo,truth,valid)


def coverage(geo,landmarks,valid):
    _,near,opened=gap_targets(geo,landmarks,valid)
    return torch.stack((near.sum(),opened.sum(),valid.sum()))


class JointTraining(nn.Module):
    def __init__(self,motion,router,offline,limited,geometry):
        super().__init__()
        self.motion=motion
        self.router=router
        self.offline=offline
        self.limited=limited
        self.geometry=geometry

    def motion_loss(self, batch, rng):
        clean,valid,speech,history,old,persona,style,control,*_=batch
        noisy,time,target=training_path(clean,rng)
        with torch.autocast(clean.device.type,torch.bfloat16,enabled=clean.is_cuda):
            output=self.motion(noisy,time,speech,history,old,persona,style,control)
        estimate=noisy+(1-component_values(time))*output.float()
        flow=masked_loss(output,target,valid)
        velocity,accelerate=derivative_terms(estimate,clean,valid)
        return flow+.06*velocity+.015*accelerate,masked_loss(estimate,clean,valid)

    def route(self, x):
        projected=self.motion.speech(x)
        # The router retains the shared projection. Limit this task's gradient
        # through that layer to preserve short-window speech conditioning.
        projected=projected.detach()+.2*(projected-projected.detach())
        x=self.router.trunk(projected)
        return self.router.reaction(x),self.router.state(x)

    def forward(self,motion,router,offline,limited,rng,strength):
        flow,clean=self.motion_loss(motion,rng)
        pooling,labels=router
        reaction,state=self.route(pooling)
        route=F.cross_entropy(reaction,labels[:,0])+F.cross_entropy(state,labels[:,1])
        mouth,known=articulation_loss(self.offline,self.geometry,offline,strength)
        local,_=articulation_loss(self.limited,self.geometry,limited,strength)
        total=flow+LAMBDA_ROUTE*route+.50*mouth+.25*local
        return total,torch.stack((flow,clean,route,mouth,local)).detach(),known
