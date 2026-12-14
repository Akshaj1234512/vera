"""Temporal, geometry-supervised offline oral motion on frozen acoustic features."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from faceplex.refinement.geometry import Mouth, audio_features
from faceplex.refinement.articulation import context
from .mouth_repair import DATA, OUT, load_v3, load_repair, repair, solve, gaps, smooth, rms_frames
from .viseme_data import FRESH

WEIGHTS=OUT/"viseme-locked.pt"


def normalize_audio(audio):
    """Robust clip-level gain; scale invariant except negligible silence."""
    audio=torch.as_tensor(audio,dtype=torch.float32)
    r=rms_frames(audio)
    high=torch.quantile(r,.95)
    active=r[r>max(float(high)*.08,1e-6)]
    level=float(torch.quantile(active,.75)) if len(active) else 0.
    gain=float(np.clip(.024/level,.05,20.)) if level>1e-6 else 1.
    return audio*gain,gain


def gate_audio(audio):
    rms=rms_frames(audio)
    # A short lookahead preserves transitions through unvoiced consonants.
    peak=F.max_pool1d(rms[None,None],5,stride=1,padding=2).flatten()
    return smooth(((peak-.00035)/.0016).clamp(0,1))


def features(audio,ssl,v3):
    norm,gain=normalize_audio(audio)
    mel=audio_features(norm)
    prior=v3(context(mel,ssl)).detach()
    x=torch.cat((F.layer_norm(ssl,(1024,)),(mel+9.)/5.,
                 torch.log(rms_frames(norm).clamp_min(1e-6))[:,None]/5.,
                 prior),-1)
    return x,prior,gate_audio(norm),gain


def oral_landmarks(geo,pose):
    shape=pose.new_zeros((*pose.shape[:-1],300))
    return geo.landmarks(geo.vertices(shape,pose))*1000


def canonical_target(geo,mesh,template):
    """Remove identity-dependent neutral offsets; preserve metric observed gaps.

    Width/depth/chin/lip displacement comes from native registered mesh minus
    that speaker's own neutral. Absolute inner gap is explicitly restored.
    """
    neutral=oral_landmarks(geo,torch.zeros(1,101))[0]
    raw=geo.landmarks(mesh)*1000
    base=geo.landmarks(template)*1000
    target=raw-base+neutral
    native=geo.aperture(raw)
    delta=(native-geo.aperture(target))*.5
    target[:,[22,23,24],1]+=delta
    target[:,[28,27,26],1]-=delta
    return target,native


class FrameNorm(nn.Module):
    """Channel-only normalization so silence duration cannot shift the output."""
    def __init__(self,width):
        super().__init__()
        self.norm=nn.LayerNorm(width)

    def forward(self,x):
        return self.norm(x.transpose(1,2)).transpose(1,2)


class TemporalViseme(nn.Module):
    def __init__(self,width=96):
        super().__init__()
        self.embed=nn.Sequential(nn.Linear(1174,width),nn.LayerNorm(width),nn.GELU())
        self.layers=nn.ModuleList(nn.Sequential(nn.Conv1d(width,width,3,padding=d,dilation=d),
                                                FrameNorm(width),nn.GELU(),nn.Dropout(.13))
                                  for d in (1,2,4))
        self.out=nn.Linear(width,104)
        nn.init.normal_(self.out.weight,std=.012)
        nn.init.zeros_(self.out.bias)

    def forward(self,x,prior):
        h=self.embed(x).transpose(1,2)
        for layer in self.layers:
            h=h+layer(h)
        y=self.out(h.transpose(1,2))
        expr=3*torch.tanh(.35*prior[...,:100]+y[...,:100])
        jaw=.25*torch.sigmoid(y[...,100:101]-1.6)
        # Independent aperture and near-close/open scores support geometry and
        # discriminative supervision without invented phone timings.
        aperture=18*torch.sigmoid(y[...,101])
        return torch.cat((expr,jaw),-1),aperture,y[...,102:]


def loss_fn(geo,model,x,prior,target,native,valid):
    p,ap,logits=model(x,prior)
    lm=oral_landmarks(geo,p)
    gap=geo.aperture(lm)
    ref=native[...,1]
    near=(ref<=1.5)&valid
    opened=(ref>=3.)&valid
    mask=valid.float()
    def avg(v,m=mask):
        return (v*m).sum()/m.sum().clamp_min(1)
    def huber(a,b):
        return F.smooth_l1_loss(a,b,reduction="none",beta=1.)
    # Balance rare closure and frequent opening separately. Do not supervise
    # subframe events already rejected by native geometry quality masks.
    direct=avg(huber(ap,ref.clamp(0,18)))+1.6*avg(huber(ap,ref.clamp(0,18)),near.float())
    direct+=.75*avg(F.relu(torch.minimum(ref,ref.new_tensor(4.))-ap),opened.float())
    geom=avg(huber(gap,native).mean(-1))+1.1*avg(huber(gap,native).mean(-1),near.float())
    lips=avg(huber(lm[...,9:29,:],target[...,9:29,:]).mean((-1,-2)))
    chin=avg(huber(lm[...,:9,:],target[...,:9,:]).mean((-1,-2)))
    width=lambda a: a[...,15,0]-a[...,9,0]
    spread=avg(huber(width(lm),width(target)))
    depth=avg(huber(lm[...,9:29,2],target[...,9:29,2]).mean(-1))
    both=(valid[:,1:]&valid[:,:-1]).float()
    velocity=avg(huber(ap.diff(dim=1),ref.diff(dim=1)),both)
    shape_velocity=avg(huber(lm[...,9:29,:].diff(dim=1),target[...,9:29,:].diff(dim=1)).mean((-1,-2)),both)
    # Balanced closure classification rather than letting open frames dominate.
    cls=avg(F.softplus(-logits[...,0]),near.float())+avg(F.softplus(logits[...,0]),(valid&~near).float())
    cls+=.5*(avg(F.softplus(-logits[...,1]),opened.float())+
             avg(F.softplus(logits[...,1]),(valid&~opened).float()))
    # Releasing from near-close to open is uncommon; explicitly weight it.
    transition=both*((near[:,1:]!=near[:,:-1]).float())
    release=avg(huber(ap.diff(dim=1),ref.diff(dim=1)),transition)
    penetration=avg(F.relu(-.5-gap).mean(-1))
    return (direct+geom+.65*lips+.2*chin+.3*spread+.3*depth+.55*velocity+
            .25*shape_velocity+.7*cls+.4*release+.35*penetration+.025*p[...,:100].square().mean())


def read_tracks(split,geo,v3):
    manifest=json.loads((FRESH/"index.json").read_text())
    if split=="audit":
        rows=json.loads((FRESH/"audit-index.json").read_text())["audit"]
    elif split=="test":
        rows=[r for r in json.loads((DATA/"index.json").read_text()) if r["split"]=="test"]
    else:
        rows=manifest[split]
    output=[]
    for row in rows:
        root=FRESH if row.get("origin")=="fresh" else DATA
        with np.load(root/(row["id"]+".npz")) as f:
            audio=torch.from_numpy(f["audio"])
            target,native=canonical_target(geo,torch.from_numpy(f["geometry"]),torch.from_numpy(f["template"]))
            valid=torch.from_numpy(f["valid"])
        sslpath=root/(row["id"]+".npy") if root==FRESH else root/"xlsr"/(row["id"]+".npy")
        ssl=torch.from_numpy(np.load(sslpath)).float()
        with torch.no_grad():
            x,prior,gate,gain=features(audio,ssl,v3)
        output.append(dict(row=row,audio=audio,ssl=ssl,x=x,prior=prior,gate=gate,target=target,
                           native=native,valid=valid,gain=gain))
    return output


@torch.inference_mode()
def infer(model,geo,x,prior,gate,config):
    pose,ap,logits=model(x[None],prior[None])
    pose,ap,logits=pose[0],ap[0],logits[0]
    # Explicit aperture estimate and generated geometry agree by training loss;
    # exact geometry solve ensures deployable gap regardless of expression.
    ap=ap*config.get("scale",1.)+config.get("bias",0.)
    ap=smooth(ap.clamp(0,18))
    threshold=config.get("threshold",.5)
    logit_thresh=np.log(threshold/(1-threshold))
    close=((logits[:,0]-logit_thresh)/.55).sigmoid()
    strength=config.get("closure",0.)
    ap=ap*(1-strength*close)+.5*strength*close
    ap=gate*ap+(1-gate)*.5
    return solve(geo,pose,ap,gate)


@torch.inference_mode()
def predict(model,geo,v3,audio,ssl,config):
    x,prior,gate,gain=features(audio,ssl,v3)
    return infer(model,geo,x,prior,gate,config),gain


def summarize(lm,target,native,valid):
    p=lm[valid]; t=target[valid]; y=native[valid]
    g=Mouth.aperture(p)
    ref=y[:,1]
    near=ref<=1.5; opened=ref>=3.; pred=g[:,1]>=3.
    width=lambda a:(a[:,15,0]-a[:,9,0])
    return dict(mae_mm=float((g[:,1]-ref).abs().mean()),
                opening_recall=float(pred[opened].float().mean()),
                false_open_rate=float(pred[near].float().mean()),
                closure_recall=float((g[near,1]<=1.5).float().mean()),
                open_hits=int((pred&opened).sum()),open_count=int(opened.sum()),
                false_open_hits=int((pred&near).sum()),near_count=int(near.sum()),
                predicted_open_rate=float(pred.float().mean()),
                overlap_rate=float((g.min(-1).values<-.5).float().mean()),
                lip_xyz_mae_mm=float((p[:,9:29]-t[:,9:29]).abs().mean()),
                width_mae_mm=float((width(p)-width(t)).abs().mean()),
                depth_mae_mm=float((p[:,9:29,2]-t[:,9:29,2]).abs().mean()))


@torch.inference_mode()
def evaluate(geo,model,tracks,config,mode="temporal",v3=None,previous=None):
    lm=[];targets=[];natives=[];valid=[]; release_hits=release_count=0
    for r in tracks:
        if mode=="temporal":
            pose=infer(model,geo,r["x"],r["prior"],r["gate"],config)
        elif mode=="v3":
            pose=v3(context(audio_features(r["audio"]),r["ssl"]))
        elif mode=="previous":
            m,l,c=previous
            pose,_,_=repair(geo,v3,m,r["audio"],r["ssl"],l,c)
        else:
            raise ValueError(mode)
        landmark=oral_landmarks(geo,pose)
        gap=geo.aperture(landmark)[:,1]
        ref=r["native"][:,1]
        mask=r["valid"]
        # Observable 25Hz release proxy: near-close -> open within 120ms.
        for i in range(len(gap)-3):
            if mask[i:i+4].all() and ref[i]<=1.5 and ref[i+1]>1.5 and ref[i+1:i+4].max()>=3.:
                release_count+=1
                release_hits+=int(gap[i]<=1.5 and gap[i+1:i+4].max()>=3.)
        lm.append(landmark); targets.append(r["target"]); natives.append(r["native"]); valid.append(mask)
    result=summarize(torch.cat(lm),torch.cat(targets),torch.cat(natives),torch.cat(valid))
    result.update(release_hits=release_hits,release_count=release_count)
    return result


def train():
    torch.manual_seed(901)
    rng=np.random.default_rng(901)
    geo,v3=Mouth(),load_v3()
    tr=read_tracks("train",geo,v3); val=read_tracks("val",geo,v3)
    previous=load_repair()
    base=evaluate(geo,None,val,{},mode="v3",v3=v3)
    old=evaluate(geo,None,val,{},mode="previous",v3=v3,previous=previous)
    print("fresh validation baselines",base,old,flush=True)
    device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model=TemporalViseme().to(device)
    gdev=Mouth().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0012,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,1600,eta_min=.00015)
    best=None
    history=[]
    for step in range(1,1601):
        model.train()
        batch=[]
        for i in rng.integers(len(tr),size=8):
            row=tr[i]; n=len(row["x"]); start=int(rng.integers(max(1,n-48+1)))
            ix=torch.arange(start,start+48).clamp_max(n-1)
            batch.append([row[k][ix] for k in ("x","prior","target","native","valid")])
        args=[torch.stack(t).to(device) for t in zip(*batch)]
        # Acoustic dropout makes the small model less sensitive to one feature
        # family and to residual microphone gain effects.
        args[0][...,:1024]=F.dropout(args[0][...,:1024],.08,training=True)
        shift=torch.empty((len(batch),1,1),device=device).uniform_(-.6,.6)
        args[0][...,1024:1072]+=shift*.4
        args[0][...,1072:1073]+=shift*.2
        loss=loss_fn(gdev,model,*args)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),3.,error_if_nonfinite=True)
        opt.step();scheduler.step()
        if step in (200,400,800,1200,1600):
            cpu=TemporalViseme().eval()
            cpu.load_state_dict({k:v.cpu() for k,v in model.state_dict().items()})
            for bias in (-.5,.5,1.5):
                for threshold in (.35,.55,.75):
                    cfg=dict(bias=bias,closure=.9,scale=1.,threshold=threshold)
                    score=evaluate(geo,cpu,val,cfg)
                    # Prefer geometry accuracy and balanced open/closed behavior.
                    # Penalize false openings in near-closed native frames.
                    key=(score["mae_mm"]+8*score["false_open_rate"]+
                         2*(1-score["opening_recall"])+1.5*(1-score["closure_recall"])+
                         1*(1-score["release_hits"]/max(1,score["release_count"]))+
                         .3*score["width_mae_mm"]+.2*score["depth_mae_mm"])
                    if score["false_open_rate"]>.15 or score["opening_recall"]<.60:
                        key+=5.
                    history.append(dict(step=step,config=cfg,metrics=score,key=key))
                    if best is None or key<best["key"]:
                        best=history[-1]
                        torch.save(dict(model=cpu.state_dict(),config=cfg,step=step),WEIGHTS)
            print("step",step,"loss",float(loss.detach()),"best",best,flush=True)
    (OUT/"viseme-validation.json").write_text(json.dumps(dict(baseline=base,previous=old,
        selected=best,history=history,train_clips=len(tr),validation_clips=len(val)),indent=2)+"\n")


def load_temporal():
    data=torch.load(WEIGHTS,map_location="cpu",weights_only=True)
    model=TemporalViseme().eval()
    model.load_state_dict(data["model"])
    return model,data["config"]


def locked_test():
    if (OUT/"viseme-previously-used-test.json").exists():
        raise RuntimeError("Locked old test has already been evaluated")
    model,cfg=load_temporal()
    geo,v3=Mouth(),load_v3()
    tracks=read_tracks("test",geo,v3)
    result=dict(config=cfg,previously_used_test=True,clips=len(tracks),
        v3=evaluate(geo,None,tracks,{},mode="v3",v3=v3),
        previous=evaluate(geo,None,tracks,{},mode="previous",v3=v3,previous=load_repair()),
        temporal=evaluate(geo,model,tracks,cfg))
    (OUT/"viseme-previously-used-test.json").write_text(json.dumps(result,indent=2)+"\n")
    print("LOCKED TEST",result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("train","test"))
    a=p.parse_args()
    torch.set_num_threads(2)
    train() if a.stage=="train" else locked_test()
