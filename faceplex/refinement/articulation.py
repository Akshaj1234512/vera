"""Learn 25 Hz speech articulation from FLAME geometry and aligned VOCASET audio."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .geometry import ROOT, LIPS, Mouth
from ..data_quality.prepare import save_atomic
from ..lip_sync.vocaset import private_dir


class Articulation(nn.Module):
    def __init__(self, width=192, frontend="mel"):
        super().__init__()
        self.frontend=frontend
        channels=48*9+(1024 if frontend=="xlsr" else 0)
        self.net=nn.Sequential(nn.Linear(channels,width),nn.LayerNorm(width),nn.GELU(),
                               nn.Linear(width,width),nn.GELU(),nn.Linear(width,101))
        nn.init.normal_(self.net[-1].weight,std=.006)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, windows):
        result=self.net(windows if self.frontend=="xlsr" else (windows+9.)/5.)
        expression=3*torch.tanh(result[...,:100])
        jaw=.32*torch.sigmoid(result[...,100:]-2.4)
        return torch.cat((expression,jaw),dim=-1)


def context(features,xlsr=None):
    """240 ms of history and 100 ms total acoustic lookahead, including the centered FFT."""
    idx=torch.arange(len(features),device=features.device)[:,None]+torch.arange(-6,3,device=features.device)
    mel=features[idx.clamp(0,len(features)-1)].flatten(-2)
    if xlsr is None:
        return mel
    return torch.cat((F.layer_norm(xlsr,(1024,)),(mel+9.)/5.),dim=-1)


class SpeechData:
    def __init__(self, directory, geo, device, frontend="mel", partitions=("train","val","test")):
        self.rows=json.loads((directory/"index.json").read_text())
        self.tracks={}
        for split in partitions:
            tracks=[]
            for row in self.rows:
                if row["split"]!=split:
                    continue
                with np.load(directory/(row["id"]+".npz")) as item:
                    data={k:torch.from_numpy(item[k]).to(device) for k in item.files if k!="audio"}
                with torch.no_grad():
                    neutral=geo.vertices(data["shape"],torch.zeros(101,device=device))
                data["zero"]=neutral
                ssl=(torch.from_numpy(np.load(directory/"xlsr"/(row["id"]+".npy"))).float().to(device)
                     if frontend=="xlsr" else None)
                data["x"]=context(data["features"],ssl)
                tracks.append((row,data))
            self.tracks[split]=tracks

    def batch(self,rng,count=8,size=24):
        values=[]
        for i in rng.integers(len(self.tracks["train"]),size=count):
            _,data=self.tracks["train"][i]
            start=int(rng.integers(len(data["x"])-size+1))
            f=slice(start,start+size)
            values.append([data[k][f] for k in ("x","geometry","valid")]+[data[k] for k in ("shape","zero","template")])
        return tuple(torch.stack(batch) for batch in zip(*values))


def objective(model, geo, batch, *, prediction=None, registered=None):
    x,ref,keep,shape,zero,template=batch
    motion=model(x) if prediction is None else prediction
    if registered is None:
        displacement=geo.vertices(shape[:,None].expand(*motion.shape[:-1],300),motion)-zero[:,None]
    else:
        displacement=registered-template[:,None]
    p=1e3*displacement
    y=1e3*(ref-template[:,None])
    def loss(a,b,mask,beta=1.):
        diff=F.smooth_l1_loss(a,b,reduction="none",beta=beta)
        return (diff.flatten(2).mean(-1)*mask).sum()/mask.sum().clamp_min(1)
    a,b=geo.landmarks(p),geo.landmarks(y)
    ap,bp=geo.aperture(a),geo.aperture(b)
    both=keep[:,1:]&keep[:,:-1]
    return (loss(a[...,LIPS,:],b[...,LIPS,:],keep) + .75*loss(ap,bp,keep)
            + .45*loss(a[...,:9,:],b[...,:9,:],keep)+.5*loss(p[...,geo.oral,:],y[...,geo.oral,:],keep)
            + .18*loss(p[...,geo.anchors,:],y[...,geo.anchors,:],keep)
            + .40*loss(ap.diff(dim=1),bp.diff(dim=1),both)
            + .15*loss(a[...,LIPS,:].diff(dim=1),b[...,LIPS,:].diff(dim=1),both)
            + .035*motion[...,:100].square().mean())


def correlation(x,y):
    x,y=x.astype(np.float64),y.astype(np.float64)
    return float(np.corrcoef(x,y)[0,1]) if x.std()>1e-6 and y.std()>1e-6 else 0.


@torch.inference_mode()
def measure(model, geo, tracks, with_controls=True):
    rows=[]
    for row,d in tracks:
        ref=geo.landmarks(d["geometry"])*1000
        ref_gap=geo.aperture(ref)
        n=len(ref)
        shape=d["shape"].expand(n,-1)
        modes={"aligned":model(d["x"]),"neutral":torch.zeros((n,101),device=shape.device)}
        if with_controls:
            shifted=torch.arange(n,device=shape.device).sub(10).clamp_min(0)
            modes["audio_delayed_400ms"]=model(d["x"][shifted])
        result={}
        for mode, coefficients in modes.items():
            pred=geo.landmarks(geo.vertices(shape,coefficients))*1000
            displacement=geo.landmarks(d["template"]-d["zero"])*1000
            aperture=geo.aperture(pred+displacement)
            ap0=geo.aperture(pred)
            correction=pred+displacement-ref
            mask=d["valid"]
            both=mask[1:]&mask[:-1]
            center=aperture[:,1]
            y=ref_gap[:,1]
            x=center[mask].cpu().numpy()
            truth=y[mask].cpu().numpy()
            fit_open=center>=3
            open_mask=(y>=3)&mask
            near_closed=(y<=1.5)&mask
            width=torch.linalg.vector_norm(pred[:,9,:]-pred[:,15,:],dim=-1)
            ref_width=torch.linalg.vector_norm(ref[:,9,:]-ref[:,15,:],dim=-1)
            lips=correction[:,LIPS]
            fit_contact=((ap0>=-.5)&(ap0<=1.)).all(-1)
            target_contact=((ref_gap>=-.5)&(ref_gap<=1.)).all(-1)&mask
            result[mode]=dict(aperture_mae_mm=float((center-y).abs()[mask].mean()),
                neutral_relative_lip_rms_mm=float(lips[mask].square().sum(-1).mean().sqrt()),
                direct_aperture_mae_mm=float((ap0[:,1]-y).abs()[mask].mean()),
                aperture_r=correlation(x,truth),jaw_range_rad=float(coefficients[:,100].max()-coefficients[:,100].min()),
                width_r=correlation(width[mask].cpu().numpy(),ref_width[mask].cpu().numpy()),
                velocity_mae_mm_per_frame=float((center.diff()-y.diff()).abs()[both].mean()),
                opening_hits=int((fit_open&open_mask).sum()),opening_count=int(open_mask.sum()),
                near_closed_count=int(near_closed.sum()),false_open_near_closed=int((fit_open&near_closed).sum()),
                contact_proxies=int(target_contact.sum()),contact_proxy_hits=int((fit_contact&target_contact).sum()))
        rows.append(dict(id=row["id"],subject=row["subject"],scores=result))
    return rows


def metrics(rows):
    vals=[r["scores"]["aligned"] for r in rows]
    return {k:float(np.mean([r[k] for r in vals])) for k in
            ("aperture_mae_mm","neutral_relative_lip_rms_mm","velocity_mae_mm_per_frame","aperture_r")}


def fit(cfg):
    torch.manual_seed(722)
    rng=np.random.default_rng(722)
    device=torch.device(cfg.device)
    geo=Mouth().to(device)
    model=Articulation(frontend=cfg.frontend).to(device)
    data=SpeechData(cfg.data,geo,device,cfg.frontend)
    opt=torch.optim.AdamW(model.parameters(),lr=.0007,weight_decay=.0001)
    out=private_dir(cfg.out)
    best=float("inf")
    log=[]
    for step in range(1,cfg.steps+1):
        opt.zero_grad(set_to_none=True)
        loss=objective(model,geo,data.batch(rng))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
        opt.step()
        if step==1 or step%100==0 or step==cfg.steps:
            model.eval()
            report=metrics(measure(model,geo,data.tracks["val"],False))
            model.train()
            row=dict(step=step,train_loss=float(loss.detach()),**report)
            log.append(row)
            print(json.dumps(row),flush=True)
            key=report["aperture_mae_mm"]+.35*report["neutral_relative_lip_rms_mm"]
            if key<best:
                best=key
                save_atomic(out/"best.pt",lambda f:torch.save(dict(articulation=model.state_dict(),step=step,frontend=cfg.frontend),f))
    (out/"training.json").write_text(json.dumps(log,indent=2)+"\n")
    model.load_state_dict(torch.load(out/"best.pt",map_location=device,weights_only=True)["articulation"])
    model.eval()
    for split in ("val","test"):
        result=measure(model,geo,data.tracks[split])
        (out/(split+".json")).write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT/"geometry")
    parser.add_argument("--out",type=Path,default=ROOT/"articulation")
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--steps",type=int,default=900)
    parser.add_argument("--frontend",choices=("mel","xlsr"),default="mel")
    fit(parser.parse_args())
