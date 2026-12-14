"""Phase 10B experiment: multi-timescale semantic reaction classifier.

Uses only already cached frozen PersonaPlex states, frozen V3 speech projection
and SemReact train/validation labels. Voice activity remains separate from the
semantic class. The input uses past and current states, never future states.
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..full_training.data import ROOT
from ..full_training.evaluate import Comparison
from ..refinement.routing import evaluate as evaluate_events, tune
from ..training_preparation.dataset import load_tensor


OUT=ROOT/"quality-repair"


def multi_scale(p):
    """Current, 4, 12, 25 tick trailing means of projected speech states."""
    if p.ndim != 2 or p.shape[1] != 512:
        raise ValueError("Expected [ticks,512] projected PersonaPlex states")
    prefix=F.pad(p.float().cumsum(0),(0,0,1,0))
    at=torch.arange(1,len(p)+1,device=p.device)
    all_scales=[]
    for duration in (1,4,12,25):
        start=(at-duration).clamp_min(0)
        # Follow the existing 25-state zero-padding convention for initial ticks.
        all_scales.append((prefix[at]-prefix[start])/duration)
    return torch.cat(all_scales,-1)


class ReactionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.LayerNorm(2048),nn.Linear(2048,192),nn.GELU(),
                               nn.Dropout(.12),nn.Linear(192,64),nn.GELU(),nn.Linear(64,4))

    def forward(self,x):
        return self.net(x)


@torch.inference_mode()
def build(comp,partitions=("train","val"),device="cpu"):
    data={split:[] for split in partitions}
    projection=comp.model.speech.to(device).eval()
    for i,row in enumerate(comp.corpus.rows):
        if (row["split"] not in data or row["source"]!="semreact"
                or row["variant"] or row["role"]):
            continue
        if row["split"]=="test" and not row["session"].startswith("scaled-"):
            continue
        states=load_tensor(comp.corpus.path(i),"hidden").float().to(device)
        x=multi_scale(projection(states)).cpu()
        y=comp.corpus.labels[i][::2,:2].cpu()
        if x.shape[0]!=len(y):
            raise ValueError("Mismatched semantic tick count")
        data[row["split"]].append((row["id"],x,y,states.cpu()))
    return data


@torch.inference_mode()
def predictions(net,tracks,device,temperature=1.):
    net.eval()
    results=[]
    for name,x,y,_ in tracks:
        logit=net(x.to(device)).float()
        prob=F.softmax(logit/temperature,dim=-1).cpu().numpy()
        results.append((prob,np.zeros(len(prob),dtype=np.int64),
                        # Existing evaluator uses full-rate ground truth.
                        y.repeat_interleave(2,dim=0)))
    return results


def rank(result):
    return (result["idle_false_rate"]<.10 and result["recall"]>=.60,
            result["idle_false_rate"]<.10, result["f1"], result["recall"],
            -result["idle_false_rate"])


def fit(steps=900,device="cuda:0"):
    torch.manual_seed(41013)
    torch.set_num_threads(2)
    target=torch.device(device)
    comp=Comparison(ROOT/"run/VERA-FacePlex-V3-Calibrated.pt",torch.device("cpu"))
    data=build(comp,device="cpu")
    train=data["train"]
    x=torch.cat([r[1] for r in train]).to(target)
    label=torch.cat([r[2][:,0] for r in train]).to(target)
    valid=label<4
    banks=[torch.nonzero((label==c)&valid).flatten() for c in range(4)]
    if min(len(b) for b in banks)<1:
        raise ValueError("Missing SemReact training class")
    print("Training event examples:",[len(b) for b in banks], "validation tracks",len(data["val"]),flush=True)
    net=ReactionHead().to(target)
    opt=torch.optim.AdamW(net.parameters(),lr=.00035,weight_decay=.005)
    gen=torch.Generator(device=target).manual_seed(41312)
    best=None
    summary=[]
    for step in range(1,steps+1):
        net.train()
        ids=torch.cat([banks[0][torch.randint(len(banks[0]),(168,),generator=gen,device=target)],
                       *[bank[torch.randint(len(bank),(56,),generator=gen,device=target)] for bank in banks[1:]]])
        logits=net(x[ids])
        loss=F.cross_entropy(logits,label[ids],label_smoothing=.012)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        if step in (50,100,200,350,550,750,steps):
            val=data["val"]
            rows=predictions(net,val,target)
            settings,metrics=tune(rows)
            record=dict(step=step,loss=float(loss.detach()),config=settings,metrics=metrics)
            summary.append(record)
            print("VALIDATION",step,record["metrics"],flush=True)
            if best is None or rank(metrics)>rank(best["metrics"]):
                best=dict(step=step,metrics=metrics,config=settings,weights=deepcopy(net.cpu().state_dict()))
                net.to(target)
    OUT.mkdir(parents=True,exist_ok=True)
    torch.save({"weights":best["weights"],"step":best["step"],"config":best["config"]},OUT/"router-multiscale.pt")
    report=dict(training_count=len(train),validation_count=len(data["val"]),
                training_examples=[len(b) for b in banks],steps=steps,
                candidates=summary,selected={k:v for k,v in best.items() if k!="weights"})
    (OUT/"router-validation.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("SELECTED",report["selected"],flush=True)


def test(device="cpu"):
    if not (OUT/"router-multiscale.pt").exists():
        raise FileNotFoundError("Run fit on training/validation before the fixed test")
    torch.set_num_threads(2)
    frozen=torch.load(OUT/"router-multiscale.pt",map_location="cpu",weights_only=True)
    net=ReactionHead().eval().to(device)
    net.load_state_dict(frozen["weights"])
    comp=Comparison(ROOT/"run/VERA-FacePlex-V3-Calibrated.pt",torch.device("cpu"))
    data=build(comp,partitions=("test",),device="cpu")
    new=evaluate_events(predictions(net,data["test"],torch.device(device)),frozen["config"])
    old=[]
    for _,_,y,h in data["test"]:
        labels=comp.decisions("v3",h).numpy()
        old.append((np.zeros((len(labels),4)),labels[:,1],y.repeat_interleave(2,0)))
    # Official V3 test event figures were computed with its exact calibrated
    # router; use the saved report rather than reconstructing from these labels.
    reference=json.loads((ROOT/"run/test.json").read_text())["router"]["v3"]
    result=dict(test_tracks=len(data["test"]),baseline=reference,multiscale=new,
                selection_step=frozen["step"],config=frozen["config"])
    (OUT/"router-test.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("fit","test"))
    p.add_argument("--steps",type=int,default=900)
    p.add_argument("--device",default="cuda:0")
    args=p.parse_args()
    if args.stage=="fit":fit(steps=args.steps,device=args.device)
    else:test(device=args.device)
