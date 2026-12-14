"""Reuse immutable Phase 10A caches and speaker-disjoint VOCASET geometry."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from ..behavior_router.model import causal_pool
from ..refinement.articulation import SpeechData
from ..refinement.geometry import ROOT as REFINEMENT
from ..training_preparation.dataset import load_tensor
from .losses import gap_targets


ROOT=Path("data/faceplex/phase10b")
MIXED=ROOT.parent/"phase10a"
POSE=REFINEMENT/"longer/best.pt"
OFFLINE=REFINEMENT/"articulation-xlsr/best.pt"
LIMITED=REFINEMENT/"articulation/best.pt"
ROUTER=MIXED/"temporal/best.pt"


def routing_tracks(corpus,partitions):
    for i,row in enumerate(corpus.rows):
        split=row["split"]
        if split not in partitions or row["source"]!="semreact" or row["variant"]:
            continue
        if split=="test" and not row["session"].startswith("scaled-"):
            continue
        x=load_tensor(corpus.path(i),"hidden").float()
        yield split,causal_pool(x),corpus.labels[i]


class RoutingData:
    def __init__(self,corpus,device,model):
        tracks=defaultdict(list)
        for split,x,y in routing_tracks(corpus,("train","val")):
            tracks[split].append((x.to(device),y))
        self.validation=tracks["val"]
        source=tracks["train"]
        x=torch.cat([r[0] for r in source])
        labels=torch.cat([r[1][::2,:2] for r in source]).to(device)
        same=torch.cat([r[1][::2,0]==r[1][1::2,0] for r in source]).to(device)
        self.x,self.labels=x,labels
        ix=torch.arange(len(labels),device=device)
        self.banks=[ix[(labels[:,0]==k)&same] for k in range(4)]
        if not all(len(x) for x in self.banks):
            raise ValueError("SemReact training must cover all four event classes")
        idle_bank=self.banks[0]
        parts=[]
        for chunk in x[idle_bank].split(1024):
            with torch.no_grad():
                parts.append((1-model.route(chunk)[0].softmax(-1)[:,0]).clamp_min(.05))
        self.hard_weights=torch.cat(parts).cpu()
        self.banks=[bank.cpu() for bank in self.banks]

    def batch(self,rng,device):
        # 3/4 true idle, with half of the idle draws being previous false-alarm
        # candidates. Each reaction receives equal positive sampling.
        idle=torch.randint(len(self.banks[0]),(72,),generator=rng)
        hard=torch.multinomial(self.hard_weights,72,replacement=True,generator=rng)
        reactions=[b[torch.randint(len(b),(16,),generator=rng)] for b in self.banks[1:]]
        ix=torch.cat((self.banks[0][idle],self.banks[0][hard],*reactions)).to(device)
        return self.x[ix],self.labels[ix]


class GeometryData(SpeechData):
    def __init__(self,geo,device,frontend):
        super().__init__(REFINEMENT/"geometry",geo,device,frontend,partitions=("train","val"))
        self.sample_pool=[]
        for _,clip in self.tracks["train"]:
            landmarks=geo.landmarks(clip["geometry"])*1000
            _,near,_=gap_targets(geo,landmarks,clip["valid"])
            where=near.nonzero().flatten().cpu().numpy()
            self.sample_pool.append(where)
        self.closing=[i for i,a in enumerate(self.sample_pool) if len(a)]

    def batch(self,rng,count=8,size=16):
        rows=[]
        train=self.tracks["train"]
        for pick in range(count):
            if self.closing and pick<count//3:
                i=int(rng.choice(self.closing))
                center=int(rng.choice(self.sample_pool[i]))
                start=int(np.clip(center-size//2,0,len(train[i][1]["x"])-size))
            else:
                i=int(rng.integers(len(train)))
                start=int(rng.integers(len(train[i][1]["x"])-size+1))
            data=train[i][1]
            f=slice(start,start+size)
            rows.append([data[k][f] for k in ("x","geometry","valid")]+[data[k] for k in ("shape","zero","template")])
        return tuple(torch.stack(batch) for batch in zip(*rows))
