"""Deterministic source-balanced crops over mmap-friendly per-track files."""

from collections import defaultdict
import json
from zlib import crc32

import numpy as np
from safetensors import safe_open
import torch

from ..motion_generator.model import DIM, REF, UNKNOWN


MIXTURE = {"real": .45,"speaking": .22,"semreact": .30,"vocaset": .03}


def load_tensor(path, name, selection=slice(None)):
    with safe_open(path,framework="pt") as source:
        return source.get_slice(name)[selection]


class Corpus:
    def __init__(self, root, stats):
        manifest=json.loads((root/"corpus.json").read_text())
        self.signature=manifest["signature"]
        self.rows=manifest["rows"]
        self.directory=root/"corpus"
        self.pools=defaultdict(list)
        self.reactions=defaultdict(list)
        self.style_bank=defaultdict(list)
        self.personas={}
        self.labels={}
        self.stats={key:value.clone() for key,value in stats.items()}
        self.audit_counts=defaultdict(int)
        values,count,squares=[torch.zeros(DIM) for _ in range(3)]
        for i,row in enumerate(self.rows):
            labels=self.labels[i]=load_tensor(self.path(i),"labels")
            valid=load_tensor(self.path(i),"mask")
            start_points=range(8,len(labels)-15,4 if row["split"]=="train" else 24)
            for n in start_points:
                if valid[n:n+16].any() or row["source"]=="semreact":
                    choice=(i,n)
                    self.pools[row["source"],row["split"]].append(choice)
                    if row["source"]=="semreact" and labels[n,0]!=UNKNOWN:
                        self.reactions[row["split"],int(labels[n,0]),int(labels[n,1])].append(choice)
            if row["split"]=="train":
                full=load_tensor(self.path(i),"motion").masked_fill(~valid,0)
                values+=full.sum(0)
                squares+=full.square().sum(0)
                count+=valid.sum(0)
                self.audit_counts[row["source"]]+=int(valid.sum())
                if row["source"]=="real":
                    self.personas[i]=full[:REF]
                if row["source"]=="semreact":
                    for role in (0,1):
                        for label in (1,2,3):
                            active=((labels[:,0]==label)&(labels[:,1]==role)&valid[:,100:103].any(-1)).numpy()
                            if len(active)<REF or not active.any():
                                continue
                            strength=np.convolve(active.astype(int),np.ones(REF,dtype=int),mode="valid")
                            peak=int(strength.argmax())
                            if strength[peak]>=3:
                                self.style_bank[role,label].append((row["session"],full[peak:peak+REF]))
        fresh=(count>0)&~stats["enabled"]
        mean=values/count.clamp_min(1)
        deviation=(squares/count.clamp_min(1)-mean.square()).clamp_min(.015**2).sqrt()
        self.stats["mean"][fresh]=mean[fresh]
        self.stats["std"][fresh]=deviation[fresh]
        self.stats["enabled"]=(count>0)
        self.neutral_raw=torch.zeros((REF,DIM))
        if not self.personas:
            raise ValueError("No appropriate training persona references")

    def path(self,i):
        return self.directory/self.rows[i]["path"]

    def normalize(self,val):
        return (val-self.stats["mean"])/self.stats["std"]

    def get(self,ref):
        i, n=ref
        row=self.rows[i]
        rng=np.random.default_rng(crc32(f'{row["id"]}/{n}'.encode()))
        available=sorted(j for j in self.personas if self.rows[j]["session"]!=row["session"])
        persona_rng=np.random.default_rng(crc32(row["session"].encode()))
        persona=self.normalize(self.personas[int(persona_rng.choice(available))])
        path=self.path(i)
        data={}
        with safe_open(path,framework="pt") as file:
            grid=file.get_slice("hidden")
            data["pooled"]=[]
            for j in (n,n+8):
                p=j//2
                history=grid[max(0,p-24):p+1].float()
                data["pooled"].append(history.sum(0)/25)
            speech=grid[n//2:n//2+8].float()
            m=file.get_slice("motion")[n-8:n+16]
            valid=file.get_slice("mask")[n-8:n+16]
        labels=self.labels[i][n-8:n+16]
        m=self.normalize(m.masked_fill(~valid,0))
        # Per-crop deterministic refs, always excluding the crop's own dialogue.
        ref_bank={}
        for s in (0,1):
            for b in (1,2,3):
                refs=[x for origin,x in self.style_bank[s,b] if origin!=row["session"]]
                if not refs:
                    refs=[x for origin,x in self.style_bank[1-s,b] if origin!=row["session"]]
                if refs:
                    ref_bank[s,b]=refs[int(rng.integers(len(refs)))]
        output=[]
        for offset,pool in zip((0,8),data["pooled"]):
            lo=offset+8
            b,s=labels[lo,:2].tolist()
            # The router commits a style from the current and preceding ticks.
            current=labels[lo,:2]
            style=ref_bank.get((s,b),self.neutral_raw)
            for age in range(1,5):
                before=labels[lo-2*age,:2]
                if not torch.equal(before,current):
                    old_b,old_s=before.tolist()
                    old_style=ref_bank.get((old_s,old_b),self.neutral_raw)
                    style=torch.lerp(old_style,style,(age-1)/4)
                    break
            output.append((m[lo:lo+8], valid[lo:lo+8], speech[offset//2:offset//2+4],
                           m[offset:offset+8],labels[offset:offset+8],persona,self.normalize(style),
                           labels[lo:lo+8],pool,labels[lo:lo+2,:2],torch.tensor(row["source"]=="semreact")))
        return tuple(torch.stack(both) for both in zip(*output))

    def sample(self, rng, count, split, *, existing=False):
        available=[s for s in MIXTURE if self.pools[s,split] and (not existing or s in ("real","semreact"))]
        if not available:
            raise ValueError(f"No eligible mixed-dataset crops in the {split} split")
        weights=np.asarray([MIXTURE[s] for s in available])
        result=[]
        for source in rng.choice(available,count,p=weights/weights.sum()):
            if source=="semreact" and rng.random()<.65:
                coverage=[k for k,v in self.reactions.items() if k[0]==split and k[1]!=0 and v]
                pool=self.reactions[coverage[int(rng.integers(len(coverage)))]] if coverage else self.pools[source,split]
            else:
                pool=self.pools[source,split]
            result.append(pool[int(rng.integers(len(pool)))])
        return result

    def batch(self,items,device):
        return [torch.stack(batch).flatten(0,1).to(device) for batch in zip(*(self.get(item) for item in items))]
