"""Audit mixed data, rolling masks and deterministic step-boundary resumption."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from .dataset import Corpus, load_tensor
from .generate import ROOT
from .train import BASE, derivative_terms
from ..real_motion.manifest import load_manifest
from ..speech_features.extract import digest


def check(root):
    splits = load_manifest(root/"real/manifest.json")
    baseline = torch.load(BASE,map_location="cpu",weights_only=True)
    corpus = Corpus(root,baseline["stats"])
    kept,sem=torch.zeros(108,dtype=torch.long),Counter()
    capacities=Counter()
    for i,r in enumerate(corpus.rows):
        tensors=[load_tensor(corpus.path(i),column) for column in ("hidden","motion","mask","labels")]
        x,y,m,l=tensors
        assert tuple(x.shape)==(r["frames"]//2,4096) and x.dtype==torch.bfloat16
        assert y.shape==m.shape==(r["frames"],108) and l.shape==(r["frames"],3)
        assert m.dtype==torch.bool and y.isfinite().all() and x.isfinite().all()
        assert digest(corpus.path(i))==r["sha256"]
        assert m.sum()==r["motion_values"]
        if r["source"]!="vocaset":
            assert not m[:,:100].any() and not m[:,103].any()
        if r["source"]=="semreact":
            assert not m[:,104:].any()
            if r["variant"]==0:
                for state in range(2):
                    for reaction in range(4):
                        sem[r["split"],state,reaction]+=int(((l[:,0]==reaction)&(l[:,1]==state)).sum())
        kept+=m.sum(0)
        capacities[r["source"],r["split"]]+=r["frames"]
    # Verify both value masking and gradients of the optional derivatives.
    prediction=torch.arange(32,dtype=torch.float32).reshape(2,8,2).requires_grad_()
    truth=torch.zeros_like(prediction)
    valid=torch.zeros_like(prediction,dtype=torch.bool)
    valid[...,0]=True
    velocity,acceleration=derivative_terms(prediction,truth,valid)
    assert velocity.item()==4. and acceleration.item()==0.
    (velocity+acceleration).backward()
    assert prediction.grad[...,0].any() and not prediction.grad[...,1].any()
    empty=derivative_terms(prediction,truth,torch.zeros_like(valid))
    assert all(x.item()==0. for x in empty)
    a,b=(corpus.sample(np.random.default_rng(17),100,"train") for _ in range(2))
    assert a==b and all(corpus.rows[i]["split"]=="train" for i,_ in a)
    example=next(refs for refs in corpus.pools.values() if len(refs)>1)
    i,start=example[0]
    later=next((r for r in example[1:] if r[0]==i),None)
    assert later is not None and torch.equal(corpus.get((i,start))[5],corpus.get(later)[5])
    assert all(corpus.rows[i]["split"]=="train" for i in corpus.personas)
    return dict(corpus_signature=corpus.signature,tracks=len(corpus.rows),real_pairs=dict(Counter(s["split"] for s in splits)),
                tracked_seconds={f"{s}/{t}":n/25 for (s,t),n in capacities.items()},
                semreact_frames={f"{s}/{t}/{r}":n for (s,t,r),n in sem.items()},
                expression_enabled=int((kept[:100]>0).sum()),head_values=kept[100:103].tolist(),
                jaw_values=int(kept[103]),gaze_values=kept[104:].tolist(),
                tested=["cache hashes, dtype, timeline, masks", "disjoint real speaker and conversation IDs",
                        "dialogue, roles and alternate realizations stay in one split",
                        "motion derivative loss excludes invalid positions and gradients",
                        "reproducible split-aware sampler with session-fixed persona"])


def verify_resume(left,right):
    a,b=(torch.load(p,map_location="cpu",weights_only=True) for p in (left,right))
    assert a["config"]==b["config"] and a["step"]==b["step"]
    assert all(torch.equal(a["joint"][k],b["joint"][k]) for k in a["joint"])
    assert a["optimizer"]["param_groups"]==b["optimizer"]["param_groups"]
    for k,vals in a["optimizer"]["state"].items():
        assert all(torch.equal(v,b["optimizer"]["state"][k][state]) for state,v in vals.items())
    return dict(step=a["step"],parameter_tensors=len(a["joint"]),bitwise_equal=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--resume-pair",type=Path,nargs=2)
    a=p.parse_args()
    report=check(a.root)
    if a.resume_pair:
        report["resume"]=verify_resume(*a.resume_pair)
    (a.root/"verification.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
