"""Fit a balanced semantic head and select causal event controls on validation only."""

import argparse
from collections import Counter
from copy import deepcopy
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .geometry import ROOT
from ..behavior_router.evaluate import compare_events
from ..behavior_router.model import causal_pool
from ..behavior_router.train import load_v2
from ..data_quality.prepare import save_atomic
from ..motion_generator.model import UNKNOWN
from ..training_preparation.dataset import Corpus, load_tensor
from ..training_preparation.evaluate import evaluate_row
from ..behavior_router.evaluate import router_stats


@torch.inference_mode()
def splits(corpus, projection, partitions=("train","val")):
    result={}
    for split in partitions:
        tracks=[]
        for i,row in enumerate(corpus.rows):
            if row["source"]!="semreact" or row["variant"] or row["split"]!=split:
                continue
            if split=="test" and not row["session"].startswith("scaled-"):
                continue
            x=load_tensor(corpus.path(i),"hidden").float()
            tracks.append((projection(causal_pool(x)),corpus.labels[i]))
        result[split]=tracks
    return result


def head(router, projected):
    x=router.trunk(projected)
    logits=router.reaction(x)
    if hasattr(router,"presence"):
        p=router.presence(x)
        logits=torch.cat((F.logsigmoid(-p),F.logsigmoid(p)+F.log_softmax(logits[:,1:],dim=-1)),dim=-1)
    return logits,router.state(x)


def fit(router, examples, steps):
    x=torch.cat([r[0] for r in examples])
    label=torch.cat([r[1][::2] for r in examples])
    val=torch.cat([r[1][1::2] for r in examples])
    truth=torch.where(label[:,0]==val[:,0],label[:,0],UNKNOWN)
    good=[torch.argwhere(truth==i).flatten() for i in range(4)]
    with torch.no_grad():
        scores=head(router,x)[0].softmax(-1)
        hardness=(1-scores[good[0],0]).clamp_min(.02)
    rng=torch.Generator().manual_seed(404)
    optimizer=torch.optim.AdamW(router.parameters(),lr=.00018)
    router.train()
    for i in range(steps):
        ids=[good[0][torch.randint(len(good[0]),(96,),generator=rng)],
             good[0][torch.multinomial(hardness,48,replacement=True,generator=rng)]]
        for positives in good[1:]:
            ids.append(positives[torch.randint(len(positives),(16,),generator=rng)])
        batch=torch.cat(ids)
        reaction,state=head(router,x[batch])
        loss=F.cross_entropy(reaction,truth[batch])+.25*F.cross_entropy(state,label[batch,1])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    router.eval()


def controls(prob,state,thresholds,confirm=2,minimum=3,maximum=12,cooldown=2,idle_ratio=1.):
    # Threshold the best reaction only when that class also beats idle.
    choice=prob[:,1:].argmax(1)+1
    p=prob[np.arange(len(prob)),choice]
    proposal=np.where((p>=np.asarray(thresholds)[choice-1])&(p>idle_ratio*prob[:,0]),choice,0)
    labels=np.zeros((len(proposal),3),dtype=np.int64)
    active=pending=length=wait=count=0
    for i,b in enumerate(proposal):
        if active and (length>=maximum or (length>=minimum and b!=active)):
            active=length=0
            wait=cooldown
        if not active:
            if wait:
                wait-=1
                pending=count=0
            else:
                count=count+1 if b and pending==b else int(b!=0)
                pending=b
                if pending and count>=confirm:
                    active=pending
                    count=0
        labels[i]=(active,state[i],min(length*2,49))
        if active:
            length+=1
    return labels


def phase10a(prob,state):
    from ..behavior_router.model import Confirmation

    c=Confirmation()
    return np.asarray([c.step(int(b),int(s)) for b,s in zip(prob.argmax(1),state)])


@torch.inference_mode()
def predictions(router, tracks, temperature):
    return [(p.div(temperature).softmax(-1).numpy(),s.argmax(-1).numpy(),y)
            for h,y in tracks for p,s in [head(router,h)]]


def temperature(router, tracks):
    with torch.no_grad():
        logits,truth=zip(*[(head(router,h)[0],y[::2,0]) for h,y in tracks])
        z,y=torch.cat(logits),torch.cat(truth)
        keep=y!=UNKNOWN
        choices=np.geomspace(.55,3,21)
        return float(min(choices,key=lambda t:float(F.cross_entropy(z[keep]/t,y[keep]))))


def event_numbers(rows):
    events=[actual for r in rows for actual in r["matches"]]
    counts=Counter(e["klass"] for e in events)
    missed=np.sum([r["missed"] for r in rows],axis=0)
    false=np.sum([r["false"] for r in rows],axis=0)
    def summarize(tp,fn,fp):
        return dict(matches=int(tp),reference=int(tp+fn),false_events=int(fp),
                    recall=float(tp/max(tp+fn,1)),precision=float(tp/max(tp+fp,1)),
                    f1=float(2*tp/max(2*tp+fn+fp,1)))
    return summarize(len(events),sum(missed),sum(false)) | dict(per_class={
        str(k):summarize(counts[k],missed[k],false[k]) for k in range(1,4)},
        onset_mae_ms=float(np.median([abs(e["onset_error_ms"]) for e in events])) if events else None,
        onset_signed_ms=float(np.median([e["onset_error_ms"] for e in events])) if events else None)


def evaluate(items, parameters=None, detailed=False):
    events,detail=[],[]
    bad=idle=0
    for prob,state,y in items:
        tick=controls(prob,state,**parameters) if parameters else phase10a(prob,state)
        prediction=tick[:,0].repeat(2)
        labels=y[:,0].numpy()
        events.append(compare_events(labels,prediction))
        bad+=int(((labels==0)&(prediction!=0)).sum())
        idle+=int((labels==0).sum())
        if detailed:
            detail.append(evaluate_row(torch.from_numpy(tick),torch.from_numpy(prob),y))
    result=event_numbers(events)|dict(idle_false_rate=bad/max(idle,1),idle_count=idle,idle_false=bad)
    if detailed:
        result["frames"]=router_stats(detail)
    return result


def tune(data):
    # Fix the target and fallback before opening any test prediction.
    def rank(x):
        target=x["recall"]>=.6 and x["idle_false_rate"]<.1
        return (target,x["idle_false_rate"]<.1,x["f1"],x["recall"],-x["idle_false_rate"])
    best=None
    tested=set()
    def search(thresholds,confirm,minimum,maximum,cooldown,idle_ratio):
        nonlocal best
        key=(thresholds,confirm,minimum,maximum,cooldown,idle_ratio)
        if key in tested:
            return
        tested.add(key)
        options=dict(thresholds=thresholds,confirm=confirm,minimum=minimum,maximum=maximum,
                     cooldown=cooldown,idle_ratio=idle_ratio)
        result=evaluate(data,options)
        if best is None or rank(result)>rank(best[1]):
            best=(options,result)
    for p,confirm,maximum,cooldown in product((.28,.4,.5,.58,.66,.74,.82,.9),(1,2,3),(8,13),(2,5)):
        search((p,p,p),confirm,3,maximum,cooldown,1.)
    curr=best[0]
    for p,confirm,idle_ratio in product((.2,.28,.36,.44,.52,.60,.68),(1,2,3),(.4,.7,1.3)):
        search((p,p,p),confirm,curr["minimum"],curr["maximum"],curr["cooldown"],idle_ratio)
    observed=set(np.concatenate([y[:,0].numpy() for _,_,y in data]))
    for _ in range(2):
        for reaction in range(1,4):
            if reaction not in observed:
                continue
            curr=best[0]
            for p in (.28,.4,.5,.58,.66,.74,.82,.9):
                limits=list(curr["thresholds"])
                limits[reaction-1]=p
                search(tuple(limits),curr["confirm"],curr["minimum"],curr["maximum"],curr["cooldown"],curr["idle_ratio"])
    curr=best[0]
    for hold in (2,4,5):
        search(curr["thresholds"],curr["confirm"],hold,curr["maximum"],curr["cooldown"],curr["idle_ratio"])
    return best


def run(pose, out, steps):
    torch.manual_seed(404)
    out.mkdir(parents=True,exist_ok=True)
    device=torch.device("cpu")
    old=ROOT.parent/"phase10a/temporal/best.pt"
    old_motion,old_router,meta=load_v2(old,device)
    motion,router,_=load_v2(pose,device)
    corpus=Corpus(ROOT.parent/"phase10a",meta["stats"])
    train=splits(corpus,motion.speech)
    old_train=splits(corpus,old_motion.speech)
    before=predictions(old_router,old_train["val"],1.)
    candidates=[]
    factor=deepcopy(router)
    factor.presence=nn.Linear(256,1)
    nn.init.zeros_(factor.presence.weight)
    nn.init.zeros_(factor.presence.bias)
    for name,head_model,source in (("threshold-only",old_router,old_train),("hard-negative",router,train),
                                   ("factorized",factor,train)):
        if name!="threshold-only":
            fit(head_model,source["train"],steps)
        temp=temperature(head_model,source["val"])
        options,scores=tune(predictions(head_model,source["val"],temp))
        candidates.append((scores,head_model,source,temp,options,name))
        print(name,temp,options,scores,flush=True)
    def rank(item):
        s=item[0]
        return (s["recall"]>=.6 and s["idle_false_rate"]<.1,s["idle_false_rate"]<.1,s["f1"])
    scores,chosen,source,temp,options,name=max(candidates,key=rank)
    proj=old_motion.speech if name=="threshold-only" else motion.speech
    save_atomic(out/"best.pt",lambda f:torch.save(dict(router=chosen.state_dict(),speech=proj.state_dict(),
                temperature=temp,controls=options,method=name),f))
    original_test=splits(corpus,old_motion.speech,("test",))["test"]
    calibrated_test=original_test if name=="threshold-only" else splits(corpus,proj,("test",))["test"]
    report=dict(selection=name,temperature=temp,thresholds=options,
                validation=dict(original=evaluate(before),selected=scores),
                test=dict(original=evaluate(predictions(old_router,original_test,1.),detailed=True),
                          selected=evaluate(predictions(chosen,calibrated_test,temp),options,True)))
    report["candidates"]={candidate:val for val,*_,candidate in candidates}
    (out/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report["selection"],{s:{k:{m:v[m] for m in ("recall","precision","f1","idle_false_rate","onset_mae_ms")}
          for k,v in pairs.items()} for s,pairs in report.items() if s in ("validation","test")},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pose",type=Path,default=ROOT/"longer/best.pt")
    p.add_argument("--out",type=Path,default=ROOT/"router")
    p.add_argument("--steps",type=int,default=400)
    a=p.parse_args()
    run(a.pose,a.out,a.steps)
