"""Compare continued flow training with and without generated-history exposure."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .geometry import ROOT
from ..behavior_router.model import plans
from ..behavior_router.train import load_v2
from ..motion_generator.data import crossfade
from ..motion_generator.evaluate import metrics
from ..motion_generator.model import UNKNOWN, rollout
from ..motion_generator.train import MatchedMLP
from ..training_preparation.dataset import Corpus, load_tensor
from ..training_preparation.evaluate import style_bank

PREVIOUS=ROOT.parent/"phase10a"


def motion_prediction(model,speech,labels,persona,style,stats,device):
    control=labels[:,:2].flatten(0,1)
    styles=crossfade(control.cpu(),(style-stats["mean"])/stats["std"])
    inputs=[x.to(device) for x in (speech,control,(persona-stats["mean"])/stats["std"],styles,
                                   -stats["mean"]/stats["std"],stats["enabled"])]
    with torch.inference_mode(), torch.autocast(device.type,torch.bfloat16,enabled=device.type=="cuda"):
        if isinstance(model,MatchedMLP):
            pose=model.rollout(*inputs)
        else:
            pose=rollout(model,*inputs,seed=1234,control_windows=labels.to(device))
    pose=pose.float().cpu()*stats["std"]+stats["mean"]
    pose[:,~stats["enabled"]]=0
    return pose


def rows(corpus, split):
    for i,r in enumerate(corpus.rows):
        if r["split"]!=split or r["variant"] or r["role"]!=0 or r["source"] not in ("real","semreact"):
            continue
        if r["source"]=="semreact" and not r["session"].startswith("scaled-"):
            continue
        yield i,r


def draw_evaluation(corpus,split):
    items=list(rows(corpus,split))
    real=[(i,r) for i,r in items if r["source"]=="real"]
    sem=[(i,r) for i,r in items if r["source"]=="semreact"]
    picked=[]
    present=set(range(1,4))
    while sem and len(picked)<3:
        entry=max(sem,key=lambda x:(len(present&set(corpus.labels[x[0]][:,0].tolist())),
                                   len(set(corpus.labels[x[0]][:,0].tolist()))))
        sem.remove(entry)
        present-=set(corpus.labels[entry[0]][:,0].tolist())
        picked.append(entry)
    return real+picked


def measurement(corpus,split,models,device):
    results=[]
    reference=corpus.personas[min(corpus.personas)]
    for i,r in draw_evaluation(corpus,split):
        path=corpus.path(i)
        y=load_tensor(path,"motion")
        valid=load_tensor(path,"mask")
        gold=corpus.labels[i]
        n=min(len(y)//2,125)
        event=torch.argwhere((gold[:,0]>0)&(gold[:,0]<UNKNOWN))
        begin=0 if r["source"]=="real" or not len(event) else min(max(0,int(event[0])//2-n//4),len(y)//2-n)
        motion=slice(2*begin,2*(begin+n))
        speech=load_tensor(path,"hidden",slice(begin,begin+n)).float()
        labels=plans(gold[motion][::2])
        scores={}
        for tag,(model,stats,bank) in models.items():
            prediction=motion_prediction(model,speech,labels,reference,bank,stats,device)
            posed=(prediction[:,100:103],y[motion,100:103],valid[motion,100:103])
            score=metrics(*posed)
            gaze=metrics(prediction[:,104:],y[motion,104:],valid[motion,104:])
            step=posed[2][1:]&posed[2][:-1]
            if score and step.any():
                a,b=(pose.diff(dim=0)[step] for pose in posed[:2])
                score["speed_ratio"]=float(a.square().mean().sqrt()/b.square().mean().sqrt().clamp_min(.000001))
                score["velocity_rmse_deg_per_frame"]=float((a-b).square().mean().sqrt().rad2deg())
            scores[tag]=dict(head=score,gaze=gaze)
        record=dict(track=r["id"],source=r["source"],start=begin,ticks=n,scores=scores)
        print(split,r["id"],{k:None if v["head"] is None else round(v["head"]["mae_deg"],3) for k,v in scores.items()},flush=True)
        results.append(record)
    return results


def aggregate(records):
    result={}
    for source in ("real","semreact"):
        data=[r["scores"] for r in records if r["source"]==source]
        result[source]={}
        for method in data[0]:
            for channel in ("head","gaze"):
                feats=[r[method][channel] for r in data if r[method][channel]]
                if not feats:
                    continue
                avg={}
                for key in ("mse_rad2","mae_deg","speed_ratio","velocity_rmse_deg_per_frame"):
                    valid=[x for x in feats if x.get(key) is not None]
                    if valid:
                        avg[key]=sum(x[key]*x["values"] for x in valid)/sum(x["values"] for x in valid)
                for key in ("acceleration_rms_rad_s2","reference_acceleration_rms_rad_s2"):
                    valid=[x for x in feats if x[key] is not None]
                    if valid:
                        avg[key]=float(np.sqrt(sum(x[key]**2*x["values"] for x in valid)/sum(x["values"] for x in valid)))
                result[source].setdefault(method,{})[channel]=avg
    return result


def load_models(device):
    old,_,receipt=load_v2(PREVIOUS/"temporal/best.pt",device)
    corpus=Corpus(PREVIOUS,receipt["stats"])
    bank=style_bank(corpus)
    model={"10a":(old,receipt["stats"],bank)}
    for name in ("longer","rolling","integrated"):
        path=ROOT/name/"best.pt"
        if path.exists():
            motion,_,info=load_v2(path,device)
            model[name]=(motion,info["stats"],bank)
    mlp=MatchedMLP().to(device).eval()
    mlp.load_state_dict(torch.load(PREVIOUS/"mlp/best.pt",map_location="cpu",weights_only=True)["motion"])
    model["mlp"]=(mlp,receipt["stats"],bank)
    return corpus,model


def run(device,stage):
    corpus,models=load_models(device)
    if stage=="validate":
        data=measurement(corpus,"val",models,device)
        results=aggregate(data)
        def tradeoff(k):
            score=results["real"][k]["head"]
            return score["mae_deg"]+.01*score["acceleration_rms_rad_s2"]
        pick=min(("longer","rolling"),key=tradeoff)
        print(pick,{k:tradeoff(k) for k in ("10a","longer","rolling","mlp")},flush=True)
        (ROOT/"pose-selection.json").write_text(json.dumps(dict(selected=pick,results=results,rows=data),indent=2)+"\n")
    else:
        data=measurement(corpus,"test",models,device)
        results=aggregate(data)
        (ROOT/"pose-test.json").write_text(json.dumps(dict(results=results,rows=data),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("validate","test"))
    p.add_argument("--device",default="cuda:0")
    a=p.parse_args()
    run(torch.device(a.device),a.stage)
