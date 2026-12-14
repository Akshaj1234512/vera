"""Evaluate frozen Phase 10B selection on held-out geometry and conversations."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .calibrate import RouterWithProjection
from .data import MIXED, ROOT, ROUTER, routing_tracks
from .losses import JointTraining, gap_targets
from .validation import oral_summary, route_predictions, score_pose, summarize_pose
from ..baseline.data import PILOT_INDEX
from ..baseline.train import load_checkpoint as load_v0
from ..behavior_router.model import plans, route
from ..behavior_router.train import load_v2
from ..motion_generator.data import crossfade, sources
from ..motion_generator.model import rollout
from ..motion_generator.train import MatchedMLP, load as load_v1
from ..refinement.articulation import Articulation, SpeechData, measure
from ..refinement.geometry import Mouth, ROOT as REFINEMENT
from ..refinement.routing import controls, evaluate as routing_eval
from ..training_preparation.dataset import Corpus, load_tensor
from ..training_preparation.evaluate import style_bank


def read(path):
    return json.loads(path.read_text())


def segments(mask):
    edges=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(np.int8)))
    return [(int(a),int(b)) for a,b in zip(edges[::2],edges[1::2]) if b-a>=2]


def event_match(actual, predicted):
    """Match sustained 25 Hz closures by overlap, then compare their endpoints."""
    free=set(range(len(predicted)))
    offsets=[]
    for a,b in actual:
        overlapping=[(min(b,d)-max(a,c),-abs(c-a),j) for j,(c,d) in enumerate(predicted)
                     if j in free and min(b,d)>max(a,c)]
        if overlapping:
            _,_,j=max(overlapping)
            c,d=predicted[j]
            free.remove(j)
            offsets.append(dict(close_delta_ms=(c-a)*40,release_delta_ms=(d-b)*40,reference_end=b,predicted_end=d))
    return offsets


@torch.inference_mode()
def geometry_events(model, geo, tracks):
    summaries={}
    for variant,shift in (("aligned",0),("delayed_400ms",-10),("advanced_400ms",10)):
        openings=closures=predicted=0
        matches=[]
        reference_release=0
        closure_hits=0
        opens_err=[]
        for _,row in tracks:
            x=row["x"]
            idx=torch.arange(len(x),device=x.device).add(shift).clamp(0,len(x)-1)
            pose=model(x[idx])
            shape=row["shape"].expand(len(x),-1)
            raw=geo.vertices(shape,pose)
            true=geo.landmarks(row["geometry"])*1e3
            control=geo.landmarks(raw+row["template"]-row["zero"])*1e3
            _,near,wide=gap_targets(geo,true,row["valid"])
            estimated,is_near,is_open=gap_targets(geo,control,row["valid"])
            closure=segments(near.cpu().numpy())
            prediction=segments(is_near.cpu().numpy())
            # Releases must be followed by an independently open frame within
            # 200 ms in each corresponding trace. Unknown scans are excluded.
            matched=event_match(closure,prediction)
            reference_release+=sum(bool(wide[b:b+5].any()) for _,b in closure)
            for pair in matched:
                b,d=pair["reference_end"],pair["predicted_end"]
                if wide[b:b+5].any() and is_open[d:d+5].any():
                    matches.append(pair["release_delta_ms"])
            closures+=len(closure)
            predicted+=len(prediction)
            closure_hits+=len(matched)
            if matched:
                opens_err.extend(item["close_delta_ms"] for item in matched)
            openings+=int(wide.sum())
        summaries[variant]=dict(reference_closures=closures,predicted_closures=predicted,matched_closures=closure_hits,
                                 close_precision=closure_hits/max(1,predicted),close_recall=closure_hits/max(1,closures),
                                 closure_median_absolute_error_ms=float(np.median(np.abs(opens_err))) if opens_err else None,
                                 reference_releases=reference_release,matched_releases=len(matches),
                                 release_median_absolute_error_ms=float(np.median(np.abs(matches))) if matches else None,
                                 reference_open_frames=openings)
    return summaries


class Comparison:
    def __init__(self,bundle,device):
        self.device=device
        self.model,router,self.best=load_v2(bundle,device)
        self.corpus=Corpus(MIXED,self.best["stats"])
        self.persona=self.corpus.personas[min(self.corpus.personas)]
        self.bank=style_bank(self.corpus)
        self.offline=Articulation(frontend="xlsr").to(device).eval()
        self.offline.load_state_dict(self.best["articulation"])
        self.limited=Articulation(frontend="mel").to(device).eval()
        self.limited.load_state_dict(self.best["limited"])
        self.new=JointTraining(self.model,router,self.offline,self.limited,Mouth().to(device)).eval()
        projection=self.model.speech
        if "router_speech" in self.best:
            projection=nn.Linear(4096,512).to(device)
            projection.load_state_dict(self.best["router_speech"])
        self.deployment=RouterWithProjection(projection,router)
        self.v2,self.router2,self.v2_meta=load_v2(ROOT.parent/"phase9/VERA-FacePlex-V2.pt",device)
        self.v1,self.v1_meta=load_v1(ROOT.parent/"phase8/VERA-FacePlex-V1.pt",device)
        self.v1_bank=sources()[1]
        self.v0=load_v0(ROOT.parent/"phase5/VERA-FacePlex-V0-masked-motion.pt",PILOT_INDEX)[0].to(device)
        self.mlp=MatchedMLP().to(device).eval()
        self.mlp.load_state_dict(torch.load(MIXED/"mlp/best.pt",weights_only=True,map_location="cpu")["motion"])
        self.old,self.old_router,self.old_meta=load_v2(ROUTER,device)
        self.longer,_,self.long_meta=load_v2(REFINEMENT/"longer/best.pt",device)

    @torch.inference_mode()
    def decisions(self, model, x):
        from ..behavior_router.model import causal_pool

        if model=="v2":
            return route(self.router2,self.v2.speech,x.to(self.device))[0].cpu()
        features=causal_pool(x.to(self.device))
        logits,state=self.deployment.route(features)
        cfg=self.best["calibration"]
        prob=logits.div(cfg["temperature"]).softmax(-1).cpu().numpy()
        return torch.from_numpy(controls(prob,state.argmax(-1).cpu().numpy(),**cfg["controls"]))

    @torch.inference_mode()
    def motion(self,name,speech,ticks,seed=1234):
        if name=="v0":
            return self.v0(speech.to(self.device)).flatten(0,1).cpu()
        models={"v1":(self.v1,self.v1_meta["stats"],self.v1_bank),
                "v2":(self.v2,self.v2_meta["stats"],self.v2_meta["references"]),
                "10a":(self.old,self.old_meta["stats"],self.bank),
                "10a2":(self.longer,self.long_meta["stats"],self.bank),
                "mlp":(self.mlp,self.best["stats"],self.bank),
                "v3":(self.model,self.best["stats"],self.bank)}
        model,stats,bank=models[name]
        windows=plans(ticks)
        control=windows[:,:2].flatten(0,1)
        style=crossfade(control,(bank-stats["mean"])/stats["std"])
        inputs=[x.to(self.device) for x in (speech,control,(self.persona-stats["mean"])/stats["std"],style,
                                         -stats["mean"]/stats["std"],stats["enabled"])]
        with torch.autocast(self.device.type,torch.bfloat16,enabled=self.device.type=="cuda"):
            if name=="mlp":
                pose=model.rollout(*inputs)
            else:
                pose=rollout(model,*inputs,seed=seed,control_windows=windows.to(self.device))
        output=pose.float().cpu()*stats["std"]+stats["mean"]
        output[:,~stats["enabled"]]=0
        if not output.isfinite().all():
            raise ValueError("Invalid sampled facial motion")
        return output


def choice(corpus):
    real,semantic=[],[]
    for i,row in enumerate(corpus.rows):
        if row["split"]!="test" or row["role"] or row["variant"]:
            continue
        if row["source"]=="real":
            real.append(i)
        if row["source"]=="semreact" and row["session"].startswith("scaled-"):
            semantic.append(i)
    tests=[]
    missing={1,2,3}
    while semantic and len(tests)<3:
        index=max(semantic,key=lambda i:(len(missing&set(corpus.labels[i][:,0].tolist())),
                                        len(set(corpus.labels[i][:,0].tolist()))))
        semantic.remove(index)
        missing-=set(corpus.labels[index][:,0].tolist())
        tests.append(index)
    return real+tests


def window(comp,i):
    corpus=comp.corpus
    row=corpus.rows[i]
    path=corpus.path(i)
    h=load_tensor(path,"hidden").float()
    labels=corpus.labels[i]
    events=torch.argwhere((labels[:,0]>0)&(labels[:,0]<4))
    n=min(len(h),125)
    start=0 if row["source"]=="real" or not len(events) else min(max(0,int(events[0])//2-n//4),len(h)-n)
    end=start+n
    return h, labels, slice(start,end), slice(2*start,2*end)


@torch.inference_mode()
def test(comp,out):
    oral={}
    for name,model,frontend in (("offline",comp.offline,"xlsr"),("limited",comp.limited,"mel")):
        data=SpeechData(REFINEMENT/"geometry",comp.new.geometry,comp.device,frontend,partitions=("test",))
        tracks=data.tracks["test"]
        oral[name]=dict(summary=oral_summary(measure(model,comp.new.geometry,tracks)),
                        timing=geometry_events(model,comp.new.geometry,tracks))
    evaluation=[(x.to(comp.device),y) for _,x,y in routing_tracks(comp.corpus,("test",))]
    cfg=comp.best["calibration"]
    current=route_predictions(comp.deployment,evaluation,cfg["temperature"])
    reaction=dict(v3=routing_eval(current,cfg["controls"],True),
                  v3_unfiltered=routing_eval(current,None,True),
                  v2=read(MIXED/"evaluation-test.json")["receipts"]["v2"])
    # Historical Phase 10A already ran on these same 13 held-out dialogues.
    reaction["10a"]=read(MIXED/"evaluation-test.json")["receipts"]["pilot"]
    records=[]
    trajectories={}
    for i in choice(comp.corpus):
        row=comp.corpus.rows[i]
        h,labels,parts,frame=window(comp,i)
        target=load_tensor(comp.corpus.path(i),"motion")[frame]
        mask=load_tensor(comp.corpus.path(i),"mask")[frame]
        with np.load(row["audio"]) as f:
            pcm=f["audio"][:,parts.start*1280:parts.stop*1280]
        scores={}
        track={}
        for name in ("v0","v1","v2","10a","10a2","mlp","v3","v3_auto","v3_idle"):
            which="v3" if name.startswith("v3") else name
            p=labels[frame][::2].clone()
            if name in ("v3_auto","v2"):
                p=comp.decisions(which,h)[parts]
            if name=="v3_idle":
                p[:,0]=0
                p[:,2]=0
            estimate=comp.motion(which,h[parts],p)
            scores[name]=score_pose(estimate,target,mask)
            track[name]=estimate.numpy()
        site=out/"trajectories"
        site.mkdir(exist_ok=True)
        np.savez_compressed(site/(row["id"]+".npz"),audio=pcm,reference=target.masked_fill(~mask,0).numpy(),**track)
        records.append(dict(source=row["source"],name=row["id"],scores=scores))
        if row["source"]=="semreact" and not trajectories:
            p=comp.decisions("v3",h)[parts]
            samples=[comp.motion("v3",h[parts],p,seed=seed).numpy() for seed in (1234,1235,1236)]
            trajectories=dict(head_pair_rms_deg=float(np.rad2deg(np.sqrt(np.mean([
                            np.mean((samples[k][:,100:103]-samples[j][:,100:103])**2)
                            for j,k in ((0,1),(0,2),(1,2))])))),
                              gaze_pair_rms_deg=float(np.rad2deg(np.sqrt(np.mean([
                            np.mean((samples[k][:,104:]-samples[j][:,104:])**2)
                            for j,k in ((0,1),(0,2),(1,2))])))))
        print(row["source"],row["id"],{n:None if s["head"] is None else round(s["head"]["mae_deg"],2)
                                      for n,s in scores.items()},flush=True)
    pooled={}
    for source in ("real","semreact"):
        pooled[source]={name:summarize_pose([x["scores"][name] for x in records if x["source"]==source])
                        for name in records[0]["scores"]}
    summary=dict(best_step=comp.best["step"],articulation=oral,router=reaction,motion=pooled,motion_diversity=trajectories)
    (out/"test.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"run")
    p.add_argument("--device",default="cuda:0")
    a=p.parse_args()
    test(Comparison(a.out/"VERA-FacePlex-V3-Calibrated.pt",torch.device(a.device)),a.out)
