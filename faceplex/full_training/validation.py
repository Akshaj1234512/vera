"""Fixed validation sets, operating-point selection and non-collapse checks."""

from itertools import product

import numpy as np
import torch

from ..behavior_router.model import plans
from ..motion_generator.evaluate import metrics as motion_metrics
from ..refinement.articulation import measure
from ..refinement.motion import motion_prediction
from ..refinement.routing import evaluate as event_evaluate
from ..training_preparation.dataset import load_tensor
from ..training_preparation.evaluate import style_bank


def oral_summary(rows):
    counts=("opening_hits","opening_count","near_closed_count","false_open_near_closed",
            "contact_proxies","contact_proxy_hits")
    result={}
    for condition in rows[0]["scores"]:
        samples=[row["scores"][condition] for row in rows]
        result[condition]={key:sum(x[key] for x in samples) if key in counts else float(np.mean([x[key] for x in samples]))
                           for key in samples[0]}
    return result


@torch.inference_mode()
def route_predictions(model, tracks, temp=1.):
    result=[]
    for seq,labels in tracks:
        logits,state=model.route(seq)
        result.append((logits.div(temp).softmax(-1).cpu().numpy(),state.argmax(-1).cpu().numpy(),labels))
    return result


@torch.inference_mode()
def calibration(model, tracks):
    # Fit temperature with validation labels, then choose a causal event
    # operating point on the same split. No test data enters this class.
    raw,labels=zip(*[(model.route(x)[0].cpu(),y[::2,0]) for x,y in tracks])
    logits=torch.cat(raw)
    y=torch.cat(labels)
    keep=y<4
    temp=min((.7,.9,1.,1.2,1.5,1.8,2.2,2.7),key=lambda t:float(torch.nn.functional.cross_entropy(logits[keep]/t,y[keep])))
    predictions=route_predictions(model,tracks,temp)
    def rank(x):
        return (x["idle_false_rate"]<.10 and x["recall"]>=.60,x["idle_false_rate"]<.10,x["f1"],x["recall"])
    seen=set()
    best=None
    def trial(value,confirm,duration,ratio):
        nonlocal best
        key=(value,confirm,duration,ratio)
        if key in seen:
            return
        seen.add(key)
        cfg=dict(thresholds=value,confirm=confirm,minimum=3,maximum=duration,cooldown=3,idle_ratio=ratio)
        result=event_evaluate(predictions,cfg)
        if best is None or rank(result)>rank(best[0]):
            best=(result,cfg)
    grid=(.24,.35,.43,.51,.58,.65,.72,.8,.88)
    for p,confirm,ratio in product(grid,(1,2,3),(.65,1.)):
        trial((p,p,p),confirm,12,ratio)
    observed=set(torch.cat([x[:,0] for _,x in tracks]).tolist())
    for c in range(1,4):
        if c not in observed:
            continue
        current=best[1]
        for value in grid:
            margins=list(current["thresholds"])
            margins[c-1]=value
            trial(tuple(margins),current["confirm"],current["maximum"],current["idle_ratio"])
    current=best[1]
    for hold in (8,16):
        trial(current["thresholds"],current["confirm"],hold,current["idle_ratio"])
    return dict(temperature=temp,controls=best[1],events=best[0])


def summarize_pose(rows):
    out={}
    for group in ("head","gaze"):
        value=[r[group] for r in rows if r[group]]
        if not value:
            continue
        weighted=sum(v["values"] for v in value)
        results={}
        for k in ("mae_deg","mse_rad2","velocity_rmse_deg"):
            results[k]=sum(v[k]*v["values"] for v in value)/weighted
        for k in ("acceleration_rms_rad_s2","reference_acceleration_rms_rad_s2","speed_ratio"):
            if all(v[k] is not None for v in value):
                results[k]=float(np.sqrt(sum(v[k]**2*v["values"] for v in value)/weighted))
        out[group]=results
    return out


def score_pose(pose, truth, valid):
    result={}
    for group,idx in (("head",slice(100,103)),("gaze",slice(104,108))):
        p,y,m=(arr[:,idx] for arr in (pose,truth,valid))
        score=motion_metrics(p,y,m)
        if score:
            good=m[1:]&m[:-1]
            a,b=p.diff(dim=0)[good],y.diff(dim=0)[good]
            score["velocity_rmse_deg"]=float((a-b).square().mean().sqrt().rad2deg()) if len(a) else 0.
            score["speed_ratio"]=float(a.square().mean().sqrt()/b.square().mean().sqrt().clamp_min(.000001)) if len(a) else None
        result[group]=score
    return result


class Validation:
    def __init__(self,corpus,routes,oral,limited,device):
        self.corpus,self.routes,self.oral,self.limited,self.device=corpus,routes,oral,limited,device
        self.persona=corpus.personas[min(corpus.personas)]
        self.style=style_bank(corpus)
        self.fixed=corpus.sample(np.random.default_rng(7017),32,"val")
        self.real=[]
        for i,row in enumerate(corpus.rows):
            if row["source"]=="real" and row["role"]==0 and row["split"]=="val":
                x=load_tensor(corpus.path(i),"hidden")[:125].float()
                n=len(x)*2
                self.real.append((x,corpus.labels[i][:n],load_tensor(corpus.path(i),"motion")[:n],
                                  load_tensor(corpus.path(i),"mask")[:n]))

    @torch.inference_mode()
    def run(self,model,milestone=True):
        model.eval()
        rng=torch.Generator(device=self.device).manual_seed(2065)
        clean=[]
        for i in range(0,len(self.fixed),8):
            batch=self.corpus.batch(self.fixed[i:i+8],self.device)
            clean.append(float(model.motion_loss(batch,rng)[1]))
        offline=oral_summary(measure(model.offline,model.geometry,self.oral.tracks["val"],False))["aligned"]
        causal=oral_summary(measure(model.limited,model.geometry,self.limited.tracks["val"],False))["aligned"]
        reports=dict(pose_clean=float(np.mean(clean)),offline=offline,limited=causal)
        if milestone:
            rows=[]
            for h,y,target,valid in self.real:
                p=motion_prediction(model.motion,h,plans(y[::2]),self.persona,self.style,self.corpus.stats,self.device)
                rows.append(score_pose(p,target,valid))
            reports["rolling"]=summarize_pose(rows)
            reports["routing"]=calibration(model,self.routes.validation)
        return reports


def oral_cost(current, initial):
    def miss(row):
        bad=row["false_open_near_closed"]/max(row["near_closed_count"],1)
        miss_open=1-row["opening_hits"]/max(row["opening_count"],1)
        return .25+bad+miss_open
    return (.5*current["aperture_mae_mm"]/initial["aperture_mae_mm"]
            +.25*current["neutral_relative_lip_rms_mm"]/initial["neutral_relative_lip_rms_mm"]
            +.25*miss(current)/miss(initial))


def checkpoint_score(current, initial):
    motion=current["rolling"]
    base=initial["rolling"]
    pose=.55*motion["head"]["mae_deg"]/base["head"]["mae_deg"]+.25*motion["gaze"]["mae_deg"]/base["gaze"]["mae_deg"]
    # Score deviation from the true acceleration, including any undershoot.
    def excess(row):
        head=row["head"]
        return 2+abs(head["acceleration_rms_rad_s2"]-head["reference_acceleration_rms_rad_s2"])
    pose+=.20*excess(motion)/excess(base)
    offline=oral_cost(current["offline"],initial["offline"])
    limited=oral_cost(current["limited"],initial["limited"])
    event=current["routing"]["events"]
    def router_cost(x):
        return 1-x["f1"]+2*max(0.,x["idle_false_rate"]-.10)+.35*max(0.,.60-x["recall"])
    router=router_cost(event)/max(.25,router_cost(initial["routing"]["events"]))
    return dict(total=(pose+(.8*offline+.2*limited)+router)/3,pose=pose,offline=offline,limited=limited,router=router)


def severe(current, initial, milestone):
    problems=[]
    for mode in ("offline","limited"):
        x,y=current[mode],initial[mode]
        if (x["aperture_mae_mm"]>1.65*y["aperture_mae_mm"]
                or x["opening_hits"]<.25*x["opening_count"]
                or x["aperture_r"]<.10 and y["aperture_r"]>.32):
            problems.append(mode+" articulation")
    if current["pose_clean"]>2.5*initial["pose_clean"]:
        problems.append("motion flow")
    if milestone:
        x,y=current["rolling"]["head"],initial["rolling"]["head"]
        if x["acceleration_rms_rad_s2"]>max(85,2.5*y["acceleration_rms_rad_s2"]) or x["speed_ratio"]<.35:
            problems.append("rolling head continuity")
        e=current["routing"]["events"]
        if e["recall"]<.10 or e["idle_false_rate"]>.30:
            problems.append("semantic routing")
    return problems
