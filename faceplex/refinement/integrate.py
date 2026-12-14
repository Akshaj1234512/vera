"""Pilot a joint package with geometry-supervised mouth and FacePlex head/gaze."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .articulation import Articulation, SpeechData, measure, metrics, objective
from .geometry import Mouth, ROOT
from ..behavior_router.train import load_v2
from ..data_quality.prepare import save_atomic
from ..lip_sync.vocaset import private_dir
from ..training_preparation.dataset import Corpus
from ..training_preparation.train import Joint
from .motion import PREVIOUS


def read(path):
    return json.loads(path.read_text())


def run(args):
    torch.manual_seed(815)
    rng=np.random.default_rng(815)
    device=torch.device(args.device)
    selection=read(ROOT/"pose-selection.json")["selected"]
    flow,router,meta=load_v2(ROOT/selection/"best.pt",device)
    corpus=Corpus(PREVIOUS,meta["stats"])
    task=Joint(flow,router,temporal=True,roll_history=(selection=="rolling")).train()
    router.requires_grad_(False)
    valid=read(ROOT/"router-calibrated/results.json")
    routing=torch.load(ROOT/"router-calibrated/best.pt",weights_only=True,map_location="cpu")

    candidates=[ROOT/"articulation",ROOT/"articulation-xlsr"]
    def key(directory):
        vals=read(directory/"training.json")
        return min(x["aperture_mae_mm"]+.35*x["neutral_relative_lip_rms_mm"] for x in vals)
    start=min(candidates,key=key)
    state=torch.load(start/"best.pt",weights_only=True,map_location=device)
    frontend=state.get("frontend","mel")
    mouth=Articulation(frontend=frontend).to(device)
    mouth.load_state_dict(state["articulation"])
    geo=Mouth().to(device)
    data=SpeechData(ROOT/"geometry",geo,device,frontend)
    parameters=list(flow.parameters())+list(mouth.parameters())
    optim=torch.optim.AdamW([dict(params=flow.parameters(),lr=1e-5),dict(params=mouth.parameters(),lr=1.5e-4)],
                            weight_decay=0,fused=device.type=="cuda")
    stats=corpus.stats
    out=private_dir(ROOT/"integrated")
    logs=[]
    best=float("inf")
    check=np.random.default_rng(607)
    validation=corpus.sample(check,32,"val")
    for step in range(1,args.steps+1):
        optim.zero_grad(set_to_none=True)
        generator=torch.Generator(device=device).manual_seed(2017+step)
        sample=corpus.sample(rng,8,"train")
        with torch.autocast(device.type,torch.bfloat16,enabled=device.type=="cuda"):
            terms=task(corpus.batch(sample,device),generator)
        # The calibrated event head is frozen in the final package. Its score
        # projection is retained separately while motion adapts to its own loss.
        loss=terms[1]+.06*terms[5]+.015*terms[6]
        face=objective(mouth,geo,data.batch(rng))
        (loss+face).backward()
        nn.utils.clip_grad_norm_(parameters,3.,error_if_nonfinite=True)
        optim.step()
        if step==1 or step%50==0 or step==args.steps:
            task.eval()
            mouth.eval()
            with torch.inference_mode(),torch.autocast(device.type,torch.bfloat16,enabled=device.type=="cuda"):
                val_generator=torch.Generator(device=device).manual_seed(218)
                errors=[task(corpus.batch(validation[i:i+8],device),val_generator)[2]
                        for i in range(0,len(validation),8)]
                val_motion=float(torch.stack(errors).mean())
            oral=metrics(measure(mouth,geo,data.tracks["val"],False))
            row=dict(step=step,train_flow=float(loss.detach()),train_mouth=float(face.detach()),
                     validation_pose=val_motion,**oral)
            logs.append(row)
            print(json.dumps(row),flush=True)
            selection_score=val_motion+oral["aperture_mae_mm"]+.35*oral["neutral_relative_lip_rms_mm"]
            if selection_score<best:
                best=selection_score
                snapshot=dict(motion=flow.state_dict(),router=router.state_dict(),stats=stats,
                              articulation=mouth.state_dict(),frontend=frontend,routing=routing,
                              step=step,pose_initialization=selection,oral_initialization=start.name)
                save_atomic(out/"best.pt",lambda f:torch.save(snapshot,f))
            task.train()
            mouth.train()
    (out/"training.json").write_text(json.dumps(logs,indent=2)+"\n")
    saved=torch.load(out/"best.pt",weights_only=True,map_location=device)
    mouth.load_state_dict(saved["articulation"])
    for split in ("val","test"):
        (out/("oral-"+split+".json")).write_text(json.dumps(measure(mouth,geo,data.tracks[split]),indent=2)+"\n")
    print("Integrated checkpoint",saved["step"],saved["frontend"],"router",valid["selection"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--steps",type=int,default=220)
    run(p.parse_args())
