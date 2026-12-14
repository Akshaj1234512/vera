"""Run the approved Phase 10B train schedule and save exact-resume milestones."""

import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
from time import perf_counter, time

import numpy as np
import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from .data import GeometryData, LIMITED, MIXED, OFFLINE, POSE, ROOT, ROUTER, RoutingData
from .losses import JointTraining
from .validation import Validation, checkpoint_score, severe
from ..behavior_router.train import load_v2
from ..data_quality.prepare import save_atomic
from ..lip_sync.vocaset import private_dir
from ..motion_generator.model import HE
from ..refinement.articulation import Articulation
from ..refinement.geometry import Mouth
from ..speech_features.extract import digest
from ..training_preparation.dataset import Corpus


MILESTONES=(0,500,1000,3000,6000,9000,12000)
FIELDS=("flow","clean","route","offline_geometry","limited_geometry")


def load_mouth(path,frontend,device):
    model=Articulation(frontend=frontend).to(device)
    model.load_state_dict(torch.load(path,weights_only=True,map_location="cpu")["articulation"])
    return model


def gradients(groups,model):
    result={}
    for group in groups:
        norms=[p.grad.detach().float().norm() for p in group["params"] if p.grad is not None]
        result[group["name"]]=float(torch.stack(norms).norm()) if norms else 0.
    disallowed=[i for i in range(108) if i not in HE]
    masked=float(model.motion.output[-1].weight.grad[disallowed].abs().max())
    return result,masked


def run(cfg):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.use_deterministic_algorithms(True)
    local=int(os.environ.get("LOCAL_RANK",0))
    rank=int(os.environ.get("RANK",0))
    world=int(os.environ.get("WORLD_SIZE",1))
    device=torch.device(f"cuda:{local}")
    torch.cuda.set_device(device)
    if world>1:
        torch.distributed.init_process_group("nccl")
    if cfg.batch*world*cfg.accum!=64:
        raise ValueError("The approved effective pose batch is 64")
    torch.manual_seed(cfg.seed)
    motion,_,base=load_v2(POSE,device)
    _,router,_=load_v2(ROUTER,device)
    corpus=Corpus(MIXED,base["stats"])
    if corpus.stats["enabled"].nonzero().flatten().tolist()!=list(HE):
        raise ValueError("Unexpected motion masks. Oral geometry uses its own source and objective.")
    geo=Mouth().to(device).requires_grad_(False)
    offline=load_mouth(OFFLINE,"xlsr",device)
    local_mouth=load_mouth(LIMITED,"mel",device)
    model=JointTraining(motion,router,offline,local_mouth,geo).to(device)
    routes=RoutingData(corpus,device,model)
    oral,limited=(GeometryData(geo,device,x) for x in ("xlsr","mel"))
    check=Validation(corpus,routes,oral,limited,device) if rank==0 else None
    groups=[dict(name=name,params=list(params),multiplier=scale) for name,params,scale in (
        ("motion",(p for n,p in motion.named_parameters() if not n.startswith("speech.")),1.),
        ("speech_projection",motion.speech.parameters(),.2),
        ("router",router.parameters(),1.),
        ("offline",offline.parameters(),.5),
        ("limited",local_mouth.parameters(),.7))]
    optimizer=torch.optim.AdamW(groups,lr=5e-5,weight_decay=0.,fused=True)
    runner=DistributedDataParallel(model,device_ids=[local],broadcast_buffers=False) if world>1 else model
    out=private_dir(cfg.out)
    runtime=dict(batch=cfg.batch,world=world,accum=cfg.accum,seed=cfg.seed,steps=cfg.steps,geometry=digest(
                 Path("data/faceplex/phase10a2/geometry/index.json")),corpus=corpus.signature,
                 sources={x.parent.name:digest(x) for x in (POSE,ROUTER,OFFLINE,LIMITED)})
    last=out/"resume.pt"
    started=time()
    completed=0
    best=math.inf
    initial=None
    records=[]
    checks=[]
    elapsed=0.
    if cfg.resume:
        ck=torch.load(last,map_location="cpu",weights_only=True)
        if ck["runtime"]!=runtime:
            raise ValueError("Cannot resume with changed data, initialization, rank count, or schedule")
        runner_module=runner.module if world>1 else runner
        runner_module.load_state_dict(ck["training_model"])
        optimizer.load_state_dict(ck["optimizer"])
        completed,best,initial,records,checks,elapsed=(ck[key] for key in
                ("step","best","initial","records","checks","elapsed"))
    elif last.exists():
        raise FileExistsError(f"Existing run in {out}. Use --resume.")
    starts=time()
    torch.cuda.reset_peak_memory_stats()
    if rank==0:
        print(json.dumps(dict(stage="resume" if cfg.resume else "start",runtime=runtime,
                              gpu=torch.cuda.get_device_name(),time_utc=started)),flush=True)

    def save(step,validation,selection=None,milestone=False):
        nonlocal best
        if rank!=0:
            return
        if milestone or step==0:
            package=dict(motion=motion.state_dict(),router=router.state_dict(),stats=corpus.stats,step=step,
                         articulation=offline.state_dict(),limited=local_mouth.state_dict(),
                         calibration=validation["routing"],score=selection,frontend="xlsr",runtime=runtime)
            save_atomic(out/f"step-{step:05d}.pt",lambda f:torch.save(package,f))
            if selection is not None and selection["total"]<best:
                best=selection["total"]
                save_atomic(out/"VERA-FacePlex-V3.pt",lambda f:torch.save(package,f))
        snapshot=dict(training_model=model.state_dict(),optimizer=optimizer.state_dict(),step=step,runtime=runtime,
                      best=best,initial=initial,records=records,checks=checks,elapsed=elapsed+time()-starts)
        save_atomic(last,lambda f:torch.save(snapshot,f))
        (out/"training.json").write_text(json.dumps(dict(records=records,checks=checks,
                phase_seconds=snapshot["elapsed"]),indent=2,allow_nan=False)+"\n")

    if completed==0 and rank==0:
        initial=check.run(model)
        records.append(dict(step=0,validation=initial,selection=checkpoint_score(initial,initial)))
        save(0,initial,milestone=True)
        print(json.dumps(records[-1]),flush=True)
    if world>1:
        torch.distributed.barrier()
    last_score=perf_counter()
    counts=torch.zeros(8,device=device)
    logged=0
    ending=min(cfg.steps,cfg.stop_after or cfg.steps)
    for step in range(completed+1,ending+1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for micro in range(cfg.accum):
            key=cfg.seed+step*104729+rank*1049+micro
            rng=np.random.default_rng(key)
            pose_batch=corpus.batch(corpus.sample(rng,cfg.batch,"train"),device)
            router_batch=routes.batch(torch.Generator().manual_seed(key),device)
            a=oral.batch(rng,max(4,cfg.batch//2))
            b=limited.batch(rng,max(4,cfg.batch//2))
            flow_rng=torch.Generator(device=device).manual_seed(key)
            sync=runner.no_sync() if world>1 and micro+1<cfg.accum else nullcontext()
            with sync:
                loss,values,known=runner(pose_batch,router_batch,a,b,flow_rng,min(1.,step/500))
                (loss/cfg.accum).backward()
            counts[:5]+=values/cfg.accum
            counts[5:]+=known
        if step in (1,16):
            values,masked=gradients(groups,model)
            if not all(math.isfinite(value) and value>0 for value in values.values()) or masked!=0.:
                raise RuntimeError(f"Invalid task gradient signal {values} or masked jaw/expression gradient {masked}")
            if rank==0:
                checks.append(dict(step=step,gradient_norms=values,masked_output_gradient=masked))
                print(json.dumps(checks[-1]),flush=True)
        for group in groups:
            nn.utils.clip_grad_norm_(group["params"],1.,error_if_nonfinite=True)
        portion=step/500 if step<=500 else .1+.45*(1+math.cos(math.pi*(step-500)/(cfg.steps-500)))
        for group in optimizer.param_groups:
            group["lr"]=5e-5*portion*group["multiplier"]
        optimizer.step()
        logged+=1
        if step%250 and step not in MILESTONES and step!=ending:
            continue
        stop=torch.zeros(1,device=device)
        wall=perf_counter()-last_score
        if world>1:
            torch.distributed.all_reduce(counts)
        if rank==0:
            milestone=step in MILESTONES or (step==ending and step!=16)
            validation=check.run(model,milestone)
            selection=checkpoint_score(validation,initial) if milestone else None
            warnings=severe(validation,initial,milestone)
            if milestone and step>=1000:
                head=validation["rolling"]["head"]["mae_deg"]/initial["rolling"]["head"]["mae_deg"]
                gaze=validation["rolling"]["gaze"]["mae_deg"]/initial["rolling"]["gaze"]["mae_deg"]
                if head>1.20 and gaze>1.70:
                    warnings.append("rolling head and gaze accuracy")
            if step==16:
                for name in ("offline","limited"):
                    if validation[name]["aperture_mae_mm"]>1.2*initial[name]["aperture_mae_mm"]:
                        warnings.append("preflight "+name)
                if validation["pose_clean"]>1.2*initial["pose_clean"]:
                    warnings.append("preflight motion")
            row=dict(step=step,lr=5e-5*portion,step_rate=logged/wall,
                     averages=dict(zip(FIELDS,(counts[:5]/(logged*world)).tolist())),
                     supervised_closed_open_valid=counts[5:].long().tolist(),validation=validation,selection=selection,
                     severe=warnings,peak_allocated=torch.cuda.max_memory_allocated())
            records.append(row)
            previous=next((r for r in reversed(records[:-1])
                           if ("rolling" in r["validation"])==milestone),{})
            if warnings and (step==16 or bool(set(warnings)&set(previous.get("severe",[])))):
                stop.fill_(1)
            save(step,validation,selection,milestone)
            print(json.dumps(row,allow_nan=False),flush=True)
        counts.zero_()
        logged=0
        if world>1:
            torch.distributed.broadcast(stop,0)
        if bool(stop.item()):
            raise RuntimeError("Persistent validation degradation. Exact resume checkpoint preserved.")
        last_score=perf_counter()
    if world>1:
        torch.distributed.destroy_process_group()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"run")
    p.add_argument("--steps",type=int,default=12000,choices=(12000,))
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--accum",type=int,default=2)
    p.add_argument("--seed",type=int,default=1234)
    p.add_argument("--stop-after",type=int)
    p.add_argument("--resume",action="store_true")
    run(p.parse_args())
