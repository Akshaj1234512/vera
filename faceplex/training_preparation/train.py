"""Train on frozen features with masked flow matching and causal behavior labels."""

import argparse
from contextlib import nullcontext
import json
import math
import os
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn.functional import cross_entropy
from torch.nn.parallel import DistributedDataParallel

from .dataset import Corpus
from .generate import ROOT
from ..behavior_router.model import LAMBDA_ROUTE, BehaviorRouter
from ..behavior_router.train import load_v2
from ..data_quality.prepare import save_atomic
from ..motion_generator.model import DIM, UNKNOWN, MotionGenerator, component_values, training_path
from ..motion_generator.train import MatchedMLP, masked_loss

BASE = ROOT.parent/"phase9/VERA-FacePlex-V2.pt"


def derivative_terms(prediction, target, valid):
    # Include the join between the two 8-frame targets. Both must be supervised.
    prediction, target, valid = (x.reshape(-1, 16, x.shape[-1]) for x in (prediction, target, valid))
    mask_v = valid[:,1:] & valid[:,:-1]
    mask_a = mask_v[:,1:] & mask_v[:,:-1]
    return (masked_loss(prediction.diff(dim=1), target.diff(dim=1), mask_v),
            masked_loss(prediction.diff(n=2,dim=1),target.diff(n=2,dim=1),mask_a))


class Joint(nn.Module):
    def __init__(self, motion, router, temporal=False, mlp=False, roll_history=False):
        super().__init__()
        self.motion, self.router = motion, router
        self.temporal, self.mlp = temporal, mlp
        self.roll_history = roll_history

    def forward(self, batch, generator):
        motion, valid, speech, history, old, persona, style, control, pooled, labels, annotated = batch
        context = speech, history, old, persona, style, control
        if self.mlp:
            clean = self.motion(*context).float()
            m = masked_loss(clean,motion,valid)
            off = m.new_zeros(())
            return torch.stack((m,m,m,off,off,off,off))
        noisy, t, target = training_path(motion, generator)
        if self.roll_history and self.training:
            first = self.motion(noisy[::2],t[::2],*(item[::2] for item in context))
            estimate = noisy[::2] + (1-component_values(t[::2]))*first.detach().float()
            use = torch.rand((len(first),1,1), device=first.device, generator=generator) < .5
            previous = torch.where(use & valid[::2],estimate,history[1::2])
            second = self.motion(noisy[1::2],t[1::2],speech[1::2],previous,old[1::2],
                                 persona[1::2],style[1::2],control[1::2])
            velocity = torch.stack((first,second),dim=1).flatten(0,1)
        else:
            velocity = self.motion(noisy,t,*context)
        clean = noisy + (1-component_values(t))*velocity.float()
        flow = masked_loss(velocity,target,valid)
        estimate = masked_loss(clean,motion,valid)
        reaction,state=(x.float().repeat_interleave(2,dim=0) for x in self.router(pooled,self.motion.speech))
        labels = labels.flatten(0,1)
        annotated = annotated.repeat_interleave(2)
        reaction_mask = annotated & (labels[:,0] != UNKNOWN)
        state_mask = annotated & (labels[:,1] < 2)
        r = cross_entropy(reaction[reaction_mask],labels[reaction_mask,0],reduction="sum") / reaction_mask.sum().clamp_min(1)
        s = cross_entropy(state[state_mask],labels[state_mask,1],reduction="sum") / state_mask.sum().clamp_min(1)
        v,a = derivative_terms(clean,motion,valid)
        loss = flow + LAMBDA_ROUTE*(r+s)
        if self.temporal:
            loss = loss + .06*v + .015*a
        return torch.stack((loss,flow,estimate,r,s,v,a))


def run(cfg):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.use_deterministic_algorithms(True)
    world = int(os.environ.get("WORLD_SIZE","1"))
    rank = int(os.environ.get("RANK","0"))
    device = torch.device(f"cuda:{os.environ['LOCAL_RANK']}" if world>1 else cfg.device)
    if device.type=="cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats()
    if world>1:
        torch.distributed.init_process_group("nccl")
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if cfg.from_scratch:
        motion,router = MotionGenerator().to(device),BehaviorRouter().to(device)
        stats = dict(mean=torch.zeros(DIM),std=torch.ones(DIM),enabled=torch.zeros(DIM,dtype=torch.bool))
        origin = "random-initialization"
    else:
        motion,router,base = load_v2(cfg.base,device)
        stats = base["stats"]
        origin = sha256(cfg.base.read_bytes()).hexdigest()
    if cfg.mlp:
        motion,router = MatchedMLP().to(device),None
    corpus = Corpus(cfg.root,stats)
    model = Joint(motion,router,cfg.temporal,cfg.mlp,cfg.roll_history).to(device)
    groups = [dict(params=motion.parameters(), multiplier=1.)]
    if router is not None:
        groups.append(dict(params=router.parameters(), multiplier=cfg.router_lr))
    opt = torch.optim.AdamW(groups,lr=cfg.lr,weight_decay=0.,fused=device.type=="cuda")
    setting = dict(manifest=corpus.signature,base=origin,lr=cfg.lr,router_lr=cfg.router_lr,
                   steps=cfg.steps,warmup=cfg.warmup,seed=cfg.seed,world=world,batch=cfg.batch,
                   accum=cfg.accum,temporal=cfg.temporal,amp=not cfg.fp32,mlp=cfg.mlp)
    if cfg.roll_history:
        setting["roll_history"] = True
    logs = []
    best = math.inf
    completed = 0
    last = cfg.out/"last.pt"
    if cfg.resume:
        previous = torch.load(last,map_location="cpu",weights_only=True)
        if previous["config"]!=setting:
            raise ValueError("Dataset or optimizer settings changed since this checkpoint")
        model.load_state_dict(previous["joint"])
        opt.load_state_dict(previous["optimizer"])
        completed, best, logs = previous["step"],previous["best"],previous["history"]
    elif last.exists():
        raise FileExistsError(f"{last} already exists. Resume it or choose a different output directory.")
    runner = DistributedDataParallel(model,device_ids=[device.index]) if world>1 else model
    cfg.out.mkdir(parents=True,exist_ok=True)
    if rank==0:
        print(json.dumps(dict(settings=setting,model_parameters=sum(p.numel() for p in model.parameters()),
                              process_device=str(device),training_values=corpus.audit_counts)),flush=True)

    def batch_eval():
        model.eval()
        rng = np.random.default_rng(cfg.seed+172)
        gen = torch.Generator(device=device).manual_seed(cfg.seed+182)
        holdout = corpus.sample(rng, max(16,cfg.batch*3),"val")
        with torch.inference_mode(), torch.autocast(device.type,torch.bfloat16,enabled=device.type=="cuda" and not cfg.fp32):
            return torch.stack([model(corpus.batch(holdout[i:i+cfg.batch],device),gen)
                                for i in range(0,len(holdout),cfg.batch)]).mean(0).tolist()

    fields = ("total","flow","clean","reaction","state","velocity","acceleration")
    total = torch.zeros(len(fields),device=device)
    reached = min(cfg.steps,cfg.stop_after or cfg.steps)
    clock, updates = perf_counter(), 0
    if completed==0 and rank==0:
        logs.append(dict(step=0,validation=dict(zip(fields,batch_eval()))))
    for step in range(completed+1,reached+1):
        model.train()
        opt.zero_grad(set_to_none=True)
        for micro in range(cfg.accum):
            seed = cfg.seed+step*104729+rank*1049+micro
            refs = corpus.sample(np.random.default_rng(seed),cfg.batch,"train")
            gen = torch.Generator(device=device).manual_seed(seed)
            sync = runner.no_sync() if world>1 and micro<cfg.accum-1 else nullcontext()
            with sync:
                with torch.autocast(device.type,torch.bfloat16,enabled=device.type=="cuda" and not cfg.fp32):
                    losses = runner(corpus.batch(refs,device),gen)
                (losses[0]/cfg.accum).backward()
            total += losses.detach()/cfg.accum
        if not corpus.stats["enabled"][103] and not cfg.mlp and model.motion.output[-1].weight.grad[103].any():
            raise RuntimeError("Masked jaw target leaked a gradient")
        grad = nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        ratio = (step/max(cfg.warmup,1) if step <= cfg.warmup else
                 .1+.45*(1+math.cos(math.pi*(step-cfg.warmup)/max(cfg.steps-cfg.warmup,1))))
        for group in opt.param_groups:
            group["lr"]=cfg.lr*ratio*group["multiplier"]
        opt.step()
        updates += 1
        if step%cfg.log_every and step!=reached:
            continue
        elapsed = perf_counter()-clock
        if world>1:
            torch.distributed.all_reduce(total)
        if rank==0:
            val = dict(zip(fields,batch_eval()))
            row = dict(step=step,learning_rate=cfg.lr*ratio,grad_norm=float(grad),steps_per_second=updates/elapsed,
                       training=dict(zip(fields,(total/(updates*world)).tolist())),validation=val,
                       peak_bytes=(torch.cuda.max_memory_allocated() if device.type=="cuda" else 0),
                       reserved_bytes=(torch.cuda.max_memory_reserved() if device.type=="cuda" else 0))
            logs.append(row)
            key = val["clean"] + (LAMBDA_ROUTE*(val["reaction"]+val["state"]) if not cfg.mlp else 0.)
            better = key<best
            best = min(best,key)
            snapshot = dict(joint=model.state_dict(),config=setting,optimizer=opt.state_dict(),step=step,
                            best=best,history=logs,stats=corpus.stats,motion=motion.state_dict())
            if router is not None:
                snapshot["router"]=router.state_dict()
            save_atomic(last,lambda f: torch.save(snapshot,f))
            if better:
                compact={key:item for key,item in snapshot.items() if key not in ("optimizer","joint")}
                save_atomic(cfg.out/"best.pt",lambda f: torch.save(compact,f))
            (cfg.out/"metrics.json").write_text(json.dumps(logs,indent=2)+"\n")
            print(json.dumps(row),flush=True)
        total.zero_()
        if world>1:
            torch.distributed.barrier()
        clock,updates=perf_counter(),0
    if world>1:
        torch.distributed.destroy_process_group()


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path,default=ROOT)
    p.add_argument("--base", type=Path,default=BASE)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--steps",type=int,required=True)
    p.add_argument("--stop-after",type=int)
    p.add_argument("--batch",type=int,default=8,help="Per-GPU conversations per microbatch, two crops each")
    p.add_argument("--accum",type=int,default=1)
    p.add_argument("--lr",type=float,default=5e-5)
    p.add_argument("--router-lr",type=float,default=1.)
    p.add_argument("--warmup",type=int,default=25)
    p.add_argument("--log-every",type=int,default=50)
    p.add_argument("--seed",type=int,default=1027)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--from-scratch",action="store_true")
    p.add_argument("--fp32",action="store_true")
    p.add_argument("--temporal",action="store_true")
    p.add_argument("--roll-history",action="store_true")
    p.add_argument("--mlp",action="store_true")
    cfg = p.parse_args()
    if min(cfg.steps,cfg.batch,cfg.accum,cfg.log_every)<1:
        p.error("Step count, batch, accumulation and log interval must be positive")
    run(cfg)


if __name__=="__main__":
    cli()
