"""Measure held-out reactions and rolling motion on the same clocks and inputs."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .dataset import Corpus, load_tensor
from .generate import ROOT
from .train import BASE
from ..behavior_router.evaluate import compare_events, confusion, router_stats
from ..behavior_router.model import plans, route
from ..behavior_router.train import load_v2
from ..motion_generator.data import crossfade
from ..motion_generator.evaluate import metrics, sync
from ..motion_generator.model import UNKNOWN, rollout
from ..motion_generator.train import MatchedMLP


def style_bank(corpus):
    stages=[]
    for state in (0,1):
        for reaction in range(5):
            refs=corpus.style_bank[state,reaction] or corpus.style_bank[1-state,reaction]
            stages.append(refs[0][1] if refs else corpus.neutral_raw)
    return torch.stack(stages)


def evaluate_row(ticks, probability, target):
    truth,speaking = target[:,:2].T.numpy()
    accepted=torch.repeat_interleave(ticks[:,0],2).cpu().numpy()
    raw=torch.repeat_interleave(probability.argmax(-1),2).cpu().numpy()
    state=torch.repeat_interleave(ticks[:,1],2).cpu().numpy()
    known=truth!=UNKNOWN
    return dict(raw=confusion(truth,raw,4,known),confirmed=confusion(truth,accepted,4,known),
                state=confusion(speaking,state,2),speaking=confusion(truth,accepted,4,known&(speaking==1)),
                listening=confusion(truth,accepted,4,known&(speaking==0)),
                events=compare_events(truth,accepted),raw_switches=int(np.count_nonzero(np.diff(raw))),
                confirmed_switches=int(np.count_nonzero(np.diff(accepted))))


def jitter(pred, truth, mask):
    group = (slice(None),slice(100,103))
    pred,truth,mask=pred[group],truth[group],mask[group]
    diff_valid=mask[1:]&mask[:-1]
    diff=(pred.diff(dim=0)-truth.diff(dim=0)).square()
    pairs={}
    for i,name in enumerate(("inside_pair","across_pairs")):
        x=diff[i::2][diff_valid[i::2]]
        pairs[name]=x.mean().sqrt().rad2deg().item() if len(x) else None
    return pairs


def main(args):
    device=torch.device(args.device)
    v2,r2,b2=load_v2(args.base,device)
    chosen,r3,b3=load_v2(args.out/args.run/"best.pt",device)
    corpus=Corpus(args.out,b2["stats"])
    if b3["config"]["manifest"]!=corpus.signature:
        raise ValueError("Evaluation corpus changed after training")
    bank,stats=style_bank(corpus),b3["stats"]
    baselines={"v2":(v2,r2,b2["stats"],b2["references"]),"pilot":(chosen,r3,stats,bank)}
    for run in ("standard","temporal"):
        if run!=args.run and (args.out/run/"best.pt").exists():
            trial,router,receipt=load_v2(args.out/run/"best.pt",device)
            baselines[run]=(trial,router,receipt["stats"],bank)
    mlp = MatchedMLP().to(device).eval()
    mlp.load_state_dict(torch.load(args.out/"mlp/best.pt",map_location="cpu",weights_only=True)["motion"])
    out=args.out/"review-data"
    out.mkdir(exist_ok=True)
    result=dict(receipts={},rollouts=[],checkpoints={n:(b3["step"] if n=="pilot" else None) for n in baselines})
    rows=[(i,r) for i,r in enumerate(corpus.rows) if r["split"]==args.split and r["variant"]==0]
    sem=[(i,r) for i,r in rows if r["source"]=="semreact" and r["session"].startswith("scaled-")]
    real=[(i,r) for i,r in rows if r["source"]=="real" and r["role"]==0]
    picked=[]
    remaining=set(range(1,4))
    pool=sem.copy()
    while pool and len(picked)<args.semantics:
        i,r=max(pool,key=lambda item: (len(remaining & set(corpus.labels[item[0]][:,0].tolist())),
                                        len(set(corpus.labels[item[0]][:,0].tolist()))))
        pool.remove((i,r))
        remaining-=set(corpus.labels[i][:,0].tolist())
        picked.append((i,r))
    picked+=real[args.real_start:args.real_start+args.real]
    predicted = {}
    for n,(model,router,s,refs) in baselines.items():
        records=[]
        seconds=0.
        for i,r in sem if args.semantics else ():
            speech=load_tensor(corpus.path(i),"hidden").float().to(device)
            sync(device)
            before=perf_counter()
            accepted,probs,_=route(router,model.speech,speech)
            sync(device)
            seconds+=perf_counter()-before
            records.append(evaluate_row(accepted,probs,corpus.labels[i]))
            predicted[i,n]=(accepted,probs)
        if records:
            result["receipts"][n]=router_stats(records) | dict(dialogues=len(sem),wall_seconds=seconds)
    for i,r in picked:
        path=corpus.path(i)
        y,valid=load_tensor(path,"motion"),load_tensor(path,"mask")
        gold=corpus.labels[i]
        audio_source=Path(r["audio"])
        with np.load(audio_source,allow_pickle=False) as file:
            audio=file["audio"]
            active=file["own_speech"] if "own_speech" in file else file["speaking"]
        eval_ticks=min(len(y)//2,args.max_ticks)
        if r["source"]=="semreact":
            event=torch.argwhere((gold[:,0]>0)&(gold[:,0]<UNKNOWN)).flatten()
            begin=max(0,int(event[0])//2-eval_ticks//4) if len(event) else 0
            begin=min(begin,len(y)//2-eval_ticks)
        else:
            begin=0
        end=begin+eval_ticks
        speech=load_tensor(path,"hidden",slice(begin,end)).float()
        motion,mask,labels=(x[begin*2:end*2] for x in (y,valid,gold))
        gold_ticks=labels[::2].to(device)
        idle=gold_ticks.clone()
        idle[:,0]=idle[:,2]=0
        persona=corpus.normalize(corpus.personas[min(corpus.personas)])
        generated={}
        report={}
        modes=[("pilot-gold","pilot",gold_ticks),("pilot-idle","pilot",idle),("matched-mlp","mlp",gold_ticks)]
        for kind in baselines:
            if (i,kind) in predicted:
                plan=predicted[i,kind][0][begin:end]
            else:
                plan=gold_ticks
            modes.append((kind+"-auto" if r["source"]=="semreact" else kind,kind,plan))
        if args.diagnostics:
            modes.extend([("double-euler","pilot",gold_ticks),("recorded-history","pilot",gold_ticks)])
        for name,kind,ticks in modes:
            is_mlp=kind=="mlp"
            model, _, s, refs=(mlp,None,stats,bank) if is_mlp else baselines[kind]
            # Use exactly the same target-independent persona for each comparison.
            raw=persona*stats["std"]+stats["mean"]
            sess=(raw-s["mean"])/s["std"]
            planned=plans(ticks)
            control=planned[:,:2].flatten(0,1)
            styles=crossfade(control.cpu(),(refs-s["mean"])/s["std"])
            inp=[x.to(device) for x in (speech,control,sess,styles,-s["mean"]/s["std"],s["enabled"])]
            sync(device)
            started=perf_counter()
            with torch.inference_mode(), torch.autocast(device.type,torch.bfloat16,enabled=device.type=="cuda"):
                if is_mlp:
                    normalized=model.rollout(*inp)
                else:
                    recorded=(motion.masked_fill(~mask,0)-s["mean"])/s["std"]
                    normalized=rollout(model,*inp,seed=1234,control_windows=planned,
                                       substeps=2 if name=="double-euler" else 1,
                                       reference_history=recorded.to(device) if name=="recorded-history" else None)
            sync(device)
            elapsed=perf_counter()-started
            physical=normalized.float().cpu()*s["std"]+s["mean"]
            physical[:,~s["enabled"]]=0
            if not physical.isfinite().all():
                raise ValueError("Nonfinite generated motion")
            generated[name]=physical.numpy()
            report[name]=dict(all=metrics(physical,motion,mask),
                              head=metrics(physical[:,100:103],motion[:,100:103],mask[:,100:103]),
                              jitter=jitter(physical,motion,mask),ms_per_pair=elapsed*1000/eval_ticks)
        sample=out/(r["id"]+".npz")
        np.savez_compressed(sample, reference=motion.masked_fill(~mask,0).numpy(),gold=labels.numpy(),
                            auto=predicted[i,"pilot"][0][begin:end].cpu().numpy() if (i,"pilot") in predicted else idle.cpu().numpy(),
                            audio=audio[:,begin*1280:end*1280],active=active[:,begin*2:end*2], **generated)
        result["rollouts"].append(dict(id=r["id"],source=r["source"],split=r["split"],path=sample.name,
                                       seconds=(end-begin)*.08,modes=report))
        print(r["id"],{n:None if v["head"] is None else round(v["head"]["mae_deg"],3) for n,v in report.items()},flush=True)
    suffix=f"-real-{args.real_start}" if args.real_start else ""
    (args.out/f"evaluation-{args.split}{suffix}.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT)
    p.add_argument("--base",type=Path,default=BASE)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--run",default="standard")
    p.add_argument("--split",default="test",choices=("val","test"))
    p.add_argument("--semantics",type=int,default=3)
    p.add_argument("--real",type=int,default=2)
    p.add_argument("--real-start",type=int,default=0)
    p.add_argument("--max-ticks",type=int,default=125)
    p.add_argument("--diagnostics",action="store_true")
    main(p.parse_args())
