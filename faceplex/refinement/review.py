"""Render the integrated pilot and licensed mouth reference comparisons."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from .acoustics import XLSR
from .articulation import Articulation, context
from .geometry import Mouth, ROOT, VOCA, audio_features
from .motion import load_models, motion_prediction
from .routing import controls, head as router_head
from ..adaptor.flame import Flame
from ..adaptor.lip_bottleneck import Geometry, replay
from ..adaptor.lip_geometry import CENTRAL
from ..adaptor.physical import PhysicalAdaptor
from ..adaptor.render_flame import record as record_flame
from ..adaptor.render_lip_bottleneck import set_pose
from ..adaptor.render_lip_review import BLUE, GREEN, ORANGE, PANEL, compose, mouth_camera
from ..adaptor.render_pair import ffmpeg
from ..behavior_router.model import BehaviorRouter, causal_pool, plans
from ..lip_sync.fit_registered import registered_template
from ..lip_sync.vocaset import lip_separation, private_dir, sample_at
from ..motion_generator.review import timed_caption, video
from ..semreact.gestures import TAGS
from ..simulator.motion import Motion, load_head
from ..simulator.playback import record
from ..training_preparation.dataset import load_tensor


def caption(raw,dest,titles):
    filters=[]
    for panel, intervals in enumerate(titles):
        timed_caption(filters,intervals,panel*PANEL+10,39)
    if not filters:
        return raw
    ffmpeg("-i",raw,"-vf",",".join(filters),"-filter_threads",2,"-threads",4,"-c:v","libx264","-an",dest)
    return dest


def runs(labels):
    if not len(labels):
        return []
    edges=np.r_[0,np.flatnonzero(np.any(labels[1:,:2]!=labels[:-1,:2],axis=1))+1,len(labels)]
    return [(a,b,f"{TAGS[labels[a,0]]} / {'speaking' if labels[a,1] else 'listening or quiet'}")
            for a,b in zip(edges,edges[1:])]


def render(path,flame,rig,meshes,kin,audio,labels,stage="oral",behavior=()):
    q=kin
    with TemporaryDirectory(dir=path.parent) as folder:
        scratch=Path(folder)
        inputs=[]
        curves=[]
        for i,mesh in enumerate(meshes):
            out=scratch/f"mesh-{i}.npz"
            np.savez(out,vertices=mesh,faces=flame.faces,fps=25)
            inputs.append(out)
            curves.append(lip_separation(flame,mesh)[:,1,0])
        raw=scratch/"meshes.mp4"
        record_flame(inputs,raw,PANEL,mouth_closeup=stage=="oral")
        kian=scratch/"kian.mp4"
        geom=Geometry(rig,PhysicalAdaptor(flame,rig).robot_ids[[*range(8),24]])
        tracking=replay(rig,geom,q)
        args=dict(camera_setup=mouth_camera) if stage=="oral" else {}
        record(rig,[Motion(tracking["q"],25)],kian,25,PANEL,None,advance_pose=set_pose,**args)
        curves.append(tracking["rim"][:,CENTRAL,2][:,1])
        if len(behavior):
            raw=caption(raw,scratch/"labeled.mp4",[behavior]*len(meshes))
            kian=caption(kian,scratch/"labeled-kian.mp4",[behavior])
        receipt=compose(path,[(raw,labels[:-1],0),(kian,labels[-1:],0)],labels,
                        list(zip(curves,labels,(GREEN,BLUE,ORANGE) if len(curves)==3 else (BLUE,ORANGE))),
                        "Signed center lip aperture (mm)",audio,scratch)
        receipt["simulator_warnings"]=tracking["warnings"]
        receipt["peak_physical_aperture_mm"]=float(np.max(curves[-1]))
        receipt["peak_flame_aperture_mm"]=float(np.max(curves[-2]))
    subprocess.run(["ffmpeg","-nostdin","-v","error","-xerror","-i",path,"-f","null","-"],check=True)
    return receipt


@torch.inference_mode()
def oral_motion(model,extractor,audio,device):
    ssl=extractor(audio).to(device) if extractor else None
    features=audio_features(audio).to(device)
    return model(context(features,ssl)).cpu()


@torch.inference_mode()
def reviews(device):
    out=private_dir(ROOT/"review")
    private=private_dir(ROOT/"licensed-review")
    payload=torch.load(ROOT/"integrated/best.pt",weights_only=True,map_location="cpu")
    model=Articulation(frontend=payload["frontend"]).to(device).eval()
    model.load_state_dict(payload["articulation"])
    extractor=XLSR(device) if payload["frontend"]=="xlsr" else None
    flame,rig=Flame(),load_head()
    adaptor=PhysicalAdaptor(flame,rig)
    report={}
    prepared=ROOT/"geometry"
    rows=json.loads((prepared/"index.json").read_text())
    test=[r for r in rows if r["split"]=="test"]
    for i,who in enumerate(sorted({r["subject"] for r in test}),1):
        r=max((r for r in test if r["subject"]==who),key=lambda r:r["n"])
        source=VOCA/"extracted/unposedcleaneddata"/who/r["sentence"]
        with np.load(prepared/(r["id"]+".npz")) as record_data:
            identity,audio=record_data["shape"],record_data["audio"]
        raw=np.stack([registered_template(p,flame) for p in sorted(source.glob("*.ply"))])
        target=sample_at(raw,np.arange(r["n"])/25)
        oral=oral_motion(model,extractor,audio,device)
        motion=Mouth.motion(oral).numpy()
        pred=flame.decode(motion,identity)
        q=adaptor.adapt(motion,identity)
        filename=private/f"vocaset-reference-{i}.mp4"
        report[filename.name]=render(filename,flame,rig,[target,pred],q,audio,
                                    ["Native capture","Predicted FLAME","Kian physics"])

    corpus,models=load_models(device)
    pose,stats,bank=models["integrated"]
    reference=corpus.personas[min(corpus.personas)]
    runtime=payload["routing"]
    behavior=BehaviorRouter().eval()
    if runtime["method"]=="factorized":
        behavior.presence=nn.Linear(256,1)
    behavior.load_state_dict(runtime["router"])
    speech_projection=nn.Linear(4096,512)
    speech_projection.load_state_dict(runtime["speech"])
    motion_results=json.loads((ROOT/"pose-test.json").read_text())["rows"]
    clips=[next(r for r in motion_results if r["source"]==source) for source in ("real","semreact")]
    for case in clips:
        i,row=next((j,r) for j,r in enumerate(corpus.rows) if r["id"]==case["track"])
        source=case["source"]
        with np.load(row["audio"]) as f:
            audio=f["audio"]
            own=f["own_speech"] if "own_speech" in f else f["speaking"]
        hidden=load_tensor(corpus.path(i),"hidden").float()
        logits,states=router_head(behavior,speech_projection(causal_pool(hidden)))
        conf=logits.div(runtime["temperature"]).softmax(-1).detach().numpy()
        tick=controls(conf,states.argmax(-1).numpy(),**runtime["controls"])
        begin,length=case["start"],case["ticks"]
        a,b=begin,begin+length
        frame=slice(2*a,2*b)
        sample=slice(1280*a,1280*b)
        oral=oral_motion(model,extractor,audio[0],device)[frame]
        predicted=motion_prediction(pose,hidden[a:b],plans(torch.from_numpy(tick[a:b])),reference,bank,stats,device)
        merged=predicted.numpy()
        merged[:,:100]=oral[:,:100].numpy()
        merged[:,103]=oral[:,100].numpy()
        if not np.isfinite(merged).all():
            raise ValueError("Invalid composed motion")
        geom=flame.decode(merged)
        q=adaptor.adapt(merged)
        filename=out/f"integrated-{source}.mp4"
        report[filename.name]=render(filename,flame,rig,[geom],q,audio[:,sample].T,
                                     ["Integrated FLAME","Kian physics"],"conversation",
                                     runs(tick[a:b].repeat(2,axis=0)))
        gap=lip_separation(flame,geom)[:,1,0]
        report[filename.name]["speaking_aperture_mm"]=float(np.median(gap[own[0,frame]]))
        report[filename.name]["listening_aperture_mm"]=float(np.median(gap[~own[0,frame]&own[1,frame]]))
        if source=="real":
            gold=corpus.labels[i][frame]
            truth=load_tensor(corpus.path(i),"motion")[frame]
            valid=load_tensor(corpus.path(i),"mask")[frame]
            predictions=[motion_prediction(m,hidden[a:b],plans(gold[::2]),reference,r,s,device).numpy()
                         for m,s,r in (models[k] for k in ("10a","integrated","mlp"))]
            filename=out/"head-motion-comparison.mp4"
            with TemporaryDirectory(dir=out) as tmp:
                report[filename.name]=video(rig,[truth.masked_fill(~valid,0).numpy(),*predictions],audio[:,sample],
                     ["Recorded pose","Phase 10A","Phase 10A.2","Matched MLP"],[[]]*4,filename,Path(tmp))
    (out/"media.json").write_text(json.dumps(report,indent=2)+"\n")


def plots():
    out=private_dir(ROOT/"review")
    fig,axes=plt.subplots(1,3,figsize=(12,3.65))
    for key in ("articulation","articulation-xlsr","integrated"):
        data=json.loads((ROOT/key/"training.json").read_text())
        axes[0].plot([x["step"] for x in data],[x["aperture_mae_mm"] for x in data],label=key)
    for name in ("longer","rolling"):
        data=json.loads((ROOT/name/"metrics.json").read_text())
        axes[1].plot([x["step"] for x in data],[x["validation"]["clean"] for x in data],label=name)
    router=json.loads((ROOT/"router-calibrated/results.json").read_text())
    for key,color in (("validation","#205493"),("test","#bd4b2e")):
        for variant,marker in (("original","s"),("selected","o")):
            row=router[key][variant]
            axes[2].scatter(row["idle_false_rate"]*100,row["recall"]*100,label=f"{key} {variant}",c=color,marker=marker)
    axes[2].axvline(10,color="#808080",linestyle="dotted")
    axes[2].axhline(60,color="#808080",linestyle="dotted")
    for ax,labels in zip(axes,(("Articulation validation","Step","Aperture MAE (mm)"),
                              ("Flow validation","Step","Masked clean MSE"),
                              ("Reaction tradeoff","Idle false reactions (%)","Event recall (%)"))):
        ax.set(title=labels[0],xlabel=labels[1],ylabel=labels[2])
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out/"pilot-metrics.png",dpi=170)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda:0")
    args=parser.parse_args()
    plots()
    reviews(torch.device(args.device))
