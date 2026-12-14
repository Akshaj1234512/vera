"""Render V3, historical comparisons and private held-out articulation clips."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .data import ROOT
from .evaluate import Comparison, choice, read, window
from ..adaptor.flame import Flame
from ..adaptor.physical import PhysicalAdaptor
from ..adaptor.render_lip_review import PANEL
from ..adaptor.render_pair import ffmpeg
from ..lip_sync.fit_registered import registered_template
from ..lip_sync.vocaset import private_dir, sample_at
from ..motion_generator.review import timed_caption
from ..refinement.acoustics import XLSR
from ..refinement.geometry import Mouth, ROOT as REFINEMENT, VOCA
from ..refinement.review import oral_motion, render, runs
from ..simulator.motion import Motion, load_head
from ..simulator.playback import record
from ..speech_features.extract import cached
from ..synthetic.review import attach_audio


def plots(run,out):
    result=read(run/"test.json")
    selected=result["best_step"]
    data=read(run/"training.json")["records"]
    milestones=[r for r in data if "rolling" in r["validation"]]
    marks=[r["step"] for r in milestones]
    fig,axes=plt.subplots(2,2,figsize=(11.5,7.2))
    valid_steps=[r["step"] for r in data]
    axes[0,0].plot(valid_steps,[r["validation"]["pose_clean"] for r in data],label="Validation")
    train=[r for r in data if r.get("averages")]
    axes[0,0].plot([r["step"] for r in train],[r["averages"]["clean"] for r in train],alpha=.7,label="Training")
    axes[0,0].set(title="Masked clean motion reconstruction",ylabel="Normalized MSE")
    for name in ("offline","limited"):
        axes[0,1].plot(valid_steps,[r["validation"][name]["aperture_mae_mm"] for r in data],label=name)
    axes[0,1].set(title="Validation central lip aperture",ylabel="MAE (mm)")
    ax=axes[1,0]
    for key,label in (("recall","Event recall"),("precision","Event precision"),("idle_false_rate","Idle false reactions")):
        ax.plot(marks,[r["validation"]["routing"]["events"][key]*100 for r in milestones],"o-",label=label)
    ax.axhline(60,color="#aaa",linestyle="dotted")
    ax.axhline(10,color="#aaa",linestyle="dotted")
    ax.set(title="Validation router operating points",ylabel="Percent")
    ax=axes[1,1]
    ax.plot(marks,[r["validation"]["rolling"]["head"]["mae_deg"] for r in milestones],"o-",label="Head")
    ax.plot(marks,[r["validation"]["rolling"]["gaze"]["mae_deg"] for r in milestones],"o-",label="Gaze")
    ax.set(title="Validation rolling pose accuracy",ylabel="MAE (deg)")
    for i,ax in enumerate(axes.flatten()):
        ax.axvline(selected,color="#444",linestyle="--",alpha=.65,label=f"Selected step {selected:,}" if i==0 else None)
        ax.set(xlabel="Optimizer step")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out/"training-and-checkpoints.png",dpi=170)
    plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(12.8,3.9))
    names=("v0","v1","v2","10a","10a2","mlp","v3")
    pose=result["motion"]["real"]
    for ax,measure,title in ((axes[0],"mae_deg","Head MAE (deg)"),
                             (axes[1],"acceleration_rms_rad_s2","Head acceleration RMS (rad/s²)")):
        ax.bar(names,[pose[name]["head"][measure] for name in names],color=["#4f6fa0"]*6+["#c87332"])
        if measure.startswith("accel"):
            ax.axhline(pose["v3"]["head"]["reference_acceleration_rms_rad_s2"],color="#333",linestyle="--",
                       label="Recorded reference")
            ax.legend(fontsize=8)
        ax.tick_params(axis="x",rotation=25)
        ax.set(title=title)
    oral=result["articulation"]
    conditions=("aligned","audio_delayed_400ms")
    width=.33
    for i,branch in enumerate(("offline","limited")):
        axes[2].bar(np.arange(2)+width*i,[oral[branch]["summary"][c]["aperture_mae_mm"] for c in conditions],
                    width=width,label=branch)
    axes[2].set(xticks=[width/2,1+width/2],xticklabels=["Aligned","+400 ms"],
                title="VOCASET aperture MAE (mm)")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(out/"held-out-comparison.png",dpi=170)
    plt.close(fig)


def panel_video(path,rig,adaptor,poses,audio,titles,caption_groups=()):
    if any(len(p)*640!=audio.shape[-1] or not np.isfinite(p).all() for p in poses):
        raise ValueError("All comparison panels must share the source audio clock")
    with TemporaryDirectory(dir=path.parent) as work:
        scratch=Path(work)
        raw=scratch/"panels.mp4"
        trajectory=[Motion(adaptor.adapt(p),25) for p in poses]
        record(rig,trajectory,raw,25,PANEL,None)
        filters=[f"drawtext=text='{name}':x={i*PANEL+10}:y=10:fontsize=17:fontcolor=white:box=1:boxcolor=black@0.75"
                 for i,name in enumerate(titles)]
        for i,caption in enumerate(caption_groups):
            timed_caption(filters,caption,i*PANEL+10,39)
        labeled=scratch/"labeled.mp4"
        ffmpeg("-i",raw,"-an","-filter_threads",2,"-vf",",".join(filters),"-threads",4,
               "-c:v","libx264","-pix_fmt","yuv420p",labeled)
        receipt=attach_audio([labeled],audio.T,path,scratch)
        subprocess.run(["ffmpeg","-nostdin","-v","error","-xerror","-i",path,"-f","null","-"],check=True)
        return receipt


def merge_mouth(base,oral):
    result=base.numpy().copy()
    result[:,:100]=oral[:,:100].numpy()
    result[:,103]=oral[:,100].numpy()
    return result


def input_audio(row):
    with np.load(row["audio"],allow_pickle=False) as source:
        flags=source["own_speech"] if "own_speech" in source else source["speaking"]
        return source["audio"],flags


@torch.inference_mode()
def render_all(run,device):
    out=private_dir(ROOT/"review")
    licensed=private_dir(ROOT/"licensed-review")
    comp=Comparison(run/"VERA-FacePlex-V3-Calibrated.pt",device)
    rig,flame=load_head(),Flame()
    adaptor=PhysicalAdaptor(flame,rig)
    acoustics=XLSR(device)
    tests=choice(comp.corpus)
    selected={}
    for source in ("real","semreact"):
        selected[source]=next(i for i in tests if comp.corpus.rows[i]["source"]==source)
    evidence={}
    for source,i in selected.items():
        row=comp.corpus.rows[i]
        h,labels,parts,frame=window(comp,i)
        audio,flags=input_audio(row)
        pcm=audio[:,parts.start*1280:parts.stop*1280]
        own=oral_motion(comp.offline,acoustics,audio[0],device)[frame]
        auto=comp.decisions("v3",h)[parts]
        gold=labels[frame][::2]
        pose=merge_mouth(comp.motion("v3",h[parts],auto),own)
        if source=="real":
            path=out/"v0-v1-v2-v3.mp4"
            v2=comp.decisions("v2",h)[parts]
            peers=[comp.motion(n,h[parts],v2 if n=="v2" else gold).numpy() for n in ("v0","v1","v2")]
            evidence[path.name]=panel_video(path,rig,adaptor,[*peers,pose],pcm,["V0 MLP","V1 flow","V2 router","V3 full pilot"],
                                             [[],[],runs(v2.numpy().repeat(2,0)),runs(auto.numpy().repeat(2,0))])
        else:
            path=out/"automatic-reactions.mp4"
            idle=gold.clone()
            idle[:,0]=idle[:,2]=0
            target=merge_mouth(comp.motion("v3",h[parts],gold),own)
            inactive=merge_mouth(comp.motion("v3",h[parts],idle),own)
            evidence[path.name]=panel_video(path,rig,adaptor,[target,pose,inactive],pcm,
                    ["Reference labels","V3 automatic","Idle control"],[[],runs(auto.numpy().repeat(2,0)),[]])
            path=out/"motion-realizations.mp4"
            variants=[merge_mouth(comp.motion("v3",h[parts],auto,seed=seed),own) for seed in (1234,1235,1236)]
            evidence[path.name]=panel_video(path,rig,adaptor,variants,pcm,["Seed 1234","Seed 1235","Seed 1236"])
        path=out/f"v3-flame-vs-kian-{source}.mp4"
        evidence[path.name]=render(path,flame,rig,[flame.decode(pose)],adaptor.adapt(pose),pcm.T,
                                   ["V3 FLAME","Kian physical playback"],"conversation",runs(auto.numpy().repeat(2,0)))

    fresh=ROOT/"unseen-review-input"
    _,features,_=cached(fresh/"features.safetensors")
    with np.load(fresh/"audio.npz",allow_pickle=False) as f:
        audio=f["audio"]
    h=features["hidden"][0].float()
    labels=comp.decisions("v3",h)
    expression=oral_motion(comp.offline,acoustics,audio[0],device)
    predicted=merge_mouth(comp.motion("v3",h,labels),expression)
    path=out/"unseen-prerecorded-speech.mp4"
    evidence[path.name]=render(path,flame,rig,[flame.decode(predicted)],adaptor.adapt(predicted),
              audio.T,["Unseen speech FLAME","Kian physical playback"],"conversation",runs(labels.numpy().repeat(2,0)))

    prepared=REFINEMENT/"geometry"
    tests=[r for r in read(prepared/"index.json") if r["split"]=="test"]
    for i,subject in enumerate(sorted({r["subject"] for r in tests}),1):
        row=max((r for r in tests if r["subject"]==subject),key=lambda r:r["n"])
        source=VOCA/"extracted/unposedcleaneddata"/subject/row["sentence"]
        with np.load(prepared/(row["id"]+".npz")) as f:
            identity,audio=f["shape"],f["audio"]
        raw=np.stack([registered_template(p,flame) for p in sorted(source.glob("*.ply"))])
        target=sample_at(raw,np.arange(row["n"])/25)
        pose=Mouth.motion(oral_motion(comp.offline,acoustics,audio,device)).numpy()
        path=licensed/f"vocaset-articulation-{i}.mp4"
        evidence[path.name]=render(path,flame,rig,[target,flame.decode(pose,identity)],adaptor.adapt(pose,identity),audio,
                             ["Native capture","V3 predicted FLAME","Kian physical playback"])
    (out/"media.json").write_text(json.dumps(evidence,indent=2,allow_nan=False)+"\n")
    plots(run,out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=ROOT/"run")
    parser.add_argument("--device",default="cuda:0")
    a=parser.parse_args()
    render_all(a.run,torch.device(a.device))
