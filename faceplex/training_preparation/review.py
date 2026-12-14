"""Render phase 10A evidence and verify synchronized output files."""

import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .articulation import VOCA
from .generate import ROOT
from ..adaptor.flame import Flame
from ..adaptor.lip_bottleneck import Geometry, replay
from ..adaptor.lip_geometry import CENTRAL
from ..adaptor.physical import PhysicalAdaptor
from ..adaptor.render_flame import record as record_flame
from ..adaptor.render_lip_bottleneck import set_pose
from ..adaptor.render_lip_review import BLUE, GREEN, ORANGE, PANEL, compose, mouth_camera
from ..lip_sync.vocaset import lip_separation, private_dir
from ..motion_generator.review import activity, video
from ..semreact.gestures import TAGS
from ..simulator.motion import Motion, load_head
from ..simulator.playback import record


def voices(flags, role):
    return activity(flags[role],flags[1-role])


def reaction_captions(char, labels):
    changes=np.r_[0,np.flatnonzero(np.any(labels[1:,:2]!=labels[:-1,:2],axis=1))+1,len(labels)]
    tags=(*TAGS,"Unknown")
    return [(a,b,f"{char} {tags[labels[a,0]]} / {'speaking' if labels[a,1] else 'listening or quiet'}") for a,b in zip(changes,changes[1:])]


def articulation(root, head):
    out=private_dir(root/"private-review")
    flame=Flame()
    adaptor=PhysicalAdaptor(flame,head)
    geom=Geometry(head,adaptor.robot_ids[[*range(8),24]])
    rows=json.loads((root/"vocaset/fits.json").read_text())
    if isinstance(rows,dict):
        rows=rows["clips"]
    report={}
    for j,subject in enumerate(sorted({r["subject"] for r in rows if r["split"]=="heldout"}),1):
        row=max((r for r in rows if r["subject"]==subject),key=lambda x:x["seconds"])
        with np.load(root/"vocaset"/row["id"]/"fit.npz",allow_pickle=False) as fit:
            original,reconstruction,motion,identity,audio=(fit[k] for k in ("original","fitted","motion","identity","audio"))
        old_path=VOCA/"pilot/clips"/row["id"]/"mouth/fit.npz"
        with np.load(old_path,allow_pickle=False) as old:
            previous=old["fitted"]
        if len(previous)!=len(reconstruction):
            raise ValueError("The two reconstruction fits do not share the 25 Hz grid")
        q=adaptor.adapt(motion,identity)
        physics=replay(head,geom,q)
        target=out/f"vocaset-reconstruction-{j}.mp4"
        with TemporaryDirectory(dir=out) as tmp:
            scratch=Path(tmp)
            scan,prior,flame_mesh=(scratch/name for name in ("scan.npz","prior.npz","flame.npz"))
            for f,verts in ((scan,original),(prior,previous),(flame_mesh,reconstruction)):
                np.savez(f,vertices=verts,faces=flame.faces,fps=25)
            mesh,robot=scratch/"mesh.mp4",scratch/"kian.mp4"
            record_flame([scan,prior,flame_mesh],mesh,PANEL,mouth_closeup=True)
            record(head,[Motion(physics["q"],25)],robot,25,PANEL,None,camera_setup=mouth_camera,advance_pose=set_pose)
            gaps=tuple(lip_separation(flame,x)[:,1,0] for x in (original,previous,reconstruction))
            gaps+=(physics["rim"][:,CENTRAL,2][:,1],)
            names=["Native scan","Phase 7.5 FLAME fit","Phase 10A FLAME fit","Kian physics replay"]
            report[target.name]=compose(target,[(mesh,names[:3],0),(robot,names[3:],0)],names,
                  list(zip(gaps,names,(GREEN,"#f0a7df",BLUE,ORANGE))),"Signed center lip aperture (mm). Measured fit, excluded from training.",
                  audio,scratch)
    (out/"media.json").write_text(json.dumps(report,indent=2)+"\n")


def plots(root, report, out):
    fig,axes=plt.subplots(1,2,figsize=(10,3.8))
    for run,color in (("standard","C0"),("temporal","C1"),("mlp","C2")):
        data=json.loads((root/run/"metrics.json").read_text())
        ticks=[r["step"] for r in data]
        axes[0].plot(ticks,[r["validation"]["clean"] for r in data],label=run,color=color)
        if run!="mlp":
            axes[1].plot(ticks,[r["validation"]["reaction"] for r in data],label=run,color=color)
    for ax,title in zip(axes,("Masked clean-motion loss","Router validation cross-entropy")):
        ax.set(xlabel="Optimizer step",title=title)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out/"training-curves.png",dpi=155)
    plt.close(fig)

    counts=Counter()
    for n in json.loads((root/"corpus.json").read_text())["rows"]:
        if n["variant"]==0:
            counts[n["source"],n["split"]]+=1
    fig,axes=plt.subplots(1,3,figsize=(12,3.6))
    keys=("real","speaking","semreact","vocaset")
    for j,split in enumerate(("train","val","test")):
        axes[0].bar(np.arange(len(keys))+j*.22,[counts[key,split] for key in keys],.22,label=split)
    axes[0].set(xticks=np.arange(len(keys))+.22,xticklabels=keys,title="Packed participant tracks")
    axes[0].legend()
    for ax,n in zip(axes[1:],("v2","pilot")):
        cm=np.array(report["receipts"][n]["confirmed"]["matrix"])
        ax.imshow(cm,cmap="Blues")
        for (a,b),val in np.ndenumerate(cm):
            ax.text(b,a,str(val),ha="center",va="center",color="white" if val>cm.max()/2 else "black")
        ax.set(xticks=range(4),yticks=range(4),xticklabels=TAGS,yticklabels=TAGS,
               title=n+" on new held-out dialogues",xlabel="Predicted",ylabel="Label")
    fig.tight_layout()
    fig.savefig(out/"coverage-and-reactions.png",dpi=155)
    plt.close(fig)


def pilot(root, head):
    report=json.loads((root/"evaluation-test.json").read_text())
    out=root/"review"
    out.mkdir(exist_ok=True)
    plots(root,report,out)
    reviews={}
    real=next(x for x in report["rollouts"] if x["source"]=="real")
    sem=next(x for x in report["rollouts"] if x["source"]=="semreact")
    with TemporaryDirectory(dir=out) as tmp:
        scratch=Path(tmp)
        with np.load(root/"review-data"/real["path"],allow_pickle=False) as z:
            names=["Captured reference","Phase 9 V2","Phase 10A pilot","Matched MLP"]
            tracks=[z[k] for k in ("reference","v2","pilot","matched-mlp")]
            dest=out/"held-out-motion-smoothness.mp4"
            reviews[dest.name]=video(head,tracks,z["audio"],names,[voices(z["active"],0)]*4,dest,scratch)
        with np.load(root/"review-data"/sem["path"],allow_pickle=False) as z:
            labels=z["gold"]
            automatic=z["auto"].repeat(2,axis=0)
            dest=out/"automatic-reactions.mp4"
            auto_labels=reaction_captions("Predicted",automatic)
            gold_labels=reaction_captions("Label",labels)
            reviews[dest.name]=video(head,[z[k] for k in ("pilot-gold","pilot-auto","pilot-idle")],z["audio"],
                   ["Label conditioning","Automatic conditioning","Idle conditioning"],[gold_labels,auto_labels,[]],dest,scratch)
        session=next((f.parent for f in sorted((root/"speaking").glob("*/selected.npz"))
                      if json.loads((f.parent/"selfplay.json").read_text())["split"]=="test"),None)
        if session is not None:
            with np.load(session/"selected.npz",allow_pickle=False) as motion, np.load(session/"audio.npz",allow_pickle=False) as audio:
                # Standalone pseudo-target render: show only eligible pose channels.
                p=np.where(motion["motion_valid"],motion["motion"],0)
                flags=audio["speaking"]
                dest=out/"synthetic-speaking-pair.mp4"
                reviews[dest.name]=video(head,p,audio["audio"],["Synthetic participant A","Synthetic participant B"],
                                       [voices(flags,0),voices(flags,1)],dest,scratch)
    (out/"media.json").write_text(json.dumps(reviews,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("articulation","pilot"))
    p.add_argument("--root",type=Path,default=ROOT)
    a=p.parse_args()
    (articulation if a.stage=="articulation" else pilot)(a.root,load_head())
