"""Inspect Phase 10B motion, audio-state repair and physical eyelid baseline.

Uses the original V3 and stock Kian rig. The new speaker detector uses stereo
audio with up to 240 ms future context, the oral correction uses full-clip
normalization, and the motion filter is symmetric: all are offline experiments.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .eyes import add_physical_blinks
from .head import stabilize_pose
from .mouth_repair import load_repair, load_v3, repair
from .state import repair_router_state
from ..adaptor.flame import Flame
from ..adaptor.lip_bottleneck import Geometry, replay
from ..adaptor.lip_geometry import CENTRAL
from ..adaptor.physical import PhysicalAdaptor
from ..adaptor.render_lip_review import PANEL
from ..adaptor.render_pair import ffmpeg
from ..full_training.data import ROOT
from ..full_training.evaluate import Comparison
from ..full_training.review import input_audio, merge_mouth
from ..refinement.acoustics import XLSR
from ..refinement.geometry import Mouth
from ..simulator.motion import Motion, load_head
from ..simulator.playback import record
from ..speech_features.extract import cached
from ..synthetic.review import attach_audio
from ..training_preparation.dataset import load_tensor


def flicker(motion):
    h=motion[:,100:103]
    return float(np.degrees(np.percentile(np.linalg.norm(np.diff(h,n=3,axis=0),axis=-1),95)))


def report_speech_state(ticks,truth):
    n=min(len(truth),2*len(ticks))
    pred=ticks[:,1].repeat(2)[:n].astype(bool)
    actual=np.asarray(truth[:n],dtype=bool)
    tp=int((pred&actual).sum());fp=int((pred&~actual).sum());fn=int((~pred&actual).sum());tn=int((~pred&~actual).sum())
    return dict(f1=2*tp/max(2*tp+fp+fn,1),recall=tp/max(tp+fn,1),
                precision=tp/max(tp+fp,1),false_speaking=fp/max(fp+tn,1))


def render_native(rig,tracks,audio,path,titles):
    path.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=path.parent,prefix=".render-") as scratch:
        scratch=Path(scratch)
        raw=scratch/"raw.mp4"
        record(rig,[Motion(q,25) for q in tracks],raw,25,PANEL,None)
        labels=[]
        for i,title in enumerate(titles):
            labels.append(f"drawtext=text='{title}':x={i*PANEL+10}:y=10:fontsize=16:fontcolor=white:box=1:boxcolor=black@0.75")
        decorated=scratch/"decorated.mp4"
        ffmpeg("-i",raw,"-vf",",".join(labels),"-filter_threads",2,"-threads",4,"-c:v","libx264","-pix_fmt","yuv420p",decorated)
        receipt=attach_audio([decorated],audio.T,path,scratch)
    return receipt


@torch.inference_mode()
def main(device="cuda:0"):
    torch.set_num_threads(2)
    out=ROOT/"quality-repair"
    out.mkdir(parents=True,exist_ok=True)
    torch_device=torch.device(device)
    comp=Comparison(ROOT/"run/VERA-FacePlex-V3-Calibrated.pt",torch_device)
    original_oral=load_v3()
    improved_oral,level,cfg=load_repair()
    flame=Flame();geo=Mouth()
    rig=load_head();adaptor=PhysicalAdaptor(flame,rig)
    physical=Geometry(rig,adaptor.robot_ids[[*range(8),24]])
    acoustics=XLSR(torch_device)
    cases=[]
    for key,start,end in (("semreact-scaled-semreact-112-0-0",200,450),
                           ("semreact-scaled-semreact-004-0-0",0,250)):
        i=next(i for i,r in enumerate(comp.corpus.rows) if r["id"]==key)
        row=comp.corpus.rows[i]
        audio,truth=input_audio(row)
        h=load_tensor(comp.corpus.path(i),"hidden").float()
        cases.append((key,h,audio,truth[0],start,end))
    fresh=ROOT/"unseen-review-input"
    _,data,_=cached(fresh/"features.safetensors")
    with np.load(fresh/"audio.npz") as f:
        audio=f["audio"]
    cases.append(("unseen-prerecorded-speech",data["hidden"][0].float(),audio,None,300,550))
    reports={}
    for key,hidden,audio,truth,start,end in cases:
        if not (len(audio[0])//640>=end and len(hidden)*2>=end):
            raise ValueError(f"Insufficient aligned audio for {key}")
        old_ticks=comp.decisions("v3",hidden)
        new_ticks=repair_router_state(old_ticks.numpy(),audio)
        start_tick,end_tick=start//2,end//2
        before=comp.motion("v3",hidden[start_tick:end_tick],old_ticks[start_tick:end_tick])
        after=comp.motion("v3",hidden[start_tick:end_tick],torch.from_numpy(new_ticks[start_tick:end_tick]))
        ssl=acoustics(audio[0])
        repaired,original,_=repair(geo,original_oral,improved_oral,audio[0],ssl,level,cfg)
        original=merge_mouth(before,original[start:end].cpu())
        motion_old_state=stabilize_pose(merge_mouth(before,repaired[start:end].cpu()))
        motion_new_state=stabilize_pose(merge_mouth(after,repaired[start:end].cpu()))
        command0=adaptor.adapt(original)
        command1=adaptor.adapt(motion_old_state)
        command2=adaptor.adapt(motion_new_state)
        command2,blinks=add_physical_blinks(command2,rig,seed=509,amplitude=.25)
        commands=[command0,command1,command2]
        clip=audio[:,start*640:end*640]
        movie=out/f"{key}-state-blink-comparison.mp4"
        receipt=render_native(rig,commands,clip,movie,["V3 original","Head and mouth repaired","+ Turn state, eyelid micro-motion"])
        records=[]
        for name,pose,command in zip(("V3","head-mouth","state-and-eyes"),
                                     (original,motion_old_state,motion_new_state),commands):
            tracing=replay(rig,physical,command)
            gap=tracing["rim"][:,CENTRAL,2][:,1]
            energy=np.sqrt(np.mean(clip[0].reshape(-1,640)**2,axis=-1))
            own=energy>.008
            records.append(dict(name=name,head_jerk95_deg=flicker(pose),
                                aperture_active_median_mm=float(np.median(gap[own])) if own.any() else None,
                                aperture_active_open_ge_3mm=float(np.mean(gap[own]>=3.)) if own.any() else None,
                                warning_count=len(tracing["warnings"]),contact_count=int(tracing["contact_frames"])))
        report=dict(window_s=[start/25,end/25],video=str(movie),blinks=blinks,physical=records,media=receipt)
        if truth is not None:
            report["speech_state"]=dict(original=report_speech_state(old_ticks.numpy()[start_tick:end_tick],truth[start:end]),
                                       acoustic=report_speech_state(new_ticks[start_tick:end_tick],truth[start:end]))
        np.savez_compressed(out/f"{key}-state-blink-physical.npz",original=commands[0],head_mouth=commands[1],
                            corrected=commands[2],audio=clip,fps=25)
        reports[key]=report
        print(key,json.dumps(report,default=str),flush=True)
    (out/"complete-review.json").write_text(json.dumps(reports,indent=2,default=str)+"\n")


if __name__=="__main__":
    main()
