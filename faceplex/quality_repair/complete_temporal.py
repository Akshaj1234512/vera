"""Four-way Phase 10B full-face review using the locked temporal mouth model.

All inputs are prerecorded and offline. The original V3 checkpoint, 27-actuator
Kian rig and stock FLAME-to-rig adaptor remain intact. Inferences never use
human test labels or an external ground-truth motion track.
"""

import json
from pathlib import Path

import numpy as np
import torch

from .complete_review import flicker, render_native
from .head import stabilize_pose
from .mouth_repair import load_v3
from .state import repair_router_state
from .viseme_model import load_temporal, predict
from .viseme_physical import PHYSICAL_CFG, physical_trace
from ..adaptor.flame import Flame
from ..adaptor.lip_bottleneck import Geometry, replay
from ..adaptor.lip_geometry import CENTRAL
from ..adaptor.physical import PhysicalAdaptor
from ..full_training.data import ROOT
from ..full_training.evaluate import Comparison
from ..full_training.review import input_audio, merge_mouth
from ..refinement.acoustics import XLSR
from ..refinement.articulation import context
from ..refinement.geometry import Mouth, audio_features
from ..simulator.motion import load_head
from ..speech_features.extract import cached
from ..training_preparation.dataset import load_tensor


@torch.inference_mode()
def run(device="cuda:0"):
    torch.set_num_threads(2)
    output=ROOT/"quality-repair"
    output.mkdir(parents=True,exist_ok=True)
    comp=Comparison(ROOT/"run/VERA-FacePlex-V3-Calibrated.pt",torch.device(device))
    v3_oral=load_v3()
    temporal,temporal_cfg=load_temporal()
    phys_cfg=json.loads(PHYSICAL_CFG.read_text())["config"]
    geo=Mouth()
    flame,rig=Flame(),load_head()
    adaptor=PhysicalAdaptor(flame,rig)
    mapper=Geometry(rig,adaptor.robot_ids[[*range(8),24]])
    xlsr=XLSR(torch.device(device))
    cases=[]
    for key,start,end in (("semreact-scaled-semreact-112-0-0",200,450),
                          ("semreact-scaled-semreact-004-0-0",0,250)):
        i=next(i for i,r in enumerate(comp.corpus.rows) if r["id"]==key)
        row=comp.corpus.rows[i]
        audio,_=input_audio(row)
        h=load_tensor(comp.corpus.path(i),"hidden").float()
        cases.append((key,h,audio,start,end))
    fresh=ROOT/"unseen-review-input"
    _,f,_=cached(fresh/"features.safetensors")
    with np.load(fresh/"audio.npz") as x: audio=x["audio"]
    cases.append(("unseen-prerecorded-speech",f["hidden"][0].float(),audio,300,550))
    report={}
    for key,hidden,audio,start,end in cases:
        if len(audio[0])<end*640:
            raise ValueError("Audio clock too short")
        labels=comp.decisions("v3",hidden)
        audio_labels=repair_router_state(labels.numpy(),audio)
        indices=slice(start//2,end//2)
        base=comp.motion("v3",hidden[indices],labels[indices])
        revised=comp.motion("v3",hidden[indices],torch.from_numpy(audio_labels[indices]))
        ssl=xlsr(audio[0])
        raw=v3_oral(context(audio_features(audio[0]),ssl))
        mouth,gain=predict(temporal,geo,v3_oral,audio[0],ssl,temporal_cfg)
        first=merge_mouth(base,raw[start:end])
        oral=merge_mouth(base,mouth[start:end])
        corrected=stabilize_pose(oral)
        total=stabilize_pose(merge_mouth(revised,mouth[start:end]))
        clip=audio[:,start*640:end*640]
        poses=[first,oral,corrected,total]
        old_q=adaptor.adapt(first)
        stock_q=adaptor.adapt(oral)
        source=geo.aperture(geo.landmarks(geo.vertices(torch.zeros(end-start,300),mouth[start:end]))).numpy()*1000
        stabilized_q,_,_,_=physical_trace(rig,mapper,adaptor,corrected,phys_cfg,source=source)
        full_q,_,_,_=physical_trace(rig,mapper,adaptor,total,phys_cfg,source=source)
        controls=[old_q,stock_q,stabilized_q,full_q]
        descriptions=["Original V3","Temporal mouth + stock Kian","Temporal mouth + calibrated Kian","+ Smoothed head and audio state"]
        file=output/f"{key}-temporal-full-face.mp4"
        media=render_native(rig,controls,clip,file,descriptions)
        rms=np.sqrt(np.mean(clip[0].reshape(-1,640)**2,axis=-1))
        own=rms>.008
        statistics=[]
        for name,pose,q in zip(descriptions,poses,controls):
            trace=replay(rig,mapper,q)
            aperture=trace["rim"][:,CENTRAL,2][:,1]
            statistics.append(dict(name=name,head_jerk95_deg=flicker(pose),
                                   active_frames=int(own.sum()),
                                   median_kian_gap_mm=float(np.median(aperture[own])) if own.any() else None,
                                   physical_open_rate_ge_3mm=float(np.mean(aperture[own]>=3)) if own.any() else None,
                                   contacts=int(trace["contact_frames"]),warnings=trace["warnings"]))
        np.savez_compressed(output/f"{key}-temporal-full-face.npz",audio=clip,
                            original=old_q,temporal_stock=stock_q,temporal_calibrated=stabilized_q,
                            temporal_full=full_q,fps=25)
        report[key]=dict(video=str(file),window_s=[start/25,end/25],gain=gain,
                         measured=statistics,media=media,lookahead="Offline only, includes future audio and physical control preview")
        print(key,json.dumps(report[key],default=str),flush=True)
    (output/"complete-temporal.json").write_text(json.dumps(report,indent=2,default=str)+"\n")


if __name__=="__main__":
    run()
