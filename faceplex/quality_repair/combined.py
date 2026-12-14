"""Offline V3 before/after mouth and head quality experiment on Kian.

The model weights, original simulator, and 108D FLAME layout stay unchanged.
Only pretrained-model outputs are adjusted for these explicit comparisons.
This is not evidence of accurate phonemes or automatic semantic reactions.
"""

import json
from pathlib import Path

import numpy as np
import torch

from .head import stabilize_pose
from .mouth_repair import gaps, load_repair, load_v3, repair
from ..adaptor.flame import Flame
from ..adaptor.lip_bottleneck import Geometry, replay
from ..adaptor.lip_geometry import CENTRAL
from ..adaptor.physical import PhysicalAdaptor
from ..full_training.data import ROOT
from ..full_training.evaluate import Comparison
from ..full_training.review import input_audio, merge_mouth, panel_video
from ..refinement.acoustics import XLSR
from ..refinement.geometry import Mouth
from ..simulator.motion import load_head
from ..speech_features.extract import cached
from ..training_preparation.dataset import load_tensor


def jerk95(motion):
    return float(np.degrees(np.percentile(np.linalg.norm(np.diff(motion[:,100:103],n=3,axis=0),axis=-1),95)))


@torch.inference_mode()
def run(device="cuda:0"):
    torch.set_num_threads(2)
    out = ROOT / "quality-repair"
    out.mkdir(parents=True, exist_ok=True)
    comp = Comparison(ROOT/"run/VERA-FacePlex-V3-Calibrated.pt",torch.device(device))
    geometry = Mouth()
    old_mouth = load_v3()
    predictor,level,config = load_repair()
    xlsr = XLSR(torch.device(device))
    rig = load_head()
    adapter = PhysicalAdaptor(Flame(),rig)
    marker = Geometry(rig,adapter.robot_ids[[*range(8),24]])
    reports = {}

    cases=[]
    # The saved 8-18 s holdout was selected for 92.8% actual own speech.
    key="semreact-scaled-semreact-112-0-0"
    ix=next(i for i,row in enumerate(comp.corpus.rows) if row["id"]==key)
    row=comp.corpus.rows[ix]
    audio,flags=input_audio(row)
    features=load_tensor(comp.corpus.path(ix),"hidden").float()
    cases.append(("held-out-conversation",features,audio,200,450,np.asarray(flags[0])))

    fresh=ROOT/"unseen-review-input"
    _,stored,_=cached(fresh/"features.safetensors")
    with np.load(fresh/"audio.npz") as f:
        audio=f["audio"]
    features=stored["hidden"][0].float()
    cases.append(("unseen-prerecorded-speech",features,audio,300,550,None))

    for title,features,audio,start,end,known in cases:
        ticks=comp.decisions("v3",features)
        base=comp.motion("v3",features[start//2:end//2],ticks[start//2:end//2])
        ssl=xlsr(audio[0])
        fixed,original,meta=repair(geometry,old_mouth,predictor,audio[0],ssl,level,config)
        uncorrected=merge_mouth(base,original[start:end])
        corrected=stabilize_pose(merge_mouth(base,fixed[start:end]))
        clipped_audio=audio[:,start*640:end*640]
        entries={}
        for name,track in (("V3 original",uncorrected),("V3 repaired",corrected)):
            controls=adapter.adapt(track)
            result=replay(rig,marker,controls)
            physical_gap=result["rim"][:,CENTRAL,2][:,1]
            mouth=track[:,np.r_[:100,103]]
            # The reduced geometry accepts expression + jaw only.
            raw_gap=gaps(geometry,torch.from_numpy(mouth))[:,1].numpy()
            rms=np.sqrt(np.mean(clipped_audio[0].reshape(-1,640)**2,axis=1))
            own=rms>.008
            if known is not None:
                own=np.asarray(known[start:end],dtype=bool)
            entries[name]=dict(head_jerk95_deg=jerk95(track),
                               own_speech_frames=int(own.sum()),
                               own_flame_aperture_median_mm=float(np.median(raw_gap[own])) if own.any() else None,
                               own_kian_aperture_median_mm=float(np.median(physical_gap[own])) if own.any() else None,
                               own_physical_open_ge_3mm=float(np.mean(physical_gap[own]>=3)) if own.any() else None,
                               warnings=result["warnings"],
                               contact_frames=int(result["contact_frames"]))
        movie=out/f"{title}-original-vs-repaired.mp4"
        receipt=panel_video(movie,rig,adapter,[uncorrected,corrected],clipped_audio,
                            ["V3 original","V3 repaired (offline)"])
        np.savez_compressed(out/f"{title}-before-after.npz",audio=clipped_audio,
                            original=uncorrected,repaired=corrected,fps=25)
        reports[title]=dict(window_seconds=[start/25,end/25],source=key if known is not None else "new prerecorded conversation",
                            results=entries,normalization=meta,video=str(movie),media=receipt)
        print(title,json.dumps(reports[title],default=str),flush=True)
    (out/"combined-report.json").write_text(json.dumps(reports,indent=2,default=str)+"\n")


if __name__=="__main__":
    run()
