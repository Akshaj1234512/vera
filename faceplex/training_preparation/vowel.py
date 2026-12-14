"""Independently verify a narrower, audio-gated opening target on fresh scans."""

import json
from pathlib import Path

import numpy as np
import torch

from .articulation import ROOT, VOCA, RegisteredFit
from ..adaptor.flame import Flame
from ..lip_sync.fit_registered import point_rms_mm, registered_template
from ..lip_sync.vocaset import (BILABIALS, FPS, HELD_OUT, SOURCE_FPS, VOWELS, forced_phones,
                                lip_separation, native_audio, private_dir, sample_at)
from ..speech_features.extract import DEFAULT_MODEL, DEFAULT_MIMI, Extractor, digest, save_cache, timelines


def select(licensed):
    old=json.loads((licensed/"pilot/selection.json").read_text())
    previous={(r["subject"],r["sentence"]) for r in old}
    root=licensed/"extracted"
    for who in HELD_OUT:
        text=(root/"sentencestext"/f"{who}.txt").read_text().splitlines()
        rows=[]
        directory=root/"unposedcleaneddata"/who
        for raw in sorted((root/"audio"/who).glob("sentence*.wav")):
            if (who,raw.stem) in previous or not (directory/raw.stem).is_dir():
                continue
            n=len(list((directory/raw.stem).glob("*.ply")))
            duration,audio=native_audio(raw)
            if abs(n/SOURCE_FPS-duration)>.07:
                continue
            phones=forced_phones(audio,text[int(raw.stem[-2:])-1])
            if phones:
                span=sum(max(0,b-a-.04) for tag,a,b in phones if tag in VOWELS)
                rows.append((span,raw.stem,n,phones))
        for _, name,n,phones in sorted(rows,reverse=True)[:3]:
            yield dict(subject=who,sentence=name,frames=n,phones=phones,split="fresh_test")
    yield from (r for r in old if r["split"]=="calibration")


def checked_clips(licensed, work):
    gate=json.loads((ROOT/"vocaset-refit/gate.json").read_text())
    indices=gate["stable"]
    if not gate["jaw_pass"] or not indices:
        raise ValueError("No robust subset on the exploratory refit")
    rows=list(select(licensed))
    (work/"selection.json").write_text(json.dumps(rows,indent=2)+"\n")
    flame=Flame()
    ext=licensed/"extracted"
    solvers={}
    summary=[]
    for r in rows:
        who,sentence=r["subject"],r["sentence"]
        if who not in solvers:
            neutral=registered_template(ext/"templates"/f"{who}.ply",flame)
            solvers[who]=RegisteredFit(flame,neutral)
        s=solvers[who]
        source=ext/"unposedcleaneddata"/who/sentence
        native=np.stack([registered_template(source/f"{sentence}.{j:06}.ply",flame) for j in range(1,r["frames"]+1)])
        _, audio=native_audio(ext/"audio"/who/(sentence+".wav"))
        n=min(len(native)*25//60,len(audio)//640)
        t=np.arange(n)/25
        raw=sample_at(native,t)
        fit=sample_at(s.estimate(native,8,.1,indices)[0],t)
        alt=sample_at(s.estimate(native,4,0.,indices)[0],t)
        good=np.zeros(n,dtype=bool)
        reject=np.zeros_like(good)
        for tag,a,b in r["phones"]:
            if tag in VOWELS:
                good|=(t>=a+.02)&(t<=b-.02)
            if tag in BILABIALS:
                reject|=(t>=a-.08)&(t<=b+.08)
        jaw_stable=np.abs(fit[:,103]-alt[:,103])<=.02
        expr_stable=(np.abs(fit[:,indices]-alt[:,indices])<=.35).all(axis=1)
        geometry=flame.decode(fit,s.identity)
        oral=point_rms_mm(raw[:,s.region],geometry[:,s.region])
        ref=lip_separation(flame,raw)[:,1,0]
        pred=lip_separation(flame,geometry)[:,1,0]
        eligible=good&~reject&jaw_stable&expr_stable&(ref>=3)&(pred>=3)&(oral<=1.5)&(np.abs(ref-pred)<=1)
        eligible &= np.r_[False,eligible[:-1]]|np.r_[eligible[1:],False]
        folder=private_dir(work/f"{who}_{sentence}")
        mask=np.zeros_like(fit,dtype=bool)
        mask[:,[*indices,103]]=eligible[:,None]
        np.savez_compressed(folder/"fit.npz",motion=fit,original=raw,fitted=geometry,original_lips=ref,
                            fitted_lips=pred,audio=audio[:n*640],identity=s.identity,time=t)
        stats=dict(subject=who,clip=folder.name,split=r["split"],eligible=int(eligible.sum()),
                   aperture_error_mm=float(np.median(np.abs(ref[eligible]-pred[eligible]))) if eligible.any() else None,
                   eligible_mouth_rms_mm=float(np.median(oral[eligible])) if eligible.any() else None)
        np.save(folder/"candidate.npy",mask)
        summary.append(stats)
        print(stats,flush=True)
    heldout={who:[s for s in summary if s["subject"]==who] for who in HELD_OUT}
    accepted=all(sum(s["eligible"] for s in clips)>=20 and sum(s["eligible"]>0 for s in clips)>=2
                 for clips in heldout.values())
    for s in summary:
        p=work/s["clip"]
        m=np.load(p/"candidate.npy")
        np.save(p/"motion_valid.npy", m if accepted and s["split"]=="calibration" else np.zeros_like(m))
    report=dict(approved=([*indices,103] if accepted else []),accepted=accepted,scope="open stable vowels only",
                heldout={who:sum(s["eligible"] for s in clips) for who,clips in heldout.items()},clips=summary)
    (work/"gate.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)


def features(work, device):
    from moshi.utils.compile import no_compile

    gate=json.loads((work/"gate.json").read_text())
    eligible=[r for r in gate["clips"] if r["split"]=="calibration" and r["eligible"] and gate["accepted"]]
    if not eligible:
        return
    extraction=Extractor(DEFAULT_MODEL,DEFAULT_MIMI,device)
    for clip in eligible:
        p=work/clip["clip"]
        path=p/"fit.npz"
        if (p/"features.safetensors").exists():
            continue
        with np.load(path) as fit:
            audio=fit["audio"]
        # The last unpaired 25 Hz frame has no complete 80 ms codec input.
        audio=audio[:len(audio)//1280*1280]
        with no_compile():
            hidden, report=extraction.extract(np.stack((audio,np.zeros_like(audio))))
        source=dict(id=p.name,sha256=digest(path),frames=len(audio)//640,split="train",partner_absent=True)
        save_cache(p/"features.safetensors",extraction.identity|{"source":source},hidden|timelines(len(audio)//640),report)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("check","features"))
    p.add_argument("--device",default="cuda:0")
    a=p.parse_args()
    torch.set_num_threads(2)
    root=private_dir(ROOT/"vocaset-vowels")
    if a.action=="check":
        checked_clips(VOCA,root)
    else:
        features(root,a.device)
