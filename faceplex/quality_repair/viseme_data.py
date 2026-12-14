"""Private fresh VOCASET validation split for experimental articulation."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from faceplex.adaptor.flame import Flame
from faceplex.lip_sync.fit_registered import registered_template
from faceplex.lip_sync.vocaset import native_audio, sample_at, lip_separation, private_dir
from faceplex.lip_sync.vocaset_metrics import closed
from faceplex.refinement.geometry import Mouth
from faceplex.refinement.acoustics import XLSR
from .mouth_repair import DATA, OUT

SOURCE = Path("data/faceplex/phase75/vocaset-derived/extracted")
FRESH = OUT/"viseme-fresh"
VAL_IDS = (1,6,11,16,21,26,31,36)
EXTRA_TRAIN_IDS = (3,8,13,18,23,28,33,38)
AUDIT_IDS = (35,37,40)


def manifest():
    original=json.loads((DATA/"index.json").read_text())
    val_subjects=sorted({r["subject"] for r in original if r["split"]=="val"})
    train=[dict(r,origin="cached") for r in original if r["split"]=="train"
           and int(r["sentence"][-2:]) not in VAL_IDS]
    val=[dict(id=f"{s}_sentence{n:02}",subject=s,sentence=f"sentence{n:02}",split="val",origin="fresh")
         for s in val_subjects for n in VAL_IDS]
    assert not {r["subject"] for r in train}&set(val_subjects)
    assert not {r["sentence"] for r in train}&{r["sentence"] for r in val}
    assert not {r["id"] for r in original}&{r["id"] for r in val}
    return train,val


def prepare(device,audit=False):
    private_dir(FRESH)
    flame=Flame()
    geo=Mouth(flame)
    train,val=manifest()
    if audit:
        if not (OUT/"viseme-locked.pt").exists() or not (OUT/"viseme-validation.json").exists():
            raise RuntimeError("Lock validation model before opening audit geometry")
        original=json.loads((DATA/"index.json").read_text())
        subjects=sorted({r["subject"] for r in original if r["split"]=="test"})
        train=[]; extra=[]
        val=[dict(id=f"{s}_sentence{n:02}",subject=s,sentence=f"sentence{n:02}",split="audit",origin="fresh")
             for s in subjects for n in AUDIT_IDS]
        assert not {r["id"] for r in original}&{r["id"] for r in val}
    else:
        extra=[dict(id=f"{s}_sentence{n:02}",subject=s,sentence=f"sentence{n:02}",split="train",origin="fresh")
               for s in sorted({r["subject"] for r in train}) for n in EXTRA_TRAIN_IDS]
    assert not {r["sentence"] for r in extra}&{r["sentence"] for r in val}
    templates={s:registered_template(SOURCE/"templates"/f"{s}.ply",flame)
               for s in {r["subject"] for r in val+extra}}
    def one(r):
        existing=FRESH/(r["id"]+".npz")
        if existing.exists():
            with np.load(existing) as f:
                return dict(r,n=len(f["valid"]),good=int(f["valid"].sum()))
        subject,sentence=r["subject"],r["sentence"]
        path=SOURCE/"unposedcleaneddata"/subject/sentence
        meshes=sorted(path.glob("*.ply"))
        duration,audio=native_audio(SOURCE/"audio"/subject/(sentence+".wav"))
        if len(meshes)<48 or abs(len(meshes)/60-duration)>.07:
            return None
        if any(f.name!=f"{sentence}.{i:06}.ply" for i,f in enumerate(meshes,1)):
            return None
        raw=np.stack([registered_template(f,flame) for f in meshes])
        template=templates[subject]
        frames=min(int(len(meshes)*25/60),len(audio)//640)
        v25=sample_at(raw,np.arange(frames)/25)
        if not np.isfinite(v25).all() or np.max(np.abs(v25-template))>.07:
            return None
        native_gap=lip_separation(flame,raw)
        sampled_gap=lip_separation(flame,v25)
        bins=np.floor(np.arange(len(raw))/60*25+.5).astype(int)
        near=np.zeros(frames,dtype=bool)
        near[bins[closed(native_gap)&(bins<frames)]]=True
        subframe=near&~closed(sampled_gap)
        mouth=v25[:,geo.indices]
        fast=np.max(np.linalg.norm(np.diff(mouth,axis=0,prepend=mouth[:1]),axis=-1),axis=1)>.018
        valid=~((sampled_gap[...,0]<-1.5).any(1)|subframe|fast)
        if valid.mean()<.60:
            return None
        np.savez_compressed(FRESH/(r["id"]+".npz"),geometry=mouth,template=template[geo.indices],
                            valid=valid,audio=audio[:frames*640],subframe=subframe)
        return dict(r,n=frames,good=int(valid.sum()))
    with ThreadPoolExecutor(max_workers=4) as pool:
        fresh=[r for r in pool.map(one,val+extra) if r is not None]
    assert sum(r["split"]==("audit" if audit else "val") for r in fresh)>=(4 if audit else 12)
    extractor=XLSR(device)
    for r in fresh:
        if (FRESH/(r["id"]+".npy")).exists():
            continue
        with np.load(FRESH/(r["id"]+".npz")) as f:
            ssl=extractor(f["audio"]).numpy().astype(np.float16)
        np.save(FRESH/(r["id"]+".npy"),ssl)
    if audit:
        (FRESH/"audit-index.json").write_text(json.dumps(dict(audit=fresh,
             note="Fresh utterances from previously used test speakers; never selected on audit."),indent=2)+"\n")
        print("fresh audit",len(fresh),sum(r["n"] for r in fresh),flush=True)
        return
    train+= [r for r in fresh if r["split"]=="train"]
    fresh=[r for r in fresh if r["split"]=="val"]
    (FRESH/"index.json").write_text(json.dumps(dict(train=train,val=fresh,
       reserved_old_test=True,validation_sentence_ids=VAL_IDS),indent=2)+"\n")
    print("fresh split",len(train),len(fresh),sum(r["n"] for r in fresh),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--audit",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(2)
    prepare(torch.device("cpu"),a.audit)
