"""Prepare speaker-disjoint, geometry-only supervision from local registered VOCASET scans."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import torch

from .geometry import Mouth, ROOT, VOCA, audio_features
from ..adaptor.flame import Flame
from ..lip_sync.fit_registered import fit_identity, registered_template
from ..lip_sync.vocaset import HELD_OUT, native_audio, private_dir, sample_at
from ..lip_sync.vocaset_metrics import closed
from ..lip_sync.vocaset import lip_separation


VALIDATION = {"FaceTalk_170811_03275_TA","FaceTalk_170908_03277_TA"}


def prepare(source, out, workers):
    out=private_dir(out)
    flame=Flame()
    geo=Mouth(flame)
    jobs=[]
    for subject in sorted((source/"templates").glob("FaceTalk*.ply")):
        who=subject.stem
        split="test" if who in HELD_OUT else "val" if who in VALIDATION else "train"
        directory=source/"unposedcleaneddata"/who
        template=registered_template(subject,flame)
        shape=fit_identity(flame,template)
        paths=sorted(x for x in directory.glob("sentence*") if x.is_dir())
        # Also separate sentence IDs across splits. Freeze membership by release filename.
        bucket={"train":(0,1,2),"val":(3,),"test":(4,)}[split]
        selected=[x for x in paths if int(x.name[-2:])%5 in bucket]
        if split=="train":
            selected=selected[:20]
        for path in selected:
            jobs.append((who,split,path,template,shape))

    def convert(job):
        who,split,path,template,shape=job
        audio_file=source/"audio"/who/(path.name+".wav")
        duration,audio=native_audio(audio_file)
        meshes=sorted(path.glob("*.ply"))
        if (len(meshes)<48 or abs(len(meshes)/60-duration)>.07 or any(
                f.name != f"{path.name}.{i:06}.ply" for i,f in enumerate(meshes,1))):
            return None
        frames=min(int(len(meshes)*25/60),len(audio)//640)
        raw=np.stack([registered_template(f,flame) for f in meshes])
        if not np.isfinite(raw).all():
            return None
        v25=sample_at(raw,np.arange(frames)/25)
        if np.max(np.abs(v25-template))>.07:
            return None
        features=audio_features(audio[:frames*640]).numpy()
        mouth=v25[:,geo.indices]
        gap=lip_separation(flame,raw)
        # A closure observed only between presentation frames is observed evidence,
        # without a valid 25 Hz contact target.
        sampled_gap=lip_separation(flame,v25)
        contact=closed(gap)
        bin_id=np.floor(np.arange(len(raw))/60*25+.5).astype(int)
        near=np.zeros(frames,dtype=bool)
        near[bin_id[contact&(bin_id<frames)]]=True
        subframe=near&~closed(sampled_gap)
        fast=np.max(np.linalg.norm(np.diff(mouth,axis=0,prepend=mouth[:1]),axis=-1),axis=1)>.018
        unreliable=(sampled_gap[...,0] < -1.5).any(1)|subframe|fast
        good=~unreliable
        if good.mean()<.60:
            return None
        stem=f"{who}_{path.name}"
        np.savez_compressed(out/(stem+".npz"),features=features,geometry=mouth,template=template[geo.indices],
                            shape=shape,valid=good,subframe=subframe,audio=audio[:frames*640])
        return dict(id=stem,subject=who,sentence=path.name,split=split,n=frames,
                    good=int(good.sum()),subframe=int(subframe.sum()),seconds=duration)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        result=[row for row in pool.map(convert,jobs) if row is not None]
    (out/"index.json").write_text(json.dumps(result,indent=2)+"\n")
    for split in ("train","val","test"):
        rows=[r for r in result if r["split"]==split]
        print(split,len(rows),sum(r["n"] for r in rows),sum(r["good"] for r in rows),flush=True)
        if not rows:
            raise ValueError("Missing split after geometry quality gate")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=4)
    cfg=parser.parse_args()
    torch.set_num_threads(1)
    prepare(VOCA/"extracted",ROOT/"geometry",cfg.workers)
