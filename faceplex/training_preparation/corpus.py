"""Pack per-role 25 Hz motion and frozen 12.5 Hz speech with explicit source masks."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from .generate import ROOT
from ..adaptor.physical import read_shapes
from ..data_quality.prepare import masks, save_atomic
from ..motion_generator.data import controls, semantic_motion
from ..motion_generator.model import UNKNOWN
from ..real_motion.manifest import load_manifest
from ..semreact.dialogues import REPLY
from ..semreact.pack import load_session
from ..speech_features.extract import DATA, cached, digest, flags, read_sample


def real_filter(item, motion, audio, speaking):
    valid = masks(item, speaking)[0]["motion_valid"].copy()
    rms = np.sqrt(np.mean(audio.reshape(2,-1,640)**2, axis=-1))
    fraction = (rms>.003).mean(-1)
    pairs = audio[:,::8].astype(np.float64)
    correlation = float(np.corrcoef(pairs)[0,1]) if pairs.std(axis=1).min()>1e-8 else 0.
    isolated = (speaking & ~speaking[::-1]).sum(axis=1)
    duplicate = abs(correlation) >= .90 or np.array_equal(audio[0],audio[1])
    if duplicate or fraction.min()<.02 or (isolated<4).any():
        valid[:] = False
    for cols, step_limit, angle in ((slice(100,103),.13,.9),(slice(104,108),.18,.9)):
        q = motion[...,cols]
        step = np.linalg.norm(np.diff(q,axis=1,prepend=q[:,:1]),axis=-1)
        invalid = (step>step_limit) | (np.abs(q).max(axis=-1)>angle)
        previous = np.pad(invalid[:,1:],((0,0),(0,1)))
        valid[...,cols] &= ~(invalid|previous)[...,None]
    audible = rms > .01
    def dice(a,b):
        denominator = int(a.sum()+b.sum())
        return 2*int((a&b).sum())/denominator if denominator else None
    activity_agreement = [[dice(audible[i],speaking[j]) for j in (0,1)] for i in (0,1)]
    metadata = dict(cross_track_correlation=correlation, activity=fraction.tolist(),
                    wave_to_released_activity_dice=activity_agreement,
                    isolated_frames=isolated.tolist(), audio_duplicate=duplicate,
                    head_values=int(valid[...,100:103].sum()), gaze_values=int(valid[...,104:108].sum()),
                    absolute_lip_alignment="unverified")
    return valid, metadata


class Packer:
    def __init__(self, out):
        self.out=out
        self.directory=out/"corpus"
        self.directory.mkdir(parents=True,exist_ok=True)
        self.rows=[]
        self.seen={}
        self.real_audit=[]

    def write(self, *, sample, source, split, role, variant, hidden, motion, valid, labels, audio_path, quality=None):
        split="val" if split=="validation" else split
        if split not in ("train","val","test") or self.seen.setdefault((source,sample),split)!=split:
            raise ValueError("Invalid or leaking dialogue split")
        name=f"{source}-{sample}-{role}-{variant}"
        path=self.directory/(name+".safetensors")
        tensors=dict(hidden=hidden.bfloat16().contiguous(),motion=torch.as_tensor(motion).float().contiguous(),
                     mask=torch.as_tensor(valid).bool().contiguous(), labels=labels.long().contiguous())
        if (tensors["motion"].shape!=(2*len(hidden),108) or tensors["mask"].shape!=tensors["motion"].shape
                or labels.shape!=(2*len(hidden),3) or not hidden.isfinite().all() or not tensors["motion"].isfinite().all()):
            raise ValueError(f"Incomplete packed sample {name}")
        save_atomic(path,lambda file: file.write(save_file_bytes(tensors)))
        self.rows.append(dict(id=name,session=sample,source=source,split=split,role=role,variant=variant,
                              frames=len(motion),path=path.name,sha256=digest(path),audio=str(audio_path),
                              motion_values=int(tensors["mask"].sum()), quality=quality or {}))

    def real(self):
        root=self.out/"real"
        for item in load_manifest(root/"manifest.json"):
            name, split=item["id"],item["split"]
            source=root/"prepared"/split/(name+".npz")
            features=root/"features"/split/(name+".safetensors")
            data=read_sample(source,item)
            identity, f, _=cached(features)
            if identity["source"]["sha256"]!=digest(source) or identity["source"]["records"]!=item["records"]:
                raise ValueError("Real cache provenance mismatch")
            shape=read_shapes(item["records"], root/"raw/records")
            if any(not np.isfinite(s).all() for s in shape):
                raise ValueError("Invalid captured participant identity")
            accepted, quality=real_filter(item,data["motion"],data["audio"],data["speaking"])
            quality.update(flags(item))
            self.real_audit.append(dict(session=name,split=split,accepted=bool(accepted.any()),seconds=item["frames"]/25,
                                        **quality))
            for role in (0,1):
                if not accepted[role].any():
                    continue
                labels=controls(data["speaking"][role],np.full(item["frames"],UNKNOWN))
                self.write(sample=name,source="real",split=split,role=role,variant=0,hidden=f["hidden"][role],
                           motion=data["motion"][role],valid=accepted[role],labels=labels,audio_path=source,quality=quality)

    def semantic(self, older=True):
        if older:
            paths=[]
            for root in (DATA/"phase7", DATA/"phase9/coverage"):
                paths += [f.parent for f in sorted(root.glob("*/motion.json"))]
        else:
            paths=[]
        paths += [f.parent for f in sorted((self.out/"semreact").glob("*/motion.json"))
                  if (f.parent/"features.safetensors").exists()]
        for folder in paths:
            meta, _, features, _, own, arrays=load_session(folder)
            for variant in range(2 if meta["split"]=="train" else 1):
                motion, valid=semantic_motion(arrays,variant)
                tags=np.where(arrays["reaction_valid"][variant],arrays["reaction"][variant],UNKNOWN)
                time=np.arange(len(tags))/25
                for s in meta["sentences"]:
                    response=REPLY.search(s.get("verifier_reply") or "")
                    if s["verified"]=="idle" and response and response.group(1).lower()!="none":
                        uncertain=(time>=s["start_24k"]/24000)&(time<s["end_24k"]/24000)&(tags==0)
                        tags[uncertain]=UNKNOWN
                sample=("scaled-" if folder.parent==self.out/"semreact" else "")+meta["id"]
                self.write(sample=sample,source="semreact",split=meta["split"],role=0,variant=variant,
                           hidden=features["hidden"][0], motion=motion,valid=valid,labels=controls(own[0],tags),
                           audio_path=folder/"audio.npz")

    def speaking(self):
        for report in sorted((self.out/"speaking").glob("*/selected.json")):
            folder=report.parent
            identity, features, _=cached(folder/"features.safetensors")
            raw=folder/"audio.npz"
            selected=folder/"selected.npz"
            qc=json.loads(report.read_text())
            if qc["audio_sha256"]!=digest(raw) or qc["audio_sha256"]!=identity["source"]["sha256"] or qc["output_sha256"]!=digest(selected):
                raise ValueError("Unexpected synthetic motion provenance")
            with np.load(raw, allow_pickle=False) as z:
                speech=z["speaking"]
            fractions=speech.mean(1)
            isolated=(speech & ~speech[::-1]).sum(1)
            if ((fractions < .10) | (fractions > .90) | (isolated < 4)).any():
                continue
            with np.load(selected, allow_pickle=False) as z:
                for role in (0,1):
                    valid=z["motion_valid"][role]
                    if valid[:,:100].any() or valid[:,103].any():
                        raise ValueError("Synthetic data must retain the lip-sync exclusion")
                    if valid.any():
                        self.write(sample=identity["source"]["id"],source="speaking",
                                   split=identity["source"]["split"],role=role,variant=0,
                                   hidden=features["hidden"][role],motion=z["motion"][role],valid=valid,
                                   labels=controls(speech[role],np.full(len(valid),UNKNOWN)),audio_path=raw,
                                   quality={"weak_pseudo_target":True})

    def vocaset(self):
        gate=self.out/"vocaset-vowels/gate.json"
        if not gate.exists() or not json.loads(gate.read_text())["approved"]:
            return
        for folder in sorted((self.out/"vocaset-vowels").glob("FaceTalk*")):
            if not (folder/"features.safetensors").exists():
                continue
            fit=folder/"fit.npz"
            identity, features, _=cached(folder/"features.safetensors")
            frames=2*len(features["hidden"][0])
            if identity["source"]["sha256"]!=digest(fit) or identity["source"]["frames"]!=frames:
                raise ValueError("VOCASET cache does not match the approved fit")
            with np.load(fit,allow_pickle=False) as data:
                valid=np.load(folder/"motion_valid.npy",allow_pickle=False)[:frames]
                if not valid.any():
                    continue
                speech=np.sqrt(np.mean(data["audio"][:frames*640].reshape(-1,640)**2,axis=1))>.01
                self.write(sample=folder.name,source="vocaset",split="train",role=0,variant=0,
                           hidden=features["hidden"][0],motion=data["motion"][:frames],valid=valid,
                           labels=controls(speech,np.full(len(valid),UNKNOWN)),audio_path=fit,
                           quality={"partner_absent":True})

    def finish(self):
        ids=[row["id"] for row in self.rows]
        if len(set(ids))!=len(ids):
            raise ValueError("Duplicate packed identity")
        signature=sha256(json.dumps(self.rows,sort_keys=True).encode()).hexdigest()
        manifest=dict(signature=signature,rows=self.rows,counts={f"{x}/{y}":n for (x,y),n in
                        Counter((r["source"],r["split"]) for r in self.rows).items()})
        for path,data in (("corpus.json",manifest),("real-quality.json",self.real_audit)):
            save_atomic(self.out/path,lambda file: file.write((json.dumps(data,indent=2)+"\n").encode()))
        print(json.dumps(manifest["counts"]),flush=True)


def save_file_bytes(tensors):
    from safetensors.torch import save
    return save(tensors)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT)
    p.add_argument("--skip-speaking",action="store_true")
    cfg=p.parse_args()
    pack=Packer(cfg.out)
    pack.real()
    pack.semantic()
    if not cfg.skip_speaking:
        pack.speaking()
    pack.vocaset()
    pack.finish()
