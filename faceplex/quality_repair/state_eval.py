"""Evaluate the fixed stereo speech-state detector against V3 on separate tracks."""

import json
from pathlib import Path

import numpy as np
import torch

from .state import speaking_frames, repair_router_state, FLOOR, PEER_RATIO, RADIUS
from ..full_training.data import ROOT
from ..full_training.evaluate import Comparison
from ..training_preparation.dataset import load_tensor


def counts(pred, truth):
    pred, truth = np.asarray(pred, dtype=bool), np.asarray(truth, dtype=bool)
    return np.array([(pred & truth).sum(), (pred & ~truth).sum(),
                     (~pred & truth).sum(), (~pred & ~truth).sum()], dtype=np.int64)


def metrics(c):
    tp, fp, fn, tn = map(int, c)
    return dict(frames=tp+fp+fn+tn, precision=tp/max(tp+fp,1),
                recall=tp/max(tp+fn,1), f1=2*tp/max(2*tp+fp+fn,1),
                false_speaking_rate=fp/max(fp+tn,1))


@torch.inference_mode()
def run(split="val"):
    if split not in ("val", "test"):
        raise ValueError("Choose val or test, never fit against test")
    comp = Comparison(ROOT/"run/VERA-FacePlex-V3-Calibrated.pt",torch.device("cpu"))
    aggregate = {}
    records=[]
    for i,row in enumerate(comp.corpus.rows):
        if row["split"] != split or row["source"] not in ("real","semreact") or row["variant"] or row["role"]:
            continue
        with np.load(row["audio"],allow_pickle=False) as archive:
            audio=archive["audio"]
            truth=archive["own_speech"][0] if "own_speech" in archive.files else archive["speaking"][0]
        hidden=load_tensor(comp.corpus.path(i),"hidden").float()
        router=comp.decisions("v3",hidden).numpy()
        original=router[:,1].repeat(2)
        updated=repair_router_state(router,audio)[:,1].repeat(2)
        n=min(len(original),len(truth))
        original=original[:n];updated=updated[:n];truth=truth[:n]
        if len(updated) != n or n == 0:
            raise ValueError(f"Bad frame clock in {row['id']}")
        key=row["source"]
        old,new=aggregate.setdefault(key,[np.zeros(4,np.int64),np.zeros(4,np.int64)])
        old+=counts(original,truth)
        new+=counts(updated,truth)
        records.append(dict(id=row["id"],source=key,original=metrics(counts(original,truth)),
                            detected=metrics(counts(updated,truth))))
    report=dict(split=split,parameters=dict(floor=FLOOR,peer_ratio=PEER_RATIO,radius=RADIUS),
                by_source={k:dict(original=metrics(v[0]),detected=metrics(v[1])) for k,v in aggregate.items()},
                tracks=records)
    out=ROOT/"quality-repair"/f"state-{split}.json"
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"split":split,"by_source":report["by_source"]},indent=2))


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split",choices=("val","test"),default="val")
    run(p.parse_args().split)
