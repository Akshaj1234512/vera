"""Select the V3 router on validation with the final V3 speech projection fixed."""

import argparse
import json
from pathlib import Path

import torch

from .data import MIXED, ROOT, routing_tracks
from .validation import calibration
from ..behavior_router.train import load_v2
from ..data_quality.prepare import save_atomic
from ..training_preparation.dataset import Corpus


class RouterWithProjection:
    def __init__(self,speech,head):
        self.speech,self.head=speech,head

    def route(self,x):
        return self.head(x,self.speech)


def rank(calibrated):
    y=calibrated["events"]
    return (y["recall"]>=.60 and y["idle_false_rate"]<.10,y["idle_false_rate"]<.10,
            y["f1"],y["recall"],-y["idle_false_rate"])


def run(directory):
    path=directory/"VERA-FacePlex-V3.pt"
    motion,head,trained=load_v2(path,torch.device("cpu"))
    corpus=Corpus(MIXED,trained["stats"])
    validation=[(x,y) for _,x,y in routing_tracks(corpus,("val",))]
    model=RouterWithProjection(motion.speech,head)
    states={}
    for ckpt in sorted(directory.glob("step-*.pt")):
        package=torch.load(ckpt,map_location="cpu",weights_only=True,mmap=True)
        states[ckpt.stem]=package["router"]
    measured={}
    candidates={**states}
    # Averaging the heads retains one standard four-class router. Each
    # candidate uses the selected V3 generator's unchanged shared projection.
    eligible=[w for k,w in states.items() if int(k.split("-")[1])>=1000]
    if eligible:
        keys=eligible[0].keys()
        candidates["average-trained"]={k:torch.stack([w[k] for w in eligible]).mean(0) for k in keys}
    paired=f'step-{trained["step"]:05d}'
    for name,weights in candidates.items():
        head.load_state_dict(weights)
        measured[name]=calibration(model,validation)
        print(name,measured[name]["events"],flush=True)
    chosen=max(measured,key=lambda n:(rank(measured[n]),n==paired))
    legacy=None
    if not rank(measured[chosen])[0]:
        # Preserve the verified initialization as a fallback when every head
        # using the trained shared projection falls short of the validation
        # operating target. This leaves the motion projection intact.
        initial_motion,initial_head,_=load_v2(directory/"step-00000.pt",torch.device("cpu"))
        legacy_cal=calibration(RouterWithProjection(initial_motion.speech,initial_head),validation)
        measured["initial-paired"]=legacy_cal
        if rank(legacy_cal)>rank(measured[chosen]):
            chosen="initial-paired"
            candidates[chosen]=initial_head.state_dict()
            legacy=initial_motion.speech.state_dict()
    best={**trained,"router":candidates[chosen],"calibration":measured[chosen],"router_source":chosen}
    if legacy is not None:
        best["router_speech"]=legacy
    save_atomic(directory/"VERA-FacePlex-V3-Calibrated.pt",lambda f:torch.save(best,f))
    report=dict(generator_step=trained["step"],paired=paired,selected_router=chosen,candidates=measured)
    (directory/"router-selection.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("Final validation-selected router:",chosen,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=ROOT/"run")
    run(p.parse_args().run)
