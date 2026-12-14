"""Prepare pending SemReact audio on bounded, disjoint CPU workers."""

import argparse
from pathlib import Path

import torch

from .generate import ROOT
from ..semreact.prepare import KOKORO, audio_for, load_kokoro


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT/"semreact")
    p.add_argument("--worker",type=int,default=0)
    p.add_argument("--workers",type=int,default=1)
    a=p.parse_args()
    torch.set_num_threads(2)
    pending=[f.parent for f in sorted(a.root.glob("semreact-*/dialogue.json"))
             if int(f.parent.name.rsplit("-",1)[-1])%a.workers==a.worker
             and not (f.parent/"audio.npz").exists()]
    if pending:
        models=load_kokoro(KOKORO)
        for folder in pending:
            try:
                audio_for(folder,models)
            except (ValueError, RuntimeError) as exc:
                print(folder.name,"audio rejected",exc,flush=True)
