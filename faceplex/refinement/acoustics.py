"""Frozen local XLS-R features from bounded audio windows for the articulation pilot."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .geometry import ROOT
from ..data_quality.unils_probe import MODEL_DIR, WAV2VEC_SHA
from ..speech_features.extract import digest


class XLSR:
    width=1024
    block=4
    left=16
    right=3

    def __init__(self, device):
        from transformers import Wav2Vec2Config, Wav2Vec2Model

        root=MODEL_DIR/"xls-r-300m"
        path=root/"pytorch_model.bin"
        if digest(path)!=WAV2VEC_SHA:
            raise ValueError("Expected the pinned XLS-R model used by UniLS")
        cfg=Wav2Vec2Config.from_json_file(root/"config.json")
        cfg.num_hidden_layers=8
        self.net=Wav2Vec2Model(cfg)
        raw=torch.load(path,map_location="cpu",mmap=True,weights_only=True)
        model_keys=set(self.net.state_dict())
        state={}
        for key,value in raw.items():
            if not key.startswith("wav2vec2."):
                continue
            name=key.removeprefix("wav2vec2.")
            name=name.replace(".conv.weight_g",".conv.parametrizations.weight.original0")
            name=name.replace(".conv.weight_v",".conv.parametrizations.weight.original1")
            if name in model_keys:
                state[name]=value
        self.net.load_state_dict(state,strict=True)
        self.device=device
        self.net=self.net.to(device).eval().requires_grad_(False)

    @torch.inference_mode()
    def __call__(self,audio):
        length=len(audio)//640
        tail=(-length)%self.block
        wave=torch.as_tensor(audio[:length*640],device=self.device,dtype=torch.float32)
        windows=F.pad(wave,(self.left*640,(self.right+tail)*640)).unfold(
            0,(self.left+self.block+self.right)*640,self.block*640)
        outputs=[]
        for block in windows.split(24):
            scale=block.std(-1,keepdim=True).clamp_min(.004)
            values=(block-block.mean(-1,keepdim=True))/scale
            state=self.net(values).last_hidden_state
            # 50 Hz feature centers straddle each 25 Hz target by roughly ±10 ms.
            at=torch.arange(self.block,device=self.device)*2+self.left*2
            outputs.append(((state[:,at-1]+state[:,at])*.5).flatten(0,1).cpu())
        return torch.cat(outputs)[:length]


def cache(directory,device):
    out=directory/"xlsr"
    out.mkdir(mode=0o700,exist_ok=True)
    net=XLSR(device)
    for row in json.loads((directory/"index.json").read_text()):
        name=row["id"]
        dest=out/(name+".npy")
        if dest.exists():
            continue
        with np.load(directory/(name+".npz")) as original:
            result=net(original["audio"])
        if result.shape!=(row["n"],net.width) or not result.isfinite().all():
            raise ValueError(f"Invalid acoustic features for {name}")
        np.save(dest,result.to(torch.float16).numpy())
    print("Cached",len(list(out.glob("*.npy"))),"frozen XLS-R tracks",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=ROOT/"geometry")
    p.add_argument("--device",default="cuda:0")
    a=p.parse_args()
    cache(a.data,torch.device(a.device))
