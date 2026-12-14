"""Offline experimental aperture calibration; frozen V3, no phoneme-sync claim."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from faceplex.refinement.articulation import Articulation, context
from faceplex.refinement.geometry import Mouth, audio_features

ROOT = Path("data/faceplex/phase10b")
DATA = Path("data/faceplex/phase10a2/geometry")
OUT = ROOT / "quality-repair"
CHECKPOINT = ROOT / "run/VERA-FacePlex-V3-Calibrated.pt"


def rms_frames(audio):
    x = torch.as_tensor(audio, dtype=torch.float32)
    x = x[:len(x)//640*640]
    return F.pad(x, (320, 0)).unfold(0, 640, 640).square().mean(-1).sqrt()


def active_level(audio):
    x = rms_frames(audio)
    active = x[x > .001]
    return float(torch.quantile(active, .75)) if len(active) else 0.


def normalize(audio, level):
    x = torch.as_tensor(audio, dtype=torch.float32)
    actual = active_level(x)
    gain = float(np.clip(level / actual, .10, 4.)) if actual > 0 else 1.
    return x * gain, gain


def smooth(x):
    if len(x) < 2:
        return x
    return .2 * torch.cat((x[:1], x[:-1])) + .6*x + .2*torch.cat((x[1:], x[-1:]))


def speech_gate(audio):
    r = rms_frames(audio)
    peak = F.max_pool1d(r[None,None], 3, stride=1, padding=1).flatten()
    return smooth(((peak-.0007)/(.0035-.0007)).clamp(0,1))


class Aperture(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1456, 96), nn.LayerNorm(96), nn.GELU(),
                                 nn.Linear(96, 48), nn.GELU(), nn.Linear(48, 1))

    def forward(self, x):
        return 15. * self.net(x).squeeze(-1).sigmoid()


@torch.inference_mode()
def gaps(geo, pose, shape=None):
    shape = torch.zeros((len(pose),300), dtype=pose.dtype) if shape is None else shape.expand(len(pose),-1)
    return geo.aperture(geo.landmarks(geo.vertices(shape,pose))) * 1000


@torch.inference_mode()
def solve(geo, pose, target, gate, expression_scale=1.):
    """Retain bounded V3 expression and solve jaw against raw FLAME gap.

    Use exact reduced geometry after interpolation; the weakest of three
    stations must not penetrate beyond the tolerance if the bounds permit.
    """
    p = pose.clone()
    p[:,:100] = smooth(p[:,:100]) * gate[:,None] * expression_scale
    p[:,100] = 0.
    lo = gaps(geo,p)
    p[:,100] = .20
    hi = gaps(geo,p)
    slope = ((hi-lo)/.20).clamp_min(20.)
    j = ((target-lo[:,1])/slope[:,1])
    floor = ((-.5-lo)/slope).max(-1).values
    p[:,100] = torch.maximum(j,floor).clamp(0,.20)
    for _ in range(2):
        actual = gaps(geo,p)
        step = (target-actual[:,1])/slope[:,1]
        floor_step = ((-.5-actual)/slope).max(-1).values
        p[:,100] = (p[:,100]+torch.maximum(step,floor_step)).clamp(0,.20)
    return p


@torch.inference_mode()
def repair(geo, v3, predictor, audio, ssl, level, cfg):
    """Return repaired 101D oral coefficients, untouched baseline, and metadata.

    XLS-R internally standardizes its bounded windows; cached/extracted SSL
    remains on the original waveform, mel uses clip-level gain normalization.
    This method uses full-clip gain and symmetric smoothing; offline only.
    """
    audio = torch.as_tensor(audio,dtype=torch.float32)
    norm,gain = normalize(audio,level)
    raw = v3(context(audio_features(audio),ssl))
    normalized = v3(context(audio_features(norm),ssl))
    if cfg.get("baseline"):
        return raw,raw,{"gain":gain}
    gate = speech_gate(norm)
    target = predictor(context(audio_features(norm),ssl))
    target = smooth((target*cfg["scale"]+cfg["bias"]).clamp(0,15))
    orig_gap = gaps(geo,normalized)[:,1]
    target = ((1-cfg["mix"])*orig_gap + cfg["mix"]*target).clamp(0,15)
    target = gate*target + (1-gate)*.5
    return solve(geo,normalized,target,gate,cfg["expression_scale"]),raw,{"gain":gain}


def rows(split):
    return [r for r in json.loads((DATA/"index.json").read_text()) if r["split"]==split]


def load_rows(split, geo, level, v3):
    result = []
    for r in rows(split):
        with np.load(DATA/(r["id"]+".npz")) as f:
            audio = torch.from_numpy(f["audio"])
            y = geo.aperture(geo.landmarks(torch.from_numpy(f["geometry"]))) * 1000
            valid = torch.from_numpy(f["valid"])
        ssl = torch.from_numpy(np.load(DATA/"xlsr"/(r["id"]+".npy"))).float()
        norm,gain = normalize(audio,level)
        with torch.no_grad():
            x = context(audio_features(norm),ssl)
            raw = v3(context(audio_features(audio),ssl))
            normalized = v3(x)
        result.append(dict(x=x, y=y, keep=valid, raw=raw, normalized=normalized,
                           gate=speech_gate(norm), gain=gain))
    return result


def fit_model(data):
    x = torch.cat([r["x"][r["keep"]] for r in data])
    y = torch.cat([r["y"][r["keep"],1] for r in data])
    model = Aperture()
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.003)
    gen = torch.Generator().manual_seed(927)
    for i in range(600):
        idx = torch.randint(len(x),(512,),generator=gen)
        ref = y[idx].clamp(0,15)
        pred = model(x[idx])
        weight = torch.where(ref<=1.5,2.5,1.)
        loss = (F.smooth_l1_loss(pred,ref,beta=1.,reduction="none")*weight).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i%200 == 0:
            print("aperture fit",i,float(loss.detach()),flush=True)
    return model.eval()


def metrics(pred, truth, keep):
    p,t = pred[keep],truth[keep]
    open_ref = t[:,1]>=3.
    near = t[:,1]<=1.5
    open_pred = p[:,1]>=3.
    return dict(mae_mm=float((p[:,1]-t[:,1]).abs().mean()),
                opening_recall=float(open_pred[open_ref].float().mean()),
                false_open_rate=float(open_pred[near].float().mean()),
                open_hits=int((open_ref&open_pred).sum()),open_count=int(open_ref.sum()),
                false_open_hits=int((near&open_pred).sum()),near_count=int(near.sum()),
                predicted_open_rate=float(open_pred.float().mean()),
                overlap_rate=float((p.min(-1).values<-.5).float().mean()))


@torch.inference_mode()
def evaluate(geo, model, data, cfg):
    pred,truth,keep = [],[],[]
    for r in data:
        if cfg.get("baseline"):
            p = r["raw"]
        elif cfg.get("gain_only"):
            p = r["normalized"]
        else:
            target = smooth((model(r["x"])*cfg["scale"]+cfg["bias"]).clamp(0,15))
            target = ((1-cfg["mix"])*gaps(geo,r["normalized"])[:,1]+cfg["mix"]*target).clamp(0,15)
            target = r["gate"]*target+(1-r["gate"])*.5
            p = solve(geo,r["normalized"],target,r["gate"],cfg["expression_scale"])
        pred.append(gaps(geo,p))
        truth.append(r["y"])
        keep.append(r["keep"])
    return metrics(torch.cat(pred),torch.cat(truth),torch.cat(keep))


def load_v3():
    ck = torch.load(CHECKPOINT,map_location="cpu",weights_only=True,mmap=True)
    v3 = Articulation(frontend="xlsr").eval()
    v3.load_state_dict(ck["articulation"])
    return v3


def fit():
    torch.manual_seed(927)
    geo,v3 = Mouth(),load_v3()
    levels = []
    for r in rows("train"):
        with np.load(DATA/(r["id"]+".npz")) as f:
            levels.append(active_level(f["audio"]))
    level = float(np.median([x for x in levels if x>0]))
    train = load_rows("train",geo,level,v3)
    val = load_rows("val",geo,level,v3)
    model = fit_model(train)
    del train
    baseline = evaluate(geo,model,val,{"baseline":True})
    gain = evaluate(geo,model,val,{"gain_only":True})
    print("val baseline",baseline,"gain only",gain,flush=True)
    candidates = []
    for mix in (.5,1.):
        for scale in (.85,1.15):
            for bias in (-1.,0.,1.):
                for expression in (.5,1.):
                    cfg = dict(mix=mix,scale=scale,bias=bias,expression_scale=expression)
                    score = evaluate(geo,model,val,cfg)
                    candidates.append(dict(config=cfg,metrics=score))
    # Guard against simply opening every frame. Fix this rule before test.
    eligible = [c for c in candidates if
                c["metrics"]["mae_mm"] < baseline["mae_mm"] and
                c["metrics"]["opening_recall"] >= baseline["opening_recall"] + .02 and
                c["metrics"]["false_open_rate"] <= baseline["false_open_rate"] + .02]
    selected = min(eligible,key=lambda c:c["metrics"]["mae_mm"]) if eligible else {
        "config":{"baseline":True},"metrics":baseline}
    result = dict(level=level,train_clips=len(rows("train")),val_clips=len(rows("val")),
                  baseline=baseline,gain_only=gain,candidates=candidates,selected=selected)
    (OUT/"mouth-validation.json").write_text(json.dumps(result,indent=2)+"\n")
    torch.save(dict(model=model.state_dict(),level=level,config=selected["config"]),OUT/"mouth-experiment.pt")
    print("selected",selected,flush=True)


def load_repair():
    payload = torch.load(OUT/"mouth-experiment.pt",map_location="cpu",weights_only=True)
    model = Aperture().eval()
    model.load_state_dict(payload["model"])
    return model,payload["level"],payload["config"]


def test():
    geo,v3 = Mouth(),load_v3()
    model,level,cfg = load_repair()
    data = load_rows("test",geo,level,v3)
    result = dict(config=cfg,baseline=evaluate(geo,model,data,{"baseline":True}),
                  selected=evaluate(geo,model,data,cfg),test_clips=len(data))
    (OUT/"mouth-test.json").write_text(json.dumps(result,indent=2)+"\n")
    print("fixed test",result,flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("fit","test"))
    a=p.parse_args()
    torch.set_num_threads(2)
    OUT.mkdir(mode=0o700,exist_ok=True)
    fit() if a.stage=="fit" else test()
