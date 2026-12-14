"""Fixed experimental oral model on unseen speech; no tuning here."""
import argparse
import json
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import torch

from faceplex.adaptor.flame import Flame
from faceplex.adaptor.lip_bottleneck import Geometry, replay
from faceplex.adaptor.lip_geometry import CENTRAL
from faceplex.adaptor.physical import PhysicalAdaptor
from faceplex.refinement.acoustics import XLSR
from faceplex.refinement.geometry import Mouth
from faceplex.simulator.motion import load_head
from .mouth_repair import ROOT, OUT, gaps, load_repair, load_v3, repair


def describe(x, own, peer, *, aperture=True):
    result = dict(percentiles=np.percentile(x,[0,5,50,95,100]).tolist(),
                own_median=float(np.median(x[own])) if own.any() else None,
                peer_only_median=float(np.median(x[peer])) if peer.any() else None)
    if aperture:
        result.update(own_open_rate=float((x[own]>=3.).mean()) if own.any() else None,
                      peer_open_rate=float((x[peer]>=3.).mean()) if peer.any() else None)
    return result


def summary(audio, oral, flame_gap, actual, q, jaw, peer, frames):
    # Same uncentered threshold as the earlier diagnostic; not phone labels.
    rms=np.sqrt(np.mean(audio.reshape(-1,640)**2,axis=1))[:frames]
    other=np.sqrt(np.mean(peer.reshape(-1,640)**2,axis=1))[:frames]
    own=rms>.008
    peer=(rms<.001)&(other>.008)
    return dict(frames=frames,own_frames=int(own.sum()),peer_only_frames=int(peer.sum()),
                flame_gap=describe(flame_gap[:frames],own,peer),
                physical_gap=describe(actual[:frames],own,peer),
                flame_jaw=describe(oral[:frames,100],own,peer,aperture=False),
                physical_jaw=describe(q[:frames,jaw],own,peer,aperture=False))


def run(render_clip=False):
    torch.set_num_threads(2)
    with np.load(ROOT/"unseen-review-input/audio.npz") as f:
        audio,peer=f["audio"]
    geo,v3=Mouth(),load_v3()
    model,level,cfg=load_repair()
    ssl=XLSR(torch.device("cpu"))(audio)
    improved,raw,meta=repair(geo,v3,model,audio,ssl,level,cfg)
    flame,rig=Flame(),load_head()
    adaptor=PhysicalAdaptor(flame,rig)
    geom=Geometry(rig,adaptor.robot_ids[[*range(8),24]])
    labels=("V3","Experimental aperture repair")
    report=dict(config=cfg,level=level,**meta)
    physical=[]; motions=[]; curves=[]; tracks=[]
    for label,p in zip(labels,(raw,improved)):
        motion=Mouth.motion(p).numpy()
        q=adaptor.adapt(motion)
        trace=replay(rig,geom,q)
        actual=trace["rim"][:,CENTRAL,2][:,1]
        fg=gaps(geo,p)[:,1].numpy()
        report[label]=dict(full=summary(audio,p.numpy(),fg,actual,trace["q"],rig.act_id["jaw"],peer,len(p)),
                           first_10s=summary(audio,p.numpy(),fg,actual,trace["q"],rig.act_id["jaw"],peer,min(250,len(p))),
                           warnings=trace["warnings"],contact_frames=trace["contact_frames"])
        tracks.append(p.numpy())
        physical.append(trace["q"])
        motions.append(motion)
        curves.append((fg,actual))
        print(label,report[label],flush=True)
    np.savez_compressed(OUT/"mouth-unseen.npz",audio=audio,baseline=tracks[0],repair=tracks[1],
                        baseline_physical=physical[0],repair_physical=physical[1],
                        baseline_gap=curves[0][0],repair_gap=curves[1][0],
                        baseline_physical_gap=curves[0][1],repair_physical_gap=curves[1][1],fps=25)
    (OUT/"mouth-unseen.json").write_text(json.dumps(report,indent=2)+"\n")
    if render_clip:
        from faceplex.adaptor.render_flame import record as record_flame
        from faceplex.adaptor.render_lip_bottleneck import set_pose
        from faceplex.adaptor.render_lip_review import PANEL, compose, mouth_camera, BLUE, GREEN, ORANGE
        from faceplex.simulator.motion import Motion
        from faceplex.simulator.playback import record
        n=min(250,len(raw))
        with TemporaryDirectory(dir=OUT) as d:
            temp=Path(d)
            paths=[]
            for i,m in enumerate(motions):
                path=temp/f"mesh-{i}.npz"
                np.savez(path,vertices=flame.decode(m[:n]),faces=flame.faces,fps=25)
                paths.append(path)
            fvid=temp/"flame.mp4"
            kvid=temp/"kian.mp4"
            record_flame(paths,fvid,PANEL,mouth_closeup=True)
            record(rig,[Motion(p[:n],25) for p in physical],kvid,25,PANEL,None,
                   camera_setup=mouth_camera,advance_pose=set_pose)
            names=["V3 FLAME","Experimental FLAME","V3 Kian","Experimental Kian"]
            receipt=compose(OUT/"mouth-unseen-comparison.mp4",
                [(fvid,names[:2],0),(kvid,names[2:],0)],names,
                [(curves[0][0][:n],names[0],BLUE),(curves[1][0][:n],names[1],GREEN),
                 (curves[0][1][:n],names[2],ORANGE),(curves[1][1][:n],names[3],"#ff92c6")],
                "Own channel only | Signed central aperture (mm) | Offline experiment",audio[:n*640],temp)
        report["media"]=receipt
        (OUT/"mouth-unseen.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--render",action="store_true")
    run(p.parse_args().render)
