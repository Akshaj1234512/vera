"""Post-lock hypothesis study on already-used validation only.

Never selects or changes the locked model or physical configuration.
Independent fresh validation is required before any adoption.
"""
import json
import numpy as np
import torch

from faceplex.adaptor.flame import Flame
from faceplex.adaptor.physical import PhysicalAdaptor
from faceplex.adaptor.lip_bottleneck import Geometry
from faceplex.refinement.geometry import Mouth
from faceplex.simulator.motion import load_head
from .mouth_repair import OUT, load_v3, gaps
from .viseme_model import load_temporal, read_tracks, infer
from .viseme_review import lock
from .viseme_physical import physical_trace, physical_metrics


def run():
    model,cfg,physical,receipt=lock()
    geo,v3=Mouth(),load_v3()
    tracks=read_tracks("val",geo,v3)
    flame,rig=Flame(),load_head()
    adaptor=PhysicalAdaptor(flame,rig)
    geom=Geometry(rig,adaptor.robot_ids[[*range(8),24]])
    neutral=geom.evaluate(rig.model.key_ctrl[0])[1]
    neutral_width=np.linalg.norm(neutral[6]-neutral[7])
    flneutral=geo.landmarks(geo.vertices(torch.zeros(1,300),torch.zeros(1,101)))[0]*1000
    flwidth=float(torch.linalg.vector_norm(flneutral[9]-flneutral[15]))
    # (small-gap offset, high-gap offset, start taper, end taper), in mm.
    options={"locked":(2.,2.,4.,9.),
             "taper-a":(2.,0.,4.5,9.5),
             "taper-b":(2.5,0.,5.,10.),
             "taper-c":(2.,.5,3.5,7.5)}
    values={k:dict(actual=[],ref=[],valid=[],width=[],ref_width=[],contacts=0,warnings=0) for k in options}
    for row in tracks:
        pose=infer(model,geo,row["x"],row["prior"],row["gate"],cfg)
        motion=Mouth.motion(pose).numpy()
        source=gaps(geo,pose).numpy()
        commands=adaptor.adapt(motion)
        target=row["target"]
        ref=row["native"][:,1].numpy()*adaptor.scale
        ref_width=(torch.linalg.vector_norm(target[:,9]-target[:,15],dim=-1).numpy()-flwidth)*adaptor.scale+neutral_width
        for name,(small,large,begin,end) in options.items():
            center=source[:,1]*adaptor.scale
            offsets=np.interp(center,[begin,end],[small,large])[:,None]
            option=dict(physical,offset=offsets)
            _,trace,rim,width=physical_trace(rig,geom,adaptor,motion,option,commands,source)
            r=values[name]
            for k,v in dict(actual=rim[:,1],ref=ref,valid=row["valid"].numpy(),width=width,ref_width=ref_width).items():
                r[k].append(v)
            r["contacts"]+=trace["contact_frames"]
            r["warnings"]+=sum(trace["warnings"].values())
    out={}
    for name,r in values.items():
        out[name]=physical_metrics(*[np.concatenate(r[k]) for k in ("actual","ref","valid","width","ref_width")])
        out[name].update(contacts=r["contacts"],warnings=r["warnings"],taper=options[name])
    report=dict(lock=receipt,scope="Exploratory after audit; already-used validation only; no new selection",
                adoption_requires="New fresh validation split, then separate untouched evaluation",
                results=out)
    (OUT/"viseme-physical-exploratory.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    run()
