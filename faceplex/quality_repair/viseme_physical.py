"""Isolated bounded retarget correction, preserving the stock rig and adaptor."""
import json

import numpy as np
from scipy.optimize import lsq_linear
import torch

from faceplex.adaptor.flame import Flame
from faceplex.adaptor.lip_bottleneck import Geometry, replay
from faceplex.adaptor.lip_geometry import CENTRAL
from faceplex.adaptor.physical import PhysicalAdaptor
from faceplex.refinement.geometry import Mouth
from faceplex.refinement.articulation import context
from faceplex.refinement.geometry import audio_features
from faceplex.simulator.motion import load_head
from .mouth_repair import OUT, load_v3, load_repair, repair, gaps
from .viseme_model import load_temporal, infer, read_tracks


PHYSICAL_CFG=OUT/"viseme-physical-config.json"
STEPS=np.r_[.05,np.full(6,.002)]


def bounded_correction(geom, commands, goals, strength=1., tau=0., close_strength=0., preview=0,
                       offset=0.):
    """Track all three inner rim apertures; penalize changes to outer shape.

    A separate close-strength controls correction below 2mm target aperture.
    The correction changes only the jaw and six lip slides, with hard limits.
    """
    output=commands.copy()
    ids=geom.controls
    low,high=geom.model.actuator_ctrlrange[ids].T
    goals=np.maximum(goals-offset,.05)
    for i,(q,goal) in enumerate(zip(commands,goals)):
        effective=close_strength if goal[1]<2. else strength
        if effective==0:
            continue
        rim,outer=geom.evaluate(q)
        gap=rim[CENTRAL,2]
        err=(goal-gap)*effective
        if np.max(np.abs(err))<.25:
            continue
        dr=[]; do=[]
        for j,delta in zip(ids,STEPS):
            d=delta*.1 if q[j]+delta*.1<=geom.model.actuator_ctrlrange[j,1] else -delta*.1
            p=q.copy(); p[j]+=d
            rr,oo=geom.evaluate(p)
            dr.append((rr-rim)*(delta/d)); do.append((oo-outer)*(delta/d))
        dr=np.asarray(dr); do=np.asarray(do)
        design=np.vstack((dr[:,CENTRAL,2].T,.25*dr[:,CENTRAL,0].T,
                          .18*do[:,:8].reshape(7,-1).T,.35*np.eye(7)))
        rhs=np.r_[err,np.zeros(3+24+7)]
        lower=np.maximum((low-q[ids])/STEPS,-1.)
        upper=np.minimum((high-q[ids])/STEPS,1.)
        if np.any(lower>=upper):
            continue
        fitted=lsq_linear(design,rhs,bounds=(lower,upper),method="bvls")
        if not fitted.success:
            continue
        candidate=q.copy(); candidate[ids]+=fitted.x*STEPS
        check,_=geom.evaluate(candidate)
        if (np.any(check[:,2]<np.minimum(rim[:,2],-.5)-.1) or
            np.mean(np.abs(check[CENTRAL,2]-goal))>np.mean(np.abs(gap-goal))):
            continue
        output[i]=candidate
    if tau:
        j=ids[0]
        diff=np.diff(output[:,j],prepend=output[0,j])*25.
        output[:,j]+=np.clip(tau*diff,-.025,.025)
        output[:,j]=np.clip(output[:,j],low[0],high[0])
    if preview:
        # Offline actuator preview offsets the measured servo delay; advance
        # oral controls only, keep the audio and the head/gaze clock intact.
        ix=np.minimum(np.arange(len(output))+preview,len(output)-1)
        output[:,ids]=output[ix[:,None],ids]
    return output


def physical_metrics(actual,ref,valid,width,ref_width):
    p=actual[valid]; y=ref[valid]
    opened=y>=3.; near=y<=1.5; op=p>=3.
    w=width[valid]; rw=ref_width[valid]
    return dict(mae_mm=float(np.mean(np.abs(p-y))),
                opening_recall=float(np.mean(op[opened])),
                false_open_rate=float(np.mean(op[near])),
                closure_recall=float(np.mean(p[near]<=1.5)),
                open_hits=int(np.sum(op&opened)),open_count=int(opened.sum()),
                false_open_hits=int(np.sum(op&near)),near_count=int(near.sum()),
                predicted_open_rate=float(op.mean()),
                overlap_rate=float(np.mean(p<-.5)),
                width_mae_mm=float(np.mean(np.abs(w-rw))),
                width_r=float(np.corrcoef(w,rw)[0,1]) if np.std(w)>1e-6 and np.std(rw)>1e-6 else 0.)


def physical_trace(rig,geom,adaptor,motion,cfg,commands=None,source=None):
    q=adaptor.adapt(motion) if commands is None else commands
    if source is None:
        from faceplex.adaptor.lip_geometry import flame_lip_gap
        source=1000*flame_lip_gap(adaptor.flame.landmarks(adaptor.flame.decode(motion,global_pose=False)))
    goals=np.maximum(source,0.)*adaptor.scale
    q=bounded_correction(geom,q,goals,**cfg)
    trace=replay(rig,geom,q)
    rim=trace["rim"][:,CENTRAL,2]
    # Width from Kian's two outer corner correspondences (indices 6,7).
    outer=np.stack([geom.evaluate(p)[1] for p in trace["q"]])
    width=np.linalg.norm(outer[:,6]-outer[:,7],axis=-1)
    return q,trace,rim,width


def poses_for(geo,model,cfg,v3,previous,row):
    with torch.inference_mode():
        base=v3(context(audio_features(row["audio"]),row["ssl"]))
        pm,pl,pc=previous
        old,_,_=repair(geo,v3,pm,row["audio"],row["ssl"],pl,pc)
        new=infer(model,geo,row["x"],row["prior"],row["gate"],cfg)
    return {"v3":base,"previous":old,"temporal":new}


def measure_tracks(tracks,model,cfg,physical_cfgs,*,modes=("v3","previous","temporal")):
    geo,v3=Mouth(),load_v3()
    previous=load_repair()
    flame,rig=Flame(),load_head()
    adaptor=PhysicalAdaptor(flame,rig)
    geom=Geometry(rig,adaptor.robot_ids[[*range(8),24]])
    neutral=geom.evaluate(rig.model.key_ctrl[0])[1]
    neutral_width=np.linalg.norm(neutral[6]-neutral[7])
    flneutral=geo.landmarks(geo.vertices(torch.zeros(1,300),torch.zeros(1,101)))[0]*1000
    flwidth=float(torch.linalg.vector_norm(flneutral[9]-flneutral[15]))
    result={}
    for row in tracks:
        poses=poses_for(geo,model,cfg,v3,previous,row)
        target=row["target"]
        reference=row["native"][:,1].numpy()*adaptor.scale
        target_width=(torch.linalg.vector_norm(target[:,9]-target[:,15],dim=-1).numpy()-flwidth)*adaptor.scale+neutral_width
        mask=row["valid"].numpy()
        for mode in modes:
            pose=poses[mode]
            motion=Mouth.motion(pose).numpy()
            source=gaps(geo,pose).numpy()
            q=adaptor.adapt(motion)
            options=physical_cfgs if mode=="temporal" else {"stock":{"strength":0.,"tau":0.}}
            for name,option in options.items():
                _,trace,rim,width=physical_trace(rig,geom,adaptor,motion,option,q,source)
                key=mode+"-"+name
                rec=result.setdefault(key,dict(actual=[],ref=[],valid=[],width=[],ref_width=[],contact_frames=0,warnings=0,release_hits=0,release_count=0))
                rec["actual"].append(rim[:,1]); rec["ref"].append(reference); rec["valid"].append(mask)
                rec["width"].append(width); rec["ref_width"].append(target_width)
                rec["contact_frames"]+=trace["contact_frames"]; rec["warnings"]+=sum(trace["warnings"].values())
                for i in range(len(reference)-3):
                    if mask[i:i+4].all() and reference[i]<=1.5 and reference[i+1]>1.5 and reference[i+1:i+4].max()>=3.:
                        rec["release_count"]+=1
                        rec["release_hits"]+=int(rim[i,1]<=1.5 and rim[i+1:i+4,1].max()>=3.)
    out={}
    for key,r in result.items():
        out[key]=physical_metrics(*[np.concatenate(r[k]) for k in ("actual","ref","valid","width","ref_width")])
        out[key].update({k:r[k] for k in ("contact_frames","warnings","release_hits","release_count")})
    return out


def calibrate():
    torch.set_num_threads(2)
    geo,v3=Mouth(),load_v3()
    model,cfg=load_temporal()
    val=read_tracks("val",geo,v3)
    opts={"stock":{"strength":0.,"tau":0.},
          "rim-half-lead":{"strength":.5,"tau":.035},
          "closed-rim-lead":{"strength":1.,"tau":.06,"close_strength":1.},
          "closed-rim-preview":{"strength":1.,"tau":.035,"close_strength":1.,"preview":1},
          "closed-rim-preview2":{"strength":1.,"tau":.0,"close_strength":1.,"preview":2}}
    for offset in (1.,2.,3.):
        for preview in (0,1,2):
            opts[f"conservative-{offset:g}-preview{preview}"]=dict(strength=1.,close_strength=1.,
                tau=.06 if preview==0 else .025 if preview==1 else 0.,preview=preview,offset=offset)
    result=measure_tracks(val,model,cfg,opts)
    stock=result["temporal-stock"]
    safe=[k for k in opts if result["temporal-"+k]["contact_frames"]==0
              and result["temporal-"+k]["warnings"]==0]
    eligible=[k for k in safe if result["temporal-"+k]["false_open_rate"]<=.10
              and result["temporal-"+k]["opening_recall"]>=.45]
    def rank(name):
        m=result["temporal-"+name]
        return (m["mae_mm"]+10*m["false_open_rate"]+2*(1-m["opening_recall"])+
                1.5*(1-m["closure_recall"])+1*(1-m["release_hits"]/max(1,m["release_count"]))+
                .3*m["width_mae_mm"])
    best=min(eligible,key=rank) if eligible else min(safe,key=rank) if safe else "stock"
    report=dict(selected=best,config=opts[best],options=result,clips=len(val),
                false_open_budget_met=best in eligible,
                reference="native metric aperture scaled by FLAME-to-Kian interocular ratio")
    PHYSICAL_CFG.write_text(json.dumps(report,indent=2)+"\n")
    print("PHYSICAL VALIDATION",report,flush=True)


if __name__=="__main__":
    calibrate()
