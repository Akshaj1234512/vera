"""Locked final comparison on fresh audit and unseen dialogue, no calibration."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from faceplex.adaptor.flame import Flame
from faceplex.adaptor.lip_bottleneck import Geometry
from faceplex.adaptor.physical import PhysicalAdaptor
from faceplex.adaptor.render_flame import record as record_flame
from faceplex.adaptor.render_lip_bottleneck import set_pose
from faceplex.adaptor.render_lip_review import mouth_camera
from faceplex.adaptor.verify_media import probe, decode_audio
from faceplex.adaptor.render_pair import ffmpeg
from faceplex.lip_sync.fit_registered import registered_template
from faceplex.lip_sync.vocaset import sample_at, forced_phones
from faceplex.real_motion.verify_source import correlate
from faceplex.refinement.acoustics import XLSR
from faceplex.refinement.geometry import Mouth, audio_features
from faceplex.refinement.articulation import context
from faceplex.simulator.motion import Motion, load_head
from faceplex.simulator.playback import record
from faceplex.synthetic.review import wav_file
from .mouth_repair import OUT, ROOT, load_v3, load_repair, repair, gaps
from .viseme_data import SOURCE
from .viseme_model import WEIGHTS, load_temporal, read_tracks, evaluate, features, infer
from .viseme_physical import PHYSICAL_CFG, physical_trace, measure_tracks, poses_for

SIZE=640
MODES=("v3","previous","temporal")
NAMES=("Original V3","Previous repair","Temporal repair")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def lock():
    model,cfg=load_temporal()
    physical=json.loads(PHYSICAL_CFG.read_text())
    receipt=dict(model_sha256=digest(WEIGHTS),physical_config_sha256=digest(PHYSICAL_CFG),
                 model_config=cfg,physical_config=physical["config"])
    p=OUT/"viseme-lock.json"
    if p.exists():
        assert json.loads(p.read_text())==receipt,"Selected model/config changed after lock"
    else:
        p.write_text(json.dumps(receipt,indent=2)+"\n")
    return model,cfg,physical["config"],receipt


def evaluate_locked():
    path=OUT/"viseme-locked-evaluation.json"
    if path.exists():
        raise RuntimeError("Locked test/audit already evaluated")
    model,cfg,physical,receipt=lock()
    geo,v3=Mouth(),load_v3()
    prev=load_repair()
    result={"lock":receipt}
    for split in ("audit","test"):
        tracks=read_tracks(split,geo,v3)
        result[split]=dict(clips=len(tracks),previously_used_test=(split=="test"),
             note=("Fresh utterances of two previously used test speakers" if split=="audit" else
                   "Previously used VOCASET test, evaluated once after locking"),
             flame=dict(v3=evaluate(geo,None,tracks,{},mode="v3",v3=v3),
                        previous=evaluate(geo,None,tracks,{},mode="previous",v3=v3,previous=prev),
                        temporal=evaluate(geo,model,tracks,cfg)),
             kian=measure_tracks(tracks,model,cfg,{"locked":physical}))
        print(split,result[split],flush=True)
    path.write_text(json.dumps(result,indent=2)+"\n")


def describe(gap,own,peer):
    return dict(own_median=float(np.median(gap[own])) if own.any() else None,
                own_open_rate=float((gap[own]>=3.).mean()) if own.any() else None,
                peer_median=float(np.median(gap[peer])) if peer.any() else None,
                peer_open_rate=float((gap[peer]>=3.).mean()) if peer.any() else None,
                p95=float(np.percentile(gap,95)),maximum=float(gap.max()))


def compute(r,model,cfg,physical,geo,v3,previous,flame,rig,adaptor,geom):
    poses=poses_for(geo,model,cfg,v3,previous,r)
    data={}
    for mode in MODES:
        pose=poses[mode]
        motion=Mouth.motion(pose).numpy()
        source=gaps(geo,pose).numpy()
        option=physical if mode=="temporal" else {"strength":0.,"tau":0.}
        commands,trace,rim,width=physical_trace(rig,geom,adaptor,motion,option,source=source)
        data[mode]=dict(motion=motion,pose=pose.numpy(),flame_gap=source,commands=commands,
                       actual=trace["q"],physical_gap=rim,width=width,
                       contacts=trace["contact_frames"],warnings=trace["warnings"])
    return data


def render_comparison(name,audio,data,flame,rig,reference=None):
    n=len(audio)//640
    out=OUT/(name+".mp4")
    with TemporaryDirectory(dir=OUT) as scratch:
        temp=Path(scratch)
        meshes=[]; titles=[]
        if reference is not None:
            ref=temp/"native.npz"
            np.savez(ref,vertices=reference,faces=flame.faces,fps=25)
            meshes.append(ref);titles.append("Native registered capture")
        for mode,title in zip(MODES,NAMES):
            path=temp/(mode+".npz")
            np.savez(path,vertices=flame.decode(data[mode]["motion"]),faces=flame.faces,fps=25)
            meshes.append(path);titles.append(title+" FLAME")
        fl=temp/"flame.mp4"; ki=temp/"kian.mp4"
        record_flame(meshes,fl,SIZE,mouth_closeup=True)
        record(rig,[Motion(data[m]["actual"],25) for m in MODES],ki,25,SIZE,None,
               camera_setup=mouth_camera,advance_pose=set_pose)
        def label(names):
            return ",".join(f"drawtext=text='{s}':x={SIZE*i+14}:y=12:fontsize=26:"
                            "fontcolor=white:box=1:boxcolor=black@0.72" for i,s in enumerate(names))
        wav=temp/"audio.wav"
        wav_file(wav,audio)
        top=label(titles)
        bottom=label([s+" Kian physics" for s in NAMES])
        if reference is not None:
            bottom+=f",pad={4*SIZE}:{SIZE}:{SIZE}:0"
        filters=f"[0:v]{top}[f];[1:v]{bottom}[k];[f][k]vstack=inputs=2[v]"
        ffmpeg("-filter_complex_threads",2,"-i",fl,"-i",ki,"-i",wav,
               "-filter_complex",filters,"-map","[v]","-map","2:a","-c:v","libx264",
               "-pix_fmt","yuv420p","-preset","fast","-crf",18,"-threads",4,
               "-c:a","aac","-b:a","128k","-t",str(n/25),"-movflags","+faststart",out)
    subprocess.run(["ffmpeg","-nostdin","-v","error","-xerror","-i",out,"-f","null","-"],check=True)
    receipt=probe(out,n,25,1)
    decoded=decode_audio(out,1)[:,0]
    valid=range(4000,len(audio)-4800,640)
    i=max(valid,key=lambda k:np.mean(audio[k:k+3200]**2))
    offset,r=correlate(audio[i:i+3200],decoded[i-96:i+3296])
    receipt.update(panel_size=SIZE,audio_offset_samples=offset-96,audio_correlation=r)
    if abs(offset-96)>1 or r<.96:
        raise RuntimeError("Unexpected audio mux delay")
    return receipt


def approximate_phone_report(row,data):
    """Optional transcript-forced alignment diagnostic; never used for selection."""
    try:
        r=row["row"]
        text=(SOURCE/"sentencestext"/(r["subject"]+".txt")).read_text().splitlines()[int(r["sentence"][-2:])-1]
        phones=forced_phones(row["audio"].numpy(),text)
    except (ImportError,RuntimeError,ValueError):
        return {"available":False}
    if not phones:
        return {"available":False}
    ref=row["native"][:,1].numpy()
    valid=row["valid"].numpy()
    t=np.arange(len(ref))/25
    out={m:dict(bilabial_observed_closures=0,flame_closure_hits=0,kian_closure_hits=0,
                vowel_observed_openings=0,flame_open_hits=0,kian_open_hits=0) for m in MODES}
    for phone,a,b in phones:
        mask=(t>=a)&(t<b)&valid
        if not mask.any():
            continue
        if phone in ("M","B","P") and ref[mask].min()<=1.5:
            for m in MODES:
                o=out[m];o["bilabial_observed_closures"]+=1
                o["flame_closure_hits"]+=int(data[m]["flame_gap"][mask,1].min()<=1.5)
                o["kian_closure_hits"]+=int(data[m]["physical_gap"][mask,1].min()<=1.5)
        if phone in ("AA","AE","AH","AO","AW","AY","EH","ER","EY","IH","IY","OW","OY","UH","UW") and ref[mask].max()>=3.:
            for m in MODES:
                o=out[m];o["vowel_observed_openings"]+=1
                o["flame_open_hits"]+=int(data[m]["flame_gap"][mask,1].max()>=3.)
                o["kian_open_hits"]+=int(data[m]["physical_gap"][mask,1].max()>=3.)
    return dict(available=True,method="Transcript-constrained Pocketsphinx, approximate and not annotated ground truth",scores=out)


def visuals():
    model,cfg,physical,receipt=lock()
    geo,v3=Mouth(),load_v3()
    previous=load_repair()
    flame,rig=Flame(),load_head()
    adaptor=PhysicalAdaptor(flame,rig)
    geom=Geometry(rig,adaptor.robot_ids[[*range(8),24]])
    audit=read_tracks("audit",geo,v3)
    # Choose the longest clip by frame count only, independent of scores.
    hold=max(audit,key=lambda r:len(r["audio"]))
    data=compute(hold,model,cfg,physical,geo,v3,previous,flame,rig,adaptor,geom)
    row=hold["row"]; n=len(hold["x"])
    raw=np.stack([registered_template(p,flame) for p in sorted((SOURCE/"unposedcleaneddata"/
                  row["subject"]/row["sentence"]).glob("*.ply"))])
    reference=sample_at(raw,np.arange(n)/25)
    report=dict(lock=receipt,holdout_id=row["id"],holdout_note="Fresh audit utterance, old test speaker",
                holdout_media=render_comparison("viseme-holdout-fullres",hold["audio"].numpy(),data,flame,rig,reference))
    report["holdout_phone_diagnostic"]=approximate_phone_report(hold,data)
    np.savez_compressed(OUT/"viseme-holdout-trajectories.npz",
                        reference=hold["native"].numpy(),valid=hold["valid"].numpy(),
                        audio=hold["audio"].numpy(),
                        **{m+"_"+k:v for m,d in data.items() for k,v in d.items() if isinstance(v,np.ndarray)})
    with np.load(ROOT/"unseen-review-input/audio.npz") as f:
        audio,peer=f["audio"]
    ssl=XLSR(torch.device("cpu"))(audio)
    with torch.no_grad():
        x,prior,gate,gain=features(audio,ssl,v3)
    r=dict(audio=torch.from_numpy(audio),ssl=ssl,x=x,prior=prior,gate=gate)
    unseen=compute(r,model,cfg,physical,geo,v3,previous,flame,rig,adaptor,geom)
    rms=np.sqrt(np.mean(audio.reshape(-1,640)**2,axis=1))
    prms=np.sqrt(np.mean(peer.reshape(-1,640)**2,axis=1))
    own=rms>.008; peer_only=(rms<.001)&(prms>.008)
    report["unseen"]=dict(frames=len(rms),own_frames=int(own.sum()),peer_only_frames=int(peer_only.sum()),gain=gain)
    for m,d in unseen.items():
        report["unseen"][m]=dict(flame=describe(d["flame_gap"][:,1],own,peer_only),
                    kian=describe(d["physical_gap"][:,1],own,peer_only),contact_frames=d["contacts"],
                    warnings=d["warnings"],width_p05_p95=np.percentile(d["width"][own],[5,95]).tolist())
    report["unseen_media"]=render_comparison("viseme-unseen-fullres",audio,unseen,flame,rig)
    np.savez_compressed(OUT/"viseme-unseen-trajectories.npz",audio=audio,peer=peer,
                        **{m+"_"+k:v for m,d in unseen.items() for k,v in d.items() if isinstance(v,np.ndarray)})
    (OUT/"viseme-review.json").write_text(json.dumps(report,indent=2)+"\n")
    print("LOCKED VISUALS",report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("evaluate","visuals"))
    a=p.parse_args()
    torch.set_num_threads(2)
    evaluate_locked() if a.stage=="evaluate" else visuals()
