"""Validate a constrained coefficient set on unseen VOCASET utterances."""

import argparse
import json

import numpy as np
from scipy.stats import spearmanr

from .articulation import ROOT, VOCA, RegisteredFit
from ..adaptor.flame import Flame
from ..lip_sync.fit_registered import point_rms_mm, registered_template
from ..lip_sync.vocaset import FPS, lip_separation, private_dir, sample_at
from ..lip_sync.vocaset_metrics import closed, event_table


def refit(licensed, work):
    rows = json.loads((licensed/"pilot/selection.json").read_text())
    base = work.parent/"vocaset"
    calibration = [row for row in rows if row["split"] == "calibration"]
    main, alt, basis = [], [], None
    for row in calibration:
        with np.load(base/f'{row["subject"]}_{row["sentence"]}'/"fit.npz") as z:
            main.append(z["motion"][:,:100])
            alt.append(z["alt"][:,:100])
            basis = z["oral_basis"]
    main, alt = np.concatenate(main), np.concatenate(alt)
    rank = np.array([spearmanr(a,b).statistic if a.std()>.001 and b.std()>.001 else 0.
                     for a,b in zip(main.T, alt.T)])
    indices = np.flatnonzero((rank>=.8)&(main.std(0)>=.15)&(np.median(np.abs(main-alt),0)<=.25)&(basis>=np.median(basis)))
    if not len(indices):
        raise ValueError("The calibration set yielded no stable oral directions")
    (work/"frozen-channels.json").write_text(json.dumps(indices.tolist())+"\n")
    flame = Flame()
    solvers, outcomes = {}, []
    for row in rows:
        subject, sentence = row["subject"], row["sentence"]
        extracted = licensed/"extracted"
        if subject not in solvers:
            neutral = registered_template(extracted/"templates"/f"{subject}.ply", flame)
            solvers[subject] = RegisteredFit(flame, neutral)
        solver = solvers[subject]
        meshes = extracted/"unposedcleaneddata"/subject/sentence
        native = np.stack([registered_template(meshes/f"{sentence}.{i:06}.ply", flame)
                           for i in range(1, row["frames"]+1)])
        m1, _ = solver.estimate(native, 8, .1, indices)
        m2, _ = solver.estimate(native, 4, 0., indices)
        key = f"{subject}_{sentence}"
        with np.load(base/key/"fit.npz") as z:
            time, original, audio, uncertain, contact = (z[k] for k in
                  ("time","original","audio","uncertain_bilabial","contact60"))
        motion, alt = sample_at(m1,time), sample_at(m2,time)
        geometry = flame.decode(motion, solver.identity)
        source_gap, fit_gap = lip_separation(flame,original),lip_separation(flame,geometry)
        native_gap = lip_separation(flame,native)
        bounds, ev = event_table(row,native_gap,source_gap,fit_gap)
        jaw_scan = -flame.landmarks(original)[:,8,1]
        mouth = point_rms_mm(original[:,solver.region],geometry[:,solver.region])
        aperture = np.abs(source_gap[:,1,0]-fit_gap[:,1,0])
        folder = private_dir(work/key)
        np.savez_compressed(folder/"fit.npz", motion=motion, alt=alt, audio=audio, original=original, fitted=geometry,
                            identity=solver.identity, time=time, lip_source=source_gap, lip_fit=fit_gap, mouth_rms=mouth)
        eligible = (mouth<=1.5)&(aperture<=1)&~uncertain
        mask = np.zeros_like(motion,dtype=bool)
        for k in [*indices,103]:
            mask[:,k] = eligible & (np.abs(motion[:,k]-alt[:,k])<=(.02 if k==103 else .35))
        outcomes.append(dict(subject=subject, clip=key, split=row["split"], frames=len(time),
                             median_mouth=float(np.median(mouth)), median_aperture=float(np.median(aperture)),
                             eligible_frames=int(eligible.sum()), openings=sum(e["type"]=="opening" for e in ev),
                             opening_hits=bounds["fit"].get("open_hits",0),
                             closures=sum(e["type"]=="closure" for e in ev), closure_hits=bounds["fit"].get("closure_hits",0),
                             native_contact_bins=int(contact.sum()),  fitted_contacts_in_bins=int((contact&closed(fit_gap)).sum()),
                             jaw_chin=float(np.corrcoef(jaw_scan,motion[:,103])[0,1]),
                             jaw_p90=float(np.quantile(np.abs(motion[:,103]-alt[:,103]),.9))))
        np.save(folder/"candidate_valid.npy",mask)
        print(outcomes[-1], flush=True)
    subjects = []
    for who in sorted({r["subject"] for r in outcomes if r["split"]=="heldout"}):
        clips = [r for r in outcomes if r["subject"]==who]
        main, alt, tracking, aperture = [], [], [], []
        for c in clips:
            with np.load(work/c["clip"]/"fit.npz") as fit:
                main.append(fit["motion"])
                alt.append(fit["alt"])
                tracking.extend(fit["mouth_rms"])
                aperture.extend(np.abs(fit["lip_source"][:,1,0]-fit["lip_fit"][:,1,0]))
        x,y = np.concatenate(main),np.concatenate(alt)
        # Rejected directions cannot silently appear at inference via compensating fits.
        stable = [int(k) for k in indices if x[:,k].std()>=.15
                  and spearmanr(x[:,k],y[:,k]).statistic>=.8 and np.median(np.abs(x[:,k]-y[:,k]))<=.25]
        total = sum(c["openings"] for c in clips)
        hits = sum(c["opening_hits"] for c in clips)
        subjects.append(dict(subject=who, mouth=float(np.median(tracking)), aperture=float(np.median(aperture)),
                             openings=[hits,total], stable=stable, jaw_median=float(np.median(np.abs(x[:,103]-y[:,103]))),
                             jaw_p90=float(np.quantile(np.abs(x[:,103]-y[:,103]),.9)),
                             chin=float(np.median([c["jaw_chin"] for c in clips]))))
    geometry = all(s["mouth"]<=1.5 and s["aperture"]<=1 and s["openings"][1]>0
                   and s["openings"][0]>=.9*s["openings"][1] for s in subjects)
    expression = [int(k) for k in indices if all(k in s["stable"] for s in subjects)]
    independent_jaw = all(s["jaw_median"]<=.015 and s["jaw_p90"]<=.035 and s["chin"]>=.75 for s in subjects)
    # The geometry verified here uses the complete frozen set plus jaw.
    # If any channel fails, verify the actually retained geometry again.
    if geometry and independent_jaw and len(expression)==len(indices):
        approved = expression+[103]
    else:
        approved = []
    for row in outcomes:
        target = work/row["clip"]
        provisional = np.load(target/"candidate_valid.npy")
        mask = np.zeros_like(provisional)
        if row["split"]=="calibration":
            mask[:,approved] = provisional[:,approved]
        np.save(target/"motion_valid.npy",mask)
    result = dict(frozen=indices.tolist(), stable=expression, jaw_pass=independent_jaw, geometry_pass=geometry,
                  approved=approved, subjects=subjects, clips=outcomes)
    (work/"gate.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(dict(result,clips=len(outcomes))),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--licensed",default=VOCA,type=type(VOCA))
    p.add_argument("--out",default=ROOT/"vocaset-refit",type=type(ROOT))
    a=p.parse_args()
    import torch
    torch.set_num_threads(2)
    refit(a.licensed,private_dir(a.out))
