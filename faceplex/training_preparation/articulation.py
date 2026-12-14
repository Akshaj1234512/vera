"""Variable-projection VOCASET fitting with a bounded temporal jaw trajectory."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import spearmanr
import torch

from ..adaptor.flame import Flame
from ..lip_sync.fit_registered import fit_identity, point_rms_mm, registered_template
from ..lip_sync.vocaset import (BILABIALS, FPS, SOURCE_FPS, clip_path, lip_separation, mouth_region,
                                native_audio, private_dir, sample_at)
from ..lip_sync.vocaset_metrics import acoustic_probe, closed, event_table
from ..speech_features.extract import DATA


ROOT = DATA/"phase10a"
VOCA = DATA/"phase75/vocaset-derived"
ANGLES = np.linspace(0., .32, 33, dtype=np.float32)


class RegisteredFit:
    """Solve all expression coefficients at each bounded jaw angle by ridge regression."""

    def __init__(self, flame, neutral):
        self.flame = flame
        self.neutral = neutral
        self.identity = fit_identity(flame, neutral)
        zero = np.zeros((1, 108), dtype=np.float32)
        self.model_neutral = flame.decode(zero, self.identity)[0]
        self.region = mouth_region(flame)
        self.initial = []
        self.basis = []
        block = np.zeros((101, 108), dtype=np.float32)
        block[1:, :100] = np.eye(100)
        for angle in ANGLES:
            block[:, 103] = angle
            xyz = flame.decode(block, self.identity)
            self.initial.append(xyz[0])
            self.basis.append(((xyz[1:]-xyz[0])*1000).reshape(100, -1).T.copy())
        expression = np.asarray(self.basis[0]).reshape(5023, 3, 100)
        self.oral_basis = np.linalg.norm(expression[self.region].reshape(-1, 100), axis=0)

    def estimate(self, source, lip_weight, temporal_weight, indices=None):
        weights = np.ones((5023, 3), dtype=np.float32)
        weights[self.region] = np.sqrt(lip_weight)
        weights = weights.ravel()
        goal = source - self.neutral + self.model_neutral
        goal[:, self.region] = source[:, self.region]
        indices = np.arange(100) if indices is None else np.asarray(indices)
        solutions, costs, residual = [], [], []
        for origin, basis in zip(self.initial, self.basis):
            response = basis[:, indices] * weights[:, None]
            target = ((goal-origin) * 1000).reshape(len(goal), -1)*weights
            gram = response.T@response
            # Penalize coefficients in millimetre-squared mean residual units.
            ridge = .00018 * len(weights)
            gram.flat[::len(indices)+1] += ridge
            rhs = target@response
            x = cho_solve(cho_factor(gram, check_finite=False), rhs.T, check_finite=False).T
            costs.append((np.einsum("ij,ij->i", target, target)-np.einsum("ij,ij->i", rhs, x))/len(weights))
            residual.append(float(np.abs(x@gram-rhs).max()))
            solutions.append(x)
        data_cost = np.stack(costs, axis=1)
        path = temporal_minimum(data_cost, temporal_weight)
        motion = np.zeros((len(source), 108), dtype=np.float32)
        motion[:, indices] = np.stack(solutions, axis=1)[np.arange(len(path)), path]
        motion[:, 103] = ANGLES[path]
        return motion, dict(normal_equation_max_abs=max(residual), grid_samples=len(ANGLES),
                            temporal_weight=temporal_weight, oral_weight=lip_weight,
                            saturated_frames=int((path == len(ANGLES)-1).sum()))


def temporal_minimum(cost, weight):
    # Exact dynamic program on the discrete jaw grid. .04 rad is a native-frame
    # reference change, not a per-frame hard cap.
    transition = weight*((ANGLES[:, None]-ANGLES[None, :])/.04)**2
    prev, trail = cost[0], []
    for row in cost[1:]:
        score = prev[:, None]+transition
        back = score.argmin(axis=0)
        prev = row+score[back, np.arange(len(back))]
        trail.append(back)
    path = [int(prev.argmin())]
    for back in reversed(trail):
        path.append(int(back[path[-1]]))
    return np.array(path[::-1])


def fit(licensed, work):
    rows = json.loads((licensed/"pilot/selection.json").read_text())
    flame = Flame()
    solvers = {}
    summary = []
    for row in rows:
        begin = perf_counter()
        who, sentence = row["subject"], row["sentence"]
        released = licensed/"extracted"
        if who not in solvers:
            mesh = registered_template(released/"templates"/f"{who}.ply", flame)
            solvers[who] = RegisteredFit(flame, mesh)
        solver = solvers[who]
        source = released/"unposedcleaneddata"/who/sentence
        native = np.stack([registered_template(source/f"{sentence}.{i:06}.ply", flame)
                           for i in range(1, row["frames"]+1)])
        full, normal = solver.estimate(native, lip_weight=8, temporal_weight=.1)
        alternate, probe = solver.estimate(native, lip_weight=4, temporal_weight=0.)
        audio_s, audio = native_audio(released/"audio"/who/f"{sentence}.wav")
        n = min(len(native)*FPS//SOURCE_FPS, len(audio)//640)
        time = np.arange(n)/FPS
        original = sample_at(native, time)
        motion = sample_at(full, time)
        other = sample_at(alternate, time)
        reconstructed = flame.decode(motion, solver.identity)
        base = clip_path(licensed/"pilot", row)/"mouth/fit.npz"
        with np.load(base, allow_pickle=False) as prior:
            prior_lips, prior_mouth = prior["fitted_lips"], prior["mouth_rms"]
        gap60, fitted60 = lip_separation(flame, native), lip_separation(flame, flame.decode(full, solver.identity))
        raw, result = (lip_separation(flame, mesh) for mesh in (original, reconstructed))
        mouth = point_rms_mm(original[:, solver.region], reconstructed[:, solver.region])
        reference_chin = flame.landmarks(original)[:, 8, 1]
        def acceleration(seq):
            return float(np.sqrt(np.mean(np.diff(seq, n=2, axis=0)**2)))
        events, event_details = event_table(row, gap60, raw, result)
        contacts = closed(gap60)
        bins = np.floor((np.arange(len(native))/SOURCE_FPS+.5/FPS)*FPS).astype(int)
        auxiliary = np.zeros(n, dtype=bool)
        auxiliary[bins[contacts & (bins<n)]] = True
        jaw_error = np.abs(motion[:, 103]-other[:, 103])
        summary.append(dict(id=f"{who}_{sentence}", subject=who, split=row["split"], seconds=n/FPS,
                            mouth_rms_mm=float(np.median(mouth)), prior_mouth_rms_mm=float(np.median(prior_mouth)),
                            aperture_error_mm=float(np.median(np.abs(result[:,1,0]-raw[:,1,0]))),
                            prior_aperture_error_mm=float(np.median(np.abs(prior_lips[:,1,0]-raw[:,1,0]))),
                            median_jaw_sensitivity=float(np.median(jaw_error)), jaw_sensitivity_p90=float(np.percentile(jaw_error,90)),
                            jaw_chin_r=float(np.corrcoef(motion[:,103], -reference_chin)[0,1]),
                            native_contact_frames=int(contacts.sum()), fit_native_contact_frames=int((closed(fitted60)&contacts).sum()),
                            native_contact_bins=int(auxiliary.sum()), fit_contact_on_contact_bins=int((closed(result)&auxiliary).sum()),
                            jaw_native_acceleration=acceleration(full[:,103]), alternate_jaw_native_acceleration=acceleration(alternate[:,103]),
                            mouth_motion_acceleration_mm=acceleration(result[:,1,0]),
                            source_mouth_acceleration_mm=acceleration(raw[:,1,0]),
                            event_counts=events, with_audio=acoustic_probe(gap60, row["phones"]),
                            closures=sum(e["type"]=="closure" for e in event_details),
                            openings=sum(e["type"]=="opening" for e in event_details),
                            reconstruction=normal, alternate=probe, elapsed_s=perf_counter()-begin))
        folder = private_dir(work/f"{who}_{sentence}")
        bilabial = np.zeros(n, dtype=bool)
        for phone, a, b in row["phones"]:
            if phone in BILABIALS:
                uncertain = (time>=a-.06)&(time<=b+.04)
                if not np.any(uncertain & closed(raw) & closed(result)):
                    bilabial |= uncertain
        np.savez_compressed(folder/"fit.npz", motion=motion, alt=other, audio=audio[:n*640], identity=solver.identity,
                            original=original, fitted=reconstructed, contact60=auxiliary, uncertain_bilabial=bilabial,
                            raw=raw, fitted_gap=result, region=solver.region, mouth_rms=mouth,
                            oral_basis=solver.oral_basis, time=time)
        print(row["split"], sentence, round(summary[-1]["mouth_rms_mm"],3),
              round(summary[-1]["aperture_error_mm"],3), round(summary[-1]["elapsed_s"],2), flush=True)
    (work/"fits.json").write_text(json.dumps(summary, indent=2)+"\n")


def gate(work):
    rows = json.loads((work/"fits.json").read_text())
    flame = Flame()
    grouped = defaultdict(list)
    for r in rows:
        if r["split"]=="heldout":
            grouped[r["subject"]].append(r)
    stable = np.ones(100, dtype=bool)
    checks = {}
    for subject, bunch in grouped.items():
        def collect(key):
            return np.concatenate([np.load(work/r["id"]/"fit.npz")[key] for r in bunch])
        main, alt = collect("motion"), collect("alt")
        basis = collect("oral_basis").reshape(-1,100)[0]
        rank = np.array([spearmanr(a,b).statistic if a.std()>.001 and b.std()>.001 else 0.
                         for a,b in zip(main[:,:100].T,alt[:,:100].T)])
        stable &= ((rank>=.8) & (main[:,:100].std(0)>=.15) &
                   (np.median(np.abs(main-alt),0)[:100]<=.25) & (basis>=np.median(basis)))
        jaw = np.abs(main[:,103]-alt[:,103])
        raw, fitted = collect("raw"), collect("fitted_gap")
        total = sum(r["openings"] for r in bunch)
        correct = sum(r["event_counts"]["fit"].get("open_hits",0) for r in bunch)
        checks[subject] = dict(median_mouth=float(np.median(collect("mouth_rms"))),
            median_aperture=float(np.median(np.abs(raw[:,1,0]-fitted[:,1,0]))), openings=[correct,total],
            jaw_median=float(np.median(jaw)), jaw_p90=float(np.quantile(jaw,.9)),
            chin_r=float(np.median([r["jaw_chin_r"] for r in bunch])))
    def eligible_geometry(x):
        return x["median_mouth"]<=1.5 and x["median_aperture"]<=1 and x["openings"][1]>0 and x["openings"][0]>=.9*x["openings"][1]
    jaw_valid = all(x["jaw_median"]<=.015 and x["jaw_p90"]<=.035 and x["chin_r"]>=.75 for x in checks.values())
    channels = [int(i) for i in np.flatnonzero(stable)] + ([103] if jaw_valid else [])
    partial = {}
    for subject, bunch in grouped.items():
        error, aperture, openings = [], [], []
        for row in bunch:
            with np.load(work/row["id"]/"fit.npz") as r:
                m = np.zeros_like(r["motion"])
                m[:,channels] = r["motion"][:,channels]
                verts = flame.decode(m, r["identity"])
                error.extend(point_rms_mm(verts[:,r["region"]],r["original"][:,r["region"]]))
                gap = lip_separation(flame, verts)[:,1,0]
                ref = r["raw"][:,1,0]
                aperture.extend(np.abs(gap-ref))
                openings.extend(gap[ref>=3]>=3)
        partial[subject] = dict(median_mouth=float(np.median(error)), median_aperture=float(np.median(aperture)),
                                openings=[int(sum(openings)),len(openings)])
    passed = bool(channels) and all(eligible_geometry(x) for x in (*checks.values(),*partial.values()))
    approved = channels if passed else []
    result = dict(heldout=checks, partial_reconstruction=partial, stable_expression_candidates=np.flatnonzero(stable).tolist(),
                  jaw_identifiability_pass=jaw_valid, approved=approved, complete_exact_contact_approved=False)
    for row in rows:
        with np.load(work/row["id"]/"fit.npz") as z:
            keep = np.zeros_like(z["motion"], dtype=bool)
            eligible = (row["split"]=="calibration") & ~z["uncertain_bilabial"] & (z["mouth_rms"]<=1.5)
            for c in approved:
                keep[:,c] = eligible & (np.abs(z["motion"][:,c]-z["alt"][:,c]) <= (.02 if c==103 else .35))
            np.save(work/row["id"]/"motion_valid.npy", keep)
    (work/"gate.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("fit","gate"))
    p.add_argument("--licensed", type=Path, default=VOCA)
    p.add_argument("--out", type=Path, default=ROOT/"vocaset")
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.action=="fit":
        fit(a.licensed, private_dir(a.out))
    else:
        gate(private_dir(a.out))
