"""Evaluate causal routing, event timing and matched motion rollouts."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .data import ROOT, coverage_counts, load_tracks
from .model import UNKNOWN, plans, route
from .train import load_v2
from ..motion_generator.data import crossfade, normalize
from ..motion_generator.evaluate import metrics, sync
from ..motion_generator.model import rollout
from ..motion_generator.train import ROOT as V1_ROOT, load
from ..semreact.gestures import TAGS


def confusion(target, pred, size, keep=None):
    if keep is not None:
        target, pred = target[keep], pred[keep]
    return np.bincount(target*size+pred, minlength=size*size).reshape(size, size)


def runs(labels):
    edges = np.r_[0, np.flatnonzero(np.diff(labels))+1, len(labels)]
    return [(int(labels[a]), int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])
            if 0 < labels[a] < UNKNOWN]


def compare_events(truth, predicted):
    observed = runs(truth)
    proposals = runs(np.where(truth == UNKNOWN, UNKNOWN, predicted))
    unmatched = set(range(len(proposals)))
    matches = []
    missed, false = np.zeros(4, dtype=int), np.zeros(4, dtype=int)
    for klass, began, ended in observed:
        candidates = []
        for i in sorted(unmatched):
            reaction, a, b = proposals[i]
            overlap = min(ended, b) - max(began, a)
            if reaction == klass and overlap > 0:
                candidates.append((overlap, -abs(a-began), i))
        if not candidates:
            missed[klass] += 1
            continue
        i = max(candidates)[-1]
        unmatched.remove(i)
        _, a, b = proposals[i]
        matches.append(dict(klass=klass, onset_error_ms=(a-began)*40, end_error_ms=(b-ended)*40))
    for i in unmatched:
        false[proposals[i][0]] += 1
    return dict(missed=missed.tolist(), false=false.tolist(), matches=matches)


def summarized(cm):
    n = cm.sum(1)
    p = cm.sum(0)
    rows = []
    for i in range(len(cm)):
        rows.append(dict(support=int(n[i]), predicted=int(p[i]), recall=float(cm[i, i]/n[i]) if n[i] else None,
                         precision=float(cm[i, i]/p[i]) if p[i] else None))
    recalls = [r["recall"] for r in rows if r["recall"] is not None]
    return dict(matrix=cm.tolist(), accuracy=float(cm.trace()/cm.sum()) if cm.sum() else None,
                per_class=rows, macro_recall=float(np.mean(recalls)) if recalls else None)


def router_stats(rows):
    raw = sum(r["raw"] for r in rows)
    confirmed = sum(r["confirmed"] for r in rows)
    state = sum(r["state"] for r in rows)
    separate = {key: summarized(sum(r[key] for r in rows)) for key in ("speaking", "listening")}
    missed = np.sum([r["events"]["missed"] for r in rows], axis=0).tolist()
    false = np.sum([r["events"]["false"] for r in rows], axis=0).tolist()
    events = [e for r in rows for e in r["events"]["matches"]]
    return dict(raw=summarized(raw), confirmed=summarized(confirmed), state=summarized(state),
                idle_false_reaction_frames=int(confirmed[0, 1:].sum()), idle_reference_frames=int(confirmed[0].sum()),
                raw_switches=sum(r["raw_switches"] for r in rows), confirmed_switches=sum(r["confirmed_switches"] for r in rows),
                speaking_reactions=separate["speaking"], listening_reactions=separate["listening"],
                events=dict(matches=events, missed_by_class=missed, false_by_class=false,
                            onset_median_error_ms=float(np.median([e["onset_error_ms"] for e in events])) if events else None,
                            onset_median_abs_error_ms=float(np.median([abs(e["onset_error_ms"]) for e in events])) if events else None,
                            end_median_abs_error_ms=float(np.median([abs(e["end_error_ms"]) for e in events])) if events else None))


def conditional_type_stats(paths):
    """Paper-style diagnostic with reaction presence supplied and idle excluded."""
    matrix = np.zeros((3, 3), dtype=int)
    for path in paths:
        with np.load(path, allow_pickle=False) as cache:
            truth = cache["recorded"][:, 0]
            valid = (truth > 0) & (truth < UNKNOWN)
            predicted = cache["reaction_prob"][:, 1:].argmax(axis=1).repeat(2)
            matrix += confusion(truth-1, predicted, 3, valid)
    return summarized(matrix)


def motion_for(model, track, stats, references, ticks, device, seed=1234):
    frames = plans(ticks)
    labels = frames[:, :2].flatten(0, 1)
    style = crossfade(labels.cpu(), (references-stats["mean"])/stats["std"])
    args = (track.speech, labels, track.persona, style, -stats["mean"]/stats["std"], stats["enabled"])
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        pred = rollout(model, *(x.to(device) for x in args), seed=seed, control_windows=frames.to(device))
    pred = pred.cpu()*stats["std"] + stats["mean"]
    if not pred.isfinite().all() or pred[:, ~stats["enabled"]].any():
        raise ValueError("Rollout violated the Phase 8 output mask")
    return pred


def continuity(pose, switches):
    head = pose[:, 100:103].numpy()
    step = np.linalg.norm(np.diff(head, axis=0), axis=-1)*180/np.pi
    near = np.zeros(len(step), dtype=bool)
    for f in switches:
        near[max(0, f-2):f+2] = True

    def rms(x):
        return float(np.sqrt(np.mean(x*x))) if len(x) else None

    return dict(head_step_p95_deg=float(np.percentile(step, 95)), head_step_rms_deg=rms(step),
                switch_neighborhood_step_rms_deg=rms(step[near]),
                away_from_switch_step_rms_deg=rms(step[~near]),
                head_acceleration_rms_rad_s2=rms(np.diff(head, n=2, axis=0)*625))


def assess(out, coverage, device):
    v2, router, payload = load_v2(out/"VERA-FacePlex-V2.pt", device)
    v1, _ = load(V1_ROOT/"VERA-FacePlex-V1.pt", device)
    tracks, _, _ = load_tracks(coverage)
    trained = set(payload["train_dialogues"])
    if any(track.session in trained and track.split != "train" for track in tracks):
        raise ValueError("A held-out dialogue appears in the V2 training checkpoint")
    references, stats = payload["references"], payload["stats"]
    normalize(tracks, references, stats)
    archive = out/"tracks"
    archive.mkdir(exist_ok=True)
    samples, performance, timing = [], defaultdict(list), defaultdict(list)
    for track in (t for t in tracks if t.source == "semreact" and t.name.endswith("/0")):
        sync(device)
        start = perf_counter()
        ticks, r_prob, s_prob = route(router, v2.speech, track.speech.to(device))
        sync(device)
        timing["router"].append((perf_counter()-start, len(ticks)))
        raw = r_prob.argmax(-1).repeat_interleave(2).cpu().numpy()
        accepted = ticks[:, 0].repeat_interleave(2).cpu().numpy()
        state = ticks[:, 1].repeat_interleave(2).cpu().numpy()
        truth = track.labels[:, 0].numpy()
        recorded_state = track.labels[:, 1].numpy()
        valid = truth != UNKNOWN
        switched = np.flatnonzero(np.diff(accepted))+1
        performance[track.split].append(dict(
            raw=confusion(truth, raw, 4, valid), confirmed=confusion(truth, accepted, 4, valid),
            state=confusion(recorded_state, state, 2), raw_switches=int(np.count_nonzero(np.diff(raw))),
            confirmed_switches=len(switched), events=compare_events(truth, accepted),
            speaking=confusion(truth, accepted, 4, valid & (recorded_state == 1)),
            listening=confusion(truth, accepted, 4, valid & (recorded_state == 0))))
        if track.split != "test":
            continue
        oracle = track.labels[::2]
        all_idle = ticks.clone()
        all_idle[:, 0] = all_idle[:, 2] = 0
        modes = (("v1_oracle", v1, oracle, 1234), ("v2_oracle", v2, oracle, 1234),
                 ("v2_auto", v2, ticks, 1234), ("v2_idle", v2, all_idle, 1234),
                 ("v2_second_seed", v2, ticks, 1235))
        predictions, measured = {}, {}
        for name, model, condition, seed in modes:
            sync(device)
            start = perf_counter()
            prediction = motion_for(model, track, stats, references, condition, device, seed=seed)
            sync(device)
            timing[name].append((perf_counter()-start, len(ticks)))
            predictions[name] = prediction.numpy()
            measured[name] = dict(masked=metrics(prediction, track.motion, track.valid),
                                  continuity=continuity(prediction, switched))
        seed_change = (predictions["v2_auto"][:, 100:103]-predictions["v2_second_seed"][:, 100:103])
        framepath = f"{track.session}.npz"
        np.savez_compressed(archive/framepath, ticks=ticks.cpu().numpy(), reaction_prob=r_prob.cpu().numpy(),
                            state_prob=s_prob.cpu().numpy(), recorded=track.labels.numpy(), **predictions)
        samples.append(dict(id=track.session, path=framepath, frames=len(truth), comparisons=measured,
                            seed_pair_rms_deg=float(np.sqrt((seed_change**2).mean())*180/np.pi)))
        print(track.session, {name: row["masked"]["mse_rad2"] if row["masked"] else None
                              for name, row in measured.items()}, flush=True)
    comparison = {split: router_stats(rows) for split, rows in performance.items()}
    result = dict(tests=samples, classification=comparison, coverage=coverage_counts(tracks),
                  known_reaction_type_only=conditional_type_stats(archive/r["path"] for r in samples),
                  inference_ms_per_tick={name: 1000*sum(t for t, _ in rows)/sum(n for _, n in rows)
                                         for name, rows in timing.items()})
    (out/"evaluation.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result["classification"]["test"]["confirmed"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--coverage", type=Path, default=ROOT/"coverage")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    assess(args.out, args.coverage, torch.device(args.device))
