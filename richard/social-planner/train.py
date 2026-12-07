"""Train a slow-channel G: it plans only the social channels while the fast articulators stream.

Same recipe as Rishabh's gr-train (same split seed, epochs, learning rates and loss weights),
with two changes:
  * imitation is scored on the slow channels only (the fast ones are not G's job any more), and
  * R and the smoothness term see the combined motion (G's slow channels + the streamed fast
    channels), i.e. what the robot would actually do.
R is either Rishabh's frozen checkpoint (--observer, recommended, so G and G-slow are judged by the
same R) or trained here with his recipe.

  RISHABH_CODE=... python train.py DEV_MANIFEST --out runs/slow-g [--observer r.pt]
  RISHABH_CODE=... python train.py DEV_MANIFEST --out runs/full-g --observer r.pt --policy full   # control
"""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn.functional as F

import planner
import trials as trial_io
from speech_ai.gr_model import Generator, Observer
from speech_ai.gr_train import CHECKPOINT_VERSION, fit, observer_loss, observer_result, smoothness
from speech_ai.embodiment import CHANNELS


def slow_imitation(motion, data, channels=None):
    """gr_train.imitation_error restricted to enabled ``channels`` (default: slow) of demonstration rows."""
    slow = (1 - planner.FAST_MASK if channels is None else channels)[None, None, :]
    mask = data["limits"][:, None, :, 0] * data["demonstration"][:, None, None] * slow
    return ((motion - data["robot"]).square() * mask).sum() / (mask.sum() * motion.shape[1]).clamp_min(1)


def subset(rows, predicate):
    chosen = [t for t in rows if predicate(t)]
    if not chosen:
        raise ValueError("empty training subset")
    return trial_io.with_retarget(chosen)


def load_observer(path: Path, context_dim: int, labels: list) -> Observer:
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["model"] != "r" or data["context_dim"] != context_dim or list(data["labels"]) != list(labels):
        raise ValueError(f"{path}: R checkpoint does not match this manifest")
    observer = Observer(context_dim, len(labels))
    observer.load_state_dict(data["weights"])
    return observer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--observer", type=Path, help="frozen R checkpoint (default: train R with gr-train's recipe)")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--epochs", type=int, default=36)
    ap.add_argument("--refine-epochs", type=int, default=20)
    ap.add_argument("--demo-weight", type=float, default=1.0)
    ap.add_argument("--meaning-weight", type=float, default=3.0)
    ap.add_argument("--smooth-weight", type=float, default=0.15)
    ap.add_argument("--fast-lids", action="store_true", help="stream the eyelids too (FAST + LIDS)")
    ap.add_argument("--delay-frames", type=int, default=1, help="streaming latency of the fast channels (50 ms each)")
    ap.add_argument("--policy", choices=("split", "full"), default="split",
                    help="full = control run: same trainer and frozen R, but G plans all 27 channels (no split)")
    args = ap.parse_args()
    if args.fast_lids:
        planner.set_fast(planner.FAST + planner.LIDS)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)

    labels, splits = trial_io.load(args.manifest, args.seed)
    context_dim = len(splits["train"][0].context)

    full = args.policy == "full"
    imitated = torch.ones(len(CHANNELS)) if full else None

    def motion_of(model, data):
        if full:
            return model(data["human"], data["context"], data["limits"], data["state"])
        return planner.split_policy(model, data, args.delay_frames)

    if args.observer:
        observer = load_observer(args.observer, context_dim, labels)
    else:
        reviewed = {k: subset(v, lambda t: t.votes.any()) for k, v in splits.items()}
        observer = Observer(context_dim, len(labels))
        fit(observer, reviewed["train"], reviewed["validation"], observer_loss, args.epochs, args.seed, 0.003)
    observer.eval().requires_grad_(False)

    def imitation_loss(model, data):
        motion = motion_of(model, data)
        return slow_imitation(motion, data, imitated) + args.smooth_weight * smoothness(motion, data)

    def refinement_loss(model, data):
        motion = motion_of(model, data)
        named = data["intent"] >= 0
        logits = observer(motion, data["context"], data["limits"])
        meaning = F.cross_entropy(logits, data["intent"], ignore_index=-1, reduction="sum") / named.sum().clamp_min(1)
        return (args.demo_weight * slow_imitation(motion, data, imitated) + args.smooth_weight * smoothness(motion, data)
                + args.meaning_weight * meaning)

    generator = Generator(context_dim)
    demo = {k: subset(v, lambda t: t.demonstration) for k, v in splits.items()}
    fit(generator, demo["train"], demo["validation"], imitation_loss, args.epochs, args.seed, 0.001)
    imitation = deepcopy(generator).eval()
    refine = {k: subset(v, lambda t: t.demonstration or t.intent >= 0) for k, v in splits.items()}
    fit(generator, refine["train"], refine["validation"], refinement_loss, args.refine_epochs, args.seed, 0.0007)
    generator.eval()

    meta = {"version": CHECKPOINT_VERSION, "channels": list(CHANNELS), "context_dim": context_dim,
            "labels": labels, "residual": False, "policy": args.policy,
            "fast_channels": list(planner.FAST), "delay_frames": args.delay_frames}
    args.out.mkdir(parents=True, exist_ok=True)
    name = "g-full" if full else "g-slow"
    torch.save({**meta, "model": name, "weights": generator.state_dict()}, args.out / f"{name}.pt")
    torch.save({**meta, "model": f"{name}-imitation", "weights": imitation.state_dict()},
               args.out / f"{name}-imitation.pt")
    report = {"manifest": str(args.manifest.resolve()), "observer": str(args.observer) if args.observer else "trained here",
              "args": {k: str(v) for k, v in vars(args).items()},
              "splits": {k: {"groups": sorted({t.group for t in v}), "trials": len(v)} for k, v in splits.items()}}
    if not args.observer:
        with torch.no_grad():
            report["observer_test"] = observer_result(observer, reviewed["test"])
        torch.save({**meta, "model": "r", "weights": observer.state_dict()}, args.out / "r.pt")
    (args.out / "train.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["splits"], indent=1))


if __name__ == "__main__":
    main()
