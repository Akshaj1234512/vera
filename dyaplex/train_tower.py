"""Distributed motion-tower training (§4.2-4.3, App. D.2).

    torchrun --nproc_per_node 8 [--nnodes 8 ...] -m dyaplex.train_tower \
        --prepared P --tokens P/tokens --out runs/tower-body --variant body

Reference [P D.2]: AdamW lr 3e-4, betas (0.9, 0.95), weight decay 0.1, grad-clip 1.0,
effective batch 512 windows of 4096 tokens, 30k iterations, 64 H100. Not in the paper [A]:
constant LR (no warmup / decay), bf16 autocast, DDP (the 0.67B tower fits on one GPU; the
frozen 7B speech tower is replicated per rank in bf16), checkpoint every 500 steps.
Effective batch = world_size x micro_batch x grad_accum; grad_accum is derived.
Variants: --variant body (18 supervised codes, Table 2 'Ours') | face (22 codes, face demos);
--ablation selects a Table 2 ablation or the no_cross_attn_no_partner face control.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist

from . import config as C
from . import speech as S
from . import streams as ST
from .layout import LAYOUTS
from .face_data import write_json
from speech_ai.artifacts import file_digest
from .tower import ABLATION_MODES, MotionTower, loss_fn, masked_logits
from .tower_data import PairData, SpeechTower, make_batch


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--tokens", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", choices=C.CONFIGS, default="reference")
    p.add_argument("--variant", choices=("body", "face"))
    p.add_argument("--motion-layout", choices=LAYOUTS, help="override the config's motion layout; compact layouts keep "
                   "the config's motion window in frames (head-face-v1 adds neck posture to face-v1)")
    p.add_argument("--ablation", choices=ABLATION_MODES, default="none")
    p.add_argument("--iterations", type=int)
    p.add_argument("--batch-size", type=int, help="effective batch (reference 512)")
    p.add_argument("--micro-batch", type=int, help="windows per rank per forward (face pilot defaults to 1)")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--val-every", type=int, default=500)
    p.add_argument("--val-windows", type=int, default=64)
    p.add_argument("--ckpt-every", type=int, default=500)
    p.add_argument("--grad-checkpoint", action="store_true", help="activation checkpointing per block (memory)")
    p.add_argument("--speech-context-frames", type=int, help="bound the conversation segment excluding prompt")
    p.add_argument("--speech-cache", type=Path, help="read a verified face speech-state cache without loading PersonaPlex")
    p.add_argument("--state-offset", type=int, choices=C.CAUSAL_STATE_OFFSETS, default=0)
    p.add_argument("--overfit-window", type=int, help="diagnostic: repeat this token start in the first training role")
    p.add_argument("--limit-pairs", type=int, help="smoke tests")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto", help="auto (cuda > mps > cpu) | cuda | mps | cpu; mps is single-process only")
    return p.parse_args(argv)


def setup(device: str = "auto"):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if device == "mps" or (device == "auto" and not torch.cuda.is_available() and torch.backends.mps.is_available()
                           and world == 1):
        return rank, world, torch.device("mps")
    if device == "cpu":
        dev = torch.device("cpu")
    elif torch.cuda.is_available():
        torch.cuda.set_device(local)
        dev = torch.device("cuda", local)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    elif device == "cuda":
        raise RuntimeError("CUDA unavailable")
    else:
        dev = torch.device("cpu")
    if world > 1:
        dist.init_process_group("nccl" if dev.type == "cuda" else "gloo")
    return rank, world, dev


def configs(args):
    base = C.CONFIGS[args.config]
    tower = base["tower"]
    if args.motion_layout and args.motion_layout != tower.motion_layout:
        old, new = LAYOUTS[tower.motion_layout], LAYOUTS[args.motion_layout]
        if old == LAYOUTS["reference"] or new == LAYOUTS["reference"]:
            raise ValueError("--motion-layout switches between compact layouts only")
        tower = replace(tower, motion_layout=args.motion_layout, window_tokens=tower.window_tokens // old.step * new.step)
    compact = tower.motion_layout != "reference"
    args.variant = args.variant or ("face" if compact else "body")
    if compact and args.variant != "face":
        raise ValueError("Compact face layouts require --variant face")
    tower = replace(tower, supervise="body" if args.variant == "body" else "all",
                    supervise_speakers="B" if "no_partner" in ABLATION_MODES[args.ablation]
                    else base["tower"].supervise_speakers)
    train = base["tower_train"]
    if args.iterations:
        train = replace(train, iterations=args.iterations)
    if args.batch_size:
        train = replace(train, batch_size=args.batch_size)
    return replace(base["speech"], state_offset=args.state_offset), tower, train


def speech_lm(config: str, dev):
    if config in ("reference", "face-pilot"):
        lm = S.load_frozen_lm(dev)
        print(json.dumps({"frozen_personaplex": lm.vera_release}), flush=True)
        return lm
    return S.build_lm(C.CONFIGS[config]["speech"], seed=0).to(dev).eval().requires_grad_(False)


def main(argv=None):
    args = parse(argv)
    ablation = ABLATION_MODES[args.ablation]
    rank, world, dev = setup(args.device)
    scfg, tcfg, train_cfg = configs(args)
    compact = tcfg.motion_layout != "reference"
    if compact and (world != 1 or dev.type == "cuda" and torch.cuda.device_count() != 1):
        raise ValueError("The face pilot expects one rank and one visible GPU")
    micro = args.micro_batch or (1 if compact else 8)
    if train_cfg.batch_size % (world * micro):
        raise SystemExit(f"batch {train_cfg.batch_size} is not divisible by world {world} x micro {micro}")
    accum = train_cfg.batch_size // (world * micro)
    out = args.out
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    prompt = ST.prompt(args.prepared)
    expected = "tiny-standin" if args.config in ("tiny", "face-fixture") else "real"
    if prompt["mode"] not in (("tiny-standin", "tiny") if expected == "tiny-standin" else ("real",)):
        raise SystemExit(f"streams were built in mode {prompt['mode']!r}; use matching --config")
    artifacts = {}
    if compact:
        if prompt.get("schema") != 2 or prompt.get("mimi_batch"):
            raise ValueError("The compact pilot requires a fresh validated stream cache; real uses incremental Mimi")
        if args.config == "face-pilot":
            ST.require_causal_frontend(prompt)
            if "no_cross_attn" not in ablation:
                ST.require_fixed_voice(args.prepared, prompt)
        token_meta = json.loads((args.tokens / "tokens.json").read_text())
        if token_meta["layout"] != tcfg.motion_layout or token_meta["norm_sha256"] != file_digest(args.prepared / "norm.npz"):
            raise ValueError("Token layout or normalization fingerprint mismatch")
        for fid, record in token_meta["participants"].items():
            if file_digest(args.tokens / (fid + ".npy")) != record["sha256"]:
                raise ValueError(f"{fid}: motion token cache changed")
        artifacts = {"tokens": file_digest(args.tokens / "tokens.json"), "prompt": file_digest(args.prepared / "streams/prompt.json"),
                     "manifest": file_digest(args.prepared / "manifest.csv"), "norm": token_meta["norm_sha256"],
                     "codec": token_meta["codec_sha256"], **({"head_codec": token_meta["head_codec_sha256"]}
                                                              if "head_codec_sha256" in token_meta else {})}
    spec = LAYOUTS[tcfg.motion_layout]
    window = tcfg.window_tokens // spec.step
    speech_context = args.speech_context_frames or (64 if compact else None)
    if args.speech_cache is not None:
        if not compact:
            raise ValueError("The speech-state cache supports compact face layouts only")
        from .speech_cache import CachedSpeechTower

        speech = CachedSpeechTower(args.speech_cache, args.prepared, args.config, scfg, speech_context)
        artifacts["speech_cache"] = file_digest(args.speech_cache / "index.json")
    else:
        lm = None if "no_cross_attn" in ablation else speech_lm(args.config, dev)
        if lm is not None and dev.type == "cuda":
            print(json.dumps({"gpu_after_lm_allocated_mib": torch.cuda.memory_allocated() / 2**20,
                              "gpu_after_lm_reserved_mib": torch.cuda.memory_reserved() / 2**20}), flush=True)
        speech = SpeechTower(lm, scfg, prompt["text_prompt"], tcfg.speech_layers)
    data = PairData(args.prepared, "train", args.tokens, speech, window, args.limit_pairs, spec, speech_context)
    val = PairData(args.prepared, "val", args.tokens, speech, window, args.limit_pairs, spec, speech_context)
    if args.speech_cache is not None:
        speech.require_items(data.items + val.items)
    overfit = None
    if args.overfit_window is not None:
        it = data.items[0]
        preceding = next((lo for lo, hi in it.chunks if lo <= args.overfit_window <= hi - window), None)
        if preceding is None:
            raise ValueError("Overfit token start does not fit in a training context")
        overfit = data.windows(it, preceding, [args.overfit_window] * micro)
    torch.manual_seed(args.seed)
    model = MotionTower(tcfg)
    if args.ablation != "none":
        model.ablate(args.ablation)
    model.to(dev)
    if args.grad_checkpoint:
        _enable_checkpointing(model)
    opt = torch.optim.AdamW(model.parameters(), lr=train_cfg.lr, betas=train_cfg.betas,
                            weight_decay=train_cfg.weight_decay)
    start, best = 1, float("inf")
    signature = {"tower": asdict(tcfg), "speech": asdict(scfg), "config": args.config, "ablation": args.ablation,
                 "seed": args.seed, "batch_size": train_cfg.batch_size, "micro_batch": micro, "context": speech_context,
                 "limit_pairs": args.limit_pairs, "val_windows": args.val_windows, "artifacts": artifacts}
    if args.overfit_window is not None:
        signature["overfit_window"] = args.overfit_window
    last = out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=dev, weights_only=False)
        if compact and ck.get("signature") != signature:
            raise ValueError("Resume checkpoint does not match this run configuration and its inputs")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start = ck["step"] + 1
        best = ck.get("best_val_ce", best)
        print(f"Restored step {ck['step']} and optimizer; next step is {start}", flush=True)
    ddp = model
    if world > 1:
        ddp = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[dev.index] if dev.type == "cuda" else None,
            find_unused_parameters=any(x in ablation for x in ("no_self_attn", "no_cross_attn")))
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.autocast("cpu", enabled=False)
    speech_source = "cached_teacher_forced" if args.speech_cache is not None else "online_teacher_forced"
    if "no_cross_attn" in ablation:
        speech_source = "disabled_by_ablation"
    meta = {"args": {k: str(v) for k, v in vars(args).items()}, "world": world, "micro_batch": micro, "grad_accum": accum,
            "tower": asdict(tcfg), "train": asdict(train_cfg), "speech": asdict(scfg), "streams_mode": prompt["mode"],
            "speech_source": speech_source,
            "train_items": len(data.items), "val_items": len(val.items)}
    if rank == 0:
        write_json(out / "run.json", {**meta, "signature": signature})
        print(json.dumps({k: meta[k] for k in ("world", "micro_batch", "grad_accum", "train_items", "val_items")}),
              flush=True)
    log_path = out / "log.jsonl"
    began = time.time()
    for step in range(start, train_cfg.iterations + 1):
        step_start = time.perf_counter()
        rng = np.random.default_rng(args.seed + 1_000_003 * rank + step)
        stats = {"ce": 0.0, "va": 0.0, "token_acc": 0.0}
        for k in range(accum):
            batch = make_batch(overfit if overfit is not None else data.sample(rng, micro), tcfg, dev)
            tokens, labels, bands, vas, pos, qf, sp, s_pos = batch
            sync = k == accum - 1 or world == 1
            ctx = ddp.no_sync() if (world > 1 and not sync) else _null()
            with ctx, amp:
                logits, va = ddp(tokens, pos, qf, sp, s_pos)
                loss, st = loss_fn(logits.float(), va.float(), labels, bands, vas, tcfg.beta_va)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss at step {step}")
            (loss / accum).backward()
            for key in stats:
                stats[key] += st[key] / accum
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip, error_if_nonfinite=True))
        opt.step()
        opt.zero_grad(set_to_none=True)
        if rank == 0 and (step % args.log_every == 0 or step == start):
            row = {"step": step, **stats, "grad_norm": grad_norm, "seconds": round(time.time() - began, 1),
                   "step_s": time.perf_counter() - step_start}
            if dev.type == "cuda":
                row.update(peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                           peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
            with log_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
        selected = False
        if rank == 0 and (step % args.val_every == 0 or step == train_cfg.iterations):
            row = {"step": step, "val": validate(model, val, tcfg, dev, args.val_windows, amp)}
            if dev.type == "cuda":
                row.update(peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                           peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
            with log_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            selected = row["val"]["ce"] < best
            if selected:
                best = row["val"]["ce"]
        if rank == 0 and (selected or step % args.ckpt_every == 0 or step == train_cfg.iterations):
            artifact = {"model": model.state_dict(), "tower": asdict(tcfg), "variant": args.variant,
                        "ablation": args.ablation, "step": step, "signature": signature}
            state = {**artifact, "opt": opt.state_dict(), "best_val_ce": best}
            save_checkpoint(out / "last.pt", state)
            save_checkpoint(out / f"tower_{step:06d}.pt", artifact)
            if selected:
                save_checkpoint(out / "best.pt", artifact)
        if world > 1 and step % args.ckpt_every == 0:
            dist.barrier()
    if world > 1:
        dist.destroy_process_group()


def save_checkpoint(path, data):
    pending = path.with_suffix(".tmp")
    torch.save(data, pending)
    os.replace(pending, path)


@torch.no_grad()
def validate(model, val: PairData, cfg, dev, windows: int, amp) -> dict:
    model.eval()
    correct = total = 0
    ce_sum = 0.0
    for it, c0, starts in val.fixed_windows(windows):
        batch = make_batch(val.windows(it, c0, starts), cfg, dev)
        tokens, labels, bands, vas, pos, qf, sp, s_pos = batch
        with amp:
            logits, _ = model(tokens, pos, qf, sp, s_pos)
        sup = labels >= 0
        if not sup.any():
            continue
        masked = masked_logits(logits.float()[sup], bands[sup])
        ce_sum += float(torch.nn.functional.cross_entropy(masked, labels[sup], reduction="sum"))
        correct += int((masked.argmax(-1) == labels[sup]).sum())
        total += int(sup.sum())
    model.train()
    if not total:
        raise ValueError("Validation has no supervised motion targets")
    return {"ce": ce_sum / total, "token_acc": correct / total, "targets": total}


def _enable_checkpointing(model: MotionTower) -> None:
    from torch.utils.checkpoint import checkpoint
    for block in model.blocks:
        forward = block.forward

        def wrapped(*a, _f=forward, **kw):
            if kw.get("cache") is None and torch.is_grad_enabled():
                return checkpoint(_f, *a, use_reentrant=False, **kw)
            return _f(*a, **kw)
        block.forward = wrapped


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


if __name__ == "__main__":
    main()
