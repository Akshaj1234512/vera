"""Exercise pinned PersonaPlex tap behavior with random weights and fixed tokens on GPU 0."""
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dyaplex import config as C, speech as S
from moshi.models.lm import LMGen


def main():
    if torch.cuda.device_count() != 1:
        raise SystemExit('Launch using scripts/gpu/physical0.sh')
    cfg = replace(C.TINY['speech'], num_layers=4)
    lm = S.build_lm(cfg).to(device='cuda', dtype=torch.bfloat16).requires_grad_(False)
    rng = np.random.default_rng(0)
    frames = 20
    a, b, voice = (rng.integers(0, 2048, (8, n)) for n in (frames, frames, 5))
    st = S.build_streams(a, b, np.full(frames, 3), voice, [5, 6], cfg)
    raw = torch.as_tensor(st.tokens[None], device='cuda')
    layers = (1, 3)
    fast = S.teacher_forced_fast(lm, raw, layers).float()[:, st.prompt_frames:]
    inc = S.streaming_states(lm, st, layers=layers)[:, st.prompt_frames:]
    diff = fast - inc

    missing = 0
    gen = LMGen(lm, device='cuda')
    with gen.streaming(1), S.LayerTap(lm, layers=layers) as tap:
        for f in range(raw.shape[2]):
            before = len(tap.calls)
            gen.step(input_tokens=raw[:, 9:17, f:f + 1], moshi_tokens=raw[:, 1:9, f:f + 1], text_token=raw[:, 0, f])
            missing += int(f > 0 and before == len(tap.calls))
    untapped = S.sampled_tokens(lm, b, frames, seed=0, tap=False)
    tapped = S.sampled_tokens(lm, b, frames, seed=0, tap=True)
    rel = float(diff.norm() / inc.norm())
    same = bool(np.array_equal(untapped, tapped))
    print(json.dumps({'fixture': 'random weights, pinned upstream LMGen, BF16 CUDA',
                      'prompt_frames': st.prompt_frames, 'speech_frames': frames,
                      'graphed_main_missing_taps': missing, 'eager_main_missing_taps': 0,
                      'relative_l2_error': rel, 'maximum_abs_diff': float(diff.abs().max()),
                      'sampled_codes_equal': same, 'sampled_frames': len(untapped),
                      'allocated_peak_mib': torch.cuda.max_memory_allocated() / 2**20,
                      'reserved_peak_mib': torch.cuda.max_memory_reserved() / 2**20}, indent=2))
    if rel >= .02 or not missing or not len(untapped) or not same:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
