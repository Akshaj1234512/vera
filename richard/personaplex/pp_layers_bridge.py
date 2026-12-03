"""Run NVIDIA's PersonaPlex offline entry point and capture several transformer layers per frame.

Same capture rule as Rishabh's speech_ai/personaplex_offline.py (only frames of the input WAV, after
the warmup and prompt prefill; the final speech state is LMGen's transformer output), plus the
residual-stream output of chosen layers of the 32-layer temporal transformer at the newest position.

The layer outputs are read by forward hooks registered before the warmup, so they are recorded
into the CUDA graph: each hook copies its layer output into a fixed buffer, and every graph replay
refreshes the buffers. Set NO_CUDA_GRAPH=1 to run eagerly and check that both agree.

Runs in the PersonaPlex env (moshi-personaplex installed):
  python pp_layers_bridge.py OUT.npz --layers 4,8,...  --input-wav ... (rest: moshi.offline flags)

OUT.npz: time_s [frames], final [frames, 4096] float32, layers [n] int,
         layer_states [frames, n, 4096] float16
"""

import sys
from pathlib import Path

import numpy as np


def main() -> None:
    import torch
    from moshi import offline

    out = Path(sys.argv.pop(1))
    at = sys.argv.index("--layers")
    layers = [int(v) for v in sys.argv[at + 1].split(",")]
    del sys.argv[at:at + 2]

    buffers: dict[int, torch.Tensor] = {}

    def hook_for(layer):
        def hook(module, inputs, output):
            newest = output[0, -1].detach()
            if layer in buffers:
                buffers[layer].copy_(newest)
            else:
                buffers[layer] = newest.clone()
        return hook

    original_init = offline.LMGen.__init__

    def init(gen, *args, **kwargs):
        original_init(gen, *args, **kwargs)
        for layer in layers:  # layer n = output of the n-th transformer block (1-based)
            gen.lm_model.transformer.layers[layer - 1].register_forward_hook(hook_for(layer))

    original_load = offline.lm_load_audio
    original_step = offline.LMGen.step
    original_output = offline.LMGen.process_transformer_output
    ready = capturing = False
    frame_count = 0
    current = None
    times, finals, stacks = [], [], []

    def load_audio(*args, **kwargs):
        nonlocal ready
        audio = original_load(*args, **kwargs)
        ready = True
        return audio

    def step(gen, *args, **kwargs):
        nonlocal capturing, current, frame_count
        if not ready:
            return original_step(gen, *args, **kwargs)
        current = None
        capturing = True
        frame_count += 1
        try:
            return original_step(gen, *args, **kwargs)
        finally:
            capturing = False
            if current is not None:
                times.append(round(frame_count * gen._frame_size / gen._sample_rate, 6))
                finals.append(current[0])
                stacks.append(current[1])

    def process_output(gen, transformer_out, *args, **kwargs):
        nonlocal current
        if capturing:
            final = transformer_out[0, -1].detach().float().cpu().numpy().copy()
            stack = torch.stack([buffers[layer] for layer in layers]).to(torch.float16).cpu().numpy().copy()
            current = (final, stack)
        return original_output(gen, transformer_out, *args, **kwargs)

    offline.LMGen.__init__ = init
    offline.lm_load_audio = load_audio
    offline.LMGen.step = step
    offline.LMGen.process_transformer_output = process_output
    offline.main()
    if not finals:
        raise RuntimeError("No PersonaPlex states captured. Check the NVIDIA Moshi version.")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, time_s=np.array(times), final=np.stack(finals), layers=np.array(layers),
             layer_states=np.stack(stacks))


if __name__ == "__main__":
    main()
