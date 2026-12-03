"""Add per-layer PersonaPlex features to the chunks from build_chunks.py, row for row.

For each chunk, every captured layer (and the final, normed state) is aligned to the 20 Hz grid
with Rishabh's `align` rule (latest state at or before each frame, max age 0.25 s, zeros when
stale), then averaged over the last 7 frames before the boundary, exactly like `pp_mean`.
The "final" column must reproduce `pp_mean` from build_chunks.py; this is checked.

  RISHABH_CODE=... python richard/cue/build_layer_chunks.py CHUNKS.npz STREAMS_JSON LAYERS_DIR OUT.npz

LAYERS_DIR/<agent>/layers.npz comes from richard/personaplex/pp_layers_extract.py.
OUT.npz: names [n] (e.g. "L04", ..., "final"), pp [chunks, n, 4096] float16.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

if not os.environ.get("RISHABH_CODE"):
    sys.exit("Set RISHABH_CODE to the root of a rishabh-gr-model checkout (the folder that contains speech_ai/).")
sys.path.insert(0, os.environ["RISHABH_CODE"])
from speech_ai.gr_data import STATES_MAX_AGE_S, align, timed_source  # noqa: E402

PP_FRAMES = 7


def main():
    chunks_path, streams_json, layers_dir, out = map(Path, sys.argv[1:5])
    chunks = np.load(chunks_path)
    agents, chunk_times = chunks["stream"], chunks["time_s"]
    index = json.loads(streams_json.read_text())
    result, names = None, None
    for meta in index["streams"]:
        rows = np.flatnonzero(agents == meta["agent"])
        if not len(rows):
            continue
        with np.load(streams_json.parent / meta["stream"]) as stream:
            times = stream["time_s"]
        with np.load(layers_dir / meta["agent"] / "layers.npz") as data:
            source_times, final, stack = data["time_s"], data["final"], data["layer_states"]
            names = [f"L{int(n):02d}" for n in data["layers"]] + ["final"]
        if result is None:
            result = np.zeros((len(agents), len(names), final.shape[1]), np.float16)
        ks = np.searchsorted(times, chunk_times[rows] - 1e-6) + 1   # chunk boundary k: times[k-1] == time_s
        assert np.allclose(times[ks - 1], chunk_times[rows], atol=1e-5)
        layers = [stack[:, i] for i in range(stack.shape[1])] + [final]
        for j, values in enumerate(layers):
            source = timed_source({"time_s": source_times}, values.astype(np.float32), 0.0, meta["agent"])
            aligned, _, _ = align(source, times, STATES_MAX_AGE_S)
            for r, k in zip(rows, ks):
                result[r, j] = aligned[k - PP_FRAMES:k].mean(0)
        print(meta["agent"], len(rows), flush=True)
    gap = np.abs(result[:, -1].astype(np.float32) - chunks["pp_mean"].astype(np.float32)).max()
    print(f"final vs pp_mean max abs diff: {gap:.4f}")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, names=np.array(names), pp=result, final_vs_pp_mean_max_abs_diff=gap)


if __name__ == "__main__":
    main()
