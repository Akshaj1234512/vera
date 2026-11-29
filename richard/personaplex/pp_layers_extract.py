"""Re-run PersonaPlex on every stream already captured by pp_extract.py, saving several layers.

Reuses each stream's partner.wav and run.json (voice, prompt, seed) from STATES_DIR/<split>/<agent>/,
so the input is exactly what produced the last-layer states.npz. Writes layers.npz next to them in
OUT_DIR/<split>/<agent>/. Finished streams are skipped; rerun after a crash.

  python pp_layers_extract.py STATES_DIR OUT_DIR --gpus 6,7 --layers 4,8,12,16,20,24,28 [--limit N]
"""
import argparse
import json
import os
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

PY = os.environ.get("PERSONAPLEX_PYTHON", "/data/jiacheng_liang/envs/personaplex/bin/python")
BRIDGE = Path(__file__).with_name("pp_layers_bridge.py").resolve()

ap = argparse.ArgumentParser()
ap.add_argument("states", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("--gpus", required=True)
ap.add_argument("--layers", required=True)
ap.add_argument("--limit", type=int)
args = ap.parse_args()

jobs = sorted(p.parent for p in args.states.resolve().glob("*/*/run.json"))[: args.limit]
out_root = args.out.resolve()
gpus = Queue()
for g in args.gpus.split(","):
    gpus.put(g)
env = dict(os.environ, OMP_NUM_THREADS="8", HF_HOME="/data/jiacheng_liang/.cache/huggingface",
           TMPDIR="/data/jiacheng_liang/tmp")


def run(src):
    out = out_root / src.parent.name / src.name
    if (out / "layers.npz").is_file():
        return src.name, "skip", 0.0
    meta = json.loads((src / "run.json").read_text())
    gpu = gpus.get()
    try:
        out.mkdir(parents=True, exist_ok=True)
        start = time.time()
        with tempfile.TemporaryDirectory(dir=out) as scratch, open(out / "log.txt", "w") as log:
            rc = subprocess.run([PY, str(BRIDGE), str(out / "layers.npz"), "--layers", args.layers,
                                 "--input-wav", str(src / "partner.wav"),
                                 "--output-wav", f"{scratch}/agent.wav", "--output-text", f"{scratch}/tokens.json",
                                 "--voice-prompt", meta["voice_prompt"], "--text-prompt", meta["text_prompt"],
                                 "--hf-repo", meta["model_repo"], "--seed", str(meta["seed"]), "--device", "cuda"],
                                env=dict(env, CUDA_VISIBLE_DEVICES=gpu), stdout=log, stderr=subprocess.STDOUT).returncode
        return src.name, "ok" if rc == 0 else f"FAILED rc={rc} (see {out}/log.txt)", time.time() - start
    finally:
        gpus.put(gpu)


print(f"{len(jobs)} streams on GPUs {args.gpus} -> {out_root}", flush=True)
with ThreadPoolExecutor(max_workers=gpus.qsize()) as pool:
    for n, (agent, status, secs) in enumerate(pool.map(run, jobs), 1):
        print(f"[{n}/{len(jobs)}] {agent}: {status} ({secs:.0f} s)", flush=True)
print("LAYERS_DONE", flush=True)
