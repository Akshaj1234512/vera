# Phase 10A training preparation

The [Phase 10A report](REPORT.md) records which data and experiments passed. The [articulation gate](ARTICULATION_GATE.md) defines the acceptance criteria. The pilot preserves 108 FLAME motion coordinates at 25 Hz and uses cached, frozen PersonaPlex states at 12.5 Hz. Kian's simulator and physical adaptor remain at their existing revisions.

## Data preparation

Run from the repository root on Jiachen with the Phase 4–9 environments and weights. Set `p=data/faceplex/phase10a` and `py=.venv-gpu/bin/python`.

- Real pairs use the pinned UniLS-Talk index and the frozen Phase 2 manifest as a starting point. In a fresh data root, make `$p/real/raw/seamless_interaction_pairs.json` point to the existing index in `data/faceplex/phase2/raw`. Use the three commands below to select, fetch by range and prepare. The upstream train allocation excludes all published validation and test speaker and recording identities. Subsequent expansions should pass the previous manifest to `--extend`.
- Speaking conversations reuse PersonaPlex self-play, with seeded scenarios and both PCM tracks. Keep all roles in the dialogue's assigned split. Run the selector on available clips using the installed official UniLS and PLRS checkpoints. Selection can be split into disjoint inclusive `--start` and `--limit` ranges. Scores combine pose/gaze plausibility and lip geometry with low-weight official PLRS and fixed-window ±400 ms controls. This provides weak head and gaze supervision. It does not qualify facial articulation.
- SemReact starts from Qwen dialogues and a blind sentence-level verification pass using the local Qwen endpoint. Idle disagreements become unknown on frames where the composed label is still idle. Run Kokoro with the Phase 7 environment, then the existing `faceplex.semreact.prepare motion` and `features` commands. Pass the same directory and only pending dialogue IDs. The training split uses two analytic gesture realizations. Validation and test each use one fixed realization. Motion supervision covers only validated head deltas.
- VOCASET fitting uses owner-only storage and the official FLAME 2020 asset. Run the three articulation commands below in order. Keep all geometry, aligned audio, extracted source files, fitted coefficients, representations and licensed review clips on the data disk.

```bash
p=data/faceplex/phase10a
py=.venv-gpu/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCH_COMPILE_DISABLE=1

"$py" -m faceplex.real_motion.prepare --root "$p/real" select "$p/real/manifest.json" \
  --extend faceplex/real_motion/pilot.json --train 22 --val 5 --test 7
"$py" -m faceplex.real_motion.prepare --root "$p/real" fetch --manifest "$p/real/manifest.json" --max-mib 64
"$py" -m faceplex.real_motion.prepare --root "$p/real" prepare --manifest "$p/real/manifest.json"
"$py" -m faceplex.speech_features.extract --manifest "$p/real/manifest.json" --prepared "$p/real/prepared" --out "$p/real/features"

"$py" -m faceplex.training_preparation.articulation
"$py" -m faceplex.training_preparation.refit
PYTHONPATH="$PWD/data/faceplex/phase75/vocaset-derived/tools" "$py" -m faceplex.training_preparation.vowel check

"$py" -m faceplex.training_preparation.generate speaking --count 100
HF_HUB_OFFLINE=1 PYTHONPATH="$PWD/data/faceplex/models/plrs/python:$PWD/data/faceplex/models/unils/python:$PWD/.cache/vera/compare-hubert/python" \
  "$py" -m faceplex.training_preparation.select_speaking --start 1 --limit 100

"$py" -m faceplex.training_preparation.generate semreact --count 108 --url http://127.0.0.1:18076
"$py" -m faceplex.training_preparation.generate semreact --shake-coverage --workers 4 --url http://127.0.0.1:18076
HF_HUB_OFFLINE=1 PYTHONPATH="$PWD/data/faceplex/models/kokoro/python:$PWD/.cache/vera/compare-hubert/python" \
  "$py" -m faceplex.training_preparation.synthesize

sem="$p/semreact"
ids=()
for sample in "$sem"/semreact-*; do
  [[ ! -f "$sample/timing.json" || -f "$sample/motion.json" ]] || ids+=("${sample##*/}")
done
if (( ${#ids[@]} )); then
  HF_HUB_OFFLINE=1 PYTHONPATH="$PWD/data/faceplex/models/unils/python:$PWD/.cache/vera/compare-hubert/python"     "$py" -m faceplex.semreact.prepare motion "${ids[@]}" --out "$sem"
fi
ids=()
for sample in "$sem"/semreact-*; do
  [[ ! -f "$sample/motion.json" || -f "$sample/features.safetensors" ]] || ids+=("${sample##*/}")
done
if (( ${#ids[@]} )); then
  "$py" -m faceplex.semreact.prepare features "${ids[@]}" --out "$sem"
fi
```

Each packed track contains 4096D BF16 states, 108D float motion, per-coordinate validity and framewise reaction, state and progression. Manifest entries record the split, source and identity, output checksum, role and variant, and the associated audio. Materialized pair files keep both audio channels and source timestamps. In training, crops read only contiguous parts of the resulting safetensors through memory mapping. For a larger corpus, verify the checksums before training and monitor I/O and file-count overhead. The current implementation packs complete tracks and indexes crop starts and labels in process memory.

## Training and verification

The Phase 8 transformer, schedule and Phase 9 causal router are reused. Each sampled item is one eight-frame history plus two independent eight-frame targets, each with clean target history. Training samples across sources with default weights 45/22/30/3 for real/speaking/SemReact/VOCASET, renormalized over eligible sources. SemReact annotation loss excludes unknown reactions and balances the reaction/state cells by sampling. Style sources exclude the current dialogue, and the persona remains fixed within each session. Motion uses source-specific coordinate masks and the router uses only annotated dialogues. The temporal ablation adds 0.06 velocity and 0.015 acceleration errors to the predicted clean motion in normalized coordinates. Each derivative requires every involved coordinate to be valid. No additional inference smoothing is applied.

```bash
"$py" -m faceplex.training_preparation.corpus
"$py" -m faceplex.training_preparation.verify
CUDA_VISIBLE_DEVICES=0 "$py" -m faceplex.training_preparation.train --out "$p/standard" \
  --steps 350 --batch 8 --router-lr 4
CUDA_VISIBLE_DEVICES=1 "$py" -m faceplex.training_preparation.train --out "$p/temporal" \
  --steps 350 --batch 8 --router-lr 4 --temporal
CUDA_VISIBLE_DEVICES=0 "$py" -m faceplex.training_preparation.train --out "$p/mlp" \
  --steps 350 --batch 8 --lr .0003 --mlp
```

Use a locally available GPU ID. The pilot starts the flow model and router from V2. The MLP uses the same crop, mask and conditioning inputs and starts from random weights. `--from-scratch` initializes both FacePlex networks and derives normalization from the eligible train data. The best checkpoint minimizes sampled validation masked clean prediction loss plus half the sum of reaction and state cross-entropy. Every log interval writes a training checkpoint with optimizer state and a separately loadable best checkpoint. The trainer accepts `--resume` with the same corpus, base, seed, global schedule, batch size and world size. `--stop-after` provides an intentional interruption without shortening the planned schedule. BF16 is default on CUDA and gradient accumulation is through `--accum`.

For the measured dual-GPU smoke configuration, run the following only when both GPUs are available. `--batch` is per GPU and per microbatch. The global effective batch is `batch × accum × GPU count`.

```bash
CUDA_VISIBLE_DEVICES=0,1 .venv-gpu/bin/torchrun --standalone --nproc_per_node=2 \
  -m faceplex.training_preparation.train --out "$p/benchmark-two" --steps 20 --batch 16 --accum 4 --warmup 4 --log-every 10
```

Use `evaluate --run standard` or `--run temporal` according to validation. Run `review articulation` for private VOCASET videos and `review pilot` for the held-out simulator comparisons and plots. Set `MUJOCO_GL=egl PYOPENGL_PLATFORM=egl` for headless recording. `evaluate --diagnostics` adds double Euler steps and a recorded-history diagnostic to separate tracking history and solver effects. The recorded-history diagnostic is an oracle that uses previous ground-truth output. The supplied speech features are offline caches. They do not demonstrate Phase 11 streaming.

```bash
"$py" -m faceplex.training_preparation.evaluate --run temporal --split test --diagnostics
"$py" -m faceplex.training_preparation.evaluate --run temporal --semantics 0 --real-start 2 --real 2
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl "$py" -m faceplex.training_preparation.review articulation
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl "$py" -m faceplex.training_preparation.review pilot
```

## Open the review media on a Mac

Pull the documentation and aggregate plots. The three simulator MP4s remain on Jiachen's data disk.

```bash
cd ~/Github/VERA
git switch rishabh-faceplex
git pull --ff-only origin rishabh-faceplex
mkdir -p ~/Downloads/vera-phase10a
scp 'jiachen:/media/Data/vera/rthakur/data/faceplex/phase10a/review/*.mp4' ~/Downloads/vera-phase10a/
open ~/Downloads/vera-phase10a/held-out-motion-smoothness.mp4 \
     ~/Downloads/vera-phase10a/automatic-reactions.mp4 \
     ~/Downloads/vera-phase10a/synthetic-speaking-pair.mp4
open faceplex/outputs/phase10a/training-curves.png faceplex/outputs/phase10a/coverage-and-reactions.png
```

The videos show captured pose against V2, the Phase 10A transformer and the matched MLP, followed by verified-label, automatic and all-idle reaction conditioning on the same SemReact clip. The speaking pair shows the two independently generated audio tracks and the approved synthetic pose channels. Frozen mouth controls reflect the supervision restrictions.

Transfer the private VOCASET comparisons only to a Mac covered by the dataset license. Each video displays the native scan, Phase 7.5 fit, Phase 10A fit and Kian's rendered response, with synchronized central lip aperture. Both are diagnostic captures and were excluded from training.

```bash
mkdir -p -m 700 ~/Downloads/vera-phase10a/vocaset
scp 'jiachen:/media/Data/vera/rthakur/data/faceplex/phase10a/private-review/vocaset-reconstruction-*.mp4' ~/Downloads/vera-phase10a/vocaset/
open ~/Downloads/vera-phase10a/vocaset/vocaset-reconstruction-1.mp4 \
     ~/Downloads/vera-phase10a/vocaset/vocaset-reconstruction-2.mp4
```
