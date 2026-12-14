# Phase 10B offline VERA-FacePlex V3

Phase 10B continues the frozen-speech, 25 FPS architecture on the Phase 10A mixed corpus and Phase 10A.2 VOCASET geometry. It uses the original asymmetric flow sampler, 12000 optimizer updates, and effective motion batch 64. The oral branch takes the avatar's recorded waveform and learns from geometry instead of recovered expression coefficients. Both licensed assets and the portable sequence checkpoints remain on Jiachen's data disk. The [report](REPORT.md) records actual measurements and the selected checkpoint.

## Training and selection

- Phase 10A.2 clean-history motion initializes the flow model. Phase 10A initializes the behavior head. Router training retains the same speech projection as motion and samples verified idle, hard idle, and balanced nod/shake/tilt events. PersonaPlex stays frozen and is absent from the optimizer.
- VOCASET initializes separate 280 ms XLS-R and 100 ms mel lookahead branches. These are offline lookahead budgets. Upweighted near-closed geometry requires reliable 25 Hz geometry across three mouth stations and plausible lip depth. Valid open frames and observed opening/closing transitions receive counterweights. Short missed native contacts, unreliable geometry and unsupported channels retain their existing masks.
- The trainer uses a 500-step warmup, a cosine schedule from the peak 0.00005 to 0.000005, and AdamW with zero weight decay. Pretrained speech projection and mouth groups use lower learning-rate multipliers. Per-group clipping makes articulation scale independent of pose and semantic gradient limits. The pose transformer uses BF16 autocast, with geometry and reporting in FP32.
- Step 0 is the measured initialization. The first 16 optimizer steps also serve as a gradient and behavior integrity check. The trainer resumes from the exact step-16 optimizer state. Fixed validation provides normalized pose, articulation and router scores. Router temperature and gate options are chosen on validation only. Milestone packages are separate from the latest optimizer/resume checkpoint.
- Monitor the training log, GPU telemetry and the validation report. Pause to diagnose persistent degradation or non-finite gradients. Checkpoint selection is completed before the held-out evaluation begins.

## Commands on Jiachen

Run inside tmux. Inspect GPU use before selecting device IDs. The original run used both RTX 3090 Ti cards.

```bash
cd ~/vera
git switch rishabh-faceplex
tmux new -s vera-phase10b
umask 077
export CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TORCH_COMPILE_DISABLE=1
p=data/faceplex/phase10b
mkdir -p "$p/logs"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw,temperature.gpu --format=csv --loop=15 > "$p/logs/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
runner=(.venv-gpu/bin/torchrun --standalone --nproc_per_node=2 -m faceplex.full_training.train --out "$p/run" --batch 16 --accum 2)
set -o pipefail
"${runner[@]}" --stop-after 16 2>&1 | tee "$p/logs/preflight.log" &&
  "${runner[@]}" --resume 2>&1 | tee "$p/logs/train.log"
```

A new one-GPU run uses `python -m faceplex.full_training.train --batch 16 --accum 4` with one selected GPU. Preserve the original GPU count, seed, data manifest and batch sizes for exact resumption. The separate milestone weights are readable without optimizer state.

```bash
CUDA_VISIBLE_DEVICES=0 .venv-gpu/bin/python -m faceplex.full_training.calibrate
CUDA_VISIBLE_DEVICES=0 .venv-gpu/bin/python -m faceplex.full_training.evaluate
HF_HUB_OFFLINE=1 PYTHONPATH="$PWD/data/faceplex/models/kokoro/python:$PWD/.cache/vera/compare-hubert/python" \
  .venv-gpu/bin/python -m faceplex.full_training.unseen audio
CUDA_VISIBLE_DEVICES=0 .venv-gpu/bin/python -m faceplex.full_training.unseen features
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
  PYTHONPATH="$PWD/data/faceplex/models/unils/python:$PWD/.cache/vera/compare-hubert/python" \
  .venv-gpu/bin/python -m faceplex.full_training.review
```

The review dialogue is synthesized separately with Kokoro, and PersonaPlex extracts its cached features once for offline evaluation. The dialogue and its features are excluded from the training sources.

## Mac review

```bash
cd ~/Github/VERA
git switch rishabh-faceplex
git pull --ff-only origin rishabh-faceplex
mkdir -p ~/Downloads/vera-phase10b
scp 'jiachen:/media/Data/vera/rthakur/data/faceplex/phase10b/review/*.mp4' ~/Downloads/vera-phase10b/
open ~/Downloads/vera-phase10b/v0-v1-v2-v3.mp4 \
     ~/Downloads/vera-phase10b/v3-flame-vs-kian-real.mp4 \
     ~/Downloads/vera-phase10b/v3-flame-vs-kian-semreact.mp4 \
     ~/Downloads/vera-phase10b/automatic-reactions.mp4 \
     ~/Downloads/vera-phase10b/motion-realizations.mp4 \
     ~/Downloads/vera-phase10b/unseen-prerecorded-speech.mp4
open faceplex/outputs/phase10b/training-and-checkpoints.png \
     faceplex/outputs/phase10b/held-out-comparison.png
```

For licensed VOCASET review on an authorized Mac, the close-ups show native capture, learned FLAME and Kian on the same audio, with measured center aperture.

```bash
mkdir -p -m 700 ~/Downloads/vera-phase10b/vocaset
scp 'jiachen:/media/Data/vera/rthakur/data/faceplex/phase10b/licensed-review/*.mp4' ~/Downloads/vera-phase10b/vocaset/
open ~/Downloads/vera-phase10b/vocaset/vocaset-articulation-1.mp4 \
     ~/Downloads/vera-phase10b/vocaset/vocaset-articulation-2.mp4
```
