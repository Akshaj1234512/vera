# VERA-FacePlex V0 masked motion baseline

Phase 5 verified the training, checkpoint and replay pipeline. V0 predicts weak fitted head and gaze motion from a single frozen PersonaPlex feature at a time. It has no trained articulation, expression, blink or reaction outputs. Lip-sync supervision remains blocked.

## Data, model and loss

The loader validates the frozen Phase 4.5 index and file hashes, checks the speaker order and split, and uses the cached motion indices and validity bits. It builds one example per role per 80 ms step, with its corresponding two 40 ms FLAME frames. S0030 and S0033 contribute 32 seconds of conversation, 800 role-specific PersonaPlex rows, and 11,200 valid motion coordinates. S0032 remains audit-only. S1304 is validation. S1320 and S1321 are held out for testing.

A non-affine LayerNorm is followed by a 4,096-to-128 linear layer, GELU and a 128-to-14 linear layer. The 526,222 trainable parameters produce two sets of three head and four gaze values. These are written into the existing 108D layout at each frame. All other output coordinates are zero by construction. The loss is mean squared error over the valid coordinates in the batch. Masked coordinates do not enter the numerator, denominator or gradients. Turn labels and previous motion do not enter the model. The Phase 4 cache already contains the two role orientations and their causal timeline.

The overfit run used both participants in S0030 for 200 steps. The pilot used S0030 and S0033 for 300 steps from fresh initialization. Both use FP32, Adam, learning rate 0.001, batch size 64 and seed 0 on one RTX 3090 Ti. The V0 checkpoint is the fixed-budget final step. No held-out metrics influenced training or selection.

| Run | Initial train MSE (rad²) | Final train MSE (rad²) | Optimization time | Peak CUDA memory, allocated / reserved |
|---|---:|---:|---:|---:|
| S0030 overfit | 0.07761 | 0.00267 | 1.54 s | 41.1 / 64.0 MiB |
| Two-dyad pilot | 0.08210 | 0.00436 | 2.02 s | 53.7 / 72.0 MiB |

The overfit train loss fell by 96.6%. Validation MSE fell from 0.07304 at initialization to 0.02172 at step 300. Its lowest logged value was 0.01669 at step 60, still above 0.01421 for the constant training-mean pose. CUDA times cover optimizer steps and logged evaluations only. The first telemetry attempt reached the allocator before CUDA device initialization. Initializing the selected device first allowed both actual training runs to log memory correctly.

## Held-out performance

| Split / pair | V0 MSE (rad²) | Neutral MSE | Training-mean MSE | Head / gaze component MAE |
|---|---:|---:|---:|---:|
| Validation S1304 | 0.02172 | 0.01438 | 0.01421 | 7.04° / 6.21° |
| Test S1320 | 0.02922 | 0.02369 | 0.02377 | 7.65° / 7.00° |
| Test S1321 | 0.03160 | 0.02508 | 0.02381 | 8.13° / 8.35° |
| Test pooled | 0.03042 | 0.02439 | 0.02379 | |

The overfit result reproduces many head and eye movements on S0030. Its fitted head and gaze component MAEs are 1.81° and 2.05°, and mean within-track correlations are 0.78 and 0.80. For unseen pairs, mean within-track correlations are between −0.23 and +0.02 for head and between −0.12 and −0.04 for gaze. Larger or mistimed head tilts are visible in the held-out comparisons. V0 demonstrates learnability on the training examples, and the held-out scores show poor generalization from this pilot. Angular component errors here are calculated in FLAME space against weak fitted targets. They do not measure physical gaze accuracy.

## Verification and review

The mask test checks a hand-calculated loss and exact gradients, including ignored NaN targets and an all-masked batch. The other two tests verify the 108D layout with neutral jaw and expression and validate the approved training samples and target counts. Both training runs checked finite nonzero first-batch gradients and exactly reproduced a prediction batch after loading their checkpoints. A fresh inference process used both checkpoints for replay.

Kian replay uses the existing Phase 3 head/gaze adapter and stock physics. Both columns use the same eligible motion coordinates, camera and original stereo audio. The top row corresponds to the left audio track and the bottom row to the right. The reference and prediction hold the jaw and expression actuators at their rig neutral positions. Per-frame exclusions are also neutral in both review columns, including the flagged gaze interval in S1320. That interval's neutralization is a review rule and does not affect the saved raw predictions.

All commanded controls were finite and within bounds. The three MP4s decoded completely with 400, 400 and 800 consecutive frames at 25 FPS. All 24 stereo audio anchors matched at zero samples of mux offset, with minimum correlation 0.9916. This verifies playback timing. The Phase 4.5 source-motion limitations still apply.

Run from the repository root on Jiachen with the installed environment.

```bash
cd ~/vera
OMP_NUM_THREADS=2 .venv-gpu/bin/python -m unittest -v faceplex.baseline.test_baseline
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 .venv-gpu/bin/python -m faceplex.baseline.train --overfit
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 .venv-gpu/bin/python -m faceplex.baseline.train
MUJOCO_GL=egl OMP_NUM_THREADS=2 .venv-gpu/bin/python -m faceplex.baseline.review
```

Server outputs live in /media/Data/vera/rthakur/data/faceplex/phase5.

| Output | What to inspect |
|---|---|
| VERA-FacePlex-V0-masked-motion.pt | Released pilot checkpoint |
| training-loss.png | Single-dyad overfit, pilot train and validation loss |
| overfit-comparison.mp4 | S0030, visible fit on the training example |
| reference-vs-mlp.mp4 | S1304 validation, both roles with matched channels |
| held-out-mlp-prediction.mp4 | S1320 followed by S1321, with the change of pair at 16 s |
| evaluation.json, overfit.json and training.json | Masked errors, provenance, runtime and media checks |
| Per-pair NPZ files | Raw 108D network outputs and both bounded 27-actuator review trajectories |

The [training plot and numerical reports](../outputs/phase5/) are published in Git. The checkpoints, trajectories and recordings are on Jiachen. Stereo audio is from the [UniLS-Talk paired conversational subset](https://huggingface.co/datasets/xg-chu/UniLSTalkDataset) of [Meta Seamless Interaction](https://huggingface.co/datasets/facebook/seamless-interaction), used under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
