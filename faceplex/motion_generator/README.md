# VERA-FacePlex V1 motion generator

Phase 8 implements the FacePlex v2 motion generator and its rolling sampler. The pilot passes the overfit and inference checks. On held-out motion, both MLP comparisons outperform this short transformer pilot. The semantic and speech controls in these tests are supplied from verified labels or controlled inputs and offline PersonaPlex caches. [FacePlex v2 §§3.1–3.4 and Appendices A.5, B, D.1, D.4 and D.5](https://arxiv.org/pdf/2606.30145v2)

## Architecture and reproduction choices

- **Motion and speech clocks.** Four 4096D frozen PersonaPlex states at 12.5 Hz condition eight active 108D frames at 25 Hz. Pair index p maps to frames 2p and 2p+1. Eight completed frames provide motion history. Recorded future cache rows stand in for the paper's predicted states in this offline phase. These tests cannot establish live causality or speech run-ahead latency.
- **Transformer.** A shared 108→512 projection embeds noisy frames, history, 100 session-fixed persona frames and 100 style frames. Each of eight 512-wide, eight-head blocks attends first to motion, history and both references, then uses joint self-attention over the updated motion and four projected speech states. It retains only motion-query outputs. Separate token types, reference types, state, reaction and 50 elapsed-phase bins feed the motion stream. The paper leaves layer internals and position encoding unspecified. This implementation uses pre-layer normalization, a 2048-wide GELU feed-forward block, learned slot positions and separate scalar-time MLPs. No published parameter count is assumed. This implementation has **36,462,700** trainable parameters.
- **Training objective.** For Gaussian noise ε, clean normalized motion x and group flow time u, interpolate z=(1−u)ε+ux and regress x−ε. Both frames in each pair share each group's time. Head/eye uses pair times (0.75, 0.50, 0.25, 0) plus a common uniform offset in [0, 0.25]. Expression/jaw samples the first pair uniformly in [0, 1] and leaves the remaining pairs at zero. The two eight-frame chunks use their own preceding recorded history. The mask removes unverified targets from the objective and their coordinates are neutral in clean conditioning inputs. Statistics use eligible training values only with a 0.015 rad floor. Motion parameters without supervision stay neutral at emission.
- **Rolling inference.** Two shared Euler calls advance head/eyes in all four pairs by 1/8 per call and expression/jaw in the first pair by 1/4. Two more calls advance only the first pair's expression/jaw. The first pair is emitted, its controls and motion enter history, and a fresh noise pair is appended. The offline runner performs three discarded warm-up ticks and repeats edge conditions at sequence boundaries.
- **Reference policy.** A fixed persona clip is drawn from a different training conversation for each session/role. The SemReact style bank uses its existing training-only indexes but includes only verified analytic offsets. Missing style cells use a neutral reference. Style changes crossfade over four ticks. Unlabeled and invalid behavior frames use an explicit unknown embedding. The labels in the controlled videos are requested inputs. The paper's real style bank and learned semantic router require later work.

See the [architecture diagram](../outputs/phase8/motion-generator.png) and [flow schedule](../outputs/phase8/asymmetric-schedule.png).

## Supervision policy

| Source | Phase 8 use |
| --- | --- |
| UniLS-Talk | The frozen Phase 4.5 head and gaze masks for S0030 and S0033. Existing held-out exclusions apply. |
| SemReact | Three training dialogues, two variants each. The verified analytic head delta is supervised only at previously marked gesture frames. The base motion and idle head target remain masked. One existing held-out realization per dialogue. |
| Phase 6 PersonaPlex self-play | All five conversations passed through the existing cache/mask loader. All motion masks are false. Used for inference and speaking/listening review only. |
| VOCASET | No eligible 108D jaw/expression targets. One Phase 7.5 speaker missed the fit tolerances, both native bilabial contacts were lost, and neither fit nor the source established reliable 25 FPS closure timing. |

The models share 566 overlapping training crops and both use the frozen splits. The 566 crops include 380 real-motion crops and 186 SemReact crops. The **2,300,174-parameter matched MLP** uses the 128-wide GELU pair-regression design from Phase 5 with the same speech window, history, references, frame controls, masks, normalization and optimization step count as V1. It predicts directly in place of flow matching. The original **526,222-parameter V0** is also scored on the real holdouts with its original single-state input and checkpoint. No baseline checkpoint was overwritten.

**Before Phase 10 full training, revisit independent speech-motion timing and jaw/expression eligibility.** The current masked pilot provides no evidence that lip closure, expression or lip-sync has been learned. [Licensed VOCASET pilot](../lip_sync/VOCASET.md)

## Pilot results

Four crops from the first S0030 role verified overfit in 175 steps. On fixed noise/time samples, normalized clean reconstruction MSE decreased from **0.75210 to 0.14536** and masked velocity MSE from **2.40360 to 0.53592**. The first batch produced finite nonzero gradients and zero direct velocity-output gradient for masked jaw and expression.

The mixed pilot ran for 325 steps on one RTX 3090 Ti with eight crops per step, BF16 autocast, AdamW without weight decay, a 20-step warm-up, cosine decay and gradient clipping at 1.0. Peak learning rate was 0.0001 for V1 and 0.001 for the matched direct regressor. Seeds were 1234. The 100,000-step H200 training schedule and router loss from the paper are outside this run.

| Evaluation | V1 rolling flow | Matched MLP | Original V0 MLP |
| --- | ---: | ---: | ---: |
| Real validation masked MSE (rad²) | 0.02731 | 0.01651 | 0.02172 |
| Real test masked MSE (rad²) | 0.03873 | 0.02678 | 0.03042 |
| Real test median per-track MAE (degrees) | 8.85 | 7.40 | 7.74 |
| Real test median per-track RMS acceleration (rad/s²) | 141.54 | 13.68 | 74.09 |
| Held-out SemReact head-delta MSE (rad²) | 0.01188 | 0.00227 | — |

The real source's median RMS acceleration was 3.97 rad/s². V1's motion is visibly less steady. On the one held-out SemReact dialogue, verified labels reduced V1's head MSE from 0.01682 with idle everywhere to 0.01188 with the original labels. With fixed speech and seed, nod primarily changed pitch, shake yaw and tilt roll. RMS change on the respective axis from idle was 4.86°, 2.14° and 5.94°. Three independent seeds changed head angles by 8.46° pairwise RMS on average, which includes unwanted jitter. These are observed responses in controlled comparisons; contextual reaction selection was not evaluated.

The overfit and mixed V1 runs took **6.0 s and 13.2 s** after initial evaluation, including periodic evaluations. The mixed MLP took **2.2 s**. V1 peak allocated training memory was **680 MiB** with **706 MiB reserved**. Rolling inference averaged **18.07 ms per 80 ms pair**, compared with **0.55 ms** for the matched MLP. These timings cover generator rollout on already-cached states. Inference CUDA allocation peaked at **243 MiB**, with both models loaded. Kian's rendering, PersonaPlex and audio I/O were outside the timing probe.

Four focused flow/sampler tests and three Phase 5 regressions passed. The sampler test used an analytic oracle to verify the two clocks, exact emission order and neutral unsupported channels. Video commands below use the existing head/gaze mapping and the original MuJoCo rig.

## Reproduce on Jiachen

Run from the repository root. The training commands create three checkpoints under the ignored `data/faceplex/phase8/` directory. The review command uses existing verified data, the already installed environment and the Phase 5 checkpoint.

```bash
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
.venv-gpu/bin/python -m unittest faceplex.motion_generator.test_generator faceplex.baseline.test_baseline -v
.venv-gpu/bin/python -m faceplex.motion_generator.train overfit --steps 175 --batch-size 4
.venv-gpu/bin/python -m faceplex.motion_generator.train flow --steps 325 --batch-size 8
.venv-gpu/bin/python -m faceplex.motion_generator.train mlp --steps 325 --batch-size 8
.venv-gpu/bin/python -m faceplex.motion_generator.evaluate
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl .venv-gpu/bin/python -m faceplex.motion_generator.review
```

The [training curves and metrics](../outputs/phase8/) are tracked. The four MP4s and private trajectories live under `/media/Data/vera/rthakur/data/faceplex/phase8/`. Checkpoints, recorded motion, audio and caches are excluded from Git. Phase 9 is pending user approval.
