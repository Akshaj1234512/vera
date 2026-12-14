# Phase 9 semantic behavior router and VERA-FacePlex V2

**The causal router and joint training pipeline work. This pilot did not generalize non-idle reactions.** On the two held-out conversations, the confirmed router missed all five verified reaction events. Motion improved when V2 received verified labels, while automatic V2 scored worse than all-idle V2.

## Implementation

Each session accepts one currently available 4096D PersonaPlex hidden state every 80 ms. The router pools the latest 25 states including the current one, padding startup memory in hidden-state space. As the shared 4096→512 speech projection is affine, projecting the mean is equivalent to averaging the projected states. Layer normalization and a 256-wide GELU hidden layer feed a four-class reaction head and a two-class speaking/listening head. The MLP internals and optimizer schedule are pilot choices. PersonaPlex and Mimi remain frozen and use the existing recorded feature caches.

A new reaction takes two consecutive predictions to confirm. Speaking state updates immediately. Each emitted pair advances the active reaction by two 25 FPS frames, with a cap of 49 and a reset only when the confirmed class changes. The current class and state select a 100-frame style example. A four-tick crossfade blends from the previously displayed style, including when interrupted. The selected motion uses the existing shared projection. Completed labels follow the motion into history. The current accepted class, state and continued phase also fill the eight active slots. This extrapolation supplies the motion window without reading future router decisions. [FacePlex v2 §3.4 and Appendix B](https://arxiv.org/pdf/2606.30145v2)

The router sees only the causal recorded cache prefix. The generator retains V1's separate four-row offline recorded speech window for controlled playback. These measurements do not test live PersonaPlex run-ahead or full-system latency.

## Data and training

Kept all five existing Phase 7 SemReact dialogues in their original splits. Generated four additional short dialogues (116.80 s total) using local Qwen and the same blind verifier. Two training dialogues supplied speaking tilt, one validation dialogue supplied a separately verified speaking tilt, and one test dialogue supplied verified nod, speaking shake and listening tilt. The original test extension target required the combination of speaking tilt and listening shake, which none of four attempts verified. Before evaluating model predictions, the same candidates were blindly rechecked and the script with the broadest verified reaction coverage was retained in the preassigned test split. Rejected individual tags stayed idle. No test material entered training or the style bank.

Counted on the 25 FPS label grid, the expanded training set contains 187 verified speaking-tilt frames across two realizations per dialogue. The new training-only speaking-tilt style reference contains 48 matching valid frames. All existing style cells are retained. The style bank still uses synthetic analytic motion because the original real-motion bank remains unavailable. Counts are 5 train, 2 validation and 2 test dialogues. Training includes both realizations; validation and test each use one. The test has listening tilt and speaking shake, with no speaking-tilt reference frames.

Warm-up used 150 head-only steps. The 225 joint steps initialized the motion model from V1, trained the shared projection and transformer, and optimized masked flow MSE plus **0.5 × (reaction cross-entropy + state cross-entropy)**. Router batches and motion crops are sampled separately from approved training data. The two frames per state carry independent masks. Inverse-square-root reaction frequencies address imbalance, an adaptation from the paper's history ablation. Reaction masks do not disable the independently available speaking state label. The generator trains on verified reaction controls for motion while the router learns from causal speech prefixes. Its motion loss uses only the existing real head/gaze masks and verified analytic SemReact head offsets. Mouth and expression targets remain excluded. [FacePlex v2 Appendices D.5 and D.6](https://arxiv.org/pdf/2606.30145v2)

V2 has 36,462,700 motion parameters and **133,894** additional router parameters. The pilot trained on one RTX 3090 Ti in **12.0 s** after data loading, including validation passes, using **738 MiB** peak allocated CUDA memory. The joint-branch probe found gradients on both router heads and the shared projection and zero direct masked mouth-channel output gradients. Ten causal, joint-mask, transition, flow and data compatibility tests passed.

## Routing and motion results

| Test reaction | Verified frames | Correctly confirmed | Recall |
| --- | ---: | ---: | ---: |
| Idle | 981 | 945 | 96.3% |
| Nod | 94 | 0 | 0% |
| Shake | 44 | 0 | 0% |
| Tilt | 49 | 0 | 0% |

- **Generalization.** Raw training macro recall reached 98.3% over both realizations. For the first realization, confirmed macro recall fell to 37.2% on validation and 24.1% on test. Test overall accuracy was 80.9% versus 84.0% from always predicting idle. Even when true non-idle presence was supplied and the idle logit excluded, macro type recall was 33.3% (nod 20.2%, shake 0%, tilt 79.6%). That is a separate diagnostic following the paper's conditional evaluation and cannot be equated with automatic detection.
- **False reactions and timing.** Two false tilt events were accepted. One incorrectly overlapped shake frames. There were 36 false non-idle frames during 981 verified idle frames (3.7%). All five true test events were missed, so test onset and end timing errors are undefined. Validation matched one nod, with a 760 ms late onset and a 40 ms late end. Two-tick confirmation reduced false idle-frame predictions from 38 to 36 on this test without recovering non-idle recall.
- **Speaking/listening.** State accuracy reached 91.4% on test (244/259 speaking frames and 823/909 non-speaking frames). The two-state listening label includes pauses. This is state recognition in rehearsed dialogues.
- **Continuity.** Near automatic switches, the coverage-test clip had 10.34° RMS head step versus 10.26° over the same neighborhoods under all-idle. V2 automatic and idle had similar overall acceleration. Both remain substantially jerkier than the verified analytic head motion. The two automatic seeds differed by 6.2–6.4° head-angle RMS on the same speech and controls. Seed variation includes jitter.

| Same test audio and seed | Pooled masked head-delta MSE (rad²) |
| --- | ---: |
| V1 with verified labels | 0.01214 |
| V2 with verified labels | 0.00803 |
| V2 with automatic reactions and state | 0.00953 |
| V2 all-idle, using the same predicted state | 0.00880 |

V1 and V2 use identical verified controls, the same reference bank and the same causal forecast of those controls in this comparison. The all-idle condition keeps V2's predicted state fixed to isolate the reaction choice. V2's motion advantage with verified labels does not validate automatic reaction behavior. The router took **0.25 ms** per 80 ms tick on average. V2's rolling generator took **17.64 ms** per tick, excluding speech-state generation, audio I/O, simulation and rendering.

## Run and review

The code reuses the existing cached pilot. The already prepared coverage extension is under the ignored `data/faceplex/phase9/coverage` directory. For a fresh coverage generation session, run the Phase 7 localhost Qwen setup on port 18074, then run `faceplex.behavior_router.extend`. Its `--recover-test` option independently reverifies the bounded test candidates if the preferred coverage is missed. Use the existing `faceplex.semreact.prepare` stages for accepted IDs. In the original run the fallback verifier was served on port 18075 and the prepared test extension arrived after training. It cannot affect the supervised training or validation rows.

```bash
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
.venv-gpu/bin/python -m unittest faceplex.behavior_router.test_router faceplex.motion_generator.test_generator faceplex.semreact.test_semreact -v
.venv-gpu/bin/python -m faceplex.behavior_router.train
.venv-gpu/bin/python -m faceplex.behavior_router.evaluate
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl .venv-gpu/bin/python -m faceplex.behavior_router.review
```

Videos are on Jiachen at `/media/Data/vera/rthakur/data/faceplex/phase9/review/`. The two complete conversation videos compare V1 and V2 with verified labels, V2 automatic reactions with the selected class probability, and V2 all-idle. The realizations video uses the same conversation and automatic controls with two seeds. Curves, confusion matrices, confidence timelines and the full architecture are tracked in [outputs/phase9](../outputs/phase9/). Generated data, licensed assets and `VERA-FacePlex-V2.pt` remain on the data disk. Full supervision and motion optimization remain Phase 10 work pending approval.
