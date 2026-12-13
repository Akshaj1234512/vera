# Phase 3 lip-closure bottleneck

The [Phase 7.5 source audit](../lip_sync/VERIFICATION.md) compares independent capture to UniLS with the same speech, and tests whether PLRS can establish timing. This does not change the source and actuator findings below.

The [Phase 4.5 comparison](../data_quality/VERIFICATION.md#matched-comparison) ran the published UniLS checkpoint on the same audio. The preview missed three of five sampled native closed frames in FLAME and achieved no physical Kian closure at those frame labels. The adaptor and simulator are intact.

**The current pilot remains blocked for lip-sync supervision.** Jaw tracking dominates the actuator error in millimetres, but eliminating servo lag alone still closes only 84 of 236 reference speaking frames. The dataset has independent mouth-fit errors, and the current geometric mapping loses some closures even when FLAME carries them.

## Same-frame attribution

The frozen inputs are the original Phase 3 output and the previous lip-contact correction. All 14 participant tracks from seven pairs were evaluated, for 5,600 motion frames. The 236-frame speech subset uses the prepared VAD mask and FLAME's 0.5 mm central-gap threshold. This separates downstream losses without treating those frames as independently validated human labels. The held-out test split and fresh S1322 pair were evaluated with frozen settings. No speaker, word, or audio features informed the optimizer or controller.

The first column below is the widest of three head-local FLAME central gaps. Negative FLAME projections are clipped to zero for the target and rescaled by the adaptor's interocular ratio. A target command consists of 27 joint setpoints and has no separate aperture channel. Its predicted aperture is the result of evaluating those setpoints with forward kinematics. We independently assigned the same setpoints directly to MuJoCo joint positions and ran full forward evaluation. The two Kian traces agreed exactly frame by frame. Sparse skin points agreed with the actual deformed MuJoCo render mesh within **0.066 μm** in 16 randomized combined poses. The physical trace integrates identical commands through the stock plant and is measured at the same timestamps.

| Stage on the 236 speaking reference frames | Mean widest central gap | Central closures |
|---|---:|---:|
| Scaled FLAME target | 0.07 mm | 236 by selection |
| Current Kian command and direct kinematic positioning | 0.89 mm | 84 |
| Current Kian full physics | 2.48 mm | 21 |

On the full pilot, aperture MAE was 1.63 mm kinematic and 1.80 mm physical. The signed mean increment on the 236 frames was **+0.82 mm from retargeting** and **+1.59 mm from dynamics**. These are signed frame-paired changes in the widest gap, independent of the separate source audit below. There were 19 closures in both modes, 65 with direct positioning only, two with physics only, and 150 with neither.

The jaw/lip counterfactuals replayed the simulated positions with just the jaw restored to its target, just the six lip slides restored, or both restored. Averaging the two restoration orders accounts for their nonlinear interaction. Jaw error contributed **+1.55 mm**, slides **+0.04 mm**, and other joints changed the local central measure by less than 0.001 mm on average. Restoring the jaw alone recovered **53 of the 65** discarded kinematic closures. Restoring slides alone recovered one. This explains why further changes to geometric slide gains have limited effect on rapid speech. The rig can seal at neutral under its existing ranges. The three-station criterion is ±0.5 mm vertically and at most 2 mm depth mismatch. These results do not imply that the full width of the mouth is sealed.

### Held-out bilabials

Human label times are on the original 30 FPS video clock. The numerical times below are the nearest 25 FPS frames. Gaps are widest central values expressed in mm. Negative FLAME values denote projected overlap, not physical penetration.

| S1322/P0071 event | Motion time | Native FLAME | Original direct | Current direct | Stock physics | PD2 physics | Causal physics |
|---|---:|---:|---:|---:|---:|---:|---:|
| /p/ in “put” | 6.64 s | −2.09 | 1.31 | 0.38 | 4.06 | 2.89 | 3.32 |
| /p/ in “put” | 6.68 s | 0.16 | 3.37 | 0.63 | 2.30 | 1.38 | 1.35 |
| /b/ in “booked” | 9.44 s | −1.75 | 2.44 | 1.26 | 4.58 | 3.38 | 2.93 |
| /b/ in “booked” | 9.48 s | −0.94 | 3.14 | 1.23 | 2.91 | 2.02 | 1.42 |

In the test split the current adaptor achieved 22 of 84 kinematically and one physically. S1322 accounted for 18/28 kinematic and 1/28 physical. The validation split achieved zero of 28 in both modes. These variations matter more than the aggregate percentage alone.

## Isolated bounded objective

The experiment minimizes the worst gap among the three central stations using the same 0.04 rad jaw and 2 mm slide correction budgets as the current version. It preserves the six slide and jaw bounds, disallows newly saturated channels, and constrains projected clearance at all seven stations. Outer-lip and chin landmark errors are separately bounded against the incumbent for each frame. It uses local finite-difference geometry and checks proposals against exact nonlinear FK. Frames violating those checks retain their original command. Of 2,434 frames in the blend window, 922 were already closed, 947 candidates were accepted (eight with numerical warnings), and 565 fell back (one solver failure, 564 exact-check rejections).

| Method | Kinematic / physical speech closures | Wider overlap, direct / physical | Saturated lip-slide frames | Outer-lip / chin RMS |
|---|---:|---:|---:|---:|
| Landmark-only adaptor | 0 / 0 | 373 / 362 | 588 | 3.484 / 3.308 mm |
| Current adaptor | 84 / 21 | 280 / 277 | 811 | 3.661 / 3.515 mm |
| Bounded objective | 93 / 21 | 280 / 277 | 806 | 3.661 / 3.515 mm |

The loss was evaluated on all 5,600 exact commanded poses. Nine more direct closures included two on the test split and zero new simulated closures. Actual aperture MAE changed from 1.8026 to 1.8038 mm, and the test split remained at one simulated closure. There is no deployment justification for replacing the current objective with this variant. The optimizer is only a diagnostic.

## Isolated jaw experiments

The stock jaw position actuator uses Kp 5, Kv 0.25 and passive damping 0.1. In the cloned MuJoCo model only, PD2 doubled Kp to 10 and set Kv to 0.395, scaling total damping by the square root of the stiffness change to approximately preserve the damping ratio. The ±3 N·m model limit stayed in force. Opening and closing steps of 0.10, 0.20 and 0.35 rad gave a 54 to 38 ms reduction in time to 50% travel and a 148–150 to 104 ms reduction in time to 90%. There was no measured overshoot in these steps. PD2 hit the torque ceiling on the 0.35 rad abrupt step. With 25 FPS interpolated playback, all tracks reached the 40 ms lag bin. This is sample-granularity lag measured by cross-correlation with joint targets. [MuJoCo position actuator](https://mujoco.readthedocs.io/en/stable/XMLreference.html#actuator-position).

The causal experiment uses the measured stock t63 of 72 ms as a first-order time constant. It adds tau times the backward difference of the jaw target and clips the new command to the existing position range. Each frame is delivered by zero-order hold and uses only the current and previous samples. The output and the simulated 64-frame prefix were identical when replayed with the rest of the sequence removed. The matched stock ZOH run measures the effect of frame delivery separately from feed-forward.

| Playback | Exact speaking matches, all / test | Closures on source-open speech frames | Wider overlap frames | Jaw MAE | Pilot peak jaw torque |
|---|---:|---:|---:|---:|---:|
| Stock, interpolated | 21 / 1 | 2 | 277 | 0.0104 rad | 0.310 N·m |
| PD2, interpolated | 31 / 3 | 2 | 276 | 0.0081 rad | 0.388 N·m |
| Stock, zero-order hold | 17 / 1 | 4 | 277 | 0.0130 rad | 0.779 N·m |
| PD2, zero-order hold | 28 / 2 | 5 | 277 | 0.0112 rad | 1.578 N·m |
| Causal feed-forward, zero-order hold | 67 / 13 | 15 | 307 | 0.0081 rad | 2.186 N·m |

Torque, proxy contacts and jaw joint ranges were inspected at every 2 ms substep (111,720 per configuration per pilot). No pilot configuration hit the force limit, exceeded the jaw range, registered a proxy contact or produced a simulation warning. The rapid limit-to-limit stress trajectory hit the ceiling for **16 substeps** on PD2 with ZOH. All five stress variants stayed in joint range, with zero proxy contacts or instability warnings. This does not certify real hardware torque or rule out intersections of the visual skin meshes. Causal compensation commanded the jaw to its range boundary in 112 pilot frames, compared with zero for stock. It recovered motion, but it also added false closures and overlap. PD2 is the cleaner candidate for a future approved simulator calibration, subject to the abrupt-command torque result. Neither experiment was installed in the original simulator or adaptor.

## Source tracking and training readiness

- Among 15 independently reviewed native frames around bilabials, a listening response and open vowels, FLAME captured **six of seven** visually sealed frames at the nearest 25 FPS timestamp, and kept all five clearly open frames open. Restricting to labeled bilabials gives **five of six**. The “Mm” example was 0.80 mm at its nearest FLAME frame (a near-closure of 0.44 mm appeared about 60 ms earlier). The other three visually small openings also qualified as closed in FLAME. The small aperture cases carry pixel-resolution and viewpoint uncertainty. Human labels do not support an all-pilot error estimate in millimetres. [Meta transcripts and video](https://huggingface.co/datasets/facebook/seamless-interaction/blob/main/README.md).
- The broader four-window projected aperture audit measured zero-shift correlations of **0.155, 0.047, 0.134 and −0.419**. Peaks were weak or inconsistent in time, and the negative case used imperfect human keypoints. These scores combine fit, projection, landmark and timing error and cannot establish a recording-wide offset. In five new-or-reused source AAC windows, audio matched prepared audio with zero sample offset and correlation at least 0.99997. That only validates the audio path.
- **Use verified geometry as a quality gate before training lip-sync.** Manually calibrate a small speaker-held-out benchmark with visible closure/release spans and open controls, compare those spans against a time-preserved 108D fit in image and mesh space, and keep questionable intervals out of speech supervision. UniLS-Talk can still supply conversational context and vetted listening/upper-face motion. The pilot is insufficient to approve the release as-is for precise lip articulation. [UniLS-Talk](https://huggingface.co/datasets/xg-chu/UniLSTalkDataset) · [FacePlex v2 training sources](https://arxiv.org/pdf/2606.30145v2).
- **First external geometry benchmark** would be a small approved VOCASET subset. It has synchronized 60 Hz scanned meshes already on FLAME topology. Fit the meshes into the pinned FLAME 2020 identity/expression/jaw basis and validate closure preservation before resampling to 25 Hz. It provides speech calibration and no paired conversational stream. **Multiface** is a stronger cross-view geometry check with synchronized audio, tracked meshes and calibrated cameras. Use selected mesh/audio clips and re-fit them to FLAME 2020. These sources supplement the dyadic data. [VOCASET](https://voca.is.tue.mpg.de/) · [Multiface](https://github.com/facebookresearch/multiface/blob/main/README.md).
- **If preserving the original dyads is the priority**, re-fit a few licensed Meta excerpts using fixed identity, visible inner/outer lip reprojection confidence, and the original frame timestamps. Reject ambiguous events instead of imposing closures from phoneme labels. For synthetic speech after separate approval, FacePlex v1 describes ranking 12 native UniLS candidates with a lip-read score and filtering the winners. Verify bilabial timing independently before using teacher outputs. [FacePlex v1 Appendix A](https://arxiv.org/pdf/2606.30145v1).

## Reproduce and inspect

All 19 Phase 3 regression tests passed. The direct/physics runs reproduced the frozen stock apertures, the kinematic branch matched the full render skin, and the substep replay exactly reproduced the saved joint positions for stock, PD2, ZOH and causal. A second full run reproduced all 14 numeric traces and the reported metrics exactly. The 25 and 30 FPS playback regressions matched all 12 synthetic stereo waveform anchors at zero sample offset. The first telemetry export found a NumPy integer serialization error. The corrected report export reran all checks. The sparse video input emitted demux/decode errors during pre-seek probing. All four finished MP4s passed strict full-stream decode and contain 97 consecutive frames at 25 FPS, 3.88 seconds of original audio, and zero measured mux offset.

Run from the repository root on Jiachen using the existing Phase 3 data.

~~~bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
.venv-gpu/bin/python -m unittest -v faceplex.adaptor.test_verify
.venv-gpu/bin/python -m faceplex.adaptor.lip_bottleneck
.venv-gpu/bin/python -m faceplex.adaptor.verify_lip_control
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl .venv-gpu/bin/python -m faceplex.adaptor.render_lip_bottleneck
~~~

Absolute output directory is `/media/Data/vera/rthakur/data/faceplex/phase3/lip-bottleneck/`. It contains per-frame NPZ traces, `metrics.json`, `substeps.json`, a review contact sheet and the four MP4s under `videos/`. The current and original adaptors are preserved. Phase 4 and training did not begin.
