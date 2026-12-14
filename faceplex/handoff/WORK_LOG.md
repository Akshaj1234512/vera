# FacePlex work log

## 2026-12-11 · Codex · Phase 0

- Created root `AGENTS.md` and `CLAUDE.md`, `faceplex/handoff/`, `faceplex/.gitignore`, and `faceplex/requirements.txt`. Set up `faceplex/.venv` on the server with Python 3.10.12 and MuJoCo 3.17.0.
- Imported Kian’s base XML, full-face builder, demo, and 21 referenced assets from `6f5b1ef` under `faceplex/simulator/`. The demo loads the generated `head_full.xml` by default and exercises all 27 actuators. See [README.md](README.md) for the build, viewer commands, and recording.
- Ran `faceplex/.venv/bin/python faceplex/simulator/demo.py --headless`. All 27 joints moved and settled back to neutral. Both eyes were covered during the closed portion of each blink. There were no self-contacts in the scripted sequence or 162 joint-limit configurations. The validation log is `faceplex/outputs/kian-full-face-validation.log`. The demo recording is `faceplex/outputs/kian-full-face-demo.mp4` and shows actuator motion without speech audio.
- Pushed the simulator source and the 45.5-second demo to `rishabh-faceplex` in commits `9ff3b2b` and `982cec6`. The generated XML and skins are local build outputs.

## 2026-12-11 · Codex · Finalize the Phase 0 checkout

- Removed the retired rig, videos, and comparison scratch files. The handoff now documents Kian’s setup as the sole Phase 0 workflow. Updated the rig and builder comments to describe the local inputs while retaining the scan credit.
- Rebuilt the full-face model and confirmed that both generated skins match their previous hashes. The headless demo passed with 27 actuators and zero self-contacts across 162 joint-limit configurations. The tracked Kian recording remains at `faceplex/outputs/kian-full-face-demo.mp4`.
- Published the cleanup to `rishabh-faceplex` at Rishabh’s request.

## 2026-12-11 · Codex · Phase 1 controls and visualization

- Reused the demo’s `HeadController` for clipped named commands and neutral. Added `faceplex/simulator/motion.py` for NPZ trajectory loading and interpolation, `playback.py` for interactive replay, headless MP4, audio, and comparison, and `examples.py` to save clips from the existing choreography. The [simulator guide](../simulator/README.md) describes inputs and commands.
- Verified all 27 channels in the example suite, named control and limits, neutral defaults, interpolation against the physics clock, and interactive replay on a virtual display. Verified both audio MP4s with `ffprobe`. Their audio and video both start at zero and last 4 seconds. The recordings are in `faceplex/outputs/phase1/` as `head-and-jaw.mp4`, `eyes-and-brows.mp4`, `expressions-and-combined.mp4`, `audio-timing.mp4`, and `comparison.mp4`. The comparison uses full jaw amplitude on the left and half amplitude on the right. The prerecorded audio is a timing example, with independent scripted jaw motion.
- Published the Phase 1 tools and setup notes to `rishabh-faceplex`. The generated trajectories and videos are in the server’s `faceplex/outputs/phase1/` directory.
- Committed the five Phase 1 MP4s so both agents can access the same examples from `rishabh-faceplex`. Use `examples.py` to regenerate the trajectory files locally.

## 2026-12-11 · Codex · One-phrase articulation check

- Reviewed `audio-timing.mp4` and `comparison.mp4`. The images and source trajectories show the same open-and-close pattern, with an amplitude change between the two comparison panels. These are audio-timing demonstrations.
- Added `faceplex/simulator/articulation_probe.py` to crop one prerecorded “Oh my gosh” from an existing server recording and generate paired trajectories. The cue times are hand-set from the source’s word timestamps and audio. The left and right panels use identical jaw commands. The right panel adds lip closure, narrow and spread shapes, and changes in upper and lower lip position. Kian’s corner and lip slides can approximate rounding. The rig has no dedicated pucker or independent tongue control.
- Run `faceplex/.venv/bin/python -m faceplex.simulator.articulation_probe faceplex/outputs/phase1/articulation`, then pass `jaw-only.npz` and `jaw-and-lips.npz` from that directory to `faceplex.simulator.playback` with `--audio` pointing to `oh-my-gosh.wav`. The labeled comparison at `faceplex/outputs/phase1/articulation/oh-my-gosh.mp4` plays at normal speed and then half speed. Verified identical jaw targets, nonzero lip motion on the right, and equal audio/video start times and durations.
- Published the probe and labeled comparison to `rishabh-faceplex`. Credited the source audio and its CC BY-NC 4.0 license in the simulator guide and the MP4 metadata.
- Recorded Rishabh’s approval of speech-specific mouth shapes and timing as a project requirement. Linked the existing one-phrase comparison in the handoff as the initial visual reference.

## 2026-12-11 · Codex · Phase 2 real facial motion

- Selected six paired UniLS-Talk windows and fetched 12 individual records using HTTP ranges against the pinned LMDB. All six pairs are 16 seconds. The records are 10.5 MB, the pair index is 11.8 MB, and the prepared arrays are 9.1 MB. Added the fetch, preparation, partitioning, and plotting modules under `faceplex/real_motion/` and Matplotlib to `faceplex/requirements.txt`.
- Confirmed that every prepared file has `(2, 400, 108)` motion, `(2, 256000)` audio, and `(2, 400)` speaking masks. Compared both speakers’ outputs to the raw values and verified the shared 25 Hz and 16 kHz clock, reproducible selection, and no cross-split overlap by released conversation and base participant ID. One training window has both masks clear. No retained motion channel is constant across the pilot.
- The [real motion guide](../real_motion/README.md) has the exact commands and provenance. Example plots are under `data/faceplex/phase2/plots/` on the data disk. The prepared layout follows the release’s UniLS code. FacePlex v2 gives matching dimensions but does not establish identical preprocessing for its real training records.
- Published the Phase 2 tools, pilot manifest, and handoff updates to `rishabh-faceplex`. The data files and generated plots stay on Jiachen’s data disk.

## 2026-12-11 · Codex · Phase 2 verification

- Added a [verification report](../real_motion/VERIFICATION.md), rerunnable synthetic tests and audit modules for sample integrity, original Meta WAV/VAD comparison, and diagnostic plots under `faceplex/real_motion/`. Run `faceplex/.venv/bin/python -m faceplex.real_motion.verify --fresh` from the repository root. Full commands and the artifacts under `data/faceplex/phase2/verification/` are linked in the report.
- Fixed silent truncation and acceptance of incompatible explicit rates in `prepare.py`. Valid output hashes stayed unchanged. Also fixed corrupt-archive cleanup and verified that `manifest.py` rejects mislabeled frozen pairs on extension. All 27 synthetic tests and 208 integrity checks passed, including a fresh seventh pair prepared twice. Kian’s original rig and Phase 1 headless comparison passed regression checks.
- Verified all 12 original Meta IDs, strong audio attribution for 11/12 tracks, and exact prepared timelines. One quiet track remains ambiguous. Absolute face-to-audio timing and FacePlex’s private fit/basis compatibility remain open. All pilot pairs, including the UniLS validation/test pairs, came from Meta’s train split. No Phase 3 work started.
- Published the verification code and selected review artifacts to `rishabh-faceplex` at Rishabh’s request. [Plots, metrics, audio excerpt, and regression video](../outputs/phase2/verification/) are available in Git. Dataset records and caches stay on Jiachen.

## 2026-12-12 · Codex · Phase 2 blocked-item follow-up

- Updated the [verification report](../real_motion/VERIFICATION.md#targeted-follow-up--2026-12-12). FacePlex v1 confirms UniLS layout and FLAME 2020 for synthetic decoding. Real-data fit details and absolute facial timing remain open. Source AAC matched the released UniLS audio at zero shift in five excerpts.
- Resolved P0049’s assignment with repeated fixed-lag waveform matches. Keep S0032 marked as quiet with some bleed. P1125’s eye step is present in the raw rotations and looks suspicious in comparison with the original video. Keep the event flagged for FLAME geometry review.
- Confirmed the generated `head_full.xml` is the 27-actuator runtime model, reproduced its hashes with an isolated rebuild, and checked the 11-actuator base. Evidence is in `data/faceplex/phase2/verification/follow-up/`. No pipeline code, source or prepared motion, or split was changed. Phase 3 geometric calibration can begin after approval and access to the licensed asset. Training remains blocked pending fit and feature validation.

## 2026-12-12 · Codex · Phase 3 rig geometry and head/gaze preview

- Checked the existing VERA adaptors, the Phase 2 report and the actual `head_full.xml` control geometry. Reused the Phase 1 simulator and added a [Phase 3 guide](../adaptor/README.md), `pose_preview.py`, `pose_probe.py`, and `rig_geometry.py`. The preview converts root and both gaze rotations under the documented UniLS camera-axis assumption. MuJoCo forward-kinematics checks verified combined rotation, eye independence, neutral controls, and clipping. The static geometry capture measured 161,454 head-local surface vertices and 20 independent jaw/expression responses.
- Added head/gaze conversation, scripted head/gaze, and rig jaw MP4s under `data/faceplex/phase3/` on Jiachen. The guide has exact commands. Conversation motion remains a partial preview. P1125’s suspicious window was excluded.
- No authorized FLAME 2020 model was present. Place official `generic_model.pkl` at `data/faceplex/models/flame2020/generic_model.pkl`. Full mesh reconstruction, jaw and expression calibration, projected lip timing, and FLAME/Kian comparisons remain blocked. Phase 4 and training have yet to start.

## 2026-12-12 · Codex · Phase 3 full FLAME/Kian adaptor

- Verified the supplied official FLAME 2020 model with the pinned UniLS decoder. Added asset setup, mesh decoding, actual Kian landmark calibration, bounded jaw/expression fitting, synchronized rendering, and a projected-lip check under `faceplex/adaptor/`. The [adaptor guide](../adaptor/README.md) documents geometry, commands, controls, and output paths.
- Confirmed neutral and monotonic jaw probes, geometric lip/brow improvement over jaw-only, and 1,600 finite in-range commands with zero detected self-contacts during playback. Recorded both full pairs, actuator-group and original-source comparisons, and the P1125 fit check under `data/faceplex/phase3/`. Corrected same-rate frame rounding in the Phase 1 recording tool and the standalone FLAME audio mux duration. The licensed model, caches and video evidence remain on Jiachen’s data disk.
- Four reference excerpts produced inconsistent lip offsets and one negative best correlation. Retained the training blocker and source timestamps. The projected mesh also under-reproduces P1125’s visible blink. The interval remains excluded from gaze calibration. No Phase 4 or training started.

## 2026-12-12 · Codex · Phase 3 verification

- Saved the [Phase 3 verification report](../adaptor/VERIFICATION.md), reusable numerical tests and pilot, sync and media checks. The original uncommitted implementation and report were archived under phase3/verification on the data disk before changes. Fixed decoder-path reuse, invalid prepared timestamps or duplicate participants, and acceptance of mismatched rig axes. The FLAME asset, generated meshes and source media stay ignored.
- Verified official FLAME skinning independently, all 4,800 pilot frames, and a fresh raw-to-video pair. Full geometry improved compared with jaw-only in all measured regions. Kian's jaw lag was 40–80 ms in the pilot. Passed the relevant Phase 0, Phase 1 and Phase 2 regressions.
- Source-video frame inspection showed erroneous Meta lip landmarks in the negative-correlation example. The source timeline stays fixed, and the dataset is still blocked for lip-sync supervision. P1125 remains excluded for unreliable gaze/blink. The Phase 4 interface can be developed after approval. No Phase 4 or training ran.

## 2026-12-12 · Codex · Phase 3 lip-closure follow-up

- Traced visible /m/, /b/ and /p/ intervals through original frames, raw UniLS/FLAME, the Kian command, and actual MuJoCo playback. FLAME represents some closures and weakens or mistimes others. The original adaptor fit the outer lips without a seam target. Kian closes at neutral, but driving the jaw to its lower limit crosses the lip surfaces. Wide-open jaw pulses missed 40–200 ms seals.
- Added a bounded, geometry-only closure correction with a neutral-scan clearance guard. The baseline remains available via `physical --baseline`. This keeps Kian's original XML, assets, dynamics, and source timestamps intact. The 19 regressions passed. Over 5,600 frames actual aperture MAE fell from 2.32 to 1.80 mm and central closure matches rose from 62 to 753. Outer lip shape error and saturation increased. Short speech seals and full-width closures remain limited.
- Updated the [Phase 3 verification report](../adaptor/VERIFICATION.md#lip-closure-follow-up). The five comparison videos, numerical traces and source audits are in `data/faceplex/phase3/lip-closure/` on Jiachen. Lip-sync supervision remains blocked. Phase 4 and training did not begin.

## 2026-12-12 · Codex · Phase 3 lip-closure bottleneck audit

- Replayed the frozen 5,600-frame pilot with exact joint positioning and stock physics using `faceplex.adaptor.lip_bottleneck`. On 236 FLAME closure frames marked speaking, kinematics produced 84 closures and physics 21. Restoring actual jaw position to its target recovered 53 of the 65 frames lost between the two. Source-video checks confirm independent fit and timing limitations.
- The experimental bounded objective improved static closure from 84 to 93 and delivered 21 simulated closures. Local doubled-stiffness PD improved interpolated simulated closure to 31 with a 40 ms lag bin. Causal compensation improved the paired zero-order-hold result from 17 to 67 but increased false closures, overlap and jaw saturation. The settings remain experimental and original assets/adaptor are intact.
- Passed 19 regressions and verified five control configurations at every 2 ms physics step using `faceplex.adaptor.verify_lip_control`. The [bottleneck audit](../adaptor/LIP_BOTTLENECK.md) has the exact commands, held-out metrics, alternatives, and the four synchronized review MP4s under `data/faceplex/phase3/lip-bottleneck/videos/`. Lip-sync supervision remains blocked.

## 2026-12-12 · Codex · Phase 4 PersonaPlex feature extraction

- Added `faceplex/speech_features/extract.py` and `inspect.py` with a [Phase 4 guide](../speech_features/README.md). The extractor reuses the installed NVIDIA code, local verified PersonaPlex-7B and Mimi weights, and VERA's causal resampling and teacher-forced input conventions. It records both speaker orientations and the BF16 post-normalization temporal output. Real-recording text and prompts are undocumented in FacePlex. This pilot uses native text padding and fresh BOS without a prompt.
- Ran `.venv-gpu/bin/python -m faceplex.speech_features.extract --smoke` on one RTX 3090 Ti. The two-second real-audio test confirmed speaker ordering, causal prefixes and upstream delay layout. The six frozen 16-second conversations produced 12 role sequences with 200×4096 states per role. Extraction took 6.10 s for 96 s of conversation with 16.07 GiB peak CUDA allocation and 17.80 GiB reserved. Caches used 12.36 MB per source minute across both roles and verified against the referenced prepared files.
- Saved the cache and run metrics under `data/faceplex/phase4/features/` and the timeline plots and synchronized Kian replay under `data/faceplex/phase4/visualizations/`. The source data, splits, Phase 3 adaptor and simulator are intact. P0049 and P1125 quality flags remain in cache provenance. The lip-sync training blocker still applies and Phase 5 has yet to begin.

## 2026-12-12 · Codex · Phase 4 verification

- Recorded **PASS WITH LIMITATIONS** in [Phase 4 verification](../speech_features/VERIFICATION.md). Reused the real GPU smoke tests for Mimi, role ordering, upstream delayed rows, and causality. Re-extracted only the 16-second S1304 validation pair on one RTX 3090 Ti and matched all seven cached tensors bit for bit.
- Checked all six cache/source identities, clocks, original splits and quality flags. Fixed a cache-validation gap that accepted wrong clock dtypes with equal numerical values. Both malformed dtype probes now reject and all six existing caches pass. Fully decoded the published video and checked both plots.
- The verified caches are available for Phase 4.5 after approval. The real-recording text and prompt choices remain replication assumptions, and source lip-sync supervision remains blocked. No subsequent phase started.

## 2026-12-12 · Codex · Phase 4.5 training data quality

- Added the [masked pilot index](../data_quality/VERIFICATION.md#frozen-pilot-and-policy) with existing Phase 2 inputs and Phase 4 features. Preserved six dyads and original splits. Two training dyads have weak head, gaze and turn supervision. P0049/P0050 is audit-only and the P1125 gaze window is excluded. Jaw and expression remain masked. Run the prepare module in faceplex/data_quality from the repository root.
- Verified exact indexed topology correspondence between VOCA's public template and the licensed FLAME 2020 asset. The paired VOCASET scans and audio require licensed access. Ran official UniLS with XLS-R on two existing conversations with both audio tracks. Fitted/raw/preview motion gave 5/4/2 of five small-gap hits, with 2/1/1 stricter three-station hits. Stock Kian reproduced zero of the five physical closures with either source.
- Passed three policy and integration tests and verified four review MP4s with zero detected audio mux shift. Scripts, commands and measured results are in the [Phase 4.5 verification report](../data_quality/VERIFICATION.md). Review media, predictions and masks are under data/faceplex/phase45 on Jiachen. Lip-sync supervision remains blocked. Phase 5 has yet to begin.

## 2026-12-12 · Codex · Phase 5 masked-motion baseline

- Implemented the verified dataset loader, two-frame 526,222-parameter MLP, masked reconstruction loss and inference/review under faceplex/baseline. Only the three head and four gaze components have learned outputs. Run the train module first with the overfit flag and then without it. The [Phase 5 guide](../baseline/README.md) has the full commands, data contracts and artifacts.
- Trained on one RTX 3090 Ti. S0030 reached 0.00267 masked MSE after 200 steps, a 96.6% reduction. The fresh 300-step S0030 + S0033 run reached 0.00436 train and 0.02172 validation MSE, in 2.02 seconds with 53.7 MiB peak CUDA allocation. Pooled test MSE was 0.03042 versus 0.02379 for the training-mean pose. Keep V0 as a pipeline and training-set comparison baseline.
- Passed all three loss, gradient and layout/data tests. Reloaded both checkpoints and reproduced their predictions on the same device. Used the existing 27-actuator Kian head/gaze mapping with neutral jaw and expression. All 24 stereo media anchors had zero mux offset. Saved the V0 checkpoint and three comparison videos under data/faceplex/phase5. The lip-sync blocker remains and Phase 6 has yet to begin.

## 2026-12-12 · Codex · Phase 6 synthetic speaking pilot

- Added the [synthetic speaking pipeline](../synthetic/README.md) under faceplex/synthetic. Used two PersonaPlex streaming states with distinct official prompts and exact one-step peer token exchange. Generated five 24-second dyads and saved native and Phase 4-style caches. Used official UniLS and SpeechMeshTransformer weights to produce and rank 120 candidates at 25 FPS.
- Mean PLRS improved from −0.00068 to 0.04514. No track cleared the provisional 0.22 gate. Clean central gaps around likely bilabial onsets declined from 21/62 to 7/62. Delaying audio 400 ms improved both first-pair scores in a diagnostic control. All new samples have false supervision masks and the Phase 5 training set is intact.
- Passed three timeline, ranking and loader tests. The three finished comparison MP4s have exact frame clocks and zero mux shift over twelve audio anchors. The [Phase 6 report](../synthetic/README.md) has commands, cost estimates and provenance. The complete pilot and MP4s live under data/faceplex/phase6 on Jiachen. Published the plot and compact metrics. Lip-sync remains blocked and Phase 7 has yet to begin.

## 2026-12-12 · Codex · Phase 7 SemReact pilot

- Added the [SemReact pipeline and report](../semreact/README.md) with official Qwen2.5-14B-Instruct GGUF, blind reaction verification, Kokoro timing, UniLS motion, two analytic gesture realizations, and frozen PersonaPlex features. Generated five accepted dialogues totaling 91.76 seconds. Retained 13 of 22 proposed non-idle tags. The coverage attempt added no verified speaking tilt.
- Packed reaction, speech state, phase and analytic head-delta masks while preserving the full-motion exclusion, including jaw and expression. Verified five pairs through both variants and the caches. Built seven diagnostic 100-frame synthetic style cells from training split only. Real CCDb-HG videos require manual access and returned HTTP 403, so the SMIRK real style bank remains blocked.
- Passed three focused tests. Rendered three labeled videos with the original Kian adaptor and zero measured audio mux error at 11 audible anchors. Extended the shared review verifier to check silent channel windows directly. Review media and the 35.65 MB pilot stay under data/faceplex/phase7. Published the gesture profiles and metrics. Phase 8 has yet to begin.

## 2026-12-13 · Codex · Phase 7.5 lip-sync supervision audit

- Documented licensed VOCASET access and the exact pilot assets required in the [verification report](../lip_sync/VERIFICATION.md). The public static template shares exact FLAME 2020 topology. A neutral identity fit reduced RMS from 3.617 mm to 0.633 mm. The registered-geometry solver recovered a known 72-frame FLAME motion to 0.000085 mm median mesh RMS. Dynamic fitting and timing on real VOCASET speech await authorized scan/audio pairs.
- Reproduced official PLRS on identical inputs and repeated the synthetic shift controls on fixed mesh windows. PLRS still favored a 400 ms delay for both synthetic tracks, and removing root rotation improved both real controls without resolving the synthetic results. No timing shift or mask change was applied.
- Reviewed one public Multiface utterance, with 130 capture frames and 4.311 seconds of audio. The one-clip native/UniLS aperture correlation was 0.769. Neither the native mesh probes nor Kian showed verified three-station closures. Native topology could not provide an approved 108D target. Published three plots and measured summaries. Two new review videos stay on the data disk. All nine Phase 4.5, 6 and 7 policy regressions passed. Jaw and expression supervision remain blocked. Phase 8 has yet to begin.

## 2026-12-13 · Codex · Phase 7 saved-pilot review

- Reconciled the existing Phase 7 report, artifact manifests and rendering entry point at `99c4132`. Added [Mac review commands](../semreact/README.md#review-the-saved-pilot-on-macos) for the three server-only videos and the tracked gesture plot. The SSH connection from the current host timed out before authentication, so the video checks are from the existing published verification and media manifest.
- Reused the completed five-conversation pilot. No generation, training, simulation or mask changes were needed for this follow-up. Phase 8 has yet to begin.

## 2026-12-13 · Codex · VOCASET access check

- Jiachen's official VOCASET download request redirected to sign-in. Found no configured VOCASET access or licensed capture files in the project or user download locations. Created and checked empty, user-owned mode 0700 intake and derived-output directories under `data/faceplex/phase75/`. Both are Git-ignored.
- The published license covers personal noncommercial research on computers controlled by the licensee or their organization and requires prior written permission for third-party access. Rishabh needs to sign in and confirm that the shared server and automated research workflow are covered before transferring a subset. Phase 7.5 fitting and timing validation remain blocked on authorized captures.

## 2026-12-13 · Codex · Licensed VOCASET pilot

- Verified all four official archives through ZIP member CRC and extracted them under the owner's private data-disk directory. Saved the SHA-256 list for Mac copy verification. The [pilot report](../lip_sync/VOCASET.md) records the data policy, precise commands and private review locations.
- Selected two calibration clips and six held-out utterances with offline phone alignment. Froze a mouth-weighted FLAME 2020 fit using the calibration clips. Held-out median mouth RMS was 0.757 and 1.108 mm for the two speakers. The fit preserved 59 of 62 openings versus UniLS's 47. Neither of the two 16.7 ms native /b/ contacts survived the native-rate fit or the source's reduction to 25 Hz.
- Ran the frozen PersonaPlex extractor in eager mode and verified one all-masked diagnostic cache. Decoded three private close-up videos and checked the two full-speed audio clocks. Six mask and baseline regressions passed. Jaw and expression remain blocked, so no VOCASET clip was added to training splits. Simulator and adaptor code are intact. Phase 8 has yet to begin.

## 2026-12-13 · Codex · Phase 8 FacePlex motion generator

- Implemented the 36,462,700-parameter [V1 flow transformer and rolling sampler](../motion_generator/README.md) using the FacePlex v2 paper's active, history, reference and speech window sizes, joint attention and asymmetric group clocks. Added a Phase 5-style matched MLP on the same context and crops. Existing V0, PersonaPlex, simulator and adaptor are intact.
- Four S0030 crops reduced fixed-noise clean reconstruction MSE from 0.7521 to 0.1454. The 325-step mixed pilot used validated UniLS-Talk head/gaze and verified SemReact head offsets. Held-out real MSE was 0.03873 rad² for V1, 0.02678 for the matched MLP and 0.03042 for original V0. V1 was jitterier than either MLP. Its reaction labels improved the one held-out SemReact probe versus idle. Generator-only inference averaged 18.07 ms per motion pair on one RTX 3090 Ti.
- Passed seven focused and Phase 5 regression tests. Saved four synchronized Kian comparisons, the checkpoint and review trajectories under `data/faceplex/phase8/`. Published curves, diagrams and aggregate metrics. No VOCASET jaw/expression or Phase 6 raw motion target was enabled. Phase 10 still needs a verified source for lip-sync supervision. Phase 9 has yet to begin.

## 2026-12-13 · Codex · Phase 9 semantic behavior router

- Added [V2 causal routing](../behavior_router/README.md) with 25-state pooling through V1's shared speech projection, reaction and speaking/listening logits, two-tick confirmation, frame progression and four-tick style crossfade. Jointly fine-tuned V1 and trained the 133,894-parameter router with the paper's 0.5 router loss weight. PersonaPlex stayed frozen and jaw/expression supervision stayed masked.
- Kept the original SemReact assignments and added four independently verified dialogues through the existing local Qwen, Kokoro and UniLS pipeline. Two new training dialogues cover speaking tilt and supply the eighth style cell. The final held-out set contains two complete dialogues. No held-out audio or motion entered training.
- Test state accuracy was 91.4%. The router missed all five verified reaction events and produced two false tilt events, despite 98.3% raw training macro recall. Verified-label V2 improved pooled head-delta MSE from 0.01214 to 0.00803 rad². Automatic V2 scored 0.00953 versus 0.00880 for all-idle. The cached-state router averaged 0.25 ms and the automatic motion rollout averaged 17.64 ms per 80 ms step.
- Passed ten focused and regression tests and three synchronized Kian review videos. Saved checkpoints and MP4s under `data/faceplex/phase9/`. Published diagrams, confusion matrices, confidence and training curves, and numerical summaries. Phase 10 has yet to begin.

## 2026-12-13 · Codex · Phase 10A training preparation

- Added the [mixed-dataset preparation, trainer and review commands](../training_preparation/README.md) and [measured report](../training_preparation/REPORT.md). Prepared 34 targeted UniLS-Talk pairs, 100 PersonaPlex/UniLS speaking pairs and 111 new SemReact dialogues. The packed corpus has 451 participant tracks with validated per-coordinate masks and splits. Focused VOCASET tests preserved most vowel openings, but no jaw or expression samples passed the selective recovery gate. Simulator, physical adaptor and frozen PersonaPlex were preserved.
- Completed two 350-step BF16 joint pilots, a matched MLP, and one- and two-GPU effective-batch-128 benchmarks. Bitwise resumption passed on CPU and CUDA. Sixteen regressions passed. The expanded router matched 18/29 held-out events versus V2's 4/29, with 29.3% false reactions on verified idle frames versus 3.0%. Across four held-out real windows, head acceleration RMS fell from 89.31 to 51.09 rad/s², while head MAE rose from 7.17° to 8.32° and the matched MLP scored 6.45°.
- Published the coverage plots, training curves and aggregate metrics under `faceplex/outputs/phase10a/`. Three synchronized Kian comparisons and two private VOCASET videos live under `data/faceplex/phase10a/review/` and `private-review/`. The full run remains unapproved and unstarted. The report records data-quality and router blockers, throughput, storage and options for hardware and training budget.

## 2026-12-13 · Codex · Phase 10A.2 refinement

- Added [geometry-space articulation, precision calibration and integrated pilot tools](../refinement/README.md). The geometry pilot uses 176 VOCASET clips on speaker- and sentence-ID-disjoint splits. A frozen XLS-R plus log-mel branch learned lip shape and aperture. Its test aperture correlation was 0.59, compared with 0.02 when audio was delayed 400 ms. The integrated model still falsely opened on 114/182 near-closed measured frames. Keep the old coefficient and exact-contact masks. The acoustic branch is offline and uses up to 280 ms of lookahead.
- Compared two 1,600-step motion continuations and one 220-step integrated run. Real acceleration dropped from 51.09 to roughly 23.5 rad/s². Held-out real angular accuracy did not improve, and the matched MLP remained better. Generated history exposure had no clear benefit over the clean-history control. Integrated validation selected step 1. The threshold-calibrated router met the idle false-reaction budget but reached only 41.2% validation recall and 17.2% test recall. Full-scale training remains on hold.
- Ten focused regressions passed. Five synchronized reviews, private geometry files and checkpoints remain under `data/faceplex/phase10a2/`. Published [report](../refinement/REPORT.md), [aggregate metrics](../outputs/phase10a2/metrics.json) and [review commands](../refinement/README.md#review-on-a-mac). PersonaPlex, the 27-actuator simulator and the existing physical adaptor were preserved. No Phase 10B run was launched.
