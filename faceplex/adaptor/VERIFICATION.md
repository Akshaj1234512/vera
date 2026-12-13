# Phase 3 verification

**PASS WITH LIMITATIONS.** The FLAME reconstruction and in-range adaptor are numerically verified. Kian's simulated jaw misses the one-frame tracking criterion, and the pilot is **unsuitable for lip-sync supervision**. The source landmark reference fails direct visual checks, so the measured correlations do not identify an absolute FLAME timing correction. Resolve reference quality and source-fit fidelity before approving speech-synchronized supervision.

Scope is Jiachen host jlian2, branch rishabh-faceplex at the Phase 2 follow-up commit 61f99ce plus the local Phase 3 implementation and audit edits. The pre-audit source and report are saved as `data/faceplex/phase3/verification/pre-verification-source.tar.gz`. Acceptance criteria were written before scoring to `acceptance-criteria.md` in the same directory. The 40 ms servo and cross-excerpt criteria reflect one frame at 25 FPS. Model-space angle tolerance was 0.001°, the independent mesh tolerance 2 µm, and the numerical identity tolerance 2e-5 native units. These are audit criteria for this rig and pilot.

## Scorecard

| Category | Result | Finding |
|---|---|---|
| 1. Official FLAME reconstruction | PASS | Independent float64 skinning and direct pinned UniLS decode agreed across isolated and combined inputs. |
| 2. Rig and actuator geometry | PASS | Exact generated Kian XML, 27 ordered actuators, repeatable skin and rigid surface measurements, and limit and coordinate checks. |
| 3. Head rotation | PASS | Correct reachable signs and combined rotation. Saturation is measured. Unreachable poses at the angular branch can jump between limits. |
| 4. Eye gaze | BLOCKED | Left/right, local/world and convergence probes passed. Ground-truth gaze for P1125 is unavailable, and the fitted mesh missed the observed blink. |
| 5. Jaw and lips | FAIL | Static jaw and lip geometry passed the defined improvement checks. The 54 ms jaw half-response and 40–80 ms pilot lags exceed the one-frame criterion. |
| 6. Expression mapping | PASS | Every pilot speaker improved over jaw-only across all six evaluated regions. Synthetic signs, partial squint and full bilateral closure were verified. Representation limits apply. |
| 7. Full 108D-to-27D adaptor | PASS | All 4,800 pilot frames passed shape, native clock, finite values, ordering and bounds. Stateless inference agreed across partitions. |
| 8. Physical simulation | PASS | No sampled collision-proxy contacts, soft-limit threshold violations, stability warnings or force caps. Visible-surface checks were sampled. |
| 9. Audio to face | BLOCKED | Media clocks and audio transfers agreed. Camera and landmark comparisons gave inconsistent offsets, and original visual probes showed reference annotation errors. |
| 10. Facial behavior coverage | BLOCKED | Controlled and pilot behavior classifications below. Source-quality limits prevent certification of word-specific articulation or conversational meaning. |
| 11. Edge cases | PASS | Neutral, constant, single-frame, 641-frame, abrupt and extreme inputs stayed finite. Invalid inputs and configurations now reject. |
| 12. Visualization | PASS | Verified 15 conversation outputs and two synthetic timing movies by decoded frame timestamps, exact duration, and selected visual inspection. Supplemental gaze and negative examples were also reviewed. |
| 13. Regressions | PASS | Prior simulator checks and 123 Phase 2 checks passed. Source hashes and original simulator files matched. Data and licensed weights remain Git-ignored. |
| 14. Future interfaces | PASS | Generic identity, single frame, batches and rollable windows exercised without audio or metadata. Deployment and model quality remain separate decisions. |
| 15. End to end | PASS | Regenerated two dyads from raw records, including the new held-out pair S1322. Repeated geometric outputs matched byte-for-byte, then rendered final MP4s. |

The final counted suites had **174 passed**: 18 Phase 3 unit cases, 27 Phase 2 unit cases, 96 Phase 2 per-pair checks, 12 full pilot tracks, 17 media checks, three integration checks (two dyads and byte reproducibility), and the Phase 0 demo. **One performance gate failed** (rapid jaw tracking), and **three review gates remained blocked** (gaze ground truth, lip-sync supervision, comprehensive behavioral coverage). These counts are separated from visual probes and from the 15-category scorecard. The first unit run recorded seven failures across five cases. Five failing assertions/subcases reproduced implementation defects, and two were exact-equality assumptions on inherited floating-point ranges. Final tests use 1e-12 native-unit tolerance for the latter.

## Geometry, rigid transforms, and tracking

- Supplied official FLAME SHA-256 is `efcd14cc4a69f3a3d9af8ded80146b5b6b50df3bd74cf69108213b144eba725b`. Loaded 5,023 vertices and 9,976 triangles, with five joints and parents `[-1,0,1,1,1]`. Skin weights sum to one. Neutral matches the asset template. Isolated shape columns 0/149/299 and expression columns 300/349/399 matched their template-direction perturbations. Independent SciPy Rodrigues and float64 parent-chain/skin application for isolated head, jaw, both eyes and combined fits gave **4.12e-8 m maximum vertex difference**. The wrapper agreed with direct unchunked UniLS to **2.98e-8 m**, and individual frames on either side of the chunk boundary passed. Checked barycentric facial indices numerically and visually. This confirms the UniLS convention. It does not establish the private FacePlex real-fit asset, coefficient statistics or fitting pipeline. [Pinned UniLS implementation](https://github.com/xg-chu/UniLS/blob/9cad5969d6c05570d09222cdd0e7951d958243b1/core/libs/flame_model/FLAME.py) · [FacePlex v1](https://arxiv.org/pdf/2606.30145v1#page=14) · [FacePlex v2](https://arxiv.org/pdf/2606.30145v2).
- Runtime XML is `faceplex/simulator/head_full.xml`, SHA-256 `fc67e74ee0848ac7dd2ffc4a808fe4adbe9ad8508e43e56937f920868fc765bc`. Original Kian source provenance is 6f5b1ef363bc, with the current imported builder and XML copied under 28be0811fabe. The base XML and source assets still match the tracked files. Neutral coordinates and controls are zero. Compiled actuator order is 12 hinges in rad and 15 slides in metres. Joint ranges match inherited actuator ranges within numerical roundoff. Two independent FK sweeps match exactly at 161,454 deformed surface vertices. All 20 local jaw/expression probes produced displacement, including the separately rigid lids and brows. A combined jaw/lip/corner pose displaced the real skin.
- **Static reachable neck and gaze.** 49 head rotations covered each sign, a near-zero input, combined rotations and almost-limit poses. Maximum orientation error was **1.95e-14°** against independent rotation matrices and MuJoCo FK. Seven eye probes included separate left/right commands, opposite yaw for convergence/divergence, and rotation of the head beneath both rays. Maximum ray error in either local or world coordinates was **2.03e-13°**. Synthetic out-of-range pitch poles and yaw near ±π stayed finite and within commands. An input sweeping continuously across π yaw demanded a **2.80 rad command jump** across opposite limits. Treat the unreachable branch as a future model-output safety concern.
- **Pilot angular errors.** Head clipping cost reached **17.39°**. Additional head servo error was **0.18–1.59° RMS** across tracks, worst **7.14°**. Eye clipping cost reached **13.94° left** and **7.62° right**. Added eye tracking error reached **4.20° left / 4.42° right** in the head-local frame and **5.21° / 5.32°** in the world frame. Local gaze RMS ranged **0.28–1.13°**. These are independent of the near-zero static conversion error on reachable inputs.
- **Physical playback.** Ran all 12 pilot streams for 400 frames each at 25 Hz, with MuJoCo's 2 ms physics step. No sampled robot collision-proxy contacts, stability warnings, actuator force saturations or tolerance violations. Maximum measured excursions beyond soft joint limits were **0.00357 rad** and **0.0696 mm**. The per-frame clock error stayed below **2e-9 ms**. The largest jaw effort was **0.268 N·m**, compared with its 3 N·m force limit. Full per-joint forces, errors, clipping, and limit counts are in `pilot.json`. Visual reviews showed no obvious intersections in the inspected frames. Collision proxies and positive sampled outer-lip gap do not establish triangle-level self-intersection absence.
- **Jaw response.** Generic jaw input sweeps were monotone, preserve neutral, and saturate at the actual −0.02/0.45 rad limits. The isolated jaw, head and eyes checks showed no cross-channel leakage. Simulated 0.10, 0.20 and 0.35 rad opening and closing steps reached **50% in 54 ms** and **90% in 148–150 ms**. Repeated 1, 2, and 4 Hz movement lagged by **66, 60 and 48 ms**, with RMS angular errors **0.034, 0.059 and 0.081 rad**. In the pilot, jaw delay was **40–80 ms** at 25 Hz resolution, per-track mean absolute error was **0.00065–0.02672 rad**, and worst individual error was **0.13880 rad**. Servo behavior adds downstream lag on top of any source motion issue. The audit left actuator dynamics unchanged.

## Expression and lip accuracy

Evaluation uses 20 predetermined frames per speaker (every twentieth frame). Static targets and all baselines were applied to the actual deformed MuJoCo geometry. Landmarks represent neutral-relative displacement in common head-local scale. The 19-column weighted design has full rank and condition number **6.29** before adding travel regularization. Its weights, regional correspondences, eye-center scale and 1.5 mm unit-travel penalty were frozen before the held-out analysis. The data did not select bounds, coefficients or smoothing. “Lip aperture” below is relative outer-lip gap, while the synchronization check uses verified visual inner lip opening too.

| Participant | Lip neutral | Lip jaw-only | Lip full | Brow full | Lid full | Cheek full | Nose full | Chin full | Aperture full |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P0045 | 9.28 | 3.30 | 2.23 | 0.79 | 0.51 | 1.08 | 0.33 | 3.61 | 0.12 |
| P0046 | 3.84 | 2.69 | 1.32 | 0.76 | 0.67 | 0.73 | 0.47 | 2.96 | 0.18 |
| P0049 | 5.20 | 4.67 | 3.11 | 0.60 | 0.55 | 1.07 | 0.58 | 3.42 | 0.22 |
| P0050 | 8.14 | 6.85 | 5.23 | 0.76 | 0.48 | 2.61 | 0.68 | 2.77 | 0.65 |
| P0051 | 7.35 | 4.40 | 3.29 | 0.75 | 0.57 | 1.64 | 0.47 | 2.28 | 0.28 |
| P0052 | 10.18 | 7.67 | 5.70 | 1.26 | 0.87 | 2.90 | 0.80 | 2.24 | 0.33 |
| P0120A | 10.80 | 2.92 | 2.51 | 0.82 | 0.68 | 1.23 | 0.48 | 4.93 | 0.19 |
| P0320A | 8.13 | 2.81 | 1.99 | 0.71 | 0.78 | 0.75 | 0.48 | 3.60 | 0.10 |
| P0252 | 9.26 | 6.78 | 5.35 | 1.50 | 0.49 | 2.88 | 0.52 | 2.61 | 0.31 |
| P1125 | 10.12 | 3.94 | 2.89 | 0.62 | 0.64 | 1.62 | 0.62 | 3.20 | 0.26 |
| P0625 | 7.83 | 4.19 | 2.51 | 1.18 | 0.81 | 1.93 | 0.64 | 5.37 | 0.29 |
| P1126 | 4.08 | 2.71 | 1.57 | 0.49 | 0.84 | 1.25 | 0.58 | 3.16 | 0.13 |

Values are RMS millimetres. Across speakers, mean RMS neutral → jaw-only → full was lip **7.85 → 4.41 → 3.14**, brow **1.94 → 1.94 → 0.85**, lid **2.03 → 2.03 → 0.66**, cheek **2.33 → 2.33 → 1.64**, nose **0.65 → 0.65 → 0.55**, and chin **11.27 → 4.08 → 3.35**. Outer aperture delta was **8.85 → 1.25 → 0.25 mm**, while mouth width delta was **4.38 → 4.38 → 2.05 mm**. Every region improved over jaw-only for all 12 speakers. Full metrics for all baselines and speakers are in `pilot.json`. The fresh held-out speakers P0071 and P1127 produced **4.03 mm** and **2.63 mm** full lip RMS respectively. Pointwise geometry does not certify individual phonemes, neutral lip seals or expression likeness.

| Behavior | Classification | Evidence |
|---|---|---|
| Nodding, shaking, tilting | Faithfully reproduced within reach | Correct axis and sign and near-zero geometric FK error. Limits and simulated latency reduce some extreme motion. |
| Independent gaze | Faithfully reproduced within reach | Separate eye, convergence/divergence and combined head tests. P1125 remains unverified against original gaze. |
| Smiles, frowns, asymmetric corners | Approximately reproduced | Synthetic +3.60 mm bilateral corner target produced +2.97 mm. −3.60 mm produced −2.54 mm. Asymmetric probe retained opposite signs. |
| Brows and cheek raises | Approximately reproduced | +2.69 mm brow target yielded +2.30–2.34 mm. A cheek target yielded +3.44/+3.46 mm. |
| Blink | Faithfully reproduced for a verified full-closure input | A synthetic FLAME eye-gap closure produced 0.798 rad on both lids, and Kian's 3×3 iris ray test found both occluded. The visible P1125 blink remains unverified in the fitted source, which retained 66–84% of neutral eye gap around closure. |
| Squinting, rounding, lip and combined motion | Approximately reproduced | Signed actuator-group and geometry probes work. One upper lid per side and limited lip sliders cannot reproduce all shape components. |
| Fast articulation | Poorly reproduced | Shape, actuation, and source timing limitations compound. Closed-mouth phoneme accuracy and lip seal are unverified due to source data limitations. |
| Listening and speaking/listening transitions | Approximately reproduced | The rig preserves continuous fitted motion across activity and partner turns. Naturalness and intended nonverbal reactions remain unverified due to source data limitations. |
| Lower-lid-only action, tongue motion, dedicated pucker, eye torsion, independent jaw translation and blushing | Unsupported by the simulator | No corresponding independent joints. |

## Audio-to-face cause and uncertainty

1. **Original media and UniLS audio.** Compared four 1-second embedded AAC excerpts directly with the cached 16 kHz UniLS waveforms. All aligned at **0 samples** with correlation above **0.999998**. This corroborates the Phase 2 fifth window and its original container clocks. The standalone Meta WAV's offset remains a separate representation. Original P0320A image PTS were read directly from the 30 Hz source container. External capture-level A/V calibration marks were unavailable. The video, audio and release offsets are verified at the public media clock. Speech envelope and aperture need not agree frame-for-frame.
2. **UniLS motion and mesh.** Cached and refetched validation arrays agree byte-for-byte. The prepared 25 Hz timestamps and audio indices 640 samples/frame are exact. Reconstruction agrees with independent skinning. The public release lacks a per-frame log linking fitted motion to original video frame IDs. A tracker-only offset remains unobservable directly.
3. **Registration and landmarks.** Compared signed inner and outer lip separation, width normalized by canthus distance, and lip velocity. Repeated with fixed frontal projection, fitted upper-face weak-perspective projection, and upper-face per-frame similarity. Held lips out of camera fitting. The 40 ms grid covered ±400 ms. Block-resample intervals use 200 samples of contiguous 320 ms blocks, a descriptive sensitivity analysis in short windows.
4. **Full adaptor and rendering.** The alignment ambiguity already appears on the decoded FLAME mesh, before Kian. Kian's dynamic lag is separately measured below the A/V mux. In 25 and 30 FPS synthetic recordings, all six stereo chirps per video decoded at the exact intended sample index, including near the tail. First visible movement was 0.480 and 0.467 s for a command beginning at source frame 12 (0.480 s, with Phase 1 interpolating into the transition). Both container clocks start at zero, with correct video frame presentation order and no duplicate or missing timestamps. Across 12 full conversation MP4s, all 72 original-audio anchors matched the final AAC channels at zero samples, with minimum correlation 0.9954.

| Source window | Own / partner VAD frames | Inner-gap r at zero | Best r and offset | Descriptive 95% peak-lag range |
|---|---:|---:|---:|---:|
| P0120A, 34.0–38.5 s | 96 / 34 | 0.155 | 0.189 at −320 ms | −400 to +160 ms |
| P0120A, 43.0–46.5 s | 14 / 75 | 0.047 | 0.323 at +160 ms | −120 to +400 ms |
| P0320A, 37.0–38.5 s | 18 / 28 | 0.134 | 0.474 at +80 ms | −240 to +360 ms |
| P0320A, 45.0–46.5 s | 38 / 0 | −0.419 | 0.026 at +400 ms | −320 to +400 ms |

Positive offset compares the indexed FLAME frame with later original video. The wider range replaced one previously reported peak at +40 ms with a marginal −320 ms peak. In P0320A's negative excerpt, the earlier ±200 ms result stayed negative and the wider search only yielded 0.026 at its upper boundary. In this excerpt outer aperture preferred +320 ms, mouth width −120 ms and lip velocity −80 ms. For P0320A at 37 s, the outer-gap best result was 0.733 at zero, while inner gap preferred +80 ms. The indicators disagree within excerpts as well as between them.

**The key diagnostic changes the interpretation of the negative result.** At P0320A source PTS **45.000 and 45.133 s**, original images visibly show an open mouth, but Meta keypoints give **zero** inner gap at both times. The projected FLAME gap was **0.216 / 0.263** in units of mouth width. At **45.800 s** the source looks nearly closed, while Meta keypoints suggest **0.222** and FLAME gives **0**. These are manually selected checks on clear frames, not a replacement timing benchmark. Original images at some times were blocky, and the detector's width trace visibly jittered. The low correlation is therefore partly attributable to the 2D reference measurement and cannot by itself locate a faulty FLAME frame. P1125 is a different case: original footage visibly closes the eye, while the reconstructed FLAME remains appreciably open. Its gaze excursion was present in native rotation vectors and survived proper SO(3) decoding. Its real ocular angle and the exact fitter failure mechanism are still unknown. Keep P1125 out of gaze calibration and affected training supervision.

**Decision:** no global shift. Before training, obtain a trustworthy, independently aligned lip reference on a small speaking subset and recheck fit quality and phonetic motion against the actual source. Corrected tracking or different compatible source data may be necessary if that check confirms inadequacy. Also keep S0032/P0049 out of positive speaking supervision as previously documented. [Meta original paper and collection method](https://arxiv.org/html/2506.22554) · [Phase 2 source and transfer evidence](../real_motion/VERIFICATION.md).

## Fixes, reproducibility and deliverables

- Added exact prepared-clock and participant-window validation, including fatal errors on missing/duplicate timestamps and duplicate participants. Isolated each configured FLAME decoder root so a previously cached module cannot silently load elsewhere. Added named-axis/type validation so an altered 27-actuator rig rejects. None changed calibration, piloted target values or source files.
- Edge runs included unsupported extreme rotations, 641 frames, single frames, rolling windows and changing identities. Repeat same input was exact. Frame-wise vs sequence max difference **2.39e-7 native units**. A warm CPU frame measured **3.78 ms median / 5.55 ms p95** on Jiachen with two thread caps. This measures the adaptor alone. It does not validate whole-system streaming, physical hardware or future output distributions.
- Phase 0 demo passed with all 27 controls and no detected self-contacts. Phase 1 timing tests gave **112 frames / 4.48 s** at 25 FPS and **135 frames / 4.50 s** at 30 FPS. Conversation renders gave 400 frames / 16 s, stereo or documented excerpt mono. The numerical test inspects decoded PTS. Reviewed fresh, rapid-speech, listening, jaw/group, P1125 and poorly aligned original-vs-fit frames. Some sparse-source FFmpeg probes and EGL hardware discovery emitted warnings. Requested original frame PTS and software-rendered outputs were verified independently. The final refinement used software rendering and CPU model reconstruction.
- Original raw/prepared pilot files and manifest matched their SHA-256 snapshots. Refetched four participant records (validation and fresh held-out S1322) in **3,529,616 bytes** of LMDB ranges. Both preprocessed outputs reproduced byte-for-byte. Two full runs on fresh S1322 matched both actuator NPZs, both mesh/landmark outputs, and WAV byte-for-byte. The canonical validation output matched the refetched one. Both final pairs were played and rendered. The original runtime XML/skins and FLAME asset remain excluded from Git where they are generated or licensed.

### Reproduce on Jiachen

The licensed official asset and pinned decoder should already be present. Paths below start at `~/vera`. The saved `integration-manifest.json` uses the pinned Phase 2 release and an untouched held-out pair chosen by `prepare select --extend faceplex/real_motion/pilot.json --train 3 --val 1 --test 3`. Source sparse MP4s are the bounded caches documented in the Phase 2 verification. The report and tests do not contain licensed model weights or recording data.

~~~bash
py=.venv-gpu/bin/python
render_py=faceplex/.venv/bin/python
audit=data/faceplex/phase3/verification
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json LP_NUM_THREADS=2

"$py" -m unittest -v faceplex.adaptor.test_verify
"$py" -m faceplex.adaptor.verify_pilot
"$render_py" -W error::ResourceWarning -m unittest -v faceplex.real_motion.test_verify
"$render_py" -m faceplex.real_motion.verify --output "$audit/phase2-regression"
"$render_py" faceplex/simulator/demo.py --headless

raw="$audit/raw-integration"
"$render_py" -m faceplex.real_motion.prepare --root "$raw" fetch --manifest "$audit/integration-manifest.json" --max-mib 12
"$render_py" -m faceplex.real_motion.prepare --root "$raw" prepare --manifest "$audit/integration-manifest.json"
for part in val test; do
  "$py" -m faceplex.adaptor.physical "$raw"/prepared/"$part"/*.npz "$audit/integration-$part" --raw "$raw/raw/records"
  "$render_py" -m faceplex.adaptor.render_pair "$audit/integration-$part" --size 300
done
"$py" -m faceplex.adaptor.physical "$raw"/prepared/test/*.npz "$audit/integration-test-repeat" --raw "$raw/raw/records"
for file in speaker-a.npz speaker-b.npz flame-a.npz flame-b.npz conversation.wav; do
  cmp "$audit/integration-test/$file" "$audit/integration-test-repeat/$file"
done
"$py" -m faceplex.adaptor.verify_pilot --root "$raw" --manifest "$audit/integration-manifest.json" --output "$audit/integration-metrics"
"$render_py" -m faceplex.adaptor.verify_sync
"$render_py" -m faceplex.adaptor.verify_media
sha256sum -c "$audit/source-before.sha256"
~~~

### Watch on the Mac

Prioritize the fresh held-out dialogue, the same-clock negative-aperture example and the gaze probe. The audit directory on Jiachen also contains `pilot.json`, `integration-metrics/pilot.json`, `sync.json`, `sync-metrics.png`, `media.json`, the acceptance criteria, and the before/after logs.

~~~bash
dest=~/Downloads/vera-phase3-verification
mkdir -p "$dest"
src='jiachen:~/vera/data/faceplex/phase3'
scp "$src/verification/integration-test/flame-vs-kian.mp4" "$dest/fresh-flame-vs-kian.mp4"
scp "$src/verification/negative-aperture-comparison.mp4" \
    "$src/verification/gaze-reference-vs-kian.mp4" "$src/verification/sync-metrics.png" \
    "$src/validation/actuator-groups.mp4" "$src/validation/human-vs-flame-vs-kian.mp4" \
    "$src/eye-review/p1125-eye-source-vs-fit.mp4" "$dest/"
open "$dest/fresh-flame-vs-kian.mp4" "$dest/negative-aperture-comparison.mp4"
~~~

## Readiness

- **Phase 4 feature extraction:** Ready for interface and timeline development when approved. Preserve paired audio, alignment provenance, and the flagged reference intervals. Cached features alone cannot fix real fit quality.
- **Pilot motion training:** Suitable for bounded motion-only pipeline and overfit checks on vetted motion, subject to approval. Six pilot pairs and heterogeneous tracking quality are insufficient to approve a generalizable or audio-conditioned training run.
- **Lip-sync training:** Blocked. Highest priority is a trustworthy independently synchronized face reference and corrected or replaced targets where needed. Next are Kian's 40–80 ms pilot jaw lag and its rapid-motion limits, then the unreachable-rotation branch behavior and facial-shape saturation. A future model should use an explicit native UniLS convention, retain raw identity/shape and phase-validity metadata when available, and validate reachable head/gaze inputs. No Phase 4 or training ran.

## Lip-closure follow-up

**PASS WITH LIMITATIONS for geometric reference playback. Lip-sync supervision remains blocked.** The revised adaptor preserves considerably more central lip closure and reduces sampled overlap. It still misses short bilabial closures and trades some outer-lip shape accuracy for better aperture.

### Where closure fails

- **Original video and audio.** Inspected 30 FPS frames in native crops around the Meta word timestamps. “Put” showed no resolved inner-lip opening at 6.633 and 6.667 s, and “booked” at 9.433 and 9.467 s (S1322/P0071). The aperture reopened through the vowels. “Month” (P0120A) and the “Mm” listening response (P0045) provided separate /m/ observations. P0320A had slight openings or releases in the sampled “my membership” frames and was useful as a near-closure comparison. The manual labels are visual and have one video frame of timing and pixel-resolution uncertainty. They do not give metric 3D separation. Five 0.6-second original embedded-audio windows matched the prepared WAV at **0 of 16,000 samples** shift with correlation ≥0.99997. This verifies audio-to-audio alignment. [Meta dataset and transcripts](https://huggingface.co/datasets/facebook/seamless-interaction/blob/main/README.md) · [Bilabial closure measurements](https://pmc.ncbi.nlm.nih.gov/articles/PMC7509306/).
- **Raw UniLS and FLAME.** Native jaw rotation and all 100 expression coefficients were decoded together using the original identity and independent timestamps. The raw jaw scalar alone cannot measure lip contact. Head-local DECA inner-lip landmarks agreed with the approach to closure in the /p/ and /b/ intervals. Synthetic sagittal mesh slices confirmed that the marked inner surfaces come together and overlap slightly in generic neutral FLAME. Some human closures were only near-closures or appeared on an earlier or later 25 FPS frame in FLAME, including “Mm.” The source geometry therefore carries some closure, with fit and timing discrepancies that precede retargeting. Negative FLAME aperture means projected overlap, which is capped at zero when computing the physical target.
- **Commanded Kian pose.** The landmark-only fit used the outer vermilion and mouth corners. It minimized average point displacement without measuring contact at the seam. This left gaps even on frames with closure in the source fit. The rig uses an already sealed neutral scan. The fit needed to preserve that geometry on near-closed source frames.
- **Simulated Kian pose.** The jaw can settle into a seal from the existing neutral target. At joint minimum, the skin actually crosses by about **1.8 mm** at the central rim, so driving to the limit is unsuitable. Neutral measured −0.17 to −0.14 mm vertically with less than 0.39 mm depth separation. A small lip-only adjustment stayed closed, and a coordinated jaw/lip static test settled at a maximum gap of **0.462 mm**. By contrast, when starting at 0.15 rad jaw opening, commanded holds of 40, 80, 120 and 200 ms missed complete closure. On the 400 ms jaw-to-neutral hold it first closed **172 ms** after the target frame and remained closed for 214 ms. The alternative coordinated target in that test reached 0.526 mm, just outside tolerance. Pilot jaw lag remained **40–80 ms**. Exact force/contact at the scan does not exist in the simulator. These are geometric closure tests of the deformed visual lips.
- **Rendered image.** The closed neutral pose is visible in the actuator video. A residual side slit can remain when the centre qualifies as closed, especially from a turned head. Lip separation is measurable before rendering. Final media timings and output audio match the input frames and waveform, so encoding does not explain the missing closures.

| Audited human frame | FLAME central gap, mm | Kian before command / actual, mm | Kian corrected command / actual, mm |
|---|---:|---:|---:|
| P0120A 43.033 s, near /m/ in “month” | 0.48 | 6.59 / 8.80 | 2.10 / 7.14 |
| P0045 236.500 s, “Mm” | 0.80 | 3.58 / 4.77 | 1.07 / 2.99 |
| P0071 6.633 s, /p/ in “put” | −2.09 | 1.31 / 5.48 | 0.38 / 4.06 |
| P0071 9.467 s, /b/ in “booked” | −0.94 | 3.14 / 4.64 | 1.23 / 2.91 |
| P0320A 45.967 s, “membership” | −0.65 | 4.32 / 4.47 | 2.13 / 2.34 |
| P0071 9.800 s, smile while speaking | 8.91 | 9.17 / 8.71 | 9.17 / 8.70 |

The nearest prepared timestamp differs from the cited human frame by up to 20 ms on the 25 FPS grid. The table uses the widest signed central gap. It does not classify closure at the mouth corners. Full per-frame measurements, source timestamps and nearby geometry are in `source-lip-audit.json`.

### Correction and verification

The original bounded outer-landmark fit runs first. For FLAME central gaps up to 0.5 mm the correction gives full weight to preserving contact, and its influence drops smoothly to zero at 2 mm. It measures three FLAME inner-lip gaps and Kian's corresponding skinned seam. The Kian points come from the shared outer/oral scan boundary, with the opposed rims distinguished by jaw skinning influence. Sparse kinematics agreed with the full MuJoCo deformed surface within **0.051 μm** on twelve combined poses.

The secondary bounded solve adjusts the six lip slides by at most 2 mm each and allows the jaw to approach neutral by at most 0.04 rad. It penalizes departures from the old pose and depth displacement. Seven rim stations keep corrected targets above clearance derived from the sealed neutral scan where feasible and guard against deepening existing overlap. The phase keeps source times, joint limits, simulator geometry and servo settings. The correction uses no sound or phoneme labels. Calibration uses isolated geometry probes and neutral geometry. The six pilot pairs and the fresh S1322 pair are evaluation only. The landmark-only path is retained as `--baseline` and reproduced archived commands to **4.8e−18** native units.

**Closure tolerance.** All three stations spanning ±10 mm must have a vertical separation within ±0.5 mm and depth mismatch at most 2 mm. This is a visual contact tolerance above the neutral scan seam variation. The wider diagnostic applies the same tolerance at seven stations spanning ±17 mm. Signed gaps below −0.5 mm are overlap proxies. The wider check and cross-section plots sample the actual deformed surface. They do not establish freedom from triangle intersections over the entire lip surface.

| Metric across 5,600 frames, 14 tracks | Before | Corrected |
|---|---:|---:|
| Mean central aperture error against scaled FLAME, commanded / actual | 2.16 / 2.32 mm | 1.63 / 1.80 mm |
| Mean widest actual gap on 1,938 FLAME near-closure frames | 2.28 mm | 1.08 mm |
| Minimum widest actual signed central gap | −0.83 mm | −0.39 mm |
| Actual central closure on FLAME near-closure frames | 62 / 1,938 | 753 / 1,938 |
| Actual wider-rim closure on source near-closure frames | 0 / 1,938 | 70 / 1,938 |
| Actual central closure on 236 source-near-closure frames marked speaking | 0 / 236 | 21 / 236 |
| Actual central closure events / total duration, all frames | 8 / 2.56 s | 38 / 30.52 s |
| Median absolute onset error against overlapping FLAME closure events | 280 ms, 5 events | 200 ms, 22 events |
| Actual central / wider station overlap frames | 91 / 362 | 0 / 277 |
| Outer lip landmark RMS, mean of per-track RMS | 3.16 mm | 3.39 mm |
| Mouth width delta RMS | 2.03 mm | 2.03 mm |
| Frames with a lip slide at a limit | 588 | 811 |
| Actual jaw tracking MAE, mean of per-track MAE | 0.0097 rad | 0.0103 rad |

The aggregate includes the flagged S0032 quiet pair for geometry. Outside that pair, matched central closure improved from **5 to 203** of 1,269 frames. Test-split mean actual aperture error dropped from 2.32 to 1.79 mm and the fresh S1322 pair from 2.04 to 1.54 mm. S1322 gained nine central closure frames and no wider-rim simulated closures. The two S1304 validation tracks remained above the 0.5 mm tolerance even as mean actual error improved from 3.56 to 3.16 mm. One P1125 central closure frame was lost. The 200 ms timing statistic compares different sets of matched events and includes slow and quiet closures. It does not establish bilabial timing accuracy.

Brows, lids, cheeks, nose and mouth-corner width retained their measured kinematic results. Outer-lip RMS, chin RMS (3.19 to 3.39 mm) and slide saturation quantify the trade-off. Kian reported zero collision-proxy contacts and zero simulation warnings. Several trajectories still exhibit lateral overlap in the sampled surfaces. Worst lateral depth of signed vertical overlap was about 1.87 mm both before and after. That residual and the increased saturation keep this a geometry improvement with limitations.

The 19 Phase 3 regressions passed, including sparse versus full skin geometry, reachable static closure, isolated head/eye behavior, exact neutral, frame/window reproducibility, and checked bounds. The original timing regression passed with synthetic stereo chirps at 25 and 30 FPS. Early tests exposed both a jaw-minimum regression and lateral overclosure in the first jaw/lip correction. Constraining jaw travel toward neutral and adding the wider clearance guard addressed those failures. A later check exposed one-frame lip-slide reversals up to 8.63 mm in the uncapped correction. Capping the local slide correction at 2 mm restored the original 5.11 mm maximum. The 95th percentile rose from 0.58 to 0.89 mm. The constrained solver logged trial steps at the bounds in the earlier uncapped runs. When that solver cannot certify a candidate, the update is shortened to the first feasible clearance plane. The sparse source reader also reports decode errors when probing unfetched video packets. The selected source excerpt and all finished MP4 frames decoded successfully.

### Reproduce and inspect

Run from `~/vera` on Jiachen. The inputs are the frozen Phase 2 pilot, S1322 from the Phase 3 fresh integration check, and bounded Meta source extracts. No new motion fits or dataset changes are needed.

~~~bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
.venv-gpu/bin/python -m unittest -v faceplex.adaptor.test_verify
.venv-gpu/bin/python -m faceplex.adaptor.verify_lip_closure
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl .venv-gpu/bin/python -m faceplex.adaptor.render_lip_review
~~~

Generated traces, waveform/landmark audits, cross-section images and logs are under `/media/Data/vera/rthakur/data/faceplex/phase3/lip-closure/`. The `videos/` directory contains these five reviews.

| Video | Contents |
|---|---|
| `lip-closure-before-vs-after.mp4` | P0045 listening, “Mm” and closed-mouth smile |
| `human-vs-flame-vs-kian-corrected.mp4` | P0320A original video, reconstruction and corrected simulator on a shared timeline |
| `lip-closure-actuator-test.mp4` | Neutral seal and timed closure holds with silence |
| `rapid-speech-before-vs-after.mp4` | P0071 /p/ and /b/ with rapid opening and closing |
| `lip-closure-held-out-conversation.mp4` | Full S1322 excerpt with both original audio channels and P0071 shown |

All are 25 FPS with consecutive timestamps and live aperture plots. Strict FFmpeg decode passed for all five videos. The final waveform checks found a zero-sample mux offset in every speech track, including both channels of the held-out video. Start with the actuator test for the rig's actual closure and the rapid-speech comparison for the remaining timing failure. The correction resolves part of the retargeting error. Source timing and tracking issues and actuator lag still block lip-sync training.

The [lip-closure bottleneck audit](LIP_BOTTLENECK.md) separately measures source fit, kinematic retargeting and jaw dynamics. Its bounded objective and controller experiments are isolated from the current adaptor and simulator. The training blocker remains.
