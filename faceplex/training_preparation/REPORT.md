# Phase 10A verification and training recommendation

**Phase 10A preparation and pilots are complete. Full-scale Phase 10B is held.** The training pipeline is operational on one or two GPUs. No oral supervision passed the gate, the expanded router overreacts, and the transformer still trails the matched MLP on the measured real motion. The remaining blockers concern data quality and model behavior.

## Articulation

**Jaw and expression supervision remain disabled.** The exact discrete jaw search and regularized linear expression solve removed the iterative fitting cap from Phase 7.5. Across six original held-out utterances, the new fit matched 59/62 independently identified vowel openings. Its median of per-clip aperture errors was 0.696 mm, compared with 0.604 mm in Phase 7.5. Median mouth RMS was 0.953 mm versus 0.945 mm previously. Thus the convergence change did not improve the held-out reconstruction metrics. The same VOCASET source geometry previously yielded 47/62 openings with pretrained UniLS; that comparison used the same speech and reference geometry.

The fit models expression at each of 33 jaw angles from 0 to 0.32 rad. The jaw sequence minimizes weighted vertex reconstruction and a discrete temporal penalty. It has no optimization iteration cap. It reached no upper jaw bound in the eight evaluated clips. With the temporal penalty, median native jaw second difference fell from 0.00876 to 0.00537 rad/frame² across the held-out clips. This stability alone did not establish accurate independent jaw control.

| Held-out speaker | Full fit mouth RMS, median | Full fit central aperture error, median | Vowel openings | Central aperture error using only coefficient directions stable in the first audit | Central aperture error after a constrained refit |
|---|---:|---:|---:|---:|---:|
| A | 0.759 mm | 0.417 mm | 29/30 | 0.835 mm | 0.689 mm |
| B | 1.106 mm | 0.977 mm | 30/32 | 1.667 mm | 1.465 mm |

The objective-change jaw 90th-percentile sensitivity was 0.010 rad for both speakers, and jaw/chin correlations were 0.792 and 0.855. After excluding poorly recovered directions, speaker B exceeded the 1 mm aperture threshold. A further gate on six untouched utterances used only interior, forced-aligned vowel openings and the stable expression subset frozen in the previous audit. With the full geometry, coefficient agreement and consecutive-frame requirements, **0 frames qualified for either speaker**. Several individual in-vowel apertures passed without these additional requirements. This leaves useful geometric opening evidence, but no independently validated jaw/expression training target. The private videos compare native captures, both FLAME fits and Kian's physics replay under the same audio.

The source was evaluated at 60 Hz and on the original 25 Hz clock. There were 21 native frames satisfying the three-station contact proxy across the clips, and 3 remained contact in the 60 Hz fit at those same frames. The native contacts fell into 19 scheduled 25 Hz bins, with 4 contacts on the fitted 25 Hz grid. There were two independently located bilabial contact events in the native source. Sub-frame contact evidence is recorded separately. Picking the most closed frame in each bin would spread some 16.7 ms events over 40 ms, while the coefficient and signed contact errors would persist. No offset, imposed contact, phoneme-conditioned correction, or output frame-rate change was applied. [VOCASET Phase 7.5 evidence](../lip_sync/VOCASET.md) · [Phase 10A gate](ARTICULATION_GATE.md)

## Data sources, masks and split policy

- **Real conversational motion.** Extended the pinned UniLS-Talk manifest from 6 to 34 paired segments using targeted byte ranges (49.1 MB of compressed upstream data). The 22/5/7 allocation preserves the earlier frozen splits. The selection reserved all published evaluation speaker and conversation IDs from training. The 16-second windows preserve the dataset clock and participant pairing. Audit files include audio level/activity agreement, paired audio similarity, and head/gaze excursions. Historical P0049 and P1125 restrictions are retained. This is a quality screen for weak pose and gaze only. Absolute upstream audio-to-face timing remains unverified.
- **Synthetic speaking.** Two pretrained PersonaPlex sessions produce separate 16 kHz tracks without microphones. Run UniLS for each role and rank candidate geometry, pose/gaze plausibility and PLRS against identical audio windows at zero and ±400 ms. The first five clips use 12 seeds per role and subsequent clips use four per role to keep the pilot bounded. A higher PLRS or a more open mouth during speech is insufficient evidence of lip contact, correct phonemes or physical audio-to-face sync.
- **SemReact.** Qwen 14B produced both sides' dialogue and checked the intended avatar reaction blind on each sentence. This verifies model agreement, without independent human ground truth. Kokoro rendered separate alternating tracks. UniLS provides the base motion, and the existing two analytic variants generate reusable verified head offsets. Dialogue, role, repeated audio and motion realization stay in the same split. Real CCDb-HG augmentation stays blocked by the Phase 7 licensing/access issue, so all new style references are derived from training-only synthetic gesture deltas. SemReact includes no overlapping speech. [Phase 7 access report](../semreact/README.md)

The 108 generated SemReact scripts used 30 scenarios. Complete scripts and scenarios were split-disjoint. The blind verifier disagreed with 227 of 333 explicitly proposed idle sentences. Their conflicting idle spans were treated as unknown, while quiet periods still provided idle targets. A held-out unigram diagnostic predicted sentence-level reactions at 38.9% macro recall, including 64.3% recall for nod and 0% for shake. This shows some lexical predictability and supports treating the labels as weak semantic evidence. The frame-level router evaluation is a separate test.

| Source | Prepared | Admitted to the packed corpus | Storage before packing |
|---|---:|---:|---:|
| UniLS-Talk real | 34 pairs, 544 s | 25 pairs, 400 s (18 train, 3 validation, 4 test) | 223 MB |
| PersonaPlex and UniLS speaking | 100 pairs, 1,280 s | 95 pairs, 1,216 s (77 train, 9 validation, 9 test) | 649 MB |
| New SemReact | 111 dialogues, 2,790.64 s | 111 dialogues (86 train, 12 validation, 13 test) | 1.10 GB |
| VOCASET | 12 distinct utterances assessed across the fitting and coefficient checks | 0 | Private diagnostics only |

The 451 packed participant tracks occupy 983 MB. This includes earlier SemReact examples and two training motion realizations per dialogue. The eligible training crop pools contain 3,420 real, 11,550 speaking and 26,608 SemReact crop starts, with overlap between starts. Only the seven head and gaze channels have approved targets. The generator uses the verified head offsets in SemReact and weak pose fits in real and synthetic speaking data.

Real feature extraction ran at 15.8 audio seconds per GPU second. Speaking self-play took a median 11.95 s per 12.8 s dialogue (20.34 GB peak allocated). It yielded 70.52 s of overlapping activity and 480.36 s of simultaneous quiet across the 100 dialogues. Ranking took a median 5.02 s for four seeds and 14.34 s for twelve per role. The selected motion raised median speaking/quiet aperture contrast from 1.18 to 2.54 mm and reduced the median fraction of lip overlap from 5.6% to 2.8%. Yet one or both 400 ms shifts still beat zero-offset PLRS for 110 of 200 selected tracks. There is no basis to enable articulation from these scores. Five conversations failed the paired activity gate. The 111 SemReact dialogues include three accepted cases from four targeted shake scenarios. The extension produced two held-out speaking shakes, and validation still has zero usable shake frames after the state and gesture masks.

## Trainer and controlled comparisons

The mixed trainer uses frozen 4096D BF16 caches, sample-specific masks, per-source balancing and rare state-by-reaction crop sampling. It trains the 36.6M-parameter Phase 8 motion generator and Phase 9 causal router jointly. Each training item uses eight history frames plus two eight-frame target chunks. Optimizer changes are checkpointed atomically, and the training step uniquely seeds the sampler and flow path on each rank. Four-step CPU and CUDA BF16 controls resumed from step two with 208 model tensors and all optimizer tensors bitwise equal to their respective uninterrupted runs. Deterministic CUDA exposed a broadcast-indexing assertion in the pinned Torch build. Explicit group concatenation preserves the same 108-column order without that operation. Sixteen architecture, routing, data-policy, SemReact and synthetic-pipeline regression tests passed. The paper's default rolling schedule is used in both transformer training runs. The temporal ablation adds losses on valid velocity and acceleration, and the inference probes change only Euler subdivision or replace emitted history with past reference history. All options hold unsupervised motion coordinates at neutral in the pilot videos. [FacePlex v2, Sections 3.3–3.4 and Appendix D](https://arxiv.org/pdf/2606.30145v2)


Both 350-step transformers started from V2 and saw identical source, crop and flow-noise draws. The randomly initialized MLP used the same data, conditioning and coordinate masks. The standard and temporal runs reduced masked normalized clean-motion validation MSE from 1.023 to 0.235 and 0.224. The matched MLP decreased from 2.354 to 1.566 on teacher-history crops. These values measure different training objectives and histories. The rolling held-out comparison below is the deployment-relevant measure. Motion used the paper's peak LR and router parameters used 4× that LR for the short pilot.

### Held-out router

All 13 new test dialogues were excluded from training and validation. The raw test event distribution comprises 16 nods, 5 shakes and 12 tilts at the annotation stage. After the released state and reaction masks, 29 events remained for the frame-level analysis. Only confirmed predictions enter the table.

| Metric | V2 | Phase 10A temporal |
|---|---:|---:|
| Macro reaction recall | 32.5% | 53.5% |
| Idle recall | 97.0% | 70.7% |
| Nod recall / precision | 0.8% / 13.0% | 79.6% / 21.9% |
| Shake recall / precision | 18.7% / 88.5% | 28.5% / 9.7% |
| Tilt recall / precision | 13.3% / 14.0% | 35.0% / 21.7% |
| Speaking/listening accuracy | 82.3% | 89.7% |
| Matched events | 4/29 | 18/29 |
| Median absolute onset error on matched events | 460 ms | 160 ms |
| False reaction events | 9 | 71 |
| False predictions on verified idle frames | 152/5,120 | 1,499/5,120 |

The router learned measurable behavior beyond idle in the held-out synthetic domain. The false-reaction rate reached 29.3%, and reaction precision stayed low, so this is insufficient for autonomous production use. These tests use the same generator family and voices as the SemReact training process and provide no proof of transfer to natural speech or human reaction timing.

### Held-out motion and jitter

These are paired 10-second rolling windows. The diagnostic using reference history feeds previously recorded output back into the next prediction and is an oracle, unsuitable for deployment. They share speech, persona, sampling seed and control conditions within each comparison. Metrics use only approved coordinates and the head columns here are reported in physical angular units. Three independent SemReact windows are scored against analytic head offsets.

| Source and mode | Head MAE | Head acceleration RMS |
|---|---:|---:|
| Real (two original test pairs), V2 | 6.63° | 87.54 rad/s² |
| Real, Phase 10A standard | 7.94° | 55.97 rad/s² |
| Real, Phase 10A temporal | 8.06° | 50.80 rad/s² |
| Real, matched MLP | 6.08° | 40.03 rad/s² |
| Real, temporal plus oracle history | 6.49° | 49.40 rad/s² |
| SemReact, V2 automatic | 4.40° | 116.02 rad/s² |
| SemReact, Phase 10A standard automatic | 4.03° | 93.72 rad/s² |
| SemReact, Phase 10A temporal automatic | 3.92° | 88.44 rad/s² |
| SemReact, Phase 10A temporal all idle | 4.14° | 88.57 rad/s² |
| SemReact, Phase 10A temporal verified labels | 3.52° | 86.94 rad/s² |
| SemReact, matched MLP with verified labels | 1.96° | 32.48 rad/s² |

Reference head acceleration RMS was 4.20 rad/s² for the two real windows and 6.06 rad/s² for SemReact. Jitter fell after expanded training and the temporal objective gave a further small reduction. Real head error increased and generated acceleration remained much higher than reference. Verified reactions beat all-idle and automatic conditioning on the measured SemReact windows. Baseline MLP accuracy and acceleration were better in these comparisons.

Doubling Euler subdivisions for the validation-selected pilot increased real acceleration RMS from 50.80 to 53.18 rad/s² and SemReact verified-label acceleration from 86.94 to 88.26 rad/s². The rolling motion call took about 17.9 ms per 80 ms pair on one RTX 3090 Ti and about 35.1 ms with twice the Euler subdivisions. The MLP averaged about 0.53 ms per pair. Replacing the rolling history with validated past reference frames helped real angular accuracy and barely changed acceleration. These diagnostics support preserving the original denoising budget and caution against attributing the remaining jitter solely to Euler step size or history. Both models still produce excess head acceleration on real motion. Cached PersonaPlex feature generation, audio playback and live latency are separate from these timings.

The two additional real pairs introduced in Phase 10A reproduced the same pattern. Across all four real test windows, the temporal model reduced head acceleration RMS from 89.31 to 51.09 rad/s², a 43% drop, against a 4.44 rad/s² reference. V2, the temporal model and the matched MLP achieved head MAE of 7.17°, 8.32° and 6.45° and gaze MAE of 7.64°, 8.42° and 5.97° respectively. On the two new windows alone, head MAE was 7.71°, 8.59° and 6.82° respectively. The direction of the smoothing result transfers to the two new clips, while motion accuracy still favors the matched MLP.

### Reproducibility and video checks

The main tests are reproducible using the [Phase 10A commands](README.md). The frozen data receipt validates all 451 packed cache hashes, tensor shapes and masks, verifies conversation and speaker separation for real data, and checks session-fixed persona and masked gradients. Both training benchmark modes ran to completion. All five review videos passed 25 FPS, expected-frame-count and synchronized audio checks. Every assessed audio anchor had zero decoded sample offset. The synthetic review initially rejected an almost silent audio anchor with RMS 0.00022. The verification now checks near-silent windows for unexpected decoded energy instead of relying on a silence correlation, while still checking voiced audio for offset and agreement. Minimum measured waveform correlation across the five final videos was 0.99938. [Aggregate metrics and media checks](../outputs/phase10a/metrics.json) · [Training curves](../outputs/phase10a/training-curves.png) · [Dataset coverage and router results](../outputs/phase10a/coverage-and-reactions.png)

## Proposed Phase 10B scope

Keep the full run gated on articulation and held-out reaction performance. A practical next training increment, if approved separately, is 1,000 real pairs, 1,000 speaking dialogues and 1,000 SemReact dialogues, using the 45/22/30/3 proposal with articulation's 3% reserved until there are eligible samples. Renormalization without VOCASET gives approximately 46.4%, 22.7% and 30.9% of draws. Those are crop sampling probabilities. Increase rare speaking/listening shake and tilt coverage before locking evaluation, and annotate neutral and ambiguous contexts independently. Count unique dialogue crops at each expansion to report effective passes. Synthetic quality and absolute real alignment should be checked on the enlarged corpora before treating the resulting pilot curves as full-training evidence.

For a limited development run, use 12,000 optimizer steps, effective batch 64, BF16, AdamW with zero weight decay and `(0.9, 0.999)`, peak LR `5e-5`, 500 warmup steps, cosine decay to `5e-6` and clip the gradient norm at 1. This is 768,000 crop draws, including repeated and class-balanced draws. Use a microbatch of 16 per GPU with four accumulation steps on one GPU or two on each of two GPUs. Keep the pretrained backbone out of the trainer process. Do not prioritize the temporal loss solely on validation flow loss. Check physical-unit held-out head and gaze accuracy, acceleration and visible listening motion.

For a more faithful large-scale run, acquire approved, stronger real and speaking supervision before scaling. Aim for at least 10,000 real pairs and 10,000 diverse synthetic speaking pairs as practical proposed targets, and around the paper's 18,075 SemReact dialogues. Recover licensed CCDb-HG references if available. The paper reports three data sources and shard interleaving without fixed numeric mixture proportions. Use 100,000 steps at effective batch 128 from random initialization, with seed 1234, the paper learning-rate schedule, the asymmetric rolling solver, and a frozen PersonaPlex. This is 12.8M crop draws. Use the 4×/8× accumulation bench at microbatch 16 to estimate RTX 3090 Ti time. A larger-memory accelerator such as the paper's H200 would reduce accumulation and permit larger in-memory batches. [FacePlex v2, Appendix A.6 and D.5](https://arxiv.org/pdf/2606.30145v2)

### Measured compute and storage

| RTX 3090 Ti configuration | Effective batch | Steady optimizer steps/s | Rank 0 peak allocated | 100,000 steps at measured rate |
|---|---:|---:|---:|---:|
| One GPU, 16 × 8 accumulation | 128 | 1.84 | 1.03 GB | 15.1 h |
| Two GPUs, 16 × 4 accumulation per rank | 128 | 2.75 | 1.18 GB | 10.1 h |

These rates come from the second ten-step interval of each short BF16 benchmark. They exclude loading, validation and checkpoint writing. At batch 64, 12,000 steps project to roughly 0.9 h on one GPU and 0.6 h on two before overhead, assuming linear accumulation cost. Budget 1–1.3 h on one or 0.7–0.9 h on two for the practical run, and 17–21 h or 11.5–14 h respectively for the 100,000-step candidate. Disk cache misses, validation cadence and other workloads can change these estimates. Monitor available GPUs before launch. The current process uses cached states and need only hold the 36.6M trainable parameters, activations and optimizer state. Feature generation has a different peak, about 17–20 GB with PersonaPlex, and needs its own GPU time.

Using observed bytes per dialogue for source files, cached features and packed copies, allow 45–60 GB for a 1,000/1,000/1,000 corpus and checkpoints. Allow approximately 0.45–0.65 TB for a 10,000/10,000/18,075 corpus, depending on duration and artifact retention. These estimates exclude existing model weights and separately licensed audio and geometry archives. BF16 hidden states cost 102.4 kB per audio second for each role, and packing currently writes another copy. An exact-resume checkpoint takes 439 MB and its inference counterpart takes 146 MB. Keep only the useful periodic and best checkpoints when scaling.
