# Phase 10A.2 pilot report

**Geometry supervision and smoother motion are available for further pilots. Full training should wait.** The new mouth branch improves speech timing on held-out VOCASET geometry. Exact closure and unrestricted expression targets remain unverified. The calibrated router responds much less often to idle, but its recall misses the engineering target. Longer flow training improves motion acceleration far more than absolute pose error.

## 1. Speech articulation

Phase 10A's blocker was the requirement that separately recovered FLAME coefficients remain stable and preserve aperture when other directions are removed. The constrained fit on held-out speaker B reached 1.465 mm median aperture error against its 1 mm limit. Registration and skinning geometry can be accurate even when many jaw and expression vectors describe the same observed surface. Phase 10A.2 keeps the previous coefficient and exact-contact masks and supervises a different quantity, observed surface geometry.

The official VOCASET speaker split provided **144 training clips from eight speakers**, **16 validation clips from two**, and **16 test clips from two**. Sentence-number groups were disjoint as well. Data stayed at 25 Hz, on the prior independent 60 Hz scan and audio clocks, without a global shift. Timestamp, continuity, finite topology, gross displacement and signed overlap checks determine valid frames. Short native contacts which fall between 25 Hz samples are flagged and masked rather than turned into 40 ms closed targets. We used 13,598 of 15,496 train frames, 1,548 of 1,729 validation frames and 1,456 of 1,510 test frames. The registered template is used only to remove each identity's static offset. [VOCA author split and asset documentation](https://github.com/TimoBolkart/voca#vocaset)

The branch starts from raw acoustic features and predicts 100 bounded expression coefficients and the jaw X angle. It gets no FLAME coefficient labels. Exact differentiable jaw-only skinning supervises sampled lip vertices, inner and outer lip landmarks, chin, aperture and temporal changes. A sparse upper-face reconstruction term and coefficient penalty suppress unsupported deformation. Facial head rotation and gaze are still learned by the original FacePlex branch. Selected vertex geometry matched the full official FLAME decoder to within 0.022 micrometres in the parity probe. A focused test also verified gradients for jaw and expression.

The mel model used a 100 ms acoustic lookahead. The stronger alternative adds the first eight frozen layers of the existing XLS-R model in bounded windows, with a maximum 280 ms of recorded lookahead. This audio frontend and geometry-supervised branch are **departures from FacePlex**. Neither frontend treats VOCASET as a conversation. The branch is a candidate fallback where coefficient supervision is unavailable, with actual 25 Hz FLAME outputs and no simulator changes.

| Held-out VOCASET metric, mean over 16 utterances | Rest | Mel alone | Frozen XLS-R + mel | Integrated |
|---|---:|---:|---:|---:|
| Neutral-relative central aperture MAE | 7.73 mm | 3.94 mm | 3.37 mm | 3.62 mm |
| Direct central aperture MAE | 10.04 mm | 5.34 mm | 4.83 mm | 5.26 mm |
| Aperture correlation | 0.00 | 0.37 | 0.59 | 0.61 |
| Lip-width correlation | 0.00 | 0.28 | 0.49 | 0.50 |
| Lip landmark RMS after neutral alignment | 4.97 mm | 3.94 mm | 3.80 mm | 3.83 mm |
| Aperture change MAE | 1.92 mm/frame | 2.00 mm/frame | 1.84 mm/frame | 1.82 mm/frame |

Delaying the XLS-R feature track by 400 ms raised aperture error from 3.37 to 4.41 mm and dropped correlation from 0.59 to 0.02. Learned jaw excursion spans about 0.034 rad per held-out clip on average, with a concurrent lip-width signal. These results establish speech-conditioned lower-face motion, with weaker timing than the fitting oracle and limited jaw excursion. A mouth that stays open can score favorably on opening recall. The integrated model kept the mouth open on **114 of 182** valid near-closed frames and matched the vertical contact proxy on only **7 of 54** reference frames. The standalone XLS-R model scored 151 of 182 and 1 of 54 respectively. These are 25 Hz geometry proxies and cannot establish exact bilabial contact. Opening alone is insufficient for reliable lip-sync.

## 2. Reactions

The released Phase 10A head, a retrained hard-negative head and a factorized presence/type head were candidates. Training balanced confirmed non-idle examples with quiet and high-confidence wrong idle examples. Temperature, class thresholds, idle competition, confirmation, duration and cooldown were selected from **validation dialogues only**. No operational class threshold was chosen independently for shake because the existing validation masks leave no shake event. The best validation F1 subject to the idle budget selected temperature scaling and bounded confirmation on the original logits. Its threshold is 0.74 for all classes, with three confirming 80 ms steps, a 3–13-tick reaction length, and a five-tick cooldown. Neither the hard-negative nor the factorized head improved this validation result.

| Set and method | Event precision | Event recall | Event F1 | Idle false frames | Median absolute onset error |
|---|---:|---:|---:|---:|---:|
| Validation, Phase 10A | 17.0% | 88.2% | 28.6% | 29.2% | 240 ms |
| Validation, calibrated | 77.8% | 41.2% | 53.8% | 1.6% | 680 ms |
| Held-out, Phase 10A | 20.2% | 62.1% | 30.5% | 29.3% | 160 ms |
| Held-out, calibrated | 50.0% | 17.2% | 25.6% | 1.7% | 720 ms |

The calibrated head matched 5 of 29 held-out events. It satisfies the idle budget and misses 60% recall on validation by 18.8 percentage points. It sacrifices too many appropriate reactions and reacts late. The small, nod-heavy validation set is particularly weak for calibrating shake and tilt. Do not promote the calibrated head as the automatic router for full training. For the next experiment, first add independently verified, state-balanced validation dialogues containing shake, tilt, and near-miss idle contexts, then fit a validation-only onset gate using that coverage.

## 3. Motion stability and accuracy

Two bounded **1,600-step** BF16 continuations locally start from Phase 10A. Both use the same asymmetrical inference schedule, temporal losses, crops, noise and seed. One exposes the second training window to the first window's detached clean estimate on half of the draws, replacing only valid head/gaze coordinates. This addresses expected rolling-history mismatch and is an experimental deviation from the paper's clean-history training. Selection used validation rolling head MAE plus 0.01 times head acceleration RMS. It picked the rolling variant by a narrow margin. Longer training reduced clean validation error to roughly 0.10 from 0.22. [FacePlex v2 motion training and inference](https://arxiv.org/pdf/2606.30145v2)

| Model | Real head MAE | Real gaze MAE | Real head acceleration RMS | SemReact head MAE with verified labels |
|---|---:|---:|---:|---:|
| Phase 10A temporal | 8.32° | 8.42° | 51.09 rad/s² | 3.52° |
| Longer, clean history | 8.34° | 8.28° | 23.11 rad/s² | 2.57° |
| Longer, rolling exposure | 8.43° | 8.33° | 23.52 rad/s² | 2.58° |
| Integrated | 8.79° | 10.24° | 23.51 rad/s² | 2.65° |
| Matched MLP | 6.45° | 5.97° | 42.58 rad/s² | 1.96° |
| Recorded reference | — | — | 4.44 rad/s² | — |

The longer transformers reduce acceleration by roughly 54% on the four real test windows and improve analytic gesture accuracy on three new held-out SemReact windows. Real angular accuracy stays flat or worsens. Generated-history exposure did not provide a clear advantage over the clean-history control. The integrated run still moved at 2.80× recorded head RMS speed. This points to continued errors in absolute pose and temporal scale. The matched MLP remains the stronger real-motion accuracy baseline. Extra smoothing or additional Euler steps are unwarranted from these results.

## 4. Integration and recommendation

The integrated pilot ran 220 updates from the selected rolling generator and the geometry-supervised XLS-R mouth branch. Each optimizer step combined a mixed Phase 10A motion batch and a VOCASET geometry batch. The deployment package retains the calibrated semantic head and its fixed projection, separate from the motion projection being updated. The combined validation score selected step 1. Later updates improved neither the combined validation score nor the justification to replace the standalone models. The resulting package demonstrates synchronized speech-conditioned jaw/lips, recorded-audio head/gaze motion, and automatic reaction controls. General affect, exact closure/release and dependable autonomous reactions remain open.

**Proposed configuration after the blockers are resolved.** Use the Phase 10A mixed trainer at effective batch 64, 12,000 steps, BF16, AdamW with no weight decay and gradient norm clipping at 1. Warm up for 500 steps to `5e-5`, then decay to `5e-6`. Use 16 samples per GPU per microbatch with four accumulations on one GPU or two per rank on two GPUs. Keep PersonaPlex frozen, use the paper's asymmetric rolling inference, and start with clean history given the near-tie on held-out motion. Use the geometry branch as separate mouth supervision with real and synthetic head/gaze and SemReact head deltas, leaving unverified expression and lip-contact coefficients masked. Keep the separate mouth path until a common model matches its held-out timing and geometry. Retain the existing matched MLP comparator. A final paper-scale run still needs explicit approval and better data. [Phase 10A throughput and storage estimates](../training_preparation/REPORT.md#measured-compute-and-storage)

## 5. Review and verification

Five videos use the same 25 FPS output timing and matching source audio. The 119- and 107-frame private VOCASET reviews place raw registered geometry, the predicted full FLAME face and Kian beside one another. The three 250-frame simulator reviews compare integrated speech, SemReact conditioning and pose smoothness. All expected frame counts passed with zero measured audio offset at the waveform anchors. Minimum observed voiced anchor correlation was 0.99938. No simulator warnings were reported in the geometry reviews.

In the two licensed examples, learned FLAME peak aperture was 7.63 and 8.63 mm, and Kian reached 4.53 and 6.38 mm. Physical replay attenuates some opening. The standalone FLAME mouth is already too open on many near-closed reference frames, so hardware dynamics cannot explain the entire closure failure. On the integrated real excerpt median FLAME aperture was 3.92 mm while speaking and 2.53 mm while listening. The SemReact excerpt measured 1.43 and 1.31 mm. The transfer to conversational articulation remains weak, and the mouth does not reliably return to neutral during listening.

Ten focused geometry, speech-clock, routing, and motion regression tests passed. Simulator and adaptor sources remain at the previous revision. The media, frozen branch checkpoints, and per-utterance results remain on the private data disk. [Run and Mac review commands](README.md) · [Aggregate metrics](../outputs/phase10a2/metrics.json) · [Pilot plots](../outputs/phase10a2/pilot-metrics.png)
