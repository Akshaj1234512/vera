# Phase 10B training report

## Pre-training diagnosis

Phase 10A.2 selected step 1 using normalized pose reconstruction plus oral errors in millimetres. At step 1, those contributions were 0.1150 for pose and 3.9834 for the aggregate oral term. At step 220, pose improved to 0.1097 while the oral term increased to 4.1353. The selection was effectively an articulation-only choice, and a true unmodified step-0 reference was absent. The flow and mouth pathways had independent inputs and parameter sets, but global clipping made the gradient budgets interact. The mouth continuation ran at 1.5e-4 without warmup. The router shown in that package was frozen. This explains why a declining flow validation number and the beginning-of-run package preference could coexist. It does not establish that the first integrated update improved over the original checkpoints.

Phase 10B keeps normalized validation scores per component and a real step-0 reference. It uses separate gradient caps, lower pretrained frontend-related learning rates, and a warmup. The trainable router shares the flow speech projection with a reduced routing gradient to that projection. It learns on verified idle, hard idle, and balanced non-idle events. The offline and limited-lookahead mouth branches each train on the fixed licensed VOCASET geometry masks and use balanced aperture, verified near-close, opening and release losses. No native short contact mask or 108D coefficient approval was changed.

Both GPUs passed the 16-step preflight. At step 16, gradient norms were 1.28 for motion, 3.90 for the shared speech projection, 2.80 for the router, 4.42 for offline articulation and 1.74 for limited-lookahead articulation. The masked pose expression/jaw output gradient was exactly zero. Early masked motion validation error went from 0.1340 to 0.1276. Offline aperture MAE moved from 2.719 to 2.728 mm, and limited-lookahead MAE from 3.000 to 3.006 mm. Training resumed from the exact step-16 checkpoint with these settings.

At the 500-step milestone, rolling real head and gaze errors rose to 10.32° and 13.12° from 7.36° and 5.64° at step 0. A targeted paired check at step 1000 found recovery to 6.51° and 6.26°. Restoring only the starting speech projection at that milestone scored 7.13° and 6.08°. Putting the trained projection into the untouched generator scored 7.03° and 5.37°. The observed early regression therefore did not persist or isolate to the speech projection. The run proceeded with the original schedule and no checkpoint reset.

## Training data and budget

The run uses the existing 451 packed Phase 10A tracks from real conversations, synthetic speech and SemReact. Their split assignments and role-specific supervision masks are unchanged. The two oral branches use distinct speaker/utterance partitions from the 176 licensed Phase 10A.2 scans and their frozen acoustic cache. Model selection and calibration use validation dialogues and utterances. The independent prerecording was made only for review.

## 12,000-step run

Training ran in tmux `vera-phase10b` and completed all **12,000 optimizer updates** in **49 minutes 34 seconds** wall clock on two RTX 3090 Ti GPUs. It used a per-rank microbatch of 16 and two accumulation microbatches, for an effective flow batch of 64 crops per update. Each oral branch received 32 balanced geometry crops per update. The measured step rate was usually about 4.7–5.1 steps/s, with several slower late intervals. Rank 0 peak allocated memory was 2.074 GB. No non-finite result, persistent collapse, or automatic stop was recorded.

The warmup and cooldown reached the requested peak `5e-5` and final `5e-6`. At peak, the projection, offline mouth and limited-lookahead mouth used 0.2×, 0.5× and 0.7× the global rate respectively. Model checkpoints are in `data/faceplex/phase10b/run/`. Their final deterministic motion evaluation uses the 12,000-step model and the original asymmetric Euler budget.

| Step | Combined validation cost ↓ | Rolling head MAE | Head acceleration RMS | Offline false openings near closure | Offline open-frame recall | Joint router event recall / idle false frames |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1.000 | 7.36° | 22.92 rad/s² | 119/172 | 93.0% | 64.7% / 7.7% |
| 500 | 1.198 | 10.32° | 22.21 rad/s² | 25/172 | 67.6% | 35.3% / 0.5% |
| 1,000 | 1.032 | 6.51° | 18.59 rad/s² | 36/172 | 70.8% | 29.4% / 0.2% |
| 3,000 | 1.025 | 7.58° | 13.04 rad/s² | 50/172 | 75.2% | 35.3% / 0.8% |
| 6,000 | 0.991 | 6.73° | 9.44 rad/s² | 52/172 | 75.1% | 35.3% / 1.2% |
| 9,000 | 0.975 | 6.22° | 7.79 rad/s² | 51/172 | 74.9% | 35.3% / 1.2% |
| 12,000 | **0.956** | **5.81°** | **7.13 rad/s²** | **50/172** | **74.3%** | **35.3% / 1.1%** |

The final weights led the combined validation score and improved full rolling motion. Teacher-history clean validation loss bottomed earlier and ended at 0.1605 after starting at 0.1340, while training clean loss fell to 0.0263. These measurements evaluate different histories. The late training gap and the plateau in articulation and semantic validation limit what a longer run on the same data can accomplish.

## Held-out results

### Head and gaze

The tests used four fixed real conversation windows and three SemReact windows. All audit runs used matched speech, seed and controls within a comparison. Historical V2 and V3 auto used their own router predictions. The MLP and V3 reference-label runs used the available reference tags. Real captures have no verified reaction class labels, so the reference-conditioned real run used the released turn state and unknown reaction condition.

| Mode | Real head MAE | Real gaze MAE | Real head acceleration RMS | SemReact head MAE |
|---|---:|---:|---:|---:|
| V0 | 8.25° | 7.28° | 100.44 rad/s² | 4.75° |
| V1 | 8.10° | 7.83° | 143.42 rad/s² | 5.15° |
| V2 automatic | 7.90° | 7.55° | 108.60 rad/s² | 4.40° |
| Phase 10A.2 initialization | 8.34° | 8.28° | 23.11 rad/s² | 2.57° |
| Matched MLP | 6.45° | **5.97°** | 42.58 rad/s² | 1.96° |
| V3 verified labels where available | 7.26° | 7.13° | 8.54 rad/s² | **1.07°** |
| V3 automatic | **6.14°** | 6.57° | 7.44 rad/s² | 2.04° |
| V3 idle | 6.07° | 6.53° | 7.34 rad/s² | 3.24° |

The real reference acceleration was 4.44 rad/s². V3 automatic reduced real head velocity error to 0.89°/frame compared with 1.62°/frame at initialization and 2.12°/frame for the matched MLP. This is improved accuracy and smoother movement on these clips, including better head MAE than the MLP. The MLP remains better for gaze. On real clips, supplying the automatic router produced no clear benefit relative to idle. The labeled SemReact comparison shows that the generator can express distinct reactions when conditioning is accurate. Across three draws from identical audio and controls, pairwise RMS diversity was 0.71° for head rotation and 2.53° for gaze.

### Reaction calibration and transfer

The router continued training for all 12,000 steps. Every late trained head stayed below 60% event recall on validation under the idle budget. With the selected V3 motion projection fixed, validation chose the **step-0 classifier weights** and retuned the temperature and causal gate. This preserves a single shared speech projection, while the trained router heads remain in the milestone packages. The deployed head used temperature 2.2, nod/shake/tilt thresholds 0.51/0.51/0.65, three confirming ticks and a three-tick cooldown. Validation achieved 11/17 event matches, 34.4% precision, 64.7% recall, 44.9% F1 and a 6.6% idle false-frame rate.

| Held-out router | Precision | Recall | F1 | Idle false frames | Median absolute onset error |
|---|---:|---:|---:|---:|---:|
| Phase 10A | 20.2% | 62.1% | 30.5% | 29.3% | 160 ms |
| Phase 10A.2 calibrated | 50.0% | 17.2% | 25.6% | 1.7% | 720 ms |
| V3 unfiltered classifier | 27.6% | 55.2% | 36.8% | 15.5% | 300 ms |
| V3 deployed calibration | 42.4% | 48.3% | **45.2%** | **6.4%** | 420 ms |

The deployed router matched 14/29 events, with 19 false events. It matched 9/16 nods, 3/5 shakes and 2/8 tilts. The calibrated result recovers recall over the previous calibrated pilot and improves F1, while sacrificing some of its idle precision. Validation success did not transfer to 60% held-out recall. These gains belong to validation selection and calibration of the initial classifier with the new shared projection. The newly trained classifier weights did not beat that package on validation.

### Speech articulation and synchronization

Held-out VOCASET uses 16 utterances from two unseen speakers. Both branches use the same geometry, clocks and contact masks. The relative aperture number removes a static neutral identity offset. Direct aperture includes it. Exact contact at 60 Hz remains independent from these 25 Hz proxy scores.

| Measure | Phase 10A.2 integrated | V3 offline, 280 ms | V3 limited lookahead, 100 ms |
|---|---:|---:|---:|
| Aperture correlation, aligned audio | 0.605 | **0.645** | 0.339 |
| Aperture correlation, 400 ms delayed audio | 0.026 | −0.012 | −0.072 |
| Neutral-relative aperture MAE | **3.62 mm** | 3.71 mm | 4.63 mm |
| Direct aperture MAE | **5.26 mm** | 5.52 mm | 6.34 mm |
| Open-frame hits | **1,110/1,199** | 958/1,199 | 819/1,199 |
| False openings on near-closed frames | 114/182 | **47/182** | 75/182 |
| Jaw excursion per clip | 0.034 rad | **0.052 rad** | 0.039 rad |

For the offline branch, a 400 ms audio delay raised relative aperture MAE from 3.71 to 5.21 mm. The limited-lookahead branch rose from 4.63 to 5.33 mm. This separates meaningful aperture conditioning from a static mouth or generic movement prior. Exact closure timing remains weak. The offline model matched **4 of 13** sustained near-close geometry events and **2 of 10** corresponding releases. The median absolute timing differences were 100 ms for those four closes and 20 ms for those two releases. Delaying the audio increased closure matches to 5/13, with just three matched releases and 280 ms median release error. Advancing it 400 ms gave 3/13 closes and zero matched releases. The limited-lookahead model matched 1/13 sustained closes and zero aligned releases. The small event counts and shifted controls give insufficient evidence of reliable lip closure or release timing.

Longer training gave a real improvement in learned head dynamics and semantically conditioned movement, with a useful but incomplete opening/closing tradeoff in the mouth. It also introduced a clear train–validation gap. **Another longer joint run on the same data is unwarranted.** Further training should be targeted to better oral contact/release supervision or a more balanced independently verified router validation set. The 100,000-step schedule and real-time deployment remain separate decisions.
