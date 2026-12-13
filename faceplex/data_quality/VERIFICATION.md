# Phase 4.5 training data quality

[Phase 7.5](../lip_sync/VERIFICATION.md) checked independent capture access and FLAME transfer, and audited PLRS with fixed-window timing controls. Jaw and expression remain masked.

**PASS WITH LIMITATIONS for a masked motion pilot. Lip-sync supervision remains blocked.** Two existing training dyads can supply weak head, gaze and turn supervision. No evaluated source provided a verified dataset for timed lip articulation or full-expression coefficient supervision.

## Sources evaluated

| Source | Evidence | Supervision decision |
|---|---|---|
| UniLS-Talk paired conversational subset | Six verified dyads with two audio tracks, released speech activity, 108D FLAME and frozen PersonaPlex features. Reused the previous native video and gaze audits. | Weak fitted head and gaze where eligible. Released speech activity supports speaking, listening and overlap labels. Jaw and all expression coefficients are masked. Eyelid, brow, cheek and lip geometry share the expression basis, with no separate verified upper-face loss here. |
| VOCASET | Official 60 Hz registered scans with synchronized speech, about 29 minutes from 12 speakers. The public 190,139-byte sample has 5,023 vertices and the exact same 9,976 indexed triangles as the local official FLAME 2020 model. Static template RMS distance from FLAME 2020 neutral was 3.62 mm. The capture download requires a licensed login. No synchronized scan/audio pairs were available locally. | Strongest independent capture candidate for speech articulation. The actual per-frame expression and jaw fit and timing remain unverified. Single-speaker reading gives no dyadic listening or measured gaze rotations. |
| Pretrained UniLS | Ran the published full generator with the actual XLS-R encoder on the same recorded audio as two UniLS-Talk sequences, keeping both tracks in self/partner order. Compared raw and upstream smoothed results on the same native labels. | Native 108D interoperability passed. Generated motion stayed diagnostic and supplies no approved articulation, head, gaze, expression or listening targets in this pilot. |

[UniLS-Talk dataset](https://huggingface.co/datasets/xg-chu/UniLSTalkDataset) · [VOCASET](https://voca.is.tue.mpg.de/) · [VOCASET license](https://voca.is.tue.mpg.de/license.html) · [Pinned VOCA template](https://github.com/TimoBolkart/voca/blob/50bf785a880acd3e55b3e8f28eba2fc1e3c7fbfb/template/FLAME_sample.ply) · [UniLS model release](https://huggingface.co/xg-chu/UniLS).

For VOCASET conversion, fit each speaker's identity on the registered neutral mesh, hold identity fixed, and fit FLAME 2020 expression and jaw from corresponding vertices with explicit inner- and outer-lip residuals. Verify closure and release against the scans at 60 Hz and again after sampling onto the 25 Hz clock. Quantify residuals for unseen speakers and mask unavailable channels. Matching topology establishes vertex correspondence only.

The public UniLS speaking demo shows a narrow seam at 1.5 s and a larger opening at 2.5 s. In the dyadic demo the left mouth opens visibly as the right remains narrow around 1–2 s. The demos supply rendered movies with audio and no paired geometry or independent frame labels. The same-audio local trials supply the quantitative comparison below. [Speaking demo](https://xg-chu.site/project_unils/static/videos/unils_speaking/2.mp4) · [Dyad demo](https://xg-chu.site/project_unils/static/videos/unils_interaction/1.mp4).

## Matched comparison

Used validation S1304/P0120A and fresh Phase 3 held-out S1322/P0071. Each result has 400 × 108 values at 25 Hz. Both 16 kHz audio tracks came from the original prepared pairs. The videos play the reviewed participant's original audio. UniLS used fixed seed 0, CFG 1.5, temperature 1.0 and the official empty style/history startup. Preview smoothing uses the upstream nine-frame, order-three Savitzky–Golay filter. Each comparison used the same fitted identity for both FLAME trajectories, and the same camera, adaptor, stock physics and clock for both robot replays. No candidate was selected using held-out results. FacePlex v1 instead generated twelve candidates per speaker with PLRS ranking and filtering. This run evaluated one seed without PLRS. [FacePlex v1 Appendix A.2–A.3](https://arxiv.org/pdf/2606.30145v1).

The native 30 FPS samples label five visibly sealed bilabial frames and four clearly open frames. Labels are scored at the nearest 25 FPS frame, with at most 20 ms timestamp difference and no applied shift. The widest gap across the three inner-lip stations is measured in the FLAME head frame. A widest gap of ≤0.5 mm is a small-gap hit and also counts projected overlap. The stricter test requires all three signed gaps to lie within ±0.5 mm. Neither criterion establishes full-width contact.

| Same native-frame test | UniLS-Talk fit | UniLS raw | UniLS preview |
|---|---:|---:|---:|
| Sealed frames with widest FLAME gap ≤0.5 mm | 5/5 | 4/5 | 2/5 |
| Sealed frames with all three FLAME gaps within ±0.5 mm | 2/5 | 1/5 | 1/5 |
| Clearly open frames with FLAME gap >0.5 mm | 4/4 | 4/4 | 4/4 |
| P0120A /m/ widest FLAME gap | 0.48 mm | 0.54 mm | 3.36 mm |
| P0071 first /p/ frame widest FLAME gap | −2.09 mm | −1.77 mm | +1.72 mm |
| P0071 first /b/ frame widest FLAME gap | −1.75 mm | −2.26 mm | +0.25 mm |

For P0120A the 239 released speaking frames had 7/3/0 small-gap frames for the fit/raw/preview. The corresponding counts were 28/21/12 across 336 P0071 speaking frames. These counts measure output frequency, with human labels limited to the reviewed frames. Stock physics with either fitted or pretrained-preview motion achieved 0/5 central seals on the visible bilabial frames. At the first held-out /p/, the widest simulated gap was 4.06 mm for the fit and 7.73 mm for the preview. At the validation /m/, the 0.48 mm fitted FLAME gap became a 2.10 mm kinematic gap and a 7.14 mm simulated gap. The prior 236-frame trial used FLAME as its reference and measured 84 direct Kian closures and 21 physical ones. [Phase 3 lip bottleneck audit](../adaptor/LIP_BOTTLENECK.md).

Five previously measured native AAC anchors had zero offset against the prepared audio and correlation ≥0.99997. The four new review MP4s passed full decode, with exactly 52 or 97 frames at 25 FPS, durations of 2.08 or 3.88 s, and zero measured mux offset. Sparse source containers emit errors during pre-seek probing. The finished streams decoded cleanly and the spot-checked native panels show the expected closure and release. This verifies the audio path and supports the sampled articulation measurements. Broader fit/video timing and tracking concerns remain open.

## Frozen pilot and policy

The index preserves all 96 seconds and original splits. Only 32 seconds of training conversations have active masks. Each dyad references 400 × 108 motion frames and 200 × 4,096 feature rows per role, the original audio and turn labels, and file hashes. The Boolean motion_valid array has shape (2, 400, 108). A separate turn_valid array gates the target's released speaking, listening and overlap flags. Listening means the other role is marked speaking while the target is inactive. Apply the masks to targets and loss reductions. Masked coordinates have missing supervision and should be excluded from trusted motion history as well as losses. The masks preserve all original data-quality flags.

| Group | Pairs | Seconds | Head targets, speaker frames | Gaze targets, speaker frames | Listening labels, speaker frames |
|---|---:|---:|---:|---:|---:|
| Train | 3 | 48 | 1,600 | 1,600 | 474 |
| Validation | 1 | 16 | 798 | 800 | 338 |
| Test | 2 | 32 | 1,600 | 1,592 | 456 |

- S0030 and S0033 supply weak head, gaze and turn targets. S0032/P0049–P0050 has possible audio bleed and zero released speaking frames for both roles, and is audit-only.
- S1304 masks two head frames at P0320A's largest step. S1320 masks eight gaze frames for P1125 from 14.64 s through 14.92 s. S1321 retains weak head, gaze and turn targets. Both evaluation splits stay reserved.
- Jaw and expression masks are false throughout. Head and gaze remain weak fitted targets. Absolute gaze and frame-precise head timing have no independent per-frame verification. No emotion or semantic reaction labels were inferred. The teacher candidates and the extra S1322 reference stay outside the indexed pilot.
- Three tests passed covering mask semantics, validation of all six source/cache pairs with a byte-identical rebuild, and rejection of reversed cache provenance. No new PersonaPlex inference or training was needed. The pilot index and masks occupy 16,472 bytes before filesystem block overhead.

After Phase 5 approval, the two eligible training dyads can support a motion-only baseline. Full-motion and lip-sync training remain blocked. Separate lip-sync evidence should come from a small licensed VOCASET subset with independently reviewed closure and release spans, or a validation-only gate for multiple generated UniLS candidates backed by held-out FLAME-space articulation checks. Robot articulation remains a separate deployment criterion.

## Reproduce and inspect

Run from the repository root on Jiachen. The repository's data directory resolves to /media/Data/vera/rthakur/data/faceplex. The approved UniLS and XLS-R weights occupy 1,590,198,443 bytes under data/faceplex/models/unils. The local upstream checkout, Transformers 4.51.3 and isolated audio/inference dependencies are reused.

```bash
cd ~/vera
OMP_NUM_THREADS=2 .venv-gpu/bin/python -m faceplex.data_quality.prepare
OMP_NUM_THREADS=2 .venv-gpu/bin/python -m unittest -v faceplex.data_quality.test_prepare

CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 \
  PYTHONPATH="data/faceplex/models/unils/python:.cache/vera/compare-hubert/python" \
  .venv-gpu/bin/python -m faceplex.data_quality.unils_probe \
  'data/faceplex/phase2/prepared/val/V00_S1304_I00001187_P####_start_0032.npz' \
  'data/faceplex/phase3/verification/raw-integration/prepared/test/V00_S1322_I00000006_P####_start_0000.npz'

MUJOCO_GL=egl OMP_NUM_THREADS=2 .venv-gpu/bin/python -m faceplex.data_quality.review
MUJOCO_GL=egl OMP_NUM_THREADS=2 .venv-gpu/bin/python -m faceplex.data_quality.teacher_compare
```

| Output under data/faceplex/phase45 | Use |
|---|---|
| pilot/pilot.json and split subdirectories | Index and supervision masks |
| teacher/ | Raw and preview 108D arrays and checkpoint/source identities |
| review/validation-bilabial.mp4 | Native “month”, fitted FLAME and stock Kian |
| review/held-out-bilabials.mp4 | Native “put” and “booked”, fitted FLAME and stock Kian |
| review/teacher-validation-bilabial.mp4 | Fitted and pretrained Kian comparison around /m/ |
| review/teacher-held-out-bilabials.mp4 | Fitted and pretrained Kian comparison around /p/ and /b/ |
| review/aperture-and-audio.png | Audio envelopes and fitted, kinematic and physical aperture |
| review/native-frame-review.json and review/teacher-comparison.json | Per-frame numerical evidence |

The [aperture plot](../outputs/phase45/aperture-and-audio.png) and [teacher comparison measurements](../outputs/phase45/teacher-comparison.json) are also in Git. The four source-containing MP4s stay on Jiachen for research review.

The videos reuse [Meta Seamless Interaction](https://huggingface.co/datasets/facebook/seamless-interaction) and [UniLS-Talk](https://huggingface.co/datasets/xg-chu/UniLSTalkDataset) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The review crops the original video, uses the prepared mono track and adds FLAME and Kian renders, labels and aperture traces. The licensed assets, raw data and generated trajectories remain on Jiachen's data disk.
