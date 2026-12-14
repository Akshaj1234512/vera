# Phase 7.5 official VOCASET pilot

## Archive and privacy verification

Jiachen received four official files from the licensed user's download. Every ZIP member was read to completion, checking its CRC while extracting. The four files totaled 14,477,701,211 bytes compressed. The extraction contains 123,848 files totaling 23,545,644,047 bytes. The geometry archive has 123,341 registered PLY frames across 478 sequences. The audio archive has 480 WAVs. Only matched audio and geometry were eligible.

The source ZIPs are mode 0600. The input and derived data-disk directories are owner-only mode 0700 and excluded by `data/faceplex/.gitignore`. The archive verification program also creates private extraction directories. Raw captures, text, templates, feature caches, fits and videos stay in those directories. The user should transfer review copies only to a device covered by their license. The [VOCASET license](https://voca.is.tue.mpg.de/license.html) permits personal noncommercial research on computers controlled by the licensee or their organization and restricts third-party access.

Before deleting the Mac downloads, compare SHA-256 hashes. Run the following in the Mac folder holding the four original ZIPs with their original names. Delete only when all four return `OK` and the retained server storage meets your backup needs. The extraction and ZIPs share one server disk.

```bash
set -o pipefail
ssh jiachen 'cat /media/Data/vera/rthakur/data/faceplex/phase75/vocaset-derived/audit/SHA256SUMS' |
  shasum -a 256 -c -
```

## Pilot and fitting method

Audio, text and mesh filenames join on subject and sentence. Retained clips have contiguous frame IDs starting at 1 and matching PCM, with duration difference within 70 ms. Used the kit's 22,000 Hz WAV rate, unposed 60 Hz meshes and official subject splits. The authors describe the source capture as synchronized and unposed in the [VOCA paper](https://download.is.tue.mpg.de/voca/voca_paper_final.pdf). For the pilot, frame 1 and the first PCM sample share the nominal recorded origin. The native audio was resampled to 16 kHz without gain or timing adjustment. Evaluation and playback on the 25 Hz clock only use the shared whole-frame interval.

PocketSphinx 5.0.4 ran locally with the official sentence transcripts and provided independent 10 ms acoustic phone intervals. Candidate selection used audio and ZIP filenames only, maximizing coverage of /m/, /b/ and /p/. There are two calibration clips from one official VOCA training speaker and six held-out clips, three each from the two official test speakers. The pilot preserves its private selection manifest.

Each scan and neutral template was verified against the official FLAME 2020 vertex and triangle indexing. The physical scale and unposed convention were consistent with the existing decoder. Each subject has one 300D identity fitted to their neutral. On the calibration speaker, a sixfold mouth-region weight on **absolute** scan vertices within 15 mm of the FLAME lip landmarks reduced median mouth RMS from **2.241 to 0.631 mm** and median central aperture error from **1.643 to 0.620 mm**. The rest of the mesh is fitted in neutral-relative displacement, avoiding static identity residuals driving out-of-region expression. The selected objective was frozen before opening the held-out scans. The solver fits 100 expression coefficients with bounded jaw X at 60 Hz. The 25 FPS output keeps the same origin. Head rotation and gaze are unavailable as verified targets in these unposed scans.

## Held-out results and training decision

**Lip-sync supervision remains blocked.** The six held-out clips cover 26.643 seconds of recorded audio and 26.32 seconds on the common playback clock. The 25 FPS mouth/aperture criteria were set at 1.00 mm and 0.75 mm per speaker.

| Held-out speaker | Clips | Median mouth-region RMS | Median absolute aperture error |
| --- | ---: | ---: | ---: |
| A | 3 | 0.757 mm | 0.388 mm |
| B | 3 | 1.108 mm | 0.921 mm |

- **Mouth opening.** The fit preserved 59/62 independently located native vowel openings. The native scans sampled at 25 FPS preserved 61/62. Pretrained UniLS on the same recorded audio preserved 47/62 and showed 17 apparent seals on frames where native geometry was at least 3 mm open. Across the six clips, the median of per-clip central gap errors during speech was 0.639 mm for the fit and 5.166 mm for UniLS. Aperture correlation was 0.997 and 0.238 respectively, as medians across clips. UniLS used the same subject identity in rendering. Its missing partner was a zero audio input for this diagnostic only. The earlier UniLS-Talk human video audit remains a separate comparison, with 2/5 strict closure hits and a different source and label set.
- **Closure and release.** Across 36 independently aligned /m/, /b/ and /p/ intervals, only two native /b/ events met the three-station criterion at the original 60 FPS. Each lasted one frame, or 16.7 ms. Both disappeared when the original geometry was sampled at 25 FPS. FLAME also missed both at native rate, so sampling alone does not explain the closure loss. At those two native frames the center gaps changed from −0.49 and +0.03 mm in the scans to −0.80 and −1.11 mm in the fits. The three-station test treats signed overlaps below −0.5 mm as failures. No reliable matched closure/release offsets can be estimated. This is verification of the released mesh and the landmark proxy. It does not establish whether the participant's original physical lips touched at other phonemes.
- **Audio and motion timing.** Clip-wise endpoint differences ranged from −62.4 to +9.7 ms before cropping. With the nominal clock and fixed phone intervals, the median of clip-level minimum center gap summaries was best at zero shift (0.445 mm), compared with 4.078, 1.049, 4.508 and 1.760 mm at −400, −200, +200 and +400 ms. The strict contact hit count was sensitive to the shifted intervals, with 2/36 at zero and 7/36 at −200 ms. This is consistent with approximate opening timing but does not establish an absolute closure clock. Forced phoneme alignment and neighboring lip movements can affect those counts. No timing correction was applied.
- **Jaw and coefficients.** Fitted jaw X ranged from 0 to 0.161 rad. Its downward native chin correlation ranged from 0.765 to 0.899. The jaw direction at neutral had 22–23% of its displacement outside the expression basis over the full mesh, but only 2.8–2.9% around the mouth. Aperture fidelity alone cannot validate a separate jaw angle or unique expression coefficients. All 22 held-out optimizer chunks reached their iteration cap. These are measured finite fits with useful aperture agreement, without a convergence or uniqueness claim.
- **Training integration.** No VOCASET clip entered the frozen training manifest. One 4.32-second held-out clip successfully went through the existing frozen PersonaPlex and Mimi extractor and cache validator. Its private BF16 cache contains 2 × 54 × 4096 states on the 12.5 Hz clock, with an absent-partner flag and zero approved motion masks. The initial run encountered a missing Triton compiler, and the successful rerun used the existing eager inference context. No audio from a second speaker was invented. The six Phase 4.5 and 5 regression tests passed.

The existing simulator, actuator dynamics, adaptor, dataset splits and training masks were preserved. The holdout evidence supports VOCASET for assessing mouth openings. It falls short of the existing closure, timing and transfer criteria for training jaw and expression in the current 108D representation.


## Private visualizations

All three MP4s are under `/media/Data/vera/rthakur/data/faceplex/phase75/vocaset-derived/review/`. Each decodes fully and has non-static content in every panel.

- `vocaset-speaker-01-comparison.mp4` and `vocaset-speaker-02-comparison.mp4` show the scans, FLAME fit, same-audio UniLS and Kian. Their video and audio clocks span 3.72 s and 3.32 s respectively, with zero measured audio mux offset. Kian's commands were within range, and the simulator reported no warnings or contacts in these excerpts. One nominal 25 FPS scan-contact frame occurred outside the two annotated native events. The FLAME fit missed it before any retargeting. Kinematic and dynamic Kian replay also missed it.
- `vocaset-bilabial-native-detail.mp4` presents a half-speed view of one native /b/ near the marked scan-contact frame. The panels show the original 60 FPS scan, the native-rate FLAME fit, and the scan sampled at 25 FPS and held for display. It verifies the presentation clock at 30 FPS over 1 s. This view separates a brief native contact from both a fitting error and a frame-rate loss.


## Reproduction

From the branch root on Jiachen, using the version already installed in the private workspace:

```bash
umask 077
phase=data/faceplex/phase75
out="$phase/vocaset-derived"
py=.venv-gpu/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

python3 -m faceplex.lip_sync.vocaset_archives "$phase/vocaset-input" "$out/extracted"
PYTHONPATH="$out/tools" "$py" -m faceplex.lip_sync.vocaset "$out/pilot" prepare \
  "$phase/vocaset-input" "$out/extracted"
"$py" -m faceplex.lip_sync.vocaset "$out/pilot" fit "$out/extracted" --split calibration --variant uniform
"$py" -m faceplex.lip_sync.vocaset "$out/pilot" fit "$out/extracted" --split calibration --variant mouth
"$py" -m faceplex.lip_sync.vocaset_metrics "$out/pilot" uniform --split calibration
"$py" -m faceplex.lip_sync.vocaset_metrics "$out/pilot" mouth --split calibration
"$py" -m faceplex.lip_sync.vocaset "$out/pilot" fit "$out/extracted" --split heldout --variant mouth
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="data/faceplex/models/unils/python:.cache/vera/compare-hubert/python" \
  "$py" -m faceplex.lip_sync.vocaset_features "$out/pilot" teacher "$out/extracted"
"$py" -m faceplex.lip_sync.vocaset_metrics "$out/pilot" mouth
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl "$py" -m faceplex.lip_sync.vocaset_review \
  "$out/pilot" mouth "$out/review" --extracted "$out/extracted"
CUDA_VISIBLE_DEVICES=0 "$py" -m faceplex.lip_sync.vocaset_features "$out/pilot" diagnostic-cache mouth
```

The official PLRS audit, Multiface check, and existing same-audio human recordings are described in the [Phase 7.5 verification report](VERIFICATION.md). Candidate approval follows the existing [held-out criteria](ACCEPTANCE.md).
