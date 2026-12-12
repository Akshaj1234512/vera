# Phase 2 verification

**PASS WITH LIMITATIONS.** The six-pair UniLS pipeline is reproducible and preserves native motion, audio, masks, and sample clocks. Phase 2 is still open for exact FacePlex compatibility and absolute audio-to-face registration. The current pilot is suitable for inspecting UniLS motion and, after approval and access to a compatible licensed FLAME asset, for a limited geometric calibration in Phase 3. Hold off on treating these clips as validated lip-sync supervision or a reproduction of FacePlex’s real-data benchmark.

## Scorecard

| Category | Result | Evidence |
|---|---|---|
| 1. Source and compatibility | PASS | All 12 pilot participant keys match Meta’s file catalog. Five pairs are naturalistic and one is improvised. Byte-range fetches used public recordings and the licensed-source context below. No full-body data was processed. |
| 2. Motion representation | BLOCKED | Verified native UniLS channel layout, units, and exact conversion to 108D. The FacePlex paper does not establish an identical real-data basis, fitting configuration, or column convention. |
| 3. Data integrity | PASS | All six pairs passed every structural check. Large eye and head steps occur in the raw source and remain flagged for visual review. |
| 4. Audio integrity | BLOCKED | All 12 WAV-equivalent mono arrays are finite, correctly sized, unclipped, and bit-exact after widening. Meta waveform fingerprints support 11 track assignments. One quiet track remains inconclusive. |
| 5. Audio-motion synchronization | BLOCKED | Exact sample grid and synthetic timing passed. Differences from original Meta audio are measured below. Absolute registration against the performer’s facial frames remains unverified. |
| 6. Preprocessing and recovery | PASS | Raw hashes preserved. Each output independently reloads. Two full runs have identical output hashes. Injected write interruption leaves the completed pair intact and retry succeeds. |
| 7. Edge cases and failures | PASS | Tested 1 s and 41 s, silence, overlap, turn changes, missing or corrupt files, missing tracks or masks, rate/shape/dtype errors, length mismatches, and duplicated IDs. |
| 8. Splits and leakage | PASS | Frozen 3/1/2 assignment reproduced. Extending training preserves evaluation. No conversation, base participant ID, or exact content crosses a pilot split. Published IDs have known limitations. |
| 9. Behavior coverage | BLOCKED | Real turn-taking, overlap, no-speech intervals, and motion in every group are supported. Exact lip articulation, individual expressions, gestures, and blink labels require visual/reference evidence. |
| 10. Visualization | PASS | Inspected seven generated PNGs at a common clip clock, with both speakers, role indicators, source/prepared comparison, distributions, and flagged offsets. FLAME mesh review remains unavailable. |
| 11. Future training readiness | BLOCKED | CPU tensors, variable-length slices, and 12.5 Hz grid math passed. Speech supervision, exact FLAME compatibility, and larger-scale QC remain open. No future model was run. |
| 12. Storage and regressions | PASS | Verified branch and upstream, ignored dataset storage on `/media/Data`, dependency checks, credential-pattern scan, Kian source diff, and headless comparison with audio. |
| 13. End to end | PASS | Refetched the six pilot pairs plus one previously unused pair. Twice prepared and reloaded seven pairs. All 12 existing raw hashes and six existing prepared hashes matched. Generated the fresh sample plot. |

Automated results: **27/27** unit and synthetic tests, **96/96** pilot check instances (16 per pair), and **112/112** check instances on the seven refetched pairs. Across these explicitly counted suites, **235 passed, 0 failed, 0 blocked** after fixes. The independent review has **8 categories passed, 0 failed, 5 blocked**, with the blockers above. The first runs uncovered the implementation defects documented below. The 12 source comparisons and simulator smoke tests are reported separately from the 235.

## Data and representation

| Split | Pairs | Duration | Source sessions |
|---|---:|---:|---|
| Train | 3 | 48 s | S0030, S0032, S0033 |
| Validation | 1 | 16 s | S1304, improvised |
| Test | 2 | 32 s | S1320, S1321 |
| Total | 6 | 96 s paired / 192 speaker-s | 12 participant records |

Each pair has 400 frames per participant and 256,000 samples per mono track. Raw records total 10,502,640 bytes, the pinned pair index 11,786,520 bytes, and prepared NPZs 9,079,805 bytes. Existing inspection plots add 958,990 bytes. The fresh run transferred 12,302,456 LMDB range bytes for 14 records and removed its temporary data after verification. The fresh pair was S0034, held in a temporary four-pair training split with the three evaluation pairs unchanged.

UniLS-Talk’s `SeamlessInteractionTalk` subset has both speech streams, a voice-activity mask per participant, and face-only FLAME fits. The `TalkMotionOnly` subset lacks audio. The paired release was fetched at `87ca0ed6899bc601d05ccdea4a956708cf5ac2c1`. All 12 pilot records are listed under **Meta train** in the source catalog, even those in **UniLS validation/test**. They provide project-held-out comparisons, with a different split from FacePlex’s Meta evaluation. Meta publishes its dataset under CC BY-NC 4.0 with attribution and change disclosure. Public Meta and UniLS access worked without credentials. The UniLS release lacks a separate explicit dataset license in its card, so independent redistribution rights for its derived fits remain unverified. This audit kept the data on Jiachen’s disk. [Pinned UniLS-Talk release](https://huggingface.co/datasets/xg-chu/UniLSTalkDataset/tree/87ca0ed6899bc601d05ccdea4a956708cf5ac2c1) · [Meta catalog](https://github.com/facebookresearch/seamless_interaction/blob/b61b0324461f05221659cc38a1130f854fdd2855/assets/filelist.csv) · [Meta license and access policy](https://huggingface.co/datasets/facebook/seamless-interaction#license--data-usage-policy).

Raw per participant: `motioncode (400,112)` float64, `audio (256000,)` float16, `speech_mask (400,)` binary float64, and `shapecode (1,300)` float16. Prepared per pair: `motion (2,400,108)` float32, `audio (2,256000)` float32, Boolean `speaking (2,400)`, float64 clip timestamps, and the original keys, crop offset, source lengths, split, rates, and channel names. The 108 columns are source 0–99 expression, 100–102 FLAME root XYZ rotation vector, 103 jaw X, 106–107 left eye XY, and 109–110 right eye XY. Rotational values are radians under FLAME’s Rodrigues convention. Head is kept in the source global fit, jaw and eyes in their joint-local axes. Eye X/Y are rotation-vector components. The raw files retain jaw Y/Z, both eye Z components and static face shape. Every retained output channel is measured in the source. Maximum motion cast error was **2.33 × 10⁻⁷** and audio and mask error was **0**. [UniLS channel selection](https://github.com/xg-chu/UniLS/blob/9cad5969d6c05570d09222cdd0e7951d958243b1/core/data/sitalk_data.py) · [FLAME renderer](https://github.com/xg-chu/UniLS/blob/9cad5969d6c05570d09222cdd0e7951d958243b1/core/libs/flame_model/FLAME.py) · [Rodrigues implementation](https://github.com/xg-chu/UniLS/blob/9cad5969d6c05570d09222cdd0e7951d958243b1/core/libs/flame_model/lbs.py).

UniLS’s converter targets FLAME 2020. The release does not give per-fit model asset hashes or a calibration against FacePlex’s private real-data fits. The paper confirms 100/3/1/4 at 25 Hz and describes using UniLS for synthetic data. It does not establish the exact basis, normalization, ordering, or matching signs for its real recordings. We apply no centering, clipping, interpolation, or conversion to rig angles. The yaw/pitch/roll chart uses a documented illustrative Z-Y-X decomposition of the native root rotation vector. The geometric meaning on Kian’s axes and whether a fitted eye signal represents gaze or tracking error remain open. [UniLS FLAME 2020 converter](https://github.com/xg-chu/UniLS/blob/9cad5969d6c05570d09222cdd0e7951d958243b1/tools/convert_flame.py) · [FacePlex v2, Appendix A.4, A.5 and D.5](https://arxiv.org/pdf/2606.30145v2).

## Integrity, timing, and coverage

- **Integrity.** Each structural check passed 6/6 pilot pairs and 7/7 refetched pairs. The checks cover readable raw schema, nonempty shapes, finite values, dtypes, metadata, exact retained values, frame clock, clipping, exact duplicate frames and inactive channels, and exact duplicate raw records, pair payloads, motion tracks and waveforms. There were no exact duplicate frames or constant motion channels within any pilot speaker track. Peaks across tracks ranged from 0.0113 to 0.1185 full scale, RMS 0.000563 to 0.00732. No per-clip gain normalization was applied. Original transmissions or short discontinuities within an upstream recording cannot be authenticated from array lengths alone.
- **Magnitude review.** Across 4,800 speaker frames, component ranges were expression −2.921 to 5.537, head −0.428 to 0.803 rad, jaw 0.00158 to 0.322 rad, and eyes −0.422 to 0.841 rad. The largest one-frame step was 0.193 rad for the head, 0.133 rad for the jaw and 0.408 rad for the four eye components jointly. S1320/P1125’s eye step at 14.68 s is present in the raw data and belongs to a multi-frame excursion. S1304/P0320A’s largest head step is at 8.04 s. These are review flags. A physiological range or tracking-quality limit cannot be inferred from six fitted clips. No sample was dropped or smoothed.
- **Prepared clock.** All clips start at time zero, have a final frame at 15.96 s covering through 16.00 s, and store `t[f] = f/25` and mono sample `640*f` as the frame start. There was 0 frame/sample offset or accumulated preprocessing drift. The first, middle, and final synthetic impulses retained their exact frame and sample indices for both tracks, including a deliberate 11-sample within-frame offset. An independent synthetic waveform alignment recovered 43 samples exactly. Raw and prepared sample rates are both 16 kHz, so preprocessing tested an identity transfer. FFmpeg resampled only the 48 kHz Meta reference windows to compare with the released waveforms.
- **Original audio.** Of 24 one-second anchors, 18 were strong on the expected track (signed Pearson `r ≥ 0.75` and margin ≥0.20 over the opposite track). These supported 11/12 participant assignments. Strong offsets were **+15.00 to +36.56 ms**, where positive means the matched original waveform occurs later than the indexed UniLS clip time. The seven tracks with two strong anchors had identical early/late offsets at 16 kHz resolution. In S1304 those offsets differ by **20.00 ms** between the two people. Some weak windows favor the opposite track, consistent with possible bleed or audio processing. P0049/S0032 stayed ambiguous after seven supplemental half-second checks. Its early primary scores were 0.614 assigned and 0.631 opposite. Several weak matches cluster near +37 ms on the assigned track. No full swap was established. Audit windows do not establish face timing or exclude intermittent source changes.
- **Activity and jaw.** Meta VAD, rasterized at frame centers, differs from the UniLS masks on 39 of 4,800 speaker frames. The ten active tracks have 0.900–1.000 mask intersection-over-union. Both sources label both S0032 tracks as no speech over the entire crop, although the waveforms contain background audio and transients. Across 96 s there are 50.72 s single-speaker activity, 42.92 s neither speaking, and 2.36 s overlap across two pairs. The ten active tracks each include both speaking and listening intervals (partner speaking while self is quiet), with 80 mask transitions across the pilot. In S1320 speaker A’s jaw/audio energy correlation was 0.368 at zero lag and peaked at −40 ms. In S0033 speaker B’s own-stream correlation was −0.232 and partner-stream correlation 0.242. Across all 12 tracks, zero-lag own audio versus jaw ranged from −0.232 to 0.368. Jaw opening also occurs during listening. The proxy can flag examples for visual review and cannot measure phoneme or absolute audio-to-face timing.
- **Motion observable from arrays.** Jaw, eye components, all root axes, and expression coefficients vary. The fits do not include explicit labels for lip closures, smiles, blinks, brows, nods, shakes, tilts, physical eye targets, or semantic reactions. A compatible licensed FLAME asset was unavailable on the server. The stereo WAV is available for human audition, and no subjective audio listening result is claimed here.

## Split stability, follow-up risks, and fixes

- The published UniLS index shares 15 base speaker IDs and one conversation between train and validation, and 53 base speaker IDs between train and test. Val/test have no intersection by those IDs. Selection reserves all published evaluation IDs from training, checks base ID suffix variants, and rejects an edited frozen assignment that conflicts with the pinned index. Keep extending the frozen manifest with `select --extend` and retain the held-out IDs. A hand-authored replacement manifest is checked internally, with no global history across separate manifests. Released participant IDs can be wrong or aliased. Duplicate-content checks cover exact hashes among selected records, not approximate duplicates or human identity. [Meta dataset limitations](https://huggingface.co/datasets/facebook/seamless-interaction).
- **Highest priority.** Establish a licensed geometry reference and visually confirm original face-to-audio pairing and fit before using source tracks for training or evaluating word-specific lip shapes. Meta publishes the associated WAV, VAD and source video. Its public feature inventory does not list compatible 108D face fits. Preserve the flagged clips for QA. Qualify any FacePlex comparison based on these held-out clips as project-specific. [Meta dataset feature inventory](https://huggingface.co/datasets/facebook/seamless-interaction).
- **High.** Check low-energy cross-talk/processing and P0049’s assignment before using its audio as speech supervision. Confirm source frame conventions, gaze spikes, and expression basis before mapping all channels. The project pilot validates layout, not upstream tracking accuracy.
- **Scaling.** The current selector selects 16-second windows and one recording per published base participant. Corpus-wide identity checks, approximate duplicate detection, and quality rules will matter with thousands of clips. NPZ records can be loaded per conversation, including variable lengths, but compressed members are decompressed on read. Benchmark throughput before choosing a different store. Keep source metadata and missing-label validity rather than treating absent real reaction annotations as idle.
- **Model boundary.** Local CPU PyTorch loaded float32 motion/audio and Boolean masks. Eight-frame history views worked for both 47 and 400 frames. At 12.5 Hz a 16 s clip gives 200 feature steps, each spanning two motion frames and 1,280 native 16 kHz samples. PersonaPlex expects mono 24 kHz, so a later explicit converter would supply 1,920 samples per 80 ms step. No tokenization, feature alignment, retargeting, or training ran. [PersonaPlex model card](https://huggingface.co/nvidia/personaplex-7b-v1).
- **Fixes in this audit.** The previous converter silently accepted a 30 Hz/24 kHz record and shortened mismatched pairs, labeling the result 25 Hz/16 kHz. It now rejects incompatible rate metadata, wrong lengths, unusable values, and corrupt inputs with the affected record or pair named. Atomic same-directory replacement preserves completed outputs on interruption. A corrupt NumPy archive initially emitted a file-handle warning. The converter now closes the handle and the suite was rerun with resource warnings treated as errors. The selector now checks an existing manifest against the pinned release when extending it. Six previous published NPZ hashes stayed identical. The first fresh audit reached PNG generation and then failed to serialize a NumPy Boolean. The audit now writes native Python Booleans and passed on rerun.
- **Regressions.** Jiachen host `jlian2`, branch and upstream on `rishabh-faceplex`, baseline `2272337894484228d3f34947d0cb55be2143defa`. The original rig XML, assets, and builder diffed clean against `28be081`. The audit changed no simulator files. Kian’s headless demo moved all 27 controls with zero self-contacts over 162 limit configurations. The two-panel Phase 1 smoke recorded H.264 at 480×240/10 fps and AAC, both starting at 0.000 s and lasting 4.000 s. A decoded frame showed distinct panels and the audio contained the test tone followed by silence. EGL reported hardware device permission warnings before the software render succeeded. The 22 installed packages passed `uv pip check`. No Phase 2 data is tracked. A tracked-file search found no common private-key, GitHub-token, or Hugging Face-token pattern.

Files changed: `prepare.py`, `manifest.py`, `README.md` and `../handoff/WORK_LOG.md`. Files added: `test_verify.py`, `verify.py`, `verify_source.py`, `verify_plots.py`, and this report.

## Reproduce and inspect

From the server repository root, use these commands. The fresh check downloads bounded ranges and a source index if the local cache is absent. The source comparison fetches short WAV ranges and small VAD files.

```bash
py=faceplex/.venv/bin/python
out=data/faceplex/phase2/verification
mkdir -p "$out"
set -o pipefail
"$py" -W error::ResourceWarning -m unittest -v faceplex.real_motion.test_verify 2>&1 | tee "$out/unit.log"
"$py" -m faceplex.real_motion.verify --fresh 2>&1 | tee "$out/e2e.log"
"$py" -m faceplex.real_motion.verify_source | tee "$out/source.log"
"$py" -m faceplex.real_motion.verify_plots
"$py" -m faceplex.real_motion.prepare inspect
```

Phase 0 and 1 regression commands use the same `py` and `out`.

```bash
"$py" faceplex/simulator/demo.py --headless > "$out/simulator-regression.log"
"$py" -m faceplex.simulator.playback --actuators >> "$out/simulator-regression.log"
"$py" -m faceplex.simulator.examples "$out/simulator-inputs"
ffmpeg -y -loglevel error -f lavfi -i 'sine=frequency=523:duration=3:sample_rate=16000' "$out/simulator-inputs/audio.wav"
MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=2 \
  __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json \
  "$py" -m faceplex.simulator.playback "$out/simulator-inputs/jaw-timing.npz" "$out/simulator-inputs/jaw-timing-half.npz" \
  --audio "$out/simulator-inputs/audio.wav" --output "$out/simulator-regression.mp4" --fps 10 --size 240
ffprobe -v error -show_entries stream=codec_name,width,height,start_time,duration,r_frame_rate:format=duration \
  -of json "$out/simulator-regression.mp4" | tee "$out/simulator-regression-ffprobe.json"
git diff --exit-code 28be081 -- faceplex/simulator/head.xml faceplex/simulator/assets faceplex/simulator/tools/add_face_bones.py
uv pip check --python "$py"
```

Optional CPU smoke using the existing server PyTorch environment:

```bash
.venv-gpu/bin/python - <<'PY'
from pathlib import Path
import numpy as np
import torch

path = next(Path("data/faceplex/phase2/prepared/val").glob("*.npz"))
with np.load(path, allow_pickle=False) as d:
    motion, audio, speaking = (torch.from_numpy(d[k]) for k in ("motion", "audio", "speaking"))
    assert motion[:, :47].unfold(1, 8, 1).shape == (2, 40, 108, 8)
    assert motion.unfold(1, 8, 1).shape == (2, 393, 108, 8)
    assert audio.reshape(2, 200, 1280).shape[:2] == motion.reshape(2, 200, 2, 108).shape[:2]
    assert motion.device.type == "cpu" and speaking.dtype == torch.bool
PY
```

The [published review artifacts](../outputs/phase2/verification/) include seven plots, their contact sheet, the numerical results, and the Kian simulator regression video. The server audit directory also retains the source catalog and run logs. The [Phase 2 guide](README.md) shows how to prepare additional samples.

`validation-stereo.wav` is a 16-second audition excerpt from Meta Seamless Interaction session S1304 via the UniLS-Talk release. The two validation tracks were placed in left/right stereo and quantized to PCM16 at native rate, with no gain adjustment. [Meta Seamless Interaction](https://huggingface.co/datasets/facebook/seamless-interaction) · [UniLS-Talk release](https://huggingface.co/datasets/xg-chu/UniLSTalkDataset) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

Run from your Mac terminal to copy the plots and listen to the validation excerpt.

```bash
mkdir -p ~/Downloads/vera-phase2
scp 'jiachen:~/vera/data/faceplex/phase2/verification/*.png' ~/Downloads/vera-phase2/
scp jiachen:~/vera/data/faceplex/phase2/verification/validation-stereo.wav ~/Downloads/vera-phase2/
open ~/Downloads/vera-phase2/normal-val.png ~/Downloads/vera-phase2/source-offsets.png
open ~/Downloads/vera-phase2/validation-stereo.wav
```
