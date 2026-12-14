# Phase 7.5 lip-sync supervision

**Audit complete. Lip-sync supervision remains blocked.** Preserve the current jaw and expression masks, the frozen UniLS-Talk splits and the approved head/gaze pilot. The [acceptance criteria](ACCEPTANCE.md) were recorded before the controlled evaluation. No input from Phase 7.5 is in a training split or a PersonaPlex feature cache.

The subsequently licensed VOCASET pilot is documented in [official capture verification](VOCASET.md). It improved mouth opening estimates but left closure and timing supervision blocked. This report preserves the earlier access, PLRS and Multiface audit.

## VOCASET access and FLAME 2020 fit

VOCASET is the strongest independent **candidate** for direct supervision. It has registered 60 FPS facial geometry and synchronized audio from 12 speakers reading scripted sentences. No authenticated scan/audio pairs were present on Jiachen. The official dataset download redirects to sign-in and requires registration and acceptance of a noncommercial, single-user license. See the [project](https://voca.is.tue.mpg.de/), [registration page](https://voca.is.tue.mpg.de/register.php), [download](https://voca.is.tue.mpg.de/download.php) and [license](https://voca.is.tue.mpg.de/license.html).

The public static [example template](https://github.com/TimoBolkart/voca/blob/50bf785a880acd3e55b3e8f28eba2fc1e3c7fbfb/template/FLAME_sample.ply) has the exact FLAME 2020 vertex and 9,976-triangle indexing. Fitting the 300 identity coefficients reduced whole-mesh neutral RMS from **3.617 mm to 0.633 mm**. The remaining neutral residual and the lack of real speech tracks prevent inferring dynamic expression/jaw compatibility from this check.

The geometry solver fixes a single identity in head-local metres and fits all 100 expression coefficients jointly with bounded local jaw X, using the existing FLAME 2020 blend skinning and per-vertex displacements from neutral. A 72-frame 60 Hz controlled sequence of known FLAME motion gave **0.000085 mm** median mesh RMS, **0.000086 mm** median center aperture error and **0.00000365 rad** jaw MAE. All three near-zero center gaps were preserved. The solver reached its 160-iteration cap with maximum mesh error of **0.00103 mm**, within the predeclared geometry tolerance. These measurements establish a same-basis numerical round-trip. Dynamic fits to real captures, contact and timing across speakers remain unverified. The current registered solver requires the source to be brought to a known rigid head-local convention first. A future VOCASET evaluation must also report separate mouth-region errors, release timing and which recovered channels are identifiable. The numeric control has no speech.

### Exact assets to obtain

1. Register at MPI-IS and accept the license if its terms fit the research use. Sign in to the VOCASET download page. Contact `voca@tue.mpg.de` for a subset if the portal packages only the full corpus. Two subjects, each with at least three utterances containing combined /m/, /b/ and /p/ coverage, their neutral subject templates and native frame/timestamp information are enough for the holdout gate. An additional subject or clips can be used separately if fitting decisions need calibration.
2. Obtain the registered 60 FPS vertices and original paired audio with stable subject and sentence IDs. The official [VOCA configuration](https://github.com/TimoBolkart/voca/blob/50bf785a880acd3e55b3e8f28eba2fc1e3c7fbfb/config_parser.py) expects `data_verts.npy`, `raw_audio_fixed.pkl`, `templates.pkl` and `subj_seq_to_idx.pkl`. If the portal distributes utterances individually, retain corresponding vertex arrays and WAVs, the matching neutral mesh and the source frame metadata for each utterance. Derived animation files from the VOCA demo do not supply an independent reference.
3. The license limits possession and use to the licensee and systems controlled by the licensee or their organization. Use your machine if server or collaborator access is uncertain, or get MPI-IS permission before providing third-party access. Once transfer to Jiachen and access there are covered, use the following private data-disk directory. Keep credentials and capture files outside Git.

```bash
ssh jiachen 'umask 077; mkdir -p /media/Data/vera/rthakur/data/faceplex/phase75/vocaset-input'
scp -r "$HOME/Downloads/VOCASET-subset/." jiachen:/media/Data/vera/rthakur/data/faceplex/phase75/vocaset-input/
```

## PLRS implementation and the delayed-audio result

The strict pinned Phase 6 weights and code were used. On 143 identical full windows, the exact authors' waveform frontend and the audit produced identical mel tensors. Cosine scores agreed to **9.94 × 10⁻⁶** per window between the original diagonal matrix product and batched row-wise evaluation. Phase 6's functional resampler produces a small roundoff difference from the authors' cached kernel (**0.000208** maximum mel delta). The original Phase 6 gated aggregate was reproduced exactly in the audit. The authors take five 30 Hz mesh frames and 3,200 samples after conversion to 19.2 kHz. Their filterbank is configured at 16 kHz and includes a fixed mean/std normalization. Phase 6 uses the same frontend convention, the last complete window, and the pilot speech/energy mask. The original script drops the last such window on an equal-length input. The mask and unpublished FacePlex thresholds are replication choices. See the [official evaluator](https://github.com/kaist-ami/Perceptual-3D-Talking-Head/blob/2bf9d3bb197c1c32b74e9a9f739e35f4bd64e0c1/evaluation/evaluate_PLRS.py) and [FacePlex v1 Appendix A](https://arxiv.org/pdf/2606.30145v1).

Time zero here is the stored audio/mesh pairing. Positive values delay audio. The fixed rows are the active aligned geometry blocks within the shared interior clock. All offsets reuse those exact mesh blocks.

| Motion | Rows | Aligned | −400 ms | −200 ms | +200 ms | +400 ms | Other speaker |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase 6 synthetic A | 49 | −0.00536 | 0.05055 | −0.00251 | 0.03693 | 0.04312 | 0.15460 |
| Phase 6 synthetic B | 58 | 0.01180 | 0.08815 | 0.05874 | 0.06488 | 0.07877 | 0.25991 |
| UniLS-Talk P0120A | 49 | 0.02632 | 0.00928 | 0.01627 | 0.02233 | 0.02520 | 0.11829 |
| UniLS-Talk P0071 | 60 | 0.00563 | −0.02187 | −0.03741 | 0.02623 | −0.00509 | 0.20059 |

The active gate changes which frames count, but that alone does not explain the synthetic +400 ms result. Both delays still scored higher without an energy gate over the 138 interior frames. Restricting attention to frames that were active under every shift reduced the +400 ms advantage to **+0.00666** for A and reversed it to **−0.00691** for B. The −400 ms lead retained a **+0.07664** advantage for B in that common subset. In the small subset where both speakers were active, partner audio beat the original pairing for synthetic A (seven blocks), while B favored the original pairing (seven blocks). The large fixed-window partner scores also reflect silence and turn-taking. The controlled tests support an input-dependent content/pose/gating effect and give no evidence of a constant 400 ms timing bug.

The authors' full-mesh scorer applies no additional per-frame geometry normalization. Removing global rotation raised the aligned real excerpts from 0.02632 and 0.00563 to **0.20281 and 0.20254**, each above its own shifted and partner controls, but did not make the synthetic audit consistent. Fitting the tracked identity without removing rotation yielded only **0.0287 and 0.0068** aligned. Testing a literal 16 kHz frontend or halving waveform gain left the main synthetic +400 ms anomaly. Preserve original timing. PLRS implementation parity passes. PLRS as an independent synchronization or jaw/expression approval gate fails this pilot. No change to Phase 6 ranking or thresholds.

## Existing same-audio comparisons

In the previously independently checked human videos, across five sampled native closures, UniLS-Talk FLAME, raw pretrained UniLS and its stock smoothed preview gave **5, 4 and 2** small-gap hits. The strict three-station counts were **2, 1 and 1**. All tracked/teacher conditions preserved four visible openings, though the native-to-fitted timing and estimated mouth shapes remain inconsistent. Kian reproduced **0 of 5** tested physical closures from either source. See [Phase 4.5 matched comparisons](../data_quality/VERIFICATION.md#matched-comparison) and [lip tracking attribution](../adaptor/LIP_BOTTLENECK.md). UniLS-Talk has the stronger directly matched closure results among the current 108D sources, with insufficient quality to supervise speech. The independent Multiface comparison below uses a different utterance.


## Multiface native geometry and same-audio comparison

Evaluated one public CC BY-NC 4.0 Multiface identity and one scripted utterance, “The small boy put the worm on the hook.” Kept **14,747,291 bytes** of original assets: 130 local tracked mesh frames, one connectivity OBJ and one 48 kHz audio file with five microphones. Bounded HTTP range requests skipped the rest of the archives. The frame list is complete at capture IDs 053477–053864 in steps of three, at the declared 30 FPS. The publisher identifies the first available frame as audio time zero. The original sound is 4.311 s long. A rigid fit confirms the local binary vertices and the paired world-space OBJ agree within **0.000045 mm RMS**, with 7,306 native vertices and 10,936 faces. Cross-topology correspondence to FLAME was unavailable, and the three native lip probe pairs are clip-specific inspection measurements. See the [dataset and license](https://github.com/facebookresearch/multiface) and [asset documentation](https://github.com/facebookresearch/multiface/blob/main/documentation/DATASET_ASSET.md).

The comparison covers **4.28 s at 25 FPS**. It uses a single recorded microphone, chosen by highest recording RMS. The teacher received this track and an explicitly missing-partner diagnostic input, initialized as zeros. This probe does not enter Phase 4 or 5. Native geometry is on the original clock, resampled by timestamps. The independently transcribed words locate approximate review bands. They provide no phoneme-level ground truth.

| Same audio, 66 comparison frames | Signed center aperture range | Three-station contact proxy |
| --- | ---: | ---: |
| Native Multiface | 0.39 to 12.98 mm | 0/66 |
| Pretrained UniLS FLAME | −3.49 to 9.02 mm | 1/66 |
| Kian replay of UniLS | 0.97 to 9.78 mm | 0/66 |

Native and UniLS central apertures had **r = 0.769** at zero lag in that interval. The minimum native center aperture was **0.39 mm at 1.96 s**, with **2.47 mm** depth separation and adjacent signed gaps **0.52 and 0.58 mm**. The best UniLS frame around “boy” was **1.88 s**. Its three-station proxy passed, while the Kian replay had no contact-frame match. Around “put,” the lowest UniLS gap in the search interval occurred at **2.08 s**. The differences are descriptive. Adjacent word windows overlap, the lip point sets are from different topologies, and minima alone do not identify phoneme release latency. The native measurement detected no three-station seal. That could reflect the native tracker or probe correspondence, and this clip alone cannot validate clean lip closures or coefficient recovery. Kian reported zero physical warning and contact frames in this replay.

The new close-up MP4 shows the native mesh, UniLS FLAME and Kian replay, with a positive-aperture plot. Video PTS match the 107-frame clock, both streams span 4.28 s, FFmpeg fully decodes the file and the AAC anchor had **0 samples** of mux shift (waveform correlation **0.99999**). The [signed-gap plot](../outputs/phase75/multiface-aperture.png) shows the negative gaps omitted from the video plot. The [PLRS plot](../outputs/phase75/plrs-timing.png), [FLAME fit plot](../outputs/phase75/flame-fit-control.png) and compact JSON metrics are tracked. The MP4s live on Jiachen at `/media/Data/vera/rthakur/data/faceplex/phase75/review/`.

## Supervision decision

VOCASET is the preferred source to validate acoustic articulation. Multiface is an immediately available independent reference for opening patterns, with no verified FLAME coefficient transfer or clean closure evidence in the one-clip test. UniLS-Talk has the best directly matched closure preservation among the 108D sources tested so far, with insufficient verified physical timing and fit quality to train jaw or expression. Keep both outputs masked across the current datasets. Keep the existing head/gaze, dialogue state and semantic reaction policies. Integrate a verified single-speaker articulation source only with its missing partner explicitly represented and independent holdouts fixed. No new cache, training data or model checkpoint was written.

## Reproduction

Run on Jiachen from the repository root. Licensed models are read from the existing data disk. The MultiFace probe uses bounded HTTP byte ranges from the [publisher's public archives](https://github.com/facebookresearch/multiface). All capture and generated arrays stay outside Git.

```bash
out=data/faceplex/phase75
py=.venv-gpu/bin/python
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="data/faceplex/models/plrs/python:data/faceplex/models/unils/python:.cache/vera/compare-hubert/python"
mkdir -p "$out/external" "$out/review"
curl -fL https://raw.githubusercontent.com/TimoBolkart/voca/50bf785a880acd3e55b3e8f28eba2fc1e3c7fbfb/template/FLAME_sample.ply -o "$out/external/voca-template.ply"
"$py" -m faceplex.lip_sync.plrs_audit
"$py" -m faceplex.lip_sync.fit_registered "$out/external/voca-template.ply" "$out/fit"
python3 -m faceplex.lip_sync.multiface_excerpt "$out/multiface"
"$py" -m faceplex.lip_sync.unils_single "$out/multiface/speech.wav" "$out/multiface/teacher.npz"
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl "$py" -m faceplex.lip_sync.review_multiface "$out/multiface" "$out/review"
"$py" -m faceplex.lip_sync.plot_audit "$out" faceplex/outputs/phase75
```

The following commands recreate the silent same-basis control video. The older human/UniLS-Talk/UniLS comparison is the existing Phase 4.5 held-out review at `data/faceplex/phase45/review/teacher-held-out-bilabials.mp4`.

```bash
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl "$py" -m faceplex.adaptor.render_flame \
  "$out/fit/known.npz" "$out/fit/fitted.npz" --output "$out/fit/inverse-raw.mp4" --size 416
ffmpeg -y -v error -i "$out/fit/inverse-raw.mp4" \
  -vf "drawtext=text='Known FLAME 2020 geometry':x=10:y=10:fontsize=19:fontcolor=white:box=1:boxcolor=black@0.6,drawtext=text='Inverse fit to the same basis':x=426:y=10:fontsize=19:fontcolor=white:box=1:boxcolor=black@0.6" \
  -an -movflags +faststart "$out/review/flame-inverse-control.mp4"
```

Policy regression checks covered Phase 4.5 mask/provenance and rebuild, Phase 6 self-play clocks and selection interfaces, and Phase 7 supervision and actual pilot compatibility. All nine passed.

```bash
"$py" -m unittest faceplex.data_quality.test_prepare faceplex.synthetic.test_pilot faceplex.semreact.test_semreact -v
```
