# Phase 6 synthetic speaking pilot

The [Phase 7.5 PLRS audit](../lip_sync/VERIFICATION.md#plrs-implementation-and-the-delayed-audio-result) reproduced the official calculation. The higher delayed-audio score persists on fixed mesh windows, and head pose and audio activity affect the ranking. Phase 6 results and masks are retained.

Phase 6 reproduces the self-play, motion candidate generation and PLRS ranking workflow. The dataset is diagnostic. Jaw and expression supervision remain blocked.

## Pilot results

Five 24-second conversations produced **120 seconds of paired audio and 120 UniLS candidates** across ten speaker tracks. Independent ASR recovered the planned topic in all five. Some starts repeated a greeting, speakers occasionally swapped conversational roles, and the time cap sometimes cut off speech. The RMS proxy found 71 overlapping 40 ms frames (2.84 s) in four conversations and 41.04 s with both roles quiet.

| Measurement | First seed | Best of 12 |
|---|---:|---:|
| Mean PLRS across ten tracks | −0.00068 | 0.04514 |
| ASR bilabial-onset windows with a clean central near-seal | 21/62 | 7/62 |
| Clean central FLAME frames during active speech | 270 | 101 |
| Median minimum widest gap around those onsets | −0.30 mm | 1.65 mm |

All ten tracks improved their PLRS score under selection. The highest winner scored 0.12328 and zero tracks passed the 0.22 pilot gate. Negative signed gaps indicate projected overlap, which is why the clean-contact audit uses all three gaps and a two-sided tolerance. Several selected segments narrowed the lips more appropriately in a word while others lost a visible near-seal. The selected motion is insufficient for lip-sync supervision. The pilot remains out of Phase 5 training and was not expanded.

### Compute and storage

Audio generation took 88.51 s on one RTX 3090 Ti, or **1.36 output seconds per compute second** including prompt priming and Mimi decoding. Self-play peaked at 18.94 GiB allocated and 19.31 GiB reserved. UniLS generation plus PLRS selection took 123.78 s with 1.99 GiB peak allocated. Phase 4-style re-extraction took 7.95 s with 16.07 GiB peak allocated. These timings sum to 44.05 s per two-speaker conversation and exclude initial loading, independent ASR and rendering.

| Conversations at 24 s each | One-GPU sequential hours | Retain audio, features and winners | Retain all 24 candidates per conversation |
|---:|---:|---:|---:|
| 100 | 1.22 | 1.59 GiB | 2.13 GiB |
| 1,000 | 12.24 | 15.93 GiB | 21.32 GiB |
| 5,000 | 61.18 | 79.65 GiB | 106.62 GiB |

The estimates use the measured pilot compression and exclude pretrained weights and review media.

## Procedure and fidelity

- **Self-play.** One frozen NVIDIA PersonaPlex-7B checkpoint serves two batched, independent streaming states. Each role has its own official voice and system prompt. Two recorded tracks share an 80 ms grid. The other role's previous emitted eight-codebook Mimi row becomes the next user input, starting with silence. The pipeline generates its own speech with no microphone or external dialogue script. Saves native BF16 normalized temporal states, Mimi tokens and generated text tokens, plus separately re-extracts Phase 4 features from decoded, unshifted 16 kHz audio. The native and re-extracted states have different prompting and text inputs and are saved separately.
- **Motion.** The official full UniLS generator and XLS-R weights produce twelve independently seeded raw 108D candidates per role at 25 Hz, with temperature 1.0, CFG 1.5 and empty starting motion/style. Each role receives its own waveform first and the other waveform second. The first seeded candidate is the single-run comparison. No Savitzky–Golay filter is applied.
- **PLRS.** The actual published SpeechMeshTransformer evaluation weights load strictly into the authors' depth-10/depth-10 model. Decode native FLAME 2020 into all 5,023 vertices, linearly sample the surface at 30 Hz, and group it into disjoint five-frame windows. Compute matched speech/mesh embedding cosine similarities and average them across audio-active windows. Use the authors' published evaluation frontend, which resamples gated 16 kHz PCM to 19.2 kHz before extracting the fbank with a 16 kHz parameter. Rank each speaker independently. Store every seed, score, winning index and score-gate result.
- **Pilot decisions.** Five fixed topics cover a book fair, camping, a museum trip, a recipe and bus directions. Each session lasts 24 seconds. Prompts encourage distinct styles, pauses, turn-taking and occasional interjections. Audio activity is a 40 ms RMS proxy at 0.01, and PLRS windows use an RMS floor of 0.01 and a strict minimum score of 0.22. The numerical gates are pilot assumptions. The v1 appendix does not give the numeric thresholds. The corpus label syntheticv2_plrs22 suggests a cutoff but does not verify it. No proprietary prompts, model assets or data from the FacePlex authors were used.

[FacePlex v1 Appendix A.1–A.3 and B.1](https://arxiv.org/pdf/2606.30145v1) · [FacePlex v2 Appendix D.5](https://arxiv.org/pdf/2606.30145v2) · [NVIDIA PersonaPlex](https://github.com/NVIDIA/personaplex) · [UniLS release](https://huggingface.co/xg-chu/UniLS) · [Published PLRS implementation and weights](https://github.com/kaist-ami/Perceptual-3D-Talking-Head#download-model).

## Articulation and playback

Audio word onsets come from an independent Whisper tiny.en pass on each decoded track. The first conversation was intelligible and recognizable as a book-fair discussion in both the decoded audio transcript and the native tokens. Speaker separation is checked independently by exact previous-tick peer token equality and distinct output streams. Short overlap can include interruptions, backchannels and codec tails. The pilot does not label intent.

The lip audit measures head-local FLAME landmarks around likely bilabial word onsets. A clean central near-seal requires all three signed vertical gaps to be within ±0.5 mm at least once within two motion frames of the approximate ASR onset. This is a geometry diagnostic and does not establish full-width contact or phoneme timing ground truth. The first seed for Maya produces a clean near-seal around “meet.” The PLRS winner leaves a minimum widest gap of 3.46 mm in that window. At “paper,” the same winner improves the minimum gap from 11.00 to 1.34 mm and still misses a near-seal.

The first selected pair scored −0.02128 and +0.00641 with its aligned audio. Delaying that audio by 400 ms raised the scores to +0.01672 and +0.03628. The diagnostic delay was kept outside generation and selection. A native-16-kHz frontend variant and a real S1304 comparison changed scores too. These controls show that the absolute ranking needs calibration before it can certify articulation on these samples.

Kian used the existing full FLAME-to-27-actuator adaptor and stock dynamics. The three final MP4s decoded completely with 600, 132 and 132 consecutive frames at 25 FPS. All twelve audio anchors matched at zero mux offset, with minimum correlation 0.99992. Concatenating pre-muxed AAC clips initially gave a 63 ms video timestamp offset. Resetting the composed frame timestamps against one PCM track fixed the output, while leaving the motion inputs intact. The real reference excerpt uses its own original audio. The FLAME aperture check measures source geometry before simulation and the robot measurement uses the actual simulated lip rim.

For Ben in the first conversation, the selected FLAME candidate had six clean active frames, while Kian reached six with direct positioning and one under stock physics. Maya had zero under all three measures. Both stock tracks replayed 600 in-range frames without physics warnings or proxy contacts. The rig can therefore lose a brief closure the source carries, and the source can miss closure before the adaptor ever runs.

## Dataset and reproduction

All samples remain in their own synthetic diagnostic split. Each provides 24 s of separate speaker tracks, timed activity estimates, two sets of native and Phase 4 features, candidate scores, 600 × 108 frames per role and explicit Boolean masks. The loader returns the existing Phase 5 Pair layout. All masks are false and the Phase 5 dataset rejects the pilot for training. The original splits and real data are intact.

Run from the root on Jiachen. The pretrained assets live in the ignored data/faceplex/models directory. The pinned official PLRS model_eval.pth is 849,504,286 bytes with SHA-256 edfa384fb1d76d9bc76cd19a092dc9a76be618d6dd7b6c0cc4e9918ba7428fcc. The existing pretrained PersonaPlex and UniLS runtimes are reused. The official voice archive and a local Whisper tiny.en checkpoint support audio generation and independent review.

```bash
cd ~/vera
export OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="data/faceplex/models/plrs/python:data/faceplex/models/unils/python:.cache/vera/compare-hubert/python"
.venv-gpu/bin/python -m faceplex.synthetic.selfplay
.venv-gpu/bin/python -m faceplex.synthetic.selfplay --start 1 --count 4
.venv-gpu/bin/python -m faceplex.synthetic.select synthetic-{001,002,003,004,005} --rms-floor .01 --min-plrs .22
.venv-gpu/bin/python -m faceplex.synthetic.audit synthetic-{001,002,003,004,005}
.venv-gpu/bin/python -m faceplex.synthetic.controls
MUJOCO_GL=egl .venv-gpu/bin/python -m faceplex.synthetic.review
.venv-gpu/bin/python -m unittest -v faceplex.synthetic.test_pilot
```

Use an empty output root or inspect the existing immutable first runs. Generation can resume a saved audio/native pair when Phase 4 extraction has not yet finished. The tests cover exact token routing, the 30 Hz window grid, silence and cutoff handling, and rejection by the training loader.

Outputs live under /media/Data/vera/rthakur/data/faceplex/phase6.

| File in review/ | What to inspect |
|---|---|
| selected-conversation.mp4 | Both book-fair speakers on Kian, with Maya on the left channel and Ben on the right |
| single-vs-selected-flame.mp4 | Two close-up excerpts showing seed 0, the PLRS winner and Kian, with the measured aperture below |
| synthetic-vs-unils-talk.mp4 | Synthetic “meet” followed by real “month” at 2.64 s, with identical comparison settings and each excerpt's own audio |
| selection.png | First-seed score and best-of-twelve score for each role against the pilot cutoff |
| pilot.json | Sample-level metadata, verified hashes, all seeds and scores, ASR evidence and measured costs |
| plrs-controls.json | Aligned, delayed, partner and alternative mel preprocessing score checks |
| results.json and rig-check.json | Pilot totals, extrapolation, and first-pair kinematic and physical closure checks |

The [score plot and numerical summaries](../outputs/phase6/) are published in Git. The [Phase 4.5 report](../data_quality/VERIFICATION.md) remains the authority for the original real-motion masks.

The real reference excerpt uses [UniLS-Talk](https://huggingface.co/datasets/xg-chu/UniLSTalkDataset) and the original audio from [Meta Seamless Interaction](https://huggingface.co/datasets/facebook/seamless-interaction), under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Raw data, media, feature caches, pretrained weights and licensed FLAME assets stay on Jiachen.
