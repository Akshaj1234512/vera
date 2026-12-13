# Phase 4 PersonaPlex features

This stage converts both recorded speakers into role-ordered temporal states using frozen NVIDIA PersonaPlex-7B. It leaves the source audio, 108D motion, splits, and existing Kian playback assets in place. Every cache retains the warning that this pilot is unsuitable for lip-sync supervision. The [Phase 4 verification report](VERIFICATION.md) records the fresh reproducibility check and remaining limitations.

## Model and alignment

FacePlex v2 Section 3.1 defines a 4096-wide output-position state from the temporal transformer and one state every 80 ms. Appendix A.5 specifies using both Mimi audio tracks, avatar in self and user in partner, bfloat16 cache storage, and pairing output state `h[p]` with FLAME frames `2p` and `2p+1`. It documents this packing for its synthetic dialogue corpus. It does not give enough information to reconstruct all text or prompts used during extraction for real recordings. FacePlex v1 Appendix B describes caching `transformer_out`. The published PersonaPlex code returns that value after its final temporal output normalization, before the text and depth heads. We use all 32 temporal blocks and that final normalization. [FacePlex v2 §3.1 and App. A.5](https://arxiv.org/pdf/2606.30145v2) · [FacePlex v1](https://arxiv.org/pdf/2606.30145v1) · [NVIDIA forward and delay code](https://github.com/NVIDIA/personaplex/blob/3428dfd95309a7f3c84fd93259ded0f810d1ff91/moshi/moshi/models/lm.py).

- The source WAV-equivalent samples are already normalized to ±1 at 16 kHz. Each mono track is resampled to 24 kHz with the same causal Kaiser FIR used in VERA DyaPlex. It retains a 0.625 ms filter group delay and clips only interpolation overshoot at ±1. Silence and overlapping speech are encoded as actual audio, with no VAD gating or gain normalization. The codec batch has two independent audio streams. Its state resets at each conversation. [VERA causal resampler](https://github.com/Akshaj1234512/vera/blob/rishabh-dyaplex/dyaplex/pcm_resample.py).
- Mimi emits eight codebooks per speaker for each 1,920-sample 24 kHz block, one semantic and seven acoustic. Token row `p` represents `[p·0.080, (p+1)·0.080)` and first exists after the block arrives. No whole-frame shift is applied to compensate for codec buffering. The cache includes the block-end and target-start clocks separately. [Mimi design and latency](https://github.com/kyutai-labs/moshi#the-mimi-neural-codec).
- Either participant can be self. Role 0 uses participant A as self and B as partner. Role 1 swaps them. Read the selected role together with the corresponding participant's FLAME and speaking mask. The model's row order is text, eight self codes, eight partner codes. Audio is teacher-forced using fixed recorded tokens, including through overlap. PersonaPlex's text stream is filled with its native padding ID 3. Each clip starts with BOS and no text or voice prompt. These are explicit independent-replication choices for the audio-only prepared pilot. Exact equivalence to FacePlex's private real-data prompts or inner-monologue tokens is unknown.
- Use the pinned PersonaPlex `forward_train` input layout from the upstream model and VERA DyaPlex. Start from BOS, shift acoustic lanes by one step, keep the semantic and text lanes at zero delay, then evaluate causal temporal attention on the previous delayed row for each output position. For output `p`, both semantic lanes can see recorded row `p−1` and both acoustic lanes can see recorded row `p−2`, when these exist. The first output is the actual pretrained BOS state, with no recorded speech yet. The final recorded row remains cached even when it is too late to contribute to the final aligned output state. The prefix-suffix probe checks causality on the waveform, Mimi token, and hidden-state boundaries. This extraction is offline and does not run FacePlex's streaming prediction or speculate about future user audio. [VERA teacher-forcing implementation](https://github.com/Akshaj1234512/vera/blob/rishabh-dyaplex/dyaplex/speech.py).
- The stored motion pair lookup uses the exact prepared timeline. An odd final motion frame gets a repeated final-frame index, marked invalid for supervision, and zero PCM fills the partial final codec block. The pilot has even complete pairs and requires no tail padding. No face or audio time is shifted to compensate for source tracking quality.

The pinned model is [`nvidia/personaplex-7b-v1`](https://huggingface.co/nvidia/personaplex-7b-v1) at revision `fdaf4090a61cb315c138a1faee287ffd6c716309`, with `model.safetensors` SHA-256 `db1290db583cdaa6cb4de444ed279e0b586ca2a372b41434b07a7461c8c0e2f4`. The existing Mimi file `tokenizer-e351c8d8-checkpoint125.safetensors` matches the release at SHA-256 `09b782f0629851a271227fb9d36db65c041790365f11bbe5d3d59369cf863f50`. The existing installed NVIDIA code is pinned at `3428dfd95309a7f3c84fd93259ded0f810d1ff91`. Both hashes are verified from the local files before inference. Checkpoint files and numerical caches stay on Jiachen's data disk.

## Cache and inspection

Each Safetensors file contains BF16 `hidden[2,T,4096]`, int16 `mimi_codes[2,T,8]` in original participant order, target-start and token-end timestamps, and the motion timestamps, index pairs, and validity masks. Its metadata records the checkpoint hashes and version, chosen processing policies, role/participant mapping, split, source start on the parent clock, and SHA-256 of the referenced Phase 2 NPZ. Both original audio tracks, the 108D motion, speaking masks, and optional reaction labels are available in that referenced file. A missing reaction annotation stays absent. The source path is relative to the configurable prepared directory.

The extractor rejects an incompatible existing cache instead of combining results from different inputs or policies. It verifies each written cache after an atomic install. All cache storage is under Jiachen's data disk. The inherited P0049 quiet/bleed and P1125 gaze/blink flags are recorded alongside the pilot-wide audio-to-face and lip-sync warnings. [Phase 2 verification](../real_motion/VERIFICATION.md) · [Phase 3 verification](../adaptor/VERIFICATION.md) · [Lip bottleneck audit](../adaptor/LIP_BOTTLENECK.md).

From the root of the Jiachen checkout, use the existing `.venv-gpu` and select one available GPU. The paths below reuse the local checkpoint and codec. Override them with `--weights` and `--mimi` if the same files are located elsewhere.

~~~bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 NO_TORCH_COMPILE=1 \
  .venv-gpu/bin/python -m faceplex.speech_features.extract --smoke

.venv-gpu/bin/python -m faceplex.speech_features.inspect \
  'data/faceplex/phase4/features/val/V00_S1304_I00001187_P####_start_0032.safetensors' \
  --out data/faceplex/phase4/visualizations/validation \
  --kian data/faceplex/phase3/validation/kian.mp4
~~~

Supply `--sample 'V00_S1304_I00001187_P####_start_0032'` to extract just that conversation. The plot shows both waveforms, speech/overlap flags, the codec and motion time grids, RMS and step changes of hidden vectors, both jaw traces, and head/gaze for the selected participant. The optional MP4 reuses the existing Phase 3 stereo replay and aligns an aperture-independent timeline cursor to the same motion PTS. Neither the feature norms nor the video establishes semantic understanding or physical speech-to-face sync.

## Pilot measurements

The two-second real-audio smoke test yielded 25 states per role. Swapping speakers swapped the states exactly. Replacing one waveform suffix preserved every earlier token and every hidden state through the last output that could use the unchanged prefix. The other speaker's codec tokens were identical across the complete excerpt. A silence check emitted one real Mimi row per role and the partial-final-frame check emitted one row with an invalid second motion slot. The upstream NVIDIA streaming-cache inputs exactly matched the teacher-forced batched rows after explicitly priming the reserved BOS slot. The BF16 streaming vs batch hidden values differed by a mean absolute 0.0145 and a maximum of 0.15625. The first comparison omitted the streaming cache's reserved slot, which overwrote the first semantic row in that diagnostic. The extraction follows `forward_train` and uses the corrected streaming comparison as its check.

| Metric | Measured on one RTX 3090 Ti |
|---|---:|
| Successfully cached | 6 conversations, 12 role sequences |
| Source conversation duration | 96 s |
| Hidden shape per conversation | `(2, 200, 4096)`, bfloat16 |
| Mimi and temporal extraction | 5.44 s + 0.67 s |
| Recorded conversation seconds per second | 15.73 |
| Pretrained model and codec load | 5.09 s, after file verification |
| Peak CUDA allocation / reservation | 16.07 / 17.80 GiB |
| Total cache size | 19.77 MB |
| Cache storage per conversation minute, both roles | 12.36 MB |

Throughput excludes cold checkpoint hashing, cache writing, and visualization. At this pilot rate and clip length, 1,000 similar 16-second pairs would take about 17 minutes of extraction and 3.30 GB of feature storage; longer contexts and I/O may change that. No pilot waveform overshot full scale during resampling. Cache checks reloaded all six files, verified the original source hashes and temporal mapping, and rejected an incompatible metadata identity for each. Source splits stayed at 3 train, 1 validation, and 2 test. The validation replay had 400 consecutive frames at 25 FPS and 16 seconds of stereo audio. All six checked waveform anchors retained zero sample offset after adding the timeline.

Cache files, `pilot.json`, and `smoke.json` are under `/media/Data/vera/rthakur/data/faceplex/phase4/features/`. The timeline images, verification JSON, and replay are under `/media/Data/vera/rthakur/data/faceplex/phase4/visualizations/`. Kian's existing simulator and adaptor are used as reference playback. Phase 4 establishes computational alignment while the inherited source tracking and actuator limitations still block lip-sync supervision.

The [Phase 4 review outputs](../outputs/phase4/) include the replay, plots, and measurements. The replay pairs Kian's rendered motion and the feature timeline with stereo speech from Meta's Seamless Interaction dataset by Agrawal et al., as distributed through UniLS-Talk. [Seamless Interaction dataset](https://huggingface.co/datasets/facebook/seamless-interaction) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) · [UniLS-Talk](https://huggingface.co/datasets/xg-chu/UniLSTalkDataset).
