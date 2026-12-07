# VERA speech-motion: G/R, DyaPlex and Audio2Face

Branch `rishabh-dyaplex`. This branch holds the models that make VERA's robot head move while it talks
and listens. Every model here drives the same simulated face: Samhita's rig
([`rig/robotic_head_rig.xml`](rig/robotic_head_rig.xml)). It runs in MuJoCo and has 27 actuators
(neck yaw/pitch/roll, 4 eye hinges, jaw, and 19 skin sliders for brows, lids, lips, cheeks, nose and chin).

There are three tracks of work:

1. **G/R** (`speech_ai/`): the model from the spec (`Speech.pdf`). G generates robot motion from human
   motion and conversation audio, and can substitute a gesture when a joint is missing. R predicts what
   an observer would read from that motion and is used to train G.
2. **DyaPlex reproduction** (`dyaplex/`): a rebuild from the paper of NVIDIA's full-duplex
   speech→motion model, since NVIDIA released no code or weights. It was later adapted to a face-only
   version that drives the rig.
3. **NVIDIA Audio2Face-3D + Audio2Emotion** (`nvidia-audio2face-audio2emotion/`): NVIDIA's released
   networks driving the rig, plus a full-duplex controller around them (talking, listening,
   interruptions, audio-device I/O). This is the only path that runs today with real released weights.

Nothing has run on physical hardware yet. All motion is simulated, and no human ratings have been
collected.

---

## Status at a glance

| Track | What works now | Main evidence | Blocked on |
| --- | --- | --- | --- |
| G/R | Trained on real Seamless Interaction motion and audio (46 people, 155 min). With the neck locked it recovers acknowledgments through eyes, lids and brows. Live loop, network robot bridge and rater-study tooling are built | [`EXPERIMENTS.md`](EXPERIMENTS.md) | Human observer ratings (votes are currently synthetic), PersonaPlex-7B states, a physical robot |
| DyaPlex | Full paper pipeline at toy scale (26/26 e2e checks pass). A laptop-scale run on 137 real pairs. A face-only adaptation (`face-v1`) with frozen FAU codec, real Mimi/text inputs, a speech cache, a native streaming face decoder and PortAudio I/O. A trained **speech-blind** control was evaluated on held-out conversations | [`dyaplex/`](dyaplex/README.md), [`runs/dyaplex-e2e/REPORT.md`](runs/dyaplex-e2e/REPORT.md), [`VERA_FACE_HANDOFF.md`](VERA_FACE_HANDOFF.md) | **PersonaPlex-7B weights (HTTP 401, gated)**. Without them there is no speech-conditioned model yet. SPECTRE/FLAME assets. Paper-scale GPU training |
| Audio2Face (+A2E) | Released A2F v3.0 on CPU and CUDA, bit-identical streaming, a full-duplex controller with barge-in, echo handling, gaze cues and authored affect. Paced and virtual-audio-device runs miss **0 speaking frames** on the frozen held-out suite | [`nvidia-audio2face-audio2emotion/`](nvidia-audio2face-audio2emotion/README.md), [`VERA_FACE_HANDOFF.md`](VERA_FACE_HANDOFF.md) | A2E v3.0 weights on the server (HTTP 401; it ran on the laptop earlier). Physical mic/speaker and rig validation |

---

## Result videos

All videos show Samhita's rig in MuJoCo, with audio. Click a link to open it on GitHub.

**DyaPlex reproduction**

| Video | What it shows |
| --- | --- |
| [`rig.mp4`](runs/dyaplex-e2e/rig/rig.mp4) | The reproduced DyaPlex pipeline end to end (speech tower → motion tower → codecs → rig) on a 20 s real Seamless conversation. Jaw follows speech at r = 0.31, against a 0.44 reference. It uses the tiny overfit test model |
| [`dyaplex_speech_blind_vs_a2f.mp4`](demos/server/dyaplex_speech_blind_vs_a2f.mp4) | The trained speech-blind DyaPlex control compared with released A2F on a held-out conversation, with identical audio |
| [`dyaplex_partner_aligned_vs_delayed.mp4`](demos/server/dyaplex_partner_aligned_vs_delayed.mp4) | DyaPlex given the partner's face motion on time (left) vs delayed 1.6 s (right). Delay changes most generated motion |
| [`dyaplex_vs_a2f.mp4`](nvidia-audio2face-audio2emotion/demos/dyaplex_vs_a2f.mp4) | The DyaPlex e2e conversation driven by DyaPlex (left) and by Audio2Face + behaviors (right) |

**NVIDIA Audio2Face-3D + Audio2Emotion**

| Video | What it shows |
| --- | --- |
| [`vera_vs_sdk_default.mp4`](nvidia-audio2face-audio2emotion/demos/vera_vs_sdk_default.mp4) | On a held-out real conversation, NVIDIA's raw emotion model paints everyday talk as sad or fearful (top). The calibrated, gated version keeps the face neutral and nods at learned times (bottom) |
| [`a2f_vs_loudness_jaw.mp4`](demos/server/a2f_vs_loudness_jaw.mp4) | Released A2F vs a loudness-driven jaw on a held-out role. A2F jaw-vs-face r .475 vs .142 |
| [`a2f_auto_barge_in.mp4`](demos/server/a2f_auto_barge_in.mp4) | Automatic barge-in. The partner interrupts, the robot stops within about 250 ms and its mouth settles, then it resumes |
| [`a2f_cuda_interruption_080s_hold.mp4`](demos/server/a2f_cuda_interruption_080s_hold.mp4) | Scripted interruptions and recovery on CUDA with the 0.80 s playback hold |
| [`a2f_gaze_cues.mp4`](demos/server/a2f_gaze_cues.mp4) | Gaze and neck direction cues, including dropout recovery, while speaking and being interrupted |
| [`a2f_neutral_vs_dialogue_emotion.mp4`](demos/server/a2f_neutral_vs_dialogue_emotion.mp4) | The same held-out speech with no emotion (left) vs authored dialogue emotion (right) |
| [`vera_turns.mp4`](nvidia-audio2face-audio2emotion/demos/vera_turns.mp4) | Turn taking: the robot speaks (neutral, joy, anger) and listens, with a "sympathetic" cue while listening |
| [`emotions.mp4`](nvidia-audio2face-audio2emotion/demos/emotions.mp4) | One sentence with six emotion inputs. The emotion carries onto the limited-joint rig through brows, lids and mouth corners |
| [`a2e_anger.mp4`](nvidia-audio2face-audio2emotion/demos/a2e_anger.mp4) | Audio2Emotion picks up anger from the voice alone and drives the face with it |
| [`retarget_methods.mp4`](nvidia-audio2face-audio2emotion/demos/retarget_methods.mp4) | Four ways of mapping A2F onto the 27 actuators. Landmark retargeting, the default, is the best |
| [`partner_bleed.mp4`](nvidia-audio2face-audio2emotion/demos/partner_bleed.mp4) | Without gating, A2F lip-syncs the partner's voice. Own-voice gating fixes it |
| [`noise_vs_silence.mp4`](nvidia-audio2face-audio2emotion/demos/noise_vs_silence.mp4) | White noise moves the mouth and silence does not, so the input must be the robot's own speech only |
| [`identities.mp4`](nvidia-audio2face-audio2emotion/demos/identities.mp4) | Claire, James and Mark identities on the same audio. Claire transfers best |

The `demos/server/` videos were copied from `runs/vera-face-20261202-jlian2/` on jlian2, which is not
in git.

---

## Repository layout

| Path | What it is |
| --- | --- |
| [`speech_ai/`](speech_ai/README.md) | G/R model: data (`gr_data`, `gr_dataset`, `seamless`, `human`), model (`gr_model`), training (`gr_train`), evaluation (`gr_eval`), live runtime (`gr_runtime`, `gr_link`), rig embodiment (`embodiment`), PersonaPlex capture (`personaplex*`). New in the latest work: `face_clock.py` (shared face/command clock), `gaze.py` (directional gaze/neck cue controller), `model_assets.py` (pinned-release hash verification) |
| [`dyaplex/`](dyaplex/README.md) | DyaPlex reproduction: data prep, causal part codecs, PersonaPlex speech tower hooks, motion tower, streaming sampler, evaluation, baselines. Face-only VERA adaptation: `face_data.py`, `speech_cache.py`, `live_face.py`, `device_face.py`, `partner_face.py`, `pcm_speech.py`, `pcm_resample.py`, `voice_prompt.py`, `verify_face_speech.py` |
| [`nvidia-audio2face-audio2emotion/`](nvidia-audio2face-audio2emotion/README.md) | A2F-3D v3.0 and A2E v3.0 ported to Python/ONNX Runtime. Retargeting, behaviors, streaming, the `vera.py` engine, and the newer two-channel controller `duplex.py` / `device_duplex.py` (PortAudio), `echo.py`, `ort_session.py` |
| [`rig/`](rig/) | Samhita's head (`robotic_head_rig.xml`, `human_head_skin.skn`). Not edited. Fixes such as gravity compensation are applied at load time |
| [`scripts/`](scripts/) | GPU setup (`gpu/`), DyaPlex smoke pipeline, and the `vera_*` evaluation harness: frozen face suite, lip-event scoring, blind review packets, echo/gaze/affect audits, PortAudio virtual-device runs, PersonaPlex device bridge, rig dynamics, asset acquisition |
| [`tests/`](tests/) | Repo tests (G/R, DyaPlex, face-v1, face clock, model assets, lip events, blind review). The NVIDIA folder has its own `test_vera.py` / `test_duplex.py` |
| [`examples/`](examples/) | Example calibration, intents, manifests, rating sheets, and the frozen held-out face suite `vera-face-suite-jlian2.json` |
| `runs/`, `data/` | Saved models, demo videos and the data they came from. Large and dataset-derived outputs are git-ignored, including `runs/dyaplex-laptop/`, `data/dyaplex-laptop/`, `runs/vera-face-*/`, `data/seamless-motion/` and `third_party/` |
| [`EXPERIMENTS.md`](EXPERIMENTS.md) | Full G/R design, data, results and caveats |
| [`VERA_FACE_HANDOFF.md`](VERA_FACE_HANDOFF.md) | Server (`jlian2`, RTX 3090 Ti) handoff for Dec 2–7 2026: every A2F / DyaPlex face experiment, with exact reproduction commands |
| `Speech.pdf` | The original spec (Akshaj's notes) |

---

## Quick start

```sh
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m speech_ai --help     # G/R commands (gr-seamless, gr-dataset, gr-train, gr-replay, gr-live, ...)
.venv/bin/python -m dyaplex --help       # DyaPlex commands (prepare, train-codec, tokenize, build-streams, cache-speech, train-tower, infer, evaluate, bench, ...)
```

Run everything from the repo root. The Audio2Face folder has its own venv and setup; see
[its README](nvidia-audio2face-audio2emotion/README.md). For GPU setup see
[`dyaplex/GPU_RUNBOOK.md`](dyaplex/GPU_RUNBOOK.md) and `requirements-gpu.txt`. For the Linux server
setup (CPU/CUDA A2F venvs, Mesa EGL rendering, GPU-0 launcher) see the
"Reproduce" section of [`VERA_FACE_HANDOFF.md`](VERA_FACE_HANDOFF.md) and `scripts/vera_face_env.sh`.

---

## 1. G/R (`speech_ai/`)

**Model.** G predicts the next 500 ms of motion for all 27 rig channels:
M_r = G(M_h, x_t, b_m, q_t). The inputs are:
- M_h: 500 ms of human head, gaze and 16 action units
- x_t: both speakers' audio features (plus PersonaPlex states when available)
- b_m: a capability descriptor of enabled joints, ranges and speeds
- q_t: the measured robot state

G is a small causal transformer. R is an observer model, P(meaning | motion). It only scores motion
and never drives the robot. Profiles are `full`, `fixed-neck-pitch`, `fixed-neck` and `fixed-eyes`,
or a custom calibration JSON.

**Data.**
- The teacher is real measured motion from Seamless Interaction, the dataset DyaPlex trains on.
  Training uses naturalistic/dev (46 participants, 155 min). Testing uses naturalistic/test
  (8 streams, 27 min).
- Votes come from a rule-based observer, so all scores below are **real motion + synthetic votes**.

**Held-out result** (mean P(intended meaning)). The test split was used only for this final score.

| | Retarget (zero-latency upper bound) | Hold still | **G** |
| --- | ---: | ---: | ---: |
| fixed-neck-pitch / enthusiastic ack | 0.163 | 0.019 | **0.514** |
| fixed-neck / enthusiastic ack | 0.165 | 0.019 | **0.552** |
| full / neutral ack | 0.573 | 0.130 | 0.244 |
| macro over 12 cells | 0.451 | 0.320 | **0.461** |

- **Neck locked:** G recovers acknowledgments through eyes, lids and brows. This is the substitution
  the spec asks for, under the assumed observer.
- **Full face:** G is weaker than the retarget because it forecasts 500 ms ahead.
- **Regression to the mean:** G under-moves fast articulators. In the demo window its jaw moves 1.6°
  where the retarget moves 13.6°.
- **Recommended next design:** fast articulators follow the stream at frame rate, and G plans only
  the social channels.

**Rig fixes and findings.**
- **Gravity compensation** is applied at load. Without it the head topples to its joint limits and
  the face sliders sag by about 2.8 mm.
- **Blinks are invisible:** closed lids cannot cover the eyeballs.
- **Brows:** a brow lower is barely visible.
- **Skin:** there is a seam artifact on the right cheek.

**Built tooling.** Live loop over TCP (`gr-live --listen`), a network robot bridge, paired-trial
recording, blinded rating packets and vote merging (`gr-rating-packet` → `gr-votes` → `gr-evaluate`),
and evidence tiers that are never pooled.

Full detail, the PDF→implementation map and reproduction commands are in [`EXPERIMENTS.md`](EXPERIMENTS.md).
The current model and demo (`runs/gr-real/`) are reproduced by the commands there and are not in this
checkout. The committed older demos are [`runs/gr-v2/demo-g-full/replay.mp4`](runs/gr-v2/demo-g-full/replay.mp4)
and [`demo-g-fixed`](runs/gr-v2/demo-g-fixed/replay.mp4). They come from the earlier 8-joint head and a
scripted teacher.

---

## 2. DyaPlex reproduction (`dyaplex/`)

DyaPlex ([arXiv 2606.03874](https://arxiv.org/abs/2606.03874)) is NVIDIA's full-duplex speech→motion
model:
- a frozen PersonaPlex-7B speech tower
- a motion tower that cross-attends to all 32 speech layers
- causal RVQ-VAE motion codecs at 12.5 Hz
- training on Seamless Interaction

NVIDIA released no code or weights, so everything here is built from the paper plus pinned upstream
code (PersonaPlex `3428dfd`, GestureLSM `f52ac2f`). Every assumption and stand-in is tagged in
[`DEVIATIONS.md`](dyaplex/DEVIATIONS.md).

### 2a. Paper pipeline

- **Smallest end-to-end test** ([REPORT](runs/dyaplex-e2e/REPORT.md)): all 26 checks pass. They cover
  data sync, causal codecs, teacher-forced vs streaming speech states, tower causality, KV cache vs
  recompute, and finite in-range rig commands. Rig jaw vs speech envelope is r = 0.31, against a
  reference of 0.44. This is a plumbing test, not a quality result.
- **Laptop-scale run** (`config.LAPTOP`, Nov 30):
  - data: 137 / 23 / 18 real naturalistic pairs, 7.9 h of training motion
  - inputs: real Mimi codes and inner monologue
  - speech tower: random weights, because the 7B model needs more than 16 GB
  - codecs: trained 6k–12k iterations. The face codec from this run is reused below.
- **Prepared but not run at scale:** the GPU runbook (64×H100 plan, about 200–250 H100-hours), Table 2
  evaluation, ablations, the `bench` latency benchmark, and the DualTalk / A2P baseline exports
  ([BASELINES](dyaplex/BASELINES.md)).

### 2b. Face-only VERA adaptation (server `jlian2`, Dec 2–7)

The latest work is a face-only layout for driving the rig.

**Layout (`face-v1`).** Each 80 ms tick is `[A] 4 codes [B] 4 codes`. It covers the jaw plus 24 FAUs
from the frozen face codec and uses no body slots. Head and gaze come from a separate cue controller.

**Data and inputs.**
- **Cohort:** a portable cohort was built and then expanded to 8 train / 3 val / 3 test pairs.
  The 3 frozen held-out test conversations are unchanged.
- **Frozen codec check:** jaw reconstruction MAE is 0.18–0.34° and the encoder and decoder are
  verified causal.
- **Speech inputs:** these come from Kyutai's public CC BY 4.0 Mimi and SentencePiece release, which
  is hash-identical to PersonaPlex's.
  - **Resampler fix:** the upstream file loader delayed audio by 32 ms. A causal resampler with
    0.625 ms of delay replaced it.
  - **Voice prompt:** each conversation starts from a fixed pre-session eSpeak voice prompt. This
    removes leakage of future test audio into the prompt.

**Infrastructure** (all verified on fixtures with random speech weights):
- **Two-stage training:** `cache-speech` stores 8 selected speech layers. The plan for the real
  model is 1,242 chunks, 4.8 GiB. `train-tower --speech-cache` then trains from it. Online and
  cached runs give identical results.
- **Streaming and devices:** `dyaplex.live_face` handles incremental streaming, paced replay and
  PortAudio devices. It supports cancel/resume interruption and a −1/0 causal speech offset.
  Articulation is gated by the robot audio actually playing.
- **Streaming face decoder:** incremental causal FAU decode takes 3.6 ms p50 on CPU.
- **Partner face input:** timestamped partner-FAU observations arrive over a Unix socket.
- **Speedups:** shared RoPE factors cut motion-tower p50 by about 15–27% on CUDA, with bit-identical
  output. Sampling now stays on the GPU between steps.

**Trained speech-blind control** (`no_cross_attn`, 500 steps on GPU). This was the only model that
could be trained without the gated LM.
- **Validation:** CE fell 6.949 → 6.908, barely below a code-frequency prior (6.949).
- **Held-out jaw:** jaw-vs-FAU correlation is about 0 (−0.07 speaking).
- **Matched partner-masked control:** this was a second trained model. Partner motion gave no
  consistent articulation gain.
- **Partner timing test:** delaying partner motion by 1.6 s changed most generated codes and slightly
  worsened scores. The model is sensitive to partner timing, but the evidence is weak (3
  conversations, 1 seed).

**The main result is still missing.** The speech-conditioned pilot needs the PersonaPlex-7B LM, which
returned HTTP 401 at every check. The run commands are ready in the handoff under "Shortest next run
after access is restored".

---

## 3. NVIDIA Audio2Face-3D + Audio2Emotion (`nvidia-audio2face-audio2emotion/`)

NVIDIA's own `network.onnx` files run unmodified in ONNX Runtime. The CUDA-only SDK around them was
ported to Python (windowing, GRU state, post-processing, ARKit solver, A2E post-processing).
Retargeting onto the rig uses skinned landmarks, the best of four methods tested (transfer r
0.94–0.95).

### 3a. Laptop results (Apple M4 CPU, Nov 2026)

- **Lip sync:** on 8 unseen Seamless speakers, A2F jaw vs measured jaw-drop is r = 0.50. Loudness
  alone gives 0.25. Claire is the best identity and the default.
- **Speed:** 0.21× real time on CPU. Streaming is bit-identical to offline.
- **Latency:** the network has 0.27–0.75 s of built-in lookahead. This becomes a playback hold on
  the robot's own speech.
- **A2E bias:** raw A2E reads everyday speech as "sad" 50–55% of the time.
  - **Calibration:** fitted on RAVDESS with bias and temperature, plus a 0.5 confidence gate. Spurious
    emotion on neutral speech drops 0.34 → 0.07.
  - **Consequence:** sadness has to come from the dialogue state.
- **Listening:**
  - **Rule nods:** they do not beat random timing.
  - **Learned nods:** a GRU listener does only slightly better than random (F1 0.10–0.12 vs
    0.09–0.10).
  - **Listening expression:** this needs the partner's face (a camera), not their voice.
- **`vera.py` engine:** A2F, calibrated A2E, an emotion policy, the listener, and neck motion and
  blinks. Demos are in [`demos/`](nvidia-audio2face-audio2emotion/demos/).

### 3b. Server results (`jlian2`, Dec 2–7): full-duplex controller on the frozen suite

**Frozen held-out suite** ([`examples/vera-face-suite-jlian2.json`](examples/vera-face-suite-jlian2.json)):
- 3 official Seamless test conversations, each played in both role orders (6 roles), 30 s windows
- windows chosen from audio phase only, before any tuning
- the reference is each speaker's observed FAU projected onto the same rig

All runs used A2E off (the weights were gated).

**Articulation on the frozen suite.**

| Arm | Speaking jaw r | Overlap jaw r | Speaking lip-peak F1 | Speaking aperture r |
| --- | ---: | ---: | ---: | ---: |
| Projected own FAU (rig reference) | .899 | .844 | — | — |
| **Released A2F, CPU** | **.475** | **.315** | **.510** | **.358** |
| Loudness → jaw only | .142 | .131 | .000 | .052 |
| Loudness → jaw + coordinated lips | — | — | .481 | .050 |
| Static neutral | — | — | .000 | — |
| DyaPlex speech-blind (partner observed) | −.072 | .047 | .526 | −.073 |

A2F is the only arm whose lip trajectory tracks the reference. Peak counting alone barely separates
it from a simple coordinated-loudness controller. A circular-shift timing control puts A2F's peak F1
inside its null range.

**Timing and playback hold.** Each test checks that the face is ready before its sound plays, and
counts missed speaking frames.

| Setup | Hold | Speaking frames missed |
| --- | ---: | ---: |
| CUDA, prefetched noise, last 150 ms of window zeroed | **0.65 s** | 0 / 3,153 (96 s) |
| CUDA, prefetched noise, full window | 0.80 s | 0 / 3,153 |
| CPU (i9), 6 ORT threads, full window | 1.00 s | 0 / 3,153 and 0 / 6,744 held-out |
| CPU PortAudio virtual devices, last 150 ms zeroed | 1.00 s | 0 / 3,024 (84 s, 8 barge-ins) |

- **Noise prefetch:** generating the diffusion noise in advance removed a 173 ms stall per window.
- **Zeroed right context:** this stayed within the frozen quality tolerances (held-out speaking F1
  .510 → .490). It is opt-in (`--experimental-right-pad-ms`). The default is the full window.

**Controller features.** Each was verified on recorded or virtual-device runs.
- **Interruptions:**
  - **Explicit cancel:** clears queued speech, its face targets and its dialogue cues.
  - **Automatic barge-in** (`--auto-barge-in`): detected 8/8 interruptions in 250 ms. The jaw
    command settles in 33–67 ms, and the simulated jaw in 283–367 ms.
- **Echo** (`--echo-calibration`): with a matched calibration, a fixed echo canceller restores the
  clean phase labels (26 dB reduction). A 5-sample mismatch defeats it.
- **Gaze/neck cues** (`--gaze-cues`): timestamped direction cues are tracked to 0.23° p95. Stale or
  invalid cues ease back to neutral.
- **Authored affect:**
  - **Bug fixed:** dialogue cues used to take effect 450 ms early. They now follow the playback
    clock frame by frame.
  - **Effect on the suite:** cues change mouth and brow motion with no loss of lip-sync scores.
- **Input ordering:** each audio block is admitted once and in order. Duplicates, out-of-order
  blocks and future blocks are rejected.
- **Speech engines through the audio device:** the device controller takes speech from an eSpeak
  engine and from a PersonaPlex worker fixture (random weights) over pipes.
- **Blind review packet:** 18 clips comparing A2F, loudness and static, with counterbalanced sheets
  and a scorer. **No ratings have been collected yet.**
- **Listener nods:** the pause rule scored F1 .143 vs random .121, with no clear benefit.
  The default is no nods.

**Rig measurements.**
- **Lip travel:** the rig's lip gap is limited to about 2.2 mm (jaw + central lips) and 2.96 mm with
  all lip sliders.
- **Lag:** realized motion lags the command. After an interruption, commands settle in tens of ms
  but the simulated joints take about 300 ms.

Physical joint timing needs encoders on hardware.

---

## What is blocked, and what to run next

| Gap | Blocked on | Next step |
| --- | --- | --- |
| Speech-conditioned DyaPlex face pilot | PersonaPlex-7B LM (gated, HTTP 401 on the server) | Stage the pinned LM (`scripts/acquire_vera_face.py personaplex --lm-only`), then run `verify_face_speech` → `cache-speech` → `train-tower --config face-pilot`. Compare against the existing speech-blind and partner-masked controls on the frozen suite |
| A2E in the duplex controller | A2E v3.0 graph (gated, HTTP 401 on the server) | Run `--affect-mode off/raw/calibrated` on the frozen suite and recheck the RAVDESS calibration against the pinned graph |
| Human judgments | Recruited raters | Send the A2F blind packet (`scripts/vera_blind_review.py`) and the G/R rating packets |
| G/R with human votes | Rater pools (≥5 per clip, separate train/eval) | `gr-rating-packet` → `gr-votes` → `gr-train` / `gr-evaluate` |
| Real audio hardware | Physical mic/speaker and acoustic echo calibration | `device_duplex.py` / `dyaplex.live_face` with `--input-device` / `--output-device` |
| Physical robot | Head not built, no servo protocol | Network bridge per `speech_ai/gr_link.py`, measured calibration, limits, e-stop and encoder feedback before any motion |
| DyaPlex at paper scale | Multi-GPU cluster, Seamless download (~27 TB), SMPL-X/FLAME licenses | [`dyaplex/GPU_RUNBOOK.md`](dyaplex/GPU_RUNBOOK.md) |

Earlier priorities from the laptop phase still apply:
- **Dialogue-state emotion:** wire the dialogue manager's labels into `--dialogue`.
- **Listening expression:** a partner-face → listener model trained on Seamless.
- **Lip-parting range:** propose rig changes to Samhita to widen the roughly 2 mm limit.

---

## Where results live

- **Committed:** G/R runs and demos under `runs/gr-*`, the DyaPlex e2e report and video under
  `runs/dyaplex-e2e/`, the A2F laptop results in `nvidia-audio2face-audio2emotion/results/*.json` and
  its demos.
- **Not committed (git-ignored):**
  - **Server runs:** all server run outputs are in `runs/vera-face-20261202-jlian2/` on `jlian2`
    (`~/vera`). That includes metrics, traces, verification JSONs and demo MP4s, and
    `VERA_FACE_HANDOFF.md` names each file.
  - **Laptop DyaPlex:** prepared data and codecs are in `data/dyaplex-laptop/` and
    `runs/dyaplex-laptop/`.
  - **Downloads:** Seamless downloads and model weights.

## History of this branch

| Date (2026) | Work |
| --- | --- |
| Nov 17–19 | G/R live inputs and blinded observer workflow, then G/R on Samhita's rig. Moved from synthetic fixtures to real Seamless motion, then a held-out evaluation and demo |
| Nov 20 | DyaPlex scaffold and smallest end-to-end test (26/26) |
| Nov 27–30 | DyaPlex data pipeline, tower training, evaluation, benchmarks, GPU runbook, laptop-scale run |
| Nov 27–30 | A2F-3D v3.0 + A2E v3.0 on the rig: streaming, behaviors, listener, A2E calibration, `vera.py` engine, demos |
| Nov 30 | Repo reorganized: code moved to the repo root, rig files under `rig/` |
| Dec 2–7 | Server work on `jlian2`: frozen held-out face suite, CUDA A2F, full-duplex controller and PortAudio devices, baselines, lip-event scoring, face-only DyaPlex adaptation and speech-blind controls (see the handoff) |

## Documentation index

- [`EXPERIMENTS.md`](EXPERIMENTS.md): G/R design, data, results, live loop, observer study
- [`speech_ai/README.md`](speech_ai/README.md): G/R command reference
- [`dyaplex/README.md`](dyaplex/README.md), [`DEVIATIONS.md`](dyaplex/DEVIATIONS.md), [`GPU_RUNBOOK.md`](dyaplex/GPU_RUNBOOK.md), [`BASELINES.md`](dyaplex/BASELINES.md)
- [`runs/dyaplex-e2e/REPORT.md`](runs/dyaplex-e2e/REPORT.md): DyaPlex smallest end-to-end test
- [`nvidia-audio2face-audio2emotion/README.md`](nvidia-audio2face-audio2emotion/README.md), [`CHECKPOINT.md`](nvidia-audio2face-audio2emotion/CHECKPOINT.md): A2F/A2E laptop work
- [`VERA_FACE_HANDOFF.md`](VERA_FACE_HANDOFF.md): server experiments, reproduction commands, artifact map

## Data and model terms

- **Seamless Interaction:** CC BY-NC 4.0, non-commercial research only, with attribution.
- **Audio2Face-3D v3.0:** NVIDIA Open Model License.
- **Audio2Emotion v3.0:** gated, and licensed for use only with Audio2Face animation, not for
  emotion recognition.
- **PersonaPlex-7B:** gated NVIDIA license. Mimi and the tokenizer are CC BY 4.0 (Kyutai).
- **RAVDESS:** CC BY-NC-SA 4.0.
- **SMPL-X / FLAME / SPECTRE:** each needs separate registration.
