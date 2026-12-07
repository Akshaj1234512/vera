# NVIDIA Audio2Face-3D v3.0 (+ Audio2Emotion v3.0) on Samhita's robotic head

NVIDIA's released Audio2Face-3D v3.0 network driving `rig/robotic_head_rig.xml` (all 27 actuators,
unmodified rig) in MuJoCo, as an alternative to DyaPlex for VERA. Everything runs on a laptop CPU
(Apple M4, no CUDA). Results are in `results/`, the continuation notes are in `CHECKPOINT.md`.

**What is real.** Both networks are NVIDIA's own `network.onnx` files (Audio2Face-3D v3.0 and
Audio2Emotion v3.0), run unmodified by ONNX Runtime. The SDK around them (windowing, GRU state,
skin/jaw/eye post-processing, blendshape solver, A2E post-processing; CUDA/TensorRT only) is ported to
Python from NVIDIA/Audio2Face-3D-SDK @1ca0f02 (see the `a2f.py` / `a2e.py` docstrings). No mock or
synthetic model output is used anywhere. Audio2Emotion's Hugging Face repo is gated: accept its license
once with the account whose token is on the machine.

## Setup (from `nvidia-audio2face-audio2emotion/`)

```sh
/opt/homebrew/bin/python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -c "from huggingface_hub import snapshot_download as d; d('nvidia/Audio2Face-3D-v3.0', local_dir='models/Audio2Face-3D-v3.0')"
# Audio2Emotion (after accepting the license at huggingface.co/nvidia/Audio2Emotion-v3.0, logged in with `hf auth login`):
.venv/bin/python -c "from huggingface_hub import snapshot_download as d; d('nvidia/Audio2Emotion-v3.0', local_dir='models/Audio2Emotion-v3.0')"
mkdir -p cache && git -C cache clone --depth 1 https://github.com/NVIDIA/Audio2Face-3D-Samples.git   # sample audio for the corpus
```

`.venv/`, `models/`, `cache/`, `data/` and `outputs/` are git-ignored and regenerable.

## Use

```sh
.venv/bin/python run.py speech.wav                                  # Claire identity, landmark retarget -> outputs/
.venv/bin/python run.py speech.m4a --identity Mark --emotion joy:0.8,amazement:0.3 --blink
.venv/bin/python run.py speech.wav --compare                        # au / direct / landmark / geometry side by side
.venv/bin/python run.py robot.wav --partner human.wav --blink        # conversation: listening nods, bleed gating
.venv/bin/python run.py speech.wav --set saccade_strength=0 --set lower_face_strength=1.3 --jaw-gain 3
.venv/bin/python run.py speech.wav --a2e                            # emotion track from Audio2Emotion v3.0
.venv/bin/python stream.py realtime --mic --a2e --seconds 15        # both models live from the microphone
.venv/bin/python stream.py check speech.wav                         # streaming == offline, latency per frame
.venv/bin/python stream.py realtime --mic --seconds 15              # microphone at wall-clock pace -> video
.venv/bin/mjpython stream.py live --mic                             # live MuJoCo viewer (not tested from the agent)
.venv/bin/python experiments.py stimuli && .venv/bin/python experiments.py corpus   # test audio + cached A2F runs
.venv/bin/python experiments.py retarget_compare   # also: seamless_au dyaplex_compare emotion_sweep robustness seeds latency
```

Each `run.py` call writes a labeled video with audio (rig, NVIDIA's top ARKit weights, emotion, measured
joint meters, waveform cursor), an `.npz` with targets and A2F outputs, and a `.json` of metrics.
Emotions: amazement, anger, cheekiness, disgust, fear, grief, joy, outofbreath, pain, sadness.
Identities: Claire, James, Mark (v3.0 is one multi-identity network; all share mesh topology).

## VERA: both NVIDIA models together (`vera.py`)

VERA has to talk *and* listen. `vera.py` is one causal engine that combines Audio2Face-3D and
Audio2Emotion for a full-duplex conversation (robot TTS channel + partner microphone channel):

```
robot TTS ──► A2F-3D (streaming lip sync) ─────────────────────────────┐
     └────► A2E (calibrated + gated) while the robot speaks ──┐        │
partner mic ─► A2E (calibrated + gated) while the partner speaks ─► EmotionPolicy ─► A2F emotion input
     └────► learned listener (GRU) ─► nod timing                       │
dialogue state (optional label from the dialogue manager) ──┘          ▼
                               neck motion + blinks ──► 27 rig targets at 60 fps
```

* **Timing contract.** TTS is generated ahead and played `HOLD` = 0.95 s late (A2F needs up to 0.93 s of
  lookahead), so the face is ready when its sound plays. Anything driven by the partner (nods, listening
  expression) uses partner audio only up to the moment it is shown. Neck and lids are composed at display time.
* **Emotion policy.** Speaking: dialogue-state emotion (if the dialogue manager gives one) blended 50/50 with
  calibrated A2E on the robot's own voice. Listening: a response to the partner's confident emotion
  (happy is mirrored as joy, negative emotions get mild concern, anger is never copied). Idle: neutral.
  One A2E network call per stride, on whichever channel is talking, never both (CPU budget).
* **Why A2E on the robot's own voice at all.** With a speech-to-speech model such as PersonaPlex (VERA's
  full-duplex speech model) there is no text or emotion label for what the robot says; calibrated A2E on the
  generated audio is then the only automatic emotion source. With a labeled TTS, pass the label as `--dialogue`.
* **A2E calibration** (`emotion.py`, `results/a2e_calibration.json`): softmax(T·(z + b)) with 6 biases and a
  temperature fit on RAVDESS actors 1-12, plus a confidence gate of 0.5 (emotions below it are dropped, so
  the face stays neutral unless A2E is confident). It loads into `a2e.Audio2Emotion(calibration=...)`, so
  `run.py --a2e`, streaming and `vera.py` all use the same calibrated path; raw NVIDIA output is the default
  everywhere else.

```sh
.venv/bin/python vera.py conversation robot.wav partner.wav --listener cache/listener/model.pt --out outputs/vera
.venv/bin/python vera.py conversation robot.wav partner.wav --dialogue 0:happy,12.5:sympathetic
.venv/bin/python vera.py conversation robot.wav partner.wav --raw-a2e      # NVIDIA's uncalibrated A2E
.venv/bin/python experiments.py a2e_logits && .venv/bin/python experiments.py a2e_calibration
.venv/bin/python listener.py build && .venv/bin/python listener.py train
.venv/bin/python experiments.py listening_face
.venv/bin/python -m unittest test_vera -v
```

## Demos (`demos/`, committed so they can be watched without running anything)

| Video | Shows | Regenerate |
|---|---|---|
| `vera_vs_sdk_default.mp4` | VERA engine on a held-out Seamless conversation (S0557, 25-55 s): top = NVIDIA's raw A2E + pause rule, bottom = calibrated/gated A2E + learned listener. Raw A2E paints everyday talk with sadness/fear/anger; VERA's face stays neutral and nods at learned times | `vera.py conversation ... --raw-a2e` / `--listener cache/listener/model.pt` |
| `vera_turns.mp4` | Scripted turns: partner speech (Seamless) alternating with NVIDIA's labeled Mark clips (neutral / joy / anger); dialogue label "sympathetic" while listening to the third turn | `vera.py conversation data/vera_demo_robot.wav data/vera_demo_partner.wav --no-gate --dialogue 22.5:sympathetic,28.5:neutral` |
| `retarget_methods.mp4` | the four retargets on one clip (Mark, joy) with NVIDIA weights and measured joints | `run.py <clip> --compare --blink` |
| `emotions.mp4` | one sentence, six A2F emotion inputs | `experiments.py demos` |
| `a2e_anger.mp4` | Audio2Emotion v3.0 choosing the emotion (anger) that drives A2F on an angry clip | `run.py Claire_anger.wav --a2e --blink` |
| `identities.mp4` | Claire / James / Mark on the same audio | `experiments.py demos` |
| `partner_bleed.mp4` | raw two-talker input (A2F mouths the partner) vs own-voice gating | `experiments.py demos` |
| `noise_vs_silence.mp4` | white noise moves the mouth; silence does not | `experiments.py demos` |
| `dyaplex_vs_a2f.mp4` | DyaPlex's e2e conversation: DyaPlex's rig render next to A2F + behaviors | `experiments.py dyaplex_demo` |
| `trajectories_example.png` | the per-run inspection figure (audio, ARKit heatmap, apertures, joints) | written by every `run.py` |

## Files

| File | What it does |
|---|---|
| `a2f.py` | A2F-3D v3.0: ONNX inference + SDK post-processing + 52-shape ARKit solve (fast warm-started bvls) |
| `a2e.py` | Audio2Emotion v3.0: ONNX inference + SDK windowing and per-frame post-processing, resumable for streaming |
| `rig.py` | Samhita's rig: speed-limited position control at 2 ms, rendering, skinned landmark measurement |
| `retarget.py` | A2F -> 27 actuators: `au`, `direct`, `landmark` (default), `geometry` |
| `behavior.py` | What A2F lacks: prosody head motion, blinks, listening nods, own-voice gating |
| `pipeline.py` | Cached analysis, calibration corpus, method dispatch |
| `stream.py` | Incremental engine (bit-identical to offline), real-time and live modes |
| `run.py` / `experiments.py` | CLI / experiments writing `results/*.json` |
| `vera.py` | VERA engine: A2F + calibrated A2E + emotion policy + listener + neck/blinks, offline or `--realtime` |
| `emotion.py` | A2E logit caches, calibration (bias, temperature, gate), dialogue-state emotions, analysis helpers |
| `listener.py` | Learned listener-nod timing (GRU) trained and scored on real Seamless listeners |
| `test_vera.py` | Fast checks of the above (`.venv/bin/python -m unittest test_vera`) |

The two-channel `duplex.py` replay and `device_duplex.py` accept `--experimental-right-pad-ms` with Audio2Emotion off.
It zeroes the chosen audio suffix and keeps the standard center crop. On jlian2, 150 ms of padding
met the frozen speaking and overlap tolerances and supported a paced CUDA replay with a 0.65 s
playback hold. The default is the full window. See the [VERA handoff](../VERA_FACE_HANDOFF.md#shorter-right-context-in-the-released-audio2face-graph)
for the CPU timing, held-out measurements, PortAudio device checks and reproduction commands.

## Results (all measured in this folder; details in `results/*.json` and `CHECKPOINT.md`)

| Question | Result |
|---|---|
| Speed on M4 CPU | 89 ms per 0.5 s window, 0.21x real time end to end; CoreML 2x slower (graph splits into 133 partitions) |
| Latency | Lookahead 0.27-0.75 s by design (1 s windows, 0.5 s stride); measured real-time delay 0.68 s mean, 0.91 s p95. Cropping later frames to cut it destroys quality (`low_latency_crop.json`). For the robot's own TTS this becomes a playback hold: delay the speaker by ~0.95 s (measured max frame delay 0.93 s) and face and voice stay in sync, at the cost of that much added response time |
| Lip sync vs real people | On 8 unseen Seamless speakers' own audio, A2F jaw vs measured jaw-drop r = 0.50 (0.32-0.64); loudness alone 0.25. Mouth AUs 0.34-0.39; brow/lid/cheek AUs ~0. By identity (jaw r / mean mouth-AU r): Claire 0.50 / 0.31, Mark 0.49 / 0.25, James 0.46 / 0.21, so Claire is the default |
| Retargeting (transfer r, A2F feature -> measured rig) | landmark 0.94-0.95 for every feature at the same jerk as the simple maps and zero clipping (after the smoothing sweep); geometry 0.40-0.84; direct 0.61-0.85; au 0.53-0.85 |
| Listening (the part A2F lacks) | Pause-rule nods vs real Seamless listeners' nods: precision 0.07 / recall 0.07, below random timing (0.20 / 0.14). Head-motion statistics are matched to people, but *when* to nod is not solved by rules |
| Rig physical limit | Max lip parting ~2.2 mm and mouth-corner travel 1.6 mm on Samhita's skin (jaw moves both lips together); brows 5 mm, lids 5.8 mm |
| Audio2Emotion v3.0 | Top-1 correct on 4/7 of NVIDIA's labeled clips (anger x2, joy, sadness right; both "neutral" clips read as happy, one sadness as neutral). On everyday speech it reports "sad" as the top emotion for 50% (neutral-text TTS) and 55% (Seamless conversation) of inferences (`a2e_bias.json`), so in conversation it would make the face mildly sad most of the time; 0.30x real time on CPU; A2E-driven rig motion points the same way as the true label (cosine 0.88) at about a third of its size (A2E output is capped at 0.6). Live causal variant (`stream.py realtime --a2e`) keeps real time: 0.67 s mean / 0.93 s max delay with both models |
| A2E calibration for VERA (`a2e_calibration.json`) | RAVDESS held-out actors 13-24: raw 6-class accuracy 0.80 but calm speech read as sad 61%; calibrated (bias + temperature fit on actors 1-12) + 0.5 confidence gate: neutral recall 0.53 -> 0.86, calm->sad 21%, spurious emotion into A2F on neutral speech 0.34 -> 0.07, correct-emotion weight 0.34 -> 0.39. Seamless conversation: "sad" top class 33% -> 12%. Cost: sadness rarely passes from voice (sad recall 0.48), so it must come from the dialogue state. Raw "sad" tracks a closed jaw (r -0.34), i.e. quiet speech |
| Listening face from partner voice (`listening_face.json`) | Not supported: on 40 held-out Seamless listeners, partner A2E -> listener's measured smile r 0.05-0.10 (CI includes 0), no better than partner loudness 0.08; the partner's measured face gives r 0.23 [0.11, 0.34]. Listening expression needs vision, so VERA's voice mirroring is off by default |
| Learned listener nods (`listener_eval.json`) | GRU on causal partner-audio features, 287 train / 42 test listeners: F1 0.10-0.12 vs random at the same counts 0.09-0.10 and the pause rule 0.075 (below random); 1.3-2.5x random at stricter thresholds. Better than rules, still far from human timing |
| Emotion conditioning | Distinct and survives onto the rig (amazement brows +3 mm, anger/disgust lids -2 to -4 mm, joy corners at the rig's limit) |
| Determinism | Diffusion noise has no practical effect (5 seeds, r > 0.999) |
| Native capabilities | Speaking face, lip sync, emotion-conditioned expression, eye saccades. No head motion, no blinks, no listening behavior; lip-syncs any audio including partner bleed and noise |
| vs DyaPlex on its e2e clip | DyaPlex jaw-speech r 0.31 on a clip it was overfit on; A2F zero-shot -0.08..0.14. Not a usable comparison: in that 20 s window the agent is silent 98% of the time (voice activity 2%, partner 88%), so r is dominated by near-silence and swings -0.54..0.39 across identities. The 8-speaker Seamless test above is the reliable comparison |

## Sources, versions, licenses

| Component | Source | Version used | License / access |
|---|---|---|---|
| A2F-3D v3.0 network + identity data | huggingface.co/nvidia/Audio2Face-3D-v3.0 | `network_info.json` type diffusion, version 3.2, 3 identities | NVIDIA Open Model License; ungated; commercial use allowed |
| Audio2Emotion v3.0 | huggingface.co/nvidia/Audio2Emotion-v3.0 | wav2vec2-based, 6 emotions -> A2F's 10 | gated (accept on HF); NVIDIA A2E license: only with Audio2Face, not for emotion recognition |
| A2F-3D SDK (ported, not built) | github.com/NVIDIA/Audio2Face-3D-SDK | 1ca0f02 (2025-07-29) | MIT; needs CUDA 12.8-12.9 + TensorRT, so not runnable on a Mac |
| Training framework (read only) | github.com/NVIDIA/Audio2Face-3D-training-framework | 112c5eb (2025-09-25) | needs Linux, Docker, CUDA GPU >= 6 GB |
| Sample audio | github.com/NVIDIA/Audio2Face-3D-Samples `example_audio/` | a2d0150 | used for the corpus only |
| Paper | arXiv 2508.16401 (Audio2Face-3D) | | |
| RAVDESS speech (A2E calibration) | zenodo.org/records/1188976 `Audio_Speech_Actors_01-24.zip` | 1440 clips, 24 actors | CC BY-NC-SA 4.0; `data/ravdess/` (git-ignored) |
| Seamless Interaction (listener, listening face) | dl.fbaipublicfiles.com/seamless_interaction (via `dyaplex fetch-pairs`) | naturalistic train/dev/test | CC-BY-NC 4.0 |
