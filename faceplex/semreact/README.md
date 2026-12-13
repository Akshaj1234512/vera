# Phase 7 SemReact pilot

The synthetic SemReact path generated five dialogues, **91.76 seconds of paired audio** and ten motion realizations. The pilot demonstrates labeled speaking and listening gestures. The real CCDb-HG/SMIRK augmentation remains blocked and the pilot has no verified speaking tilt. Jaw and expression supervision remain blocked.

## Dialogue and time grid

Qwen2.5-14B-Instruct ran using Qwen's official Q4_K_M GGUF and llama.cpp b6500 on one RTX 3090 Ti. The prompt samples the paper's reaction budgets and turn-count distribution, and uses a five-topic pilot instead of its full context bank. Sampling uses temperature and top-p 0.95 and up to 1,800 output tokens. A JSON schema constrains the format and a parser enforces consecutive roles, sentence limits and valid reaction fields. One script containing an incomplete sentence was regenerated. A separate greedy pass uses four tokens and sees only the current and previous sentences, with the proposed label withheld. It predicts a listener reaction for user sentences and a speaking gesture for avatar sentences. Disagreement maps to idle. An extra coverage dialogue was attempted four times under the same verification rule. No speaking tilt survived, so those attempts stayed out of the pilot. [FacePlex v2 §3.4 and Appendices A.2 and C](https://arxiv.org/pdf/2606.30145v2) · [Qwen2.5-14B-Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct-GGUF).

| Verified sentence label | Idle | Nod | Shake | Tilt |
|---|---:|---:|---:|---:|
| Avatar listening to the user | 7 | 7 | 1 | 2 |
| Avatar speaking | 7 | 1 | 2 | 0 |

The verifier retained 13 of 22 proposed non-idle tags across 27 sentences. In the hiking dialogue, “That’s pretty early, what about 9?” triggers a speaking shake. “Definitely, 9 sounds perfect” gets a speaking nod. The user's “What if the weather changes?” triggers a listening tilt. A listener shake in the heavy-parcel dialogue reads more like playful disbelief than literal disagreement, so it illustrates the remaining ambiguity in self-verification.

Kokoro-82M synthesizes each sentence on a shared 24 kHz clock. The avatar is channel one and the user is channel two. The other channel contains silence during each sentence. The audio uses the appendix's pause and speed ranges, 28 voice packs, 0.7 blend probability, 2–3 voices per blend and Dirichlet concentration 1.5. The implementation uses the dominant voice's accent, explicitly peak-normalizes each channel to 0.95 and derives stable audio seeds from the dialogue ID. It saves exact sentence boundaries, raw 24 kHz and resampled 16 kHz audio, and 25 Hz speaking flags expanded by one frame before and two after speech. Both variants share audio, split and frozen features. [FacePlex v2 Appendix A.3–A.6](https://arxiv.org/pdf/2606.30145v2) · [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M).

## Motion and masks

The existing pretrained UniLS pipeline produces one full-length 108D base sequence per role. Only the avatar receives a synthetic reaction layer. Each verified trigger is retained in both gesture schedules, with seed variation per realization and shared persona parameters.

- **Nod** uses downward pitch with two or three cycles of A(1 − cos(2πft))/2, the paper's amplitude rule, and its frequency range scaled by persona tempo.
- **Shake** uses yaw with two to four sinusoidal cycles, the stated amplitude and frequency ranges, and an exponential envelope exp(−0.4ft) with cosine endpoint tapers. The precise envelope is a reconstruction of the stated log decrement.
- **Tilt** uses positive roll with cosine rise and return sampled within the paper's ranges. A 0.25–0.55 s hold fills a parameter the appendix leaves open. Idle leaves the base without an added gesture. The pose coordinate mapping uses the existing FLAME-to-Kian conventions.
- **Placement** uses the paper's listener reaction latency and the 25% speaking anchor, with at least 1.2 s between onsets. Listening base head sway is scaled to 60% with a six-frame cosine transition. Persona expressivity, tempo and blink-rate scale ranges are pilot choices. The nod blink draw is recorded for 11 events. Applying it to expression coefficients is deferred until a validated eyelid control is available.
- **Timing provenance** is separate from the observed state. The listener trigger can start after the user sentence and continue into the avatar's next turn. Such frames stay visible and are masked for reaction supervision. Brief silence was appended where necessary to fit scheduled gestures, while keeping the audio and both variants on one 80 ms grid. The maximum shift from an unconstrained gesture anchor due to spacing was 0.314 s.

The 26 realized events supply 713 frames with an eligible analytic head offset and corresponding reaction label. Twenty-four events have at least one in-role frame. The other two remain in the metadata and visualization with zero matching frames. The largest composed head step was 0.121 rad per 40 ms frame. No head coordinate required compositor clipping. Raw full-motion masks are false throughout. The separate reaction and analytic head-delta masks expose the verified script information without treating the UniLS base, jaw or expression as reliable training targets. The Phase 5 adapter can read the common pair layout and correctly rejects these raw motion masks for training.

## Style references and remaining blockers

The [CCDb-HG annotation record](https://zenodo.org/records/13927536) provides gesture labels, while the original Cardiff video files require manual approval and a signed EULA. Jiachen received HTTP 403 on a video metadata request through the existing HF credentials. The annotation archive also returned HTTP 403 at the attempted Zenodo endpoints. SMIRK's fitting path and pretrained checkpoint are documented by its authors. A CCDb-HG video fit, session-centered pose, 6 Hz filtering and a participant-disjoint real-motion bank remain unverified. No CCDb videos or SMIRK weights were downloaded. [Cardiff access and EULA](https://huggingface.co/datasets/CardiffVisualComputing/CCDb) · [SMIRK installation and fitting](https://github.com/georgeretsi/smirk).

Seven of eight state/reaction cells have explicitly synthetic 100-frame, 108D proxies built only from the three pilot training dialogues. Speaking tilt is missing. The bank records the source dialogue, realization, frame range and matching state/reaction frame count. These proxies are for interface testing and review. They do not supply the paper's real CCDb-HG style bank. Neither the router nor the motion generator was trained.

## Speed, storage and verification

| Stage | Time for the accepted pilot | Peak GPU memory |
|---|---:|---:|
| Qwen generation and blind verification | 54.26 s | 9,333 MiB device usage |
| Kokoro synthesis | 30.47 s on CPU | |
| UniLS and gesture composition | 6.94 s | 1.64 GiB allocated |
| PersonaPlex caching | 6.31 s | 16.08 GiB allocated |

Times exclude startup, discarded replacement scripts, the separate coverage attempt and rendering. The packed pilot and synthetic style bank use **35,648,926 bytes**. Shared audio, two realizations and both 4,096D role caches are included. The synthetic pilot has separate 3/1/1 train, validation and test assignments with whole-dialogue grouping. Existing datasets and checkpoints were preserved.

Three targeted tests verify blind-label agreement, onset spacing and gesture endpoints, and the actual exported audio, motion and training masks. The packer reopens all five feature caches and both realizations per dialogue, checks audio channel attribution, and reconstructs the saved gestures and masks from their metadata. All three Kian clips decoded fully. The two audio-bearing clips have consecutive 25 FPS video grids and zero measured mux offset at all 11 audible anchors. The shared mux verifier also confirmed silence at one anchor. The existing adaptor reported an intermediate SLSQP bounds warning, and every final actuator command passed the finite and in-range check.

## Run and inspect

Run from the repo root on Jiachen. The approved assets and installed runtimes are under data/faceplex/models. Start llama.cpp with the approved GGUF on one visible Vulkan device and keep it bound to localhost. The dialogue command uses a fixed seed per topic. Existing output stages refuse to overwrite source dialogues and generated motion.

```bash
cd ~/vera
data/faceplex/models/llama-b6500/build/bin/llama-server \
  --model data/faceplex/models/qwen14b-gguf/qwen2.5-14b-instruct-q4_k_m-00001-of-00003.gguf \
  --host 127.0.0.1 --port 18073 --ctx-size 4096 --device Vulkan0 --split-mode none --n-gpu-layers 99 --no-webui
```

From another terminal at the repo root, use a fresh output folder. To reproduce the exact prepared corpus from its approved scripts, copy the five saved dialogue.json files into matching subdirectories of the new output folder and skip the dialogue command.

```bash
semreact_out=data/faceplex/phase7-repro
OMP_NUM_THREADS=2 .venv-gpu/bin/python -m faceplex.semreact.dialogues --out "$semreact_out"
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONPATH="data/faceplex/models/kokoro/python:.cache/vera/compare-hubert/python" \
  .venv-gpu/bin/python -m faceplex.semreact.prepare audio semreact-{001,002,003,004,005} --out "$semreact_out"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 PYTHONPATH="data/faceplex/models/unils/python:.cache/vera/compare-hubert/python" \
  .venv-gpu/bin/python -m faceplex.semreact.prepare motion semreact-{001,002,003,004,005} --out "$semreact_out"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 .venv-gpu/bin/python -m faceplex.semreact.prepare features \
  semreact-{001,002,003,004,005} --out "$semreact_out"
OMP_NUM_THREADS=2 .venv-gpu/bin/python -m faceplex.semreact.pack --out "$semreact_out"
OMP_NUM_THREADS=2 .venv-gpu/bin/python -m unittest -v faceplex.semreact.test_semreact
MUJOCO_GL=egl OMP_NUM_THREADS=2 .venv-gpu/bin/python -m faceplex.semreact.review --root "$semreact_out"
```

The pilot, style bank and media live under /media/Data/vera/rthakur/data/faceplex/phase7. Each conversation contains dialogue.json, timing.json, audio.npz, motion.npz and features.safetensors. The index lists their source identifiers and hashes. The review directory has:

| File | What to watch |
|---|---|
| gesture-primitives.mp4 | Nod, shake and tilt side by side, switching from low to high intensity at 4 seconds |
| base-vs-augmented.mp4 | Original UniLS and both gesture realizations with the same audio and timed trigger labels |
| semreact-conversations.mp4 | Five full conversations on Kian, with avatar on the left, user on the right, and the sentence and reaction captions |
| gesture-profiles.png | Continuous pitch, yaw and roll offsets for the illustrated intensities |

The plot and compact numerical summaries are [published in Git](../outputs/phase7/). Dataset files, weights, speech features, and rendered videos stay on Jiachen.

### Review the saved pilot on macOS

Connect to the Berkeley VPN. Set `VERA_SSH` to your existing Jiachen SSH alias or `user@host` and use the Mac checkout at `~/Github/VERA`.

```bash
(
  set -e
  : "${VERA_SSH:?Set VERA_SSH to the existing Jiachen SSH destination}"
  cd "$HOME/Github/VERA"
  git fetch origin
  git switch rishabh-faceplex
  git pull --ff-only origin rishabh-faceplex
  review="$HOME/Downloads/vera-phase7-review"
  mkdir -p "$review"
  for video in gesture-primitives base-vs-augmented semreact-conversations; do
    scp "$VERA_SSH:/media/Data/vera/rthakur/data/faceplex/phase7/review/$video.mp4" "$review/"
  done
  cp faceplex/outputs/phase7/gesture-profiles.png "$review/"
  open -a 'QuickTime Player' "$review/gesture-primitives.mp4" "$review/base-vs-augmented.mp4" "$review/semreact-conversations.mp4"
  open -a Preview "$review/gesture-profiles.png"
)
```

In the full-conversation video, the avatar is on the left and only it gets added reactions. Listen for the sentence named by the
caption and check when the motion begins. Some listening gestures continue across a turn boundary. The exported masks record
which frames match the intended role. Compare the central and right panels to the original UniLS panel in the separate comparison
video to see how the realizations differ over the same speech.
