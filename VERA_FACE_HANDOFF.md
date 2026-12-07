# VERA face research handoff

Server `jlian2`, checkout `~/vera` (`/media/Data/vera/rthakur`), branch `rishabh-dyaplex`. Started with clean `f2650add956f57e5203267beb2ac2c5af47747fe` on December 2, 2026 UTC. Only that branch was present and it had no remotes. Source changes are in the working tree. All new data, model weights, environments and run outputs remain untracked. The prior experiment folders were preserved. The server run is `runs/vera-face-20261202-jlian2`, abbreviated `R` in the commands below.

## Evidence and completion

| Work | Verified | Remaining dependency or limitation |
| --- | --- | --- |
| A2F v3.0 Python port | Actual pinned graph on CPU and CUDA, official Claire clip, CPU/stream parity, CUDA placement, frozen six-role evaluation, and two-channel device and paced replay including opt-in automatic barge-in | A2E authorization, native SDK comparison, physical microphone and DAC validation, and physical rig validation |
| A2E v3.0 animation control | Provider propagation, calibrated animation-only input, one pending inference, arrival/epoch/age checks and off path | All tests with A2E disabled or fixture policy only. The licensed graph returned HTTP 401. There is no A2E-conditioned server run, calibration transfer result or raw vs. calibrated ablation. |
| DyaPlex FAU-based VERA adaptation | Portable cohort, frozen causal face codec, pinned Mimi and text inputs, verified pre-session voice, native timestamped FAU ingress, and held-out speech-blind partner visibility and timing controls | PersonaPlex-7B LM returned HTTP 401. The main conditioned pilot, released duplex speech, and a matched estimate of speech-conditioning benefit remain open. |
| SPECTRE/FLAME | The FAU representation is explicitly tagged and the VERA FAU map rejects other representations | Compatible approved SPECTRE weights and FLAME assets are absent. Video extraction and calibrated FLAME transfer are untested. |

### Paths and timing

| Replay | Hold | Source | Active frames with A2F output missing | Commands emitted more than 5 ms late |
| --- | ---: | ---: | ---: | ---: |
| CPU interruption diagnostic | 0.95 s | 12 s | 99 / 303 | 0 / 777 |
| CUDA interruption diagnostic | 0.95 s | 12 s | 0 / 303 | 1 / 777 |
| CPU frozen suite | 1.25 s | 6 × 30 s | 0 / 6,744 | 0 / 11,250 |
| CUDA frozen suite | 0.95 s | 6 × 30 s | 7 / 6,744 | 1 / 11,142 |
| CPU continuous replay | 1.25 s | 96 s | 0 / 3,153 | 0 / 5,835 |
| CUDA continuous replay | 0.95 s | 96 s | 3 / 3,153 | 0 / 5,817 |

Phase coverage in the interruption diagnostic included 2.65 s speaking, 4.8 s listening, 2.4 s overlap, 3.0 s silence, and two cancellations. It dropped 35 queued nonzero robot-audio blocks. The realized jaw settled under 0.1° within 50 ms and 0 ms at the two cancellation points. In the 42 settled partner-plus-quiet-noise frames, the jaw command was zero and simulated jaw stayed within 0.00031°. In the dialogue-cue versus affect-off diagnostic, peak command differences were 1.26 mm at the right mouth corner and 0.84 mm at the left brow. Both trials used A2F with A2E disabled. See `diagnostic-behavior.json`. Robot input was intentionally quiet noise at 10–11 s. A quiet block and partner-only input suppress new articulation. Slew-limited decay can keep a jaw open during the first frames after interruption or speech. Natural recordings had audible leaks and inconsistencies with metadata VAD. Listening/silence metrics show residual movement in that condition. After the head and blink controls, A2F target channels also pass through position and rate limiting. These were simulation runs using playback schedule surrogates.

The official 12.68 s Claire neutral sample produced 761 frames. CPU incremental and offline targets matched exactly. The pinned GPU graph also ran for this clip, with a max incremental/offline target difference of 0.0000322 in mixed native units. The GPU run printed the parity numbers before an output-path shadowing error in the first profiling CLI. Raw CPU versus CUDA output on a separate 1.5 s slice used the same seed and identity and yielded geometry MAE 0.0000240 in graph units. The same diagnostic inputs yielded realized lip-aperture difference bounded by 0.0027 mm across the two modes. See `a2f-parity.json`, `a2f-raw-*.json`, and `a2f-offline-incremental.json`. These measurements characterize the Python port.

A2F requires up to 0.75 s structural buffering under the tested framing. Held-out median neural window computation was about 230–242 ms on CPU and 22–24 ms on CUDA, with 16–21 ms median landmark solve. Full window computation also includes NVIDIA geometry postprocessing. ORT uses four intra-op threads, OpenBLAS one, seed 0, fixed Claire geometry. CUDA's first diagnostic window took 731 ms and later windows were substantially faster. The worst per-clip p95 emission delay against scheduled playback was 0.96 ms on CPU and 1.02 ms on CUDA. The longest >5 ms command delay was one frame on CUDA. These figures exclude simulation and rendering. `control.npz` records the A2F ready clock and actual command emission versus scheduled playback. Simulation state samples are at the ends of their actuator intervals. First-window and resource data are in the per-run JSON and GPU telemetry CSVs. The CUDA held-out workload reached 2,375 MiB physical GPU memory used, 59 °C, and about 1.4 GiB peak host RSS. The CPU held-out run peaked at about 2.1 GiB RSS. The 0.95 s CPU diagnostic establishes that audio/face readiness and command lateness are different measures.

### Face quality on frozen recordings

The study used three official Seamless test conversations, two role assignments per conversation, and one 30 s window per conversation. Windows were frozen before model tuning by balancing the four phases from source VAD. The manifest is `examples/vera-face-suite-jlian2.json`, SHA-256 `5804b6d61a4ad70d72d7ef406cc56410328788e81143866280584e18fb28b4d4`. The distinct raw participant suffixes and exact test split entries were checked against the official filelist. The old listener artifact reports these subjects under its historical test. Identity beyond the published identifiers and overlap with undocumented prior use are unverified. The official acted Claire clips diagnose downstream animation, outside the naturalistic quality suite. There were no independent listener, interruption, gaze or human-rating annotations.

| Phase | A2F realized jaw vs. FAU JawDrop r | Loudness vs. FAU JawDrop r | A2F realized p95 lip excursion |
| --- | ---: | ---: | ---: |
| Speaking | .475 | .223 | 1.75 mm |
| Overlap | .315 | .234 | 1.75 mm |
| Listening | .248 | .196 | 0.46 mm |
| Silence | .210 | .098 | 1.07 mm |

Numbers are CPU conversation-weighted means. The speaking correlation range across three conversations was .421–.567. Jaw tracking MAE for the speaking phase was 0.47°. The safety check used 27 actuator-specific native units and stable double-precision comparisons. `evaluation-summary.json` is authoritative for actuator violation counts and additionally carries per-phase admitted own-voice share and descriptive lag scans. The early `per-role.json` files used a float32 tolerance at the exact rate limit and can flag rounding error. There were zero position or velocity violations across all 12 phase runs. Ranges and small sample counts are reported in place of fragile bootstrap intervals. FAU and loudness correlations are coarse articulation proxies. Gaze and acknowledgment accuracy, visemes and human judgments are unavailable. Learned listener weights were absent. The saved preliminary listener study favored no default pauses. The minimal controller defaults to no nods, with optional pause-rule nods, procedural blinks, causal neck motion and A2F's native eye motion. The old user-reported S0557 path missed 1,785/1,800 frames on a laptop. Its original timing log was absent. The I00000495 recordings referenced by the saved head/listener reports were recovered for a separate server timing check. The separate S0557 CUDA run had 0/771 missing speaking frames and 1/1,857 commands over 5 ms, at a 0.95 s hold with A2E off.

### DyaPlex data, representation and conditioning

`codec-audit.json` verifies 192 candidates, 178 retained, 137/23/18 train/validation/test, 933,650 pair frames at 25 Hz, 7.91 train pair-hours and 123 FAU codec-eligible pairs. Raw participant suffixes were disjoint across the original splits. The original prepared metadata used Mac WAV paths and its 196 legacy archives contained pairs at 72/14/12 coverage. No legacy prompt or per-file source hashes were present. Those archives were excluded from canonical evidence. `cohort/cohort.json` records 12 validated mono PCM WAVs, exact original IDs, source checksums, validity, duration, metadata counts, and usable windows. The compact cohort preserves all six pair groups and includes both role orders. Raw FAUs and validity were independently downloaded for two test participants. Rebuilt masks matched exactly and maximum saved float16 feature differences were 0.0000305 and 0.000244. Those clips used frame validity at both interpolation endpoints. Archived FAU proxy preprocessing uses whole-clip subject scaling, appropriate only for this recorded proxy. Live caller cues must use fixed approved calibration and causally available tokens.

`face-v1` retains global face code IDs 3072–4095 and the original two role tags. Each 80 ms tick is `[A], 4 A codes, [B], 4 B codes`. No torso or limb slots are loaded or trained. The decoder maps the 6D jaw and first 24 normalized FAUs and checks representation provenance. The remaining 26 coefficient slots in the 56-value codec input are the archived zero padding. This face-only layout commands neutral head and gaze; its verified output is articulation and expression. The adapter uses 25 Hz source frames and 20 Hz target ticks. Causal stride-2 encoder token `k` uses source frames through `2k+1`. Both decoded frames become available at `(k+1)*0.08` s; stale and invalid inputs decay to calibrated simulator neutral. Raw proxy and decoded timestamps stay on one clock. The historic 46-token model remains a separate config and checkpoint family.

`face.pt` is the transferred best validation snapshot at step 10,500, SHA-256 `08dfb809431e2c9ff6085f010a83d11cafe1381e14ddad054d5e7f6c4ef5d213`, saved held reconstruction 0.00973. `face_last.pt` is the step-12,000 optimizer/EMA/scheduler resume file. Both and the optional upper checkpoints were inspected on CPU. The face snapshot was reused frozen. Across six test-role windows jaw reconstruction MAE was 0.18–0.34°, all encoder prefixes matched, decoder prefix difference stayed below 1.5e-6, and a 32-token decoder history agreed within 7.2e-7. Codebook occupancy was 535/662/735/777 out of 1024 per stage, with perplexities 320/468/574/620. The audit contains per-FAU errors, velocity error, shifted errors and validity counts. The paper's FLAME representation and comparable visual fidelity remain untested.

`face-pilot` defaults to the pinned frozen 32-layer PersonaPlex and 8 motion blocks paired to speech layers 3, 7, 11, 15, 19, 23, 27, 31 (zero-based). Width 128, four heads, 200 motion tokens (1.6 s), micro-batch one, fixed validation, optimizer defaults AdamW 3e-4, 0.9/0.95, weight decay .1 and clip 1.0. The default speech conversation context is 64 frames after the actual prompts. Both role orders are used with valid B code targets, VAD loss and a causal speech mask. `state_offset=0` consumes the state produced by the corresponding LMGen call, after its internal codebook delays. `-1` is an admissible ablation. A +1 lead has future audio and is excluded. A tagged missing partner frame, observed partner code, and closed two-role rollout have distinct entry points. Corpus text is timed annotation used for teacher forcing. The text marker is admitted at or after its annotated onset. Generated speech uses the upstream streaming decoder. The cache accepts explicit authorized WAV paths and verifies source and metadata fingerprints, mode and shape. The released Mimi and text front end were verified with incremental encoding. Real LM teacher-forced/incremental parity and the validation offset sweep need the gated LM checkpoint.

The development fixture uses random width-64 speech states and stand-in audio/text tokens. The resumable run reloaded step 4 and trained through step 6, then reloaded step 6 and trained through step 7. The 40-step repeated-window diagnostic reduced training CE 7.002 → 3.626 and hit 95% token accuracy, with validation accuracy 0%. Equal short fixture controls produced validation CE around 6.96–7.00, with 0% accuracy across the 320 targets. These validate wiring and branches only. `tower-fixture-v2/best.pt` is the selected fixture file for `infer`; `last.pt` contains optimizer state for development. `dya-fixture-heldout` records a held-out 4.96 s autoregressive roll-out and separate realized rig motion. The head and eye commands remained neutral. Absolute simulated motion in those seven hinge channels stayed below 0.00015 rad. `dyaplex.live_face` is the real incremental entry point. It requires the trained real pilot and an approved prompt WAV. The real 7B load and live PCM path were unavailable in this run.

## Reproduce on the eligible checkout

All output paths below require fresh directories for runs that build or measure. `UV` was the direct user-space Snap payload path. System `venv` lacks `ensurepip`; the `--without-pip` and `uv` commands were used without system packages. Python is CPython 3.10.12. FFmpeg/ffprobe were available at 4.4.2 and tmux at 3.2a. No quota command was available, and about 3.4 TB was free. The unprivileged application sandbox hides GPU devices and denies loopback socket creation. Host execution of the project tests enabled loopback, with CUDA still masked. Use CPU Mesa EGL on this server (`LIBGL_ALWAYS_SOFTWARE=1`, no NVIDIA graphics provider).

```sh
cd ~/vera
source scripts/vera_face_env.sh
UV=/snap/astral-uv/current/bin/uv
R=runs/vera-face-reproduction
A=data/seamless-motion/vera-face-20261202
S=examples/vera-face-suite-jlian2.json
N=nvidia-audio2face-audio2emotion
mkdir -p "$R"
python3.10 -m venv --without-pip .venv-a2f-cpu
python3.10 -m venv --without-pip .venv-a2f-cuda
python3.10 -m venv --without-pip .venv-gpu
"$UV" pip install --python .venv-a2f-cpu/bin/python -r "$N/requirements-linux-cpu.txt"
sed 's/^onnxruntime==1.20.1/onnxruntime-gpu==1.20.0/' "$N/requirements-linux-cpu.txt" > "$R/requirements-a2f-cuda.txt"
"$UV" pip install --python .venv-a2f-cuda/bin/python -r "$R/requirements-a2f-cuda.txt" \
  nvidia-cudnn-cu12==9.1.0.70 nvidia-cublas-cu12==12.1.3.1 nvidia-cuda-runtime-cu12==12.1.105 \
  nvidia-cufft-cu12==11.0.2.54 nvidia-curand-cu12==10.3.2.106 nvidia-cuda-nvrtc-cu12==12.1.105
"$UV" pip install --python .venv-gpu/bin/python --extra-index-url https://download.pytorch.org/whl/cu121 \
  --index-strategy unsafe-best-match 'torch==2.4.1+cu121' -r requirements-gpu.txt
python3.10 -m dyaplex fetch-upstream
"$UV" pip install --python .venv-gpu/bin/python -e third_party/personaplex/moshi
python3.10 scripts/acquire_vera_face.py a2f
python3.10 scripts/acquire_vera_face.py audio --suite "$S" --audio-root "$A"
.venv-gpu/bin/python -c 'from pathlib import Path; from sys import argv; from dyaplex.face_data import cohort; cohort(*map(Path,argv[1:]))' \
  data/dyaplex-laptop/prepared "$S" "$A" "$R/cohort"
.venv-gpu/bin/python -m dyaplex tokenize --prepared "$R/cohort" --codecs runs/dyaplex-laptop/codecs \
  --face-only --device cpu --out "$R/face-tokens"
.venv-gpu/bin/python scripts/vera_codec_audit.py --prepared data/dyaplex-laptop/prepared --codecs runs/dyaplex-laptop/codecs \
  --suite "$S" --out "$R/codec-audit.json"
```

The NVIDIA 1.20.1 CUDA wheel was absent on PyPI. CUDA 1.20.0 with the above user-space libraries worked, including `libnvrtc.so.12`. Driver was 535.309.01 and reported CUDA 12.2. Native CUDA/TensorRT SDK dependencies were absent and the native path was left unrun. GPU 0 is `GPU-82b66d95-5117-7799-1477-aff260a5318c`, PCI `17:00.0`, 24,564 MiB, with only the existing display processes at the initial check. Each GPU command below first checks physical device 0 and launches with its UUID. Keep independently launched workloads serial. CPU commands inherit an empty CUDA mask from the environment script.

```sh
GPU=.venv-gpu/bin/python
CPU=.venv-a2f-cpu/bin/python
ORT=.venv-a2f-cuda/bin/python
bash scripts/gpu/physical0.sh "$GPU" -c 'import torch; assert torch.cuda.device_count()==1; x=torch.ones((256,256),device="cuda:0"); y=x@x; torch.cuda.synchronize(); assert y[0,0].item()==256; print(torch.__version__,torch.version.cuda)'
"$CPU" "$N/stream.py" check "$A/samples/Claire_neutral.wav" --out "$R/a2f-offline-incremental.json"
"$CPU" scripts/vera_face_inputs.py --suite "$S" --audio-root "$A" --out "$R"
"$CPU" "$N/duplex.py" "$R/diagnostic-own.wav" "$R/diagnostic-partner.wav" --cancel 2.85 --cancel 4.5 \
  --dialogue 4.4:happy,7.2:neutral --paced --out "$R/a2f-diagnostic-cpu-paced"
"$CPU" scripts/vera_face_suite.py --suite "$S" --prepared "$R/cohort" --audio-root "$A" \
  --paced --hold 1.25 --out "$R/heldout-cpu-paced"
source scripts/gpu/a2f-libs.sh
bash scripts/gpu/physical0.sh "$ORT" scripts/vera_face_suite.py --suite "$S" --prepared "$R/cohort" \
  --audio-root "$A" --provider cuda --paced --out "$R/heldout-cuda-paced"
"$CPU" "$N/duplex.py" "$R/sustained-own.wav" "$R/sustained-partner.wav" --hold 1.25 --paced --out "$R/a2f-sustained-cpu"
MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=2 \
  __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json \
  "$CPU" scripts/render_vera_face.py "$R/heldout-cpu-paced/V00_S0062_I00000462_P0093" \
    --start 5 --seconds 6 --out "$R/a2f-heldout-demo"
PYTHONPATH="$PWD/$N" "$CPU" -m unittest test_vera test_duplex -v
"$GPU" -m unittest discover -s tests -v
```

For the last test command, use the same Mesa environment variables as rendering and run with local loopback permission. `tests-all-final.log` has 51 passes. `nvidia-tests-final.log` has 10 passes, and a focused DyaPlex postcheck passed all 14 prior DyaPlex tests. CPU replay and display software are independent of the GPU timeline. The software renderer was slow and excluded from real-time claims. Provider benchmark command affinity used cores 0–7 for CPU and 8–15 for CUDA; tests and renders may use a disjoint set. `lock-*.txt` and `environment.txt` pin the installed environment.

```sh
"$GPU" -m dyaplex build-streams --prepared "$R/cohort" --mode tiny --device cpu
for STEP in 4 6; do
  "$GPU" -m dyaplex train-tower --prepared "$R/cohort" --tokens "$R/face-tokens" --out "$R/tower-fixture" \
    --config face-fixture --iterations "$STEP" --val-windows 4 --val-every 2 --ckpt-every 2 --device cpu
done
"$GPU" -m dyaplex infer --prepared "$R/cohort" --tokens "$R/face-tokens" --codecs runs/dyaplex-laptop/codecs \
  --tower "$R/tower-fixture/best.pt" --config face-fixture --pair V00_S0062_I00000462 \
  --agent V00_S0062_I00000462_P0092 --start-s 25 --seconds 5 --no-video --device cpu --out "$R/dya-fixture-heldout"
```

## Shortest next run after access is restored

Use existing authorized copies or a local Hugging Face credential with approved repository access and the terms already accepted. The latest HTTP failures are in `access-pinned-runtime-verification.log`. The two remaining weight files are the 16.74 GB PersonaPlex LM and the 1.27 GB A2E ONNX graph. The pinned tokenizers are already staged. Keep credentials out of command output. A2E is solely for animation with A2F. For A2E stage `network.onnx`, `network_info.json`, `model_config.json` and `LICENSE` from revision `1d970c078fe59bb9a6794883e7e3b6ed163b51c0` in `$N/models/Audio2Emotion-v3.0` or set `VERA_A2E_MODEL_DIR` to an authorized local directory. The expected graph SHA-256 is `2bd0ca8daa55d247b362d7faa09e077d40099fbd9c9987e4fb8e4c958a6741b4`. When authorized, re-run the CPU diagnostic with `--a2e`, then the 30 s regression and a sustained replay. Record performance again while both frozen graphs are resident. The saved A2E calibration uses RAVDESS actors 1–12. Recheck transfer against the pinned release because the saved calibration lacks the graph digest.

`"$CPU" scripts/acquire_vera_face.py personaplex-tokenizers` stages the two exact tokenizers from Kyutai's public CC BY 4.0 release and verifies the hashes against both sets of published metadata. Stage weights with GPU released. With an authorized credential already installed, `"$CPU" scripts/acquire_vera_face.py a2e` and `"$GPU" scripts/acquire_vera_face.py personaplex --lm-only` download and check the missing releases. The expected PersonaPlex-7B LM SHA-256 is `db1290db583cdaa6cb4de444ed279e0b586ca2a372b41434b07a7461c8c0e2f4` at revision `fdaf4090a61cb315c138a1faee287ffd6c716309`. Start at one example and one optimizer step, using the verified pre-session cache below. Inspect actual peaks and validate frozen layer taps against incremental LM outputs before scaling. The preparation and reproduction commands for this cache are in the pre-session voice section.

```sh
TK=data/models/personaplex-tokenizers
SRC=runs/vera-face-20261202-jlian2
P="$SRC/cohort-expanded-presession"
T="$SRC/face-tokens-expanded"
HF_HUB_OFFLINE=1 bash scripts/gpu/physical0.sh "$GPU" -m dyaplex.verify_face_speech \
  --prepared "$P" --participant V00_S0050_I00000132_P0077 V00_S0050_I00000132_P0078 \
  --tokenizer-dir "$TK" --out "$R/real-speech-parity.json"
HF_HUB_OFFLINE=1 bash scripts/gpu/physical0.sh "$GPU" -m dyaplex train-tower --prepared "$P" \
  --tokens "$T" --out "$R/real-pilot" --config face-pilot --iterations 1 --micro-batch 1 \
  --device cuda --val-windows 4 --val-every 1 --ckpt-every 1
```

Increase `--iterations` to 2 at the same path to verify actual optimizer restore. Use a distinct `--overfit-window 300` diagnostic before a longer validation-clock pilot. Once validation and alignment pass, run frozen-suite controlled replay with `dyaplex infer --config face-pilot` and a selected checkpoint, then run `.venv-gpu/bin/python -m dyaplex.live_face PARTNER.wav --voice "$P/streams/voice-prompt.wav" --tokenizer-dir "$TK" --tower "$R/real-pilot/best.pt" --prepared "$P" --codecs runs/dyaplex-laptop/codecs --paced --out "$R/real-duplex"` through the GPU 0 launcher. Add equal-duration `--ablation no_cross_attn` and `--ablation no_partner` with distinct output paths and the same seed. Check actual playback device timestamps, full native eye sign, neutral/servo calibration, limits, e-stop and independent encoder feedback before hardware use.

## Artifact map

- `a2f-heldout-demo/replay.mp4` is a synchronized six-second segment of the CPU held-out replay with a 0.3 s muted physics pre-roll. `a2f-diagnostic-cpu/replay.mp4` has the full 12 s scripted diagnostic plus its playback hold.
- `dya-fixture-heldout-demo/replay.mp4` is a fixture-only visualization of the compact tower and transferred codec. Its audio is recorded Seamless audio. Its speech conditioning stands in for the real gated weights.
- `heldout-{cpu,cuda}-paced/per-role.json` and `evaluation-summary.json` give six role results per provider. Each role’s `control.npz`, `simulation.npz` and `playback.wav` can recreate its video. `a2f-sustained-{cpu,cuda}` are continuous stress replays of the same 96 s audio assembly. `s0557-cuda-paced` is a separate historical-input regression.
- `gpu-*.csv`, workload logs, `access.log`, `selected-face-download.log`, `*-authorized-command.log` and `content-sha256.txt` record resource use, acquisition attempts, and input fingerprints. A source-only working-tree archive is alongside the logs. Stage trace times and selected snapshot steps appear in the corresponding JSONs and stdout logs.

## Continuation on December 2

### Audio backend timing

`device_duplex.py` runs the existing `Duplex` controller from a PortAudio input and output callback pair. It keeps cancellable playback in a bounded mailbox, where the callback discards future blocks before handing the scheduled block to PortAudio. The controller advances simulated actuator commands at the backend’s estimated DAC presentation times. The limiter uses the smaller of the measured control interval and the nominal frame interval, so a scheduling delay cannot raise the allowed actuator speed during catch-up. Blocks already handed to the backend remain subject to its buffering. Real physical audio, robot firmware, and loopback cable measurements require a separate run.

`portaudio-virtual-v4/` is a 12 s CPU run with a 1.30 s hold, two independent isolated virtual audio devices, scripted cancellations, and recorded robot/partner inputs. It covered 3.4 s listening, 3.8 s overlap, 1.9 s speaking, 4.1 s silence, and two explicit interruptions. It had 0/342 speaking frames missing motion by the backend's estimated presentation time. It had 0/798 command ticks more than 5 ms late, with p95 and p99 at 0.60 and 0.70 ms after the estimated DAC time. It logged zero command position or slew violations, zero audio status flags, and zero playback mismatches. An independent Pulse output-monitor capture matched all 212,800 submitted PCM samples after a constant capture-file offset. The output monitor verifies the actual virtual device stream. The software-backed DAC schedule supplies the time comparisons. Backend ADC estimates placed the end of 232 blocks after callback receipt. Those estimates are preserved in the trace and timestamp admission uses callback arrival as an upper bound. The terminally stopped first trial used a Pulse latency override that produced no output. The rerun dropped that override. The former v2 run documents why the callback uses the earlier of reported ADC completion and callback receipt.

```sh
cd ~/vera
R=runs/vera-face-20261202-jlian2
bash scripts/vera_portaudio_virtual.sh "$R/diagnostic-own.wav" "$R/diagnostic-partner.wav" runs/vera-face-new-device
```

To choose a hardware audio device, use `device_duplex.py` with explicit `--input-device` and `--output-device`. The CLI presently streams recorded robot audio incrementally. Its partner side uses the selected actual audio input callback. The 27 rig outputs are simulated. `device/control.npz` includes callback, ADC, DAC, command emission, and face ready times, and `device/simulation.npz` contains independent realized motion. `monitor-verification.json` records sample-count coverage and agreement. The thermal/VRAM figures for prior CUDA A2F runs are in `gpu-*.csv`.

### DyaPlex speech-state and PCM alignment

On GPU 0 the pinned upstream CUDA graph replay skipped Python layer hooks on 36 of 38 non-initial forwards in a BF16 random-weight smoke run. The integration now keeps the main Transformer eager while leaving the upstream depth wrapper intact. The fixture captured every state, reproduced all 18 sampled audio-token frames with and without taps, and had relative L2 error of 0.0010 between the forced batched and incremental conversation states. This verifies the framing implementation with small random weights. The released checkpoint still needs the real verification command above. `speech-tap-fixture-cuda.stderr` retains the earlier failed Torch compiler attempt. The venv has Triton 3.0.0, but the Torch 2.4.1 backend reported no working Triton installation. `scripts/vera_face_env.sh` enables the pinned upstream `NO_TORCH_COMPILE` eager option. `gpu-speech-tap-fixture-eager.csv` records a peak of 531 MiB on the physical GPU during the fixture.

The PCM adapter pairs each Mimi decode with the face token from the same undelayed LM frame. It decodes the prompt tail to maintain Mimi state, suppresses that audio at the presentation boundary, and queues facial commands until their corresponding audio is available. File replay flushes the final pending pair using the measured model delay of one tick. `native-stream-fixture/integration.json` records a CPU exercise using small random pinned-upstream Mimi and LMGen modules, the transferred face codec, and the earlier fixture tower. It produced 12 finite 1,920-sample blocks from 13 incremental callbacks. It admitted the synchronized partner code once, rejected future and stale cues, and verified reset to pre-roll without carrying speech or motion across sessions.

```sh
source scripts/vera_face_env.sh
bash scripts/gpu/physical0.sh .venv-gpu/bin/python scripts/vera_speech_tap_fixture.py
.venv-gpu/bin/python scripts/vera_dyaplex_native_fixture.py --prepared "$R/cohort" \
  --codec runs/dyaplex-laptop/codecs --tower "$R/tower-fixture-v2/best.pt" \
  --out "$R/native-stream-fixture-rerun"
```

The current authorization recheck is in `access-continuation.log`. The three pinned PersonaPlex files and the pinned A2E graph each still returned HTTP 401. The environment had no configured Hugging Face credential, and the checkout held only the public A2F graph. The designated `codex-vera` tmux session had no Hugging Face credential or separate cache configured. The authorized acquisition commands above remain the prerequisite for the released-model results.

## Paired evaluator and CUDA optimizer follow-up

`dyaplex.infer.RecordedRollout` now reuses one loaded face codec, frozen speech tower and motion checkpoint across the frozen roles. It uses the same absolute speech chunks as training, warms the autoregressive roll-out to the left of the requested clip, and checks token-cache fingerprints. The paired evaluator keeps exact 25 Hz source windows even when a requested window starts on an odd codec frame. Predicted motion is held until its source frame and codec token can both be presented. The face forecast is simulated with the same 60 Hz rig and bounds used by A2F. The DyaPlex stimulus uses canonical cached audio codes and timed teacher-forced text. The A2F stimulus uses the established +24 dB waveform. The delivered media sources and roles are the same. A2F's controller gates quiet robot blocks and its paced partner input is admitted one 50 ms block later than the original WAV.

`paired-heldout-verification.json` covers all six roles for the observed-face projection and both DyaPlex partner conditions. The comparison verifies identical command-clock samples and role/phase reference counts. It checks all 1,798,400 admitted robot PCM samples in each candidate against A2F, and verifies matching partner PCM at the recorded one-block capture offset. Double-precision boundary checks found zero position and velocity violations. Each comparison preserves the three conversation groups and their two paired role orders.

| Frozen-suite arm | Speaking jaw r | Overlap jaw r | Evidence |
| --- | ---: | ---: | --- |
| A2F CPU | .475 | .315 | Released graph with A2E off |
| Projected own FAU | .899 | .844 | Observed own face is an input, anatomical proxy and rig reference |
| DyaPlex fixture with observed partner motion | -.064 | .035 | Small random speech and development tower |
| Same DyaPlex fixture with partner motion absent | .032 | .085 | Same checkpoint and sampling seed, with partner face slots masked |

The fixture rows exercise the protocol and provide no estimate of the released speech-conditioned model or the benefit of partner conditioning. The observed-face numbers measure how well the rig can follow its provided FAU proxy. The paired protocol is now ready to run on the trained real checkpoint and same-duration control checkpoints when the PersonaPlex gate is cleared.

BF16 CUDA fixture training saved step 2, restored that optimizer on GPU 0, and advanced through step 3. This verifies the face training path on the target GPU under the fixture configuration. The resumed step used a 71.3 MiB peak allocated and 92.0 MiB peak reserved according to PyTorch. Per-step metrics, memory traces, and last/best checkpoint files are in `tower-fixture-cuda/` and the `tower-fixture-cuda*.log` files. The 51 repository and 12 NVIDIA runtime tests passed. The single-clip `infer` CLI was rerun against the earlier CPU fixture checkout and preserved its output schema.

```sh
source scripts/vera_face_env.sh
R=runs/vera-face-20261202-jlian2
S=examples/vera-face-suite-jlian2.json
A=data/seamless-motion/vera-face-20261202
CPU=.venv-a2f-cpu/bin/python
GPU=.venv-gpu/bin/python
C=runs/dyaplex-laptop/codecs
"$CPU" scripts/vera_face_suite.py --path observed-face --suite "$S" --prepared "$R/cohort" \
  --audio-root "$A" --hold 1.25 --out "$R/observed-face-repeat"
for P in matched absent; do
  "$GPU" scripts/vera_face_suite.py --path dyaplex --speech-mode face-fixture --partner-mode "$P" \
    --tower "$R/tower-fixture-v2/best.pt" --tokens "$R/face-tokens" --codecs "$C" \
    --suite "$S" --prepared "$R/cohort" --audio-root "$A" --hold 1.25 --out "$R/dyaplex-$P-repeat"
done
"$CPU" scripts/vera_compare_replays.py --reference "$R/heldout-cpu-paced" \
  --candidate "$R/observed-face-repeat" --candidate "$R/dyaplex-matched-repeat" \
  --candidate "$R/dyaplex-absent-repeat" --out "$R/paired-repeat.json"
```

For the real DyaPlex path run the same evaluator through `scripts/gpu/physical0.sh "$GPU"` with `--provider cuda --speech-mode face-pilot --prepared "$R/cohort-expanded-presession" --tokens "$R/face-tokens-expanded"` and the real selected checkpoint. Compare ablation checkpoints at the same seed and held-out settings. The recorded stimulus protocol and the incremental generated-speech protocol remain distinct.

The NVIDIA face suite and duplex CLI now expose `--affect-mode off|raw|calibrated` for matched runs. Each mode uses the two-channel A2F controller, and only the clean robot channel enters A2E. The animation adapter verifies the model's declared sample rate and class names, orders its vector consistently with the saved calibration, and logs only A2F controls and application timing. The off mode was rerun on the released A2F CPU graph. The raw and calibrated modes correctly stop on the missing v3.0 files; `a2e-affect-gate-evaluation.log` preserves those exact failures. `access-evaluation.log` records the latest credential and HTTP recheck.

```sh
# Run these only after authorized A2E files are present.
for M in off raw calibrated; do
  "$CPU" scripts/vera_face_suite.py --path a2f --suite "$S" --prepared "$R/cohort" \
    --audio-root "$A" --hold 1.25 --paced --affect-mode "$M" --out "$R/a2f-affect-$M"
done
"$CPU" scripts/vera_compare_replays.py --reference "$R/a2f-affect-off" \
  --candidate "$R/a2f-affect-raw" --candidate "$R/a2f-affect-calibrated" --out "$R/a2e-paired.json"
```

### Sustained A2F CUDA replay with pre-session warm-up

`--warm-start` runs two synthetic silence windows before the session clock starts, then resets A2F state, window buffers, retargeting, and timing counters. A CPU regression checked exact cold/warm equality across 105 output frames in `a2f-warm-reset-parity.json`.

On the same 96-second two-channel recording and 0.95 s scheduled playback hold, the warm CUDA run had zero of 3,153 speaking frames missing face motion at the playback deadline and zero of 5,817 command ticks more than 5 ms late. The cold run missed three speaking frames, all in the first 50 ms of playback. The runs had identical playback PCM. Warm-up took 0.97 s and total startup rose from 1.51 s to 2.51 s. Median neural window time was 21.7 ms. The maximum fell from 682 ms cold to 23.9 ms warm. The warmed command emission p99 was 1.05 ms after the scheduled playback timestamp. Physical GPU memory usage peaked at 2,373 MiB and temperature at 60 °C. The CUDA profiling probe recorded 814 CUDA and 233 CPU node events. This is a single paced replay comparison with scheduled playback and subsequent simulation. The 0.95 s hold still applies to each response.

`a2f-sustained-cuda-warm/` contains the metrics, command timestamps, realized simulation and playback WAV. See `a2f-warm-sustained-comparison.json` for the cold/warm check and `gpu-a2f-sustained-warm.csv` for resource samples.

```sh
source scripts/vera_face_env.sh
source scripts/gpu/a2f-libs.sh
R=runs/vera-face-20261202-jlian2
bash scripts/gpu/physical0.sh /usr/bin/time -v taskset -c 8-15 \
  .venv-a2f-cuda/bin/python nvidia-audio2face-audio2emotion/duplex.py \
  "$R/sustained-own.wav" "$R/sustained-partner.wav" --paced --provider cuda --hold 0.95 \
  --warm-start --out "$R/a2f-sustained-cuda-warm-repeat"
```

### Matched static and loudness baselines

The two new CPU baselines use the same 50 ms robot audio admission gate, one-block partner capture delay, 1.25 s playback hold, 60 Hz actuator clock, and simulated Samhita rig as the held-out A2F CPU run. The loudness controller sets only the jaw. It uses each completed block's RMS and interpolates from 0° at the .003 admission threshold to 20° at −18 dBFS RMS, with clipping and the common slew limit. All other channels stay at neutral. The static baseline holds every command at neutral. The settings were fixed before held-out inference. The validation check used two roles from one separate conversation, with speaking jaw correlation .530 and overlap .153 for loudness.

| Held-out arm | Speaking jaw r | Overlap jaw r | Speaking realized jaw p95 | Speaking realized lip aperture p95 |
| --- | ---: | ---: | ---: | ---: |
| Static neutral | Unavailable | Unavailable | 0° | 0.00 mm |
| Loudness jaw | .142 | .131 | 17.79° | 0.25 mm |
| Released A2F CPU, A2E off | .475 | .315 | 12.86° | 1.75 mm |

Counts and phase estimates appear in the per-role files. The table gives means over the same three conversations and six roles. The jaw correlation compares realized robot angle with the archived FAU JawDrop proxy. Static commands and effectively constant simulated neutral give undefined correlation. The differences describe this rig, proxy, replay stimulus and baseline settings. `paired-articulation-baselines.json` verifies byte-identical full two-channel playback across all three arms, matching clock and frame counts, and zero position or velocity violations. Each candidate had 1,798,400 matching admitted robot PCM samples.

```sh
source scripts/vera_face_env.sh
R=runs/vera-face-20261202-jlian2
S=examples/vera-face-suite-jlian2.json
A=data/seamless-motion/vera-face-20261202
CPU=.venv-a2f-cpu/bin/python
for B in neutral loudness; do
  taskset -c 0-7 "$CPU" scripts/vera_face_suite.py --path "$B" --suite "$S" --prepared "$R/cohort" \
    --audio-root "$A" --hold 1.25 --out "$R/heldout-$B-repeat"
done
"$CPU" scripts/vera_compare_replays.py --reference "$R/heldout-cpu-paced" \
  --candidate "$R/heldout-neutral-repeat" --candidate "$R/heldout-loudness-repeat" \
  --out "$R/paired-articulation-baselines-repeat.json"
```

`a2f-vs-loudness-heldout-v2.mp4` uses the frozen `V00_S0062_I00000462_P0093` role. Both panels share six seconds starting at display time 5.0 s, with a 0.3 s muted rendering pre-roll. CPU Mesa renders the same camera and frame rate for each run. FFprobe verified 126 video frames at 20 Hz and matching 6.30 s audio and video durations. The first mux attempt with the copied AAC and `-shortest` yielded a truncated video. The verified mux uses the shared WAV. Run `bash "$R/render-articulation-comparison.sh"` to reproduce it in a fresh directory.

### Playback hold limit and cancellation regression

The 0.95 s sustained CUDA run had only 33 ms of minimum speaking-face lead. A follow-up used the first 16 seconds, pre-session warm-up, the same released graph, four ORT threads, and a 0.90 s hold. The matching 15-second prefix allows the final second for model lookahead. It has identical two-channel PCM at source-relative times and 570 active speaking frames. At 0.90 s, 17 such frames had no motion at command emission and two more had motion arrive after nominal playback. At 0.95 s, both counts were zero. The longest miss lasted two frames. Mean absolute commanded jaw difference was 0.22° with a maximum of 11.46°. Realized lip aperture differed by 0.046 mm on average and at most 1.12 mm on those active frames. The shorter hold saved 50 ms at the cost of repeatable window-boundary misses in this trial. The 0.95 s result used inline noise. The later prefetch experiment below verifies a 0.80 s CUDA hold. See `a2f-090-vs-095.json` and `gpu-a2f-090-short.csv`.

```sh
source scripts/vera_face_env.sh
source scripts/gpu/a2f-libs.sh
R=runs/vera-face-20261202-jlian2
bash scripts/gpu/physical0.sh /usr/bin/time -v timeout 75 taskset -c 8-15 \
  .venv-a2f-cuda/bin/python nvidia-audio2face-audio2emotion/duplex.py \
  "$R/sustained-own.wav" "$R/sustained-partner.wav" --seconds 16 --paced --provider cuda --hold 0.90 \
  --warm-start --out "$R/a2f-cuda-warm-090-repeat"
bash "$R/compare-hold.sh" "$R/a2f-sustained-cuda-warm" "$R/a2f-cuda-warm-090-repeat" "$R/hold-comparison-repeat.json"
```

Cancellation resets the dialogue intent associated with discarded robot audio. A replacement cue on the cancellation tick applies to the new audio epoch. In a 12-second deterministic replay on the released CPU graph, the first cancellation discarded the prior joy cue. All three face windows in the next epoch had zero animation weights. The second cancellation admitted a simultaneous sadness cue and only sadness controls appeared in that epoch. The controller dropped 41 stale nonzero playback blocks and reported no worker errors. The real run used dialogue-supplied animation controls with A2E off. The focused duplex test preserves partner VAD state during consecutive cancellations. See `a2f-cancel-intent-cpu.json` and `nvidia-tests-epoch-final.log`.

```sh
source scripts/vera_face_env.sh
R=runs/vera-face-20261202-jlian2
taskset -c 8-15 .venv-a2f-cpu/bin/python nvidia-audio2face-audio2emotion/duplex.py \
  "$R/diagnostic-own.wav" "$R/diagnostic-partner.wav" --hold 1.25 --cancel 2.85 --cancel 4.5 \
  --dialogue 0:happy,5.75:sad --out "$R/a2f-cancel-intent-repeat"
```

`access-package.log` confirms that the pinned PersonaPlex and A2E files still return HTTP 401. Neither released-model evaluation can progress past its acquisition gate on this checkout. The exact authorized acquisition commands are in the earlier handoff section.

### Incremental DyaPlex replay with observed partner face codes

`dyaplex.live_face` now accepts `--partner-fid` and `--partner-tokens`. The recorded observation path checks the input WAV hash, participant metadata, FAU representation, face-v1 token bands, codec hash, normalization hash, token file hash, and valid-frame coverage before adding partner observations. At 12.5 Hz a code becomes eligible when both source frames have completed. Replay can deliver the code at that boundary or one 80 ms tick later, and omits invalid observations with no shift to the audio clock. The session admits each observation timestamp once, masks an unavailable or stale observation, and clears admission history on reset. Its paced file trace records capture, controller arrival, generated audio readiness and scheduled presentation separately. Playback and partner face delivery use replay timestamps. The input to the speech model is the partner waveform, and the input to the motion tower is the partner's encoded observed face when available.

The CPU fixture used an actual held-out Seamless waveform and verified partner FAU codes, plus the transferred codec and the small random upstream speech modules. With one-tick delivery delay it admitted nine observations over ten input ticks and admitted none at tick zero. The fixture separately checked rejection of future, duplicate and stale cues and verified that reset permitted a fresh cue at the original timestamp. A different role's WAV failed the identity check. The fixture proves the replay adapter and shared timestamped session behavior. A released-model run still requires the authorized PersonaPlex files and a trained real pilot checkpoint. The access recheck is `access-listener.log`.

```sh
source scripts/vera_face_env.sh
R=runs/vera-face-20261202-jlian2
F=V00_S0062_I00000462_P0092
W=data/seamless-motion/vera-face-20261202/$F/audio-16k.wav
C=runs/dyaplex-laptop/codecs
.venv-gpu/bin/python scripts/vera_dyaplex_native_fixture.py --prepared "$R/cohort" --codec "$C" \
  --tower "$R/tower-fixture-v2/best.pt" --partner "$W" --partner-fid "$F" \
  --partner-tokens "$R/face-tokens" --out "$R/native-observed-partner-repeat"

# After authorized acquisition and selection of a real pilot checkpoint
HF_HUB_OFFLINE=1 bash scripts/gpu/physical0.sh .venv-gpu/bin/python -m dyaplex.live_face "$W" \
  --tower "$R/real-pilot/best.pt" --prepared "$R/cohort-expanded-presession" --codecs "$C" --voice APPROVED_VOICE.wav \
  --start-s 20 --seconds 8 --partner-fid "$F" --partner-tokens "$R/face-tokens" \
  --partner-face-delay-ticks 1 --paced --out "$R/real-duplex-observed"
```

### Listener nod timing on the frozen conversations

The released A2F CPU graph ran the frozen six roles in deterministic replay with the existing optional pause listener, four ORT threads and a 1.25 s playback hold. The previous paced run with listener nods disabled provided the matched audio and actuator reference. All six two-channel playback files matched sample for sample, the control clocks matched, and both arms had zero position and velocity violations. The 180 seconds of source windows contained 179.15 seconds with valid tracking. The validation protocol ran on the two roles from a separate conversation before the test run. It produced no pause events against one valid reference event and left the preset rule unchanged.

The reference used only archived Seamless SMPL-H neck and head rotations and the matching body-valid mask. The extractor composed the two local joint rotations, discarded invalid spans, and took pitch dips of at least 3° prominence and up to 1.2 s width while source metadata marked the listener silent. It scores each nominal scheduled nod bottom within 0.5 s using one-to-one matching. A prediction during either admitted robot playback or annotated own speech is ineligible to match and still counts in the precision denominator when tracking is valid. The random baseline uses the exact pause-rule event count per role and draws from valid ticks without admitted robot playback. The no-reaction arm schedules no listener nods. The reference measures automatic head-motion events and carries no human acknowledgment or gaze annotation.

| Listener arm | Matches | Predicted | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| No reaction | 0 | 0 | Unavailable | .000 | .000 |
| Uniform rate-matched random, 256 draws | 1.70 mean | 12 | .142 mean | .106 mean | .121 mean |
| Existing pause rule | 2 | 12 | .167 | .125 | .143 |

Both matches came from one role and their scheduled bottoms preceded the proxy by 270 ms and 20 ms. The random F1 central 95% draw range on these same roles was .000–.286. Three scheduled bottoms occurred during admitted robot playback. Commanded and independently simulated neck angles are saved for each event. Procedural neck drift and tracking dynamics mean a scheduled bottom can differ from the actual local pitch minimum. This small, grouped replay does not establish a listening benefit, and the runtime default remains no listener nods. The detailed role and event report is `heldout-listener-eval.json`, with audio and boundary checks in `paired-listener-playback.json`. The listener decision, kernel start and nominal bottom are now recorded by both the replay and PortAudio adapters.

```sh
source scripts/vera_face_env.sh
R=runs/vera-face-20261202-jlian2
S=examples/vera-face-suite-jlian2.json
A=data/seamless-motion/vera-face-20261202
CPU=.venv-a2f-cpu/bin/python
taskset -c 0-7 "$CPU" scripts/vera_face_suite.py --path a2f --listener pause --suite "$S" \
  --prepared "$R/cohort" --audio-root "$A" --hold 1.25 --out "$R/heldout-listener-pause-repeat"
"$CPU" scripts/vera_listener_eval.py --suite "$S" --original-prepared data/dyaplex-laptop/prepared \
  --pause-run "$R/heldout-listener-pause-repeat" --out "$R/listener-eval-repeat.json"
"$CPU" scripts/vera_compare_replays.py --reference "$R/heldout-cpu-paced" \
  --candidate "$R/heldout-listener-pause-repeat" --out "$R/paired-listener-playback-repeat.json"
```

### Incremental speech-engine output through the audio device

`device_duplex.run_device` accepts a session-local `SpeechBridge` for an independent speech engine. The engine receives 50 ms, 16 kHz partner microphone blocks with capture and arrival timestamps, and publishes completed robot PCM blocks with an emission timestamp and turn epoch. The device thread admits only already-arrived blocks. Input and output mailboxes are bounded and expose overflow counters. Engine cancellation is applied at the next available audio callback, clears future playback and its animation, and rejects late output from the retired epoch. The existing recorded robot WAV route uses the same controller and actual-playback articulation gate. Both adapters keep the software input and output on separate devices for this experiment.

The 13-second live software-device example used the shipped eSpeak 1.48.15 binary to synthesize replies at runtime when partner audio triggered a simple voice-activity rule. It used the released A2F CPU graph, warm startup, a 1.30 s schedule hold, and A2E off. The partner audio was a recorded stimulus played into an isolated virtual microphone. The text and turn decisions were scripted. The output therefore verifies the engine and device handoff on the actual A2F path. PersonaPlex conversational generation and physical ADC/DAC timing remain open.

| Measure | Verified run |
| --- | ---: |
| Speaking, listening, overlap and silence | 2.65 s, 5.15 s, 2.05 s, 4.35 s |
| Speaking face misses by estimated DAC time | 0 / 282 |
| Command ticks over 5 ms late | 0 / 858 |
| Command emission minus estimated DAC p50 / p95 / p99 | 0.43 / 0.60 / 0.72 ms |
| Emitted robot PCM to estimated DAC p50 / p95 / p99 | 1,366 / 1,416 / 1,416 ms |
| Trigger capture to first audio at estimated DAC | 1,502 ms first turn, 1,452 ms recovered turn |
| Request to callback / first muted DAC | about 14 / 116 ms, both cancellations |
| Actuator position and slew violations | 0 |
| Peak host RSS | 2,599 MiB |

The first utterance played 33 active blocks. Both cancellations rejected a probe from the retired epoch and removed 30 queued nonzero playback blocks in total. The middle utterance finished synthesis but was retired before its first active playback. The final utterance recovered and played 61 active blocks. The rig simulation first crossed 0.1° absolute jaw angle 100 ms and 17 ms after the two cancellation boundaries. A separate Pulse output monitor covered all 228,800 submitted samples and agreed within one PCM count. The capture monitor proves the virtual playback waveform. Backend estimates supply the ADC and DAC timestamps. The `portaudio-recorded-regression-v5` run then exercised the unchanged WAV route, with exact PCM capture, zero deadline misses across 342 speaking frames, and zero position or slew violations.

A repeat on CPU cores 0–7 produced the same speaking-frame count, cancellation outcomes, full monitor coverage, queue-drop count and zero deadline misses. Trigger capture to first DAC was 1,450 ms for both played turns. See `portaudio-speech-engine-v2/device/metrics.json` and `speech-device-verification-v2.json`. Each run independently confirmed that every nonzero playback block belonged to its current speech epoch.

`portaudio-speech-engine-v1/device/` contains the speech-engine and command timestamps, actual virtual playback WAV and independent simulation. `speech-device-verification.json` joins active playback blocks to their production epochs and independently recalculates deadlines and monitor error. `portaudio-speech-engine-demo/synchronized.mp4` shows the interruption and recovery in the Samhita simulator. FFprobe verified 102 video frames at 20 Hz and matching 5.10 s audio and video durations. The renderer's default mux trimmed 108 ms of audio, so the final MP4 uses the untrimmed render WAV. `access-speech-device.log` confirms HTTP 401 for the pinned PersonaPlex and A2E files.

```sh
source scripts/vera_face_env.sh
R=runs/vera-face-20261202-jlian2
ffmpeg -nostdin -v error -n -i "$R/diagnostic-partner.wav" -af 'adelay=1700' "$R/speech-device-partner-repeat.wav"
bash scripts/vera_portaudio_virtual.sh --speech-demo "$R/speech-device-partner-repeat.wav" "$R/portaudio-speech-engine-repeat"
.venv-a2f-cpu/bin/python scripts/vera_verify_speech_device.py "$R/portaudio-speech-engine-repeat" \
  --out "$R/speech-device-verification-repeat.json"
MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=2 \
  __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json \
  .venv-a2f-cpu/bin/python scripts/render_vera_face.py "$R/portaudio-speech-engine-repeat/device" \
    --start 4.2 --seconds 4.8 --out "$R/portaudio-speech-demo-repeat"
D="$R/portaudio-speech-demo-repeat"
ffmpeg -nostdin -v warning -n -i "$D/replay.mp4" -i "$D/mix.wav" -map 0:v:0 -map 1:a:0 \
  -c:v copy -c:a aac -movflags +faststart "$D/synchronized.mp4"
```

### Local PersonaPlex PCM worker for the NVIDIA face path

`scripts/vera_personaplex_device.py` connects the A2F CPU device process and the pinned PersonaPlex worker across private subprocess pipes. The released worker requires the exact checkpoint, Mimi and text tokenizer already cached, an approved local voice WAV, and one visible CUDA device. The two model environments remain separate. The worker reports source revision, model revision, dimensions, voice hash, and speech startup independently of A2F startup. There is an explicit random-weight fixture for the same wire and device code.

The bridge accumulates 16 kHz 50 ms microphone blocks into 24 kHz 80 ms PersonaPlex blocks. It reframes decoded PCM in the reverse direction for A2F. The conversion is causal and adds 0.625 ms FIR group delay in each direction. Both conversions matched a whole causal convolution sample for sample and passed impulse-prefix and reset checks. An interruption discards buffered PCM, clears both rate-conversion histories, and suppresses outputs for one measured upstream delay before resuming. The PersonaPlex conversation state stays in memory across interruption. The trace records a new turn epoch at cancellation, and late published PCM from prior turns is refused. The speech session starts from the approved voice and text prompt on each process launch.

Three 13-second tests used the actual pinned upstream LMGen and Mimi code with small random CPU weights, released A2F CPU inference and a 1.30 s hold. Every run advanced 159 PersonaPlex steps and handed off 639 speaking face frames with zero misses at the estimated DAC times, zero command ticks over 5 ms late, and zero rig position or velocity violations. There were two cancellations in each run and 32 queued nonzero playback blocks were dropped. Per-request PCM processing p50 was 32.5–34.7 ms and p99 was 46.7–48.6 ms. Median emitted PCM to estimated DAC was 1.366–1.378 s. The final run measured 2.39 s speech startup. These timings characterize the fixture architecture and the released animation graph. Responsible use of the actual pretrained model still requires a measured GPU 0 run after authorized acquisition.

The independent PCM monitor covered all 228,800 submitted samples in each run. Fixed-offset waveform correlations were .984, .993 and .980 when rounded to three decimal places. All three captures diverged from exact PCM. The third correlation was .979576 and failed the wrapper's .98 minimum. Discrepancies included timing shifts and the terminal buffer on the software output capture. Device callback and epoch checks passed independently. There is no exact-playback claim for this native fixture. The preceding eSpeak run still verifies exact coverage within one PCM count for its tested waveform. See `personaplex-device-summary.json`, `portaudio-personaplex-fixture-verification-v{1,2,3}.json`, and the individual `.wav` and clock files. A separate DyaPlex native-face regression passed after reusing the same small Mimi constructor.

```sh
source scripts/vera_face_env.sh
R=runs/vera-face-20261202-jlian2
bash scripts/vera_portaudio_virtual.sh --personaplex-fixture "$R/speech-device-partner.wav" \
  "$R/portaudio-personaplex-fixture-repeat" "$R/native-observed-partner-fixture/synthetic-prompt.wav"
.venv-a2f-cpu/bin/python scripts/vera_verify_speech_device.py "$R/portaudio-personaplex-fixture-repeat" \
  --out "$R/portaudio-personaplex-fixture-repeat-verification.json"

# After acquisition, in a device session with an independent microphone and playback device
HF_HUB_OFFLINE=1 bash scripts/gpu/physical0.sh .venv-a2f-cpu/bin/python scripts/vera_personaplex_device.py \
  --voice APPROVED_VOICE.wav --input-device "$INPUT_DEVICE" --output-device "$OUTPUT_DEVICE" \
  --seconds 30 --out "$R/portaudio-personaplex-released"
```

`access-local-personaplex-device.log` shows that the pinned PersonaPlex and A2E URLs returned HTTP 401. With CUDA masked, the real worker also returned `LocalEntryNotFoundError` while resolving the pinned local snapshot, before initializing CUDA. This exact failure is in `local-personaplex-cache-check.log`. No model substitute is selected by the released-model command.

### Two-stage DyaPlex pilot with a bounded speech-state cache

`dyaplex cache-speech` runs the frozen speech backbone on one selected cohort and then exits. `train-tower --speech-cache` and `infer --speech-cache` read the saved role-prefix states in separate processes. The data loader uses the same absolute chunk boundaries, prompt, roles, state offset and sampled training windows as the online path. It slices a verified causal prefix from each chunk. Cache manifests record the stream, prompt and prepared manifest hashes, saved layer indices, tensor width and dtype, model revision and capture environment. An incomplete capture resumes only when its plan and capture environment match, and a changed chunk, missing role, wrong offset or out-of-chunk read fails explicitly. The storage cap applies before loading the LM. Real capture retains the eight selected width-4,096 BF16 layers rather than all 32 layers.

The selected fixture capture on GPU 0 included 12 role orders, 30,050 frames and 478 chunks. A deliberate six-second timeout left 121 complete chunks. The resume reused those 121 and verified the full index. A first TF32 attempt measured a worst first-chunk prefix difference of 0.0000493 relative L2 and stopped at the original strict FP32 tolerance of 0.00001. The final capture records TF32, uses a separate bound of 0.001 for that mode, and measured the same worst difference across the 12 role checks. The earlier non-TF32 fixture passed the strict FP32 bound. Cache resume used 28.4 MiB peak allocated and 42.0 MiB reserved according to PyTorch. The real BF16 path has a separate 0.02 relative-L2 guard that still needs validation using the released checkpoint.

The matched three-step fixture training experiment used micro-batch 1, fixed seed 0, the same windows and 320 validation targets per check. At step 3 the online and cache validation CE were 6.957457 and 6.957446. The cache checkpoint restored the step-2 optimizer and completed step 3. Peak allocated GPU memory over the short training and validation runs was 66.4 MiB online and 52.2 MiB cached. Those measurements characterize the small random fixture. Given the same saved motion checkpoint, online and cached inference generated identical facial codes and jaw angles for a 4.96 s held-out clip. Cached autoregression also completed all six frozen roles with the matched PCM and zero actuator position or velocity violations. These results validate the method and its handoff. The face quality and conditioning controls still await real released-model weights.

For the selected real cohort, the fixture-frame estimate is 1.16 GiB of payload for train and validation, or 1.83 GiB including all six test roles, plus a small file-overhead allowance. Recompute the exact estimate on the validated real Mimi token lengths. `estimated-real-selected-state-plan.json`, `state-cache-promotion-verification.json`, `paired-cached-heldout.json` and `gpu-state-cache-promotion.csv` contain the estimates, verification and full promotion workload samples. The licensed PersonaPlex and A2E URLs still returned HTTP 401 at the latest check in `access-cached-pilot.log`.

```sh
source scripts/vera_face_env.sh
R=runs/vera-face-20261202-jlian2
V=.venv-gpu/bin/python
P="$R/cohort-expanded-presession"
C="$R/state-cache-real"
T="$R/face-tokens"
# After the earlier asset acquisition, real Mimi stream and LM verification steps
"$V" -m dyaplex cache-speech --config face-pilot --device cpu --prepared "$P" \
  --splits train val test --max-gib 2.1 --plan-only --out "$C"
HF_HUB_OFFLINE=1 bash scripts/gpu/physical0.sh "$V" -m dyaplex cache-speech --config face-pilot \
  --device cuda --prepared "$P" --splits train val test --max-gib 2.1 --out "$C"
# Append --resume to that capture command if the cache is incomplete.
# The extraction process exits and unloads PersonaPlex before this training process runs.
for I in 1 2; do
  bash scripts/gpu/physical0.sh "$V" -m dyaplex train-tower --config face-pilot --device cuda \
    --prepared "$P" --tokens "$T" --speech-cache "$C" --out "$R/tower-real-cached" \
    --micro-batch 1 --batch-size 1 --iterations "$I" --val-every 1 --val-windows 4 --ckpt-every 1 --seed 0
done
"$V" -m dyaplex infer --config face-pilot --device cpu --prepared "$P" --tokens "$T" \
  --codecs runs/dyaplex-laptop/codecs --speech-cache "$C" --tower "$R/tower-real-cached/best.pt" \
  --pair V00_S0062_I00000462 --agent V00_S0062_I00000462_P0093 --start-s 20 --seconds 5 \
  --no-video --out "$R/cached-real-heldout-clip"
```

For the fixture repeat, use `face-fixture`, `P="$R/cohort"`, `--max-gib .10`, and fresh output directories. Use `--iterations 3` for the matched online control and stop the cached training at step 2 before resuming to step 3. For the frozen-suite run use `scripts/vera_face_suite.py --path dyaplex --speech-cache "$C"` with the corresponding checkpoint and configuration. The actual generated-speech protocol still loads PersonaPlex at runtime.

### Shared directional gaze and neck cues

Both device and replay adapters can accept an optional `--gaze-cues` track. A cue gives yaw and pitch in radians in the Samhita base frame, where +X is forward, +Y is left and +Z is up. Source and arrival are session-relative seconds. The controller uses a cue only after its recorded arrival and while its source is at most 200 ms old. Late and invalid observations yield smooth recovery to simulator neutral. It uses a 150 ms smoother, shares 45% of the requested direction with available neck axes when eyes can move, and solves the remaining direction in the commanded head frame. The common actuator boundary applies the profile-specific position and slew limits. Both eyes receive the same angular sight direction. The cue format carries direction and validity. A physical source would require calibrated camera-to-base geometry.

The controller takes ownership of neck and eye joints only in explicit cue mode. It preserves A2F and DyaPlex articulation, expressions and eyelids. The DyaPlex codec remains a jaw and FAU representation. Its gaze and neck movement in these tests came from the separate controller. The A2F audio cancellation path clears stale articulation while the valid partner direction remains active, which was verified through both replay and PortAudio interruptions. The simulator computes each eye axis from the measured MuJoCo eye center and pupil position at the end of each control interval.

The same scripted cue track includes left, right, up and down directions, a 70 ms delivery delay, a missing-input period, a stale arrival and an explicit invalid cue. The A2F CPU scripted replay measured 0.229° p95 settled angular error, compared with 31.46° in the matched A2F run without a directional target. Non-gaze actuator commands were identical. The A2F PortAudio device run measured 0.223° p95, with zero face misses across 342 speaking frames and zero command ticks over 5 ms late. Independent Pulse capture matched all 212,800 samples. The valid cues stayed active during both interruption ticks. Across all four capability profiles at 20 and 60 Hz, the simulator's p95 settled error was 0.088°–0.525° and fixed channels received zero commands. Settled measurements begin after the same valid direction has persisted for 0.75 s. These are scripted targets for testing geometry and timestamps, with no ground-truth conversational gaze labels.

Both paths also exercised the cues alongside the same six frozen recorded roles. Across roles, each path's settled angular error p95 was 0.229°–0.230°. The non-gaze commands matched exactly on the DyaPlex fixture and within 1.57 × 10⁻¹⁴ native units on the released A2F graph. Each matched pair used identical full stereo playback, and each arm had zero actuator position and velocity violations. The per-role fields are in `gaze-matched-heldout.json`, `paired-a2f-gaze.json`, and `paired-dya-gaze.json`. The 4.45 s `a2f-gaze-demo/synchronized.mp4` shows dropout recovery and a look to each side during the scripted interruptions on the released A2F graph. FFprobe verified matching audio and video durations.

The cue fixture, detailed direction errors, optics vectors and actuator trajectories are in `gaze-cue-scenario.json`, `gaze-a2f-cancel-audit.json`, `gaze-a2f-device-audit.json`, `gaze-profile-audit.json`, and the corresponding replay and device run folders. `access-gaze-controls.log` records the latest HTTP 401 responses for the pinned PersonaPlex and A2E models.

```sh
source scripts/vera_face_env.sh
R=runs/vera-face-20261202-jlian2
CPU=.venv-a2f-cpu/bin/python
G="$R/gaze-cue-scenario.json"
"$CPU" nvidia-audio2face-audio2emotion/duplex.py "$R/diagnostic-own.wav" "$R/diagnostic-partner.wav" \
  --hold 1.25 --cancel 2.85 --cancel 4.5 --dialogue 0:happy,5.75:sad \
  --gaze-cues "$G" --out "$R/a2f-cancel-gaze-repeat"
"$CPU" scripts/vera_gaze_audit.py --cues "$G" --run "$R/a2f-cancel-gaze-repeat" \
  --baseline "$R/a2f-cancel-intent-cpu" --out "$R/a2f-cancel-gaze-repeat-audit.json"
VERA_VIRTUAL_GAZE_CUES="$G" bash scripts/vera_portaudio_virtual.sh "$R/diagnostic-own.wav" \
  "$R/diagnostic-partner.wav" "$R/portaudio-gaze-repeat"
```

Use the same flag with `scripts/vera_face_suite.py --path a2f` or `--path dyaplex`. For incremental DyaPlex, deliver directions on the recorded session clock through `dyaplex.live_face --gaze-cues` after a real motion checkpoint and the licensed voice and model assets are available.

### A2F seeded noise prefetch and playback hold

The released diffusion graph takes a seeded `float32` noise tensor of shape `[1, 3, 60, 88831]`. The 0.90 s CUDA profile measured median inline noise generation of 173.3 ms, neural inference of 21.8 ms and retargeting of 16.9 ms. `--prefetch-noise` keeps one 61 MiB future noise tensor on the face worker. It publishes finished face targets before filling that buffer. Noise depends on the session seed and window order. The model, audio window, postprocess and RNG sequence are preserved, and cancellation or reset clears the buffer with the epoch. The CPU parity experiment produced exactly the same targets on 225 frames without resets and 165 frames across two resets. The paced worker test verifies that preparation of future noise cannot block publication of a completed window.

| Released A2F run | Hold | Speaking-frame misses | Command ticks over 5 ms late | Median window compute |
| --- | ---: | ---: | ---: | ---: |
| 16 s CUDA with inline noise | 0.90 s | 20 / 597 | 0 | 212.0 ms |
| Same 16 s CUDA clip with prefetch | 0.90 s | 0 / 597 | 0 | 59.1 ms |
| 96 s CUDA with prefetch | 0.80 s | 0 / 3,153 | 0 | 48.2 ms |
| 96 s CPU with prefetch | 1.10 s | 0 / 3,153 | 0 | 258.4 ms |
| CUDA interruption diagnostic with prefetch | 0.80 s | 0 / 318 | 0 | 46.7 ms |
| CPU virtual PortAudio interruption diagnostic with prefetch | 1.10 s | 0 / 354 | 0 | See device metrics |

The new CUDA and CPU paced replays each saved 150 ms of scheduled playback hold against that provider's earlier timed setting on identical 96-second input. Each matched all 1,536,000 source-relative PCM samples per channel. The CUDA comparison's maximum active commanded jaw difference was 0.0050° and maximum realized lip-aperture difference was 0.0011 mm. The corresponding CPU maxima were 2.5 × 10⁻¹²° and 0.00034 mm. Command emission p99 after scheduled playback was 1.17 ms CUDA and 1.09 ms CPU. Minimum speaking-face lead was 29.1 ms CUDA and 114.6 ms CPU. Peak physical GPU memory was 2,429 MiB and temperature was 55 °C. Sustained peak RSS was 1,288 MiB CUDA and 2,555 MiB CPU. The sampled face-job queue high-water reached 5 CUDA and 10 CPU in the sustained runs, and 14 CPU in the device run, out of 32 slots. A short 1.10 s CPU paced trial had one command tick exceed 5 ms and no face misses.

The CUDA interruption diagnostic dropped 30 queued audio blocks across two interruptions. The middle epoch cleared the old dialogue controls, and the final epoch applied the replacement cue. The separately simulated jaw first reached 0.1° from neutral within 67 ms and 17 ms after the respective cancellations. The CPU virtual device run had zero face misses by estimated DAC time, and its output monitor matched all 209,600 PCM samples exactly. Its observed output timing still comes from the software backend. The model's structural lookahead remains. All of these timing tests use recorded inputs and A2E off. The first prefetched GPU launch was rejected by the existing GPU 0 headroom guard at 21% utilization and was successfully repeated after the device went idle.

The comparison plot and traces are `a2f-noise-lead-final.png`, `a2f-noise-cuda-sustained-compare.json`, `a2f-noise-cpu-sustained-compare.json`, and `a2f-noise-prefetch-080-cancel-audit.json`. Each run retains the applied robot and partner audio, command and ready times, and independently realized rig motion. `a2f-prefetch-080-demo/synchronized.mp4` shows interruption and recovery at the new CUDA hold. FFprobe verified 86 frames and matching 4.30 s audio and video durations. `gpu-a2f-noise-sustained.csv` captures physical GPU resource samples. `access-a2f-timing.log` records the latest HTTP 401 rechecks for PersonaPlex and A2E.

```sh
source scripts/vera_face_env.sh
R=runs/vera-face-20261202-jlian2
N=nvidia-audio2face-audio2emotion
source scripts/gpu/a2f-libs.sh
bash scripts/gpu/physical0.sh /usr/bin/time -v timeout 145 taskset -c 8-15 \
  .venv-a2f-cuda/bin/python "$N/duplex.py" "$R/sustained-own.wav" "$R/sustained-partner.wav" \
  --paced --provider cuda --hold .80 --warm-start --prefetch-noise --out "$R/a2f-prefetch-cuda-repeat"
taskset -c 0-7 .venv-a2f-cpu/bin/python "$N/duplex.py" "$R/sustained-own.wav" "$R/sustained-partner.wav" \
  --paced --provider cpu --hold 1.10 --warm-start --prefetch-noise --out "$R/a2f-prefetch-cpu-repeat"
.venv-a2f-cpu/bin/python scripts/vera_a2f_timing_compare.py --reference "$R/a2f-sustained-cuda-warm" \
  --candidate "$R/a2f-prefetch-cuda-repeat" --out "$R/a2f-prefetch-cuda-repeat-comparison.json"
VERA_VIRTUAL_HOLD=1.10 VERA_VIRTUAL_PREFETCH_NOISE=1 bash scripts/vera_portaudio_virtual.sh \
  "$R/diagnostic-own.wav" "$R/diagnostic-partner.wav" "$R/portaudio-prefetch-repeat"
```

### Expanded DyaPlex train and validation cohort

The expanded portable view is `cohort-expanded/`, with the original suite and test windows preserved. It includes six additional official train pairs and two additional official dev pairs. The selection uses only archived naturalistic pairs with valid face-codec and audio flags, public participant IDs distinct within the vendor, and distinct source sessions. New selections also avoid the original prompt IDs. The planner ranks gain across the four joint-face-valid VAD phases per square root of the audio size. Each new pair has a 100 MiB raw-audio allowance so training clips cannot consume the validation budget. Re-running the planner generated the same selection. Shared prompts in the original suite are distinct sessions with separate audio checksums. Identity beyond the public identifiers remains unverified.

| Split | Pairs before → after | Pair-minutes before → after | Joint-valid overlap before → after | Fully face-valid training-window candidates before → after |
| --- | ---: | ---: | ---: | ---: |
| Train | 2 → 8 | 8.17 → 32.50 | 10.96 → 114.96 s | 8,225 → 33,191 |
| Validation | 1 → 3 | 4.47 → 12.47 | 8.16 → 17.60 s | 4,686 → 12,857 |
| Test | 3 → 3 | 7.40 → 7.40 | Same archive coverage | 7,594 → 7,594 |

Counts describe archived FAU validity and metadata VAD. Window candidates use a 64-token speech chunk and a 20-token motion window, with both role orders retained. The three original frozen test windows and their memberships are unchanged. `pilot-expanded-readiness.json` records all four phase counts and the nonempty-target window counts. It also contains projected BF16 cache limits. Estimated payload is 4.12 GiB for train and validation or 4.79 GiB including the six test roles, plus about 20 MiB of chunk metadata. Run the exact cache plan after canonical Mimi streams are built. The original smaller cohort remains the measured low-cost first-step pilot.

The official endpoint metadata check bounded 16 new WAVs to 744,960,928 bytes. One pair was downloaded and audited before the rest. All 28 final recordings matched the 25 Hz archive duration exactly after 16 kHz mono PCM conversion. Their PCM hashes were distinct, all archived 10 s voice windows were within the corresponding clips, and the audit found zero out-of-range word onsets or VAD intervals. A fresh FFmpeg resample independently reproduced the local mono files. The representative S0112 plot shows 12 seconds of RMS, VAD and archived JawDrop on the same source clock. Median RMS in that pair's annotated speech was −49.85 and −52.03 dBFS. Original gain and timing are preserved in the portable audio; the figure is a waveform and face-proxy check. No videos were acquired for the expansion. Attribution and downstream use conditions are in the Seamless release terms below.

The original frozen FAU codec and its training normalization produced valid face-v1 tokens for all 28 recordings. The 12 original token files were identical. The real-input view has no speech cache. Its sibling `cohort-expanded-fixture/` contains the explicitly labeled stand-in streams. That fixture loaded 16 train and 6 validation roles and used 960 fixed validation targets per check. It restored the step-4 optimizer and ran step 5. This is a loader and checkpoint exercise with random speech weights. `access-coverage-expansion.log` records HTTP 401 for released PersonaPlex and A2E.

The exact IDs and coverage are in `pilot-expanded-selection.json`. The official file sizes and response metadata are in `pilot-expanded-audio-plan.json`. WAV and PCM hashes, word/VAD counts, and duration checks are in `pilot-expanded-audio-resample-audit.json`. The synchronized training sample is `expanded-pair-sync.png` with timestamps in `expanded-pair-sync.json`.

```sh
source scripts/vera_face_env.sh
R=runs/vera-face-20261202-jlian2
P=data/dyaplex-laptop/prepared
A=data/seamless-motion/vera-face-20261202
F=examples/vera-face-suite-jlian2.json
V=.venv-gpu/bin/python
CPU=.venv-a2f-cpu/bin/python
S="$R/expanded-selection-repeat.json"
PLAN="$R/expanded-audio-plan-repeat.json"
"$V" scripts/vera_expand_face_cohort.py --prepared "$P" --frozen-suite "$F" \
  --official-filelist "$A/official-filelist.csv" --add-train 6 --add-val 2 --out "$S"
"$CPU" scripts/acquire_vera_face.py audio --suite "$S" --audio-root "$A" --audio-plan "$PLAN" \
  --audio-probe-only --audio-workers 3
"$CPU" scripts/acquire_vera_face.py audio --suite "$S" --audio-root "$A" --audio-plan "$PLAN" --audio-workers 3
"$CPU" scripts/vera_audit_face_audio.py --prepared "$P" --suite "$S" --frozen-suite "$F" \
  --audio-root "$A" --audio-plan "$PLAN" --out "$R/expanded-audit-repeat.json" --cohort-out "$R/expanded-cohort-repeat"
"$V" -m dyaplex tokenize --prepared "$R/expanded-cohort-repeat" --codecs runs/dyaplex-laptop/codecs \
  --out "$R/expanded-tokens-repeat" --face-only --device cpu
```

Use the stream and pre-session voice commands below to build the released-model inputs. Then use the cache or online face-pilot commands with `P="$R/cohort-expanded-presession"` and `T="$R/face-tokens-expanded"`. Use `--max-gib 5.1 --plan-only` to check storage for the full three-split estimate before capture. Keep the expanded fixture checkpoint for testing and select a separate real checkpoint after validation.

### Blinded A2F review packet

The reviewer packet compares released A2F v3.0 Claire on CPU with A2E off, the loudness-driven jaw, and the static neutral face. It contains 18 five-second MP4s from both role orders in each of the three frozen test conversations. Each three-condition set shares the same stereo recording and presentation clock. The planner selects the excerpt using audio phase alone. Two roles are overlap-heavy, with 98 and 85 of 100 ticks in overlap. The reviewer instructions allow blank scores when an excerpt contains too little evidence.

Every clip uses the stored, independently simulated Samhita joint positions, sampled at 20 Hz from the 60 Hz simulation trace. The render uses a fixed front camera and CPU Mesa EGL, with shadows and reflections disabled across all clips. Verification checks the 100-frame video and five-second stereo track in each file and requires exact agreement of decoded AAC audio within each matched set. The timestamps and condition key are in `blind-a2f-review/organizer/plan.json`. Keep that organizer directory private. `blind-a2f-review-packet.tar.gz` contains only the `review/` directory with opaque clip names, three counterbalanced rating sheets and dataset attribution. Share it only with authorized noncommercial research reviewers.

The sheet covers lip sync, expressivity, naturalness, appropriateness and visible turn motion timing. The last item concerns the visible reaction in the clip. Playback and system latency are measured separately in the paced replay. Scoring pairs A2F and baseline ratings from the same reviewer and role, then averages by conversation. Missing ratings produce unavailable results. No human scores have been collected. The packet contains the verified A2F comparison. The pinned PersonaPlex and A2E weight URLs returned HTTP 401 on the final check, recorded in `access-blind-review-final.log`.

```sh
source scripts/vera_face_env.sh
R=runs/vera-face-20261202-jlian2
D="$R/blind-a2f-review-repeat"
CPU=.venv-a2f-cpu/bin/python
"$CPU" scripts/vera_blind_review.py plan --run "$R" --suite examples/vera-face-suite-jlian2.json \
  --packet "$D" --seed 20261202
export MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=2
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
timeout 480 taskset -c 0-11 "$CPU" scripts/vera_blind_review.py build --packet "$D" --workers 3 --first-roles 1
timeout 480 taskset -c 0-11 "$CPU" scripts/vera_blind_review.py build --packet "$D" --workers 3
tar --sort=name --owner=0 --group=0 --numeric-owner -C "$D" -czf "$R/blind-a2f-review-packet-repeat.tar.gz" review
"$CPU" scripts/vera_blind_review.py score --packet "$D" --response "$D/review/rating-sheet-A.csv" \
  --out "$R/blind-a2f-review-unrated-repeat.json"
```

Repeat `--response` with each completed reviewer sheet to score actual ratings. The build reuses verified draft media after a partial render and preserves any existing finished reviewer directory. The first three clips took 40.47 s and the resumed build took 202.20 s using three CPU render workers. `blind-a2f-review-first.log` and `blind-a2f-review-build.log` contain the command and resource measurements. All 53 tests passed. `blind-a2f-review-tests.log` includes the scorer regression test using synthetic scores. `blind-a2f-review-verification.json` records the final packet audit and `blind-a2f-review-unrated-check.json` records the blank-sheet check.

### Incremental DyaPlex playback interruption

`dyaplex.live_face` accepts `--cancel SECONDS` and `--resume SECONDS` on the 80 ms input-block completion grid. A cancellation closes the current playback epoch when that event arrives. It clips the block in progress and drops queued PCM and paired face targets from the old epoch. A resume releases only newly generated blocks after PersonaPlex's token delay. A cancel and resume may share a tick. The motion tower and speech engine continue processing incoming partner input through the pause. This preserves admitted observations and conversation state. Playback gating leaves the speech model's internal generation history intact. The entry point is a paced file replay with scheduled playback timestamps. A device caller would need to apply epoch invalidation at its callback boundary.

The CPU integration run `native-interruption-pcm-v2/` used held-out partner audio and the matching delayed FAU face observations. Frozen random upstream speech modules and a fixture tower drove the transferred face codec. The four seconds of input exercised two consecutive cancellations at 1.20 s and 1.28 s, a resume at 1.60 s, and cancellation with immediate resume at 2.80 s. All three cancellation ticks admitted a valid partner observation. Against the same run without cancellation, generated motion codes and partner admission were identical, and every surviving output's PCM and face targets matched exactly. Seven decoded pairs were blocked and 43 were scheduled for playback. The independent scheduled-media audit verified silence outside playback intervals and no audio before readiness or after the respective cutoff. The queued-block regression separately exercised a queued old block that finished computation before cancellation but must never be played.

The measured jaw settled within 0.1° of neutral at 200, 120 and 100 ms after the three cancellations. The first two share the same settling trace. Peak commanded and realized jaw rotation were 12.27° and 9.41°, respectively. All 85 commands passed the rig position and velocity limits. Motion source alignment is in `control.npz` under `playback_block_tick`. The independent 20 Hz interval-end states are in `simulation.npz`. Audio and detailed epochs are in `duplex.wav` and `events.json`. These results characterize the fixture playback contract. The real dialogue response, natural interruption behavior and actual DAC timing require released PersonaPlex weights and a returned-audio device run.

```sh
source scripts/vera_face_env.sh
R=runs/vera-face-20261202-jlian2
F=V00_S0062_I00000462_P0092
W=data/seamless-motion/vera-face-20261202/$F/audio-16k.wav
C=runs/dyaplex-laptop/codecs
D="$R/native-interruption-repeat"
V=.venv-gpu/bin/python
CPU=.venv-a2f-cpu/bin/python
timeout 120 taskset -c 0-7 "$V" scripts/vera_dyaplex_native_fixture.py --prepared "$R/cohort" \
  --codec "$C" --tower "$R/tower-fixture-v2/best.pt" --partner "$W" --partner-fid "$F" \
  --partner-tokens "$R/face-tokens" --interruption-replay --out "$D"
"$CPU" "$R/native-interruption-audit.py" "$D" audit-simulator.json
export MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=2
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
timeout 120 taskset -c 8-15 "$CPU" scripts/render_vera_face.py "$D" --seconds 4.25 --size 256 \
  --no-shadows --no-reflections --out "$D/demo"
```

Add `--cancel 1.20 --cancel 1.28 --resume 1.60 --cancel 2.80 --resume 2.80` to the earlier observed-partner invocation after real assets and a pilot checkpoint are available. `native-interruption-tests.log` records the 54 shared tests, including a partial playing block and a fully queued block invalidated by cancellation. `native-interruption-nvidia-tests.log` records 15 NVIDIA regression tests. `native-interruption-pcm-v2-demo/replay.mp4` has 85 frames and matched 4.25 s audio and video tracks. `native-interruption-media-verification.json` also covers the existing 60 Hz A2F trace. The pinned PersonaPlex and A2E weight URLs still returned HTTP 401 in `access-native-interruption.log`.

### Playback echo and partner activity in the NVIDIA path

The released Claire CPU graph ran a matched 12-second scripted replay at a 1.10 s hold with seeded noise prefetch, A2E off, and two interruptions. All four final arms had identical 209,600-sample digital playback and used the same command clock. The stimulus added playback echo only to the partner channel, with gain 0.28 after 43.50 ms and gain −0.11 after 67.25 ms. At each replay tick the partner block covers the preceding 50 ms capture interval. The echo uses playback samples from before the end of that interval.

| Partner microphone input | Phase differences from the clean VAD reference | Echo reduction | Missing speaking face frames | Commands over 5 ms late |
| --- | ---: | ---: | ---: | ---: |
| Clean reference | 0 / 262 | — | 0 / 294 | 0 |
| Synthetic echo, correction off | 60 / 262 | — | 0 / 294 | 0 |
| Synthetic echo, matched calibration | 0 / 262 | 26.27 dB | 0 / 294 | 0 |
| Synthetic echo, delays offset by five samples and gains reduced by 10% | 60 / 262 | 1.12 dB | 0 / 294 | 0 |

With correction off, echo changed 51 speaking blocks to overlap and nine silence blocks to listening. Digital jaw commands matched the clean reference exactly in all three echo arms. On 441 frames after 200 ms of continuous nonplayback, articulation commands were zero and the realized jaw stayed within 0.00042°. This included 270 listening and 168 silence frames. The quiet digital-noise window contributed 60 presentation frames with zero jaw command in each arm. The matched correction reproduced the clean head commands and realized lip aperture. Raw echo changed a commanded head angle by up to 13.33° and changed the realized lip aperture by up to 0.023 mm. Phase agreement is with the clean replay's VAD output. Human-labeled phase accuracy was unavailable.

The new optional `--echo-calibration` reads a small JSON with `sample_rate` and positive integer `delay_samples` and signed `gain` entries in `echo_taps`. It uses previously selected playback blocks, a bounded history, and time-aligned capture. Missing reference coverage and unreliable device timestamps preserve the raw partner block. A correction that would increase microphone block energy is bypassed. Corrected samples feed partner VAD and the optional speech engine. The digital A2F input stays independent. `playback.wav` retains the raw capture and `partner-processed.wav` retains the filtered partner samples. This fixed filter depends on a measured playback-to-microphone transfer function and clock alignment. Leave it off on uncalibrated equipment. The mismatch arm demonstrates sensitivity well below a millisecond.

The private PortAudio regression used a zero-gain calibration on separate virtual input and output devices. All 209,600 PCM samples matched an independent output monitor, and the raw and processed partner tracks were identical. The backend estimated capture completion after callback arrival for 220 blocks, which bypassed correction. The regression had zero speaking face misses and zero commands over 5 ms late. The virtual run verifies routing and fallback. Physical microphone echo and acoustic calibration remain open.

```sh
source scripts/vera_face_env.sh
R=runs/vera-face-20261202-jlian2
CPU=.venv-a2f-cpu/bin/python
N=nvidia-audio2face-audio2emotion
S="$R/a2f-echo-repeat-stimulus"
COMMON=(--provider cpu --paced --hold 1.10 --warm-start --prefetch-noise --cancel 2.85 --cancel 4.50 \
  --dialogue 0:happy,5.3:sad)
timeout 75 taskset -c 0-7 "$CPU" "$N/duplex.py" "$R/diagnostic-own.wav" "$R/diagnostic-partner.wav" \
  "${COMMON[@]}" --out "$R/a2f-echo-repeat-clean"
"$CPU" scripts/vera_echo_replay.py inject --reference "$R/a2f-echo-repeat-clean" \
  --partner "$R/diagnostic-partner.wav" --out "$S"
for ARM in raw matched mismatched; do
  EXTRA=()
  if [[ "$ARM" == matched ]]; then EXTRA=(--echo-calibration "$S/stimulus.json"); fi
  if [[ "$ARM" == mismatched ]]; then EXTRA=(--echo-calibration "$R/echo-calibration-mismatch.json"); fi
  OUT="$R/a2f-echo-repeat-$ARM"
  timeout 75 taskset -c 0-7 "$CPU" "$N/duplex.py" "$R/diagnostic-own.wav" "$S/partner-with-echo.wav" \
    "${COMMON[@]}" "${EXTRA[@]}" --out "$OUT"
  "$CPU" scripts/vera_echo_replay.py audit --reference "$R/a2f-echo-repeat-clean" \
    --test "$OUT" --stimulus "$S" --out "$OUT/audit.json"
done
VERA_VIRTUAL_HOLD=1.10 VERA_VIRTUAL_PREFETCH_NOISE=1 VERA_VIRTUAL_ECHO_CALIBRATION="$R/echo-device-zero-calibration.json" \
  bash scripts/vera_portaudio_virtual.sh "$R/diagnostic-own.wav" "$R/diagnostic-partner.wav" "$R/portaudio-echo-repeat"
```

The final arms are `a2f-echo-clean/`, `a2f-echo-causal-raw/`, `a2f-echo-guarded-matched/` and `a2f-echo-guarded-mismatched/`. `a2f-echo-study.png` plots the phase and jaw traces. `a2f-echo-io-verification.json` gives the virtual output and noise checks. Earlier exploratory runs are preserved in `a2f-echo-mixed/` and `a2f-echo-causal-{corrected,mismatched}/`. The final NVIDIA test log has 16 passes. `access-a2f-echo.log` records HTTP 401 for the pinned PersonaPlex and A2E weights.

### Native DyaPlex through PortAudio

`python -m dyaplex.live_face` accepts separate `--input-device` and `--output-device` arguments. The device path admits one native 24 kHz, 80 ms input block at a time. Each callback selects a single queued object containing the robot PCM and its two decoded motion frames. The face controller uses that selected object on the 20 Hz Samhita clock. Cancellation retires queued pairs before callback selection. Resume admits new pairs after speech token delay. The device keeps an explicit silent drain for the backend's final buffers. Missing pairs yield zero PCM and a slew-limited return toward neutral. The reusable bounded playback mailbox also serves the NVIDIA path. Live partner face tokens are absent in this device entry point. Timestamped directional cues remain optional.

The short and extended CPU tests took input from a private PulseAudio source playing the recorded Seamless stimulus and independently monitored the robot output sink. The upstream speech modules and motion tower used random fixture weights, with the transferred face codec and the actual simulation rig. The fixture exercised consecutive cancellations at callback indices 18 and 19, then cancel and resume at index 49. Both runs used a four-block hold (320 ms), one speech-token delay (80 ms), and six silent drain blocks. Estimated device latencies were 160 ms input and 240 ms output. The original two-block attempt `portaudio-dyaplex-native/` had 13 rejected pairs and output-monitor correlation of 0.9434. The run preserved all traces and failed the independent monitor criterion.

| Device fixture | Input | PCM blocks paired with face | Late inference pairs | Commands over 5 ms late | Input-to-estimated DAC p50 / p95 | Estimated audio-to-first-face-command p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `portaudio-dyaplex-native-v2` | 6.4 s | 65 | 0 | 0 | 633 / 633 ms | 21.8 / 41.8 ms |
| `portaudio-dyaplex-native-sustained` | 18.4 s | 215 | 0 | 0 | 631 / 631 ms | 21.2 / 41.2 ms |

All played pairs received at least one bounded actuator sample. In each run the callback invalidated one ready pair at an interruption. Both traces had zero position or velocity violations. The longer run measured 70.8 ms median and 73.8 ms p95 model compute, about 830 MiB peak RSS, 17.22° maximum commanded jaw angle, and 15.04° maximum realized jaw angle. The captured partner waveform correlated 0.99995 with the aligned source. Over the full 462,720-sample playback trace the independent monitor had 0.99792 correlation, with 437,727 samples within one PCM LSB. The remaining errors include a contiguous 2,952-sample discrepancy. Timing values use the software backend's DAC estimates. The demo uses PCM selected by the callbacks and the corresponding simulated commands. Exact acoustic playback, physical microphone timing, and natural released-model conversation remain open.

```sh
source scripts/vera_face_env.sh
R=runs/vera-face-20261202-jlian2
C=runs/dyaplex-laptop/codecs
CPU=.venv-a2f-cpu/bin/python
D="$R/portaudio-dyaplex-repeat"
VERA_DYAPLEX_PORTAUDIO_SECONDS=18.4 timeout 105 taskset -c 0-7 bash scripts/vera_portaudio_virtual.sh \
  --dyaplex-fixture "$R/sustained-partner.wav" "$D" "$R/cohort" "$C" "$R/tower-fixture-v2/best.pt"
"$CPU" "$R/audit-dyaplex-device.py" "$D" "$R/sustained-partner.wav"
export MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=2
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
"$CPU" scripts/render_vera_face.py "$D/device" --seconds 4.8 --size 256 --no-shadows --no-reflections \
  --out "$D/demo"
```

For released inference, set the approved device names and voice asset, then run after licensed acquisition and pilot validation.

```sh
HF_HUB_OFFLINE=1 bash scripts/gpu/physical0.sh .venv-gpu/bin/python -m dyaplex.live_face \
  --input-device "$VERA_INPUT_DEVICE" --output-device "$VERA_OUTPUT_DEVICE" \
  --voice "$VERA_APPROVED_VOICE_WAV" --tower "$R/real-pilot/best.pt" --prepared "$R/cohort-expanded-presession" \
  --codecs "$C" --seconds 8 --device-hold-blocks 4 --device-latency .18 \
  --cancel 1.52 --cancel 1.60 --resume 1.92 --cancel 4.00 --resume 4.00 --out "$R/real-native-device"
```

The runtime environment adds `sounddevice==0.5.0` to the DyaPlex venv and uses host PortAudio 19.6.0. The private device regression used the existing PulseAudio 15.99.1 server and CLI binaries. `device-dya-all-tests.log` records 54 shared passes. `device-dya-nvidia-tests.log` records 16 NVIDIA passes. A fresh run of the released A2F CPU path through the shared mailbox matched all 209,600 samples at its independent virtual output monitor. See `portaudio-a2f-shared-slots-regression/monitor-verification.json`. `portaudio-dyaplex-native-demo/replay.mp4` has 96 frames and matched 4.80 s audio and video streams. `access-dya-device.log` records HTTP 401 for the real PersonaPlex and A2E releases.

### Audio2Face animation cues on the playback clock

The previous duplex worker broadcast its most recent emotion vector across every frame from the completed model window. In the matched Claire CPU replay, a cue scheduled for frame 198 changed commands starting at frame 171, 450 ms before the audio it was intended for. A separate probe of the released graph stepped the joy input at frame 132. Raw geometry first changed at frame 132 and was identical before that frame. The duplex worker now supplies one animation vector per requested output frame. `StreamingFace` queues these alongside their audio, clips only padding indices, discards old entries after each window, and clears the track on cancellation. The `animation_controls` trace records effective run lengths and offsets on the playback clock. The older static `set_emotion` interface still supports its original direct streaming callers.

The fixed replay changed no commands or realized lip aperture before frame 198. The neutral regression matched all control and simulation samples exactly. Compared with the paired neutral arm, the aligned dialogue cues moved a commanded mouth corner by up to 2.32 mm and a brow by up to 1.52 mm. The p95 realized lip aperture difference was 0.158 mm in speaking and 0.084 mm in overlap. These deltas describe the change from matched neutral. Human-reference articulation accuracy was unavailable for this stimulus. The rig reported no position or velocity violations. The official Claire sample also matched offline and incremental static targets exactly across all 761 frames.

Two paced CPU trials used a 1.10 s hold with two cancellations. The first ran alongside other CPU workloads and had 1 missing face frame out of 294 speaking frames. The isolated repeat had 0 missing speaking frames. Both had 0 commands over 5 ms late and rejected 38 queued robot-audio blocks. The replacement sadness cue first applied at frame 402 on the final epoch, which held zero stale joy frames. The automated worker test also rejects completed A2E values from a retired epoch. The model runs in this section use dialogue animation cues and A2E off. `access-a2f-affect-clock.log` records HTTP 401 for the pinned A2E graph and all three required PersonaPlex files.

The updated sustained CPU replay used 96 seconds of source input and six timestamped dialogue cues. Its stereo playback and VAD phases matched the earlier neutral A2F timing run exactly. The 1.10 s hold delivered all 3,153 speaking-face frames. None of 5,826 commands exceeded 5 ms lateness. Command lateness p99 was 1.15 ms, minimum speaking-face lead was 120.23 ms, median window compute was 260.4 ms, and peak host RSS was 2,456 MiB. `a2f-affect-sustained-check.json` preserves this measured mode and `a2f-affect-aligned-sustained/` has the traces.

```sh
source scripts/vera_face_env.sh
R=runs/vera-face-20261202-jlian2
CPU=.venv-a2f-cpu/bin/python
N=nvidia-audio2face-audio2emotion
timeout 75 taskset -c 0-7 "$CPU" "$N/duplex.py" "$R/diagnostic-own.wav" "$R/diagnostic-partner.wav" \
  --provider cpu --hold 1.10 --warm-start --seconds 9 --dialogue 2.2:happy,3.5:neutral,5.0:sad,7.0:neutral \
  --out "$R/a2f-affect-repeat"
timeout 75 taskset -c 0-7 "$CPU" "$N/duplex.py" "$R/diagnostic-own.wav" "$R/diagnostic-partner.wav" \
  --provider cpu --hold 1.10 --warm-start --seconds 9 --out "$R/a2f-affect-repeat-neutral"
timeout 75 taskset -c 0-7 "$CPU" "$N/duplex.py" "$R/diagnostic-own.wav" "$R/diagnostic-partner.wav" \
  --provider cpu --paced --hold 1.10 --warm-start --prefetch-noise --cancel 2.85 --cancel 4.50 \
  --dialogue 0:happy,5.6:sad,7.25:neutral --out "$R/a2f-affect-repeat-paced"
"$CPU" scripts/vera_affect_clock_audit.py --neutral "$R/a2f-affect-timing-neutral" \
  --legacy "$R/a2f-affect-timing-legacy" --aligned "$R/a2f-affect-repeat" \
  --neutral-regression "$R/a2f-affect-repeat-neutral" --paced-reset "$R/a2f-affect-repeat-paced" \
  --out "$R/a2f-affect-repeat-audit.json"
timeout 145 taskset -c 0-7 "$CPU" "$N/duplex.py" "$R/sustained-own.wav" "$R/sustained-partner.wav" \
  --provider cpu --paced --hold 1.10 --warm-start --prefetch-noise \
  --dialogue 5:happy,11:neutral,34:sad,40:neutral,65:happy,75:neutral --out "$R/a2f-affect-repeat-sustained"
PYTHONPATH="$PWD/$N" "$CPU" "$R/probe-a2f-affect-graph.py" "$R/diagnostic-own.wav" "$R/affect-probe-repeat.json"
```

The pre-fix arms were recorded before editing the worker. Their source snapshot is `source-working-tree-dya-device.tar.gz`, an overlay on the starting commit. `a2f-affect-clock-audit-isolated.json` is the primary comparison. `a2f-affect-clock-audit.json` preserves the first paced run. `a2f-affect-graph-receptive-field.json` holds the separate raw graph comparison. The 4.30 s `a2f-affect-alignment-demo/legacy-left-aligned-right.mp4` shows the old and fixed runs with identical audio. `a2f-affect-clock.png` plots the conditions and simulated lip aperture. All 18 NVIDIA tests passed.

### Held-out lip aperture and peak timing

The comparison reuses the six frozen held-out recordings and their measured Samhita trajectories. The observed reference drives the same rig from each speaker's archived FAU and jaw features. The measurement reconstructs the distance between the upper and lower lip-center landmarks, subtracts the initial neutral distance, and checks it against the saved aperture trace. It compares MuJoCo interval-end samples across arms. This is a projected facial-motion proxy with no phoneme or direct human landmark labels. Each arm retains its original mode. The released Claire A2F arm ran on CPU in paced replay with A2E off. The observed, loudness, and neutral tracks use offline simulation. The paired verifier checks participant and window keys, clocks, and admitted robot PCM, and accounts for the one-block partner capture offset. The earlier A2F aggregate omits a suite digest, so this check also validates its role keys, durations, and per-role model metadata against the frozen manifest.

The initial default development window had under one second of eligible projected activity for one role. The failure is preserved in `lip-validation-readiness.log`. `lip-events-validation-suite.json` fixes six role windows from three official development conversations, using coverage of known voice activity, admitted robot PCM, and valid tracking alone. The detector used the median development aperture span to set 0.333 mm peak prominence, roughly 117 ms spacing, and a 100 ms matching tolerance. `lip-events-calibration.sha256` records the frozen settings. Speaking and overlap scoring requires valid observation, metadata own speech, and admitted robot playback. Matching is one-to-one, within each uninterrupted eligible span. The unchanged held-out windows contribute 2,732 speaking and 952 overlap frames.

| Arm | Speaking peaks matched / predicted / reference | Speaking F1 | Overlap peaks matched / predicted / reference | Overlap F1 | Speaking aperture MAE | Overlap aperture MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Released A2F CPU | 50 / 113 / 83 | 0.510 | 11 / 35 / 22 | 0.386 | 1.080 mm | 0.882 mm |
| Loudness jaw | 0 / 0 / 83 | 0.000 | 0 / 0 / 22 | 0.000 | 0.978 mm | 0.891 mm |
| Static neutral | 0 / 0 / 83 | 0.000 | 0 / 0 / 22 | 0.000 | 0.997 mm | 0.989 mm |

Continuous errors average both roles within each conversation and then average conversations. A2F speaking aperture correlation was 0.358 and overlap correlation was 0.178. The speaking peak F1 range across three conversations was 0.480–0.532. The loudness baseline exercised jaw rotation, but its realized lip-aperture span was 0.277–0.278 mm across all six roles, below the fixed threshold. Its smaller speaking amplitude error accompanies limited lip dynamics. A2F's matched peaks led the projected peaks by 33 ms median in speaking and 17 ms in overlap. These offsets are relative to the projected rig reference, including its mapping and dynamics.

A post-hoc timing control circularly shifted the A2F events within each eligible span, preserving their count and cyclic spacing. Its 512 draws averaged F1 0.447 for speaking and 0.346 for overlap, with central 95% draw ranges 0.378–0.512 and 0.211–0.491. The observed F1 falls within those ranges. This bounds the interpretation of the peak scores with a timing control and three conversation groups. `lip-events-heldout-audit.json` contains role-level scores, uncertainty ranges, peak times, and matching offsets. `lip-events-heldout-example.png` shows six seconds selected using reference peak coverage alone. The DyaPlex fixture was excluded from quality scoring. `access-lip-events.log` records HTTP 401 for the pinned PersonaPlex files and A2E graph.

```sh
source scripts/vera_face_env.sh
R=runs/vera-face-20261202-jlian2
CPU=.venv-a2f-cpu/bin/python
A=data/seamless-motion/vera-face-20261202
V="$R/lip-events-validation-suite-repeat.json"
PYTHONPATH="$PWD" "$CPU" "$R/plan-lip-event-validation.py" "$R/pilot-expanded-selection.json" \
  "$R/cohort-expanded" "$A" "$V"
for ARM in observed-face a2f; do
  "$CPU" scripts/vera_face_suite.py --path "$ARM" --split val --suite "$V" --prepared "$R/cohort-expanded" \
    --audio-root "$A" --hold 1.25 --out "$R/lip-events-validation-repeat-$ARM"
done
K="$R/lip-events-calibration-repeat.json"
"$CPU" scripts/vera_lip_events.py calibrate --suite "$V" --prepared "$R/cohort-expanded" \
  --projected "$R/lip-events-validation-repeat-observed-face" --out "$K"
"$CPU" scripts/vera_lip_events.py score --split val --suite "$V" --prepared "$R/cohort-expanded" \
  --projected "$R/lip-events-validation-repeat-observed-face" --a2f "$R/lip-events-validation-repeat-a2f" \
  --config "$K" --out "$R/lip-events-validation-repeat-audit.json"
"$CPU" scripts/vera_lip_events.py score --suite examples/vera-face-suite-jlian2.json --prepared "$R/cohort" \
  --projected "$R/heldout-observed-projected-v2" --a2f "$R/heldout-cpu-paced" --config "$K" \
  --candidate "Loudness jaw=$R/heldout-loudness" --candidate "Static neutral=$R/heldout-neutral" \
  --out "$R/lip-events-heldout-repeat-audit.json"
```

The stored null calculation and plot use `lip-event-timing-null.py` and `plot-vera-lip-events.py` in the run directory with `PYTHONPATH="$PWD"`. The unit tests verify distinct event endpoints and preserve gaps in valid tracking.

### Samhita mouth travel and a coordinated loudness baseline

The actuator sweep reproduces 95 historical skin-landmark displacement measurements within 0.0049 mm. Full jaw rotation moved the upper and lower lip landmarks by 1.73 and 1.94 mm individually, while their gap changed by 0.318 mm. The 20° jaw-only endpoint changed the gap by 0.277 mm. Full jaw plus the central upper- and lower-lip sliders increased it by 2.189 mm, confirming the historical roughly 2.2 mm figure for that combination. The one-sided corner slider moved its own landmark 1.589 mm. A 20° jaw command with all six lip sliders at the full tested gain increased the gap by 2.958 mm. These values come from Samhita's simulated skin after 0.75 s. They characterize named commands and the measured landmarks. Physical travel and servo calibration remain open.

The new `loudness-lips` evaluator keeps each 50 ms RMS block, the existing gate and −18 dBFS full opening, the 20° jaw endpoint, and the previous jaw arithmetic. It adds six coordinated lip commands from the existing upper- and lower-lip face-action map. One scalar sets their amplitude. It was interpolated on the rig sweep to match the median 1.663 mm aperture span of the three development conversations. The frozen stroke measured 1.6628 mm in a separate simulation. The same calibration is used for development and held-out replays. `loudness-lips-calibration.sha256` records it. An initial implementation changed the jaw by up to 0.000000024 rad through NumPy promotion. The final version preserves the original jaw formula and repeats the two splits with the same frozen settings. `coordinated-loudness-pairing.json` verifies byte-identical stereo PCM and bit-identical commands outside the six lip sliders for all six held-out roles. The final procedural runs had zero position and velocity violations.

| Held-out arm | Speaking peak F1 | Overlap peak F1 | Speaking aperture correlation | Overlap aperture correlation | Speaking aperture MAE | Overlap aperture MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Released A2F CPU | 0.510 | 0.386 | 0.358 | 0.178 | 1.080 mm | 0.882 mm |
| Coordinated loudness | 0.481 | 0.394 | 0.050 | −0.069 | 1.225 mm | 0.992 mm |
| Jaw-only loudness | 0.000 | 0.000 | 0.052 | −0.124 | 0.978 mm | 0.891 mm |

The coordinated baseline produced 150 speaking peaks and 44 overlap peaks, matching 56 and 13 within 100 ms. Its full-window realized aperture span was 2.08–2.68 mm, which includes both positive and negative changes around neutral during motion. In development it reached F1 0.458 in speaking and 0.488 in overlap. The added baseline shows that peak counts and timing by themselves give limited separation between A2F and a simple controller when both can move the lips. Released A2F had higher aperture-trajectory correlation and lower error than the coordinated baseline in both active phases. The reference remains the observed FAU projection on Samhita, with the three conversation groups reported individually. `lip-events-coordinated-heldout-audit-v2.json` is the comparison with the complete baseline set.

```sh
source scripts/vera_face_env.sh
R=runs/vera-face-20261202-jlian2
CPU=.venv-a2f-cpu/bin/python
N=nvidia-audio2face-audio2emotion
A=data/seamless-motion/vera-face-20261202
C="$R/loudness-lips-calibration-repeat.json"
"$CPU" scripts/vera_articulation_calibration.py measure --out "$R/rig-lip-travel-repeat"
"$CPU" scripts/vera_articulation_calibration.py calibrate --travel "$R/rig-lip-travel-repeat/travel.json" \
  --development "$R/lip-events-calibration.json" --out "$C"
PYTHONPATH="$PWD/$N:$PWD" "$CPU" "$R/rig-lip-stroke-audit.py" "$C" "$R/rig-lip-stroke-repeat.json"
"$CPU" scripts/vera_face_suite.py --path loudness-lips --lip-calibration "$C" --split val \
  --suite "$R/lip-events-validation-suite.json" --prepared "$R/cohort-expanded" --audio-root "$A" \
  --hold 1.25 --out "$R/loudness-lips-validation-repeat"
"$CPU" scripts/vera_face_suite.py --path loudness-lips --lip-calibration "$C" \
  --suite examples/vera-face-suite-jlian2.json --prepared "$R/cohort" --audio-root "$A" \
  --hold 1.25 --out "$R/heldout-loudness-lips-repeat"
"$CPU" scripts/vera_lip_events.py score --suite examples/vera-face-suite-jlian2.json --prepared "$R/cohort" \
  --projected "$R/heldout-observed-projected-v2" --a2f "$R/heldout-cpu-paced" --config "$R/lip-events-calibration.json" \
  --candidate "Coordinated loudness=$R/heldout-loudness-lips-repeat" --candidate "Loudness jaw=$R/heldout-loudness" \
  --candidate "Static neutral=$R/heldout-neutral" --out "$R/lip-events-coordinated-heldout-repeat.json"
PYTHONPATH="$PWD" "$CPU" "$R/verify-coordinated-loudness.py" "$R" heldout-loudness-lips-repeat coordinated-repeat-pairing.json
```

`rig-lip-travel/trials.npz` contains the commanded joint vectors, realized trajectories and world landmarks. `rig-mouth-travel.png` plots the settled gap changes. The 4.30 s `loudness-lips-comparison-demo/a2f-left-coordinated-right.mp4` uses identical audio and compares A2F on the left with the coordinated baseline on the right. All 57 shared tests passed. `access-articulation-travel.log` records HTTP 401 for released PersonaPlex and A2E.

### Full-window Audio2Face on six CPU threads

The historical A2F crop test reported substantially lower output agreement when dropping five frames of right context. This pass keeps the released model, full audio window, per-frame affect clock and retarget law. It changes the ORT CPU intra-operation thread count and the scheduled playback hold. The tuning probe used the first 16 seconds of the existing stress replay, the same 1.25 s hold, and the same physical CPU affinity for all arms. That probe includes source material from the longer timing replay. No face-quality setting depends on the probe. ONNX Runtime CPU 1.20.1 used the Intel i9-10980XE, eight physical cores in the affinity mask, and one OpenBLAS thread.

| ORT threads | Median neural window | Maximum observed hold needed | Hold rounded up with 25 ms margin |
| ---: | ---: | ---: | ---: |
| 2 | 325.6 ms | 1135.8 ms | 1.20 s |
| 4 | 238.9 ms | 977.9 ms | 1.05 s |
| 6 | 216.4 ms | 944.6 ms | 1.00 s |
| 8 | 206.0 ms | 973.1 ms | 1.00 s |

The selection favors the shortest predicted hold on the 50 ms grid and then fewer threads. At the common 1.25 s hold, six threads delivered exactly the same actuator commands and realized lip aperture as four threads. All four probe arms had zero missing speaking frames and zero commands over 5 ms late. `a2f-cpu-thread-grid/threads-audit.json` includes per-run tails, queue sizes, host RSS, and measured motion differences. These are timing runs with voice recordings and A2E off.

The 96-second replay at six threads and 1.00 s hold saved 100 ms against the earlier 1.10 s CPU profile on the identical recording. It matched all 1,536,000 source-relative PCM samples per channel. All 3,153 speaking-face frames were ready by their presentation deadlines and no command was more than 5 ms late. Command lateness p99 was 1.24 ms, minimum speaking-face readiness lead was 56.25 ms, and peak host RSS was 2,501 MiB. The maximum active jaw command difference was below 0.000001°, and maximum realized lip-aperture difference was 0.000403 mm. `a2f-cpu-6t-hold100-timing-compare.json` and `a2f-cpu-6t-hold100-timing.png` preserve the paired evidence. The timestamps are scheduled playback for the paced replay.

Comparison with the existing 0.80 s CUDA stress run also matched every source-relative PCM sample. Both runs had zero missing speaking-face frames and zero commands over 5 ms late. The CPU/CUDA max differences were 0.0321° in active jaw commands and 0.00348 mm in realized lip aperture. See `a2f-cpu-6t-vs-cuda-080-sustained.json`. This comparison uses the existing measured CUDA run and the updated CPU run on identical source PCM.

In the six frozen 30-second roles, the six-thread 1.00 s profile also delivered all 6,744 speaking frames by scheduled playback. The matched 1.25 s CPU reference had the same 2,880,000 source-relative PCM samples per channel. The active jaw and mouth commands matched within numerical precision, and the maximum realized lip change was 0.00157 mm. Minimum face lead was 51.23 ms. One of 10,800 source-window commands was 5.13 ms late during robot silence with its face result already ready. `a2f-cpu-6t-hold100-heldout-audit.json` and `a2f-cpu-6t-heldout-late-commands.json` record per-role values and the exception.

The 12-second PortAudio regression used the same 1.00 s hold and six CPU threads on the private virtual devices. The independent output monitor matched all 208,000 PCM samples. All 360 speaking-face frames were ready by the estimated DAC deadlines, and zero commands exceeded 5 ms lateness. Command lateness p99 was 0.826 ms. Median scheduled robot input admission to estimated DAC was 1,016 ms. The controller canceled 15 scheduled blocks across two interruptions and had zero position or slew violations. These device timings use software backend estimates. The run is `portaudio-cpu-6t-hold100/`. All 18 NVIDIA tests passed. `access-a2f-cpu-threads.log` records the remaining released-model HTTP 401 responses.

```sh
source scripts/vera_face_env.sh
R=runs/vera-face-20261202-jlian2
N=nvidia-audio2face-audio2emotion
CPU=.venv-a2f-cpu/bin/python
G="$R/a2f-cpu-thread-grid-repeat"
mkdir "$G"
for T in 4 2 6 8; do
  timeout 65 taskset -c 0-7 "$CPU" "$N/duplex.py" "$R/sustained-own.wav" "$R/sustained-partner.wav" \
    --seconds 16 --provider cpu --paced --hold 1.25 --threads "$T" --warm-start --prefetch-noise --out "$G/threads-$T"
done
PYTHONPATH="$PWD" "$CPU" "$R/audit-a2f-cpu-threads.py" "$G"
timeout 145 taskset -c 0-7 "$CPU" "$N/duplex.py" "$R/sustained-own.wav" "$R/sustained-partner.wav" \
  --provider cpu --paced --hold 1.00 --threads 6 --warm-start --prefetch-noise --out "$R/a2f-cpu-6t-hold100-repeat"
"$CPU" scripts/vera_a2f_timing_compare.py --reference "$R/a2f-noise-prefetch-110-cpu-sustained" \
  --candidate "$R/a2f-cpu-6t-hold100-repeat" --out "$R/a2f-cpu-6t-hold100-repeat-compare.json"
H="$R/heldout-cpu-6t-hold100-repeat"
timeout 240 taskset -c 0-7 "$CPU" scripts/vera_face_suite.py --suite examples/vera-face-suite-jlian2.json \
  --prepared "$R/cohort" --audio-root data/seamless-motion/vera-face-20261202 --provider cpu --paced \
  --hold 1.00 --threads 6 --warm-start --prefetch-noise --out "$H"
PYTHONPATH="$PWD" "$CPU" "$R/audit-a2f-cpu-thread-suite.py" "$R/heldout-cpu-paced" "$H" \
  "$R/a2f-cpu-6t-hold100-heldout-repeat-audit.json"
VERA_VIRTUAL_HOLD=1.00 VERA_VIRTUAL_ORT_THREADS=6 VERA_VIRTUAL_PREFETCH_NOISE=1 \
  timeout 105 taskset -c 0-7 bash scripts/vera_portaudio_virtual.sh "$R/diagnostic-own.wav" \
    "$R/diagnostic-partner.wav" "$R/portaudio-cpu-6t-hold100-repeat"
```

### Causal speech offsets through DyaPlex playback

Training, state capture, recorded inference and native playback now accept the same two causal speech offsets. Offset 0 uses the state returned by the current PersonaPlex call. Offset −1 uses the previous call's state, with the last prompt state for the first motion tick after reset. This puts the speech keys one 80 ms tick earlier on the conditioning clock. Audio presentation still follows the same speech-token delay and playback scheduler. The live prompt tap retains only the most recent prompt snapshot. Recorded teacher forcing and cached contexts rebuild the checkpoint's prompt at each 64-frame chunk boundary in the verified fixture. Native conversation retains the speech engine's normal streaming context between resets. Both context lengths are recorded by the release entry point. The future offset remains a diagnostic comparison in the raw speech-state verifier and the controller rejects it.

An audit on the random upstream speech fixture checked 16 exact native state vectors at each offset. The first −1 vector matched the final prompt tap and later vectors matched the preceding native calls. All 28,800 emitted fixture PCM samples matched exactly across offsets. The CPU −1 cache contains 14,450 frames in 230 chunks across six role orders from one conversation per split. Its largest checked prefix relative L2 difference was 5.57 × 10⁻⁸. Cached fixture training restored the step-2 optimizer and completed step 3. At that step validation CE was 6.9470247 from cached states and 6.9470249 from online states. The offset-0 fixture run measured 6.931296 and is a wiring control. The negative check rejected a request to use the −1 cache with offset 0.

Recorded inference on the same −1 checkpoint generated identical jaw angles and facial codes from online versus cached states on a 4.96 s held-out clip starting at 3.84 s, crossing the 64-frame speech boundary. The private PortAudio test ran the same checkpoint for 6.4 s of input and played 65 matched audio-and-motion pairs across three cancellations. Each played audio block had a paired face command. Zero commands were more than 5 ms late, and zero violated position or velocity limits. Its independent monitor correlated 0.9983 with the callback PCM. Of 174,720 samples, 166,960 agreed within one LSB. The output comes from a fixture with random speech weights and a transferred FAU codec. Released 7B alignment, real conditioned face quality and physical microphone timing remain open.

```sh
source scripts/vera_face_env.sh
R=runs/vera-face-20261202-jlian2
V=.venv-gpu/bin/python
C=runs/dyaplex-laptop/codecs
S="$R/state-cache-fixture-offset-minus1-repeat"
T="$R/tower-fixture-offset-cached-minus1-repeat"
"$V" scripts/vera_dyaplex_native_fixture.py --prepared "$R/cohort" --codec "$C" \
  --tower "$R/tower-fixture-v2/best.pt" --audit-offsets --out "$R/dya-native-offset-audit-repeat"
timeout 145 taskset -c 0-7 "$V" -m dyaplex cache-speech --config face-fixture --device cpu \
  --prepared "$R/cohort" --state-offset -1 --splits train val test --limit-pairs 1 \
  --speech-context-frames 64 --max-gib .15 --out "$S"
for I in 2 3; do
  "$V" -m dyaplex train-tower --config face-fixture --device cpu --prepared "$R/cohort" \
    --tokens "$R/face-tokens" --state-offset -1 --speech-context-frames 64 --speech-cache "$S" \
    --batch-size 1 --micro-batch 1 --iterations "$I" --val-every 1 --val-windows 4 --ckpt-every 1 \
    --log-every 1 --seed 0 --limit-pairs 1 --out "$T"
done
for MODE in online cached; do
  EXTRA=()
  if [[ "$MODE" == cached ]]; then EXTRA=(--speech-cache "$S"); fi
  "$V" -m dyaplex infer --config face-fixture --device cpu --prepared "$R/cohort" --tokens "$R/face-tokens" \
    --codecs "$C" --tower "$T/tower_000003.pt" --pair V00_S0062_I00000462 --agent V00_S0062_I00000462_P0092 \
    --start-s 3.84 --seconds 4.96 --no-video "${EXTRA[@]}" --out "$R/dya-fixture-offset-repeat-$MODE"
done
timeout 105 taskset -c 0-7 bash scripts/vera_portaudio_virtual.sh --dyaplex-fixture "$R/sustained-partner.wav" \
  "$R/portaudio-dyaplex-offset-minus1-repeat" "$R/cohort" "$C" "$T/tower_000003.pt"
```

`dya-offset-promotion-verification.json`, `dya-native-offset-audit/offsets.json`, `portaudio-dyaplex-offset-minus1/verified-device-trace.json` and the cache and training logs are the fixture evidence. `dya-offset-minus1-device-demo/replay.mp4` has 96 frames and matched 4.80 s audio and video tracks. All 58 shared tests passed. A released pilot trained with offset −1 can now be selected by the existing `dyaplex.live_face --tower` command. Its saved configuration determines the offset. `access-dya-offset.log` records HTTP 401 for the pinned PersonaPlex and A2E files.

### Released PersonaPlex tokenizers and causal conversation inputs

Kyutai publishes Mimi and SentencePiece under CC BY 4.0 at `2bfc9ae6e89079a5cc7ed2a68436010d91a3d289`. Both artifacts match the sizes and LFS SHA-256 IDs of the pinned PersonaPlex release. The acquisition tool verified both releases and then read and hashed the two downloaded files. They occupy 385,197,678 bytes and are staged at `data/models/personaplex-tokenizers/`. `provenance.json` in that directory and `personaplex-tokenizer-release-comparison.json` in the run preserve the separate release identities. The acquisition took 5.91 s. [Kyutai release](https://huggingface.co/kyutai/moshiko-pytorch-bf16/tree/2bfc9ae6e89079a5cc7ed2a68436010d91a3d289) · [NVIDIA release](https://huggingface.co/nvidia/personaplex-7b-v1/tree/fdaf4090a61cb315c138a1faee287ffd6c716309)

The pinned upstream file-loader resampler delayed the tested 16-to-24 kHz impulses by 32 ms and produced extra PCM at some file ends. For example, a 238 s WAV yielded 5,712,384 samples instead of 5,712,000 and the final partial frame generated an additional token. `cohort-real-tokenizers` is the initial two-recording diagnostic after using that loader. The follow-up diagnostic stopped after finding the timing discrepancy and saved 20 atomic participant archives in `mimi-upstream-expanded-interrupted/`. Those artifacts are excluded by the real face-pilot cache and trainer. The exact rejection is in `reject-upstream-pilot.log`.

The pilot now uses a causal Kaiser FIR for the recorded 16-to-24 kHz conversion, with 0.625 ms of retained group delay on the impulse test. The original source origin stays at sample zero. A frame consumes the 1,920 samples ending at its 80 ms boundary. The resampler preserves PCM prefixes exactly when new source samples arrive, and pads a final partial frame on the right if needed. Recorded input to the live replay uses the same conversion. The live PortAudio route consumes native 24 kHz blocks. The acquired Mimi model runs frozen in upstream incremental mode, with a new stream per recording and per separately prepared voice prompt. The actual verified system prompt has 13 text IDs. With 125 voice frames and the two six-frame gaps, each speech prefix occupies 150 frames. Both participants contribute their own audio to each role order, and the agent contributes its own teacher-forced text and voice prompt.

`cohort-expanded-causal/streams` contains the first full causal conversation-stream cache for this run, with the historical voice selections. Its metadata, selected pair manifest, and splits match the expanded data view. All 28 WAV hashes, transcript tokenizations, causal text prefixes, stored voice selections, shapes, token ranges, and exact audio-to-motion frame counts passed. The same three held-out test conversations and six role assignments were preserved. The full audit names the recordings and per-file hashes and includes their audio, text, and prompt clocks.

| Official split | Complete pairs | Role orders | Recording seconds across roles | Mimi frames across roles |
| --- | ---: | ---: | ---: | ---: |
| Train | 8 | 16 | 3,900 | 48,750 |
| Validation | 3 | 6 | 1,496 | 18,700 |
| Test | 3 | 6 | 888 | 11,100 |

Two recordings were built and saved first in 13.00 s. The second invocation verified and reused those archives and encoded the remaining 26 in 340.98 s. GPU 0 peaked at 1,058 MiB and 58 °C during cohort encoding. Physical free VRAM stayed above 23,189 MiB and peak host RSS was 1.18 GiB. The final audit took 12.35 s with PyTorch peaks of 613 MiB allocated and 682 MiB reserved. Both tested training recordings matched 120 of 120 prior audio codes on a 16-frame crop ending 17 samples short and matched all 1,000 incremental voice codes when re-encoded on the same device. The batch approximation agreed on 99.7% and 99.4% of their two 10 s voice prompts. The short crop alone showed 100% batch agreement. The two first test recordings run on CPU matched 125/128 and 119/128 CUDA audio prefix codes and 983/1,000 and 987/1,000 voice codes. Cache builds record the frontend device type and reject mixed CPU and CUDA updates. The stored source voice windows had 36–100% annotated own speech. Upstream −24 LUFS normalization yielded four samples above unit amplitude in one prompt, with a peak of 1.061. The audit retains that evidence, and the code applies the original prompt normalization.

`mimi-expanded-real-state-plan.json` was computed against all 28 real stream files and their hashes. The eight-layer, 64-frame BF16 state plan has 1,242 chunks and a 4.813 GiB bound including chunk metadata. `mimi-first-real-state-plan.json` verifies a shorter pair plan with 30 chunks and a 113 MiB bound. Both commands validated and estimated inputs with CUDA masked. Real LM state extraction and conditioning remain pending. The checked-out host still had no authorized Hugging Face credential and both the pinned LM and A2E graph returned HTTP 401 at 22:49 UTC on December 3. See `access-after-tokenizer-cohort.log` for that recheck and `access-after-public-tokenizers.log` for the exact acquisition errors. Run `personaplex --lm-only` and the parity command above with authorized access before allocating a larger job.

```sh
cd ~/vera
source scripts/vera_face_env.sh
R=runs/vera-face-reproduction
SOURCE_RUN=runs/vera-face-20261202-jlian2
P="$R/cohort-expanded-causal"
TK=data/models/personaplex-tokenizers
GPU=.venv-gpu/bin/python
mkdir -p "$R"
.venv-a2f-cpu/bin/python scripts/acquire_vera_face.py personaplex-tokenizers --tokenizer-dir "$TK"
"$GPU" -c 'from pathlib import Path; from sys import argv; from dyaplex.face_data import cohort; cohort(*map(Path,argv[1:]))' \
  data/dyaplex-laptop/prepared "$SOURCE_RUN/pilot-expanded-selection.json" data/seamless-motion/vera-face-20261202 "$P"
export HF_HUB_OFFLINE=1
bash scripts/gpu/physical0.sh "$GPU" -m dyaplex build-streams --prepared "$P" --mode real --device cuda \
  --tokenizer-dir "$TK" --pair V00_S0062_I00000462
bash scripts/gpu/physical0.sh "$GPU" -m dyaplex verify_face_speech --prepared "$P" \
  --participant V00_S0062_I00000462_P0092 V00_S0062_I00000462_P0093 \
  --tokenizer-dir "$TK" --tokenizers-only --device cuda --out "$R/mimi-causal-first-audit.json"
bash scripts/gpu/physical0.sh "$GPU" -m dyaplex build-streams --prepared "$P" --mode real --device cuda --tokenizer-dir "$TK"
bash scripts/gpu/physical0.sh "$GPU" -m dyaplex verify_face_speech --prepared "$P" \
  --participant V00_S0050_I00000132_P0077 V00_S0050_I00000132_P0078 \
  --tokenizer-dir "$TK" --tokenizers-only --audit-cohort --device cuda --out "$R/mimi-causal-expanded-audit.json"
MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 "$GPU" -m unittest discover -s tests -v
```

The 59 shared tests passed with CPU Mesa EGL after the first run without EGL failed the render test. All 18 NVIDIA tests passed in `.venv-a2f-cpu`. Evidence, exact dependencies, checksums and a source-only overlay are in `mimi-causal-*-audit.json`, `mimi-causal-*.log`, `gpu-mimi-causal-*.csv`, `public-tokenizers-provenance.txt`, `public-tokenizers-artifact-sha256.txt`, and `source-working-tree-public-tokenizers.tar.gz`.

### Trained speech-blind DyaPlex control

The existing `no_cross_attn` ablation can now run training, validation, and recorded autoregression with no language-model load or synthetic speech tensor. Training uses the same `face-pilot` architecture, data admission, target masks, and window schedule as the planned conditioned arm. The frozen FAU codec, official split groups, and real-stream cache are shared. The stream cache constrains role duration and prompt geometry during data sampling. Audio, text, and voice codes never enter motion predictions in this ablation. `requires_speech` still rejects absent states in the conditioned path. The regression verifies identical logits and sampled motion with omitted states and with supplied states under the ablation. The two held-out partner conditions use one trained checkpoint. `absent` masks partner frames during replay and approximates a missing observation at inference.

The GPU 0 run used one example per micro-batch, eight examples per optimizer step, BF16 autocast, 64 speech-context frames for sampling, 20 motion frames per window, and seed 0. It saved step 1 and its optimizer in 4.30 s, resumed through step 200 in 69.21 s, and resumed through step 500 in 89.68 s. The first validation scored 6.94857 CE. The lowest CE on 48 fixed validation windows was 6.90774 at step 450. Step 500 scored 6.91309. The improvement was small and validation varied across checkpoints. Selected validation token accuracy was 0.213% on 3,764 targets. An independent FP32 CPU audit found CE 6.90775 and the same accuracy. A train-only prior over the 1,024 codes of each RVQ stage scored CE 6.94872 and 0.292% accuracy on those same targets. The uniform prior had CE 6.93147. The audit confirmed all 40 disabled parameter tensors remained exactly equal to initialization and AdamW had state for the 53 active tensors at step 500. The resumed maximum was 124.2 MiB allocated, 144 MiB reserved, and 1.40 GiB host RSS. `best.pt` contains step 450 for replay and `last.pt` contains step 500 with the optimizer.

The frozen comparison used three unseen test conversations, both role orders, and the existing 30 s windows. Each control replay ran offline on CPU through the 60 Hz Samhita boundary with a 1.25 s playback hold for the comparison. The two control arms played byte-identical stereo. Each matched all 1,798,400 admitted robot PCM samples of the paced released A2F arm. The A2F partner capture was one 50 ms block later. Both control arms had zero nonfinite, position or velocity violations. The medians of per-role autoregressive computation were 21.68 ms per 80 ms token frame with the partner and 21.25 ms with it absent. Those figures exclude speech generation, physical output and real-time deadlines.

| Replay arm | Speaking jaw vs. FAU r | Overlap jaw vs. FAU r | Speaking aperture r | Overlap aperture r | Speaking peak F1 | Overlap peak F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Released A2F on CPU, A2E off | 0.475 | 0.315 | 0.358 | 0.178 | 0.510 | 0.386 |
| DyaPlex speech blind, partner observed | −0.072 | 0.047 | −0.073 | −0.039 | 0.526 | 0.435 |
| DyaPlex speech blind, partner absent | −0.084 | −0.021 | −0.028 | −0.225 | 0.438 | 0.333 |

Jaw correlations use the archived FAU JawDrop proxy. Aperture metrics use the projected own-FAU reference on the same rig. Speaking peak F1 uses ±100 ms and 83 reference peaks. The observed-partner control produced 149 speaking peaks and A2F produced 113. Both DyaPlex control arms continued to move the jaw during listening and silence. Peak matches alone give little information about reliable articulation in this setting. The three conversations and inference-only removal of partner cues limit conclusions about the value of partner observations. Per-role counts, phase metrics, command and realized trajectories, and source metadata are in `heldout-speech-blind-{matched,absent}/`. `speech-blind-evaluation-summary.json` and `speech-blind-heldout-lip-events.json` include the paired aggregate and the event counts.

The voice-window audit found 9.3, 10.0 and 0.2 s of prompt overlap with the scored window for three test roles. A fourth archived prompt started after its replay window. The original prompt was available by the first speech warm-up chunk for two roles. A search before that chunk found a 10 s same-recording prompt above the original 20% voice-activity threshold for five roles. The first test role had no annotated earlier own speech. The speech-blind run consumes no voice prompt. Use separately approved pre-session voice audio for that role when evaluating causally conditioned speech. An offline study using the old voice selections must disclose the prompt overlap. The audit is `speech-blind-heldout-voice-window-audit.json`.

```sh
cd ~/vera
source scripts/vera_face_env.sh
R=runs/vera-face-20261202-jlian2
P="$R/cohort-expanded-causal"
T="$R/face-tokens-expanded"
C=runs/dyaplex-laptop/codecs
S=examples/vera-face-suite-jlian2.json
A=data/seamless-motion/vera-face-20261202
O="$R/tower-speech-blind-reproduction"
GPU=.venv-gpu/bin/python
CPU=.venv-a2f-cpu/bin/python
export HF_HUB_OFFLINE=1
for steps in 1 200 500; do
  bash scripts/gpu/physical0.sh "$GPU" -m dyaplex train-tower --prepared "$P" --tokens "$T" --out "$O" \
    --config face-pilot --ablation no_cross_attn --device cuda --iterations "$steps" --micro-batch 1 \
    --batch-size 8 --val-windows 48 --val-every 50 --ckpt-every 50 --log-every 10 --seed 0
done
PYTHONPATH="$PWD" "$GPU" "$R/verify-speech-blind-checkpoint.py" --prepared "$P" --tokens "$T" \
  --checkpoint-dir "$O" --out "$R/speech-blind-checkpoint-repeat.json"
for partner in matched absent; do
  MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 "$GPU" scripts/vera_face_suite.py --path dyaplex \
    --speech-mode face-pilot --provider cpu --partner-mode "$partner" --tower "$O/best.pt" \
    --tokens "$T" --codecs "$C" --suite "$S" --prepared "$P" --audio-root "$A" \
    --hold 1.25 --out "$R/speech-blind-repeat-$partner"
done
"$CPU" scripts/vera_compare_replays.py --reference "$R/heldout-cpu-paced" \
  --candidate "$R/speech-blind-repeat-matched" --candidate "$R/speech-blind-repeat-absent" \
  --out "$R/paired-speech-blind-repeat.json"
"$CPU" scripts/vera_lip_events.py score --suite "$S" --prepared "$P" \
  --projected "$R/heldout-observed-projected-v2" --a2f "$R/heldout-cpu-paced" --config "$R/lip-events-calibration.json" \
  --candidate "Speech blind with partner=$R/speech-blind-repeat-matched" \
  --candidate "Speech blind without partner=$R/speech-blind-repeat-absent" --out "$R/speech-blind-lip-events-repeat.json"
```

All 60 shared tests and all 18 NVIDIA tests passed. The initial validation `infer` command supplied the unsupported `--seed` flag and exited before inference. The corrected command used the existing default of seed 0 and completed the 3.2 s validation replay. Both logs are preserved. The held-out comparison video uses one 5 s reference-only selection, identical 20 Hz rendering settings and a single A2F replay stereo mix on all panels. The playback mix includes the A2F capture offset and 0.3 s of muted simulation pre-roll. FFprobe verified 106 video frames and matching 5.30 s audio and video tracks. `speech-blind-demo/frozen-role-comparison.mp4` is the video, `speech-blind-demo-selection.json` records the selection, and `render-speech-blind-comparison.sh` reproduces the rendering. `access-speech-blind-control.log` records both pinned weight requests returning HTTP 401. This control is usable before authorization. Released frozen LM training and the matched comparison with that arm remain pending.

### Fixed pre-session voice for the causal face pilot

The real conditioned pilot now uses `cohort-expanded-presession/`. The same externally supplied voice is available before replay for every role. For this controlled experiment, the saved prompt is a locally synthesized eSpeak 1.48.15 `en-us` voice reading project-written text independent of the conversations. It keeps the speaker preset constant across arms and avoids using future voice audio from test participants. This policy conditions on a synthetic shared voice. Speaker-matched or natural-voice quality remains a separate measurement. An approved independent voice can be supplied to the same builder as 10 s of 24 kHz mono PCM16. Use the saved `streams/voice-prompt.wav` for a live comparison with the training preset. The live CLI reports the admitted WAV digest and whether it matches the training preset when the matching training metadata is present.

`dyaplex.voice_prompt` verifies the supplied WAV, the source streams and their audio hashes, and the device and tokenizer identity. It keeps the conversation audio and text token arrays bit-identical, records both source and new stream hashes, and atomically publishes a separate portable view. No original stream was rewritten. The final eSpeak PCM includes 3 dB of resampling headroom and is normalized to −24 LUFS by the pinned upstream voice preparation. The archived same-recording prompts remain available for the historical stream audit and the already evaluated speech-blind control. The conditioned `face-pilot` training, LM verification, state capture, and recorded replay now require the verified pre-session view. The archived voice-selection cache fails the released state-cache command before any weight load, as recorded in `reject-archived-voice-state-plan.log`.

All 28 streams kept their exact 78,550 conversation frames and the 150-frame prompt structure. The new prompt uses 125 Mimi frames, 13 system text tokens, and two six-frame gaps. `presession-voice-window-parity.json` verifies the training draw weights, valid starts, chunk boundaries and all 48 sampled windows per split against the historical voice view. For both role orders of every pair it checked that the voice prefix stayed identical when conversation audio was replaced, that both own and partner audio stayed in their correct rows, and that the agent text appeared in the correct frame. A one-byte change to the WAV and a one-code change to a cache copy were each rejected. The saved step-1 speech-blind control replay reproduced the same face codes, teacher, source WAVs and rig input stream on a 3.2 s validation segment.

The genuine frozen Mimi model built the new view in 5.35 s and audited all streams in 12.31 s on physical GPU 0. Peak sampled device use was 909 and 1,056 MiB respectively, and peak temperatures were 43 and 45 °C. The audit ran the pinned native `LMGen` voice-preparation methods around the same released Mimi and used a small CPU model fixture as the method host. All 1,000 voice codes exactly matched the cached codes. Batch encoding matched 985 of those codes. The canonical cache uses incremental encoding exclusively. Both test audio prefixes reproduced all 120 past-frame codes and the cohort audit found zero normalized prompt samples above unit amplitude. These measurements establish voice preprocessing parity. Real LM state and generated-speech parity remain open. The CUDA mask is cleared after use and the GPU is released.

The released workload dry plan is `presession-voice-real-state-plan.json`. The eight selected BF16 layers still require 1,242 chunks and an upper bound of 4.813 GiB for all three splits. Its prompt and stream fingerprints identify the new voice. The 60 shared tests and 18 NVIDIA tests passed. The CPU-masked `train-tower --config face-pilot --iterations 1` preflight passed input checks and reached the missing local LM checkpoint. Its log is `presession-real-pilot-gate.log`. The latest pinned PersonaPlex-7B and A2E requests returned HTTP 401. The released checkpoint still needs authorized model access before any LM-conditioned motion training or A2E animation playback can be measured.

```sh
cd ~/vera
source scripts/vera_face_env.sh
R=runs/vera-face-20261202-jlian2
V=runs/vera-face-presession-reproduction
B="$R/cohort-expanded-causal"
P="$V/cohort-expanded-presession"
T="$R/face-tokens-expanded"
TK=data/models/personaplex-tokenizers
GPU=.venv-gpu/bin/python
mkdir -p "$V"
espeak -v en-us -s 166 -p 50 -a 100 -w "$V/source.wav" -f "$R/presession-voice-espeak/prompt.txt"
ffmpeg -nostdin -v error -i "$V/source.wav" -af volume=-3dB,apad=whole_dur=10 -t 10 \
  -ac 1 -ar 24000 -c:a pcm_s16le "$V/voice-prompt.wav"
export HF_HUB_OFFLINE=1
bash scripts/gpu/physical0.sh "$GPU" -m dyaplex.voice_prompt --prepared "$B" --voice "$V/voice-prompt.wav" \
  --voice-source 'Locally synthesized eSpeak 1.48.15 en-us preset; independent of all recordings' \
  --out "$P" --device cuda --tokenizer-dir "$TK"
bash scripts/gpu/physical0.sh "$GPU" -m dyaplex.verify_face_speech --prepared "$P" --tokenizer-dir "$TK" \
  --participant V00_S0062_I00000462_P0092 V00_S0062_I00000462_P0093 \
  --tokenizers-only --audit-cohort --device cuda --out "$V/mimi-audit.json"
PYTHONPATH="$PWD" "$GPU" "$R/verify-presession-voice-view.py" --prepared "$B" --fixed "$P" --tokens "$T" \
  --out "$V/window-parity.json"
"$GPU" -m dyaplex cache-speech --prepared "$P" --config face-pilot --max-gib 5.1 --device cpu \
  --splits train val test --plan-only --out "$V/states-released-presession" > "$V/state-plan.json"
```

`presession-voice-espeak/provenance.txt` records the synthesis tool, PCM preparation and hashes. `cohort-expanded-presession/voice-view.json` binds the new voice and each participant archive to its canonical source. The audit, window-parity, regression and access logs are listed in `presession-voice-artifact-sha256.txt`. `source-working-tree-presession-voice.tar.gz` is the source-only overlay on `f2650ad`.

### Automatic barge-in on the released A2F controller

`--auto-barge-in` uses the existing timestamped two-channel controller and works in the paced replay, PortAudio and PersonaPlex-to-A2F commands. Explicit cancellation remains the default. The rule checks fresh partner PCM with the existing adaptive noise floor and a −42 dBFS minimum. It requires partner activity during robot playback on five of the last seven 50 ms blocks, including the trigger block. It retires the current playback epoch and clears queued speech and associated face targets. Playback stays suspended until five valid quiet partner blocks arrive. A stalled microphone clears overlap evidence and cannot release the suspension. Robot speech emitted before release is discarded. The live device applies the request at an audio callback and retains existing playback slew constraints, partner input, gaze and listener handling. This is an acoustic overlap rule. Interruption intent was authored in the diagnostics and remains unlabelled in the naturalistic held-out data.

The first virtual-device trial detected one of the two labelled interruptions. Short gaps in the robot playback kept clearing the overlap history. The final rule retained the seven-block history and still required five actual playing blocks. The same released A2F Claire graph was used on CPU with six ORT threads, A2E off and a 1.10 s hold. The stimulus used two placed speech interventions, two 150 ms short overlaps and two quiet-noise intervals from the documented sources. An independent echo-only control reproduced a raw false trigger. With the exact same stimulus and matching earlier-playback calibration, 320 blocks were corrected and zero false cancellations occurred. Only the first raw false trigger is scored because subsequent playback differs from the input used to generate the replay echo. Physical echo calibration and loud competing sounds remain unverified.

| Final case | Detected and recovered | Speaking frames with face missing | Commands more than 5 ms late |
| --- | ---: | ---: | ---: |
| 21 s private PulseAudio and PortAudio device replay | 2 / 2 | 0 / 777 | 0 / 1,326 |
| 84 s repeated fixture, wall-clock paced CPU replay | 8 / 8 | 0 / 3,036 | 0 / 5,106 |

In the 84 s run, detection took 250–251 ms from labelled onset. The simulated jaw settled below 0.1° after 83–100 ms and the first active playback returned 1.10–1.20 s after the rule released. All eight restarts had face motion ready. The controller canceled 156 queued nonzero blocks and suppressed another 124 proposed speech blocks. Range and slew violations, dropped inputs, worker errors and playback mismatches were zero. Command lateness p99 was 1.40 ms, the maximum was 4.37 ms, and there was no late stall. The timed control loop lasted 85.21 s including the presentation hold, startup took 2.60 s, and host peak RSS was 2.42 GiB. These are repeated-fixture systems measurements.

The successful PortAudio run used isolated virtual input and output. The capture waveform aligned with the labelled partner source at correlation 1.0. One early short overlap fell before capture began. The captured short overlap and two quiet-noise intervals produced no cancellation. Decisions arrived 646 and 1,349 ms from the respective estimated partner capture onsets, including time when the robot was quiet. The cancellation callbacks followed the decisions by about 11 ms. Estimated DAC presentation followed by about 116 ms. The simulated jaw settled below 0.1° within 117 ms of each estimated stop. The first subsequent speech reached the output 1.15 and 1.10 s after release, with its face targets ready. Command lateness p99 was 0.87 ms. The monitor recorded 353,600 sample positions and matched 352,000 exactly. All 1,600 mismatches were in the final 100 ms. Both cancellation-to-restart regions matched the submitted PCM sample for sample. The clocks are software backend estimates. Acoustic capture and hardware playback timing remain separate checks.

```sh
cd ~/vera
source scripts/vera_face_env.sh
export MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1
R=runs/vera-face-20261202-jlian2
V=runs/vera-barge-in-reproduction
D="$V/inputs"
L="$R/auto-barge-in-sustained-inputs"
CPU=.venv-a2f-cpu/bin/python
N=nvidia-audio2face-audio2emotion/duplex.py
mkdir -p "$V"
"$CPU" "$R/make-barge-in-inputs.py" --samples data/seamless-motion/vera-face-20261202/samples --out "$D"
VERA_VIRTUAL_BARGE_IN=1 VERA_VIRTUAL_PREFETCH_NOISE=1 VERA_VIRTUAL_ORT_THREADS=6 VERA_VIRTUAL_HOLD=1.10 \
  taskset -c 0-7 bash scripts/vera_portaudio_virtual.sh "$D/robot.wav" "$D/partner.wav" "$V/virtual"
taskset -c 0-7 "$CPU" "$N" "$L/robot.wav" "$L/partner.wav" --provider cpu --threads 6 --hold 1.10 \
  --paced --warm-start --prefetch-noise --auto-barge-in --out "$V/sustained"
"$CPU" "$N" "$D/robot.wav" "$D/echo-only.wav" --provider cpu --threads 6 --hold 1.10 --auto-barge-in --out "$V/echo-raw"
"$CPU" "$N" "$D/robot.wav" "$D/echo-only.wav" --provider cpu --threads 6 --hold 1.10 --auto-barge-in \
  --echo-calibration "$D/calibration.json" --out "$V/echo-calibrated"
PYTHONPATH="$PWD" "$CPU" "$R/verify-auto-barge-in.py" --inputs "$D" --case "$V/virtual/device" \
  --echo-raw "$V/echo-raw" --echo-corrected "$V/echo-calibrated" --out "$V/short-audit.json"
PYTHONPATH="$PWD" "$CPU" "$R/verify-auto-barge-in.py" --inputs "$L" --case "$V/sustained" --out "$V/sustained-audit.json"
"$CPU" scripts/render_vera_face.py "$V/virtual/device" --start 4.85 --seconds 5 --size 220 --out "$V/demo"
```

The 84 s stimulus consists of four concatenated 21 s inputs. Its annotation times add 21 s at each repeat. `auto-barge-in-sustained-audit.json` and `auto-barge-in-final-audit.json` verify episode clocks, actuator limits and echo results. `auto-barge-in-virtual-monitor-audit.json` records independent monitor differences and which negative-control segments were captured. `auto-barge-in-jaw-and-playback.png` plots commanded and realized angles. The 5.30 s clip `auto-barge-in-demo/replay.mp4` uses PCM submitted to the virtual output and the corresponding simulated face motion. FFprobe verified 106 video frames and matching audio and video durations. `auto-barge-in-short-audit.log` preserves the first virtual failure. All 20 NVIDIA tests pass, including the gap and stale-input cases. `access-auto-barge-in.log` records the remaining HTTP 401 responses for PersonaPlex-7B and Audio2Emotion v3.0.

### Matched training control for partner motion

The follow-up trains `no_cross_attn_no_partner` alongside the existing `no_cross_attn` result. Both arms disable speech cross-attention. In the new arm, agent queries cannot attend to partner motion positions in any layer. Agent code targets, the two-speaker VAD auxiliary loss, all token bands, and the role orders are shared. The auxiliary objective still sees both roles during training. The controlled intervention is what the agent can attend to when predicting its movement. Both replay arms receive the same recorded partner codes at the same ticks. On a 62-frame validation replay of the trained masked checkpoint, replacing all valid partner observations with missing observations reproduced the agent codes and decoded trajectories exactly.

The seed-0 runs share the eight-layer width-128 layout, frozen codec and normalization, 200-token motion windows, micro-batch one, effective batch eight, optimizer defaults, and 48 fixed validation windows. They use the same prepared-cache fingerprint. The old voice records are present in that cache and consumed by neither model. The new run restored the optimizer at steps 1 and 200 and saved step 500. The block runtimes were 4.41, 51.34 and 106.23 s. GPU 0 sampled use peaked at 503 MiB and 54 °C. PyTorch peaked at 124.2 MiB allocated and 144 MiB reserved. The step-500 optimizer state is in `last.pt`. `best.pt` is the new validation minimum at step 500. The analysis plan fixed the comparison at step 450 before the matched control completed, using the existing observed-partner checkpoint selected on validation. The matched analysis is a follow-up to the prior replay study.

| Agent partner visibility | Step 450 validation code CE | Step 450 token accuracy | Validation targets |
| --- | ---: | ---: | ---: |
| Observed | 6.908 | 0.213% | 3,764 |
| Masked | 6.862 | 0.425% | 3,764 |

The two step-450 held-out replays covered the same six 30 s role windows and played identical stereo PCM. The same 60 Hz Samhita profile produced finite commands with zero position or slew violations in both arms. The aggregate speaking jaw correlation gained 0.016 when partner motion was masked, while the overlap correlation fell by 0.027. Paired observed-minus-masked differences ranged from −0.090 to 0.071 across conversations in speaking and from −0.028 to 0.067 in overlap. Direction varied across the three groups. The validation loss favored masking. The held-out results show no consistent articulation gain from partner motion in this small speech-blind run. Both the three-conversation sample and the single training seed limit the conclusion.

| Agent partner visibility | Speaking jaw vs. FAU r | Overlap jaw vs. FAU r | Speaking aperture r | Overlap aperture r | Speaking lip peak F1 | Overlap lip peak F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Observed | −0.072 | 0.047 | −0.073 | −0.039 | 0.526 | 0.435 |
| Masked | −0.055 | 0.020 | −0.028 | −0.051 | 0.487 | 0.382 |

The correlation references are archived FAU JawDrop and the projected rig lip aperture with the frozen development calibration. Both arms show jaw activity during listening and silence. These are offline motion controls, with no playing speech engine. `heldout-speech-and-partner-blind-matched/` contains per-role phase metrics and paired command and realized trajectories. `matched-partner-control-audit.json` checks equal training signatures except for the ablation, equal validation counts, inactive speech weights, the final optimizer, and the same checkpoint identities in replay. An initial audit failed while comparing a JSON list to the equivalent PyTorch tuple. The corrected audit verifies both formats. The paired playback and phase traces are in `paired-training-partner-visibility.json`, and `matched-partner-control-lip-events.json` contains the complete event scoring. The `matched-partner-control-demo/matched-partner-control.mp4` comparison uses one 5.30 s clip and identical stereo audio, with 106 frames. All 61 shared and 20 NVIDIA tests passed. Both released model weight requests still return HTTP 401, recorded in `access-matched-partner-control.log`. Estimating the effect of speech conditioning requires the real conditioned DyaPlex arm.

```sh
cd ~/vera
source scripts/vera_face_env.sh
export MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 HF_HUB_OFFLINE=1
R=runs/vera-face-20261202-jlian2
P="$R/cohort-expanded-causal"
T="$R/face-tokens-expanded"
S=examples/vera-face-suite-jlian2.json
O="$R/tower-partner-mask-reproduction"
REF="$R/heldout-speech-blind-matched"
H="$R/heldout-partner-mask-reproduction"
GPU=.venv-gpu/bin/python
CPU=.venv-a2f-cpu/bin/python
for steps in 1 200 500; do
  bash scripts/gpu/physical0.sh "$GPU" -m dyaplex train-tower --prepared "$P" --tokens "$T" --out "$O" \
    --config face-pilot --ablation no_cross_attn_no_partner --device cuda --iterations "$steps" --micro-batch 1 \
    --batch-size 8 --val-windows 48 --val-every 50 --ckpt-every 50 --log-every 10 --seed 0
done
"$GPU" scripts/vera_face_suite.py --path dyaplex --speech-mode face-pilot --provider cpu --partner-mode matched \
  --tower "$O/tower_000450.pt" --tokens "$T" --codecs runs/dyaplex-laptop/codecs --suite "$S" --prepared "$P" \
  --audio-root data/seamless-motion/vera-face-20261202 --hold 1.25 --out "$H"
"$CPU" scripts/vera_compare_replays.py --reference "$REF" --candidate "$H" --out "$R/paired-partner-mask-reproduction.json"
PYTHONPATH="$PWD" "$GPU" "$R/verify-matched-partner-control.py" --plan "$R/matched-partner-control-plan.json" \
  --reference "$R/tower-released-input-speech-blind" --candidate "$O" --reference-traces "$REF" --candidate-traces "$H" \
  --paired-replay "$R/paired-partner-mask-reproduction.json" --out "$R/partner-mask-audit-reproduction.json"
"$CPU" scripts/vera_lip_events.py score --suite "$S" --prepared "$P" \
  --projected "$R/heldout-observed-projected-v2" --a2f "$R/heldout-cpu-paced" --config "$R/lip-events-calibration.json" \
  --candidate "Trained with partner motion=$REF" --candidate "Trained with partner masked=$H" \
  --out "$R/partner-mask-lip-events-reproduction.json"
bash "$R/render-matched-partner-control.sh" "$R" "$R/partner-mask-demo-reproduction" "$REF" "$H"
```

### Pinned release staging and runtime provenance

At 17:37 UTC on December 6, the server had no authorized local Hugging Face credential and the pinned PersonaPlex LM and A2E v3.0 requests both returned HTTP 401. NVIDIA's PersonaPlex repository points to the Hugging Face distribution. NVIDIA's separate NGC Audio2Emotion listing is a sign-in-gated v2.1 TensorRT engine. `pinned-gated-release-metadata.json` records the published exact revisions, file sizes and hashes. `pinned-assets-public-positive-audit.json` matches the five release entries and checks the installed released Claire A2F graph and the released Mimi tokenizer against their published SHA-256. [PersonaPlex code](https://github.com/NVIDIA/personaplex), [PersonaPlex weights](https://huggingface.co/nvidia/personaplex-7b-v1/tree/fdaf4090a61cb315c138a1faee287ffd6c716309), [A2E v3.0](https://huggingface.co/nvidia/Audio2Emotion-v3.0/tree/1d970c078fe59bb9a6794883e7e3b6ed163b51c0), [NGC A2E listing](https://catalog.ngc.nvidia.com/orgs/nim/nvidia/models/audio2emotion_model/-).

Released PersonaPlex callers verify the upstream source pin and exact weight bytes before the upstream loader, then record the verified release, model shape and parameter dtypes. The shared duplex A2E path verifies the graph and runtime sidecars before creating either model session when affect is requested. The staging CLI also verifies the A2E license file. The first regression suite exposed a checksum-cache bug when a quick same-size edit reused filesystem timestamps. Verification now hashes actual bytes on each load. `personaplex-reject-wrong-local-file.log`, `legacy-extractor-pinned-input-check.log`, and `a2e-reject-incomplete-local-release.log` show the expected early failures on deliberately invalid inputs. The final shared suite passed 63 tests, and the NVIDIA suite passed 21. The A2F regression with affect off exercised the released Claire ONNX graph on six CPU threads. All 234 speaking-face frames were ready, zero commands exceeded their target by 5 ms, and p99 command lateness was 1.506 ms with a 1.10 s playback hold. The 426 by 27 control trace had zero position or slew violations, and the independently simulated trace stayed finite with timestamps one 60 Hz physics step after the commands. `a2f-release-guard-off-regression/` contains the traces, metrics and playback WAV, and `a2f-release-guard-off-bounds.json` records the independent check. These results describe one six-second wall-clock replay with scheduled playback timing.

The pinned PersonaPlex architecture reproduces the release's 8,371,408,896 parameters in a CPU-hosted meta construction. BF16 weights and the 32 main KV caches at batch 1 and the upstream 3,000-frame context total 17.06 GiB. That lower bound excludes Mimi, transient depformer storage, activations, the motion tower, workspaces and allocator overhead. `reproduce-personaplex-meta-memory.sh` recreates the estimate with CUDA masked. `real-state-plan-with-weight-pin.json` binds the 1,242-chunk, 4.813 GiB cache plan to the exact LM digest. Actual VRAM peaks and real conditioning remain pending a successful weight load and forward.

```sh
cd ~/vera
source scripts/vera_face_env.sh
CPU=.venv-a2f-cpu/bin/python
GPU=.venv-gpu/bin/python
R=runs/vera-face-20261202-jlian2
TK=data/models/personaplex-tokenizers
N=nvidia-audio2face-audio2emotion
# Set these paths to the existing authorized copies before running either validator.
export VERA_PERSONAPLEX_WEIGHTS="$PWD/data/models/personaplex-7b-v1/model.safetensors"
export VERA_PERSONAPLEX_TOKENIZER_DIR="$PWD/$TK"
export VERA_A2E_MODEL_DIR="$PWD/$N/models/Audio2Emotion-v3.0"
"$CPU" -m speech_ai.model_assets personaplex "$VERA_PERSONAPLEX_WEIGHTS"
"$CPU" -m speech_ai.model_assets a2e "$VERA_A2E_MODEL_DIR"
bash "$R/reproduce-personaplex-meta-memory.sh"
"$GPU" -m dyaplex cache-speech --prepared "$R/cohort-expanded-presession" --device cpu \
  --plan-only --splits train val test --max-gib 5 --out "$R/real-state-cache-reproduction"
timeout 90 taskset -c 0-7 "$CPU" "$N/duplex.py" "$R/diagnostic-own.wav" "$R/diagnostic-partner.wav" \
  --provider cpu --threads 6 --seconds 6 --hold 1.10 --paced --warm-start --prefetch-noise \
  --affect-mode off --out "$R/a2f-release-guard-off-reproduction"
```

Each validator can run independently. For a cached Hugging Face LM, leave `VERA_PERSONAPLEX_WEIGHTS` unset and follow the prior acquisition and parity commands. To validate the gated animation path from an authorized directory, run the same paced diagnostic separately with `--affect-mode raw` and a new output directory. Revalidate the saved calibration before selecting the calibrated mode in a longer run. This stage used CPU only. Physical GPU 0 was idle at the final check.

### Device-resident DyaPlex motion sampling

The cached sampler keeps each sampled ID on the device for the following autoregressive step and transfers the completed pair of code rows to the host once per 80 ms frame. The changes preserve the seeded inverse-CDF draw, temperature, code bands, top-k, speaker tags and final held token. Debug logits remain an explicit host-side option. `device-resident-sampler-v1/generate-before.py` preserves the original sampler used in the A/B run.

The benchmark used the trained speech-blind pilot with held-out partner face codes and a separate conditioned fixture with seeded random speech states. It exercised missing observations, prefill and context rollover, both-role generation and uncached mode. Every test arm had identical tokens and debug logits between the two implementations. With debug logging disabled, profiling six observed-partner frames found 24 scalar reads before the change and zero after it. Six jointly generated frames went from 48 to zero. On the RTX 3090 Ti, timings were as follows. Each row represents 120 timed frames per implementation after warming and excludes speech inference, retargeting and playback.

| Motion model and input | Before p50 / p99, ms | Device-resident p50 / p99, ms |
| --- | ---: | ---: |
| Conditioned fixture, observed partner | 12.81 / 13.11 | 12.78 / 12.93 |
| Conditioned fixture, both roles generated | 30.90 / 31.67 | 30.81 / 31.55 |
| Trained speech-blind pilot, observed partner | 35.96 / 37.76 | 35.68 / 36.79 |
| Trained speech-blind pilot, both roles generated | 71.89 / 74.37 | 72.33 / 74.78 |

Wall-clock improvement was small and mixed. The change removes per-token host reads while leaving the autoregressive tower's compute cost. CPU p50 differences stayed under 0.15 ms. CUDA peak allocated and reserved memory were 41.1 and 68.0 MiB for the benchmark. Physical GPU 0 peaked at 425 MiB total used, 21% utilization and 56 °C at two-second sampling. The shell logs record 74 s for the CPU benchmark, 102 s for CUDA and no compute processes on GPU 0 after exit. All 63 shared tests passed.

The production held-out DyaPlex replay preserved identical phase metrics, playback PCM and 11,250 command and realized-motion frames across all six roles against the archived speech-blind run. The separate four-second CPU-paced fixture used the same recorded partner WAV and delayed FAU observations with both samplers. The archived native trace predates the speech-source frame field. The original sampler was rerun with the current trace schema, and `device-resident-sampler-v1/verified-replays.json` confirms 51 matching semantic events, including three cancellations and matching delayed face delivery. The current replay blocked seven decoded blocks, played 43, and recorded zero playback samples outside readiness or epoch cutoffs and zero actuator position or slew violations. `device-resident-sampler-v1/native-demo/replay.mp4` contains 85 video frames and matching 4.25 s stereo audio and video tracks. The audio comes from the random-weight speech fixture with a scheduled playback clock. `device-resident-sampler-v1/access.log` records HTTP 401 for both pinned model weights.

```sh
cd ~/vera
source scripts/vera_face_env.sh
R=runs/vera-face-20261202-jlian2
O="$R/device-resident-sampler-v1"
P="$R/cohort-expanded-causal"
F=V00_S0062_I00000462_P0092
A=data/seamless-motion/vera-face-20261202
C=runs/dyaplex-laptop/codecs
GPU=.venv-gpu/bin/python
CPU=.venv-a2f-cpu/bin/python
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1
args=("$O/benchmark.py" --reference "$O/generate-before.py" --conditioned-fixture "$R/tower-fixture/best.pt"
      --speech-blind "$R/tower-released-input-speech-blind/tower_000450.pt"
      --partner-codes "$R/face-tokens-expanded/V00_S0062_I00000462_P0093.npy")
timeout 180 taskset -c 0-3 "$GPU" "${args[@]}" --device cpu --out "$O/cpu-reproduction.json"
timeout 200 taskset -c 8-11 bash scripts/gpu/physical0.sh "$GPU" "${args[@]}" \
  --device cuda:0 --out "$O/cuda-reproduction.json"
NEW="$R/device-resident-sampler-reproduction"
"$GPU" scripts/vera_face_suite.py --path dyaplex --speech-mode face-pilot --provider cpu --partner-mode matched \
  --tower "$R/tower-released-input-speech-blind/tower_000450.pt" --tokens "$R/face-tokens-expanded" --codecs "$C" \
  --suite examples/vera-face-suite-jlian2.json --prepared "$P" --audio-root "$A" --hold 1.25 \
  --out "$NEW/heldout-speech-blind-matched"
native_args=(--prepared "$R/cohort" --codec "$C" --tower "$R/tower-fixture-v2/best.pt"
             --partner "$A/$F/audio-16k.wav" --partner-fid "$F" --partner-tokens "$R/face-tokens" --interruption-replay)
timeout 120 taskset -c 16-19 "$GPU" "$O/replay-with-original-sampler.py" "${native_args[@]}" \
  --out "$NEW/native-paced-reference"
timeout 120 taskset -c 16-19 "$GPU" scripts/vera_dyaplex_native_fixture.py "${native_args[@]}" \
  --out "$NEW/native-paced"
"$CPU" "$R/native-interruption-audit.py" "$NEW/native-paced" audit-simulator.json
"$CPU" "$O/verify-replays.py" --reference-run "$R" --candidate-run "$NEW" \
  --native-reference "$NEW/native-paced-reference" --out "$NEW/verified-replays.json"
```

### Audio input ordering under jitter and interruption

The shared NVIDIA controller now admits each generated robot block, partner microphone block and playback receipt at most once, in increasing source timestamp order. The previous age-only check accepted the same robot block twice within 150 ms and fed both copies to Audio2Face. A rejected future packet can be retried once it arrives, and cancellation preserves the input clocks while clearing scheduled audio and model targets. Automatic barge-in also requires advancing capture timestamps, so duplicate quiet samples cannot authorize restart. `audio-input-order-v1/reproduce-original-duplicate.log` records the original failure. The added regression cases cover repeated receipts, fresh input immediately after cancellation, out-of-order samples and automatic interruption.

The paired test used the released Claire A2F graph with six CPU threads and affect off, the same 12-second two-channel diagnostic, and two scripted interruptions. It compared deliberate faults at the shared controller boundary with the same inputs after masking those faults. The inputs included valid jitter and 19 faults comprising three duplicates, three out-of-order blocks, three arrivals in the future, two expired blocks and eight missing blocks. Exactly 11 offered packets were rejected. Both arms had identical two-channel playback PCM, all 786 commands and realized states, phase labels and barge-in decisions. They canceled 17 queued nonzero robot blocks. `audio-input-order-v1/paired/paired-verification.json` contains the equality checks and source hashes.

The paced fault replay used a 1.10 s playback hold. All 327 speaking-face frames were ready for their scheduled deadlines, zero commands exceeded 5 ms lateness, and p99 command lateness was 1.64 ms. Its PCM exactly matched the unpaced fault run. The independent private PulseAudio device check used the same diagnostic without injected packet faults and a 1.00 s hold. All 360 speaking-face frames were ready by the backend's estimated DAC time, p99 command lateness was 0.95 ms and zero commands exceeded 5 ms lateness. The independent output monitor matched all 208,000 submitted PCM samples exactly. Both runs passed actuator position and slew checks. The paired experiment, paced experiment, and virtual device command took 29.16, 19.14 and 18.51 s and used at most 2,551 MiB peak process RSS. All 63 shared and 24 NVIDIA tests passed. This continuation used CPU only.

`audio-input-order-v1/verified-clocked-results.json` records the distinct deadline clocks. `paced/events.json` identifies each packet's source, arrival and admission and `paced-jaw-and-faults.png` plots fault times and command and realized jaw motion. `demo/replay.mp4` has 112 video frames and matching 5.60 s audio and video tracks, including 0.30 s of muted render pre-roll. The demo uses scheduled replay audio. Both gated weight requests still returned HTTP 401 in `access.log`.

```sh
cd ~/vera
source scripts/vera_face_env.sh
R=runs/vera-face-20261202-jlian2
SRC="$R/audio-input-order-v1"
O="$R/audio-input-order-reproduction"
CPU=.venv-a2f-cpu/bin/python
X="$R/diagnostic-own.wav"
Y="$R/diagnostic-partner.wav"
export PYTHONPATH="$PWD/nvidia-audio2face-audio2emotion:$PWD" MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1
timeout 100 taskset -c 0-7 "$CPU" "$SRC/replay-audio-faults.py" "$X" "$Y" --out "$O/paired"
timeout 80 taskset -c 4-11 "$CPU" "$SRC/replay-audio-faults.py" "$X" "$Y" --paced --out "$O/paced"
VERA_VIRTUAL_HOLD=1.00 VERA_VIRTUAL_ORT_THREADS=6 VERA_VIRTUAL_PREFETCH_NOISE=1 \
  timeout 105 taskset -c 0-7 bash scripts/vera_portaudio_virtual.sh "$X" "$Y" "$O/virtual-audio"
"$CPU" "$SRC/audit-clocked-run.py" "$O"
export EGL_PLATFORM=surfaceless LP_NUM_THREADS=2
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
timeout 120 taskset -c 12-15 "$CPU" scripts/render_vera_face.py "$O/paced" --start 2.2 --seconds 5.3 --size 256 \
  --no-shadows --no-reflections --out "$O/demo"
```

### Shared rotary factors in the DyaPlex motion tower

The motion tower computes RoPE factors once for each of the motion-token, speech-query and speech-key position grids, then shares them across layers. Self-attention rotates its query and key together with the shared motion factors. Absolute positions, causal masks, context, checkpoint parameters and sample settings are preserved. Factor lifetime is one forward or speech projection. `shared-motion-rotary-v1/tower-before.py` preserves the original implementation used for the comparison.

The tested checkpoints were the two-layer conditioned fixture with seeded random speech states and the eight-layer trained speech-blind control with recorded partner face codes. The comparison used cached and uncached generation, missing partner observations, both-role generation and context rollover. Tokens and sampled-position debug logits matched exactly. The training check used the established band-masked loss and activation-checkpointed blocks. CPU FP32 and CUDA BF16 forwards, loss, VAD and all 29 fixture and 53 speech-blind gradient tensors were bit-identical within each provider and dtype. CUDA p50 and p99 motion-frame times below each use 96 timed frames after warm-up. The measurement ends when the motion code rows reach the host.

| Motion model and input | Original p50 / p99, ms | Shared factors p50 / p99, ms |
| --- | ---: | ---: |
| Conditioned fixture, observed partner | 12.80 / 13.36 | 10.81 / 10.97 |
| Conditioned fixture, both roles generated | 31.00 / 31.65 | 25.96 / 26.68 |
| Trained speech-blind pilot, observed partner | 35.76 / 37.15 | 26.24 / 26.81 |
| Trained speech-blind pilot, both roles generated | 70.71 / 73.77 | 51.39 / 57.09 |

Across five observed-partner frames of the eight-layer control, profiler counts for each of sine, cosine and exponentiation fell from 320 to 20. CPU p99 for that arm fell from 24.24 to 19.41 ms. `cpu.json` and `cuda.json` contain the repeated timings. The CUDA benchmark took 81 seconds after Python startup and used 100.4 MiB peak process allocation, 108 MiB peak reserved memory and 1,784 MiB peak RSS. Physical GPU 0 peaked at 481 MiB used, 22% utilization and 52 °C at two-second sampling. These motion-only measurements exclude PersonaPlex inference and the audio-to-rig deadline.

The production `train-tower` entry point restored the cached-state fixture from optimizer step 3, used BF16 and activation checkpointing, saved step 4 and validated 320 targets at CE 6.9604 and 0% token accuracy. This fixture verifies checkpoint compatibility and the next optimizer update. It reached 52.2 MiB allocated and 72 MiB reserved. `resume/last.pt` preserves the optimizer and `resume/tower_000004.pt` is its inference snapshot. `verified-resume.json` independently reloads both weights and optimizer and checks that AdamW advanced. The six frozen speech-blind replay roles again had identical PCM, phase metrics and 11,250 command and simulation frames. The incremental fixture had 51 matching playback events with the preserved reference, including three cancellations. `demo/replay.mp4` contains synchronized fixture audio and simulated face motion, with 85 frames and equal 4.25 s track durations. All 63 shared and 24 NVIDIA tests passed. `access.log` records that the two exact released weights still return HTTP 401.

```sh
cd ~/vera
source scripts/vera_face_env.sh
R=runs/vera-face-20261202-jlian2
SRC="$R/shared-motion-rotary-v1"
O="$R/shared-motion-rotary-reproduction"
GPU=.venv-gpu/bin/python
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1
mkdir "$O"
mkdir "$O/resume"
args=("$SRC/verify-and-benchmark.py" --before "$SRC/tower-before.py" --fixture "$R/tower-fixture/best.pt"
      --speech-blind "$R/tower-released-input-speech-blind/tower_000450.pt"
      --partner "$R/face-tokens-expanded/V00_S0062_I00000462_P0093.npy"
      --own "$R/face-tokens-expanded/V00_S0062_I00000462_P0092.npy")
timeout 155 taskset -c 0-3 "$GPU" "${args[@]}" --device cpu --out "$O/cpu.json"
timeout 170 taskset -c 8-11 bash scripts/gpu/physical0.sh "$GPU" "${args[@]}" --device cuda:0 --out "$O/cuda.json"
cp "$R/tower-state-cached-match/last.pt" "$O/resume/last.pt"
timeout 120 taskset -c 8-15 bash scripts/gpu/physical0.sh "$GPU" -m dyaplex train-tower \
  --prepared "$R/cohort" --tokens "$R/face-tokens" --speech-cache "$R/state-cache-fixture-v3" \
  --config face-fixture --out "$O/resume" --iterations 4 --micro-batch 1 --batch-size 1 --device cuda \
  --val-windows 4 --val-every 1 --ckpt-every 1 --log-every 1 --seed 0 --grad-checkpoint
"$GPU" "$SRC/verify-resume.py" --before "$R/tower-state-cached-match/last.pt" --after "$O/resume" \
  --out "$O/verified-resume.json"
```

The preceding device-resident sampling section contains the same six-role replay and native fixture commands. For a fresh run substitute the new `$O` for its `$NEW` and pass `$R/device-resident-sampler-v1/native-paced-reference` as the native reference to `verify-replays.py`. The saved `shared-motion-rotary-v1/verified-replays.json` already covers the outputs in this checkpoint.

### DyaPlex articulation follows the admitted robot playback

The native file and PortAudio entry points now gate the jaw, six lip sliders and chin at the shared face boundary using the robot PCM admitted for each 40 ms motion interval. The threshold is the existing digital robot RMS value of 0.003. The gate uses the playback pair selected by the device callback, or the scheduled pair in file replay. The final calibrated neutral and slew limits govern the return to rest. Mouth corners, brows, eyelids, gaze and neck retain their own targets, and the PCM and generated motion codes are unchanged. The policy is `robot-pcm-jaw-lips-v1`. The frozen suite retains the raw model replay by default and exposes this controller as `--dyaplex-playback-gate`.

The matched comparison reused the speech-blind step-450 checkpoint and held-out recorded robot and partner audio. All six roles had identical playback PCM and identical commands outside the eight gated channels. In 3,123 sampled frames with at least 12 consecutive quiet control ticks, the new jaw and lip commands were neutral. The original per-role p95 realized jaw angles on those frames were 2.07°–5.31°, compared with at most 0.000028° in the gated simulation. Jaw commands were identical for all 5,313 continuously voiced samples after the same settling interval. The 40 ms gate closed on 190 sampled frames during which the coarser 50 ms envelope classified own PCM as active. This exposes a boundary effect to recheck on quiet phonemes with the released speech engine. The phase and aperture results are in `dyaplex-playback-gate-v1/heldout-gated/`.

Two native virtual PortAudio runs injected seven zero and seven quiet-noise robot blocks into the existing random-weight speech fixture after inference, with actual queued face targets and a separate recorded partner signal. In each run all 24 applicable quiet command ticks closed the gate, and the last eight settled commands in each quiet interval were neutral. The independent monitor matched zero blocks exactly and quiet noise within one PCM LSB. All 104 played-pair activity decisions and command position and slew limits passed. Both runs had zero commands more than 5 ms late by the backend's estimated DAC time, with p99 command delay of 0.63 and 0.65 ms. The complete monitor waveforms had correlation 0.99867 and 0.99993. Their errors above 100 LSB were confined to the first 0.72 and 0.48 s of submitted playback, respectively. The first callback run rejected one queued pair and the repeat rejected zero. `audit.json` and `audit-repeat.json` preserve the measurements. The released CPU A2F regression had identical playback and all 426 command and simulation frames after sharing the RMS helper. All 64 shared and 24 NVIDIA tests passed.

`raw-left-gated-right.mp4` compares both held-out arms with identical audio on the previously selected 5-second speaking and listening window. It has 106 frames and matching 5.30 s tracks, including the muted physics pre-roll. The six-role evaluation took 62.40 s. Each native device run took about 13 s and peaked below 849 MiB RSS. The native virtual evidence exercises the playback policy with fixture audio. `access.log` records continued HTTP 401 for the exact PersonaPlex-7B and Audio2Emotion v3.0 weights.

```sh
cd ~/vera
source scripts/vera_face_env.sh
R=runs/vera-face-20261202-jlian2
SRC="$R/dyaplex-playback-gate-v1"
O="$R/dyaplex-playback-gate-reproduction"
GPU=.venv-gpu/bin/python
CPU=.venv-a2f-cpu/bin/python
C=runs/dyaplex-laptop/codecs
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1
mkdir "$O"
timeout 140 taskset -c 12-15 "$GPU" scripts/vera_face_suite.py --path dyaplex --speech-mode face-pilot \
  --provider cpu --partner-mode matched --tower "$R/tower-released-input-speech-blind/tower_000450.pt" \
  --tokens "$R/face-tokens-expanded" --codecs "$C" --suite examples/vera-face-suite-jlian2.json \
  --prepared "$R/cohort-expanded-causal" --audio-root data/seamless-motion/vera-face-20261202 --hold 1.25 \
  --dyaplex-playback-gate --out "$O/heldout-gated"
VERA_DYAPLEX_PORTAUDIO_SECONDS=6.4 timeout 95 taskset -c 0-7 bash "$SRC/run-virtual-quiet.sh" \
  --dyaplex-fixture "$R/sustained-partner.wav" "$O/virtual-quiet" "$R/cohort" "$C" "$R/tower-fixture-v2/best.pt"
"$CPU" "$SRC/audit-gate.py" --raw "$R/heldout-speech-blind-matched" --gated "$O/heldout-gated" \
  --device-run "$O/virtual-quiet" --out "$O/audit.json"
timeout 60 taskset -c 8-11 "$CPU" nvidia-audio2face-audio2emotion/duplex.py \
  "$R/diagnostic-own.wav" "$R/diagnostic-partner.wav" --seconds 6 --provider cpu --threads 6 --hold 1.10 \
  --warm-start --affect-mode off --out "$O/a2f-shared-policy-regression"
```

For the side-by-side, render the first frozen role `V00_S0062_I00000462_P0092` from both matched replay directories with `scripts/render_vera_face.py --start 6.4 --seconds 5 --size 256 --no-shadows --no-reflections`. Horizontally stack the two videos and keep their verified identical audio.

### Incremental causal FAU face decoding

The native DyaPlex path keeps the left context of each causal convolution in the frozen GestureLSM decoder. It takes one new RVQ code row and emits exactly two 25 Hz face frames. A session reset clears the convolution state. A playback interruption retires pending audio and face pairs while preserving the incremental model state. The codec weights, RVQ lookup, FAU normalization, 6D jaw mapping and held-out split are unchanged. The active runtime reports `gesturelsm-causal-pads-v1` and per-block `face_decode_s` in the replay and device traces.

The transferred width-512, four-stage FAU checkpoint was tested over all six frozen 30-second roles on two CPU threads. Across 4,500 decoded face frames, the largest normalized difference was 0.00000334 versus the prior rolling decoder and 0.00000287 versus full-clip decoding. The largest target differences were 0.00000854° on a hinge and 0.00000652 mm on a slider. Irregular chunks, prefix invariance, batch-size rejection and reset were exercised. The decoder retained 66,560 bytes of convolution context per batch-1 session throughout the run. The benchmark took 22.82 s with peak process RSS below 576 MiB. The first benchmark attempt passed raw archived `uint16` IDs to GestureLSM, which returned `masked_fill not implemented for UInt16`. The corrected harness casts to `int64` as the production loader does. Both logs are preserved.

| CPU decode timing | Rolling history p50 / p95 / p99, ms | Incremental p50 / p95 / p99, ms |
| --- | ---: | ---: |
| Frozen suite, 1,986 timed ticks per arm | 5.08 / 5.25 / 5.37 | 3.63 / 3.75 / 3.79 |
| Four-second paced native fixture | 5.36 / 5.88 / 5.91 | 4.23 / 4.35 / 4.38 |

The paced pair used the same held-out partner waveform and delayed face observation with frozen random speech weights. Its 51 semantic events and 43 generated PCM/face pairs aligned across both runs. PCM samples were identical. Replaying both face streams on the same presentation clock yielded a maximum independent simulation difference of 0.00000171° on a hinge and 0.00000606 mm on a slider. The fixture's complete inference p99 was 86.76 ms with rolling decode and 79.33 ms with incremental decode, based on one paced run per arm. `streaming-face-codec-v1/common-clock/report.json` separates those fixture timings from the isolated decoder benchmark. `demo/replay.mp4` shows the incremental path with matching 4.25 s audio and video tracks.

The private PortAudio run with injected quiet PCM verified all 104 applicable gate bits, zero command limit violations, zero rejected callback pairs and zero commands exceeding 5 ms lateness. Command p99 was 0.55 ms after the backend's estimated DAC time. The independent output monitor covered all 174,720 submitted PCM samples within one LSB. The device run took 12.61 s and peaked below 841 MiB RSS. Additional evidence is in `verified-device.json`. All 65 shared and 24 NVIDIA tests passed. The work used CPU only. The pinned PersonaPlex and A2E requests still return HTTP 401 in `access.log`.

```sh
cd ~/vera
source scripts/vera_face_env.sh
R=runs/vera-face-20261202-jlian2
SRC="$R/streaming-face-codec-v1"
O="$R/streaming-face-codec-reproduction"
GPU=.venv-gpu/bin/python
CPU=.venv-a2f-cpu/bin/python
C=runs/dyaplex-laptop/codecs
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1
mkdir "$O"
timeout 170 taskset -c 0-3 "$GPU" "$SRC/bench-codec.py" --codecs "$C" \
  --prepared "$R/cohort-expanded-causal" --tokens "$R/face-tokens-expanded" \
  --suite examples/vera-face-suite-jlian2.json --out "$O/codec-benchmark"
F=V00_S0062_I00000462_P0092
W=data/seamless-motion/vera-face-20261202/$F/audio-16k.wav
for method in rolling streaming; do
  flags=()
  if [[ $method == rolling ]]; then flags+=(--rolling-reference); fi
  timeout 100 taskset -c 4-7 "$GPU" "$SRC/native-with-pairs.py" "${flags[@]}" \
    --prepared "$R/cohort" --codec "$C" --tower "$R/tower-fixture-v2/best.pt" --partner "$W" \
    --partner-fid "$F" --partner-tokens "$R/face-tokens" --interruption-replay --out "$O/native-$method"
  "$CPU" "$R/native-interruption-audit.py" "$O/native-$method" audit-simulator.json
done
"$GPU" "$SRC/verify-native.py" "$O"
VERA_DYAPLEX_PORTAUDIO_SECONDS=6.4 timeout 95 taskset -c 0-7 bash "$R/dyaplex-playback-gate-v1/run-virtual-quiet.sh" \
  --dyaplex-fixture "$R/sustained-partner.wav" "$O/virtual-quiet" "$R/cohort" "$C" "$R/tower-fixture-v2/best.pt"
"$CPU" "$R/dyaplex-playback-gate-v1/audit-gate.py" --raw "$R/heldout-speech-blind-matched" \
  --gated "$R/dyaplex-playback-gate-v1/heldout-gated" --device-run "$O/virtual-quiet" --out "$O/verified-device.json"
```

### Timestamped partner FAU observations on the native audio device

The native DyaPlex device command accepts `--partner-face-socket PATH` for an authorized tracker on the same host. The process creates an owner-only Unix datagram socket and removes it at exit. The audio callback stays independent. The inference worker reads a bounded number of datagrams and passes the newest admissible observation through the existing dyadic conditioning interface. Adding the flag enables observation input. The default device mode continues to mask the partner face slots.

Each datagram is a UTF-8 JSON object with schema `vera-partner-fau-v1`, integer `sequence`, `capture_end_perf_s`, `frames`, and `valid`. Send one datagram per completed 80 ms interval, with two ordered 25 Hz rows and two Boolean validity flags. Each row has six values for the jaw rotation, the 24 values in `speech_ai.human.SEAMLESS_AUS` order, and 26 zero padding values. The sender supplies the FAUs on the preprocessed proxy scale of [−1, 1] using pre-session calibration for live input. The archived proxy used whole-recording statistics and is suitable here for replay. The receiver applies the transferred codec normalization and rejects nonzero padding or out-of-range FAUs. Use the same host's Python `time.perf_counter()` for capture seconds and stamp the end of the second frame's interval. The receiver stamps arrival when it reads the datagram and converts both clocks to device session time. It accepts data received by the inference admission time with source time at or before the audio capture end and age up to 150 ms. The latest explicitly invalid pair masks partner motion at that tick. Invalid rows advance the causal encoder as normalized zeros, and gaps in encoded sequence reset the encoder before the next eligible pair. Playback cancellation keeps available partner observations. The wire contract caps each packet at 8 KiB and the pending queue at eight observations.

The transferred frozen CPU encoder reused its causal left padding on all six test roles, including the recording prefixes before each frozen window. All 30,496 stage indices from 7,624 face tokens exactly matched both dense encoding and the archived token cache. The check included 250 invalid frames and 125 masked pairs. Cache size stayed at 61,888 bytes per session and CPU encoding p99 was 5.86 ms across 7,360 timed observations after warm-up. `live-partner-face-v1/encoder.json` records model and data hashes, per-role timings and validity. The run took 45.84 s and reached 602 MiB peak RSS.

The final private virtual device run received 65 datagrams from a paced publisher using archived partner FAU features and admitted 61 observations. All 244 admitted codes matched an independent dense reconstruction that reproduced the gap reset and invalid mask. One malformed packet, one duplicate, one expired observation and one explicit invalid pair were rejected. The first trial's intended late observation still had a valid 144 ms age at the audio capture boundary. Increasing the publisher delay from 250 to 430 ms produced the expiry in the second trial. Valid partner observations were admitted on two cancellation ticks. No packet queue drops, rejected playback pairs, actuator violations or commands more than 5 ms late occurred in the final run. Ingress p50/p99 was 6.83/15.13 ms on accepted observations and callback-to-ready p99 was 107.61 ms. The configured four-block hold remained in place. Command p99 was 0.71 ms after the estimated DAC timestamp. The independent monitor verified all 174,720 PCM samples within one LSB. `verified-device.json` joins the actual receiver/producer clocks and codes, and `demo/replay.mp4` shows the corresponding simulated face and callback playback. This evidence uses a timed archive publisher, virtual PortAudio and random-weight speech fixture. Physical camera synchronization and released-model conversation remain open.

All 67 shared and 24 NVIDIA tests passed. CPU work used no GPU allocation. `access.log` records that the exact PersonaPlex-7B and Audio2Emotion v3.0 weights still returned HTTP 401. After the released checkpoint is authorized and trained, add `--partner-face-socket runs/vera-partner-face.sock` to the native device command above and send features from the calibrated source. Use a fresh, short local socket path.

```sh
cd ~/vera
source scripts/vera_face_env.sh
R=runs/vera-face-20261202-jlian2
SRC="$R/live-partner-face-v1"
O="$R/live-partner-face-reproduction"
C=runs/dyaplex-laptop/codecs
GPU=.venv-gpu/bin/python
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1
mkdir "$O"
timeout 160 taskset -c 0-3 "$GPU" "$SRC/audit-encoder.py" --codecs "$C" --tokens "$R/face-tokens-expanded" \
  --prepared "$R/cohort-expanded-causal" --suite examples/vera-face-suite-jlian2.json --out "$O/encoder.json"
export VERA_TEST_FEATURE_FID=V00_S0062_I00000462_P0093 VERA_TEST_FEATURE_ROOT="$R/cohort"
W=data/seamless-motion/vera-face-20261202/$VERA_TEST_FEATURE_FID/audio-16k.wav
VERA_DYAPLEX_PORTAUDIO_SECONDS=6.4 timeout 115 taskset -c 8-15 bash "$SRC/run-virtual-features.sh" \
  --dyaplex-fixture "$W" "$O/virtual-features-expiry" "$R/cohort" "$C" "$R/tower-fixture-v2/best.pt"
"$GPU" "$SRC/audit-device.py" "$O/virtual-features-expiry" --prepared "$R/cohort" --codecs "$C" --out "$O/verified-device.json"
```

### Partner motion timing on the frozen DyaPlex suite

This follow-up freezes a 20-token, 1.60 s lag, equal to the existing compact motion context. `--partner-mode delayed --partner-delay-ticks 20` places each older partner row at the current destination tick. The matched arm uses `--partner-mode matched` with the same delay argument to match the validity support. Both arms require valid current and older observations, so the availability mask, warm-up, output clock, audio, seed and top-k match. The persisted source indices prove the delayed arm uses only earlier observations. `plan.json` records the two already-trained step-450 weights and frozen suite hashes. Both controls disable speech cross-attention. The masked control also blocks partner-to-agent motion attention in every layer.

The six held-out roles had 2,194 eligible partner rows per replay and every eligible input row differed between the aligned and delayed arms. With partner visibility, delay changed 6,780 of 9,008 generated code slots and the mean absolute realized jaw difference averaged 1.06° across roles. The 9,008 count includes edge tokens that contribute a decoded frame to the 95 s window. With partner motion masked, every sampled code, command and realized state was identical. All four arms played byte-identical stereo PCM and passed the actuator limits. The standalone `dyaplex infer` command also passed on a 3.2 s delayed clip.

| Checkpoint and input | Band-masked own-code CE | Speaking lip-peak F1 | Overlap lip-peak F1 |
| --- | ---: | ---: | ---: |
| Partner visible, aligned | 6.84432 | 0.524 | 0.448 |
| Partner visible, delayed | 6.84490 | 0.491 | 0.394 |
| Partner masked, aligned or delayed | 6.79306 | 0.487 | 0.382 |

The teacher-forced CE is weighted over 8,844 valid own-code targets, using the training mask and only complete codec pairs inside the scored interval. An initial rounded-boundary analysis is preserved in `teacher-forced/` and `verified-paired-delay-rounded-teacher.json`. The corrected scoring reports 2,440 speaking and 844 overlap targets. In the visible model, alignment reduced CE during speaking in all three conversations and increased it during listening in all three. Delaying the visible partner reduced overlap jaw versus FAU correlation in every conversation, by 0.013 to 0.142. Speaking jaw correlation changed in both directions. Peak F1 uses the frozen projected aperture reference and ±100 ms tolerance. These results show sensitivity to partner chronology. The three held-out conversations, one training seed, FAU proxy and small overall CE difference limit the quality conclusion. The audio is recorded and the training controls are speech-blind.

The corrected socket schema was rerun through the private virtual device. Both runs admitted 61 observations and reproduced all 244 verified codes. Both stayed within actuator limits and had zero commands more than 5 ms late. The first run retired a queued pair at cancellation and the repeat rejected zero pairs. Both independent virtual audio captures covered every sample, with correlations 0.9952 and 0.9975. The monitors contain non-bit-exact sections. The earlier `live-partner-face-v1/verified-device.json` contains the one-LSB monitor result. All 68 shared and 24 NVIDIA tests passed. No GPU workload was used. The two released weight requests still returned HTTP 401.

The evidence is under `partner-motion-delay-v1/`. `verified-paired-delay.json` has per-role checks and per-conversation CE, while `lip-events.json` preserves the event comparisons. The side-by-side `matched-left-delayed-right.mp4` has 106 frames and equal 5.30 s tracks. The two arms share the same audio and muted simulation pre-roll.

```sh
cd ~/vera
source scripts/vera_face_env.sh
R=runs/vera-face-20261202-jlian2
SRC="$R/partner-motion-delay-v1"
O="$R/partner-motion-delay-reproduction"
C=runs/dyaplex-laptop/codecs
S=examples/vera-face-suite-jlian2.json
GPU=.venv-gpu/bin/python
CPU=.venv-a2f-cpu/bin/python
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1
mkdir "$O"
cp "$SRC/plan.json" "$O/plan.json"
for arm in visible masked; do
  T=tower-released-input-speech-blind
  if [[ $arm == masked ]]; then T=tower-released-input-speech-and-partner-blind; fi
  for mode in matched delayed; do
    timeout 155 taskset -c 0-3 "$GPU" scripts/vera_face_suite.py --path dyaplex --speech-mode face-pilot \
      --provider cpu --partner-mode "$mode" --partner-delay-ticks 20 --tower "$R/$T/tower_000450.pt" \
      --tokens "$R/face-tokens-expanded" --codecs "$C" --suite "$S" --prepared "$R/cohort-expanded-causal" \
      --audio-root data/seamless-motion/vera-face-20261202 --hold 1.25 --out "$O/$arm-$mode"
  done
done
timeout 115 taskset -c 0-3 "$GPU" "$SRC/score-teacher-forced.py" --plan "$O/plan.json" --suite "$S" \
  --prepared "$R/cohort-expanded-causal" --tokens "$R/face-tokens-expanded" --out "$O/teacher-forced-full-pairs"
"$CPU" "$SRC/audit-delay.py" "$O" --tokens "$R/face-tokens-expanded"
"$CPU" scripts/vera_lip_events.py score --suite "$S" --prepared "$R/cohort-expanded-causal" \
  --projected "$R/heldout-observed-projected-v2" --a2f "$R/heldout-cpu-paced" --config "$R/lip-events-calibration.json" \
  --candidate "Visible aligned=$O/visible-matched" --candidate "Visible delayed=$O/visible-delayed" \
  --candidate "Masked aligned=$O/masked-matched" --candidate "Masked delayed=$O/masked-delayed" \
  --out "$O/lip-events.json"
```

## Authored dialogue affect on the frozen Audio2Face suite

Run `a2f-heldout-dialogue-affect-v1/` applies a fixed sequence of authored happy, neutral, sad and neutral cues to the released Claire graph. The sequence was fixed in `plan.json` before the full runs along with the graph and suite hashes. Both arms used the same six 30 s roles, CPU ORT 1.20.1 with six threads, seed 0, a warmed model, a 1.25 s playback hold and the full Samhita profile. The graph was frozen and Audio2Emotion was disabled in both arms. Source-clock cue times were 3, 10, 15 and 22 s. These cues are animation directions and do not label participants. The paired runs took 171.09 s and 167.39 s, with about 2.5 GiB process RSS each. The jobs used separate CPU affinities while running together, so these elapsed times establish reproduction cost only.

Playback WAV hashes, own-voice masks and controller phases matched within every role. Both commands and realized Sim motion were identical before the first cue. Joy and sadness controls first arrived at scheduled frames 255 and 975 at 60 Hz. The first command difference occurred at frame 255 in all six roles. Both arms supplied all 6,744 speaking-face frames and satisfied the final actuator position and rate bounds. Over the 1,527 samples at least 13 frames into a digital own-audio gap while a cue was active, every jaw and mouth command was zero. Five roles had qualifying samples. P0742 had none and its quiet-articulation result is unavailable. In the final neutral tail, after five seconds of decay, the highest remaining animation weight across all roles was 0.0038. Brow and mouth-corner command deltas peaked at 2.01 mm and 3.11 mm respectively.

| Controller phase | 60 Hz samples | p95 absolute jaw command change | p95 absolute realized lip-aperture change |
| --- | ---: | ---: | ---: |
| Speaking | 3,102 | 0.507° | 0.172 mm |
| Overlap | 3,642 | 0.633° | 0.184 mm |
| Listening | 3,078 | 0.000° | 0.025 mm |
| Silence | 1,428 | 0.000° | 0.042 mm |

The earlier frozen lip-event evaluator uses valid observed FAU and jaw projected onto Samhita and a ±100 ms peak-matching window. It partitions speech by archived source VAD, which differs from the controller phase table. Speaking F1 was .510 without authored cues and .518 with cues across 83 reference opening events. Overlap F1 was .386 and .421 across 22 reference events. Conversation-weighted speaking aperture MAE was 1.080 and 1.081 mm. Overlap MAE was .882 and .893 mm. The cue effect on the lip signal is measured, but three conversations and a projected FAU reference give limited evidence about articulation quality. Expressivity and appropriateness have no human ratings.

The 30 s wall-clock paced follow-up used the P0092 role, noise prefetch and a 1.00 s hold. Relative to the longer-hold trace, all 480,000 samples per playback channel and the full playback-relative animation-weight trace matched. Face data arrived before the deadline on all 705 digitally active frames, with 33.37 ms minimum lead. For all 1,860 commands, emission lateness p50/p95/p99/max was 0.55/0.99/1.20/3.04 ms, with zero >5 ms. Startup took 2.77 s, control took 31.31 s with the held tail, offline simulation took 2.01 s, and peak RSS was 2,509 MiB. This test uses the scheduled presentation clock as the audio timing reference. The 96 s CPU replay above establishes sustained performance at 1.10 s. This 1.00 s run establishes a single 30 s condition.

`verified-dialogue.json` contains per-role and per-phase physical results. `lip-events.json` includes reference counts, timing and conversation means. `paced-verification.json` independently recalculates deadline counts from the traces. `neutral-left-dialogue-right.mp4` contains a matched 5 s clip and 0.3 s muted physics pre-roll, decoded successfully with 106 video frames and synchronized 5.30 s tracks. `cue-and-articulation.png` shows the applied weights and motion on the same role. The stage reran 68 shared tests and 24 NVIDIA tests. The access check at 00:43 UTC December 7 returned HTTP 401 for the pinned PersonaPlex LM and the released A2E graph. An entitled local Hugging Face session remains required for the gated runs.

Reproduce with existing frozen inputs from the checkout root. Use an unused output directory. These commands run both CPU arms serially for convenience. Logs in the original run preserve the exact CPU affinities and timings.

```sh
source scripts/vera_face_env.sh
export PYTHONPATH="$PWD" MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1
R=runs/vera-face-20261202-jlian2
SRC="$R/a2f-heldout-dialogue-affect-v1"
O="$R/a2f-heldout-dialogue-affect-reproduction"
P="$R/cohort-expanded-causal"
A=data/seamless-motion/vera-face-20261202
S=examples/vera-face-suite-jlian2.json
CPU=.venv-a2f-cpu/bin/python
D=3:happy,10:neutral,15:sad,22:neutral
ROLE=V00_S0062_I00000462_P0092
PARTNER=V00_S0062_I00000462_P0093
mkdir "$O"
cp "$SRC/plan.json" "$O/plan.json"
for arm in neutral dialogue; do
  cues=()
  if [[ $arm == dialogue ]]; then cues=(--a2f-dialogue "$D"); fi
  timeout 260 taskset -c 0-7 "$CPU" scripts/vera_face_suite.py --suite "$S" --prepared "$P" \
    --audio-root "$A" --path a2f --provider cpu --threads 6 --hold 1.25 --affect-mode off \
    --warm-start "${cues[@]}" --out "$O/$arm"
  "$CPU" scripts/render_vera_face.py "$O/$arm/$ROLE" --start 6.4 --seconds 5 --size 256 --out "$O/demo-$arm"
done
"$CPU" "$SRC/audit-dialogue.py" "$O"
"$CPU" scripts/vera_lip_events.py score --suite "$S" --prepared "$P" \
  --projected "$R/heldout-observed-projected-v2" --config "$R/lip-events-calibration.json" \
  --a2f "$O/neutral" --candidate "Dialogue intent=$O/dialogue" --out "$O/lip-events.json"
timeout 90 taskset -c 0-7 "$CPU" nvidia-audio2face-audio2emotion/duplex.py \
  "$A/$ROLE/audio-16k.wav" "$A/$PARTNER/audio-16k.wav" --start 20 --seconds 30 --gain 15.848931924611133 \
  --provider cpu --threads 6 --hold 1.00 --dialogue "$D" --affect-mode off \
  --warm-start --prefetch-noise --paced --out "$O/dialogue-paced-100"
"$CPU" "$SRC/audit-paced.py" "$O"
cmp "$O/demo-neutral/mix.wav" "$O/demo-dialogue/mix.wav"
ffmpeg -nostdin -v error -i "$O/demo-neutral/replay.mp4" -i "$O/demo-dialogue/replay.mp4" \
  -filter_complex '[0:v][1:v]hstack=inputs=2[v]' -map '[v]' -map 0:a:0 \
  -c:v libx264 -pix_fmt yuv420p -c:a copy -movflags +faststart "$O/neutral-left-dialogue-right.mp4"
```

## Actuator dynamics and settling on the shared rig

`rig-phase-dynamics-v1/` analyzes the archived 60 Hz traces for six held-out roles across three conversations. The six arms are the released CPU Audio2Face graph with neutral and authored dialogue controls, static, coordinated loudness, and the speech-blind FAU-based DyaPlex pilot with and without the existing PCM articulation gate. Each comparison verifies role, window, command clock, admitted robot PCM and partner capture alignment. The two DyaPlex arms restore the same step-450 checkpoint. A2E was disabled in both A2F arms. These are comparisons of the recorded face controls and the rig response.

The phase masks come from the A2F two-channel controller. Each role includes 1,800 source-window samples and excludes the 1.25 s initial hold. A transition window spans one 50 ms block before and after a controller phase change and overlaps the other masks. The finite differences for velocity, acceleration and jerk use consecutive samples entirely within a mask and never cross roles. Native hinge and slider measurements are converted to degrees and millimeters. `metrics.json` includes per-role and pooled values for all 27 channels, sample counts, physical range use, near-endpoint use, signed position extrema, and the commands and simulations by hash.

| Arm | Speaking lip aperture p95 | Overlap lip aperture p95 | Listening lip aperture p95 | Silence lip aperture p95 | Transition jaw tracking MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| A2F neutral | 1.833 mm | 1.773 mm | 0.107 mm | 0.265 mm | 0.654° |
| A2F authored dialogue | 1.792 mm | 1.793 mm | 0.113 mm | 0.266 mm | 0.646° |
| Static | 0.000 mm | 0.000 mm | 0.000 mm | 0.000 mm | 0.000° |
| Loudness with coordinated lips | 1.705 mm | 1.747 mm | 0.005 mm | 0.027 mm | 0.410° |
| DyaPlex speech-blind | 1.442 mm | 1.478 mm | 1.418 mm | 1.415 mm | 0.247° |
| DyaPlex speech-blind with PCM gate | 1.444 mm | 1.483 mm | 0.163 mm | 0.371 mm | 0.237° |

All 36 role traces satisfied the actuator command position and slew limits. The neutral A2F jaw commanded at least 99% of the slew limit on 20.05% of the within-transition velocity samples, compared with 2.35% in speaking. Absolute jaw acceleration p95 at transitions was 10,313°/s² commanded and 4,873°/s² realized at this sampling rate. The neutral A2F lower-lip slider used 98.64% of its calibrated command span and 115.28% of that same span in measured speaking motion. That is a simulated travel measurement relative to the command calibration. Physical travel, velocity, acceleration and jerk limits require actuator calibration and encoder measurements. In each of the six neutral A2F roles, the strongest velocity correlation on contiguous speaking and overlap placed realized jaw motion one sample past the end of the command interval, about 33 ms after the command tick on the 60 Hz trace. The correlation was .973–.984. The scan describes simulated tracking and uses a 16.7 ms grid.

The independent 84 s paced A2F trace includes eight automatic cancellations. In each episode the final jaw and mouth commands settled to within 0.10° and 0.10 mm in 33–67 ms. The simulated jaw and mouth joints took 283–367 ms under the same thresholds. The test requires three consecutive in-tolerance samples and continued settling through the remainder of the first second, with no intervening admitted robot speech. The upper-lip or mouth corners were among the last channels to settle in every episode. The durable per-channel recovery measurements are in `metrics.json`. The difference between fast motion commands and slower rig settling makes it important to measure the physical joints separately on hardware.

`rig-phase-dynamics.png` shows the paired aperture and cancellation results. `cancellation-demo/replay.mp4` shows the sixth interruption with synchronized playback. It decoded successfully with 106 video frames and 5.30 s tracks, including 0.30 s of muted physics pre-roll. The paired analysis ran in under 3 s with approximately 116 MiB process RSS. It used CPU only. The earlier combined check mixed two MuJoCo builds and exceeded its numerical equality thresholds. The independent repeats use the same installed MuJoCo versions as the original paths, 3.3.3 for A2F and 3.17.0 for DyaPlex. Three A2F traces and all 12 DyaPlex traces repeated exactly in their original environments. The 12 DyaPlex traces also ran under A2F’s MuJoCo 3.3.3. Across 22,500 frames the largest difference was 0.000030° for a hinge or 0.000030 mm for a slider, using the combined maximum across both types. The largest aperture difference was 0.0000057 mm. The three `verification-*.json` files record case-level results. The regression runs passed 68 shared and 24 NVIDIA tests. As of the stage access check at 00:53 UTC, both exact gated model URLs returned HTTP 401.

Recompute from the saved trajectories with an unused output directory.

```sh
source scripts/vera_face_env.sh
export PYTHONPATH="$PWD"
R=runs/vera-face-20261202-jlian2
SRC="$R/rig-phase-dynamics-v1"
O="$R/rig-phase-dynamics-reproduction"
CPU=.venv-a2f-cpu/bin/python
DYA=.venv-gpu/bin/python
mkdir "$O"
"$CPU" scripts/vera_rig_dynamics.py --reference "$R/a2f-heldout-dialogue-affect-v1/neutral" \
  --candidate "a2f-dialogue=$R/a2f-heldout-dialogue-affect-v1/dialogue" \
  --candidate "static=$R/heldout-neutral" --candidate "loudness-lips=$R/heldout-loudness-lips-v2" \
  --candidate "dya-speech-blind=$R/heldout-speech-blind-matched" \
  --candidate "dya-speech-blind-gated=$R/dyaplex-playback-gate-v1/heldout-gated" \
  --interrupt "$R/auto-barge-in-sustained-paced" --out "$O/metrics.json"
"$CPU" "$SRC/verify.py" "$O/metrics.json" "$O/verification-a2f.json" --scope a2f
"$DYA" "$SRC/verify.py" "$O/metrics.json" "$O/verification-dyaplex.json" --scope dyaplex
"$CPU" "$SRC/verify.py" "$O/metrics.json" "$O/verification-dyaplex-on-a2f.json" --scope dyaplex-on-a2f
MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=2 \
  __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json \
  "$CPU" scripts/render_vera_face.py "$R/auto-barge-in-sustained-paced" --start 55.45 --seconds 5 \
  --size 256 --no-shadows --no-reflections --out "$O/cancellation-demo"
MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib" "$CPU" "$SRC/plot.py" "$O/metrics.json" "$O/rig-phase-dynamics.png"
```

## Shorter right context in the released Audio2Face graph

The standard Audio2Face v3.0 graph receives a one-second input window and uses its central 30 outputs at 60 Hz. The first output of a complete block normally requires 750 ms of right context and the last requires 267 ms. On the official Claire sample, changing the waveform after 0.90 s changed actuator targets in frames 15–44 at the standard setting. With a fixed 100 ms suffix replaced by zeros, those same frames were available at 0.90 s and stayed identical when the later waveform changed. The selected 150 ms mode made the same output range available at 0.85 s and ignored earlier-arriving samples beyond that cutoff. The incremental and single-chunk outputs were bit-identical within each setting. `prefix-all.json` records the content perturbations and clocks.

The replay-only `--experimental-right-pad-ms` keeps the standard output crop, sample timestamps, noise sequence and recurrent latent handoff. It gives the frozen graph the same input tensor shape, with the last part of each audio window zeroed. The collection clock waits only for the retained prefix. Every call masks the same suffix, including calls that already have those future samples buffered. This differs from the earlier experiment that changed the output crop. The default replay and device paths retain the original window. The experiment uses CPU or CUDA A2F with Audio2Emotion off.

### Validation and held-out quality

The pinned Claire model, seed 0, CPU ORT, six threads, frozen microphone gain and 1.25 s hold matched across the six 12 s validation roles. `plan.json` was frozen before validation. For each of speaking and overlap, it allowed at most 0.05 opening-event F1 loss and 0.10 mm aperture MAE increase versus the full context. It also required all speaking-face frames and zero actuator command violations. Every tested setting met those criteria. The selected 150 ms option was the largest candidate in the plan. It shortens maximum structural buffering to 600 ms. The selection did not use test clips.

| Context zeroed | Validation speaking F1 | Validation overlap F1 | Speaking MAE | Overlap MAE |
| --- | ---: | ---: | ---: | ---: |
| 0 ms | .451 | .552 | 0.646 mm | 0.684 mm |
| 50 ms | .423 | .552 | 0.650 mm | 0.683 mm |
| 100 ms | .432 | .533 | 0.658 mm | 0.677 mm |
| 150 ms | .472 | .533 | 0.659 mm | 0.664 mm |

On the six 30 s held-out roles, full and reduced context played byte-identical stereo PCM. Both provided all 6,744 controller speaking-face frames and met the actuator bounds. The frozen projected-FAU reference contributed 83 speaking and 22 overlap opening events. With 150 ms zeroed, held-out speaking F1 changed from .510 to .490 and overlap F1 from .386 to .433. Aperture MAE changed from 1.080 to 1.071 mm in speaking and from .882 to .888 mm in overlap. Both phases met the evaluation tolerance. These proxy differences come from three conversations per split. Human perceptual quality and A2E behavior remain unmeasured for the short context.

### Paced operation

The 16 s CUDA diagnostic used a 0.65 s playback hold and 150 ms zeroed context. All 597 speaking frames were ready by their scheduled time and zero commands exceeded 5 ms. The 96 s CUDA replay at the same setting had 0/3,153 speaking-face misses and 0/5,799 late commands. Emission lateness p50/p95/p99 was 0.57/1.23/1.76 ms and the minimum speaking-face lead was 33.85 ms. It matched all 1,536,000 source-relative played samples on each channel against the earlier 0.80 s full-context CUDA run. The median window took 48.62 ms, warm startup took 2.69 s, peak RSS was 1,297 MiB and peak sampled GPU use including display memory was 2,397 MiB at up to 59 °C. ORT profiled 814 CUDA and 233 CPU node executions. The changed graph inputs led to a p95 absolute lip-aperture difference of 0.330 mm on digitally active frames of this timing clip. The 150 ms hold reduction measures scheduled presentation in wall-clock replay.

The corresponding CPU run used a 0.95 s hold and delivered 0/3,153 speaking-face misses and 0/5,817 late commands in 96 s. Its matched full-context replay used 1.10 s. CPU p50/p95/p99 emission lateness was 0.55/1.01/1.11 ms, minimum speaking-face lead was 6.08 ms, median window compute was 262.82 ms and warm startup was 2.88 s. Peak RSS was 2,473 MiB. The 16 s CPU checkpoint had 0/597 missing speaking frames. The candidate CPU run used a disjoint affinity from parallel work. An initial CPU launch failed immediately because cores 36–43 are outside the server's active CPU set. The recorded retry used cores 8–15. Neither measured hold establishes a deadline guarantee.

The 12 s CUDA interruption diagnostic at 0.65 s passed 336 speaking deadlines and had zero late command ticks. The two cancellations discarded 24 nonzero queued audio blocks. Partner PCM matched the 0.80 s baseline throughout. Robot PCM matched outside the two 150 ms intervals where the shorter queue resumed earlier. All weights from the first cue were cleared in the middle epoch and only the scripted sadness animation cue was applied in the new final epoch. At the two cancellations, all jaw and lip commands settled within 50 ms and 0 ms. Independently measured MuJoCo settling took 317 ms and 17 ms under the same 0.10° or 0.10 mm tolerance. Timing and recovery use replay and simulator clocks.

The regression runs passed 68 shared and 25 NVIDIA tests. The exact gated PersonaPlex-7B and A2E graph URLs returned HTTP 401 at 01:00 UTC. `selection.json`, `heldout-check.json`, the per-role archives, the CPU and CUDA deadline audits, and `cuda-cancel-check.json` preserve the figures and matched input checks. `validation-quality.png` plots the acceptance margins. The first full-shading demo render reached its 70 s limit. The successful retry used a common 192 px Mesa render with shadows and reflections disabled. `full-left-short-right.mp4` has byte-identical source audio between the two views, 106 video frames and synchronized 5.30 s tracks including the muted pre-roll.

The video compares both control traces at the same presentation time. Reproduce from the checkout with the existing verified models, cohorts and replay references. Use a fresh output directory and keep the CUDA launches serial. CPU replays use the empty CUDA mask in the environment script. The CUDA wrapper checks physical GPU 0 and scopes the UUID and telemetry to each workload.

```sh
source scripts/vera_face_env.sh
export PYTHONPATH="$PWD"
R=runs/vera-face-20261202-jlian2
SRC="$R/a2f-right-padding-v1"
O="$R/a2f-right-padding-reproduction"
CPU=.venv-a2f-cpu/bin/python
A=data/seamless-motion/vera-face-20261202
E=examples/vera-face-suite-jlian2.json
V="$R/lip-events-validation-suite.json"
B="$R/a2f-heldout-dialogue-affect-v1/neutral"
N=nvidia-audio2face-audio2emotion
mkdir "$O"
cp "$SRC/plan.json" "$O/plan.json"
"$CPU" "$SRC/verify-prefix.py" "$A/samples/Claire_neutral.wav" "$O/prefix-all.json"
for k in 0 50 100 150; do
  timeout 150 taskset -c 0-7 "$CPU" scripts/vera_face_suite.py --path a2f --split val \
    --suite "$V" --prepared "$R/cohort-expanded" --audio-root "$A" --provider cpu --threads 6 \
    --hold 1.25 --warm-start --experimental-right-pad-ms "$k" --out "$O/validation-$k"
done
"$CPU" scripts/vera_lip_events.py score --split val --suite "$V" --prepared "$R/cohort-expanded" \
  --projected "$R/lip-events-validation-projected-v2" --config "$R/lip-events-calibration.json" --a2f "$O/validation-0" \
  --candidate "validation-50=$O/validation-50" --candidate "validation-100=$O/validation-100" \
  --candidate "validation-150=$O/validation-150" --out "$O/validation-events.json"
"$CPU" "$SRC/choose-padding.py" "$O"
MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib" "$CPU" "$SRC/plot-validation.py" "$O" "$O/validation-quality.png"
timeout 260 taskset -c 0-7 "$CPU" scripts/vera_face_suite.py --path a2f --suite "$E" \
  --prepared "$R/cohort-expanded-causal" --audio-root "$A" --provider cpu --threads 6 --hold 1.25 \
  --warm-start --experimental-right-pad-ms 150 --out "$O/heldout-150"
"$CPU" scripts/vera_lip_events.py score --split test --suite "$E" --prepared "$R/cohort-expanded-causal" \
  --projected "$R/heldout-observed-projected-v2" --config "$R/lip-events-calibration.json" \
  --a2f "$B" --candidate "Reduced context=$O/heldout-150" --out "$O/heldout-events.json"
"$CPU" "$SRC/verify-heldout.py" --run "$O" --reference "$B"
bash "$SRC/pace-cuda.sh" "$O/cuda-short" 16 .65 150
bash "$SRC/pace-cuda.sh" "$O/cuda-sustained" 96 .65 150
"$CPU" "$SRC/verify-pace.py" --reference "$R/a2f-noise-prefetch-080-sustained" \
  --candidate "$O/cuda-sustained" --out "$O/cuda-sustained-check.json"
timeout 136 taskset -c 8-15 "$CPU" "$N/duplex.py" "$R/sustained-own.wav" "$R/sustained-partner.wav" \
  --seconds 96 --paced --provider cpu --threads 4 --hold .95 --warm-start --prefetch-noise \
  --experimental-right-pad-ms 150 --out "$O/cpu-paced-96"
"$CPU" "$SRC/verify-pace.py" --reference "$R/a2f-noise-prefetch-110-cpu-sustained" \
  --candidate "$O/cpu-paced-96" --out "$O/cpu-paced-96-check.json"
VERA_RIGHT_PAD_OWN="$R/diagnostic-own.wav" VERA_RIGHT_PAD_PARTNER="$R/diagnostic-partner.wav" VERA_RIGHT_PAD_CPU_SET=0-7 \
  bash "$SRC/pace-cuda.sh" "$O/cuda-cancel" 12 .65 150 --cancel 2.85 --cancel 4.5 --dialogue 0:happy,5.3:sad
"$CPU" "$SRC/verify-cancel.py" "$O/cuda-cancel" "$O/cuda-cancel-check.json" --reference "$R/a2f-noise-prefetch-080-cancel"
```

## Shorter Audio2Face context through the PortAudio callback

`device_duplex.py --experimental-right-pad-ms 150` carries the previously selected prefix-only input into the face worker on the device clock. A2F remains frozen, Audio2Emotion is off for this setting, and ordinary device runs default to the full input window. The private PulseAudio test uses separate virtual devices for partner capture and robot playback. Recorded robot WAV blocks are admitted incrementally. The output-monitor recording is captured from the virtual sink independently of those submitted samples. Scheduling uses the PortAudio backend’s estimated DAC clock. The audio devices and the rig were simulated.

At a 0.95 s hold, the two 12 s scripted-cancellation runs delivered 363 speaking-face frames each, with 0 and 4 misses. Both independent monitor files matched all 207,200 submitted samples. The repeat’s four misses occurred after the second restart, with the next face window becoming ready 60.5 ms after the first missed deadline. The matching full-window 1.10 s control had 0/354 face misses, and all 209,600 samples matched its monitor. On 118 mutually presented source blocks, the 0.95 s case saved 150.02 ms median source-to-estimated-DAC time. The 1.00 s scripted-cancellation trial had one miss in 360 frames. The 1.05 s trial delivered all 357 frames, and all 208,800 samples matched the monitor. Every one of these short scripted-cancellation trials emitted all commands within 5 ms of estimated presentation and muted the old PCM at both cancellations. The new transport counters identify epoch, late and full-mailbox rejections separately. The instrumented scripted-cancellation runs each rejected two retired-epoch writes and zero late or full-mailbox writes.

### Synchronizing the stimulus and draining the device

In the initial 84 s candidate trial, the harness started partner playback before A2F startup completed. As a result the authored partner stream reached capture about 1.2 s ahead of its file timeline. Four of eight episodes fired at that timing. Starting the partner stream from the first observed callback restored all eight authored events. The readiness marker is written by the controller outside the audio callback. The fixture uses a 0.90 s delay after the marker and verifies the resulting alignment by comparing captured PCM with the authored partner source. The detector and its thresholds are unchanged.

The first synced 21 s and 84 s measurements recovered all annotated interruptions, but their independent monitors differed on up to two final 50 ms audio blocks. PortAudio reported no status error at those final blocks. Closing the measured session now keeps the output stream active with explicit silent blocks for the negotiated device output latency plus one 50 ms block. The silence stays outside the 60 Hz command and source metrics. In the 21 s repeat the drain made the independent monitor bit-exact across all 352,000 samples. All 756 speaking-face frames met the estimated playback deadline, and zero commands were more than 5 ms late. Both authored interruptions fired. The backend reported an output underflow on its first quiet callback.

The pre-drain sustained run finished its audio capture. Editing the launcher while it was running caused its final shell parsing to fail. The saved monitor capture was recovered with the same correlation and sample alignment code and verified independently. `recover-monitor.py` preserves that postprocessing command. The complete run logs and raw captures remain available.

### Sustained device results

The final matched stimulus ran for 84 s, with separate virtual PulseAudio servers and disjoint CPU affinities per arm. Both arms checked all eight authored interruptions and verified that resumed speech had face data on time. Decision latency from aligned captured onset was 253.6–254.8 ms across both arms. The next callback applied cancellation and the estimated pulse-device presentation followed the decision by 65.5–66.2 ms. Each arm had one startup underflow flag on its first quiet callback and no late or full transport rejection. The shorter configuration delivered all 3,024 speaking-face frames and all 5,100 commands met the 5 ms deadline. Minimum speaking-face lead was 122.15 ms. Command lateness p50/p95/p99 was 0.45/0.73/1.27 ms. Six CPU threads took a median 239.5 ms per face window, with 2.89 s startup and 2,332 MiB peak RSS.

| CPU PortAudio setup | Recorded robot source | Missing speaking face frames | Commands more than 5 ms late | Independent PCM match |
| --- | ---: | ---: | ---: | ---: |
| Full window, 1.10 s hold | 84 s | 0 / 2,976 | 0 / 5,106 | 1,360,800 / 1,361,600 |
| 150 ms masked, 1.00 s hold | 84 s | 0 / 3,024 | 0 / 5,100 | 1,360,000 / 1,360,000 |

The reduction was 99.96 ms median across 992 mutually presented robot source blocks. Sixteen source blocks differed as cancellation changed admission and restart timing, and were excluded from the paired latency calculation. The candidate showed 39.2 s speaking, 12.4 s listening, 11.2 s overlap, 21.8 s silence and 0.4 s interrupted. The baseline monitor still differed on one block at the end of the longer hold. The candidate’s monitor matched across all 1,360,000 samples at one fixed integer offset. The port retains the full-window default. The 1.00 s candidate has sustained evidence for synchronized automatic interruptions, while the scripted trials show why extending this timing claim to every device session would be premature.

`auto-demo/replay.mp4` shows the first automatic interruption from the aligned 21 s trial. FFprobe verified 106 video frames and synchronized 5.30 s tracks with the physics pre-roll. `device-cancellations.png` shows the scripted shorter-hold variant. `sustained-drain-paired.json` contains the matched latency and independent monitor results. The stage passed 68 shared and 27 NVIDIA tests. An entitled Hugging Face credential is still needed for the two release gates. The latest pinned PersonaPlex LM and Audio2Emotion graph requests both returned HTTP 401.

Reproduce the 84 s PortAudio result with private virtual devices. Use new output paths. The final experiment created the two sessions on disjoint affinities. Running them in sequence also verifies both configurations.

```sh
source scripts/vera_face_env.sh
export PYTHONPATH="$PWD"
R=runs/vera-face-20261202-jlian2
SRC="$R/a2f-right-padding-device-v1"
O="$R/a2f-right-padding-device-reproduction"
I="$R/auto-barge-in-sustained-inputs"
CPU=.venv-a2f-cpu/bin/python
mkdir "$O"
for setting in "100 1.00 150 0-7" "110 1.10 0 8-15"; do
  read -r id hold pad cores <<< "$setting"
  out="$O/sustained-$id-drain"
  VERA_VIRTUAL_HOLD="$hold" VERA_VIRTUAL_ORT_THREADS=6 VERA_VIRTUAL_PREFETCH_NOISE=1 \
    VERA_VIRTUAL_BARGE_IN=1 VERA_VIRTUAL_SYNC_PARTNER_DELAY_S=.90 VERA_VIRTUAL_RIGHT_PAD_MS="$pad" \
    VERA_VIRTUAL_DEVICE_TIMEOUT=112s timeout -k 10 125 taskset -c "$cores" \
    bash scripts/vera_portaudio_virtual.sh "$I/robot.wav" "$I/partner.wav" "$out"
  "$CPU" "$SRC/audit-device.py" "$out" "$I/robot.wav" "$out-audit.json"
  "$CPU" "$R/verify-auto-barge-in.py" --inputs "$I" --case "$out/device" --out "$out-barge.json"
  "$CPU" "$SRC/audit-monitor-drift.py" "$out" "$out-monitor-windows.json"
done
"$CPU" "$SRC/compare-sustained.py" "$O" "$O/sustained-drain-paired.json"
```

For the scripted comparison, use `$R/diagnostic-own.wav` and `$R/diagnostic-partner.wav` and leave the automatic barge-in and partner sync variables unset. Use a 65 s outer timeout and run the 1.10 s full-context and 0.95 s reduced-context arms to fresh paths named `manual-110` and `manual-095-v2`. Call `compare-manual.py "$O" "$O/manual-paired.json"` to match active source blocks. For the short automatic demo, reuse the sustained command with `I="$R/auto-barge-in-inputs"` and render the new device trace with `scripts/render_vera_face.py --start 5.8 --seconds 5 --size 192 --no-shadows --no-reflections`.

## Source and use terms

Seamless Interaction sources are CC BY-NC 4.0. Keep the provided audio and derivatives for authorized noncommercial research with attribution. The asset list, resampling and hashes are in `audio-fetch.log` and `selected-face-download.log`. A2F v3.0 uses the NVIDIA Open Model License. The Claire graph and sidecars came from revision `b74132732fd9a9d29b237bec193ded64c9745e91` and `a2f-fetch.log` records hashes. Official Claire WAVs came from NVIDIA Samples `a2d0150`. A2E's gated license restricts use to A2F animation. RAVDESS is attributed to Livingstone and Russo under CC BY-NC-SA 4.0 and was only represented by the historical calibration here. No new RAVDESS inputs were fetched. The upstream code pins are PersonaPlex `3428dfd95309a7f3c84fd93259ded0f810d1ff91` and GestureLSM `f52ac2f53dd1b99beb74bbcdbdf1a98118a36a70`. Keep acquired assets on the data disk and honor their separate model and dataset terms.

- [DyaPlex v1](https://arxiv.org/html/2606.03874v1), [PersonaPlex model](https://huggingface.co/nvidia/personaplex-7b-v1), [PersonaPlex code](https://github.com/NVIDIA/personaplex), [GestureLSM](https://github.com/andypinxinliu/GestureLSM).
- [Seamless Interaction](https://github.com/facebookresearch/seamless_interaction), [SPECTRE](https://github.com/filby89/spectre), [FLAME](https://flame.is.tue.mpg.de/), [RAVDESS](https://zenodo.org/records/1188976).
- [A2F v3.0](https://huggingface.co/nvidia/Audio2Face-3D-v3.0), [A2E v3.0 license](https://huggingface.co/nvidia/Audio2Emotion-v3.0), [SDK](https://github.com/NVIDIA/Audio2Face-3D-SDK), [official samples](https://github.com/NVIDIA/Audio2Face-3D-Samples), [ORT CUDA](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html), [CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/).
