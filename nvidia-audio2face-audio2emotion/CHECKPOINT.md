# Continuation checkpoint (NVIDIA A2F-3D / A2E on Samhita's rig)

Branch `rishabh-dyaplex`. Laptop only (M4, 16 GB, CPU): as of 2026-11-30 the user said not to use the
Lexi server. NVIDIA work lives in `nvidia-audio2face-audio2emotion/`; speech_ai and rig/ are imported, not edited.

## 2026-11-30: the two NVIDIA models combined for VERA (`vera.py`, `emotion.py`, `listener.py`)
- **A2E calibration** (`results/a2e_calibration.json`): RAVDESS speech (1440 acted clips, 24 actors) cached
  with NVIDIA's raw logits; bias + temperature fit on actors 1-12, scored on actors 13-24, plus a 0.5
  confidence gate. Raw A2E is 80% accurate on acted emotion but reads calm speech as sad 61% of the time;
  calibrated: neutral recall 0.53 -> 0.86, calm->sad 61% -> 21%. What reaches A2F on held-out actors:
  spurious emotion on neutral speech 0.34 -> 0.07, correct-emotion weight 0.34 -> 0.39 (signal/spurious 1.0 -> 5.8).
  On real conversation (Seamless test speakers) "sad" as top class 33% -> 12%. Cost: sadness rarely passes
  from voice (RAVDESS sad recall 0.93 -> 0.48; NVIDIA's sad clips -> no emotion), so sadness must come from
  the dialogue state. Raw A2E "sad" correlates with the speaker's *closed jaw* (r -0.34): it tracks quiet,
  low-effort speech, not sad faces. The gate (0.5) was read off the curve; the train-actor sweep has no sharp
  knee, so the gated test numbers may be slightly optimistic.
- **Listening face from the partner's voice: not supported by data** (`results/listening_face.json`, 40
  held-out listeners, 675 windows): partner A2E -> listener's measured smile r 0.05-0.10 (95% CI includes 0),
  no better than partner loudness (0.08); the partner's *measured face* -> listener smile r 0.23 [0.11, 0.34].
  Mimicry follows what the listener sees, so a listening expression needs a camera. Mirroring is off by default.
- **Learned listener** (`listener.py`, `results/listener_eval.json`): GRU on causal partner-audio features,
  287 train / 88 val / 42 test listeners (Seamless naturalistic; 16.6 h). Test F1 0.10-0.12 (3 seeds) vs random
  at the same per-listener counts 0.09-0.10 and the pause rule 0.075 (below random 0.083); at stricter
  thresholds 1.3-2.5x random. A 2-layer/64 GRU did not help (val F1 0.123 vs 0.125). Real but modest.
- **Engine** (`vera.py`): TTS HOLD 0.95 s; A2E (calibrated, gated) on the talking channel only; emotion policy
  (dialogue state 50/50 with own-voice A2E; idle neutral); learned or rule listener; neck/blinks composed at
  display time. Demos: `demos/vera_vs_sdk_default.mp4` (raw A2E paints everyday talk sad/fearful, VERA stays
  neutral), `demos/vera_turns.mp4` (joy/anger clips pass, "sympathetic" dialogue label while listening).
  `--realtime`: wall-clock pacing, A2E in a worker thread (3 ONNX threads), display-deadline check.
  REAL-TIME RESULT PENDING an idle machine (first try was with DyaPlex jobs on all cores: fell behind).

## Done and verified
- Audio2Emotion v3.0 runs for real (license accepted 2026-11-27 on RishbobT): ONNX inference + SDK
  windowing / per-frame post-processing (`a2e.py`), wired into `run.py --a2e` and live `stream.py --a2e`
  (causal window; SDK centers it, which needs 1.9 s of future audio). Results: `results/a2e_eval.json`.
- A2F-3D v3.0 runs for real: NVIDIA's `network.onnx` via ONNX Runtime CPU, SDK pipeline ported to Python
  (`a2f.py`). Fast ARKit solver = scipy bvls to 4e-9, ~19x faster than per-frame scipy (0.10 vs 1.9 ms/frame).
- Rig sim (`rig.py`): 27 actuators, speed limits, 2 ms physics, time-based stepping (audio sync),
  skinned landmarks matching MuJoCo's own skinning to 0.1 um.
- Four retargets (`retarget.py`); `landmark` is best (transfer r 0.94-0.95, no clipping, jerk equal to the
  simple maps after `smoothing_sweep` set its temporal weight to 1.0) and the default.
- Streaming engine bit-identical to offline (`stream.py check`); headless real-time mode verified
  (0.68 s mean / 0.91 s p95 sound-to-face delay on CPU).
- Behaviors A2F lacks (`behavior.py`): head motion matched to Seamless human statistics, blinks,
  listening nods, own-voice gating. Rules, not learned models.
- Experiments in `results/`: seamless_identities, capabilities, corpus, retarget_compare, smoothing_sweep, listening_eval, seamless_au, dyaplex_compare (+ dyaplex_clip_activity),
  emotion_sweep, robustness, seeds, latency, low_latency_crop, streaming, realtime, head_motion.
- Demo videos (git-ignored, regenerate with run.py): `outputs/demo/*compare.mp4` (4 methods),
  `outputs/conversation/dyaplex_vs_a2f.mp4` (DyaPlex's e2e conversation, side by side).

## Key findings
1. Lip sync is real and generalizes: on 8 unseen conversational Seamless speakers A2F jaw vs measured
   jaw-drop r = 0.50 (loudness baseline 0.25); mouth AUs 0.34-0.39; upper-face AUs ~0 (A2F's brows/lids
   are plausible but not predictive of the person's). Claire transfers best (mouth-AU r 0.31 vs Mark
   0.25, James 0.21; `seamless_identities`), hence the default.
2. Latency is the main obstacle for full duplex: 0.27-0.75 s lookahead is built into the network
   (cropping later frames destroys quality); compute is not the problem (0.21x real time on CPU).
   For the robot's own TTS it is a playback hold (~0.95 s measured worst case), so it adds directly to
   VERA's response time when speech is generated in real time (PersonaPlex).
3. A2F is a speaking-face model only: no head motion, no blinks, no listening behavior, mouths any
   audio it gets (noise, partner bleed at -12 dB) -> feed it only the robot's TTS.
4. The rig limits the lower face more than any model: max lip parting ~2.2 mm, mouth corners 1.6 mm,
   jaw moves both lips together (upper lip carries jaw weight in the skin). Brows/lids are fine.
5. Emotion conditioning (10 emotions) is strong and survives onto the rig; output is deterministic in
   practice (seeds r > 0.999).
6. Audio2Emotion: right on 4/7 labeled clips, 0.30x real time; its effect on the rig points the right
   way (cosine 0.88 vs the true label) but is ~1/3 the size. On everyday speech it says "sad" for
   50-55% of inferences (`a2e_bias`), so for VERA, emotion should come from dialogue state, not A2E.
7. Listening: rule-based backchannel nods do not beat random timing against real listeners
   (`listening_eval`: precision/recall 0.07/0.07 vs 0.20/0.14), matching VERA's earlier cue-rule result.
   This is the strongest argument for a hybrid: A2F for the speaking face, a learned dyadic model
   (DyaPlex's role) for listening.
8. DyaPlex comparison: DyaPlex's only rig result (jaw r 0.31) is on a clip in its overfit training set
   where the agent is silent 98% of the window; no fair quality comparison exists until DyaPlex is
   trained at scale. Role-wise, DyaPlex targets dyadic listening + speaking + body; A2F covers the
   speaking face (better than DyaPlex's tiny model can) and nothing else.

## Blockers
- Live MuJoCo viewer (`stream.py live`) could not be opened from the agent session (GUI); the
  headless `realtime` mode is the verified path.
- NVIDIA fine-tuning (latency, robot-specific output) needs Linux + Docker + CUDA GPU; Lexi was
  unreachable (ssh timeout, likely VPN).

## Next steps (priority order)
1. Real-time check of `vera.py --realtime` on an idle machine; if frames miss their deadline, raise
   `--a2e-every` or drop A2E threads (emotion is slow; A2F frames are not).
2. Dialogue-state emotion: hook the dialogue manager / PersonaPlex text to `--dialogue` labels (sadness and
   sympathy must come from here; calibrated voice A2E almost never passes sadness).
3. Listening face: needs the partner's face (camera), not voice (`listening_face.json`). A partner-face ->
   listener-AU model can be trained on Seamless (both people's AUs are measured) and plugged into the policy.
4. Listener timing is only modestly above random; more data (all ~4000 h of Seamless) or richer features
   (Mimi codes, prosody slopes) and DyaPlex's dyadic model are the routes. Keep `listener.py train` as the benchmark.
5. Latency: A2F lookahead (0.95 s hold) still adds to VERA's response time; fine-tuning on shorter right
   context needs a CUDA GPU (not this laptop).
6. Rig: lip-parting capability is ~2 mm; propose skin-weight / mouth-slit changes to Samhita (her files).
