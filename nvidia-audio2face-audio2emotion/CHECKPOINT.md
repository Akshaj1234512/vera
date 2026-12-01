# Continuation checkpoint (NVIDIA A2F-3D / A2E on Samhita's rig)

Branch `dyaplex-rishabh-tests`, local commits only (the user said not to push). Work only inside
`rishabh/nvidia-audio2face-audio2emotion/`; everything else (DyaPlex, speech_ai, samhita_sim) is read-only
and imported, never edited. Laptop only (M4, 16 GB, CPU). Lexi is allowed if reachable (own files only,
home vs /data split) but ssh timed out on 2026-11-27 (likely needs the Berkeley VPN).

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
1. A2E on more labeled speech (7 NVIDIA clips so far; "sad" bias on everyday speech): try
   `emotion_contrast` / `max_emotions` / `emotion_strength` settings, and decide whether VERA should
   take emotion from A2E or from its dialogue state (e.g. PersonaPlex text), which A2F accepts directly.
2. Hybrid for VERA's full duplex: A2F for the robot's own TTS face + a *learned* listener model for
   when to nod/look (DyaPlex trained at scale, or G with PersonaPlex features). Rules failed
   (`listening_eval`); re-use that script as the benchmark (precision/recall vs real listener nods).
3. If latency must drop: fine-tune with NVIDIA's Audio2Face-3D-training-framework on shorter right
   context. It needs Linux + Docker + a CUDA GPU with >= 6 GB (not this laptop; Lexi if reachable).
   The same framework could train on robot-specific targets (Samhita actuator trajectories).
4. Rig: lip-parting capability is ~2 mm; propose skin-weight / mouth-slit changes to Samhita (her files).
