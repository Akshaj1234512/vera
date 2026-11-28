# Continuation checkpoint (NVIDIA A2F-3D / A2E on Samhita's rig)

Branch `dyaplex-rishabh-tests`, local commits only (push at the very end, as asked). Work only inside
`rishabh/nvidia-audio2face-audio2emotion/`; everything else (DyaPlex, speech_ai, samhita_sim) is read-only
and imported, never edited. Laptop only (M4, 16 GB, CPU). Lexi is allowed if reachable (own files only,
home vs /data split) but ssh timed out on 2026-11-27 (likely needs the Berkeley VPN).

## Done and verified
- A2F-3D v3.0 runs for real: NVIDIA's `network.onnx` via ONNX Runtime CPU, SDK pipeline ported to Python
  (`a2f.py`). Fast ARKit solver = scipy bvls to 4e-9, ~19x faster than per-frame scipy (0.10 vs 1.9 ms/frame).
- Rig sim (`rig.py`): 27 actuators, speed limits, 2 ms physics, time-based stepping (audio sync),
  skinned landmarks matching MuJoCo's own skinning to 0.1 um.
- Four retargets (`retarget.py`); `landmark` is best (transfer r 0.94-0.97, no clipping) and the default.
- Streaming engine bit-identical to offline (`stream.py check`); headless real-time mode verified
  (0.68 s mean / 0.91 s p95 sound-to-face delay on CPU).
- Behaviors A2F lacks (`behavior.py`): head motion matched to Seamless human statistics, blinks,
  listening nods, own-voice gating. Rules, not learned models.
- Experiments in `results/`: corpus, retarget_compare, seamless_au, dyaplex_compare (+ dyaplex_clip_activity),
  emotion_sweep, robustness, seeds, latency, low_latency_crop, streaming, realtime, head_motion.
- Demo videos (git-ignored, regenerate with run.py): `outputs/demo/*compare.mp4` (4 methods),
  `outputs/conversation/dyaplex_vs_a2f.mp4` (DyaPlex's e2e conversation, side by side).

## Key findings
1. Lip sync is real and generalizes: on 8 unseen conversational Seamless speakers A2F jaw vs measured
   jaw-drop r = 0.50 (loudness baseline 0.25); mouth AUs 0.34-0.39; upper-face AUs ~0 (A2F's brows/lids
   are plausible but not predictive of the person's).
2. Latency is the main obstacle for full duplex: 0.27-0.75 s lookahead is built into the network
   (cropping later frames destroys quality); compute is not the problem (0.21x real time on CPU).
3. A2F is a speaking-face model only: no head motion, no blinks, no listening behavior, mouths any
   audio it gets (noise, partner bleed at -12 dB) -> feed it only the robot's TTS.
4. The rig limits the lower face more than any model: max lip parting ~2.2 mm, mouth corners 1.6 mm,
   jaw moves both lips together (upper lip carries jaw weight in the skin). Brows/lids are fine.
5. Emotion conditioning (10 emotions) is strong and survives onto the rig; output is deterministic in
   practice (seeds r > 0.999).
6. DyaPlex comparison: DyaPlex's only rig result (jaw r 0.31) is on a clip in its overfit training set
   where the agent is silent 98% of the window; no fair quality comparison exists until DyaPlex is
   trained at scale. Role-wise, DyaPlex targets dyadic listening + speaking + body; A2F covers the
   speaking face (better than DyaPlex's tiny model can) and nothing else.

## Blockers
- Audio2Emotion v3.0: gated on Hugging Face; account RishbobT has not accepted the license (the user
  must click accept; I must not). `a2e.py` is ready; run `run.py --a2e` once weights exist.
- Live MuJoCo viewer (`stream.py live`) could not be opened from the agent session (GUI); the
  headless `realtime` mode is the verified path.

## Next steps (priority order)
1. After A2E access: download, run `experiments.py` with `use_a2e=True` on the corpus (emotion track vs
   the clip's labeled emotion), compare A2E-driven vs manual emotion on the rig.
2. Reduce landmark-retarget jerk (1559 vs ~930 for au/direct): tune `smooth`, or add a min-jerk filter
   matched to actuator bandwidth; re-run retarget_compare.
3. Hybrid for VERA's full duplex: A2F for the robot's own TTS face + listening/backchannel from VERA's
   G/R cue models (speech_ai) instead of the simple pause rule; evaluate on Seamless pairs.
4. If latency must drop: fine-tune with NVIDIA's Audio2Face-3D-training-framework on shorter right
   context (needs a GPU; Lexi if reachable).
5. Rig: lip-parting capability is ~2 mm; propose skin-weight / mouth-slit changes to Samhita (her files).
