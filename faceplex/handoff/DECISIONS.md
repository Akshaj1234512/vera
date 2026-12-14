# FacePlex decisions

## 2026-12-11 · Phase 0 · Approved by Rishabh in chat

- Use `faceplex/handoff/` for the shared project brief, decision log, and work log. The two agents use the same files and update them under their own names. Root `AGENTS.md` and `CLAUDE.md` point to these files.
- Consult Rishabh on implementation or workflow decisions regardless of workspace access level. He decides when each new task starts. He clarified that agents should ask follow-up questions about decisions and run the commands needed for approved work without asking about each command.
- Put only large downloads and artifacts on the data disk in the appropriate directory. The server’s `~/vera` checkout points to `/media/Data/vera/rthakur`. Small files can stay in their normal locations.
- Use Kian’s existing 27-actuator full-face rig as the sole simulator for Phase 0. Its mesh makes jaw articulation visible and provides the independent face controls the project needs. Keep the retargeting adaptor separate from the model.
- Use the existing rig and builder from `6f5b1ef` with only the required source assets under `faceplex/simulator/`. Use MuJoCo 3.17.0 for the generated rig’s neutral keyframe and generate the full-face XML and skins locally.
- Use a close frontal camera angle for the Phase 0 recording so the mouth, cheeks, brows, and eyelids are visible. Publish the recording on `rishabh-faceplex` so Rishabh can access it from GitHub.

## 2026-12-11 · Phase 1

- Store uniformly sampled visualization trajectories in NPZ files with named actuator columns, native rig units, and a source frame rate. Use one fixed camera and physics timeline for side-by-side comparisons.
- Use FFmpeg to attach one prerecorded audio track to the rendered timeline. Interactive MuJoCo trajectory playback runs silently, and synchronized audio is available when playing the MP4.
- Rishabh approved speech-specific mouth articulation as a requirement for FacePlex on Kian’s head. Evaluate lip closure for sounds like /m/, /b/, and /p/, rounding and spreading within the rig’s range, and transitions timed to the speech. The hand-timed one-phrase probe serves as a visual reference for evaluating later motion.

## 2026-12-11 · Phase 2

- Use the paired UniLS-Talk release for real motion. Fetch only the indexed participant records needed for the pilot, and keep the source data and prepared arrays under `data/faceplex/phase2/` on the data disk.
- Use UniLS’s verified 108-column layout at 25 Hz, preserving native FLAME axes and uncentered head motion. Keep two mono audio tracks and both released speaking masks on the same timeline. The paper leaves the exact FacePlex preprocessing for real recordings unspecified.
- Freeze the validation pair and two test pairs in `faceplex/real_motion/pilot.json`. Preserve upstream split labels while reserving published evaluation participants from training and validating the selected manifest for ID overlap.

## 2026-12-12 · Phase 4.5 · Approved by Rishabh in chat

- Test the full pretrained UniLS generator and its XLS-R encoder on two existing recorded conversations for the Phase 4.5 evaluation. Rishabh approved downloading up to 1.59 GB of pretrained weights to the data disk. The run uses existing samples and inference only.

## 2026-12-12 · Phase 5 · Approved by Rishabh in chat

- Train the V0 MLP on S0030 and S0033 only, starting with a single approved training conversation. Preserve the frozen splits and Phase 4.5 masks. Hold unsupervised jaw and expression neutral in simulator reviews. Lip-sync supervision remains blocked.

## 2026-12-12 · Phase 6 · Approved by Rishabh in chat

- Reproduce the pretrained synthetic speaking-data pipeline as a five-conversation pilot after one short test. Rishabh approved the 849,504,286-byte official PLRS evaluation checkpoint on Jiachen's data disk. Larger runs require a successful quality gate.

## 2026-12-12 · Phase 7 · Approved by Rishabh in chat

- Generate the small SemReact pilot and preserve the existing lip-sync restriction. Rishabh approved Qwen's official 4-bit 14B GGUF (8.99 GB) and Kokoro-82M (327 MB) on Jiachen's data disk. Keep jaw and expression supervision masked and leave model training for later approval.

## 2026-12-13 · Phase 7.5 supervision policy

- Keep jaw and expression targets masked. PLRS may rank candidates diagnostically. Closure, release and acoustic timing require independent validation against predeclared geometry and holdout criteria before enabling supervision.
- VOCASET is the preferred independent candidate. Track separate single-speaker articulation and verified dyadic listening supervision. Multiface is a native-geometry reference pending a validated correspondence to FLAME 2020.

## 2026-12-13 · Phase 8 · Approved by Rishabh in chat

- Advance the architecture and masked pilot without reopening an extensive lip-sync investigation. The Phase 7.5 gate yielded no verified VOCASET jaw or expression targets. Revisit sample-level alignment, closure and separable coefficient eligibility before Phase 10 full training.
- Keep the fixed UniLS-Talk head/gaze masks and allow only the verified SemReact analytic head offsets already marked valid. Synthetic speaking sequences stay diagnostic. Use verified labels and recorded PersonaPlex states during the Phase 8 pilot. Phase 9 will handle reaction decisions.

## 2026-12-13 · Phase 9 · Approved by Rishabh in chat

- Train the reaction and speaking/listening heads on cached SemReact features with a causal 25-state memory. Keep whole dialogues and their motion realizations in one split. Use a bounded coverage extension for the missing speaking tilt and keep the existing jaw and expression masks.
- Use independent verified labels to diagnose the generator separately from the router. Retain the failed automatic reaction result in the pilot report. Full-data training and further motion optimization remain pending.

## 2026-12-13 · Phase 10A · Approved by Rishabh in chat

- Prepare and verify expanded real, speaking and SemReact data. Start around 100 conversations for each synthetic source. Use controlled pilots and report resource measurements before proposing the long Phase 10B run.
- Revisit VOCASET fit convergence and distinguish timed mouth opening from exact lip contact. Enable jaw and expression supervision only for independently validated samples and coordinates. Preserve the 25 Hz model, the 27-actuator head, the adaptor and the frozen PersonaPlex checkpoint.
- Use matched held-out MLP, all-idle and ground-truth reaction comparisons. Any extra temporal loss remains a documented experiment pending held-out evidence. Phase 10B requires explicit approval.

## 2026-12-13 · Phase 10A.2 · Approved by Rishabh in chat

- Keep coefficient and exact-contact masks, and test supervised lower-face geometry independently. VOCASET is a single-speaker geometry source, with the original subject partition and disjoint sentence IDs. Preserve the 25 Hz model, the existing physical adaptor and Kian's simulator dynamics.
- Test validation-only routing thresholds and controlled motion continuation before comparing on held-out samples. Train a short integrated pilot. Full-scale Phase 10B remains outside this approval.

## 2026-12-13 · Phase 10B · Approved by Rishabh in chat

- Run 12,000 optimizer steps at effective batch 64 on the expanded masked corpus and validated VOCASET geometry. Keep PersonaPlex frozen, keep the original asymmetric denoising budgets, and preserve the Kian simulator and physical adaptor. Save validation checkpoints in a persistent tmux run.
- Continue articulation from acoustic and geometric supervision with separate verified near-close and release targets. Keep unsupported channels and short unresolved contacts masked. Measure the offline 280 ms frontend separately from the 100 ms limited-lookahead frontend.
- Select reaction thresholds and models on validation alone. Keep the 100,000-step run and Phase 11 outside this approval.

## 2026-12-14 · Phase 10B visual-quality repair · Approved by Rishabh in chat

- Rishabh inspected the Phase 10B videos and rejected them as visually unconvincing: mouth motion is too weak and head motion is jerky. Pause Phase 11 until the earlier project objectives are visibly and quantitatively convincing.
- Reopen the completed Phase 0–10B output quality assessment, inspect actual rendered clips, make targeted fixes and verify on Kian. Keep Kian's stock 27-actuator simulator, original V3 checkpoint, and licensed datasets intact. Treat any separately calibrated mouth/head postprocessor as a documented experiment rather than a faithful FacePlex component or completed solution.

## 2026-12-14 · Phase 10B quality continuation · Approved by Rishabh in chat

- Continue repairing Phase 0–10B until the visual and scientific objectives are convincingly met; specifically do not advance to Phase 11. The new temporal acoustic mouth model, disjoint validation, conservative locked Kian correction, head and speaking-state experiments are recorded in [quality repair](../quality_repair/README.md).
- Preserve original V3 and stock 27-actuator Kian. Keep experimental model weights, license-restricted VOCASET meshes and private video outputs on Jiachen's ignored data disk. No result is permitted to claim exact phoneme sync, natural blinking or successful reactions without actual independent evidence and visual review.
- The temporal mouth model and locked retarget control were selected without accessing the old test. Once audit/test metrics were inspected, do not modify their locked parameters. A later tapered-offset post-lock hypothesis remains exploratory because no unused utterance-disjoint VOCASET sentence IDs remain to validate its deployment tradeoff independently.
- Offline stereo voice-activity turn state can replace the unreliable speaking/listening bit while maintaining learned semantic categories. The separate multi-scale semantic router pilot missed the event-recall criterion and must not replace V3. Procedural gestures that increased validation head error were discarded. Natural blink quality is still a simulator limitation.
