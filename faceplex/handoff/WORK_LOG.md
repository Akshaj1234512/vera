# FacePlex work log

## 2026-12-11 · Codex · Phase 0

- Restored `samhita_sim/demo_expressions.py`, `samhita_sim/robotic_head_rig.xml`, and `samhita_sim/human_head_skin.skn` from `origin/main`. All three Git blob hashes match upstream.
- Created root `AGENTS.md` and `CLAUDE.md`, `faceplex/handoff/`, `faceplex/.gitignore`, and `faceplex/requirements.txt`. Installed MuJoCo 3.3.3 using `uv` in `faceplex/.venv` on the server with Python 3.10.12.
- Ran the original script directly with `--demo --loop` on a temporary virtual display, then repeated it with a close frontal viewer camera. The demo loaded 27 actuators and played neutral, smile, frown, surprise, squint, and disgust. The MP4 and run log are at `faceplex/outputs/samhita-original-demo.mp4` and `faceplex/outputs/samhita-original-demo.log` on the server.
- Follow the commands in [README.md](README.md) to run the demo or work the full set of sliders. The MP4 is silent because the original demo has no audio. The Mac checkout is outside this Codex session.

## 2026-12-11 · Codex · Publish the Phase 0 recording

- Added the existing `faceplex/outputs/samhita-original-demo.mp4` to `rishabh-faceplex` at Rishabh’s request. Open it directly in a video player. The run log and other generated outputs stay ignored.

## 2026-12-11 · Codex · Recover Samhita’s manual actuator demo

- Reviewed the preset recording and counted 12 actuators addressed by the preset definitions. Traced Samhita’s simulator commits and the VERA demo site credit. Her source video shows the MuJoCo Control sliders being operated manually. The repo history contains the recording and the interactive viewer, with no separate Samhita-authored automated actuator test located.
- Restored `samhita_sim/demo_video.mov` from Samhita’s commit `ee32c7830ef65ff7281b7a33e048d10c90ead3da`. The 2:43 H.264 recording matches upstream blob `c68377ad08f935288fa17a88cec06f2be24b1aed`. Restored Samhita’s original `.gitignore` from `9dee3cf` so the recording remains on the server. Open the MOV in a video player or use the viewer command without `--demo --loop` for manual controls.

## 2026-12-11 · Codex · Publish Samhita’s walkthrough

- Added `samhita_sim/demo_video.mov` to `rishabh-faceplex` at Rishabh’s request. The committed video uses Samhita’s original bytes. Pull the branch and open the MOV in a video player.
