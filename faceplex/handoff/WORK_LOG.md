# FacePlex work log

## 2026-12-11 · Codex · Phase 0

- Restored `samhita_sim/demo_expressions.py`, `samhita_sim/robotic_head_rig.xml`, and `samhita_sim/human_head_skin.skn` from `origin/main`. All three Git blob hashes match upstream.
- Created root `AGENTS.md` and `CLAUDE.md`, `faceplex/handoff/`, `faceplex/.gitignore`, and `faceplex/requirements.txt`. Installed MuJoCo 3.3.3 using `uv` in `faceplex/.venv` on the server with Python 3.10.12.
- Ran the original script directly with `--demo --loop` on a temporary virtual display, then repeated it with a close frontal viewer camera. The demo loaded 27 actuators and played neutral, smile, frown, surprise, squint, and disgust. The MP4 and run log are at `faceplex/outputs/samhita-original-demo.mp4` and `faceplex/outputs/samhita-original-demo.log` on the server.
- Follow the commands in [README.md](README.md) to run the demo or work the full set of sliders. The MP4 is silent because the original demo has no audio. The Mac checkout is outside this Codex session.

## 2026-12-11 · Codex · Publish the Phase 0 recording

- Added the existing `faceplex/outputs/samhita-original-demo.mp4` to `rishabh-faceplex` at Rishabh’s request. Open it directly in a video player. The run log and other generated outputs stay ignored.
