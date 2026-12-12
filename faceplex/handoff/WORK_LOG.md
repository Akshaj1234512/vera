# FacePlex work log

## 2026-12-11 · Codex · Phase 0

- Created root `AGENTS.md` and `CLAUDE.md`, `faceplex/handoff/`, `faceplex/.gitignore`, and `faceplex/requirements.txt`. Set up `faceplex/.venv` on the server with Python 3.10.12 and MuJoCo 3.17.0.
- Imported Kian’s base XML, full-face builder, demo, and 21 referenced assets from `6f5b1ef` under `faceplex/simulator/`. The demo loads the generated `head_full.xml` by default and exercises all 27 actuators. See [README.md](README.md) for the build, viewer commands, and recording.
- Ran `faceplex/.venv/bin/python faceplex/simulator/demo.py --headless`. All 27 joints moved and settled back to neutral. Both eyes were covered during the closed portion of each blink. There were no self-contacts in the scripted sequence or 162 joint-limit configurations. The validation log is `faceplex/outputs/kian-full-face-validation.log`. The demo recording is `faceplex/outputs/kian-full-face-demo.mp4` and shows actuator motion without speech audio.
- Pushed the simulator source and the 45.5-second demo to `rishabh-faceplex` in commits `9ff3b2b` and `982cec6`. The generated XML and skins are local build outputs.

## 2026-12-11 · Codex · Finalize the Phase 0 checkout

- Removed the retired rig, videos, and comparison scratch files. The handoff now documents Kian’s setup as the sole Phase 0 workflow. Updated the rig and builder comments to describe the local inputs while retaining the scan credit.
- Rebuilt the full-face model and confirmed that both generated skins match their previous hashes. The headless demo passed with 27 actuators and zero self-contacts across 162 joint-limit configurations. The tracked Kian recording remains at `faceplex/outputs/kian-full-face-demo.mp4`.
- Published the cleanup to `rishabh-faceplex` at Rishabh’s request.

## 2026-12-11 · Codex · Phase 1 controls and visualization

- Reused the demo’s `HeadController` for clipped named commands and neutral. Added `faceplex/simulator/motion.py` for NPZ trajectory loading and interpolation, `playback.py` for interactive replay, headless MP4, audio, and comparison, and `examples.py` to save clips from the existing choreography. The [simulator guide](../simulator/README.md) describes inputs and commands.
- Verified all 27 channels in the example suite, named control and limits, neutral defaults, interpolation against the physics clock, and interactive replay on a virtual display. Verified both audio MP4s with `ffprobe`. Their audio and video both start at zero and last 4 seconds. The recordings are in `faceplex/outputs/phase1/` as `head-and-jaw.mp4`, `eyes-and-brows.mp4`, `expressions-and-combined.mp4`, `audio-timing.mp4`, and `comparison.mp4`. The comparison uses full jaw amplitude on the left and half amplitude on the right. The prerecorded audio is a timing example, with independent scripted jaw motion.
- Published the Phase 1 tools and setup notes to `rishabh-faceplex`. The generated trajectories and videos are in the server’s `faceplex/outputs/phase1/` directory.
- Committed the five Phase 1 MP4s so both agents can access the same examples from `rishabh-faceplex`. Use `examples.py` to regenerate the trajectory files locally.
