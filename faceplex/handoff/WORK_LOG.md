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
