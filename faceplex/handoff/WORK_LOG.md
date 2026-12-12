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

## 2026-12-11 · Codex · Diagnose Samhita’s mouth opening

- Compared the current Samhita rig against the existing Kian full-face build from `6f5b1ef`, for which `simulation/tools/add_face_bones.py` generates a 27-actuator `head_full.xml`. A 20° command settled at 20.00° on Samhita and 19.99° on Kian. The distance between upper and lower lip skin landmarks changed by 0.279 mm and 32.920 mm respectively. The stills show minimal visible opening on Samhita and a clear mouth opening on Kian. The landmark distances are a mesh deformation measure.
- Kian’s 27 actuators each reached at least 99.9% of a separate midrange test command. The pose grid includes neutral, jaw open, smile, and eyelid closure. The staged pose and actuator checks cover the simulator only. Contemporary prerecorded speech can be inspected in the archived 8-second side-by-side Audio2Face clip from the same commit.
- Open `faceplex/outputs/samhita-vs-kian-jaw-and-expression.jpg` and `faceplex/outputs/samhita-vs-kian-full-face.mp4` on the server. Reproduce the pose check with `.venv-gpu/bin/python faceplex/outputs/.jaw-eval.QXpYfu/jaw_probe.py` using Mesa EGL (`MUJOCO_GL=egl`, `EGL_PLATFORM=surfaceless`, `LIBGL_ALWAYS_SOFTWARE=1`, and `__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json`). The existing MuJoCo 3.17.0 environment loaded both rigs. The Phase 0 MuJoCo 3.3.3 environment rejects the generated Kian model because its neutral keyframe has 11 entries for 27 joints.
- Recommendation awaiting Rishabh’s decision: adopt the existing Kian full-face variant as the FacePlex simulator target. The comparison used an isolated copy of the model and left the FacePlex target selection as recorded in the project brief.

## 2026-12-11 · Codex · Switch to the Kian full-face simulator

- Imported the existing base XML, full-face builder, demo, and 21 referenced assets from `6f5b1ef` under `faceplex/simulator/`. The base XML, builder, and assets match upstream. Adapted the demo to load the generated model by default and exercise all 27 actuators, including smile, frown, lip shaping, cheek and nose movement, and neck roll. The active simulator does not depend on `samhita_sim/`, which holds the earlier reference.
- Updated `faceplex/requirements.txt` and the server’s `faceplex/.venv` to MuJoCo 3.17.0. The build creates `head_full.xml` and the two full-face skins locally, with ignore rules in `faceplex/.gitignore`. See [README.md](README.md) for the build and viewer commands.
- Ran `faceplex/.venv/bin/python faceplex/simulator/demo.py --headless`. All 27 joints moved and settled back to neutral. Both eyes were covered during the closed portion of each blink. There were no self-contacts in the scripted sequence or 162 joint-limit configurations. The validation log is `faceplex/outputs/kian-full-face-validation.log`. The demo recording is `faceplex/outputs/kian-full-face-demo.mp4` and shows actuator motion without speech audio.
- Published the simulator source and setup changes to `rishabh-faceplex` at Rishabh’s request, with the generated model and demo recording initially on the server only.

## 2026-12-11 · Codex · Publish Kian’s full-face demo

- Added the existing 45.5-second `faceplex/outputs/kian-full-face-demo.mp4` to `rishabh-faceplex` and linked it in the handoff. The source recording was verified with `ffprobe`.
