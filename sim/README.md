# VERA head sim

A MuJoCo model of the serviceable VERA head (the sim face from Xingrui's CAD) with 16 servo channels. You give it
channel values in a fixed normalised range and get back rendered frames or an mp4. You don't need
to know the joint angles. Model internals, placeholders and open questions are in
[NOTES.md](NOTES.md).

## Quick start

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone -b samhita/sim git@github.com:Akshaj1234512/vera.git
cd vera
sim/setup.sh        # .venv (Python 3.11) + install + mesh export + model build + tests, ~2 min, no sudo

# a 3 s trajectory (jaw talking at 2 Hz), then render it with your audio muxed in
.venv/bin/python -c "import numpy as np; t = np.arange(90) / 30; a = np.zeros((90, 16)); a[:, 11] = 0.5 * (1 - np.cos(4 * np.pi * t)); np.save('talk.npy', a)"
.venv/bin/python sim/tools/play.py talk.npy --fps 30 --audio speech.wav --out sim/out/talk.mp4
```

`speech.wav` is any audio file of yours (ffmpeg reads most formats). Leave out `--audio` for a silent clip.

## Install

Needs [uv](https://docs.astral.sh/uv/) and `ffmpeg` on your PATH (only `play.py` needs ffmpeg). Rendering is headless (EGL).
`sim/setup.sh`, run from anywhere in the clone, does everything and is safe to re-run:

1. creates `.venv` at the repo root with uv (Python 3.11; uv downloads it if it is missing),
2. `uv pip install -e "sim[test]"` (the `test` extra includes the `tools` extra needed for step 3),
3. `sim/tools/export_meshes.py`: exports the meshes from `cad/hero-head/serviceable-head/` to `sim/assets/serviceable/meshes/` (not in git, ~1 min),
4. `sim/tools/build_mjcf.py`: rebuilds `sim/faces/face_c_serviceable.xml` and its `.tuning.json` (both in git; the rebuild should leave them unchanged),
5. runs `pytest sim/tests` (55 tests, ~15 s).

All tools default to paths relative to the repo root (`sim/tools/repo_paths.py`), so they run with no path arguments.
The model in `sim/faces/face_c_serviceable.xml` needs the exported meshes, so run `setup.sh` (or step 3) once after cloning.
`cad/` is Xingrui's CAD and is read-only for the sim.

## Channels

All values are normalised. **Bipolar** channels take [−1, 1], where 0 = neutral. **Unipolar** channels take [0, 1],
where 0 = rest. Values are mapped linearly onto each joint's range, piecewise about neutral. So for an
asymmetric range, −1 and +1 reach different angles, and 0 is always neutral. Values outside the range are clipped.
"Left" and "right" are the **robot's** own (+x = robot's left, −y = out of the face, +z = up).
Both sides use the same sign convention.

| # | channel | kind | −1 (or 0) | +1 (or 1) | +1 means |
|---|---|---|---|---|---|
| 0 | `neck_yaw` | bipolar | 30° to the robot's right | 30° to the robot's left | turn toward the robot's left ¹ |
| 1 | `neck_pitch` | bipolar | 20° down | **16° up** | look up ¹ ² |
| 2 | `neck_roll` | bipolar | 12° toward the right | 12° toward the left | tilt toward the robot's left (crown moves left) |
| 3, 4 | `eye_yaw_L`, `eye_yaw_R` | bipolar | 15° right | 15° left | look toward the robot's left |
| 5, 6 | `eye_pitch_L`, `eye_pitch_R` | bipolar | 11° down | 11° up | look up |
| 7, 8 | `blink_L`, `blink_R` | unipolar | open | closed (shutter 52°) | close the lid |
| 9, 10 | `brow_L`, `brow_R` | bipolar | 4° down | 4° up | raise ³ |
| 11 | `jaw` | unipolar | closed | open 18° | open the mouth |
| 12 | `lip_upper` | unipolar | rest | 2.4 mm out | full stroke (lip pushes out of the face) |
| 13 | `lip_lower` | unipolar | rest | 2.2 mm out | full stroke (rides on the jaw) |
| 14, 15 | `corner_L`, `corner_R` | unipolar | rest | 3 mm up | full stroke (mouth corner moves up) |

1. **Neck yaw and pitch ranges are placeholders.** We are waiting for Xingrui's numbers and use ±30° yaw and ±20° pitch until then.
2. Pitch is asymmetric. The neck four-bar reaches a toggle (branch point) at 17.85° up, so the up side stops at 16°.
   +1 therefore means 16° up and −1 means 20° down.
3. The brow pivots near its inner end. "Raise" lifts the outer tip, which is the farthest point from the pivot. The short inner end dips slightly.

The joint signs were not taken from part names. When `HeadEnv` is created, it applies a small value to each joint
and checks which way a point on the moving part travels in world coordinates. The points are the chin, the crown, the iris centre,
the lid edge, the brow tip, and the lip and corner sliders. The results are stored in `env.signs`, with details in `env.sign_check`.
Two came out negative: `neck_pitch` and `eye_pitch` (a positive joint angle tips the face/eye down).

Because the sign convention is the same on both sides, equal values on `eye_yaw_L` and `eye_yaw_R` give parallel gaze. To converge
the eyes, send `eye_yaw_L = −a, eye_yaw_R = +a`. For pitch, blink, brow and corner, equal values on L and R give mirror-image motion.

## Python API

```python
from vera_sim import HeadEnv          # set MUJOCO_GL=egl before this for headless rendering

env = HeadEnv(control_dt=1/30)        # each step() advances 1/30 s of simulated time
pos = env.reset()                     # neutral, settled; returns the 16 normalised positions
pos = env.step({"jaw": 0.6, "eye_yaw_L": 0.3, "eye_yaw_R": 0.3})   # dict: unnamed channels keep their last command
pos = env.step([0.0] * 16)            # or a length-16 vector in channel order
rgb = env.render("front")             # (600, 960, 3) uint8
env.channel_names                     # the 16 names, in order
```

- `step()` returns the **reached** positions, not the commanded ones. The servos are simulated as position servos
  with full dynamics, including gravity and the linkages. They settle in about 0.1 s.
- **Slew-rate limit (on by default, placeholder):** each servo's target moves toward your command at most **full range per 0.1 s**.
  A full jaw open takes 0.1 s to command plus about 0.1 s to settle. We have no servo speed specs, so 0.1 s was chosen to match the tuned settle time.
  Change it with `HeadEnv(slew_time=0.2)`, per channel with `HeadEnv(slew_time={"jaw": 0.15})` (unnamed channels stay at 0.1 s),
  or turn it off with `slew_time=None`. `env.servo_targets()` gives the slewed targets in channel units.
- `render(camera, width=960, height=600, show_unplaced_neck=False)`: the camera can be `front`, `three_quarter`, `side`,
  `eyes` or `mouth`. The first three are fixed in the world, so neck motion is visible. `eyes` and `mouth` follow the head.
  The maximum size is 1920×1200.
- Every render shows the pupils as dark markers, so you can see where the eyes are looking.
- **Neck meshes:** 32 of the neck's CAD meshes (the "V5" base, yaw table, cranks, pushrods and parts of the pitch carrier)
  are not at their joints in the current export. They are all stacked at one point. These meshes are **hidden by default**, so the head
  appears to float above a partial neck bracket. Pass `show_unplaced_neck=True` (or `--show-unplaced-neck` to play.py) to draw
  them anyway. The neck *motion* is still correct; only these meshes are wrong. **The neck meshes are pending a re-export from Xingrui.**
- The same input always gives the same output (the sim is deterministic).

## Driving the head with `play.py`

`sim/tools/play.py` takes a (T, 16) trajectory as `.npy` or `.csv`, with one row per video frame, and writes an mp4.

```bash
# make a 3 s test trajectory: nod, talk, blink once
.venv/bin/python - <<'EOF'
import numpy as np
fps = 30; t = np.arange(3 * fps) / fps
a = np.zeros((len(t), 16))
a[:, 1] = 0.5 * np.sin(2 * np.pi * t / 3)              # neck_pitch
a[:, 11] = 0.5 * (1 - np.cos(2 * np.pi * 2 * t))       # jaw, 2 Hz
a[:, 7] = a[:, 8] = np.abs(t - 1.5) < 0.1              # blink_L, blink_R
np.save("talk.npy", a)
EOF

MUJOCO_GL=egl .venv/bin/python sim/tools/play.py talk.npy --fps 30 --out sim/out/talk.mp4
MUJOCO_GL=egl .venv/bin/python sim/tools/play.py talk.npy --fps 30 --out sim/out/talk.mp4 --audio speech.wav --camera mouth
```

- A CSV can have a header row naming the channels, in any order. You can name only some of them, and missing channels stay at 0:
  ```
  jaw,eye_yaw_L,eye_yaw_R
  0.0,0.2,0.2
  0.4,0.2,0.2
  ```
  Without a header, the CSV must have 16 columns in channel order.
- Each row is held for 1/fps s. The video is T/fps s long. With `--audio`, the audio is muxed in as AAC and cut to the video length.
- `--out` defaults to `sim/out/<trajectory name>.mp4`. Other options: `--camera`, `--width/--height` (both even), `--show-unplaced-neck`, `--slew-time S` (placeholder slew limit,
  default 0.1; 0 turns it off), `--positions-out reached.npy`
  (saves the reached positions, shape (T, 16)), and `--model`.
- **Abrupt commands are fine with the slew limit on.** The linkages are loop constraints. With the default limit, the pins stay within 0.05 mm
  even when every channel jumps to a random full-range value every 20 ms (worst 0.024 mm). If you turn the limit off, those jumps open
  them to about 0.09–0.11 mm, so then send smooth trajectories.

## Known limits

The sim uses placeholder masses, servo gains, slew rate and neck ranges, and it has no servo torque limits. These are listed in NOTES.md. The open questions
for the CAD are under "Ask Xingrui" there.
