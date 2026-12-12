# Simulator controls and visualization

Run the commands below from the VERA repository root with `faceplex/.venv` installed. Build the full-face model once with `faceplex/.venv/bin/python faceplex/simulator/tools/add_face_bones.py`.

## Controls and trajectory playback

```bash
faceplex/.venv/bin/python faceplex/simulator/demo.py
faceplex/.venv/bin/python -m faceplex.simulator.playback --actuators
faceplex/.venv/bin/python -m faceplex.simulator.examples faceplex/outputs/phase1
faceplex/.venv/bin/python -m faceplex.simulator.playback faceplex/outputs/phase1/head-and-jaw.npz
```

The first command opens the Control panel for manual sliders. On macOS use `faceplex/.venv/bin/mjpython` for trajectory playback or for `demo.py --demo`.

```python
from faceplex.simulator.motion import load_head

head = load_head()
head.set("jaw", 0.20)
head.set_many({"eyelid_l": 0.78, "eyelid_r": 0.78})
head.neutral()
```

These calls set MuJoCo position targets in `head.data.ctrl`. The simulation moves the corresponding joints when stepped. Targets outside the rig limits are clipped. `--actuators` lists every actuator and joint with its limits, units, and axis.

Use `np.savez(path, actuators=names, targets=values, fps=25)` to supply a trajectory. `names` is a list of unique actuator names. `values` has one row per frame and one column per name in the same order. Use radians for hinges and metres for slides. Omitted actuators receive neutral targets. The viewer interpolates targets on the physics clock. The first pose starts at time zero and the last target holds for the final frame interval.

## Headless MP4 recording and audio

FFmpeg is required for recordings. Use these settings to render with Mesa software OpenGL on Jiachen’s server:

```bash
export MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json LP_NUM_THREADS=2

phase_dir=faceplex/outputs/phase1
speech=data/seamless-motion/vera-face-20261202/samples/Claire_neutral.wav

faceplex/.venv/bin/python -m faceplex.simulator.playback "$phase_dir/head-and-jaw.npz" --output "$phase_dir/head-and-jaw.mp4"
faceplex/.venv/bin/python -m faceplex.simulator.playback "$phase_dir/jaw-timing.npz" --audio "$speech" --output "$phase_dir/audio-timing.mp4"
faceplex/.venv/bin/python -m faceplex.simulator.playback "$phase_dir/jaw-timing.npz" "$phase_dir/jaw-timing-half.npz" --audio "$speech" --output "$phase_dir/comparison.mp4"
```

`--fps` sets the video frame rate. Each input trajectory retains its own source frame rate. Comparison panels follow argument order and share a fixed camera, lighting, and playback clock. Shorter trajectories hold their final target. Audio starts at video time zero and is trimmed or padded to the rendered duration. Play the MP4 to hear it in sync. The example WAV is an existing server sample used to check audio timing. Its scripted jaw controls are independent of the speech.

From the Mac checkout of `rishabh-faceplex`, pull and open the [recorded comparison](../outputs/phase1/comparison.mp4):

```bash
git pull --ff-only
open faceplex/outputs/phase1/comparison.mp4
```

## Motion covered by the demos

| Clip | Controls and positive directions |
|---|---|
| `head-and-jaw.mp4` | Jaw opens. Neck yaw turns toward the robot’s left for shakes. Neck pitch dips the chin for nods. |
| `eyes-and-brows.mp4` | Eyelids close independently for blinks and winks. Eye yaw turns left and pitch looks down. Brows rise independently. |
| `expressions-and-combined.mp4` | Neck roll lifts the left ear. Upper lips lift, lower lips drop, mouth corners pull up and out, cheeks raise, nostrils flare out, the nose wrinkles, and the chin moves forward. The clip combines expression controls with jaw, gaze, and neck motion. |

The rig has no independent tongue, jaw slide, lip-pucker, or lower-eyelid actuator. It has no blushing channel. Smile, frown, and squint use combinations of the existing controls. These clips illustrate actuator motion. Speech-driven lip-sync and reaction timing belong to later phases.

## One-phrase articulation check

[Watch “Oh my gosh”](../outputs/phase1/articulation/oh-my-gosh.mp4) at normal speed and then half speed. The panels use identical jaw targets. The right panel adds hand-timed lip and mouth-corner targets.

Audio excerpt from Meta’s [Seamless Interaction Dataset](https://huggingface.co/datasets/facebook/seamless-interaction), licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The excerpt was trimmed, amplified, synchronized to the animation, and replayed at half speed.
