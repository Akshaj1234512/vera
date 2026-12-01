# VERA speech-motion: the G/R model

Makes a robot head move naturally in conversation, even when some of its joints are missing.
It drives a simulated face rig (MuJoCo, 27 joints: neck, eyes, brows, lids, jaw, lips, cheeks, nose, chin).

- **G (generator)** takes the last 500 ms of human face motion, both speakers' audio, which joints the
  robot has, and the robot's current pose, and outputs the robot's next 500 ms of joint motion. This is
  the model that runs on the robot.
- **R (interpreter)** predicts what an observer would read from the robot's motion (e.g. "acknowledging",
  "neutral"). It is only used to train and score G, so G keeps the meaning when it has to swap gestures.

## What's here

| Folder | What it is |
| --- | --- |
| `speech_ai/` | All model, training, simulation and demo code. Full command list in [speech_ai/README.md](speech_ai/README.md) |
| `rig/` | The robot head model (`robotic_head_rig.xml`) G drives. |
| `runs/`, `data/` | Saved models, demo videos and the data they came from. |
| `tests/`, `examples/` | Unit tests and example config files. |
| `EXPERIMENTS.md` | Full results, caveats and what is still blocked. |
| `Speech.pdf` | The original spec. |

## Quick start

```sh
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m speech_ai --help
```

Run everything from the repo root.

## Demos

- Full face: [`runs/gr-v2/demo-g-full/replay.mp4`](runs/gr-v2/demo-g-full/replay.mp4)
- Neck pitch locked (G substitutes other gestures): [`runs/gr-v2/demo-g-fixed/replay.mp4`](runs/gr-v2/demo-g-fixed/replay.mp4)
- Overview video: [`runs/gr-v2/vera-gr-speech-demo.mp4`](runs/gr-v2/vera-gr-speech-demo.mp4)

Current status: observer votes are synthetic (a rule-based observer) and nothing has run on
hardware yet. See `EXPERIMENTS.md`.
