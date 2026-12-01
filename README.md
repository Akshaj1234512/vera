# VERA speech-motion: G/R, DyaPlex and Audio2Face

Models that make a robot head move while it talks and listens. Everything drives the same
simulated face rig (MuJoCo, 27 joints: neck, eyes, brows, lids, jaw, lips, cheeks, nose, chin).

## What's here

| Folder | What it is |
| --- | --- |
| `speech_ai/` | **G/R model.** G turns human face motion + conversation audio into robot joint motion; R predicts what an observer would read from that motion and is used to train G. [Details](speech_ai/README.md) |
| `dyaplex/` | Reproduction of the DyaPlex paper (full-duplex speech → motion), feeding the G/R replay path. [Details](dyaplex/README.md) |
| `nvidia-audio2face-audio2emotion/` | NVIDIA's Audio2Face-3D + Audio2Emotion networks driving the rig, as an alternative to DyaPlex. Runs on a laptop CPU. [Details](nvidia-audio2face-audio2emotion/README.md) |
| `rig/` | The robot head model (`robotic_head_rig.xml`) all of the above drive. |
| `runs/`, `data/` | Saved models, demo videos and the data they came from. |
| `tests/`, `scripts/`, `examples/` | Unit tests, GPU/smoke scripts, example config files. |
| `EXPERIMENTS.md` | Full results, caveats and what is still blocked. |
| `Speech.pdf` | The original spec. |

## Quick start

```sh
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m speech_ai --help     # G/R commands
.venv/bin/python -m dyaplex --help       # DyaPlex commands
```

Run everything from the repo root. GPU-only steps are in `requirements-gpu.txt` and
[`dyaplex/GPU_RUNBOOK.md`](dyaplex/GPU_RUNBOOK.md).

## Demos

- G/R on the rig: [`runs/gr-v2/demo-g-full/replay.mp4`](runs/gr-v2/demo-g-full/replay.mp4) (full face) and [`demo-g-fixed`](runs/gr-v2/demo-g-fixed/replay.mp4) (neck pitch locked)
- DyaPlex end-to-end on the rig: [`runs/dyaplex-e2e/rig/rig.mp4`](runs/dyaplex-e2e/rig/rig.mp4)
- Audio2Face / DyaPlex comparisons: [`nvidia-audio2face-audio2emotion/demos/`](nvidia-audio2face-audio2emotion/demos/)

Current status: motion and audio are real (Seamless Interaction data); observer votes are still
synthetic, and nothing has run on hardware yet. See `EXPERIMENTS.md`.
