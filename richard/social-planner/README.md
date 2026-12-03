# Slow-channel planner: fast articulators stream, G plans the social channels

**Branch:** `richard/social-planner` (Richard). Everything is in `richard/social-planner/`. Rishabh's code is imported unchanged from `$RISHABH_CODE`, the root of a `rishabh-gr-model` checkout.

## Why

Rishabh's `EXPERIMENTS.md` found G much flatter than the human motion it imitates. In the demo window:

| Channel | G | Retarget |
| --- | --- | --- |
| Jaw | 1.6° | 13.6° |
| Eyelids | 2.7 mm | 11.9 mm |
| Neck yaw | 12° | 25° |

The cause is that G forecasts the next 500 ms with a squared-error loss, so it regresses to the mean, worst for speech articulators that change with every syllable. His suggested next step:

> let fast articulators (jaw, lips) follow the streaming retarget at frame rate, and let G plan only the slower social channels (neck, gaze, brows, lids)

This folder implements and evaluates that split.

## What it does

- **Fast channels** (8): `jaw_open`, the 6 lip channels and `chin_protrude`. They follow the retargeted human/teacher stream frame by frame, with a configurable latency (`--delay-frames`, default 1 frame = 50 ms). They use the same range and slew limits as G.
- **Slow channels** (19): neck (nods), eyes, brows, lids, mouth corners (smiles), cheeks and nose. They come from a G planner, as before.
- **Two ways to fill the slow channels:**
  - `g_split` uses Rishabh's G unchanged and replaces only its fast channels. No training needed.
  - `slow_g_split` uses a G retrained for the split (`train.py`):
    - Imitation is scored on the slow channels only.
    - R and the smoothness term see the combined motion the robot would actually make.
    - The recipe is otherwise gr-train's, with the same split seed, epochs and weights.

## Files

| File | What |
| --- | --- |
| `planner.py` | Fast/slow channel sets, the streaming follower, and the combined policy |
| `trials.py` | Loads gr-dataset manifests and attaches each chunk's retarget stream to its variants |
| `train.py` | Trains G-slow against a frozen R (Rishabh's, via `--observer`) or one it trains itself |
| `evaluate.py` | Scores retarget upper bound, streaming retarget, hold, G, G split and G-slow split under one frozen R on held-out people. Metrics: R's P(intended meaning), expressiveness (5–95 % range per channel group), error vs the retarget and smoothness |
| `smoke_test.py` | End-to-end plumbing check on a fake manifest; no real data needed |

## Status

- **Code:** done, and the smoke test passes on fake data. It checks four things:
  - Fast channels equal the streaming follower.
  - Slow channels equal G.
  - All policies stay within joint limits.
  - Zero-latency streaming reproduces the retarget upper bound.
- **Not run on real data yet.** That needs Rishabh's Seamless trial manifests and his selected `g.pt`/`r.pt`, which were on Lexi. Lexi is no longer used for VERA work, so they need to be shared or rebuilt on a new server.
- **Caveat:** R is trained on synthetic rule-based votes. P(intended meaning) here measures whether the split keeps the meaning under that rule, not under human observers.

## Run

```sh
export RISHABH_CODE=/path/to/rishabh-gr-model   # checkout root; contains speech_ai/
cd richard/social-planner
python smoke_test.py                                        # fake data, about a minute on CPU
python train.py DEV_MANIFEST --observer R.pt --out runs/slow-g
python evaluate.py TEST_MANIFEST --observer R.pt --g G.pt --slow-g runs/slow-g/g-slow.pt --out runs/eval.json
```

Needs `torch` and `numpy`. `mujoco` is only needed for Rishabh's replay and video tools, not here.
