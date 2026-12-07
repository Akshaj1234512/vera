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

## Results on real data (held-out people)

The run used the 244 server, on CPU.

**Setup:**
- **Data:** Rishabh's Seamless trial files, `data/gr-real/{dev,test}`. The test split is 4 held-out people groups and 4,908 scored chunks.
- **Baseline:** his selected `g.pt`.
- **Judge:** his `r.pt`, used for every policy.
- **Check:** `evaluate.py` reproduces his own `gr-score` exactly: retarget 0.451, hold 0.320, G 0.461.
- **G-slow:** trained with his recipe and seed 17, plus seeds 18 and 19 to show the spread.

Per-seed files are in [`results/`](results/).

| Policy | R: P(intended meaning) | Jaw (°) | Mouth (mm) | Brows (mm) | Lids (mm) | Eyes (°) | Smoothness |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Human retarget (upper bound) | 0.451 | 11.6 | 6.57 | 10.5 | 11.4 | 21.6 | 0.014 |
| Hold last frame | 0.320 | 12.5 | 6.61 | 10.8 | 11.8 | 21.0 | 0.001 |
| Rishabh's G | **0.461** | 8.6 | 5.58 | 9.0 | 6.8 | 16.5 | 0.084 |
| G + split (no retraining) | 0.418 | **11.7** | 6.34 | 9.0 | 6.8 | 16.5 | **0.060** |
| G-slow + split (3 seeds) | 0.439 ± 0.019 | **11.7** | 6.44 | **10.3** | 6.5 | **19.0** | 0.094 |

Ranges are the 5–95 % spread of each channel group under the full profile; closer to the human retarget means more expressive. Smoothness is gr-train's penalty, where lower is smoother.

- **The split fixes the flat mouth.** Jaw range goes from 8.6° to 11.7°, matching the human's 11.6°. Retraining G for the split also brings brows, eyes and cheeks closer to human range.
- **Meaning, as read by R, is about the same or slightly lower.** G-slow scores 0.414–0.460 across seeds, against 0.461 for Rishabh's G (a single seed, so its own seed spread is unknown).
- **The loss is concentrated in enthusiastic acknowledgments under restricted profiles.** Swapping in the streamed jaw without retraining drops those cells from about 0.47–0.55 to 0.32, so Rishabh's G was using jaw and lip motion to signal enthusiasm to R. Retraining for the split recovers part of it (0.37–0.53).
- **Eyelids stay flat** (6.5 mm vs 11.4 mm for the human). Lids are still planned by G, so the split doesn't help them.
- **Caveat:** R is trained on synthetic rule-based votes, so "meaning" here means meaning under that rule, not under human observers.

## Status

- **Code:** done, and the smoke test passes. It checks four things:
  - Fast channels equal the streaming follower.
  - Slow channels equal G.
  - All policies stay within joint limits.
  - Zero-latency streaming reproduces the upper bound.
- **Real-data comparison:** done (above).
- **Natural next steps:**
  - Retrain Rishabh's full G over the same 3 seeds, to know its own spread.
  - Try a variance-preserving loss for the slow channels, to fix the flat lids.
  - Put the 3 policies side by side in his rig video tool.

## Run

```sh
export RISHABH_CODE=/path/to/rishabh-gr-model   # checkout root; contains speech_ai/
cd richard/social-planner
python smoke_test.py                                        # fake data, about a minute on CPU
python train.py DEV_MANIFEST --observer R.pt --out runs/slow-g
python evaluate.py TEST_MANIFEST --observer R.pt --g G.pt --slow-g runs/slow-g/g-slow.pt --out runs/eval.json
```

Needs `torch` and `numpy`. `mujoco` is only needed for Rishabh's replay and video tools, not here.
