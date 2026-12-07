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
| `train.py` | Trains G-slow against a frozen R (Rishabh's, via `--observer`) or one it trains itself; `--policy full` trains the no-split control |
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
- **Control:** `train.py --policy full`, the same trainer and seeds with G planning all 27 channels.

Per-seed files are in [`results/`](results/).

| Policy | R: P(intended meaning) | Jaw (°) | Mouth (mm) | Brows (mm) | Lids (mm) | Eyes (°) | Smoothness |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Human retarget (upper bound) | 0.451 | 11.6 | 6.57 | 10.5 | 11.4 | 21.6 | 0.014 |
| Hold last frame | 0.320 | 12.5 | 6.61 | 10.8 | 11.8 | 21.0 | 0.001 |
| Rishabh's selected G (1 run) | 0.461 | 8.6 | 5.58 | 9.0 | 6.8 | 16.5 | 0.084 |
| G + split, no retraining | 0.418 | 11.7 | 6.34 | 9.0 | 6.8 | 16.5 | 0.060 |
| **Control:** same trainer, no split (3 seeds) | 0.434 ± 0.014 | 2.8 | 5.10 | 9.1 | 4.1 | 17.4 | 0.086 |
| **G-slow + split** (3 seeds) | **0.439 ± 0.019** | **11.7** | **6.44** | **10.3** | **6.5** | **19.0** | 0.094 |
| G-slow + split, lids streamed too (`--fast-lids`, 3 seeds) | 0.436 ± 0.012 | 11.7 | 6.44 | 10.4 | 11.5 | 21.2 | 0.094 |

Ranges are the 5–95 % spread of each channel group under the full profile; closer to the human retarget means more expressive. Smoothness is gr-train's penalty, where lower is smoother.

The fair comparison is **control vs G-slow + split**. Both use the same trainer, the same frozen R and the same seeds (17, 18, 19); the only difference is the split.

- **Meaning is unchanged.** The split scores +0.003, 0.000 and +0.012 against the control, seed for seed. It is slightly better on neutral acknowledgments in every profile (0.27 vs 0.22) and about equal on enthusiastic ones.
- **Expressiveness is much better.**
  - Jaw: 11.7° vs 2.8°. One control seed barely moves the jaw at all.
  - Lids: 6.5 vs 4.1 mm.
  - Brows: 10.3 vs 9.1 mm.
  - Gaze: 19.0° vs 17.4°.

  Jaw and mouth now match the human retarget.
- **Rishabh's selected G (0.461) is a single run, and it scores above all three control seeds** (0.415–0.449). It was trained by his own recipe, which fits R and G together in one run, so it isn't a like-for-like comparison. The seed-matched control shows the split itself costs no meaning; whether his recipe is genuinely better than this trainer, or that run was lucky, would need several seeds of his exact recipe.
- **Streaming the eyelids too (`--fast-lids`) fixes the flat lids at no cost in meaning.** With blinks and squints passed through, lids reach 11.5 mm, matching the human retarget's 11.4. Against the control seed for seed it scores +0.012, +0.005 and −0.012 (mean +0.002). Against the mouth-only split it is +0.008, +0.006 and −0.023, which is within seed noise. Neutral acknowledgments land between the two (0.25, vs 0.27 for the mouth-only split and 0.22 for the control). Gaze range also grows (21.2°, vs 21.6° for the human retarget). Per-seed files: `results/eval-lids-seed*.json`.
- **Without retraining,** the split costs meaning (0.418), mostly in enthusiastic acknowledgments. G had learned to use jaw and lip motion to signal enthusiasm to R, so it needs retraining for the split.
- **Still open:**
  - With the default split, eyelids are still flatter than a human's (6.5 vs 11.4 mm); `--fast-lids` closes that gap. The planned channels are a little less smooth than the control's (0.094 vs 0.086).
  - R is trained on synthetic rule-based votes, so "meaning" means meaning under that rule, not under human observers.

### How much the face moves: G exaggerates for R

The range columns above mostly reflect the pose each chunk starts in: "hold last frame", which never moves, still scores like the human. `evaluate.py` therefore also reports `movement_full`, the mean |pose − starting pose| over each 500 ms chunk, where holding still scores 0. `eval-imitation-seed*.json` scores the same runs' imitation-only checkpoints (before the R-refinement stage). Averages over seeds 17–19, full profile:

| Policy | R: P(meaning) | Neck (°) | Eyes (°) | Brows (mm) | Lids (mm) | Error vs human, planned channels |
| --- | --- | --- | --- | --- | --- | --- |
| Human retarget | 0.451 | 1.73 | 3.88 | 1.02 | 2.32 | 0 |
| Hold last frame | 0.320 | 0 | 0 | 0 | 0 | — |
| G-slow + split, imitation only | 0.327 | 1.58 | 2.20 | 0.52 | 1.63 | 1.66 |
| G-slow + split, after R refinement | 0.439 | 4.45 | 5.80 | 2.24 | 2.67 | 3.25 |
| Control (no split), imitation only | 0.322 | 1.87 | 2.32 | 0.57 | 1.53 | 1.71 |
| Control (no split), after R refinement | 0.434 | 5.16 | 5.80 | 2.06 | 2.75 | 3.28 |
| Rishabh's selected G | 0.461 | 5.83 | 4.89 | 1.99 | 2.69 | — |

- **Imitation alone is flat and carries almost no meaning.** It moves as much as the human or less (brows half, gaze about 60 %), and R scores it like holding still (0.327 vs 0.320). This is the flatness Rishabh reported.
- **All the meaning gain from R refinement comes with exaggeration.** After refinement the neck moves 2.6–3× as much as a human's within a chunk, brows and gaze about 2×. Error against the human doubles (1.7 → 3.3). G is learning louder-than-human cues that R reads easily, which is also how Rishabh's G scores above the human retarget itself (0.461 vs 0.451).
- **The split doesn't cause or fix this:** both the split and the control show it. It comes from optimising against R, which was trained on synthetic rule-based votes.
- **Implication:** "meaning under R" and "human-likeness" pull against each other. A next experiment is to trace that trade-off, for example by sweeping `--demo-weight` up and `--meaning-weight` down, or by capping movement at the human's level, and checking whether any setting keeps most of the meaning at human-like motion. Real human ratings would show whether people read the exaggerated motion as natural.

### Trade-off sweep: how hard to push toward R

`train.py --meaning-weight` (default 3, with demonstration weight 1), split policy, seeds 17–19 each, scored the same way. Per-seed files are in [`results/sweep/`](results/sweep/).

| Meaning weight | R: P(meaning) | Neck (°) | Brows (mm) | Eyes (°) | Lids (mm) | Error vs human |
| --- | --- | --- | --- | --- | --- | --- |
| Human retarget | 0.451 | 1.73 | 1.02 | 3.88 | 2.32 | 0 |
| 0 (imitation only) | 0.327 | 1.58 | 0.52 | 2.20 | 1.63 | 1.66 |
| 0.1 | 0.417 ± 0.015 | 2.54 | 0.76 | 2.77 | 1.66 | 1.91 |
| 0.3 | 0.424 ± 0.010 | 3.25 | 1.09 | 3.28 | 1.83 | 2.18 |
| 1 | 0.424 ± 0.022 | 4.25 | 1.70 | 4.35 | 2.28 | 2.70 |
| 3 (default) | 0.439 ± 0.019 | 4.45 | 2.24 | 5.80 | 2.67 | 3.24 |
| 10 | 0.436 ± 0.011 | 5.14 | 2.87 | 8.47 | 2.99 | 4.15 |

- **Most of the meaning comes cheaply.** A weight of 0.1 already recovers about 80 % of the gain over imitation (0.417 vs 0.439), with error vs the human only 1.91 (default 3.24).
- **At 0.3 the motion is close to human-sized:** brows 1.09 vs 1.02 mm, gaze 3.3° vs 3.9°. The neck still moves about 1.9× as much.
- **Above 0.3, meaning plateaus (0.42–0.44, within seed noise) while exaggeration keeps growing:** at weight 10 gaze moves 2.2× the human's. Extra pressure from R buys motion, not meaning.
- **Takeaway for any learned-reward method, RL included:** keep the policy anchored to human motion (a strong imitation or KL term), and check the movement metric alongside the reward score.

## Status

- **Code:** done, and the smoke test passes. It checks four things:
  - Fast channels equal the streaming follower.
  - Slow channels equal G.
  - All policies stay within joint limits.
  - Zero-latency streaming reproduces the upper bound.
- **Real-data comparison:** done (above).
- **Natural next steps:**
  - Decide whether lids belong in the default fast set: streaming them matches human range at equal meaning.
  - If G/R is kept, use a meaning weight around 0.3 rather than 3 (see the sweep above).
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
