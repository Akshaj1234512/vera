# Phase 10B visual-quality repair experiments

**Status: partial improvement, not accepted as finished visual behavior. Phase 11 is on hold.**

The Phase 10B V3 training run completed the approved 12,000 steps, but all six final videos were reviewed and they do not demonstrate a working expressive face. The most obvious failures are weak speech mouth motion, fast head pose fluctuations, limited upper-face expression, and unsuitable review clips that sometimes play the other participant's speech while showing only participant 0. The FLAME mouth itself is often nearly closed during speech, so this cannot be solved solely by retuning Kian's actuators. The v2 flow motion network trains only seven validated head and gaze coordinates; a separately trained acoustic/geometry model provides the 100 expression coefficients and jaw. Reliable phoneme lip contact is not established.

The **existing V3 model, original inference sampler, original Kian MuJoCo model, and physical adaptor are unchanged**. This folder contains an optional experimental offline repair and synchronized comparisons against the original. These are engineering changes from FacePlex, not methods claimed by the FacePlex paper.

## Mouth experiment

`mouth_repair.py` learns a compact normalized log-mel + frozen XLS-R acoustic aperture predictor using **144 licensed VOCASET training clips**. It retains the V3 expression model, separately calibrates speech input level to the VOCASET training domain, gates silence, and solves a bounded jaw command against the direct FLAME lip gaps at three mouth sites. Only **16 validation clips** selected the configuration; the **16 test clips were evaluated once afterward**. This model uses prerecorded full-clip level normalization and symmetric filtering. It is **not causal** and does not establish accurate phonemes, lip contact or release timing. Trained experiment weights and any restricted derived details stay on Jiachen's ignored data disk.

| Raw neutral-FLAME mouth metric, independent VOCASET test | Frozen V3 | Experimental repair |
|---|---:|---:|
| Direct central aperture MAE | 6.323 mm | 5.146 mm |
| Reference open-frame recall | 410/1199 (34.2%) | 578/1199 (48.2%) |
| False openings on near-closed frames | 5/182 (2.7%) | 11/182 (6.0%) |
| FLAME three-site penetration below −0.5 mm | 29.95% | 0% |

These are raw neutral-identity FLAME metrics for this experiment and cannot be numerically substituted for the official Phase 10B source-shape, neutral-relative score. False openings increased. On **new prerecorded speech**, physical Kian's median central opening during own speech increased from 0.84 to 2.02 mm and the proportion of own-speech frames with an opening at least 3 mm went from 7.1% to 28.4%. This is visible improvement but still not lifelike speech articulation. The study never altered the stock servo or the FLAME retargeting adaptor.

Run on Jiachen from `~/vera` (with the existing, locally installed dependencies and original pretrained assets):

```bash
PYTHONPATH=. .venv-gpu/bin/python -m faceplex.quality_repair.mouth_repair fit
PYTHONPATH=. .venv-gpu/bin/python -m faceplex.quality_repair.mouth_repair test
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH="$PWD:$PWD/data/faceplex/models/unils/python:$PWD/.cache/vera/compare-hubert/python" .venv-gpu/bin/python -m faceplex.quality_repair.mouth_unseen --render
```

`fit` replaces the private experimental checkpoint and re-evaluates validation, so run `test` only for a newly predeclared independent run, not for iterative parameter tuning. The currently frozen experiment is stored in `data/faceplex/phase10b/quality-repair/mouth-experiment.pt`, which is not in Git.

## Head motion

`head.py` applies an optional 1.3-frame symmetric Gaussian filter to head rotation and gaze motion **after** the frozen motion generator. Jaw and expression channels are not touched. On a held-out 10-second speaking conversation, the 95th-percentile framewise third-difference of head rotation decreased from 4.64° to 0.44°. The measured head motion extent also fell from 12.98° to 8.91°, which can make gestures less expressive. Four validation real windows showed mean head MAE 5.746° original vs. 5.733° filtered, while the speed ratio fell from 0.68 to 0.37. More accuracy or a smaller jerk number alone is not evidence of natural head motion. Correlating flow sampler noise was separately tested and rejected because its improvement was small and it sometimes hurt pose accuracy. The original flow sampler was restored unchanged.

This symmetric filter is an **offline comparison only**, not a Phase 11 streaming solution. The model itself still needs a better way to produce realistic head movement.

## Existing videos, new videos, and review

All new videos live only on Jiachen's data disk in `data/faceplex/phase10b/quality-repair/`:

- `mouth-unseen-comparison.mp4`: four enlarged panels, old versus experimental mouth in FLAME and Kian. Own audio only. Inspect mouth openings, silence and whether lip motion matches sounds.
- `head-original-vs-stabilized.mp4`: same 10-second held-out audio, original vs offline head smoothing. Watch jumps against the loss of gesture size.
- `held-out-conversation-original-vs-repaired.mp4`: full Kian head with both corrections on an actual 92.8%-own-speaking window, side by side.
- `unseen-prerecorded-speech-original-vs-repaired.mp4`: full Kian on entirely new prerecorded conversation audio, side by side.

All four clips passed full MP4 decode and 25 FPS media checks. The two combined clips showed zero measured audio mux shift and no simulator warnings or collision-proxy contacts. Both combined clips and the mouth close-up were visually inspected using frames extracted at multiple times. The faces still show limited mouth amplitude, weak expression and incomplete conversational realism.

To regenerate the combined reviews on Jiachen, on one idle GPU:

```bash
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH="$PWD:$PWD/data/faceplex/models/unils/python:$PWD/.cache/vera/compare-hubert/python" .venv-gpu/bin/python -m faceplex.quality_repair.combined
```

`quality_repair.review` renders just the separate head filter. Run only if needed; it does not train anything. Source code and aggregate numbers can be pushed, but do **not** commit VOCASET geometry, model checkpoints, full trajectories or private derived recordings.

## Actual acceptance blockers for Phase 0–10B

1. **Phoneme-shaped mouth motion and timed closures**: the new repair still recalls fewer than half of measured open frames, has more false openings on the held-out samples, and does not verify /m/, /b/, /p/ contacts or release timing. The physical Kian opening remains smaller than required in many speech frames. Better explicitly aligned lip/viseme supervision and a physically bounded retargeting experiment are needed. Repeating earlier failed FLAME-coefficient audits is unlikely to fix this.
2. **Natural head and gesture behavior**: offline smoothing removes jitter but can flatten useful gestures. Learn or condition realistic head velocities and reactions, assess speech turn movement against real motion, and evaluate the correct gesture amplitudes. Do not raise amplitude merely because a face looks static; scaling by 1.2–1.8 on four validation clips increased pose error.
3. **Expression and eyes**: V3 had no independently verified training for brow emotions or blink quality from the oral branch; zeroing/gating expressions in the repair can make these even less expressive. Train on reliable upper-face targets and verify blinking and gaze on the full Kian head before claiming a complete expressive face.
4. **Semantic reactions**: Phase 10B automatic router remained at 48.3% held-out event recall, 45.2% F1, with 6.4% idle false frames. These are lower than the desired reliable conversation reactions and need independent event-level checks and training improvement. The present repair did not change the router.

**Do not approve Phase 11 merely because these four new clips exist.** Review the full audio-synchronized videos, then target the remaining failures using separate validation and never tune on the already-consumed 16-clip VOCASET test set.
