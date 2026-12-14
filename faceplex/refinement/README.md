# Phase 10A.2 refinement

The [verification report](REPORT.md) records the pilot results and remaining blockers. Use the existing Jiachen checkout and cached official model weights. The FacePlex motion branch still emits 108 channels at 25 Hz. Kian's simulator and adaptor are reused as they are.

## Reproduce the pilots

Run from the root of the server checkout. The code reads the frozen Phase 10A split and the licensed VOCASET archive already extracted on the data disk. Never move VOCASET geometry, audio, or checkpoints into Git.

```bash
cd ~/vera
git switch rishabh-faceplex
p=data/faceplex/phase10a2
py=.venv-gpu/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD/data/faceplex/models/unils/python:$PWD/.cache/vera/compare-hubert/python"

"$py" -m faceplex.refinement.prepare --workers 4
"$py" -m faceplex.refinement.acoustics
"$py" -m faceplex.refinement.articulation --steps 900
"$py" -m faceplex.refinement.articulation --steps 900 --frontend xlsr --out "$p/articulation-xlsr"
```

Use one available GPU per longer motion experiment. These two runs use identical crop draws and noise, with generated-history exposure enabled only in the second. Check GPU availability before launch.

```bash
base=(--base data/faceplex/phase10a/temporal/best.pt --steps 1600 --batch 8 --warmup 100 --log-every 200 --lr 0.000035 --temporal)
"$py" -m faceplex.training_preparation.train "${base[@]}" --out "$p/longer"
"$py" -m faceplex.training_preparation.train "${base[@]}" --out "$p/rolling" --roll-history
"$py" -m faceplex.refinement.motion validate
"$py" -m faceplex.refinement.routing --out "$p/router-calibrated"
"$py" -m faceplex.refinement.integrate --steps 220
"$py" -m faceplex.refinement.motion test
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl "$py" -m faceplex.refinement.review
"$py" -m unittest faceplex.refinement.test_refinement faceplex.motion_generator.test_generator faceplex.behavior_router.test_router
```

The integrated checkpoint stores the motion generator, articulation head, normalization, and a frozen calibrated router with the projection it was validated against. Given audio for the displayed participant, the articulation branch supplies FLAME jaw and expression values. The original sampler supplies head and gaze. The two outputs share the 25 Hz clock and are combined before rendering. A frozen XLS-R frontend uses up to 280 ms of recorded future audio in this **offline** pilot. A future live implementation would need a bounded-latency cache or a causal frontend.

## Review on a Mac

```bash
cd ~/Github/VERA
git switch rishabh-faceplex
git pull --ff-only origin rishabh-faceplex
mkdir -p ~/Downloads/vera-phase10a2
scp 'jiachen:/media/Data/vera/rthakur/data/faceplex/phase10a2/review/*.mp4' ~/Downloads/vera-phase10a2/
open ~/Downloads/vera-phase10a2/integrated-real.mp4 \
     ~/Downloads/vera-phase10a2/integrated-semreact.mp4 \
     ~/Downloads/vera-phase10a2/head-motion-comparison.mp4
open faceplex/outputs/phase10a2/pilot-metrics.png
```

The integrated clips show the same prediction in FLAME and on Kian, with the measured aperture and the accepted reaction and turn state. The head comparison isolates motion stability and accuracy against the Phase 10A transformer and matched MLP. For authorized VOCASET review, the two private videos compare unseen native scans to learned FLAME and Kian on the same soundtrack.

```bash
mkdir -p -m 700 ~/Downloads/vera-phase10a2/vocaset
scp 'jiachen:/media/Data/vera/rthakur/data/faceplex/phase10a2/licensed-review/*.mp4' ~/Downloads/vera-phase10a2/vocaset/
open ~/Downloads/vera-phase10a2/vocaset/vocaset-reference-1.mp4 \
     ~/Downloads/vera-phase10a2/vocaset/vocaset-reference-2.mp4
```
