# Phase 3 physical adaptor

The adaptor converts native 108D UniLS motion into a 27-column Kian trajectory. Geometry, simulated jaw and expression controls, and conversation rendering are working. The original-video check still blocks using these clips as validated lip-sync training targets. The [Phase 3 verification](VERIFICATION.md) gives the full-pilot audit and supersedes the preliminary measurements below where they differ.

## Geometry and mapping

The official FLAME 2020 model at `data/faceplex/models/flame2020/generic_model.pkl` loaded with 5,023 vertices and 9,976 triangles. The setup uses the pinned UniLS converter and CPU decoder and DECA's corresponding 68-point barycentric embedding. UniLS uses FLAME expression blendshape directions 300–399 and the identity from each raw record's `shapecode`. Asset and decoded meshes stay on the data disk. Exact equivalence to FacePlex's private real-data fitting conventions remains open. [UniLS decoder](https://github.com/xg-chu/UniLS/blob/9cad5969d6c05570d09222cdd0e7951d958243b1/core/libs/flame_model/FLAME.py) · [DECA FLAME landmark code](https://github.com/yfeng95/DECA/blob/a11554ae2a2b0f3998cf1fa94dd4db03babb34a2/decalib/models/FLAME.py) · [FLAME model license](https://flame.is.tue.mpg.de/modellicense.html) · [Phase 2 verification](../real_motion/VERIFICATION.md).

| Motion group | Kian controls | Method |
|---|---|---|
| Root 100–102 | `neck_yaw`, `neck_pitch`, `neck_roll` | Convert the root rotation with `C Exp([r]×) Cᵀ`, then recover `Rz(yaw) Ry(pitch) Rx(roll)` for the rig. |
| Eyes 104–107 | `eye_yaw_l`, `eye_pitch_l`, `eye_yaw_r`, `eye_pitch_r` | Use each eye's local XY rotation to move its forward ray. Convert that ray to Kian yaw and pitch. |
| Jaw 103 | `jaw` | Decode jaw-only geometry. Transfer mean lower-lip drop into Kian head-local metres and invert the measured jaw curve. |
| Expression 0–99 | Both eyelids and brows, upper and lower lips, mouth corners, cheeks, nostrils, nose wrinkles, and chin | Match neutral-relative FLAME surface motion with a regularized, bounded fit to the 19 physical expression controls. |

Kian uses +X forward, +Y robot left, +Z up. `C` maps native FLAME `(x,y,z)` to Kian `(z,x,y)`. This agrees with the rendered neutral FLAME geometry, anatomical eye order and both measured pupil-to-eye-center vectors, which point in native FLAME +Z. In MuJoCo, combined neck rotation and independent gaze rays agreed with the geometry. `faceplex.simulator.playback --actuators` reports every actuator's axis, units, and bounds. Neck, eyes, jaw, lids and brows use radians. All 15 facial slides use metres.

Geometry calibration uses 25 correspondences, including lips, brows, upper lids and regional cheek, nose and chin points. The scale, 0.9021, uses the ratio of neutral eye-center distances. Jaw calibration samples Kian over its physical range of −0.02 to 0.45 rad. Source jaw commands of 0.10 and 0.35 rad map to about 0.114 and 0.421 rad on the generic shape. The expression solve subtracts Kian's measured jaw displacement from the goal, rotates jaw-attached slide responses into the opened-jaw frame, and fits the remaining displacement with weighted bounded least squares and a penalty on normalized actuator travel. Lids use the relative upper-to-lower gap. There is no coefficient-to-muscle assignment. Control limits come from `head_full.xml`; the adapter preserves the source frame count and uses Phase 1 interpolation and the existing servos for playback. The older VERA [Audio2Face geometry fit](https://github.com/Akshaj1234512/vera/blob/6f5b1ef363bce9b85875322be844c4e03f7410b0/nvidia-audio2face-audio2emotion/retarget.py) was a precedent for the bounded solve.

The rig can approximate smiling, frowning, squinting, rounding, brow/cheek motion and asymmetric mouth shapes. It can blink through the upper-lid drives where the fitted source contains sufficient closure. Lower-lid movement, eye torsion, dedicated lip pucker, tongue motion, jaw translation and blushing have no independent controls. Saturation in several corners and nose controls constrains the expression fit. The rendered clips demonstrate approximate articulation with the pilot facial fits.

## Verification and remaining limits

Checked 20 static poses per speaker on two 16-second dyads. Adding facial controls reduced FLAME-to-Kian lip landmark RMS error from 2.71–4.19 mm to 1.57–2.51 mm across the four speakers, and brow error from 1.03–3.31 mm to 0.49–1.18 mm. Measured geometry uses actual skinned/rigid MuJoCo surfaces, sampled before physics tracking. All 1,600 conversational frames had finite 27-channel targets within bounds, and command playback registered no robot self-contacts. The jaw servo's mean tracking error was 0.004–0.027 rad across tracks, with a 0.114 rad worst sample. The motion controller can lag fast articulation even when the target trajectory matches the mesh.

The original Meta video and extracted audio share a timeline in the verified Phase 2 windows. For Phase 3, fit a fixed weak-perspective projection to upper-face landmarks with per-frame translation and compared held-out inner-lip gap to the original video. The four validation excerpts produced zero-shift correlations of 0.155, 0.047, 0.134, and −0.419. The best shifts were +40, +160, +80, and +200 ms, respectively, where positive means the reference lip motion was later. The last peak was at the search boundary and remained negative. A fixed frontal projection gave the same peak shifts. Projected lip-landmark RMS error was 0.17–0.29 mouth widths, compared with 0.09–0.11 for the upper-face camera anchors. The projection and source fits have limitations, but the evidence does not support a common timing correction. The original audio and frame clock were preserved.

The P1125 source video shows an eye closure around 94.83–94.90 s. Reconstructed FLAME retained about 66–84% of neutral aperture during the surrounding 94.80–94.92 s interval and the approximately 16° per-eye one-step rotation has no clear visual counterpart. This supports a fit-quality problem. The true gaze angle is still unverified. That interval stayed out of calibration and appears separately as an audit example. The entire fitting procedure used neutral geometry and independent rig probes, so it did not use P1125 or the held-out conversational clips for calibration.

Audit outputs are `data/faceplex/phase3/geometry-check.json`, `playback-check.json`, and `validation/lip-sync-check.{json,png}`. Both full comparison videos contain 400 frames at 25 FPS and the original 16 seconds of stereo audio. The renderer now counts source frames directly when source and output FPS agree, avoiding an extra frame on clips such as the 112-frame group demo. These are geometric reference and diagnostic videos while lip-sync supervision remains blocked.

## Reproduce on Jiachen

From `~/vera`. The model preparation downloads only the pinned CPU decoder code, landmark embedding, and small legacy Chumpy source. It converts the locally supplied official pickle. The calibration runs independently of model training.

```bash
py=.venv-gpu/bin/python
render_py=faceplex/.venv/bin/python
out=data/faceplex/phase3
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1

"$py" -m faceplex.adaptor.setup_flame data/faceplex/models/flame2020
"$py" -m faceplex.adaptor.physical \
  'data/faceplex/phase2/prepared/val/V00_S1304_I00001187_P####_start_0032.npz' "$out/validation"
"$py" -m faceplex.adaptor.physical \
  'data/faceplex/phase2/prepared/test/V00_S1321_I00000211_P####_start_0000.npz' "$out/test"

export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json LP_NUM_THREADS=2
"$render_py" -m faceplex.adaptor.render_pair "$out/validation"
"$render_py" -m faceplex.adaptor.render_pair "$out/test"
"$render_py" -m faceplex.adaptor.render_pair "$out/validation" --groups --size 288
"$render_py" -m faceplex.adaptor.check_sync "$out/validation"
```

`PhysicalAdaptor.adapt(motion, shape=None)` takes `(F,108)` at 25 FPS. It returns `(F,27)` in the loaded MuJoCo model's actuator order. Supply native UniLS values and 300 identity coefficients when known. The default uses FLAME's generic neutral identity. The CLI uses the matching raw shape for both prepared participants and writes Phase 1-compatible trajectory NPZs.

The adaptor now transfers near-closed FLAME aperture through Kian's jaw and six lip slides. Use `--baseline` on the CLI or `PhysicalAdaptor(flame, head, preserve_lip_contact=False)` to reproduce the landmark-only fit. The [lip-closure verification](VERIFICATION.md#lip-closure-follow-up) has the method, before-and-after results, and exact commands for the five comparison videos.

## Watch

| Path under `~/vera/data/faceplex/phase3/` | Contents |
|---|---|
| `validation/flame-vs-kian.mp4` | Full improvised validation dyad, both speakers, with FLAME and Kian next to each other |
| `test/flame-vs-kian.mp4` | Full naturalistic test dyad with the same layout |
| `validation/flame.mp4`, `validation/kian.mp4`, `test/flame.mp4`, `test/kian.mp4` | Each rig's two-speaker rendering |
| `validation/actuator-groups.mp4` | One phrase with jaw, jaw and lips, lids and brows, head and gaze, and all controls |
| `validation/human-vs-flame-vs-kian.mp4` | Original Meta, FLAME and Kian for P0120A at source 34.00–38.48 s |
| `eye-review/p1125-eye-source-vs-fit.mp4` | Original Meta and FLAME around the excluded eye excursion |
| `pose-probe.mp4`, `rig-jaw-range.mp4` | Scripted checks from the independent rig stage |

On your Mac:

```bash
mkdir -p ~/Downloads/vera-phase3
src='jiachen:~/vera/data/faceplex/phase3'
scp "$src/validation/flame-vs-kian.mp4" "$src/validation/human-vs-flame-vs-kian.mp4" \
    "$src/validation/actuator-groups.mp4" "$src/eye-review/p1125-eye-source-vs-fit.mp4" ~/Downloads/vera-phase3/
scp "$src/test/flame-vs-kian.mp4" ~/Downloads/vera-phase3/test-flame-vs-kian.mp4
open ~/Downloads/vera-phase3/flame-vs-kian.mp4
```

The clips contain cropped and retimed-to-25-FPS source imagery where shown, and edited mono or stereo packaging of original Meta speech as distributed by UniLS-Talk. The timeline was preserved. Source media and FLAME derivatives are kept on Jiachen. [Seamless Interaction dataset](https://huggingface.co/datasets/facebook/seamless-interaction) · [Meta CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) · [UniLS-Talk](https://huggingface.co/datasets/xg-chu/UniLSTalkDataset).

The [lip-closure videos](../outputs/phase3/lip-closure/) and [jaw bottleneck videos](../outputs/phase3/lip-bottleneck/) include short comparative clips and numerical results. The original speech and any human imagery in those clips come from Meta's Seamless Interaction dataset by Agrawal et al. The comparisons excerpt and crop the original footage, resample its video to 25 FPS, and edit the audio for playback alongside reconstructions. [Seamless Interaction dataset](https://huggingface.co/datasets/facebook/seamless-interaction) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) · [FLAME paper](https://doi.org/10.1145/3130800.3130813).
