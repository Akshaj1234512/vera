# Thermochromic cheek blush on Samhita's head rig

Independently controllable left/right cheek blush on **Samhita's face**
(`samhita_sim/robotic_head_rig.xml` + `human_head_skin.skn`). The blush is sized and referenced from the
Fusion assembly **VERA_head_v5_thermochromic_assembly** (`cad/thermochromic/`). Colour timing comes from
the team's preliminary cheek-stack thermal model.

> The colour change visualizes the **preliminary** thermal model (`cad/thermochromic/cheek_stack_model.py`).
> It is not a validated physical simulation.

## Quick start

Tested on macOS (Apple silicon) with Python 3.13, MuJoCo 4.0.0 and NumPy 2.5. MuJoCo wheels exist for
macOS, Linux and Windows; on Linux/Windows use `python` everywhere this page says `mjpython`.

```bash
git clone -b thermochromic-blush-sim https://github.com/Akshaj1234512/vera.git
cd vera/samhita_sim/thermochromic
python3 -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python blush_demo.py --headless           # self-test: prints PASS/FAIL, ends with VALIDATION PASSED
mjpython blush_demo.py                    # interactive viewer (macOS needs mjpython, installed with mujoco)
```

Run every command from `samhita_sim/thermochromic/`. All paths are relative to the repository, so the
clone can live anywhere. The face skin (`../human_head_skin.skn`, 64 MB) comes with the clone.

| Command | What it does |
|---|---|
| `mjpython blush_demo.py` | Interactive viewer, head at rest |
| `mjpython blush_demo.py --motion` | ... with Samhita's expressions, neck and eye moves playing |
| `python blush_demo.py --headless` | Validation: rig unchanged, timing, left/right independence, fade, rendered pixels (a few seconds) |
| `python blush_demo.py --shots media/` | Stills: off / both / left only / right only, front and three-quarter views |
| `python blush_demo.py --record media/samhita_blush_demo.mp4` | Demo video (needs `ffmpeg` on PATH) |
| add `--timing simple` | Plain linear 2 s rise / 6 s fade instead of the thermal model |

## Controlling the blush

In the viewer (letters belong to the MuJoCo viewer, and digits 0-5 toggle geom groups):

| Key | Action |
|---|---|
| `9` | blush on/off, both cheeks |
| `7` / `8` | blush on/off, robot's **left** / **right** cheek only |
| `Up` / `Down` | intensity +/- 10 % (both cheeks) |
| `6` | start/stop the scripted motion (all of Samhita's expressions, neck, eyes) |

All 27 actuators remain in the viewer's Control panel; the sliders drive the face when the scripted
motion is off. The status line at the top shows each cheek's phase, surface temperature and blush.

From your own code (run from this folder so `blush` imports):

```python
import mujoco
from blush import CheekBlush

model = mujoco.MjModel.from_xml_path("../robotic_head_rig_thermochromic.xml")
data = mujoco.MjData(model)
blush = CheekBlush(model)              # timing="simple" for the plain ramp
blush.set("l", True)                   # "l" = robot's left cheek, "r" = right, "both"
blush.set_intensity(0.5, "both")       # 0..1: hold setpoint inside the pigment's colour band
while data.time < 15:
    if data.time > 5:
        blush.set("l", False)          # switch off: the colour fades over ~6 s
    mujoco.mj_step(model, data)
    blush.update(data.time)            # advances the thermal model, writes model.mat_rgba
print(blush.status())                  # per cheek: on, intensity, blush 0..1, heater power (W), phase
print(blush.cheeks["l"].surface_temp)  # surface temperature, C (thermal timing)
```

The blush only writes the alpha of the `blush_l` / `blush_r` materials; joints, bodies and physics are
never touched, so any controller that steps this model can drive the face and the cheeks together.

### Optional tools

`build_cheek_skins.py` (rebuild cheek skins, texture and XML) needs only NumPy and MuJoCo.
`cad_cheek_placement.py` also needs `bsdtar` (built into macOS; `libarchive-tools` on Linux) to read the
`.f3z`. Rebuild after changing the face skin, the CAD or the look:
`python cad_cheek_placement.py && python build_cheek_skins.py && python placement_figure.py`.

## Files

| File | What |
|---|---|
| `../robotic_head_rig_thermochromic.xml` | **Generated.** Samhita's rig + 2 cheek skins, 2 materials, 1 texture, lighting fix |
| `cad_cheek_placement.py` -> `cheek_placement.json` | Reads the `.f3z` (read-only): CAD heater/inlay position on Samhita's face |
| `build_cheek_skins.py` -> `assets/` + the XML | Cuts the cheek patches out of `human_head_skin.skn`; blush texture |
| `blush.py` | Thermal model (numpy port), spec heater controller, temperature -> colour |
| `blush_demo.py` | Viewer, validation, stills, video |
| `placement_figure.py` -> `media/placement_cad_vs_sim.png` | CAD inlay as designed vs. where the blush sits |
| `media/` | Demo video `samhita_blush_demo.mp4`; stills (front, three-quarter from each side; off / both / left only / right only); placement figure |
| `requirements.txt` | Python packages (MuJoCo, NumPy) |

The originals (`robotic_head_rig.xml`, `human_head_skin.skn`, the `.f3z`) are never modified.

## How it looks and why

* **Placement.** The blush sits on the cheekbone **under the outer half of each eye**: its centre is 24 mm
  below and 10 mm lateral of the eye centre. Its long axis follows the cheekbone, tilted 12° so the
  outer end rises toward the temple.
* **Shape.** The blush is a soft rose gradient, strongest at the centre and spread along the cheekbone
  (wider toward the temple than toward the nose). It fades to exactly zero at the patch edge, so there
  is no visible outline. A guard fades it out before the lower eyelid (gone 11.5 mm below the eye
  centre), so it never tints the eye or lid, even when a smile pushes the cheek up.
* **Colour and strength.** The overlay is texture RGB 255, 100, 150 at material alpha up to 0.25. On
  Samhita's blue-grey skin it reads as a muted rose. Peak redness at full blush is **59 % lower** than the
  previous version (measured on rendered frames: increase in R - (G+B)/2 at the 99.9th percentile, 74 vs.
  182). Every blushed pixel gains red at every intensity, so there is no beige/yellow phase while the
  blush rises or fades.
* **Lighting** (thermochromic model only):
  * The diagonal jagged streaks across Samhita's right cheek, eyes and neck were the key light's shadow
    map self-shadowing the face. They also appear in her own demo-site screenshots. A larger shadow map
    only sharpens them, so that light's `castshadow` is off.
  * The headlight over-exposed **47 %** of the face to clipped cyan-white. There, a pink overlay cannot
    add red; it only removes cyan, which reads as a **yellow/cream smudge**, most visible at the top of
    each cheek right under the eyes while the blush rises or fades. A softer headlight (ambient 0.30,
    diffuse 0.50, specular 0.30) brings clipping to 5 %, and the blush stays rose throughout.
  * The face material is less glossy (specular 0.78 -> 0.35, shininess 0.72 -> 0.40), so it reads as
    skin, not lacquer.
  * Geometry, face colour and eye materials are unchanged. The eyes render slightly darker cyan only
    because the headlight is softer.
  * Set `NATURAL_LIGHTING = False` in `build_cheek_skins.py` to get Samhita's original lighting back.
* **Mechanics.** Each cheek is a separate `<skin>` cut from `human_head_skin.skn`. It uses the same
  vertices, triangles and bone weights, so it deforms with every expression and follows the neck. It is
  visual only: no bodies, joints, mass or collision. The runtime control is `model.mat_rgba[blush_l/r, 3]`.

## CAD status: the hardware now matches this blush

The simulation is the reference for the blush placement. On 2026-12-08 the Fusion assembly
(`cad/thermochromic/`, commit 8d0b9a8) was moved to match it: heater and inlay ~13 mm higher, ~1.4 mm
more lateral, tilted ~17° along the cheekbone, with the heater top trimmed above the thin under-eye skin.
Result: **92.3 % / 91.4 %** (left / right) of this blush's colour lies over a heater and **100 %** over the
thermochromic inlay (it was ~46 % / ~80 %). The missing ~8 % is the faint band right under the lower lid,
where the face skin is too thin for a heater. Details and the comparison figure:
`cad/thermochromic/README.md` and `cad/thermochromic/alignment/cad_vs_sim_blush.png`.

`media/placement_cad_vs_sim.png` and `cheek_placement.json` show the CAD **before** that update (white =
as designed then, pink = this blush); they explain why the CAD was moved. The blush itself is placed by
the constants in `build_cheek_skins.py` (centre 24 mm below and 10 mm lateral of each eye, 12° tilt), not by
the CAD.

Power: `blush.py` drives the model with 12 W, i.e. 1.46 W/cm² on the original 8.2 cm² heater. The CAD
heater is now 6.76 cm², which needs 9.9 W for the same W/cm²; the 1D model gives the same temperatures
and timing either way.

## Known limits / findings

* **Surface limit (fixed 2026-12-08):** the controller no longer cuts the overdrive at a fixed 42 C. Each
  step it limits the heater power so that the surface peak expected after switching off stays <= 44.8 C,
  using the model's whole temperature profile (heat still stored in the heater and skin). A warm cheek
  therefore gets a shorter overdrive. `--headless` checks a re-blush 15 s after a 5 s blush and repeated
  blushes (on 3 s / off 3 s, on 5 s / off 1 s, on 1 s / off 0.5 s): peak 44.80 C in every case (was 45.2 C
  on the re-blush). Timing is unchanged (90 % at 2.2 s; skin colour again 5.8 s after a 5 s blush).
  This is a simulation of the preliminary 1D model only, not a physical safety validation: the real
  heater still needs the independent hardware cutoffs in `cad/thermochromic/README.md`.
* **"Normal colour" is her colour:** Samhita's face material is blue-grey (`shell`), so the cheeks'
  normal colour is that blue-grey. A rose overlay on a blue-grey base reads slightly mauve.
* **Viewer speed:** the face skin has 800k vertices; the viewer ran at ~50 fps on an Apple-silicon Mac.
