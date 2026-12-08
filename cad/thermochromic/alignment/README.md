# CAD ↔ MuJoCo blush alignment (2026-12-08)

Scripts used to move the cheek heater/inlay in `VERA_head_v5_thermochromic_assembly` onto the
MuJoCo blush on Samhita's face, and to check the result. Results are summarised in
[../README.md](../README.md) ("Placement" and "Alignment with the MuJoCo simulation").

Pipeline (Python 3 with numpy + scipy; `texcheck.py` also needs mujoco; figures need matplotlib):

| Step | Script | Output |
|---|---|---|
| Register P01 (CAD face) to Samhita's skin: global + cheek/eye similarity ICP | `register.py` | `reg.json` |
| Check blush texture orientation against a MuJoCo render | `texcheck.py` | (sim_blush.npz) |
| Map the sim blush colour into CAD coordinates | `map_blush.py` | `map_report.json` |
| Blush frames, overlap metrics, eyelid guard line | `target.py` | `target.json` |
| Eye-opening edge and skin-thickness map | `eyeopen.py` | `eyeopen.json` |
| Thin-wall step under the eye, heater trim options | `options.py`, `sweep.py`, `sweep2.py` | `options.json` |
| Registration sensitivity (global vs local fit) | `sens.py` | printed |
| Fusion targets: plane angles, ellipses, trim line, guide splines, sensor move | `compute_targets.py` | `fusion_targets.json` |
| Static + rigid-group motion sweep | `motion_check.py` | `motion_report.json` |
| Exact four-bar linkage sweep | `linkage.py` | `linkage_report.json` |
| Final CAD vs sim alignment (before / after) | `final_alignment.py` | `final_alignment.json` |
| Figure | `alignment_figure.py` | `cad_vs_sim_blush.png` |

Inputs not included here: mesh exports from Fusion (`cad_export.json`, `p01_mesh.json`,
`mine_mesh.json`, `mesh_*.json`, `motion_meta.json`, `sim_eyes.json`), expected in the parent
directory of the scripts, plus `~/vera-repo/samhita_sim/` (the MuJoCo rig, Samhita's skin and the
`thermochromic/` blush assets), which the scripts only read.

Coordinates: CAD in cm, X = robot's right, Y = forward, Z = up; sim in m, x forward, y left, z up.
Units in the JSON reports are cm unless a key says mm.
