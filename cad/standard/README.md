# VERA standard head, v6 (3-axis neck)

Exported from Fusion file VERA_head_v6_3axis, save v67.

This is the VERA animatronic head **without blush**, on a 3-axis neck (yaw ±25°, roll ±20°, pitch ±12°). The blush (thermochromic) version is in `cad/thermochromic`. This folder holds the full assembly and the fabrication files.

> **Checked in CAD only. Not built yet.** Interference checks, motion sweeps and hand-calculated safety factors were done in CAD. No part has been printed, machined or test-fitted. See `docs/VERA_SUMMARY.md`.

## Folders

| Folder | Contents |
|---|---|
| `fusion/` | `VERA_head_v6_3axis_v67.step`: full assembly as STEP AP214 |
| `print_STL/` | PETG parts to print (134 STLs). Settings and orientation are in `docs/VERA_PRINT_PLAN.md` |
| `test_prints/` | Plastic copies of the metal parts, for test-fitting only (not load-bearing) |
| `metal_STEP_DXF/` | Machined and laser-cut metal parts (STEP and DXF profiles), metal pins, and base-box templates |
| `docs/` | `VERA_SUMMARY.md` (design status, safety factors, order changes), `VERA_WIRING_CHECK.md`, `VERA_PRINT_PLAN.md` |

## Servos

| Axis | Servo |
|---|---|
| Neck yaw | MG995 (Adafruit 1142) |
| Neck roll | IB53BHU |
| Neck pitch | HPS-4527SG |
| Jaw and face | FEETECH FT90M-FB ×3 |
| Brows | KST X08 ×3 |
| Eye yaw | FEETECH FS90-FB ×2 |
| Eye pitch and blink | FEETECH FS0403-FB ×4 |

## Print notes

- **P03_main_carrier:** print **flat on its +Y face, 100% infill (solid)**. Its pitch-load strength depends on this.
- **P13_jaw_servo_mount:** print on its −X side, **100% infill (solid)**.
- Everything else: see `docs/VERA_PRINT_PLAN.md` (PETG, 0.2 mm layers, 20% infill unless noted).

## Still open

- FS0403-FB eye pitch and blink parts (no maker drawing yet; measure the servo first).
- Power supply mounting holes.
- Base box drilling templates.
