# VERA print plan, 140 PETG parts

*30 Dec 2026. Made from the STLs in `print_STL/` (design v33); the CAD was not changed.*

**No slicer is installed on this Mac**, so the grams and hours are **estimates from the STL geometry, not slicer output**. Expect ±25%. Before printing, slice each plate and check its time and supports. The method is at the end.

> **Update for CAD v67 (v13 neck fix, 30 Dec 2026):**
> - **P03_main_carrier:** print **flat on its +Y face at 100% infill** (solid). The pitch-torque strength check (SF 2.8 at full stall) assumes solid PETG, with bending stress running along the layers. 74.3 cm³ → about 94 g and 9.7 h (was 59.5 g / 7.5 h at 20% infill).
> - **P13_jaw_servo_mount:** print **on its −X side at 100% infill**, as it shares the pitch load. About 21.5 g and 2.6 h.
> - **Removed:** P10_pitch_lug_L, P10_pitch_lug_R, P35_head_pitch_lever, RL07_roll_drive_hub and the 2 head-pitch link eyes, all replaced by metal parts.
> - **Changed STLs (same orientation):** P03, P13, P_motor_tray_face_lower_lip, RL02_roll_saddle.
> - **New totals, estimated:** about **1020 g** and **122 h**. Still covered by 2 × 1 kg spools, but with only about 10% spare instead of 15%.
> - Metal fit-test copies are in `test_prints/`, at 100% infill: R_pitch_cradle_TEST (about 26 g), R_pitch_lever_TEST, B_pitch_axle_R_TEST, R_roll_drive_plate_TEST, R_crank_head_pitch_TEST, R_link_head_pitch_TEST.

## Totals

| | |
|---|---|
| Plates | 9 (on a 220 × 220 × 250 mm bed) |
| Filament | **about 993 g** PETG, supports included |
| Print time | **about 121 h** (5.0 days of machine time) |
| Spools | **2 × 1 kg**: covers the estimate plus about 15% for brims, purge and one failed plate (about 1.14 kg), and still covers a reprint of P02 |

All print settings assume PETG, a 0.4 mm nozzle, 0.2 mm layers, 3 walls, 5 top and 4 bottom layers, 20% gyroid infill, and supports only where marked.

Orientations use the STL axes as exported (Z up). For example, "on its +X side" means the part's +X face goes on the bed.

## Plates, in print order

### Plate 1. Neck and base

**14 parts · about 164 g · about 18.5 h · supports: yes · tallest 56 mm · uses 213 × 208 mm of the bed**

| Part | Orientation | H mm | Supports | Brim | g | h |
|---|---|---|---|---|---|---|
| P12_bench_pedestal | as exported (−Z face on bed) | 56.5 | yes |  | 141.3 | 15.85 |
| P34_yaw_motor_pedestal | upside down (+Z face on bed) | 9.0 | no |  | 8.0 | 0.96 |
| P33_head_yaw_lever | upside down (+Z face on bed) | 3.0 | no |  | 1.5 | 0.21 |
| RL08_roll_servo_spacer | on its +Y face | 4.1 | no |  | 1.1 | 0.16 |
| P_motor_clamp_head_pitch | on its +X side | 8.0 | yes |  | 2.4 | 0.33 |
| B_yaw_inner_spacer | upside down (+Z face on bed) | 9.0 | no |  | 1.1 | 0.16 |
| B_yaw_lower_inner_spacer | upside down (+Z face on bed) | 2.5 | no |  | 0.3 | 0.04 |
| B_yaw_upper_inner_spacer | upside down (+Z face on bed) | 3.0 | no |  | 0.4 | 0.05 |
| ~~RL07_roll_drive_hub~~ | **REMOVED in v13 (metal replacement). Do not print.** | | | | 0 | 0 |
| ~~P35_head_pitch_lever~~ | **REMOVED in v13: replaced by the 6061 pitch lever. Do not print.** | | | | 0 | 0 |
| ~~R_link_eye_head_pitch_motor~~ | **REMOVED in v13 (metal replacement). Do not print.** | | | | 0 | 0 |
| ~~R_link_eye_head_pitch_output~~ | **REMOVED in v13 (metal replacement). Do not print.** | | | | 0 | 0 |
| R_link_eye_head_yaw_motor | upside down (+Z face on bed) | 3.8 | no | yes | 0.2 | 0.03 |
| R_link_eye_head_yaw_output | upside down (+Z face on bed) | 3.8 | no | yes | 0.2 | 0.03 |

### Plate 2. Neck and base

**7 parts · about 182 g · about 21.9 h · supports: yes · tallest 63 mm · uses 212 × 214 mm of the bed**

| Part | Orientation | H mm | Supports | Brim | g | h |
|---|---|---|---|---|---|---|
| P32_yaw_turntable | as exported (−Z face on bed) | 8.0 | no |  | 42.8 | 4.93 |
| P11_neck_pitch_yoke | as exported (−Z face on bed) | 50.0 | yes |  | 48.5 | 5.71 |
| RL01_roll_base | as exported (−Z face on bed) | 36.0 | yes |  | 31.8 | 3.96 |
| RL02_roll_saddle | upside down (+Z face on bed) | 14.0 | yes |  | 21.6 | 2.66 |
| P51_esp32_cradle | as exported (−Z face on bed) | 6.0 | no |  | 9.9 | 1.31 |
| P_motor_tray_head_pitch | as exported (−Z face on bed) | 63.2 | yes |  | 18.9 | 2.49 |
| B_yaw_outer_spacer | upside down (+Z face on bed) | 9.0 | no |  | 3.3 | 0.44 |

### Plate 3. Neck and base

**7 parts · about 63 g · about 8.4 h · supports: yes · tallest 50 mm · uses 213 × 101 mm of the bed**

| Part | Orientation | H mm | Supports | Brim | g | h |
|---|---|---|---|---|---|---|
| P52_regulator_carrier | as exported (−Z face on bed) | 9.0 | no |  | 13.4 | 1.73 |
| P30_yaw_bearing_cap | upside down (+Z face on bed) | 3.0 | no |  | 5.3 | 0.72 |
| P_motor_tray_head_yaw | as exported (−Z face on bed) | 31.0 | yes |  | 18.7 | 2.42 |
| ~~P10_pitch_lug_L~~ | **REMOVED in v13: replaced by the metal pitch cradle. Do not print.** | | | | 0 | 0 |
| ~~P10_pitch_lug_R~~ | **REMOVED in v13: replaced by the metal pitch cradle. Do not print.** | | | | 0 | 0 |
| P53_grommet_doubler | upside down (+Z face on bed) | 2.0 | no |  | 2.5 | 0.34 |
| P31_hollow_yaw_shaft | upside down (+Z face on bed) | 50.0 | yes |  | 10.4 | 1.36 |

### Plate 4. Main frame and left eye

**1 part · about 313 g · about 35.8 h · supports: yes · tallest 198 mm · uses 214 × 197 mm of the bed**

| Part | Orientation | H mm | Supports | Brim | g | h |
|---|---|---|---|---|---|---|
| P02_rear_service_cover | tilted on its rim: rotate about 132° about X (see note) | 197.7 | yes (brim; see P02 note) | yes | 303.7 | 34.94 |

### Plate 5. Main frame and left eye

**15 parts · about 111 g · about 14.3 h · supports: yes · tallest 52 mm · uses 213 × 180 mm of the bed**

| Part | Orientation | H mm | Supports | Brim | g | h |
|---|---|---|---|---|---|---|
| P03_main_carrier | **on its +Y face (flat) — required** | 5.0 | no |  | **94.3** | **9.7** |
| P20_eye_yaw_cage_L | on its −Y face | 25.1 | yes | yes | 1.5 | 0.21 |
| P_motor_tray_eye_yaw_L | as exported (−Z face on bed) | 25.0 | yes |  | 9.4 | 1.28 |
| P_motor_tray_blink_L | on its −X side | 25.1 | yes |  | 7.3 | 0.99 |
| P04_eye_support_L | on its +X side | 24.0 | yes |  | 3.0 | 0.41 |
| EH01_electronics_hub_bracket | as exported (−Z face on bed) | 52.0 | yes |  | 16.5 | 2.21 |
| P_motor_tray_eye_pitch_L | on its −X side | 29.0 | yes |  | 8.2 | 1.08 |
| P_motor_clamp_eye_yaw_L | upside down (+Z face on bed) | 2.0 | no |  | 1.1 | 0.16 |
| P22_upper_lid_L | upside down, tilted about 15° (down = (0.0, -0.26, 0.97)) | 13.1 | yes | yes | 0.3 | 0.05 |
| P21_eye_pitch_fork_L | on its −X side | 15.2 | yes | yes | 0.2 | 0.04 |
| R_crank_eye_yaw_L | upside down (+Z face on bed) | 3.9 | no |  | 0.3 | 0.04 |
| R_iris_L | on its +Y face | 1.0 | no (see iris note) | yes | 0.0 | 0.00 |
| R_link_eye_eye_yaw_L_motor | upside down (+Z face on bed) | 3.1 | no | yes | 0.1 | 0.01 |
| R_link_eye_eye_yaw_L_output | as exported (−Z face on bed) | 3.1 | no | yes | 0.1 | 0.01 |
| R_pupil_L | on its +Y face | 0.3 | no (see iris note) | yes | 0.0 | 0.00 |

### Plate 6. Right eye

**13 parts · about 32 g · about 4.6 h · supports: yes · tallest 29 mm · uses 213 × 62 mm of the bed**

| Part | Orientation | H mm | Supports | Brim | g | h |
|---|---|---|---|---|---|---|
| P20_eye_yaw_cage_R | on its −Y face | 25.1 | yes | yes | 1.5 | 0.21 |
| P_motor_tray_eye_yaw_R | as exported (−Z face on bed) | 25.0 | yes |  | 9.4 | 1.28 |
| P_motor_tray_blink_R | on its +X side | 25.1 | yes |  | 7.4 | 1.01 |
| P04_eye_support_R | on its −X side | 24.0 | yes |  | 3.0 | 0.41 |
| P_motor_tray_eye_pitch_R | on its +X side | 29.0 | yes |  | 8.2 | 1.08 |
| P_motor_clamp_eye_yaw_R | upside down (+Z face on bed) | 2.0 | no |  | 1.1 | 0.16 |
| P22_upper_lid_R | upside down, tilted about 25° (down = (0.0, -0.42, 0.91)) | 11.8 | yes | yes | 0.3 | 0.05 |
| P21_eye_pitch_fork_R | on its +X side | 15.2 | yes | yes | 0.2 | 0.04 |
| R_crank_eye_yaw_R | upside down (+Z face on bed) | 3.9 | no |  | 0.3 | 0.04 |
| R_iris_R | on its +Y face | 1.0 | no (see iris note) | yes | 0.0 | 0.00 |
| R_link_eye_eye_yaw_R_motor | upside down (+Z face on bed) | 3.1 | no | yes | 0.1 | 0.01 |
| R_link_eye_eye_yaw_R_output | as exported (−Z face on bed) | 3.1 | no | yes | 0.1 | 0.01 |
| R_pupil_R | on its +Y face | 0.3 | no (see iris note) | yes | 0.0 | 0.00 |

### Plate 7. Brows, mouth and jaw

**9 parts · about 71 g · about 9.5 h · supports: yes · tallest 42 mm · uses 212 × 133 mm of the bed**

| Part | Orientation | H mm | Supports | Brim | g | h |
|---|---|---|---|---|---|---|
| P13_jaw_servo_mount | **on its −X side — required** | 42.0 | yes |  | **21.5** | **2.6** |
| P_motor_tray_face_lower_lip | on its +X side | 28.5 | yes |  | 10.1 | 1.34 |
| P_motor_tray_face_brow_L | on its +X side | 27.1 | yes |  | 9.8 | 1.31 |
| P_motor_tray_face_brow_R | on its −X side | 27.1 | yes |  | 9.8 | 1.31 |
| P08_jaw_cradle | as exported (−Z face on bed) | 35.5 | yes |  | 9.4 | 1.23 |
| P40_face_guide_lower_lip | on its +X side | 25.1 | yes |  | 3.3 | 0.44 |
| P_motor_tray_face_upper_lip | on its −X side | 25.1 | yes |  | 8.0 | 1.08 |
| P41_face_plunger_brow_L | on its +X side | 4.0 | no | yes | 0.5 | 0.07 |
| R_jaw_link_eye_jaw | on its −X side | 4.0 | no | yes | 0.3 | 0.04 |

### Plate 8. Brows, mouth and jaw

**62 parts · about 55 g · about 7.8 h · supports: yes · tallest 28 mm · uses 213 × 121 mm of the bed**

| Part | Orientation | H mm | Supports | Brim | g | h |
|---|---|---|---|---|---|---|
| P_motor_tray_face_corner_L | on its +X side | 28.5 | yes |  | 8.8 | 1.19 |
| P_motor_tray_face_corner_R | on its −X side | 28.5 | yes |  | 8.8 | 1.19 |
| P40_face_guide_corner_L | as exported (−Z face on bed) | 21.8 | yes |  | 3.0 | 0.42 |
| P40_face_guide_corner_R | as exported (−Z face on bed) | 21.8 | yes |  | 3.0 | 0.42 |
| P09_jaw_bearing_block_L | on its +X side | 8.0 | no |  | 3.7 | 0.48 |
| P09_jaw_bearing_block_R | on its +X side | 8.0 | no |  | 3.7 | 0.48 |
| P40_face_guide_upper_lip | as exported (−Z face on bed) | 13.6 | yes |  | 2.5 | 0.35 |
| P40_face_guide_brow_L | as exported (−Z face on bed) | 13.6 | yes |  | 2.2 | 0.31 |
| P40_face_guide_brow_R | as exported (−Z face on bed) | 13.6 | yes |  | 2.2 | 0.31 |
| P41_face_plunger_brow_R | on its +X side | 4.0 | no | yes | 0.5 | 0.07 |
| P41_face_plunger_corner_L | on its +X side | 4.0 | no | yes | 0.5 | 0.07 |
| P41_face_plunger_corner_R | on its +X side | 4.0 | no | yes | 0.5 | 0.07 |
| P41_face_plunger_lower_lip | on its +X side | 4.0 | no | yes | 0.5 | 0.07 |
| P41_face_plunger_upper_lip | on its +X side | 4.0 | no | yes | 0.5 | 0.07 |
| P06_skin_backing_brow_L | on its −Y face | 6.3 | yes |  | 0.8 | 0.11 |
| P06_skin_backing_brow_R | on its −Y face | 6.3 | yes |  | 0.8 | 0.11 |
| P06_skin_backing_corner_L | on its −Y face | 6.3 | yes |  | 0.7 | 0.10 |
| P06_skin_backing_corner_R | on its −Y face | 6.3 | yes |  | 0.8 | 0.11 |
| P06_skin_backing_lower_lip | on its −Y face | 5.4 | yes |  | 0.6 | 0.09 |
| P15_jaw_drive_lever | as exported (−Z face on bed) | 17.5 | no |  | 1.0 | 0.15 |
| P06_skin_backing_chin_R | on its −Y face | 6.3 | yes |  | 0.7 | 0.10 |
| P06_skin_backing_chin_L | on its −Y face | 6.3 | yes |  | 0.7 | 0.10 |
| P06_skin_backing_upper_lip | on its −Y face | 5.2 | yes |  | 0.6 | 0.08 |
| R_chin_strut_R | on its +X side (same as L) | 5.0 | no | yes | 0.6 | 0.08 |
| R_jaw_link_eye_servo | on its −X side | 4.0 | no | yes | 0.3 | 0.04 |
| R_crank_face_brow_L | on its +X side | 3.0 | no |  | 0.2 | 0.03 |
| R_crank_face_brow_R | on its +X side | 3.0 | no |  | 0.2 | 0.03 |
| R_crank_face_corner_L | on its +X side | 5.4 | no |  | 0.3 | 0.05 |
| R_crank_face_corner_R | on its −X side | 5.4 | no |  | 0.3 | 0.05 |
| R_crank_face_lower_lip | on its +X side | 5.4 | no |  | 0.3 | 0.05 |
| R_crank_face_upper_lip | on its +X side | 3.0 | no |  | 0.2 | 0.03 |
| R_chin_strut_L | on its +X side | 5.0 | no | yes | 0.5 | 0.08 |
| P05_magnet_cup_brow_L | on its −Y face | 4.0 | no |  | 0.3 | 0.04 |
| P05_magnet_cup_brow_R | on its −Y face | 4.0 | no |  | 0.3 | 0.04 |
| P05_magnet_cup_corner_L | on its −Y face | 4.0 | no |  | 0.3 | 0.04 |
| P05_magnet_cup_corner_R | on its −Y face | 4.0 | no |  | 0.3 | 0.04 |
| P05_magnet_cup_lower_lip | on its −Y face | 4.0 | no |  | 0.3 | 0.04 |
| P05_magnet_cup_upper_lip | on its −Y face | 4.0 | no |  | 0.3 | 0.04 |
| R_link_eye_face_brow_L_motor | on its +X side | 3.8 | no | yes | 0.2 | 0.03 |
| R_link_eye_face_brow_L_output | on its +X side | 3.8 | no | yes | 0.2 | 0.03 |
| R_link_eye_face_brow_R_motor | on its +X side | 3.8 | no | yes | 0.2 | 0.03 |
| R_link_eye_face_brow_R_output | on its +X side | 3.8 | no | yes | 0.2 | 0.03 |
| R_link_eye_face_corner_L_motor | on its +X side | 3.8 | no | yes | 0.2 | 0.03 |
| R_link_eye_face_corner_L_output | on its +X side | 3.8 | no | yes | 0.2 | 0.03 |
| R_link_eye_face_corner_R_motor | on its +X side | 3.8 | no | yes | 0.2 | 0.03 |
| R_link_eye_face_corner_R_output | on its +X side | 3.8 | no | yes | 0.2 | 0.03 |
| R_link_eye_face_lower_lip_motor | on its +X side | 3.8 | no | yes | 0.2 | 0.03 |
| R_link_eye_face_lower_lip_output | on its +X side | 3.8 | no | yes | 0.2 | 0.03 |
| R_link_eye_face_upper_lip_motor | on its +X side | 3.8 | no | yes | 0.2 | 0.03 |
| R_link_eye_face_upper_lip_output | on its +X side | 3.8 | no | yes | 0.2 | 0.03 |
| B_face_stop_brow_L_front | on its +Y face | 1.5 | no | yes | 0.0 | 0.01 |
| B_face_stop_brow_L_rear | on its +Y face | 1.5 | no | yes | 0.0 | 0.01 |
| B_face_stop_brow_R_front | on its +Y face | 1.5 | no | yes | 0.0 | 0.01 |
| B_face_stop_brow_R_rear | on its +Y face | 1.5 | no | yes | 0.0 | 0.01 |
| B_face_stop_corner_L_front | on its +Y face | 1.5 | no | yes | 0.0 | 0.01 |
| B_face_stop_corner_L_rear | on its +Y face | 1.5 | no | yes | 0.0 | 0.01 |
| B_face_stop_corner_R_front | on its +Y face | 1.5 | no | yes | 0.0 | 0.01 |
| B_face_stop_corner_R_rear | on its +Y face | 1.5 | no | yes | 0.0 | 0.01 |
| B_face_stop_lower_lip_front | on its +Y face | 1.5 | no | yes | 0.0 | 0.01 |
| B_face_stop_lower_lip_rear | on its +Y face | 1.5 | no | yes | 0.0 | 0.01 |
| B_face_stop_upper_lip_front | on its +Y face | 1.5 | no | yes | 0.0 | 0.01 |
| B_face_stop_upper_lip_rear | on its +Y face | 1.5 | no | yes | 0.0 | 0.01 |

### Plate 9. Eye pitch and blink cranks and link eyes

**12 parts · about 1 g · about 0.3 h · supports: no · tallest 3 mm · uses 204 × 14 mm of the bed**

| Part | Orientation | H mm | Supports | Brim | g | h |
|---|---|---|---|---|---|---|
| R_crank_blink_L | on its +X side | 2.0 | no |  | 0.2 | 0.03 |
| R_crank_blink_R | on its +X side | 2.0 | no |  | 0.2 | 0.03 |
| R_crank_eye_pitch_L | on its +X side | 2.0 | no |  | 0.1 | 0.02 |
| R_crank_eye_pitch_R | on its +X side | 2.0 | no |  | 0.1 | 0.02 |
| R_link_eye_blink_L_motor | on its +X side | 2.6 | no | yes | 0.1 | 0.01 |
| R_link_eye_blink_L_output | on its +X side | 2.6 | no | yes | 0.1 | 0.01 |
| R_link_eye_blink_R_motor | on its +X side | 2.6 | no | yes | 0.1 | 0.01 |
| R_link_eye_blink_R_output | on its +X side | 2.6 | no | yes | 0.1 | 0.01 |
| R_link_eye_eye_pitch_L_motor | on its −X side | 2.6 | no | yes | 0.1 | 0.01 |
| R_link_eye_eye_pitch_L_output | on its −X side | 2.6 | no | yes | 0.1 | 0.01 |
| R_link_eye_eye_pitch_R_motor | on its −X side | 2.6 | no | yes | 0.1 | 0.01 |
| R_link_eye_eye_pitch_R_output | on its −X side | 2.6 | no | yes | 0.1 | 0.01 |

## Notes

**Plate 4: P02_rear_service_cover is the hard one.**
- **Why it's awkward:** it measures 178 × 110 × 225 mm. Printed rim-down it needs 223 mm across the bed's diagonal, so it doesn't fit a 220 bed.
- **Planned orientation:** tilted on its rim. Rotate about 132° about X, so the direction (0.04, −0.74, 0.68) points down. That's 198 mm tall, 214 × 197 mm on the bed, and only about 187 mm² of flat contact. Use a 8–10 mm brim and tree supports. Estimate: about 304 g, 35 h, of which about 73 g is support.
- **Alternative:** upright, as exported. That's 225 mm tall, with a 7685 mm² flat base on the bed, but much more support inside: about 470 g and 47 h.
- **Either way:** it's the longest, most failure-prone print. Watch the first layers, and check it in the slicer first. I haven't changed the CAD, and splitting it would be a CAD change.

**Iris and pupil (R_iris_L/R, R_pupil_L/R): these probably can't be printed as modelled.**
- **Iris:** a dish about 9.2 mm across and 1.0 mm deep, but its wall is only about 0.1 mm thick (6.9 mm³ in 141 mm² of surface).
- **Pupil:** a 4 mm disc, 0.26 mm thick.
- **What that means:** a 0.4 mm nozzle can't make the iris wall. Most slicers will drop it or print a smear. The pupil is one layer at best.
- **Suggestion:** paint them onto the eye globe instead, or try printing them flat at a 0.1 mm layer height. They're listed on plates 5 and 6, but they add 0 g and 0 h.

**Brims:** a part marked "yes" for brim has under 25 mm² of flat contact or is tall for its base. The link eyes, P41 plungers, P20 cages and P22 lids are all round or curved where they touch the bed. Use a 3–5 mm brim, or enable the slicer's brim for small parts.

**Supports:**
- "yes" means my overhang check found more than about 20 mm² of surface that faces down by more than 45° and sits more than 0.5 mm above whatever is under it.
- Small round holes lying sideways (under about 6 mm) bridge on their own, so they weren't counted.
- Use "touching build plate only" first, where the slicer shows that's enough.
- For the motor trays, tree or organic supports keep the servo pockets clean.

**Plate order:** plates follow the order you gave, and parts from different groups are never mixed on one plate. To keep the risk of one failure under about a day, a plate is capped at about 22 h. Plate 9 (eye pitch and blink cranks and link eyes) prints last, as asked.

**Not included:** the three `_TEST` copies in `test_prints/` (about 3 g together, at 100% infill), the metal parts and the silicone parts.

## How the estimates were made

1. **Orientation:** for each STL, I tried the 6 axis directions plus the directions of its largest flat faces (P02 got an extra search over 600 tilted directions). For each, I:
   - measured height and flat bed contact;
   - estimated support by casting rays down from every overhang to the part below or to the bed;
   - checked the footprint, including turning it on the bed, against 214 × 214 mm (3 mm margin each side) and the height against 250 mm.

   It picks the orientation with the least support and height that still has enough bed contact.
2. **Plates:** a 1 mm grid packer, 5 mm between parts, biggest parts first, plates capped at 22 h, and a group's plates rebalanced when the last one was nearly empty.
3. **Grams:**
   - walls and skins = surface area × 1.2 mm (capped at the part's solid volume);
   - infill = 20% of the rest;
   - support = 12% of the support volume;
   - PETG density 1.27 g/cm³, plus 3% per plate for skirt and brim.
4. **Hours:** walls at 1.6 mm³/s, infill at 3.5 mm³/s and supports at 3.0 mm³/s (typical PETG speeds of 40–50 mm/s on a printer this size). Plus 0.6 s per part per layer for travel, 2.5 s per layer change, and 10 min per plate for heating and levelling.
5. **What's measured and what's assumed:** part volume and surface come straight from the STLs and match CAD within 0.8%. Everything else (speeds, wall count, support density) is an assumed typical setting, so slicer numbers will differ.
