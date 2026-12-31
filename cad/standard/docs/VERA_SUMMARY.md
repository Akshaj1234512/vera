# VERA head summary (30 Dec 2026)

## LATEST: neck drive fix complete — Fusion **v67** (saved, nothing unsaved)

**Result:**
- **Every yaw, roll and pitch joint passes at full servo stall** under the rule "2.5 or more at stall".
- **No set screw or friction joint carries neck torque or head weight any more.** Every load goes through bolts, spring pins, splines or one-piece metal parts.
- **Nothing is on HOLD from this task.**

The work is saved as v54–v67 of `VERA_head_v6_3axis`, with one note per save.

**Not touched:** FS0403-FB ears, PSU holes, drill templates, the order sheet, `VERA_servo_hard_limits.json`. Nothing was bought, deleted, committed or pushed.

**Parts removed from the CAD assembly (files kept):**
- RL07 roll hub, the roll drive-dog screw and the roll hub set screw;
- the 2 PETG head-pitch link eyes and the pitch rod;
- P10_pitch_lug_L, P10_pitch_lug_R, P35_head_pitch_lever and their 2 set screws.

### 1. Pass / fail for every neck joint

| Joint | How load is carried now | Lowest SF at full stall | Lowest SF holding the head | Result |
|---|---|---|---|---|
| **Yaw drive** (unchanged since v53) | Link → P33 lever, screwed to the P31 flange with 4 × M3×18 | 3.0 (P33 spigot root, at the listed 10 kg·cm) | 4+ | **PASS**. A clone MG995 really making 15 kg·cm would bring this to 2.0. |
| **Yaw head weight** | 8 mm spacer onto the bearing shoulder | > 10 | > 10 | **PASS** |
| **Roll drive** | Horn → 4 × M3×6 countersunk → 6061 roll plate → 2 standoffs → inserts in RL02 | 3.2 (RL02 twisting) | 10 | **PASS** |
| **Roll support** | Ø8 axles in 688ZZ bearings, weight only | 29 | 29 | **PASS** (bearing static rating not checked) |
| **Pitch linkage** | 22 mm 6061 crank, 6061 link plate, 17-4PH pins; torque gain 1.00 over ±12° | 5.3 (lever arm) / 5.5 (pins) | 25 | **PASS** |
| **Pitch drive** | Lever → spring pin → 17-4PH axle → spring pin → **6061 cradle** → 8 × M3 → P03 at both sides | **2.8 (P03 and P13, the basis you accepted)**; metal parts 3.6 or more | 13 | **PASS** |
| **Pitch left support** | 303 axle in the cradle's left boss, weight only; set screw locates it sideways only | > 20 | > 20 | **PASS** |
| Servo holding margin | Pitch HPS-4527SG 3.43 / 0.72 N·m; roll IB53BHU 2.94 / 0.94 N·m | — | 4.7 / 3.1 | **PASS** |

### 2. Pitch drive as built

**Cradle** (`R_pitch_cradle`, machined 6061-T6, about 55 g):
- **Bosses:** two 18 × 18 square bosses with Ø8 H7 bores on the pitch axis.
  - The right boss has a Ø10 spigot that bears on the 688 inner race, and a Ø3 cross-hole for the spring pin.
  - The left boss has an M3 set-screw hole that only stops the axle sliding.
- **Arms and necks:** 10 × 10 arms, and 8 × 10 necks through the existing skin openings.
- **Flanges:** 4 mm flanges on P03's front face. The right one is notched away from the jaw window and its pushrod.
- **Crossbar:** 5 × 12, behind the cable trunk, so both sides of P03 share the torque.
- **Machining:** every face is square to an axis, so it can be 3-axis milled in 2–3 setups.

**Lever** (`R_pitch_lever`, 6061-T6, replaces P35):
- a 3 mm plate (link pin hole Ø3.2 at the same place as before);
- a Ø14 outer hub with the spring-pin hole;
- a Ø10 inner spigot that bears on the 688 inner race and passes through the circlip (inner diameter 12.8).

**Right axle** (`B_pitch_axle_R`, 17-4PH H900):
- Ø8 h6 × 32.7 mm, with two Ø3 cross-holes: along z at x 61 (cradle) and along y at x 84.5 (lever).
- It sits in the **same 688ZZ bearing**.

**Pins:** ISO 8752 heavy slotted spring pins, 3 × 18 (cradle) and 3 × 14 (lever).
- **Holes:** machined by Xometry in all three parts, Ø3.0 +0.10/0, positioned ±0.05 from the datum faces. No drilling at assembly: 17-4PH H900 is about 40 HRC and can't be hand-drilled.
- **Play:** the spring pin preloads itself, so the drive has **zero rotational play**. This is the lowest-play option a student team can actually build.
- **Retention:** the pins are held by their own spring force and sit flush inside the boss and hub, so they can't fall out.

**Sideways location:** the head is held on the right bearing's inner race, between the cradle spigot and the lever spigot (both cross-pinned to the axle). Set end play to 0.05–0.1 mm with DIN 988 8 × 14 shims. The left axle floats in its bearing.

**Cradle bolts to P03:**
- **Top:** 4 × M3×16 at the old M2 positions. On the right they go through P03 and the P13 flange into M3 nuts; on the left through P03 and the lower-lip tray flange into 2 small tapped nut plates (M3 nuts 6 mm apart would overlap and hit the tray rib).
- **Bottom:** 4 × M3×12 through P03 into two tapped 304 stainless backing bars (no room for nuts under P13 and the tray).
- Tighten to 0.8 N·m with Loctite 243.

**P03, P13 and tray changes:**
- **P03:** 8 holes opened to M3 Ø3.4. The jaw-servo window corners are rounded R3, R3, R3 and R2, as much as fits without reaching the jaw pushrod.
- **P13:** its 2 mm pocket behind the right bolts is filled solid; 2 holes opened to M3.
- **Lower-lip tray:** 2 holes opened to M3.

### 3. Full pitch-chain safety factors

Assumptions:
- HPS-4527SG stall 3.43 N·m; holding = 1.5 × head weight moment = 0.72 N·m.
- 6061-T6 yield 276 MPa; 17-4PH H900 yield 1170 MPa; A2-70 450 MPa.
- PETG solid (100% infill): 39 MPa along layers, 16 MPa between layers.
- Hand calculations, no FEA. Script: `sf_v13.py` (local analysis folder, not in this repo).

| Part | Check | SF stall | SF holding |
|---|---|---|---|
| Pitch servo ears (2 × M3 into tray inserts) | insert bearing, PETG 16 | 5.3 | 25 |
| 25T disc screws (4 × ISO 10642 M3×6) | shear | 9.5 | 45 |
| Crank 6061 (22 mm) | arm bending | 5.7 | 27 |
| Link 6061 plate | axial / buckling / hole | 15 | 73 |
| Link pins Ø3 (crank and lever), **17-4PH** | bending, 3.5 mm lever arm | 5.5 | 26 (in 303 it would be 1.1) |
| Lever 6061 | arm bending / pin hole / hub twisting at the cross-hole | 5.3 / 16 / 9.0 | 25 or more |
| Spring pins 3 mm (catalogue minimum double shear 6.3 kN) | shear, 429 N per plane | 7.3 | 35 |
| Lever hub / cradle boss around the pins | pin bearing | 5.8 / 9.6 | 27 or more |
| Right axle 17-4PH | twisting at the cross-hole (Kt 1.6) / bending | 8.5 / 45 | 40 or more |
| Cradle arm / crossbar (full torque) / neck / flange | twisting / twisting / bending / bending | 9.7 / **3.6** / 10.7 / 4.7 | 17 or more |
| Cradle bolts (8 × M3 A2) | prying tension, one side taking everything | 26 | 125 |
| Backing bars and nut plates, 304 SS | thread strip | 16 | — |
| **P03** (5 mm, printed flat, 100% infill) | bending around both flanges, holes and window corners ×1.8, along layers | **2.8** | 13 |
| **P13** flange (printed on −X, 100% infill) | shares P03's bending (stress runs along its layers); jaw servo load is small | **2.8** | 13 |
| Left cradle boss, 303 axle, left bearing | weight only, about 12 N | > 20 | > 20 |
| Right 688ZZ | 183 N vs about 670 N static rating | 3.7 | 15 (rating not checked) |

**Accepted basis for P03:** 2.8 at stall, with holes counted, using the along-layer strength. Ignoring the holes it is 5.1. Using the 16 MPa between-layer strength it would be 1.2: that is why P03 **must be printed flat on its +Y face at 100% infill**.

The roll and yaw tables are unchanged from the v63 and v53 sections:
- roll: lowest 3.2 at stall (RL02), standoffs 3.8;
- yaw: lowest 3.0 (P33 spigot root).

### 4. Assembly order and tool access

**Pitch, part 1: head on the bench**
1. Fit P13 and the lower-lip tray to P03 as before.
2. Hold the cradle against P03's front. Fit the 4 top M3×16 from the front:
   - right side: M3 nuts behind the P13 flange;
   - left side: the 2 nut plates behind the tray flange.
   - Hold the nuts and plates with pliers. **Do this before fitting the face-corner R tray**, because it leaves only about 6 mm of hand room behind the right nuts (not checked by hand).
3. Fit the 4 bottom M3×12 into the 2 tapped bars (hold them under P13 and the tray). Tighten all 8 to 0.8 N·m with Loctite 243.
   - All 8 heads face forward with a clear straight hex-key path. **Fit P08 (jaw cradle) and the face parts only after this**, because P08 blocks the key to the top bolts.

**Pitch, part 2: into the neck**

4. Press the 688s into the yoke and fit the right circlip. Lower the head so the cradle bosses sit between the yoke arms (0.3 mm gap each side).
5. **Left side:** slide the 303 axle in from outside, then the M3×5 set screw from the top.
6. **Right side:**
   - Slide the 17-4PH axle in from outside until it meets the boss and line up the cross-hole.
   - Support the boss from below and drive the 3 × 18 spring pin from the top with a 3 mm punch. The space above is clear: P03 ends at x 44 and the boss is at x 55–67.
7. **Lever:** slide it on so the spigot touches the inner race, and check end play. Add DIN 988 shims if it's over 0.1 mm. Drive the 3 × 14 pin from the side; it's outside the yoke and clear.
8. **Link pin:** fit it through the link and lever, with its E-clip, as before.

**Roll**, unchanged from v63:
1. RL02 on its axles.
2. Standoffs into the RL02 inserts.
3. Horn to plate on the bench.
4. Plate to the standoffs before the servo.
5. Servo last: spline into the horn, then its flange screws from behind.

### 5. Checks run on v67

Results are in a local analysis folder (not in this repo). That is now the permanent folder; the old scratch copies were lost when the Terminal restarted.

| Check | Result |
|---|---|
| Static interference, all new and changed parts vs the whole assembly (11 205 pairs) | **Clean.** Only intended screw threads in the bars and plates; the existing jaw and lower-lip servo screw pilots; and a 0.0006 mm³ P03-to-skin touch. |
| Full neck sweep: yaw −25/0/25 × roll −20/0/20 × pitch −12/−6/0/6/12 (45 poses); all moving groups vs everything; closest gaps measured | **No unintended contact.** The only hits are the cable-trunk segment handoffs (intended). |
| Closest gaps in that sweep | **crossbar to cable trunk 1.59 mm** (needs ≥ 1); cradle boss to yoke face 0.3 (sideways running gap); lever to yoke 1.6; lever to circlip 1.4; link to lever 0.5 (spacer) |
| Roll in 5° steps | **Not re-run.** The earlier 5° roll sweep results were lost; roll is covered by the ±20 extremes above. |
| Eye / brow sweep | Not re-run: no eye or brow part changed. |
| Jaw | No jaw sweep tool. The window corner arcs sit at x 6.5–9.5 and 13.5–16.5, and the pushrod at x 10.5–12.5. The jaw moves the pushrod only in y–z, so it stays at least 1 mm clear at any jaw angle. |
| Export check | All 12 exported files match CAD volume within 0.03%. |

### 6. Safe to print / on hold

- **Safe to print (new files):**
  - `P03_main_carrier.stl`: **flat on its +Y face, 100% infill**, about 94 g, 9.7 h;
  - `P13_jaw_servo_mount.stl`: on its −X side, **100% infill**;
  - `P_motor_tray_face_lower_lip.stl`;
  - `RL02_roll_saddle.stl`.
- **Safe to print (unchanged):** everything else in VERA_PRINT_PLAN.md (updated for v67; new total about 1020 g, 122 h).
- **Plastic fit-test copies of the metal parts** (in `test_prints/`, 100% infill, for fit only, not load):
  - `R_pitch_cradle_TEST.stl`, `R_pitch_lever_TEST.stl`, `B_pitch_axle_R_TEST.stl`;
  - `R_roll_drive_plate_TEST.stl`, `R_crank_head_pitch_TEST.stl`, `R_link_head_pitch_TEST.stl`.
- **Do not print:** P10_pitch_lug_L, P10_pitch_lug_R, P35_head_pitch_lever, RL07_roll_drive_hub, and the 2 head-pitch link eyes. They are replaced by metal; their files are left in place.
- **On hold (standing, not from this task):** FS0403-FB ears and cranks; PSU holes; base-box drill templates; PA12 link eyes (row 136: print in PETG first).

### 7. Order list changes since v53 (sheet NOT edited)

Rows refer to `VERA FINAL ORDER LIST v6`.

| # | Row | Part | Size / spec | Material | Qty | File | Replaces / removes |
|---|---|---|---|---|---|---|---|
| **Roll** | | | | | | | |
| 1 | NEW (Xometry) | Roll drive plate | 3.0 plate, 6 holes, 90° countersinks | 6061-T6 | 1 | `metal_STEP_DXF/R_roll_drive_plate.step` + `_profile.dxf` | RL07 print |
| 2 | 228 | RL07_roll_drive_hub print | | PETG | **1 → 0** | | removed |
| 3 | NEW | Hex standoff, M3 male–female | 5.5 AF, 15 mm body, 6 mm male thread | Al or brass | 2 | — (part number not checked) | — |
| 4 | 64 | ISO 10642 M3×6 countersunk | | A2 | **4 → 8** | | +4 horn → roll plate |
| 5 | NEW | ISO 10642 M3×8 countersunk | | A2 | 2 | | roll plate → standoffs |
| 6 | 65 | ISO 4762 M3×4 (roll drive dog) | | A2 | **1 → 0** | | removed |
| 7 | 60 | ISO 4029 M3×6 set screw (roll hub) | | A2 | **1 → 0** | | removed |
| 8 | 85 | Heat-set insert M3 × 5.7 | same pack of 50 | brass | need **6 → 8** | | no order change |
| 9 | 227 | RL02_roll_saddle print | | PETG | 1 | `print_STL/RL02_roll_saddle.stl` (new file) | old RL02 |
| **Pitch linkage** | | | | | | | |
| 10 | 286 (Xometry) | Head pitch crank | **new file: 22 mm arm**, same hub and countersinks | 6061-T6 3.0 | 1 | `metal_STEP_DXF/R_crank_head_pitch.step` + `_profile.dxf` | 12 mm crank file |
| 11 | NEW (Xometry) | Head pitch link | 3.0 plate, Ø3.2 holes 50.09 apart | 6061-T6 | 1 | `metal_STEP_DXF/R_link_head_pitch.step` + `_profile.dxf` | rows 272 + 273 and the pitch rod |
| 12 | 272, 273 | R_link_eye_head_pitch_motor / _output prints | | PETG | **1 → 0 each** | | removed |
| 13 | 136 (HOLD) | PA12 link eyes | | PA12 | **30 → 28** (checked in CAD) | | the 2 pitch eyes |
| 14 | 283 (Xometry) | Short-head link pin (pitch crank) | same size | **17-4PH H900** | 1 | `metal_STEP_DXF/B_link_pin_head_pitch_motor.step` | unspecified material |
| 15 | 282 (Xometry) | Large link pin Ø3: **1 of them is the pitch lever pin** | same size | **17-4PH H900** for that 1 | 1 of 14 | same file as row 282 | unspecified material |
| **Pitch drive** | | | | | | | |
| 16 | NEW (Xometry) | **Pitch cradle** | machined, Ø8 H7 bores, Ø3.0 +0.10/0 pin hole, M3 tapped hole, 8 × Ø3.4 | 6061-T6 | 1 | `metal_STEP_DXF/R_pitch_cradle.step` | rows 176 + 177 |
| 17 | 176, 177 | P10_pitch_lug_L / _R prints | | PETG | **1 → 0 each** | | removed |
| 18 | NEW (Xometry) | **Pitch lever** | turned + milled, Ø8 H7 bore, Ø3.0 +0.10/0 cross-hole, Ø3.2 pin hole | 6061-T6 | 1 | `metal_STEP_DXF/R_pitch_lever.step` | row 193 |
| 19 | 193 | P35_head_pitch_lever print | | PETG | **1 → 0** | | removed |
| 20 | NEW (Xometry) | **Right pitch axle** | Ø8 h6 × 32.7, 2 × Ø3.0 +0.10/0 cross-holes | **17-4PH H900** | 1 | `metal_STEP_DXF/B_pitch_axle_R_17-4PH.step` | one 24 mm piece of row 86 |
| 21 | 86 | Ø8 ground shaft, cut list | | 303 | cut **24, 24, 22, 16 → 24, 19.5, 16** | | pitch R now 17-4PH; rear roll axle 19.5 |
| 22 | NEW | ISO 8752 heavy spring pin | 3 × 18 | spring steel | 1 (+1 spare) | | cradle ↔ axle |
| 23 | NEW | ISO 8752 heavy spring pin | 3 × 14 | spring steel | 1 (+1 spare) | | lever ↔ axle |
| 24 | NEW | ISO 4762 M3×16 | cradle top bolts | A2-70 | 4 | | the 4 M2 attachment screws at the risers |
| 25 | 52 | ISO 7045 M2×16 pan (attachment) | | A2 | **10 → 6** | | assumed to be the row those 4 were counted in: not checked |
| 26 | 53 | ISO 4032 M2 nut | | A2 | **34 → 30** | | 4 attachment nuts |
| 27 | 62 | ISO 4762 M3×12 | | A2 | **12 → 16** | | +4 cradle bottom bolts |
| 28 | 72 | ISO 4032 M3 nut | | A2 | **14 → 16** | | +2 right cradle top bolts |
| 29 | NEW | Stainless flat bar | 3 × 6 mm, 100 mm long; cut 22 / 18 / 5.4 / 5.95, drill 2.5, tap M3 (6 holes) | 304 | 1 | `metal_STEP_DXF/B_pitch_backing_bars_and_nut_plates_profile.dxf`, `B_pitch_cradle_backing_bars.step`, `B_pitch_nut_plate_L_lower/upper.step` | — |
| 30 | NEW | M3 tap and 2.5 mm drill | | HSS | 1 each, if the team has none | | — |
| 31 | NEW | DIN 988 shim washer | 8 × 14, 0.1 / 0.2 / 0.5 mm assortment | steel | 1 pack | | sets pitch end play |
| 32 | NEW | Loctite 243 | | | 1, if none | | cradle bolts |
| 33 | 59 | ISO 4029 M3×5 set screw (pitch lugs) | | A2 | **2 → 1** | | left cradle boss only; sideways location, no load |
| 34 | 116 | M2.5×2.5 pitch-lever set screw | | | **1 → 0** | | removed |
| 35 | 156, 180, 222 | P03, P13, lower-lip tray prints | **P03 and P13 at 100% infill** | PETG | 1 each | `print_STL/P03_main_carrier.stl`, `P13_jaw_servo_mount.stl`, `P_motor_tray_face_lower_lip.stl` (new files) | old files |
| 36 | 104 | 688ZZ bearings | | | unchanged | | same bearings |

Not included: the changes from v53 itself (M3×18 ×4, M3×14 8 → 4, M2.5×4 2 → 1, link pins 15 → 14 + long pin, Heyco 2873). They are listed in the v53 section below.

### 7a. Small design choices I made

1. Spring pins instead of solid dowels: no reaming, zero play, they retain themselves.
2. Square bosses and axis-aligned faces, so the cradle is cheap to mill.
3. The head is held sideways on the right bearing only; the left axle floats.
4. The lever hub goes outboard of the lever, which is why the right axle now runs to x 88.
5. Left top bolts go into nut plates, and bottom bolts into tapped bars.
6. Cradle flanges and backing bars start at z 60: 0.57 mm above the skin's bottom surface. This is static, since they're on the same rigid body.
7. P13's pocket is filled so the bolts clamp solid material.
8. Window corner radii R3/R3/R3/R2.
9. The cradle and other new parts are in the head rigid group.

**Weight:** the head gets about 45 g heavier, nearly all at the pitch axis. The holding torque was not recalculated.

### 7b. NOT CHECKED

- Static rating of the eBay 688ZZ bearings.
- The 25T aluminium horn splines (roll and pitch) at stall.
- The servos' own plastic mounting ears.
- Part number for the standoffs.
- Whether the HPS-4527SG takes the 25T disc.
- The eBay PETG's strength. All PETG numbers are from the Prusament datasheet.
- The jaw servo wire route (no wire envelope modelled). The cradle top bolts reuse the old M2 positions; the nuts are 1.4 mm larger.
- Hand room behind P13 for the right nuts.
- The FT90M jaw servo's exact torque.
- Which M2 row counted the 4 removed attachment screws (#25).

The previous v63 section (roll fix and pitch linkage, with the decision history) is saved in a local backup folder (_superseded_v63, not in this repo).

---

## PREVIOUS: P31 load-path and drive fix (v53)

**What changed, in one line:** the head now sits on the yaw bearings through an 8 mm spacer, and P33 is screwed to the underside of the P31 flange by the 4 roll-base screws. No set screw carries yaw torque or head weight any more.

Saved as v43–v53 of `VERA_head_v6_3axis` (one save per step, notes in each version). Not touched: FS0403 ears, PSU holes, drill templates, the order sheet, `VERA_servo_hard_limits.json`. Nothing bought, deleted, committed or pushed. One CAD part was removed from the assembly: the P33 grub screw occurrence (it no longer exists in the design).

### 1. New load path (head → base), checked in CAD

| Step | Part | z (mm) | How it carries load |
|---|---|---|---|
| 1 | RL01 + P32 + **P31 flange** | −14 … −27 | Clamped by 4 × **M3×18** (heads in RL01 counterbores, through P32 and the flange's new **Ø3.4 clearance holes**) |
| 2 | **P33 lever (new one-piece part)** | −27 … −33.5 | Hub Ø32 fills the old 3.5 mm gap under the flange; the M3×18 thread 5 mm into its 4 Ø2.5 pilots |
| 3 | **Upper inner spacer, 3 → 8 mm** | −33.5 … −41.5 | Fills the old 5 mm gap; P33 hub sits on it |
| 4 | 6804 inner rings, inner spacer, lower spacer, collar | −41.5 … −70 | Inner stack closes with **zero gaps** from the flange (−27) to the collar (−70) |
| 5 | Balls → outer rings + outer spacer | −41.5 … −64.5 | Outer stack 7 + 9 + 7 = 23 mm = exactly the P12 bore depth, capped by P30 |
| 6 | **P12 shoulder** at z −64.5 | | Takes everything. **Changed:** the hole under the bearing opened Ø23.3 → **Ø25**, so the fixed shoulder touches only the outer ring (Ø25–32.1), not the turning inner ring (6804 inner-ring land about Ø23.5–24, NOT CHECKED, no bearing drawing) |

Torque path: yaw link → pin → **P33 arm → 4 × M3×18 → P32/RL01** (positive drive, no friction). P31 now carries only bending, no torque.

**Bearing:** worst static load on the upper 6804 is 247 N radial + 23 N axial at 10 kg·cm (330 N at 15 kg·cm). A typical 6804 C0 is about 2.47 kN → **SF ≈ 10 (7.5 at 15 kg·cm)**. The C0 figure is a generic catalogue value: **NOT CHECKED** for the eBay bearing.

### 2. Safety factors at full stall, worst tilt

**Load cases:**
- **Yaw stall torque:** Adafruit 1142 (MG995) listed **10 kg·cm**. The worst clone figure, 15 kg·cm, is shown too.
- **Linkage:** gain 1.99 at yaw ±25 → **1.95 N·m on P33, link force 82 N** (2.93 N·m / 123 N at 15 kg·cm).
- **Head weight:** 1.564 kg estimated × 1.5 = 23.0 N. Worst centre-of-mass offset **55.6 mm** at roll +20 / pitch +12 → moment 1278 N·mm.
  - *Correction:* the earlier 58.2 mm used a wrong pitch pivot (z 25). The pivot is **z 50**.
- **PETG strength:** interlayer **16 MPa** (Prusament PETG V0 TDS) where layers are pulled apart; in-plane 39 MPa where they are not. The eBay PETG is NOT CHECKED. Target SF ≥ 3.

| Part / joint | Check | SF @10 kg·cm | SF @15 | Result |
|---|---|---|---|---|
| P31 tube at upper bearing | bending (head moment + link force × 13 mm), interlayer | **4.2** | 3.4 | PASS |
| P31 tube at old lever flat | bending only (no torque now), interlayer | **7.4** | 7.4 | PASS |
| P31 flange | Ø3.4 holes, shear-out of 2.3 mm edge, in-plane | 7.6 | 5.1 | PASS |
| P31 flange | clamp compression | > 100 | > 100 | PASS |
| P33 arm | in-plane bending at 3 sections (26/22/16 wide, 3 thick) | **11.5** | 7.7 | PASS |
| P33 pin socket | 14 mm deep (Ø13 boss + new Ø8 spigot), pin pulled 2 mm above socket, edge pressure | **4.1** | 2.7 | PASS (listed torque) |
| P33 spigot root | bending across layers, interlayer | **3.0** | 2.0 | PASS at 10 kg·cm, **below 3 at 15** |
| P33 hub | M3 thread bearing (5 mm) | 14 | 9.6 | PASS |
| P33 hub | M3 pull-out from head tilt, interlayer shear | 4.9 | 4.9 | PASS (snug tighten only; thread quality NOT CHECKED) |
| P32 | M3 hole bearing | 23 | 15 | PASS |
| M3×18 A4 | shank shear | 30 | 20 | PASS |
| Upper spacer 8 mm | compression | 68 | 68 | PASS |
| P12 shoulder (Ø25–32.1) | compression | > 100 | > 100 | PASS |
| Head-yaw link pin (long) | bending, 2 mm lever | 7.3 | 4.9 | PASS (pin steel grade NOT CHECKED, 450 MPa assumed) |
| 6804 upper bearing | static | ≈ 10 | ≈ 7.5 | PASS (C0 NOT CHECKED) |

**If you fit a clone MG995 that really makes 15 kg·cm, the P33 spigot (SF 2.0) and socket (SF 2.7) fall under 3.** Everything else stays ≥ 3.4.

### 3. Every set-screw / friction joint in the head

| Joint | What holds it | Load at stall | Holds about | Result |
|---|---|---|---|---|
| **Yaw: P33 → P31** | was M2.5 grub on 0.3 mm flat | 1.95 N·m | — | **FIXED** (screwed, positive). Grub removed. |
| **Yaw: head weight** | was grub screws | 23 N | — | **FIXED** (bearing shoulder) |
| Yaw collar (M2.5×4 on P31 flat) | grub | 0 in use (only lifts the head by hand) | — | PASS |
| Jaw pivot pins (M3×3) | grub, axial only | ≈ 0 | — | PASS (jaw drive is spline + screws) |
| Yaw / pitch servo cranks | 25T horn + screws | | | PASS (positive) |
| **Pitch: P35 lever → axle** | M2.5×2.5 grub in ~2 mm of PETG thread, 0.3 mm axle flat | **11.3 N·m** (HPS-4527SG 35 kg·cm × gain 3.29 at pitch −12) | ≈ 0.1 N·m | **FAIL** |
| **Pitch: axle → P10 lugs** | 2 × M3×5 grub, 0.3 mm flats | 11.3 N·m | ≈ 0.3 N·m | **FAIL** |
| **Roll: RL07 hub → rear axle** | M3×6 cup grub, no flat | 2.94 N·m (IB53BHU 30 kg·cm) | ≈ 0.4 N·m | **FAIL** |
| **Roll: axle → RL02 saddle** | 2 × M3×4 grub | 2.94 N·m | ≈ 0.25 N·m | **FAIL** |

**Pitch and roll fixes are not small, so they are listed, not made:**
- **Pitch:** put a real drive on the Ø8 axle. Either a deep D-flat (≥ 1 mm) or a key, with a matching D-bore in a **metal** P35 lever and P10 lugs, or metal clamp hubs. A 3 mm PETG lever will not take 11 N·m. Also, the pitch crank comes close to dead centre at pitch −12 (crank arm only 6.4 mm). There the link force reaches about **540 N**. Re-phase the crank, or limit pitch to about −8, before sizing those parts.
- **Roll:** drive the saddle directly from the horn's dog (bolted), or flat/key the axle with a metal hub.
- *Correction:* earlier I put pitch at about 6 N·m. The crank pin is at (y −52, z 59), not where I had it, so the real gain is up to 3.29.

### 4. Parts safe to print

- **Safe (yaw stack, re-exported):** `P31_hollow_yaw_shaft.stl`, `P33_head_yaw_lever.stl`, `B_yaw_upper_inner_spacer.stl`, `P12_bench_pedestal.stl`.
  - Print P31 upright as before.
  - Print P33 flat, with the hub face on the bed; it is a single part now.
  - These are safe at the listed 10 kg·cm. See the clone note above.
- **Safe, unchanged:** P30, P32, RL01, RL08, P11, P34, yaw/pitch motor trays and clamps, P51, P52, P53.
- **Hold (failing joints):** **P35** pitch lever, **P10_L / P10_R** pitch lugs, **RL07** roll hub, **RL02** roll saddle.
- The print plan's grams and times for P33 and the spacer are now out of date (not updated).

### 5. Files re-exported (only changed parts)

| File | STL / STEP volume | CAD volume |
|---|---|---|
| `print_STL/P31_hollow_yaw_shaft.stl` | 10214.0 mm³ | 10221.3 |
| `print_STL/P33_head_yaw_lever.stl` | 4969.1 | 4970.9 |
| `print_STL/B_yaw_upper_inner_spacer.stl` | 784.6 | 785.3 |
| `print_STL/P12_bench_pedestal.stl` | 255769 | 255948 |
| `metal_STEP_DXF/B_link_pin_head_yaw_output_LONG.step` (**new file**) | — | 173.1 |

- Old copies of the four STLs, and this summary as it was, are in a local backup folder (_superseded_v42, not in this repo).
- No DXF or template changed.

### 6. Exact order list changes (sheet NOT edited)

| Row | Part | Change |
|---|---|---|
| NEW | **ISO 4762 M3×18 socket cap, A4/316** (roll-base screws into P33) | **qty 4**. Bolt Depot part number NOT CHECKED. |
| 66 | ISO 4762 M3×14 316 | qty **8 → 4** (jaw lever 2, neck yoke 2). Row 69 (yaw servo ears, 4) unchanged. |
| 56 | ISO 4029 M2.5×4 set screw | qty **2 → 1** (yaw collar only) |
| 282 | Xometry large link pin Ø3 (shank 8.40) | qty **15 → 14** |
| NEW | **Xometry large link pin Ø3, LONG** (head-yaw output) | head Ø5.2 × 1.8, **shank 19.40**, E-clip groove Ø2.3 × 0.64 at **17.70** from under the head; **qty 1**; file `B_link_pin_head_yaw_output_LONG.step`. E-clip count unchanged (16). |
| 94 | McMaster 7291N13 grommet | **replace with Heyco 2873, qty 1** |

Still pending from v42 (unchanged): 16 AWG and 12 AWG wire, terminals, heavy crimper, 4 × MF-R110 + 9 × MF-R075-2, TE 2-520194-2 inlets. Details are further down.

### 7. Heyco 2873 at the base (in CAD, v47)

- `BX11` was replaced by `BX11_bushing_Heyco_2873`: bore **Ø13.97**, in the Ø19.05 chassis + P53 hole.
- **Panel:** 0.91 steel + 2.00 P53 = **2.91 mm ≤ 3.18** → PASS.
- **Trunk:** Ø11.1 through Ø13.97 → **1.4 mm clear** → PASS. The base grommet problem from v42 is closed.
- **Envelope (NOT CHECKED):** head Ø25 × 1.5, snap lip Ø21, overall 10.3 mm tall. These come from distributor listings, because I couldn't open a Heyco drawing. It clears everything in the static check and the neck sweep.
- If it arrives as a closed bushing, cut the membrane out to the full bore.

### 8. Fuses on E03 (Bourns MF-R datasheet, measured from the PDF)

| | Max body height B | Width A | Thick C | Lead spacing | Lead length | Lead | Hold / trip (23 °C) | at 40 °C | Vmax | Imax |
|---|---|---|---|---|---|---|---|---|---|---|
| MF-R075 | **16.0 mm** | 10.4 | 3.1 | 5.1 | **≥ 7.6 mm** | Ø0.51 | 0.75 / 1.50 A | 0.61 / 1.22 | 60 V | 40 A |
| MF-R110 | **14.0 mm** | 8.9 | 3.0 | 5.1 | **≥ 7.6 mm** | Ø0.51 | 1.10 / 2.20 A | 0.91 / 1.82 | 30 V | 40 A |

- **CAD:** the 13 envelopes were grown to these heights (v48). They were 12.4 / 10.9 mm before.
- **All 13 fit on E03 with ≥ 0.5 mm to every other part.** Tightest: F09 to the servo lead fan, 0.5 mm; the R110 row to the E01 jumper zone, ≥ 0.5 mm. **No inline fuses needed.**
- **Eye/brow sweep with the taller fuses grown 1 mm:** no contact (same result as v41).
- **Leads:** ≥ 7.6 mm reaches through the 1.6 mm perfboard; trim them on the solder side to stay inside the bus zone.
- **Ratings:**
  - 5 V is well under Vmax.
  - Rail fault current is capped by the 7.5 A / 5 A rail fuses and the PSU hiccup (≤ 29 A), all under 40 A Imax.
  - **At 40 °C, a stalled servo may trip its fuse:** FT90M 1.0 A against R110 hold 0.91; FS0403/KST about 0.6 A against R075 hold 0.61. That protects the servo, but expect resets on a long hard stall. The stall currents for FS0403 and KST are still placeholders.

**Simple wiring layout (E03):**
```
Rail A in (J1, 16 AWG) ──► rail A bus (16 AWG, solder side)
    ├─ F01…F09  MF-R075  ──► V+ pin of headers 1–9   (4 × FS0403, 3 × KST, 2 × FS90)
Rail B in (J2, 16 AWG) ──► rail B bus
    ├─ F10…F13  MF-R110  ──► V+ pin of headers 10–13 (4 × FT90M)
GND (14 AWG bus) ──────────► every header GND pin directly (no fuse)
Signal ────────────────────► every header signal pin directly (no fuse)
```
One fuse per servo, in series with that header's V+ only. Which servo goes on which header is NOT CHECKED: assign them when wiring, keeping rail B on F10–F13.

### 9. Assembly order (yaw stack)

1. Drop the long link pin up through P33's spigot from below.
2. Slide P33 onto P31 under the flange.
3. Fit the 8 mm spacer.
4. Push the shaft down through P30, the bearings and the spacers. Fit the lower spacer and the collar from below; tighten the collar's M2.5 lightly.
5. Fit P32 and RL01 on the flange.
6. Drive 4 × **M3×18** from the top, through the RL01 counterbores, into P33. Tighten them **snug only**, because they cut their own thread in PETG.
7. **Then** fit the RL02 saddle. Above the screws, the hex-key columns are clear only up to z +3 (RL02). So, like the old M3×14, these screws must go in before RL02, and come out after it.
8. Link eye onto the pin, then the E-clip.

### 10. Checks re-run on v53

| Check | Result |
|---|---|
| Neck sweep, 27 poses (yaw ±25 × roll ±20 × pitch ±12), **corrected pitch pivot z 50**, crank/link moved by the four-bar solution, all neck parts + H01 + Heyco | Only intended overlaps (trunk segment handoffs). The 0.24 mm³ "pitch link vs its pin" hit came from my wrong pin position; re-run with the right pin (45 poses): **no contact**. |
| Yaw parts (P33, long pin, link, rod, 4 screws, spacer, Heyco): 11 yaw steps × roll ±20 × pitch 0/±12 (66 + 18 + 33 poses) | **No contact.** Closest: P33 to the link eye 0.1 mm (the existing washer gap); P33 spigot to the P30 cap, P12 and cap screw 2: **1.0 mm**; pin head to P12 2.4 mm. |
| Eye/lid/brow sweep, 17 extreme poses, fuses grown 1 mm | No contact within limits (only the known 0.024 mm³ globe/lid touch outside them) |
| Static interference of all changed parts | Only intended overlaps: M3 threads in P33's pilots (5 mm each), the servo lead fans joining H05/H06 |
| Fuse fit at 0.5 mm margin | All 13 clear |
| STL volumes vs CAD | All within 0.1 % |

**Also fixed:** the trunk body names (bundle_D11.1 / D8.4) had reverted again; they were re-applied in v51.

### Still NOT CHECKED

- 6804 C0 and inner-ring land diameter (no datasheet for the eBay bearing).
- Heyco 2873 head and overall height (no drawing opened).
- The eBay PETG strength. M3 self-tapped thread quality in PETG.
- The link pin's steel grade.
- MG995 real stall torque. The FS0403 and KST stall currents.
- The spacer runs 0.15 mm (radial) inside the P30 cap bore, the same fit as before: check by hand for rubbing.
- Real part masses (all estimated).

Scripts and results: (local analysis folder, not in this repo). Main ones: `sf2.json` and `sock.json` (safety factors), `com2.json` (centre of mass), `nsw3*.json` (neck sweeps), `swV12.json` (eye/brow sweep), `ic_v12*.json` (interference), `boxchk.json` (fuses).

---

## PREVIOUS: P31 hollow yaw shaft strength check (v42, read only)

**Nothing was changed.** No CAD, sheet, files, purchases or commits. Fusion stays at v42 with no unsaved changes.

### Verdict: needs a fix. Don't print P31 yet.

- **The tube wall itself is OK**, safety factor **3.4** at worst, even with the thinner wall.
- **But the parts that drive and hold P31 fail by a wide margin:**
  - The yaw torque reaches P31 through one small grub screw on a 0.3 mm flat.
  - Nothing seats P31 axially, so the head's weight also hangs on grub screws.
  - These were the same before the bore change.

### 1. Wall thickness (measured in v42)

| Where | Old (Ø12 bore) | New (Ø13.2 bore) |
|---|---|---|
| Plain tube, z −70…−27 | 4.0 mm | **3.4 mm** |
| **Thinnest spot: the 2 grub flats** (0.3 mm deep, 4 mm wide). One is under the P33 lever, z −33.5…−30.5, at −x; the other is under the collar, z −70…−67. | 3.7 mm | **3.1 mm** |
| Flange: pilot hole to bore | 4.75 mm | 4.15 mm |
| Flange: pilot hole to rim | 2.75 mm | 2.75 mm (unchanged; thinnest anywhere on the part) |
| Flange thickness | 3.0 mm | 3.0 mm (unchanged) |

### 2. Worst load

**Assumed numbers:**
- **Mass above P31: 1.56 kg** (yaw, roll and head groups, P31 itself excluded). **Design value 1.5 × = 2.35 kg = 23.0 N**, because the masses are estimates. How each mass was estimated:
  - printed parts: grams from `VERA_PRINT_PLAN.md` (20% infill), 752 g;
  - silicone skin P01: 1.10 g/cm³, 229 g;
  - servos: CAD envelope × 1.6 g/cm³, 208 g. Real servo masses NOT CHECKED.
  - steel parts: 7.85 g/cm³, 213 g;
  - wire bundles: envelope × 0.6 fill × 2.6 g/cm³, 81 g;
  - electronics: E01 10 g, E02 15 g, E03 40 g, J1/J2 6 g each (assumed).
- **Centre of mass:** the centroid of each part's volume, from the CAD.
  - Neutral: 22 mm from the yaw axis.
  - **Worst: 58.2 mm, at roll +20 / pitch +12**, out of a 5 × 5 grid over roll ±20, pitch ±12. Yaw doesn't change this distance.
- **Head moment:** 23.0 N × 58.2 mm = **1339 N·mm**.
- **Yaw servo stall torque:** Adafruit 1142 / MG995. **15 kg·cm = 1.47 N·m is assumed**, the highest MG995 clone figure found. Adafruit lists 10 kg·cm.
- **Linkage (from CAD pin positions):**
  - crank 20 mm, lever 30 mm, link 55.9 mm;
  - torque gain 1.50 at neutral, **1.98 at yaw ±25**.
  - **Torque on P31: 2.92 N·m.**
  - Link force on the lever, worst case (crank arm 12 mm): **122.5 N**, applied at z −32.
- **No dynamic or impact factor** beyond the 1.5 × mass factor.

### 3. Stress and safety factor

**Material and print direction:**
- **Print direction:** as in the print plan, upright: the axis vertical, the +Z face on the bed. Layers are perpendicular to the axis, so bending pulls the layers apart. The strength used is therefore the **strength between layers: 16 MPa**.
  - Source: the Prusament PETG V0 data sheet's interlayer adhesion, 16.4 ± 1.3 MPa.
  - The PETG on your list (eBay) has no data: NOT CHECKED.
- Combined stress uses von Mises.

| Section | Loads | Old | **New** |
|---|---|---|---|
| A: tube just above the upper bearing (z −41.5) | Head moment + link force × 9.5 mm, plus weight and shear | 4.33 MPa, SF 3.7 | **4.72 MPa, SF 3.39** |
| B: at the lever's grub flat (z −32), then up to the flange | Head moment + **stall torque** | 4.28 MPa, SF 3.74 | **4.60 MPa, SF 3.48** |
| Flange screws (4 × M3 self-tapped into Ø2.5 × 3 mm pilots, r 12) | Pull-out 55.8 N per screw | — | **SF 2.8** if the threads strip between layers (worst case); SF 7 if they strip through the layers. Thread quality NOT CHECKED. |
| Flange screws, torque shear | 60.8 N per screw, 6.8 MPa on the hole wall | — | SF 5.8 |
| **Lever grub screw on the 0.3 mm flat** (torque path) | 2.92 N·m at r 9.7 = **301 N** sideways | — | **FAIL.** Pushing on the 0.3 mm step gives about 530 MPa. Gripping by friction alone needs about 1000 N of clamp from one small grub screw. PETG can't take either. |
| **Axial seat** | 23 N of head weight | — | **FAIL (missing).** Above the upper bearing there is a **5.0 mm gap** between the inner spacer (z −38.5) and the lever (z −33.5), and **3.5 mm** between the lever and the flange (z −27). The bottom collar only stops the shaft lifting. So the head's weight hangs on the grub screws. Under load the shaft will slip down up to 8.5 mm, misaligning the yaw linkage. |

### 4. Verdict and smallest fix (NOT made, not modelled)

- **Tube wall: OK to print.** SF 3.4 is just above the target of 3. The worst case already includes the 1.5 × mass, the worst clone torque and the worst gain.
- **Part as a whole: needs a fix first.** The smallest fix:
  1. **Weight:** fill the gaps so the flange sits on the bearing.
     - Make **B_yaw_upper_inner_spacer 8.0 mm long** instead of 3.0.
     - Add a **3.5 mm spacer** (ID 20.1) between P33 and the P31 flange.
     - Then the weight goes flange → spacer → lever → spacer → upper bearing inner race, all in compression. **P31 doesn't change.**
  2. **Torque:** drive the lever through something positive, not a grub screw on a 0.3 mm flat. The smallest option I'd look at: **make the lever and the new 3.5 mm spacer one part, and screw it to the underside of the P31 flange.** A pin across the bore isn't possible, because the cable trunk runs through it.
     - Room is tight: the lever hub is Ø28 and the tube is Ø20, so screw holes have little material around them.
     - This needs CAD work and a new check. NOT CHECKED.
  3. Optional: the flange screws are at SF 2.8 (worst case). Use longer threads or through-bolts if the fix above allows.

**Alternatives to keep the tube wall above SF 3 with margin:**
- go back to a Ø12.6 bore; or
- print P31 on its side, which uses the in-layer strength of about 39–42 MPa (from the data sheet), but the bore and bearing seats come out less round.

**Not needed for the wall at the current SF.**

### 5. New base bushing: Heyco 2873

| Check | Result |
|---|---|
| Hole | CAD: chassis Ø19.05 and P53 Ø19.05, lined up (measured). **Matches the 19.05 mm hole.** OK. |
| Panel | 0.91 steel + 2.00 P53 = **2.91 mm ≤ 3.18 mm**. OK, 0.27 mm to spare. |
| Cable with sleeve | Ø11.1 envelope (with braid) in a **13.97 mm** bore: 1.43 mm all round. **OK.** With the optional 2 × 24 AWG heater pair it's about Ø11.4: still OK. |
| **The sleeve itself** | NOT CHECKED. The list has a **¼ in (6 mm) PET braid**. Whether it stretches over a Ø10.1 bundle isn't known; check its range before relying on Ø11.1. |
| Bushing flange size, height and grip | NOT CHECKED (no drawing). The old Ø25 grommet envelope cleared its neighbours. |
| CAD | Still shows the old McMaster 7291N13 grommet (BX11); not changed, read only. Swap it for the Heyco 2873 when the CAD is next edited. |
| Order list | Replace McMaster 7291N13 with Heyco 2873. Sheet NOT edited. |

**Results:** `p31calc.json` and `p31stress.json` (local analysis folder, not in this repo).

**Sources:**
- [Prusament PETG V0 TDS](https://cdn.shopify.com/s/files/1/1745/6181/files/prusament-petg-v0-technical-data-sheet.pdf)
- [Adafruit 1142](https://www.adafruit.com/product/1142)
- [MG995 figures](https://protosupplies.com/product/servo-motor-mg995/)

---

## v42, wire-size update

**Design:** `VERA_head_v6_3axis` **v42** in Fusion, uploaded, no unsaved changes.
- New versions: v34 to v42, one saved after each step.
- Nothing was deleted, bought or committed. The sheet wasn't touched.
- Old copies are in a local backup folder (_superseded_v33, not in this repo): the old P31 STL and this file before the update.
- Small note: the part notes inside v42 for J1, J2, H04, P31 and E03 may show a version number one too low. I corrected them in the open design, but Fusion didn't count a notes-only edit as a change, so it didn't save them.

### What changed

| Ver. | Change |
|---|---|
| v34 | **Neck trunk H01/H02/H03:** envelope Ø9 → **Ø11.1**. That is 6 × 16 AWG at 3.0 OD + 5 × 26 AWG (1.2 OD assumed) at 0.6 fill = Ø10.1, plus braid (0.5 wall assumed). |
| v35 | **Head trunk H04:** Ø7 → **Ø8.4**. That is 4 × 16 AWG (rails A and B only; pitch stops at H03) + 4 × 26 AWG at 0.6 fill = Ø8.34, laced with no braid. |
| v35, v37 | **Head disconnect envelope:** its top rises from z 200 to **z 204.1, but only over the J1/J2 strip** (y 19…29.6). Raising the whole top would have cut 234 mm³ into the ADS1115 stack, which starts at z 201. The J3/J4 part stays at z 200. |
| v36 | **J1 and J2** added as parts (XT30U mated pairs, upright), plus the head-side 16 AWG wire zone up to E03. J1 is at x −12.1…−1.9, y 19.0…24.2, z 184…204.1; J2 is at y 24.4…29.6. |
| v38 | **H04 moved +0.3 mm in x.** At Ø8.4 it touched the face skin P01 at z 59 (0.09 mm³). |
| v39 | **P31 hollow yaw shaft:** made a local copy. The shared source isn't touched. Bore Ø12 → **Ø13.2**, so the Ø11.1 trunk has 1.05 mm all round. Before, it had 0.45 mm. The wall goes from 4.0 to 3.4 mm. |
| v40 | **E03:** all **13 fuses fit on the board**, so none need to go inline. They are on the plug side, one in series with each header V+ pin. The V+ row is no longer one bus. Layout: |
| | - **9 × MF-R075-2** (rail A): two rows of 4 above the header, plus 1 on edge to the right of it. |
| | - **4 × MF-R110** (the FT90M, rail B): one row below the header. |
| | Each envelope is the body plus a 2 mm lead seat. They clear everything with a 0.5 mm margin. The closest E03 part is the plug block, 1.0 mm away. |
| v41 | **E03 solder side:** a reserved zone for the **12 AWG GND bus + 16 AWG rail A bus**, at z 231.5…242.5. It sits above the bulk caps and below the face skin (P01), which reaches down to z 243.7 there. |
| v42 | Restored the body names (bundle_D11.1, bundle_D8.4). |

**Base box: no CAD change.**
- PSU1 → FB1 has a clear space 35.5 mm long (x −40.5…−5.0) and 97 mm wide. It is empty from the plate to the lid (about 73 mm), so the volume is there for four 4.5 mm wires.
- PSU2 → FB2 (16 AWG) has 95.5 mm with nothing in the way.
- The PSU holes, drill templates and FB positions weren't touched (on hold).

### Checks run on the final geometry

| Check | Result |
|---|---|
| Neck sweep: 27 poses (yaw ±25 × roll ±20 × head pitch ±12) | Covers H01–H04, J1, J2, E03 and P31 against every part in a group that moves relative to them. **No contact.** Closest: H03 to the RL01 roll base, **0.41 mm** at roll ±20. Then H01 to P31, 1.05 mm, and the roll-base screws, 1.3 mm. |
| Eye, lid and brow sweep: 17 extreme poses | Fuses, bus zone, J1/J2 and the wire zones grown by **1 mm**. **No contact.** The only contact is the known 0.024 mm³ globe-to-lid touch at yaw ±14.5 / pitch +19 / lid −62, outside the limits. |
| Static interference, every changed part against all parts | Only intended overlaps: trunk-segment handoffs, the eye-pitch leads joining the trunk, J1/J2 inside their envelope, servo lead fans joining H05/H06, and M3 threads in P31's pilot holes. **One real problem: the grommet** (see "Still NOT CHECKED or NOT OK" below). |

### Safe to print now (neck and base)

- **Neck:**
  - **P31: print the NEW `P31_hollow_yaw_shaft.stl`.** Wall strength at 3.4 mm is NOT CHECKED.
  - P32, P33, P30, P34, P12, RL01, RL02, RL07, RL08, P11, P35, and the head yaw/pitch motor trays and clamps. These are unchanged and clear in the sweep with the bigger trunk.
- **Base printed parts:** P51, P52 and P53. Unchanged.
- **Don't drill the box yet.** The PSU holes and templates are still on hold.

### Files re-exported

- `print_STL/P31_hollow_yaw_shaft.stl`
  - 10263.8 mm³ (CAD 10271.3). The old file was 11448.5 mm³ and is now in a local backup folder (_superseded_v33, not in this repo).
  - This is the **only** file re-exported. No STEP or DXF changed: no metal part or template changed.

### Order list changes needed (sheet NOT edited)

- **16 AWG silicone, about 6.5 m in all**, half red, half black:
  - rails A and B: 1 m pairs;
  - pitch: 0.8 m pair;
  - PSU2 → FB2: about 0.2 m pair;
  - E03 rail A bus: about 70 mm.
- **12 AWG silicone (4.5 OD), about 1 m:** PSU1 → FB1 (4 × about 0.2 m) and the E03 GND bus (about 70 mm).
- **18 AWG:** keep for everything else.
- **Terminals:**

  | Terminal | Qty |
  |---|---|
  | #6 fork, 12–10 AWG (tongue must fit the 8 mm barrier) | 4 |
  | #10 ring, 12–10 AWG | 4 |
  | #6 fork, 16–14 AWG | 2 |
  | #10 ring, 16–14 AWG | 2 |
  | #8 ring, 16–14 AWG | 6 |

  The PN18/PV18 parts stay for the 18 AWG wires.
- **A heavier insulated-terminal crimper** for 12–10 AWG.
- **Resettable fuses:** 4 × Bourns MF-R110 and 9 × MF-R075-2.
- **Inlet receptacles:** TE 2-520194-2 in place of 3M MNU18-187DFIK, same quantity.
- **Grommet:** the current one (CAD note: McMaster 7291N13, "cable up to 10 mm") is too small for the trunk (see below). Either get one for the 19 mm hole that takes ≥11.1 mm cable, or stop the braid on each side of the grommet. Even then, a bare Ø10.1 bundle is over 10 mm. **No part chosen.**
- **Braid:** check that the braid on the list fits a bundle of about Ø10–11. NOT CHECKED.

### Still NOT CHECKED or NOT OK

1. **NOT OK: neck trunk vs the base grommet.** Ø11.1 (braided) and Ø10.1 (bare, at 0.6 fill) are both bigger than the 10 mm limit in the grommet's CAD note. Tightly packed wire may squeeze smaller: NOT CHECKED.
2. **Wire sizes:**
   - The 16 AWG outside diameter is assumed at 3.0 mm (your figure).
   - The 26 AWG is assumed at 1.2 mm and the braid wall at 0.5 mm.
   - The thermochromic option's 2 × 24 AWG heater pair is **not** in the Ø11.1 envelope. With it, the bundle is about Ø11.4: still clear of the Ø13.2 bore, but over the envelope.
3. **J3/J4 (SM-2):** the length is unknown.
   - Space left: x 12 × y 8 × z 16 (z 184–200; J1/J2's wires take z 176–184).
   - At the record's cross-section of 5.7 × 9.6, **only one SM-2 pair fits; two side by side don't.** The other arrangements depend on the length: NOT CHECKED.
4. **H04 pinch points with almost no margin:**
   - face skin P01 at z 59: about 0 mm;
   - upper-lip guide P40 at z 105: about 0.1 mm.
   
   A laced bundle can flatten a little. Check at assembly.
5. **E03 fuses:**
   - the lead-seat height (2 mm assumed);
   - the perfboard wiring layout (13 separate V+ links);
   - the voltage and hold/trip ratings against the servo stalls. No datasheet read; the stall currents are partly placeholders.
   - The top fuse rows are 2.45 mm above the servo plugs, so check you can still grip them.
6. **Base box, 12 AWG:**
   - FB1's stud positions (the CAD is a plain box);
   - fork and ring lengths;
   - the bend radius of 12 AWG silicone;
   - whether 2 rings fit on each #10 stud;
   - the fork tongue width against the 8 mm barrier.
   
   The space is there; the exact route is NOT CHECKED.
7. **P31 strength** with a 3.4 mm wall: NOT CHECKED.
8. **Unchanged from before:**
   - the stock servo lead gauges;
   - the T4A inlet fuse against inrush;
   - the 26 AWG logic ground fault path (W21);
   - LRS-150F "3-M3" vs the CAD's 2 × M3 (on hold).
9. **On hold, not touched:** FS0403 ears, eye pitch and blink; PSU mounting holes; base-box drill templates.

Scripts and results are in (local analysis folder, not in this repo). Main results: `nsw2.json` (neck sweep), `swV41.json` (eye/brow sweep), `ic_v41.json` (interference), `boxchk_ptc.json` (fuse fit).

---

## Earlier status (before v42)

**Design:** `VERA_head_v6_3axis`, **v33** in Fusion, uploaded, no unsaved changes.

**Versions saved:**
- v24–v29 overnight.
- v30: eye yaw L.
- v31: eye yaw R.
- v32: brow L tray bridge.
- v33: brow R tray bridge.

No version, file or sheet was deleted or edited. Nothing was bought or committed. Old copies of re-exported STLs are in a local backup folder (_superseded_v29, not in this repo). Full details are in `CAD_PROOF.md`, sections 10–11.

**What "checked" means here:**
- **MEASURED:** I measured the CAD against a maker drawing.
- **SCALED:** read off a drawing by scaling, so approximate.
- **NOT CHECKED:** no maker data found.

---

## 1. Passed

| Check | Result |
|---|---|
| FT90M-FB ×4: mouth corners L/R, lower lip, jaw | **Fit**, MEASURED against FEETECH's drawing after the overnight fixes (section 3). A 68-pose sweep is clean. |
| ADS1115 (Adafruit 1085) | **Fits** after the overnight EH01/E02 fix. MEASURED against Adafruit's board file. |
| Full overnight sweep, v29 | 139 poses: every joint at its hard limits plus margins, combined poses and the neck grid. The only contact is the 0.038 mm³ eye-yaw pin play. |
| Whole-assembly interference, v29, base box included | All 627 parts, every pair. 96 overlaps, all intended: threads in pilots or nuts, screws through bought-part envelopes, inserts, a 0.01 mm washer contact. |
| Eye sweep, v31 (this fix) | **59 poses on both eyes**, listed below. **No contact within the software limits.** |
| Fabrication files | **Printed parts:** all 140 v6 PETG rows have an STL, and each matches the newest CAD by volume. Overnight that was 0.79% worst; the 6 files re-exported today match v31 within 0.05%. **Metal parts:** all 14 STEPs are identical in geometry to v29; the metal parts didn't change today. |
| CAD vs list v6 | All screw, nut, washer, set-screw, insert, pin, E-clip, bearing, shaft, magnet, servo and board quantities match, except the changes in section 6. |

The 59 eye poses covered:
- yaw −14.5…+14.5 in 2.5° steps;
- pitch −19…+19;
- lid −35…−62;
- every yaw × pitch × lid corner at the limits (±12.5, ±17) and at the +2° margins;
- a pitch grid at full yaw.

The only contact in those 59 poses: the globe's front boss touches the closed lid by **0.024 mm³** at yaw ±14.5 with pitch +19. That's outside the limits, and those parts weren't changed.

## 2. Failed, or still not checked

| Item | Status |
|---|---|
| **P_motor_tray_face_brow_L/R** (found today, already in v29) | **FIXED in v32/v33, see section 7.** Was: The pad that one KST ear screw (B_kst_ear_screw_face_brow_X_1) threads into is a loose 501 mm³ block, not joined to the tray, so that servo ear is anchored to nothing. Each STL has it as a separate floating piece. **Not fixed:** it needs a bridge to the tray, and I haven't measured the tray geometry around the servo well enough to place one. |
| FS0403-FB: eye pitch L/R, blink L/R | **NOT CHECKED.** FEETECH gives only 20 × 8.3 × 19.3; no shaft position, spline or top housing. The cranks are **on hold** until you measure a real servo. It probably has the same raised-housing problem the FS90 had. |
| PN18-6F-M forks on the LRS-150F / LRS-50 terminals | **NOT CHECKED.** Mean Well doesn't state the terminal screw size. The DigiKey and Panduit pages gave no data. |
| J1/J2 XT30U head connector | **NOT CHECKED.** It isn't modelled in the CAD. |
| Fusion timeline | `VERA_rigid__eye_pitch_L/R` show "operands are missing" warnings. I didn't touch those groups, and they still list all 8 parts each. Most likely they date from before tonight. Not a print issue. |
| Fusion as-built joints | The as-built joints for the eye-pitch and blink pivots (OUTPUT__eye_pitch_X, OUTPUT__blink_X) sit 25 mm below the real pivot, which is at z 166. My sweep uses the real pivots from the bearings. Anyone who drives those joints in Fusion will get wrong motion. Not a print issue. |

## 3. Fixed

**Overnight (v24–v29):**
- **FT90 corner L/R and lower lip** (R_crank_face_corner_L/R, R_crank_face_lower_lip): the shaft envelope now sticks out the real 2.95 mm, not 5.5.
  - Each crank got a hub gripping 2.85 of the 3.1 mm spline, plus an **M2×4 pan horn screw**.
  - The arm and pin didn't move, so the links stay aligned.
- **FT90 jaw** (P13_jaw_servo_mount): the ear pads were raised 0.2 mm to meet the ears.
- **ADS1115** (EH01_electronics_hub_bracket, E02): the bosses moved to the real 22.86 hole spacing, with Ø2.1 pilots, so the two boards no longer overlap.

**Today (v30 L, v31 R): FS90-FB eye yaw** (section 4).

## 4. This fix: R_crank_eye_yaw_L/R vs the FS90 raised housing

**Drawing used:** Pololu FS90 sheet, page 2 (FS90-C). All heights are from the case bottom.
- **Dimensioned:** case 23.2 × 12.5 × 23, ears from 16.4, 2.4 thick, 32.6 long, holes 27 apart, raised part up to 27.3.
- **SCALED:** the raised part covers the full 12.5 width and about 15.4 mm from the shaft end of the case. The spline sticks out about 3.4 above it, as you said. The shaft offset scales to 5.5–6.1, so I kept the CAD's 5.7.

**The problem:** the crank (case-top +3…+5) and its link-pin head (+2…+3) sat inside the raised part. Also, the **hold-down clamp P_motor_clamp_eye_yaw** lay flat on the case top across exactly where the raised part is, so it would have hit it too.

**Changes (both sides, printed parts only; the servo itself is not changed):**

| Part | Change |
|---|---|
| R_crank_eye_yaw_L/R | **Plate:** 3.9 thick, underside 0.5 above the raised part. **Spline bore:** Ø4.8 × **2.9 deep**, so 2.9 of the 3.4 spline grips. Same press-on or bond method as the FT90 cranks. **Roof:** 1.0 above the bore, with a Ø2.4 hole for an **M2×4 pan horn screw**. **Pin head:** recessed Ø4.0 × 1.9 from below, so the **same link pin** still reaches its E-clip. Nothing stands above the plate where the link eye swings; the crank turns ±42° for ±14.5° of eye yaw. |
| Link stack at the crank: pin, spacer, PA12 link eye, E-clip | Raised 3.7 mm. The same parts are used, so the link stays in line. |
| B_rod_eye_yaw_L/R: Ø1.6 music wire | Starts 3.7 higher at the crank. Two **26° bends** bring it back onto its original line by y −18, so it passes the P03 window and enters the output eye exactly as before. The first try, with only shallow bends, hit P03 and was redone. Length is about 40.7 / 40.9 mm. |
| P_motor_clamp_eye_yaw_L/R | Now a **U-shaped strap**. The arms stay on the same tray posts with the same strap screws, outside the case's width. A cross-bar presses on the far (cable) end of the case top, 0.7 mm short of the raised part. The tray isn't changed. |
| P_motor_tray_face_brow_L/R | A 0.5 mm notch in the ledge underside, where it overlapped the end of the raised part by 0.3 mm. The ledge is 3 mm thick there. |
| CAD only, not printed | New envelope for the raised part, R_motor_housing_eye_yaw_L/R (conservative box). The shaft envelope is now Ø4.8 to 3.4 above the raised part. New B_eye_yaw_horn_screw_L/R. |

**Checks:**
- **At rest:** both sides are clean. The only contacts are intended: horn screw in the spline, ear screws in their pilots, and rod in its bores, with a line-to-line fit of 0.002 mm³.
- **Moving:** the 59-pose sweep in section 1 is clean.

**Needs the real FS90 in hand:**
- the spline length: the bore assumes at least 2.9;
- the depth and thread of the spline's centre hole: the horn screw goes 3.0 into it;
- the raised part's length: the clamp has 0.7 margin;
- the shaft offset.

**Files re-exported (STL, `print_STL/`):**
- R_crank_eye_yaw_L, R_crank_eye_yaw_R;
- P_motor_clamp_eye_yaw_L, P_motor_clamp_eye_yaw_R;
- P_motor_tray_face_brow_L, P_motor_tray_face_brow_R.

## 5. Files safe to print

**Safe:** every PETG STL in `print_STL/` (140 files), **except** the 6 below.
- For the 3 FT90 cranks and the 2 FS90 eye-yaw cranks, print one first and test-fit it on a real servo.
- The new eye-yaw clamps are safe to print.

| Hold | Why |
|---|---|
| R_crank_eye_pitch_L, R_crank_eye_pitch_R, R_crank_blink_L, R_crank_blink_R | FS0403 not checked (on hold, as you asked) |
| R_crank_head_yaw, R_crank_head_pitch (metal, Xometry) | Hold until the 25T disc is tested, as the list already says |

**Also hold:** the PA12 link-eye order (Xometry, 30 pieces). The eye-pitch and blink link eyes may change once a real FS0403 has been measured.

## 6. Every parts-list change (v6 sheet, not edited)

| Part | Old | New |
|---|---|---|
| ISO 7045 **M2×4 pan** A2, horn screws: FT90 face cranks ×3, FS90 eye-yaw cranks ×2 (new row, Bolt Depot, listing not checked) | not listed | **qty 5**. For the FS90s, the servo's own horn screw works instead if it is M2 and no longer than 4 mm |
| ISO 1207 **M1.6×6 cheese head**, KST X08 ear screws | not listed | **qty 5**, unless the servos come with them |
| M2×16 pan, note only | "shank 14 ×6 and 15 ×4" | "shank 14 ×8 and 15 ×2" (qty 10 unchanged) |
| Servo FT90M-FB, "Fits" | NOT CHECKED | MEASURED |
| Feedback ADC ADS1115, "Fits" | NOT CHECKED | MEASURED (with the EH01 fix) |
| Servo FS90-FB eye yaw, "Fits" | ASSUMED | MEASURED (CAD, v31). Raised-part length and spline stick-out SCALED: check on the real servo |
| Servo FS0403-FB eye pitch / blink, "Fits" | ASSUMED | NOT CHECKED (no maker drawing) |
| Music wire 0.062 in (K&S 504) note | — | Add: "eye-yaw rods have two 26° bends, about 41 mm each". Qty unchanged |
| M4 hex nut (earth stud) | 11 | No change: keep 2 on the stud, although the CAD models 1 |

**Software note, not a list change:** `VERA_servo_hard_limits.json` gives blink as "crank −62…−35". In my sweep that range only works as **lid** angle: crank −14.5 to −44 from the CAD pose, which is clean. Measured from the CAD pose, a crank angle of −60 touches P03 (link eye, 0.18 mm³). Please check which angle the software uses before setting the blink pulse range.

---

## 7. Update, 30 Dec afternoon

**Fusion:** it relaunched once at 13:15. After that, v31 had to be reopened. Then:
- **v32:** brow L tray bridge.
- **v33:** brow R tray bridge.

Each was saved straight after its change.

### 7.1 Brow tray fix (P_motor_tray_face_brow_L/R)

**Measured:**
- The KST X08 sits in a slot between a bottom plate (z 187.05–188.8) and a top plate (z 197.2–198.95). The servo itself is at z 189–197.
- Both plates span x −15.28…−1.9 (mirrored on R) and stop at y −43.2.
- The ear pad for screw _1 started at y −42.44, a 0.76 mm gap, with nothing joining it to the tray.

**Fix:** two solid bridges, 12.8 × 1.75 mm, across the gap at the bottom and top plate levels, overlapping the plates and the pad by 0.2 each. They stay outside the servo, the ear recess and the Ø1.3 pilot, and they don't narrow the slot.

**Result:** each tray is now **one body, one piece**, 7085.3 mm³ (was 7046.5 in two pieces). The STLs are one piece too.

**Fit checks:**
- **Servo and ear screws:** no overlap with either tray. The only contacts are the 4 ear screws threading into their Ø1.3 pilots, by design.
- **Screwdriver:** tested along each of the 4 ear-screw axes, out 60 mm from the head. A **Ø3.0 driver** (normal #0 for M1.6) touches nothing for the first 17 mm. A Ø3.5 shaft would graze the servo's own case edge by 1.2 mm³ right at the head.
- **Further out:** the harness envelope H05/H06 (flexible) sits on the far-screw axes 17.6 mm from the head. The rear service cover P02 is 51–56 mm out. So use a #0 driver no longer than about 50 mm, with the rear cover off and the cable pushed aside.

### 7.2 Sweeps (v33)

- **Brows:** 21 poses, both brows. Slider −2.1, −1, 0, +1, +2.1 (crank about ±17–18°), plus both brow ends × eye yaw ±12.5 × pitch ±17 × lid −35/−62. **No contact.**
- **Eyes:** the full 59-pose set again, both eyes, with the brow mechanisms also moving. Clean within the limits. The only contact is the known 0.024 mm³ globe-to-lid touch at the margin poses (yaw ±14.5, pitch +19, lid −62).

### 7.3 STL piece check (all 140 files in `print_STL/`)

After the fix, only **RL08_roll_servo_spacer.stl** has more than one piece: 455 + 444 mm³. That's intended: two pads under the roll servo's flange ears, as you confirmed. Every other file is a single piece.

### 7.4 Files re-exported

**`print_STL/`:**
- P_motor_tray_face_brow_L.stl and P_motor_tray_face_brow_R.stl;
- 7085.8 mm³ each, matching CAD within 0.01%;
- old copies in a local backup folder (_superseded_v31, not in this repo).

**The brow trays are now safe to print.**

### 7.5 Plastic test copies of the metal parts (`test_prints/`)

**How they were made:** exported from v33 exactly as the metal parts are modelled. The CAD is not changed.

| File | Volume, STL vs CAD |
|---|---|
| R_crank_head_yaw_TEST.stl | 904.7 vs 904.6 mm³ |
| R_crank_head_pitch_TEST.stl | 709.5 vs 709.4 mm³ |
| B_yaw_lower_shaft_collar_TEST.stl | 882.6 vs 882.9 mm³ |

**Print settings:** PETG or PLA, 0.2 mm layers, 100% infill (or at least 5 walls), no supports. These are **for fit checks only, not load**: don't run the head on them.

**Printed holes usually come out 0.1–0.3 mm small,** so drill or ream them to the sizes below.

**R_crank_head_yaw_TEST**
- **Orientation:** 3 mm plate, flat on the bed. Either face down: both faces are flat.
- **4 × Ø3.2 holes on Ø14** (M3 to the 25T disc): drill out **3.2 mm**.
- **Ø3.2 link-pin hole,** 20 mm from the centre: drill **3.2 mm**. The pin must turn freely.
- **Ø8.5 centre hole** (clearance for the horn's centre screw): usually fine as printed. Open it with an 8.5 mm drill if the screw head catches.

**R_crank_head_pitch_TEST**
- **Orientation:** 3 mm plate, flat, with **the face that has the 4 countersinks facing UP**. The countersinks then open upward and print without support. The pin counterbore (Ø5.4 × 1.0) goes on the bed side: it's a small, shallow pocket, which prints fine.
- **4 × Ø3.2 holes** (M3×6 countersunk to the 25T disc): drill **3.2 mm**. Clean the 90° countersinks with a countersink bit, so the M3 heads sit flush or below the surface.
- **Ø3.2 pin hole,** 12 mm out: drill **3.2 mm**. Check that the short-head pin's Ø5.2 head sits flush in the Ø5.4 counterbore.
- **Ø8.5 centre hole:** as for the yaw crank.

**B_yaw_lower_shaft_collar_TEST**
- **Orientation:** Ø28 × 3 ring, flat on the bed.
- **Ø20.1 bore** (H8 fit on the Ø20 P31 shaft): it will probably print tight. Sand or ream it until it slides on the shaft. Don't force it.
- **Radial Ø2.0 hole** (M2.5 tap drill), horizontal at mid-thickness: this will print poorly, because it lies sideways in only 3 mm of height. **Drill it out at 2.0–2.05 mm** after printing. Then either tap it M2.5, or run the M2.5×4 set screw straight into the plastic for a fit check only.

### 7.6 Blink limits: what the software uses (file left unchanged)

I searched the whole repo, every branch.
- **Nothing reads `VERA_servo_hard_limits.json`,** and no code uses "crank", −62 or −35.
- **`simulation/head.xml` and `simulation/demo.py`** drive the eyelid by **lid hinge angle** in radians: `eyelid_l/r` range −0.15…0.8 rad (−8.6°…+45.8°), + = close, open 0.0, `LID_CLOSED = 0.78`.
- **`samhita_sim/robotic_head_rig.xml`** models the lid as a slide in metres (−0.012…0.001).
- **`rishabh/speech_ai/gr_model.py`** passes `eyelid_l/r` through those simulator limits.

**So the software works in lid angle, not crank angle,** but with its own zero (open = 0) and about 46° of travel. The CAD lid moves 27°: from −35° (open end of the limit range) to −62° (closed), measured from the CAD pose, which is crank −14.5…−44. Before mapping to servo pulses, someone needs to tie the sim's lid zero to the CAD lid angle.

### 7.7 Parts-list changes from this round

**None.** The bridges are printed material only, and the test copies are extra prints, not list items.
