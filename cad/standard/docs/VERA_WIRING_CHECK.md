# VERA wiring, J1/J2 and FS0403 check

*30 Dec 2026. Design v33, read only: no CAD change, no sheet edit, nothing bought.*

## Summary

**Wiring: 8 problems.**
1. **PSU1 → FB1 feeder (5 V):** the biggest one. It has no fuse, so only the supply's own overload limit protects it, and that allows up to **29 A**.
   - The list buys only 18 AWG wire. The schematic's 14 AWG would not be enough either.
   - **Fix: 2 × 12 AWG per pole.**
2. **PSU2 → FB2 feeder (12 V):** 18 AWG is under the supply's 6.3 A overload current. **Fix: 16 AWG.**
3. **Rail A (F1 7.5 A) and pitch (F3 7.5 A):** 18 AWG is rated 6 A, so their fuses don't protect the wire. **Fix: 16 AWG.**
4. **Rail B:** the wire itself is fine, but XT30U is only rated with 16 AWG. **Fix: 16 AWG.** J1 and J2 then both use 16 AWG.
5. **E03 bus wires:** the rail A bus needs 16 AWG, and the shared ground bus needs 14 AWG.
6. **The 13 single servo leads:** a 7.5 A or 5 A rail fuse can't protect them. They need one small fuse each on E03.
7. **The neck and head bundles get thicker** with 16 AWG. That needs a CAD re-check, not done.
8. **Logic ground fault path:** if a servo return breaks, the 26 AWG logic ground carries the servo current.

**J1/J2:** both mated pairs fit stood upright inside the existing head-disconnect envelope (part of H04), with room for the wires above and below.
- Everything fixed in the head is at least 1 mm away; the closest is the ADS1115 stack at 1.0 mm.
- At 17 extreme poses (eyes, lids and brows all moving), nothing moving comes within 1 mm.

**FS0403-FB:** the CAD envelope is a plain box. It has no ears, no collar and no rib, and the shaft is 0.1 mm off.
- **The 4 cranks clear with at least 1 mm.** They sit 2.0 mm above the collar and 2.5 mm above the rib through the full sweep.
- **The ears don't clear.**
  - Eye pitch: the ear at the end away from the shaft hits the eye globe whenever the eye pitches from −2° to −19° (up to 3.6 mm³).
  - Blink: the ears cut 0.15 mm into the underside of the eye-yaw tray.
- This assumes the ears are the full 8.3 mm case width. **Keep it on hold until a real servo is measured.**

---

## 1. Power wiring

### Sources and rules

**Wire ratings** (your Mean Well figures):

| Wire | Rating | With 5 or more wires on the supply (−20%) |
|---|---|---|
| 18 AWG | 6 A | 4.8 A |
| 16 AWG | 10 A | 8 A |
| 14 AWG | 16 A | 12.8 A |
| 12 AWG | 25 A | 20 A |

**Counting wires on a supply:** I counted every wire on the supply's terminal strip: L, N, FG and the outputs. Both supplies have at least 5, so the −20% applies to every wire attached to them. Wires that don't land on a supply aren't derated.

**From the Mean Well datasheets** (meanwell.com, revision 2026-12-15, read today):

| | LRS-150F-5 | LRS-50-12 |
|---|---|---|
| Rated | 22 A, 110 W | 4.2 A, 50.4 W |
| Overload (hiccup) | 110–140% of rated power: **22.8–29.1 A at the 5.30 V setting** | 110–150%: **4.6–6.3 A** |
| Output terminals | 2 × −V (pins 4, 5), 2 × +V (pins 6, 7) | 1 × −V (pin 4), 1 × +V (pin 5) |
| AC current, typical | 3 A at 115 VAC | 0.95 A at 115 VAC |
| Cold-start inrush | 60 A at 230 VAC | 45 A at 230 VAC |

Terminal screws are M3.5 (from you), so the #6 forks fit.

**Two tests for each wire:**
1. Its worst-case current (servos stalled) must be no more than its rating.
2. Whatever limits its current (the fuse, or for an unfused wire the supply's top overload point) must also be no more than its rating.

**Stall currents** (from `cad_fit_report.md`):
- **Measured or specified:** FT90M 1.0 A, FS90 0.6 A, HPS-4527SG 5.8 A, IB53BHU 5.0 A at 6 V.
- **Placeholders:** FS0403 0.6 A, KST 0.62 A, MG995 2.5 A.
- **Totals:** rail A (4 × FS0403 + 3 × KST + 2 × FS90) **5.46 A**; rail B (4 × FT90M) **4.0 A**; all 5 V servos stalled together **17.8 A**.

**Wire actually being bought:** the v6 order list has only **18 AWG** and 26 AWG wire, and its terminals are all 22–18 AWG. So where the schematic says 14, 16 or 20 AWG, the wire you'd actually have is 18 AWG. I checked against that.

### Wire by wire

| # | Wire | Size × parallel | Worst-case current | Protected by | Result |
|---|---|---|---|---|---|
| W1 | Wall cord → DD11 inlet | 18 AWG cord set (Qualtek 312008-01), ×1 | about 4 A (3 + 0.95 A typical at full load) | Building breaker; it's a listed C13 cord set | **OK** (a listed cord set; the Mean Well table doesn't apply) |
| W2 | Inlet (after the fuse) → PSU1 L, N | 18 AWG, ×1 each | 3 A | T4A fuse in the inlet drawer (L only) | **OK**: 4 A ≤ 4.8 A |
| W3 | PSU1 L/N → PSU2 L/N (jumper) | 18 AWG, ×1 each | 0.95 A | T4A | **OK** |
| W4 | PE: inlet → M4 earth stud → PSU1 FG, PSU2 FG, chassis | 18 AWG, ×1 each | Fault current until the fuse opens | T4A | **OK**. Mains: have a qualified person check it. |
| W5 | **PSU1 +V/−V → FB1 + stud / S0** | 18 AWG as bought (14 AWG in the schematic), max 2 per pole | Stall 17.8 A; up to **29.1 A** before the supply hiccups | **No fuse**; only the supply's overload limit | **NOT OK**. 2 × 18 = 9.6 A; 2 × 14 = 25.6 A; both are below 29.1 A. |
| W6 | **PSU2 +V/−V → FB2 studs** | 18 AWG, ×1 (one terminal per pole) | 3.22 A load; up to **6.3 A** before hiccup | **No fuse**; overload limit | **NOT OK**: 4.8 A < 6.3 A |
| W7 | FB2 negative ↔ FB1 negative (S0 tie) | 18 AWG, ×1 | Small: the supplies are isolated, so no supply current loops through it | — | **OK** |
| W8 | **FB1 F1 → J1 → E03 rail A** (1 m pair, through the neck) | 18 AWG, ×1 | 5.46 A | F1 7.5 A ATO | **NOT OK**: fuse 7.5 A > 6 A. XT30U isn't rated with 18 AWG. |
| W9 | **FB1 F2 → J2 → E03 rail B** (1 m pair) | 18 AWG, ×1 | 4.0 A | F2 5 A | Wire **OK** (5 A ≤ 6 A). **XT30U NOT OK** with 18 AWG. |
| W10 | **FB1 F3 → HPS-4527SG pitch** (0.8 m pair) | 18 AWG, ×1 | 5.8 A (spec) | F3 7.5 A | **NOT OK**: fuse 7.5 A > 6 A |
| W11 | FB1 F4 → MG995 yaw (base) | 18 AWG (20 AWG in the schematic), ×1 | 2.5 A (placeholder) | F4 4 A | **OK** |
| W12 | FB2 F5 → U2 Pololu 4092 input | 18 AWG, ×1 | 3.06 A (U2 at its 5.5 A output) | F5 5 A | **OK** |
| W13 | U2 out (6 V) → IB53BHU roll | Stock servo lead + H08/H09 loop; gauge not on record | 5.0–5.5 A | U2's 5.5 A limit, plus F5 on the input | **NOT CHECKED**: lead gauge unknown. Any extension must be at least 18 AWG. |
| W14 | FB2 F6 → U3 Pololu 2831 input | 18 AWG, ×1 | 0.16 A | F6 1 A | **OK** |
| W15 | U3 5 V → ESP32 (logic) | 26 AWG | about 0.2 A | U3 (1 A part) | **OK** at this load; the table doesn't cover 26 AWG |
| W16 | **E03 rail A + bus** (perfboard) | 18 AWG bus wire per the schematic | 5.46 A | F1 7.5 A | **NOT OK**: 7.5 A > 6 A |
| W17 | E03 rail B + bus | 18 AWG | 4.0 A | F2 5 A | **OK** |
| W18 | **E03 GND bus (head star S1)**: carries the A and B returns together | 18 AWG | 9.46 A; fuses allow up to 12.5 A (7.5 + 5) | F1 + F2 | **NOT OK**: 12.5 A > 6 A |
| W19 | **E03 header → each facial servo** (Adafruit 972 extension + stock lead), ×13 | Gauge not on record | 0.6–1.0 A per servo | Only the rail fuse, 7.5 A (A) or 5 A (B) | **NOT OK**: one shorted lead isn't cleared, because a lead thinner than 18 AWG is rated below 6 A |
| W20 | HPS and MG995 stock leads | Gauge not on record | 5.8 A / 2.5 A | F3 7.5 A / F4 4 A | **NOT CHECKED**: measure the lead gauge |
| W21 | 26 AWG logic GND in J4 (in parallel with the servo returns) | 26 AWG | 0.67 A normally (record) | Nothing | **NOT OK under a fault**: if A− or B− breaks, up to 7.5 A of servo return flows through 26 AWG |

### Connectors and terminals

| Item | Wire | Result |
|---|---|---|
| XT30U J1/J2 | 18 AWG (as bought) | **NOT OK**: the 20 A rating only applies with 16 AWG. With 16 AWG: 20 A ≥ 7.5 / 5 A, **OK**. |
| PN18-6F-M forks on the AC terminals (L, N, FG on both supplies) | 18 AWG | **OK** (22–18 AWG, #6 on M3.5). Your 12 cover them. |
| PN18-6F-M forks on the DC outputs | Must become 12 AWG (PSU1) and 16 AWG (PSU2) | **NOT OK**: they only take 22–18 AWG |
| PV18-10R #10 rings on the FB studs | Must become 12 / 16 AWG | **NOT OK** for those wires. Still fine for the 18 AWG S0 tie. |
| PV18-8R #8 rings on the FB circuit screws | 16 AWG on F1, F2, F3 and their returns | **NOT OK** for those 6. Still fine on F4, F5, F6 and the M4 earth stud (18 AWG). |
| MNU18-187DFIK receptacles on the inlet | 18 AWG | **OK** |

### What's needed to fix the NOT OK items

| Fix | Wire | Terminals | Qty |
|---|---|---|---|
| W5: PSU1 → FB1 | **12 AWG**, 2 per pole (4 wires, about 0.2 m each). That's 2 × 20 A = 40 A ≥ 29.1 A, and at stall 8.9 A per wire. | **#6 fork, 12–10 AWG** on the PSU M3.5 screws. The tongue must fit the **8 mm gap between the barriers**: check before buying. **#10 ring, 12–10 AWG** on the FB1 #10-32 studs. | 4 forks, 4 rings |
| W6: PSU2 → FB2 | **16 AWG**, 1 per pole (2 wires, about 0.2 m). 8 A ≥ 6.3 A. | **#6 fork, 16–14 AWG**; **#10 ring, 16–14 AWG** | 2 forks, 2 rings |
| W8, W9, W10: rail A, rail B, pitch | **16 AWG pairs**: A and B 1 m each, pitch 0.8 m (5.6 m in all; about 6 m with slack, half red, half black). 10 A ≥ 7.5 A. | **#8 ring, 16–14 AWG** at FB1 (F1, F2 and F3 screws, and the 3 returns on the negative bus). If the returns go on the #10 stud instead, use #10 16–14 AWG rings. XT30U solder cups take 16 AWG. | 6 rings |
| W16: E03 rail A + bus | **16 AWG**, about 70 mm | Soldered on top of the pads (too thick for the 2.54 mm holes) | 1 |
| W18: E03 GND bus | **14 AWG**, about 70 mm (16 A ≥ 12.5 A) | Soldered on top of the pads | 1 |
| W19: servo leads | No change to the leads | **One resettable fuse per E03 header**: hold current above that servo's stall (≥1.1 A for FT90M, ≥0.7 A for the others), rated 6 V or more, trips below the lead's rating. Or accept the risk, as most servo builds do. | 13 |
| W21: logic GND | — | No wire-size fix. Check A−/B− continuity and the XT30U solder joints at assembly. | — |

Crimping 12–10 AWG terminals needs a heavier insulated-terminal crimper than the PA-09.

**Side effects to re-check (CAD, not done):**
- **Neck trunk:** going from 6 × 18 to 6 × 16 AWG grows it from about Ø7.7 to **about Ø9.0** at 0.6 fill, assuming typical silicone ODs of 2.0 mm (18) and 2.5 mm (16). That fills the CAD's Ø9 envelope with no room for the braid. It still fits inside the Ø12 bore.
- **Head trunk H04:** about Ø6.5 → **about Ø7.5**, over its Ø7 envelope.
- **Easing the trunk:** the pitch pair only runs H01–H03, so the head trunk needs just the A and B pairs.
- **The only way to keep 18 AWG** on F1/F3 is a 5 A fuse. But the stall current (5.46 A with placeholders, 5.8 A HPS spec) is above 5 A.

**Also not checked:** whether the T4A slow-blow inlet fuse survives the combined cold-start inrush (60 A + 45 A at 230 VAC; about half at 115 VAC). No fuse I²t data is on record.

**Side finding (no change made):** the LRS-150F drawing in the 2026-12-15 datasheet shows **"3-M3 L=5"** on the bottom. The CAD and earlier record use 2 × M3 with penetration ≤ 3.0. The LRS-50 drawing shows "2-M3 L=5". Check this against your units before drilling.

---

## 2. J1/J2 placement (two XT30U mated pairs, 20.1 × 10.2 × 5.2 each)

**Spot:** inside the existing head-disconnect envelope (the `XT30U_JST` body of H04, x −13…−1, y 11…29, z 176–200). Each pair stands **upright**: the 20.1 length along z, 10.2 along x, 5.2 along y. The two pairs sit side by side in y.

| Zone | x | y | z |
|---|---|---|---|
| J1 (rail A) | −12.1…−1.9 | 19.0…24.2 | 184.0…204.1 |
| J2 (rail B) | −12.1…−1.9 | 24.4…29.6 | 184.0…204.1 |
| Wires below (neck side): 8 mm straight, then bend into the H04 trunk | −12.1…−1.9 | 12.0…29.6 | 176.2…184.0 |
| Wires above (head side): 16 mm straight up to E03 | −12.1…−1.9 | 19.0…29.6 | 204.1…220 |

**Checked in Fusion:**
- **Fixed parts, everything including the P01 skin:** all four zones are at least 1 mm from every body. With a 3 mm margin, the only thing that comes within reach is the ADS1115 stack, 1.0 mm from J1 at z ≥ 201. (E03 is also within 3 mm, but that is where the wires end.)
- **Moving parts:** I added the zones as solid bodies, grown by 1 mm, to the eye and brow sweep. That's 17 poses: centre, plus every combination of yaw ±14.5, pitch ±19, lid −35/−62 and brow ±2.1, with both eyes and both brows moving. **No contact.**
- **Nearest moving parts:**
  - the blink links at |x| ≥ 15.5, 3.4 mm away;
  - the eye-yaw cage top at z 175.1, 1.1 mm below the wire zone. The cage only rotates about a vertical axis, so its top never rises.
- **Wire room:** 8 mm of straight run below, 16 mm above, plus the full x/y section for the bends.

**Limits:**
- The XT30U's other dimension (5.2) and how its housing ends are shaped are from your figures, not a drawing.
- J3/J4 (SM-2) would have to go in what's left (x −13…−1, y 11…18.8, z 176–200). Their length isn't known, so I didn't check them.
- The envelope's top would move from z 200 to 204.1. That's a CAD change, not made.
- With 16 AWG wire (section 1), the head-side wires grow too.

---

## 3. FS0403-FB: drawing vs CAD (4 servos: eye pitch L/R, blink L/R)

| Feature | Drawing (your figures; scaled ones are approximate) | CAD envelope (v33) | Difference |
|---|---|---|---|
| Case | 20 × 8.3 × 19.3 | Box 20 × 8.3 × 19.3 | None |
| Shaft from the case end | about 4.9 (about 5.1 off centre) | 5.0 (5.0 off centre) | CAD is 0.1 mm farther from the end |
| Collar around the shaft | about Ø6.5 × 1.0 tall | Missing | Not modelled |
| Low rib behind the collar | about 0.5 tall | Missing | Not modelled |
| Ears | about 27.6 long overall (3.8 beyond each case end), 1.2 thick, underside about 14 above the case bottom | Missing (box only) | Not modelled |
| Top slope | down about 2.4 at the end away from the shaft | Flat | CAD is fuller (the safe side) |
| Shaft and spline | Not visible (horn covers it) | Ø5 × 5.5 cylinder; each crank (bore Ø5.1) sits 3.0 above the case top | Can't compare |

**Clearance with the drawing's features added as solids:**
- Ears are assumed to be the full 8.3 mm case width.
- The rib is assumed to cover the whole top (worst case).
- I checked against every part, then swept eye pitch −19…+19 and the lid −35/−62 (crank angles +30.9…−42.1° for pitch).

| Check | Result |
|---|---|
| **4 cranks** (2 mm plates) and their link pins against the collar, rib and ears, through the sweep | **CLEAR by ≥1 mm.** 2.0 mm axial to the collar top, 2.5 mm to the rib; no contact at a 1 mm margin in any pose. |
| Eye pitch L/R, collar | Clear by ≥1 mm |
| Eye pitch L/R, rib (full top) | Clear, but within 1 mm of the eye-pitch tray (0 overlap) |
| **Eye pitch L/R, far ear vs the eye globe** | **FAIL.** Overlap at every pitch from −2° (0.22 mm³) to −19° (3.6 mm³); within 1 mm at 0°; clear from about +4° up. |
| Eye pitch L/R, near ear (shaft end) | Clear by ≥1 mm |
| **Blink L/R, both ears vs `P_motor_tray_eye_yaw_L/R` underside** | **FAIL.** 0.15 mm deep: 0.65 + 0.16 mm³ per side |
| Blink L/R, collar | Clear, but within 1 mm of the eye-yaw tray and (L only) the upper-lip tray |
| Blink L/R, rib (full top) | Touches the eye-yaw tray (0.15 mm) and, on L, the upper-lip tray (0.1 mm), but only if the rib is full width |

**Notes:**
- **Both ear failures depend on ear width.** They happen at the top edge of the servo's width. If the real ears are narrower than the case, they may clear.
- **The rib results depend on its size,** which isn't on the drawing. A narrow rib near the collar would clear.
- **The 0.1 mm shaft offset is too small to matter** against these clearances. It moves the crank and link by 0.1 mm.
- **Spline height can't be checked** until a servo is in hand. Each crank needs at least its 2 mm of grip, from 3.0 to 5.0 above the case top.
- **No CAD change; still on hold.**

**What to measure on a real FS0403-FB:**
- ear width, thickness, overall length and height above the bottom;
- collar diameter and height;
- rib position and size;
- shaft offset;
- spline length above the collar.

---

## Files

All in a local analysis folder (not in this repo):
- **Datasheet text:** `mw/lrs150.txt` and `mw/lrs50.txt`.
- **J1/J2 checks:** `p9/boxchk_m1.json` (static, 1 mm margin) and `p9/swJ.json` (moving).
- **FS0403 checks:** `p9/fs_m1.json` and `p9/fs_m0.json` (static, 1 mm and no margin); `p9/swF.json` (sweep, 1 mm margin); `p9/swF0.json` (globe overlap with no margin).
