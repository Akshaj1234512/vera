# VERA — Thermochromic Cheek Blush: Design Spec

**Current design state (2026-12-08).** Each cheek gets a 0.5 mm leuco-dye thermochromic silicone
layer (one pigment, ~42–45 °C transition, narrow hysteresis) over a serpentine nichrome heater
(40 × 26 mm ellipse with its top trimmed, ~6.7 cm² per side), cast into the face mold above
≥ 2.0 mm (median ~2.4 mm) of insulating skin. Placement now matches the MuJoCo blush on Samhita's
face: ~92 % of the simulated blush colour lies over the heater and 100 % over the inlay (see
"Alignment with the MuJoCo simulation"). At 9.9 W per cheek (1.46 W/cm²) the thermal model gives
38 °C in 1.6 s and 45 °C in 2.5 s. Control: 9.9 W overdrive, cut at 42.0 °C (reached at 2.1 s;
peak 44.9 °C), then a PWM hold at 43.5 °C (~0.4 W settled) within the transition band, with a
thermistor under each heater as the primary sensor. Hardware safety, independent of the MCU:
thermistor over-temp and open/short cutoff plus a τ ≈ 5 s leaky-integrator duty-cycle limit; both
open a separate series switch, latch off until a power cycle, and use thresholds from a voltage
reference. In CAD (VERA_head_v5_thermochromic_assembly), CHEEK_THERMO_L/R (inlay, heater,
thermistor, lead exit) are rigid with P01, and CHEEK_WIRING_L/R (tube + connector) and
DRIVER_BOARD_RESERVE are rigid with P03, which has a new Ø4 mm chamfered grommet hole each side.
Minimum clearance to moving parts over the full joint ranges (2026-12-08 sweep, including the
linkages): heaters 9.8 mm, inlays 6.2 mm (eye globe), thermistors 16.9 mm, lead exits 13.2 mm, new
tube segment 6.6 mm, rear tube segment 4.6 mm and connectors 4.1 mm (eye-pitch motor tray at eye
yaw ±15°), driver reserve 7.4 mm. Still open: measure cheek strain on the real skin (over ~10% →
stretchable heater), measure the head's internal temperature, and validate the thermal model on a
test coupon.

## Where the CAD lives
- Fusion project **VERA Thermochromic** (a separate copy; the originals in "VERA Robot Head" are
  untouched).
- Working assembly: **VERA_head_v5_thermochromic_assembly** in VERA Thermochromic /
  VERA_v5_full_motion / Assemblies (assembled positions matter for heater and wire placement).
- **VERA_head_v5_exploded** in the same folder is a display-only exploded view. "VERA Robot Head"
  has a file with the same name — check the project, not just the name.
- P01_silicone_face is one faceted body converted from a mesh; the cheek layers are cast into the
  face mold, so the CAD bodies only document placement.

## Primary requirement
**The blush must be FAST.** Target: visible color change in ~1–3 s. Fade can be slower (a slow fade is realistic).

## Decided approach
Leuco-dye thermochromic silicone at the cheek SURFACE, heated from directly underneath.
Not liquid-crystal ink (iridescent, needs black background). No inflation/PCM mechanism.

Why surface placement: time for heat to soak through silicone scales with thickness squared
(~0.5 mm ≈ 2 s, 1 mm ≈ 7 s, 2 mm ≈ 30 s). HeaTrace (Adv. Intell. Syst. 2026) buried its
thermochromic layer under 2 mm of silicone, which is likely why it was slow.

## Cheek layer stack (outside → in), preliminary
| Layer | Thickness | Notes |
|---|---|---|
| Clear UV-blocking topcoat (optional) | ≤ 0.2 mm | Leuco dyes fade under UV |
| Thermochromic silicone | 0.3–0.5 mm | Skin tone + leuco masking pigment |
| Heater | as thin as possible | Serpentine nichrome wire (see Heater) |
| Insulating silicone (rest of skin) | existing | Slows heat loss inward |

Cheek patch area (as built in CAD, 2026-12-08): heater = 40 × 26 mm ellipse with the top trimmed,
6.76 cm² (left) / 6.69 cm² (right). The TC inlay extends 1–5 mm beyond the trimmed heater (5 mm at
the sides and bottom, 1.3–3.3 mm at the top), tapering 0.5 mm → 0 at its edge. Measured skin under
the heater: 2.8–3.6 mm (median 3.2–3.3 mm), i.e. ≥ 2.0 mm (median ~2.4 mm) of insulating silicone
behind the 0.8 mm stack.

## Placement (2026-12-08): matches the MuJoCo simulation
Reference: the MuJoCo blush on Samhita's face (`samhita_sim/thermochromic/`: cheek skins + blush
texture). The CAD was moved to match the simulation, not the other way round.
- Heater and inlay sit on the cheekbone under the outer half of each eye: centre ~13 mm higher and
  ~1.4 mm more lateral than the 2026-12-07 CAD, long axis rotated ~17° (outer end up), ellipse
  plane re-aimed to the simulated skin normal (sketch plane `cheek_view_plane` at 117.4° left /
  61.9° right).
- The face skin (P01) thins from ~3.2 mm to ~1.3 mm (under-eye skin) ~6.5–7 mm above the blush
  centre. The heater top is trimmed (`trim_heater_thin_skin`) 1 mm below that step and ≥ 1.8 mm
  below the simulation's eyelid colour cutoff, so no heater sits in the thin skin. This trim is why
  the match is ~92 %, not 100 %.
- The thermistor and lead exit moved rigidly with the heater (`move_sensor_and_lead_exit_to_sim_blush`);
  the thermistor sits 0.2 mm under the trimmed heater's centroid. WIRE_tube has a new first segment
  from the lead exit to the unchanged inner bend; connectors and P03 are unchanged.
- Eyelid clearance: inlay 8.7–8.9 mm from P01's eye-opening edge, 6.2–6.6 mm from the eye globe,
  12.3–12.5 mm from the upper lids. Heater 14.7–15.9 mm from the eye-opening edge.

## Thermal model results (basis for pigment and control)
Source: cheek_stack_results.md and cheek_stack_curves.png (in this package), re-run 2026-12-08 for
the trimmed 6.76 cm² heater. 1D stack 0.5 mm TC / 0.3 mm heater / 2.5 mm silicone, h = 10 W/m²K to
25 °C outside and 35 °C inside air; cool skin ≈ 29.6 °C. The model is 1D, so only power per area
matters: 9.9 W on 6.76 cm² is the same 1.46 W/cm² as the earlier 12 W on 8.2 cm² and gives the same
temperatures and times.
- Fast enough: 9.9 W reaches 38 °C in 1.6 s, 45 °C in 2.5 s (4.95 W: 2.7 s / 5.0 s).
- Surface keeps rising 0.4–2.5 °C after power-off (heat stored in the heater layer) → cut early.
- Overdrive-then-hold: 9.9 W, cut at 42.0 °C (reached at 2.1 s), PI hold at 43.5 °C → peak 44.9 °C
  (cut chosen as the highest value, in 0.2 °C steps from 42.0 °C, that keeps the peak ≤ 45.0 °C).
- Hold power is tiny (~0.4 W settled at 43.5 °C) vs 9.9 W overdrive → needs fine PWM resolution.
- Uncontrolled steady state is 285–796 °C (3.3–9.9 W) → hardware cutoff is mandatory.
- Fade to below 40 °C after power-off: 6.1 s after a 5 s blush, 31.6 s after a 30 s hold
  (below 33 °C: ~3.3 min vs ~5 min). Long holds warm the whole 3.3 mm skin (time constant
  ~4 min), so short blush pulses fade much faster.
- Limits: 1D (no lateral spreading), heater layer modelled as silicone, no contact resistance —
  real switching will be somewhat slower; validate on a test coupon. Lateral losses at the smaller
  patch's edge and the thinner insulation at the trimmed top (≥ 2.0 mm vs 2.5 mm modelled) are not
  modelled either.

## Alignment with the MuJoCo simulation (2026-12-08)
Measured on geometry re-exported from Fusion after the change; scripts and JSON reports in
[alignment/](alignment/). P01 was registered to Samhita's skin with a cheek + eye similarity fit
(median residual 0.87 mm; sim = 0.941 × CAD), and the blush texture was mapped into CAD
coordinates.

![CAD heater/inlay vs MuJoCo blush](alignment/cad_vs_sim_blush.png)

| | Left 2026-12-07 → now | Right 2026-12-07 → now |
|---|---|---|
| Sim blush colour over the heater | 45.7 % → **92.3 %** | 47.4 % → **91.4 %** |
| Sim blush colour over the inlay | 80.3 % → **100 %** | 82.1 % → **100 %** |
| IoU, heater vs equal-area sim blush | 0.37 → **0.79** | 0.38 → **0.78** |
| Heater centroid to sim colour centroid | 12.4 mm → **1.1 mm** | 12.1 mm → **1.2 mm** |
| Long-axis angle difference | 13.1° → **4.6°** | 13.2° → **3.5°** |
| Heater footprint | 7.9 → 6.8 cm² | 7.9 → 6.7 cm² |

Remaining mismatch:
- The top ~8 % of the simulated colour (a faint band just under the lower lid, over the 1.3 mm
  under-eye skin) has no heater under it: a heater there would have only ~0.5 mm of skin behind it.
- The inlay top sits ~2.5 mm above the simulation's eyelid colour cutoff (pigment only, unheated,
  so it stays skin-coloured).
- Registration uncertainty ~1–2.5 mm (cheek-only vs whole-face fit).

Motion check: no interference at rest or over the full joint ranges (eyes, lids, face sliders, jaw,
neck, all four-bar linkages solved exactly); minimum clearances are listed in the summary at the top.
The connector and rear tube segment (unchanged geometry) come within 4.1 / 4.6 mm of the eye-pitch
motor tray at full eye yaw; the earlier 17.6 / 29.6 mm figures did not include that motion.

## Files in this package
- `VERA_head_v5_thermochromic_assembly.f3z`: the full assembly with all referenced designs
  (Fusion archive; open with File → Open → Open from my computer).
- `VERA_front.png`, `VERA_three_quarter.png`: renders with the skin shown (the speckle on the
  patches is display z-fighting: the inlay is flush with the skin surface).
  `VERA_front_skin_hidden.png`, `VERA_cheek_L_skin_hidden.png`: skin hidden, showing the inlays
  relative to the eyes and mechanisms.
- `cheek_stack_model.py`, `cheek_stack_results.md`, `cheek_stack_curves.png`: thermal model.
- `alignment/`: registration, blush mapping, heater sizing, motion and alignment checks
  (see alignment/README.md).

## Color design
Leuco dyes go colored → clear when heated. So: cool state = static skin tone + leuco
pigment that masks the red. Heated = leuco clears → pinker.
- Decided: ONE leuco pigment with a transition at ~42–45 °C and narrow hysteresis (preferred),
  not two pigments. A ~38 °C pigment would need to cool to ~33 °C to recolor, only ~3 °C above
  the cool skin → minutes-long fade (see thermal results).
- Blush intensity: hold the surface at different points inside the pigment's transition band
  (partial clearing), not by switching between pigments.
- The pigment band must still sit above the head's internal operating temperature — measure it.

## Heater
- Decided (2026-12-07): serpentine (meandering) nichrome resistance wire. No physical skin yet;
  estimated cheek strain is only a few %.
- Re-check with a marker-grid strain test on the real skin (cheek patch, extreme expressions).
  If strain exceeds ~10%, switch to a stretchable heater (EGaIn liquid-metal channels or
  conductive silicone). No CAD change either way: HEATER_pad only documents placement.
- Fine trace pitch, power tapered toward the edges → soft blush edge, no visible stripes.
- Power (thermal model, 6.76 cm² trimmed heater): 9.9 W peak per cheek for overdrive (1.46 W/cm²),
  ~0.4 W hold.

## Sensing & control
- Heater wire is nichrome (low TCR), so heater-as-sensor (Kim et al., Nat. Commun. 2021) is OUT,
  unless the heater switches to nickel or copper wire (high TCR).
- Primary sensor (decided): the thin thermistor under each heater. (The CAD body is still named
  THERMISTOR_backup from before this decision; the name is legacy.)
- Control (decided): 9.9 W overdrive, cut at 42.0 °C surface (anticipates the post-cut overshoot;
  peak 44.9 °C), then closed-loop PWM hold at 43.5 °C (~0.4 W settled) within the pigment's
  transition band.
  Prefer short blush pulses (they fade faster than long holds).
- Hardware thermal cutoff is MANDATORY (uncontrolled steady state 285–795 °C): the
  thermistor under each heater feeds a hardware comparator that cuts heater power independent
  of the MCU. A polyfuse at the connector is overcurrent protection only, not thermal protection.
- The hardware cutoff must also trip on thermistor faults: open circuit or short circuit
  (out-of-range reading) cuts heater power. A broken sensor must never read as "cold".
- Hardware duty-cycle limit (leaky integrator), independent of the MCU: RC low-pass
  (τ ≈ 5 s) on the heater gate-drive signal into a comparator, threshold ≈ 63% of full scale.
  Trips when D·(1 − e^(−t/τ)) ≥ 0.63 (D = duty cycle): 100% duty trips at ~5 s, 90% at ~6 s,
  80% at ~8 s, 70% at ~12 s; duty ≤ 63% never trips, so the ~4% hold is safe. Covers a stuck-on
  MCU or stuck high PWM output, and a thermistor that has come loose from the heater.
  Do NOT use an off-time-reset timer: normal PWM gaps are far shorter than any practical reset
  time, so the hold would trip, and a stuck high duty cycle could dodge it.
- On trip: latch the heater off until a power cycle ONLY (an MCU reset must not clear it, so a
  crashing/reset-looping MCU cannot restart the heater).
- Both hardware cutoffs (thermistor over-temp/fault and duty-cycle integrator) open a SEPARATE
  switch in series with the heater, not the heater MOSFET's gate: a MOSFET that fails short
  keeps heating with its gate low, and only the series switch stops it.
- Comparator thresholds (integrator ≈ 63% point and thermistor trip points) come from a
  voltage reference, not the supply rail, so the ~5 s trip time and the trip temperatures
  don't drift with supply voltage.
- Lower stuck duty cycles (below ~63%) are covered by the thermistor over-temperature and
  open/short fault cutoff, not by the integrator.
- Surface temperature ≤ 45 °C. Pigment thresholds must sit above the head's internal
  operating temperature (servos/electronics warm the cheeks) — measure it.

## Open items
- Cheek skin strain during expressions: assumed a few % (serpentine wire decided); measure with a
  marker-grid strain test once the physical skin exists. Over ~10% → EGaIn/conductive silicone.
- Head internal operating temperature: measure; the pigment band must sit above it.
- Thermal model: validate on a test coupon of the cheek stack.
- Driver board location (decided): behind the carrier P03, inside the rear cover, away from the
  cheeks.

## Key references
- HeaTrace — Thanigaivel et al., Advanced Intelligent Systems (2026), doi:10.1002/aisy.70548
- Chameleon skin — Kim et al., Nature Communications 12:4658 (2021), doi:10.1038/s41467-021-24916-w
- Thermochromic elastomer + liquid metal — Nature Communications (2019), doi:10.1038/s41467-019-12161-1
- Stretchable heating silicone sheets — Bilodeau et al. (2019)
