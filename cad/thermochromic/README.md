# VERA — Thermochromic Cheek Blush: Design Spec

**Current design state (2026-12-07).** Each cheek gets a 0.5 mm leuco-dye thermochromic silicone
layer (one pigment, ~42–45 °C transition, narrow hysteresis) over a 40 × 26 mm (8.2 cm²) serpentine
nichrome heater, cast into the face mold above ~2.5 mm of insulating skin; the thermal model gives
38 °C in 1.6 s and 45 °C in 2.5 s at 12 W. Control: 12 W overdrive, cut at 42.0 °C (reached at
2.1 s; peak 44.9 °C), then a PWM hold at 43.5 °C (~0.5 W settled) within the transition band, with a thermistor under each heater as the primary
sensor. Hardware safety, independent of the MCU: thermistor over-temp and open/short cutoff plus
a τ ≈ 5 s leaky-integrator duty-cycle limit; both open a separate series switch, latch off until
a power cycle, and use thresholds from a voltage reference. In CAD
(VERA_head_v5_thermochromic_assembly), CHEEK_THERMO_L/R (inlay, heater, thermistor, lead exit) are
rigid with P01, and CHEEK_WIRING_L/R (tube + connector) and DRIVER_BOARD_RESERVE are rigid with P03,
which has a new Ø4 mm chamfered grommet hole each side. The minimum clearance to moving parts over
head and face motion is 17.6 mm for the tubes, 29.6 mm for the connectors and 7.4 mm for the driver
reserve. Still open: measure cheek strain on the real skin (over ~10% → stretchable heater),
measure the head's internal temperature, and validate the thermal model on a test coupon.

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

Cheek patch area (as built in CAD): heater ellipse 40 × 26 mm ≈ 8.2 cm² per side. TC inlay
extends ~5 mm beyond the heater, tapering 0.5 mm → 0 at its edge. Measured skin under the heater:
3.1–3.6 mm, i.e. ~2.5 mm of insulating silicone behind the 0.8 mm stack.

## Thermal model results (basis for pigment and control)
Source: cheek_stack_results.md and cheek_stack_curves.png (in this package). 1D stack 0.5 mm TC /
0.3 mm heater / 2.5 mm silicone, h = 10 W/m²K to 25 °C outside and 35 °C inside air; cool skin
≈ 29.6 °C.
- Fast enough: 12 W reaches 38 °C in 1.6 s, 45 °C in 2.5 s (6 W: 2.7 s / 5.0 s).
- Surface keeps rising 0.4–2.5 °C after power-off (heat stored in the heater layer) → cut early.
- Overdrive-then-hold: 12 W, cut at 42.0 °C (reached at 2.1 s), PI hold at 43.5 °C → peak 44.9 °C
  (cut chosen as the highest value, in 0.2 °C steps from 42.0 °C, that keeps the peak ≤ 45.0 °C).
- Hold power is tiny (~0.5 W settled at 43.5 °C) vs 12 W overdrive → needs fine PWM resolution.
- Uncontrolled steady state is 285–795 °C (4–12 W) → hardware cutoff is mandatory.
- Fade to below 40 °C after power-off: 6.1 s after a 5 s blush, 31.6 s after a 30 s hold
  (below 33 °C: ~3.3 min vs ~5 min). Long holds warm the whole 3.3 mm skin (time constant
  ~4 min), so short blush pulses fade much faster.
- Limits: 1D (no lateral spreading), heater layer modelled as silicone, no contact resistance —
  real switching will be somewhat slower; validate on a test coupon.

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
- Power (from the thermal model, 8.2 cm² heater): 12 W peak per cheek for overdrive, ~0.5 W hold.

## Sensing & control
- Heater wire is nichrome (low TCR), so heater-as-sensor (Kim et al., Nat. Commun. 2021) is OUT,
  unless the heater switches to nickel or copper wire (high TCR).
- Primary sensor (decided): the thin thermistor under each heater. (The CAD body is still named
  THERMISTOR_backup from before this decision; the name is legacy.)
- Control (decided): 12 W overdrive, cut at 42.0 °C surface (anticipates the post-cut overshoot;
  peak 44.9 °C), then closed-loop PWM hold at 43.5 °C (~0.5 W settled) within the pigment's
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
