# Cheek stack transient model — results

Heater area 6.76 cm² (trimmed 40 × 26 mm ellipse, left cheek; right 6.69 cm²).
Baseline surface temperature, heater off (steady state): **29.6 °C**.
Protocol: constant power until the pigment top reaches 45 °C, then power off.

| Heater power | Flux (W/cm²) | t to 38 °C (s) | t to 45 °C (s) | Peak surface (°C) | Peak after off (s) | Peak heater (°C) | Cool to < 40 °C (s) | Cool to < 33 °C (s) | Switch-off temp for 45 °C peak | Steady state if never off: surface / heater (°C) |
|---|---|---|---|---|---|---|---|---|---|---|
| 3.3 W | 0.49 | 4.02 | 7.99 | 45.4 | 0.45 | 47.2 | 8.1 | 205.9 | 44.6 °C | 285 / 293 |
| 4.95 W | 0.73 | 2.73 | 4.98 | 45.9 | 0.55 | 48.6 | 7.8 | 190.9 | 44.1 °C | 413 / 424 |
| 7.4 W | 1.09 | 1.94 | 3.30 | 46.7 | 0.66 | 50.9 | 8.3 | 189.3 | 43.2 °C | 602 / 619 |
| 9.9 W | 1.46 | 1.56 | 2.53 | 47.5 | 0.74 | 53.4 | 9.2 | 195.7 | 42.3 °C | 796 / 818 |

**Overdrive-then-hold** (9.9 W until the surface reaches 42 °C, PI hold at 43.5 °C, then off):

| Hold time | t to 38 °C (s) | t to cut temp, switch to hold (s) | Surface during hold (°C) | Peak surface (°C) | Peak heater (°C) | Mean hold power (W) | Hold power at end of hold (W) | Reaches 45 °C? | Fade to < 40 °C after off (s) | Cool to < 33 °C after off (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 5 s | 1.56 | 2.10 | 42.0–44.9 | 44.9 | 50.7 | 0.95 | 1.75 | no | 6.1 | 197.5 |
| 30 s | 1.56 | 2.10 | 42.0–44.9 | 44.9 | 50.7 | 0.73 | 0.44 | no | 31.6 | 303.0 |

"Hold power at end of hold" = mean power over the last 2.5 s of the hold. For the 30 s hold this is the settled holding power (still drifting down slowly as the skin warms). The 5 s hold never settles: after the 42 °C cut the surface overshoots to 44.9 °C, the controller sits at 0 W until the surface falls back below the setpoint (~2.5 s), and the end of the hold is the recovery from that undershoot. The mean over the whole hold includes this settling.

Sensitivity, inner face held at 35 °C instead of convection to 35 °C air:

| Power | t to 38 °C (s) | t to 45 °C (s) | Peak surface (°C) |
|---|---|---|---|
| 4.95 W | 1.62 | 3.65 | 46.1 |
| 9.9 W | 1.02 | 1.97 | 47.8 |

Model: 1D, uniform silicone properties, no lateral spreading, no contact resistance, no radiation beyond h_out = 10 W/m²K. See cheek_stack_model.py for details.
