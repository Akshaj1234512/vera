# Serviceable hero head

[Open the linked Fusion assembly in VERA Robot Head](https://berkeley7589.autodesk360.com/g/projects/202611171171308251/data/dXJuOmFkc2sud2lwcHJvZDpmcy5mb2xkZXI6Y28uSWluRnhBSU9SWk9JZ1VSQmZJbUZyZw/dXJuOmFkc2sud2lwcHJvZDpkbS5saW5lYWdlOkx2VWtVSzMtU2FLcnAtbi1TZUVPcVE) or download [the complete neutral STEP assembly](Serviceable%20hero%20head.zip). The assembly has 558 components, 37 linked groups and 46 Fusion joints. Its 13 facial servo inputs cover independent eye pitch and yaw, the original shutters, brows, jaw, two lip projections and two corner lifts. The neck retains yaw, pitch and roll.

![Rear view of the harness and internal frame](Harness%20layout.jpg)

## Assembly and replacement

Use the [service sequence](Service%20sequence.md) and [harness instructions](wiring/README.md) together. The rear terminal card releases after the rear guards and liners come off. Remove the connectors and output mechanism before sliding a servo off its exposed carrier. See [the tool and withdrawal paths](review/service-paths.json) for the retained parts and movement of each servo.

The [77 revised and added parts](Revised%20parts.zip) use the common assembly coordinates. Extract both ZIPs here to work with the individual parts and full STEP. The [change list](changes.json) identifies the parts in each rigid group. The rigid Fusion assembly shows the wires at neutral. Hide the neutral wires during joint motion and use the [flexible lead paths](wiring/flex.json) to check moving loops.

## Verification and limits

All 13 exposed cases and 26 mounting screws cleared the specified service paths. The [14 sampled harness states](wiring/checks.json) had minimum gaps of 0.96 mm to hardware and 0.57 mm between bundles. Check the 1.84 mm minimum brow bend radius, actual connector sizes, terminal extraction and complete disassembly with the physical parts. The model ends at the terminal card. Electrical design and the upstream controller harness remain open.

The [STEP reimport](review/step-reimport.json) and [Fusion drive readings](review/linked-joints.json) record the geometry and joint checks. Run `python3 source/sweeps.py` from this directory with Python, NumPy and a C++17 compiler to repeat the carrier test. See the harness instructions for the cable checks. The original generation scripts for the bare frame require the earlier full-servo working files. The complete STEP and recheck data are included here.
