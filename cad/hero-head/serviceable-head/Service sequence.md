# VERA • serviceable facial mounts

This revision preserves the 13 facial servo datums, the independent gaze drives, original shutters, three neck axes, and outer panels. The assembly shows the flexible harness in neutral. Disassembly assumes the head is on the bench with the shell open. The CAD clearance results apply to the stripped carriers listed in [service-paths.json](review/service-paths.json).

## Installing the drive carriers

1. Finish the intersecting stays, backbone and their root junctions as a single joined frame per rigid group. Each rib is supplied as a separate design feature for revision. Join shared roots before machining the pilots. The same operation applies to the pitch cradle struts on each yaw adapter and the lower-lip struts on the jaw carriage. Keep the servos, horns, journals, independent joints and tab screws separate. Reference all assemblies to the original head coordinates in millimetres.
2. Tap the Ø1.32 mm pilot bores for M1.6 after joining the stays. Clear the two blink journal stays where the screw threads into the boss. Keep the full flat tab seats. The pilot diameter represents thread preparation. The screw solids show the nominal major diameter. The underside of each HS-40 mounting boss now clears the 20 mm case through a 20.5 mm opening. The upper-lip motor seats on the opposite face of its tabs and the two screws approach from the −X side.
3. Install motors into the exposed backbone, the two yaw cradles and the jaw carriage, reversing the extraction paths below. Route each free pigtail as the case enters. Thread terminals through their passages before fitting plug shells. Keep cable tails protected and free of the screw seats. Bench-check the neutral horn index before attaching the four-bar pivots, slider rods, shutter linkages and bonded or magnetic facial attachments.
4. Fit the terminal card, plug in the leads, confirm motion and service loops, then reinstall the panels. Recheck zero on both sides before closing the head. Use the connector assignments and lead lengths in [the lead schedule](wiring/lead-schedule.json).

## Replacing a servo

Remove power, support the head, and lift the crown and rear covers. Mark neutral shaft positions. Disconnect the target plug and release cable restraints. If a connector shell is larger than its passage, release the crimp contacts and feed them through individually. Remove the relevant liners, cheek or orbital covers, and face attachments. Release clevis pins and rods and remove the horn, adapter and retainer before removing the two tab screws. A magnetic corner shoe releases at the face. Keep the lip lands bonded to their skin. For a full carrier teardown, set the jaw and both eye cradles aside first. Service the lower lip on the detached jaw and each pitch motor on its own yaw cradle. Keep other motors on each carrier in place.

Use the following paths on the exposed frame. Coordinates follow the head. +X points toward the side designated L by the servo names, +Y points rearward, and +Z points upward. For the angled axes, see the vectors in [the sweep results](review/service-paths.json).

| Servo | Access and withdrawal |
| --- | --- |
| Both eye pitches, both blinks, both brows, both corners, lower lip | Remove both screws from the horn side. Pull along the respective output axis. The two brow axes are oblique. |
| Both eye yaws | Remove the pitch cradle. Use a straight driver on tab −1. On tab +1 enter from the outside through the empty orbital space with a 32 mm shank and a 9 mm diameter by 15 mm turning drum. Seat downward onto the screw. Lift the screw and tool 16 mm, then exit outward. Lift the servo 16 mm along +Z, then slide it horizontally outboard. |
| Jaw | Remove toward +X. Slide 1 mm, offset 0.8 mm toward +Y to clear the molded lead exit, then continue toward +X. |
| Upper lip | Both screws face −X. Remove the case toward −X, away from the central stays. |

Reinstall in the reverse order. Refit the witness marks at neutral, reconnect the harness, and first cycle the uncovered assembly. A closed-head straight screwdriver still encounters the shell. This design uses disassembly to reach the drives.

## Evidence and limits

- [Service paths](review/service-paths.json) record the retained obstacles and translations for each motor. The continuous triangle sweep covers both screw bodies, a Ø3.04 mm shank envelope and the case with output spline. Each long approach runs 160 mm. The two short tools include the turning drum. The case sweep starts 0.01 mm off its intended seating contact. The corresponding tapped boss is omitted during thread disengagement. Travel to the outside is reversible.
- [Solid checks](review/boss-checks.json) measure the actual STEP seat at rest and clearances to the corresponding case at 1, 4, 10 and 15 mm. Both blink journal bores are checked against their tab screws.
- [Operating contacts](review/mount-contact.json) samples 46 states. Intersections within each rigid frame include the integral joints and the screw thread engagement. [STEP reimport](review/step-reimport.json) checks signed part labels, revised bodies and joint closure.
- The service test starts after the covers, wires and detachable output mechanisms are released. It does not simulate every preceding teardown motion, cable handling, or access for the technician's fingers. Confirm the tool fit, material stiffness, wiring bends, and the full removal sequence on the first built unit. Maintain the removable panel paths when integrating cheek accessories.

## Repeating the checks

Use Python 3.10 or newer with NumPy, SciPy, build123d and a C++17 compiler. Run from this revision folder using the unpacked assembly and its matching review data. The checks run without Fusion.

- `python source/sweeps.py` compiles the continuous sweep test and writes the service paths. A blocked screw or case path fails the run.
- `python source/check_mount_motion.py` compares the revised supports against the sampled mechanism poses. The harness flex study handles cables separately.
- `python source/confirm.py` rechecks solid contact at each boss. The test uses the corresponding actuator from the assembly when the original design library is absent.
- `python source/verify_export.py` verifies the assembled STEP, signed labels, changed part solids and joint closure. The build scripts for regenerating the revision from scratch additionally require the original `vera-full-servo-face` working directory alongside this one.
