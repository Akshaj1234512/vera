# VERA mouth-drive retrofit assessment

All 15 channels are commanded on the same hero-face model. The mouth has five independent inputs: jaw angle, upper-lip rocker stroke, left corner lift, right corner lift and lower-lip projection. The other ten are neck yaw and pitch and four controls on each side of the face (eye yaw, eye pitch, blink and brow). The neck uses the existing neck travel as a kinematic preview at the head interface. The three smaller heads in the four-head edition isolate the eyes, brows and mouth, left to right. The two VERA Fusion source assemblies remain the reference designs for the head and mouth bench. The linked STEP is a local, 38-solid fit study for the proposed retrofit.

## What fits

| Drive | Proposed connection | Evidence from reimported CAD |
| --- | --- | --- |
| Left corner | A chassis-mounted guided actuator lifts a magnetic shoe with bonding lands on both lip edges. The fixed corner anchor is removed. | At 0, 1.5 and 3 mm lift, the shoe stays at least 2.48 mm from the upper dental insert. |
| Right corner | A separate actuator and magnetic shoe use the same two-land connection. The two sides can lift different amounts while the opening tapers at each end. | The right shoe has the same 2.48 mm minimum sampled upper dental clearance. Both shoes have at least 3.79 mm to their respective relieved outer cheek plates. |
| Lower lip center | A cartridge rides on the jaw 10.5 mm below its V10 axis. A guided rod and offset link carry 0–2.2 mm of forward stroke back up to the central lip land. The jaw carries the lower tooth row independently of that stroke. | The moving shoe stays at least 3.79 mm from the upper dental insert and 3.91 mm from the lower insert across the sampled jaw and projection travel. |

The original V10 motor positions cannot be copied directly. In the neutral assembly, each legacy corner shoe overlaps its fixed bench anchor by 32.0 mm³. The old lower-lip cartridge overlaps the oral screen by 24.6 mm³ and its rod overlaps the lower dental insert by 0.81 mm³.

## Scope and limits of the checks

- The retrofit STEP reimport contains 38 valid positive-volume solids. Across 612 selected rigid pair/pose checks, no overlap exceeded 0.011 mm³. The sweep samples endpoints and intermediate positions. It does not certify continuous clearance, tolerances or wiring.
- At full jaw travel the closest sampled lower-saddle-to-rear-baffle clearance is 0.206 mm. The lower saddle also approaches the upper oral screen within 0.413 mm. Increase the baffle allowance for shaft play, print tolerances and deflection before a full-head build.
- Compared separately with the original V10 internal chassis, each stationary corner cartridge intersects its existing seat by 4.35 mm³; the fixed oral screen intersects the frame by 11.64 mm³. These contacts require reworking the seats and screen or adjacent frame. The moving lower drive cleared the original chassis at the tested poses. The bench provides guide supports; transferring those reactions into the installed head, motor retention, wiring, access and strength still need design checks.
- The prescribed casting surfaces and sealing beads cleared the modeled teeth and their supports through all 174 distinct mouth poses in the film and 32 combinations of the five mouth endpoints. The corner sealing-land endpoints remained coincident in the model. At sampled neutral shoe-contact vertices, relative skin/rigid-shoe displacement reached 0.14 mm through the performance.
- Actual elastic response is unmeasured. On sampled tessellation edges initially 0.5–4 mm long, the most stretched lower-lip edge reached 1.88 times its neutral length in the film and 2.12 times at a combined limit. The most compressed upper-lip edge reached 0.36 times its initial length. These are geometric demands imposed by the animation, not silicone stress, fatigue life or force predictions.

## Physical decision

Prototype both corner carriages and the lower cartridge on the mouth bench before committing to a full-head installation. Cycle unilateral and bilateral corner lift at closed and open jaw, then add lower-lip projection. Measure the rod force and magnetic release force, film the mouth-end taper and check that the lower lip reseals without wrinkling or peeling off its shoe. Use those measurements to select the facial actuators and set command limits.

The movie runs at 24 frames/s. At 3.88 seconds, all 15 channels are displaced from neutral in one rendered pose. Asymmetric corner motion is visible early in the clip, and lower-lip projection is pronounced around 1.7 and 6.8 seconds.
