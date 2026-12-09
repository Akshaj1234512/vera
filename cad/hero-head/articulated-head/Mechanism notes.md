# VERA articulated face prototype

The assembly adds 13 facial inputs to the v15 head. Dimensions are in millimetres. Left and right are the head's own sides. The neutral STEP contains 349 solids. The Fusion prototype uses externally referenced components and a closed four-bar at the jaw. The two neck axes belong to the separate neck design.

| Output | Travel | Mechanical connection |
|---|---|---|
| Jaw | 0 to 18° | The rotary cartridge drives a keyed crank. A 25 mm coupler turns the jaw lever and the cradle bonded behind the chin. |
| Horizontal gaze, each eye | −15 to +15° | The yaw spindle turns a carriage that also carries the pitch actuator. |
| Vertical gaze, each eye | −11 to +11° | A fork inside the hollow white globe moves the iris, pupil and corneal cover together. |
| Blink, each eye | 0 to 52° | A concentric curved shutter rotates behind the fixed sculpted lids. Its pivot stays on the chassis as gaze changes. |
| Brow, each side | −4 to +4° | A recessed rotary cartridge and pivot adapter turn the metal brow insert about its existing journal. |
| Mouth corner lift, each side | 0 to 3 mm | A guided plunger carries a concealed magnet that couples to the steel armature on the bonded skin shoe. |
| Upper lip projection | 0 to 2.4 mm | A linear pushrod drives a central bond land. A pair of higher fixed lands supports the midface. |
| Lower lip projection | 0 to 2.2 mm | The actuator rides on the jaw cradle, allowing the lower lip to project while the chin opens. |

The folded oral liner pays out behind the lips as the jaw opens. The demo prescribes deformation around the lip attachment points and movement of the fold. It does not calculate elastomer stiffness, contact, magnetic retention or motor torque. The anatomical mouth interior currently ends at the liner.

## What was checked

The geometry checks use reimported STEP solids. The jaw shell was tested against 12 neighboring exterior parts at 3° increments. Both shutters were tested against their local rims and optical stacks at 0°, 7°, 16°, 26°, 39° and 52°. Each eye drive was checked at neutral and at the four combinations of maximum horizontal and vertical gaze. The four-bar was checked against the internal chassis and nearby drives at 0°, 6°, 12° and 18°. The geometric interference reporting threshold was 0.01 mm³ for the tested body pairs.

The movie runs for 33.5 seconds at 24 frames per second. The first section commands one channel at a time. The speaking performance starts at 23.25 seconds. The whole-head frames follow posed CAD geometry and reuse lighting from registered studio renders. A profile camera shows the two central lip strokes. The editable Blender scene contains all 804 poses at full temporal resolution.

## Physical build status

The facial rotary and linear cartridges are packaging envelopes. Selecting motors and designing their final spline, anti-rotation, wiring and retention details still requires the measured loads and component drawings. The neck simulation provides no measured torque for these facial drives. Casting the lip region and testing force versus displacement, jaw friction and corner release force are still outstanding. Sampled collision checks cover selected installed neighbors. A physical prototype and loaded endurance test remain necessary for fabrication sign-off.
