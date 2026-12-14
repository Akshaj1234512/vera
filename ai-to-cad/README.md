# Speech to VERA CAD

This six-second example maps NVIDIA Audio2Face-3D v3 speech predictions onto the 13 controls of the serviceable hero head at CAD revision 886e589. It uses the team's landmark pipeline at bd44a1e, Claire with neutral conditioning and seed 0. No FacePlex weights, Audio2Emotion or added blinks are used.

**[Watch the six-second comparison with audio](demos/comparison.mp4)**

The left panel shows the team's MuJoCo simulation. The right panel shows the same speech mapped to VERA's 13 CAD controls with a fixed neck and approximate skin motion. Both panels are simulations.

## Predict on Linux

Use a checkout on the data disk. Run from ai-to-cad with Python 3.10 at /usr/bin/python3, uv, Git, FFmpeg, Mesa software EGL and a readable Audio2Face-3D-v3.0 model directory including the Claire assets. Obtain the weights separately under NVIDIA's terms. The script stages the pinned Git sources, environment and caches in work/. It uses CPU only. A shallow checkout needs access to origin for the speech revision.

    ./predict.sh /path/to/Audio2Face-3D-v3.0

The input is the first six seconds of data/personaplex/assistant.wav at the speech revision, converted to mono 16 kHz. Keep test.wav and outputs/ together. For a separate rendering machine, copy these into its ai-to-cad directory. The landmark NPZ contains the 27 targets, simulated measurements and 52 blendshape weights.

## Render locally

From ai-to-cad with Python 3.10+, NumPy, opencv-python-headless, FFmpeg with libx264 and a C++17 compiler, build the rasterizer and run the preview.

    c++ -std=c++17 -O3 -shared -fPIC raster.cpp -o raster.dylib
    OPENBLAS_NUM_THREADS=1 python3 preview.py

On macOS use clang++ -std=c++17 -O3 -dynamiclib raster.cpp -o raster.dylib. Keep the filename on Linux too. The script overwrites cad-motion.csv and comparison.mp4. The CSV contains 60 Hz output joint positions in degrees and millimetres. The 30 fps video shows simulated MuJoCo dynamics on the left and direct CAD targets on the right. Their timing can differ.

## Interpretation and limits

Uses the serviceable CAD review mesh, mechanisms.json and source/poses.py. The 60 Hz CSV has joint outputs in degrees and mm, not electrical servo commands. The preview samples every second frame. The neck is fixed. Gaze uses the rig angles with pitch sign reversed. Mirrored brow rotation uses outer raise minus brow down. Blink uses the bilateral blink weights. Jaw uses positive jawOpen minus mouthClose. Corners can only lift. Lip protrusion blends pucker and funnel with separate roll attenuation. These coefficients are provisional. Local Gaussian displacements approximate skin near the bond lands. Internal hardware is selectively hidden. This is a simplified studio preview, not a Fusion render or validated skin simulation.

All 360 poses were evaluated for joint limits and finite transforms. Jaw peak 10.92 degrees, peak sampled speed 198.85 degrees/s. No speed limiting, hardware tests, collision sweep, load analysis, skin calibration or phoneme alignment validation. Do not stream the CSV to hardware.
