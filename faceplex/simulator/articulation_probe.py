"""Generate a hand-timed speech-motion check for one recorded “Oh my gosh.”"""

import argparse
from pathlib import Path
import wave

import numpy as np


SOURCE = Path("data/seamless-motion/vera-face-20261202/V00_S0062_I00000462_P0092/audio-16k.wav")
# The second occurrence in the transcript. Keep room before and after the word timestamps.
START, END = 2.20, 3.40
FPS = 100

# Time relative to the audio crop, jaw in radians, lip slides in millimetres.
# Positive upper/lower lip slides open the mouth. Negative corner slides draw the corners in.
KEYFRAMES = (
    # seconds  jaw    upper  lower  both corners
    (0.000,    0.000,  0.0,   0.0,    0.0),
    (0.065,    0.080,  2.6,   2.9,   -5.8),  # round for “oh”
    (0.145,    0.080,  2.6,   2.9,   -5.8),
    (0.210,   -0.016, -1.7,  -2.8,    0.0),  # close for /m/
    (0.275,   -0.016, -1.7,  -2.8,    0.0),
    (0.315,    0.130,  0.6,   1.4,    1.6),  # open then spread through “my”
    (0.375,    0.055,  0.5,   0.2,    4.5),
    (0.435,    0.145,  1.0,   2.2,    1.0),  # open vowel in “gosh”
    (0.640,    0.160,  1.3,   2.5,    0.4),
    (0.720,    0.072, -0.2,   0.2,   -3.6),  # narrow toward /sh/
    (0.875,    0.052, -0.2,   0.1,   -3.6),
    (0.980,    0.018,  0.0,   0.0,   -0.8),
    (1.065,    0.000,  0.0,   0.0,    0.0),
)


def write_clip(source: Path, output: Path) -> None:
    with wave.open(str(source), "rb") as audio:
        rate = audio.getframerate()
        start, end = round(START * rate), round(END * rate)
        if end > audio.getnframes():
            raise ValueError("The selected recording is too short for the reference phrase")
        audio.setpos(start)
        samples = audio.readframes(end - start)
        params = audio.getparams()
    with wave.open(str(output), "wb") as clip:
        clip.setparams(params)
        clip.writeframes(samples)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="directory for the two trajectories and clipped WAV")
    parser.add_argument("--source", type=Path, default=SOURCE, help="path to the reference recording")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    write_clip(args.source, args.output / "oh-my-gosh.wav")

    frames = np.arange(round((END - START) * FPS)) / FPS
    times, *poses = np.asarray(KEYFRAMES).T
    jaw, upper, lower, corners = (np.interp(frames, times, pose) for pose in poses)
    np.savez(args.output / "jaw-only.npz", actuators=["jaw"], targets=jaw[:, None], fps=FPS)

    actuators = ["jaw", "upper_lip_raise", "lower_lip_drop", "mouth_left_corner", "mouth_right_corner",
                 "upper_lip_left", "upper_lip_right", "lower_lip_left", "lower_lip_right"]
    lips = np.column_stack((upper, lower, corners, corners, 0.55 * upper, 0.55 * upper,
                            0.55 * lower, 0.55 * lower)) / 1000
    np.savez(args.output / "jaw-and-lips.npz", actuators=actuators,
             targets=np.column_stack((jaw, lips)), fps=FPS)


if __name__ == "__main__":
    main()
