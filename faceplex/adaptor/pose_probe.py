"""Build a scripted sign and axis probe for the head/gaze adaptor."""

import argparse
from pathlib import Path

import numpy as np

from ..simulator.motion import load_head
from .pose_preview import FPS, pose_targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="output actuator trajectory NPZ")
    args = parser.parse_args()
    phase = np.arange(2 * FPS) / (2 * FPS)
    envelope = np.sin(2 * np.pi * phase) * np.sin(np.pi * phase) ** 2
    cues = ((.28, 0, 0, 0, 0, 0, 0), (0, .45, 0, 0, 0, 0, 0), (0, 0, .28, 0, 0, 0, 0),
            (0, 0, 0, .30, .20, 0, 0), (0, 0, 0, 0, 0, -.20, .30),
            (.22, .26, -.19, .24, -.18, .16, -.23))
    frames = np.zeros((len(cues), len(phase), 108))
    frames[:, :, [100, 101, 102, 104, 105, 106, 107]] = np.asarray(cues)[:, None, :] * envelope[None, :, None]
    head = load_head()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, actuators=head.names, targets=pose_targets(frames.reshape(-1, 108), head), fps=FPS)


if __name__ == "__main__":
    main()
