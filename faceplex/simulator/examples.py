"""Save short, reusable trajectories from the Kian rig's existing choreography."""

import argparse
from math import ceil
from pathlib import Path

import numpy as np

from .demo import build_demo
from .motion import load_head


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="directory for generated NPZ motion files")
    args = parser.parse_args()
    head = load_head()
    demo = build_demo(head.names)
    labels = {name: start for start, name in demo.labels}
    fps = 50
    cuts = (
        ("head-and-jaw", 0, labels["synchronized blinking"]),
        ("eyes-and-brows", labels["synchronized blinking"], labels["head tilt (roll)"]),
        ("expressions-and-combined", labels["head tilt (roll)"], demo.duration),
        ("jaw-timing", labels["jaw open / close"], labels["synchronized blinking"]),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    for name, start, end in cuts:
        frame_count = ceil((end - start) * fps)
        frames = (demo.sample(start + i / fps) for i in range(frame_count))
        values = np.asarray([[frame[actuator] for actuator in head.names] for frame in frames])
        np.savez(args.output / f"{name}.npz", actuators=head.names, targets=values, fps=fps)
        if name == "jaw-timing":
            values[:, head.act_id["jaw"]] *= 0.5
            np.savez(args.output / "jaw-timing-half.npz", actuators=head.names, targets=values, fps=fps)


if __name__ == "__main__":
    main()
