"""Degenerate sine-wave teacher: plumbing verification only, not real motion.

Zeros on every channel except jaw, which follows a pure sinusoid regardless
of what either speaker is doing. If the pipeline accepts this file and the
replay renders it, every contract assumption (keys, channel order, clock,
normalization) is proven before any learned model is involved.
"""

import json
from pathlib import Path

import numpy as np

from speech_ai.audio import extract, load_tracks
from speech_ai.gr_model import CHANNELS

JAW = CHANNELS.index("jaw")
ORIGIN = "open_teacher_sine_plumbing_check_not_real_motion"


def write_teacher(partner: Path, agent: Path | None, stereo: bool, out: Path,
                  freq_hz: float = 4.0, amplitude: float = 0.5) -> dict:
    """Write a teacher NPZ whose jaw oscillates at freq_hz; everything else is zero."""
    audio = extract(*load_tracks(partner, agent, stereo))
    time_s = audio.time_s
    phase = 2 * np.pi * freq_hz * time_s
    human = np.zeros((len(time_s), len(CHANNELS)), dtype=np.float32)
    human[:, JAW] = (0.5 + amplitude * np.sin(phase)).astype(np.float32)
    human = np.clip(human, -1, 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, time_s=time_s, channels=np.array(CHANNELS), human=human,
                        human_valid=np.ones(len(time_s)), source=np.array(ORIGIN))
    report = {"origin": ORIGIN, "frames": len(time_s), "freq_hz": freq_hz,
              "jaw_minmax": [float(human[:, JAW].min()), float(human[:, JAW].max())],
              "nonzero_channels": ["jaw"]}
    out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    return report
