"""Split policy: fast speech articulators stream, G plans only the slow social channels.

Rishabh's EXPERIMENTS.md found G much flatter than the retarget it imitates (jaw 1.6 deg vs
13.6 deg, lids 2.7 vs 11.9 mm in the demo window) because a squared-error forecast of the next
500 ms regresses to the mean, worst for speech articulators. His suggested next step: let the
fast articulators follow the streaming retarget at frame rate and let G plan only the slower
social channels. This module implements that split on top of his code, which is imported
unchanged from $RISHABH_CODE (root of a `rishabh-gr-model` checkout).

All tensors are in G's normalized units (each channel divided by embodiment.SCALE).
"""

import os
import sys

import torch

if not os.environ.get("RISHABH_CODE"):
    sys.exit("Set RISHABH_CODE to the root of a rishabh-gr-model checkout (the folder that contains speech_ai/).")
sys.path.insert(0, os.environ["RISHABH_CODE"])
from speech_ai.embodiment import CHANNELS  # noqa: E402
from speech_ai.gr_model import STEPS, constrain_motion  # noqa: E402

# Speech articulators: they move with each syllable, so a 500 ms forecast can only average them.
FAST = ("jaw_open", "upper_lip_raise", "upper_lip_left", "upper_lip_right",
        "lower_lip_drop", "lower_lip_left", "lower_lip_right", "chin_protrude")
# Everything else is social and slower: neck (nods), gaze, brows, lids, smile corners, cheeks, nose.
SLOW = tuple(c for c in CHANNELS if c not in FAST)
FAST_MASK = torch.tensor([c in FAST for c in CHANNELS], dtype=torch.float32)
# Optional extension: blinks and lid squints are also fast (100-300 ms), and the split G kept
# lids at 6.5 mm against the retarget's 11.4 mm, so they may belong with the streamed channels.
LIDS = ("left_eyelid_close", "right_eyelid_close")


def set_fast(names) -> None:
    """Rebind FAST/SLOW/FAST_MASK (call once, before training or evaluating)."""
    global FAST, SLOW, FAST_MASK
    unknown = set(names) - set(CHANNELS)
    if unknown:
        raise ValueError(f"unknown channels: {sorted(unknown)}")
    FAST = tuple(c for c in CHANNELS if c in set(names))
    SLOW = tuple(c for c in CHANNELS if c not in FAST)
    FAST_MASK = torch.tensor([c in FAST for c in CHANNELS], dtype=torch.float32)


def streaming_fast(retarget_future: torch.Tensor, state: torch.Tensor, limits: torch.Tensor,
                   delay_frames: int = 1) -> torch.Tensor:
    """The fast channels a frame-rate follower would produce during the next chunk.

    ``retarget_future`` [B, 10, 27] is the human's next 500 ms retargeted onto the rig (the
    "retarget" candidate of each trial). A streaming follower sees each human frame only after
    ``delay_frames`` (50 ms each), so step t follows retarget frame t - delay; before the first
    new frame arrives it holds the measured pose. Motion is then slew- and range-limited from
    the measured state exactly like G's output.
    """
    if not 0 <= delay_frames < STEPS:
        raise ValueError("delay_frames must be in [0, 10)")
    held = state[:, :1, :].expand(-1, delay_frames, -1)
    target = torch.cat([held, retarget_future[:, :STEPS - delay_frames]], dim=1)
    return constrain_motion(target, limits, state[:, 0])


def combine(slow_motion: torch.Tensor, fast_motion: torch.Tensor) -> torch.Tensor:
    """Fast channels from the streaming follower, all others from the planner."""
    mask = FAST_MASK.to(slow_motion.device)
    return fast_motion * mask + slow_motion * (1 - mask)


def split_policy(generator, data: dict, delay_frames: int = 1) -> torch.Tensor:
    """Any G (Rishabh's or a slow-only one) plans the chunk; its fast channels are replaced."""
    planned = generator(data["human"], data["context"], data["limits"], data["state"])
    fast = streaming_fast(data["retarget_future"], data["state"], data["limits"], delay_frames)
    return combine(planned, fast)
