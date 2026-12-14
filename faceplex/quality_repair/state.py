"""Validation-calibrated offline speaker-state inference from separate audio tracks.

Phase 10B uses prerecorded stereo roles. In this experiment, independent audio
activity estimates *who is currently speaking*; the learned classifier still
owns the semantic nod/shake/tilt decision. Six frames of lookahead are used,
so this helper is not a Phase 11 causal streaming implementation.
"""

import numpy as np
from scipy.ndimage import maximum_filter1d


RATE = 16000
FPS = 25
FLOOR = .002
PEER_RATIO = .75
RADIUS = 6


def speaking_frames(stereo, *, role=0, floor=FLOOR, peer_ratio=PEER_RATIO, radius=RADIUS):
    """Return a boolean 25 FPS speech-turn mask from synchronized 16 kHz mono roles.

    The short symmetric expansion bridges ordinary pauses within a turn and
    begins at most ``radius * 40`` ms early. No transcript or test labels are
    read. A 2-channel input with the designated role is mandatory.
    """
    data = np.asarray(stereo, dtype=np.float32)
    if data.ndim != 2 or data.shape[0] != 2 or data.shape[1] < RATE // FPS:
        raise ValueError("Expected two nonempty synchronized 16 kHz tracks")
    if not np.isfinite(data).all() or role not in (0, 1):
        raise ValueError("Invalid stereo audio or role")
    if data.shape[1] % (RATE // FPS):
        raise ValueError("Audio must align to the 25 FPS motion clock")
    if floor < 0 or peer_ratio < 0 or not 0 <= radius <= 25:
        raise ValueError("Nonnegative detector thresholds and radius<=25 required")
    rms = np.sqrt((data.reshape(2, -1, RATE // FPS).astype(np.float64)**2).mean(-1))
    active = (rms[role] > floor) & (rms[role] > peer_ratio * rms[1-role])
    if radius:
        active = maximum_filter1d(active.astype(np.uint8), size=2 * radius + 1, mode="constant").astype(bool)
    return active


def repair_router_state(ticks, stereo, role=0, **params):
    """Preserve the original semantic events and phases; replace only speaking state.

    Every tick has two 25 FPS frames. A pair is active when either frame is
    in an observed speaking turn, preserving events and the original time grid.
    """
    ticks = np.asarray(ticks)
    state = speaking_frames(stereo, role=role, **params)
    if ticks.ndim != 2 or ticks.shape[1] != 3 or len(ticks) * 2 != len(state):
        raise ValueError("Router ticks must have shape [frames/2,3]")
    result = ticks.copy()
    result[:, 1] = state.reshape(-1, 2).any(-1).astype(np.int64)
    return result
