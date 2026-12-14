"""Bounded offline smoothing for independently generated head/gaze tracks.

This symmetric filter is only for prerecorded, offline Phase 10B review.
It reads adjacent frames, so it is not a causal streaming implementation.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d


HEAD = slice(100, 103)
GAZE = slice(104, 108)


def stabilize_pose(motion, *, sigma_frames=.8):
    """Reduce 25 Hz frame-to-frame pose jitter without editing oral channels.

    The Gaussian kernel has unity gain at DC and preserves neutral pose. The
    .8-frame default, selected from real validation clips, attenuates
    high-frequency noise while limiting loss of gesture amplitude. Original
    FLAME tracks are never mutated.
    """
    motion = np.asarray(motion)
    if motion.ndim != 2 or motion.shape[1] != 108 or not len(motion):
        raise ValueError("Expected a nonempty [frames,108] FLAME motion")
    if not np.isfinite(motion).all() or not np.isfinite(sigma_frames) or sigma_frames < 0:
        raise ValueError("Expected finite motion and nonnegative smoothing")
    result = motion.copy()
    if sigma_frames == 0 or len(motion) < 3:
        return result
    for channels in (HEAD, GAZE):
        result[:, channels] = gaussian_filter1d(
            motion[:, channels], sigma=sigma_frames, axis=0, mode="reflect", truncate=3
        )
    return result
