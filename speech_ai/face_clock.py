"""Session-clock face commands in Samhita actuator order, radians and metres."""
from dataclasses import dataclass
import math

import numpy as np

from .embodiment import CHANNELS, GROUPS, PROFILES, SIM_LIMITS

PLAYBACK_ARTICULATORS = np.array([CHANNELS.index(name) for name in (*GROUPS['jaw'], *GROUPS['mouth'])
                                 if name not in ('mouth_left_corner', 'mouth_right_corner')])


@dataclass(frozen=True)
class FaceTarget:
    source_s: float
    arrival_s: float
    q: np.ndarray
    valid: bool = True


class FaceSink:
    """Zero-order hold of arrived motion, finite limits and slew-to-neutral on staleness.

    Clock times are seconds from session start. Source time describes the observed
    motion or scheduled presentation, and arrival is the time the target became
    available. A target is usable only after both timestamps have passed.
    """

    def __init__(self, profile='full', max_age_s=0.15, neutral=None, gaze=None):
        if not math.isfinite(max_age_s) or max_age_s <= 0:
            raise ValueError('max_age_s must be positive and finite')
        self.max_age_s = max_age_s
        self.gaze = gaze
        self.low, self.high, self.speed = SIM_LIMITS[:, 1:].astype(float).T
        self.neutral = np.zeros(len(CHANNELS)) if neutral is None else np.asarray(neutral, dtype=float).copy()
        if (self.neutral.shape != self.low.shape or not np.isfinite(self.neutral).all()
                or np.any(self.neutral < self.low) or np.any(self.neutral > self.high)):
            raise ValueError('Neutral must be a finite, in-range actuator vector')
        for name in PROFILES[profile]:
            i = CHANNELS.index(name)
            self.low[i] = self.high[i] = self.neutral[i]
        self.reset()

    def reset(self):
        self.q = self.neutral.copy()
        self.target = None
        self.time_s = None
        if self.gaze is not None:
            self.gaze.reset()

    def invalidate(self):
        self.target = None

    def step(self, tick_s, sample=None, *, max_step_s=None, direction=None, articulation_active=True):
        if not math.isfinite(tick_s) or tick_s < 0 or (self.time_s is not None and tick_s <= self.time_s):
            raise ValueError('Control ticks must be finite and strictly increasing')
        if max_step_s is not None and (not math.isfinite(max_step_s) or max_step_s <= 0):
            raise ValueError('Maximum control interval must be positive and finite')
        if sample is not None and all(math.isfinite(x) and 0 <= x <= tick_s + 1e-9
                                      for x in (sample.source_s, sample.arrival_s)):
            if self.target is None or sample.source_s >= self.target.source_s:
                q = np.asarray(sample.q, dtype=float)
                valid = sample.valid and q.shape == self.q.shape and bool(np.isfinite(q).all())
                self.target = FaceTarget(sample.source_s, sample.arrival_s, q.copy(), valid)
        fresh = self.target is not None and self.target.valid and tick_s - self.target.source_s <= self.max_age_s
        goal = self.target.q if fresh else self.neutral
        if fresh and not articulation_active:
            goal = goal.copy()
            goal[PLAYBACK_ARTICULATORS] = self.neutral[PLAYBACK_ARTICULATORS]
        dt = tick_s - self.time_s if self.time_s is not None else 0.0
        if max_step_s is not None:
            dt = min(dt, max_step_s)
        dt = min(dt, self.max_age_s)
        limit = self.speed * dt
        if self.gaze is not None:
            goal = self.gaze.mix(tick_s, direction, goal, self.q, self.neutral, self.low, self.high, limit, dt)
        self.q += np.clip(np.clip(goal, self.low, self.high) - self.q, -limit, limit)
        self.time_s = tick_s
        return self.q.copy(), bool(fresh)
