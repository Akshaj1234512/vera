"""Causal direction cues in the Samhita rig base frame (forward, left, up)."""

from collections import deque
from dataclasses import dataclass
import json
import math

import numpy as np

from .embodiment import CHANNELS, GROUPS


@dataclass(frozen=True)
class DirectionCue:
    source_s: float
    arrival_s: float
    yaw_rad: float
    pitch_rad: float
    valid: bool = True


class DirectionTrack:
    """Release recorded cues at their arrival, keeping the newest source per tick."""

    def __init__(self, path):
        data = json.loads(path.read_text())
        if data['frame'] != 'samhita_base_forward_left_up' or data['time_unit'] != 'session_seconds':
            raise ValueError('Direction cues must use the Samhita base frame and session clock')
        self.source = data['source']
        cues = [DirectionCue(**row) for row in data['cues']]
        if any(not 0 <= x.source_s <= x.arrival_s or not math.isfinite(x.arrival_s) for x in cues):
            raise ValueError('Expected finite direction source and arrival times')
        self.cues = deque(sorted(cues, key=lambda row: row.arrival_s))

    def arrived(self, tick_s):
        newest = None
        while self.cues and self.cues[0].arrival_s <= tick_s + 1e-9:
            cue = self.cues.popleft()
            if newest is None or cue.source_s >= newest.source_s:
                newest = cue
        return newest


class GazeController:
    """Point both eyes along an arrived base-frame direction, sharing rotation with the neck.

    This optional controller owns the eye and neck channels. It combines with
    the articulation and expression channels in FaceSink for final limits.
    """

    def __init__(self, max_age_s=.20, tau_s=.15):
        if not math.isfinite(max_age_s) or not math.isfinite(tau_s) or min(max_age_s, tau_s) <= 0:
            raise ValueError('Expected positive finite gaze age and time constant')
        self.max_age_s, self.tau_s = max_age_s, tau_s
        self.neck = [CHANNELS.index(joint) for joint in GROUPS['neck']]
        self.eyes = [CHANNELS.index(joint) for joint in GROUPS['eyes']]
        self.reset()

    def reset(self):
        self.cue = None
        self.direction = np.zeros(2)
        self.active = False

    def mix(self, tick_s, cue, goal, prior, neutral, low, high, max_delta, dt):
        if (cue is not None and 0 <= cue.source_s <= cue.arrival_s <= tick_s + 1e-9
                and (self.cue is None or self.cue.source_s < cue.source_s)):
            self.cue = cue
        self.active = bool(self.cue and self.cue.valid and tick_s - self.cue.source_s <= self.max_age_s + 1e-9
                           and abs(self.cue.yaw_rad) < math.pi / 2 and abs(self.cue.pitch_rad) < math.pi / 2)
        angles = (self.cue.yaw_rad, self.cue.pitch_rad) if self.active else (0., 0.)
        alpha = -math.expm1(-dt / self.tau_s)
        self.direction += alpha * (angles - self.direction)
        out = goal.copy()
        neck, eyes = self.neck, self.eyes
        if not self.active:
            channels = neck + eyes
            out[channels] = prior[channels] + alpha * (neutral[channels] - prior[channels])
            return out
        # The profile can fix all eyes or individual neck joints. Let movable
        # eyes take the balance the neck cannot contribute, and vice versa.
        eyes_can_move = (high[eyes] > low[eyes]).reshape(2, 2).any(1)
        neck_share = np.where(eyes_can_move, .45, 1.)
        out[neck] = neutral[neck] + np.r_[self.direction * neck_share, 0.]
        target = np.clip(out[neck], low[neck], high[neck])
        yaw, pitch, roll = prior[neck] + np.clip(target - prior[neck], -max_delta[neck], max_delta[neck])
        dy = self.direction[0] - yaw
        cp = math.cos(self.direction[1])
        x, y, z = cp * math.cos(dy), cp * math.sin(dy), math.sin(self.direction[1])
        x, z = math.cos(pitch) * x + math.sin(pitch) * z, -math.sin(pitch) * x + math.cos(pitch) * z
        y, z = math.cos(roll) * y + math.sin(roll) * z, -math.sin(roll) * y + math.cos(roll) * z
        residual = (math.atan2(y, x), math.atan2(z, math.hypot(x, y)))
        out[eyes] = np.repeat(residual, 2)
        return out
