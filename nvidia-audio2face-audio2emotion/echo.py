"""Optional partner-channel echo correction from a calibrated, fixed impulse response."""
from collections import deque
import json
import math

import numpy as np


class PlaybackEcho:
    """Use timestamped playback PCM and a short fixed filter. Preserve raw input on gaps."""

    def __init__(self, path, rate, hop):
        spec = json.loads(path.read_text())
        delays_and_gains = spec['echo_taps']
        if spec['sample_rate'] != rate or not 1 <= len(delays_and_gains) <= 16:
            raise ValueError('Echo calibration needs the input sample rate and up to 16 taps')
        taps = tuple((row['delay_samples'], float(row['gain'])) for row in delays_and_gains)
        if any(type(delay) is not int or not 0 < delay <= rate // 2 or not math.isfinite(gain) for delay, gain in taps):
            raise ValueError('Echo calibration needs finite gains and positive delays up to 500 ms')
        if sum(abs(gain) for _, gain in taps) > 2:
            raise ValueError('Echo calibration gain is out of range')
        self.rate, self.hop, self.taps = rate, hop, taps
        # Include 250 ms for callback and device I/O latency beyond the longest calibrated tap.
        capacity = math.ceil((max(delay for delay, _ in taps) + rate / 4) / hop) + 3
        self.history = deque(maxlen=capacity)
        self.stats = {'corrected_blocks': 0, 'missing_reference_blocks': 0, 'energy_rejected_blocks': 0}

    def record(self, start_s, pcm):
        if pcm.shape != (self.hop,) or not np.isfinite(pcm).all() or not math.isfinite(start_s):
            raise ValueError('Echo reference requires timestamped playback blocks')
        first = round(start_s * self.rate)
        if self.history and first <= self.history[-1][0]:
            self.history.clear()
        self.history.append((first, pcm.copy()))

    def remove(self, mic, start_s):
        if mic.shape != (self.hop,) or not math.isfinite(start_s) or not np.isfinite(mic).all():
            return mic
        if np.any(np.abs(mic) >= 1):
            return mic
        first = round(start_s * self.rate)
        prediction = np.zeros(self.hop, np.float32)
        for delay, gain in self.taps:
            source = first - delay
            ref = np.zeros(self.hop, np.float32)
            covered = np.zeros(self.hop, bool)
            for offset, block in self.history:
                lo, hi = max(offset, source), min(offset + self.hop, source + self.hop)
                if lo < hi:
                    ref[lo - source:hi - source] = block[lo - offset:hi - offset]
                    covered[lo - source:hi - source] = True
            if not covered.all():
                self.stats['missing_reference_blocks'] += 1
                return mic
            prediction += gain * ref
        if not np.any(prediction):
            return mic
        residual = mic - prediction
        if np.dot(residual, residual) >= np.dot(mic, mic):
            self.stats['energy_rejected_blocks'] += 1
            return mic
        self.stats['corrected_blocks'] += 1
        return np.clip(residual, -1, 1)
