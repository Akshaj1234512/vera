"""Bounded media slots for handing playback data to the device callback."""
from threading import Lock

import numpy as np

ROBOT_RMS_GATE = 0.003
PCM_ARTICULATION = 'robot-pcm-jaw-lips-v1'


def robot_audio_rms(blocks):
    return np.sqrt(np.mean(blocks ** 2, axis=-1))


class PlaybackSlots:
    def __init__(self, capacity, empty=None):
        self.capacity, self.empty = capacity, empty
        self.queue = {}
        self.lock = Lock()
        self.epoch = 0
        self.last_tick = -1
        self.rejections = dict.fromkeys(('epoch', 'late', 'capacity'), 0)

    def invalidate_before(self, epoch):
        with self.lock:
            if epoch > self.epoch:
                self.epoch = epoch
                self.queue.clear()

    def publish(self, tick, value, epoch):
        with self.lock:
            if epoch != self.epoch:
                self.rejections['epoch'] += 1
                return False
            if tick <= self.last_tick:
                self.rejections['late'] += 1
                return False
            if len(self.queue) >= self.capacity:
                self.rejections['capacity'] += 1
                return False
            self.queue[tick] = value
            return True

    def rejection_counts(self):
        with self.lock:
            return self.rejections.copy()

    def take(self, tick, cancel):
        with self.lock:
            self.last_tick = tick
            if cancel:
                self.epoch += 1
                self.queue.clear()
            return self.queue.pop(tick, self.empty)
