"""Timestamp-preserving causal PCM resampling for recorded speech input."""
from math import gcd

import numpy as np

CAUSAL_RESAMPLER = 'causal-fir-kaiser-v1'
UPSTREAM_RESAMPLER = 'personaplex-sphn-offline'


def causal_resample(pcm, source_rate, target_rate):
    if source_rate == target_rate or not pcm.shape[-1]:
        return pcm
    from scipy.signal import firwin, upfirdn

    common = gcd(source_rate, target_rate)
    up, down = target_rate // common, source_rate // common
    largest = max(up, down)
    # Keep the FIR's group delay. Advancing this signal would use future samples.
    taps = (up * firwin(20 * largest + 1, 1 / largest, window=('kaiser', 5))).astype(np.float32)
    samples = (pcm.shape[-1] * up + down - 1) // down
    return upfirdn(taps, pcm, up=up, down=down, axis=-1)[..., :samples]


def load_causal_audio(path, target_rate):
    import sphn

    pcm, source_rate = sphn.read(str(path))
    return causal_resample(pcm, source_rate, target_rate)
