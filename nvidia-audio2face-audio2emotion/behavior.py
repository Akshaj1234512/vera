"""Behaviors Audio2Face-3D v3.0 does not produce, added so the rig can be evaluated in conversation.

Measured in this folder (results/capabilities.json): A2F-3D outputs no head motion, no blinks (0
blinks over 82 corpus runs) and nothing when its input is silent, so listening, nodding and idle
motion must come from elsewhere. These are deliberately simple, transparent rules, not models:

* prosody_head    neck yaw / pitch / roll: Ornstein-Uhlenbeck drift plus nods triggered by
                  loudness onsets while speaking, scaled to the head-motion standard deviations
                  measured on the Seamless test speakers (cache/human_head_stats.json).
* add_blinks      Poisson blinks (17/min, conversational literature value; refractory 1.5 s).
* listening_nods  backchannel nods when the partner pauses after >= 1.2 s of speech, the classic
                  backchannel opportunity; uses VERA's own 20 Hz audio front end (speech_ai.audio).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speech_ai.audio import FRAME_S, track_features  # noqa: E402

from rig import CHANNELS, HIGH, LOW, channel

HERE = Path(__file__).resolve().parent
# Seamless naturalistic-test speakers, adaptive voice activity (cache/human_head_stats.json).
# Gains tuned once so the output's std / speed match HUMAN_STD_DEG (results/head_motion.json).
DRIFT_GAIN, NOD_GAIN = 1.0, 0.4
HUMAN_STD_DEG = {"speak": np.array([5.40, 4.67, 4.04]), "listen": np.array([3.77, 3.80, 3.38])}


def activity(samples: np.ndarray, rate: int = 16000) -> tuple[np.ndarray, np.ndarray]:
    """20 Hz (dB, active) with an adaptive threshold (noise floor + 15 dB) and 0.5 s gap bridging."""
    frames = max(1, int(len(samples) / rate / FRAME_S))
    db = track_features(samples, rate, frames, -200.0)[:, 0]
    threshold = max(np.percentile(db, 20) + 15, -60.0)
    active = db >= threshold
    return db, np.convolve(active.astype(float), np.ones(10), "same") > 0  # bridge gaps < 0.5 s


def _to_fps(x: np.ndarray, fps: float, n: int) -> np.ndarray:
    t = np.arange(n) / fps
    return np.interp(t, np.arange(len(x)) * FRAME_S, x)


def _ou(n: int, fps: float, tau: float, rng) -> np.ndarray:
    a = np.exp(-1 / (fps * tau))
    x = np.zeros(n)
    noise = rng.standard_normal(n) * np.sqrt(1 - a * a)
    for t in range(1, n):
        x[t] = a * x[t - 1] + noise[t]
    return x


def nod_kernel(fps: float, depth_deg: float = 1.0, duration: float = 0.5) -> np.ndarray:
    t = np.arange(int(duration * fps)) / fps
    return -depth_deg * np.sin(np.pi * t / duration) ** 2  # down and back up


def prosody_head(samples: np.ndarray, fps: float, n: int, seed: int = 0, amplitude: float = 1.0) -> np.ndarray:
    """[n, 3] neck (yaw, pitch, roll) radians; + yaw = turn left, + pitch = look up (rig convention)."""
    rng = np.random.default_rng(seed)
    db, active = activity(samples)
    speak = _to_fps(active.astype(float), fps, n) > 0.5
    loud = _to_fps(np.convolve(db, np.ones(3) / 3, "same"), fps, n)
    onset = np.clip(np.gradient(loud) * fps, 0, None) * speak  # dB/s rises while speaking
    triggers = np.zeros(n)
    refractory = int(1.2 * fps)
    last = -refractory
    thresh = np.percentile(onset[speak], 90) if speak.any() else np.inf
    for t in range(n):
        if onset[t] > thresh and t - last >= refractory:
            triggers[t], last = 1.0, t
    nods = np.convolve(triggers, nod_kernel(fps), "full")[:n]
    drift = np.column_stack([_ou(n, fps, tau, rng) for tau in (5.5, 3.0, 4.0)])
    out = np.zeros((n, 3))
    state_std = np.where(speak[:, None], HUMAN_STD_DEG["speak"], HUMAN_STD_DEG["listen"])
    out[:] = drift * state_std * DRIFT_GAIN
    out[:, 1] += nods * NOD_GAIN * HUMAN_STD_DEG["speak"][1]
    smooth = np.ones(int(0.15 * fps)) / int(0.15 * fps)
    out = np.column_stack([np.convolve(out[:, k], smooth, "same") for k in range(3)])
    rad = np.radians(out * amplitude)
    return np.clip(rad, LOW[:3], HIGH[:3])


def add_blinks(q: np.ndarray, fps: float, rate_per_min: float = 17.0, seed: int = 0) -> np.ndarray:
    """Superimpose blinks on both eyelid channels (close 80 ms, hold 40 ms, open 150 ms)."""
    rng = np.random.default_rng(seed + 101)
    q = q.copy()
    shape = np.concatenate([np.linspace(0, 1, int(0.08 * fps)), np.ones(max(1, int(0.04 * fps))),
                            np.linspace(1, 0, int(0.15 * fps))])
    t, n = 0.0, len(q)
    while True:
        t += 1.5 + rng.exponential(max(60.0 / rate_per_min - 1.5, 0.1))
        start = int(t * fps)
        if start >= n:
            break
        seg = shape[:n - start]
        for name in ("left_eyelid_close", "right_eyelid_close"):
            c = channel(name)
            q[start:start + len(seg), c] = np.minimum(q[start:start + len(seg), c], LOW[c] * seg + q[start:start + len(seg), c] * (1 - seg))
    return q


def listening_nods(partner: np.ndarray, fps: float, n: int, min_turn_s: float = 1.2, pause_s: float = 0.25,
                   delay_s: float = 0.2, depth_deg: float = 4.0, seed: int = 0) -> tuple[np.ndarray, list]:
    """Neck-pitch offsets [n] (rad) with a nod after each backchannel opportunity in the partner's speech."""
    rng = np.random.default_rng(seed + 7)
    _, active = activity(partner)
    times, run, silent = [], 0.0, 0.0
    for k, a in enumerate(active):
        if a:
            run, silent = (run + FRAME_S if silent < pause_s else FRAME_S), 0.0
        else:
            silent += FRAME_S
            if run >= min_turn_s and abs(silent - pause_s) < FRAME_S / 2:
                times.append(k * FRAME_S + delay_s)
                run = 0.0
    out = np.zeros(n)
    for t0 in times:
        start = int(t0 * fps)
        k = nod_kernel(fps, depth_deg * rng.uniform(0.7, 1.2), 0.6)
        out[start:start + len(k)] += k[:max(0, n - start)]
    return np.radians(out), times


def gate_own_voice(own: np.ndarray, partner: np.ndarray, margin_db: float = 6.0, rate: int = 16000) -> np.ndarray:
    """Silence the robot-channel audio wherever the partner dominates it (bleed), 30 ms fades.

    A2F lip-syncs any speech at any level (results/robustness.json: -12 dB partner bleed moves the
    jaw as much as the robot's own voice), so on a two-channel recording only frames where the
    own channel is at least ``margin_db`` louder than the partner channel are passed through.
    In a robot that speaks with TTS, feed A2F the TTS signal and this is unnecessary.
    """
    n = min(len(own), len(partner))
    db_own, act_own = activity(own[:n], rate)
    db_par, _ = activity(partner[:n], rate)
    keep = act_own & (db_own >= db_par + margin_db)
    gain = np.repeat(keep.astype(float), int(FRAME_S * rate))[:n]
    gain = np.pad(gain, (0, n - len(gain)))
    fade = int(0.03 * rate)
    gain = np.convolve(gain, np.ones(fade) / fade, "same")
    out = own.copy()
    out[:n] *= gain
    return out.astype(np.float32)
