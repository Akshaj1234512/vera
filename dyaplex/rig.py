"""Decoded DyaPlex agent motion -> Samhita's rig, through the existing speech_ai path.

decoded parts (25 fps) -> denormalize -> SMPL-X assembly [P D.3] ->
  head:  neck(12) x head(15) local rotation -> head_yaw/pitch/roll  (speech_ai.human.head_angles)
  jaw:   6D jaw (joint 22) -> opening angle -> jaw_drop channel
  face:  expression slots -> 16 action-unit channels. With real FLAME this is the ridge map
         fitted by ``gr-fit-map``; with this test's FAU stand-in the slots ARE normalized FAUs,
         so the map is the identity selection below.
  gaze:  DyaPlex has no gaze output -> 0 (eyes stay neutral)
-> teacher.npz (21 human channels) -> speech_ai gr-prepare -> gr-replay --policy projected
   (fixed retarget onto the 27 rig actuators, MuJoCo, video)
"""

from __future__ import annotations

from pathlib import Path
import wave

import numpy as np

from . import config as C
from .data import JAW_MAX_RAD, assemble, denormalize
from .rotations import rotation_6d_to_axis_angle

SOURCE = "dyaplex_tiny_e2e_smoke_untrained_scale_not_a_dyaplex_checkpoint"
SOURCE_TRAINED = "dyaplex_reproduction_checkpoint"


def human_channels(parts: dict[str, np.ndarray], stats: dict) -> tuple[np.ndarray, dict]:
    from speech_ai.human import AUS, HEAD_SCALE_DEG, HUMAN_CHANNELS, SEAMLESS_AUS, _AU_SOURCE, head_angles
    raw = {p: denormalize(parts[p], stats[p]) for p in C.PARTS}
    pose = assemble(raw)
    aa = rotation_6d_to_axis_angle(pose["pose6d"])                       # [T, 55, 3]
    angles = head_angles(aa[:, 1:22])                                    # body_pose rows = joints 1..21
    head = np.clip((angles - np.median(angles, axis=0)) / HEAD_SCALE_DEG, -1, 1)
    jaw_angle = aa[:, C.JAW_JOINT, 0]                                    # opening about x
    jaw = np.clip(jaw_angle / JAW_MAX_RAD, 0, 1)
    expr = pose["expression"]
    aus = np.column_stack([np.clip(expr[:, SEAMLESS_AUS.index(_AU_SOURCE[name])], -1, 1) for name in AUS])
    aus[:, AUS.index("jaw_drop")] = jaw
    human = np.column_stack([head, np.zeros((len(head), 2)), aus]).astype(np.float32)
    assert human.shape[1] == len(HUMAN_CHANNELS)
    return human, {"jaw_angle_rad": jaw_angle, "head_deg": angles}


def head_channels(head: np.ndarray, stats: dict, center_deg=None) -> tuple[np.ndarray, dict]:
    """Head part (neck 12 and head 15 rotations in 6D, then gaze yaw/pitch; normalized, 25 fps) -> the five human
    channels head_yaw/pitch/roll, gaze_yaw/pitch. Head angles follow human_channels: neck x head local rotation,
    centered on ``center_deg`` (default: the clip median) and scaled by HEAD_SCALE_DEG."""
    from speech_ai.human import HEAD_SCALE_DEG, head_angles

    raw = denormalize(head, stats)
    rot = raw[:, :6 * len(C.HEAD_JOINTS)].reshape(len(head), len(C.HEAD_JOINTS), 6)
    gaze = np.clip(raw[:, 6 * len(C.HEAD_JOINTS):], -1, 1)
    body = np.zeros((len(head), 21, 3))
    for i, joint in enumerate(C.HEAD_JOINTS):
        body[:, joint - 1] = rotation_6d_to_axis_angle(rot[:, i])
    angles = head_angles(body)
    center = np.median(angles, axis=0) if center_deg is None else np.asarray(center_deg)
    channels = np.column_stack((np.clip((angles - center) / HEAD_SCALE_DEG, -1, 1), gaze)).astype(np.float32)
    return channels, {"head_deg": angles, "gaze": gaze}


HEAD_SMOOTH_S = 0.15   # neck: the same 150 ms time constant as speech_ai.gaze's direction smoother
GAZE_SMOOTH_S = 0.05   # eyes: about one saccade, so gaze shifts stay quick but code-to-code jitter is removed


def smooth_head(channels: np.ndarray, fps: float = C.MOTION_FPS, head_s: float = HEAD_SMOOTH_S,
                gaze_s: float = GAZE_SMOOTH_S) -> np.ndarray:
    """Causal one-pole low-pass of head_channels' output [T, 5] (head yaw/pitch/roll, gaze yaw/pitch).

    Sampled head codes change from frame to frame, so the decoded neck moved ~2.6x faster than people's (26 vs
    10 deg/s on the frozen suite). A real neck has inertia; the filter keeps the range (~13 deg) and is causal,
    so it can run in a live stream."""
    out = np.array(channels, dtype=np.float32, copy=True)
    alpha = np.array([1 / (1 + head_s * fps)] * 3 + [1 / (1 + gaze_s * fps)] * 2, dtype=np.float32)
    for t in range(1, len(out)):
        out[t] = out[t - 1] + alpha * (out[t] - out[t - 1])
    return out


def observed_head_deg(prepared: Path, fid: str) -> tuple[np.ndarray, np.ndarray]:
    """A participant's recorded head yaw/pitch/roll (degrees, 25 fps) centered on their whole-session posture,
    and the per-frame body validity. ``observed_gaze`` gives the matching gaze channels."""
    from .prepare import load_part, load_valid

    raw = np.load(Path(prepared) / "parts" / "upper" / f"{fid}.npy")[:, list(C.HEAD_COLS)].astype(np.float64)
    raw = np.column_stack((raw, np.zeros((len(raw), C.GAZE_DIM))))
    identity = {"mean": np.zeros(raw.shape[1]), "std": np.ones(raw.shape[1])}
    _, fields = head_channels(raw, identity)
    deg = fields["head_deg"]
    valid = load_valid(Path(prepared), fid)["body"][:len(deg)].astype(bool)
    valid &= np.isfinite(deg).all(1)
    return deg - np.median(deg[valid], axis=0), valid


def observed_gaze(prepared: Path, fid: str) -> tuple[np.ndarray, np.ndarray]:
    """A participant's gaze_yaw/gaze_pitch channels (25 fps, [-1, 1]) and per-frame validity (face tracking)."""
    from .prepare import load_valid

    gaze = np.load(Path(prepared) / "parts" / "gaze" / f"{fid}.npy")
    valid = load_valid(Path(prepared), fid)["face"][:len(gaze)].astype(bool)
    return gaze, valid


def face_human_channels(face: np.ndarray, stats: dict, source: str) -> tuple[np.ndarray, dict]:
    """FAU/jaw only. Gaze and head/neck are neutral in this representation."""
    from .face_data import FAU
    from speech_ai.human import AUS, SEAMLESS_AUS, _AU_SOURCE

    if source != FAU:
        raise ValueError("Face codec representation is not the calibrated FAU proxy")
    raw = denormalize(face, stats)
    jaw_angle = rotation_6d_to_axis_angle(raw[:, :6])[:, 0]
    aus = np.column_stack([np.clip(raw[:, 6 + SEAMLESS_AUS.index(_AU_SOURCE[name])], -1, 1) for name in AUS])
    aus[:, AUS.index("jaw_drop")] = np.clip(jaw_angle / JAW_MAX_RAD, 0, 1)
    return np.column_stack((np.zeros((len(raw), 5)), aus)).astype(np.float32), {"jaw_angle_rad": jaw_angle}


def write_teacher(path: Path, human: np.ndarray, start_s: float = 0.0, source: str = SOURCE,
                  causal_codec: bool = False) -> Path:
    from speech_ai.human import HUMAN_CHANNELS
    times = start_s + np.arange(len(human)) / C.MOTION_FPS + 1e-6
    arrival = start_s + (np.arange(len(human)) // 2 + 1) / C.TOKEN_HZ if causal_codec else times
    np.savez_compressed(path, time_s=times, arrival_s=arrival, channels=np.array(HUMAN_CHANNELS), human=human,
                        human_valid=np.ones(len(human), np.float32), source=np.array(source))
    return path


def crop_wav(src: Path, dst: Path, start_s: float, seconds: float) -> Path:
    with wave.open(str(src), "rb") as r:
        rate, width, channels = r.getframerate(), r.getsampwidth(), r.getnchannels()
        r.setpos(int(start_s * rate))
        data = r.readframes(int(seconds * rate))
    with wave.open(str(dst), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(data)
    return dst


def drive_rig(teacher: Path, partner_wav: Path, agent_wav: Path, out: Path, video: bool = True,
              title: str = "DyaPlex tiny e2e (untrained-scale) -> projected retarget") -> dict:
    """gr-prepare + gr-replay --policy projected --profile full on the MuJoCo rig."""
    from speech_ai.gr_data import prepare_stream
    from speech_ai.gr_runtime import replay
    out.mkdir(parents=True, exist_ok=True)
    stream = out / "stream.npz"
    prepared = prepare_stream(partner_wav, agent_wav, False, teacher, None, stream)
    report = replay(stream, None, None, "full", out, None, "projected",
                    out / "rig.mp4" if video else None, agent_wav if video else None,
                    title, "mujoco")
    return {"prepare": prepared, "replay": report, "stream": str(stream)}
