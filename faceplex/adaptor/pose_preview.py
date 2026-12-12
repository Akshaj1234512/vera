"""Preview the rigid head and gaze channels of native UniLS 108D motion on Kian."""

import argparse
from pathlib import Path
import wave

import mujoco
import numpy as np

from ..real_motion.prepare import AUDIO_RATE, CHANNELS, FPS, SAMPLES_PER_FRAME
from ..real_motion.manifest import record_info
from ..simulator.motion import load_head


NECK = ("neck_yaw", "neck_pitch", "neck_roll")
EYES = ("eye_yaw_l", "eye_pitch_l", "eye_yaw_r", "eye_pitch_r")
# UniLS's front camera sees +Z forward, +Y up, and +X toward the subject's left.
# Kian's corresponding axes are +X, +Z, and +Y.
UNILS_TO_KIAN = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
KIAN_ROTATION_AXES = ((0, 0, 1), (0, 1, 0), (1, 0, 0),
                     (0, 0, 1), (0, 1, 0), (0, 0, 1), (0, 1, 0))


def validate_pose_rig(head):
    model = head.model
    if model.nu != 27:
        raise ValueError("The adaptor requires Kian's full 27-actuator model")
    for name, axis in zip(NECK + EYES, KIAN_ROTATION_AXES):
        if name not in head.act_id:
            raise ValueError(f"Kian rotation actuator {name} is missing")
        actuator = head.act_id[name]
        joint = model.actuator_trnid[actuator, 0]
        if (model.actuator_trntype[actuator] != mujoco.mjtTrn.mjTRN_JOINT
                or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE
                or not np.allclose(model.jnt_axis[joint], axis, rtol=0, atol=1e-7)):
            raise ValueError(f"Unexpected kinematics for Kian actuator {name}")


def rotvec_matrix(vectors):
    """Convert rotation vectors in radians to active rotations using Rodrigues."""
    x, y, z = np.moveaxis(vectors, -1, 0)
    zero = np.zeros_like(x)
    cross = np.stack((zero, -z, y, z, zero, -x, -y, x, zero), axis=-1).reshape(*x.shape, 3, 3)
    theta = np.linalg.norm(vectors, axis=-1)[..., None, None]
    return np.eye(3) + np.sinc(theta / np.pi) * cross + 0.5 * np.sinc(theta / (2 * np.pi)) ** 2 * (cross @ cross)


def pose_targets(motion, head):
    """Return model-order targets for a head/gaze preview. Other controls hold neutral."""
    motion = np.asarray(motion, dtype=np.float64)
    if motion.ndim != 2 or motion.shape[1] != 108 or not len(motion) or not np.isfinite(motion).all():
        raise ValueError("Expected a nonempty, finite (frames, 108) motion array")
    validate_pose_rig(head)

    basis = UNILS_TO_KIAN
    neck = basis @ rotvec_matrix(motion[:, 100:103]) @ basis.T
    # Rz(yaw) @ Ry(pitch) @ Rx(roll) follows Kian's neck chain.
    yaw = np.arctan2(neck[:, 1, 0], neck[:, 0, 0])
    pitch = np.arctan2(-neck[:, 2, 0], np.hypot(neck[:, 0, 0], neck[:, 1, 0]))
    roll = np.arctan2(neck[:, 2, 1], neck[:, 2, 2])

    eye = np.zeros((len(motion), 2, 3))
    eye[..., :2] = motion[:, 104:108].reshape(-1, 2, 2)
    # The first column is the rotated head-local forward vector. The rig has no eye torsion.
    gaze = (basis @ rotvec_matrix(eye) @ basis.T)[..., :, 0]
    eye_yaw = np.arctan2(gaze[..., 1], gaze[..., 0])
    eye_pitch = np.arctan2(-gaze[..., 2], np.hypot(gaze[..., 0], gaze[..., 1]))

    targets = np.tile(head.model.key_ctrl[0], (len(motion), 1))
    targets[:, [head.act_id[name] for name in NECK]] = np.column_stack((yaw, pitch, roll))
    targets[:, [head.act_id[name] for name in EYES]] = np.stack((eye_yaw, eye_pitch), axis=-1).reshape(-1, 4)
    low, high = head.model.actuator_ctrlrange.T
    return np.clip(targets, low, high)


def read_pair(source: Path):
    with np.load(source, allow_pickle=False) as data:
        motion, audio = data["motion"], data["audio"]
        keys = data["record_keys"].tolist()
        if "motion_time_s" not in data.files:
            raise ValueError("Prepared pair is missing motion timestamps")
        time = data["motion_time_s"]
        if (data["motion_fps"].item() != FPS or data["audio_rate"].item() != AUDIO_RATE
                or data["channels"].tolist() != CHANNELS):
            raise ValueError("Expected native Phase 2 channel order, 25 Hz motion and 16 kHz audio")
    if (motion.ndim != 3 or motion.shape[0] != 2 or not isinstance(keys, list) or len(keys) != 2
            or audio.shape != (2, motion.shape[1] * SAMPLES_PER_FRAME)
            or not np.isfinite(audio).all() or np.any(np.abs(audio) > 1)):
        raise ValueError("Expected two motion arrays and their two aligned, normalized audio tracks")
    if not np.array_equal(time, np.arange(motion.shape[1]) / FPS):
        raise ValueError("Motion timestamps must cover every frame on the 25 Hz clock")
    a, b = [record_info(key) for key in keys]
    if a[0] != b[0] or a[1] == b[1] or a[2:] != b[2:] or (a[3] - a[2]) * FPS != len(time):
        raise ValueError("Prepared pair must identify distinct participants on the same source window")
    return motion, audio, keys


def save_pair(output, head, targets, audio):
    output.mkdir(parents=True, exist_ok=True)
    for label, values in zip(("speaker-a", "speaker-b"), targets):
        np.savez(output / f"{label}.npz", actuators=head.names, targets=values, fps=FPS)
    with wave.open(str(output / "conversation.wav"), "wb") as file:
        file.setparams((2, 2, AUDIO_RATE, 0, "NONE", "not compressed"))
        file.writeframes(np.rint(audio.T * 32767).astype("<i2").tobytes())


def save_preview(source: Path, output: Path):
    motion, audio, _ = read_pair(source)
    head = load_head()
    save_pair(output, head, [pose_targets(track, head) for track in motion], audio)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="prepared Phase 2 pair NPZ")
    parser.add_argument("output", type=Path, help="directory for preview trajectories and stereo WAV")
    args = parser.parse_args()
    try:
        save_preview(args.source, args.output)
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
