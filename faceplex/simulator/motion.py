"""Named actuator trajectories in Kian's native joint units."""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .demo import HeadController, MODEL_PATH


def load_head() -> HeadController:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError("Build the full-face model with faceplex/simulator/tools/add_face_bones.py")
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    return HeadController(model, data)


@dataclass(frozen=True)
class Motion:
    """One trajectory in model actuator order, sampled uniformly from time zero."""

    targets: np.ndarray
    fps: float

    @property
    def duration(self) -> float:
        return len(self.targets) / self.fps

    def sample(self, seconds: float) -> np.ndarray:
        frame = min(max(0.0, seconds) * self.fps, len(self.targets) - 1)
        left = int(frame)
        right = min(left + 1, len(self.targets) - 1)
        fraction = frame - left
        return self.targets[left] + fraction * (self.targets[right] - self.targets[left])


def load_motion(path: Path, head: HeadController) -> Motion:
    """Load an NPZ with `actuators`, `targets`, and `fps`, clipping to model limits."""
    try:
        with np.load(path, allow_pickle=False) as archive:
            names = archive["actuators"]
            values = np.asarray(archive["targets"], dtype=float)
            fps = archive["fps"]
        if names.ndim != 1 or names.dtype.kind != "U" or len(names) == 0:
            raise ValueError("actuators must be a nonempty one-dimensional array of names")
        if len(set(names)) != len(names):
            raise ValueError("actuator names must be unique")
        if values.ndim != 2 or not len(values) or values.shape[1] != len(names):
            raise ValueError("targets must have shape (frames, actuator names) with at least one frame")
        if not np.isfinite(values).all():
            raise ValueError("targets must be finite")
        if fps.ndim != 0 or not np.isfinite(float(fps)) or float(fps) <= 0:
            raise ValueError("fps must be a positive finite scalar")
        ids = [head.act_id[name] for name in names]
    except KeyError as exc:
        raise ValueError(f"{path}: unknown actuator or missing NPZ field {exc}") from exc
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}") from exc

    targets = np.tile(head.model.key_ctrl[0], (len(values), 1))
    targets[:, ids] = values
    low, high = head.model.actuator_ctrlrange.T
    return Motion(np.clip(targets, low, high), float(fps))
