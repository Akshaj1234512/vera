"""Measure Kian's actual skin, lid and brow geometry in neutral and at actuator bounds."""

import argparse
from pathlib import Path

import mujoco
import numpy as np

from ..simulator.motion import load_head
from .pose_preview import EYES, NECK


RIGID_SURFACES = ("eyelid_upper_l", "eyelid_upper_r", "brow_l", "brow_r")


class RigSurface:
    """Evaluate skinned and rigid face surface points at a static Kian joint pose."""

    def __init__(self, head):
        self.model = head.model
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.scene = mujoco.MjvScene(self.model, maxgeom=256)
        self.option, self.camera = mujoco.MjvOption(), mujoco.MjvCamera()

    def points(self):
        model, data, scene = self.model, self.data, self.scene
        mujoco.mj_forward(model, data)
        mujoco.mjv_updateScene(model, data, self.option, None, self.camera, mujoco.mjtCatBit.mjCAT_ALL, scene)
        parts = list(np.split(scene.skinvert.reshape(-1, 3), scene.skinvertadr[1:]))
        for name in RIGID_SURFACES:
            geom = model.geom(name).id
            mesh = model.geom_dataid[geom]
            offset, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            vertices = model.mesh_vert[offset:offset + count]
            parts.append(vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom])
        skull = data.body("head")
        points = (np.concatenate(parts) - skull.xpos) @ skull.xmat.reshape(3, 3)
        return points.astype(np.float32), [len(part) for part in parts]

def sample_geometry(head):
    """Return head-local surfaces and endpoint displacements under single-actuator sweeps."""
    surface = RigSurface(head)
    model, data = surface.model, surface.data
    neutral, counts = surface.points()
    names = [name for name in head.names if name not in NECK + EYES]
    bounds = np.array([head.ctrl_range(name) for name in names])
    sweeps = []
    for name, limits in zip(names, bounds):
        index = head.jnt_qadr[name]
        ends = []
        for value in limits:
            data.qpos[index] = value
            ends.append(surface.points()[0] - neutral)
        data.qpos[index] = model.key_qpos[0, index]
        sweeps.append(ends)

    return dict(actuators=names, bounds=bounds, units=[head.units[name] for name in names],
                surface_names=[model.skin(i).name for i in range(model.nskin)] + list(RIGID_SURFACES),
                surface_offsets=np.r_[0, np.cumsum(counts)], neutral_m=neutral,
                endpoint_displacements_m=np.asarray(sweeps))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="output geometry NPZ")
    args = parser.parse_args()
    if args.output.suffix != ".npz":
        parser.error("output must use the .npz suffix")
    geometry = sample_geometry(load_head())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **geometry)
    print(f"{args.output}: {len(geometry['neutral_m']):,} vertices, {len(geometry['actuators'])} actuator sweeps")


if __name__ == "__main__":
    main()
