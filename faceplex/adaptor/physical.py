"""Retarget UniLS geometry to bounded Kian actuator trajectories."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial import cKDTree

from .flame import DEFAULT_MODELS, Flame
from .lip_geometry import LipContact, flame_lip_gap
from .pose_preview import FPS, UNILS_TO_KIAN, pose_targets, read_pair, save_pair, validate_pose_rig
from .rig_geometry import RigSurface, sample_geometry
from ..simulator.motion import load_head
from ..simulator.tools.add_face_bones import front, landmarks as rig_landmarks


UPPER_LIP = (50, 51, 52)
LOWER_LIP = (58, 57, 56)
LIP = (*UPPER_LIP, *LOWER_LIP, 48, 54)
BROW = (18, 19, 20, 23, 24, 25)
LID = (37, 38, 43, 44)
LID_LOWER = (41, 40, 47, 46)
# Neutral Kian scan anchors and the matching anatomical region on the FLAME mesh.
EXTRA = (("cheek_r", -.036, -.014), ("cheek_l", .036, -.014),
         ("ala_r", -.013, -.017), ("ala_l", .013, -.017),
         ("nose_side_r", -.010, .002), ("nose_side_l", .010, .002),
         ("chin", 0., -.077))
JAW_FEATURES = slice(3, 6)


def pick_correspondence(flame_neutral, geometry):
    vertices = geometry["neutral_m"]
    offsets = geometry["surface_offsets"]
    skin = vertices[:offsets[1]]
    rig = rig_landmarks(skin)
    skin_tree = cKDTree(skin)
    skin_names = ("upper_lip_r", "upper_lip", "upper_lip_l",
                  "lower_lip_r", "lower_lip", "lower_lip_l", "corner_r", "corner_l")
    ids = list(skin_tree.query([rig[name] for name in skin_names])[1])

    for part in (5, 4):  # Subject right, subject left.
        begin, end = offsets[part:part + 2]
        brow = vertices[begin:end]
        center = np.median(brow, axis=0)
        for y in np.quantile(brow[:, 1], [.25, .5, .75]):
            stripe = np.flatnonzero(np.abs(brow[:, 1] - y) < .002)
            ids.append(begin + int(stripe[np.argmin(np.abs(brow[stripe, 2] - center[2]) - brow[stripe, 0])]))
    for part, positions in ((3, (-.034, -.023)), (2, (.023, .034))):
        begin, end = offsets[part:part + 2]
        lid = vertices[begin:end]
        for y in positions:
            stripe = np.flatnonzero((np.abs(lid[:, 1] - y) < .0015) & (lid[:, 0] > .071))
            ids.append(begin + int(stripe[np.argmin(lid[stripe, 2])]))

    extra_ids = []
    tree = cKDTree(flame_neutral)
    for name, y, z in EXTRA:
        ids.append(int(skin_tree.query(rig[name])[1]))
        area = (np.abs(flame_neutral[:, 1] - y) < .005) & (np.abs(flame_neutral[:, 2] - z) < .005)
        extra_ids.append(int(tree.query(front(flame_neutral, area))[1]))
    return np.asarray(ids), np.asarray(extra_ids)


class PhysicalAdaptor:
    def __init__(self, flame, head, *, preserve_lip_contact=True):
        validate_pose_rig(head)
        self.flame, self.head = flame, head
        self.lip_contact = LipContact(head) if preserve_lip_contact else None
        neutral = flame.decode(np.zeros((1, 108)), global_pose=False)[0] @ UNILS_TO_KIAN.T
        eye_centers = (flame.model.J_regressor.numpy() @ neutral)[3:5]
        robot_eyes = [head.data.body(f"eyeball_{side}").xpos for side in "lr"]
        self.scale = np.linalg.norm(robot_eyes[0] - robot_eyes[1]) / np.linalg.norm(eye_centers[0] - eye_centers[1])
        if not eye_centers[0, 1] > eye_centers[1, 1]:
            raise ValueError("FLAME eye geometry disagrees with subject-left ordering")
        geometry = sample_geometry(head)
        self.robot_ids, self.extra_flame_ids = pick_correspondence(neutral, geometry)
        self.neutral = geometry["neutral_m"][self.robot_ids]
        self.flame_ids = (*LIP, *BROW, *LID)

        ids = [geometry["actuators"].index(name) for name in geometry["actuators"] if name != "jaw"]
        self.expression_ids = [head.act_id[geometry["actuators"][i]] for i in ids]
        self.expression_names = [head.names[i] for i in self.expression_ids]
        self.jaw_id = head.act_id["jaw"]
        bounds = geometry["bounds"][ids]
        self.travel = np.abs(bounds).max(axis=1)
        self.bounds = tuple(bounds.T / self.travel)
        # Slope through neutral weighted by the available travel on each side.
        displacements = geometry["endpoint_displacements_m"][ids][:, :, self.robot_ids]
        self.response = ((displacements[:, 1] - displacements[:, 0]) /
                         (bounds[:, 1] - bounds[:, 0])[:, None, None])
        self.weights = np.tile([.6, 1., 1.], (len(self.robot_ids), 1))
        self.weights[:8] *= 1.7
        self.weights[14:18, :2] = 0  # Close the upper-lid gap using vertical motion.
        self.weights[14:18, 2] = 2.5

        jaw_min, jaw_max = head.ctrl_range("jaw")
        self.jaw_angles = np.r_[jaw_min, np.linspace(0, jaw_max, 25)]
        rig = RigSurface(head)
        jaw_q = head.jnt_qadr["jaw"]
        jaw_points = []
        for angle in self.jaw_angles:
            rig.data.qpos[jaw_q] = angle
            jaw_points.append(rig.points()[0][self.robot_ids])
        self.jaw_points = np.asarray(jaw_points)
        self.jaw_drop = (self.neutral[JAW_FEATURES, 2] - self.jaw_points[:, JAW_FEATURES, 2]).mean(axis=-1)
        if (np.diff(self.jaw_drop) <= 0).any():
            raise ValueError("Kian jaw calibration must open monotonically")

    def adapt(self, motion, shape=None):
        targets = pose_targets(motion, self.head)
        deform = np.asarray(motion, dtype=np.float32).copy()
        deform[:, 104:108] = 0  # Rigid gaze is controlled independently.
        jaw_only = np.zeros_like(deform)
        jaw_only[:, 103] = deform[:, 103]
        local = self.flame.decode(np.concatenate((np.zeros((1, 108)), jaw_only, deform)),
                                  shape, global_pose=False)
        neutral = local[0]
        jaw_lmk = self.flame.landmarks(local[1:len(deform) + 1]) @ UNILS_TO_KIAN.T
        neutral_lmk = self.flame.landmarks(neutral) @ UNILS_TO_KIAN.T
        source_drop = (neutral_lmk[list(LOWER_LIP), 2] - jaw_lmk[:, list(LOWER_LIP), 2]).mean(axis=-1)
        jaw = np.interp(source_drop * self.scale, self.jaw_drop, self.jaw_angles)
        targets[:, self.jaw_id] = jaw

        full = local[len(deform) + 1:]
        full_lmk = self.flame.landmarks(full)
        delta = full_lmk @ UNILS_TO_KIAN.T - neutral_lmk
        extra = (full[:, self.extra_flame_ids] - neutral[self.extra_flame_ids]) @ UNILS_TO_KIAN.T
        goal = np.concatenate((delta[:, self.flame_ids], extra), axis=1) * self.scale
        # Transfer relative upper/lower lid gap, using actual Kian closed-lid travel.
        landmarks_kian = full_lmk @ UNILS_TO_KIAN.T
        gap = landmarks_kian[:, LID, 2] - landmarks_kian[:, LID_LOWER, 2]
        rest_gap = neutral_lmk[list(LID), 2] - neutral_lmk[list(LID_LOWER), 2]
        lid_response = np.array([self.response[self.expression_names.index(name), 14 + i, 2]
                                 * self.head.ctrl_range(name)[1]
                                 for i, name in enumerate(("eyelid_r", "eyelid_r", "eyelid_l", "eyelid_l"))])
        goal[:, 14:18, 2] = np.clip(1 - gap / rest_gap, -.2, 1.) * -np.abs(lid_response)

        floor = np.clip(np.searchsorted(self.jaw_angles, jaw, side="right") - 1, 0, len(self.jaw_angles) - 2)
        frac = ((jaw - self.jaw_angles[floor]) / (self.jaw_angles[floor + 1] - self.jaw_angles[floor]))[:, None, None]
        base = self.jaw_points[floor] * (1 - frac) + self.jaw_points[floor + 1] * frac - self.neutral
        rhs = ((goal - base) * self.weights).reshape(len(deform), -1)
        lower = [self.expression_names.index(name) for name in
                 ("lower_lip_drop", "lower_lip_left", "lower_lip_right", "chin_protrude")]
        regularization = .0015 * np.eye(len(self.travel))
        for i, angle in enumerate(jaw):
            response = self.response.copy()
            # Lower-lip and chin slide axes rotate with Kian's jaw.
            c, s = np.cos(angle), np.sin(angle)
            response[lower] = response[lower] @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T
            design = ((response * self.weights) * self.travel[:, None, None]).reshape(len(self.travel), -1).T
            design = np.vstack((design, regularization))
            fit = lsq_linear(design, np.r_[rhs[i], np.zeros(len(self.travel))], bounds=self.bounds, method="bvls")
            if not fit.success:
                raise RuntimeError(f"Expression fit failed on frame {i}: {fit.message}")
            targets[i, self.expression_ids] = fit.x * self.travel
        if self.lip_contact is not None:
            targets = self.lip_contact.apply(targets, flame_lip_gap(full_lmk), self.scale)
        return targets


def read_shapes(keys, raw):
    shapes = []
    for key in keys:
        with np.load(raw / f"{key}.npz", allow_pickle=False) as record:
            shapes.append(record["shapecode"])
    return shapes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="prepared conversational pair")
    parser.add_argument("output", type=Path)
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--raw", type=Path, default=Path("data/faceplex/phase2/raw/records"))
    parser.add_argument("--baseline", action="store_true", help="use the Phase 3 landmark-only fit")
    args = parser.parse_args()
    motion, audio, keys = read_pair(args.source)
    flame, head = Flame(args.models), load_head()
    adaptor = PhysicalAdaptor(flame, head, preserve_lip_contact=not args.baseline)
    shapes = read_shapes(keys, args.raw)
    targets = [adaptor.adapt(track, shape) for track, shape in zip(motion, shapes)]
    save_pair(args.output, head, targets, audio)
    for name, track, shape in zip(("a", "b"), motion, shapes):
        vertices = flame.decode(track, shape)
        np.savez_compressed(args.output / f"flame-{name}.npz", vertices=vertices, faces=flame.faces,
                            landmarks=flame.landmarks(vertices), colors=flame.model.get_colors().numpy(), fps=FPS)
    print(f"{args.output}: two {len(motion[0])}-frame trajectories and FLAME meshes at {FPS} fps")


if __name__ == "__main__":
    main()
