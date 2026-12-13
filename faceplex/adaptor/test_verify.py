"""Numerical and edge-case regression tests for the Phase 3 adaptor."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from .flame import DEFAULT_MODELS, Flame
from .lip_geometry import CLOSED_GAP_M, LipRim
from .physical import PhysicalAdaptor
from .pose_preview import EYES, NECK, read_pair, pose_targets
from .rig_geometry import RigSurface, sample_geometry
from ..simulator.demo import HeadController, MODEL_PATH
from ..simulator.motion import load_head


C = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
PILOT = Path("data/faceplex/phase2/prepared/val/V00_S1304_I00001187_P####_start_0032.npz")
NAMES = ("neck_yaw", "neck_pitch", "jaw", "eyelid_l", "eyelid_r", "eye_yaw_l", "eye_pitch_l",
         "eye_yaw_r", "eye_pitch_r", "brow_l", "brow_r", "neck_roll", "upper_lip_raise",
         "upper_lip_left", "upper_lip_right", "mouth_left_corner", "mouth_right_corner",
         "left_cheek_raise", "right_cheek_raise", "left_nostril_flare", "right_nostril_flare",
         "left_nose_wrinkle", "right_nose_wrinkle", "lower_lip_drop", "lower_lip_left",
         "lower_lip_right", "chin_protrude")


def independent_lbs(model, motion, shape):
    """Double-precision parent-chain evaluation using SciPy and independent per-bone skinning."""
    to_np = lambda value: np.asarray(value, dtype=float)
    coefficients = np.r_[shape, motion[:100]]
    shaped = to_np(model.v_template) + to_np(model.shapedirs) @ coefficients
    joints = to_np(model.J_regressor) @ shaped
    angles = np.array([motion[100:103], [0, 0, 0], [motion[103], 0, 0],
                       [*motion[104:106], 0], [*motion[106:108], 0]])
    R = Rotation.from_rotvec(angles).as_matrix()
    posed = shaped + ((R[1:] - np.eye(3)).ravel() @ to_np(model.posedirs)).reshape(-1, 3)
    result, world = np.zeros_like(posed), []
    for k, parent in enumerate(model.parents.tolist()):
        M = np.eye(4)
        M[:3, :3] = R[k]
        M[:3, 3] = joints[k] if parent == -1 else joints[k] - joints[parent]
        current = M if parent == -1 else world[parent] @ M
        world.append(current)
        mapped = (posed - joints[k]) @ current[:3, :3].T + current[:3, 3]
        result += mapped * to_np(model.lbs_weights[:, k])[:, None]
    return result


class Verification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.flame = Flame()
        cls.head = load_head()
        cls.adaptor = PhysicalAdaptor(cls.flame, cls.head)
        cls.zero = np.zeros((1, 108))
        cls.rng = np.random.default_rng(483)

    def test_official_asset_and_topology(self):
        source = DEFAULT_MODELS / "generic_model.pkl"
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),
                         "efcd14cc4a69f3a3d9af8ded80146b5b6b50df3bd74cf69108213b144eba725b")
        self.assertEqual(self.flame.faces.shape, (9976, 3))
        self.assertEqual(tuple(self.flame.model.parents.tolist()), (-1, 0, 1, 1, 1))
        self.assertGreaterEqual(self.flame.faces.min(), 0)
        self.assertLess(self.flame.faces.max(), 5023)
        np.testing.assert_allclose(self.flame.model.lbs_weights.numpy().sum(axis=1), 1, atol=1e-6)

    def test_neutral_and_expression_basis_columns(self):
        model = self.flame.model
        neutral = self.flame.decode(self.zero)[0]
        np.testing.assert_allclose(neutral, model.v_template.numpy(), atol=2e-6, rtol=0)
        source = model.flame_ckpt["shapedirs"].numpy()
        for i in (0, 49, 99):
            isolated = self.zero.copy()
            isolated[0, i] = .75
            np.testing.assert_allclose(self.flame.decode(isolated)[0] - neutral, .75 * source[:, :, 300 + i],
                                       atol=2e-6, rtol=0)
        for i in (0, 149, 299):
            isolated = np.zeros(300)
            isolated[i] = .75
            np.testing.assert_allclose(self.flame.decode(self.zero, isolated)[0] - neutral, .75 * source[:, :, i],
                                       atol=2e-6, rtol=0)

    def test_independent_skinning_each_rotation_group_and_combined(self):
        x = np.zeros((7, 108))
        x[1, 100:103] = [.28, -.35, .21]
        x[2, 103] = .35
        x[3, 104:106] = [.27, -.15]
        x[4, 106:108] = [-.11, .25]
        x[5] = self.rng.normal(0, .21, 108)
        x[6] = self.rng.normal(0, .08, 108)
        shape = self.rng.normal(0, .15, 300)
        reconstructed = self.flame.decode(x, shape)
        reference = np.stack([independent_lbs(self.flame.model, row, shape) for row in x])
        print("Independent LBS max m:", np.max(np.abs(reconstructed - reference)))
        np.testing.assert_allclose(reconstructed, reference, atol=2e-6, rtol=0)

    def test_landmark_barycentric_indexing(self):
        vertices = self.flame.decode(self.zero)[0]
        landmarks = self.flame.landmarks(vertices)
        with np.load(PILOT, allow_pickle=False) as meta:
            self.assertEqual(int(meta["motion_fps"]), 25)
        for index in (17, 36, 48, 54, 62, 66, 67):
            indices, w = self.flame.landmark_faces[index], self.flame.weights[index]
            expected = sum(float(weight) * vertices[j] for j, weight in zip(indices, w))
            np.testing.assert_allclose(landmarks[index], expected, atol=4e-8, rtol=0)
        self.assertLess(landmarks[48, 0], landmarks[54, 0])
        self.assertGreater(landmarks[51, 1], landmarks[57, 1])

    def test_upstream_wrapper_and_chunk_boundary(self):
        x = self.rng.normal(0, .06, (83, 108)).astype(np.float32)
        shape = self.rng.normal(0, .3, 300).astype(np.float32)
        batch = self.flame.decode(x, shape)
        with torch.inference_mode():
            expected = self.flame.model.get_flame_verts(torch.tensor(x[None]), torch.tensor(shape[None, None]))[0].numpy()
        print("Direct model / chunked max m:", np.max(np.abs(batch - expected)))
        np.testing.assert_allclose(batch, expected, atol=2e-6, rtol=0)
        for i in (0, 79, 80, 82):
            np.testing.assert_allclose(batch[i], self.flame.decode(x[i:i+1], shape)[0], atol=2e-6, rtol=0)

    def test_rig_topology_order_units_and_bounds(self):
        m = self.head.model
        self.assertEqual(tuple(self.head.names), NAMES)
        self.assertEqual((m.nu, m.njnt, m.nskin), (27, 27, 2))
        np.testing.assert_equal(m.key_qpos[0], 0)
        np.testing.assert_equal(m.key_ctrl[0], 0)
        np.testing.assert_allclose(m.jnt_range[m.actuator_trnid[:, 0]], m.actuator_ctrlrange, atol=1e-12, rtol=0)
        self.assertEqual([self.head.units[n] for n in NAMES], ["rad"] * 12 + ["m"] * 15)
        self.assertGreater(m.body_pos[m.body("eye_l").id, 1], 0)
        self.assertLess(m.body_pos[m.body("eye_r").id, 1], 0)

    def test_geometry_repeatability_and_deformation(self):
        first, second = sample_geometry(self.head), sample_geometry(self.head)
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])
        d = first["endpoint_displacements_m"]
        self.assertGreater(float(np.min(np.linalg.norm(d, axis=-1).max(axis=(1, 2)))), .0005)
        self.assertEqual(len(set(self.adaptor.robot_ids)), 25)
        rig = RigSurface(self.head)
        base = rig.points()[0]
        for name, value in (("jaw", .18), ("lower_lip_drop", .002), ("mouth_left_corner", .003)):
            rig.data.qpos[self.head.jnt_qadr[name]] = value
        moved = rig.points()[0]
        self.assertGreater(float(np.linalg.norm(moved - base, axis=1).max()), .012)

    def test_head_reachable_fk_both_signs_and_combined(self):
        euler = np.r_[np.eye(3) * .2, np.eye(3) * -.2, [[1.39, .49, -.34], [-1.39, -.49, .34], [1e-9, 0, 0]]]
        euler = np.r_[euler, self.rng.uniform([-1.2, -.45, -.30], [1.2, .45, .30], (40, 3))]
        expected = Rotation.from_euler("ZYX", euler)
        x = np.zeros((len(euler), 108))
        x[:, 100:103] = Rotation.from_matrix(C.T @ expected.as_matrix() @ C).as_rotvec()
        h = self.head
        q = pose_targets(x, h)
        indices = [h.jnt_qadr[n] for n in h.names]
        result = []
        data = mujoco.MjData(h.model)
        for row, reference in zip(q, expected):
            data.qpos[indices] = row
            mujoco.mj_forward(h.model, data)
            result.append((reference.inv() * Rotation.from_matrix(data.body("head").xmat.reshape(3, 3))).magnitude())
        print("Reachable neck FK max deg:", np.degrees(max(result)))
        self.assertLess(np.degrees(max(result)), .001)

    def test_eye_independence_world_and_local_fk(self):
        x = np.zeros((7, 108))
        x[:, 100:103] = [.20, -.3, .22]
        x[:, 104:108] = [[.2, 0, 0, 0], [-.2, 0, 0, 0], [0, .25, 0, -.25], [0, -.25, 0, .25],
                         [.16, -.2, .12, .19], [0, 0, -.2, 0], [0, 0, .2, 0]]
        h = self.head
        data = mujoco.MjData(h.model)
        result = []
        for row, source in zip(pose_targets(x, h), x):
            data.qpos[[h.jnt_qadr[n] for n in h.names]] = row
            mujoco.mj_forward(h.model, data)
            head_R = C @ Rotation.from_rotvec(source[100:103]).as_matrix() @ C.T
            for side, pair in zip("lr", source[104:108].reshape(2, 2)):
                desired = C @ Rotation.from_rotvec([*pair, 0]).apply([0, 0, 1])
                realized = (data.site(f"gaze_{side}").xpos - data.body(f"eyeball_{side}").xpos) / .013
                for expected, measured in ((head_R @ desired, realized), (desired, head_R.T @ realized)):
                    error = np.arctan2(np.linalg.norm(np.cross(expected, measured)), expected @ measured)
                    result.append(error)
        print("Reachable eye FK max deg:", np.degrees(max(result)))
        self.assertLess(np.degrees(max(result)), .001)

    def test_rotation_limits_and_singularities_are_finite(self):
        x = np.zeros((5, 108))
        x[:, 100:103] = [[np.pi/2, 0, 0], [-np.pi/2, 0, 0], [0, np.pi+.001, 0],
                        [0, np.pi-.001, 0], [0, 0, 2.5]]
        x[:, 104:108] = [np.pi/2, 0, -np.pi/2, 0]
        q = pose_targets(x, self.head)
        lo, hi = self.head.model.actuator_ctrlrange.T
        self.assertTrue(np.isfinite(q).all() and (q >= lo).all() and (q <= hi).all())

    def test_adaptor_neutral_and_jaw_saturation(self):
        x = np.zeros((7, 108))
        x[:, 103] = [-.2, 0, .025, .10, .20, .35, .70]
        q = self.adaptor.adapt(x)
        j = self.head.act_id["jaw"]
        self.assertAlmostEqual(q[0, j], -.02, places=12)
        self.assertAlmostEqual(q[-1, j], .45, places=12)
        self.assertTrue(np.all(np.diff(q[:, j]) > 0))
        np.testing.assert_array_equal(q[1], self.head.model.key_ctrl[0])
        np.testing.assert_equal(q[:, [self.head.act_id[n] for n in NECK + EYES]], 0)

    def test_rigid_motion_does_not_drive_jaw_or_expressions(self):
        x = np.zeros((3, 108))
        x[1, 100:103] = [.24, -.32, .12]
        x[2, 104:108] = [.15, -.25, .21, .12]
        q = self.adaptor.adapt(x)
        separate = [self.adaptor.jaw_id, *self.adaptor.expression_ids]
        np.testing.assert_array_equal(q[:, separate], 0)
        self.assertGreater(np.linalg.norm(q[1] - q[0]), .1)
        self.assertGreater(np.linalg.norm(q[2] - q[0]), .1)

    def test_lip_contact_response_uses_deformed_seam(self):
        head = self.head
        rig = RigSurface(head)
        rim = LipRim(head.model)
        controls = np.tile(head.model.key_ctrl[0], (3, 1))
        controls[1:, head.act_id["jaw"]] = .025
        source_gap = np.array([[0., 0., 0.], [0., 0., 0.], [.0021, .0021, .0021]])
        corrected = self.adaptor.lip_contact.apply(controls, source_gap, self.adaptor.scale)
        np.testing.assert_array_equal(corrected[[0, 2]], controls[[0, 2]])
        gaps = []
        for command in (controls[1], corrected[1]):
            rig.data.qpos[[head.jnt_qadr[name] for name in head.names]] = command
            full = rig.points()[0]
            np.testing.assert_allclose(rim.points(rig.data), rim.interpolate(full[rim.ids]), atol=1e-7, rtol=0)
            gaps.append(rim.separation(rig.data)[:, 2])
        self.assertGreater(gaps[0].max(), .001)
        self.assertLessEqual(np.abs(gaps[1]).max(), CLOSED_GAP_M)

    def test_rolling_windows_determinism_and_no_identity_leakage(self):
        x = self.rng.normal(0, .11, (12, 108))
        x[:, 103] = np.linspace(0, .3, len(x))
        shape = self.rng.normal(0, .2, 300)
        q = self.adaptor.adapt(x, shape)
        self.adaptor.adapt(x[::-1], -shape)
        np.testing.assert_array_equal(q, self.adaptor.adapt(x, shape))
        frames = np.vstack([self.adaptor.adapt(row[None], shape) for row in x])
        windows = np.concatenate([self.adaptor.adapt(window, shape) for window in np.array_split(x, 3)])
        np.testing.assert_allclose(q, frames, atol=2e-5, rtol=0)
        np.testing.assert_allclose(q, windows, atol=2e-5, rtol=0)
        print("Frame vs sequence max native units:", np.max(np.abs(q - frames)))

    def test_long_constant_plus_extremes(self):
        x = np.zeros((641, 108))
        x[:, [1, 22, 76]] = [1.8, -2., 3.]
        x[320:322, 103] = [.42, 0]
        x[322, :100] = -x[322, :100]
        q = self.adaptor.adapt(x)
        self.assertEqual(q.shape, (641, 27))
        lo, hi = self.head.model.actuator_ctrlrange.T
        self.assertTrue(np.isfinite(q).all() and (q >= lo).all() and (q <= hi).all())
        np.testing.assert_allclose(q[0], q[640], atol=2e-5, rtol=0)

    def test_invalid_motion_and_identity(self):
        for x in (np.zeros((0, 108)), np.zeros((20, 107)), np.zeros(108),
                  np.full((1, 108), np.inf), np.full((1, 108), np.nan)):
            with self.subTest(shape=x.shape), self.assertRaisesRegex(ValueError, "108"):
                self.adaptor.adapt(x)
        with self.assertRaisesRegex(ValueError, "300"):
            self.adaptor.adapt(self.zero, np.zeros(299))

    def test_timed_reader_rejects_removed_duplicate_and_wrong_rates(self):
        with np.load(PILOT, allow_pickle=False) as sample:
            fields = dict(sample)
        time = fields["motion_time_s"].copy()
        time[12] = time[11]
        corrupt = ({"motion_time_s": time}, {"motion_time_s": time[1:]}, {"motion_fps": np.array(30)},
                   {"audio": fields["audio"][:, :-1]}, {"record_keys": np.repeat(fields["record_keys"][:1], 2)})
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "invalid.npz"
            for item in corrupt:
                with self.subTest(field=next(iter(item))):
                    np.savez(path, **(fields | item))
                    with self.assertRaises(ValueError):
                        read_pair(path)

    def test_missing_model_and_same_process_decoder_lookup(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(FileNotFoundError, "FLAME 2020"):
                Flame(root)
            (root / "unils/assets").mkdir(parents=True)
            (root / "unils/assets/flame_2020.pt").symlink_to((DEFAULT_MODELS / "unils/assets/flame_2020.pt").resolve())
            (root / "landmark_embedding.npy").symlink_to((DEFAULT_MODELS / "landmark_embedding.npy").resolve())
            with self.assertRaisesRegex(FileNotFoundError, "decoder"):
                Flame(root)

    def test_wrong_rig_even_at_same_actuator_count(self):
        m = mujoco.MjModel.from_xml_path(str(MODEL_PATH.with_name("head.xml")))
        with self.assertRaisesRegex(ValueError, "27-actuator"):
            pose_targets(self.zero, HeadController(m, mujoco.MjData(m)))
        wrong = load_head()
        wrong.model.jnt_axis[wrong.model.joint("neck_roll").id] = [0, 1, 0]
        with self.assertRaisesRegex(ValueError, "neck_roll"):
            PhysicalAdaptor(self.flame, wrong)


if __name__ == "__main__":
    unittest.main()
