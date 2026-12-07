"""Kian full-face head (simulation/head_full.xml) and the offline arm composition used by the neck-and-up audit."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from speech_ai.embodiment import CHANNELS  # noqa: E402
from speech_ai.kian import ACTUATORS, FACE_CHANNELS, FULL_ACTUATORS, from_samhita  # noqa: E402


class FullFaceMapping(unittest.TestCase):
    def test_every_samhita_channel_reaches_kian(self):
        q = np.linspace(-1, 1, 27)[None].repeat(3, 0) * 1e-3
        full = from_samhita(q, CHANNELS, full=True)
        self.assertEqual(full.shape, (3, len(FULL_ACTUATORS)))
        self.assertEqual(len(FULL_ACTUATORS), len(CHANNELS))
        np.testing.assert_array_equal(full[:, :len(ACTUATORS)], from_samhita(q, CHANNELS))
        for name in ("neck_roll",) + FACE_CHANNELS:
            np.testing.assert_array_equal(full[:, FULL_ACTUATORS.index(name)], q[:, CHANNELS.index(name)])

    def test_full_model_moves_lips_with_the_command(self):
        try:
            import mujoco  # noqa: F401
        except ImportError:
            self.skipTest("mujoco not installed")
        from speech_ai.kian import Kian
        kian = Kian(full=True)
        self.assertEqual(kian.model.nu, 27)
        i = FULL_ACTUATORS.index("lower_lip_drop")
        target = np.zeros((20, 27))
        target[5:, i] = 0.003
        measured = kian.simulate(target, fps=50)["measured"][:, i]
        self.assertAlmostEqual(measured[-1], 0.003, delta=2e-4)   # tracks the command
        self.assertLess(measured.max(), 0.0035)                   # without ringing


class ComposeArm(unittest.TestCase):
    def test_named_groups_come_from_the_other_arm_on_the_base_clock(self):
        from vera_compose_arm import compose
        from vera_face_audit import GROUPS
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            row = {"pair": "P", "agent": "A", "partner": "B", "start_s": 20}
            for arm, fps, value in (("base", 60, 1.0), ("take", 30, 2.0)):
                (tmp / arm / "A").mkdir(parents=True)
                t = 1.0 + np.arange(4 * fps) / fps
                np.savez(tmp / arm / "A" / "control.npz", time_s=t, hold_s=np.array(1.0), channels=np.array(CHANNELS),
                         commanded_q=np.full((len(t), 27), value) + (t[:, None] if arm == "take" else 0))
                (tmp / arm / "per-role.json").write_text(json.dumps([row]))
            compose(tmp / "base", tmp / "take", ["neck", "eyes"], tmp / "out")
            with np.load(tmp / "out" / "A" / "control.npz") as z:
                q, t = z["commanded_q"], z["time_s"]
            taken = [CHANNELS.index(n) for n in GROUPS["neck"] + GROUPS["eyes"]]
            kept = [i for i in range(27) if i not in taken]
            np.testing.assert_allclose(q[:-1, taken], np.repeat(2.0 + t[:-1, None], len(taken), 1), atol=1e-9)
            np.testing.assert_array_equal(q[:, kept], 1.0)
            self.assertIn("metrics_stale", json.loads((tmp / "out" / "per-role.json").read_text())[0])


if __name__ == "__main__":
    unittest.main()
