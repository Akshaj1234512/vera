"""Fast checks of the A2F + A2E combination for VERA (no NVIDIA weights needed except where noted).

Run from nvidia-audio2face-audio2emotion/:  .venv/bin/python -m unittest test_vera -v
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import emotion as EM


class Calibration(unittest.TestCase):
    def test_identity_is_noop(self):
        z = np.random.default_rng(0).standard_normal((5, 6)).astype(np.float32)
        np.testing.assert_allclose(EM.Calibration.identity().apply(z), z)

    def test_fit_recovers_a_known_bias(self):
        rng = np.random.default_rng(1)
        labels = rng.integers(0, 6, 6000)
        true = rng.standard_normal((6000, 6)) + 3 * np.eye(6)[labels]
        bias = np.array([0, 0, 0, 0, 0, 1.5])          # the classifier over-calls the last class
        cal = EM.fit_calibration(true + bias, labels, fit_temperature=False, l2=0)
        np.testing.assert_allclose(cal.bias - cal.bias.mean(), -(bias - bias.mean()), atol=0.15)

    def test_json_roundtrip(self):
        cal = EM.Calibration(np.arange(6, dtype=np.float32), 1.7)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.json"
            p.write_text(json.dumps(cal.to_json()))
            back = EM.Calibration.load(p)
        np.testing.assert_allclose(back.bias, cal.bias)
        self.assertAlmostEqual(back.temperature, 1.7)

    def test_a2f_weights_follow_sdk_rules(self):
        z = np.array([[0.0, 0.0, 0.0, 2.0, 5.0, 1.0]])      # neutral wins
        w = EM.a2f_weights(z, max_emotions=2, strength=0.6)
        self.assertEqual(w[0, EM.A2E_EMOTIONS.index("neutral")], 0)   # unmapped, not renormalized
        self.assertLess(w.sum(), 0.6 * 0.2)
        # SDK order (a2e.postprocess): zero unmapped neutral first, then keep the max_emotions largest
        self.assertEqual(set(np.nonzero(w[0])[0]), {EM.A2E_EMOTIONS.index("happy"), EM.A2E_EMOTIONS.index("sad")})

    def test_policy_blend_and_dialogue(self):
        v = EM.dialogue_vector("happy", 0.6)
        self.assertAlmostEqual(float(v[EM.A2F_EMOTIONS.index("joy")]), 0.6)
        track = np.zeros((3, 10), np.float32)
        out = EM.blend(track, v, a2e_weight=0.5)
        self.assertAlmostEqual(float(out[0, EM.A2F_EMOTIONS.index("joy")]), 0.3)


class Engine(unittest.TestCase):
    def test_activity_tracks_speech_and_silence(self):
        import vera
        a = vera.Activity()
        rng = np.random.default_rng(0)
        quiet = [a.push(rng.standard_normal(800).astype(np.float32) * 1e-4) for _ in range(40)]
        loud = [a.push(rng.standard_normal(800).astype(np.float32) * 0.1) for _ in range(20)]
        self.assertFalse(any(quiet[5:]))
        self.assertTrue(all(loud))

    def test_policy_states(self):
        import vera
        p = vera.EmotionPolicy(mirror_gain=0.5)
        p.state, p.partner_p = "listening", np.eye(6)[EM.A2E_EMOTIONS.index("happy")]
        self.assertGreater(p.target()[vera.P.EMOTIONS.index("joy")], 0)
        p.partner_p = np.eye(6)[EM.A2E_EMOTIONS.index("angry")]
        self.assertEqual(p.target()[vera.P.EMOTIONS.index("anger")], 0)   # anger is never mirrored
        p.state = "idle"
        self.assertEqual(p.target().sum(), 0)
        off = vera.EmotionPolicy()                       # default: no voice-driven mirroring (not supported by data)
        off.state, off.partner_p = "listening", np.eye(6)[EM.A2E_EMOTIONS.index("happy")]
        self.assertEqual(off.target().sum(), 0)

    def test_rule_listener_is_causal_and_fires_after_a_turn(self):
        import vera
        rl = vera.RuleListener()
        fired = [rl.push(True, False) for _ in range(30)] + [rl.push(False, False) for _ in range(10)]
        self.assertTrue(all(f is None for f in fired[:30]))
        self.assertEqual(sum(f is not None for f in fired[30:]), 1)


class Listener(unittest.TestCase):
    def test_decode_refractory_and_scoring(self):
        import listener as LS
        p = np.zeros(100)
        p[[10, 12, 40]] = 1
        t = LS.decode(p, 0.5, np.ones(100, bool), refractory_s=1.2)
        self.assertEqual(len(t), 2)                          # frame 12 is inside the refractory period
        c = LS.score(t, np.array([t[0] + 0.3, 50.0]))
        self.assertEqual(c.tolist(), [1, 2, 1, 2])


if __name__ == "__main__":
    unittest.main()
