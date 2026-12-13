"""Targeted checks for blind labels, bounded gestures and the packed training interface."""

from unittest import TestCase

import numpy as np

from .dialogues import ROOT, verify_sentences
from .gestures import TAGS, compose, curve, parameters, schedule
from .pack import load_session, phase5_pair
from ..baseline.data import MotionDataset


class SemReactTests(TestCase):
    def test_verifier_is_blind_and_only_agreement_survives(self):
        script = [
            dict(speaker="user", text="Let's take the bus.", proposed="nod"),
            dict(speaker="agent", text="That might get us there too late.", proposed="shake"),
            dict(speaker="user", text="We can leave early.", proposed="idle"),
        ]
        inputs, replies = [], iter(["nod", "tilt"])

        def verify(prompt):
            inputs.append(prompt)
            return next(replies)

        out = verify_sentences(script, verify)
        self.assertEqual([s["verified"] for s in out], ["nod", "idle", "idle"])
        self.assertEqual(len(inputs), 2)
        self.assertIn("silent listener", inputs[0])
        self.assertIn("own current sentence", inputs[1])
        self.assertIn("Let's take the bus.", inputs[1])
        self.assertNotIn("proposed", " ".join(inputs))

    def test_primitives_limits_and_spacing(self):
        rng = np.random.default_rng(2)
        style = dict(tempo=1., expressivity=1., blink_rate=1., latency=.2)
        for tag, expected in zip(("nod", "shake", "tilt"), (.16, .23, .18)):
            p = parameters(tag, 2, rng, style)
            self.assertAlmostEqual(p["amplitude"], expected)
            e = .0001
            t = np.r_[0., e, np.linspace(0, p["duration"], 200), p["duration"]-e, p["duration"]]
            wave = curve(t, p)
            self.assertAlmostEqual(wave[0], 0.)
            self.assertAlmostEqual(wave[-1], 0.)
            self.assertLess(max(abs(wave[1]), abs(wave[-2])), 1e-5)
            self.assertLessEqual(np.abs(wave).max(), expected + 1e-6)
        sentences = [dict(verified=tag, speaker="agent", intensity=2, start_24k=24000, end_24k=48000)
                     for tag in ("nod", "shake", "tilt")]
        events = schedule(sentences, rng, style)
        self.assertAlmostEqual(events[0]["onset_s"], 1.25)
        self.assertTrue(np.all(np.diff([p["onset_s"] for p in events]) >= 1.2 - 1e-10))
        base = np.zeros((175, 108), dtype=np.float32)
        m = compose(base, np.ones(175, dtype=bool), sentences, events)
        self.assertFalse(m["motion"][:, :100].any())
        self.assertFalse(m["motion"][:, 103:].any())
        self.assertTrue(m["gesture_delta_valid"].any())

    def test_actual_dialogue_and_phase5_export(self):
        folder = ROOT/"semreact-002"
        meta, report, cache, audio, own, motion = load_session(folder)
        self.assertEqual(cache["hidden"].shape, (2, meta["frames"]//2, 4096))
        self.assertEqual(audio.shape, (2, meta["frames"]*640))
        self.assertFalse((own[0] & own[1]).any())
        self.assertFalse(motion["motion_valid"].any())
        self.assertTrue(any(e["matching_frames"] and e["expected_own_speech"] for e in report["events"][0]))
        self.assertTrue(any(e["matching_frames"] and not e["expected_own_speech"] for e in report["events"][0]))
        self.assertLess(motion["reaction"].max(), len(TAGS))
        pair = phase5_pair(folder)
        with self.assertRaisesRegex(ValueError, "no valid motion supervision"):
            MotionDataset([pair])
