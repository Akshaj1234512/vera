import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts.vera_lip_events import FPS, peak_matches, phase_score
from scripts.vera_face_suite import CHANNELS, HOP, articulation_baseline


class LipEventsTest(unittest.TestCase):
    def test_matches_have_distinct_endpoints(self):
        matches = peak_matches(np.array([10, 17]), np.array([15, 21]))
        np.testing.assert_array_equal(matches, [5, 4])
        self.assertEqual(len(peak_matches(np.array([10, 17]), np.array([15]))), 1)

    def test_peak_matching_does_not_cross_invalid_tracking(self):
        clock = np.arange(36) / FPS
        reference, model = np.zeros((2, len(clock)))
        reference[10], model[15] = .6, .6
        valid = np.ones(len(clock), dtype=bool)
        valid[12:14] = False
        result = phase_score(reference, model, valid, .2, clock, 0, True)
        self.assertEqual((result['reference'], result['predicted'], result['matches']), (1, 1, 0))
        self.assertEqual(phase_score(reference, model, ~np.ones(len(clock), dtype=bool), .2, clock, 0, True), {'frames': 0})

    def test_coordinated_envelope_preserves_jaw_and_quiet_gate(self):
        jaw = CHANNELS.index('jaw_open')
        upper = CHANNELS.index('upper_lip_raise')
        opening = np.zeros(len(CHANNELS))
        opening[[jaw, upper]] = [np.radians(20), .0025]
        pcm = np.repeat([.002, .02, .16], HOP)
        with TemporaryDirectory() as tmp:
            profile = Path(tmp) / 'profile.json'
            profile.write_text(json.dumps({'method': 'loudness-lips', 'channels': CHANNELS, 'rig_sha256': {},
                                           'target_q': opening.tolist(), 'rms_full_open_dbfs': -18}))
            with patch('scripts.vera_articulation_calibration.rig_fingerprint', return_value={}), patch(
                    'scripts.vera_face_suite.replay_face_track', side_effect=lambda *args, **kw: args[3]):
                ordinary = articulation_baseline(None, pcm, pcm, 1.25, 'loudness')
                coordinated = articulation_baseline(None, pcm, pcm, 1.25, 'loudness-lips', profile)
        np.testing.assert_array_equal(ordinary[:, jaw], coordinated[:, jaw])
        np.testing.assert_array_equal(coordinated[0], 0)
        self.assertGreater(coordinated[1, upper], 0)
        self.assertEqual(coordinated[2, upper], opening[upper])
