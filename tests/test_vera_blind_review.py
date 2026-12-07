import argparse
import csv
import json
from pathlib import Path
import tempfile
import unittest

from scripts.vera_blind_review import ARMS, SHEET_FIELDS, score


class BlindedReviewScoring(unittest.TestCase):
    def test_missing_ratings_stay_missing_and_conversations_get_equal_weight(self):
        reference, loudness, _ = ARMS
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'organizer').mkdir()
            candidates = {'a1': (reference, 'a', 'u1'), 'a2': (loudness, 'a', 'u1'),
                          'a3': (reference, 'a', 'u2'), 'a4': (loudness, 'a', 'u2'),
                          'b1': (reference, 'b', 'u3'), 'b2': (loudness, 'b', 'u3')}
            clips = {code: dict(zip(('condition', 'conversation', 'agent'), key)) for code, key in candidates.items()}
            (root / 'organizer/plan.json').write_text(json.dumps({'clips': clips}))
            sheet = root / 'response.csv'
            rows = [('A', 'a1', 5), ('A', 'a2', 2), ('B', 'a1', 5), ('B', 'a2', 2),
                    ('A', 'a3', 4), ('A', 'a4', 4), ('A', 'b1', 1), ('A', 'b2', 3),
                    ('C', 'b1', 5), ('C', 'b2', '')]
            with sheet.open('w', newline='') as file:
                wr = csv.DictWriter(file, fieldnames=SHEET_FIELDS)
                wr.writeheader()
                wr.writerows({'rater_id': rater, 'clip_code': code, 'lip_sync': value} for rater, code, value in rows)
            out = root / 'metrics.json'
            score(argparse.Namespace(packet=root, response=[sheet], out=out))
            result = json.loads(out.read_text())
            delta = result['conditions'][loudness]['lip_sync']
            self.assertEqual(delta['complete_rater_role_pairs'], 4)
            self.assertEqual(delta['conversation_means'], {'a': 1.5, 'b': -2.0})
            self.assertEqual(delta['mean_difference'], -.25)
            self.assertIsNone(result['conditions'][loudness]['expressivity']['mean_difference'])

