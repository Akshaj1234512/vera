"""Targeted Phase 4.5 policy and frozen-source integration tests."""

import json
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from .prepare import EXCLUSIONS, GAZE, HEAD, PILOT, build, digest, masks
from ..real_motion.manifest import load_manifest
from ..speech_features.extract import DATA, cached, flags, read_sample


class PilotTests(TestCase):
    items = load_manifest(PILOT)
    prepared = DATA / "phase2/prepared"
    features = DATA / "phase4/features"
    out = DATA / "phase45/pilot"

    def test_turn_roles_and_masked_channels(self):
        turns = np.array([[True, False, True, False], [False, True, True, False]])
        policy, _ = masks(self.items[0], turns)
        np.testing.assert_array_equal(policy["listening"], [[0, 1, 0, 0], [1, 0, 0, 0]])
        np.testing.assert_array_equal(policy["overlap"], [[0, 0, 1, 0], [0, 0, 1, 0]])
        assert not policy["motion_valid"][..., :100].any()
        assert not policy["motion_valid"][..., 103].any()
        assert policy["motion_valid"][..., HEAD].all() and policy["motion_valid"][..., GAZE].all()

    def test_every_frozen_pair_and_rebuild(self):
        previous = json.loads((self.out / "pilot.json").read_text())
        with tempfile.TemporaryDirectory(dir=self.out.parent) as folder:
            output = Path(folder)
            rebuilt = build(self.prepared, self.features, output, PILOT)
            self.assertEqual(previous, rebuilt)
            totals = dict(head=0, gaze=0, turn_valid=0)
            for item, row in zip(self.items, rebuilt["samples"]):
                with self.subTest(pair=item["id"]):
                    source = self.prepared / row["source"]
                    cache = self.features / row["features"]
                    self.assertEqual([item["id"], item["split"], item["records"]],
                                     [row["id"], row["split"], row["records"]])
                    self.assertEqual([digest(source), digest(cache), digest(output/row["mask"])],
                                     [row["source_sha256"], row["features_sha256"], row["mask_sha256"]])
                    self.assertEqual(row["data_quality"], flags(item))
                    with np.load(output / row["mask"], allow_pickle=False) as archive:
                        for channel in archive.files:
                            self.assertEqual(archive[channel].dtype, np.bool_)
                        sample = read_sample(source, item)
                        identity, tensors, _ = cached(cache)
                        self.assertEqual(identity["source"]["records"], item["records"])
                        self.assertEqual(sample["motion"].shape, (2, 400, 108))
                        self.assertEqual(tuple(tensors["hidden"].shape), (2, 200, 4096))
                        np.testing.assert_array_equal(tensors["motion_index"].numpy().ravel(), np.arange(400))
                        np.testing.assert_array_equal(archive["speaking"], sample["speaking"])
                        valid = archive["motion_valid"]
                        self.assertEqual(valid.shape, sample["motion"].shape)
                        self.assertFalse(valid[..., :100].any() or valid[..., 103].any())
                        if flags(item).get("quiet_pair"):
                            self.assertFalse(valid.any() or archive["turn_valid"].any())
                        for role, record in enumerate(item["records"]):
                            for group, first, stop, _ in EXCLUSIONS.get(record, ()):
                                dof = HEAD if group == "head" else GAZE
                                self.assertFalse(valid[role, first:stop, dof].any())
                                self.assertTrue(valid[role, [first-1, stop], dof].all())
                                self.assertTrue(valid[1-role, first:stop, dof].all())
                    for key in totals:
                        totals[key] += row["supervision_counts"][key]
            self.assertEqual(totals, {"head": 3998, "gaze": 3992, "turn_valid": 4000})

    def test_reject_wrong_cache_provenance(self):
        item = self.items[0]
        cache_file = self.features / item["split"] / (item["id"] + ".safetensors")
        identity, tensors, run = cached(cache_file)
        identity["source"]["records"].reverse()
        with tempfile.TemporaryDirectory(dir=self.out.parent) as folder:
            with patch("faceplex.data_quality.prepare.cached", return_value=(identity, tensors, run)):
                with self.assertRaisesRegex(ValueError, "provenance, speaker roles"):
                    build(self.prepared, self.features, Path(folder), PILOT)
            self.assertFalse((Path(folder) / "pilot.json").exists())
