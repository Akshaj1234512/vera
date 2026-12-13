"""Checks for Phase 5 loss, output layout and frozen training data."""

from unittest import TestCase

import torch

from .data import DATA, PILOT_INDEX, TRAIN_IDS, MotionDataset, load_pairs
from .train import MotionMLP, masked_mse


class BaselineTests(TestCase):
    def test_mask_excludes_values_and_gradients(self):
        pred = torch.tensor([1., 3., 0.], requires_grad=True)
        valid = torch.tensor([True, False, True])
        target = torch.tensor([0., 100., 2.])
        loss = masked_mse(pred, target, valid)
        self.assertEqual(float(loss), 2.5)
        loss.backward()
        torch.testing.assert_close(pred.grad, torch.tensor([1., 0., -2.]))
        target[1] = float("nan")
        self.assertEqual(float(masked_mse(pred, target, valid)), 2.5)
        self.assertEqual(float(masked_mse(pred, target, torch.zeros_like(valid))), 0.)

    def test_full_output_shape_and_neutral_channels(self):
        model = MotionMLP()
        output = model(torch.randn(3, 4096))
        self.assertEqual(tuple(output.shape), (3, 2, 108))
        self.assertFalse(output[..., :100].any())
        self.assertFalse(output[..., 103].any())
        self.assertTrue(output[..., 100:103].any() and output[..., 104:].any())

    def test_frozen_training_dataset(self):
        prepared, features = DATA/"phase2/prepared", DATA/"phase4/features"
        pairs = load_pairs(PILOT_INDEX, prepared, features, "train")
        self.assertEqual([p.id for p in pairs], list(TRAIN_IDS))
        dataset = MotionDataset(pairs)
        self.assertEqual(len(dataset), 800)
        self.assertEqual(int(dataset.valid.sum()), 11200)
        _, target, valid = dataset[12]
        with torch.no_grad():
            self.assertEqual(tuple(target.shape), (2, 108))
            self.assertFalse(valid[:, :100].any() or valid[:, 103].any())
            torch.testing.assert_close(target, pairs[0].motion[0, 12])
