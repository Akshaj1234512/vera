"""Focused checks for flow clocks, masked gradients and buffer emission."""

from unittest import TestCase

import torch

from .model import DIM, HE, component_values, euler_step, rollout, training_path
from .train import masked_loss


class GeneratorTests(TestCase):
    def test_flow_path_matches_velocity_and_pair_schedule(self):
        clean = torch.randn(3, 8, DIM)
        z, u, v = training_path(clean, torch.Generator().manual_seed(1))
        torch.testing.assert_close(z + (1-component_values(u))*v, clean)
        torch.testing.assert_close(u[:, ::2], u[:, 1::2])
        torch.testing.assert_close(u[:, ::2, 0] - u[:, 6:7, 0],
                                   torch.tensor([.75, .5, .25, 0]).expand(3, -1))
        self.assertFalse(u[:, 2:, 1].any())
        self.assertTrue(((u >= 0) & (u <= 1)).all())

    def test_masked_coefficients_have_no_gradient(self):
        output = torch.randn(2, 8, DIM, requires_grad=True)
        target = torch.zeros_like(output)
        mask = torch.zeros_like(output, dtype=torch.bool)
        mask[0, :, list(HE)] = True
        target[~mask] = float("nan")
        loss = masked_loss(output, target, mask)
        loss.backward()
        self.assertTrue(loss.isfinite())
        self.assertFalse(output.grad[~mask].any())
        self.assertTrue(output.grad[mask].any())

    def test_extra_updates_leave_head_and_queued_expression_fixed(self):
        class Constant:
            def velocity(self, motion, times, context):
                return torch.ones_like(motion)

        z, u = torch.zeros(1, 8, DIM), torch.zeros(8, 2)
        for shared in (True, True, False, False):
            z, u = euler_step(Constant(), z, u, None, shared)
        torch.testing.assert_close(u[:, 0], torch.full((8,), .25))
        torch.testing.assert_close(u[:, 1], torch.tensor([1., 1., 0., 0., 0., 0., 0., 0.]))
        torch.testing.assert_close(z[0], component_values(u))

    def test_rolling_sampler_recovers_oracle_and_commits_only_enabled_channels(self):
        class Oracle:
            def references(self, persona, style):
                return None

            def context(self, speech, history, old, references, labels):
                return speech[0, :, 0].repeat_interleave(2)[None, :, None]

            def velocity(self, motion, times, target):
                return (target-motion) / (1-component_values(times)).clamp_min(1e-4)

        speech = torch.arange(9.)[:, None]
        labels = torch.zeros(18, 3, dtype=torch.long)
        styles = torch.zeros(9, 100, DIM)
        neutral = torch.zeros(DIM)
        enabled = torch.zeros(DIM, dtype=torch.bool)
        enabled[list(HE)] = True
        result = rollout(Oracle(), speech, labels, styles[0], styles, neutral, enabled)
        torch.testing.assert_close(result[:, enabled], speech.repeat_interleave(2, dim=0).expand(-1, 7))
        self.assertFalse(result[:, ~enabled].any())
