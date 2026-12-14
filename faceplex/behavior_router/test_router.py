"""Checks for the online memory, masked targets and motion-control clock."""

from unittest import TestCase

import torch

from .model import BehaviorRouter, Confirmation, MEMORY, causal_pool, plans, route
from .train import route_objective
from ..motion_generator.data import crossfade


class RouterTests(TestCase):
    def test_online_router_matches_trailing_mean_and_ignores_future(self):
        generator = torch.Generator().manual_seed(71)
        states = torch.randn(41, 4096, generator=generator)
        projection = torch.nn.Linear(4096, 512).eval()
        router = BehaviorRouter().eval()
        current = causal_pool(states)
        expected = torch.stack([states[max(0, i-MEMORY+1):i+1].sum(dim=0)/MEMORY
                                for i in range(len(states))])
        torch.testing.assert_close(current, expected, atol=4e-7, rtol=1e-5)
        with torch.inference_mode():
            batch = [row.softmax(-1) for row in router(current, projection)]
            output = route(router, projection, states)
            for replay, cached in zip(output[1:], batch):
                torch.testing.assert_close(replay, cached, atol=1e-6, rtol=1e-5)
            replaced = states.clone()
            replaced[27:] += 100
            later = route(router, projection, replaced)
            for a, b in zip(output, later):
                torch.testing.assert_close(a[:27], b[:27], atol=0, rtol=0)

    def test_confirmation_phase_and_style_continuity(self):
        f = Confirmation()
        self.assertEqual(f.step(0, 0), (0, 0, 0))
        self.assertEqual(f.step(1, 1), (0, 1, 0))
        self.assertEqual(f.step(1, 0), (1, 0, 0))
        self.assertEqual(f.step(3, 0), (1, 0, 2))
        self.assertEqual(f.step(1, 1), (1, 1, 4))
        for _ in range(40):
            last = f.step(1, 1)
        self.assertEqual(last, (1, 1, 49))
        self.assertEqual(f.step(3, 0), (1, 0, 49))
        self.assertEqual(f.step(3, 0), (3, 0, 0))
        tick = torch.tensor([[0, 0, 0]] + [[1, 0, i*2] for i in range(5)])
        windows = plans(tick)
        self.assertEqual(windows[1, :, 2].tolist(), list(range(8)))
        bank = torch.arange(10.).view(-1, 1, 1)
        style = crossfade(windows[:, :2].reshape(-1, 3), bank)
        torch.testing.assert_close(style.flatten(), torch.tensor([0, 0, .25, .5, .75, 1.]))

    def test_unknown_reactions_do_not_mask_speaking_state(self):
        behavior = torch.randn(1, 4, requires_grad=True)
        state = torch.randn(1, 2, requires_grad=True)
        labels = torch.tensor([[[4, 0], [4, 0]]])
        r, s = route_objective((behavior, state), labels, torch.ones(4))
        (r+s).backward()
        self.assertEqual(float(r), 0)
        self.assertTrue(state.grad.any())
        self.assertFalse(behavior.grad.any())
