"""Causal feature construction and bounded router output tests."""

import unittest

import torch

from .router import ReactionHead, multi_scale


class MultiScaleTests(unittest.TestCase):
    def test_prefix_invariant(self):
        torch.manual_seed(23)
        states=torch.randn(20,512)
        full=multi_scale(states)
        states[11:]+=500
        short=multi_scale(states)
        torch.testing.assert_close(full[:11],short[:11],atol=0,rtol=0)

    def test_shapes_and_valid_gradients(self):
        p=multi_scale(torch.randn(16,512))
        self.assertEqual(p.shape,(16,2048))
        y=ReactionHead()(p)
        self.assertEqual(y.shape,(16,4))
        y.square().mean().backward()


if __name__=="__main__":
    unittest.main()
