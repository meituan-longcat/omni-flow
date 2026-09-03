from __future__ import annotations

import unittest

import torch

from omni_flow.examples.openvla.role_impl.action_head_oft import (
    L1RegressionActionHead,
)
from omni_flow.examples.openvla.role_impl.action_decoder_oft import (
    _infer_action_head_shape,
)


class L1RegressionActionHeadTests(unittest.TestCase):
    def test_checkpoint_shape_is_inferred_from_projections(self):
        head = L1RegressionActionHead(
            input_dim=16, hidden_dim=24, action_dim=3, chunk_size=4
        )
        self.assertEqual(_infer_action_head_shape(head.state_dict()), (16, 24, 3))

    def test_parallel_chunk_shape(self):
        head = L1RegressionActionHead(
            input_dim=4, hidden_dim=8, action_dim=2, chunk_size=3
        )
        features = torch.randn(5, 6, 4)
        self.assertEqual(tuple(head(features).shape), (5, 3, 2))

    def test_feature_layout_is_strict(self):
        head = L1RegressionActionHead(
            input_dim=4, hidden_dim=8, action_dim=2, chunk_size=3
        )
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            head(torch.randn(1, 5, 4))


if __name__ == "__main__":
    unittest.main()
