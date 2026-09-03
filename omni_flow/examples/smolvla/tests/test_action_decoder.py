from __future__ import annotations

import json
from types import SimpleNamespace
import unittest

import torch

from omni_flow.examples.smolvla.role_impl.action_decoder import (
    SmolVLAActionDecoderHook,
)


class SmolVLAActionDecoderTests(unittest.TestCase):
    def _hook(self):
        role = SimpleNamespace(device=torch.device("cpu"), dtype=torch.float32)
        return SmolVLAActionDecoderHook(config={}, role=role)

    def test_crop_then_quantile_unnormalize(self):
        hook = self._hook()
        request = hook.normalize_request(
            None,
            {
                "action_payload": torch.tensor([[[0.0, 1.0, 9.0]]]),
                "decode_context": json.dumps(
                    {
                        "action_dim": 2,
                        "normalization_mode": "quantiles",
                        "action_stats": {"q01": [0.0, 10.0], "q99": [2.0, 20.0]},
                    }
                ),
                "inference_metadata": json.dumps({"steps": 10}),
            },
        )
        batch = hook.collate([request])
        output = hook.decode_batch(batch)
        result = hook.split(output, batch)[0]
        self.assertTrue(torch.equal(result.actions, torch.tensor([[1.0, 20.0]])))
        self.assertEqual(result.metadata["steps"], 10)

    def test_aloha_transform_requires_full_embodiment(self):
        hook = self._hook()
        request = hook.normalize_request(
            None,
            {
                "action_payload": torch.zeros(1, 2, 7),
                "decode_context": {"action_dim": 7, "adapt_to_pi_aloha": True},
            },
        )
        batch = hook.collate([request])
        with self.assertRaisesRegex(ValueError, "at least 14"):
            hook.split(hook.decode_batch(batch), batch)

    def test_two_requests_are_collated_and_split_in_order(self):
        hook = self._hook()
        context = {"action_dim": 2, "normalization_mode": "identity"}
        requests = [
            hook.normalize_request(
                None,
                {
                    "action_payload": torch.full((1, 3, 4), value),
                    "decode_context": context,
                },
            )
            for value in (1.0, 2.0)
        ]
        batch = hook.collate(requests)
        self.assertEqual(tuple(batch.tensors["normalized_actions"].shape), (2, 3, 4))
        results = hook.split(hook.decode_batch(batch), batch)
        self.assertEqual(len(results), 2)
        self.assertTrue(torch.equal(results[0].actions, torch.ones(3, 2)))
        self.assertTrue(torch.equal(results[1].actions, torch.full((3, 2), 2.0)))


if __name__ == "__main__":
    unittest.main()
