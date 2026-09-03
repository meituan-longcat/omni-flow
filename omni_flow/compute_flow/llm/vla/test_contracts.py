from __future__ import annotations

import json
import unittest

import torch

from omni_flow.compute_flow.decoder.action_decoder.normalization import (
    transform_action_tensor,
)
from omni_flow.compute_flow.llm.vla.checkpoint import action_stats, select_dataset_stats
from omni_flow.compute_flow.llm.vla.contracts import (
    ActionResponse,
    VLAContractError,
    VLARequest,
)


class VLARequestTests(unittest.TestCase):
    def test_graph_json_is_canonicalized(self):
        raw = {
            "model": "smolvla",
            "observation": {
                "images": {"top": "data:image/png;base64,AA=="},
                "state": [1, 2.5],
                "task": "pick up cube",
            },
            "seed": 7,
            "inference": {"num_steps": 10},
        }
        request = VLARequest.from_graph_value([json.dumps(raw)], expected_model="smolvla")
        self.assertEqual(request.state, (1.0, 2.5))
        self.assertEqual(request.task, "pick up cube")
        self.assertEqual(request.seed, 7)
        self.assertEqual(request.images["top"], "data:image/png;base64,AA==")

    def test_flat_lerobot_image_keys_are_supported(self):
        request = VLARequest.from_graph_value(
            {
                "observation.images.wrist": [[0]],
                "observation.state": [0.0],
                "task": "move",
            },
            expected_model="smolvla",
        )
        self.assertEqual(request.images, {"wrist": [[0]]})

    def test_wrong_model_and_nonfinite_state_fail(self):
        base = {"image": [[0]], "state": [0.0], "task": "move"}
        with self.assertRaisesRegex(VLAContractError, "does not match"):
            VLARequest.from_graph_value({**base, "model": "openvla-oft"}, expected_model="smolvla")
        with self.assertRaisesRegex(VLAContractError, "finite"):
            VLARequest.from_graph_value({**base, "state": [float("nan")]}, expected_model="smolvla")


class NormalizationTests(unittest.TestCase):
    def test_mean_std_round_trip(self):
        stats = {"mean": [1.0, -1.0], "std": [2.0, 4.0]}
        source = torch.tensor([3.0, 3.0])
        normalized = transform_action_tensor(
            source, mode="mean_std", stats=stats, inverse=False
        )
        self.assertTrue(torch.equal(normalized, torch.tensor([1.0, 1.0])))
        self.assertTrue(
            torch.equal(
                transform_action_tensor(
                    normalized, mode="mean_std", stats=stats, inverse=True
                ),
                source,
            )
        )

    def test_tensor_transform_preserves_dtype_device_and_mask(self):
        actions = torch.tensor([[0.0, -0.25]], dtype=torch.float64)
        result = transform_action_tensor(
            actions,
            mode="quantiles",
            stats={
                "q01": [0.0, 10.0],
                "q99": [2.0, 20.0],
                "mask": [True, False],
            },
            inverse=True,
        )

        self.assertEqual(result.dtype, actions.dtype)
        self.assertEqual(result.device, actions.device)
        self.assertTrue(torch.equal(result, torch.tensor([[1.0, -0.25]], dtype=torch.float64)))

    def test_tensor_transform_configures_oft_span_epsilon(self):
        actions = torch.zeros((1, 1), dtype=torch.float64)
        plain = transform_action_tensor(
            actions,
            mode="quantiles",
            stats={"q01": [0.0], "q99": [2.0]},
            inverse=True,
        )
        oft = transform_action_tensor(
            actions,
            mode="quantiles",
            stats={"q01": [0.0], "q99": [2.0]},
            inverse=True,
            span_epsilon=1e-8,
        )

        self.assertEqual(plain.item(), 1.0)
        self.assertAlmostEqual(oft.item(), 1.0 + 0.5e-8, places=14)


class CheckpointAndResponseTests(unittest.TestCase):
    def test_keyed_and_direct_stats(self):
        keyed = {"libero": {"action": {"q01": [0], "q99": [1]}}}
        key, selected = select_dataset_stats(keyed, None)
        self.assertEqual(key, "libero")
        self.assertIn("action", selected)
        self.assertEqual(action_stats({"action": {"mean": [0], "std": [1]}})[0], None)

    def test_ambiguous_stats_require_key(self):
        stats = {
            "a": {"action": {"q01": [0], "q99": [1]}},
            "b": {"action": {"q01": [0], "q99": [1]}},
        }
        with self.assertRaisesRegex(VLAContractError, "unnorm_key is required"):
            select_dataset_stats(stats, None)

    def test_action_response_removes_one_batch_dimension(self):
        response = ActionResponse.build([[[1, 2], [3, 4]]], model="smolvla")
        self.assertEqual(response.to_dict()["action_horizon"], 2)
        self.assertEqual(response.to_dict()["action_dim"], 2)

    def test_public_action_response_rejects_normalized_actions(self):
        with self.assertRaisesRegex(VLAContractError, "physical, unnormalized"):
            ActionResponse.from_graph_value(
                {
                    "actions": [[0.1, 0.2]],
                    "model": "smolvla",
                    "normalized": True,
                }
            )


if __name__ == "__main__":
    unittest.main()
