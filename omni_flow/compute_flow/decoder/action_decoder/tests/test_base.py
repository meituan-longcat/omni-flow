from __future__ import annotations

import json
from contextlib import nullcontext
from types import SimpleNamespace
import unittest

import torch

from omni_flow.compute_flow.decoder.action_decoder.base import (
    ActionDecoderBatch,
    ActionDecoderHook,
    ActionDecoderOutput,
    ActionDecoderRequest,
)
from omni_flow.compute_flow.decoder.action_decoder.role import ActionDecoderRole


class _Hook(ActionDecoderHook):
    def normalize_request(self, meta, input_params):
        raise NotImplementedError

    def batch_key(self, request):
        raise NotImplementedError

    def collate(self, requests):
        raise NotImplementedError

    def decode_batch(self, batch):
        raise NotImplementedError

    def split(self, output, batch):
        raise NotImplementedError


class ActionDecoderBaseTests(unittest.TestCase):
    def test_publish_one_chunk_as_canonical_json(self):
        role = SimpleNamespace(device="cpu", dtype="float32")
        hook = _Hook(config={}, role=role)
        frame = hook.publish(
            ActionDecoderOutput(
                actions=[[[1, 2], [3, 4]]],
                model="smolvla",
                metadata={"steps": 10},
            )
        )
        response = json.loads(frame["action_response"])
        self.assertEqual(response["actions"], [[1.0, 2.0], [3.0, 4.0]])
        self.assertEqual(response["action_horizon"], 2)
        self.assertEqual(response["action_dim"], 2)
        self.assertFalse(response["normalized"])

    def test_publish_rejects_non_finite_actions(self):
        role = SimpleNamespace(device="cpu", dtype="float32")
        hook = _Hook(config={}, role=role)
        with self.assertRaisesRegex(ValueError, "finite"):
            hook.publish(ActionDecoderOutput([[float("nan")]], model="vla"))

    def test_role_routes_static_batch_through_decoder_graph_runner(self):
        class GraphHook(_Hook):
            model_family = "test-vla"

            def collate(self, requests):
                return ActionDecoderBatch(
                    tensors={
                        "actions": torch.stack(
                            [request.payload for request in requests]
                        )
                    },
                    metadata={"requests": list(requests)},
                )

            def decode_batch(self, batch):
                return batch.tensors["actions"] + 1

            def split(self, output, batch):
                return [
                    ActionDecoderOutput(value, model=self.model_family)
                    for value in output.unbind(0)
                ]

        class GraphRunner:
            def __init__(self):
                self.captured = []
                self.ran = []

            def is_captured(self, key):
                return False

            def capture(self, key, tensors, forward):
                self.captured.append((key, tuple(tensors)))
                return True

            def run(self, key, tensors, forward):
                self.ran.append((key, tuple(tensors)))
                return forward(tensors)

        role = ActionDecoderRole.__new__(ActionDecoderRole)
        role.device_adapter = SimpleNamespace(
            activate=lambda: None,
            autocast=lambda **kwargs: nullcontext(),
        )
        role.device = torch.device("cpu")
        role.dtype = torch.float32
        role.hook = GraphHook(config={}, role=role)
        role.graph_runner = GraphRunner()
        requests = [
            ActionDecoderRequest(torch.tensor([[1.0, 2.0]])),
            ActionDecoderRequest(torch.tensor([[3.0, 4.0]])),
        ]

        outputs = role._decode_group(requests, ("shape", 1, 2))

        self.assertEqual(len(outputs), 2)
        torch.testing.assert_close(outputs[0].actions, torch.tensor([[2.0, 3.0]]))
        self.assertEqual(len(role.graph_runner.captured), 1)
        self.assertEqual(len(role.graph_runner.ran), 1)
        key = role.graph_runner.ran[0][0]
        self.assertEqual(key[0], "test-vla")
        self.assertEqual(key[1], ("shape", 1, 2))


if __name__ == "__main__":
    unittest.main()
