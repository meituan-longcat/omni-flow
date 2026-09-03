from __future__ import annotations

import pytest
import torch

from omni_flow.compute_flow.encoder.action_encoder import (
    ActionEncoderBatch,
    ActionEncoderHook,
    ActionEncoderResult,
    create_action_encoder_hook,
    register_action_encoder_hook,
)


class _TestHook(ActionEncoderHook):
    def prepare(self, payload, options):
        del options
        value = torch.as_tensor(payload, dtype=torch.float32)
        if value.ndim != 2:
            raise ValueError("action must be [T,D]")
        return value

    def collate(self, prepared):
        lengths = torch.tensor([item.shape[0] for item in prepared])
        width = prepared[0].shape[1]
        if any(item.shape[1] != width for item in prepared):
            raise ValueError("action dimensions must match")
        padded = torch.zeros(len(prepared), int(lengths.max()), width)
        mask = torch.zeros(len(prepared), int(lengths.max()), 1)
        for index, item in enumerate(prepared):
            padded[index, : item.shape[0]] = item
            mask[index, : item.shape[0]] = 1
        return ActionEncoderBatch(
            tensors={"action": padded, "mask": mask}, lengths=lengths
        )

    def forward(self, batch):
        return self.graph_forward(batch.tensors)

    def graph_forward(self, tensors):
        return tensors["action"] * tensors["mask"]

    def graph_key(self, batch):
        return tuple(batch.tensors["action"].shape)

    def split(self, output, batch):
        return [
            ActionEncoderResult(output[i, : int(length)], int(length))
            for i, length in enumerate(batch.lengths)
        ]


def test_action_hook_batches_and_splits():
    hook = _TestHook("unused", device=torch.device("cpu"), dtype=torch.float32)
    values = [hook.prepare([[1, 2]], {}), hook.prepare([[3, 4], [5, 6]], {})]
    batch = hook.collate(values)
    result = hook.split(hook.forward(batch), batch)
    assert hook.graph_key(batch) == (2, 2, 2)
    assert [item.token_count for item in result] == [1, 2]
    assert result[1].embedding.tolist() == [[3.0, 4.0], [5.0, 6.0]]


def test_action_hook_rejects_non_matrix():
    hook = _TestHook("unused", device=torch.device("cpu"), dtype=torch.float32)
    with pytest.raises(ValueError, match=r"\[T,D\]"):
        hook.prepare([1, 2], {})


def test_action_hook_registry():
    register_action_encoder_hook("unit-test-action")(_TestHook)
    hook = create_action_encoder_hook(
        "unit_test_action",
        "unused",
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert isinstance(hook, _TestHook)
