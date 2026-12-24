from types import SimpleNamespace

import pytest
import torch

from omni_flow.examples.smolvla.role_impl.sglang_model import SmolVLAForCausalLM
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context


def test_resident_prefix_reads_current_forward_pools_and_restores_scope():
    batch = SimpleNamespace(
        batch_size=2,
        req_pool_indices=torch.tensor([1, 0]),
        extend_prefix_lens_cpu=[2, 1],
    )
    key = torch.arange(12).reshape(6, 2)
    value = key + 100
    locations = torch.tensor([[4, 5], [2, 0]])

    def context(offset):
        return ForwardContext(SimpleNamespace(
            token_to_kv_pool=SimpleNamespace(
                get_kv_buffer=lambda layer: (key + offset, value + offset)),
            req_to_token_pool=SimpleNamespace(req_to_token=locations),
        ))

    with forward_context(context(0)):
        first = SmolVLAForCausalLM._prefix_kv_rows(batch, 0)
        with forward_context(context(1000)):
            second = SmolVLAForCausalLM._prefix_kv_rows(batch, 0)
        restored = SmolVLAForCausalLM._prefix_kv_rows(batch, 0)
    for actual, expected in zip(first, [(key[[2, 0]], value[[2, 0]]),
                                       (key[[4]], value[[4]])], strict=True):
        for a, b in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, b)
    for original, nested, back in zip(first, second, restored, strict=True):
        for a, b, c in zip(original, nested, back, strict=True):
            torch.testing.assert_close(a + 1000, b)
            torch.testing.assert_close(a, c)
    with pytest.raises(AssertionError, match='no forward context active'):
        SmolVLAForCausalLM._prefix_kv_rows(batch, 0)
