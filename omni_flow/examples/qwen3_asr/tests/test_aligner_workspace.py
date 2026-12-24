"""The aligner borrows the original request and retires its native workspace."""
import asyncio
from types import SimpleNamespace as NS

import pytest
import torch

from omni_flow.examples.qwen3_asr.role_impl.forced_aligner_runtime import Qwen3AlignerRuntime
from omni_flow.examples.qwen3_asr.role_impl.audio_encoder import qwen3_asr_num_audio_tokens
from omni_flow.utils.native_runtime.hook_adapters import async_implementation


@pytest.mark.parametrize("fail", [False, True])
def test_request_workspace_is_released_after_output_or_failure(fail):
    events = []
    context, workspace = (object(), 17), object()
    arena = torch.tensor([[4], [5]], dtype=torch.int64)

    class Runtime:
        def prepare_workspace(self, *args):
            raise AssertionError("synchronous resource fallback")

        @async_implementation(prepare_workspace)
        async def prepare_workspace_async(self, supplied, inputs, outputs, capabilities):
            assert supplied is context and inputs > 0 and outputs == 16
            assert capabilities == []  # KV belongs to the engine, not the MM.
            events.append("prepare")
            return workspace

        def forward(self, **kwargs):
            raise AssertionError("synchronous resource fallback")

        @async_implementation(forward)
        async def forward_async(self, **kwargs):
            assert kwargs["prepared_workspace"] is workspace
            events.append("forward")
            if fail:
                raise ValueError("forward failed")
            return arena

        def release_workspace(self, value):
            raise AssertionError("synchronous resource fallback")

        @async_implementation(release_workspace)
        async def release_workspace_async(self, value):
            assert value is workspace
            events.append("release")
            arena.fill_(-1)

    model = object.__new__(Qwen3AlignerRuntime)
    model.device, model.dtype = torch.device("cpu"), torch.float32
    model.runtime, model.config, model.max_tokens = Runtime(), NS(timestamp_token_id=31), 128
    count = qwen3_asr_num_audio_tokens(8)
    model.tokenizer = lambda *args, **kwargs: {"input_ids": [30] * count + [31, 31]}
    model.feature_extractor = lambda *args, **kwargs: {
        "attention_mask": torch.ones(1, 8), "input_features": torch.ones(1, 4, 8)}
    model.audio_tower = lambda *args, **kwargs: NS(last_hidden_state=torch.ones(count, 4))
    call = model._predict_async("<|audio_pad|>", torch.zeros(8), 2, resource_context=context)
    if fail:
        with pytest.raises(ValueError, match="forward failed"):
            asyncio.run(call)
    else:
        assert asyncio.run(call).tolist() == [4, 5]
    assert events == ["prepare", "forward", "release"]
