"""Batching/cache/shape tests for the common text encoder role."""

import asyncio
import json
from types import SimpleNamespace

import torch

from omni_flow.compute_flow.encoder.text_encoder.base import (
    TextEncoderBatch,
    TextEncoderResult,
)
from omni_flow.compute_flow.encoder.text_encoder.role import BatchedTextEncoderRole
from omni_flow.compute_flow.encoder.text_encoder.sglang_hook import (
    SglangTextEncoderHook,
)


class _AllocInfo:
    def __init__(self, aux):
        self.cache_hit = True
        self.aux = aux


class _MemoryManager:
    def has_local_tmp_pool(self, device):
        return str(device) == "cpu"

    def __init__(self):
        self.cache = {}
        self.emitted = {}

    @staticmethod
    def get_real_tensor(value):
        return value

    def create_output(
        self,
        name,
        *,
        req_id,
        session_id,
        shape,
        dtype,
        device,
        cache_key=None,
        query_only=False,
    ):
        assert device == "cpu"
        if query_only:
            entry = self.cache.get(cache_key)
            if entry is None:
                return None, None
            storage, aux = entry
            return storage, _AllocInfo(aux)
        tensor = torch.empty(shape, dtype=dtype)
        self.emitted[(req_id, session_id, name)] = tensor
        return tensor

    def publish_output(
        self, name, req_id, device, cache_key, session_id=None, aux=None
    ):
        tensor = self.emitted.get((req_id, session_id, name))
        if tensor is None:
            return False
        self.cache[cache_key] = (tensor, aux)
        return True

    @staticmethod
    def wrap_output_for_return(value):
        return value

    async def get_real_tensor_async(self, *args, **kwargs):
        return self.get_real_tensor(*args, **kwargs)

    async def create_output_async(self, *args, **kwargs):
        return self.create_output(*args, **kwargs)

    def create_outputs(self, specs):
        return [
            self.create_output(
                spec["param_name"],
                req_id=spec["req_id"],
                session_id=spec["session_id"],
                shape=spec["shape"],
                dtype=spec["dtype"],
                device=spec["device"],
            )
            for spec in specs
        ]

    async def create_outputs_async(self, specs):
        return self.create_outputs(specs)

    async def publish_output_async(self, *args, **kwargs):
        return self.publish_output(*args, **kwargs)

    async def wrap_output_for_return_async(self, *args, **kwargs):
        return self.wrap_output_for_return(*args, **kwargs)


class _Hook:
    model_family = "test_text"
    model_path = "/models/test-text"
    config = {"max_sequence_length": 512}


def _meta(rid):
    return SimpleNamespace(gc_id=rid, session_id="session")


def _make_role():
    from omni_flow.compute_flow.utils.compute_executor import ComputeExecutor

    role = object.__new__(BatchedTextEncoderRole)
    role.output_name = "prompt_embeds"
    role.memory_manager = _MemoryManager()
    role.hook = _Hook()
    role.dtype = torch.bfloat16
    role.cuda_graph = SimpleNamespace(captured_keys=())
    role._forward_executor = ComputeExecutor(1)
    calls = []

    def run_hook_batch(items):
        items = [(item.payload, item.options) for item in items]
        calls.append([prompt for prompt, _options in items])
        return [
            TextEncoderResult(
                tensors={
                    "prompt_embeds_clip": torch.full(
                        (1, 2, 4), float(len(prompt)), dtype=torch.bfloat16
                    ),
                    "pooled_embeds_clip": torch.full(
                        (1, 4), float(len(prompt)), dtype=torch.bfloat16
                    ),
                },
                original_shapes={
                    "prompt_embeds_clip": [1, 2, 4],
                    "pooled_embeds_clip": [1, 4],
                },
            )
            for prompt, _options in items
        ]

    role._run_hook_batch = run_hook_batch
    return role, calls


def _batch(*items):
    return {
        dispatch_id: (
            _meta(rid),
            {
                "prompt": [prompt],
                "sampling_params": [sampling_params],
                "input_extra_infos": ["{}"],
            },
        )
        for dispatch_id, rid, prompt, sampling_params in items
    }


def test_text_cache_deduplicates_cold_batch_and_preserves_shapes(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_TEXT_ENCODE_CACHE", "1")
    role, calls = _make_role()

    output = asyncio.run(
        role.encode_prompt(
            _batch(
                ("first", "r1", "same prompt", '{"seed": 1}'),
                ("second", "r2", "same prompt", '{"seed": 999}'),
            )
        )
    )

    assert calls == [["same prompt"]]
    assert output["first"]["prompt_embeds_clip"].shape == (2, 4)
    assert output["first"]["pooled_embeds_clip"].shape == (1, 4)
    assert output["first"]["prompt_embeds_clip"].data_ptr() == output["second"][
        "prompt_embeds_clip"
    ].data_ptr()
    handle = json.loads(output["first"]["prompt_handle"])
    assert handle["upstream_shapes"]["prompt_embeds_clip"] == [1, 2, 4]
    assert len(role.memory_manager.cache) == 1


def test_text_cache_hit_skips_forward(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_TEXT_ENCODE_CACHE", "1")
    role, calls = _make_role()

    asyncio.run(role.encode_prompt(_batch(("one", "r1", "cached", "{}"))))
    second = asyncio.run(
        role.encode_prompt(_batch(("two", "r2", "cached", '{"seed": 5}')))
    )

    assert calls == [["cached"]]
    assert "prompt_handle" in second["two"]


def test_sglang_hook_split_restores_singleton_batch_axis():
    hook = object.__new__(SglangTextEncoderHook)
    batch = TextEncoderBatch(
        prompts=["a", "longer"], lengths=torch.tensor([1, 6])
    )
    output = {
        "prompt_embeds_clip": torch.arange(24).reshape(2, 3, 4),
        "pooled_embeds_clip": torch.arange(8).reshape(2, 4),
    }

    results = hook.split(output, batch)

    assert len(results) == 2
    assert results[0].tensors["prompt_embeds_clip"].shape == (1, 3, 4)
    assert results[1].tensors["pooled_embeds_clip"].shape == (1, 4)
    assert results[1].metadata["prompt_length"] == 6
