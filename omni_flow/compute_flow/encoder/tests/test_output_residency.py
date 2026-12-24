"""Real tensor residency across the shared encoder publication/cache adapter.

The pool fixture owns ordinary Torch allocations, not native MM IPC grants.
"""
from types import SimpleNamespace

import pytest
import torch

from omni_flow.compute_flow.encoder.audio_encoder.tests.test_role_cache import _MemoryManager
from omni_flow.compute_flow.encoder.text_encoder.role import BatchedTextEncoderRole
from omni_flow.compute_flow.encoder.text_encoder.base import TextEncoderResult
from omni_flow.compute_flow.encoder.action_encoder.role import BatchedActionEncoderRole
from omni_flow.compute_flow.encoder.action_encoder.base import ActionEncoderResult


class TensorPools(_MemoryManager):
    def create_output(self, name, **kwargs):
        value = super().create_output(name, **kwargs)
        if kwargs.get("query_only"):
            return value
        value = value.to(kwargs["device"])
        self.emitted[(kwargs["req_id"], kwargs["session_id"], name)] = value
        return value


@pytest.mark.parametrize("kind", ["text", "action"])
@pytest.mark.parametrize("has_tmp", [False, True])
@pytest.mark.parametrize("device_index", [0, 1])
def test_compute_tensors_and_host_metadata_keep_independent_residency(kind, has_tmp, device_index):
    if torch.cuda.device_count() <= device_index:
        pytest.skip("requires requested CUDA device")
    device = f"cuda:{device_index}"
    source = torch.arange(8, dtype=torch.float32, device=device).reshape(2, 4)
    metadata = torch.tensor([4], dtype=torch.int64)
    if kind == "text":
        role = object.__new__(BatchedTextEncoderRole)
        result = TextEncoderResult(tensors={"prompt_embeds": source, "shape_info": metadata})
        primary = "prompt_embeds"
        values = lambda result: result.tensors
    else:
        role = object.__new__(BatchedActionEncoderRole)
        role.output_name = "action_emb"
        result = ActionEncoderResult(embedding=source, token_count=2, auxiliary={"shape_info": metadata})
        primary = "action_emb"
        values = lambda result: result
    role.memory_manager = TensorPools({"cpu", device} if has_tmp else {"cpu"})
    result = role._normalize_result(result)
    assert (result.tensors[primary] if kind == "text" else result.embedding).data_ptr() == source.data_ptr()
    meta = SimpleNamespace(gc_id="cold", session_id="session")
    expected = device if has_tmp else "cpu"
    uncached = role._wrap_result(meta, result)
    assert str(uncached[primary].device) == expected
    cold = role._publish_cached_result(meta, "residency", result)
    warm = role._query_cached_result(SimpleNamespace(gc_id="warm", session_id="session"), "residency")
    for output in (values(cold), values(warm)):
        assert str(output[primary].device) == expected
        assert output["shape_info"].device.type == "cpu"
        torch.testing.assert_close(output[primary].cpu(), source.cpu())


def test_explicit_unindexed_device_uses_role_current_device():
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two CUDA devices")
    from omni_flow.compute_flow.encoder.output import declare_output, publication_device
    pools = TensorPools({"cpu", "cuda:1"})
    with torch.cuda.device(1):
        tensor = declare_output(torch.ones(2), device="cuda")
        assert publication_device(pools, tensor) == "cuda:1"
    source = torch.ones(2, device="cuda:1")
    assert publication_device(pools, source) == "cuda:1"
    assert publication_device(pools, declare_output(source, device="cpu")) == "cpu"


@pytest.mark.parametrize("kind", ["text", "action"])
def test_cached_device_bundle_becomes_miss_when_role_loses_tmp_pool(kind):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    source = torch.arange(8, device="cuda:0", dtype=torch.float32).reshape(2, 4)
    if kind == "text":
        role = object.__new__(BatchedTextEncoderRole)
        result = TextEncoderResult(tensors={"prompt_embeds": source})
        values = lambda result: result.tensors
        key = "prompt_embeds"
    else:
        role = object.__new__(BatchedActionEncoderRole)
        role.output_name = "action_emb"
        result = ActionEncoderResult(embedding=source, token_count=2)
        values = lambda result: result
        key = "action_emb"
    role.memory_manager = TensorPools({"cpu", "cuda:0"})
    result = role._normalize_result(result)
    meta = SimpleNamespace(gc_id="first", session_id="session")
    role._publish_cached_result(meta, "residency", result)
    role.memory_manager.available_devices = {"cpu"}
    original = role.memory_manager.create_output
    def host_only(name, **kwargs):
        assert kwargs["device"] == "cpu", "attempted IO against unavailable pool"
        return original(name, **kwargs)
    role.memory_manager.create_output = host_only
    assert role._query_cached_result(meta, "residency") is None
    rebuilt = role._publish_cached_result(meta, "residency", result)
    warm = role._query_cached_result(meta, "residency")
    for output in (values(rebuilt), values(warm)):
        assert output[key].device.type == "cpu"
        torch.testing.assert_close(output[key], source.cpu())
