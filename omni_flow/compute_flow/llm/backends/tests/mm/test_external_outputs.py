"""Embedding numerical/schema ABI; MM copy/cleanup uses real native fixtures.

Former Python resource/fake-grant tests migrate to test_native_resources.py:
canonical_specs_and_failed_request_cleanup (schema/name mismatch, real data),
transaction_owns_phases_outputs_and_failure_cleanup (rank phase, cancel,
failed lookup followed by healthy lookup, actual ZMQ and native ABI).
CUDA unknown/TP mismatches remain native receipt/collective gates, not monkey-
patched Python all_reduce or synchronize tests.
"""
from types import SimpleNamespace
import pytest
import torch


def test_dense_output_description_matches_native_serialized_defaults():
    import omni_flow_data_flow_v2_native as native
    description = native.describe_embedding_tensors({"embs": torch.zeros((2, 3), dtype=torch.bfloat16)}, None)
    assert description == {"names": ["embs"], "specs": [dict(dtype="bf16", shape=[2, 3], strides=[], offset=0)]}


def test_embedding_sdk_rejects_incomplete_native_descriptors():
    from omni_flow.data_flow.client.tmp import external_output_sources
    with pytest.raises(RuntimeError, match="source count changed"):
        external_output_sources(["embs"], "cpu", [])

def test_embedding_model_preparation_defines_ids_and_extent_before_both_phases():
    from omni_flow.compute_flow.llm.backends.sglang.request_cache import RequestCache
    import omni_flow_data_flow_v2_native as native
    captured = []
    model = SimpleNamespace(prepare_embedding_input_ids=lambda rows, aux: [[3, 3]],
        embedding_lookup=lambda rows, **kwargs: captured.append(rows) or torch.ones((2, 4)))
    cache = SimpleNamespace(model=model, run_device="cpu", cache_device="cpu", attn_tp_rank=0)
    outputs = RequestCache.embedding_tensors(cache, "r", [[]], dict(native_action="describe_embedding_outputs"))
    description = native.describe_embedding_tensors(outputs, None)
    assert description["specs"][0]["shape"] == [2]
    assert description["specs"][2]["shape"] == [2, 4]
    written = RequestCache.embedding_tensors(cache, "r", [[]], dict(native_action="write_embedding_outputs"))
    assert captured == [[[3, 3]], [[3, 3]]]
    assert written["input_ids"].tolist() == [3, 3]
    assert written["input_ids_offset"].tolist() == [0, 2]
    model.prepare_embedding_input_ids = lambda *_: [[True]]
    with pytest.raises(ValueError, match="token-ID rows"):
        RequestCache.embedding_tensors(cache, "r", [[]], {})
    assert len(captured) == 2
