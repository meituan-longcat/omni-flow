"""Declared numerical layouts are immutable inputs, never MM view owners."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from omni_flow.compute_flow.llm.backends.sglang.forward_batch import _build_forward_batch
from omni_flow.compute_flow.llm.resident_forward_spec import (
    ForwardSpec, FORWARD_LAYOUT_FIELDS,
    _prepare_batch_tensors, normalize_forward_layouts,
)
from omni_flow.compute_flow.utils.paged_kv_slots import (
    prepare_token_mapping, remap_token_locations, remap_prepared_token_locations,
)
from omni_flow.data_flow.client.forward import external


def layout(prefix=(0, 5), extend=(3, 2), req=(2, 0)):
    return dict(forward_mode="extend", batch_size=len(prefix),
        seq_lens=[p + e for p, e in zip(prefix, extend)],
        extend_prefix_lens=list(prefix), extend_seq_lens=list(extend),
        req_pool_indices=list(req), capture_hidden_mode="all")


def test_prepared_layout_matches_fresh_batch_without_retaining_frame_inputs():
    declared = layout()
    tensors = _prepare_batch_tensors(declared, "cpu")
    runner = SimpleNamespace(req_to_token_pool=None, token_to_kv_pool=None, attn_backend=None)
    spec = ForwardSpec(input_ids_meta={}, output_meta={}, slot_ids_meta={}, **declared)
    ids, slots = torch.arange(5), torch.arange(10, 15)
    fresh = _build_forward_batch(spec, ids, slots, runner, "cpu")
    prepared = _build_forward_batch(spec, ids, slots, runner, "cpu", tensors)
    assert prepared is not fresh
    for name, value in tensors.items():
        if name in ("extend_seq_lens_cpu", "extend_prefix_lens_cpu"):
            assert getattr(fresh, name) == value.tolist()
            assert getattr(prepared, name) == value.tolist()
        else:
            torch.testing.assert_close(getattr(fresh, name), value)
            assert getattr(prepared, name) is value
    assert tensors["positions"].tolist() == [0, 1, 2, 5, 6]
    assert "input_ids" not in tensors and "out_cache_loc" not in tensors
    prepared.extra = {"step": 1}
    next_batch = _build_forward_batch(spec, ids + 1, slots, runner, "cpu", tensors)
    assert getattr(next_batch, "extra", None) is None
    assert next_batch.input_ids.tolist() == [1, 2, 3, 4, 5]


def test_layout_declarations_snapshot_and_reject_invalid_geometry():
    first = layout()
    declared = normalize_forward_layouts([first, layout(prefix=(1,), extend=(1,), req=(0,))])
    first["seq_lens"][0] = 999
    assert declared[0]["seq_lens"][0] == 3
    with pytest.raises(ValueError, match="duplicate"):
        normalize_forward_layouts([declared[0], declared[0]])
    with pytest.raises(ValueError, match="complete"):
        normalize_forward_layouts([dict(declared[0], unknown=1)])
    with pytest.raises(ValueError, match="seq_lens"):
        normalize_forward_layouts([first])


def test_wire_omits_only_explicit_prepared_fields():
    spec = ForwardSpec(input_ids_meta={"x": 1}, output_meta={}, slot_ids_meta={},
                       model_extras={"step": 2}, **layout())
    ordinary = spec.to_wire()
    assert all(name in ordinary for name in FORWARD_LAYOUT_FIELDS)
    spec.prepared_layout_index = 0
    wire = spec.to_wire()
    assert not set(FORWARD_LAYOUT_FIELDS).intersection(wire)
    assert "native_kv_slot_bindings" not in wire
    assert wire["model_extras"] == {"step": 2}
    assert wire["prepared_layout_index"] == 0


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_prepared_rank_mapping_preserves_bounds_checks(rank, dtype):
    bindings = dict(page_size=4, canonical=[2, 4, 9], by_rank={"0": [2, 4, 9], "1": [8, 3, 1]})
    mapping = prepare_token_mapping(bindings, rank, "cpu")
    tokens = torch.tensor([8, 10, 19, 38], dtype=dtype)
    torch.testing.assert_close(remap_prepared_token_locations(tokens, mapping),
                               remap_token_locations(tokens, bindings, rank))
    with pytest.raises(RuntimeError, match="outside"):
        remap_prepared_token_locations(torch.tensor([7], dtype=dtype), mapping)


def test_input_copy_uses_existing_destination_and_preserves_broadcast_layout(monkeypatch):
    source = torch.arange(6, dtype=torch.float32).reshape(2, 3).T.unsqueeze(0).expand(4, 3, 2)
    storage = torch.empty(6)
    target = storage.as_strided(source.shape, source.stride())
    monkeypatch.setattr(external, "grant_tensor", lambda *args: target)
    # The source is already owned by the packet until the actual copy fence.
    # A source-side to() would allocate a redundant cross-device intermediate.
    monkeypatch.setattr(torch.Tensor, "to", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("intermediate to")))
    stream, failure = external.NativeForwardPacket._copy_inputs(Mock(), [{}], [source], "cpu")
    assert stream is None and failure is None
    torch.testing.assert_close(source, target)


def test_output_copy_has_independent_storage_without_intermediate_clone(monkeypatch):
    source = torch.arange(8, dtype=torch.float32)[::2]
    monkeypatch.setattr(external, "grant_tensor", lambda *args: source)
    monkeypatch.setattr(torch.Tensor, "clone", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("intermediate clone")))
    result, stream, failure = external.NativeForwardPacket._copy_result(Mock(), {"device": "cpu", "specs": [{}]}, "cpu")
    assert stream is None and failure is None
    torch.testing.assert_close(result, source)
    source.fill_(-1)
    assert result.tolist() == [0, 2, 4, 6]


def test_worker_numerical_callback_receives_only_tensor_views_and_fixed_geometry(monkeypatch):
    # Layout hydration/anchor/override rejection now has Rust parser and real-MM
    # endpoint coverage. This test exercises only the actual numerical callback.
    from omni_flow.compute_flow.llm.backends.sglang import external_forward_cache as cache
    declared = layout(prefix=(0,), extend=(3,), req=(0,))
    tensors = _prepare_batch_tensors(declared, "cpu")
    output = torch.empty(3, dtype=torch.int64)
    seen = []
    def run(batch):
        seen.append(batch)
        assert batch.positions is tensors["positions"]
        assert not hasattr(batch, "_omni_native_worker_access")
        return SimpleNamespace(logits_output=SimpleNamespace(hidden_states=batch.input_ids + batch.extra["step"]))
    runner = SimpleNamespace(device="cpu", tp_rank=0, req_to_token_pool=None,
        token_to_kv_pool=None, attn_backend=SimpleNamespace(forward_metadata=None), forward=run)
    monkeypatch.setattr(cache.RequestCache, "_tp_worker", SimpleNamespace(model_runner=runner))
    monkeypatch.setattr(cache.RequestCache, "_tp_rank", 0)
    monkeypatch.delenv("OMNI_FLOW_EXTERNAL_FORWARD_PROFILE", raising=False)
    monkeypatch.delenv("OMNI_FLOW_CUDA_MODULE_PROFILE", raising=False)
    inputs = dict(geometry=dict(declared, rid="", output_rank=0, output_shape=[3]),
        input_ids=torch.arange(3), slot_ids=torch.arange(3), output=output,
        input_embeds=None, prefix_slot_ids=None, model_extras={"step": 2})
    cache.RequestCache._external_forward_compute(inputs, (tensors, None), object())
    assert output.tolist() == [2, 3, 4]
    inputs["model_extras"] = {"step": 9}
    cache.RequestCache._external_forward_compute(inputs, (tensors, None), object())
    assert output.tolist() == [9, 10, 11]
    assert seen[0] is not seen[1]
    assert not any(name.startswith("native_kv") for name in inputs["geometry"])


def test_prepared_planner_uses_frozen_mapping_and_rejects_owner_set_changes():
    import asyncio
    from omni_flow.compute_flow.diffusion.backends.sglang.paged_kv import SglangPagedKVPlanner, PagedKVPlannerError
    class Endpoint:
        async def forward(self, **kwargs):
            return kwargs
    endpoint = Endpoint()
    mapping = dict(page_size=4, canonical=[2], by_rank={"0": [2]})
    workspace = SimpleNamespace(slot_bindings=mapping)
    access = SimpleNamespace(remote=True)
    planner = object.__new__(SglangPagedKVPlanner)
    item = (workspace, endpoint, [("owner", access)])
    planner._workspaces = {"prepared": item}
    planner._owner_workspaces = {"owner": item}
    planner._slot_bindings = lambda *_: pytest.fail("prepared mapping was rebuilt inside compute")
    kwargs = asyncio.run(planner.forward_async([SimpleNamespace(owner_refs=(("owner", "session"),))], endpoint.forward))
    assert kwargs["native_kv_slot_bindings"] is mapping
    assert kwargs["prepared_workspace"] is workspace
    assert kwargs["native_kv_retained"]
    assert "native_kv_capabilities" not in kwargs
    with pytest.raises(PagedKVPlannerError, match="unprepared"):
        asyncio.run(planner.forward_async([SimpleNamespace(owner_refs=(("owner", "session"), ("new", "session")))], endpoint.forward))


def test_prepared_schema_keys_detect_mutation_of_adapter_dictionaries():
    from omni_flow.compute_flow.llm.resident_forward_spec import forward_layout_key, slot_binding_key
    declared = layout()
    frozen = forward_layout_key(declared)
    declared["extend_prefix_lens"][0] = 1
    assert forward_layout_key(declared) != frozen
    mapping = dict(page_size=4, canonical=[2], by_rank={"0": [2], "1": [5]})
    frozen = slot_binding_key(mapping)
    mapping["by_rank"]["1"][0] = 6
    assert slot_binding_key(mapping) != frozen


def test_sglang_reserved_request_row_is_not_overwritten_by_logical_row_zero():
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from omni_flow.compute_flow.llm.backends.sglang.forward_batch import _write_req_to_token
    pool = ReqToTokenPool(2, 8, 'cpu', False)
    pool.req_to_token[0].fill_(77)
    provider = SimpleNamespace(req_to_token_pool=pool, token_to_kv_pool_allocator=None)
    spec = ForwardSpec(input_ids_meta={}, output_meta={}, slot_ids_meta={},
                       **layout(prefix=(1,), extend=(1,), req=(0,)))
    prepared = _prepare_batch_tensors(layout(prefix=(1,), extend=(1,), req=(0,)), 'cpu')
    fb = _build_forward_batch(spec, torch.tensor([3]), torch.tensor([5]), provider, 'cpu', prepared)
    assert fb.req_pool_indices.tolist() == [1]
    assert prepared['req_pool_indices'].tolist() == [0]
    _write_req_to_token(spec, fb, torch.tensor([4]), provider)
    assert torch.all(pool.req_to_token[0] == 77)
    assert pool.req_to_token[1, :2].tolist() == [4, 5]
    invalid = ForwardSpec(input_ids_meta={}, output_meta={}, slot_ids_meta={},
                         **layout(prefix=(1,), extend=(1,), req=(2,)))
    with pytest.raises(ValueError, match='non-reserved'):
        _build_forward_batch(invalid, torch.tensor([3]), torch.tensor([5]), provider, 'cpu')
