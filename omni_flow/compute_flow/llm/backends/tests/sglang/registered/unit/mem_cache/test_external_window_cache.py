"""Actual SWA composition preserves external layer/head/storage identities."""

from types import SimpleNamespace
import pytest
import torch
from sglang.srt.integration import external_pool
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from omni_flow.compute_flow.llm.backends.sglang.slots import create_external_allocator

@pytest.mark.parametrize("world,rank,full_heads,swa_heads,expected_full,expected_swa", [
    (2, 1, 4, 2, [2, 3], [1]),
    (4, 3, 8, 2, [6, 7], [1]),
    (4, 0, 8, 2, [0, 1], [0]),
])
def test_actual_subpools_keep_independent_head_and_layer_geometry(
    monkeypatch, world, rank, full_heads, swa_heads, expected_full, expected_swa,
):
    allocations = {}
    config = SimpleNamespace(is_hybrid_swa=True, sliding_window_size=8,
        get_total_num_kv_heads=lambda: full_heads,
        get_swa_num_kv_heads=lambda size: max(1, swa_heads // size))

    def allocate(name, fields, layers, pages, page_size, heads, shape, dtype, device, **kw):
        layer, field = layers[0], fields[0]
        assert name == "kv_cache"
        assert heads == (expected_swa if layer in (0, 3) else expected_full)
        assert kw["sliding_window_size"] == (8 if layer in (0, 3) else None)
        assert kw["resource_group"]["kind"] == (
            "window_pages" if layer in (0, 3) else "token_pages")
        tensor = torch.full(((pages + 1) * page_size, len(heads), *shape),
                            7, dtype=dtype, device=device)
        allocations[layer, field] = tensor
        return tensor, pages

    cache = SimpleNamespace(model_config=config,
        model_runner=SimpleNamespace(model_config=config), attn_tp_group=SimpleNamespace(rank_in_group=rank, world_size=world),
        alloc_global_params=allocate)
    monkeypatch.setattr(external_pool, "initialized_external_cache", lambda: cache)
    from sglang.srt.runtime_context import get_parallel
    with get_parallel().override(attn_dcp_size=1):
        pool = SWAKVPool(size=16, size_swa=8, page_size=4, dtype=torch.float16,
        head_num=len(expected_full), head_dim=8,
        swa_head_num=len(expected_swa), swa_head_dim=16, swa_v_head_dim=12,
        swa_attention_layer_ids=[0, 3], full_attention_layer_ids=[1, 5],
        device="cpu", enable_alt_stream=False)
    assert pool.layers_mapping == {1: (0, False), 5: (1, False), 0: (0, True), 3: (1, True)}
    for subpool, layers, rows, width in (
        (pool.full_kv_pool, (1, 5), 20, 8),
        (pool.swa_kv_pool, (0, 3), 12, 16),
    ):
        assert subpool.external_layer_ids == layers
        assert subpool.k_buffer[0].shape[0::2] == (rows, width)
        for index, layer in enumerate(layers):
            for field in ("k_buffer", "v_buffer"):
                tensor = getattr(subpool, field)[index]
                assert tensor.data_ptr() == allocations[layer, field].data_ptr()
                # Mapping alone has no private grant yet, so even the shared
                # prefix must remain untouched. Sealed startup initializes
                # only the actual native reserve_padding receipt.
                assert torch.all(tensor == 7)
    assert external_pool._subpool_layout.get() is None


from omni_flow.compute_flow.llm.backends.tests.native_held_checkpoint_fixture import NativeHeldCheckpointFixture


class NativeWindowProjectionFixture(NativeHeldCheckpointFixture):
    page_size = 4
    window_size = 8
    token_page_count = 20  # Real native capacity for the 38-token test prompt.


def allocator(fixture, device="cpu"):
    pool = object.__new__(SWAKVPool)
    pool.size = fixture.token_page_count * 4
    pool.size_swa = fixture.window_page_count * 4
    pool.page_size, pool.device, pool.dtype = 4, device, torch.float32
    pool.full_kv_pool = SimpleNamespace(size=pool.size, page_size=4,
        external_physical_token_capacity=pool.size + 4, external_reserved_tokens=4)
    pool.swa_kv_pool = SimpleNamespace(size=pool.size_swa, page_size=4,
        external_sliding_window=8, external_resource_group="window:8",
        external_physical_token_capacity=pool.size_swa + 4, external_reserved_tokens=4)
    return create_external_allocator(pool)


def request(fixture):
    info, resident = fixture.writer(prefill=38)
    info["max_new_tokens"] = 0
    return fixture.admit(info)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA numerical window projection requires a device"))])
@pytest.mark.parametrize("coordinate", ["native", "content_with_padding_offset"])
def test_chunked_window_wrap_keeps_live_pages_distinct_and_uses_only_granted_slots(device, coordinate):
    # Host original readiness/ownership supplies fixed geometry. CUDA here is
    # ONLY a numerical index-table test, never a GPU MM fence claim.
    with NativeWindowProjectionFixture() as fixture:
        alloc, req = allocator(fixture, device), request(fixture)
        native_full = list(req.native_prepared_request.token_slots)
        window_slots, _ = req.native_prepared_request.window_slots("window:8")
        if coordinate == "content_with_padding_offset":
            info = req.input_extra_infos["omni_flow"]
            info["slots"] = [slot - 1 for slot in native_full]
            info["slot_token_offset"] = 4
        physical_window = torch.full((fixture.window_page_count * 4 + 4,), -1, dtype=torch.int64, device=device)
        for start, end in [(0, 12), (12, 24), (24, 36), (36, 37), (37, 38)]:
            full = alloc.map_extend([req], [start], [end], end - start)
            expected_full = torch.tensor([native_full[token // 4] * 4 + token % 4
                for token in range(start, end)], device=device)
            assert torch.equal(full, expected_full)
            physical_window[alloc.translate_loc_from_full_to_swa(full)] = torch.arange(start, end, device=device)
            for query in range(start, end):
                logical = list(range(max(0, query - 8), query + 1))
                actual = torch.tensor([native_full[token // 4] * 4 + token % 4 for token in logical], device=device)
                mapped = alloc.translate_loc_from_full_to_swa(actual)
                assert torch.equal(physical_window[mapped], torch.tensor(logical, device=device))
            logical = list(range(max(0, start - 8), end))
            live_full = torch.tensor([native_full[token // 4] * 4 + token % 4 for token in logical], device=device)
            mapped = alloc.translate_loc_from_full_to_swa(live_full)
            assert mapped.unique().numel() == len(logical)
            for token, index in zip(logical, mapped.tolist()):
                assert index == window_slots[(token // 4) % len(window_slots)] * 4 + token % 4
        assert alloc.get_kvcache().full_to_swa_index_mapping is alloc.full_to_swa_index_mapping
        assert not hasattr(alloc, "free_slots")
        fixture.finish(req)
        with pytest.raises(Exception, match="closed|prepared|admission"):
            req.native_prepared_request.window_slots("window:8")


def test_insufficient_workspace_fails_before_mutating_index_table():
    with NativeWindowProjectionFixture() as fixture:
        alloc, req = allocator(fixture), request(fixture)
        before = alloc.full_to_swa_index_mapping.clone()
        with pytest.raises(RuntimeError, match="cannot cover"):
            alloc.map_extend([req], [0], [38], 38)
        assert torch.equal(alloc.full_to_swa_index_mapping, before)
        fixture.finish(req)


def test_python_placement_dictionary_cannot_replace_original_native_window_slots():
    with NativeWindowProjectionFixture() as fixture:
        alloc, req = allocator(fixture), request(fixture)
        req.input_extra_infos["omni_flow"]["native_component_placements"] = [["untrusted old DTO"]]
        slots, _ = req.native_prepared_request.window_slots("window:8")
        full = alloc.map_extend([req], [0], [4], 4)
        assert alloc.translate_loc_from_full_to_swa(full).tolist() == list(range(slots[0] * 4, slots[0] * 4 + 4))
        # The remaining rejection is a real numerical Tensor capacity limit.
        alloc.swa_physical_capacity = 4
        before = alloc.full_to_swa_index_mapping.clone()
        with pytest.raises(ValueError, match="numerical physical pool"):
            alloc.map_decode([req], [4], 1)
        assert torch.equal(alloc.full_to_swa_index_mapping, before)
        fixture.finish(req)


@pytest.mark.parametrize("offset", [True, -4, 260])
def test_invalid_full_coordinate_offset_preserves_window_index_table(offset):
    with NativeWindowProjectionFixture() as fixture:
        alloc, req = allocator(fixture), request(fixture)
        req.input_extra_infos["omni_flow"]["slot_token_offset"] = offset
        before = alloc.full_to_swa_index_mapping.clone()
        with pytest.raises(ValueError):
            alloc.map_extend([req], [8], [12], 4)
        assert torch.equal(alloc.full_to_swa_index_mapping, before)
        fixture.finish(req)
