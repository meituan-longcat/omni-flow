"""Regression tests for Phase 4 SGLang->OmniFlow convergence contracts."""

from __future__ import annotations

from types import SimpleNamespace
import torch


def test_create_tree_cache_delegates_to_adapter_external_prefix_cache():
    from sglang.srt.mem_cache.registry import create_tree_cache
    from omni_flow.compute_flow.llm.backends.sglang.external_prefix_cache import (
        OmniExternalPrefixCache,
    )

    class _FakeCache:
        def create_external_prefix_cache(self, params):
            return OmniExternalPrefixCache(params, self)

    params = SimpleNamespace(
        disable=False,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=SimpleNamespace(page_size=16, device=torch.device("cpu")),
        page_size=16,
        is_eagle=False,
        enable_kv_cache_events=False,
        enable_metrics=False,
    )
    ctx = SimpleNamespace(
        server_args=SimpleNamespace(enable_omni_kv_cache=True),
        params=params,
        tp_worker=SimpleNamespace(model_runner=SimpleNamespace(request_cache=_FakeCache())),
    )
    tree = create_tree_cache(ctx)
    assert isinstance(tree, OmniExternalPrefixCache)


def test_external_pool_delegates_readonly_token_pool_geometry_to_omniflow():
    from sglang.srt.integration.external_pool import TokenPoolGeometry, _map_fields
    from omni_flow.compute_flow.llm.backends.sglang.pool_binding import (
        bind_token_pool_geometry,
    )

    seen_geometries = []

    class _FakeCache:
        kv_page_stripe = None
        attn_tp_group = SimpleNamespace(world_size=1, rank_in_group=0)
        model_config = SimpleNamespace(get_total_num_kv_heads=lambda: 2)
        model_runner = SimpleNamespace(
            model_config=SimpleNamespace(
                is_hybrid_swa=False, linear_attn_registry_result=None
            )
        )

        def alloc_global_params(self, name, sub_names, layer_ids, pages, page_size, heads, post_shape, dtype, device, **kwargs):
            return torch.zeros((pages + 1) * page_size, len(heads), post_shape[0], dtype=dtype, device=device), pages

        def bind_token_pool(self, pool, geometry):
            seen_geometries.append(geometry)
            return bind_token_pool_geometry(self, pool, geometry)

    cache = _FakeCache()
    pool = SimpleNamespace(
        size=32,
        page_size=16,
        start_layer=0,
        layer_num=2,
        store_dtype=torch.bfloat16,
        device="cpu",
    )
    buffers = _map_fields(cache, pool, [("k_buffer", 8)], heads=[0, 1])
    assert len(seen_geometries) == 1
    assert isinstance(seen_geometries[0], TokenPoolGeometry)
    assert seen_geometries[0].layers == (0, 1)
    assert len(buffers["k_buffer"]) == 2
    assert pool.external_resource_group == "full"
    assert pool.external_physical_token_capacity == 48


def test_capacity_profile_delegation_and_state_layout_and_diagnostics_and_longcat(monkeypatch):
    from sglang.srt.integration.kv_capacity import CapacityProfile
    from sglang.srt.integration.diagnostics import (
        TokenizerDispatchTrace,
        register_dispatch_trace_factory,
    )
    from sglang.srt.configs.longcat_flash import LongcatFlashConfig
    from omni_flow.compute_flow.llm.backends.sglang.pool_binding import (
        negotiate_capacity_profile,
        prepare_capacity_profile,
    )
    from omni_flow.compute_flow.llm.backends.sglang.state_layout import state_partition

    restored = []
    fake_cache = SimpleNamespace(
        finalized_global_params_page_count=lambda **kw: 10,
        restored_global_params_resource_capacities=lambda **kw: [{"kind": "state_slots", "slots": 64}],
        negotiate_global_params_page_count=lambda **kw: 8,
    )
    prof = CapacityProfile(
        device="cuda:0",
        page_size=16,
        tp_rank=0,
        tp_size=1,
        pp_rank=0,
        pp_size=1,
        attn_dp_size=1,
        max_total_tokens=1024,
        has_mamba_config=True,
        configured_max_mamba_cache_size=64,
        restore_state_slots=restored.append,
        proposed_tokens=160,
    )
    assert prepare_capacity_profile(fake_cache, prof) == 160
    assert restored == [64]
    assert negotiate_capacity_profile(fake_cache, prof) == 128

    part = state_partition(SimpleNamespace(num_heads=8), (4, 16), field="temporal", rank=1, size=2)
    assert part == {"axis": 0, "full_size": 8, "ranges": [{"start": 4, "length": 4}]}

    monkeypatch.delenv("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS", raising=False)
    monkeypatch.setenv("SGLANG_TOKENIZER_DISPATCH_TRACE", "1")
    assert TokenizerDispatchTrace.start() is not None
    monkeypatch.delenv("SGLANG_TOKENIZER_DISPATCH_TRACE", raising=False)
    sentinel = object()
    register_dispatch_trace_factory(lambda: sentinel)
    try:
        assert TokenizerDispatchTrace.start() is sentinel
    finally:
        register_dispatch_trace_factory(None)

    cfg = LongcatFlashConfig(align_mllminfer_numerics=True)
    assert getattr(cfg, "align_mllminfer_numerics", False) is True


def test_bind_linear_states_delegates_state_partition_to_adapter(monkeypatch):
    from sglang.srt.integration import external_pool
    from omni_flow.compute_flow.llm.backends.sglang.state_layout import state_partition

    delegated = []

    class _FakeCache:
        enable_omni_kv_cache = True
        attn_tp_group = SimpleNamespace(rank_in_group=1, world_size=2)
        tp_group = attn_tp_group

        def state_partition(self, state_shape, shape, *, field, rank, size):
            delegated.append((field, rank, size))
            return state_partition(state_shape, shape, field=field, rank=rank, size=size)

        def register_linear_state_params(self, name, **kwargs):
            del name
            page_count = kwargs["page_count"]
            mid = kwargs["mid_shape"]
            local_len = len(kwargs["slice_names_list"][0])
            post = kwargs["post_shape"]
            return (
                torch.zeros((page_count + 1, *mid, local_len, *post), dtype=kwargs["dtype"]),
                page_count,
            )

    fake_cache = _FakeCache()
    monkeypatch.setattr(external_pool, "initialized_external_cache", lambda: fake_cache)

    pool = SimpleNamespace(size=4, device="cpu", mamba_layer_ids=[0, 2])
    cache_params = SimpleNamespace(
        shape=SimpleNamespace(
            conv=[(4, 3)],
            temporal=(4, 8),
            num_heads=8,
            conv_slice_axis=0,
            conv_shard_groups=[8],
        ),
        dtype=SimpleNamespace(conv=torch.bfloat16, temporal=torch.float32),
    )
    mapped = external_pool.bind_linear_states(pool, cache_params)
    assert len(mapped) == 2
    assert delegated == [("conv", 1, 2), ("temporal", 1, 2)]
    assert pool.external_checkpoint_partitions[("temporal", 0)]["ranges"] == [
        {"start": 4, "length": 4}
    ]
