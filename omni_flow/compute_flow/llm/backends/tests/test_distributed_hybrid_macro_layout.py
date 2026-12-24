"""Unit tests for shared distributed hybrid (Full/SWA/Linear) KV layout.

Covers both SGLang-style topologies (CP-TP group sharing, page-striped DCP, PP
uneven stages) and TokenSpeed `CacheArena` pool registration under pure `L1Block(P)`.
"""
from __future__ import annotations

import importlib.util
from types import SimpleNamespace
import pytest

from omni_flow.compute_flow.llm.distributed_hybrid_layout import (
    DistributedParallelTopology,
    align_hybrid_state_geometry,
    build_packed_container_manifest,
    resolve_component_parallel_domains,
)

_HAS_TOKENSPEED = importlib.util.find_spec("omni_flow.compute_flow.llm.backends.tokenspeed") is not None
_SKIP_NO_TOKENSPEED = pytest.mark.skipif(not _HAS_TOKENSPEED, reason="optional tokenspeed backend not installed")
if _HAS_TOKENSPEED:
    from omni_flow.compute_flow.llm.backends.tokenspeed.adapter import build_kv_pool_registration
else:
    build_kv_pool_registration = None


def test_resolve_domains_cp_tp_group_sharing_and_dcp_replicated_linear():
    # 1. SGLang CP-TP group sharing: Full runs CP, Linear shards over world TP (no redundancy).
    topo_share = DistributedParallelTopology(
        tp_size=4,
        tp_rank=3,
        attn_tp_size=1,
        attn_tp_rank=0,
        attn_cp_size=4,
        attn_cp_rank=3,
        attn_dcp_size=1,
        attn_dcp_rank=0,
        pp_size=2,
        pp_rank=1,
        enable_cp_tp_group_sharing=True,
    )
    domains = resolve_component_parallel_domains(topo_share, linear_num_heads=32)
    assert domains["full_attention"]["head_tp_size"] == 1
    assert domains["full_attention"]["token_shard"] == {"kind": "full"}
    assert domains["linear_state"]["head_tp_size"] == 4
    assert domains["linear_state"]["head_tp_rank"] == 3
    assert domains["linear_state"]["publish_owner"] is True

    # 2. DCP=2 x attn_tp=2 (tp=4), linear_num_heads=6 (divisible by attn_tp=2, not tp=4):
    #    Full uses cyclic token sharding; Linear falls back to attn_tp_replicated with rank0_only publish.
    topo_dcp_r0 = DistributedParallelTopology(
        tp_size=4, tp_rank=0, attn_tp_size=2, attn_tp_rank=0,
        attn_dcp_size=2, attn_dcp_rank=0, pp_size=1, pp_rank=0,
    )
    topo_dcp_r1 = DistributedParallelTopology(
        tp_size=4, tp_rank=1, attn_tp_size=2, attn_tp_rank=0,
        attn_dcp_size=2, attn_dcp_rank=1, pp_size=1, pp_rank=0,
    )
    d0 = resolve_component_parallel_domains(topo_dcp_r0, linear_num_heads=6)
    d1 = resolve_component_parallel_domains(topo_dcp_r1, linear_num_heads=6)
    assert d0["full_attention"]["token_shard"] == {"kind": "cyclic", "stride": 2, "first": 0}
    assert d1["full_attention"]["token_shard"] == {"kind": "cyclic", "stride": 2, "first": 1}
    assert d0["linear_state"]["head_tp_size"] == 2
    assert d0["linear_state"]["publish_owner"] is True
    assert d1["linear_state"]["publish_owner"] is False


def test_pp_uneven_stages_align_swa_and_checkpoint_geometry_to_logical_page():
    aligned = align_hybrid_state_geometry(
        compute_page_size=64,
        dcp_size=2,
        sliding_window_tokens=500,
        checkpoint_stride_tokens=2000,
    )
    assert aligned["logical_page_tokens"] == 64
    assert aligned["aligned_window_tokens"] == 512
    assert aligned["swa_pages_per_window"] == 8
    assert aligned["aligned_checkpoint_stride_tokens"] == 2048
    assert aligned["pages_per_checkpoint"] == 32


@_SKIP_NO_TOKENSPEED
def test_tokenspeed_registration_carries_distributed_domains_and_dcp_page_split():
    arena = SimpleNamespace(
        cache_group_page_counts={"full_0": 64, "linear_0": 16, "swa_0": 32},
        cache_group_specs=[
            SimpleNamespace(group_id="full_0", attn_kind="full_history", page_size=128),
            SimpleNamespace(group_id="linear_0", attn_kind="state", page_size=1),
            SimpleNamespace(group_id="swa_0", attn_kind="sliding_window", page_size=128),
        ],
        kv_page_size=128,
        allocated_device_bytes=512 * 1024 * 1024,
    )
    server_args = SimpleNamespace(tp_size=4, dp_size=1, pp_size=2, dcp_size=2)
    regs = build_kv_pool_registration(
        arena=arena,
        server_args=server_args,
        tp_rank=1,
        pp_rank=1,
    )
    by_id = {r.group_id: r for r in regs}
    # Under Pure L1Block(P) Per-Page Ownership, logical page == compute_page_size (128)
    assert by_id["full_0"].page_size == 128
    assert by_id["full_0"].num_pages == 64
    assert by_id["full_0"].pp_rank == 1 and by_id["full_0"].pp_size == 2
    assert by_id["full_0"].parallel_domain["token_shard"] == {"kind": "cyclic", "stride": 2, "first": 1}
    # Linear state stays non-cyclic and deduplicates publication on CP rank 1
    assert by_id["linear_0"].parallel_domain["token_shard"] == {"kind": "full"}
    assert by_id["linear_0"].parallel_domain["publish_owner"] is False
    # SWA follows Full logical page size (128) and token shard by default
    assert by_id["swa_0"].page_size == 128
    assert by_id["swa_0"].parallel_domain["token_shard"] == {"kind": "cyclic", "stride": 2, "first": 1}


def test_packed_container_manifest_builder_checks_bounds():
    manifest = build_packed_container_manifest(
        rank=0,
        container_bytes=256,
        fields=[
            (
                "layer.0.temporal",
                (4, 2),
                2,
                {"kind": "sharded", "axis": 0, "full_size": 8, "ranges": [{"start": 0, "length": 4}]},
            ),
            (
                "layer.0.aux",
                (4,),
                4,
                {"kind": "replicated"},
            ),
        ],
    )
    assert manifest["payload_bytes"] == 32
    assert manifest["fields"][0]["container_offset"] == 0
    assert manifest["fields"][1]["container_offset"] == 16

    with pytest.raises(ValueError, match="exceeds container_bytes"):
        build_packed_container_manifest(
            rank=0,
            container_bytes=16,
            fields=[("big", (16,), 2, {"kind": "replicated"})],
        )


def test_swa_window_checkpoint_partitions_export_and_skip_replicated():
    import types
    import torch
    from omni_flow.compute_flow.llm.backends.sglang.checkpoint_buffers import partitions

    cache = types.SimpleNamespace(
        model_runner=types.SimpleNamespace(req_to_token_pool=types.SimpleNamespace(mamba_pool=None)),
        _native_window_checkpoint_views={
            "window.512.layer.0.k_buffer": {
                "tensor": torch.empty((1024, 1, 256)),
                "window": 512,
                "page_size": 128,
                "group": "window:512",
                "heads": [1],
                "total_heads": 2,
                "replicated": False,
            },
            "window.512.layer.1.k_buffer": {
                "tensor": torch.empty((1024, 2, 256)),
                "window": 512,
                "page_size": 128,
                "group": "window:512",
                "heads": [0, 1],
                "total_heads": 2,
                "replicated": True,
            },
        },
    )
    exported = partitions(cache)
    assert exported == {
        "window.512.layer.0.k_buffer": {
            "axis": 1,
            "full_size": 2,
            "ranges": [{"start": 1, "length": 1}],
        },
        "window.512.layer.1.k_buffer": {
            "axis": 1,
            "full_size": 2,
            "ranges": [{"start": 0, "length": 2}],
            "replicated": True,
        },
    }


def test_sglang_linear_checkpoint_partitions_mark_non_owner_replicated(monkeypatch):
    import types
    from omni_flow.compute_flow.llm.backends.sglang import checkpoint_buffers, state_checkpoint

    monkeypatch.setattr(
        state_checkpoint,
        "linear_checkpoint_schema",
        lambda _pool: {"layer.0.temporal.0": {"shape": [2, 4], "dtype": "bfloat16"}},
    )
    pool = types.SimpleNamespace(
        external_checkpoint_partitions={
            ("temporal", 0): {"axis": 0, "full_size": 4, "ranges": [{"start": 0, "length": 2}]}
        }
    )
    owner_cache = types.SimpleNamespace(
        model_runner=types.SimpleNamespace(req_to_token_pool=types.SimpleNamespace(mamba_pool=pool)),
        _parallel_strategy={"component_domains": {"linear_state": {"publish_owner": True}}},
    )
    replica_cache = types.SimpleNamespace(
        model_runner=types.SimpleNamespace(req_to_token_pool=types.SimpleNamespace(mamba_pool=pool)),
        _parallel_strategy={"component_domains": {"linear_state": {"publish_owner": False}}},
    )
    assert "replicated" not in checkpoint_buffers.partitions(owner_cache)["layer.0.temporal.0"]
    assert checkpoint_buffers.partitions(replica_cache)["layer.0.temporal.0"]["replicated"] is True


def test_sglang_pp_generation_readiness_requires_stage_local_async_rpc_adapter():
    import types
    from omni_flow.compute_flow.llm.backends.sglang.request_bridge import validate_generation_readiness

    validate_generation_readiness(types.SimpleNamespace(pp_group=types.SimpleNamespace(world_size=1)))
    with pytest.raises(ValueError, match="pipeline resource-ready protocol"):
        validate_generation_readiness(types.SimpleNamespace(pp_group=types.SimpleNamespace(world_size=2)))
    validate_generation_readiness(
        types.SimpleNamespace(
            pp_group=types.SimpleNamespace(world_size=2),
            server_args=types.SimpleNamespace(async_rpc_adapter="omni_flow:NATIVE_ASYNC_RPC_ADAPTER"),
        )
    )


@_SKIP_NO_TOKENSPEED
def test_tokenspeed_canonicalize_aligns_kv_parallel_size_with_dcp():
    from omni_flow.compute_flow.llm.backends.tokenspeed.initialization import _canonicalize_backend_params

    bp = _canonicalize_backend_params({"tensor_parallel_size": 2, "dcp_size": 2})
    assert bp["decode_context_parallel_size"] == 2
    assert bp["kv_parallel_size"] == 2
    assert bp["attn_tp_size"] == 2
    assert bp["world_size"] == 2


def test_sglang_state_partition_supports_sharded_and_replicated_linear_states():
    import types
    from omni_flow.compute_flow.llm.backends.sglang.state_layout import state_partition

    # 1. Ordinary sharded temporal state (16 heads across TP2 -> 8 local heads).
    sharded_shape = types.SimpleNamespace(num_heads=16)
    p0 = state_partition(sharded_shape, (8, 128, 128), field="temporal", rank=0, size=2)
    p1 = state_partition(sharded_shape, (8, 128, 128), field="temporal", rank=1, size=2)
    assert p0 == {"axis": 0, "full_size": 16, "ranges": [{"start": 0, "length": 8}]}
    assert p1 == {"axis": 0, "full_size": 16, "ranges": [{"start": 8, "length": 8}]}

    # 2. Full replication across ranks (e.g. DCP-replicated or small-head model).
    rep = state_partition(sharded_shape, (16, 128, 128), field="temporal", rank=1, size=2)
    assert rep == {
        "axis": 0,
        "full_size": 16,
        "ranges": [{"start": 0, "length": 16}],
        "replicated": True,
    }

    # 3. Block-replicated heads when TP exceeds head count (2 heads across TP4).
    small_shape = types.SimpleNamespace(num_heads=2)
    r0 = state_partition(small_shape, (1, 64, 64), field="temporal", rank=0, size=4)
    r1 = state_partition(small_shape, (1, 64, 64), field="temporal", rank=1, size=4)
    r2 = state_partition(small_shape, (1, 64, 64), field="temporal", rank=2, size=4)
    r3 = state_partition(small_shape, (1, 64, 64), field="temporal", rank=3, size=4)
    assert r0 == r1 == {"axis": 0, "full_size": 2, "ranges": [{"start": 0, "length": 1}], "replicated": True}
    assert r2 == r3 == {"axis": 0, "full_size": 2, "ranges": [{"start": 1, "length": 1}], "replicated": True}


def test_distributed_parallel_topology_exports_explicit_data_flow_strategy_and_dcp_partition():
    topo = DistributedParallelTopology(
        tp_size=4,
        tp_rank=3,
        attn_tp_size=2,
        attn_tp_rank=1,
        attn_cp_size=1,
        attn_cp_rank=0,
        attn_dcp_size=2,
        attn_dcp_rank=1,
        pp_size=2,
        pp_rank=1,
        dp_size=2,
        dp_rank=1,
    )
    strategy = topo.to_parallel_strategy(
        linear_num_heads=16,
        config={"distributed_layout": {"sliding_window": {"parallel_mode": "replicated_tail"}}},
    )
    assert {k: v for k, v in strategy.items() if k != "component_domains"} == {
        "tp_size": 4,
        "tp_rank": 3,
        "attn_tp_size": 2,
        "attn_tp_rank": 1,
        "attn_cp_size": 1,
        "attn_cp_rank": 0,
        "attn_dcp_size": 2,
        "attn_dcp_rank": 1,
        "pp_size": 2,
        "pp_rank": 1,
        "dp_size": 2,
        "dp_rank": 1,
    }
    domains = strategy["component_domains"]
    assert domains["full_attention"]["token_shard"] == {"kind": "cyclic", "stride": 2, "first": 1}
    assert domains["full_attention"]["publish_owner"] is True
    assert domains["linear_state"]["token_shard"] == {"kind": "full"}
    assert domains["linear_state"]["head_tp_size"] == 4
    assert domains["linear_state"]["head_tp_rank"] == 3
    assert domains["sliding_window"]["token_shard"] == {"kind": "full"}
    assert domains["sliding_window"]["publish_owner"] is False
    from omni_flow.compute_flow.llm.distributed_hybrid_layout import should_publish_component_kind
    assert should_publish_component_kind(strategy, "full_attention") is True
    assert should_publish_component_kind(strategy, "linear_state") is True
    assert should_publish_component_kind(strategy, "sliding_window") is False
    assert topo.participant_rank() == 1 * (2 * 4) + 1 * 4 + 3
    assert topo.page_stripe() == {"stride": 2, "first": 1}


@_SKIP_NO_TOKENSPEED
def test_tokenspeed_allocate_regions_declares_explicit_parallel_strategy_and_opaque_tp_slices():
    from types import SimpleNamespace
    import torch
    from omni_flow.compute_flow.llm.backends.tokenspeed.mm_pool_lifecycle import (
        allocate_tokenspeed_external_regions,
    )

    captured = {}

    class _FakeManager:
        def configure_model_layout(self, tp_size, canonical_slices, **kwargs):
            captured["tp_size"] = tp_size
            captured["canonical_slices"] = canonical_slices
            captured["layout_kwargs"] = kwargs

        def alloc_global_params(self, name, **kwargs):
            captured["alloc_name"] = name
            captured["alloc_kwargs"] = kwargs
            return torch.zeros(4096, dtype=torch.uint8), 3

    cache = SimpleNamespace(
        config={"enable_omni_kv_cache": True},
        _params_manager=_FakeManager(),
    )
    server_args = SimpleNamespace(
        enable_omni_kv_cache=True,
        tp_size=2,
        pp_size=2,
        dp_size=1,
        dcp_size=2,
        mapping=SimpleNamespace(
            pp_rank=1,
            attn=SimpleNamespace(tp_rank=1, dp_rank=0, tp_size=2, kvp_size=2),
        ),
    )
    spec = SimpleNamespace(
        memory_plan=SimpleNamespace(
            num_lcm_blocks=3,
            prefix_granularity=16,
            groups=(SimpleNamespace(cache_blocks_per_lcm_block=1),),
        ),
        storage_plan=SimpleNamespace(
            regions=(SimpleNamespace(region_id="r0", placement="device", size_bytes=4096),),
        ),
    )
    regions = allocate_tokenspeed_external_regions(
        cache,
        spec=spec,
        server_args=server_args,
        device="cpu",
    )
    assert regions is not None and "r0" in regions
    assert captured["canonical_slices"] == [["tp1_rank0"]]
    assert captured["layout_kwargs"]["parallel_strategy"]["pp_rank"] == 1
    assert captured["layout_kwargs"]["parallel_strategy"]["attn_dcp_size"] == 2
    ts_domains = captured["layout_kwargs"]["parallel_strategy"]["component_domains"]
    assert ts_domains["full_attention"]["token_shard"] == {
        "kind": "cyclic",
        "stride": 2,
        "first": 1,
        "interleave_size": 16,
    }
    assert ts_domains["linear_state"]["token_shard"] == {"kind": "full"}
    assert ts_domains["linear_state"]["publish_owner"] is False
    assert captured["alloc_kwargs"]["slice_names_list"] == [["tp1_rank0"]]
    assert captured["alloc_kwargs"]["page_stripe"] == {
        "stride": 2,
        "first": 1,
    }
    # Under Pure L1Block(P) Per-Page Ownership, page_size stays exact kernel size 16.
    assert captured["alloc_kwargs"]["page_size"] == 16
    assert captured["alloc_kwargs"]["page_count"] == 3


@_SKIP_NO_TOKENSPEED
def test_tokenspeed_allocate_regions_uniform_page_and_dcp_page_stripe():
    from types import SimpleNamespace
    import torch
    from omni_flow.compute_flow.llm.backends.tokenspeed.mm_pool_lifecycle import (
        allocate_tokenspeed_external_regions,
    )

    captured = {}

    class _FakeManager:
        def configure_model_layout(self, tp_size, canonical_slices, **kwargs):
            captured["layout_kwargs"] = kwargs

        def alloc_global_params(self, name, **kwargs):
            captured["alloc_kwargs"] = kwargs
            return torch.zeros(9 * 1024, dtype=torch.uint8), kwargs["page_count"]

    cache = SimpleNamespace(
        config={"enable_omni_kv_cache": True},
        _params_manager=_FakeManager(),
    )
    server_args = SimpleNamespace(
        enable_omni_kv_cache=True,
        tp_size=2,
        pp_size=1,
        dp_size=1,
        dcp_size=2,
        mapping=SimpleNamespace(
            pp_rank=0,
            attn=SimpleNamespace(tp_rank=0, dp_rank=0, tp_size=2, kvp_size=2),
        ),
    )
    spec = SimpleNamespace(
        memory_plan=SimpleNamespace(
            num_lcm_blocks=8,
            prefix_granularity=32,
            groups=(SimpleNamespace(cache_blocks_per_lcm_block=1),),
        ),
        storage_plan=SimpleNamespace(
            regions=(SimpleNamespace(region_id="r0", placement="device", size_bytes=9 * 1024),),
        ),
    )
    regions = allocate_tokenspeed_external_regions(
        cache, spec=spec, server_args=server_args, device="cpu"
    )
    assert regions is not None and len(regions["r0"]) == 9 * 1024
    # Under Pure L1Block(P) Per-Page Ownership, page_size stays 32 directly
    assert captured["alloc_kwargs"]["page_size"] == 32
    assert captured["alloc_kwargs"]["page_count"] == 8
    assert captured["alloc_kwargs"]["first_n_token_for_dummy_output"] == 32
    assert captured["alloc_kwargs"]["page_stripe"] == {
        "stride": 2,
        "first": 0,
    }


def test_sglang_external_swa_allocator_uses_widened_index_capacity_under_dcp_and_decoupled_swa():
    from types import SimpleNamespace
    import torch
    from omni_flow.compute_flow.llm.backends.sglang.slots import (
        ExternalSWASlotAllocator,
        install_auxiliary_window_projection,
    )
    from omni_flow.compute_flow.llm.backends.slot_projection import SlotProjector

    # Full pool: 4 usable pages, widened index page_size=512 (DCP=2 => physical_page_size=256).
    # Widened index_token_capacity = (4 + 1) * 512 = 2560; physical_token_capacity = (4 + 1) * 256 = 1280.
    # SWA pool: dcp_replicated=True, swa_page_size=64, 16 usable pages => physical_capacity = 17 * 64 = 1088.
    registered = {}

    class _FakeSWAKVPool:
        def __init__(self):
            self.swa_req_ring_size = None
            self.swa_kv_pool = SimpleNamespace(
                external_sliding_window=256,
                external_logical_page_size=64,
                page_size=64,
                external_resource_group="window:256",
                size=16 * 64,
                external_physical_token_capacity=17 * 64,
                dcp_replicated=True,
            )

        def register_mapping(self, mapping):
            registered["mapping"] = mapping

    pool = _FakeSWAKVPool()
    alloc = ExternalSWASlotAllocator(
        size=4 * 512,
        page_size=512,
        dtype=torch.bfloat16,
        device="cpu",
        kvcache=pool,
        physical_token_capacity=5 * 256,
        reserved_tokens=512,
        index_token_capacity=5 * 512,
        physical_page_size=256,
        slot_projector=SlotProjector(page_size=512, device="cpu"),
    )
    # Must be sized to widened index_token_capacity + 1 (2561), NOT physical_token_capacity + 1 (1281).
    assert alloc.full_to_swa_index_mapping.shape == (5 * 512 + 1,)
    assert int(alloc.full_to_swa_index_mapping[-1].item()) == -1
    assert registered["mapping"] is alloc.full_to_swa_index_mapping
    assert alloc.swa_capacity_and_available(full_capacity=4 * 256, swa_capacity=alloc.size_swa + 32) == (
        (alloc.size, alloc.size),
        (alloc.size_swa, alloc.size_swa),
    )

    # Map tokens in full slot 3 & 4 (widened indices 1536..2560, well above physical_token_capacity=1280!).
    # Range [1536 - 256, 1792) = 512 tokens = 8 SWA pages of size 64.
    src, dst = alloc._slot_projector.expand_window_mapping(
        full_slot_tables=[[1, 2, 3, 4]],
        window_slot_tables=[[1, 2, 3, 4, 5, 6, 7, 8]],
        starts=[1536],
        ends=[1792],
        full_offsets=[0],
        window=256,
        reserved_tokens=512,
        full_physical_capacity=alloc.index_token_capacity,
        swa_physical_capacity=alloc.swa_physical_capacity,
        swa_page_size=alloc.swa_page_size,
    )
    assert src is not None and dst is not None
    assert int(src.max().item()) >= 5 * 256  # Proves widened indices exceed physical_token_capacity
    alloc.full_to_swa_index_mapping[src] = dst
    assert int(alloc.translate_loc_from_full_to_swa(src[0]).item()) == int(dst[0].item())

    # AuxiliaryWindowProjection must also size to widened index_token_capacity + 1.
    aux_pool = _FakeSWAKVPool()
    full_pad = SimpleNamespace(first_row=512, page_size=512)
    win_pad = SimpleNamespace(group_id="window:256", first_row=64)
    aux = install_auxiliary_window_projection(
        alloc, aux_pool, full_padding=full_pad, window_padding=win_pad
    )
    assert aux.full_to_swa_index_mapping.shape == (5 * 512 + 1,)
    assert int(aux.full_to_swa_index_mapping[512].item()) == 64
    assert int(aux.full_to_swa_index_mapping[-1].item()) == -1


def test_page_layout_interpreter_unifies_dense_and_striped_page_projections():
    from omni_flow.compute_flow.llm.backends.slot_projection import PageLayoutInterpreter

    # 1. Dense page (128 compute / DCP=1)
    dense = PageLayoutInterpreter.from_layout(compute_page_tokens=128)
    assert dense.kind == "dense_page"
    assert dense.logical_page_tokens == 128
    assert dense.physical_rows_per_page == 128
    assert dense.local_row_in_page(123) == 123
    assert dense.canonical_token_in_page(123) == 123
    assert dense.virtual_blocks_for_slot(1) == (1,)
    assert dense.virtual_blocks_for_slot(2) == (2,)

    # 2. Striped per-page DCP=2 on pure L1Block(64) page (canonical slot = s*2 + r)
    ts0 = PageLayoutInterpreter.from_layout(
        compute_page_tokens=64,
        page_stripe={"stride": 2, "first": 0},
    )
    ts1 = PageLayoutInterpreter.from_layout(
        compute_page_tokens=64,
        page_stripe={"stride": 2, "first": 1},
    )
    assert ts0.kind == "striped_page"
    assert ts0.logical_page_tokens == 64
    assert ts0.physical_rows_per_page == 64
    assert ts0.widened_index_capacity(4) == 5 * 128
    assert ts0.physical_token_capacity(4) == 5 * 64
    assert ts0.owns_page(0) and not ts0.owns_page(1)
    assert ts1.owns_page(1) and not ts1.owns_page(0)
    assert ts0.encode_canonical_slot(1) == 2 and ts0.decode_local_slot(2) == 1
    assert ts1.encode_canonical_slot(1) == 3 and ts1.decode_local_slot(3) == 1
    assert ts0.virtual_blocks_for_slot(2, virtual_dcp=True) == (1,)
    assert ts1.virtual_blocks_for_slot(3, virtual_dcp=True) == (2,)
    assert ts0.virtual_blocks_for_slot(4, virtual_dcp=True) == (3,)


@_SKIP_NO_TOKENSPEED
def test_tokenspeed_project_batch_block_table_under_dcp_uses_page_layout_interpreter():
    from types import SimpleNamespace
    from omni_flow.compute_flow.llm.backends.tokenspeed.request_cache import (
        TokenSpeedExternalRequestContext,
        TokenSpeedRequestCache,
    )

    # Pure L1Block(64) page-striped DCP=2: each logical page maps 1:1 to a single rank's physical block.
    arena = SimpleNamespace(
        cache_group_page_counts={"full": 128},
        cache_group_specs=[SimpleNamespace(group_id="full", attn_kind="full", page_size=64)],
        kv_page_size=64,
        allocated_device_bytes=64 * 1024 * 1024,
    )
    server_args = SimpleNamespace(
        dp_size=1,
        tp_size=2,
        dcp_size=2,
        kv_parallel_size=2,
        page_size=64,
        request_cache_config='{}',
    )
    cache = TokenSpeedRequestCache({})
    regs = cache.finalize_model_pools(arena=arena, server_args=server_args, tp_rank=1)
    assert regs[0].page_size == 64
    assert cache._page_layout_interpreter.kind == "striped_page"

    # Canonical widened slots for logical pages 0..4 under DCP=2:
    # page 0 -> rank 0 slot 1 -> c=2 -> v=1; page 1 -> rank 1 slot 1 -> c=3 -> v=2;
    # page 2 -> rank 0 slot 2 -> c=4 -> v=3; page 3 -> rank 1 slot 2 -> c=5 -> v=4.
    cache.register_request(TokenSpeedExternalRequestContext(rid="r-dcp", page_slots=(2, 3, 4, 5)))
    table = cache.project_batch_block_table(["r-dcp"], page_size=64)
    assert table.tolist() == [[1, 2, 3, 4]]
    short_table = cache.project_batch_block_table(["r-dcp"], page_size=64, max_blocks=1)
    assert short_table.tolist() == [[1]]
    partial_table = cache.project_batch_block_table(["r-dcp"], page_size=64, max_blocks=3)
    assert partial_table.tolist() == [[1, 2, 3]]


@_SKIP_NO_TOKENSPEED
def test_tokenspeed_mla_single_latent_head_under_kvp2_replicates_head_slice():
    from types import SimpleNamespace
    import torch
    from omni_flow.compute_flow.llm.backends.tokenspeed.mm_pool_lifecycle import (
        allocate_tokenspeed_external_regions,
    )

    seen = []
    for rank in (0, 1):
        captured = {}

        class _FakeManager:
            def configure_model_layout(self, tp_size, canonical_slices, **kwargs):
                captured["canonical_slices"] = canonical_slices

            def alloc_global_params(self, name, **kwargs):
                captured["slice_names_list"] = kwargs["slice_names_list"]
                captured["page_stripe"] = kwargs["page_stripe"]
                return torch.zeros(16384, dtype=torch.uint8), kwargs["page_count"]

        cache = SimpleNamespace(
            config={"enable_omni_kv_cache": True},
            _params_manager=_FakeManager(),
        )
        server_args = SimpleNamespace(
            enable_omni_kv_cache=True,
            tp_size=2,
            pp_size=1,
            dp_size=1,
            dcp_size=2,
            kv_parallel_size=2,
            mapping=SimpleNamespace(
                pp_rank=0,
                attn=SimpleNamespace(tp_rank=rank, dp_rank=0, tp_size=2, kvp_size=2),
            ),
        )
        spec = SimpleNamespace(
            memory_plan=SimpleNamespace(
                prefix_granularity=64,
                num_lcm_blocks=8,
                groups=(SimpleNamespace(tokens_per_parent=64),),
                fields=(SimpleNamespace(field_id="layer.0.latent_kv", shape=(64, 1, 576)),),
            ),
            storage_plan=SimpleNamespace(
                regions=(SimpleNamespace(region_id="r0", placement="device", size_bytes=9 * 1024),),
                fields=(SimpleNamespace(region_id="r0", field_id="layer.0.latent_kv"),),
            ),
        )
        allocate_tokenspeed_external_regions(
            cache, spec=spec, server_args=server_args, device="cpu"
        )
        seen.append(captured)

    assert seen[0]["canonical_slices"] == [["0"]]
    assert seen[0]["slice_names_list"] == [["0"]]
    assert seen[1]["slice_names_list"] == [["0"]]
    assert seen[0]["page_stripe"] == {"stride": 2, "first": 0}
    assert seen[1]["page_stripe"] == {"stride": 2, "first": 1}


@_SKIP_NO_TOKENSPEED
def test_tokenspeed_page_size_env_propagation_and_lead_bytes_alignment(monkeypatch):
    import os
    from types import SimpleNamespace
    import torch
    from omni_flow.compute_flow.llm.backends.tokenspeed.initialization import (
        TokenSpeedStartup,
    )
    from omni_flow.compute_flow.llm.backends.tokenspeed.mm_pool_lifecycle import (
        allocate_tokenspeed_external_regions,
    )
    from omni_flow.compute_flow.llm.backends.tokenspeed.request_cache import (
        TokenSpeedExternalRequestContext,
        TokenSpeedRequestCache,
    )

    monkeypatch.delenv("OMNI_FLOW_TOKENSPEED_ENABLE_OMNI_KV_CACHE", raising=False)
    monkeypatch.delenv("OMNI_FLOW_TOKENSPEED_PAGE_SIZE", raising=False)
    TokenSpeedRequestCache.reset_instance()
    try:
        server_args = SimpleNamespace(
            request_cache_config="{}",
            _tokenspeed_cli_args=[],
            page_size=128,
        )
        TokenSpeedStartup.bind_resources(server_args, None, has_kv=True)
        assert os.environ.get("OMNI_FLOW_TOKENSPEED_ENABLE_OMNI_KV_CACHE") == "1"
        assert os.environ.get("OMNI_FLOW_TOKENSPEED_PAGE_SIZE") == "128"
        assert "--disable-kvstore" in server_args._tokenspeed_cli_args
        assert "--disable-prefix-caching" in server_args._tokenspeed_cli_args
        assert "--retraction-snapshot-ratio" in server_args._tokenspeed_cli_args
        assert getattr(server_args, "retraction_snapshot_ratio", None) == 0.0
        assert getattr(server_args, "enable_prefix_caching", True) is False

        # Verify Compute-Flow 128-tok logical page over 64-tok TokenSpeed kernel blocks
        # for both even (8 -> lead_blocks=1, offset=0) and odd (9 -> lead_blocks=0, offset=1)
        # num_lcm_blocks without touching Data Flow.
        for num_lcm_blocks, exp_pages, exp_offset, exp_first_blocks in (
            (8, 4, 0, [1, 2, 3, 4]),
            (9, 4, 1, [2, 3, 4, 5]),
        ):
            captured = {}

            class _FakeManager:
                def configure_model_layout(self, tp_size, canonical_slices, **kwargs):
                    pass

                def alloc_global_params(self, name, **kwargs):
                    captured["alloc"] = kwargs
                    # Allocate exact MM buffer: (page_count + 1) * page_size * post_shape[0]
                    total = (kwargs["page_count"] + 1) * kwargs["page_size"] * kwargs["post_shape"][0]
                    buf = torch.arange(total, dtype=torch.uint8)
                    return buf, kwargs["page_count"]

            cache = TokenSpeedRequestCache({"enable_omni_kv_cache": True})
            cache._params_manager = _FakeManager()
            sa = SimpleNamespace(
                enable_omni_kv_cache=True,
                tp_size=1,
                pp_size=1,
                dp_size=1,
                dcp_size=1,
                page_size=128,
                mapping=SimpleNamespace(pp_rank=0, attn=SimpleNamespace(tp_rank=0, dp_rank=0, tp_size=1, kvp_size=1)),
            )
            bytes_per_block = 64 * 4
            spec = SimpleNamespace(
                memory_plan=SimpleNamespace(
                    num_lcm_blocks=num_lcm_blocks,
                    prefix_granularity=64,
                    groups=(SimpleNamespace(cache_blocks_per_lcm_block=1),),
                ),
                storage_plan=SimpleNamespace(
                    regions=(SimpleNamespace(region_id="r0", placement="device", size_bytes=(num_lcm_blocks + 1) * bytes_per_block),),
                ),
            )
            regions = allocate_tokenspeed_external_regions(cache, spec=spec, server_args=sa, device="cpu")
            assert captured["alloc"]["page_size"] == 128
            assert captured["alloc"]["page_count"] == exp_pages
            assert cache._mm_blocks_per_page == 2
            assert cache._mm_block_offset == exp_offset
            assert regions["r0"].storage_offset() == 0
            assert len(regions["r0"]) == (num_lcm_blocks + 1) * bytes_per_block
            cache.register_request(TokenSpeedExternalRequestContext(rid="r1", page_slots=(1, 2)))
            tbl = cache.project_batch_block_table(["r1"], page_size=64)
            assert tbl.tolist() == [exp_first_blocks]
    finally:
        TokenSpeedRequestCache.reset_instance()
        os.environ.pop("OMNI_FLOW_TOKENSPEED_ENABLE_OMNI_KV_CACHE", None)
        os.environ.pop("OMNI_FLOW_TOKENSPEED_PAGE_SIZE", None)


def test_sglang_linear_plus_dcp_preserves_disjoint_checkpoint_partitions_and_publish_owner():
    import types
    import torch
    from omni_flow.compute_flow.llm.backends.sglang.adapter import _resolve_linear_num_heads
    from omni_flow.compute_flow.llm.backends.sglang.checkpoint_buffers import partitions

    mc = types.SimpleNamespace(hf_text_config=types.SimpleNamespace(linear_num_value_heads=32))
    assert _resolve_linear_num_heads(mc) == 32

    # TP=2, attn_tp=2, DCP=2: Full uses cyclic token sharding, Linear shards across attn_tp=2 (disjoint!).
    # Neither rank may be force-marked `replicated=True` on its disjoint temporal/conv slice.
    for rank in (0, 1):
        strategy = DistributedParallelTopology(
            tp_size=2,
            tp_rank=rank,
            attn_tp_size=2,
            attn_tp_rank=rank,
            attn_dcp_size=2,
            attn_dcp_rank=rank,
        ).to_parallel_strategy(linear_num_heads=_resolve_linear_num_heads(mc))
        assert strategy["component_domains"]["linear_state"]["publish_owner"] is True
        pool = types.SimpleNamespace(
            size=8,
            mamba_cache=types.SimpleNamespace(),
            checkpoint_state_layers={},
            external_checkpoint_partitions={
                ("temporal", 0): {
                    "axis": 0,
                    "full_size": 32,
                    "ranges": [{"start": rank * 16, "length": 16}],
                }
            },
            _iter_transfer_state_entries=lambda: [
                ("temporal", torch.empty((9, 16, 128, 128)), None, 0)
            ],
        )
        # Avoid isinstance(pool, MambaPool) import check by patching _linear_checkpoint_entries
        import omni_flow.compute_flow.llm.backends.sglang.state_checkpoint as sc
        orig = sc._linear_checkpoint_entries
        sc._linear_checkpoint_entries = lambda p: {"layer.0.temporal.0": torch.empty((9, 16, 128, 128))}
        try:
            cache = types.SimpleNamespace(
                _parallel_strategy=strategy,
                model_runner=types.SimpleNamespace(req_to_token_pool=types.SimpleNamespace(mamba_pool=pool)),
                _native_window_checkpoint_views={},
            )
            parts = partitions(cache)
            assert parts["layer.0.temporal.0"] == {
                "axis": 0,
                "full_size": 32,
                "ranges": [{"start": rank * 16, "length": 16}],
            }
            assert "replicated" not in parts["layer.0.temporal.0"]
        finally:
            sc._linear_checkpoint_entries = orig


@_SKIP_NO_TOKENSPEED
def test_tokenspeed_hybrid_full_swa_linear_under_kvp2_aligns_logical_page_and_block_tables():
    import torch
    from omni_flow.compute_flow.llm.backends.tokenspeed.mm_pool_lifecycle import (
        allocate_tokenspeed_external_regions,
    )
    from omni_flow.compute_flow.llm.backends.tokenspeed.request_cache import (
        TokenSpeedExternalRequestContext,
        TokenSpeedRequestCache,
    )

    allocs = {}

    class _FakeManager:
        def configure_model_layout(self, tp_size, canonical_slices, **kwargs):
            pass

        def alloc_global_params(self, name, **kwargs):
            comp = kwargs["sub_names_list"][0][0]
            allocs[comp] = kwargs
            phys_rows = (kwargs["page_count"] + 1) * kwargs["page_size"]
            total = phys_rows * kwargs["post_shape"][0]
            return torch.zeros(total, dtype=torch.uint8), kwargs["page_count"]

    cache = TokenSpeedRequestCache({"enable_omni_kv_cache": True})
    cache._params_manager = _FakeManager()
    server_args = SimpleNamespace(
        enable_omni_kv_cache=True,
        tp_size=2,
        pp_size=1,
        dp_size=1,
        dcp_size=2,
        kv_parallel_size=2,
        page_size=64,
        mapping=SimpleNamespace(
            pp_rank=0,
            attn=SimpleNamespace(tp_rank=1, dp_rank=0, tp_size=2, kvp_size=2),
        ),
    )
    # Hybrid model: Full (KVP-sharded, shard_count=2), SWA (replicated, shard_count=1), Linear (state, shard_count=1)
    num_lcm_blocks = 8
    bpb = 64 * 8
    spec = SimpleNamespace(
        cache_group_specs=(
            SimpleNamespace(group_id="full", attn_kind="full_history", shard_count=2, page_size=64),
            SimpleNamespace(group_id="swa", attn_kind="sliding_window", shard_count=1, page_size=64),
            SimpleNamespace(group_id="lin", attn_kind="state", shard_count=1, page_size=1),
        ),
        memory_plan=SimpleNamespace(
            num_lcm_blocks=num_lcm_blocks,
            prefix_granularity=64,
            groups=(
                SimpleNamespace(group_id="full", cache_blocks_per_lcm_block=1),
                SimpleNamespace(group_id="swa", cache_blocks_per_lcm_block=1),
                SimpleNamespace(group_id="lin", cache_blocks_per_lcm_block=1),
            ),
            fields=(
                SimpleNamespace(field_id="layer.0.full_kv", group_id="full", shape=(64, 1, 8)),
                SimpleNamespace(field_id="layer.1.swa_kv", group_id="swa", shape=(64, 1, 8)),
                SimpleNamespace(field_id="layer.2.ssm", group_id="lin", shape=(1, 1, 512)),
            ),
        ),
        storage_plan=SimpleNamespace(
            regions=(
                SimpleNamespace(region_id="r_full", placement="device", size_bytes=(num_lcm_blocks + 1) * bpb),
                SimpleNamespace(region_id="r_swa", placement="device", size_bytes=(num_lcm_blocks + 1) * bpb),
                SimpleNamespace(region_id="r_lin", placement="device", size_bytes=(num_lcm_blocks + 1) * bpb),
            ),
            fields=(
                SimpleNamespace(region_id="r_full", field_id="layer.0.full_kv"),
                SimpleNamespace(region_id="r_swa", field_id="layer.1.swa_kv"),
                SimpleNamespace(region_id="r_lin", field_id="layer.2.ssm"),
            ),
        ),
    )
    regions = allocate_tokenspeed_external_regions(cache, spec=spec, server_args=server_args, device="cpu")
    assert regions is not None and len(regions) == 3
    # Full: KVP-sharded L1Block(64) with page_stripe=(2, 1), 8 pages
    assert allocs["layer.0.full_kv"]["page_size"] == 64
    assert allocs["layer.0.full_kv"]["page_count"] == 8
    assert allocs["layer.0.full_kv"]["page_stripe"] == {"stride": 2, "first": 1}
    # SWA: replicated L1Block(64) (NO page_stripe!), 8 pages, independent window_pages group
    assert allocs["layer.1.swa_kv"]["page_size"] == 64
    assert allocs["layer.1.swa_kv"]["page_count"] == 8
    assert "page_stripe" not in allocs["layer.1.swa_kv"]
    assert allocs["layer.1.swa_kv"]["resource_group"]["kind"] == "window_pages"
    assert regions["r_swa"].storage_offset() == 0
    # Linear state: page_size=1, NO page_stripe!
    assert allocs["layer.2.ssm"]["page_size"] == 1
    assert allocs["layer.2.ssm"]["page_count"] == 8
    assert "page_stripe" not in allocs["layer.2.ssm"]

    # Block table override decodes canonical widened slots (2, 3, 4, 5) -> virtual blocks [1, 2, 3, 4] for Full!
    cache._group_attn_kinds = {"full": "full_history", "swa": "sliding_window", "lin": "state"}
    cache._group_shard_counts = {"full": 2, "swa": 1, "lin": 1}
    cache._group_packing = {"full": 1, "swa": 1, "lin": 1}
    cache._dcp_size = 2
    cache._arena_registrations = [SimpleNamespace(compute_page_size=64, page_size=64)]
    cache.register_request(TokenSpeedExternalRequestContext(rid="r1", page_slots=(2, 3, 4, 5)))
    bt_gpu = {
        "full": torch.zeros((1, 4), dtype=torch.int32),
        "swa": torch.zeros((1, 4), dtype=torch.int32),
        "lin": torch.full((1, 1), 7, dtype=torch.int32),
    }
    out_gpu, _ = cache.override_batch_block_tables(rids=["r1"], block_tables=bt_gpu, block_tables_cpu=bt_gpu, device="cpu")
    assert out_gpu["full"].tolist() == [[1, 2, 3, 4]]
    assert out_gpu["swa"].tolist() == [[2, 3, 4, 5]]
    assert out_gpu["lin"].tolist() == [[7]]


def test_validate_hybrid_page_and_dcp_constraints_enforces_kernel_limits_and_linear_packing():
    from omni_flow.compute_flow.llm.distributed_hybrid_layout import (
        validate_hybrid_page_and_dcp_constraints,
    )

    # Valid page-level DCP on Triton/FlashMLA/TRTLLM-MHA with Linear state.
    res = validate_hybrid_page_and_dcp_constraints(
        attention_backend="triton",
        compute_page_size=64,
        dcp_size=2,
        dcp_interleave_size=64,
        has_linear_state=True,
        linear_chunk_size=64,
        checkpoint_stride_tokens=512,
    )
    assert res["logical_page_tokens"] == 64
    assert res["zero_copy_direct_slice"] is True

    # FlashMLA / TRTLLM-MLA / DSA cap page_size at 64.
    for backend in ("flashmla", "trtllm_mla", "dsa"):
        with pytest.raises(ValueError, match="only supports compute_page_size"):
            validate_hybrid_page_and_dcp_constraints(
                attention_backend=backend,
                compute_page_size=128,
                dcp_size=2,
                dcp_interleave_size=128,
            )

    # Merging Linear state into a large attention page exceeding kernel max fails clearly.
    with pytest.raises(ValueError, match="exceeds attention_backend='trtllm_mha' max supported page_size"):
        validate_hybrid_page_and_dcp_constraints(
            attention_backend="trtllm_mha",
            compute_page_size=128,
            dcp_size=1,
            has_linear_state=True,
            linear_chunk_size=64,
            checkpoint_stride_tokens=512,
            linear_packed_target_page_tokens=512,
        )

    # CuteDSL MLA does not yet support page-level DCP (interleave > 1).
    with pytest.raises(ValueError, match="does not support page-level DCP"):
        validate_hybrid_page_and_dcp_constraints(
            attention_backend="cutedsl_mla",
            compute_page_size=64,
            dcp_size=2,
            dcp_interleave_size=64,
        )

    # Linear checkpoint stride must be a multiple of logical_page_tokens (64).
    with pytest.raises(ValueError, match="must be a multiple of logical_page_tokens"):
        validate_hybrid_page_and_dcp_constraints(
            attention_backend="triton",
            compute_page_size=64,
            dcp_size=2,
            dcp_interleave_size=64,
            has_linear_state=True,
            checkpoint_stride_tokens=100,
        )


def test_sglang_bind_resources_auto_defaults_dcp_interleave_to_page_size():
    from types import SimpleNamespace
    from omni_flow.compute_flow.llm.backends.sglang.initialization import SglangStartup

    class _FakeServerArgs:
        def __init__(self, *, dcp_size, page_size, dcp_interleave_size=None):
            self.dcp_size = dcp_size
            self.page_size = page_size
            self.dcp_interleave_size = dcp_interleave_size
            self.async_rpc_adapter = None

    import sys
    import types

    # Provide minimal resolving_view shim when sglang is not on sys.path in light unit runs.
    injected = False
    if "sglang.srt.arg_groups.overrides" not in sys.modules:
        for mod_name in ("sglang", "sglang.srt", "sglang.srt.arg_groups", "sglang.srt.arg_groups.overrides"):
            if mod_name not in sys.modules:
                sys.modules[mod_name] = types.ModuleType(mod_name)
        sys.modules["sglang.srt.arg_groups.overrides"].resolving_view = lambda sa: sa
        injected = True
    try:
        sa_auto = _FakeServerArgs(dcp_size=2, page_size=64, dcp_interleave_size=None)
        SglangStartup.bind_resources(sa_auto, None, has_kv=True)
        assert sa_auto.dcp_interleave_size == 64

        # Explicit value must be preserved so request_cache strict validation can reject bad values.
        sa_explicit = _FakeServerArgs(dcp_size=2, page_size=64, dcp_interleave_size=1)
        SglangStartup.bind_resources(sa_explicit, None, has_kv=True)
        assert sa_explicit.dcp_interleave_size == 1

        # Non-KV or DCP=1 must remain untouched.
        sa_no_kv = _FakeServerArgs(dcp_size=2, page_size=64, dcp_interleave_size=None)
        SglangStartup.bind_resources(sa_no_kv, None, has_kv=False)
        assert sa_no_kv.dcp_interleave_size is None
    finally:
        if injected:
            for mod_name in ("sglang.srt.arg_groups.overrides", "sglang.srt.arg_groups", "sglang.srt", "sglang"):
                sys.modules.pop(mod_name, None)


def test_orthogonal_cp_and_dcp_topology_coordinates():
    from types import SimpleNamespace
    from omni_flow.compute_flow.llm.distributed_hybrid_layout import (
        DistributedParallelTopology,
    )

    server_args = SimpleNamespace(tp_size=8, attn_cp_size=2, attn_dcp_size=2, pp_size=1, dp_size=1)
    coords = set()
    for tp_rank in range(8):
        topo = DistributedParallelTopology.from_server_args(server_args, tp_rank=tp_rank)
        assert topo.attn_tp_size == 2
        assert topo.attn_cp_size == 2
        assert topo.attn_dcp_size == 2
        coords.add((topo.attn_tp_rank, topo.attn_cp_rank, topo.attn_dcp_rank))
    assert len(coords) == 8


@_SKIP_NO_TOKENSPEED
def test_tokenspeed_qcp16_kvp8_redundant_replicas_with_independent_linear_tp8_and_swa():
    import torch
    from types import SimpleNamespace
    from omni_flow.compute_flow.llm.distributed_hybrid_layout import (
        DistributedParallelTopology,
    )
    from omni_flow.compute_flow.llm.backends.tokenspeed.mm_pool_lifecycle import (
        allocate_tokenspeed_external_regions,
    )
    from omni_flow.compute_flow.llm.backends.tokenspeed.request_cache import (
        TokenSpeedRequestCache,
    )

    num_lcm_blocks = 8
    bpb = 64 * 8
    spec = SimpleNamespace(
        cache_group_specs=(
            SimpleNamespace(group_id="full", attn_kind="full_history", shard_count=8, page_size=64),
            SimpleNamespace(group_id="swa", attn_kind="sliding_window", shard_count=1, page_size=64),
            SimpleNamespace(group_id="lin", attn_kind="state", shard_count=1, page_size=1),
        ),
        memory_plan=SimpleNamespace(
            num_lcm_blocks=num_lcm_blocks,
            prefix_granularity=64,
            groups=(
                SimpleNamespace(group_id="full", cache_blocks_per_lcm_block=1),
                SimpleNamespace(group_id="swa", cache_blocks_per_lcm_block=1),
                SimpleNamespace(group_id="lin", cache_blocks_per_lcm_block=1),
            ),
            fields=(
                SimpleNamespace(field_id="layer.0.full_kv", group_id="full", shape=(64, 1, 576)),
                SimpleNamespace(field_id="layer.1.swa_kv", group_id="swa", shape=(64, 1, 576)),
                SimpleNamespace(field_id="layer.2.ssm", group_id="lin", shape=(4, 16, 8)),
            ),
        ),
        storage_plan=SimpleNamespace(
            regions=(
                SimpleNamespace(region_id="r_full", placement="device", size_bytes=(num_lcm_blocks + 1) * bpb),
                SimpleNamespace(region_id="r_swa", placement="device", size_bytes=(num_lcm_blocks + 1) * bpb),
                SimpleNamespace(region_id="r_lin", placement="device", size_bytes=(num_lcm_blocks + 1) * bpb),
            ),
            fields=(
                SimpleNamespace(region_id="r_full", field_id="layer.0.full_kv"),
                SimpleNamespace(region_id="r_swa", field_id="layer.1.swa_kv"),
                SimpleNamespace(region_id="r_lin", field_id="layer.2.ssm"),
            ),
        ),
    )

    per_rank_allocs = {}
    per_rank_strategy = {}
    for rank in (0, 3, 7, 8, 11, 15):
        allocs = {}
        configured = {}

        class _FakeManager:
            def configure_model_layout(self, tp_size, canonical_slices, **kwargs):
                configured["tp_size"] = tp_size
                configured["canonical_slices"] = canonical_slices
                configured["parallel_strategy"] = kwargs["parallel_strategy"]

            def alloc_global_params(self, name, **kwargs):
                comp = kwargs["sub_names_list"][0][0]
                allocs[comp] = kwargs
                phys_rows = (kwargs["page_count"] + 1) * kwargs["page_size"]
                local_slice_count = len(kwargs["slice_names_list"][0])
                total = phys_rows * local_slice_count * kwargs["post_shape"][0]
                return torch.zeros(total, dtype=torch.uint8), kwargs["page_count"]

        cache = TokenSpeedRequestCache({"enable_omni_kv_cache": True})
        cache._params_manager = _FakeManager()
        server_args = SimpleNamespace(
            enable_omni_kv_cache=True,
            tp_size=16,
            pp_size=1,
            dp_size=1,
            page_size=64,
            mapping=SimpleNamespace(
                pp_rank=0,
                attn=SimpleNamespace(
                    tp_rank=rank,
                    dp_rank=0,
                    tp_size=16,
                    qcp_size=16,
                    qcp_rank=rank,
                    kvp_size=8,
                    kvp_rank=rank % 8,
                    kvp_replica_rank=rank // 8,
                    head_tp_size=1,
                    head_tp_rank=0,
                ),
                linear_attn=SimpleNamespace(
                    tp_size=8,
                    tp_rank=rank % 8,
                    dp_size=2,
                    dp_rank=rank // 8,
                ),
            ),
        )
        topo = DistributedParallelTopology.from_server_args(server_args, tp_rank=rank)
        assert topo.attn_cp_size == 16
        assert topo.attn_dcp_size == 8
        assert topo.attn_dcp_rank == rank % 8
        assert topo.kvp_replica_size == 2
        assert topo.kvp_replica_rank == rank // 8
        assert topo.effective_attn_head_tp_size() == 1
        assert topo.effective_linear_tp_size() == 8
        assert topo.effective_linear_tp_rank() == rank % 8

        regions = allocate_tokenspeed_external_regions(cache, spec=spec, server_args=server_args, device="cpu")
        assert regions is not None and len(regions) == 3
        assert configured["canonical_slices"] == [["0"]]
        per_rank_allocs[rank] = allocs
        per_rank_strategy[rank] = configured["parallel_strategy"]

    # Node 0 (ranks 0..7) and Node 1 (ranks 8..15) are redundant KVP8 replicas:
    # Full attention declares identical `slice_names_list=[["0"]]` and matching stripe (8, r%8).
    for r0, r1 in ((0, 8), (3, 11), (7, 15)):
        assert per_rank_allocs[r0]["layer.0.full_kv"]["slice_names_list"] == [["0"]]
        assert per_rank_allocs[r1]["layer.0.full_kv"]["slice_names_list"] == [["0"]]
        assert per_rank_allocs[r0]["layer.0.full_kv"]["page_stripe"] == {"stride": 8, "first": r0 % 8}
        assert per_rank_allocs[r1]["layer.0.full_kv"]["page_stripe"] == {"stride": 8, "first": r1 % 8}
        assert per_rank_allocs[r0]["layer.0.full_kv"]["resource_group"]["kind"] == "token_pages"
        # SWA is replicated across KVP ranks with window_pages and no page_stripe.
        assert per_rank_allocs[r0]["layer.1.swa_kv"]["slice_names_list"] == [["0"]]
        assert "page_stripe" not in per_rank_allocs[r0]["layer.1.swa_kv"]
        assert per_rank_allocs[r0]["layer.1.swa_kv"]["resource_group"]["kind"] == "window_pages"
        # Linear state uses topology-agnostic semantic head slices ("0".."31") so
        # cross-TP linear reshard (e.g. linear_tp=8 <-> linear_tp=4) shares one canonical digest.
        expected_lin_canon = [[str(i) for i in range(32)]]
        assert per_rank_allocs[r0]["layer.2.ssm"]["resource_group"]["kind"] == "state_slots"
        assert per_rank_allocs[r0]["layer.2.ssm"]["page_size"] == 1
        assert "page_stripe" not in per_rank_allocs[r0]["layer.2.ssm"]
        assert per_rank_allocs[r0]["layer.2.ssm"]["canonical_slice_names_list"] == expected_lin_canon
        expected_local = [str((r0 % 8) * 4 + j) for j in range(4)]
        assert per_rank_allocs[r0]["layer.2.ssm"]["slice_names_list"] == [expected_local]
        assert per_rank_allocs[r1]["layer.2.ssm"]["slice_names_list"] == [expected_local]
        # Node 0 is publish_owner; Node 1 is redundant replica.
        assert per_rank_strategy[r0]["component_domains"]["full_attention"]["publish_owner"] is True
        assert per_rank_strategy[r1]["component_domains"]["full_attention"]["publish_owner"] is False
        assert per_rank_strategy[r0]["component_domains"]["linear_state"]["publish_owner"] is True
        assert per_rank_strategy[r1]["component_domains"]["linear_state"]["publish_owner"] is False

    # Verify linear_tp=4 consumer (8 local heads per rank) gets IDENTICAL canonical slices ("0".."31").
    allocs_tp4 = {}
    class _FakeManagerTp4:
        def configure_model_layout(self, tp_size, canonical_slices, **kwargs):
            pass
        def alloc_global_params(self, name, **kwargs):
            comp = kwargs["sub_names_list"][0][0]
            allocs_tp4[comp] = kwargs
            phys_rows = (kwargs["page_count"] + 1) * kwargs["page_size"]
            total = phys_rows * len(kwargs["slice_names_list"][0]) * kwargs["post_shape"][0]
            return torch.zeros(total, dtype=torch.uint8), kwargs["page_count"]
    spec_tp4 = SimpleNamespace(
        cache_group_specs=(SimpleNamespace(group_id="lin", attn_kind="state", shard_count=1, page_size=1),),
        memory_plan=SimpleNamespace(
            num_lcm_blocks=num_lcm_blocks,
            prefix_granularity=64,
            groups=(SimpleNamespace(group_id="lin", cache_blocks_per_lcm_block=1),),
            fields=(
                SimpleNamespace(field_id="layer.2.ssm", group_id="lin", shape=(8, 16, 8)),
                SimpleNamespace(field_id="layer.2.conv", group_id="lin", shape=(512, 3)),
            ),
        ),
        storage_plan=SimpleNamespace(
            regions=(
                SimpleNamespace(region_id="r_lin", placement="device", size_bytes=(num_lcm_blocks + 1) * (bpb * 2)),
                SimpleNamespace(region_id="r_conv", placement="device", size_bytes=(num_lcm_blocks + 1) * (512 * 3 * 2)),
            ),
            fields=(
                SimpleNamespace(region_id="r_lin", field_id="layer.2.ssm"),
                SimpleNamespace(region_id="r_conv", field_id="layer.2.conv"),
            ),
        ),
    )
    cache_tp4 = TokenSpeedRequestCache({"enable_omni_kv_cache": True})
    cache_tp4._params_manager = _FakeManagerTp4()
    args_tp4 = SimpleNamespace(
        enable_omni_kv_cache=True, tp_size=4, pp_size=1, dp_size=1, page_size=64,
        mapping=SimpleNamespace(
            pp_rank=0,
            attn=SimpleNamespace(tp_rank=1, dp_rank=0, tp_size=4, qcp_size=1, qcp_rank=0, kvp_size=1, kvp_rank=0, head_tp_size=4, head_tp_rank=1),
            linear_attn=SimpleNamespace(tp_size=4, tp_rank=1, dp_size=1, dp_rank=0),
        ),
    )
    allocate_tokenspeed_external_regions(cache_tp4, spec=spec_tp4, server_args=args_tp4, device="cpu")
    assert allocs_tp4["layer.2.ssm"]["canonical_slice_names_list"] == [[str(i) for i in range(32)]]
    assert allocs_tp4["layer.2.ssm"]["slice_names_list"] == [[str(8 + j) for j in range(8)]]
    assert allocs_tp4["layer.2.conv"]["canonical_slice_names_list"] == [[f"lin_tp4_rank{i}" for i in range(4)]]
    assert allocs_tp4["layer.2.conv"]["slice_names_list"] == [["lin_tp4_rank1"]]


def test_distributed_parallel_topology_participant_rank_and_kvp_replica_formulas():
    from types import SimpleNamespace
    from omni_flow.compute_flow.llm.distributed_hybrid_layout import (
        DistributedParallelTopology,
    )

    # Multi-DP with pp_size == 1 must distinguish dp_rank in participant_rank().
    dp0 = DistributedParallelTopology(tp_size=4, tp_rank=2, dp_size=2, dp_rank=0, pp_size=1, pp_rank=0)
    dp1 = DistributedParallelTopology(tp_size=4, tp_rank=2, dp_size=2, dp_rank=1, pp_size=1, pp_rank=0)
    assert dp0.participant_rank() == 2
    assert dp1.participant_rank() == 6

    # TokenSpeed attn_tp=8, head_tp=2, kvp=4 => effective_kv_world=8 => zero redundant KV replicas.
    args_no_rep = SimpleNamespace(
        tp_size=8, pp_size=1, dp_size=1,
        mapping=SimpleNamespace(
            pp_rank=0,
            attn=SimpleNamespace(tp_size=8, tp_rank=5, qcp_size=4, qcp_rank=1, kvp_size=4, kvp_rank=1, head_tp_size=2, head_tp_rank=1),
        ),
    )
    topo_no_rep = DistributedParallelTopology.from_server_args(args_no_rep, tp_rank=5)
    assert topo_no_rep.kvp_replica_size == 1
    assert topo_no_rep.kvp_replica_rank == 0

    # TokenSpeed MLA QCP=4, KVP=1, head_tp=1 => 4x KV replication across ranks 0..3.
    args_qcp4 = SimpleNamespace(
        tp_size=4, pp_size=1, dp_size=1,
        mapping=SimpleNamespace(
            pp_rank=0,
            attn=SimpleNamespace(tp_size=4, tp_rank=3, qcp_size=4, qcp_rank=3, kvp_size=1, kvp_rank=0, head_tp_size=1, head_tp_rank=0),
        ),
    )
    topo_qcp4 = DistributedParallelTopology.from_server_args(args_qcp4, tp_rank=3)
    assert topo_qcp4.kvp_replica_size == 4
    assert topo_qcp4.kvp_replica_rank == 3


def test_sglang_state_partition_strided_multinode_linear_replica():
    from types import SimpleNamespace
    from omni_flow.compute_flow.llm.backends.sglang.state_layout import state_partition

    shape = SimpleNamespace(num_heads=8, conv_slice_axis=0, conv_shard_groups=[8])
    # Default contiguous replication: ranks 0,1 -> head 0; ranks 2,3 -> head 1
    p0 = state_partition(shape, (1, 16), field="temporal", rank=1, size=16)
    assert p0["ranges"] == [{"start": 0, "length": 1}]
    assert p0["replicated"] is True
    # Strided multi-node linear_tp=8 replica (Node 0 ranks 0..7, Node 1 ranks 8..15):
    for r in range(8):
        p_node0 = state_partition(shape, (1, 16), field="temporal", rank=r, size=16, replica_stride=8)
        p_node1 = state_partition(shape, (1, 16), field="temporal", rank=r + 8, size=16, replica_stride=8)
        assert p_node0 == p_node1
        assert p_node0["ranges"] == [{"start": r, "length": 1}]
        assert p_node0["replicated"] is True


def test_unified_multinode_qcp16_kvp8_redundant_linear_packing_and_cross_topology_reassembly():
    from omni_flow.compute_flow.llm.distributed_hybrid_layout import (
        ClusterRankPlacement,
        DistributedParallelTopology,
        HybridModelLayerSpec,
        LinearLayerFieldSpec,
        plan_cross_topology_reassembly,
        plan_distributed_request_layout,
    )

    model_spec = HybridModelLayerSpec(
        full_layers=(0, 4, 8),
        swa_layers=(1, 5),
        linear_layers=(2, 3, 6, 7, 9, 10),
        num_kv_heads=4,
        compute_page_size=64,
        sliding_window_tokens=192,
        linear_fields=(
            LinearLayerFieldSpec("ssm", canonical_shape=(8, 4), element_bytes=2, shard_axis=0),
            LinearLayerFieldSpec("conv", canonical_shape=(2, 4), element_bytes=2, shard_axis=None),
        ),
    )

    # Producer: 2 nodes x 8 GPUs, QCP=16, KVP=8 (2x KV redundancy across nodes),
    # head_tp=1 (full 4 KV heads replicated), independent linear_tp=8 per node,
    # ByteBudget packing small linear layers into compact containers.
    producer_placements = []
    for rank in range(16):
        node_id = "node0" if rank < 8 else "node1"
        topo = DistributedParallelTopology(
            tp_size=16,
            tp_rank=rank,
            attn_tp_size=16,
            attn_tp_rank=rank,
            attn_cp_size=16,
            attn_cp_rank=rank,
            attn_dcp_size=8,
            attn_dcp_rank=rank % 8,
            attn_head_tp_size=1,
            attn_head_tp_rank=0,
            linear_tp_size=8,
            linear_tp_rank=rank % 8,
            kvp_replica_size=2,
            kvp_replica_rank=rank // 8,
        )
        producer_placements.append(ClusterRankPlacement(node_id=node_id, topology=topo))

    # Each linear layer on linear_tp=8 rank has ssm(1x4x2=8B @ 0) + conv(2x4x2=16B @ 16) = 32B aligned:
    # - Pure ByteBudget(128B) packs 4+2 layers ([2,3,6,7], [9,10]);
    # - ByteBudget(128B, max_layers_per_group=3) caps each container at 3 layers ([2,3,6], [7,9,10]).
    unbounded_plan = plan_distributed_request_layout(
        role_name="prefill_ub",
        model_spec=model_spec,
        placements=producer_placements,
        macro_page_tokens=512,
        linear_packing_policy={"kind": "byte_budget", "max_container_bytes": 128},
        config={"distributed_layout": {"sliding_window": {"parallel_mode": "replicated_tail"}}},
        field_align_bytes=16,
        container_align_bytes=64,
    )
    assert unbounded_plan.linear_container_composition == {
        "prefill_ub.pp0.lin.g0.L2-L7": (2, 3, 6, 7),
        "prefill_ub.pp0.lin.g1.L9-L10": (9, 10),
    }
    producer_plan = plan_distributed_request_layout(
        role_name="prefill",
        model_spec=model_spec,
        placements=producer_placements,
        macro_page_tokens=512,
        linear_packing_policy={
            "kind": "byte_budget",
            "max_container_bytes": 128,
            "max_layers_per_group": 3,
        },
        config={"distributed_layout": {"sliding_window": {"parallel_mode": "replicated_tail"}}},
        field_align_bytes=16,
        container_align_bytes=64,
    )
    assert producer_plan.macro_mounting_mode == "node_local_macro"
    assert producer_plan.complete_stripe_nodes == ("node0", "node1")
    assert producer_plan.linear_container_composition == {
        "prefill.pp0.lin.g0.L2-L6": (2, 3, 6),
        "prefill.pp0.lin.g1.L7-L10": (7, 9, 10),
    }

    # Consumer: PP=2 x TP=4 (head_tp=2 x DCP=2), independent linear_tp=4, PerLayer packing.
    consumer_placements = []
    for pp_rank in range(2):
        stage_layers = (0, 1, 2, 3, 4, 5) if pp_rank == 0 else (6, 7, 8, 9, 10)
        for tp_rank in range(4):
            topo = DistributedParallelTopology(
                tp_size=4,
                tp_rank=tp_rank,
                attn_tp_size=2,
                attn_tp_rank=tp_rank // 2,
                attn_dcp_size=2,
                attn_dcp_rank=tp_rank % 2,
                attn_head_tp_size=2,
                attn_head_tp_rank=tp_rank // 2,
                linear_tp_size=4,
                linear_tp_rank=tp_rank,
                pp_size=2,
                pp_rank=pp_rank,
            )
            consumer_placements.append(
                ClusterRankPlacement(node_id="node2", topology=topo, pp_layers=stage_layers)
            )

    consumer_plan = plan_distributed_request_layout(
        role_name="decode",
        model_spec=model_spec,
        placements=consumer_placements,
        macro_page_tokens=512,
        linear_packing_policy={"kind": "per_layer"},
        config={"distributed_layout": {"sliding_window": {"parallel_mode": "replicated_tail"}}},
        field_align_bytes=16,
        container_align_bytes=64,
    )
    assert set(consumer_plan.linear_container_composition.values()) == {(2,), (3,), (6,), (7,), (9,), (10,)}

    # Sequence of 1216 tokens => 19 logical pages (2 macro blocks [0..15] + 3 fine tail pages [16..18]).
    plan = plan_cross_topology_reassembly(
        producer_plan,
        consumer_plan,
        total_tokens=19 * 64,
    )
    assert plan.total_logical_pages == 19
    assert plan.macro_block_count == 2
    assert plan.macro_boundary_pages == (7, 15)
    assert plan.fine_tail_pages == (16, 17, 18)
    assert plan.producer_macro_mode == "node_local_macro"
    # Default preference selects publish_owner replica on node0 exclusively (zero duplicate cross-node pulls).
    assert all(task.src_node == "node0" for task in plan.full_attention_tasks)
    assert any(task.discovery_channel == "macro_redis" for task in plan.full_attention_tasks)
    assert any(task.discovery_channel == "peer_fine" for task in plan.full_attention_tasks)
    # Full attention coverage: 3 layers x 4 heads x 19 pages = 228 units across DCP=2 x head_tp=2.
    assert plan.verified_full_coverage_units == 3 * 4 * 19
    # SWA replicated_tail: window=192 => 3 pages [16,17,18], replicated across DCP=2 (2x):
    # 2 layers x 4 heads x 3 pages x 2 DCP replicas = 48 units.
    assert plan.verified_swa_coverage_units == 2 * 4 * 3 * 2
    assert all(set(task.logical_pages) == {16, 17, 18} for task in plan.sliding_window_tasks)
    # Linear state: 2 macro boundaries (512, 1024) + terminal (1216), 6 layers x 2 fields = 12 fields.
    assert plan.linear_checkpoint_boundaries == (512, 1024, 1216)
    assert plan.verified_linear_fields == 12
    assert set(plan.linear_stage_plans.keys()) == {0, 1}
    # Redundant node1 linear ranks (8..15) must be deduplicated cleanly by Rust planner.
    for stage_plan in plan.linear_stage_plans.values():
        assert stage_plan["same_layout_fast_path"] is False
        assert all(run["src_rank"] < 8 for run in stage_plan["runs"])
    assert plan.linear_stage_plans[1]["field_sources"]["layer.6.ssm"] == ["prefill.pp0.lin.g0.L2-L6"]
    assert plan.linear_stage_plans[1]["field_sources"]["layer.7.ssm"] == ["prefill.pp0.lin.g1.L7-L10"]

    # Locality override: consumer colocated on node1 pulls exclusively from node1's redundant KVP replica!
    local_plan = plan_cross_topology_reassembly(
        producer_plan,
        consumer_plan,
        total_tokens=19 * 64,
        preferred_node_id="node1",
    )
    assert all(task.src_node == "node1" for task in local_plan.full_attention_tasks)
    assert local_plan.verified_full_coverage_units == 3 * 4 * 19


def test_unified_multinode_split_dcp_fine_fallback_and_multinode_head_tp_macro():
    from omni_flow.compute_flow.llm.distributed_hybrid_layout import (
        ClusterRankPlacement,
        DistributedParallelTopology,
        HybridModelLayerSpec,
        plan_cross_topology_reassembly,
        plan_distributed_request_layout,
    )

    # 1. Multi-node split DCP=8 (node0 owns stripes 0..3, node1 owns stripes 4..7):
    #    Must detect `multinode_split_dcp_fine_fallback` and pull all pages via `peer_fine`
    #    from both nodes with 100% coverage.
    spec_dcp = HybridModelLayerSpec(full_layers=(0, 1), num_kv_heads=2, compute_page_size=64)
    src_dcp_placements = [
        ClusterRankPlacement(
            node_id="node0" if rank < 4 else "node1",
            topology=DistributedParallelTopology(
                tp_size=8, tp_rank=rank, attn_tp_size=1, attn_tp_rank=0,
                attn_dcp_size=8, attn_dcp_rank=rank, attn_head_tp_size=1, attn_head_tp_rank=0,
            ),
        )
        for rank in range(8)
    ]
    dst_dcp_placements = [
        ClusterRankPlacement(
            node_id="node2",
            topology=DistributedParallelTopology(
                tp_size=4, tp_rank=rank, attn_tp_size=2, attn_tp_rank=rank // 2,
                attn_dcp_size=2, attn_dcp_rank=rank % 2, attn_head_tp_size=2, attn_head_tp_rank=rank // 2,
            ),
        )
        for rank in range(4)
    ]
    p_split = plan_distributed_request_layout(
        role_name="p_dcp", model_spec=spec_dcp, placements=src_dcp_placements, macro_page_tokens=512
    )
    c_split = plan_distributed_request_layout(
        role_name="d_dcp", model_spec=spec_dcp, placements=dst_dcp_placements, macro_page_tokens=512
    )
    assert p_split.macro_mounting_mode == "multinode_split_dcp_fine_fallback"
    assert p_split.complete_stripe_nodes == ()
    split_plan = plan_cross_topology_reassembly(p_split, c_split, total_tokens=16 * 64)
    assert split_plan.macro_block_count == 0
    assert all(task.discovery_channel == "peer_fine" for task in split_plan.full_attention_tasks)
    assert {task.src_node for task in split_plan.full_attention_tasks} == {"node0", "node1"}
    assert split_plan.verified_full_coverage_units == 2 * 2 * 16

    # 2. Multi-node split Head-TP=8 (node0 heads 0..3, node1 heads 4..7, DCP=1):
    #    Macro pages mount cleanly across both nodes (`multinode_head_tp_macro`), and
    #    Decode head_tp=2 merges 4 heads per rank across both nodes.
    spec_htp = HybridModelLayerSpec(full_layers=(0, 1), num_kv_heads=8, compute_page_size=64)
    src_htp_placements = [
        ClusterRankPlacement(
            node_id="node0" if rank < 4 else "node1",
            topology=DistributedParallelTopology(
                tp_size=8, tp_rank=rank, attn_tp_size=8, attn_tp_rank=rank,
                attn_head_tp_size=8, attn_head_tp_rank=rank,
            ),
        )
        for rank in range(8)
    ]
    dst_htp_placements = [
        ClusterRankPlacement(
            node_id="node2",
            topology=DistributedParallelTopology(
                tp_size=2, tp_rank=rank, attn_tp_size=2, attn_tp_rank=rank,
                attn_head_tp_size=2, attn_head_tp_rank=rank,
            ),
        )
        for rank in range(2)
    ]
    p_htp = plan_distributed_request_layout(
        role_name="p_htp", model_spec=spec_htp, placements=src_htp_placements, macro_page_tokens=512
    )
    c_htp = plan_distributed_request_layout(
        role_name="d_htp", model_spec=spec_htp, placements=dst_htp_placements, macro_page_tokens=512
    )
    assert p_htp.macro_mounting_mode == "multinode_head_tp_macro"
    htp_plan = plan_cross_topology_reassembly(p_htp, c_htp, total_tokens=10 * 64)
    assert htp_plan.macro_block_count == 1
    assert htp_plan.macro_boundary_pages == (7,)
    assert htp_plan.fine_tail_pages == (8, 9)
    assert {task.src_node for task in htp_plan.full_attention_tasks} == {"node0", "node1"}
    assert htp_plan.verified_full_coverage_units == 2 * 8 * 10


def test_gqa_replica_group_deduplicates_full_attention_publish_owner():
    owners_tp8_kv4 = [
        resolve_component_parallel_domains(
            DistributedParallelTopology(
                tp_size=8, tp_rank=rank, attn_tp_size=8, attn_tp_rank=rank,
            ),
            num_kv_heads=4,
        )["full_attention"]["publish_owner"]
        for rank in range(8)
    ]
    assert owners_tp8_kv4 == [True, False, True, False, True, False, True, False]

    owners_tp8_kv2 = [
        DistributedParallelTopology(
            tp_size=8, tp_rank=rank, attn_tp_size=8, attn_tp_rank=rank,
        ).to_parallel_strategy(num_kv_heads=2)["component_domains"]["full_attention"]["publish_owner"]
        for rank in range(8)
    ]
    assert owners_tp8_kv2 == [True, False, False, False, True, False, False, False]

    owners_all_ranks = [
        resolve_component_parallel_domains(
            DistributedParallelTopology(
                tp_size=8, tp_rank=rank, attn_tp_size=8, attn_tp_rank=rank,
            ),
            num_kv_heads=4,
            config={"distributed_layout": {"full_attention": {"replicated_publish_policy": "all_ranks"}}},
        )["full_attention"]["publish_owner"]
        for rank in range(8)
    ]
    assert owners_all_ranks == [True] * 8
