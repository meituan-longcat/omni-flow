"""Unit tests for shared direction-gated staged (layer-wise) preload across SGLang & TokenSpeed."""
from __future__ import annotations

import importlib.util
from types import SimpleNamespace
import pytest

from omni_flow.compute_flow.llm.staged_transfer import (
    StageProgressEmitter,
    StagedPrefillSession,
    StagedTransferPolicy,
    build_stage_schedule_from_sglang_layers,
    build_stage_schedule_from_tokenspeed_steps,
    target_eligible_for_staged_preload,
)
from omni_flow.compute_flow.llm.backends.sglang.native_pool_lifecycle import (
    _bind_staged_transfer_schedule,
)

_HAS_TOKENSPEED = importlib.util.find_spec("omni_flow.compute_flow.llm.backends.tokenspeed") is not None
_SKIP_NO_TOKENSPEED = pytest.mark.skipif(not _HAS_TOKENSPEED, reason="optional tokenspeed backend not installed")
if _HAS_TOKENSPEED:
    from omni_flow.compute_flow.llm.backends.tokenspeed.request_cache import (
        TokenSpeedRequestCache,
    )
else:
    TokenSpeedRequestCache = None


def test_direction_gate_allows_forward_highest_and_blocks_reverse_and_peer():
    schedule = build_stage_schedule_from_sglang_layers(
        parameter="model:kv_cache",
        revision="v1",
        layer_ids=[0, 1, 2, 3],
        field_names=("k", "v"),
        layer_stride=2,
    )
    assert len(schedule["stages"]) == 2

    forward_target = {
        "role": "llm_decode",
        "endpoint": "127.0.0.1:9002",
        "parameters": ["model:kv_cache"],
        "revision": "v1",
        "placement": "highest",
        "direction": "forward",
    }
    reverse_target = {
        **forward_target,
        "role": "llm_prefill",
        "placement": "below_l1",
        "direction": "reverse",
    }
    peer_target = {
        **forward_target,
        "placement": "highest",
        "direction": "peer",
    }
    assert target_eligible_for_staged_preload(forward_target, schedule) is True
    assert target_eligible_for_staged_preload(reverse_target, schedule) is False
    assert target_eligible_for_staged_preload(peer_target, schedule) is False
    assert target_eligible_for_staged_preload(forward_target, None) is False


def test_sglang_layer_schedule_and_hook_emitter_group_layers_with_terminal_state():
    schedule = build_stage_schedule_from_sglang_layers(
        parameter="m:kv_cache",
        revision="r1",
        layer_ids=[0, 1, 2, 3, 4],
        field_names=("k", "v"),
        terminal_only_components=("window.128.layer.1.k", "window.128.layer.1.v"),
        layer_stride=2,
    )
    assert len(schedule["stages"]) == 4
    assert [s["terminal_chunk_only"] for s in schedule["stages"]] == [False, False, False, True]
    assert schedule["stages"][0]["components"] == ['["k","0"]', '["v","0"]', '["k","1"]', '["v","1"]']
    assert schedule["stages"][2]["components"] == ['["k","4"]', '["v","4"]']
    assert schedule["stages"][3]["components"] == ["window.128.layer.1.k", "window.128.layer.1.v"]

    recorded = []
    hook_holder = {}

    class FakePool:
        external_layer_ids = (0, 1, 2, 3)
        k_buffer = [None] * 4
        v_buffer = [None] * 4

        def register_layer_ready_hook(self, hook):
            hook_holder["hook"] = hook

    cache = SimpleNamespace(
        server_args=SimpleNamespace(
            request_cache_config={"enable_staged_preload": True, "staged_preload_layer_stride": 2}
        ),
        params_manager=SimpleNamespace(parameter_name=lambda cap: f"m:{cap}"),
        revision="r1",
        _native_window_checkpoint_views={},
    )
    runner = SimpleNamespace(token_to_kv_pool=FakePool())
    _bind_staged_transfer_schedule(cache, runner)
    assert "hook" in hook_holder
    assert len(cache._stage_schedule["stages"]) == 2

    # Unarmed decode pass produces zero stage notifications.
    for lid in range(4):
        hook_holder["hook"](lid)
    assert recorded == []

    # Armed forward prefill pass emits once every 2 layers.
    cache._stage_emitter.arm(lambda stage_id, total: recorded.append((stage_id, total)))
    hook_holder["hook"](0)
    assert recorded == []
    hook_holder["hook"](1)
    assert recorded == [(0, 2)]
    hook_holder["hook"](2)
    assert recorded == [(0, 2)]
    hook_holder["hook"](3)
    assert recorded == [(0, 2), (1, 2)]
    cache._stage_emitter.disarm()


@_SKIP_NO_TOKENSPEED
def test_tokenspeed_step_schedule_and_step_counter_emitter():
    producer_fields_by_step = (
        ("layer.0.k", "layer.0.v"),
        ("layer.1.k", "layer.1.v"),
        ("layer.2.ssm",),
        ("layer.3.k", "layer.3.v"),
    )
    arena = SimpleNamespace(
        cache_group_specs=(
            SimpleNamespace(group_id="full", attn_kind="full_history"),
            SimpleNamespace(group_id="linear", attn_kind="state"),
        ),
        plan=SimpleNamespace(
            fields=(
                SimpleNamespace(group_id="full", field_id="layer.0.k"),
                SimpleNamespace(group_id="full", field_id="layer.0.v"),
                SimpleNamespace(group_id="full", field_id="layer.1.k"),
                SimpleNamespace(group_id="full", field_id="layer.1.v"),
                SimpleNamespace(group_id="linear", field_id="layer.2.ssm"),
                SimpleNamespace(group_id="full", field_id="layer.3.k"),
                SimpleNamespace(group_id="full", field_id="layer.3.v"),
            )
        ),
    )
    rc = TokenSpeedRequestCache(
        config={
            "enable_staged_preload": True,
            "staged_preload_layer_stride": 2,
            "model": "ts_model",
            "revision": "rev1",
        }
    )
    counter = rc.get_stage_step_counter(
        producer_fields_by_step=producer_fields_by_step,
        arena=arena,
    )
    assert counter is not None
    assert rc.stage_schedule is not None
    # Steps 0+1 merge (stride=2, non-terminal), step 2 is terminal-only state, step 3 is non-terminal.
    stages = rc.stage_schedule["stages"]
    assert len(stages) == 3
    assert stages[0]["terminal_chunk_only"] is False
    assert stages[1]["terminal_chunk_only"] is True
    assert stages[1]["components"] == ["layer.2.ssm"]
    assert stages[2]["terminal_chunk_only"] is False

    fired = []
    counter.arm(lambda sid, total: fired.append((sid, total)))
    counter.record_cache()
    assert fired == []
    counter.record_cache()
    assert fired == [(0, 3)]
    counter.record_cache()
    assert fired == [(0, 3), (1, 3)]
    counter.record_cache()
    assert fired == [(0, 3), (1, 3), (2, 3)]


def test_policy_rejects_invalid_stride():
    with pytest.raises(ValueError):
        StagedTransferPolicy(enabled=True, layer_stride=0)
    assert StagedTransferPolicy.from_config({}) == StagedTransferPolicy(enabled=True, layer_stride=4)
    assert StagedTransferPolicy.from_config({"staged_preload_layer_stride": 4}) == StagedTransferPolicy(
        enabled=True, layer_stride=4
    )
    assert StagedTransferPolicy.from_config({"enable_staged_preload": False}) == StagedTransferPolicy(
        enabled=False, layer_stride=4
    )


def test_staged_prefill_session_arms_emits_commits_and_aborts_cleanly_for_both_engines():
    schedule = build_stage_schedule_from_tokenspeed_steps(
        parameter="m:kv_cache",
        revision="v1",
        producer_fields_by_step=(
            ("layer.0.k", "layer.0.v"),
            ("layer.1.k", "layer.1.v"),
            ("layer.2.ssm",),
        ),
        terminal_only_fields=("layer.2.ssm",),
        layer_stride=1,
    )
    emitter = StageProgressEmitter(total_steps=3, layer_stride=1)
    pages_by_component = {
        "layer.0.k": [{"parameter": "m:kv_cache", "revision": "v1", "schema": "s", "component": "layer.0.k", "page_id": 1}],
        "layer.0.v": [{"parameter": "m:kv_cache", "revision": "v1", "schema": "s", "component": "layer.0.v", "page_id": 1}],
        "layer.1.k": [{"parameter": "m:kv_cache", "revision": "v1", "schema": "s", "component": "layer.1.k", "page_id": 1}],
        "layer.1.v": [{"parameter": "m:kv_cache", "revision": "v1", "schema": "s", "component": "layer.1.v", "page_id": 1}],
        "layer.2.ssm": [{"parameter": "m:kv_cache", "revision": "v1", "schema": "s", "component": "layer.2.ssm", "page_id": 1}],
    }

    # Intermediate chunk skips terminal_chunk_only state stage (2 active stages).
    dispatched = []
    with StagedPrefillSession(
        emitter=emitter,
        schedule=schedule,
        stream_id=10,
        pages_by_component=pages_by_component,
        is_terminal_chunk=False,
        dispatch_wave=dispatched.append,
    ) as session:
        assert session.active_stage_count == 2
        emitter.record_cache()
        emitter.record_cache()
        emitter.record_cache()
        session.commit()
    assert [w["stage_id"] for w in dispatched if not w["commit"]] == [0, 1]
    assert all(w["total_stages"] == 3 for w in dispatched)
    assert all(
        p["component"] != "layer.2.ssm"
        for w in dispatched
        for p in w["pages"]
    )
    assert all(w["commit"] is False for w in dispatched)
    assert emitter.armed is False

    # Terminal chunk on the same stream keeps identical total_stages=3 and emits commit.
    terminal_dispatched = []
    with StagedPrefillSession(
        emitter=emitter,
        schedule=schedule,
        stream_id=10,
        pages_by_component=pages_by_component,
        is_terminal_chunk=True,
        dispatch_wave=terminal_dispatched.append,
    ) as session:
        assert session.active_stage_count == 3
        emitter.record_cache()
        emitter.record_cache()
        emitter.record_cache()
        session.commit()
    assert [w["stage_id"] for w in terminal_dispatched if not w["commit"]] == [0, 1, 2]
    assert all(w["total_stages"] == 3 for w in terminal_dispatched)
    assert terminal_dispatched[-1]["commit"] is True
    assert terminal_dispatched[-1]["stage_id"] == 2
    assert terminal_dispatched[-1]["abort"] is False
    assert emitter.armed is False

    # Exception mid-prefill disarms and emits explicit abort frame.
    aborted_waves = []
    with pytest.raises(RuntimeError, match="boom"):
        with StagedPrefillSession(
            emitter=emitter,
            schedule=schedule,
            stream_id=11,
            pages_by_component=pages_by_component,
            is_terminal_chunk=True,
            dispatch_wave=aborted_waves.append,
        ):
            emitter.record_cache()
            raise RuntimeError("boom")
    assert len(aborted_waves) == 2
    assert aborted_waves[0]["stage_id"] == 0
    assert aborted_waves[1]["abort"] is True
    assert aborted_waves[1]["commit"] is False
    assert emitter.armed is False


@_SKIP_NO_TOKENSPEED
def test_tokenspeed_mm_external_region_allocation_and_sealing():
    import torch

    calls = []

    class FakeManager:
        def configure_model_layout(self, tp_size, canonical_slice_names_list, *, data_parallel_rank=None, **_kwargs):
            calls.append(("configure_model_layout", tp_size, canonical_slice_names_list, data_parallel_rank))

        def alloc_global_params(self, name, **kwargs):
            calls.append(("alloc_global_params", name, kwargs))
            total_rows = (kwargs["page_count"] * kwargs["page_size"]) + kwargs["first_n_token_for_dummy_output"]
            total_bytes = total_rows * kwargs["post_shape"][0]
            return torch.zeros(total_bytes, dtype=torch.uint8), kwargs["page_count"]

        def global_params_declarations(self, *, rank=0):
            calls.append(("global_params_declarations", rank))
            return {"kv_cache": {"rank": rank, "parameter": "m:kv_cache"}}

        def register_local_global_params_management(self, *, coverage, rank=0):
            calls.append(("register_local_global_params_management", len(coverage), rank))
            return {"kv_cache": {"deployment_id": "dep-1"}}

        def global_params_final_handle(self, *, rank=0, coverage=None):
            calls.append(("global_params_final_handle", rank, len(coverage)))
            return {"kv_cache": {"sealed": True}}

    rc = TokenSpeedRequestCache(config={"enable_omni_kv_cache": True})
    rc.bind_params_manager(FakeManager())

    # num_lcm_blocks=15 + 1 null block = 16 total blocks; 256 bytes/block -> 4096 bytes.
    spec = SimpleNamespace(
        memory_plan=SimpleNamespace(num_lcm_blocks=15, prefix_granularity=16),
        storage_plan=SimpleNamespace(
            regions=(
                SimpleNamespace(region_id="device_main", placement="device", size_bytes=4096),
                SimpleNamespace(region_id="host_offload", placement="host", size_bytes=2048),
            )
        ),
    )
    server_args = SimpleNamespace(
        enable_omni_kv_cache=True,
        tp_size=2,
        dp_size=1,
        pp_size=1,
        mapping=SimpleNamespace(attn=SimpleNamespace(tp_rank=1, dp_rank=0, tp_size=2), pp_rank=0, pp_size=1),
    )

    # Probe builds must return None without touching MM.
    assert rc.allocate_external_regions(spec=spec, server_args=server_args, device="cpu", probe=True) is None
    assert calls == []

    regions = rc.allocate_external_regions(spec=spec, server_args=server_args, device="cpu", probe=False)
    assert regions is not None
    assert set(regions.keys()) == {"device_main"}
    assert regions["device_main"].dtype == torch.uint8
    assert int(regions["device_main"].numel()) == 4096
    assert calls[0] == ("configure_model_layout", 2, [["tp2_rank0", "tp2_rank1"]], 0)
    alloc_kw = calls[1][2]
    assert alloc_kw["page_count"] == 15
    assert alloc_kw["page_size"] == 16
    assert alloc_kw["first_n_token_for_dummy_output"] == 16
    assert alloc_kw["post_shape"] == [16]
    assert alloc_kw["slice_names_list"] == [["tp2_rank1"]]

    arena = SimpleNamespace(
        cache_group_page_counts={"full": 15},
        cache_group_specs=(SimpleNamespace(group_id="full", attn_kind="full_history", page_size=16),),
        kv_page_size=16,
        allocated_device_bytes=4096,
    )
    regs = rc.finalize_model_pools(arena=arena, server_args=server_args, tp_rank=1, dp_rank=0, device="cpu")
    assert len(regs) == 1
    assert rc.mm_pools_sealed is True
    assert rc.mm_manifests == {"kv_cache": {"sealed": True}}
    assert [c[0] for c in calls] == [
        "configure_model_layout",
        "alloc_global_params",
        "global_params_declarations",
        "global_params_final_handle",
        "register_local_global_params_management",
    ]


@_SKIP_NO_TOKENSPEED
def test_tokenspeed_phase2_external_block_tables_multirank_sealing_and_adapter_flag():
    import asyncio
    import torch
    from types import SimpleNamespace
    from omni_flow.compute_flow.llm.backends.tokenspeed.engine import TokenSpeedEngineAdapter
    from omni_flow.compute_flow.llm.backends.tokenspeed.request_cache import (
        TokenSpeedExternalRequestContext,
        TokenSpeedRequestCache,
    )

    TokenSpeedRequestCache.reset_instance()
    rc = TokenSpeedRequestCache.get_instance()
    recorded = []

    class _FakeManager:
        def configure_model_layout(self, tp_size, slices, data_parallel_rank=None, **_kwargs):
            recorded.append(("layout", tp_size, slices, data_parallel_rank))

        def alloc_global_params(self, name, **kwargs):
            total_rows = int(kwargs["page_count"]) * int(kwargs["page_size"]) + int(kwargs["first_n_token_for_dummy_output"])
            post = int(kwargs["post_shape"][0])
            return torch.zeros((total_rows, post), dtype=torch.uint8), int(kwargs["page_count"])

        def global_params_declarations(self, rank=0):
            return {"rank": rank, "resource": "kv_cache"}

        def register_local_global_params_management(self, coverage, rank=0):
            recorded.append(("register", rank, list(coverage)))

        def global_params_final_handle(self, rank=0, coverage=None):
            recorded.append(("final", rank, list(coverage or [])))
            return {"kv_cache": {"cohort": len(coverage or [])}}

    class _FakeCollective:
        def all_gather_object(self, local_decl):
            return [{"rank": 0, "resource": "kv_cache"}, local_decl]

    rc.bind_params_manager(_FakeManager())
    server_args = SimpleNamespace(enable_omni_kv_cache=True, tp_size=2, dp_size=1, pp_size=1)
    spec = SimpleNamespace(
        memory_plan=SimpleNamespace(num_lcm_blocks=15, prefix_granularity=16),
        storage_plan=SimpleNamespace(
            regions=(SimpleNamespace(region_id="device_main", placement="device", size_bytes=16 * 256),)
        ),
    )
    assert rc.allocate_external_regions(spec=spec, server_args=server_args, device="cpu", probe=False) is not None
    arena = SimpleNamespace(
        cache_group_page_counts={"full": 15},
        cache_group_specs=(SimpleNamespace(group_id="full", attn_kind="full_history", page_size=16),),
        kv_page_size=16,
        allocated_device_bytes=4096,
    )
    rc.finalize_model_pools(
        arena=arena,
        server_args=server_args,
        tp_rank=1,
        dp_rank=0,
        device="cpu",
        collective_group=_FakeCollective(),
    )
    reg_entry = [item for item in recorded if item[0] == "register"][0]
    assert reg_entry[1] == 1
    assert len(reg_entry[2]) == 2
    assert rc.mm_manifests == {"kv_cache": {"cohort": 2}}

    # Adapter flag follows enable_omni_kv_cache / sealed MM pools.
    adapter_enabled = TokenSpeedEngineAdapter(SimpleNamespace(), server_args=server_args)
    assert adapter_enabled.supports_external_kv_pool is True
    TokenSpeedRequestCache.reset_instance()
    adapter_disabled = TokenSpeedEngineAdapter(
        SimpleNamespace(),
        server_args=SimpleNamespace(enable_omni_kv_cache=False),
    )
    assert adapter_disabled.supports_external_kv_pool is False

    # Per-request block table override only replaces managed rows, keeping unmanaged rows intact.
    rc2 = TokenSpeedRequestCache(config={"kv_page_size": 16})
    rc2.register_request(TokenSpeedExternalRequestContext(rid="managed", page_slots=(7, 9, 11)))
    gpu_tables = {"full": torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int32)}
    cpu_tables = {"full": torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int32)}
    overridden = rc2.override_batch_block_tables(
        rids=["managed", "unmanaged"],
        block_tables=gpu_tables,
        block_tables_cpu=cpu_tables,
        device="cpu",
    )
    assert overridden is not None
    new_gpu, new_cpu = overridden
    assert new_gpu["full"][0].tolist() == [7, 9, 11, 0]
    assert new_gpu["full"][1].tolist() == [5, 6, 7, 8]
    assert new_cpu["full"][0].tolist() == [7, 9, 11, 0]
    assert new_cpu["full"][1].tolist() == [5, 6, 7, 8]

    # Native async publication callback resolves and stores handle.
    async def _fake_publish(ctx):
        return {"published_rid": ctx.rid, "slots": list(ctx.page_slots)}

    receipt = asyncio.run(rc2.publish_request_kv_async("managed", publish_fn=_fake_publish))
    assert receipt == {"published_rid": "managed", "slots": [7, 9, 11]}

    # Admission from SamplingParams.custom_params + multi-packing group block-table expansion.
    rc3 = TokenSpeedRequestCache(config={"kv_page_size": 16})
    rc3._group_packing = {"full_attention": 4, "linear_attention_0": 1}
    rc3._group_attn_kinds = {"full_attention": "full_history", "linear_attention_0": "state"}
    sp = SimpleNamespace(
        custom_params={
            "omni_external_kv": {
                "page_slots": [2, 3],
                "prefix_len": 128,
            }
        }
    )
    rc3.admit_request(rid="req-packed", sampling_params=sp)
    ctx = rc3.get_request("req-packed")
    assert ctx is not None
    assert ctx.page_slots == (2, 3)
    assert ctx.prefix_len == 128

    recorded_streams = []
    bound_streams = []
    ctx.worker_guard = SimpleNamespace(
        bind_stream=lambda s: bound_streams.append(s),
        record_completion=lambda s: recorded_streams.append(s),
    )
    rc3.record_forward_completion(rids=["req-packed"], stream=SimpleNamespace(cuda_stream=98765))
    # Non-async multi-step requests bind/track the real execution stream without
    # prematurely sealing the one-shot WorkerGuard; release_request seals it.
    assert bound_streams == [98765]
    assert recorded_streams == []
    assert ctx.worker_guard_recorded is False

    # Single-step prefill with async_complete_on_forward uses record_completion_async
    # immediately so MM receives its D ACK without waiting for release_request().
    async_streams = []
    sp_async = SimpleNamespace(
        custom_params={
            "omni_external_kv": {
                "page_slots": [4],
                "prefix_len": 0,
                "async_complete_on_forward": True,
            }
        }
    )
    rc3.admit_request(rid="req-prefill-async", sampling_params=sp_async)
    ctx_async = rc3.get_request("req-prefill-async")
    assert ctx_async is not None and ctx_async.async_complete_on_forward is True
    ctx_async.worker_guard = SimpleNamespace(
        record_completion=lambda s: (_ for _ in ()).throw(AssertionError("should use async")),
        record_completion_async=lambda s: async_streams.append(s),
    )
    rc3.record_forward_completion(rids=["req-prefill-async"], stream=SimpleNamespace(cuda_stream=54321))
    # Duplicate call on same rid is a no-op once recorded.
    rc3.record_forward_completion(rids=["req-prefill-async"], stream=SimpleNamespace(cuda_stream=54321))
    assert async_streams == [54321]
    assert ctx_async.worker_guard_recorded is True
    rc3.release_request("req-prefill-async")

    gpu_packed = {
        "full_attention": torch.zeros((2, 10), dtype=torch.int32),
        "linear_attention_0": torch.tensor([[7, 0], [8, 0]], dtype=torch.int32),
    }
    cpu_packed = {
        "full_attention": torch.zeros((2, 10), dtype=torch.int32),
        "linear_attention_0": torch.tensor([[7, 0], [8, 0]], dtype=torch.int32),
    }
    overridden_packed = rc3.override_batch_block_tables(
        rids=["req-packed", "unmanaged"],
        block_tables=gpu_packed,
        block_tables_cpu=cpu_packed,
        device="cpu",
    )
    assert overridden_packed is not None
    out_gpu, out_cpu = overridden_packed
    # Parent slot 2 with packing=4 -> child blocks [5, 6, 7, 8]; slot 3 -> [9, 10, 11, 12].
    assert out_gpu["full_attention"][0].tolist() == [5, 6, 7, 8, 9, 10, 11, 12, 0, 0]
    assert out_cpu["full_attention"][0].tolist() == [5, 6, 7, 8, 9, 10, 11, 12, 0, 0]
    # State group retains scheduler-assigned live state slot untouched.
    assert out_gpu["linear_attention_0"][0].tolist() == [7, 0]
    assert out_cpu["linear_attention_0"][0].tolist() == [7, 0]
    rc3.release_request("req-packed")
    assert recorded_streams == [98765]
    assert ctx.worker_guard_recorded is True
    assert rc3.get_request("req-packed") is None
    TokenSpeedRequestCache.reset_instance()


@_SKIP_NO_TOKENSPEED
def test_tokenspeed_canonical_shard_digest_alignment_across_tp1_and_tp2(tmp_path):
    """TP1 and TP2 on the same model must declare identical canonical_slices and post_shape."""
    import json
    from types import SimpleNamespace
    import torch
    from omni_flow.compute_flow.llm.backends.tokenspeed.mm_pool_lifecycle import (
        allocate_tokenspeed_external_regions,
    )
    from omni_flow.compute_flow.llm.backends.tokenspeed.request_cache import (
        TokenSpeedRequestCache,
    )

    (tmp_path / "config.json").write_text(
        json.dumps({"num_key_value_heads": 2, "num_hidden_layers": 40}),
        encoding="utf-8",
    )

    def _run(tp_size: int, tp_rank: int, size_bytes: int):
        recorded = {}

        class _FakeManager:
            def configure_model_layout(self, world_size, canonical_slices, **kwargs):
                recorded["canonical_slices"] = canonical_slices

            def alloc_global_params(self, name, **kwargs):
                recorded["slice_names_list"] = kwargs["slice_names_list"]
                recorded["post_shape"] = kwargs["post_shape"]
                recorded["page_size"] = kwargs["page_size"]
                return torch.empty(size_bytes, dtype=torch.uint8), kwargs["page_count"]

        cache = TokenSpeedRequestCache(config={"enable_omni_kv_cache": True})
        cache.bind_params_manager(_FakeManager())
        spec = SimpleNamespace(
            memory_plan=SimpleNamespace(
                num_lcm_blocks=8,
                prefix_granularity=128,
                groups=(SimpleNamespace(group_id="full", cache_blocks_per_lcm_block=16),),
            ),
            storage_plan=SimpleNamespace(
                regions=(SimpleNamespace(region_id="unit.0", placement="device", size_bytes=size_bytes),)
            ),
        )
        server_args = SimpleNamespace(
            enable_omni_kv_cache=True,
            model_path=str(tmp_path),
            tp_size=tp_size,
            tp_rank=tp_rank,
            pp_size=1,
            pp_rank=0,
            dp_size=1,
        )
        allocate_tokenspeed_external_regions(cache, spec=spec, server_args=server_args, device="cpu")
        return recorded

    tp2_r0 = _run(tp_size=2, tp_rank=0, size_bytes=9 * 2048 * 10240)
    tp2_r1 = _run(tp_size=2, tp_rank=1, size_bytes=9 * 2048 * 10240)
    tp1_r0 = _run(tp_size=1, tp_rank=0, size_bytes=9 * 2048 * 20480)

    # Opaque CacheArena byte regions must align across ranks of the same TP
    # topology while keeping distinct canonical slice namespaces across
    # differing TP sizes so Data Flow never mis-slices interleaved layer bytes.
    assert tp2_r0["canonical_slices"] == [["tp2_rank0", "tp2_rank1"]]
    assert tp2_r1["canonical_slices"] == [["tp2_rank0", "tp2_rank1"]]
    assert tp1_r0["canonical_slices"] == [["tp1_rank0"]]
    assert tp2_r0["post_shape"] == tp2_r1["post_shape"] == [10240]
    assert tp1_r0["post_shape"] == [20480]
    assert tp2_r0["page_size"] == tp1_r0["page_size"] == 2048
    assert tp2_r0["slice_names_list"] == [["tp2_rank0"]]
    assert tp2_r1["slice_names_list"] == [["tp2_rank1"]]
    assert tp1_r0["slice_names_list"] == [["tp1_rank0"]]


def test_staged_prefill_session_compact_encoding_and_sglang_layer_provider_hook():
    from types import SimpleNamespace
    from omni_flow.compute_flow.llm.backends.sglang.layer_provider import SrtLayerProvider

    schedule = build_stage_schedule_from_sglang_layers(
        parameter="kv_cache",
        revision="r1",
        layer_ids=[0, 1, 2, 3],
        field_names=("k", "v"),
        layer_stride=2,
    )
    emitter = StageProgressEmitter(total_steps=4, layer_stride=2)
    waves = []
    provider = object.__new__(SrtLayerProvider)
    provider.resources = SimpleNamespace(
        _stage_emitter=emitter,
        _stage_schedule=schedule,
        _stage_wave_dispatcher=lambda w: waves.append(w),
    )

    extend_batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_extend=lambda: True),
        staged_preload_page_ids=[10, 11, 12],
        staged_preload_stream_id=77,
        staged_preload_terminal_chunk=True,
    )
    ctx = provider._maybe_staged_prefill_session(extend_batch)
    assert isinstance(ctx, StagedPrefillSession)
    with ctx:
        for lid in range(4):
            emitter.on_layer_written(lid)
        ctx.commit()
    assert len(waves) == 3
    # Wave 0 & 1 use compact components + page_ids without Cartesian pages expansion
    assert waves[0]["pages"] == []
    assert waves[0]["components"] == ['["k","0"]', '["v","0"]', '["k","1"]', '["v","1"]']
    assert waves[0]["page_ids"] == [10, 11, 12]
    assert waves[1]["components"] == ['["k","2"]', '["v","2"]', '["k","3"]', '["v","3"]']
    assert waves[1]["page_ids"] == [10, 11, 12]
    assert waves[2]["commit"] is True

    # Decode batches must not arm staged prefill
    decode_batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_extend=lambda: False),
        staged_preload_page_ids=[10],
        staged_preload_stream_id=78,
    )
    assert not isinstance(provider._maybe_staged_prefill_session(decode_batch), StagedPrefillSession)


@_SKIP_NO_TOKENSPEED
def test_tokenspeed_pp_gt_1_seals_with_stage_local_rank_and_global_request_rank():
    from types import SimpleNamespace
    from omni_flow.compute_flow.llm.backends.tokenspeed.request_cache import (
        TokenSpeedRequestCache,
    )

    recorded = {}

    class _FakeManager:
        def global_params_declarations(self, *, rank):
            recorded["decl_rank"] = rank
            return {"rank": rank}

        def global_params_final_handle(self, *, rank, coverage):
            recorded["final_rank"] = rank
            recorded["coverage"] = coverage
            return {"kv_cache": {"rank": rank}}

        def register_local_global_params_management(self, *, coverage, rank):
            recorded["reg_rank"] = rank
            recorded["reg_coverage"] = coverage

    class _FakeCollective:
        def all_gather_object(self, obj):
            return [{"rank": 0}, {"rank": 1}, obj, {"rank": 3}]

    rc = TokenSpeedRequestCache()
    rc.bind_params_manager(_FakeManager())
    rc._mm_allocated_regions = [{"region_id": "r0"}]
    arena = SimpleNamespace(
        cache_group_page_counts={"full": 4},
        cache_group_specs=(SimpleNamespace(group_id="full", page_size=16, attn_kind="full_history"),),
        kv_page_size=16,
        allocated_device_bytes=4096,
        regions={"full": SimpleNamespace(nbytes=4096)},
    )
    server_args = SimpleNamespace(tp_size=2, pp_size=2, dp_size=1, page_size=16)
    rc.finalize_model_pools(
        arena=arena,
        server_args=server_args,
        tp_rank=0,
        dp_rank=0,
        pp_rank=1,
        device="cuda:2",
        collective_group=_FakeCollective(),
    )
    assert rc._rank == 2
    assert recorded["decl_rank"] == 0
    assert recorded["final_rank"] == 0
    assert recorded["reg_rank"] == 0


@_SKIP_NO_TOKENSPEED
def test_tokenspeed_multi_dp_pp_cold_slot_domain_and_complete_management_coverage(monkeypatch):
    from types import SimpleNamespace
    import torch.distributed as dist
    from omni_flow.compute_flow.llm.backends.tokenspeed.mm_pool_lifecycle import (
        _gather_tokenspeed_cohort,
        seal_tokenspeed_model_pools,
    )

    # World: dp=2, pp=2, tp=2 (8 ranks total), gathered in shuffled DP/PP order.
    world_members = [
        (pp, dp, tp, {"rank": pp * 2 + tp, "mm_endpoint": "mm0", "mm_epoch": 1, "device": dp * 4 + pp * 2 + tp})
        for dp in (1, 0)
        for pp in (1, 0)
        for tp in (1, 0)
    ]
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 8)

    def _fake_gather_slots(out, obj, group=None):
        for idx, item in enumerate(world_members):
            out[idx] = item

    monkeypatch.setattr(dist, "all_gather_object", _fake_gather_slots)
    local_member = {"rank": 2, "mm_endpoint": "mm0", "mm_epoch": 1, "device": 6}
    slot_domain, cold_slot_domain = _gather_tokenspeed_cohort(
        local_member,
        cohort_size=4,
        dp_rank=1,
        participant_rank=2,
        pp_rank=1,
        tp_rank=0,
    )
    assert [m["rank"] for m in slot_domain] == [0, 1, 2, 3]
    assert [m["device"] for m in slot_domain] == [4, 5, 6, 7]
    # cold_slot_domain must be stage-major (pp=0: dp0,dp1; pp=1: dp0,dp1) with contiguous rank 0..7!
    assert [m["rank"] for m in cold_slot_domain] == list(range(8))
    assert [m["device"] for m in cold_slot_domain[:4]] == [0, 1, 4, 5]
    assert [m["device"] for m in cold_slot_domain[4:]] == [2, 3, 6, 7]

    # Verify seal_tokenspeed_model_pools passes DP-scoped cohort to final_handle and full world coverage to management registration.
    recorded = {}

    class _FakeManager:
        def global_params_declarations(self, *, rank):
            recorded["decl_rank"] = rank
            return {"dp": 1, "pp": 1, "tp": rank}

        def global_params_final_handle(self, *, rank, coverage):
            recorded["final_rank"] = rank
            recorded["cohort_coverage"] = coverage
            return {"kv_cache": {"ok": True}}

        def register_local_global_params_management(self, *, coverage, rank):
            recorded["reg_rank"] = rank
            recorded["complete_coverage"] = coverage

    class _WorldCollective:
        def all_gather_object(self, tagged):
            out = []
            for dp in (0, 1):
                for pp in (0, 1):
                    for tp in (0, 1):
                        if (dp, pp, tp) == (1, 1, 0):
                            out.append(tagged)
                        else:
                            out.append(
                                {
                                    "_omni_pool_seal_envelope": True,
                                    "dp_rank": dp,
                                    "pp_rank": pp,
                                    "tp_rank": tp,
                                    "participant_rank": dp * 4 + pp * 2 + tp,
                                    "declarations": {"dp": dp, "pp": pp, "tp": tp},
                                }
                            )
            return out

    cache = SimpleNamespace(_params_manager=_FakeManager(), _mm_allocated_regions=[{"region_id": "r0"}])
    seal_tokenspeed_model_pools(
        cache,
        tp_rank=0,
        tp_size=2,
        pp_rank=1,
        pp_size=2,
        dp_rank=1,
        collective_group=_WorldCollective(),
    )
    assert recorded["decl_rank"] == 0
    assert recorded["final_rank"] == 0
    assert recorded["reg_rank"] == 0
    assert len(recorded["cohort_coverage"]) == 4
    assert all(entry["dp"] == 1 for entry in recorded["cohort_coverage"])
    assert len(recorded["complete_coverage"]) == 8
    assert [(e["pp"], e["dp"], e["tp"]) for e in recorded["complete_coverage"]] == [
        (pp, dp, tp) for pp in (0, 1) for dp in (0, 1) for tp in (0, 1)
    ]


@_SKIP_NO_TOKENSPEED
def test_tokenspeed_override_extend_forward_op_skips_external_warm_prefix():
    from types import SimpleNamespace
    import torch
    from omni_flow.compute_flow.llm.backends.tokenspeed.request_cache import (
        TokenSpeedExternalRequestContext,
        TokenSpeedRequestCache,
    )

    rc = TokenSpeedRequestCache()
    rc.register_request(
        TokenSpeedExternalRequestContext(rid="warm-req", page_slots=(1, 2, 3), prefix_len=4)
    )
    rc.register_request(
        TokenSpeedExternalRequestContext(rid="cold-req", page_slots=(4, 5), prefix_len=0)
    )
    forward_op = SimpleNamespace(
        request_ids=("warm-req", "cold-req"),
        input_lengths=[6, 3],
        extend_prefix_lens=[0, 0],
        input_ids=torch.tensor([10, 11, 12, 13, 14, 15, 20, 21, 22], dtype=torch.int32),
        num_extends=lambda: 2,
    )
    updated = rc.override_extend_forward_op(forward_op=forward_op)
    assert updated.extend_prefix_lens == [4, 0]
    assert updated.input_lengths == [2, 3]
    assert updated.input_ids.tolist() == [14, 15, 20, 21, 22]
    # Unmodified when already prefixed by local radix cache
    already = SimpleNamespace(
        request_ids=("warm-req",),
        input_lengths=[2],
        extend_prefix_lens=[4],
        input_ids=torch.tensor([14, 15], dtype=torch.int32),
        num_extends=lambda: 1,
    )
    assert rc.override_extend_forward_op(forward_op=already) is already


@_SKIP_NO_TOKENSPEED
def test_tokenspeed_per_field_regions_register_head_shards_and_layer_components(tmp_path):
    import json
    from types import SimpleNamespace
    import torch
    from omni_flow.compute_flow.llm.backends.tokenspeed.mm_pool_lifecycle import (
        allocate_tokenspeed_external_regions,
    )
    from omni_flow.compute_flow.llm.backends.tokenspeed.request_cache import (
        TokenSpeedRequestCache,
    )

    (tmp_path / "config.json").write_text(
        json.dumps({"num_key_value_heads": 4, "num_hidden_layers": 2}),
        encoding="utf-8",
    )
    recorded = {"allocs": []}

    class _FakeManager:
        def configure_model_layout(self, tp_size, canonical_slices, **kwargs):
            recorded["canonical_slices"] = canonical_slices

        def alloc_global_params(self, name, **kwargs):
            recorded["allocs"].append(kwargs)
            return torch.zeros(4096, dtype=torch.uint8), kwargs["page_count"]

    rc = TokenSpeedRequestCache(config={"enable_omni_kv_cache": True})
    rc.bind_params_manager(_FakeManager())
    spec = SimpleNamespace(
        memory_plan=SimpleNamespace(
            num_lcm_blocks=3,
            prefix_granularity=16,
            groups=(SimpleNamespace(cache_blocks_per_lcm_block=1),),
            fields=(
                SimpleNamespace(field_id="layer.0.k"),
                SimpleNamespace(field_id="layer.0.v"),
            ),
        ),
        storage_plan=SimpleNamespace(
            regions=(
                SimpleNamespace(region_id="plane.0.k", placement="device", size_bytes=4096),
                SimpleNamespace(region_id="plane.0.v", placement="device", size_bytes=4096),
            ),
            fields=(
                SimpleNamespace(field_id="layer.0.k", region_id="plane.0.k", offset_bytes=0),
                SimpleNamespace(field_id="layer.0.v", region_id="plane.0.v", offset_bytes=0),
            ),
        ),
    )
    server_args = SimpleNamespace(
        enable_omni_kv_cache=True,
        model_path=str(tmp_path),
        tp_size=2,
        tp_rank=1,
        pp_size=1,
        pp_rank=0,
        dp_size=1,
    )
    regions = allocate_tokenspeed_external_regions(rc, spec=spec, server_args=server_args, device="cpu")
    assert set(regions.keys()) == {"plane.0.k", "plane.0.v"}
    assert recorded["canonical_slices"] == [["0", "1", "2", "3"]]
    assert [a["sub_names_list"] for a in recorded["allocs"]] == [[["layer.0.k"]], [["layer.0.v"]]]
    assert all(a["slice_names_list"] == [["2", "3"]] for a in recorded["allocs"])


@_SKIP_NO_TOKENSPEED
def test_tokenspeed_staged_prefill_context_arms_and_commits_waves():
    from omni_flow.compute_flow.llm.backends.tokenspeed.request_cache import (
        TokenSpeedExternalRequestContext,
        TokenSpeedRequestCache,
    )

    waves = []
    rc = TokenSpeedRequestCache(config={"enable_staged_preload": True, "staged_preload_layer_stride": 1})
    _, emitter = rc.configure_stage_schedule(
        parameter="m:kv_cache",
        revision="r1",
        producer_fields_by_step=(("layer.0.k", "layer.0.v"), ("layer.1.k", "layer.1.v")),
        layer_stride=1,
    )
    rc._stage_wave_dispatcher = lambda w: waves.append(w)
    rc.register_request(
        TokenSpeedExternalRequestContext(
            rid="r-staged",
            staged_request_id=9,
            staged_stream_id=77,
            content_page_ids=(101, 102),
        )
    )
    ctx = rc.staged_prefill_context(rids=("r-staged",), is_terminal_chunk=True)
    assert ctx is not None
    with ctx:
        emitter.record_cache()
        emitter.record_cache()
        ctx.commit()
    assert len(waves) == 3
    assert waves[0]["components"] == ["layer.0.k", "layer.0.v"]
    assert waves[1]["components"] == ["layer.1.k", "layer.1.v"]
    assert waves[2]["commit"] is True


@_SKIP_NO_TOKENSPEED
def test_sglang_and_tokenspeed_dispatch_via_native_submit_without_asyncio_loop():
    from omni_flow.compute_flow.llm.backends.sglang.native_pool_lifecycle import (
        _bind_staged_transfer_schedule,
    )
    from omni_flow.compute_flow.llm.backends.tokenspeed.request_cache import (
        TokenSpeedExternalRequestContext,
        TokenSpeedRequestCache,
    )

    submitted = []

    class _FakeNativeClient:
        def submit_staged_preload_wave_compact(self, **kwargs):
            submitted.append(kwargs)
            return True

    class _FakePool:
        external_layer_ids = (0, 1)
        kv_buffer = [None, None]

        def register_layer_ready_hook(self, hook):
            self.hook = hook

    fake_client = _FakeNativeClient()
    kv_manifest = {
        "resource": {"parameter": "ds:kv_cache", "revision": "r1", "schema": "native-paged-v2"},
        "components": [
            {"component": '["kv_buffer","0"]', "resource_group": {"kind": "token_pages"}},
            {"component": '["kv_buffer","1"]', "resource_group": {"kind": "token_pages"}},
        ],
    }
    cache = SimpleNamespace(
        server_args=SimpleNamespace(request_cache_config={"enable_staged_preload": True, "staged_preload_layer_stride": 1}),
        params_manager=SimpleNamespace(
            parameter_name=lambda cap: f"ds:{cap}",
            model_manifests={"kv_cache": kv_manifest},
            _native_client=fake_client,
        ),
        revision="r1",
        run_device="cpu",
        _native_window_checkpoint_views={},
    )
    pool = _FakePool()
    _bind_staged_transfer_schedule(cache, SimpleNamespace(token_to_kv_pool=pool))
    cache._active_staged_request_id = 55
    cache._active_staged_owner = (7, 9)
    with StagedPrefillSession(
        emitter=cache._stage_emitter,
        schedule=cache._stage_schedule,
        stream_id=55,
        page_ids=[10, 11],
        parameter=cache._stage_parameter,
        revision=cache._stage_revision,
        schema=cache._stage_schema,
        dispatch_wave=cache._stage_wave_dispatcher,
    ) as session:
        pool.hook(0)
        pool.hook(1)
        session.commit()
    assert len(submitted) == 3
    assert submitted[0]["components"] == ['["kv_buffer","0"]']
    assert submitted[0]["schema"] == "native-paged-v2"
    assert submitted[0]["owner"] == (7, 9)
    assert submitted[1]["components"] == ['["kv_buffer","1"]']
    assert submitted[2]["commit"] is True

    submitted.clear()
    ts_manifest = {
        "resource": {"parameter": "ts:kv_cache", "revision": "r2", "schema": "native-paged-v2"},
        "components": [
            {"component": '["layer.0.latent_kv"]', "resource_group": {"kind": "token_pages"}},
            {"component": '["layer.1.latent_kv"]', "resource_group": {"kind": "token_pages"}},
        ],
    }
    rc = TokenSpeedRequestCache(config={"enable_staged_preload": True, "staged_preload_layer_stride": 1})
    rc.bind_params_manager(
        SimpleNamespace(
            parameter_name=lambda cap: f"ts:{cap}",
            model_manifests={"kv_cache": ts_manifest},
            _native_client=fake_client,
        )
    )
    emitter = rc.get_stage_step_counter(
        producer_fields_by_step=(("layer.0.latent_kv",), ("layer.1.latent_kv",)),
    )
    rc.register_request(
        TokenSpeedExternalRequestContext(
            rid="r-ts-native",
            staged_request_id=88,
            staged_stream_id=88,
            staged_owner=(3, 4),
            content_page_ids=(201, 202),
        )
    )
    ctx = rc.staged_prefill_context(rids=("r-ts-native",), is_terminal_chunk=True)
    with ctx:
        emitter.record_cache()
        emitter.record_cache()
        ctx.commit()
    assert len(submitted) == 3
    assert submitted[0]["components"] == ['["layer.0.latent_kv"]']
    assert submitted[0]["parameter"] == "ts:kv_cache"
    assert submitted[0]["schema"] == "native-paged-v2"
    assert submitted[0]["owner"] == (3, 4)
    assert submitted[2]["commit"] is True


@_SKIP_NO_TOKENSPEED
def test_multi_request_staged_prefill_session_and_tokenspeed_chunk_dedup():
    from omni_flow.compute_flow.llm.staged_transfer import (
        MultiStagedPrefillSession,
        StageProgressEmitter,
        StagedPrefillSession,
    )
    from omni_flow.compute_flow.llm.backends.tokenspeed.request_cache import (
        TokenSpeedExternalRequestContext,
        TokenSpeedRequestCache,
    )

    emitter = StageProgressEmitter(total_steps=4, layer_stride=2)
    schedule = {
        "parameter": "m:kv_cache",
        "revision": "r1",
        "stages": [
            {"stage_id": 0, "components": ['["kv_buffer","0"]', '["kv_buffer","1"]'], "terminal_chunk_only": False},
            {"stage_id": 1, "components": ['["kv_buffer","2"]', '["kv_buffer","3"]'], "terminal_chunk_only": False},
        ],
    }
    dispatched = []
    s1 = StagedPrefillSession(
        emitter=emitter,
        schedule=schedule,
        stream_id=101,
        page_ids=[1, 2],
        dispatch_wave=lambda w: dispatched.append(("r1", w)),
    )
    s2 = StagedPrefillSession(
        emitter=emitter,
        schedule=schedule,
        stream_id=202,
        page_ids=[9],
        dispatch_wave=lambda w: dispatched.append(("r2", w)),
    )
    multi = MultiStagedPrefillSession(emitter=emitter, sessions=[s1, s2])
    with multi:
        for lid in range(4):
            emitter.on_layer_written(lid)
        multi.commit()
    r1_waves = [w for tag, w in dispatched if tag == "r1"]
    r2_waves = [w for tag, w in dispatched if tag == "r2"]
    assert len(r1_waves) == 3 and r1_waves[-1]["commit"] is True
    assert len(r2_waves) == 3 and r2_waves[-1]["commit"] is True
    assert r1_waves[0]["page_ids"] == [1, 2]
    assert r2_waves[0]["page_ids"] == [9]

    # TokenSpeed: mid-chunk prefill must not emit partial/duplicate waves,
    # terminal chunk emits once for all active requests in the batch, and a
    # subsequent forward step for the same rid does not re-emit.
    ts_waves = []
    rc = TokenSpeedRequestCache(config={"enable_staged_preload": True, "staged_preload_layer_stride": 2})
    _, ts_emitter = rc.configure_stage_schedule(
        parameter="ts:kv_cache",
        revision="r1",
        producer_fields_by_step=(("l0",), ("l1",), ("l2",), ("l3",)),
        layer_stride=2,
    )
    rc._stage_wave_dispatcher = lambda w: ts_waves.append(w)
    rc.register_request(TokenSpeedExternalRequestContext(
        rid="ts-a", staged_request_id=10, staged_stream_id=10, content_page_ids=(50,),
    ))
    rc.register_request(TokenSpeedExternalRequestContext(
        rid="ts-b", staged_request_id=20, staged_stream_id=20, content_page_ids=(60, 61),
    ))
    assert rc.staged_prefill_context(rids=("ts-a", "ts-b"), is_terminal_chunk=False) is None
    ctx = rc.staged_prefill_context(rids=("ts-a", "ts-b"), is_terminal_chunk=True)
    assert isinstance(ctx, MultiStagedPrefillSession)
    with ctx:
        for _ in range(4):
            ts_emitter.record_cache()
        ctx.commit()
    assert len([w for w in ts_waves if w["stream_id"] == 10]) == 3
    assert len([w for w in ts_waves if w["stream_id"] == 20]) == 3
    # Already dispatched: no duplicate re-emission on follow-up steps.
    assert rc.staged_prefill_context(rids=("ts-a", "ts-b"), is_terminal_chunk=True) is None


def test_sglang_swa_pool_local_layer_indices_trigger_staged_waves():
    """SWAKVPool.set_kv_buffer calls full_kv_pool with local indices 0..N-1 (layer=None)."""
    hook_holder = {}

    class FakeFullSubPool:
        # Sparse global layer IDs (e.g. Gemma4 full-attention layers every 6th layer).
        external_layer_ids = (5, 11, 17, 23, 29, 35)
        k_buffer = [None] * 6
        v_buffer = [None] * 6

        def register_layer_ready_hook(self, hook):
            hook_holder["hook"] = hook

    class FakeSWAKVPool:
        def __init__(self):
            self.full_kv_pool = FakeFullSubPool()
            self.swa_kv_pool = object()
            self.layers_mapping = {lid: (idx, False) for idx, lid in enumerate(self.full_kv_pool.external_layer_ids)}

    cache = SimpleNamespace(
        server_args=SimpleNamespace(
            request_cache_config={"enable_staged_preload": True, "staged_preload_layer_stride": 2}
        ),
        params_manager=SimpleNamespace(parameter_name=lambda cap: f"gemma4:{cap}"),
        revision="r1",
        _native_window_checkpoint_views={},
    )
    runner = SimpleNamespace(token_to_kv_pool=FakeSWAKVPool())
    _bind_staged_transfer_schedule(cache, runner)
    assert "hook" in hook_holder
    assert len(cache._stage_schedule["stages"]) == 3

    dispatched = []
    session = StagedPrefillSession(
        emitter=cache._stage_emitter,
        schedule=cache._stage_schedule,
        stream_id=777,
        page_ids=[9001],
        page_offset=0,
        page_valid_tokens=[(9001, 2048, 8192)],
        parameter=cache._stage_parameter,
        revision=cache._stage_revision,
        schema=cache._stage_schema,
        is_terminal_chunk=True,
        dispatch_wave=dispatched.append,
    )
    with session:
        # SWAKVPool passes local indices 0..5, NOT global IDs 5, 11, ..., 35.
        for local_idx in range(6):
            hook_holder["hook"](local_idx)
        session.commit()

    assert len(dispatched) == 4  # 3 layer waves + 1 commit wave
    assert [w["stage_id"] for w in dispatched[:3]] == [0, 1, 2]
    assert dispatched[0]["components"] == ['["k_buffer","5"]', '["v_buffer","5"]', '["k_buffer","11"]', '["v_buffer","11"]']
    assert dispatched[0]["page_offset"] == 0
    assert dispatched[0]["page_valid_tokens"] == [(9001, 2048, 8192)]
    assert dispatched[-1]["commit"] is True


def test_staged_prefill_session_commit_on_complete_for_chunked_delta_slices():
    """Multi-chunk delta slices commit their own page-range stream immediately."""
    emitter = StageProgressEmitter(total_steps=4, layer_stride=2)
    schedule = build_stage_schedule_from_sglang_layers(
        parameter="m:kv_cache",
        revision="r1",
        layer_ids=[0, 1, 2, 3],
        field_names=("kv_buffer",),
        terminal_only_components=("linear_state",),
        layer_stride=2,
    )
    assert len(schedule["stages"]) == 3  # 2 streaming stages + 1 terminal_chunk_only stage

    waves = []
    # Non-terminal chunk completing pages [2, 3] at page_offset=2 with commit_on_complete=True.
    chunk_session = StagedPrefillSession(
        emitter=emitter,
        schedule=schedule,
        stream_id=(55 << 16) | 2,
        page_ids=[200, 201],
        page_offset=2,
        is_terminal_chunk=False,
        commit_on_complete=True,
        dispatch_wave=waves.append,
    )
    with chunk_session:
        for lid in range(4):
            emitter.on_layer_written(lid)
        chunk_session.commit()

    # Only the 2 non-terminal streaming stages + 1 commit frame fire (no terminal_chunk_only stage).
    assert len(waves) == 3
    assert [w["stage_id"] for w in waves[:2]] == [0, 1]
    assert waves[0]["page_ids"] == [200, 201]
    assert waves[0]["page_offset"] == 2
    assert waves[-1]["commit"] is True
