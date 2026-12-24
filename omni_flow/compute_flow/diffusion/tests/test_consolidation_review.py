# SPDX-License-Identifier: Apache-2.0
"""Regression tests for diffusion_v2 consolidation, bug fixes, and device abstraction."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
import torch

from omni_flow.control_flow.sdk.protocol import RequestKey

from ..backends.torch.cache_dit_state import (
    CACHE_DIT_METADATA_KEY,
    TorchCacheDitRegistry,
    TorchCacheDitState,
)
from ..identity import RequestGeneration, stable_digest
from ..runtime.migration_adapter import PagedSglangModelNumericsBase
from ..runtime.migration_runtime import build_external_prefix_ref
from ..runtime.request_utils import (
    as_int_rows,
    as_int_tuple,
    as_json_mapping,
    coalesce_tensor,
    unwrap_single,
)


def test_request_utils_normalize_envelopes_and_tensors() -> None:
    assert unwrap_single([["ok"]]) == "ok"
    assert as_json_mapping(['{"a": 1}']) == {"a": 1}
    assert as_json_mapping(None) == {}
    assert as_int_tuple([[1, 2], [3, 4]], select_first=True) == (1, 2)
    assert as_int_tuple(torch.tensor([[5, 6]])) == (5, 6)
    assert as_int_rows("[[1, 2], [3, 4]]") == ((1, 2), (3, 4))
    merged = coalesce_tensor([torch.ones(2, 3), torch.zeros(1, 3)], name="x")
    assert tuple(merged.shape) == (3, 3)


def test_build_external_prefix_ref_produces_canonical_digests() -> None:
    generation = RequestGeneration(RequestKey("sess-1", "gc-1"), 7)
    ref = build_external_prefix_ref(
        model_namespace="bagel",
        generation=generation,
        prefix_length=128,
        prefix_hashes=(11, 22),
        model_revision=stable_digest("bagel/test", "1"),
        page_size=64,
        layout_key="mot-kv-layout",
    )
    assert ref.cache_id == f"bagel-prefix:{generation.digest}"
    assert ref.prefix_length == 128
    assert ref.semantic_layout_digest == stable_digest("bagel/mot-kv-layout", "1")
    assert ref.source_layout_digest == ref.semantic_layout_digest
    assert ref.page_size == 64
    assert ref.lease.lease_id == f"bagel-prefix/{generation.digest}"


def test_paged_sglang_numerics_base_retains_state_when_release_fails() -> None:
    generation = RequestGeneration(RequestKey("sess-2", "gc-2"), 3)

    class _FailingPlanner:
        def __init__(self) -> None:
            self.fail = True

        async def release_request_async(self, gen: RequestGeneration) -> None:
            assert gen == generation
            if self.fail:
                raise RuntimeError("transient release error")

    class _ModelNumerics(PagedSglangModelNumericsBase):
        model_id = "test_model"

        def __init__(self, runtime, planner) -> None:
            super().__init__(runtime, planner)
            self._layouts = {}

        def _release_generation_state(self, gen: RequestGeneration) -> None:
            super()._release_generation_state(gen)
            self._layouts.pop(gen.digest, None)

    planner = _FailingPlanner()
    numerics = _ModelNumerics(object(), planner)
    numerics._slot_plans[generation.digest] = "plan"
    numerics._layouts[generation.digest] = {"k": "v"}

    with pytest.raises(RuntimeError, match="transient release error"):
        asyncio.run(numerics.release_request_async(generation))
    assert generation.digest in numerics._slot_plans
    assert generation.digest in numerics._layouts

    planner.fail = False
    asyncio.run(numerics.release_request_async(generation))
    assert generation.digest not in numerics._slot_plans
    assert generation.digest not in numerics._layouts


def test_cache_dit_enforce_budget_evicts_inactive_peers_before_active() -> None:
    registry = TorchCacheDitRegistry()
    probe = torch.ones((4, 8), dtype=torch.float32)
    output = torch.full((4, 8), 2.0, dtype=torch.float32)
    # One state holds probe (128B) + residual (128B) = 256B.
    batch_a = SimpleNamespace(
        extra={
            CACHE_DIT_METADATA_KEY: {
                "state_key": "req-a",
                "step_index": 0,
                "front_block_count": 1,
                "warmup_steps": 1,
                "threshold": 0.1,
                "max_continuous_skips": 2,
                "max_bytes": 300,
                "max_cached_states": 4,
            }
        }
    )
    batch_b = SimpleNamespace(
        extra={
            CACHE_DIT_METADATA_KEY: {
                "state_key": "req-b",
                "step_index": 0,
                "front_block_count": 1,
                "warmup_steps": 1,
                "threshold": 0.1,
                "max_continuous_skips": 2,
                "max_bytes": 300,
                "max_cached_states": 4,
            }
        }
    )
    inv_a = registry.begin(batch_a, layer_count=4)
    assert inv_a is not None
    assert not registry.decision(inv_a, probe, forward_batch=batch_a)
    inv_a.state.publish(probe, output)

    inv_b = registry.begin(batch_b, layer_count=4)
    assert inv_b is not None
    assert not registry.decision(inv_b, probe, forward_batch=batch_b)
    inv_b.state.publish(probe, output)

    # Now req-a is active again; enforcing budget=300 must evict inactive req-b
    # rather than clearing active req-a just because req-a was inserted first.
    registry.enforce_budget(inv_a, batch_a)
    assert inv_a.state.probe is not None
    assert inv_b.state.probe is None
    assert registry.resident_bytes <= 300


def test_cache_dit_caches_probe_l1_without_changing_statistics() -> None:
    state = TorchCacheDitState(
        front_block_count=1,
        warmup_steps=1,
        threshold=0.5,
        max_continuous_skips=4,
    )
    p0 = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    out0 = torch.tensor([[2.0, 3.0], [4.0, 5.0]])
    assert not state.observe(p0, step_index=0).skip
    state.publish(p0, out0)
    assert state._probe_l1 is None

    p1 = torch.tensor([[1.1, 2.0], [3.0, 4.0]])
    d1 = state.observe(p1, step_index=1)
    assert d1.skip is True
    assert state._probe_l1 is not None
    assert pytest.approx(d1.statistic, rel=1e-6) == 0.1 / 10.0

    p2 = torch.tensor([[1.2, 2.0], [3.0, 4.0]])
    d2 = state.observe(p2, step_index=2)
    assert d2.skip is True
    assert pytest.approx(d2.statistic, rel=1e-6) == 0.2 / 10.0


def test_batched_cache_dit_fuses_distributed_all_reduce_to_one_collective() -> None:
    class _CountingReducer:
        def __init__(self) -> None:
            self.calls = 0
            self.shapes: list[tuple[int, ...]] = []

        @property
        def enabled(self) -> bool:
            return True

        def all_reduce(self, value: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            self.shapes.append(tuple(value.shape))
            return value

    reducer = _CountingReducer()
    registry = TorchCacheDitRegistry()
    registry._reducer = reducer
    batch0 = SimpleNamespace(
        extra={
            CACHE_DIT_METADATA_KEY: {
                "front_block_count": 1,
                "warmup_steps": 1,
                "threshold": 0.5,
                "max_continuous_skips": 4,
                "max_bytes": 1 << 20,
                "max_cached_states": 4,
                "requests": (
                    {"state_key": "r0", "token_count": 2, "step_index": 0},
                    {"state_key": "r1", "token_count": 2, "step_index": 0},
                ),
            }
        }
    )
    p0 = torch.tensor([[1.0, 2.0], [3.0, 4.0], [2.0, 1.0], [4.0, 3.0]])
    out0 = p0 + 1.0
    inv0 = registry.begin(batch0, layer_count=4)
    assert inv0 is not None
    assert registry.decision(inv0, p0, forward_batch=batch0) is False
    assert reducer.calls == 1
    assert reducer.shapes == [(2, 3)]
    inv0.state.publish(p0, out0)

    batch1 = SimpleNamespace(
        extra={
            CACHE_DIT_METADATA_KEY: {
                "front_block_count": 1,
                "warmup_steps": 1,
                "threshold": 0.5,
                "max_continuous_skips": 4,
                "max_bytes": 1 << 20,
                "max_cached_states": 4,
                "requests": (
                    {"state_key": "r0", "token_count": 2, "step_index": 1},
                    {"state_key": "r1", "token_count": 2, "step_index": 1},
                ),
            }
        }
    )
    inv1 = registry.begin(batch1, layer_count=4)
    assert inv1 is not None
    assert registry.decision(inv1, p0 + 0.05, forward_batch=batch1) is True
    assert reducer.calls == 2
    assert reducer.shapes == [(2, 3), (2, 3)]


def test_resident_runtime_unload_shuts_down_group_when_profiler_stop_fails(
    monkeypatch,
) -> None:
    from omni_flow.compute_flow.llm.backends.sglang import resident_runtime as mod
    from omni_flow.control_flow.sdk.profiler import external_backends

    calls: list[str] = []

    async def _fake_call_native(fn, port, **kwargs):
        del port, kwargs
        calls.append(getattr(fn, "__name__", str(fn)))
        return None

    monkeypatch.setattr(mod, "call_native", _fake_call_native)
    runtime = object.__new__(mod.ResidentRuntime)
    runtime._group = SimpleNamespace(is_alive=lambda: True)
    runtime._loaded = True
    runtime._profiler_session = "prof-1"
    external_backends.add(runtime)

    async def _failing_stop(body):
        del body
        raise RuntimeError("profiler stop failed")

    runtime.profiler_control = _failing_stop
    with pytest.raises(RuntimeError, match="profiler stop failed"):
        asyncio.run(runtime.unload())
    assert runtime._group is None
    assert runtime._loaded is False
    assert runtime._profiler_session is None
    assert runtime not in external_backends
    assert any("shutdown_resident_group" in name for name in calls)


def test_resident_runtime_profiler_start_failure_does_not_stick_session() -> None:
    from omni_flow.compute_flow.llm.backends.sglang import resident_runtime as mod

    runtime = object.__new__(mod.ResidentRuntime)
    runtime._group = None
    runtime._loaded = False
    runtime._profiler_session = None
    with pytest.raises(RuntimeError, match="live compute group"):
        asyncio.run(
            runtime.profiler_control({"action": "start", "session": "s-1"})
        )
    assert runtime._profiler_session is None
