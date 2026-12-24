from __future__ import annotations

import pytest

from omni_flow.compute_flow.utils.kv_pool_barrier import (
    resolve_kv_sync_expected,
)

from ..cache.capacity import (
    DeviceMemorySnapshot,
    KVCapacityError,
    KVCapacityRequest,
    negotiate_kv_capacity_after_weight_load,
    pages_from_memory,
)


class _Manager:
    def __init__(self, calls, final_page_count=7):
        self.calls = calls
        self.final_page_count = final_page_count

    def kv_pool_barrier(self, **kwargs):
        self.calls.append(("barrier", kwargs))

    def sync_global_params_page_count(self, **kwargs):
        self.calls.append(("negotiate", kwargs))
        return self.final_page_count


def test_capacity_order_is_load_fence_barrier_measure_and_min_consensus() -> None:
    calls = []
    manager = _Manager(calls)
    request = KVCapacityRequest(
        "kv_cache",
        4,
        "cuda:0",
        "diffusion:0:cuda:0:tp0",
        expected_member_count=2,
    )

    def synchronize():
        calls.append(("device_sync",))

    def measure(device):
        calls.append(("measure", device))
        return 1000, 2000

    def propose(memory):
        calls.append(("propose", memory.free_bytes))
        return 10

    plan = negotiate_kv_capacity_after_weight_load(
        manager=manager,
        request=request,
        propose_page_count=propose,
        measure_memory=measure,
        synchronize_device=synchronize,
    )
    assert [item[0] for item in calls] == [
        "device_sync",
        "barrier",
        "device_sync",
        "measure",
        "propose",
        "negotiate",
    ]
    assert plan.local_page_count == 10
    assert plan.final_page_count == 7
    assert plan.token_capacity == 28
    assert calls[-1][1]["expected_member_count"] == 2


def test_capacity_uses_launch_expected_and_fails_closed(monkeypatch) -> None:
    monkeypatch.setenv("OMNI_FLOW_KV_SYNC_EXPECTED_AUTO", "3")
    calls = []
    request = KVCapacityRequest("kv_cache", 1, "cuda:0", "member")
    plan = negotiate_kv_capacity_after_weight_load(
        manager=_Manager(calls, final_page_count=2),
        request=request,
        propose_page_count=lambda _: 4,
        measure_memory=lambda _: (8, 16),
    )
    assert plan.expected_member_count == 3
    assert calls[-1][1]["expected_member_count"] == 3

    with pytest.raises(KVCapacityError, match="did not finalize"):
        negotiate_kv_capacity_after_weight_load(
            manager=_Manager([], final_page_count=None),
            request=request,
            propose_page_count=lambda _: 4,
            measure_memory=lambda _: (8, 16),
        )


def test_expected_resolver_prefers_auto_and_supports_legacy_barrier() -> None:
    assert resolve_kv_sync_expected({}) == 1
    assert resolve_kv_sync_expected(
        {"OMNI_FLOW_KV_BARRIERS": "omni:one:2;omni:two:4"}
    ) == 4
    assert resolve_kv_sync_expected(
        {
            "OMNI_FLOW_KV_SYNC_EXPECTED_AUTO": "3",
            "OMNI_FLOW_KV_BARRIERS": "omni:one:9",
        }
    ) == 3
    with pytest.raises(ValueError, match="must be an integer"):
        resolve_kv_sync_expected({"OMNI_FLOW_KV_SYNC_EXPECTED_AUTO": "bad"})


def test_page_estimator_reserves_memory_and_caps_pages() -> None:
    snapshot = DeviceMemorySnapshot(1000, 2000)
    assert pages_from_memory(
        snapshot, bytes_per_page=100, reserved_bytes=150
    ) == 8
    assert pages_from_memory(
        snapshot, bytes_per_page=100, max_page_count=3
    ) == 3
    with pytest.raises(KVCapacityError, match="positive"):
        pages_from_memory(snapshot, bytes_per_page=0)


def test_capacity_rejects_zero_or_unsafe_final_proposal() -> None:
    request = KVCapacityRequest("kv_cache", 1, "cuda:0", "member", 1)
    with pytest.raises(KVCapacityError, match="proposal must be positive"):
        negotiate_kv_capacity_after_weight_load(
            manager=_Manager([], 1),
            request=request,
            propose_page_count=lambda _: 0,
            measure_memory=lambda _: (8, 16),
        )
    with pytest.raises(KVCapacityError, match="exceeds"):
        negotiate_kv_capacity_after_weight_load(
            manager=_Manager([], 5),
            request=request,
            propose_page_count=lambda _: 4,
            measure_memory=lambda _: (8, 16),
        )
    with pytest.raises(KVCapacityError, match="non-negative integer"):
        negotiate_kv_capacity_after_weight_load(
            manager=_Manager([], 1),
            request=request,
            propose_page_count=lambda _: 1,
            measure_memory=lambda _: (8.5, 16),
        )
