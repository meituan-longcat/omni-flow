from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from .backends.torch.cache_dit import (
    TorchCacheDitError,
    TorchCacheDitRegistry,
    TorchCacheDitState,
    build_cache_dit_metadata,
)
from .config import CacheAccelerationConfig


class _Reducer:
    enabled = True

    def __init__(self) -> None:
        self.calls = 0

    def all_reduce(self, value: torch.Tensor) -> None:
        self.calls += 1
        value.mul_(2.0)


def test_torch_cache_dit_refresh_skip_and_residual_reuse() -> None:
    state = TorchCacheDitState(1, 1, 0.1, 1)
    first = torch.tensor([[1.0, 2.0]])

    assert not state.should_skip(first, step_index=0, force_refresh=False)
    state.publish(first, first + 3.0)
    current = torch.tensor([[1.05, 2.0]])
    reducer = _Reducer()
    decision = state.observe(current, step_index=1, reducer=reducer)
    assert decision.skip and decision.reason == "threshold_hit"
    torch.testing.assert_close(state.reuse(current), current + 3.0)
    assert reducer.calls == 1
    assert state.skip_steps == 1 and state.refresh_steps == 1
    assert state.resident_bytes == 16

    forced = state.observe(current, step_index=2)
    assert not forced.skip and forced.reason == "max_continuous_skips"


def test_torch_cache_dit_layout_change_refreshes_without_stale_reuse() -> None:
    state = TorchCacheDitState(1, 0, 1.0, 0)
    probe = torch.ones(1, 2)
    state.observe(probe, step_index=0)
    state.publish(probe, probe + 1)

    changed = state.observe(torch.ones(1, 3), step_index=1)
    assert not changed.skip and changed.reason == "layout_changed"
    assert state.probe is None and state.residual is None


def test_torch_cache_dit_rejects_out_of_order_and_unsafe_publish() -> None:
    state = TorchCacheDitState(1, 0, 1.0, 0)
    probe = torch.ones(2)
    state.observe(probe, step_index=0)
    with pytest.raises(TorchCacheDitError, match="increase strictly"):
        state.observe(probe, step_index=0)
    with pytest.raises(TorchCacheDitError, match="layouts differ"):
        state.publish(probe, torch.ones(3))


def test_torch_cache_dit_registry_is_request_local_bounded_and_released(
    caplog,
) -> None:
    runtime = SimpleNamespace(
        cache_acceleration_config=CacheAccelerationConfig.from_mapping(
            {
                "backend": "cache_dit",
                "feature_dtype": "bfloat16",
                "max_bytes": 1024,
                "max_cached_states": 2,
                "cache_dit": {
                    "profile": "dbcache",
                    "warmup_steps": 1,
                    "threshold": 0.1,
                    "max_continuous_skips": 1,
                },
            }
        )
    )
    registry = TorchCacheDitRegistry()
    first_batch = SimpleNamespace(
        extra=build_cache_dit_metadata(
            runtime, state_key="request-a:cond", step_index=0
        )
    )
    first = registry.begin(first_batch, layer_count=4)
    assert first is not None
    probe = torch.tensor([[1.0, 2.0]])
    assert not registry.decision(first, probe, forward_batch=first_batch)
    first.state.publish(probe, probe + 3.0)
    registry.enforce_budget(first, first_batch)
    registry.finish(first)
    assert registry.resident_bytes == 16

    second_batch = SimpleNamespace(
        extra=build_cache_dit_metadata(
            runtime,
            state_key="request-a:cond",
            step_index=1,
            release_after_forward=True,
        )
    )
    second = registry.begin(second_batch, layer_count=4)
    assert second is not None
    current = torch.tensor([[1.01, 2.0]])
    assert registry.decision(second, current, forward_batch=second_batch)
    torch.testing.assert_close(second.state.reuse(current), current + 3.0)
    with caplog.at_level("INFO"):
        registry.finish(second)
    assert registry.resident_bytes == 0
    assert "skips=1 refreshes=1" in caplog.text


def test_torch_cache_dit_registry_enforces_aggregate_budget() -> None:
    runtime = SimpleNamespace(
        cache_acceleration_config=CacheAccelerationConfig.from_mapping(
            {
                "backend": "cache_dit",
                "max_bytes": 20,
                "max_cached_states": 2,
                "cache_dit": {"profile": "dbcache", "threshold": 0.1},
            }
        )
    )
    registry = TorchCacheDitRegistry()
    invocations = []
    for key in ("request-a", "request-b"):
        batch = SimpleNamespace(
            extra=build_cache_dit_metadata(runtime, state_key=key, step_index=0)
        )
        invocation = registry.begin(batch, layer_count=4)
        assert invocation is not None
        probe = torch.tensor([[1.0, 2.0]])
        assert not registry.decision(invocation, probe, forward_batch=batch)
        invocation.state.publish(probe, probe + 1.0)
        registry.enforce_budget(invocation, batch)
        invocations.append(invocation)

    assert invocations[0].state.resident_bytes == 0
    assert invocations[1].state.resident_bytes == 16
    assert registry.resident_bytes <= 20


def test_torch_cache_dit_registry_rejects_mid_request_policy_change() -> None:
    runtime = SimpleNamespace(
        cache_acceleration_config=CacheAccelerationConfig.from_mapping(
            {
                "backend": "cache_dit",
                "max_bytes": 1024,
                "max_cached_states": 2,
                "cache_dit": {"profile": "dbcache", "threshold": 0.1},
            }
        )
    )
    registry = TorchCacheDitRegistry()
    first_batch = SimpleNamespace(
        extra=build_cache_dit_metadata(runtime, state_key="request", step_index=0)
    )
    assert registry.begin(first_batch, layer_count=4) is not None
    changed = build_cache_dit_metadata(runtime, state_key="request", step_index=1)
    changed["omni_flow_cache_dit"]["threshold"] = 0.2

    with pytest.raises(TorchCacheDitError, match="policy changed"):
        registry.begin(SimpleNamespace(extra=changed), layer_count=4)
