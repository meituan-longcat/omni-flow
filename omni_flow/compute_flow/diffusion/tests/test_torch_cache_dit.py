from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from ..backends.torch.cache_dit import (
    TorchCacheDitError,
    TorchCacheDitRegistry,
    TorchCacheDitState,
    build_cache_dit_metadata,
)
from ..config import CacheAccelerationConfig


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


def _packed_batch(*requests):
    return SimpleNamespace(extra={"omni_flow_cache_dit": {
        "front_block_count": 1, "warmup_steps": 0, "threshold": 0.1,
        "max_continuous_skips": 0, "max_cached_states": 2,
        "max_bytes": 1024, "requests": requests}})


def _request(key, count, step, **kwargs):
    return dict(state_key=key, token_count=count, step_index=step, **kwargs)


def test_packed_cache_tracks_requests_across_reordering_and_batch_size():
    registry = TorchCacheDitRegistry()
    batch = _packed_batch(_request("a", 1, 0), _request("b", 2, 0))
    invocation = registry.begin(batch, layer_count=4)
    probe = torch.ones(3, 2)
    assert not registry.decision(invocation, probe, forward_batch=batch)
    invocation.state.publish(probe, probe + torch.tensor([[3.], [7.], [7.]]))
    batch = _packed_batch(_request("b", 2, 1), _request("a", 1, 1))
    invocation = registry.begin(batch, layer_count=4)
    assert registry.decision(invocation, probe, forward_batch=batch)
    torch.testing.assert_close(invocation.state.reuse(probe), probe + torch.tensor([[7.], [7.], [3.]]))
    batch = _packed_batch(_request("b", 2, 2, release_after_forward=True))
    invocation = registry.begin(batch, layer_count=4)
    assert registry.decision(invocation, probe[:2], forward_batch=batch)
    registry.finish(invocation)
    assert set(registry._states) == {"a"}


def test_packed_cache_mixed_refresh_does_not_count_a_skip():
    registry = TorchCacheDitRegistry()
    batch = _packed_batch(_request("a", 1, 0), _request("b", 1, 0))
    invocation = registry.begin(batch, layer_count=4)
    probe = torch.ones(2, 2)
    assert not registry.decision(invocation, probe, forward_batch=batch)
    invocation.state.publish(probe, probe + 3)
    batch = _packed_batch(_request("a", 1, 1), _request("b", 1, 1, force_refresh=True))
    invocation = registry.begin(batch, layer_count=4)
    assert not registry.decision(invocation, probe, forward_batch=batch)
    invocation.state.publish(probe, probe + 4)
    assert all(s.skip_steps == 0 and s.refresh_steps == 2 for s in registry._states.values())


def test_invalid_packed_policy_does_not_evict_existing_requests():
    registry = TorchCacheDitRegistry()
    first = _packed_batch(_request("existing", 1, 0))
    registry.begin(first, layer_count=4)
    before = registry._states.copy()
    invalid = _packed_batch(_request("new", 1, 0), _request("invalid", 1, 0, threshold=1))
    with pytest.raises(TorchCacheDitError, match="policy overrides"):
        registry.begin(invalid, layer_count=4)
    assert registry._states == before


@pytest.mark.parametrize('threshold', [float('nan'), float('inf'), -float('inf')])
def test_cache_dit_rejects_non_finite_threshold(threshold):
    with pytest.raises(TorchCacheDitError, match='finite'):
        TorchCacheDitState(1, 0, threshold, 0)


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -float('inf')])
def test_cache_dit_non_finite_probe_cannot_reuse_cached_residual(value):
    state = TorchCacheDitState(1, 0, 0.1, 0)
    first = torch.ones(2, 3)
    state.observe(first, step_index=0)
    state.publish(first, first + 2)
    decision = state.observe(torch.full_like(first, value), step_index=1)
    assert not decision.skip
    assert decision.reason == 'non_finite_statistic'
    assert state.skip_steps == 0
    with pytest.raises(TorchCacheDitError, match='skip decision'):
        state.reuse(first)


def test_invalid_single_request_does_not_evict_existing_state():
    registry = TorchCacheDitRegistry()
    raw = dict(front_block_count=1, warmup_steps=0, threshold=0.1,
               max_continuous_skips=0, max_cached_states=1, state_key='existing')
    registry.begin(SimpleNamespace(extra={'omni_flow_cache_dit':raw}), layer_count=4)
    existing = registry._states['existing']
    raw = dict(raw, state_key='invalid', threshold=float('nan'))
    with pytest.raises(TorchCacheDitError, match='finite'):
        registry.begin(SimpleNamespace(extra={'omni_flow_cache_dit':raw}), layer_count=4)
    assert registry._states == {'existing':existing}
