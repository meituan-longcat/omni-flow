from __future__ import annotations

from dataclasses import replace

import pytest

from ..artifacts import ArtifactKind, ArtifactSpec, FenceRef, Ownership, TensorHandle
from ..cache_acceleration import (
    CacheAction,
    CacheDecision,
    CacheDitPolicy,
    CacheDitRuntime,
    CacheDitTopology,
    CacheFeatureEntry,
    CacheFeatureRole,
    CacheFeatureValue,
    CacheObservation,
    CachePhase,
    CacheStateKey,
    CacheStateStore,
    FeatureSnapshot,
    FeatureVector,
    TransformerBlockPlan,
    converge_decision,
)
from ..cache_acceleration.base import CacheAccelerationError
from ..config import CacheDitConfig
from ..identity import BatchRowKey
from .test_contracts_config import _request


def _row(output: str = "output-0", branch: str = "guided") -> BatchRowKey:
    return BatchRowKey(_request().request_generation, output, branch)


def _key(
    output: str = "output-0", branch: str = "guided", chunk: int | None = 0
) -> CacheStateKey:
    return CacheStateKey(_row(output, branch), "dit-v1", "profile-v1", chunk)


def _handle(name: str, nbytes: int = 8) -> TensorHandle:
    return TensorHandle(
        f"feature/{name}",
        ArtifactSpec(name, ArtifactKind.TENSOR, (2,), "float32"),
        "cuda:0",
        ownership=Ownership.OWNED,
        ready_fence=FenceRef(f"feature-ready/{name}", producer="cache-dit"),
        nbytes=nbytes,
    )


def _store(max_bytes: int = 32, max_states: int = 4):
    released = []
    store = CacheStateStore(
        max_bytes=max_bytes,
        max_states=max_states,
        release=lambda handle, reason: released.append((handle.handle_id, reason)),
    )
    return store, released


def _entry(
    key: CacheStateKey, step: int, name: str, nbytes: int = 8
) -> CacheFeatureEntry:
    return CacheFeatureEntry(
        key,
        step,
        (
            CacheFeatureValue(
                name,
                CacheFeatureRole.BACK_REUSE,
                _handle(name, nbytes),
            ),
        ),
    )


def test_cache_state_identity_isolates_branch_chunk_and_cross_chunk_policy() -> None:
    assert _key(branch="cond") != _key(branch="uncond")
    assert _key(chunk=0) != _key(chunk=1)
    shared_0 = CacheStateKey.for_chunk(
        _row(), "dit-v1", "profile-v1", 0, cross_chunk_state=True
    )
    shared_1 = CacheStateKey.for_chunk(
        _row(), "dit-v1", "profile-v1", 1, cross_chunk_state=True
    )
    assert shared_0 == shared_1
    private = CacheStateKey.for_chunk(
        _row(), "dit-v1", "profile-v1", 1, cross_chunk_state=False
    )
    assert private.chunk_index == 1


def test_cache_dit_warmup_skip_max_skip_and_forced_refresh() -> None:
    store, _ = _store()
    policy = CacheDitPolicy(
        CacheDitConfig(
            warmup_steps=1,
            threshold=0.1,
            max_continuous_skips=1,
            force_refresh_steps=(4,),
        ),
        store,
    )
    key = _key()
    first = policy.decide(CacheObservation(key, 0, 0.0))
    assert first.action is CacheAction.REFRESH
    policy.publish_refresh(first, _entry(key, 0, "step-0"))
    skipped = policy.decide(CacheObservation(key, 1, 0.05))
    assert skipped.action is CacheAction.SKIP
    assert skipped.acceleration_read and not skipped.force_full_compute
    max_skip = policy.decide(CacheObservation(key, 2, 0.05))
    assert max_skip.action is CacheAction.REFRESH
    policy.publish_refresh(max_skip, _entry(key, 2, "step-2"))
    threshold = policy.decide(CacheObservation(key, 3, 0.2))
    assert threshold.reason == "threshold_exceeded"
    policy.publish_refresh(threshold, _entry(key, 3, "step-3"))
    forced = policy.decide(CacheObservation(key, 4, 0.0))
    assert forced.reason == "forced_refresh"


def test_cache_dit_canonical_reforward_always_bypasses_skip() -> None:
    store, _ = _store()
    policy = CacheDitPolicy(CacheDitConfig(threshold=1.0), store)
    key = _key()
    refresh = policy.decide(CacheObservation(key, 0, 0.0))
    policy.publish_refresh(refresh, _entry(key, 0, "base"))
    skip = policy.decide(CacheObservation(key, 1, 0.0))
    assert skip.action is CacheAction.SKIP
    commit = policy.decide(
        CacheObservation(key, 1, 0.0, phase=CachePhase.CANONICAL_COMMIT)
    )
    assert commit.action is CacheAction.FULL_COMPUTE
    assert commit.force_full_compute and not commit.acceleration_read
    assert commit.reason == "canonical_commit_bypass"
    with pytest.raises(CacheAccelerationError, match="only refresh"):
        policy.publish_refresh(commit, _entry(key, 1, "bad"))


def test_inactive_rows_are_explicit_and_cannot_canonical_commit() -> None:
    store, _ = _store()
    policy = CacheDitPolicy(CacheDitConfig(), store)
    inactive = policy.decide(CacheObservation(_key(), 0, None, active=False))
    assert inactive.action is CacheAction.INACTIVE
    with pytest.raises(CacheAccelerationError, match="cannot be inactive"):
        CacheObservation(
            _key("output-1"),
            0,
            None,
            phase=CachePhase.CANONICAL_COMMIT,
            active=False,
        )


def test_state_store_enforces_lru_bytes_and_request_abort_cleanup() -> None:
    store, released = _store(max_bytes=12, max_states=2)
    first = _entry(_key("output-0"), 0, "first", 8)
    second = _entry(_key("output-1"), 0, "second", 8)
    assert not store.put(first)
    assert store.put(second) == (first,)
    assert released == [("feature/first", "evicted")]
    removed = store.invalidate_request(_request().request_generation, reason="aborted")
    assert removed == (second,)
    assert released[-1] == ("feature/second", "aborted")
    assert store.nbytes == 0 and store.state_count == 0


def test_state_store_rejects_borrowed_duplicate_and_oversized_ownership() -> None:
    store, _ = _store(max_bytes=8)
    with pytest.raises(CacheAccelerationError, match="borrowed"):
        CacheFeatureEntry(
            _key(),
            0,
            (
                CacheFeatureValue(
                    "borrowed",
                    CacheFeatureRole.BACK_REUSE,
                    replace(_handle("borrowed"), ownership=Ownership.BORROWED),
                ),
            ),
        )
    handle = _handle("owned")
    store.put(
        CacheFeatureEntry(
            _key(),
            0,
            (CacheFeatureValue("owned", CacheFeatureRole.BACK_REUSE, handle),),
        )
    )
    with pytest.raises(CacheAccelerationError, match="already owned"):
        store.put(
            CacheFeatureEntry(
                _key("output-1"),
                0,
                (CacheFeatureValue("owned", CacheFeatureRole.BACK_REUSE, handle),),
            )
        )
    with pytest.raises(CacheAccelerationError, match="hard byte budget"):
        store.put(_entry(_key("output-2"), 0, "large", 9))
    with pytest.raises(CacheAccelerationError, match="reusable back"):
        CacheFeatureEntry(
            _key("output-3"),
            0,
            (
                CacheFeatureValue(
                    "front",
                    CacheFeatureRole.FRONT_REFERENCE,
                    _handle("front"),
                ),
            ),
        )


def test_cache_dit_runtime_connects_profile_statistic_policy_and_storage() -> None:
    store, released = _store()
    config = CacheDitConfig(
        profile="dbcache",
        front_blocks=("front",),
        back_blocks=("back",),
        threshold=0.1,
    )
    runtime = CacheDitRuntime(
        config,
        CacheDitTopology((TransformerBlockPlan("dit", ("front",), ("back",)),)),
        store,
    )
    key = _key()

    def probe(step: int, value: float) -> FeatureSnapshot:
        return FeatureSnapshot(step, (FeatureVector("dit:front", (value, value)),))

    refresh = runtime.decide(
        key,
        0,
        probe=probe(0, 1.0),
        decision_group_digest="cfg-wave",
    )
    assert refresh.action is CacheAction.REFRESH
    assert refresh.decision_group_digest == "cfg-wave"
    runtime.publish_refresh(refresh, _entry(key, 0, "back-0"), probe(0, 1.0))
    skipped = runtime.decide(key, 1, probe=probe(1, 1.05))
    assert skipped.action is CacheAction.SKIP
    commit = runtime.decide(
        key,
        1,
        phase=CachePhase.CANONICAL_COMMIT,
    )
    assert commit.action is CacheAction.FULL_COMPUTE
    removed = runtime.complete_canonical_commit(commit)
    assert removed is not None
    assert released == [("feature/back-0", "canonical_commit_cleanup")]
    assert (
        runtime.invalidate_request(_request().request_generation, reason="finished")
        == ()
    )


def test_canonical_cleanup_rejects_non_commit_decision() -> None:
    store, _ = _store()
    policy = CacheDitPolicy(CacheDitConfig(), store)
    refresh = policy.decide(CacheObservation(_key(), 0, None))
    with pytest.raises(CacheAccelerationError, match="canonical cleanup"):
        policy.complete_canonical_commit(refresh)


def test_runtime_validates_probe_before_mutating_owned_store() -> None:
    store, _ = _store()
    runtime = CacheDitRuntime(
        CacheDitConfig(front_blocks=("front",), back_blocks=("back",), threshold=0.1),
        CacheDitTopology((TransformerBlockPlan("dit", ("front",), ("back",)),)),
        store,
    )
    key = _key()
    decision = runtime.decide(key, 0)
    malformed = FeatureSnapshot(0, (FeatureVector("wrong", (1.0,)),))
    with pytest.raises(CacheAccelerationError, match="topology mismatch"):
        runtime.publish_refresh(decision, _entry(key, 0, "unused"), malformed)
    assert store.state_count == 0


class _Consensus:
    def __init__(self, votes):
        self.votes = votes

    def converge(self, local, **kwargs):
        return self.votes


def test_distributed_decision_uses_strictest_action_and_max_statistic() -> None:
    skip = CacheDecision(
        _key(branch="cond"),
        1,
        CacheAction.SKIP,
        "local",
        0.01,
        2,
        "cfg-wave-0",
    )
    refresh = CacheDecision(
        _key(branch="uncond"),
        1,
        CacheAction.REFRESH,
        "peer",
        0.2,
        3,
        "cfg-wave-0",
    )
    decision = converge_decision(
        skip,
        consensus=_Consensus((skip, refresh)),
        group_id="cfg",
        participants=(0, 1),
        local_rank=0,
    )
    assert decision.action is CacheAction.REFRESH
    assert decision.statistic == 0.2 and decision.decision_epoch == 3
    assert decision.key == skip.key


def test_peer_refresh_reconciles_local_continuous_skip_counter() -> None:
    store, _ = _store()
    policy = CacheDitPolicy(
        CacheDitConfig(threshold=1.0, max_continuous_skips=1), store
    )
    key = _key()
    refresh = policy.decide(CacheObservation(key, 0, 0.0))
    policy.publish_refresh(refresh, _entry(key, 0, "seed"))
    local_skip = policy.decide(CacheObservation(key, 1, 0.0))
    peer_refresh = replace(local_skip, action=CacheAction.REFRESH, reason="peer")
    policy.apply_consensus(peer_refresh)
    next_step = policy.decide(CacheObservation(key, 2, 0.0))
    assert next_step.action is CacheAction.SKIP


def test_distributed_decision_fails_closed_on_incomplete_or_activation_mismatch() -> (
    None
):
    key = _key()
    skip = CacheDecision(key, 1, CacheAction.SKIP, "local", 0.01)
    with pytest.raises(CacheAccelerationError, match="incomplete"):
        converge_decision(
            skip,
            consensus=_Consensus((skip,)),
            group_id="tp",
            participants=(0, 1),
            local_rank=0,
        )
    inactive = replace(skip, action=CacheAction.INACTIVE)
    with pytest.raises(CacheAccelerationError, match="activation differs"):
        converge_decision(
            skip,
            consensus=_Consensus((skip, inactive)),
            group_id="tp",
            participants=(0, 1),
            local_rank=0,
        )
