# SPDX-License-Identifier: Apache-2.0
"""Request-local Cache-DiT skip/refresh reference policy."""

from __future__ import annotations

from dataclasses import dataclass

from ..config import CacheDitConfig
from .base import (
    CacheAccelerationError,
    CacheAction,
    CacheDecision,
    CacheFeatureEntry,
    CacheObservation,
    CachePhase,
    CacheStateKey,
    CacheStateStore,
)
from .profiles import CacheDitProfileEvaluator, CacheDitTopology, FeatureSnapshot


@dataclass(slots=True)
class _RowPolicyState:
    last_step: int = -1
    last_phase: CachePhase | None = None
    continuous_skips: int = 0
    decision_epoch: int = 0


class CacheDitPolicy:
    """Pure decision rules plus explicit feature publication after full compute."""

    def __init__(self, config: CacheDitConfig, store: CacheStateStore) -> None:
        if not isinstance(config, CacheDitConfig):
            raise CacheAccelerationError("CacheDitPolicy requires CacheDitConfig")
        if not isinstance(store, CacheStateStore):
            raise CacheAccelerationError("CacheDitPolicy requires CacheStateStore")
        self.config = config
        self.store = store
        self._states: dict[CacheStateKey, _RowPolicyState] = {}

    def decide(self, observation: CacheObservation) -> CacheDecision:
        if not isinstance(observation, CacheObservation):
            raise CacheAccelerationError("Cache-DiT decide requires CacheObservation")
        state = self._states.setdefault(observation.key, _RowPolicyState())
        canonical_reforward = (
            observation.phase is CachePhase.CANONICAL_COMMIT
            and state.last_phase is CachePhase.DENOISE
            and observation.step_index == state.last_step
        )
        if observation.step_index < state.last_step or (
            observation.step_index == state.last_step and not canonical_reforward
        ):
            raise CacheAccelerationError(
                "Cache-DiT steps must be strictly increasing per row"
            )
        state.last_step = observation.step_index
        state.last_phase = observation.phase
        state.decision_epoch += 1
        if not observation.active:
            return self._decision(observation, CacheAction.INACTIVE, "inactive", state)
        if observation.phase is CachePhase.CANONICAL_COMMIT:
            state.continuous_skips = 0
            return self._decision(
                observation,
                CacheAction.FULL_COMPUTE,
                "canonical_commit_bypass",
                state,
            )
        entry = self.store.get(observation.key)
        if observation.step_index < self.config.warmup_steps:
            return self._refresh(observation, state, "warmup")
        if (
            observation.force_refresh
            or observation.step_index in self.config.force_refresh_steps
        ):
            return self._refresh(observation, state, "forced_refresh")
        if entry is None:
            return self._refresh(observation, state, "cache_miss")
        if (
            self.config.max_continuous_skips > 0
            and state.continuous_skips >= self.config.max_continuous_skips
        ):
            return self._refresh(observation, state, "max_continuous_skips")
        if self.config.threshold is None or observation.statistic is None:
            return self._refresh(observation, state, "statistic_unavailable")
        if float(observation.statistic) > self.config.threshold:
            return self._refresh(observation, state, "threshold_exceeded")
        state.continuous_skips += 1
        return self._decision(observation, CacheAction.SKIP, "threshold_hit", state)

    def publish_refresh(
        self, decision: CacheDecision, entry: CacheFeatureEntry
    ) -> tuple[CacheFeatureEntry, ...]:
        if decision.action is not CacheAction.REFRESH:
            raise CacheAccelerationError(
                "only refresh decisions can publish feature state"
            )
        if (decision.key, decision.step_index) != (entry.key, entry.step_index):
            raise CacheAccelerationError("refresh entry does not match its decision")
        return self.store.put(entry)

    def apply_consensus(self, decision: CacheDecision) -> None:
        """Reconcile local counters after a stricter peer decision wins."""

        if not isinstance(decision, CacheDecision):
            raise CacheAccelerationError("consensus result requires CacheDecision")
        state = self._states.get(decision.key)
        if state is None or state.last_step != decision.step_index:
            raise CacheAccelerationError(
                "consensus result does not match the latest local decision"
            )
        if decision.action is not CacheAction.SKIP:
            state.continuous_skips = 0

    def complete_canonical_commit(
        self, decision: CacheDecision
    ) -> CacheFeatureEntry | None:
        if (
            not isinstance(decision, CacheDecision)
            or decision.action is not CacheAction.FULL_COMPUTE
            or decision.reason != "canonical_commit_bypass"
        ):
            raise CacheAccelerationError(
                "canonical cleanup requires its full-compute bypass decision"
            )
        self._states.pop(decision.key, None)
        return self.store.invalidate_key(
            decision.key, reason="canonical_commit_cleanup"
        )

    def invalidate_request(self, request_generation, *, reason: str):
        removed = self.store.invalidate_request(request_generation, reason=reason)
        keys = tuple(
            key for key in self._states if key.request_generation == request_generation
        )
        for key in keys:
            del self._states[key]
        return removed

    def _refresh(
        self,
        observation: CacheObservation,
        state: _RowPolicyState,
        reason: str,
    ) -> CacheDecision:
        state.continuous_skips = 0
        return self._decision(observation, CacheAction.REFRESH, reason, state)

    @staticmethod
    def _decision(
        observation: CacheObservation,
        action: CacheAction,
        reason: str,
        state: _RowPolicyState,
    ) -> CacheDecision:
        return CacheDecision(
            observation.key,
            observation.step_index,
            action,
            reason,
            observation.statistic,
            state.decision_epoch,
            observation.decision_group_digest,
        )


class CacheDitRuntime:
    """Coordinates profile statistics, policy state and owned feature storage."""

    def __init__(
        self,
        config: CacheDitConfig,
        topology: CacheDitTopology,
        store: CacheStateStore,
        *,
        taylor_order: int = 2,
    ) -> None:
        if not isinstance(topology, CacheDitTopology):
            raise CacheAccelerationError("CacheDitRuntime requires CacheDitTopology")
        self.config = config
        self.topology = topology
        self.policy = CacheDitPolicy(config, store)
        self.taylor_order = taylor_order
        self._profiles: dict[CacheStateKey, CacheDitProfileEvaluator] = {}

    def decide(
        self,
        key: CacheStateKey,
        step_index: int,
        *,
        probe: FeatureSnapshot | None = None,
        phase: CachePhase = CachePhase.DENOISE,
        active: bool = True,
        force_refresh: bool = False,
        decision_group_digest: str | None = None,
    ) -> CacheDecision:
        statistic = None
        if active and phase is CachePhase.DENOISE and probe is not None:
            if probe.step_index != step_index:
                raise CacheAccelerationError("probe step does not match decision step")
            statistic = self._profile(key).statistic(probe)
        return self.policy.decide(
            CacheObservation(
                key,
                step_index,
                statistic,
                phase,
                active,
                force_refresh,
                decision_group_digest,
            )
        )

    def publish_refresh(
        self,
        decision: CacheDecision,
        entry: CacheFeatureEntry,
        probe: FeatureSnapshot,
    ) -> tuple[CacheFeatureEntry, ...]:
        if probe.step_index != decision.step_index:
            raise CacheAccelerationError("refresh probe does not match decision step")
        profile = self._profile(decision.key)
        selected = profile.validate_refresh(probe)
        evicted = self.policy.publish_refresh(decision, entry)
        profile.record_refresh(selected)
        return evicted

    def apply_consensus(self, decision: CacheDecision) -> None:
        self.policy.apply_consensus(decision)

    def complete_canonical_commit(
        self, decision: CacheDecision
    ) -> CacheFeatureEntry | None:
        removed = self.policy.complete_canonical_commit(decision)
        profile = self._profiles.pop(decision.key, None)
        if profile is not None:
            profile.invalidate()
        return removed

    def invalidate_request(self, request_generation, *, reason: str):
        removed = self.policy.invalidate_request(request_generation, reason=reason)
        keys = tuple(
            key
            for key in self._profiles
            if key.request_generation == request_generation
        )
        for key in keys:
            self._profiles[key].invalidate()
            del self._profiles[key]
        return removed

    def _profile(self, key: CacheStateKey) -> CacheDitProfileEvaluator:
        profile = self._profiles.get(key)
        if profile is None:
            profile = CacheDitProfileEvaluator(
                self.config,
                self.topology,
                taylor_order=self.taylor_order,
            )
            self._profiles[key] = profile
        return profile


__all__ = ("CacheDitPolicy", "CacheDitRuntime")
