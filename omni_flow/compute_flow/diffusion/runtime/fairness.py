# SPDX-License-Identifier: Apache-2.0
"""Deterministic priority/deadline/session fairness for scheduler candidates."""

from __future__ import annotations

from dataclasses import dataclass
from omni_flow_data_flow_v2_native import NativeFairQueue

from .batch import InvocationCandidate


class FairnessError(ValueError):
    """Raised when queue ordering metadata is invalid."""


@dataclass(frozen=True, slots=True)
class FairnessConfig:
    priority_weight_step: int = 1
    starvation_ns: int = 1_000_000_000

    def __post_init__(self) -> None:
        for name in ("priority_weight_step", "starvation_ns"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise FairnessError(f"{name} must be a non-negative integer")
        if self.priority_weight_step == 0:
            raise FairnessError("priority_weight_step must be positive")


class FairQueueState:
    """Weighted virtual runtime keyed by session, independent of row position."""

    def __init__(self, config: FairnessConfig | None = None) -> None:
        config = config or FairnessConfig()
        if not isinstance(config, FairnessConfig):
            raise FairnessError("fair queue requires FairnessConfig")
        self.config = config
        self._native = NativeFairQueue(config.priority_weight_step, config.starvation_ns)

    def service(self, session_id: str) -> int:
        return self._native.service(session_id)

    def account(self, candidate: InvocationCandidate) -> None:
        self._native.account(candidate.session_id, candidate.demand.current_tokens)

    def rank(
        self,
        candidate: InvocationCandidate,
        *,
        now_ns: int,
        enqueue_sequence: int,
    ) -> tuple[int, int, int, int, int, int]:
        if now_ns < 0 or enqueue_sequence < 0:
            raise FairnessError("scheduler timestamps and sequence must be non-negative")
        return self._native.rank(candidate.session_id, candidate.priority,
            candidate.deadline_ns, candidate.enqueued_ns, now_ns, enqueue_sequence)


_NATIVE_POLICY_METHODS = tuple(
    (name, getattr(FairQueueState, name)) for name in ("rank", "account", "service")
)

__all__ = ("FairQueueState", "FairnessConfig", "FairnessError")
