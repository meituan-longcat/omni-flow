# SPDX-License-Identifier: Apache-2.0
"""Deterministic priority/deadline/session fairness for scheduler candidates."""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock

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
        self._service: dict[str, int] = {}
        self._lock = RLock()

    def service(self, session_id: str) -> int:
        with self._lock:
            return self._service.get(session_id, 0)

    def account(self, candidate: InvocationCandidate) -> None:
        """Charge actual current-query work after a plan is dispatched."""

        work = max(1, candidate.demand.current_tokens)
        with self._lock:
            self._service[candidate.session_id] = (
                self._service.get(candidate.session_id, 0) + work
            )

    def rank(
        self,
        candidate: InvocationCandidate,
        *,
        now_ns: int,
        enqueue_sequence: int,
    ) -> tuple[int, int, int, int, int]:
        """Return a stable ordering key; lower values dispatch first."""

        if now_ns < 0 or enqueue_sequence < 0:
            raise FairnessError(
                "scheduler timestamps and sequence must be non-negative"
            )
        deadline = candidate.deadline_ns
        overdue = deadline is not None and deadline <= now_ns
        waited = max(0, now_ns - candidate.enqueued_ns)
        starved = self.config.starvation_ns == 0 or waited >= self.config.starvation_ns
        # Priority affects share, but starvation and expired deadlines dominate.
        effective_priority = max(0, candidate.priority)
        weight = 1 + effective_priority * self.config.priority_weight_step
        virtual_runtime = self.service(candidate.session_id) * 1024 // weight
        deadline_key = deadline if deadline is not None else 2**63 - 1
        urgency_class = 0 if overdue else 1 if starved else 2
        return (
            urgency_class,
            deadline_key,
            virtual_runtime,
            -candidate.priority,
            enqueue_sequence,
        )


__all__ = ("FairQueueState", "FairnessConfig", "FairnessError")
