# SPDX-License-Identifier: Apache-2.0
"""Read-only SGLang process-group binder; never initializes collectives."""

from __future__ import annotations

from enum import Enum
from threading import RLock

from ...backbone.groups import (
    GroupHandleBinding,
    GroupPlanError,
    ProcessGroupPlan,
    bind_group_refs,
)
from ...domains import GroupRef


class SglangStartupMode(str, Enum):
    COLOCATED = "colocated"
    STANDALONE = "standalone"


class SglangGroupBridge:
    """Idempotently binds handles created by the single startup owner."""

    def __init__(self, startup_mode: SglangStartupMode) -> None:
        if not isinstance(startup_mode, SglangStartupMode):
            startup_mode = SglangStartupMode(startup_mode)
        self.startup_mode = startup_mode
        self._plan_digest: str | None = None
        self._global_rank: int | None = None
        self._refs: tuple[GroupRef, ...] | None = None
        self._lock = RLock()

    def bind(
        self,
        plan: ProcessGroupPlan,
        global_rank: int,
        bindings: tuple[GroupHandleBinding, ...],
    ) -> tuple[GroupRef, ...]:
        for group in plan.groups:
            expected_initializer = {
                "tp": "sglang",
                "ep": "sglang",
                "moe": "sglang",
                "cfg": "omniflow",
                "sp": "omniflow",
                "vae": "omniflow",
            }.get(group.role)
            if (
                expected_initializer is not None
                and group.initializer != expected_initializer
            ):
                raise GroupPlanError(
                    f"group role {group.role!r} must be initialized by "
                    f"{expected_initializer!r}"
                )
        refs = bind_group_refs(plan, global_rank, bindings)
        with self._lock:
            if self._plan_digest is None:
                self._plan_digest = plan.digest
                self._global_rank = global_rank
                self._refs = refs
                return refs
            if (
                self._plan_digest != plan.digest
                or self._global_rank != global_rank
                or self._refs != refs
            ):
                raise GroupPlanError(
                    "SGLang group bridge cannot rebind a different startup plan"
                )
            return self._refs

    @property
    def plan_digest(self) -> str | None:
        with self._lock:
            return self._plan_digest


__all__ = (
    "SglangGroupBridge",
    "SglangStartupMode",
)
