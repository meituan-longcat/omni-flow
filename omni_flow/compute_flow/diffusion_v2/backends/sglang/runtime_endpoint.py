# SPDX-License-Identifier: Apache-2.0
"""V2 endpoint around a resident scheduler-neutral SGLang runtime."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Mapping
from threading import RLock
from typing import Any

from ...artifacts import FenceRef
from ...backbone.protocol import (
    BackboneForwardResult,
    BackendHealth,
    BackendStatus,
    BatchedBackboneForwardPlan,
    BatchedBackboneForwardResult,
    ForwardRowResult,
    validate_batched_forward_result,
    validate_forward_result,
)
from ...components import ComponentHandle, require_component_bindings
from ...domains import ExecutionDomainSpec
from ...identity import FrozenParams, RequestGeneration, stable_digest
from ...runtime.abort import RequestAbortToken
from .executor import EXTERNAL_FORWARD_ABI_VERSION, SglangExternalForwardError


BatchForwardResult = Mapping[
    str, tuple[tuple[Any, ...], ...]
]
BatchForward = Callable[
    [Any, BatchedBackboneForwardPlan],
    BatchForwardResult | Awaitable[BatchForwardResult],
]


class ResidentSglangEndpoint:
    """Own model load/unload and translate one V2 physical batch.

    ``batch_forward`` is model numerical code.  It receives all compatible
    plans selected by the V2 scheduler and must return plan-id keyed rows in
    plan order.  Request admission, abort, batching and result validation stay
    here and in the common orchestrator.
    """

    abi_version = EXTERNAL_FORWARD_ABI_VERSION

    def __init__(self, runtime: Any, batch_forward: BatchForward) -> None:
        for name in ("load_model", "unload", "forward"):
            if not callable(getattr(runtime, name, None)):
                raise SglangExternalForwardError(
                    f"resident runtime is missing {name}()"
                )
        if not callable(batch_forward):
            raise SglangExternalForwardError("batch_forward must be callable")
        self.runtime = runtime
        self.batch_forward = batch_forward
        self._domain: ExecutionDomainSpec | None = None
        self._handles: tuple[ComponentHandle, ...] = ()
        self._health = BackendHealth.NEW
        self._detail = ""
        self._aborted: set[str] = set()
        self._active: set[str] = set()
        self._active_generations: set[str] = set()
        self._lock = RLock()

    async def start(
        self,
        execution_domain: ExecutionDomainSpec,
        component_handles: tuple[ComponentHandle, ...],
    ) -> None:
        with self._lock:
            if self._health is BackendHealth.READY:
                if self._domain != execution_domain:
                    raise SglangExternalForwardError(
                        "endpoint is already bound to another domain"
                    )
                return
            if self._health not in {BackendHealth.NEW, BackendHealth.STOPPED}:
                raise SglangExternalForwardError(
                    f"cannot start endpoint from {self._health.value}"
                )
            handles = require_component_bindings(
                execution_domain.component_refs, component_handles
            )
        try:
            self.runtime.load_model()
        except BaseException as error:
            with self._lock:
                self._health = BackendHealth.FAILED
                self._detail = str(error)
            raise
        with self._lock:
            self._domain = execution_domain
            self._handles = handles
            self._health = BackendHealth.READY
            self._detail = ""

    def status(self) -> BackendStatus:
        with self._lock:
            health = self._health
            detail = self._detail
        if health is BackendHealth.READY and not self.runtime.is_healthy():
            return BackendStatus(BackendHealth.FAILED, "SGLang subprocess failed")
        return BackendStatus(health, detail)

    def _is_aborted(
        self, generation: RequestGeneration, tokens: Mapping[str, RequestAbortToken]
    ) -> bool:
        token = tokens[generation.digest]
        with self._lock:
            return token.requested or generation.digest in self._aborted

    async def execute_batch(
        self,
        plan: BatchedBackboneForwardPlan,
        abort_tokens: tuple[RequestAbortToken, ...],
    ) -> BatchedBackboneForwardResult:
        if not isinstance(plan, BatchedBackboneForwardPlan):
            raise SglangExternalForwardError("endpoint requires a V2 batch plan")
        tokens = {item.request_generation.digest: item for item in abort_tokens}
        if set(tokens) != {item.request_generation.digest for item in plan.plans}:
            raise SglangExternalForwardError(
                "abort tokens do not exactly cover the physical batch"
            )
        with self._lock:
            if self._health is not BackendHealth.READY:
                raise SglangExternalForwardError("endpoint is not ready")
            if plan.batch_id in self._active:
                raise SglangExternalForwardError("batch is already active")
            self._active.add(plan.batch_id)
            self._active_generations.update(
                item.request_generation.digest for item in plan.plans
            )
        try:
            active_plans = tuple(
                item
                for item in plan.plans
                if not self._is_aborted(item.request_generation, tokens)
            )
            active_ids = {item.plan_id for item in active_plans}
            aborted = [
                item.request_generation
                for item in plan.plans
                if item.plan_id not in active_ids
            ]
            resolved: BatchForwardResult = {}
            if active_plans:
                active_batch = BatchedBackboneForwardPlan(
                    f"{plan.batch_id}:active", active_plans
                )
                output = self.batch_forward(self.runtime, active_batch)
                if inspect.isawaitable(output):
                    output = await output
                if not isinstance(output, Mapping):
                    raise SglangExternalForwardError(
                        "model batch forward must return a mapping"
                    )
                resolved = output
                if set(resolved) != active_ids:
                    raise SglangExternalForwardError(
                        "model batch forward returned the wrong plan IDs"
                    )

            completed: list[BackboneForwardResult] = []
            for request_plan in active_plans:
                if self._is_aborted(request_plan.request_generation, tokens):
                    aborted.append(request_plan.request_generation)
                    continue
                row_values = tuple(resolved[request_plan.plan_id])
                if len(row_values) != len(request_plan.rows):
                    raise SglangExternalForwardError(
                        "model batch forward returned the wrong row count"
                    )
                rows = tuple(
                    ForwardRowResult(row.row_key, tuple(values))
                    for row, values in zip(request_plan.rows, row_values)
                )
                completed.append(
                    validate_forward_result(
                        request_plan,
                        BackboneForwardResult(
                            request_plan.plan_id,
                            rows,
                            FenceRef(
                                "sglang-forward:"
                                + stable_digest(
                                    "diffusion-v2/sglang-forward-fence",
                                    request_plan.digest,
                                ),
                                producer="sglang.external_forward",
                            ),
                            FrozenParams({"physical_rows": len(rows)}),
                        ),
                    )
                )
            result = BatchedBackboneForwardResult(
                plan.batch_id,
                tuple(completed),
                tuple(aborted),
                FenceRef(
                    "sglang-batch:"
                    + stable_digest("diffusion-v2/sglang-batch-fence", plan.digest),
                    producer="sglang.external_forward",
                ),
                FrozenParams(
                    {
                        "request_count": len(plan.plans),
                        "completed_requests": len(completed),
                        "aborted_requests": len(aborted),
                    }
                ),
            )
            return validate_batched_forward_result(plan, result)
        finally:
            with self._lock:
                self._active.discard(plan.batch_id)
                for item in plan.plans:
                    digest = item.request_generation.digest
                    self._active_generations.discard(digest)
                    self._aborted.discard(digest)

    async def abort(self, generation: RequestGeneration) -> bool:
        with self._lock:
            if generation.digest not in self._active_generations:
                return False
            if generation.digest in self._aborted:
                return False
            self._aborted.add(generation.digest)
            return True

    async def stop(self) -> None:
        with self._lock:
            if self._health is BackendHealth.STOPPED:
                return
            if self._active:
                self._health = BackendHealth.DRAINING
                raise SglangExternalForwardError(
                    "cannot stop endpoint with an active physical batch"
                )
        self.runtime.unload()
        with self._lock:
            self._health = BackendHealth.STOPPED
            self._detail = ""


__all__ = (
    "BatchForward",
    "BatchForwardResult",
    "ResidentSglangEndpoint",
)
