# SPDX-License-Identifier: Apache-2.0
"""Reference executor for the backend-neutral leaf ABI."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Mapping
from enum import Enum
from threading import RLock

from ..artifacts import FenceRef
from ..components import ComponentHandle, require_component_bindings
from ..domains import BackendRef, ExecutionDomainSpec
from ..identity import FrozenParams, RequestGeneration, stable_digest
from ..runtime.abort import RequestAbortToken
from ..runtime.state import ArtifactValue
from .protocol import (
    BackboneContractError,
    BackboneForwardPlan,
    BackboneForwardResult,
    BackendHealth,
    BackendStatus,
    BatchedBackboneForwardPlan,
    BatchedBackboneForwardResult,
    ForwardRowPlan,
    ForwardRowResult,
    validate_batched_forward_result,
    validate_forward_result,
)


class ExecutorStateError(RuntimeError):
    """Raised for invalid executor lifecycle or request state."""


class BackboneAborted(ExecutorStateError):
    """Raised at a leaf safe point for exactly one request generation."""


class BindingMode(str, Enum):
    INLINE = "inline"
    COLOCATED = "colocated"
    EXTERNAL = "external"


LeafHandler = Callable[
    [ForwardRowPlan, BackboneForwardPlan],
    tuple[ArtifactValue, ...] | Awaitable[tuple[ArtifactValue, ...]],
]


class ReferenceBackboneExecutor:
    """Correctness executor used to validate every placement against one ABI.

    ``BindingMode`` is deliberately metadata only: inline, colocated and
    external placements must preserve row identity, ownership, abort and result
    validation semantics.
    """

    def __init__(
        self,
        execution_domain: ExecutionDomainSpec,
        component_handles: tuple[ComponentHandle, ...],
        handlers: Mapping[tuple[str, str], LeafHandler],
        *,
        binding_mode: BindingMode = BindingMode.INLINE,
    ) -> None:
        if not isinstance(execution_domain, ExecutionDomainSpec):
            raise BackboneContractError(
                "executor requires a validated ExecutionDomainSpec"
            )
        if not isinstance(binding_mode, BindingMode):
            binding_mode = BindingMode(binding_mode)
        handles = require_component_bindings(
            execution_domain.component_refs, component_handles
        )
        normalized_handlers: dict[tuple[str, str], LeafHandler] = {}
        for key, handler in handlers.items():
            if (
                not isinstance(key, tuple)
                or len(key) != 2
                or not all(isinstance(item, str) and item for item in key)
                or not callable(handler)
            ):
                raise BackboneContractError("executor handler registration is invalid")
            normalized_handlers[key] = handler
        self._execution_domain = execution_domain
        self._component_handles = handles
        self._handlers = normalized_handlers
        self.binding_mode = binding_mode
        self._health = BackendHealth.NEW
        self._detail = ""
        self._aborted: set[str] = set()
        self._active: set[str] = set()
        self._lock = RLock()

    @property
    def backend_ref(self) -> BackendRef:
        return self._execution_domain.backend_ref

    @property
    def execution_domain(self) -> ExecutionDomainSpec:
        return self._execution_domain

    def status(self) -> BackendStatus:
        with self._lock:
            return BackendStatus(self._health, self._detail)

    async def start(self) -> None:
        with self._lock:
            if self._health is BackendHealth.READY:
                return
            if self._health not in {BackendHealth.NEW, BackendHealth.STOPPED}:
                raise ExecutorStateError(
                    f"cannot start executor from {self._health.value}"
                )
            self._health = BackendHealth.READY
            self._detail = ""

    def _require_ready(self) -> None:
        if self._health is not BackendHealth.READY:
            raise ExecutorStateError(f"executor is not ready: {self._health.value}")

    def _request_aborted(
        self, request_generation: RequestGeneration, abort_token: RequestAbortToken
    ) -> bool:
        return abort_token.requested or request_generation.digest in self._aborted

    def _validate_plan(self, plan: BackboneForwardPlan) -> LeafHandler:
        if plan.execution_domain_id != self._execution_domain.domain_id:
            raise BackboneContractError("forward plan targets another domain")
        if plan.execution_domain_digest != self._execution_domain.digest:
            raise BackboneContractError("forward plan domain digest mismatch")
        expected_refs = tuple(
            self._execution_domain.component(component_id)
            for component_id in plan.operation.component_ids
        )
        require_component_bindings(expected_refs, plan.component_handles)
        bound_by_id = {item.component_id: item for item in self._component_handles}
        if any(
            bound_by_id[item.component_id].digest != item.digest
            for item in plan.component_handles
        ):
            raise BackboneContractError("forward plan component handle mismatch")
        self._execution_domain.capabilities.require(
            plan.operation.required_capabilities
        )
        key = plan.operation.kind, plan.operation.version
        try:
            return self._handlers[key]
        except KeyError as exc:
            raise BackboneContractError(
                f"no leaf handler for {key[0]!r} version {key[1]!r}"
            ) from exc

    async def execute(
        self, plan: BackboneForwardPlan, abort_token: RequestAbortToken
    ) -> BackboneForwardResult:
        if not isinstance(plan, BackboneForwardPlan):
            raise BackboneContractError("execute requires BackboneForwardPlan")
        if not isinstance(abort_token, RequestAbortToken):
            raise BackboneContractError("execute requires RequestAbortToken")
        if abort_token.request_generation != plan.request_generation:
            raise BackboneContractError("abort token belongs to another request")
        batch = BatchedBackboneForwardPlan(f"batch:{plan.plan_id}", (plan,))
        result = await self.execute_batch(batch, (abort_token,))
        if result.aborted:
            raise BackboneAborted("request aborted at a leaf row safe point")
        return result.results[0]

    async def execute_batch(
        self,
        plan: BatchedBackboneForwardPlan,
        abort_tokens: tuple[RequestAbortToken, ...],
    ) -> BatchedBackboneForwardResult:
        if not isinstance(plan, BatchedBackboneForwardPlan):
            raise BackboneContractError(
                "execute_batch requires BatchedBackboneForwardPlan"
            )
        tokens = tuple(abort_tokens)
        if not all(isinstance(item, RequestAbortToken) for item in tokens):
            raise BackboneContractError(
                "execute_batch requires RequestAbortToken entries"
            )
        tokens_by_request = {item.request_generation.digest: item for item in tokens}
        if len(tokens_by_request) != len(tokens):
            raise BackboneContractError("abort tokens contain duplicate requests")
        if set(tokens_by_request) != {
            item.request_generation.digest for item in plan.plans
        }:
            raise BackboneContractError(
                "abort tokens must exactly cover batched request generations"
            )
        with self._lock:
            self._require_ready()
            if plan.batch_id in self._active:
                raise ExecutorStateError("forward batch is already active")
            handlers = {item.plan_id: self._validate_plan(item) for item in plan.plans}
            self._active.add(plan.batch_id)
        try:
            completed: list[BackboneForwardResult] = []
            aborted: list[RequestGeneration] = []
            for request_plan in plan.plans:
                token = tokens_by_request[request_plan.request_generation.digest]
                row_results: list[ForwardRowResult] = []
                for row in request_plan.rows:
                    with self._lock:
                        if self._request_aborted(
                            request_plan.request_generation, token
                        ):
                            break
                    output = handlers[request_plan.plan_id](row, request_plan)
                    if inspect.isawaitable(output):
                        output = await output
                    with self._lock:
                        if self._request_aborted(
                            request_plan.request_generation, token
                        ):
                            break
                    row_results.append(ForwardRowResult(row.row_key, tuple(output)))
                if len(row_results) != len(request_plan.rows):
                    aborted.append(request_plan.request_generation)
                    continue
                request_fence = FenceRef(
                    "forward:"
                    + stable_digest(
                        "diffusion-v2/reference-fence", request_plan.digest
                    ),
                    producer=self.backend_ref.backend_id,
                )
                completed.append(
                    validate_forward_result(
                        request_plan,
                        BackboneForwardResult(
                            request_plan.plan_id,
                            tuple(row_results),
                            request_fence,
                            FrozenParams(
                                {
                                    "binding_mode": self.binding_mode.value,
                                    "row_count": len(row_results),
                                    "backend_id": self.backend_ref.backend_id,
                                }
                            ),
                        ),
                    )
                )
            batch_fence = FenceRef(
                "forward-batch:"
                + stable_digest("diffusion-v2/reference-batch-fence", plan.digest),
                producer=self.backend_ref.backend_id,
            )
            result = BatchedBackboneForwardResult(
                plan.batch_id,
                tuple(completed),
                tuple(aborted),
                batch_fence,
                FrozenParams(
                    {
                        "binding_mode": self.binding_mode.value,
                        "request_count": len(plan.plans),
                        "completed_requests": len(completed),
                        "aborted_requests": len(aborted),
                        "row_count": sum(len(item.rows) for item in completed),
                    }
                ),
            )
            return validate_batched_forward_result(plan, result)
        finally:
            with self._lock:
                self._active.discard(plan.batch_id)

    async def abort(self, request_generation: RequestGeneration) -> bool:
        if not isinstance(request_generation, RequestGeneration):
            raise BackboneContractError("abort requires RequestGeneration")
        with self._lock:
            digest = request_generation.digest
            if digest in self._aborted:
                return False
            self._aborted.add(digest)
            return True

    async def stop(self) -> None:
        with self._lock:
            if self._health is BackendHealth.STOPPED:
                return
            if self._active:
                self._health = BackendHealth.DRAINING
                raise ExecutorStateError("cannot stop executor with active plans")
            self._health = BackendHealth.STOPPED
            self._detail = ""


__all__ = (
    "BackboneAborted",
    "BindingMode",
    "ExecutorStateError",
    "LeafHandler",
    "ReferenceBackboneExecutor",
)
