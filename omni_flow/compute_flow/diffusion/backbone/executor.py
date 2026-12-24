# SPDX-License-Identifier: Apache-2.0
"""Reference executor for the backend-neutral leaf ABI."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from enum import Enum
from threading import RLock
import omni_flow_data_flow_v2_native as native
from omni_flow.compute_flow.utils.resource_program import invoke_compute_async
from omni_flow.utils.native_runtime.asyncio import call_native

from ..artifacts import FenceRef
from ..components import ComponentHandle, require_component_bindings
from ..domains import BackendRef, ExecutionDomainSpec
from ..identity import FrozenParams, RequestGeneration
from ..runtime.abort import RequestAbortToken
from ..runtime.state import ArtifactValue
from .protocol import (
    BackboneContractError,
    validate_executor_plan,
    BackboneForwardPlan,
    BackboneForwardResult,
    BackendHealth,
    BackendStatus,
    BatchedBackboneForwardPlan,
    BatchedBackboneForwardResult,
    ForwardRowPlan,
    ForwardRowResult,
)


_RESULT_TYPES = (ForwardRowResult, BackboneForwardResult, BatchedBackboneForwardResult,
                 FenceRef, FrozenParams, ArtifactValue)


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
        self._batches = native.NativeComputeBatches()
        self._compute_session = native.NativeBusinessSession()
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
            self._batches.reopen()
            self._health = BackendHealth.READY
            self._detail = ""

    def _require_ready(self) -> None:
        if self._health is not BackendHealth.READY:
            raise ExecutorStateError(f"executor is not ready: {self._health.value}")

    def _validate_plan(self, plan: BackboneForwardPlan) -> LeafHandler:
        validate_executor_plan(plan, self._execution_domain, self._component_handles)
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
        with self._lock:
            self._require_ready()
            handlers = {item.plan_id: self._validate_plan(item) for item in plan.plans}
            try:
                cursor, ticket = native.prepare_row_execution(
                    plan, tokens, self._batches, handlers,
                    self.backend_ref.backend_id, self.binding_mode.value, _RESULT_TYPES)
            except native.NativeOrchestrationError as error:
                raise BackboneContractError(str(error)) from error
            except ValueError as error:
                raise ExecutorStateError(str(error)) from error
        primary = None
        try:
            output = None
            while True:
                try:
                    done, value = cursor.advance(output)
                except native.NativeOrchestrationError as error:
                    raise BackboneContractError(str(error)) from error
                if done:
                    return value
                callback, args = value
                output = await invoke_compute_async(
                    callback, args, business_session=self._compute_session)
        except BaseException as error:
            primary = error
            raise
        finally:
            self._batches.complete(plan.batch_id, ticket, primary)

    async def abort(self, request_generation: RequestGeneration) -> bool:
        if not isinstance(request_generation, RequestGeneration):
            raise BackboneContractError("abort requires RequestGeneration")
        return await call_native(
            self._batches.abort_async, native.NativeCompletionPort,
            request_generation.digest,
        )

    async def stop(self) -> None:
        with self._lock:
            if self._health is BackendHealth.STOPPED:
                return
            if self._batches.active:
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
