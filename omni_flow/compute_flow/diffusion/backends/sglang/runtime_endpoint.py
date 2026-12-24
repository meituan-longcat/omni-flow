# SPDX-License-Identifier: Apache-2.0
"""V2 endpoint around a resident scheduler-neutral SGLang runtime."""

from __future__ import annotations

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
)
from ...components import ComponentHandle, require_component_bindings
from ...domains import ExecutionDomainSpec
from ...identity import FrozenParams, RequestGeneration
from ...runtime.abort import RequestAbortToken
from ...runtime.state import ArtifactValue
from .executor import EXTERNAL_FORWARD_ABI_VERSION, SglangExternalForwardError


BatchForwardResult = Mapping[
    str, tuple[tuple[Any, ...], ...]
]
BatchForward = Callable[
    [Any, BatchedBackboneForwardPlan],
    BatchForwardResult | Awaitable[BatchForwardResult],
]

# Bind the caller's immutable DTO ABI once, including package-relative types.
_BATCH_RESULT_TYPES = (
    ForwardRowResult, BackboneForwardResult, BatchedBackboneForwardResult,
    FenceRef, FrozenParams, ArtifactValue,
)


class ResidentSglangEndpoint:
    """Own model load/unload and translate one V2 physical batch.

    ``batch_forward`` is model numerical code.  It receives all compatible
    plans selected by the V2 scheduler and must return plan-id keyed rows in
    plan order.  Request admission, abort, batching and result validation stay
    here and in the common orchestrator.
    """

    abi_version = EXTERNAL_FORWARD_ABI_VERSION

    def __init__(self, runtime: Any, batch_forward: BatchForward) -> None:
        for name in ("load_model", "unload"):
            if not callable(getattr(runtime, name, None)):
                raise SglangExternalForwardError(
                    f"resident runtime is missing {name}()"
                )
        from omni_flow.compute_flow.utils.async_workspace_contract import require_async_workspace_contract
        require_async_workspace_contract(runtime)
        if not callable(batch_forward):
            raise SglangExternalForwardError("batch_forward must be callable")
        self.runtime = runtime
        self.batch_forward = batch_forward
        self._domain: ExecutionDomainSpec | None = None
        self._handles: tuple[ComponentHandle, ...] = ()
        self._health = BackendHealth.NEW
        self._detail = ""
        import omni_flow_data_flow_v2_native as native
        self._batches = native.NativeComputeBatches()
        self._lock = RLock()
        self._compute_session = None

    async def _call_compute(self, callback, args=()):
        # The resident collective-RPC socket has one serialized compute owner.
        # Reuse the bridge's owned completion/CUDA context contract; its waits
        # must not occupy the role's callback event loop.
        from omni_flow.compute_flow.utils.resource_program import invoke_compute_async
        if self._compute_session is None:
            import omni_flow_data_flow_v2_native as native
            self._compute_session = native.NativeBusinessSession()
        return await invoke_compute_async(callback, args,
                                          business_session=self._compute_session)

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
            self._batches.reopen()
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

    async def execute_batch(
        self,
        plan: BatchedBackboneForwardPlan,
        abort_tokens: tuple[RequestAbortToken, ...],
    ) -> BatchedBackboneForwardResult:
        if not isinstance(plan, BatchedBackboneForwardPlan):
            raise SglangExternalForwardError("endpoint requires a V2 batch plan")
        import omni_flow_data_flow_v2_native as native
        with self._lock:
            if self._health is not BackendHealth.READY:
                raise SglangExternalForwardError("endpoint is not ready")
            try:
                ticket, active_batch = native.prepare_compute_batch(
                    plan, abort_tokens, self._batches, BatchedBackboneForwardPlan)
            except (ValueError, native.NativeOrchestrationError) as error:
                raise SglangExternalForwardError(str(error)) from error
        try:
            resolved: BatchForwardResult = {}
            if active_batch is not None:
                resolved = await self._call_compute(
                    self.batch_forward, (self.runtime, active_batch))
        except BaseException as error:
            # The shared bridge has drained before this exception is observed.
            # Native completion still classifies Unknown and retains membership.
            self._batches.complete(plan.batch_id, ticket, error)
            raise
        try:
            return native.finish_compute_batch(
                plan, () if active_batch is None else active_batch.plans,
                abort_tokens, self._batches, resolved, _BATCH_RESULT_TYPES, ticket)
        except native.NativeOrchestrationError as error:
            raise SglangExternalForwardError(str(error)) from error

    async def abort(self, generation: RequestGeneration) -> bool:
        import omni_flow_data_flow_v2_native as native
        from omni_flow.utils.native_runtime.asyncio import call_native
        return await call_native(self._batches.abort_async, native.NativeCompletionPort,
                                 generation=generation.digest)

    async def stop(self) -> None:
        from omni_flow.utils.native_runtime.asyncio import call_native, CallbackDispatcher
        from omni_flow.utils.native_runtime.callbacks import is_async_callable
        from omni_flow.compute_flow.utils.resource_program import bind_native_compute
        import omni_flow_data_flow_v2_native as native
        asynchronous = is_async_callable(self.runtime.unload)
        with self._lock:
            if self._health is BackendHealth.STOPPED:
                return
            if self._batches.active:
                self._health = BackendHealth.DRAINING
                raise SglangExternalForwardError(
                    "cannot stop endpoint with an active physical batch"
                )
            self._health = BackendHealth.DRAINING
            if not asynchronous:
                if self._compute_session is None:
                    self._compute_session = native.NativeBusinessSession()
                executor, callback, args = bind_native_compute(
                    self.runtime.unload, business_session=self._compute_session)
        try:
            if asynchronous:
                import asyncio
                dispatcher = CallbackDispatcher(asyncio.get_running_loop(),
                    native.NativeDispatchPort, native.NativeCompletionPort)
                try:
                    await call_native(self._batches.close_callback_async, native.NativeCompletionPort,
                        dispatcher=dispatcher.port, callback=self.runtime.unload)
                finally:
                    await dispatcher.close()
            else:
                await call_native(self._batches.close_compute_async, native.NativeCompletionPort,
                    executor=executor, callback=callback, args=args)
        finally:
            with self._lock:
                if self._batches.closed:
                    self._health = BackendHealth.STOPPED
                    self._detail = ""
                    self._compute_session = None


__all__ = (
    "BatchForward",
    "BatchForwardResult",
    "ResidentSglangEndpoint",
)
