# SPDX-License-Identifier: Apache-2.0
"""SGLang foundation executor over a startup-injected external-forward ABI.

This module deliberately does not import SGLang.  The platform bootstrap owns
the model runner, process groups and page-table binding, then injects one
versioned endpoint implementing :class:`SglangExternalForwardEndpoint`.
Diffusion V2 remains the sole owner of scheduling, admission and request abort.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ...backbone.protocol import (
    BackboneContractError,
    BackboneForwardPlan,
    BackboneForwardResult,
    BackendHealth,
    BackendStatus,
    BatchedBackboneForwardPlan,
    BatchedBackboneForwardResult,
    validate_batched_forward_result,
)
from ...components import ComponentHandle, require_component_bindings
from ...domains import BackendRef, ExecutionDomainSpec
from ...identity import RequestGeneration
from ...runtime.abort import RequestAbortToken


EXTERNAL_FORWARD_ABI_VERSION = "omniflow.sglang.external_forward.v1"


class SglangExternalForwardError(RuntimeError):
    """Raised when the injected endpoint violates the public V2 ABI."""


@runtime_checkable
class SglangExternalForwardEndpoint(Protocol):
    """Platform-owned, scheduler-free SGLang model-forward endpoint.

    Implementations consume canonical V2 plans.  Backend-private runner and
    attention objects must stay behind this interface.
    """

    @property
    def abi_version(self) -> str: ...

    async def start(
        self,
        execution_domain: ExecutionDomainSpec,
        component_handles: tuple[ComponentHandle, ...],
    ) -> None: ...

    async def execute_batch(
        self,
        plan: BatchedBackboneForwardPlan,
        abort_tokens: tuple[RequestAbortToken, ...],
    ) -> BatchedBackboneForwardResult: ...

    async def abort(self, request_generation: RequestGeneration) -> bool: ...

    async def stop(self) -> None: ...

    def status(self) -> BackendStatus: ...


class SglangExecutionBackend:
    """Validate V2 ownership contracts around one injected SGLang endpoint."""

    def __init__(
        self,
        execution_domain: ExecutionDomainSpec,
        component_handles: tuple[ComponentHandle, ...],
        endpoint: SglangExternalForwardEndpoint,
    ) -> None:
        if not isinstance(execution_domain, ExecutionDomainSpec):
            raise BackboneContractError(
                "SGLang executor requires ExecutionDomainSpec"
            )
        handles = require_component_bindings(
            execution_domain.component_refs, component_handles
        )
        required = ("start", "execute_batch", "abort", "stop", "status")
        if any(not callable(getattr(endpoint, name, None)) for name in required):
            raise SglangExternalForwardError(
                "external-forward endpoint is incomplete"
            )
        if getattr(endpoint, "abi_version", None) != EXTERNAL_FORWARD_ABI_VERSION:
            raise SglangExternalForwardError(
                "external-forward ABI mismatch: "
                f"expected={EXTERNAL_FORWARD_ABI_VERSION!r} "
                f"actual={getattr(endpoint, 'abi_version', None)!r}"
            )
        execution_domain.capabilities.require(("forward",))
        self._execution_domain = execution_domain
        self._component_handles = handles
        self._endpoint = endpoint
        self._started = False
        self._stopped = False

    @property
    def backend_ref(self) -> BackendRef:
        return self._execution_domain.backend_ref

    @property
    def execution_domain(self) -> ExecutionDomainSpec:
        return self._execution_domain

    def status(self) -> BackendStatus:
        status = self._endpoint.status()
        if not isinstance(status, BackendStatus):
            raise SglangExternalForwardError(
                "external-forward status must be BackendStatus"
            )
        return status

    async def start(self) -> None:
        if self._stopped:
            raise SglangExternalForwardError("SGLang executor is stopped")
        if self._started:
            return
        await self._endpoint.start(
            self._execution_domain, self._component_handles
        )
        status = self.status()
        if status.health is not BackendHealth.READY:
            raise SglangExternalForwardError(
                "external-forward endpoint did not become ready: "
                f"{status.health.value}: {status.detail}"
            )
        self._started = True

    def _validate_plan(self, plan: BackboneForwardPlan) -> None:
        if plan.execution_domain_id != self._execution_domain.domain_id:
            raise BackboneContractError("forward plan targets another domain")
        if plan.execution_domain_digest != self._execution_domain.digest:
            raise BackboneContractError("forward plan domain digest mismatch")
        expected = tuple(
            self._execution_domain.component(component_id)
            for component_id in plan.operation.component_ids
        )
        require_component_bindings(expected, plan.component_handles)
        bound = {item.component_id: item for item in self._component_handles}
        if any(
            bound[item.component_id].digest != item.digest
            for item in plan.component_handles
        ):
            raise BackboneContractError("forward plan component handle mismatch")
        self._execution_domain.capabilities.require(
            plan.operation.required_capabilities
        )

    async def execute(
        self,
        plan: BackboneForwardPlan,
        abort_token: RequestAbortToken,
    ) -> BackboneForwardResult:
        batch = BatchedBackboneForwardPlan(f"batch:{plan.plan_id}", (plan,))
        result = await self.execute_batch(batch, (abort_token,))
        if result.aborted:
            raise SglangExternalForwardError(
                "single forward was aborted at the external safe point"
            )
        return result.results[0]

    async def execute_batch(
        self,
        plan: BatchedBackboneForwardPlan,
        abort_tokens: tuple[RequestAbortToken, ...],
    ) -> BatchedBackboneForwardResult:
        if not self._started or self._stopped:
            raise SglangExternalForwardError("SGLang executor is not ready")
        if not isinstance(plan, BatchedBackboneForwardPlan):
            raise BackboneContractError(
                "execute_batch requires BatchedBackboneForwardPlan"
            )
        tokens = tuple(abort_tokens)
        if not all(isinstance(item, RequestAbortToken) for item in tokens):
            raise BackboneContractError("abort tokens are invalid")
        token_generations = tuple(
            item.request_generation.digest for item in tokens
        )
        plan_generations = tuple(
            item.request_generation.digest for item in plan.plans
        )
        if token_generations != plan_generations:
            raise BackboneContractError(
                "abort tokens must align with batched request plan order"
            )
        for item in plan.plans:
            self._validate_plan(item)
        result = await self._endpoint.execute_batch(plan, tokens)
        if not isinstance(result, BatchedBackboneForwardResult):
            raise SglangExternalForwardError(
                "external-forward endpoint returned an invalid result"
            )
        return validate_batched_forward_result(plan, result)

    async def abort(self, request_generation: RequestGeneration) -> bool:
        if not isinstance(request_generation, RequestGeneration):
            raise BackboneContractError("abort requires RequestGeneration")
        result = await self._endpoint.abort(request_generation)
        if not isinstance(result, bool):
            raise SglangExternalForwardError("endpoint abort must return bool")
        return result

    async def stop(self) -> None:
        if self._stopped:
            return
        await self._endpoint.stop()
        status = self.status()
        if status.health is not BackendHealth.STOPPED:
            raise SglangExternalForwardError(
                "external-forward endpoint did not stop cleanly"
            )
        self._stopped = True
        self._started = False


__all__ = (
    "EXTERNAL_FORWARD_ABI_VERSION",
    "SglangExecutionBackend",
    "SglangExternalForwardEndpoint",
    "SglangExternalForwardError",
)
