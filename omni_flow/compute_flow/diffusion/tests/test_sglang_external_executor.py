from __future__ import annotations

import asyncio

import pytest

from ..artifacts import FenceRef
from ..backbone.protocol import (
    BackboneContractError,
    BackboneForwardResult,
    BackendHealth,
    BackendStatus,
    BatchedBackboneForwardResult,
    BatchedBackboneForwardPlan,
    ForwardRowResult,
)
from ..backends.sglang.executor import (
    EXTERNAL_FORWARD_ABI_VERSION,
    SglangExecutionBackend,
    SglangExternalForwardError,
)
from ..identity import FrozenParams
from ..runtime.abort import RequestAbortToken
from ..runtime.state import ArtifactValue
from .test_component_executor import _component, _domain, _plan, _row


class _Endpoint:
    abi_version = EXTERNAL_FORWARD_ABI_VERSION

    def __init__(self) -> None:
        self.health = BackendHealth.NEW
        self.started_with = None
        self.aborted = []

    async def start(self, domain, handles) -> None:
        self.started_with = domain, handles
        self.health = BackendHealth.READY

    async def execute_batch(self, plan, abort_tokens):
        del abort_tokens
        results = []
        for request_plan in plan.plans:
            rows = tuple(
                ForwardRowResult(
                    row.row_key,
                    (
                        ArtifactValue(
                            request_plan.operation.outputs[0], [3.0, 4.0]
                        ),
                    ),
                )
                for row in request_plan.rows
            )
            results.append(
                BackboneForwardResult(
                    request_plan.plan_id,
                    rows,
                    FenceRef("external/request", producer="platform"),
                )
            )
        return BatchedBackboneForwardResult(
            plan.batch_id,
            tuple(results),
            (),
            FenceRef("external/batch", producer="platform"),
            FrozenParams({"endpoint": "test"}),
        )

    async def abort(self, generation) -> bool:
        self.aborted.append(generation)
        return True

    async def stop(self) -> None:
        self.health = BackendHealth.STOPPED

    def status(self) -> BackendStatus:
        return BackendStatus(self.health)


def test_external_executor_delegates_only_canonical_v2_plans() -> None:
    domain = _domain()
    component = _component(domain)
    row = _row("sglang-external", [1.0, 2.0])
    plan = _plan(domain, component, (row,), plan_id="plan/external")
    endpoint = _Endpoint()

    async def run() -> None:
        executor = SglangExecutionBackend(domain, (component,), endpoint)
        await executor.start()
        assert endpoint.started_with == (domain, (component,))
        result = await executor.execute(
            plan, RequestAbortToken(plan.request_generation)
        )
        assert result.rows[0].outputs[0].value == [3.0, 4.0]
        assert await executor.abort(plan.request_generation)
        assert endpoint.aborted == [plan.request_generation]
        await executor.stop()

    asyncio.run(run())


def test_external_executor_fails_closed_on_unpinned_abi() -> None:
    domain = _domain()
    component = _component(domain)
    endpoint = _Endpoint()
    endpoint.abi_version = "private.scheduler.rpc"
    with pytest.raises(SglangExternalForwardError, match="ABI mismatch"):
        SglangExecutionBackend(domain, (component,), endpoint)


def test_external_executor_rejects_noncanonical_endpoint_result() -> None:
    domain = _domain()
    component = _component(domain)
    row = _row("sglang-bad-result", [1.0, 2.0])
    plan = _plan(domain, component, (row,), plan_id="plan/bad-result")

    class _BadEndpoint(_Endpoint):
        async def execute_batch(self, plan, abort_tokens):
            del plan, abort_tokens
            return {"hidden_states": "backend-private"}

    async def run() -> None:
        executor = SglangExecutionBackend(domain, (component,), _BadEndpoint())
        await executor.start()
        with pytest.raises(SglangExternalForwardError, match="invalid result"):
            await executor.execute(
                plan, RequestAbortToken(plan.request_generation)
            )

    asyncio.run(run())


def test_external_executor_requires_abort_tokens_in_plan_order() -> None:
    domain = _domain()
    component = _component(domain)
    first = _plan(
        domain,
        component,
        (_row("sglang-token-first", [1.0, 2.0]),),
        plan_id="plan/token-first",
    )
    second = _plan(
        domain,
        component,
        (_row("sglang-token-second", [3.0, 4.0]),),
        plan_id="plan/token-second",
    )
    batch = BatchedBackboneForwardPlan("batch/token-order", (first, second))

    async def run() -> None:
        executor = SglangExecutionBackend(domain, (component,), _Endpoint())
        await executor.start()
        with pytest.raises(BackboneContractError, match="plan order"):
            await executor.execute_batch(
                batch,
                (
                    RequestAbortToken(second.request_generation),
                    RequestAbortToken(first.request_generation),
                ),
            )

    asyncio.run(run())
