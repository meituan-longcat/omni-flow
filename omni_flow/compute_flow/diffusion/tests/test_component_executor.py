from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest

from omni_flow.control_flow.sdk.protocol import RequestKey

from ..artifacts import (
    ArtifactKind,
    ArtifactSpec,
    FenceRef,
    LeaseRef,
    Ownership,
    TensorHandle,
)
from ..backbone.executor import (
    BackboneAborted,
    BindingMode,
    ExecutorStateError,
    ReferenceBackboneExecutor,
)
from ..backbone.protocol import (
    BackboneContractError,
    BackboneForwardPlan,
    BatchedBackboneForwardPlan,
    ForwardRowPlan,
)
from ..capabilities import CapabilityManifest, CapabilityResult
from ..components import ComponentHandle, ComponentLoadSpec
from ..domains import BackendRef, ComponentRef, ExecutionDomainSpec
from ..identity import BatchRowKey, RequestGeneration
from ..models.adapter import (
    ModelManifest,
    ModelVariantManifest,
    build_validated_program,
)
from ..program.ops import BatchContract, OperationSpec
from ..registry import DiffusionRegistry, RegistryError
from ..runtime.abort import RequestAbortToken
from ..runtime.state import ArtifactValue
from .test_contracts_config import _request
from .test_program_ir_compiler import _linear_program


def _capabilities() -> CapabilityManifest:
    return CapabilityManifest(
        "reference.backend",
        (
            ("forward", CapabilityResult.supported()),
            ("dtype.float32", CapabilityResult.supported()),
        ),
    )


def _domain() -> ExecutionDomainSpec:
    capabilities = _capabilities()
    return ExecutionDomainSpec(
        domain_id="reference.domain",
        backend_ref=BackendRef("reference", "1", capabilities.digest),
        component_refs=(ComponentRef("dit", "dit", "test:dit@1"),),
        capabilities=capabilities,
        required_capabilities=("forward",),
    )


def _component(domain: ExecutionDomainSpec) -> ComponentHandle:
    load = ComponentLoadSpec(
        domain.component("dit"),
        "checkpoint://test/dit",
        "revision-1",
        "float32",
    )
    return ComponentHandle(
        "component/dit",
        domain.component("dit"),
        domain.backend_ref.backend_id,
        "cpu",
        load.digest,
        ready_fence=FenceRef("component-ready", producer="reference"),
    )


def _operation() -> OperationSpec:
    return OperationSpec(
        "forward",
        "model.test.forward",
        "1",
        inputs=(ArtifactSpec("x", ArtifactKind.TENSOR, (2,), "float32"),),
        outputs=(ArtifactSpec("y", ArtifactKind.TENSOR, (2,), "float32"),),
        execution_domain_id="reference.domain",
        component_ids=("dit",),
        required_capabilities=("forward",),
        batch=BatchContract(fusible=True, max_rows=4),
    )


def _row(name: str, value: object, *, output_id: str = "0") -> ForwardRowPlan:
    generation = RequestGeneration.from_dict(_request().request_generation.to_dict())
    generation = replace(
        generation,
        request_key=RequestKey(generation.request_key.session_id, name),
    )
    return ForwardRowPlan(
        BatchRowKey(generation, output_id, "cond"),
        (ArtifactValue(_operation().inputs[0], value),),
    )


def _plan(
    domain: ExecutionDomainSpec,
    component: ComponentHandle,
    rows: tuple[ForwardRowPlan, ...],
    *,
    plan_id: str = "plan/1",
) -> BackboneForwardPlan:
    return BackboneForwardPlan(
        plan_id,
        rows[0].row_key.request_generation,
        _operation(),
        domain.domain_id,
        domain.digest,
        (component,),
        rows,
    )


def test_component_load_and_shared_handle_contract_round_trip() -> None:
    domain = _domain()
    load = ComponentLoadSpec(
        domain.component("dit"),
        "checkpoint://test/dit",
        "revision-1",
        "float32",
        shared_weight=True,
        source_manifest_digest=domain.backend_ref.capability_digest,
    )
    assert ComponentLoadSpec.from_dict(load.to_dict()) == load
    shared = ComponentHandle(
        "component/shared-dit",
        domain.component("dit"),
        "reference",
        "cpu",
        load.digest,
        ownership=Ownership.SHARED_READ_ONLY,
        lease=LeaseRef("weight-lease", issuer="memory-manager"),
        ready_fence=FenceRef("weight-ready", producer="memory-manager"),
    )
    assert ComponentHandle.from_dict(shared.to_dict()) == shared
    assert ComponentHandle.from_dict(shared.to_dict()).digest == shared.digest
    with pytest.raises(ValueError, match="requires a lease"):
        replace(shared, lease=None)


def test_all_binding_modes_preserve_rows_values_and_tensor_ownership() -> None:
    domain = _domain()
    component = _component(domain)
    input_handle = TensorHandle(
        "tensor/x",
        _operation().inputs[0],
        "cpu",
        ownership=Ownership.BORROWED,
    )
    row = _row("placement", input_handle)
    plan = _plan(domain, component, (row,))

    def handler(current: ForwardRowPlan, _: BackboneForwardPlan):
        assert current.inputs[0].value is input_handle
        return (ArtifactValue(_operation().outputs[0], [2.0, 4.0]),)

    async def run(mode: BindingMode):
        executor = ReferenceBackboneExecutor(
            domain,
            (component,),
            {("model.test.forward", "1"): handler},
            binding_mode=mode,
        )
        await executor.start()
        result = await executor.execute(
            plan, RequestAbortToken(plan.request_generation)
        )
        await executor.stop()
        return result

    results = tuple(asyncio.run(run(mode)) for mode in BindingMode)
    assert all(result.rows[0].outputs[0].value == [2.0, 4.0] for result in results)
    assert {result.metrics["binding_mode"] for result in results} == {
        mode.value for mode in BindingMode
    }
    assert input_handle.ownership is Ownership.BORROWED


def test_sync_leaf_uses_shared_worker_and_cancel_joins_physical_return() -> None:
    import threading

    domain = _domain()
    component = _component(domain)
    plan = _plan(domain, component, (_row("worker", [1.0, 2.0]),))
    entered = threading.Event()
    release = threading.Event()
    returned = threading.Event()
    owner_thread = threading.get_ident()

    def handler(row, plan):
        assert threading.get_ident() != owner_thread
        entered.set()
        assert release.wait(5), "owner loop did not release numerical worker"
        returned.set()
        return (ArtifactValue(_operation().outputs[0], [3.0, 4.0]),)

    async def run():
        executor = ReferenceBackboneExecutor(
            domain, (component,), {("model.test.forward", "1"): handler})
        await executor.start()
        task = asyncio.create_task(executor.execute(
            plan, RequestAbortToken(plan.request_generation)))
        try:
            async with asyncio.timeout(5):
                while not entered.is_set():
                    await asyncio.sleep(0)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            assert executor._batches.active
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert returned.is_set()
        assert not executor._batches.active
        await executor.stop()

    asyncio.run(run())


def test_unknown_leaf_completion_retains_original_batch_and_rejects_stop() -> None:
    import omni_flow_data_flow_v2_native as native

    domain = _domain()
    component = _component(domain)
    plan = _plan(domain, component, (_row("unknown", [1.0, 2.0]),))

    def handler(row, plan):
        raise native.NativeRpcUnconfirmed("leaf completion unknown")

    async def run():
        executor = ReferenceBackboneExecutor(
            domain, (component,), {("model.test.forward", "1"): handler})
        await executor.start()
        with pytest.raises(native.NativeRpcUnconfirmed, match="leaf completion unknown"):
            await executor.execute(plan, RequestAbortToken(plan.request_generation))
        assert executor._batches.active == [f"batch:{plan.plan_id}"]
        with pytest.raises(native.NativeRpcUnconfirmed, match="leaf completion unknown"):
            await executor.abort(plan.request_generation)
        with pytest.raises(ExecutorStateError, match="active plans"):
            await executor.stop()

    asyncio.run(run())


def test_executor_abort_is_request_scoped_at_row_safe_point() -> None:
    domain = _domain()
    component = _component(domain)
    first = _row("abort-a", [1.0, 2.0], output_id="0")
    second = _row("abort-a", [3.0, 4.0], output_id="1")
    plan = _plan(domain, component, (first, second), plan_id="plan/abort")
    peer_row = _row("abort-b", [5.0, 6.0])
    peer = _plan(domain, component, (peer_row,), plan_id="plan/peer")
    entered = asyncio.Event()
    release = asyncio.Event()

    async def handler(_: ForwardRowPlan, plan: BackboneForwardPlan):
        if plan.plan_id == "plan/abort":
            entered.set()
            await release.wait()
        return (ArtifactValue(_operation().outputs[0], [9.0, 10.0]),)

    async def run() -> None:
        executor = ReferenceBackboneExecutor(
            domain, (component,), {("model.test.forward", "1"): handler}
        )
        await executor.start()
        task = asyncio.create_task(
            executor.execute(plan, RequestAbortToken(plan.request_generation))
        )
        await entered.wait()
        aborting = asyncio.create_task(executor.abort(plan.request_generation))
        await asyncio.sleep(0)
        assert not aborting.done(), "abort must join the running handler"
        release.set()
        with pytest.raises(BackboneAborted, match="safe point"):
            await task
        assert await aborting
        result = await executor.execute(
            peer, RequestAbortToken(peer.request_generation)
        )
        assert result.rows[0].row_key == peer_row.row_key
        await executor.stop()

    asyncio.run(run())


@pytest.mark.parametrize("case,message", [
    ("empty", "requires BackboneForwardPlan"),
    ("invalid", "requires BackboneForwardPlan"),
    ("plan_id", "plan IDs must be unique"),
    ("generation", "each request generation only once"),
    ("operation", "same ABI"),
    ("domain", "same execution domain"),
    ("components", "same components"),
    ("capacity", "exceeds operation max_rows"),
])
def test_batch_contract_rejects_incompatible_work_before_dispatch(case, message):
    domain = _domain()
    component = _component(domain)
    first = _plan(domain, component, (_row("contract-a", [1., 2.]),), plan_id="plan/a")
    second = _plan(domain, component, (_row("contract-b", [3., 4.]),), plan_id="plan/b")
    plans = (first, second)
    if case == "empty":
        plans = ()
    elif case == "invalid":
        plans = (first, object())
    elif case == "plan_id":
        plans = (first, replace(second, plan_id=first.plan_id))
    elif case == "generation":
        plans = (first, replace(first, plan_id=second.plan_id))
    elif case == "operation":
        plans = (first, replace(second, operation=replace(second.operation, version="2")))
    elif case == "domain":
        plans = (first, replace(second, execution_domain_digest="0" * 64))
    elif case == "components":
        plans = (first, replace(second, component_handles=(replace(component, handle_ref="component/other"),)))
    elif case == "capacity":
        plans = tuple(_plan(domain, component, (_row(f"capacity-{i}", [1., 2.]),),
                            plan_id=f"plan/{i}") for i in range(5))
    with pytest.raises(BackboneContractError, match=message):
        BatchedBackboneForwardPlan("batch/invalid", plans)


def test_batch_capacity_keeps_python_integer_range():
    domain = _domain()
    component = _component(domain)
    plan = _plan(domain, component, (_row("large-capacity", [1., 2.]),))
    operation = replace(plan.operation, batch=replace(plan.operation.batch, max_rows=1 << 80))
    plan = replace(plan, operation=operation)
    assert BatchedBackboneForwardPlan("batch/large-capacity", (plan,)).plans == (plan,)


def test_batched_executor_compacts_aborted_request_and_completes_peer() -> None:
    domain = _domain()
    component = _component(domain)
    target_row = _row("batch-abort", [1.0, 2.0])
    peer_row = _row("batch-peer", [3.0, 4.0])
    target = _plan(domain, component, (target_row,), plan_id="plan/batch-abort")
    peer = _plan(domain, component, (peer_row,), plan_id="plan/batch-peer")
    batch = BatchedBackboneForwardPlan("batch/mixed", (target, peer))
    target_token = RequestAbortToken(target.request_generation)
    peer_token = RequestAbortToken(peer.request_generation)

    def handler(row: ForwardRowPlan, _: BackboneForwardPlan):
        if row.row_key.request_generation == target.request_generation:
            target_token.request_abort(
                "client", observed_ns=1, detail="cancel only target"
            )
        return (ArtifactValue(_operation().outputs[0], [9.0, 10.0]),)

    async def run() -> None:
        executor = ReferenceBackboneExecutor(
            domain, (component,), {("model.test.forward", "1"): handler}
        )
        await executor.start()
        result = await executor.execute_batch(batch, (target_token, peer_token))
        assert result.aborted == (target.request_generation,)
        assert tuple(item.plan_id for item in result.results) == (peer.plan_id,)
        assert result.results[0].rows[0].row_key == peer_row.row_key
        assert result.metrics["completed_requests"] == 1
        assert result.metrics["aborted_requests"] == 1
        await executor.stop()

    asyncio.run(run())


def test_batched_executor_requires_exact_abort_token_coverage() -> None:
    domain = _domain()
    component = _component(domain)
    target = _plan(
        domain,
        component,
        (_row("batch-token-a", [1.0, 2.0]),),
        plan_id="plan/token-a",
    )
    peer = _plan(
        domain,
        component,
        (_row("batch-token-b", [3.0, 4.0]),),
        plan_id="plan/token-b",
    )
    batch = BatchedBackboneForwardPlan("batch/tokens", (target, peer))

    async def run() -> None:
        executor = ReferenceBackboneExecutor(
            domain,
            (component,),
            {
                ("model.test.forward", "1"): lambda *_: (
                    ArtifactValue(_operation().outputs[0], [0.0, 0.0]),
                )
            },
        )
        await executor.start()
        with pytest.raises(BackboneContractError, match="exactly cover"):
            await executor.execute_batch(
                batch, (RequestAbortToken(target.request_generation),)
            )

    asyncio.run(run())


def test_executor_rejects_output_abi_and_domain_mismatch() -> None:
    domain = _domain()
    component = _component(domain)
    row = _row("invalid", [1.0, 2.0])
    plan = _plan(domain, component, (row,))

    def bad_handler(_: ForwardRowPlan, __: BackboneForwardPlan):
        return (ArtifactValue(_operation().inputs[0], [1.0, 2.0]),)

    async def run() -> None:
        executor = ReferenceBackboneExecutor(
            domain, (component,), {("model.test.forward", "1"): bad_handler}
        )
        await executor.start()
        with pytest.raises(BackboneContractError, match="missing ports"):
            await executor.execute(plan, RequestAbortToken(plan.request_generation))
        mismatched = replace(plan, execution_domain_digest="0" * 64)
        with pytest.raises(BackboneContractError, match="domain digest"):
            await executor.execute(
                mismatched, RequestAbortToken(mismatched.request_generation)
            )

    asyncio.run(run())


def test_registry_is_lazy_frozen_and_validates_model_program() -> None:
    program = _linear_program()
    capabilities = CapabilityManifest(
        "model.test", (("forward", CapabilityResult.supported()),)
    )
    manifest = ModelManifest(
        "model.test",
        "revision-1",
        "synthetic",
        "1",
        (ComponentRef("dit", "dit", "test:dit@1"),),
        (
            ModelVariantManifest(
                "default",
                ("text_to_video",),
                ("dit",),
                (program.program_id,),
            ),
        ),
        capabilities,
    )

    class Adapter:
        def __init__(self) -> None:
            self.manifest = manifest

        def build_program(self, request):
            return program

    calls = 0

    def factory():
        nonlocal calls
        calls += 1
        return Adapter()

    registry = DiffusionRegistry()
    registry.register_model("model.test", "revision-1", factory)
    assert calls == 0
    adapter = registry.model("model.test", "revision-1")
    assert registry.model("model.test", "revision-1") is adapter
    assert calls == 1
    request = replace(
        _request(),
        model_id=manifest.model_id,
        model_revision=manifest.model_revision,
        model_variant="default",
        model_manifest_digest=manifest.digest,
        task="text_to_video",
    )
    assert build_validated_program(adapter, request) == program
    registry.freeze()
    with pytest.raises(RegistryError, match="frozen"):
        registry.register_model("other", "1", factory)
