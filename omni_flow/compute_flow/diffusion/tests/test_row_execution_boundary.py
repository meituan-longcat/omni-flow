"""Native row scheduling preserves business and physical completion boundaries."""
import asyncio

import pytest

from ..backbone.executor import ReferenceBackboneExecutor
from ..backbone.protocol import BackboneContractError, BatchedBackboneForwardPlan
from ..identity import stable_digest
from ..runtime.abort import RequestAbortToken
from ..runtime.state import ArtifactValue
from .test_component_executor import _component, _domain, _operation, _plan, _row


def fixture(handler):
    domain = _domain()
    component = _component(domain)
    target = _plan(domain, component, tuple(
        _row("target", [1., 2.], output_id=str(index)) for index in range(2)), plan_id="target")
    peer = _plan(domain, component, (_row("peer", [1., 2.]),), plan_id="peer")
    batch = BatchedBackboneForwardPlan("row-boundary", (target, peer))
    executor = ReferenceBackboneExecutor(domain, (component,), {("model.test.forward", "1"): handler})
    return executor, batch, tuple(RequestAbortToken(plan.request_generation) for plan in batch.plans)


def output():
    return (ArtifactValue(_operation().outputs[0], [3., 4.]),)


def test_mid_request_abort_discards_partial_rows_and_preserves_peer():
    calls = []
    def compute(row, plan):
        calls.append(plan.plan_id)
        if plan.plan_id == "target":
            tokens[0].request_abort("client", observed_ns=1)
        return output()
    executor, batch, tokens = fixture(compute)
    async def run():
        await executor.start()
        result = await executor.execute_batch(batch, tokens)
        assert calls == ["target", "peer"]
        assert result.aborted == (batch.plans[0].request_generation,)
        assert tuple(item.plan_id for item in result.results) == ("peer",)
        assert result.metrics["row_count"] == 1
        assert not executor._batches.active
        await executor.stop()
    asyncio.run(run())


def test_observer_cancel_drains_current_row_without_starting_another():
    async def run():
        entered, release = asyncio.Event(), asyncio.Event()
        calls = []
        async def compute(row, plan):
            calls.append(plan.plan_id)
            entered.set()
            await release.wait()
            return output()
        executor, batch, tokens = fixture(compute)
        await executor.start()
        task = asyncio.create_task(executor.execute_batch(batch, tokens))
        try:
            await asyncio.wait_for(entered.wait(), 2)
            task.cancel()
            await asyncio.sleep(.01)
            assert not task.done()
            assert executor._batches.active == [batch.batch_id]
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert calls == ["target"]
            assert not executor._batches.active
            await executor.stop()
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)
    asyncio.run(run())


def test_invalid_request_output_does_not_dispatch_peer():
    calls = []
    def compute(row, plan):
        calls.append(plan.plan_id)
        return (ArtifactValue(_operation().inputs[0], [1., 2.]),)
    executor, batch, tokens = fixture(compute)
    async def run():
        await executor.start()
        with pytest.raises(BackboneContractError, match="missing ports"):
            await executor.execute_batch(batch, tokens)
        assert calls == ["target", "target"]
        assert not executor._batches.active
        await executor.stop()
    asyncio.run(run())


def test_token_order_does_not_change_row_order_metrics_or_fences():
    calls = []
    async def compute(row, plan):
        calls.append((plan.plan_id, row.row_key))
        return output()
    executor, batch, tokens = fixture(compute)
    async def run():
        await executor.start()
        result = await executor.execute_batch(batch, tuple(reversed(tokens)))
        assert calls == [(plan.plan_id, row.row_key) for plan in batch.plans for row in plan.rows]
        assert result.metrics["row_count"] == 3
        assert result.metrics["completed_requests"] == 2
        assert result.ready_fence.fence_id == "forward-batch:" + stable_digest(
            "diffusion-v2/reference-batch-fence", batch.digest)
        for plan, resolved in zip(batch.plans, result.results):
            assert resolved.ready_fence.fence_id == "forward:" + stable_digest(
                "diffusion-v2/reference-fence", plan.digest)
            assert resolved.metrics["row_count"] == len(plan.rows)
        await executor.stop()
    asyncio.run(run())


@pytest.mark.parametrize("unknown", [False, True])
def test_compute_failure_stops_row_dispatch_and_keeps_original_owner(unknown):
    import omni_flow_data_flow_v2_native as native
    failure = native.NativeRpcUnconfirmed("row physical completion unknown") if unknown else ValueError("row failed")
    calls = []
    def compute(row, plan):
        calls.append(plan.plan_id)
        raise failure
    executor, batch, tokens = fixture(compute)
    async def run():
        await executor.start()
        with pytest.raises(type(failure)) as caught:
            await executor.execute_batch(batch, tokens)
        assert caught.value is failure
        assert calls == ["target"]
        if unknown:
            assert executor._batches.active == [batch.batch_id]
            with pytest.raises(native.NativeRpcUnconfirmed, match="physical completion unknown"):
                await executor.abort(batch.plans[0].request_generation)
        else:
            assert not executor._batches.active
            await executor.stop()
    asyncio.run(run())
