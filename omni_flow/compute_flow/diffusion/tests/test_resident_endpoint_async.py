"""Resident synchronous compute must not occupy its caller's async loop."""
import asyncio
import threading

import pytest

from ..backbone.protocol import BatchedBackboneForwardPlan
from ..backends.sglang.runtime_endpoint import ResidentSglangEndpoint
from ..runtime.abort import RequestAbortToken
from ..runtime.state import ArtifactValue
from .test_component_executor import _component, _domain, _plan, _row


def fixture(callback):
    threads = []
    class Runtime:
        def load_model(self): threads.append(threading.get_ident())
        def unload(self): threads.append(threading.get_ident())
        async def forward_async(self): pass
        async def prepare_workspace_async(self, *args, **kwargs): pass
        async def release_workspace_async(self, *args, **kwargs): pass
        def is_healthy(self): return True
    domain = _domain()
    component = _component(domain)
    plan = _plan(domain, component, (_row('resident', [1., 2.]),), plan_id='plan/resident')
    batch = BatchedBackboneForwardPlan('batch/resident', (plan,))
    def forward(runtime, batch):
        threads.append(threading.get_ident())
        callback()
        return {p.plan_id: tuple((ArtifactValue(p.operation.outputs[0], [3., 4.]),) for _ in p.rows)
                for p in batch.plans}
    return ResidentSglangEndpoint(Runtime(), forward), domain, component, batch, threads


def test_resident_compute_leaves_loop_ready_and_preserves_one_owner():
    released = threading.Event()
    observed = []
    endpoint, domain, component, batch, threads = fixture(lambda: observed.append(released.wait(.5)))
    async def run():
        owner = threading.get_ident()
        await endpoint.start(domain, (component,))
        asyncio.get_running_loop().call_later(.01, released.set)
        for _ in range(2):
            result = await endpoint.execute_batch(batch, (RequestAbortToken(batch.plans[0].request_generation),))
            assert len(result.results) == 1
        await endpoint.stop()
        assert observed == [True, True]
        assert threads[0] == owner  # one-time initialization remains synchronous
        assert len(set(threads[1:])) == 1 and threads[1] != owner
    asyncio.run(run())


def test_endpoint_rejects_legacy_sync_workspace_override_at_startup():
    class AsyncRuntime:
        def load_model(self): pass
        def unload(self): pass
        async def prepare_workspace_async(self, *args, **kwargs): pass
        async def forward_async(self, *args, **kwargs): pass
        async def release_workspace_async(self, *args, **kwargs): pass
    class LegacyOverride(AsyncRuntime):
        def forward(self, **kwargs):
            raise AssertionError('actual sync override must not be bypassed')
    with pytest.raises(TypeError, match='actual override'):
        ResidentSglangEndpoint(LegacyOverride(), lambda runtime, batch: {})


@pytest.mark.parametrize("duplicate", [False, True])
def test_invalid_token_coverage_does_not_admit_or_compute(duplicate):
    from ..backends.sglang.executor import SglangExternalForwardError
    endpoint, domain, component, batch, threads = fixture(
        lambda: pytest.fail("invalid batch reached numerical computation"))
    async def run():
        await endpoint.start(domain, (component,))
        token = RequestAbortToken(batch.plans[0].request_generation)
        tokens = (token, token) if duplicate else ()
        with pytest.raises(SglangExternalForwardError, match="abort tokens"):
            await endpoint.execute_batch(batch, tokens)
        assert endpoint._batches.active == []
        assert len(threads) == 1
        await endpoint.stop()
    asyncio.run(run())


def test_pre_cancelled_batch_skips_compute_and_finishes_original_owner():
    from ..runtime.abort import AbortReason
    endpoint, domain, component, batch, threads = fixture(
        lambda: pytest.fail("cancelled request reached numerical computation"))
    async def run():
        await endpoint.start(domain, (component,))
        generation = batch.plans[0].request_generation
        token = RequestAbortToken(generation)
        token.request_abort(AbortReason.CLIENT, observed_ns=1)
        result = await endpoint.execute_batch(batch, (token,))
        assert result.results == () and result.aborted == (generation,)
        assert endpoint._batches.active == [] and len(threads) == 1
        await endpoint.stop()
    asyncio.run(run())


@pytest.mark.parametrize("output,message", [
    ([], "return a mapping"),
    ({"unexpected": ()}, "wrong plan IDs"),
    ({"plan/resident": ()}, "wrong row count"),
])
def test_invalid_numerical_output_retires_confirmed_physical_batch(output, message):
    from ..backends.sglang.executor import SglangExternalForwardError
    endpoint, domain, component, batch, _ = fixture(lambda: None)
    endpoint.batch_forward = lambda runtime, plan: output
    async def run():
        await endpoint.start(domain, (component,))
        token = RequestAbortToken(batch.plans[0].request_generation)
        with pytest.raises(SglangExternalForwardError, match=message):
            await endpoint.execute_batch(batch, (token,))
        assert endpoint._batches.active == []
        await endpoint.stop()
    asyncio.run(run())


def test_batch_boundary_preserves_initial_and_inflight_abort_order():
    from ..runtime.abort import AbortReason
    endpoint, domain, component, _, _ = fixture(lambda: None)
    plans = tuple(_plan(domain, component, (_row(name, [1., 2.]),), plan_id=name)
                  for name in ("late", "early", "live"))
    batch = BatchedBackboneForwardPlan("mixed", plans)
    tokens = tuple(RequestAbortToken(plan.request_generation) for plan in plans)
    tokens[1].request_abort(AbortReason.CLIENT, observed_ns=1)
    original = endpoint.batch_forward
    def compute(runtime, selected):
        assert tuple(plan.plan_id for plan in selected.plans) == ("late", "live")
        tokens[0].request_abort(AbortReason.CLIENT, observed_ns=2)
        return dict(reversed(tuple(original(runtime, selected).items())))
    endpoint.batch_forward = compute
    async def run():
        await endpoint.start(domain, (component,))
        result = await endpoint.execute_batch(batch, tokens)
        assert tuple(item.plan_id for item in result.results) == ("live",)
        assert result.aborted == (plans[1].request_generation, plans[0].request_generation)
        assert endpoint._batches.active == []
        await endpoint.stop()
    asyncio.run(run())


def test_batch_dto_failure_happens_before_physical_admission():
    import omni_flow_data_flow_v2_native as native
    endpoint, _, _, batch, threads = fixture(lambda: None)
    def fail_constructor(*args):
        raise ValueError("cannot construct numerical batch")
    tokens = (RequestAbortToken(batch.plans[0].request_generation),)
    with pytest.raises(ValueError, match="cannot construct numerical batch"):
        native.prepare_compute_batch(batch, tokens, endpoint._batches, fail_constructor)
    assert endpoint._batches.active == [] and threads == []


def test_native_completion_preserves_versioned_fence_identity():
    from ..identity import stable_digest
    endpoint, domain, component, batch, _ = fixture(lambda: None)
    async def run():
        await endpoint.start(domain, (component,))
        result = await endpoint.execute_batch(
            batch, (RequestAbortToken(batch.plans[0].request_generation),))
        assert result.ready_fence.fence_id == "sglang-batch:" + stable_digest(
            "diffusion-v2/sglang-batch-fence", batch.digest)
        assert result.results[0].ready_fence.fence_id == "sglang-forward:" + stable_digest(
            "diffusion-v2/sglang-forward-fence", batch.plans[0].digest)
        assert endpoint._batches.active == []
        await endpoint.stop()
    asyncio.run(run())


@pytest.mark.parametrize("wrapped", [False, True])
def test_unknown_compute_keeps_batch_and_repeated_abort_fails_closed(wrapped):
    import omni_flow_data_flow_v2_native as native
    from ..backends.sglang.executor import SglangExternalForwardError

    unknown = native.NativeRpcUnconfirmed("original physical fence unknown")
    def compute():
        if wrapped:
            raise RuntimeError("numerical adapter failed") from unknown
        raise unknown

    endpoint, domain, component, batch, threads = fixture(compute)
    async def run():
        await endpoint.start(domain, (component,))
        generation = batch.plans[0].request_generation
        with pytest.raises(RuntimeError):
            await endpoint.execute_batch(batch, (RequestAbortToken(generation),))
        assert endpoint._batches.active == [batch.batch_id]
        with pytest.raises(SglangExternalForwardError, match="admission is sealed"):
            await endpoint.execute_batch(
                BatchedBackboneForwardPlan('new-batch-after-unknown', batch.plans),
                (RequestAbortToken(generation),))
        for _ in range(2):
            with pytest.raises(native.NativeRpcUnconfirmed, match="physical fence unknown"):
                await endpoint.abort(generation)
            with pytest.raises(SglangExternalForwardError, match="active physical batch"):
                await endpoint.stop()
        assert len(threads) == 2  # load and forward; never unload an unknown owner
        assert endpoint._compute_session is not None
    asyncio.run(run())


def test_confirmed_compute_error_retires_batch_and_allows_unload():
    def compute():
        raise ValueError('computation failed after physical completion')
    endpoint, domain, component, batch, threads = fixture(compute)
    async def run():
        await endpoint.start(domain, (component,))
        generation = batch.plans[0].request_generation
        with pytest.raises(ValueError, match='physical completion'):
            await endpoint.execute_batch(batch, (RequestAbortToken(generation),))
        assert endpoint._batches.active == []
        assert not await endpoint.abort(generation)
        await endpoint.stop()
        assert len(threads) == 3
        assert endpoint._compute_session is None
    asyncio.run(run())


def test_business_cancellation_is_not_a_native_physical_completion_proof():
    import omni_flow_data_flow_v2_native as native
    endpoint, domain, component, batch, _ = fixture(lambda: None)
    async def compute(runtime, plan):
        raise asyncio.CancelledError('business cancelled without a physical fence')
    endpoint.batch_forward = compute
    async def run():
        await endpoint.start(domain, (component,))
        generation = batch.plans[0].request_generation
        with pytest.raises(asyncio.CancelledError):
            await endpoint.execute_batch(batch, (RequestAbortToken(generation),))
        assert endpoint._batches.active == [batch.batch_id]
        with pytest.raises(native.NativeRpcUnconfirmed, match='physical fence'):
            await endpoint.abort(generation)
    asyncio.run(run())


def test_endpoint_keeps_actual_instance_async_workspace_override():
    endpoint, _, _, _, _ = fixture(lambda: None)
    async def actual_forward(**kwargs):
        return kwargs
    endpoint.runtime.forward_async = actual_forward
    rebuilt = ResidentSglangEndpoint(endpoint.runtime, endpoint.batch_forward)
    assert rebuilt.runtime.forward_async is actual_forward


@pytest.mark.parametrize("cancel_observer", [False, True])
def test_resident_abort_and_observer_cancel_wait_for_physical_compute(cancel_observer):
    entered, released, finished = threading.Event(), threading.Event(), threading.Event()
    def compute():
        entered.set()
        assert released.wait(2)
        finished.set()
    endpoint, domain, component, batch, threads = fixture(compute)
    async def run():
        await endpoint.start(domain, (component,))
        generation = batch.plans[0].request_generation
        task = asyncio.create_task(endpoint.execute_batch(batch, (RequestAbortToken(generation),)))
        try:
            for _ in range(200):
                if entered.is_set(): break
                await asyncio.sleep(.001)
            assert entered.is_set()
            if cancel_observer:
                task.cancel()
                observer = task
            else:
                observer = asyncio.create_task(endpoint.abort(generation))
            await asyncio.sleep(.01)
            assert not observer.done() and not finished.is_set()
            assert batch.batch_id in endpoint._batches.active
            released.set()
            if cancel_observer:
                with pytest.raises(asyncio.CancelledError): await observer
            else:
                assert await observer
                result = await task
                assert result.aborted == (generation,)
            assert finished.is_set() and not endpoint._batches.active
            await endpoint.stop()
        finally:
            released.set()
            await asyncio.gather(task, return_exceptions=True)
    asyncio.run(run())


def test_resident_async_numerics_stay_on_owner_loop():
    endpoint, domain, component, batch, threads = fixture(lambda: None)
    synchronous = endpoint.batch_forward
    async def run():
        owner = threading.get_ident()
        async def compute(runtime, plan):
            assert threading.get_ident() == owner
            await asyncio.sleep(0)
            return synchronous(runtime, plan)
        endpoint.batch_forward = compute
        await endpoint.start(domain, (component,))
        result = await endpoint.execute_batch(batch, (RequestAbortToken(batch.plans[0].request_generation),))
        assert len(result.results) == 1
        await endpoint.stop()
    asyncio.run(run())


def test_resident_abort_joins_all_overlapping_batches_of_generation():
    endpoint, domain, component, first, _ = fixture(lambda: None)
    second = BatchedBackboneForwardPlan('batch/second', first.plans)
    async def run():
        entered = [asyncio.Event(), asyncio.Event()]
        released = [asyncio.Event(), asyncio.Event()]
        original = endpoint.batch_forward
        async def forward(runtime, batch):
            index = int(batch.batch_id.startswith('batch/second'))
            entered[index].set()
            await released[index].wait()
            return original(runtime, batch)
        endpoint.batch_forward = forward
        await endpoint.start(domain, (component,))
        generation = first.plans[0].request_generation
        tasks = [asyncio.create_task(endpoint.execute_batch(batch, (RequestAbortToken(generation),)))
                 for batch in (first, second)]
        observers = []
        try:
            await asyncio.wait_for(asyncio.gather(*(event.wait() for event in entered)), 2)
            observers.append(asyncio.create_task(endpoint.abort(generation)))
            await asyncio.sleep(0)
            released[0].set()
            assert (await tasks[0]).aborted == (generation,)
            assert not observers[0].done()
            observers.append(asyncio.create_task(endpoint.abort(generation)))
            await asyncio.sleep(0)
            assert endpoint._batches.is_aborted(generation.digest)
            assert not observers[1].done()
            released[1].set()
            assert (await tasks[1]).aborted == (generation,)
            assert await asyncio.gather(*observers) == [True, False]
            assert not endpoint._batches.aborted and not endpoint._batches.active
            await endpoint.stop()
        finally:
            for event in released: event.set()
            await asyncio.gather(*tasks, *observers, return_exceptions=True)
    asyncio.run(run())


def test_concurrent_stop_and_cancel_share_one_physical_unload():
    endpoint, domain, component, _, _ = fixture(lambda: None)
    entered, released = threading.Event(), threading.Event()
    calls = []
    def unload():
        calls.append(threading.get_ident())
        entered.set()
        assert released.wait(2)
    endpoint.runtime.unload = unload
    async def run():
        await endpoint.start(domain, (component,))
        first = asyncio.create_task(endpoint.stop())
        second = None
        try:
            for _ in range(200):
                if entered.is_set(): break
                await asyncio.sleep(.001)
            assert entered.is_set()
            first.cancel()
            second = asyncio.create_task(endpoint.stop())
            await asyncio.sleep(.01)
            assert not first.done() and not second.done()
            released.set()
            with pytest.raises(asyncio.CancelledError): await first
            await second
            assert len(calls) == 1
            assert endpoint._compute_session is None
            await endpoint.stop()
            assert len(calls) == 1
        finally:
            released.set()
            await asyncio.gather(*(task for task in (first, second) if task), return_exceptions=True)
    asyncio.run(run())


def test_abort_keeps_unknown_failure_and_joins_healthy_sibling():
    import omni_flow_data_flow_v2_native as native
    endpoint, domain, component, first, _ = fixture(lambda: None)
    second = BatchedBackboneForwardPlan('batch/second', first.plans)
    async def run():
        entered = [asyncio.Event(), asyncio.Event()]
        released = [asyncio.Event(), asyncio.Event()]
        original = endpoint.batch_forward
        async def forward(runtime, batch):
            index = int(batch.batch_id.startswith('batch/second'))
            entered[index].set()
            await released[index].wait()
            if index == 0:
                raise ValueError('numerical wrapper') from native.NativeRpcUnconfirmed('original physical failure')
            return original(runtime, batch)
        endpoint.batch_forward = forward
        await endpoint.start(domain, (component,))
        generation = first.plans[0].request_generation
        tasks = [asyncio.create_task(endpoint.execute_batch(batch, (RequestAbortToken(generation),)))
                 for batch in (first, second)]
        observer = None
        try:
            await asyncio.wait_for(asyncio.gather(*(event.wait() for event in entered)), 2)
            observer = asyncio.create_task(endpoint.abort(generation))
            await asyncio.sleep(.01)
            released[0].set()
            with pytest.raises(ValueError, match='numerical wrapper'):
                await tasks[0]
            await asyncio.sleep(.01)
            assert not observer.done()
            observer.cancel()
            await asyncio.sleep(.01)
            assert not observer.done()
            released[1].set()
            await tasks[1]
            # Physical failure takes precedence over observer cancellation.
            with pytest.raises(native.NativeRpcUnconfirmed, match='original physical failure'):
                await observer
            assert endpoint._batches.active == [first.batch_id]
            from ..backends.sglang.executor import SglangExternalForwardError
            with pytest.raises(SglangExternalForwardError, match='active physical batch'):
                await endpoint.stop()
        finally:
            for event in released:
                event.set()
            await asyncio.gather(*tasks, *([observer] if observer else []), return_exceptions=True)
    asyncio.run(run())


def test_resource_wait_releases_retained_compute_owner_until_physical_completion():
    """Another compute step can free capacity while this batch waits on MM."""
    from omni_flow.compute_flow.utils.resource_program import resource_program
    from omni_flow.utils.native_runtime.calls import adapter_call
    async def run():
        entered, release = asyncio.Event(), asyncio.Event()
        threads = []
        class Resource:
            def acquire(self):
                raise AssertionError("resource IO must not join on the compute worker")
            async def acquire_async(self):
                entered.set()
                await release.wait()
                return 42
        class Compute:
            @resource_program
            def forward(self):
                threads.append(threading.get_ident())
                value = yield adapter_call(Resource(), "acquire")
                threads.append(threading.get_ident())
                return value
            forward_async = forward.asynchronous
        endpoint, _, _, _, _ = fixture(lambda: None)
        task = asyncio.create_task(endpoint._call_compute(Compute().forward_async))
        await asyncio.wait_for(entered.wait(), 1)
        # Retained worker must be available, not parked in acquire().
        await asyncio.wait_for(endpoint._call_compute(lambda: threads.append(threading.get_ident())), 1)
        task.cancel()
        await asyncio.sleep(.01)
        assert not task.done()  # observer cancellation cannot drop the physical call
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(threads) == 3 and len(set(threads)) == 1
    asyncio.run(run())


def test_native_unload_failure_is_shared_and_explicit_retry_can_restart():
    endpoint, domain, component, _, _ = fixture(lambda: None)
    entered, released = threading.Event(), threading.Event()
    calls = []
    def unload():
        calls.append(threading.get_ident())
        if len(calls) == 1:
            entered.set()
            assert released.wait(2)
            raise RuntimeError('original unload failure')
    endpoint.runtime.unload = unload
    async def run():
        await endpoint.start(domain, (component,))
        first = asyncio.create_task(endpoint.stop())
        second = None
        try:
            for _ in range(200):
                if entered.is_set(): break
                await asyncio.sleep(.001)
            assert entered.is_set()
            second = asyncio.create_task(endpoint.stop())
            await asyncio.sleep(.01)
            first.cancel()
            assert not first.done()
            released.set()
            for task in (first, second):
                with pytest.raises(RuntimeError, match='original unload failure'):
                    await task
            assert len(calls) == 1
            assert not endpoint._batches.closed
            assert endpoint._compute_session is not None
            await endpoint.stop()
            assert endpoint._batches.closed and len(calls) == 2
            await endpoint.start(domain, (component,))
            assert not endpoint._batches.closed
            await endpoint.stop()
            assert len(calls) == 3
        finally:
            released.set()
            await asyncio.gather(*(task for task in (first, second) if task), return_exceptions=True)
    asyncio.run(run())


def test_async_unload_waits_original_coroutine_once_through_cancel():
    endpoint, domain, component, _, _ = fixture(lambda: None)
    async def run():
        entered, released = asyncio.Event(), asyncio.Event()
        calls = []
        owner_thread = threading.get_ident()
        async def unload():
            calls.append(threading.get_ident())
            entered.set()
            await released.wait()
        endpoint.runtime.unload = unload
        await endpoint.start(domain, (component,))
        first = asyncio.create_task(endpoint.stop())
        second = None
        try:
            await asyncio.wait_for(entered.wait(), 1)
            assert not endpoint._batches.closed
            second = asyncio.create_task(endpoint.stop())
            first.cancel()
            await asyncio.sleep(.01)
            assert not first.done() and not second.done()
            released.set()
            with pytest.raises(asyncio.CancelledError): await first
            await second
            assert endpoint._batches.closed
            assert calls == [owner_thread]
        finally:
            released.set()
            await asyncio.gather(*(task for task in (first, second) if task), return_exceptions=True)
    asyncio.run(run())
