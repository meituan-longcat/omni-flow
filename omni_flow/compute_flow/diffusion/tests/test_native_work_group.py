"""Shared callback receipts preserve context, readiness and physical owners."""
import asyncio
from contextvars import ContextVar
import pytest
import omni_flow_data_flow_v2_native as native
from omni_flow.utils.native_runtime.asyncio import call_native

async def call(owner, method, **kwargs):
    return await call_native(getattr(owner, method + '_async'), native.NativeCompletionPort, **kwargs)


@pytest.mark.parametrize("failure", [False, True])
def test_native_bound_abort_preserves_arguments_context_overrides_and_failure(failure):
    from types import SimpleNamespace
    context = ContextVar("bound-abort-context", default="outside")
    generation = object()
    calls = []
    original_error = RuntimeError("abort failed")

    class Base:
        async def abort(self, value):
            assert value is generation
            calls.append(("inherited", context.get()))
            if failure:
                raise original_error

    class Inherited(Base):
        pass

    async def override(value):
        assert value is generation
        calls.append(("instance", context.get()))

    async def run():
        group = native.NativeWorkGroup()
        second = Inherited()
        second.abort = override
        bindings = {"first": SimpleNamespace(executor=Inherited()),
                    "second": SimpleNamespace(executor=second)}
        token = context.set("submitted")
        try:
            work = native.start_executor_abort(group, bindings, generation, asyncio.get_running_loop())
        finally:
            context.reset(token)
        try:
            if failure:
                with pytest.raises(RuntimeError) as raised:
                    await call(work, "join")
                assert raised.value is original_error
            else:
                await call(work, "join")
            assert calls == ([("inherited", "submitted")] if failure else
                             [("inherited", "submitted"), ("instance", "submitted")])
        finally:
            await call(group, "close")

    asyncio.run(run())


def test_native_work_observer_cancel_and_timeout_do_not_cancel_business():
    context = ContextVar('business-context', default='outside')
    async def run():
        group = native.NativeWorkGroup()
        entered, release = asyncio.Event(), asyncio.Event()
        async def business():
            entered.set()
            await release.wait()
            return context.get()
        token = context.set('original')
        work = group.submit(business(), asyncio.get_running_loop())
        context.reset(token)
        try:
            await entered.wait()
            observer = asyncio.create_task(call(work, 'wait'))
            await asyncio.sleep(0)
            observer.cancel()
            with pytest.raises(asyncio.CancelledError): await observer
            revision = group.revision
            await call(group, 'wait_change', revision=revision, timeout=0.001)
            assert not work.done()
            release.set()
            assert await call(work, 'wait') == 'original'
            assert work.result() == 'original'
            # A completion between snapshot and subscription is not lost.
            await asyncio.wait_for(call(group, 'wait_change', revision=revision, timeout=None), 1)
        finally:
            release.set()
            await call(group, 'close')
    asyncio.run(run())


def test_native_work_close_joins_cancel_finalizer():
    async def run():
        group = native.NativeWorkGroup()
        entered, cleanup, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
        async def business():
            try:
                entered.set()
                await asyncio.Event().wait()
            finally:
                cleanup.set()
                await release.wait()
        work = group.submit(business(), asyncio.get_running_loop())
        await entered.wait()
        closing = asyncio.create_task(call(group, 'close'))
        try:
            await cleanup.wait()
            closing.cancel()
            await asyncio.sleep(.01)
            assert not closing.done() and not work.done()
            release.set()
            with pytest.raises(asyncio.CancelledError): await closing
            assert work.done() and work.cancelled()
        finally:
            release.set()
            await asyncio.gather(closing, return_exceptions=True)
            await call(group, 'close')
    asyncio.run(run())


def test_native_work_rejects_after_close_without_starting_coroutine():
    async def run():
        group = native.NativeWorkGroup()
        entered = []
        async def business():
            entered.append(True)
        work = group.submit(business(), asyncio.get_running_loop())
        await call(work, 'wait')
        await call(group, 'close')
        rejected = business()
        with pytest.raises(RuntimeError):
            group.submit(rejected, asyncio.get_running_loop())
        assert rejected.cr_frame is None
        assert entered == [True]
    asyncio.run(run())


def test_native_work_reentrant_close_rejects_before_sealing_original_owner():
    async def run():
        group = native.NativeWorkGroup()
        async def business():
            with pytest.raises(RuntimeError):
                await call(group, 'close')
            return 'retained'
        work = group.submit(business(), asyncio.get_running_loop())
        assert await call(work, 'wait') == 'retained'
        # Failed self-close must leave external teardown possible.
        await call(group, 'close')
    asyncio.run(run())


def test_native_drain_does_not_treat_completed_unknown_as_physical_success():
    async def run():
        group = native.NativeWorkGroup()
        async def business():
            raise ValueError('original wrapper') from native.NativeRpcUnconfirmed('MM fence unknown')
        work = group.submit(business(), asyncio.get_running_loop())
        try:
            with pytest.raises(ValueError):
                await call(work, 'wait')
            assert work.done()
            with pytest.raises(ValueError, match='original wrapper') as failure:
                await call(work, 'drain', unknown=(native.NativeRpcUnconfirmed, native.NativeQuarantined),
                           settled=(native.NativeCancelled, native.NativeOperationFailed))
            assert isinstance(failure.value.__cause__, native.NativeRpcUnconfirmed)
        finally:
            await call(group, 'close')
    asyncio.run(run())


def test_native_sequences_preserve_order_and_collect_cleanup_failures():
    async def run():
        group = native.NativeWorkGroup()
        calls = []
        first, second = ValueError('first'), RuntimeError('second')
        async def fail_first():
            calls.append('first')
            raise first
        async def fail_second():
            calls.append('second')
            raise second
        try:
            starting = group.start_calls([fail_first, fail_second], asyncio.get_running_loop())
            with pytest.raises(ValueError) as failure:
                await call(starting, 'join')
            assert failure.value is first and calls == ['first']
            calls.clear()
            stopping = group.cleanup_calls([fail_first, fail_second], asyncio.get_running_loop())
            failures = await call(stopping, 'join')
            assert failures == [first, second]
            assert calls == ['first', 'second']
            invalid = group.start_calls([lambda: None], asyncio.get_running_loop())
            with pytest.raises(TypeError, match='awaitable'):
                await call(invalid, 'join')
        finally:
            await call(group, 'close')
    asyncio.run(run())


def test_native_sequence_cancelled_observer_waits_for_all_started_steps():
    async def run():
        group = native.NativeWorkGroup()
        entered, released = asyncio.Event(), asyncio.Event()
        calls = []
        async def first():
            entered.set()
            await released.wait()
            calls.append('first')
        async def second(): calls.append('second')
        work = group.start_calls([first, second], asyncio.get_running_loop())
        joining = asyncio.create_task(call(work, 'join'))
        try:
            await entered.wait()
            joining.cancel()
            await asyncio.sleep(.01)
            assert not joining.done()
            released.set()
            with pytest.raises(asyncio.CancelledError): await joining
            assert work.succeeded() and calls == ['first', 'second']
        finally:
            released.set()
            await asyncio.gather(joining, return_exceptions=True)
            await call(group, 'close')
    asyncio.run(run())


@pytest.mark.parametrize('unknown', [False, True])
def test_native_drain_sequence_requires_original_physical_completion(unknown):
    async def run():
        group = native.NativeWorkGroup()
        entered, released = asyncio.Event(), asyncio.Event()
        calls = []
        async def prepare():
            entered.set()
            await released.wait()
            if unknown:
                raise ValueError('wrapped fence') from native.NativeRpcUnconfirmed('unknown')
            raise native.NativeOperationFailed('confirmed failure')
        async def abort():
            calls.append('abort')
        prior = group.submit(prepare(), asyncio.get_running_loop())
        draining = group.drain_then_calls(
            prior, [abort], (native.NativeRpcUnconfirmed, native.NativeQuarantined),
            (native.NativeCancelled, native.NativeOperationFailed), asyncio.get_running_loop())
        try:
            await entered.wait()
            assert not draining.done() and calls == []
            released.set()
            if unknown:
                with pytest.raises(ValueError, match='wrapped fence') as failure:
                    await call(draining, 'join')
                assert isinstance(failure.value.__cause__, native.NativeRpcUnconfirmed)
                assert calls == []
            else:
                await call(draining, 'join')
                assert calls == ['abort']
        finally:
            released.set()
            await call(group, 'close')
    asyncio.run(run())


def test_owned_business_cancel_joins_original_finalizer_and_preserves_failure():
    async def run():
        group = native.NativeWorkGroup()
        entered, cancelled, released = asyncio.Event(), asyncio.Event(), asyncio.Event()
        async def business():
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                await released.wait()
                raise ValueError('original cleanup failure')
        work = group.submit(business(), asyncio.get_running_loop())
        observer = asyncio.create_task(call(work, 'cancel_join'))
        try:
            await entered.wait()
            observer.cancel()
            await cancelled.wait()
            assert work.cancel_requested and not work.done() and not observer.done()
            released.set()
            with pytest.raises(ValueError, match='original cleanup failure'):
                await observer
        finally:
            released.set()
            await asyncio.gather(observer, return_exceptions=True)
            await call(group, 'close')
    asyncio.run(run())


@pytest.mark.parametrize('unknown_start', [False, True])
def test_cleanup_chains_gate_dependents_and_retain_original_errors(unknown_start):
    async def run():
        group = native.NativeWorkGroup()
        entered, released = asyncio.Event(), asyncio.Event()
        calls = []
        primary = native.NativeRpcUnconfirmed('original IO fence')
        async def startup():
            entered.set()
            await released.wait()
            if unknown_start:
                raise primary
            raise ValueError('confirmed startup failure')
        async def abort():
            calls.append('abort')
            raise primary
        def disconnect():
            calls.append('disconnect')
        async def stop():
            calls.append('stop')
        prior = group.start_calls([startup], asyncio.get_running_loop())
        work = group.cleanup_chains(prior,
            [[(True, abort), (False, disconnect)], [(True, stop)]],
            (native.NativeRpcUnconfirmed, native.NativeQuarantined),
            (native.NativeCancelled, native.NativeOperationFailed), asyncio.get_running_loop())
        try:
            await entered.wait()
            assert not work.done() and calls == []
            released.set()
            failures = await call(work, 'join')
            assert len(failures) == 1 and failures[0] is primary
            assert calls == ([] if unknown_start else ['abort', 'stop'])
        finally:
            released.set()
            await call(group, 'close')
    asyncio.run(run())


def test_cleanup_chains_local_projection_rejects_io_awaitable():
    async def run():
        group = native.NativeWorkGroup()
        calls = []
        async def misplaced_io():
            calls.append('io')
        def dependent():
            calls.append('dependent')
        def independent():
            calls.append('independent')
        work = group.cleanup_chains(None,
            [[(False, misplaced_io), (False, dependent)], [(False, independent)]],
            (), (), asyncio.get_running_loop())
        try:
            failures = await call(work, 'join')
            assert len(failures) == 1 and isinstance(failures[0], TypeError)
            assert calls == ['independent']
        finally:
            await call(group, 'close')
    asyncio.run(run())


@pytest.mark.parametrize('failed', [False, True])
def test_cleanup_successors_require_all_original_chains_to_drain(failed):
    async def run():
        group = native.NativeWorkGroup()
        entered, release = asyncio.Event(), asyncio.Event()
        calls = []
        original = native.NativeRpcUnconfirmed('physical drain unconfirmed')
        async def first():
            entered.set()
            await release.wait()
            calls.append('first')
            if failed:
                raise original
        async def peer():
            calls.append('peer')
        async def stop():
            calls.append('stop')
        work = group.cleanup_chains(None, [[(True, first)], [(True, peer)]],
            (), (), asyncio.get_running_loop(), after=[[(True, stop)]])
        try:
            await entered.wait()
            assert calls == [] and not work.done()
            release.set()
            failures = await call(work, 'join')
            assert calls == (['first', 'peer'] if failed else ['first', 'peer', 'stop'])
            assert failures == ([original] if failed else [])
        finally:
            release.set()
            await call(group, 'close')
    asyncio.run(run())
