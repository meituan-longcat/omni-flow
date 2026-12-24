"""Shared native continuation owner, independent of a compute host's polling."""
import asyncio
from contextvars import ContextVar
import time

import pytest
import omni_flow_data_flow_v2_native as native


def wait(call):
    deadline = time.monotonic() + 3
    while not call.done():
        assert time.monotonic() < deadline
        time.sleep(.001)
    return call.result()


def test_native_loop_advances_without_scheduler_poll_and_keeps_context():
    owner = native.NativeAsyncLoop()
    context = ContextVar("input-context", default="missing")
    token = context.set("request")

    async def callback():
        await asyncio.sleep(.02)
        return context.get()

    call = owner.submit(callback())
    context.reset(token)
    # Mimics an engine forward; the scheduler never ticks an asyncio loop.
    time.sleep(.05)
    assert call.done()
    assert call.result() == "request"
    assert not hasattr(call, "cancel")
    owner.close()
    owner.close()


def test_close_rejects_live_work_and_physical_receipt_survives_observer_drop():
    owner = native.NativeAsyncLoop()
    completed = []

    async def callback():
        await asyncio.sleep(.05)
        completed.append(True)

    call = owner.submit(callback())
    with pytest.raises(RuntimeError, match="undrained"):
        owner.close()
    wait(call)
    assert completed == [True]
    owner.close()


def test_error_is_preserved_and_does_not_prevent_later_calls():
    owner = native.NativeAsyncLoop()

    async def failed():
        raise ValueError("input contract")

    async def succeeded():
        return 7

    with pytest.raises(ValueError, match="input contract"):
        wait(owner.submit(failed()))
    assert wait(owner.submit(succeeded())) == 7
    owner.close()


def test_dropping_receipt_keeps_physical_operation_owned():
    import threading
    owner = native.NativeAsyncLoop()
    entered, release, completed = threading.Event(), threading.Event(), threading.Event()

    async def callback():
        entered.set()
        while not release.is_set():
            await asyncio.sleep(.001)
        completed.set()

    receipt = owner.submit(callback())
    assert entered.wait(3)
    del receipt
    with pytest.raises(RuntimeError, match="undrained"):
        owner.close()
    release.set()
    assert completed.wait(3)
    deadline = time.monotonic() + 3
    while True:
        try:
            owner.close()
            break
        except RuntimeError:
            assert time.monotonic() < deadline
            time.sleep(.001)


def test_closed_owner_closes_rejected_coroutine():
    import inspect
    owner = native.NativeAsyncLoop()
    owner.close()

    async def callback():
        return 1

    body = callback()
    with pytest.raises(RuntimeError, match="closed"):
        owner.submit(body)
    assert inspect.getcoroutinestate(body) == inspect.CORO_CLOSED


def test_progress_wait_releases_gil_and_wakes_on_any_completion():
    owner = native.NativeAsyncLoop()
    async def ready():
        await asyncio.sleep(.02)
        return "ready"
    import threading
    release = threading.Event()
    async def slow():
        while not release.is_set():
            await asyncio.sleep(.001)
        return "slow"
    slow_call = owner.submit(slow())
    fast_call = owner.submit(ready())
    owner.wait_for_progress(timeout_ms=1000)
    assert fast_call.done()
    assert not slow_call.done()
    assert fast_call.result() == "ready"
    release.set()
    wait(slow_call)
    owner.close()
    owner.wait_for_progress()


def test_progress_wait_is_bounded_with_pending_physical_work():
    owner = native.NativeAsyncLoop()
    import threading
    release = threading.Event()
    async def ready():
        while not release.is_set():
            await asyncio.sleep(.001)
    call = owner.submit(ready())
    owner.wait_for_progress(timeout_ms=1)
    assert not call.done()
    release.set()
    wait(call)
    owner.close()


def test_progress_wait_yields_with_native_work_outside_callback_loop():
    # Request preparation uses directly owned Rust Futures, rather than a
    # coroutine submitted to this loop. An empty Python callback count must
    # not turn the compute host's explicit idle wait into a busy GIL loop.
    import threading
    owner = native.NativeAsyncLoop()
    entered, progressed = threading.Event(), threading.Event()

    def continuation():
        entered.wait()
        progressed.set()

    thread = threading.Thread(target=continuation)
    thread.start()
    try:
        entered.set()
        began = time.monotonic()
        owner.wait_for_progress(timeout_ms=30)
        assert time.monotonic() - began >= .02
        assert progressed.is_set()
    finally:
        thread.join(timeout=1)
        owner.close()


def test_async_receipt_can_join_from_its_original_callback_loop():
    from omni_flow.utils.native_runtime.asyncio import call_native
    owner = native.NativeAsyncLoop()
    async def prepare():
        await asyncio.sleep(.02)
        return {'prepared': True}
    original = owner.submit(prepare())
    async def observe():
        # A synchronous wait here would wait on this very event-loop thread.
        first, second = await asyncio.gather(*[
            call_native(original.wait_async, native.NativeCompletionPort) for _ in range(2)])
        assert first is second
        return first
    try:
        assert wait(owner.submit(observe())) == {'prepared': True}
        # Completion before subscription must not lose its notification.
        assert asyncio.run(call_native(original.wait_async, native.NativeCompletionPort)) == {'prepared': True}
    finally:
        owner.close()


@pytest.mark.parametrize('ownership_barrier', [False, True])
def test_async_receipt_cancellation_keeps_original_callback_until_complete(ownership_barrier):
    import threading
    from omni_flow.utils.native_runtime.asyncio import call_native
    from omni_flow.utils.native_runtime.calls import run_owned
    owner = native.NativeAsyncLoop()
    release, observing, finished = threading.Event(), threading.Event(), threading.Event()
    async def prepare():
        while not release.is_set():
            await asyncio.sleep(.001)
        finished.set()
        return 'prepared'
    original = owner.submit(prepare())
    async def observe():
        async def join():
            return await call_native(original.wait_async, native.NativeCompletionPort)
        task = asyncio.create_task(run_owned(join) if ownership_barrier else join())
        await asyncio.sleep(.01)
        task.cancel()
        await asyncio.sleep(.01)
        assert not finished.is_set() and not original.done()
        if ownership_barrier:
            assert not task.done()
        else:
            assert task.cancelled()
        observing.set()
        if not ownership_barrier:
            # A cancelled observation is not a completed callback. A fresh
            # observation joins that same original receipt, without resubmit.
            await join()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert finished.is_set()
    observer = owner.submit(observe())
    try:
        assert observing.wait(3)
        with pytest.raises(RuntimeError, match='undrained'):
            owner.close()
        release.set()
        wait(observer)
        assert original.result() == 'prepared'
    finally:
        release.set()
        try:
            wait(original)
            wait(observer)
        finally:
            owner.close()


@pytest.mark.parametrize('error_type', [ValueError, native.NativeQuarantined])
def test_async_receipt_preserves_original_failure_after_owner_close(error_type):
    from omni_flow.utils.native_runtime.asyncio import call_native
    owner = native.NativeAsyncLoop()
    failure = error_type('original preparation failure')

    async def prepare():
        await asyncio.sleep(.01)
        raise failure

    original = owner.submit(prepare())

    async def observe():
        with pytest.raises(error_type) as caught:
            await call_native(original.wait_async, native.NativeCompletionPort)
        assert caught.value is failure

    try:
        wait(owner.submit(observe()))
        with pytest.raises(error_type) as caught:
            original.result()
        assert caught.value is failure
    finally:
        owner.close()
    # Closing the continuation loop cannot revoke an already completed receipt
    # or turn an unknown resource outcome into a successful preparation.
    asyncio.run(observe())


def test_retained_projection_claim_and_cleanup_share_original_receipts():
    import inspect
    import weakref
    class Projection:
        pass
    owner = native.NativeAsyncLoop()
    payload = Projection()
    reference = weakref.ref(payload)
    events = []
    async def prepare():
        events.append('prepare')
    async def register():
        return owner.submit_retained('original-activation', payload, prepare())
    prep = wait(owner.submit(register()))
    wait(prep)
    assert owner.retained_preparation('original-activation') is prep
    claimed = owner.claim_retained('original-activation')
    assert claimed is payload
    with pytest.raises(RuntimeError, match='already claimed'):
        owner.claim_retained('original-activation')
    with pytest.raises(RuntimeError, match='undrained retained'):
        owner.close()
    async def cleanup():
        events.append('cleanup')
    async def close():
        wrong_phase = cleanup()
        with pytest.raises(RuntimeError, match='phase differs'):
            owner.cleanup_retained('original-activation', wrong_phase, False)
        assert inspect.getcoroutinestate(wrong_phase) == inspect.CORO_CLOSED
        receipt = owner.cleanup_retained('original-activation', cleanup(), True)
        duplicate = cleanup()
        assert owner.cleanup_retained('original-activation', duplicate, True) is receipt
        assert inspect.getcoroutinestate(duplicate) == inspect.CORO_CLOSED
        return receipt
    closing = wait(owner.submit(close()))
    wait(closing)
    del payload, claimed
    assert reference() is not None
    owner.release_retained('original-activation')
    assert reference() is None
    assert events == ['prepare', 'cleanup']
    with pytest.raises(RuntimeError, match='absent'):
        owner.retained_payload('original-activation')
    owner.close()


def test_retained_preparation_failure_still_requires_original_cleanup():
    import inspect
    owner = native.NativeAsyncLoop()
    payload = {'partially_prepared': []}
    async def prepare():
        payload['partially_prepared'].append('original-view')
        raise ValueError('partial preparation')
    async def register():
        prep = owner.submit_retained('failed-activation', payload, prepare())
        duplicate = prepare()
        with pytest.raises(RuntimeError, match='already registered'):
            owner.submit_retained('failed-activation', {}, duplicate)
        assert inspect.getcoroutinestate(duplicate) == inspect.CORO_CLOSED
        return prep
    prep = wait(owner.submit(register()))
    with pytest.raises(ValueError, match='partial preparation'):
        wait(prep)
    with pytest.raises(ValueError, match='partial preparation'):
        owner.claim_retained('failed-activation')
    assert owner.retained_payload('failed-activation') is payload
    async def cleanup():
        payload['partially_prepared'].clear()
    async def discard():
        return owner.cleanup_retained('failed-activation', cleanup(), False)
    wait(wait(owner.submit(discard())))
    owner.release_retained('failed-activation')
    assert payload == {'partially_prepared': []}
    owner.close()


def test_retained_preparation_cannot_be_cleaned_while_body_is_live():
    import inspect
    import threading
    owner = native.NativeAsyncLoop()
    release = threading.Event()
    async def prepare():
        while not release.is_set():
            await asyncio.sleep(.001)
    async def cleanup():
        pass
    async def register():
        call = owner.submit_retained('live-activation', object(), prepare())
        rejected = cleanup()
        with pytest.raises(RuntimeError, match='must complete'):
            owner.cleanup_retained('live-activation', rejected, False)
        assert inspect.getcoroutinestate(rejected) == inspect.CORO_CLOSED
        return call
    prep = wait(owner.submit(register()))
    with pytest.raises(RuntimeError, match='not complete'):
        owner.claim_retained('live-activation')
    release.set()
    wait(prep)
    async def discard():
        return owner.cleanup_retained('live-activation', cleanup(), False)
    wait(wait(owner.submit(discard())))
    owner.release_retained('live-activation')
    owner.close()


def test_retained_registration_requires_owner_loop_and_closes_rejected_body():
    import inspect
    owner = native.NativeAsyncLoop()
    async def body():
        raise AssertionError('rejected body ran')
    rejected = body()
    with pytest.raises(RuntimeError, match='requires its owner loop'):
        owner.submit_retained('activation', object(), rejected)
    assert inspect.getcoroutinestate(rejected) == inspect.CORO_CLOSED
    with pytest.raises(RuntimeError, match='absent'):
        owner.retained_payload('activation')
    owner.close()


def test_failed_retained_cleanup_never_releases_projection():
    # A fatal cleanup deliberately leaves an undrained owner. Isolate that
    # expected shutdown refusal instead of adding an unsafe force-release API.
    import subprocess
    import sys
    code = '''
import os
import omni_flow_data_flow_v2_native as native
owner = native.NativeAsyncLoop()
payload = object()
async def prepare(): pass
async def register(): return owner.submit_retained("activation", payload, prepare())
owner.submit(register()).wait().wait()
async def cleanup(): raise ValueError("physical drain unconfirmed")
async def discard(): return owner.cleanup_retained("activation", cleanup(), False)
receipt = owner.submit(discard()).wait()
try:
    receipt.wait()
except ValueError:
    pass
else:
    raise AssertionError("cleanup did not fail")
try:
    owner.release_retained("activation")
except ValueError:
    pass
else:
    raise AssertionError("failed cleanup released projection")
assert owner.retained_payload("activation") is payload
try:
    owner.close()
except RuntimeError as error:
    assert "undrained retained" in str(error)
else:
    raise AssertionError("failed cleanup allowed shutdown")
os._exit(0)
'''
    subprocess.run([sys.executable, '-c', code], check=True, timeout=45)


def test_cleanup_receipt_waiter_survives_observer_cancel_before_registration():
    from omni_flow.utils.native_runtime.asyncio import call_native
    owner = native.NativeAsyncLoop()
    async def prepare(): pass
    async def register():
        return owner.submit_retained('deferred-cleanup', object(), prepare())
    wait(wait(owner.submit(register())))
    assert not owner.retained_claimed('deferred-cleanup')
    owner.claim_retained('deferred-cleanup')
    assert owner.retained_claimed('deferred-cleanup')
    async def cleanup():
        await asyncio.sleep(.01)
    async def start_cleanup():
        return owner.cleanup_retained('deferred-cleanup', cleanup(), True)
    async def observe():
        return await call_native(owner.wait_retained_cleanup_async,
            native.NativeCompletionPort, key='deferred-cleanup')
    async def scenario():
        cancelled = asyncio.create_task(observe())
        survivor = asyncio.create_task(observe())
        await asyncio.sleep(.01)
        assert not cancelled.done() and not survivor.done()
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        original = wait(owner.submit(start_cleanup()))
        received = await survivor
        assert received is original
        await call_native(received.wait_async, native.NativeCompletionPort)
        assert await observe() is original
    asyncio.run(scenario())
    owner.release_retained('deferred-cleanup')
    owner.close()
