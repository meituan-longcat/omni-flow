"""The loop adapter retains the original completion port until ownership settles."""
import asyncio
from contextlib import contextmanager
import pytest
from omni_flow.utils.native_runtime import asyncio as bridge


@pytest.mark.parametrize("failure", [False, True])
def test_owned_call_defers_repeated_cancellation_and_preserves_physical_failure(monkeypatch, failure):
    async def scenario():
        events = []
        pending = asyncio.get_running_loop().create_future()
        @contextmanager
        def scope(factory):
            events.append("open")
            try:
                yield "port"
            finally:
                events.append("close")
        monkeypatch.setattr(bridge, "completion_scope", scope)
        def operation(*, event_loop, port):
            assert event_loop is asyncio.get_running_loop() and port == "port"
            events.append("submit")
            return pending
        task = asyncio.create_task(bridge.call_native_owned(operation, object))
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        assert events == ["open", "submit"]
        assert not pending.cancelled() and not task.done()
        error = RuntimeError("physical import failed")
        if failure:
            pending.set_exception(error)
        else:
            pending.set_result(None)
        with pytest.raises(asyncio.CancelledError) as caught:
            await task
        assert caught.value.__cause__ is (error if failure else None)
        assert events == ["open", "submit", "close"]
    asyncio.run(scenario())


def test_owned_call_submission_failure_closes_port_without_retry(monkeypatch):
    async def scenario():
        events = []
        @contextmanager
        def scope(factory):
            events.append("open")
            try:
                yield object()
            finally:
                events.append("close")
        monkeypatch.setattr(bridge, "completion_scope", scope)
        def operation(**kwargs):
            events.append("submit")
            raise RuntimeError("not submitted")
        with pytest.raises(RuntimeError, match="not submitted"):
            await bridge.call_native_owned(operation, object)
        assert events == ["open", "submit", "close"]
    asyncio.run(scenario())
def test_native_submission_starts_without_python_task_and_joins_original_receipt(monkeypatch):
    from types import SimpleNamespace
    from omni_flow.utils.native_runtime.calls import submit_native
    async def scenario():
        events = []
        pending = asyncio.get_running_loop().create_future()
        @contextmanager
        def scope(factory):
            events.append('port-open')
            try:
                yield 'port'
            finally:
                events.append('port-close')
        monkeypatch.setattr(bridge, 'completion_scope', scope)
        class Receipt:
            def join_async(self, *, event_loop, port):
                assert port == 'port'
                events.append('observe')
                return pending
        receipt = Receipt()
        def start(**kwargs):
            assert not kwargs
            events.append('submit')
            return receipt
        before = set(asyncio.all_tasks())
        submission = submit_native(start, SimpleNamespace(NativeCompletionPort=object))
        assert set(asyncio.all_tasks()) == before
        assert submission.receipt is receipt
        task = asyncio.create_task(submission.join())
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        assert not pending.cancelled() and not task.done()
        pending.set_result({'attempts': 1})
        with pytest.raises(asyncio.CancelledError):
            await task
        assert events == ['submit', 'port-open', 'observe', 'port-close']
    asyncio.run(scenario())


def test_native_submission_closes_business_port_after_native_failure(monkeypatch):
    from types import SimpleNamespace
    from omni_flow.utils.native_runtime.calls import submit_native
    async def scenario():
        events = []
        class Dispatcher:
            def __init__(self, *args):
                self.port = object()
                events.append('callbacks-open')
            async def close(self):
                events.append('callbacks-drained')
            def _close(self):
                events.append('callbacks-not-submitted')
        monkeypatch.setattr(bridge, 'CallbackDispatcher', Dispatcher)
        @contextmanager
        def scope(factory):
            yield object()
        monkeypatch.setattr(bridge, 'completion_scope', scope)
        class Receipt:
            def join_async(self, **kwargs):
                result = asyncio.get_running_loop().create_future()
                result.set_exception(RuntimeError('physical failure'))
                return result
        native = SimpleNamespace(NativeCompletionPort=object, NativeDispatchPort=object,
            NativeBusinessSession=lambda: SimpleNamespace(export_native_executor=lambda: object()))
        def start(**kwargs):
            assert kwargs['dispatcher'] is not None
            return Receipt()
        submission = submit_native(start, native, async_callbacks=True)
        with pytest.raises(RuntimeError, match='physical failure'):
            await submission.join()
        assert events == ['callbacks-open', 'callbacks-drained']
        def rejected(**kwargs):
            raise RuntimeError('rejected before submission')
        with pytest.raises(RuntimeError, match='rejected before submission'):
            submit_native(rejected, native, async_callbacks=True)
        assert events[-2:] == ['callbacks-open', 'callbacks-not-submitted']
    asyncio.run(scenario())


@pytest.mark.parametrize("physical_failure", [False, True])
@pytest.mark.parametrize("signal_failure", [False, True])
def test_owned_cancel_hook_signals_once_and_joins_original_body(monkeypatch, physical_failure, signal_failure):
    async def run():
        events = []
        pending = asyncio.get_running_loop().create_future()
        @contextmanager
        def scope(factory):
            events.append("open")
            try:
                yield "port"
            finally:
                events.append("close")
        monkeypatch.setattr(bridge, "completion_scope", scope)
        def operation(*, event_loop, port):
            assert port == "port" and event_loop is asyncio.get_running_loop()
            events.append("submit")
            return pending
        signal_error = RuntimeError("cancel submission failed")
        def cancel():
            events.append("cancel")
            if signal_failure:
                raise signal_error
        before = set(asyncio.all_tasks())
        task = asyncio.create_task(bridge.call_native_owned(operation, object, on_cancel=cancel))
        await asyncio.sleep(0)
        assert set(asyncio.all_tasks()) == before | {task}
        for _ in range(2):
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done() and not pending.cancelled()
            assert events == ["open", "submit", "cancel"]
        physical_error = ValueError("physical completion failed")
        if physical_failure:
            pending.set_exception(physical_error)
        else:
            pending.set_result(None)
        with pytest.raises(asyncio.CancelledError) as caught:
            await task
        assert caught.value.__cause__ is (physical_error if physical_failure else signal_error if signal_failure else None)
        assert events == ["open", "submit", "cancel", "close"]
    asyncio.run(run())


@pytest.mark.parametrize('body_failure', [False, True])
def test_native_join_cancel_signal_failure_keeps_physical_fence(body_failure):
    async def scenario():
        source = asyncio.get_running_loop().create_future()
        signals = []
        signal_error = RuntimeError('cancel submit failed')
        physical_error = RuntimeError('physical body failed')
        def cancel():
            signals.append(1)
            raise signal_error
        task = asyncio.create_task(bridge.join_owned(source, on_cancel=cancel))
        await asyncio.sleep(0)
        task.cancel('first cancellation')
        await asyncio.sleep(0)
        task.cancel('second cancellation')
        await asyncio.sleep(0)
        assert not task.done() and not source.cancelled() and signals == [1]
        if body_failure:
            source.set_exception(physical_error)
        else:
            source.set_result(object())
        with pytest.raises(asyncio.CancelledError) as error:
            await task
        assert error.value.args == ('first cancellation',)
        assert error.value.__cause__ is (physical_error if body_failure else signal_error)
    asyncio.run(scenario())


def test_native_join_preserves_original_cancelled_body_exception():
    async def scenario():
        error = RuntimeError('physical finalizer failed')
        async def body():
            raise asyncio.CancelledError('body cancellation') from error
        source = asyncio.create_task(body())
        with pytest.raises(asyncio.CancelledError) as caught:
            await bridge.join_owned(source)
        assert caught.value.args == ('body cancellation',)
        assert caught.value.__cause__ is error
    asyncio.run(scenario())


def test_native_join_drops_source_and_result_after_consumption():
    import gc
    import weakref
    async def scenario():
        class Value: pass
        source = asyncio.get_running_loop().create_future()
        value = Value()
        source_ref, value_ref = weakref.ref(source), weakref.ref(value)
        task = asyncio.create_task(bridge.join_owned(source))
        await asyncio.sleep(0)
        source.set_result(value)
        assert await task is value
        del source, value, task
        await asyncio.sleep(0)
        gc.collect()
        assert source_ref() is None and value_ref() is None
    asyncio.run(scenario())


def test_native_join_does_not_allocate_shield_futures(monkeypatch):
    async def scenario():
        source = asyncio.get_running_loop().create_future()
        def reject(*args, **kwargs):
            raise AssertionError('Python shield is not the native ownership barrier')
        monkeypatch.setattr(asyncio, 'shield', reject)
        task = asyncio.create_task(bridge.join_owned(source))
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        source.set_result(None)
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(scenario())


def test_native_join_reads_completed_foreign_loop_and_thread_futures():
    import concurrent.futures
    other = asyncio.new_event_loop()
    foreign = other.create_future()
    foreign.set_result(17)
    threaded = concurrent.futures.Future()
    threaded.set_result(23)
    other.close()
    async def scenario():
        assert await bridge.join_owned(foreign) == 17
        assert await bridge.join_owned(threaded) == 23
    asyncio.run(scenario())


def test_parallel_calls_runs_concurrently_in_async_and_sequentially_in_sync():
    from omni_flow.utils.native_runtime.calls import parallel_calls

    class _StubCall:
        def __init__(self, value, gate=None, started=None):
            self._value = value
            self._gate = gate
            self._started = started

        def run(self):
            return self._value

        async def run_async(self, native, business, owners):
            if self._started is not None:
                self._started.append(self._value)
            if self._gate is not None:
                await self._gate.wait()
            return self._value

    assert parallel_calls().run() == ()
    assert parallel_calls(_StubCall("a"), _StubCall("b")).run() == ("a", "b")

    async def scenario():
        assert await parallel_calls().run_async(None, None, None) == ()
        assert await parallel_calls(_StubCall(1)).run_async(None, None, None) == (1,)
        gate = asyncio.Event()
        started = []
        task = asyncio.create_task(
            parallel_calls(
                _StubCall("first", gate, started),
                _StubCall("second", gate, started),
            ).run_async(None, None, None)
        )
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert started == ["first", "second"]
        gate.set()
        assert await task == ("first", "second")

    asyncio.run(scenario())
