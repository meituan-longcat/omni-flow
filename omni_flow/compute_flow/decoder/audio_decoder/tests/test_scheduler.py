from __future__ import annotations

import threading
import weakref

from omni_flow.compute_flow.decoder.audio_decoder.scheduler import StreamingMicroBatchScheduler
from omni_flow.compute_flow.decoder.audio_decoder.types import StreamKey


def _key(index: int) -> StreamKey:
    return StreamKey("s", str(index), "g", "d", "e")


def test_completed_input_is_released_before_idle_without_next_request() -> None:
    class Input:
        pass

    entered = threading.Event()
    release = threading.Event()

    def process(items):
        entered.set()
        assert release.wait(2)
        return [7 for _ in items]

    scheduler = StreamingMicroBatchScheduler(process, max_batch_size=1, max_wait_ms=0)
    value = Input()
    reference = weakref.ref(value)
    try:
        future = scheduler.submit(stream_key=_key(1), batch_key="a", payload=value)
        assert entered.wait(2)
        del value
        release.set()
        assert future.result(2) == 7
        assert reference() is None
    finally:
        release.set()
        scheduler.close()


def test_scheduler_batches_distinct_streams_and_preserves_per_stream_order() -> None:
    seen = []
    release = threading.Event()

    def process(items):
        seen.append([(item.stream_key.request_id, item.payload) for item in items])
        if len(seen) == 1:
            release.wait(timeout=1)
        return [item.payload * 10 for item in items]

    scheduler = StreamingMicroBatchScheduler(process, max_batch_size=2, max_wait_ms=20)
    try:
        first = scheduler.submit(stream_key=_key(1), batch_key="a", payload=1)
        second = scheduler.submit(stream_key=_key(1), batch_key="a", payload=2)
        other = scheduler.submit(stream_key=_key(2), batch_key="a", payload=3)
        release.set()
        assert [first.result(2), second.result(2), other.result(2)] == [10, 20, 30]
        assert all(len({rid for rid, _ in batch}) == len(batch) for batch in seen)
        flattened = [value for batch in seen for rid, value in batch if rid == "1"]
        assert flattened == [1, 2]
    finally:
        scheduler.close()


def test_scheduler_does_not_mix_batch_keys() -> None:
    seen = []

    def process(items):
        seen.append({item.batch_key for item in items})
        return [item.payload for item in items]

    scheduler = StreamingMicroBatchScheduler(process, max_batch_size=4, max_wait_ms=1)
    try:
        futures = [
            scheduler.submit(stream_key=_key(i), batch_key=i % 2, payload=i)
            for i in range(4)
        ]
        assert [future.result(2) for future in futures] == list(range(4))
        assert all(len(keys) == 1 for keys in seen)
    finally:
        scheduler.close()


def test_scheduler_initializes_inside_worker_before_accepting_work() -> None:
    initialized = []
    caller_thread = threading.get_ident()
    scheduler = StreamingMicroBatchScheduler(
        lambda items: [item.payload for item in items],
        max_batch_size=1,
        max_wait_ms=0,
        initialize=lambda: initialized.append(threading.get_ident()),
    )
    try:
        assert len(initialized) == 1
        assert initialized[0] != caller_thread
        result = scheduler.submit(stream_key=_key(1), batch_key="a", payload=3)
        assert result.result(2) == 3
    finally:
        scheduler.close()


def test_cancel_queued_input_releases_payload_and_cleanup_before_completion():
    import concurrent.futures
    import pytest
    class Input:
        pass
    entered, release = threading.Event(), threading.Event()
    cleaned = []
    executed = []
    def process(items):
        executed.extend(item.stream_key.request_id for item in items)
        entered.set()
        assert release.wait(3)
        return [7 for _ in items]
    scheduler = StreamingMicroBatchScheduler(process, max_batch_size=1, max_wait_ms=0)
    try:
        first = scheduler.submit(stream_key=_key(1), batch_key="a", payload=1)
        assert entered.wait(2)
        value = Input()
        reference = weakref.ref(value)
        second = scheduler.submit(stream_key=_key(2), batch_key="a", payload=value,
                                  on_complete=lambda: cleaned.append(reference() is None))
        del value
        assert second.cancel()
        assert not second.cancel()
        with pytest.raises(concurrent.futures.CancelledError):
            second.result(2)
        assert reference() is None
        assert cleaned == [True]
        assert executed == ["1"]
        assert not first.cancel()
        assert not first.done()
        release.set()
        assert first.result(2) == 7
    finally:
        release.set()
        scheduler.close()
    assert executed == ["1"]


def test_native_queued_completion_reaches_owner_loop_and_drains_running_cancel():
    import asyncio
    from omni_flow.control_flow import native
    from omni_flow.utils.native_runtime.asyncio import call_native, join_owned
    entered, release = threading.Event(), threading.Event()
    def process(items):
        entered.set()
        assert release.wait(3)
        return [item.payload for item in items]
    scheduler = StreamingMicroBatchScheduler(process, max_batch_size=1, max_wait_ms=0)
    async def run():
        work = scheduler.submit(stream_key=_key(1), batch_key="a", payload=9)
        assert await asyncio.to_thread(entered.wait, 2)
        pending = asyncio.create_task(call_native(work.wait_async, native().NativeCompletionPort))
        waiter = asyncio.create_task(join_owned(pending, on_cancel=work.cancel))
        await asyncio.sleep(0)
        waiter.cancel()
        await asyncio.sleep(0)
        assert not waiter.done()
        assert not work.done()
        release.set()
        try:
            await waiter
        except asyncio.CancelledError:
            pass
        else:
            raise AssertionError("observer cancellation was lost")
        assert work.result(0) == 9
        await call_native(work.wait_async, native().NativeCompletionPort)
        assert work.done()
    try:
        asyncio.run(run())
    finally:
        release.set()
        scheduler.close()


def test_cancelled_completion_waits_for_cleanup_and_propagates_cleanup_failure():
    import concurrent.futures
    import pytest
    from omni_flow.control_flow import native
    entered, release = threading.Event(), threading.Event()
    def cleanup():
        entered.set()
        assert release.wait(2)
        raise ValueError("cleanup failure")
    work = native().NativeQueuedCompute(object(), native().NativeBusinessSession(), cleanup)
    assert work.cancel()
    assert entered.wait(2)
    assert not work.done()
    assert not work.claim()
    release.set()
    with pytest.raises(ValueError, match="cleanup failure"):
        work.result(2)
    assert work.done()


def test_native_compute_cancel_claim_race_has_exactly_one_owner():
    import concurrent.futures
    from omni_flow.control_flow import native
    business = native().NativeBusinessSession()
    for _ in range(100):
        cleaned = []
        work = native().NativeQueuedCompute(object(), business, lambda: cleaned.append(1))
        gate = threading.Barrier(3)
        outcomes = {}
        def claim():
            gate.wait()
            outcomes["claim"] = work.claim()
            if outcomes["claim"]:
                work.complete(value=3)
        def cancel():
            gate.wait()
            outcomes["cancel"] = work.cancel()
        threads = [threading.Thread(target=claim), threading.Thread(target=cancel)]
        for thread in threads:
            thread.start()
        gate.wait()
        for thread in threads:
            thread.join(2)
            assert not thread.is_alive()
        assert outcomes["claim"] != outcomes["cancel"]
        try:
            assert work.result(2) == 3
            assert outcomes["claim"]
        except concurrent.futures.CancelledError:
            assert outcomes["cancel"]
        assert cleaned == [1]


def test_cancelled_native_wait_does_not_keep_consumer_frames_alive_without_gc():
    import asyncio, concurrent.futures, gc
    from omni_flow.control_flow import native
    from omni_flow.utils.native_runtime.asyncio import call_native
    class Payload:
        pass
    held=[]
    async def consume():
        value=Payload()
        reference=weakref.ref(value)
        work=native().NativeQueuedCompute(value,native().NativeBusinessSession())
        held.append(work)
        assert work.cancel()
        await call_native(work.wait_async,native().NativeCompletionPort)
        try:
            work.result(0)
        except concurrent.futures.CancelledError:
            pass
        return reference
    enabled=gc.isenabled()
    gc.disable()
    try:
        reference=asyncio.run(consume())
        assert reference() is None
    finally:
        held.clear()
        if enabled: gc.enable()


def test_failed_outcome_transfers_exception_without_caching_consumer_frames():
    import asyncio, gc
    from omni_flow.control_flow import native
    from omni_flow.utils.native_runtime.asyncio import call_native
    class Payload:
        pass
    held=[]
    async def consume():
        value=Payload()
        reference=weakref.ref(value)
        work=native().NativeQueuedCompute(value,native().NativeBusinessSession())
        held.append(work)
        assert work.claim()
        error=ValueError("business failure")
        error.detail="preserved"
        error.__cause__=RuntimeError("original cause")
        work.complete(error=error)
        del error
        await call_native(work.wait_async,native().NativeCompletionPort)
        try:
            work.take_result()
        except ValueError as observed:
            assert observed.detail == "preserved"
            assert str(observed.__cause__) == "original cause"
        else:
            raise AssertionError("failure was hidden")
        return reference
    enabled=gc.isenabled()
    gc.disable()
    try:
        reference=asyncio.run(consume())
        assert reference() is None
    finally:
        held.clear()
        if enabled: gc.enable()


def test_rejected_submission_keeps_owned_completion_until_cleanup_finishes():
    import asyncio
    import pytest
    from omni_flow.control_flow import native
    from omni_flow.utils.native_runtime.asyncio import call_native

    class Input:
        pass

    entered, release = threading.Event(), threading.Event()
    cleaned = []
    caller = threading.get_ident()

    def cleanup():
        assert threading.get_ident() != caller
        entered.set()
        assert release.wait(5)
        cleaned.append(True)

    scheduler = StreamingMicroBatchScheduler(
        lambda _: pytest.fail("rejected work must not execute"), max_wait_ms=0)
    scheduler.close()

    async def exercise():
        payload = Input()
        reference = weakref.ref(payload)
        work = scheduler.submit(stream_key=_key(1), batch_key="a", payload=payload,
                                on_complete=cleanup)
        del payload
        assert await asyncio.to_thread(entered.wait, 2)
        assert not work.done()
        assert not work.claim()
        assert not work.cancel()
        pending = asyncio.create_task(call_native(work.wait_async, native().NativeCompletionPort))
        await asyncio.sleep(0.01)
        assert not pending.done(), "admission failure must retain the cleanup fence"
        release.set()
        await asyncio.wait_for(pending, 2)
        assert cleaned == [True]
        assert reference() is None, "rejection traceback must not retain request inputs"
        with pytest.raises(RuntimeError, match="queue is closed"):
            work.take_result()
        assert not work.successful()

    try:
        asyncio.run(exercise())
    finally:
        release.set()


def test_concurrent_close_joins_original_running_fence_and_rejects_late_input():
    import pytest
    entered, release = threading.Event(), threading.Event()
    calls = []
    def process(items):
        calls.append(threading.get_ident())
        entered.set()
        assert release.wait(3)
        return [item.payload for item in items]
    scheduler = StreamingMicroBatchScheduler(process, max_batch_size=1, max_wait_ms=0)
    first = scheduler.submit(stream_key=_key(1), batch_key="a", payload=7)
    assert entered.wait(2)
    one, two = scheduler.close_async(), scheduler.close_async()
    assert not one.cancel() and not two.cancel()
    assert not one.done() and not two.done()
    rejected = scheduler.submit(stream_key=_key(2), batch_key="a", payload=9)
    with pytest.raises(RuntimeError, match="queue is closed"):
        rejected.result(2)
    release.set()
    assert first.result(2) == 7
    one.wait(2); two.wait(2)
    scheduler.require_confirmed()
    assert one.successful() and two.successful() and len(calls) == 1
    assert scheduler._owner.closed


def test_native_fairness_keeps_distinct_sessions_and_ordered_stream_heads():
    seen = []
    def process(items):
        seen.append([(item.stream_key.session_id, item.payload) for item in items])
        return [item.payload for item in items]
    scheduler = StreamingMicroBatchScheduler(process, max_batch_size=2, max_wait_ms=40)
    try:
        a = StreamKey("s1", "same", "g", "d", "e")
        b = StreamKey("s2", "same", "g", "d", "e")
        one = scheduler.submit(stream_key=a, batch_key="same", payload=1)
        two = scheduler.submit(stream_key=a, batch_key="same", payload=2)
        peer = scheduler.submit(stream_key=b, batch_key="same", payload=3)
        assert [one.result(2), two.result(2), peer.result(2)] == [1, 2, 3]
        assert seen[0] == [("s1", 1), ("s2", 3)]
        assert seen[1] == [("s1", 2)]
    finally:
        scheduler.close()


def test_prioritize_first_chunk_honors_max_wait_ms_coalescing() -> None:
    import time

    batches: list[list[tuple[str, int]]] = []

    def process(items):
        batches.append([(item.stream_key.request_id, item.payload) for item in items])
        return [item.payload for item in items]

    scheduler = StreamingMicroBatchScheduler(
        process, max_batch_size=4, max_wait_ms=25.0, prioritize_first_chunk=True
    )
    try:
        first = scheduler.submit(stream_key=_key(1), batch_key="first", payload=1, priority=0)
        time.sleep(0.004)
        second = scheduler.submit(stream_key=_key(2), batch_key="first", payload=2, priority=0)
        assert [first.result(2), second.result(2)] == [1, 2]
        assert batches == [[("1", 1), ("2", 2)]]
    finally:
        scheduler.close()
