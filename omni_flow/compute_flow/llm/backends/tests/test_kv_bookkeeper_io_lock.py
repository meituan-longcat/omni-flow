"""Native cursor transactions and the shared Python compute bridge.

These checks do not substitute cursor locking for MM publication/IO fences.
Python workers below execute computation only, never synchronous MM operations.
"""
import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from omni_flow_data_flow_v2_native import NativeGenerationBookkeeping
from omni_flow.compute_flow.utils.resource_program import invoke_compute_async
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.control_flow.sdk.timeline import SpanKey, get_current_span, reset_current_span, set_current_span


def _bookkeeper():
    value = NativeGenerationBookkeeping.from_allocation(
        prefill=4, page_size=4, assignment=([0], None, [1, 2]),
        page_ids=[101], tail=[], dependencies=[1, 2, 3, 4])
    value.set("model_ids", [1, 2, 3, 4])
    return value


def test_same_revision_decode_commits_are_serialized():
    book = _bookkeeper()
    changes = [book.prepare_decode([value], [], 0) for value in (5, 6)]
    barrier = threading.Barrier(2)

    def commit(index):
        barrier.wait(timeout=5)
        try:
            changes[index].commit([5 + index])
            return index, None
        except ValueError as error:
            return index, str(error)

    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(commit, range(2)))
    accepted = [index for index, error in results if error is None]
    rejected = [error for _, error in results if error is not None]
    assert len(accepted) == len(rejected) == 1
    assert "decode history frontier" in rejected[0]
    sample = 5 + accepted[0]
    assert list(book.get("model_ids")) == [1, 2, 3, 4, sample]
    assert list(book.get("_dependency_hash_rows")) == [1, 2, 3, 4, sample]
    assert book.get("_expected_history_end") == 5
    assert book.get("_expected_kv_end") == 4
    assert book.get("pending_history_hash") == sample


def test_publication_transition_invalidates_uncommitted_decode():
    book = _bookkeeper()
    change = book.prepare_decode([5], [], 0)
    # A successful submission advances the revision, even with no residual rows.
    # A decode prepared before it must not apply against the changed cursor.
    book.commit_residual(None, 4, 4, 0, 0, 0, 0, False)
    with pytest.raises(ValueError, match="current generation cursor"):
        change.commit([5])
    assert list(book.get("model_ids")) == [1, 2, 3, 4]
    assert book.get("pending_history_hash") is None
    assert book.get("_expected_history_end") == 4
    book.prepare_decode([5], [], 0).commit([5])
    assert book.get("_expected_history_end") == 5


def test_row_conversion_can_reenter_without_holding_native_cursor_lock():
    book = _bookkeeper()
    def replacement():
        yield from book.get("model_ids")
        assert book.get("_expected_history_end") == 4
    # Conversion may execute arbitrary Python: it must precede the native lock.
    book.set("model_ids", replacement())
    assert list(book.get("model_ids")) == [1, 2, 3, 4]


def test_shared_compute_uses_the_selected_lane_and_forwards_arguments():
    async def scenario():
        return await invoke_compute_async(
            lambda left, right: (threading.current_thread().name, left + right),
            (20, 22),
        )

    thread_name, result = asyncio.run(scenario())
    assert thread_name != threading.main_thread().name
    assert result == 42


def test_shared_compute_siblings_do_not_block_each_other():
    async def scenario():
        mutation_started = threading.Event()
        release_mutation = threading.Event()

        def blocking_mutation():
            mutation_started.set()
            assert release_mutation.wait(timeout=2)

        try:
            mutation_task = asyncio.create_task(invoke_compute_async(
                blocking_mutation,
            ))
            while not mutation_started.is_set():
                if mutation_task.done():
                    await mutation_task
                await asyncio.sleep(0)

            control_thread = await asyncio.wait_for(
                invoke_compute_async(
                    lambda: threading.current_thread().name,
                ),
                timeout=1,
            )
            assert not mutation_task.done()
            release_mutation.set()
            await asyncio.wait_for(mutation_task, timeout=1)
            return control_thread
        finally:
            release_mutation.set()

    thread_name = asyncio.run(scenario())
    assert thread_name != threading.main_thread().name


def test_shared_compute_propagates_request_context_to_worker():
    async def scenario():
        span_key = SpanKey.for_request(
            RequestKey("session-1", "gc-1"),
            "llm",
            "llm.generate",
            "activation-1",
        )
        timeline_token = set_current_span(span_key)
        try:
            return await invoke_compute_async(
                lambda: (
                    get_current_span(),
                    threading.current_thread().name,
                ),
            )
        finally:
            reset_current_span(timeline_token)

    worker_span, thread_name = asyncio.run(scenario())

    assert thread_name != threading.main_thread().name
    assert worker_span == SpanKey(
        "gc-1", "llm", "llm.generate", "activation-1", "", "session-1",
    )


def test_shared_compute_keeps_the_asyncio_loop_responsive():
    async def scenario():
        started = threading.Event()
        release = threading.Event()

        def blocking_compute():
            started.set()
            assert release.wait(timeout=2)

        try:
            task = asyncio.create_task(invoke_compute_async(
                blocking_compute,
            ))
            while not started.is_set():
                if task.done():
                    await task
                await asyncio.sleep(0)
            # If computation ran on the event-loop thread, execution could not
            # reach this point until the blocking call timed out.
            loop_progressed_before_release = not task.done()
            release.set()
            await asyncio.wait_for(task, timeout=2)
            return loop_progressed_before_release
        finally:
            release.set()

    assert asyncio.run(scenario())


def test_shared_compute_propagates_operation_failure():
    async def scenario():

        def fail():
            raise RuntimeError("compute failed")

        await invoke_compute_async(fail)

    with pytest.raises(RuntimeError, match="compute failed"):
        asyncio.run(scenario())


def test_shared_compute_returns_result():
    async def scenario():
        return await invoke_compute_async(lambda: 42)

    assert asyncio.run(scenario()) == 42


@pytest.mark.parametrize("cancel_caller", [False, True])
def test_joined_cancelled_worker_drops_finished_frame_views(cancel_caller):
    import threading
    import weakref
    from omni_flow.data_flow.client.errors import NativeCancelled
    class BorrowedView:
        pass
    refs, errors = [], []
    entered, release = threading.Event(), threading.Event()
    def operation():
        view = BorrowedView()
        refs.append(weakref.ref(view))
        entered.set()
        assert release.wait(3)
        raise NativeCancelled("joined compute cancellation")
    async def run():
        task = asyncio.create_task(invoke_compute_async(operation))
        while not entered.is_set():
            if task.done():
                await task
            await asyncio.sleep(.001)
        assert refs[0]() is not None
        if cancel_caller:
            task.cancel()
            await asyncio.sleep(.01)
            assert not task.done(), "caller cancel must join the worker"
            assert refs[0]() is not None
        release.set()
        try:
            await task
        except (asyncio.CancelledError, NativeCancelled) as error:
            errors.append(error)
    asyncio.run(run())
    assert errors and errors[0].__traceback__ is not None
    assert refs and refs[0]() is None, "settled cancellation retains worker views"
