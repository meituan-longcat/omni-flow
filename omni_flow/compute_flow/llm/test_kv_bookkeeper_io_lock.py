"""Concurrency tests for asynchronous SGLang KV I/O."""

import asyncio
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import pytest

from omni_flow.compute_flow.llm.sglang_backend import (
    SglangBackend,
    _KVBookkeeper,
    _KVExecutorPools,
)
from omni_flow.control_flow import function_tracing
from omni_flow.control_flow.protocol.ids import RequestKey
from omni_flow.control_flow.timeline import (
    SpanKey,
    get_current_span,
    reset_current_span,
    set_current_span,
)


def _bookkeeper(*, hashes=None, page_size=4, pending_hash=None):
    bk = object.__new__(_KVBookkeeper)
    bk._io_lock = threading.RLock()
    bk.last_hash_ids = list(hashes or [])
    bk.page_size = page_size
    bk.pending_history_hash = pending_hash
    return bk


def test_kv_io_operations_are_serialized_by_one_lock():
    bk = _bookkeeper(hashes=[1, 2, 3, 4])
    state_lock = threading.Lock()
    active = 0
    max_active = 0

    def operation():
        nonlocal active, max_active
        with state_lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.05)
        with state_lock:
            active -= 1

    with mock.patch.object(
        _KVBookkeeper, "_drain_full_pages_unlocked", side_effect=operation
    ), mock.patch.object(
        _KVBookkeeper, "_flush_residual_unlocked", side_effect=operation
    ):
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [
                executor.submit(bk.drain_full_pages),
                executor.submit(bk.flush_residual),
            ]
            for future in futures:
                future.result(timeout=2)

    assert max_active == 1


def test_state_queries_share_the_io_lock_and_are_reentrant():
    bk = _bookkeeper(hashes=[1, 2, 3, 4], pending_hash=9)
    observed = []

    def operation():
        # drain_full_pages already owns the lock.  These calls verify that the
        # RLock permits internal state checks without deadlocking.
        observed.extend([bk.has_full_page(), bk.has_pending()])

    with mock.patch.object(
        _KVBookkeeper, "_drain_full_pages_unlocked", side_effect=operation
    ):
        bk.drain_full_pages()

    assert observed == [True, True]


def test_extend_decode_delegates_under_the_io_lock():
    bk = _bookkeeper()
    with mock.patch.object(
        _KVBookkeeper, "_extend_decode_unlocked"
    ) as extend_unlocked:
        bk.extend_decode([10, 11], {"hidden": [1, 2]})

    extend_unlocked.assert_called_once_with([10, 11], {"hidden": [1, 2]})


@pytest.mark.parametrize(
    ("max_concurrency", "expected"),
    [(1, {"mutation": 1, "control": 1}),
     (16, {"mutation": 4, "control": 4}),
     (100, {"mutation": 4, "control": 4})],
)
def test_kv_executor_defaults_follow_role_concurrency(max_concurrency, expected):
    with mock.patch.dict(os.environ, {}, clear=True):
        pools = _KVExecutorPools.from_config(
            "defaults", None, max_concurrency=max_concurrency,
        )
    try:
        assert pools.worker_counts == expected
    finally:
        pools.shutdown()


def test_kv_executor_explicit_config_precedes_legacy_environment():
    with mock.patch.dict(os.environ, {
        "OMNI_FLOW_KV_ALLOC_WORKERS": "7",
    }, clear=True):
        pools = _KVExecutorPools.from_config(
            "configured",
            {"mutation_workers": 2},
            max_concurrency=16,
        )
    try:
        assert pools.worker_counts == {"mutation": 2, "control": 2}
    finally:
        pools.shutdown()


@pytest.mark.parametrize(
    "config",
    [
        {"unknown": 1},
        {"readiness_workers": 1},
        {"mutation_workers": 0},
        {"mutation_workers": "many"},
        {"mutation_workers": 129},
    ],
)
def test_kv_executor_rejects_invalid_config(config):
    with mock.patch.dict(os.environ, {}, clear=True), pytest.raises(ValueError):
        _KVExecutorPools.from_config(
            "invalid", config, max_concurrency=16,
        )


def test_run_kv_operation_uses_the_selected_lane_and_forwards_arguments():
    async def scenario():
        backend = object.__new__(SglangBackend)
        backend._kv_executors = _KVExecutorPools(
            "selected", mutation_workers=1,
        )
        try:
            return await backend._run_kv_operation(
                _KVExecutorPools.MUTATION,
                lambda left, right: (threading.current_thread().name, left + right),
                20,
                22,
            )
        finally:
            backend._shutdown_kv_executors()

    thread_name, result = asyncio.run(scenario())
    assert thread_name.startswith("omni-kv-alloc-selected")
    assert result == 42


def test_control_lane_is_not_blocked_by_a_saturated_mutation_lane():
    async def scenario():
        backend = object.__new__(SglangBackend)
        backend._kv_executors = _KVExecutorPools(
            "independent-control", mutation_workers=1,
        )
        mutation_started = threading.Event()
        release_mutation = threading.Event()

        def blocking_mutation():
            mutation_started.set()
            assert release_mutation.wait(timeout=2)

        try:
            mutation_task = asyncio.create_task(backend._run_kv_operation(
                _KVExecutorPools.MUTATION, blocking_mutation,
            ))
            while not mutation_started.is_set():
                await asyncio.sleep(0)

            control_thread = await asyncio.wait_for(
                backend._run_kv_operation(
                    _KVExecutorPools.CONTROL,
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
            backend._shutdown_kv_executors()

    thread_name = asyncio.run(scenario())
    assert thread_name.startswith("omni-kv-control-independent-control")


def test_run_kv_operation_propagates_request_context_to_worker():
    async def scenario():
        backend = object.__new__(SglangBackend)
        backend._kv_executors = _KVExecutorPools(
            "request-context", mutation_workers=1,
        )
        span_key = SpanKey.for_request(
            RequestKey("session-1", "gc-1"),
            "llm",
            "llm.generate",
            "activation-1",
        )
        timeline_token = set_current_span(span_key)
        function_token = function_tracing.bind_context(
            "function-trace-1", gc_id="gc-1", session_id="session-1",
        )
        try:
            return await backend._run_kv_operation(
                _KVExecutorPools.MUTATION,
                lambda: (
                    get_current_span(),
                    function_tracing.current_metadata(),
                    threading.current_thread().name,
                ),
            )
        finally:
            function_tracing.reset_context(function_token)
            reset_current_span(timeline_token)
            backend._shutdown_kv_executors()

    worker_span, worker_function_trace, thread_name = asyncio.run(scenario())

    assert thread_name.startswith("omni-kv-alloc-request-context")
    assert worker_span == SpanKey(
        "gc-1", "llm", "llm.generate", "activation-1", "", "session-1",
    )
    assert worker_function_trace == {
        "trace_id": "function-trace-1",
        "gc_id": "gc-1",
        "session_id": "session-1",
    }


def test_run_kv_operation_keeps_the_asyncio_loop_responsive():
    async def scenario():
        backend = object.__new__(SglangBackend)
        started = threading.Event()
        release = threading.Event()

        def blocking_kv_call():
            started.set()
            assert release.wait(timeout=2)

        backend._kv_executors = _KVExecutorPools(
            "responsive", mutation_workers=1,
        )
        try:
            task = asyncio.create_task(backend._run_kv_operation(
                _KVExecutorPools.MUTATION, blocking_kv_call,
            ))
            while not started.is_set():
                await asyncio.sleep(0)
            # If the KV call ran on the event-loop thread, execution could not
            # reach this point until the blocking call timed out.
            loop_progressed_before_release = not task.done()
            release.set()
            await asyncio.wait_for(task, timeout=2)
            return loop_progressed_before_release
        finally:
            backend._shutdown_kv_executors()

    assert asyncio.run(scenario())


def test_run_kv_operation_propagates_operation_failure():
    async def scenario():
        backend = object.__new__(SglangBackend)

        def fail():
            raise RuntimeError("kv operation failed")

        backend._kv_executors = None
        await backend._run_kv_operation(_KVExecutorPools.MUTATION, fail)

    with pytest.raises(RuntimeError, match="kv operation failed"):
        asyncio.run(scenario())


def test_run_kv_operation_accepts_asyncio_shared_pool():
    async def scenario():
        backend = object.__new__(SglangBackend)
        backend._kv_executors = None
        return await backend._run_kv_operation(_KVExecutorPools.MUTATION, lambda: 42)

    assert asyncio.run(scenario()) == 42


def test_kv_executor_pool_shutdown_is_idempotent():
    pools = object.__new__(_KVExecutorPools)
    pools._shutdown_lock = threading.Lock()
    alloc = mock.Mock()
    pools._executors = {_KVExecutorPools.MUTATION: alloc}

    pools.shutdown()
    pools.shutdown()

    alloc.shutdown.assert_called_once_with(wait=True, cancel_futures=True)
    assert pools._executors == {}
