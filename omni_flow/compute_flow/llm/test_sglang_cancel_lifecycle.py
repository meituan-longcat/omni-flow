"""Adversarial cancellation tests for the SGLang backend lifecycle.

These tests deliberately stop the blocking MemoryManager worker or the engine
stream at the unsafe hand-off points.  The invariant is intentionally stronger
than merely observing ``abort_request``: a same-session successor must not reach
the engine until every operation owned by its predecessor has actually stopped.
"""

import asyncio
import concurrent.futures
import threading
import unittest
from types import SimpleNamespace

from omni_flow.compute_flow.llm.sglang_backend import (
    SglangBackendException,
    SglangSessionJobData,
    _SglangTerminalUnconfirmed,
)
from omni_flow.compute_flow.llm.sglang_backend_test import (
    FakeEngine,
    FakeMemoryManager,
    _FakeTokenizerManager,
    make_backend,
    make_meta,
    make_output,
)
from omni_flow.control_flow.protocol.ids import RequestKey
from omni_flow.control_flow.support.session_lock import SessionLockManager


_INPUT_PARAMS = {"input_ids": [1], "max_new_tokens": 8}


async def _collect(
    backend, session_id: str, rid: str, input_params=None,
):
    return [
        item
        async for item in backend.generate(
            make_meta(session_id, rid),
            dict(_INPUT_PARAMS if input_params is None else input_params),
        )
    ]


async def _event_loop_turns(count: int = 4) -> None:
    for _ in range(count):
        await asyncio.sleep(0)


async def _wait_thread_event(event: threading.Event, message: str) -> None:
    reached = await asyncio.to_thread(event.wait, 2.0)
    if not reached:
        raise AssertionError(message)


async def _cancel_tasks(*tasks: asyncio.Task) -> None:
    live = [task for task in tasks if task is not None]
    for task in live:
        if not task.done():
            task.cancel()
    if live:
        await asyncio.gather(*live, return_exceptions=True)


class _RidGatedEngine(FakeEngine):
    """Keep ``old-rid`` in the scheduler until a test supplies terminal ACK."""

    def __init__(self, old_output, successor_output):
        super().__init__([])
        self.tokenizer_manager = _FakeTokenizerManager()
        self.old_output = old_output
        self.successor_output = successor_output
        self.old_waiting_for_terminal = asyncio.Event()
        self.old_terminal = asyncio.Event()
        self.successor_started = asyncio.Event()

    async def async_generate(self, *args, **kwargs):
        rid = kwargs["rid"]
        self.calls.append({"rid": rid})

        async def stream():
            if rid == "old-rid":
                yield self.old_output
                self.old_waiting_for_terminal.set()
                await self.old_terminal.wait()
                return
            self.successor_started.set()
            yield self.successor_output

        return stream()


class _BlockingPublishMemoryManager(FakeMemoryManager):
    def __init__(self):
        super().__init__()
        self.publish_entered = threading.Event()
        self.publish_release = threading.Event()
        self.publish_exited = threading.Event()

    def publish_global_params(self, *args, **kwargs):
        # Positional contract: name, session_id, req_id, page_ids, slots, ...
        req_id = args[2]
        if req_id == "old-rid":
            self.publish_entered.set()
            try:
                if not self.publish_release.wait(timeout=5.0):
                    raise TimeoutError("test did not release residual publish")
                return super().publish_global_params(*args, **kwargs)
            finally:
                self.publish_exited.set()
        return super().publish_global_params(*args, **kwargs)


class _BlockingAllocMemoryManager(FakeMemoryManager):
    def __init__(self):
        super().__init__()
        self.alloc_entered = threading.Event()
        self.alloc_release = threading.Event()
        self.alloc_exited = threading.Event()

    def alloc_global_params_by_page_ids(self, *args, **kwargs):
        req_id = kwargs.get("req_id")
        if req_id == "old-rid":
            self.alloc_entered.set()
            try:
                if not self.alloc_release.wait(timeout=5.0):
                    raise TimeoutError("test did not release KV allocation")
                return super().alloc_global_params_by_page_ids(*args, **kwargs)
            finally:
                self.alloc_exited.set()
        return super().alloc_global_params_by_page_ids(*args, **kwargs)


class _BlockingReleaseMemoryManager(FakeMemoryManager):
    def __init__(self):
        super().__init__()
        self.release_entered = threading.Event()
        self.release_allowed = threading.Event()

    def release_tmp_cache(self, req_id, session_id):
        if req_id == "same-rid" and not self.release_allowed.is_set():
            self.release_entered.set()
            if not self.release_allowed.wait(timeout=5.0):
                raise TimeoutError("test did not allow framework MM release")
        return super().release_tmp_cache(req_id, session_id)


class _PartialPublishFailureMemoryManager(FakeMemoryManager):
    """Fail history append after the corresponding KV page was published."""

    def append_to_global_parameters(self, *args, **kwargs):
        req_id = kwargs.get("req_id")
        if req_id is None and len(args) > 2:
            req_id = args[2]
        if req_id == "old-rid":
            self.publish_count_at_failure = len(self.publishes)
            raise RuntimeError("injected history append after KV publish")
        return super().append_to_global_parameters(*args, **kwargs)


class _LifecycleCleanupEngine(FakeEngine):
    """Model a dispatched request whose iterator owns the terminal ACK."""

    def __init__(self, *, wait_for_abort: bool):
        super().__init__([])
        self.tokenizer_manager.rid_to_state = {}
        self.wait_for_abort = wait_for_abort
        self.first_output_observed = asyncio.Event()
        self.abort_observed = asyncio.Event()
        self.terminal_allowed = asyncio.Event()
        if not wait_for_abort:
            self.terminal_allowed.set()

        original_abort = self.tokenizer_manager.abort_request

        def abort_request(rid):
            original_abort(rid)
            self.abort_observed.set()

        self.tokenizer_manager.abort_request = abort_request

    async def async_generate(self, *args, **kwargs):
        rid = kwargs["rid"]
        self.calls.append({"rid": rid})
        state = SimpleNamespace(
            time_stats=SimpleNamespace(
                api_server_dispatch_time=1.0,
                api_server_dispatch_finish_time=1.0,
            ),
            finished=False,
        )

        async def stream():
            self.tokenizer_manager.rid_to_state[rid] = state
            yield make_output(
                [8001], prefill_len=1,
                completion_tokens=1, finish=False,
            )
            self.first_output_observed.set()
            await self.terminal_allowed.wait()
            state.finished = True
            yield make_output(
                [8001], prefill_len=1,
                completion_tokens=1, finish=True,
                prev_completion=1,
            )

        return stream()


class TestSglangCancelLifecycle(unittest.TestCase):
    def test_stop_async_drains_graphs_before_sglang_and_kv_workers(self):
        # Construct SglangBackend without launching model processes.  The
        # ordering assertions model an allocation worker which can exit only
        # after ControlFlowEngine.close() has delivered its cancel hook.
        async def run():
            from omni_flow.compute_flow.llm.sglang_backend import SglangBackend

            order = []
            graph_drained = False
            testcase = self

            class ControlEngine:
                async def close(self):
                    nonlocal graph_drained
                    order.append("control-flow:close")
                    graph_drained = True

            class Engine:
                def shutdown(self):
                    testcase.assertTrue(graph_drained)
                    order.append("sglang:shutdown")

            class Pools:
                def shutdown(self):
                    testcase.assertTrue(graph_drained)
                    order.append("kv-executors:shutdown")

            backend = object.__new__(SglangBackend)
            backend.name = "llm"
            backend._started = True
            backend._status = "running"
            backend._shutdown_flight = None
            backend._engine_lock = threading.Lock()
            backend._engines = {"graph": ControlEngine()}
            backend._active_lock = threading.RLock()
            backend._accepting_graph_work = True
            backend._graph_admissions = 0
            backend._graph_admissions_drained = concurrent.futures.Future()
            backend._graph_admissions_drained.set_result(None)
            backend._request_resource_release_flights = {}
            backend._request_resource_release_executor = None
            backend._batching_managers = {}
            backend._continue_batching_managers = {}
            backend.engine = Engine()
            backend._kv_executors = Pools()
            backend._stop_discovery = lambda: order.append("discovery:stop")
            backend._stop_infrastructure = (
                lambda: order.append("infrastructure:stop")
            )

            await backend.stop_async()

            self.assertEqual(order, [
                "discovery:stop",
                "control-flow:close",
                "sglang:shutdown",
                "kv-executors:shutdown",
                "infrastructure:stop",
            ])

        asyncio.run(run())

    def test_stop_async_releases_backend_created_before_role_start(self):
        # SGLang engine/process and KV thread pools are initialized before the
        # generic Role.start() flag flips.  Startup-error cleanup commonly runs
        # through an async supervisor, so stop_async must not inherit Role's
        # early return and leak these partially constructed resources.
        async def run():
            from omni_flow.compute_flow.llm.sglang_backend import SglangBackend

            order = []

            class Engine:
                def shutdown(self):
                    order.append("sglang:shutdown")

            class Pools:
                def shutdown(self):
                    order.append("kv-executors:shutdown")

            backend = object.__new__(SglangBackend)
            backend._started = False
            backend.engine = Engine()
            backend._kv_executors = Pools()

            await backend.stop_async()

            self.assertEqual(order, [
                "sglang:shutdown",
                "kv-executors:shutdown",
            ])

        asyncio.run(run())
    @staticmethod
    def _make_cleanup_backend(engine):
        backend = make_backend(
            FakeMemoryManager(), engine, has_history=False, has_kv=False,
        )
        backend._defer_generate_admission_until_tmp_release = True
        backend._active_lock = threading.RLock()
        return backend

    def test_normal_terminal_exhaustion_releases_all_request_resources(self):
        async def scenario():
            engine = _LifecycleCleanupEngine(wait_for_abort=False)
            backend = self._make_cleanup_backend(engine)
            request = RequestKey("normal-session", "normal-rid")

            result = await asyncio.wait_for(
                _collect(backend, request.session_id, request.gc_id),
                timeout=1.0,
            )
            self.assertTrue(result[-1]["finish"])

            # Iterator exhaustion has handed scheduler ownership back and
            # removed the captured terminal ReqState.  Framework-owned MM
            # references intentionally remain until its idle callback runs.
            self.assertNotIn(
                request.gc_id, engine.tokenizer_manager.rid_to_state,
            )
            lock, leases = backend._generate_lease_registry()
            with lock:
                lease = leases[request.session_id]
                self.assertTrue(lease.backend_done)
                self.assertFalse(lease.framework_resources_released)
            self.assertEqual(backend.memory_manager.release_calls, [])

            await asyncio.to_thread(backend._release_idle_request_resources, request)

            self.assertEqual(backend.memory_manager.release_calls, [{
                "req_id": request.gc_id,
                "session_id": request.session_id,
            }])
            with lock:
                self.assertNotIn(request.session_id, leases)

        asyncio.run(scenario())

    def test_abort_waits_for_terminal_then_releases_all_request_resources(self):
        async def scenario():
            engine = _LifecycleCleanupEngine(wait_for_abort=True)
            backend = self._make_cleanup_backend(engine)
            request = RequestKey("abort-session", "abort-rid")
            generate_task = asyncio.create_task(
                _collect(backend, request.session_id, request.gc_id)
            )
            release_task = None
            try:
                await asyncio.wait_for(
                    engine.first_output_observed.wait(), timeout=1.0,
                )
                backend.cancel_generate(request.session_id, request.gc_id)
                await asyncio.wait_for(
                    engine.abort_observed.wait(), timeout=1.0,
                )
                generate_task.cancel()
                release_task = asyncio.create_task(asyncio.to_thread(
                    backend._release_idle_request_resources, request,
                ))
                await asyncio.sleep(0.05)

                # An abort request is only a command.  Until SGLang emits its
                # terminal callback and exhausts the iterator, every owner is
                # retained and framework cleanup remains blocked.
                self.assertFalse(release_task.done())
                self.assertEqual(backend.memory_manager.release_calls, [])
                self.assertIn(
                    request.gc_id, engine.tokenizer_manager.rid_to_state,
                )
                lock, leases = backend._generate_lease_registry()
                with lock:
                    self.assertIn(request.session_id, leases)
                    self.assertFalse(leases[request.session_id].backend_done)

                engine.terminal_allowed.set()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(generate_task, timeout=1.0)
                await asyncio.wait_for(release_task, timeout=1.0)

                self.assertNotIn(
                    request.gc_id, engine.tokenizer_manager.rid_to_state,
                )
                self.assertEqual(backend.memory_manager.release_calls, [{
                    "req_id": request.gc_id,
                    "session_id": request.session_id,
                }])
                with lock:
                    self.assertNotIn(request.session_id, leases)
            finally:
                engine.terminal_allowed.set()
                await _cancel_tasks(generate_task, release_task)

        asyncio.run(scenario())

    def test_same_gc_rollover_waits_while_framework_release_is_in_progress(self):
        async def scenario():
            mm = _BlockingReleaseMemoryManager()
            engine = FakeEngine([
                make_output(
                    [9001], prefill_len=1,
                    completion_tokens=1, finish=True,
                )
            ])
            backend = make_backend(
                mm, engine, has_history=False, has_kv=False,
            )
            backend._defer_generate_admission_until_tmp_release = True
            backend._active_lock = threading.RLock()

            await asyncio.wait_for(
                _collect(backend, "same-session", "same-rid"), timeout=1.0,
            )
            release_task = asyncio.create_task(asyncio.to_thread(
                backend._release_idle_request_resources,
                RequestKey("same-session", "same-rid"),
            ))
            successor_task = None
            try:
                await _wait_thread_event(
                    mm.release_entered, "framework release did not start",
                )
                successor_task = asyncio.create_task(
                    _collect(backend, "same-session", "same-rid")
                )
                await _event_loop_turns()

                # Once actual MM reclamation starts, same-rid rollover must no
                # longer use backend_done alone: it could otherwise allocate new
                # refs under the RequestKey being freed by this worker.
                self.assertFalse(successor_task.done())
                self.assertEqual(len(engine.calls), 1)

                mm.release_allowed.set()
                await asyncio.wait_for(release_task, timeout=1.0)
                result = await asyncio.wait_for(successor_task, timeout=1.0)
                self.assertTrue(result[-1]["finish"])
                self.assertEqual(len(engine.calls), 2)
            finally:
                mm.release_allowed.set()
                backend._mark_generate_framework_resources_released(
                    "same-session", "same-rid"
                )
                await _cancel_tasks(release_task, successor_task)

        asyncio.run(scenario())

    def test_framework_release_waits_for_backend_drain_signal(self):
        async def scenario():
            mm = FakeMemoryManager()
            engine = _RidGatedEngine(
                make_output(
                    [8001], prefill_len=1,
                    completion_tokens=1, finish=False,
                ),
                make_output(
                    [9001], prefill_len=1,
                    completion_tokens=1, finish=True,
                ),
            )
            backend = make_backend(
                mm, engine, has_history=False, has_kv=False,
            )
            backend._defer_generate_admission_until_tmp_release = True
            backend._active_lock = threading.RLock()

            old_task = asyncio.create_task(
                _collect(backend, "same-session", "old-rid")
            )
            release_task = None
            try:
                await asyncio.wait_for(
                    engine.old_waiting_for_terminal.wait(), timeout=1.0,
                )
                release_task = asyncio.create_task(
                    backend._release_idle_request_resources_async(
                        RequestKey("same-session", "old-rid")
                    )
                )
                await asyncio.sleep(0.05)

                # This deliberately models a future control-flow wrapper that
                # releases activity too early.  The async framework hook
                # must still not return the request's MM refs before backend
                # terminal/drain cleanup is complete.
                self.assertFalse(release_task.done())
                self.assertEqual(mm.release_calls, [])

                engine.old_terminal.set()
                await asyncio.wait_for(old_task, timeout=1.0)
                await asyncio.wait_for(release_task, timeout=1.0)
                self.assertEqual(mm.release_calls, [{
                    "req_id": "old-rid", "session_id": "same-session",
                }])
            finally:
                engine.old_terminal.set()
                await _cancel_tasks(old_task, release_task)

        asyncio.run(scenario())

    def test_same_gc_waiter_queued_before_backend_done_rolls_lease(self):
        async def scenario():
            output = make_output(
                [9001], prefill_len=1, completion_tokens=1, finish=True
            )

            class SameGcQueuedEngine(FakeEngine):
                def __init__(self):
                    super().__init__([])
                    self.first_started = asyncio.Event()
                    self.finish_first = asyncio.Event()

                async def async_generate(self, *args, **kwargs):
                    rid = kwargs["rid"]
                    call_index = len(self.calls)
                    self.calls.append({"rid": rid})

                    async def stream():
                        if call_index == 0:
                            self.first_started.set()
                            await self.finish_first.wait()
                        yield output

                    return stream()

            backend = make_backend(
                FakeMemoryManager(), SameGcQueuedEngine(),
                has_history=False, has_kv=False,
            )
            backend._defer_generate_admission_until_tmp_release = True
            backend._active_lock = threading.RLock()
            first_task = asyncio.create_task(
                _collect(backend, "same-session", "same-rid")
            )
            second_task = None
            try:
                await asyncio.wait_for(
                    backend.engine.first_started.wait(), timeout=1.0
                )
                second_task = asyncio.create_task(
                    _collect(backend, "same-session", "same-rid")
                )
                await _event_loop_turns()
                self.assertFalse(second_task.done())
                self.assertEqual(len(backend.engine.calls), 1)

                # The waiter was already asleep before backend_done.  Its
                # dedicated signal must wake it and allow same-GC rollover
                # without waiting for graph-global idle resource release.
                backend.engine.finish_first.set()
                first_result, second_result = await asyncio.wait_for(
                    asyncio.gather(first_task, second_task), timeout=1.0
                )
                self.assertTrue(first_result[-1]["finish"])
                self.assertTrue(second_result[-1]["finish"])
                self.assertEqual(
                    [call["rid"] for call in backend.engine.calls],
                    ["same-rid", "same-rid"],
                )
            finally:
                backend.engine.finish_first.set()
                backend._mark_generate_framework_resources_released(
                    "same-session", "same-rid"
                )
                await _cancel_tasks(first_task, second_task)

        asyncio.run(scenario())

    def test_cancelled_same_gc_waiter_never_reenters_backend(self):
        async def scenario():
            output = make_output(
                [9001], prefill_len=1, completion_tokens=1, finish=True
            )

            class QueuedEngine(FakeEngine):
                def __init__(self):
                    super().__init__([])
                    self.first_started = asyncio.Event()
                    self.finish_first = asyncio.Event()

                async def async_generate(self, *args, **kwargs):
                    self.calls.append({"rid": kwargs["rid"]})

                    async def stream():
                        self.first_started.set()
                        await self.finish_first.wait()
                        yield output

                    return stream()

            backend = make_backend(
                FakeMemoryManager(), QueuedEngine(),
                has_history=False, has_kv=False,
            )
            backend._defer_generate_admission_until_tmp_release = True
            backend._active_lock = threading.RLock()
            second_admission = asyncio.Event()
            admission_calls = 0
            acquire = backend._acquire_generate_slot
            admitted = backend._generate_admitted
            admitted_calls = 0

            async def tracked_acquire(session_id, rid):
                nonlocal admission_calls
                admission_calls += 1
                if admission_calls == 2:
                    second_admission.set()
                return await acquire(session_id, rid)

            async def tracked_admitted(meta, input_params, lease):
                nonlocal admitted_calls
                admitted_calls += 1
                async for item in admitted(meta, input_params, lease):
                    yield item

            backend._acquire_generate_slot = tracked_acquire
            backend._generate_admitted = tracked_admitted
            request = RequestKey("same-session", "same-rid")
            first_task = asyncio.create_task(
                _collect(backend, request.session_id, request.gc_id)
            )
            second_task = None
            try:
                await asyncio.wait_for(
                    backend.engine.first_started.wait(), timeout=1.0
                )
                second_task = asyncio.create_task(
                    _collect(backend, request.session_id, request.gc_id)
                )
                await asyncio.wait_for(second_admission.wait(), timeout=1.0)
                self.assertEqual(len(backend.engine.calls), 1)

                # This is the ordering guaranteed by RoleImpl.
                backend._activation_cancel_probe.mark_cancelled(request)
                backend.cancel_generate(request.session_id, request.gc_id)
                first_task.cancel()
                backend.engine.finish_first.set()

                with self.assertRaises(asyncio.CancelledError):
                    await first_task
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(second_task, timeout=1.0)
                self.assertEqual(len(backend.engine.calls), 1)
                self.assertEqual(admitted_calls, 1)
            finally:
                backend.engine.finish_first.set()
                backend._mark_generate_framework_resources_released(
                    request.session_id, request.gc_id
                )
                await _cancel_tasks(first_task, second_task)

            lock, leases = backend._generate_lease_registry()
            with lock:
                self.assertNotIn(request.session_id, leases)

        asyncio.run(scenario())

    def test_successor_waits_for_framework_resource_release(self):
        async def scenario():
            output = make_output(
                [9001], prefill_len=1, completion_tokens=1, finish=True
            )
            engine = FakeEngine([output])
            backend = make_backend(
                FakeMemoryManager(), engine, has_history=False, has_kv=False
            )
            backend._defer_generate_admission_until_tmp_release = True
            backend._active_lock = threading.RLock()

            old_task = asyncio.create_task(
                _collect(backend, "same-session", "old-rid")
            )
            successor_task = None
            try:
                old_result = await asyncio.wait_for(old_task, timeout=1.0)
                self.assertTrue(old_result[-1]["finish"])

                # A second activation belonging to the same GraphCallContext
                # (same rid) must be allowed to roll the completed backend
                # lease; otherwise its own activity would prevent the
                # graph-global idle callback and deadlock against that callback.
                same_gc_result = await asyncio.wait_for(
                    _collect(backend, "same-session", "old-rid"), timeout=1.0
                )
                self.assertTrue(same_gc_result[-1]["finish"])

                successor_task = asyncio.create_task(
                    _collect(backend, "same-session", "new-rid")
                )
                await _event_loop_turns()
                self.assertFalse(successor_task.done())
                self.assertEqual(
                    [call["rid"] for call in engine.calls],
                    ["old-rid", "old-rid"],
                )

                # Backend scheduler/MM cleanup has completed, but the graph
                # runtime still owns request-scoped AllocationInfo refs.  Only
                # its successful release_tmp_cache callback opens admission.
                backend._release_idle_request_resources(
                    RequestKey("same-session", "old-rid")
                )
                self.assertEqual(
                    backend.memory_manager.release_calls[-1],
                    {"req_id": "old-rid", "session_id": "same-session"},
                )
                successor_result = await asyncio.wait_for(
                    successor_task, timeout=1.0
                )
                self.assertTrue(successor_result[-1]["finish"])
                self.assertEqual(
                    [call["rid"] for call in engine.calls],
                    ["old-rid", "old-rid", "new-rid"],
                )
            finally:
                backend._mark_generate_framework_resources_released(
                    "same-session", "old-rid"
                )
                backend._mark_generate_framework_resources_released(
                    "same-session", "new-rid"
                )
                await _cancel_tasks(old_task, successor_task)

        asyncio.run(scenario())

    def test_predispatch_cancel_closes_local_owner_without_waiting_for_dispatch(self):
        async def scenario():
            successor_output = make_output(
                [9001], prefill_len=1, completion_tokens=1, finish=True
            )

            class DispatchAwareTokenizerManager(_FakeTokenizerManager):
                def __init__(self):
                    super().__init__()
                    self.rid_to_state = {}
                    self.abort_queue = asyncio.Queue()

                def abort_request(self, rid):
                    super().abort_request(rid)
                    self.abort_queue.put_nowait(rid)

            class DispatchGatedEngine(FakeEngine):
                def __init__(self):
                    super().__init__([])
                    self.tokenizer_manager = DispatchAwareTokenizerManager()
                    self.state = SimpleNamespace(
                        time_stats=SimpleNamespace(
                            api_server_dispatch_time=0.0,
                            api_server_dispatch_finish_time=0.0
                        ),
                        finished=False,
                    )
                    self.state_registered = asyncio.Event()
                    self.dispatch_allowed = asyncio.Event()
                    self.dispatch_reached = asyncio.Event()
                    self.successor_started = asyncio.Event()

                async def async_generate(self, *args, **kwargs):
                    rid = kwargs["rid"]
                    self.calls.append({"rid": rid})

                    async def stream():
                        if rid == "old-rid":
                            # TokenizerManager creates ReqState before pause /
                            # tokenization/model-lock and scheduler dispatch.
                            self.tokenizer_manager.rid_to_state[rid] = self.state
                            self.state_registered.set()
                            await self.dispatch_allowed.wait()
                            self.dispatch_reached.set()
                            return
                            yield  # pragma: no cover - makes this an async generator
                        self.successor_started.set()
                        yield successor_output

                    return stream()

            engine = DispatchGatedEngine()
            backend = make_backend(
                FakeMemoryManager(), engine, has_history=False, has_kv=False
            )
            old_task = asyncio.create_task(
                _collect(backend, "same-session", "old-rid")
            )
            successor_task = None
            try:
                await asyncio.wait_for(engine.state_registered.wait(), timeout=1.0)
                # Let the pump publish request_started and let generate capture
                # this exact ReqState while its dispatch timestamp is still zero.
                await _event_loop_turns()

                backend.cancel_generate("same-session", "old-rid")
                first_abort = await asyncio.wait_for(
                    engine.tokenizer_manager.abort_queue.get(), timeout=1.0
                )
                self.assertEqual(first_abort, "old-rid")
                old_task.cancel()
                successor_task = asyncio.create_task(
                    _collect(backend, "same-session", "new-rid")
                )

                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(old_task, timeout=1.0)
                self.assertNotIn(
                    "old-rid", engine.tokenizer_manager.rid_to_state
                )
                self.assertFalse(engine.dispatch_reached.is_set())
                self.assertEqual(
                    engine.tokenizer_manager.aborted, ["old-rid"]
                )
                successor_result = await asyncio.wait_for(
                    successor_task, timeout=1.0
                )
                self.assertTrue(successor_result[-1]["finish"])
            finally:
                engine.dispatch_allowed.set()
                await _cancel_tasks(old_task, successor_task)

        asyncio.run(scenario())

    def test_predispatch_validation_error_does_not_wait_for_terminal(self):
        async def scenario():
            output = make_output(
                [9001], prefill_len=1, completion_tokens=1, finish=True
            )

            class PredispatchErrorEngine(FakeEngine):
                def __init__(self):
                    super().__init__([])
                    self.tokenizer_manager.rid_to_state = {}

                async def async_generate(self, *args, **kwargs):
                    rid = kwargs["rid"]
                    self.calls.append({"rid": rid})

                    async def stream():
                        if rid == "old-rid":
                            self.tokenizer_manager.rid_to_state[rid] = (
                                SimpleNamespace(
                                    time_stats=SimpleNamespace(
                                        api_server_dispatch_time=0.0,
                                        api_server_dispatch_finish_time=0.0,
                                    ),
                                    finished=False,
                                )
                            )
                            raise ValueError("validation failed before dispatch")
                            yield  # pragma: no cover
                        yield output

                    return stream()

            engine = PredispatchErrorEngine()
            backend = make_backend(
                FakeMemoryManager(), engine, has_history=False, has_kv=False
            )

            with self.assertRaises(SglangBackendException) as caught:
                await asyncio.wait_for(
                    _collect(backend, "same-session", "old-rid"), timeout=1.0
                )
            self.assertIn(
                "validation failed before dispatch",
                caught.exception.data["__backend_msg"],
            )
            self.assertNotIn(
                "old-rid", engine.tokenizer_manager.rid_to_state
            )

            result = await asyncio.wait_for(
                _collect(backend, "same-session", "new-rid"), timeout=1.0
            )
            self.assertTrue(result[-1]["finish"])
            self.assertEqual(
                [call["rid"] for call in engine.calls],
                ["old-rid", "new-rid"],
            )

        asyncio.run(scenario())

    def test_lightweight_iterator_exhaustion_never_calls_get_loads(self):
        async def scenario():
            successor_output = make_output(
                [9001], prefill_len=1, completion_tokens=1, finish=True
            )

            class NoLoadProbeTokenizerManager(_FakeTokenizerManager):
                def __init__(self):
                    super().__init__()
                    self.load_calls = 0

                async def get_loads(self, include=None):
                    self.load_calls += 1
                    raise AssertionError("iterator drain must not probe get_loads")

            class ExhaustedEngine(FakeEngine):
                def __init__(self):
                    super().__init__([])
                    self.tokenizer_manager = NoLoadProbeTokenizerManager()
                    self.iterator_exhausted = asyncio.Event()
                    self.successor_started = asyncio.Event()

                async def async_generate(self, *args, **kwargs):
                    rid = kwargs["rid"]
                    self.calls.append({"rid": rid})

                    async def stream():
                        if rid == "old-rid":
                            self.iterator_exhausted.set()
                            return
                            yield  # pragma: no cover - makes this an async generator
                        self.successor_started.set()
                        yield successor_output

                    return stream()

            engine = ExhaustedEngine()
            backend = make_backend(
                FakeMemoryManager(), engine, has_history=False, has_kv=False
            )
            old_task = asyncio.create_task(
                _collect(backend, "same-session", "old-rid")
            )
            successor_task = None
            try:
                self.assertEqual(
                    await asyncio.wait_for(old_task, timeout=1.0), []
                )
                self.assertTrue(engine.iterator_exhausted.is_set())

                successor_task = asyncio.create_task(
                    _collect(backend, "same-session", "new-rid")
                )
                successor_result = await asyncio.wait_for(
                    successor_task, timeout=1.0
                )
                self.assertTrue(successor_result[-1]["finish"])
                self.assertTrue(engine.successor_started.is_set())
                self.assertEqual(engine.tokenizer_manager.load_calls, 0)
            finally:
                await _cancel_tasks(old_task, successor_task)

        asyncio.run(scenario())

    def test_second_cancel_cannot_interrupt_blocked_residual_cleanup(self):
        async def scenario():
            mm = _BlockingPublishMemoryManager()
            engine = _RidGatedEngine(
                make_output(
                    [8001, 8002], prefill_len=1,
                    completion_tokens=2, finish=False,
                ),
                make_output(
                    [9001], prefill_len=1,
                    completion_tokens=1, finish=True,
                ),
            )
            backend = make_backend(mm, engine, has_history=False, has_kv=True)
            old_task = asyncio.create_task(
                _collect(backend, "same-session", "old-rid")
            )
            successor_task = None
            try:
                await asyncio.wait_for(
                    engine.old_waiting_for_terminal.wait(), timeout=1.0
                )
                backend.cancel_generate("same-session", "old-rid")
                old_task.cancel()

                # The first cancellation is deferred while the stream drains.
                # Once terminal arrives, cleanup enters a blocking MM worker.
                engine.old_terminal.set()
                await _wait_thread_event(
                    mm.publish_entered, "residual publish was never started"
                )
                self.assertFalse(mm.publish_exited.is_set())

                # A repeated cancellation must be deferred too.  Cancelling the
                # asyncio Future does not stop the executor thread underneath it.
                old_task.cancel()
                await _event_loop_turns()
                successor_task = asyncio.create_task(
                    _collect(backend, "same-session", "new-rid")
                )
                await _event_loop_turns()

                self.assertFalse(
                    old_task.done(),
                    "generate exited while residual publish worker was still running",
                )
                self.assertFalse(successor_task.done())
                self.assertEqual([call["rid"] for call in engine.calls], ["old-rid"])
                with backend.get_session_lock(
                    "same-session", "generate", SglangSessionJobData
                ) as state:
                    self.assertEqual(state.active_generate_rid, "old-rid")

                mm.publish_release.set()
                with self.assertRaises(asyncio.CancelledError):
                    await old_task
                result = await asyncio.wait_for(successor_task, timeout=1.0)
                self.assertTrue(result[-1]["finish"])
                self.assertTrue(mm.publish_exited.is_set())
            finally:
                engine.old_terminal.set()
                mm.publish_release.set()
                await _cancel_tasks(old_task, successor_task)

        asyncio.run(scenario())

    def test_cancel_during_blocked_alloc_keeps_activation_and_fence_alive(self):
        async def scenario():
            mm = _BlockingAllocMemoryManager()
            engine = FakeEngine([
                make_output(
                    [9001], prefill_len=1,
                    completion_tokens=1, finish=True,
                )
            ])
            backend = make_backend(mm, engine, has_history=False, has_kv=True)
            old_task = asyncio.create_task(
                _collect(backend, "same-session", "old-rid")
            )
            successor_task = None
            try:
                await _wait_thread_event(
                    mm.alloc_entered, "KV allocation worker was never started"
                )
                old_task.cancel()
                await _event_loop_turns()
                successor_task = asyncio.create_task(
                    _collect(backend, "same-session", "new-rid")
                )
                await _event_loop_turns()

                self.assertFalse(mm.alloc_exited.is_set())
                self.assertFalse(
                    old_task.done(),
                    "generate exited while KV allocation worker was still running",
                )
                self.assertFalse(successor_task.done())
                self.assertEqual(engine.calls, [])
                with backend.get_session_lock(
                    "same-session", "generate", SglangSessionJobData
                ) as state:
                    self.assertEqual(state.active_generate_rid, "old-rid")

                mm.alloc_release.set()
                with self.assertRaises(asyncio.CancelledError):
                    await old_task
                result = await asyncio.wait_for(successor_task, timeout=1.0)
                self.assertTrue(result[-1]["finish"])
                self.assertTrue(mm.alloc_exited.is_set())
            finally:
                mm.alloc_release.set()
                await _cancel_tasks(old_task, successor_task)

        asyncio.run(scenario())

    def test_iterator_error_without_terminal_ack_does_not_open_fence(self):
        async def scenario():
            first_output = make_output(
                [8001], prefill_len=1, completion_tokens=1, finish=False
            )
            successor_output = make_output(
                [9001], prefill_len=1, completion_tokens=1, finish=True
            )

            class ErrorEngine(FakeEngine):
                def __init__(self):
                    super().__init__([])
                    self.iterator_failed = asyncio.Event()
                    self.successor_started = asyncio.Event()

                async def async_generate(self, *args, **kwargs):
                    rid = kwargs["rid"]
                    self.calls.append({"rid": rid})

                    async def stream():
                        if rid == "old-rid":
                            yield first_output
                            self.iterator_failed.set()
                            raise OSError("transport failed before terminal ACK")
                        self.successor_started.set()
                        yield successor_output

                    return stream()

            mm = FakeMemoryManager()
            engine = ErrorEngine()
            backend = make_backend(mm, engine, has_history=False, has_kv=False)
            old_task = asyncio.create_task(
                _collect(backend, "same-session", "old-rid")
            )
            successor_task = None
            try:
                await asyncio.wait_for(engine.iterator_failed.wait(), timeout=1.0)
                await _event_loop_turns()
                successor_task = asyncio.create_task(
                    _collect(backend, "same-session", "new-rid")
                )

                try:
                    await asyncio.wait_for(
                        engine.successor_started.wait(), timeout=0.1
                    )
                except asyncio.TimeoutError:
                    pass
                else:
                    self.fail(
                        "iterator transport error was treated as scheduler terminal ACK"
                    )
                self.assertEqual([call["rid"] for call in engine.calls], ["old-rid"])
            finally:
                await _cancel_tasks(old_task, successor_task)
                # A fail-closed/poisoned admission lease is expected here.  Open
                # it only as test teardown so no pending cross-loop Future leaks.
                backend._release_generate_slot("same-session", "old-rid")

        asyncio.run(scenario())

    def test_dispatch_window_error_quarantines_framework_resources(self):
        async def scenario():
            class DispatchWindowErrorEngine(FakeEngine):
                def __init__(self):
                    super().__init__([])
                    self.tokenizer_manager.rid_to_state = {}

                async def async_generate(self, *args, **kwargs):
                    rid = kwargs["rid"]
                    self.calls.append({"rid": rid})

                    async def stream():
                        self.tokenizer_manager.rid_to_state[rid] = (
                            SimpleNamespace(
                                time_stats=SimpleNamespace(
                                    api_server_dispatch_time=1.0,
                                    api_server_dispatch_finish_time=0.0,
                                ),
                                finished=False,
                            )
                        )
                        raise OSError("send may have succeeded")
                        yield  # pragma: no cover

                    return stream()

            mm = FakeMemoryManager()
            engine = DispatchWindowErrorEngine()
            backend = make_backend(
                mm, engine, has_history=False, has_kv=False
            )
            backend._defer_generate_admission_until_tmp_release = True
            backend._active_lock = threading.RLock()
            successor_task = None
            try:
                with self.assertRaises(SglangBackendException):
                    await asyncio.wait_for(
                        _collect(backend, "same-session", "old-rid"),
                        timeout=1.0,
                    )

                successor_task = asyncio.create_task(
                    _collect(backend, "same-session", "new-rid")
                )
                await _event_loop_turns()
                self.assertFalse(successor_task.done())

                backend._release_idle_request_resources(
                    RequestKey("same-session", "old-rid")
                )
                self.assertEqual(mm.release_calls, [])
                self.assertFalse(successor_task.done())
            finally:
                await _cancel_tasks(successor_task)
                # Test-only recovery; production keeps this lease and its MM
                # allocations quarantined until the actor is restarted.
                backend._release_generate_slot("same-session", "old-rid")

        asyncio.run(scenario())

    def test_partial_kv_history_publish_poisons_local_session(self):
        async def scenario():
            mm = _PartialPublishFailureMemoryManager(page_size=1)
            mm.seed_history("same-session", [1], input_ids=[1])
            engine = FakeEngine([
                make_output(
                    [9001, 9002], prefill_len=1,
                    completion_tokens=2, finish=True,
                )
            ])
            backend = make_backend(mm, engine, has_history=True, has_kv=True)
            backend.server_args.page_size = 1
            backend._defer_generate_admission_until_tmp_release = True
            backend._active_lock = threading.RLock()
            successor_task = None
            try:
                with self.assertRaises(SglangBackendException) as caught:
                    await asyncio.wait_for(
                        _collect(
                            backend, "same-session", "old-rid",
                            {**_INPUT_PARAMS, "prefill_len": 1},
                        ),
                        timeout=1.0,
                    )

                # KV was visible before the non-transactional history append
                # failed. Retrying could duplicate or skip publication state.
                self.assertGreater(mm.publish_count_at_failure, 0)
                self.assertEqual(
                    len(mm.publishes), mm.publish_count_at_failure,
                    repr(caught.exception.data),
                )
                successor_task = asyncio.create_task(
                    _collect(backend, "same-session", "new-rid")
                )
                await _event_loop_turns()
                self.assertFalse(successor_task.done())

                backend._release_idle_request_resources(
                    RequestKey("same-session", "old-rid")
                )
                self.assertEqual(mm.release_calls, [])
                self.assertFalse(successor_task.done())
            finally:
                await _cancel_tasks(successor_task)
                # Test-only recovery. Production keeps the poisoned lease and
                # its allocations quarantined until the actor is restarted.
                backend._release_generate_slot("same-session", "old-rid")

        asyncio.run(scenario())

    def test_session_cleaner_does_not_evict_active_generate_lease(self):
        async def scenario():
            engine = _RidGatedEngine(
                make_output(
                    [8001], prefill_len=1,
                    completion_tokens=1, finish=False,
                ),
                make_output(
                    [9001], prefill_len=1,
                    completion_tokens=1, finish=True,
                ),
            )
            backend = make_backend(
                FakeMemoryManager(), engine, has_history=False, has_kv=False
            )
            old_task = asyncio.create_task(
                _collect(backend, "same-session", "old-rid")
            )
            successor_task = None
            try:
                await asyncio.wait_for(
                    engine.old_waiting_for_terminal.wait(), timeout=1.0
                )
                key = ("session", "same-session", "generate")
                backend.session_job_last_access[key] = 0.0
                backend.session_job_clear_period_sec = 0

                class OneSweepStopEvent:
                    stopped = False

                    def is_set(self):
                        return self.stopped

                    def wait(self, timeout=None):
                        self.stopped = True
                        return False

                backend.session_job_cleaner_stop_event = OneSweepStopEvent()
                # Run exactly one production cleaner sweep without a real-time
                # sleep.  The per-session RLock is currently free, but the data
                # owns a live generation lease and therefore is not idle.
                SessionLockManager._session_job_cleaner_loop(backend)

                successor_task = asyncio.create_task(
                    _collect(backend, "same-session", "new-rid")
                )
                # Reaching async_generate may require a shared-executor turn
                # even on the no-KV path, so zero-sleeps alone can hide an
                # already-evicted fence.  Give the illegal successor a bounded
                # opportunity to identify itself.
                try:
                    await asyncio.wait_for(
                        engine.successor_started.wait(), timeout=0.1
                    )
                except asyncio.TimeoutError:
                    pass
                else:
                    self.fail("session cleaner evicted a live generate lease")
                self.assertFalse(successor_task.done())
                self.assertEqual([call["rid"] for call in engine.calls], ["old-rid"])

                engine.old_terminal.set()
                await asyncio.wait_for(old_task, timeout=1.0)
                result = await asyncio.wait_for(successor_task, timeout=1.0)
                self.assertTrue(result[-1]["finish"])
            finally:
                engine.old_terminal.set()
                await _cancel_tasks(old_task, successor_task)

        asyncio.run(scenario())


if __name__ == "__main__":
    unittest.main()
