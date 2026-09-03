"""Contracts for complete-page preload and its end-to-end wait budget.

These tests deliberately exercise :class:`GlobalParamsPoolMixin` methods with
small fakes.  They keep the contract independent from CUDA/Ray while still
pinning the arguments at both boundaries of the real call chain:

``wait_kv_pages_ready -> get_global_params -> SlotsManager.match_or_alloc``.
"""

from contextlib import contextmanager
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

from omni_flow.data_flow.global_params_memory_pool import memory_pool
from omni_flow.data_flow.global_params_memory_pool.memory_pool import (
    GlobalParamsPoolMixin,
)
from omni_flow.data_flow.global_params_memory_pool.slots_manager import (
    PartialResidencyError,
)
from omni_flow.data_flow.global_params_memory_pool.transfer_scheduler import (
    TransferReason,
)


class _Clock:
    """Deterministic wall/monotonic clock for deadline contracts."""

    def __init__(self, now=100.0):
        self.now = float(now)

    def monotonic(self):
        return self.now

    # Kept so a regression back to wall-clock time still exercises the budget
    # assertions instead of failing for an incidental fake-clock attribute.
    def time(self):
        return self.now

    def advance(self, seconds):
        self.now += float(seconds)


class _SlotsStub:
    page_size = 16

    def __init__(self):
        self.storages = [object()]
        self.freed = []

    @contextmanager
    def lease(self, req_id):
        yield

    def free_page_ids(self, page_ids, req_id):
        self.freed.append((list(page_ids), req_id))


class TestPreloadDeadlineContract(unittest.TestCase):
    def test_preload_admission_reserves_capacity_for_demand_join(self):
        """Queued preloads cannot consume the last demand admission permit."""

        preload_entered = threading.Event()
        release_preload = threading.Event()
        demand_entered = threading.Event()

        def implementation(**kwargs):
            if kwargs["transfer_reason"] is TransferReason.PRELOAD:
                preload_entered.set()
                self.assertTrue(release_preload.wait(timeout=2))
            else:
                demand_entered.set()
            return {}

        pool = SimpleNamespace(
            _get_global_params_semaphore=threading.Semaphore(2),
            # At most one of the two global permits may be held by preload.
            _preload_global_params_semaphore=threading.Semaphore(1),
            _get_global_params_impl=implementation,
        )
        calls = dict(
            role_name="role",
            instance_id="instance",
            name="kv",
            sub_names_list=None,
            page_ids=[1],
            last_page_need_copy=False,
            blocking=True,
            timeout=1.0,
        )

        preload = threading.Thread(
            target=GlobalParamsPoolMixin.get_global_params,
            args=(pool,),
            kwargs={
                **calls,
                "req_id": "preload",
                "transfer_reason": TransferReason.PRELOAD,
            },
        )
        preload.start()
        self.assertTrue(preload_entered.wait(timeout=1))
        try:
            result = GlobalParamsPoolMixin.get_global_params(
                pool,
                **calls,
                req_id="demand",
                transfer_reason=TransferReason.DEMAND,
            )
            self.assertEqual(result, {})
            self.assertTrue(demand_entered.is_set())
        finally:
            release_preload.set()
            preload.join(timeout=2)
        self.assertFalse(preload.is_alive())

    def test_readiness_requires_complete_stable_schema_residency(self):
        """A canonical mapping alone must not make a partial page ready."""

        ref = SimpleNamespace(
            page_id=7,
            loading_task_ids=set(),
            offloading_task_ids=set(),
        )
        storage = SimpleNamespace(
            _lock=threading.Lock(),
            _layout_schema_epoch=3,
            group_layout_id="layout-v3",
            page_id_to_slot={7: 1},
            slot_refs={1: ref},
            slot_valid_locations={1: {0}},
            free_slots=[],
            page_id_is_none_slots={},
            snapshot_layout_schema=lambda: SimpleNamespace(
                epoch=3,
                group_layout_id="layout-v3",
                valid_locations=frozenset({0, 1}),
            ),
        )

        resident = GlobalParamsPoolMixin._is_page_resident
        self.assertFalse(resident(storage, 7))  # missing TP/PD location 1
        storage.slot_valid_locations[1] = {0, 1}
        self.assertTrue(resident(storage, 7))

        # Uploading is a read-only provider lease; canonical bytes remain ready
        # for local readers and other single-flight joiners.
        ref.uploading_task_ids = {"remote-reader"}
        self.assertTrue(resident(storage, 7))
        ref.uploading_task_ids.clear()

        ref.loading_task_ids.add("in-flight-upload")
        self.assertFalse(resident(storage, 7))
        ref.loading_task_ids.clear()
        storage._layout_schema_epoch = 4
        self.assertFalse(resident(storage, 7))

    def test_complete_page_preload_does_not_request_last_page_copy(self):
        """A page-id preload contains full pages, so it must not allocate COW."""
        slots = _SlotsStub()
        calls = []
        ready = set()
        preload_queue = mock.Mock()

        def get_global_params(**kwargs):
            calls.append(kwargs)
            ready.update(kwargs["page_ids"])

        fake = SimpleNamespace(
            local_paged_mem_pool_lock=threading.Lock(),
            local_paged_mem_pool_dict={"kv": slots},
            role_name="consumer",
            ip="127.0.0.1",
            port=9000,
            _preload_queue=preload_queue,
            _is_page_resident=lambda _storage, page_id: page_id in ready,
            get_global_params=get_global_params,
        )

        GlobalParamsPoolMixin._process_preload_task(
            fake,
            {
                "name": "kv",
                "session_id": "session",
                "page_ids": [11, 12],
                "sub_names_list": [["k_buffer"]],
            },
        )

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["page_ids"], [11, 12])
        self.assertIs(calls[0]["last_page_need_copy"], False)
        self.assertEqual(calls[0]["transfer_reason"], TransferReason.PRELOAD)
        self.assertEqual([entry[0] for entry in slots.freed], [[11, 12]])
        preload_queue.task_done.assert_not_called()

    def test_preload_waves_use_real_full_l1_page_bytes(self):
        """A large notification cannot reserve more staging than one arena."""

        # One complete physical L1 page is 96 bytes:
        #   2 sub-names * 4 tokens * 2 mid * 3 slices * 1 post * 2 bytes.
        layout = SimpleNamespace(
            sub_names_list=[["k", "v"]],
            slice_names_list=[["h0", "h1", "h2"]],
            page_size=4,
            mid_shape=(2,),
            post_shape=(1,),
            dtype="float16",
        )
        storage = SimpleNamespace(paged_memory_list=[SimpleNamespace(
            layout_meta=layout,
            sub_name_shape=(2,),
            slice_shape=(3,),
            element_size_bytes=2,
        )])
        slots = _SlotsStub()
        slots.storages = [storage]
        staging = SimpleNamespace(
            chunk_bytes=128,
            chunk_count=4,
            usable_bytes=512,
        )
        ready = set()
        calls = []
        preload_queue = mock.Mock()

        def get_global_params(**kwargs):
            calls.append(dict(kwargs))
            ready.update(kwargs["page_ids"])

        fake = SimpleNamespace(
            local_paged_mem_pool_lock=threading.Lock(),
            local_paged_mem_pool_dict={"kv": slots},
            role_name="consumer",
            ip="127.0.0.1",
            port=9000,
            remote_staging_pool=staging,
            _preload_queue=preload_queue,
            _is_page_resident=lambda _storage, page_id: page_id in ready,
            get_global_params=get_global_params,
        )

        GlobalParamsPoolMixin._process_preload_task(fake, {
            "name": "kv",
            "session_id": "session",
            "page_ids": [1, 2, 3, 4, 5],
        })

        # Receiver permutation needs native + canonical (= 192 bytes/page),
        # rounded independently to two 128-byte chunks.  Four chunks therefore
        # admit exactly two pages per wave; no hard-coded TP-specific value is
        # involved.
        self.assertEqual(
            [call["page_ids"] for call in calls],
            [[1, 2], [3, 4], [5]],
        )
        self.assertEqual(
            [page_ids for page_ids, _req_id in slots.freed],
            [[1, 2], [3, 4], [5]],
        )
        self.assertTrue(all(
            call["transfer_reason"] is TransferReason.PRELOAD
            and call["last_page_need_copy"] is False
            for call in calls
        ))
        preload_queue.task_done.assert_not_called()

    def test_preload_wave_cap_and_same_batch_reserve_are_fail_closed(self):
        """Operators may lower waves; an owning batch never waits on itself."""

        layout = SimpleNamespace(
            sub_names_list=[["kv"]],
            slice_names_list=[["h0"]],
            page_size=4,
            mid_shape=(1,),
            post_shape=(1,),
            dtype="float16",
        )
        storage = SimpleNamespace(paged_memory_list=[SimpleNamespace(
            layout_meta=layout,
            sub_name_shape=(1,),
            slice_shape=(1,),
            element_size_bytes=2,
        )])
        staging = SimpleNamespace(chunk_bytes=16, chunk_count=8)
        with mock.patch.dict(memory_pool.os.environ, {
            "OMNI_FLOW_REMOTE_STAGING_MAX_PAGES_PER_WAVE": "3",
        }):
            self.assertEqual(
                memory_pool._fixed_staging_preload_wave_pages(
                    storage, staging,
                ),
                3,
            )
        self.assertEqual(memory_pool._same_batch_staging_timeout(
            10.0, batch_has_lease=False,
        ), 10.0)
        self.assertEqual(memory_pool._same_batch_staging_timeout(
            10.0, batch_has_lease=True,
        ), 0.0)

    def test_failed_preload_wave_does_not_consume_later_pages(self):
        """A partial wave is rejected while the next independent wave runs."""

        slots = _SlotsStub()
        ready = set()
        calls = []
        preload_queue = mock.Mock()

        def get_global_params(**kwargs):
            calls.append(dict(kwargs))
            if kwargs["page_ids"] == [8]:
                ready.add(8)

        fake = SimpleNamespace(
            local_paged_mem_pool_lock=threading.Lock(),
            local_paged_mem_pool_dict={"kv": slots},
            role_name="consumer",
            ip="127.0.0.1",
            port=9000,
            # An unavailable schema is conservatively limited to one page;
            # the real planner will produce the explicit capacity/schema miss.
            remote_staging_pool=SimpleNamespace(
                chunk_bytes=16, chunk_count=1, usable_bytes=16,
            ),
            _preload_queue=preload_queue,
            _is_page_resident=lambda _storage, page_id: page_id in ready,
            get_global_params=get_global_params,
        )

        GlobalParamsPoolMixin._process_preload_task(fake, {
            "name": "kv",
            "session_id": "session",
            "page_ids": [7, 8],
        })

        self.assertEqual([call["page_ids"] for call in calls], [[7], [8]])
        self.assertEqual(
            [page_ids for page_ids, _req_id in slots.freed], [[8]],
        )
        preload_queue.task_done.assert_not_called()

    def test_preload_retries_tp_sibling_provider_publication_race(self):
        """A first-rank notification waits briefly for the sibling slice."""

        slots = _SlotsStub()
        ready = set()
        calls = []
        preload_queue = mock.Mock()

        def get_global_params(**kwargs):
            calls.append(dict(kwargs))
            if len(calls) < 3:
                raise PartialResidencyError(
                    page_id=7,
                    slot_id=1,
                    target_locations={0, 1},
                    valid_locations={0},
                    retryable=True,
                    detail="sibling provider metadata is not visible yet",
                )
            ready.update(kwargs["page_ids"])

        fake = SimpleNamespace(
            local_paged_mem_pool_lock=threading.Lock(),
            local_paged_mem_pool_dict={"kv": slots},
            role_name="consumer",
            ip="127.0.0.1",
            port=9000,
            _preload_queue=preload_queue,
            _is_page_resident=lambda _storage, page_id: page_id in ready,
            get_global_params=get_global_params,
        )

        with mock.patch.object(memory_pool, "_sleep_preload_retry") as sleep:
            GlobalParamsPoolMixin._process_preload_task(fake, {
                "name": "kv",
                "session_id": "session",
                "page_ids": [7],
            })

        self.assertEqual(len(calls), 3)
        self.assertEqual(sleep.call_args_list, [mock.call(0.02), mock.call(0.05)])
        self.assertEqual([entry[0] for entry in slots.freed], [[7]])
        preload_queue.task_done.assert_not_called()

    def test_preload_does_not_retry_legacy_error_text_without_typed_signal(self):
        """Matching an old private message must not classify an error."""

        slots = _SlotsStub()
        calls = []
        preload_queue = mock.Mock()

        def get_global_params(**kwargs):
            calls.append(dict(kwargs))
            raise RuntimeError(
                "page in slot=1 has no compatible resident source "
                "for target_index=1"
            )

        fake = SimpleNamespace(
            local_paged_mem_pool_lock=threading.Lock(),
            local_paged_mem_pool_dict={"kv": slots},
            role_name="consumer",
            ip="127.0.0.1",
            port=9000,
            _preload_queue=preload_queue,
            _is_page_resident=lambda _storage, _page_id: False,
            get_global_params=get_global_params,
        )

        with mock.patch.object(memory_pool, "_sleep_preload_retry") as sleep:
            GlobalParamsPoolMixin._process_preload_task(fake, {
                "name": "kv",
                "session_id": "session",
                "page_ids": [7],
            })

        self.assertEqual(len(calls), 1)
        sleep.assert_not_called()
        self.assertEqual(slots.freed, [])
        preload_queue.task_done.assert_not_called()

    def test_stale_preload_notification_is_a_typed_best_effort_miss(self):
        """An evicted source stops the wave without becoming a worker error."""

        slots = _SlotsStub()
        calls = []

        def get_global_params(**kwargs):
            calls.append(dict(kwargs))
            raise memory_pool._PreloadPageUnavailable(
                "stale preload source for kv: [7]")

        fake = SimpleNamespace(
            local_paged_mem_pool_lock=threading.Lock(),
            local_paged_mem_pool_dict={"kv": slots},
            role_name="consumer",
            ip="127.0.0.1",
            port=9000,
            _is_page_resident=lambda _storage, _page_id: False,
            get_global_params=get_global_params,
        )

        with mock.patch.object(memory_pool.logger, "error") as error_log:
            GlobalParamsPoolMixin._process_preload_task(fake, {
                "name": "kv",
                "session_id": "session",
                "page_ids": [7],
            })

        self.assertEqual(len(calls), 1)
        error_log.assert_not_called()
        self.assertEqual(slots.freed, [])

    def test_preload_rechecks_residency_after_retry_delay(self):
        """A sibling completion during backoff avoids another remote lookup."""

        slots = _SlotsStub()
        ready = set()
        calls = []
        preload_queue = mock.Mock()

        def get_global_params(**kwargs):
            calls.append(dict(kwargs))
            raise PartialResidencyError(
                page_id=7,
                slot_id=1,
                target_locations={0, 1},
                valid_locations={0},
                retryable=True,
                detail="sibling provider metadata is not visible yet",
            )

        fake = SimpleNamespace(
            local_paged_mem_pool_lock=threading.Lock(),
            local_paged_mem_pool_dict={"kv": slots},
            role_name="consumer",
            ip="127.0.0.1",
            port=9000,
            _preload_queue=preload_queue,
            _is_page_resident=lambda _storage, page_id: page_id in ready,
            get_global_params=get_global_params,
        )

        with mock.patch.object(
            memory_pool, "_sleep_preload_retry",
            side_effect=lambda _delay: ready.add(7),
        ) as sleep:
            GlobalParamsPoolMixin._process_preload_task(fake, {
                "name": "kv",
                "session_id": "session",
                "page_ids": [7],
            })

        self.assertEqual(len(calls), 1)
        sleep.assert_called_once_with(0.02)
        self.assertEqual(slots.freed, [])
        preload_queue.task_done.assert_not_called()

    def test_wait_reuses_one_deadline_and_passes_decreasing_remaining_budget(self):
        """Every page pull consumes the caller's one absolute wait deadline."""
        slots = _SlotsStub()
        clock = _Clock()
        ready = set()
        calls = []

        def get_global_params(**kwargs):
            calls.append(dict(kwargs))
            ready.add(kwargs["page_ids"][0])
            clock.advance(3.0)

        fake = SimpleNamespace(
            local_paged_mem_pool_lock=threading.Lock(),
            local_paged_mem_pool_dict={"kv": slots},
            _is_page_resident=lambda _storage, page_id: page_id in ready,
            get_global_params=get_global_params,
        )

        with mock.patch.object(memory_pool, "time", clock):
            result = GlobalParamsPoolMixin.wait_kv_pages_ready(
                fake,
                role_name="consumer",
                instance_id="127.0.0.1:9000",
                name="kv",
                session_id="session",
                page_ids=[1, 2],
                timeout=10.0,
            )

        self.assertEqual(result, {"ready": [1, 2], "timeout": []})
        self.assertEqual(len(calls), 2)
        self.assertAlmostEqual(calls[0]["timeout"], 10.0)
        self.assertAlmostEqual(calls[1]["timeout"], 7.0)
        for call in calls:
            self.assertIs(call["blocking"], True)
            self.assertIs(call["last_page_need_copy"], False)
            self.assertEqual(call["transfer_reason"], TransferReason.DEMAND)

    def test_wait_does_not_start_another_page_after_deadline(self):
        """Expiration after one physical pull prevents all later page starts."""
        slots = _SlotsStub()
        clock = _Clock()
        ready = set()
        calls = []

        def get_global_params(**kwargs):
            calls.append(dict(kwargs))
            ready.add(kwargs["page_ids"][0])
            clock.advance(5.0)

        fake = SimpleNamespace(
            local_paged_mem_pool_lock=threading.Lock(),
            local_paged_mem_pool_dict={"kv": slots},
            _is_page_resident=lambda _storage, page_id: page_id in ready,
            get_global_params=get_global_params,
        )

        with mock.patch.object(memory_pool, "time", clock):
            result = GlobalParamsPoolMixin.wait_kv_pages_ready(
                fake,
                role_name="consumer",
                instance_id="127.0.0.1:9000",
                name="kv",
                session_id="session",
                page_ids=[1, 2, 3],
                timeout=5.0,
            )

        self.assertEqual([call["page_ids"] for call in calls], [[1]])
        self.assertEqual(result, {"ready": [1], "timeout": [2, 3]})

    def test_get_subtracts_admission_time_before_match_or_alloc(self):
        """Semaphore admission and SlotsManager share, rather than reset, timeout."""
        clock = _Clock()
        captured = {}

        class TimedSemaphore:
            def __init__(self):
                self.acquire_calls = []
                self.release_count = 0

            def acquire(self, *args, **kwargs):
                self.acquire_calls.append((args, kwargs))
                clock.advance(2.0)
                return True

            def release(self):
                self.release_count += 1

        class MatchSlots:
            page_size = 16

            def match_or_alloc(self, page_ids, **kwargs):
                captured.update(kwargs)
                return list(page_ids), [0], {}

        semaphore = TimedSemaphore()
        pool = GlobalParamsPoolMixin()
        pool._get_global_params_semaphore = semaphore
        pool._get_slots_manager = lambda _name, _caller="": MatchSlots()

        with mock.patch.object(memory_pool, "time", clock):
            result = pool.get_global_params(
                role_name="consumer",
                instance_id="127.0.0.1:9000",
                name="kv",
                req_id=None,
                page_ids=[7],
                last_page_need_copy=False,
                blocking=True,
                timeout=10.0,
            )

        self.assertEqual(result, [])
        self.assertEqual(semaphore.acquire_calls, [((), {"timeout": 10.0})])
        self.assertEqual(semaphore.release_count, 1)
        self.assertIs(captured["blocking"], True)
        self.assertAlmostEqual(captured["timeout"], 8.0)

    def test_demand_enters_typed_path_while_preload_call_is_inflight(self):
        """The notification path cannot suppress a concurrent DEMAND join."""
        slots = _SlotsStub()
        ready = set()
        calls = []
        preload_entered = threading.Event()
        demand_entered = threading.Event()
        release_preload = threading.Event()
        preload_queue = mock.Mock()
        result = {}
        errors = []

        def get_global_params(**kwargs):
            calls.append(dict(kwargs))
            if kwargs["transfer_reason"] is TransferReason.PRELOAD:
                preload_entered.set()
                if not release_preload.wait(timeout=2.0):
                    raise TimeoutError("test did not release preload")
            else:
                demand_entered.set()
                ready.update(kwargs["page_ids"])

        fake = SimpleNamespace(
            local_paged_mem_pool_lock=threading.Lock(),
            local_paged_mem_pool_dict={"kv": slots},
            role_name="consumer",
            ip="127.0.0.1",
            port=9000,
            _preload_queue=preload_queue,
            _is_page_resident=lambda _storage, page_id: page_id in ready,
            get_global_params=get_global_params,
        )

        preload = threading.Thread(
            target=GlobalParamsPoolMixin._process_preload_task,
            args=(fake, {
                "name": "kv", "session_id": "session", "page_ids": [1],
            }),
        )

        def wait_for_page():
            try:
                result.update(GlobalParamsPoolMixin.wait_kv_pages_ready(
                    fake,
                    role_name="consumer",
                    instance_id="127.0.0.1:9000",
                    name="kv",
                    session_id="session",
                    page_ids=[1],
                    timeout=1.0,
                ))
            except BaseException as exc:
                errors.append(exc)

        demand = threading.Thread(target=wait_for_page)
        try:
            preload.start()
            self.assertTrue(preload_entered.wait(timeout=1.0))
            demand.start()
            self.assertTrue(
                demand_entered.wait(timeout=1.0),
                "DEMAND was suppressed by an outer preload in-flight marker",
            )
        finally:
            release_preload.set()
            preload.join(timeout=2.0)
            demand.join(timeout=2.0)

        self.assertFalse(preload.is_alive())
        self.assertFalse(demand.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(result, {"ready": [1], "timeout": []})
        self.assertEqual(
            {call["transfer_reason"] for call in calls},
            {TransferReason.PRELOAD, TransferReason.DEMAND},
        )

    def test_preload_enters_typed_path_while_demand_call_is_inflight(self):
        """A notification PRELOAD must join instead of being silently dropped."""
        slots = _SlotsStub()
        ready = set()
        calls = []
        demand_entered = threading.Event()
        preload_entered = threading.Event()
        release_demand = threading.Event()
        preload_queue = mock.Mock()
        result = {}
        errors = []

        def get_global_params(**kwargs):
            calls.append(dict(kwargs))
            if kwargs["transfer_reason"] is TransferReason.DEMAND:
                demand_entered.set()
                if not release_demand.wait(timeout=2.0):
                    raise TimeoutError("test did not release demand")
                ready.update(kwargs["page_ids"])
            else:
                preload_entered.set()

        fake = SimpleNamespace(
            local_paged_mem_pool_lock=threading.Lock(),
            local_paged_mem_pool_dict={"kv": slots},
            role_name="consumer",
            ip="127.0.0.1",
            port=9000,
            _preload_queue=preload_queue,
            _is_page_resident=lambda _storage, page_id: page_id in ready,
            get_global_params=get_global_params,
        )

        def wait_for_page():
            try:
                result.update(GlobalParamsPoolMixin.wait_kv_pages_ready(
                    fake,
                    role_name="consumer",
                    instance_id="127.0.0.1:9000",
                    name="kv",
                    session_id="session",
                    page_ids=[1],
                    timeout=1.0,
                ))
            except BaseException as exc:
                errors.append(exc)

        demand = threading.Thread(target=wait_for_page)
        preload = threading.Thread(
            target=GlobalParamsPoolMixin._process_preload_task,
            args=(fake, {
                "name": "kv", "session_id": "session", "page_ids": [1],
            }),
        )
        try:
            demand.start()
            self.assertTrue(demand_entered.wait(timeout=1.0))
            preload.start()
            self.assertTrue(
                preload_entered.wait(timeout=1.0),
                "PRELOAD was dropped behind an outer demand in-flight marker",
            )
        finally:
            release_demand.set()
            demand.join(timeout=2.0)
            preload.join(timeout=2.0)

        self.assertFalse(demand.is_alive())
        self.assertFalse(preload.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(result, {"ready": [1], "timeout": []})
        self.assertEqual(
            {call["transfer_reason"] for call in calls},
            {TransferReason.PRELOAD, TransferReason.DEMAND},
        )


if __name__ == "__main__":
    unittest.main()
