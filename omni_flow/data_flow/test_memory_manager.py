"""
MemoryManager 集成测试（集成器层）。

历史上本文件覆盖 tmp buffer / global params / shared weights 全部场景，现已按职责拆分：
- tmp buffer 相关用例   → tmp_buffer_memory_pool/test_memory_pool.py
- global params 相关用例 → global_params_memory_pool/test_memory_pool.py
- 共享夹具             → _mm_test_utils.py

本文件仅保留与集成器直接相关的「权重共享 (Shared Weights)」测试。

运行（需要 Redis 在 16379 端口）::

    ~/bin/redis-server --port 16379 --daemonize yes
    python -m pytest omni_flow/data_flow/test_memory_manager.py -v -s
"""

import asyncio
from concurrent.futures import CancelledError
import logging
import os
import threading
from unittest import mock

from omni_flow.data_flow._mm_test_utils import *  # noqa: F401,F403
from omni_flow.data_flow.memory_manager import MemoryManager
from omni_flow.data_flow.memory_manager_client import (
    MemoryManagerClient,
    MemoryManagerProtocolError,
    MemoryManagerRemoteError,
    MemoryManagerTransportError,
    PageAllocationResult,
    PagesReadyResult,
)
from omni_flow.data_flow.global_params_memory_pool.history_snapshot import (
    HistorySessionPlan,
    HistorySessionMissingError,
    HistorySnapshotChangedError,
)
from omni_flow.data_flow.global_params_memory_pool.page_allocation import (
    PageAllocationIntent,
    PageAllocationMissError,
    PageSlotAssignment,
)
from omni_flow.data_flow.global_params_memory_pool.slots_manager import (
    OffloadTimeoutError,
)
from omni_flow.data_flow.tmp_buffer_memory_pool.memory_pool import AllocationInfo
from omni_flow.control_flow.protocol import RequestKey


def test_reassign_missing_inline_batch_is_idempotent_debug_noop(caplog):
    """Inline-only dynamic batches need no shared-pool transfer."""

    manager = object.__new__(MemoryManager)
    manager.local_mem_pool_rid_record_lock = threading.RLock()
    manager.local_mem_pool_rid_record = {}
    manager.local_mem_pool_dict = {}
    manager.release_tmp_cache = mock.Mock()

    with caplog.at_level(
        logging.DEBUG,
        logger="omni_flow.data_flow.memory_manager",
    ):
        manager.reassign_tmp_cache_refs(
            "decoder",
            "0",
            "inline-batch",
            [{"session_id": "session", "gc_id": "request"}],
        )

    manager.release_tmp_cache.assert_called_once_with(
        "decoder", "0", "inline-batch", ""
    )
    assert "nothing to reassign" in caplog.text


def test_expected_offload_backpressure_is_warning_but_rpc_still_fails():
    manager = object.__new__(MemoryManager)
    manager._timeline = mock.Mock()
    manager._timeline.enabled.return_value = False
    manager._mm_rpc_diagnostics_tls = threading.local()
    manager.test_offload = mock.Mock(side_effect=OffloadTimeoutError(
        "alternate provider unavailable",
        expected_backpressure=True,
    ))
    request = mock.Mock()
    request.json = mock.AsyncMock(return_value={
        "method": "test_offload",
        "role_name": "role",
        "instance_id": "instance",
        "params": {},
    })

    with mock.patch(
        "omni_flow.data_flow.memory_manager.logger.warning",
    ) as warning, mock.patch(
        "omni_flow.data_flow.memory_manager.logger.error",
    ) as error:
        response = asyncio.run(manager._handle_request(request))

    assert response["success"] is False
    assert "alternate provider unavailable" in response["error"]
    warning.assert_called_once()
    error.assert_not_called()


def test_request_allocation_cancel_is_a_control_outcome():
    manager = object.__new__(MemoryManager)
    manager._timeline = mock.Mock()
    manager._timeline.enabled.return_value = False
    manager._mm_rpc_diagnostics_tls = threading.local()
    manager.alloc_global_params_by_page_ids = mock.Mock(
        side_effect=CancelledError(
            "request allocation cancelled: session=s req_id=r name=kv_cache"
        )
    )
    request = mock.Mock()
    request.json = mock.AsyncMock(return_value={
        "method": "alloc_global_params_by_page_ids",
        "role_name": "role",
        "instance_id": "instance",
        "params": {},
    })

    with mock.patch(
        "omni_flow.data_flow.memory_manager.logger.info",
    ) as info, mock.patch(
        "omni_flow.data_flow.memory_manager.logger.error",
    ) as error:
        response = asyncio.run(manager._handle_request(request))

    assert response == {
        "success": False,
        "error": (
            "request allocation cancelled: session=s req_id=r name=kv_cache"
        ),
        "error_code": "request_allocation_cancelled",
    }
    info.assert_called_once()
    error.assert_not_called()


class TestLocalTmpPoolAvailability(unittest.TestCase):
    def test_uses_actor_to_memory_manager_device_mapping(self):
        client = object.__new__(MemoryManagerClient)
        client._owned_device_keys = ["device:3"]
        client.local_mem_pool_dict = {"device:3": object(), "cpu": object()}

        self.assertTrue(client.has_local_tmp_pool("cuda:0"))
        self.assertTrue(client.has_local_tmp_pool("cpu"))
        self.assertFalse(client.has_local_tmp_pool("cuda:1"))


class TestStartupMetadataDeadline(unittest.TestCase):
    def test_get_all_buffers_uses_bounded_startup_deadline(self):
        from unittest import mock

        client = object.__new__(MemoryManagerClient)
        client._mm_to_client_ordinal_remap = {}
        client._send_request = mock.Mock(return_value={})

        with mock.patch.dict(
            os.environ,
            {"OMNI_FLOW_MM_METADATA_RPC_TIMEOUT_S": "41"},
        ):
            self.assertEqual(client.get_all_buffer_tensor(devices=["device:0"]), {})

        client._send_request.assert_called_once_with(
            "get_all_buffer_tensor",
            http_timeout=41.0,
            devices=["device:0"],
        )

    def test_invalid_startup_deadline_fails_closed(self):
        from unittest import mock

        client = object.__new__(MemoryManagerClient)
        client._send_request = mock.Mock()
        with mock.patch.dict(
            os.environ,
            {"OMNI_FLOW_MM_METADATA_RPC_TIMEOUT_S": "nan"},
        ):
            with self.assertRaisesRegex(ValueError, "finite number >= 5"):
                client.get_all_buffer_tensor()
        client._send_request.assert_not_called()


class TestRequestAllocationCancellationClient(unittest.TestCase):
    def test_strict_rpc_accepts_an_already_finished_allocation(self):
        client = object.__new__(MemoryManagerClient)
        client._send_request_strict = mock.Mock(return_value={
            "signalled": False,
            "reason": "allocation_not_active",
        })

        result = client.cancel_request_allocation(
            "kv_cache", req_id="request", session_id="session",
        )

        self.assertEqual(result["signalled"], False)
        client._send_request_strict.assert_called_once_with(
            "cancel_request_allocation",
            http_timeout=1.0,
            name="kv_cache",
            req_id="request",
            session_id="session",
        )

    def test_invalid_acknowledgement_is_a_protocol_error(self):
        client = object.__new__(MemoryManagerClient)
        client._send_request_strict = mock.Mock(return_value={})

        with self.assertRaises(MemoryManagerProtocolError):
            client.cancel_request_allocation(
                "kv_cache", req_id="request", session_id="session",
            )


class TestRequestAllocationCancellationDispatch(unittest.TestCase):
    def test_capacity_wake_is_deferred_off_the_rpc_thread(self):
        mm = object.__new__(MemoryManager)
        mm._tmp_release_registry_lock = threading.Lock()
        cancel_event = threading.Event()
        mm._tmp_release_locks = {
            ("role", "instance", "session", "request"): (
                threading.Lock(), 1, cancel_event,
            ),
        }
        slots_manager = mock.Mock()
        mm._get_slots_manager = mock.Mock(return_value=slots_manager)
        mm._notifier_executor = mock.Mock()

        result = mm.cancel_request_allocation(
            "role", "instance", "kv_cache", "request", "session"
        )

        self.assertEqual(result, {"signalled": True})
        self.assertTrue(cancel_event.is_set())
        mm._get_slots_manager.assert_not_called()
        wake = mm._notifier_executor.submit.call_args.args[0]
        wake()
        mm._get_slots_manager.assert_called_once_with(
            "kv_cache", "cancel_request_allocation"
        )
        slots_manager.notify_capacity_waiters.assert_called_once_with()

    def test_cancel_bypasses_unavailable_default_executor(self):
        mm = object.__new__(MemoryManager)
        mm._timeline = mock.Mock()
        mm._timeline.enabled.return_value = False
        mm._mm_rpc_diagnostics_tls = threading.local()
        mm._tmp_release_registry_lock = threading.Lock()
        cancel_event = threading.Event()
        mm._tmp_release_locks = {
            ("role", "instance", "session", "request"): (
                threading.Lock(), 1, cancel_event,
            ),
        }
        slots_manager = mock.Mock()
        mm._get_slots_manager = mock.Mock(return_value=slots_manager)

        request = mock.Mock()
        request.json = mock.AsyncMock(return_value={
            "method": "cancel_request_allocation",
            "role_name": "role",
            "instance_id": "instance",
            "params": {
                "name": "kv_cache",
                "req_id": "request",
                "session_id": "session",
            },
        })
        unavailable_loop = mock.Mock()
        unavailable_loop.run_in_executor.side_effect = AssertionError(
            "cancel must not use the default executor"
        )

        async def invoke():
            with mock.patch.dict(
                os.environ, {"OMNI_FLOW_MM_RPC_DIAGNOSTICS": "1"}
            ), mock.patch(
                "omni_flow.data_flow.memory_manager.asyncio.get_running_loop",
                return_value=unavailable_loop,
            ):
                return await mm._handle_request(request)

        response = asyncio.run(invoke())

        diagnostics = response.pop("__mm_rpc_diagnostics__")
        self.assertEqual(response, {
            "success": True,
            "result": {"signalled": True},
        })
        self.assertIsNotNone(diagnostics["event_loop_to_executor_wait_ms"])
        self.assertIsNotNone(diagnostics["memory_manager_method_execution_ms"])
        self.assertTrue(cancel_event.is_set())
        slots_manager.notify_capacity_waiters.assert_called_once_with()
        unavailable_loop.run_in_executor.assert_not_called()

    def test_notifier_shutdown_keeps_durable_cancel_signal(self):
        """The advisory wake may be lost at shutdown; the event may not be."""
        mm = object.__new__(MemoryManager)
        mm._tmp_release_registry_lock = threading.Lock()
        cancel_event = threading.Event()
        mm._tmp_release_locks = {
            ("role", "instance", "session", "request"): (
                threading.Lock(), 1, cancel_event,
            ),
        }
        mm._get_slots_manager = mock.Mock()
        mm._notifier_executor = mock.Mock()
        mm._notifier_executor.submit.side_effect = RuntimeError(
            "notifier executor is shutting down"
        )

        result = mm.cancel_request_allocation(
            "role", "instance", "kv_cache", "request", "session"
        )

        self.assertEqual(result, {"signalled": True})
        self.assertTrue(cancel_event.is_set())
        mm._notifier_executor.submit.assert_called_once()
        # Wake delivery is only an optimization.  The allocator's bounded
        # heartbeat polling observes cancel_event even though no storage lookup
        # can be scheduled during executor shutdown.
        mm._get_slots_manager.assert_not_called()

    def test_cancel_event_is_fresh_after_lifecycle_epoch_finishes(self):
        """A cancelled RID may be reused only with a new, clear event.

        Registry entries are reference-counted so release can queue behind an
        allocation.  Once the final user leaves, the next same-key operation is
        a new lifecycle epoch and must not inherit the old cancellation bit.
        """
        mm = object.__new__(MemoryManager)
        mm._tmp_release_registry_lock = threading.Lock()
        mm._tmp_release_locks = {}
        mm._notifier_executor = mock.Mock()
        key = ("role", "instance", "session", "request")

        with mm._request_resource_lifecycle(key) as first_event:
            result = mm.cancel_request_allocation(
                "role", "instance", "kv_cache", "request", "session"
            )
            self.assertEqual(result, {"signalled": True})
            self.assertTrue(first_event.is_set())

        self.assertNotIn(key, mm._tmp_release_locks)
        with mm._request_resource_lifecycle(key) as next_event:
            self.assertIsNot(next_event, first_event)
            self.assertFalse(next_event.is_set())

        self.assertNotIn(key, mm._tmp_release_locks)

    def test_inactive_cancel_does_not_create_lifecycle_epoch(self):
        mm = object.__new__(MemoryManager)
        mm._tmp_release_registry_lock = threading.Lock()
        mm._tmp_release_locks = {}

        result = mm.cancel_request_allocation(
            "role", "instance", "kv_cache", "request", "session"
        )

        self.assertEqual(result, {
            "signalled": False,
            "reason": "allocation_not_active",
        })
        self.assertEqual(mm._tmp_release_locks, {})


class TestTransferRegistrationChunking(unittest.TestCase):
    def test_invalid_chunk_limit_is_rejected_before_engine_construction(self):
        from unittest import mock

        with mock.patch(
            "omni_flow.data_flow.memory_manager.TransferEngine"
        ) as transfer_engine:
            with self.assertRaisesRegex(ValueError, "finite positive"):
                MemoryManager(transfer_engine_chunk_size_limit_gb=float("nan"))
        transfer_engine.assert_not_called()

    def test_contiguous_pool_region_is_split_only_for_registration(self):
        mm = object.__new__(MemoryManager)
        mm.transfer_engine_chunk_size_limit = 64

        chunks = MemoryManager._split_contiguous_region(mm, 1024, 150)

        self.assertEqual(chunks, [(1024, 64), (1088, 64), (1152, 22)])

    def test_small_contiguous_pool_region_is_not_split(self):
        mm = object.__new__(MemoryManager)
        mm.transfer_engine_chunk_size_limit = 64

        chunks = MemoryManager._split_contiguous_region(mm, 1024, 64)

        self.assertEqual(chunks, [(1024, 64)])

    def test_chunks_are_bounded_and_split_only_on_page_axis(self):
        mm = object.__new__(MemoryManager)
        mm.transfer_engine_chunk_size_limit = 24
        tensor = torch.arange(7 * 8, dtype=torch.uint8).reshape(7, 8)

        chunks = MemoryManager._split_tensor_to_chunk(mm, tensor)

        # Three complete pages fit in one 24-byte MR.  Every boundary is an
        # integer number of dim-0 pages from the original tensor.
        assert [size for _ptr, size in chunks] == [24, 24, 8]
        base = tensor.data_ptr()
        assert [ptr - base for ptr, _size in chunks] == [0, 24, 48]
        assert sum(size for _ptr, size in chunks) == tensor.nbytes

    def test_one_page_larger_than_chunk_limit_is_rejected(self):
        mm = object.__new__(MemoryManager)
        mm.transfer_engine_chunk_size_limit = 7
        tensor = torch.zeros((2, 8), dtype=torch.uint8)

        with self.assertRaisesRegex(ValueError, "one page exceeds"):
            MemoryManager._split_tensor_to_chunk(mm, tensor)

    def test_transfer_batch_respects_different_source_and_target_boundaries(self):
        from omni_flow.data_flow.transfer_engine import TransferEngine

        engine = object.__new__(TransferEngine)
        engine._state_cv = threading.Condition()
        engine._registered_regions = {
            1_000: 64,
            1_064: 64,
            1_128: 64,
        }

        targets, sources, lengths = (
            TransferEngine.split_batch_at_registration_boundaries(
                engine,
                [1_050],
                [2_000],
                [100],
                [[30, 70]],
            )
        )

        self.assertEqual(targets, [1_050, 1_064, 1_080, 1_128])
        self.assertEqual(sources, [2_000, 2_014, 2_030, 2_078])
        self.assertEqual(lengths, [14, 16, 48, 22])

    def test_transfer_batch_rejects_incomplete_source_boundaries(self):
        from omni_flow.data_flow.transfer_engine import TransferEngine

        engine = object.__new__(TransferEngine)
        engine._state_cv = threading.Condition()
        engine._registered_regions = {1_000: 128}

        with self.assertRaisesRegex(ValueError, "sum to the item length"):
            TransferEngine.split_batch_at_registration_boundaries(
                engine,
                [1_000],
                [2_000],
                [100],
                [[40, 40]],
            )


class TestReleaseTmpCacheAck(unittest.TestCase):
    def test_client_requires_explicit_success_ack(self):
        from unittest import mock

        client = object.__new__(MemoryManagerClient)
        client._send_request = mock.Mock(return_value=True)
        self.assertTrue(client.release_tmp_cache("request", "session"))

        client._send_request.return_value = None
        with self.assertRaisesRegex(RuntimeError, "did not acknowledge"):
            client.release_tmp_cache("request", "session")

        client._send_request.return_value = {"unexpected": "response"}
        with self.assertRaisesRegex(RuntimeError, "did not acknowledge"):
            client.release_tmp_cache("request", "session")


class TestAllocGlobalParamsDeadlineForwarding(unittest.TestCase):
    """The transport deadline must also bound the server-side slot wait."""

    @staticmethod
    def _client_and_calls():
        from unittest import mock

        calls = []
        client = object.__new__(MemoryManagerClient)
        client._global_param_location_keys = mock.Mock(return_value=["cpu"])

        def send(method_name, **kwargs):
            calls.append((method_name, kwargs))
            return ([], [])

        client._send_request = mock.Mock(side_effect=send)
        return client, calls

    def test_blocking_alloc_forwards_a_server_deadline_inside_http_deadline(self):
        client, calls = self._client_and_calls()

        result = client.alloc_global_params_by_page_ids(
            "kv_cache", [], 0, False, req_id="request",
            blocking=True, http_timeout=120.0,
        )

        self.assertEqual(result, ([], []))
        self.assertEqual(len(calls), 1)
        method_name, rpc = calls[0]
        self.assertEqual(method_name, "alloc_global_params_by_page_ids")
        self.assertEqual(rpc["http_timeout"], 120.0)
        self.assertIs(rpc["blocking"], True)
        self.assertEqual(rpc["timeout"], 60.0)

    def test_nonblocking_alloc_is_fail_fast_on_the_server(self):
        client, calls = self._client_and_calls()

        result = client.alloc_global_params_by_page_ids(
            "kv_cache", [], 0, False, req_id="request",
            blocking=False, http_timeout=120.0,
        )

        self.assertEqual(result, ([], []))
        self.assertEqual(len(calls), 1)
        _method_name, rpc = calls[0]
        self.assertEqual(rpc["http_timeout"], 120.0)
        self.assertIs(rpc["blocking"], False)
        self.assertEqual(rpc["timeout"], 0.0)


class TestWaitKvPagesReadyDeadlineForwarding(unittest.TestCase):
    """The IPC deadline must outlive, but not multiply, the server wait."""

    @staticmethod
    def _client():
        from unittest import mock

        client = object.__new__(MemoryManagerClient)
        client._send_request = mock.Mock(return_value={
            "ready": [11], "timeout": [],
        })
        return client

    def test_default_server_budget_gets_bounded_transport_grace(self):
        client = self._client()

        result = client.wait_kv_pages_ready(
            "kv_cache", "session", [11],
        )

        self.assertEqual(result, {"ready": [11], "timeout": []})
        client._send_request.assert_called_once_with(
            "wait_kv_pages_ready",
            name="kv_cache",
            session_id="session",
            page_ids=[11],
            timeout=10.0,
            http_timeout=11.0,
        )

    def test_transport_only_grace_is_constant_for_small_and_large_budgets(self):
        for requested, server_budget in (
            (-3.0, 0.0),
            (0.0, 0.0),
            (0.25, 0.25),
            (37.5, 37.5),
            (3600.0, 3600.0),
        ):
            with self.subTest(timeout=requested):
                client = self._client()
                client.wait_kv_pages_ready(
                    "kv_cache", "session", [11], timeout=requested,
                )
                rpc = client._send_request.call_args.kwargs
                self.assertEqual(rpc["timeout"], server_budget)
                self.assertEqual(rpc["http_timeout"], server_budget + 1.0)
                self.assertEqual(
                    rpc["http_timeout"] - rpc["timeout"], 1.0,
                )

    def test_non_finite_budget_is_rejected_before_ipc(self):
        for timeout in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(timeout=timeout):
                client = self._client()
                with self.assertRaisesRegex(ValueError, "must be finite"):
                    client.wait_kv_pages_ready(
                        "kv_cache", "session", [11], timeout=timeout,
                    )
                client._send_request.assert_not_called()


class TestStrictGlobalParamsClientAPI(unittest.TestCase):
    @staticmethod
    def _client(response=None):
        from unittest import mock

        client = object.__new__(MemoryManagerClient)
        client._send_request_strict = mock.Mock(return_value=response)
        client._global_param_location_keys = mock.Mock(return_value=["cpu"])
        client._global_param_location_keys_strict = mock.Mock(
            return_value=["cpu"]
        )
        client.release_tmp_cache = mock.Mock(return_value=True)
        return client

    @classmethod
    def _read_client(cls, source, *, field="history_ids"):
        allocation = AllocationInfo(
            tensor_name="history-buffer",
            offset=0,
            size=source.nbytes,
            dtype=source.dtype,
            shape=tuple(source.shape),
        ).to_dict()
        client = cls._client(response=[[field, [allocation]]])
        client.global_params_lock = threading.RLock()
        client.global_params_info = {
            "history_info": {
                "history-buffer": (source, None),
            },
        }
        client._owned_device_keys = []
        client._mm_to_client_ordinal_remap = {}
        return client

    def test_allocate_returns_immutable_tuples_over_the_legacy_wire(self):
        client = self._client(response=([7, 8], [9]))

        result = client.allocate_pages_strict(
            "kv_cache", [101, 102], 1,
            req_id="request", session_id="session",
            copy_last_page=True, blocking=True, timeout=120.0,
        )

        self.assertEqual(
            result,
            PageAllocationResult(matched=(7, 8), new=(9,)),
        )
        client._send_request_strict.assert_called_once_with(
            "alloc_global_params_by_page_ids",
            http_timeout=180.0,
            name="kv_cache",
            paged_hash_ids=[101, 102],
            alloc_num=1,
            last_page_need_copy=True,
            req_id="request",
            session_id="session",
            target_device_keys=["cpu"],
            blocking=True,
            timeout=120.0,
        )
        client.release_tmp_cache.assert_not_called()

    def test_allocate_blocking_default_preserves_legacy_deadlines(self):
        client = self._client(response=([], [9]))

        client.allocate_pages_strict(
            "kv_cache", [], 1,
            req_id="request", session_id="session", blocking=True,
        )

        rpc = client._send_request_strict.call_args.kwargs
        self.assertEqual(rpc["timeout"], 540.0)
        self.assertEqual(rpc["http_timeout"], 600.0)

    def test_allocate_blocking_zero_is_a_fail_fast_operation_budget(self):
        client = self._client(response=([], [9]))

        client.allocate_pages_strict(
            "kv_cache", [], 1,
            req_id="request", session_id="session",
            blocking=True, timeout=0.0,
        )

        rpc = client._send_request_strict.call_args.kwargs
        self.assertEqual(rpc["timeout"], 0.0)
        self.assertEqual(rpc["http_timeout"], 60.0)

    def test_allocate_blocking_rejects_invalid_operation_budgets(self):
        for timeout in (
            -0.1, float("nan"), float("inf"), float("-inf"),
        ):
            with self.subTest(timeout=timeout):
                client = self._client(response=([], [9]))
                with self.assertRaisesRegex(
                    ValueError, "finite and non-negative",
                ):
                    client.allocate_pages_strict(
                        "kv_cache", [], 1,
                        req_id="request", session_id="session",
                        blocking=True, timeout=timeout,
                    )
                client._send_request_strict.assert_not_called()
                client.release_tmp_cache.assert_not_called()

        for timeout in (True, "not-a-timeout", object()):
            with self.subTest(timeout=timeout):
                client = self._client(response=([], [9]))
                with self.assertRaises(ValueError):
                    client.allocate_pages_strict(
                        "kv_cache", [], 1,
                        req_id="request", session_id="session",
                        blocking=True, timeout=timeout,
                    )
                client._send_request_strict.assert_not_called()
                client.release_tmp_cache.assert_not_called()

    def test_allocate_nonblocking_deadlines_are_unchanged(self):
        for timeout, expected_transport in ((None, 35.0), (12.5, 12.5)):
            with self.subTest(timeout=timeout):
                client = self._client(response=([], [9]))
                client.allocate_pages_strict(
                    "kv_cache", [], 1,
                    req_id="request", session_id="session",
                    blocking=False, timeout=timeout,
                )
                rpc = client._send_request_strict.call_args.kwargs
                self.assertEqual(rpc["timeout"], 0.0)
                self.assertEqual(rpc["http_timeout"], expected_transport)

    def test_allocate_cleanup_failure_never_replaces_primary_error(self):
        primary = MemoryManagerTransportError(
            "alloc_global_params_by_page_ids", "injected transport failure"
        )
        client = self._client()
        client._send_request_strict.side_effect = primary
        client.release_tmp_cache.side_effect = RuntimeError("cleanup failed")

        with self.assertRaises(MemoryManagerTransportError) as caught:
            client.allocate_pages_strict(
                "kv_cache", [], 1, req_id="request", session_id="session"
            )

        self.assertIs(caught.exception, primary)
        client.release_tmp_cache.assert_called_once_with(
            req_id="request", session_id="session"
        )

    def test_allocate_rejects_malformed_success_and_cleans_up(self):
        client = self._client(response=([7], None))

        with self.assertRaises(MemoryManagerProtocolError) as caught:
            client.allocate_pages_strict(
                "kv_cache", [101], 0, req_id="request"
            )

        self.assertIsInstance(caught.exception.__cause__, TypeError)
        client.release_tmp_cache.assert_called_once_with(
            req_id="request", session_id=None
        )

    def test_strict_read_fills_and_confirms_exact_preallocated_rows(self):
        source = torch.tensor([11, 12, 13, 14], dtype=torch.int32)
        destination = torch.full((4,), -1, dtype=torch.int32)
        client = self._read_client(source)

        result = client.get_global_params_strict(
            "history_info",
            req_id="request",
            page_ids=[901],
            sub_names_list=[["history_ids"]],
            start_len=0,
            end_len=4,
            tensor_buffer={"history_ids": destination},
            timeout=4.0,
        )

        self.assertEqual(set(result), {"history_ids"})
        self.assertIs(result["history_ids"], destination)
        torch.testing.assert_close(destination, source)
        client.release_tmp_cache.assert_not_called()
        request = client._send_request_strict.call_args
        self.assertEqual(request.args, ("get_global_params",))
        self.assertTrue(request.kwargs["blocking"])
        self.assertLess(request.kwargs["timeout"], request.kwargs["http_timeout"])

    def test_strict_read_rejects_partial_preallocated_rows_and_cleans_up(self):
        source = torch.tensor([11, 12], dtype=torch.int32)
        destination = torch.full((3,), -1, dtype=torch.int32)
        client = self._read_client(source)

        with self.assertRaisesRegex(
            MemoryManagerProtocolError, "row mismatch"
        ):
            client.get_global_params_strict(
                "history_info",
                req_id="request",
                page_ids=[901],
                tensor_buffer={"history_ids": destination},
            )

        self.assertEqual(destination.tolist(), [-1, -1, -1])
        client.release_tmp_cache.assert_called_once_with(
            req_id="request", session_id=None
        )

    def test_strict_read_preserves_transport_and_remote_errors(self):
        failures = (
            MemoryManagerTransportError(
                "get_global_params", "injected transport failure"
            ),
            MemoryManagerRemoteError(
                "get_global_params", {"success": False, "error": "remote"}
            ),
        )
        for primary in failures:
            with self.subTest(error=type(primary).__name__):
                client = self._client()
                client._send_request_strict.side_effect = primary
                with self.assertRaises(type(primary)) as caught:
                    client.get_global_params_strict(
                        "history_info",
                        req_id="request",
                        page_ids=[901],
                    )
                self.assertIs(caught.exception, primary)
                client.release_tmp_cache.assert_called_once_with(
                    req_id="request", session_id=None
                )

    def test_strict_read_rejects_malformed_success_and_cleans_up(self):
        client = self._client(response={"history_ids": []})

        with self.assertRaises(MemoryManagerProtocolError):
            client.get_global_params_strict(
                "history_info",
                req_id="request",
                page_ids=[901],
            )

        client.release_tmp_cache.assert_called_once_with(
            req_id="request", session_id=None
        )

    def test_allocate_page_intent_is_the_single_backend_adapter(self):
        from unittest import mock

        client = self._client()
        client.allocate_pages_strict = mock.Mock(return_value=
            PageAllocationResult(matched=(7, 8), new=(9,)))
        intent = PageAllocationIntent(
            read_page_ids=(101,),
            cow_source_page_id=102,
            private_pages=1,
        )

        assignment = client.allocate_page_intent(
            "kv_cache", intent,
            req_id="request", session_id="session", blocking=True,
            timeout=10.0,
        )

        self.assertEqual(
            assignment,
            PageSlotAssignment(
                read_slots=(7,), cow_slot=8, private_slots=(9,),
            ),
        )
        client.allocate_pages_strict.assert_called_once_with(
            "kv_cache", [101, 102], 1,
            req_id="request",
            session_id="session",
            copy_last_page=True,
            blocking=True,
            timeout=10.0,
        )
        client.release_tmp_cache.assert_not_called()

    def test_allocate_page_intent_releases_a_semantic_miss(self):
        from unittest import mock

        client = self._client()
        client.allocate_pages_strict = mock.Mock(return_value=
            PageAllocationResult(matched=(7,), new=(9,)))
        intent = PageAllocationIntent(
            read_page_ids=(101, 102), private_pages=1,
        )

        with self.assertRaises(PageAllocationMissError):
            client.allocate_page_intent(
                "kv_cache", intent,
                req_id="request", session_id="session",
            )

        client.release_tmp_cache.assert_called_once_with(
            req_id="request", session_id="session",
        )

    def test_wait_returns_ready_timeout_and_locally_derived_missing(self):
        client = self._client(response={
            "ready": [11],
            "timeout": [13],
        })

        result = client.wait_pages_ready_strict(
            "kv_cache", "session", [11, 12, 13], timeout=4.0
        )

        self.assertEqual(
            result,
            PagesReadyResult(
                ready=(11,), timed_out=(13,), missing=(12,)
            ),
        )
        self.assertFalse(result.all_ready)
        self.assertEqual(result.blocked, (13, 12))
        client._send_request_strict.assert_called_once_with(
            "wait_kv_pages_ready",
            name="kv_cache",
            session_id="session",
            page_ids=[11, 12, 13],
            timeout=4.0,
            http_timeout=5.0,
        )

    def test_wait_rejects_a_page_classified_more_than_requested(self):
        client = self._client(response={
            "ready": [11],
            "timeout": [11],
        })

        with self.assertRaises(MemoryManagerProtocolError) as caught:
            client.wait_pages_ready_strict(
                "kv_cache", "session", [11], timeout=1.0
            )

        self.assertIsInstance(caught.exception.__cause__, ValueError)

    def test_history_plan_is_strict_and_typed(self):
        client = self._client(response={
            "exists": True,
            "page_size": 64,
            "total_len": 65,
            "storage_page_ids": [101, 102],
            "resolved_start_len": 0,
            "resolved_end_len": 65,
            "start_in_page": 0,
            "end_in_page": 1,
            "extra_metadata": {"model": "test"},
        })

        plan = client.get_history_plan_strict(
            "session", start_len=0, end_len=65,
        )

        self.assertEqual(plan.storage_page_ids, (101, 102))
        self.assertEqual(plan.param_name, "history_info")
        self.assertEqual(plan.row_count, 65)
        self.assertEqual(plan.extra_metadata, {"model": "test"})
        client._send_request_strict.assert_called_once_with(
            "get_history_page_plan",
            param_name="history_info",
            session_id="session",
            start_len=0,
            end_len=65,
        )

    def test_history_transport_error_is_not_reclassified_as_new_session(self):
        client = self._client()
        primary = MemoryManagerTransportError(
            "get_history_page_plan", "injected history transport failure",
        )
        client._send_request_strict.side_effect = primary

        with self.assertRaises(MemoryManagerTransportError) as caught:
            client.get_history_plan_strict("session")

        self.assertIs(caught.exception, primary)

    def test_history_missing_session_remains_a_typed_domain_result(self):
        client = self._client(response={"exists": False})

        with self.assertRaises(HistorySessionMissingError):
            client.get_history_plan_strict("session")

    def test_read_history_snapshot_uses_storage_relative_offsets(self):
        from unittest import mock

        client = self._client()
        client.get_global_params_strict = mock.Mock(return_value={
            "input_ids": [1, 2, 3, 4],
            "hash_ids": [11, 12, 13, 14],
        })
        plan = HistorySessionPlan.from_wire("session", {
            "exists": True,
            "page_size": 64,
            "total_len": 100,
            "storage_page_ids": [902],
            "resolved_start_len": 66,
            "resolved_end_len": 70,
            "start_in_page": 2,
            "end_in_page": 6,
            "extra_metadata": {},
        })
        client.get_history_plan_strict = mock.Mock(return_value=plan)

        snapshot = client.read_history_snapshot(
            plan, ("input_ids", "hash_ids"), req_id="request", tolist=True,
        )

        self.assertEqual(snapshot.field("hash_ids"), [11, 12, 13, 14])
        client.get_global_params_strict.assert_called_once_with(
            "history_info",
            req_id="request",
            sub_names_list=[["input_ids", "hash_ids"]],
            session_id="session",
            page_ids=[902],
            last_page_need_copy=False,
            start_len=2,
            end_len=6,
            tensor_buffer=None,
            tolist=True,
            timeout=mock.ANY,
        )
        client.get_history_plan_strict.assert_called_once_with(
            "session",
            start_len=66,
            end_len=70,
            param_name="history_info",
            timeout=mock.ANY,
        )

    def test_read_history_snapshot_uses_the_plan_bound_pool(self):
        from unittest import mock

        client = self._client()
        client.get_global_params_strict = mock.Mock(
            return_value=[11, 12, 13, 14]
        )
        plan = HistorySessionPlan.from_wire(
            "session",
            {
                "exists": True,
                "page_size": 64,
                "total_len": 4,
                "storage_page_ids": [902],
                "resolved_start_len": 0,
                "resolved_end_len": 4,
                "start_in_page": 0,
                "end_in_page": 4,
                "extra_metadata": {},
            },
            param_name="custom_history",
        )
        client.get_history_plan_strict = mock.Mock(return_value=plan)

        client.read_history_snapshot(
            plan,
            ("hash_ids",),
            req_id="request",
        )

        self.assertEqual(
            client.get_global_params_strict.call_args.args[0],
            "custom_history",
        )

    def test_history_snapshot_detects_post_read_plan_mutations(self):
        from unittest import mock

        plan = HistorySessionPlan.from_wire("session", {
            "exists": True,
            "page_size": 64,
            "total_len": 70,
            "storage_page_ids": [901, 902],
            "resolved_start_len": 0,
            "resolved_end_len": 70,
            "start_in_page": 0,
            "end_in_page": 6,
            "extra_metadata": {"version": 1},
        })
        mutations = {
            "same-length page replacement": HistorySessionPlan.from_wire(
                "session", {
                    "exists": True,
                    "page_size": 64,
                    "total_len": 70,
                    "storage_page_ids": [901, 903],
                    "resolved_start_len": 0,
                    "resolved_end_len": 70,
                    "start_in_page": 0,
                    "end_in_page": 6,
                    "extra_metadata": {"version": 1},
                },
            ),
            "append": HistorySessionPlan.from_wire("session", {
                "exists": True,
                "page_size": 64,
                "total_len": 71,
                "storage_page_ids": [901, 902],
                "resolved_start_len": 0,
                "resolved_end_len": 70,
                "start_in_page": 0,
                "end_in_page": 6,
                "extra_metadata": {"version": 1},
            }),
            "truncate": HistorySessionPlan.from_wire("session", {
                "exists": True,
                "page_size": 64,
                "total_len": 69,
                "storage_page_ids": [901, 902],
                "resolved_start_len": 0,
                "resolved_end_len": 69,
                "start_in_page": 0,
                "end_in_page": 5,
                "extra_metadata": {"version": 1},
            }),
        }

        for label, current in mutations.items():
            with self.subTest(label=label):
                client = self._client()
                client.get_global_params_strict = mock.Mock(
                    return_value=list(range(70))
                )
                client.get_history_plan_strict = mock.Mock(
                    return_value=current
                )
                with self.assertRaises(HistorySnapshotChangedError):
                    client.read_history_snapshot(
                        plan, ("hash_ids",), req_id="request", tolist=True,
                    )
                client.release_tmp_cache.assert_called_once_with(
                    req_id="request", session_id="session"
                )

    def test_remote_failure_keeps_the_original_response(self):
        client = object.__new__(MemoryManagerClient)
        client.role_name = "test"
        client.instance_id = "test-instance"
        response = {"success": False, "error": "injected remote failure"}

        with self.assertRaises(MemoryManagerRemoteError) as caught:
            client._parse_result(
                response,
                "wait_kv_pages_ready",
                time.monotonic(),
                raise_on_error=True,
            )

        self.assertIs(caught.exception.response, response)

    def test_transport_failure_is_typed_and_preserves_its_cause(self):
        from types import SimpleNamespace
        from unittest import mock

        client = object.__new__(MemoryManagerClient)
        client._mm_ipc_path = "/tmp/test-mm.ipc"
        socket = mock.Mock()
        poller = mock.Mock()
        poller.poll.return_value = []
        client._tls = SimpleNamespace(poller=poller)
        client._get_tls_dealer = mock.Mock(return_value=socket)
        client._drop_tls_dealer = mock.Mock()
        client._build_request_data = mock.Mock(return_value={})

        with self.assertRaises(MemoryManagerTransportError) as caught:
            client._send_request_strict("wait_kv_pages_ready", http_timeout=0.1)

        self.assertIsInstance(caught.exception.__cause__, TimeoutError)


class TestRemoteStagingDeviceDiscovery(unittest.TestCase):
    def test_visible_cuda_devices_do_not_depend_on_tmp_hbm_capacity(self):
        from unittest import mock
        from omni_flow.data_flow.memory_manager import (
            _visible_remote_staging_devices,
        )

        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.device_count", return_value=2),
        ):
            self.assertEqual(
                [str(device) for device in
                 _visible_remote_staging_devices("cuda")],
                ["cuda:0", "cuda:1"],
            )
        # Non-CUDA backends do not accidentally allocate CUDA arenas.
        self.assertEqual(_visible_remote_staging_devices("npu"), [])

    def test_ssd_prefix_can_be_configured_without_import_time_environment(self):
        import omni_flow.data_flow.ipc_meta as ipc_meta

        previous = ipc_meta._SSD_PREFIX
        try:
            ipc_meta.configure_ssd_prefix("/tmp/../tmp/omni-flow-l3")
            self.assertEqual(
                ipc_meta._get_share_file_name("ssd", "page-buffer"),
                "/tmp/omni-flow-l3/page-buffer.bin",
            )
        finally:
            ipc_meta._SSD_PREFIX = previous


class TestGlobalParamsMutationAck(unittest.TestCase):
    @staticmethod
    def _client_with_ack(ack):
        from unittest import mock

        client = object.__new__(MemoryManagerClient)
        client._send_request = mock.Mock(return_value=ack)
        client._global_param_location_keys = mock.Mock(return_value=[])
        client.local_mem_pool_dict = {}
        return client

    @staticmethod
    def _append(client):
        return client.append_to_global_parameters(
            "history_info", "session", "request",
            {"ids": torch.tensor([1, 2], dtype=torch.int32)},
        )

    def test_clients_require_exact_success_ack(self):
        client = self._client_with_ack(True)
        self.assertIs(
            client.publish_global_params(
                "kv_cache", "session", "request", [1], [2], 0, 8,
            ),
            True,
        )
        self.assertIs(self._append(client), True)

        for failed_ack in (None, False, {}, {"success": True}):
            client._send_request.return_value = failed_ack
            with self.subTest(operation="publish", ack=failed_ack), \
                    self.assertRaisesRegex(RuntimeError, "did not acknowledge"):
                client.publish_global_params(
                    "kv_cache", "session", "request", [1], [2], 0, 8,
                )
            with self.subTest(operation="append", ack=failed_ack), \
                    self.assertRaisesRegex(RuntimeError, "did not acknowledge"):
                self._append(client)

    def test_transport_timeout_is_not_converted_to_success(self):
        client = self._client_with_ack(True)
        client._send_request.side_effect = TimeoutError("injected MM timeout")
        with self.assertRaisesRegex(TimeoutError, "injected MM timeout"):
            client.publish_global_params(
                "kv_cache", "session", "request", [1], [2], 0, 8,
            )
        with self.assertRaisesRegex(TimeoutError, "injected MM timeout"):
            self._append(client)

    def test_mutations_use_offload_aware_transport_deadline(self):
        from unittest import mock

        client = self._client_with_ack(True)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OMNI_FLOW_MM_GLOBAL_PARAM_MUTATION_TIMEOUT_S", None)
            client.publish_global_params(
                "kv_cache", "session", "request", [1], [2], 0, 8,
            )
            self.assertEqual(
                client._send_request.call_args.kwargs["http_timeout"], 65.0
            )
            self._append(client)
            self.assertEqual(
                client._send_request.call_args.kwargs["http_timeout"], 65.0
            )

        with mock.patch.dict(
            os.environ,
            {"OMNI_FLOW_MM_GLOBAL_PARAM_MUTATION_TIMEOUT_S": "75"},
        ):
            self._append(client)
            self.assertEqual(
                client._send_request.call_args.kwargs["http_timeout"], 75.0
            )

    def test_invalid_mutation_deadline_fails_closed(self):
        from unittest import mock

        client = self._client_with_ack(True)
        for invalid in ("invalid", "nan", "4.9"):
            with self.subTest(value=invalid), mock.patch.dict(
                os.environ,
                {"OMNI_FLOW_MM_GLOBAL_PARAM_MUTATION_TIMEOUT_S": invalid},
            ), self.assertRaisesRegex(ValueError, "finite number >= 5"):
                self._append(client)

    def test_server_defers_notify_until_metadata_ack(self):
        from types import SimpleNamespace
        from unittest import mock

        from omni_flow.data_flow.global_params_memory_pool.memory_pool import (
            GlobalParamsPoolMixin,
        )

        captured = {}

        def publish_pending(*_args, **kwargs):
            captured["on_success"] = kwargs["on_meta_published"]
            return False

        server = object.__new__(GlobalParamsPoolMixin)
        server._get_slots_manager = mock.Mock(return_value=SimpleNamespace(
            publish=mock.Mock(side_effect=publish_pending),
        ))
        server._submit_notify = mock.Mock()
        subscriber = ("10.0.0.2", 7002, "/tmp/mm.sock", "decode")
        server.global_params_meta_manager = mock.Mock()
        server.global_params_meta_manager.get_session_subscribers.return_value = [
            subscriber
        ]

        self.assertIs(
            GlobalParamsPoolMixin.publish_global_params(
                server, "role", "instance", "kv_cache", "session",
                "request", [1], [2], 0, 8,
            ),
            False,
        )
        server._submit_notify.assert_not_called()

        captured["on_success"]()
        server._submit_notify.assert_called_once_with(
            "kv_cache", "session", 0, 8,
            publisher_role="role", page_ids=[1],
            subscriber_snapshot=(subscriber,),
        )

    def test_server_mutations_return_concrete_ack(self):
        from contextlib import nullcontext
        from types import SimpleNamespace
        from unittest import mock

        from omni_flow.data_flow.global_params_memory_pool.memory_pool import (
            GlobalParamsPoolMixin,
        )
        from omni_flow.data_flow.global_params_memory_pool.paged_memory import (
            PAGE_MEMORY_DEFAULT_KEY,
        )
        from omni_flow.data_flow.tmp_buffer_memory_pool.memory_pool import (
            AllocationInfo,
        )

        server = object.__new__(GlobalParamsPoolMixin)
        def publish_with_meta_ack(*_args, **kwargs):
            kwargs["on_meta_published"]()
            return True

        publish_slots = SimpleNamespace(
            publish=mock.Mock(side_effect=publish_with_meta_ack)
        )
        server._get_slots_manager = mock.Mock(return_value=publish_slots)
        server._submit_notify = mock.Mock()
        server.global_params_meta_manager = mock.Mock()
        server.global_params_meta_manager.get_session_subscribers.return_value = []
        self.assertIs(
            GlobalParamsPoolMixin.publish_global_params(
                server, "role", "instance", "kv_cache", "session",
                "request", [1], [2], 0, 8,
            ),
            True,
        )
        server._submit_notify.assert_called_once_with(
            "kv_cache", "session", 0, 8,
            publisher_role="role", page_ids=[1],
            subscriber_snapshot=(),
        )

        source = torch.tensor([3, 4], dtype=torch.int32)
        destination = torch.zeros(4, dtype=torch.int32)
        append_slots = SimpleNamespace(
            page_size=4,
            free_page_ids=mock.Mock(),
            match_or_alloc=mock.Mock(return_value=(
                [],
                [7],
                {
                    ((PAGE_MEMORY_DEFAULT_KEY,), 7,
                     (PAGE_MEMORY_DEFAULT_KEY,)): [destination],
                },
            )),
            publish=mock.Mock(side_effect=publish_with_meta_ack),
            free_slots=mock.Mock(),
        )
        server._get_slots_manager = mock.Mock(return_value=append_slots)
        server.get_session_lock = mock.Mock(return_value=nullcontext())
        server._get_global_params_page_ids = mock.Mock(
            return_value=([], [101], 0, None, None),
        )
        server._rename_page_memroy_key = mock.Mock(
            return_value=PAGE_MEMORY_DEFAULT_KEY,
        )
        allocation = AllocationInfo(
            tensor_name="",
            offset=0,
            size=source.nbytes,
            dtype=source.dtype,
            shape=tuple(source.shape),
            value=source.tolist(),
        ).to_dict()
        self.assertIs(
            GlobalParamsPoolMixin.append_to_global_parameters(
                server, "role", "instance", "history_info", "session",
                "request", {PAGE_MEMORY_DEFAULT_KEY: allocation},
            ),
            True,
        )
        self.assertTrue(torch.equal(destination[:2], source))

    def test_partial_append_notifies_a_fresh_immutable_page(self):
        from contextlib import nullcontext
        from types import SimpleNamespace

        from omni_flow.data_flow.global_params_memory_pool.memory_pool import (
            GlobalParamsPoolMixin,
        )
        from omni_flow.data_flow.global_params_memory_pool.paged_memory import (
            PAGE_MEMORY_DEFAULT_KEY,
        )

        server = object.__new__(GlobalParamsPoolMixin)
        server._submit_notify = mock.Mock()
        server.global_params_meta_manager = mock.Mock()
        server.global_params_meta_manager.get_session_subscribers.return_value = []
        server.get_session_lock = mock.Mock(return_value=nullcontext())
        server._get_global_params_page_ids = mock.Mock(
            return_value=([55], [101], 1, None, None),
        )
        server._rename_page_memroy_key = mock.Mock(
            return_value=PAGE_MEMORY_DEFAULT_KEY,
        )

        destination = torch.tensor([10, 0, 0, 0], dtype=torch.int32)

        def publish_with_meta_ack(*_args, **kwargs):
            kwargs["on_meta_published"]()
            return True

        slots = SimpleNamespace(
            page_size=4,
            free_page_ids=mock.Mock(),
            match_or_alloc=mock.Mock(return_value=(
                [55], [7], {
                    ((PAGE_MEMORY_DEFAULT_KEY,), 7,
                     (PAGE_MEMORY_DEFAULT_KEY,)): [destination],
                },
            )),
            publish=mock.Mock(side_effect=publish_with_meta_ack),
            free_slots=mock.Mock(),
        )
        server._get_slots_manager = mock.Mock(return_value=slots)
        source = torch.tensor([20], dtype=torch.int32)
        allocation = AllocationInfo(
            tensor_name="",
            offset=0,
            size=source.nbytes,
            dtype=source.dtype,
            shape=tuple(source.shape),
            value=source.tolist(),
        ).to_dict()

        self.assertIs(
            GlobalParamsPoolMixin.append_to_global_parameters(
                server, "role", "instance", "history_info", "session",
                "request", {PAGE_MEMORY_DEFAULT_KEY: allocation},
                start_idx=1,
            ),
            True,
        )
        self.assertEqual(destination.tolist(), [10, 20, 0, 0])
        server._submit_notify.assert_called_once_with(
            "history_info", "session", 1, 2,
            publisher_role="role", page_ids=[101],
            subscriber_snapshot=(),
        )
        self.assertEqual(slots.publish.call_args.args[:2], ([7], [101]))
        self.assertEqual(slots.publish.call_args.kwargs["clear_page_ids"], [55])


class TestGlobalParamsStartupTimeouts(unittest.TestCase):
    def test_large_layout_startup_rpcs_use_explicit_timeouts(self):
        from unittest import mock

        client = object.__new__(MemoryManagerClient)
        client._send_request = mock.Mock(side_effect=[1828, True])

        assert client.get_page_count("kv_cache") == 1828
        assert client.global_params_final_handle() is True
        assert client._send_request.call_args_list == [
            mock.call("get_page_count", name="kv_cache", http_timeout=5.0),
            mock.call("global_params_final_handle", http_timeout=120.0),
        ]

    def test_page_count_retries_only_a_missing_read_response(self):
        from unittest import mock

        client = object.__new__(MemoryManagerClient)
        client._send_request = mock.Mock(side_effect=[None, 1828])
        with mock.patch("time.sleep"):
            assert client.get_page_count("kv_cache", timeout=10.0) == 1828
        assert client._send_request.call_count == 2


class TestMemoryManagerClientLifecycle(unittest.TestCase):
    def test_close_stops_only_a_client_owned_transport_once(self):
        from types import SimpleNamespace

        client = object.__new__(MemoryManagerClient)
        client._closed = False
        client._owns_http_server = True
        client.http_server = mock.Mock()
        dealer = mock.Mock()
        client._tls = SimpleNamespace(dealer=dealer, poller=mock.Mock())

        client.close()
        client.close()

        client.http_server.stop.assert_called_once_with()
        dealer.close.assert_called_once_with(linger=0)

    def test_closed_client_cannot_recreate_a_dealer(self):
        from types import SimpleNamespace

        client = object.__new__(MemoryManagerClient)
        client._closed = True
        client._tls = SimpleNamespace(dealer=None, poller=None)

        with self.assertRaisesRegex(RuntimeError, "is closed"):
            client._get_tls_dealer()

    def test_constructor_rpc_failure_does_not_start_owned_server(self):
        with mock.patch.dict(
            os.environ,
            {"__OMNI_FLOW_ROLE__": "test-role"},
            clear=False,
        ), mock.patch(
            "omni_flow.data_flow.memory_manager_client.ZmqServer"
        ) as server_cls, mock.patch.object(
            MemoryManagerClient,
            "get_all_buffer_tensor",
            side_effect=RuntimeError("initial metadata failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "initial metadata failed"):
                MemoryManagerClient()

        server_cls.assert_not_called()

    def test_close_preserves_a_shared_role_transport(self):
        client = object.__new__(MemoryManagerClient)
        client._closed = False
        client._owns_http_server = False
        client.http_server = mock.Mock()

        client.close()

        client.http_server.stop.assert_not_called()


class TestGlobalParamsTensorBufferKeys(unittest.TestCase):
    def _client_with_result(self, result):
        from unittest import mock

        client = object.__new__(MemoryManagerClient)
        client._send_request = mock.Mock(return_value=result)
        client._global_param_location_keys = mock.Mock(return_value=[])
        return client

    def test_single_named_history_destination_keeps_its_key(self):
        field = "history_input_embs"
        client = self._client_with_result([[field, []]])
        destination = torch.empty((2, 4))

        result = client.get_global_params(
            "history_info", req_id="r", session_id="s",
            sub_names_list=[[field]], tensor_buffer={field: destination},
        )

        assert result == []

    def test_single_legacy_full_result_can_alias_named_destination(self):
        from omni_flow.data_flow.global_params_memory_pool.paged_memory import (
            PAGE_MEMORY_DEFAULT_KEY,
        )

        client = self._client_with_result([[PAGE_MEMORY_DEFAULT_KEY, []]])
        destination = torch.empty((2, 4))

        result = client.get_global_params(
            "history_info", req_id="r", session_id="s",
            tensor_buffer={"history_input_embs": destination},
        )

        assert result == []


class TestReassignTmpCacheRefs(unittest.TestCase):
    """测试 ``reassign_tmp_cache_refs`` —— DynamicBatching 合批聚合块的引用转移。

    背景
    ----
    合批 forward（如 ``embedding_lookup``）用临时 ``batch_rid`` 向引擎申请一块聚合
    输出（embs / input_ids），再零拷贝切片分发给 N 个成员请求（各自 gc_id）。这些
    切片与聚合块是别名关系，聚合块物理内存须存活到所有成员请求的下游 copy 完成。
    若 forward 内直接 ``release_tmp_cache(batch_rid)`` 释放唯一引用，下游随后读到脏
    数据（use-after-free）。

    ``reassign_tmp_cache_refs`` 在服务端原子「先加后减」把聚合块所有权从 batch_rid
    转移到各成员 RequestKey：去重请求键 → 母块对每个唯一请求 add_ref + 记
    rid_record → release batch_rid。引用计数全程 ≥1，无归零窗口；之后各请求按
    相同 RequestKey release，最后一个归零才真正回收。

    覆盖：
      6.1  基本转移：batch_rid 的聚合块引用转移到 N 个成员 rid，ref==N，batch_rid 记录清除
      6.2  各成员 rid 独立持有：逐个 release_tmp_cache 各 -1，最后一个归零才释放内存
      6.3  RequestKey 去重：重复请求只 +1 一次（避免引用残留、内存永不释放）
      6.4  数据存活：转移后聚合块仍可读到原数据（未被回收），切片别名有效
      6.5  无 rid_record（batch_rid 不存在）：no-op，不抛异常
      6.6  空成员列表：直接释放 batch_rid，等价 release
    """

    @classmethod
    def setUpClass(cls):
        cls.mm = _start_mm(cpu_capacity_gb=_CPU_BUF_GB)
        cls.client = _make_client(cls.mm)

    @classmethod
    def tearDownClass(cls):
        _stop_mm(cls.mm)

    # -- 辅助：从 MM 服务端 rid_record 取某 req_id 持有的 (device, alloc_info) 列表 --
    def _server_records(self, req_id, session_id):
        key = (self.client.role_name, self.client.instance_id, session_id, req_id)
        with self.mm.local_mem_pool_rid_record_lock:
            return list(self.mm.local_mem_pool_rid_record.get(key, []))

    # -- 辅助：读服务端 pool 对某 alloc_info.offset 的引用计数（0 表示已释放）--
    def _server_ref_count(self, device, alloc_info):
        pool = self.mm.local_mem_pool_dict[device]
        with pool._lock:
            return pool._ref_counts.get(alloc_info.offset, 0)

    @staticmethod
    def _members(count, session_id="member-session"):
        return [
            RequestKey(session_id, f"gc_{uuid.uuid4().hex}")
            for _ in range(count)
        ]

    # -----------------------------------------------------------------------
    # 6.1  基本转移：聚合块引用从 batch_rid 转移到 N 个成员 rid
    # -----------------------------------------------------------------------

    def test_6_1_basic_reassign_refcount(self):
        """reassign 后聚合块 ref==N（N 个成员各 1），batch_rid 自己的记录被清除。"""
        batch_rid = f"batch_{uuid.uuid4().hex}"
        members = self._members(3)

        # 用 batch_rid 分配一块聚合 buffer（模拟引擎在 rid_record[batch_rid] 下登记）
        self.client.create_output(
            param_name="embs", req_id=batch_rid,
            shape=(8, 16), dtype=torch.float32, device="cpu", session_id="",
        )
        recs = self._server_records(batch_rid, "")
        self.assertEqual(len(recs), 1, "batch_rid should hold exactly one alloc record")
        _pname, device, alloc_info, _sid = recs[0]
        # 分配后 ref == 1（仅 batch_rid 持有）
        self.assertEqual(self._server_ref_count(device, alloc_info), 1)

        # 转移：先加后减
        self.client.reassign_tmp_cache_refs(batch_rid, members)

        # batch_rid 的记录应被清除（release_tmp_cache 内 del key）
        self.assertEqual(
            len(self._server_records(batch_rid, "")), 0,
            "batch_rid rid_record should be cleared after reassign",
        )
        # 聚合块 ref 应等于成员数（每成员各持 1），块未被回收
        self.assertEqual(
            self._server_ref_count(device, alloc_info), len(members),
            f"aggregate block ref should be {len(members)} after reassign",
        )
        # 每个成员 rid 的 rid_record 各含一条该块的记录
        for member in members:
            mrecs = self._server_records(member.gc_id, member.session_id)
            self.assertEqual(len(mrecs), 1,
                             f"member {member} should hold exactly one record")
            self.assertEqual(mrecs[0][2].offset, alloc_info.offset,
                             "member record should point to the aggregate block")

        # 清理：逐个 release
        for member in members:
            self.client.release_tmp_cache(
                req_id=member.gc_id, session_id=member.session_id,
            )

    # -----------------------------------------------------------------------
    # 6.2  各成员 rid 独立持有：最后一个 release 才真正释放
    # -----------------------------------------------------------------------

    def test_6_2_release_until_last(self):
        """逐个 release_tmp_cache，每次 ref -1，最后一个归零块才真正释放。"""
        batch_rid = f"batch_{uuid.uuid4().hex}"
        members = self._members(4)

        self.client.create_output(
            param_name="embs", req_id=batch_rid,
            shape=(4, 8), dtype=torch.float32, device="cpu", session_id="",
        )
        _pname, device, alloc_info, _sid = self._server_records(batch_rid, "")[0]
        self.client.reassign_tmp_cache_refs(batch_rid, members)

        n = len(members)
        self.assertEqual(self._server_ref_count(device, alloc_info), n)
        # 逐个释放，验证引用递减
        for i, member in enumerate(members):
            self.client.release_tmp_cache(
                req_id=member.gc_id, session_id=member.session_id,
            )
            expected = n - (i + 1)
            self.assertEqual(
                self._server_ref_count(device, alloc_info), expected,
                f"after releasing {i + 1}/{n} members, ref should be {expected}",
            )
        # 全部释放后块归零（不在 _ref_counts 中）
        self.assertEqual(self._server_ref_count(device, alloc_info), 0,
                         "block should be fully released after all members release")

    # -----------------------------------------------------------------------
    # 6.3  RequestKey 去重：重复请求只 +1 一次
    # -----------------------------------------------------------------------

    def test_6_3_dedup_member_requests(self):
        """成员含重复 RequestKey 时，每个唯一请求只 add_ref 一次。"""
        batch_rid = f"batch_{uuid.uuid4().hex}"
        request_a, request_b = self._members(2)
        # 故意传入重复：a 出现 3 次，b 出现 2 次 → 去重后应为 {a, b}
        members = [request_a, request_a, request_b, request_a, request_b]

        self.client.create_output(
            param_name="embs", req_id=batch_rid,
            shape=(4, 4), dtype=torch.float32, device="cpu", session_id="",
        )
        _pname, device, alloc_info, _sid = self._server_records(batch_rid, "")[0]
        self.client.reassign_tmp_cache_refs(batch_rid, members)

        # 去重后唯一成员数 == 2，ref 应为 2（而非 5）
        self.assertEqual(
            self._server_ref_count(device, alloc_info), 2,
            "duplicate member requests must be deduped → ref==2, not 5",
        )
        # 每个唯一 rid 的 rid_record 恰好一条（与框架「每 gc_id release 一次」1:1 配平）
        self.assertEqual(len(self._server_records(
            request_a.gc_id, request_a.session_id,
        )), 1,
                         "rid_a should hold exactly one record despite 3 occurrences")
        self.assertEqual(len(self._server_records(
            request_b.gc_id, request_b.session_id,
        )), 1,
                         "rid_b should hold exactly one record despite 2 occurrences")

        # 关键回归：每个唯一 rid 各 release 一次即应把块归零（无残留引用）
        self.client.release_tmp_cache(
            req_id=request_a.gc_id, session_id=request_a.session_id,
        )
        self.client.release_tmp_cache(
            req_id=request_b.gc_id, session_id=request_b.session_id,
        )
        self.assertEqual(
            self._server_ref_count(device, alloc_info), 0,
            "after each unique rid releases once, block must be fully freed "
            "(no residual ref from duplicates)",
        )

    # -----------------------------------------------------------------------
    # 6.4  数据存活：转移后聚合块仍可读到原数据（未被回收）
    # -----------------------------------------------------------------------

    def test_6_4_data_survives_reassign(self):
        """reassign 不释放物理内存：转移后聚合块数据仍完好，切片别名有效。"""
        batch_rid = f"batch_{uuid.uuid4().hex}"
        members = self._members(2)
        shape = (6, 8)

        tensor = self.client.create_output(
            param_name="embs", req_id=batch_rid,
            shape=shape, dtype=torch.float32, device="cpu", session_id="",
        )
        # 写入可识别的数据：第 i 行全为 i
        for i in range(shape[0]):
            tensor[i].fill_(float(i))

        self.client.reassign_tmp_cache_refs(batch_rid, members)

        # 转移后块仍存活，原 tensor 视图数据未变（未被回收 / 覆盖）
        for i in range(shape[0]):
            self.assertTrue(
                torch.allclose(tensor[i], torch.full((shape[1],), float(i))),
                f"row {i} data should survive reassign (no UAF)",
            )

        for member in members:
            self.client.release_tmp_cache(
                req_id=member.gc_id, session_id=member.session_id,
            )

    # -----------------------------------------------------------------------
    # 6.5  batch_rid 无 rid_record：no-op，不抛异常
    # -----------------------------------------------------------------------

    def test_6_5_missing_batch_rid_noop(self):
        """对不存在的 batch_rid 调 reassign 应安全 no-op，不抛异常。"""
        missing_rid = f"never_allocated_{uuid.uuid4().hex}"
        members = self._members(2)
        # 不应抛出
        self.client.reassign_tmp_cache_refs(missing_rid, members)
        # 成员 rid 不应凭空获得任何记录
        for member in members:
            self.assertEqual(len(self._server_records(
                member.gc_id, member.session_id,
            )), 0,
                             "no records should be created for a missing batch_rid")

    # -----------------------------------------------------------------------
    # 6.6  空成员列表：等价于直接释放 batch_rid
    # -----------------------------------------------------------------------

    def test_6_6_empty_members_releases_batch(self):
        """成员列表为空时，batch_rid 自身被释放（无人接管 → 块归零）。"""
        batch_rid = f"batch_{uuid.uuid4().hex}"
        self.client.create_output(
            param_name="embs", req_id=batch_rid,
            shape=(4, 4), dtype=torch.float32, device="cpu", session_id="",
        )
        _pname, device, alloc_info, _sid = self._server_records(batch_rid, "")[0]
        self.assertEqual(self._server_ref_count(device, alloc_info), 1)

        self.client.reassign_tmp_cache_refs(batch_rid, [])

        # batch_rid 记录清除，块归零（无成员接管）
        self.assertEqual(len(self._server_records(batch_rid, "")), 0)
        self.assertEqual(self._server_ref_count(device, alloc_info), 0,
                         "with no members, batch block should be freed")

    def test_6_7_cross_session_members_release_with_terminal_request_keys(self):
        """合批源在空 session，成员引用必须登记到各自真实 session。"""
        batch_rid = f"batch_{uuid.uuid4().hex}"
        members = [
            RequestKey("session-a", f"gc_{uuid.uuid4().hex}"),
            RequestKey("session-b", f"gc_{uuid.uuid4().hex}"),
        ]
        self.client.create_output(
            param_name="embs", req_id=batch_rid,
            shape=(4, 4), dtype=torch.float32, device="cpu", session_id="",
        )
        _pname, device, alloc_info, _sid = self._server_records(batch_rid, "")[0]

        self.client.reassign_tmp_cache_refs(batch_rid, members)

        self.assertEqual(len(self._server_records(batch_rid, "")), 0)
        self.assertEqual(self._server_ref_count(device, alloc_info), 2)
        for member in members:
            self.assertEqual(
                len(self._server_records(member.gc_id, member.session_id)), 1,
            )

        # This is the exact terminal cleanup key used by RoleImpl. Before the
        # fix these calls looked under real sessions while refs lived under "".
        for member in members:
            self.client.release_tmp_cache(member.gc_id, member.session_id)
        self.assertEqual(self._server_ref_count(device, alloc_info), 0)


class TestReleaseTmpCacheAggregation(unittest.TestCase):
    """验证 release_tmp_cache 按 SlotsManager 聚合、slot 去重和重复调用幂等。"""

    def test_global_slot_records_are_grouped_by_name(self):
        from types import SimpleNamespace
        from unittest import mock

        mm = object.__new__(MemoryManager)
        mm.local_mem_pool_rid_record = {}
        mm.local_mem_pool_rid_record_lock = threading.Lock()
        mm.local_mem_pool_dict = {}
        mm.global_params_rid_record = {}
        mm.global_params_rid_record_lock = threading.Lock()

        role_name = "role"
        instance_id = "instance"
        session_id = "session"
        req_id = "request"
        key = (role_name, instance_id, session_id, req_id)
        mm.global_params_rid_record[key] = [
            SimpleNamespace(name="kv_cache", all_slots=[1, 2, 3]),
            SimpleNamespace(name="kv_cache", all_slots=[2, 3, 4]),
            SimpleNamespace(name="history_info", all_slots=[8]),
        ]

        kv_manager = mock.Mock()
        history_manager = mock.Mock()
        managers = {"kv_cache": kv_manager, "history_info": history_manager}
        mm._get_slots_manager = mock.Mock(side_effect=lambda name, _caller: managers[name])

        acknowledged = MemoryManager.release_tmp_cache(
            mm, role_name, instance_id, req_id, session_id,
        )
        self.assertIs(acknowledged, True)

        kv_manager.free_slots.assert_called_once_with([1, 2, 3, 4], req_id)
        history_manager.free_slots.assert_called_once_with([8], req_id)
        self.assertNotIn(key, mm.global_params_rid_record)

        # 重复清理不应再次触发 SlotsManager。
        acknowledged = MemoryManager.release_tmp_cache(
            mm, role_name, instance_id, req_id, session_id,
        )
        self.assertIs(acknowledged, True)
        kv_manager.free_slots.assert_called_once()
        history_manager.free_slots.assert_called_once()

    def test_missing_slots_manager_does_not_block_other_groups(self):
        from types import SimpleNamespace
        from unittest import mock

        mm = object.__new__(MemoryManager)
        mm.local_mem_pool_rid_record = {}
        mm.local_mem_pool_rid_record_lock = threading.Lock()
        mm.local_mem_pool_dict = {}
        mm.global_params_rid_record_lock = threading.Lock()
        key = ("role", "instance", "session", "request")
        mm.global_params_rid_record = {
            key: [
                SimpleNamespace(name="missing", all_slots=[1]),
                SimpleNamespace(name="kv_cache", all_slots=[5, 6]),
            ]
        }
        kv_manager = mock.Mock()
        mm._get_slots_manager = mock.Mock(
            side_effect=lambda name, _caller: None if name == "missing" else kv_manager
        )

        with self.assertRaisesRegex(RuntimeError, "slots manager 'missing'"):
            MemoryManager.release_tmp_cache(
                mm, "role", "instance", "request", "session"
            )

        kv_manager.free_slots.assert_called_once_with([5, 6], "request")
        self.assertEqual(
            [record.name for record in mm.global_params_rid_record[key]],
            ["missing"],
        )

    def test_failed_tmp_record_is_restored_for_retry(self):
        from unittest import mock

        mm = object.__new__(MemoryManager)
        mm.local_mem_pool_rid_record_lock = threading.Lock()
        mm.global_params_rid_record_lock = threading.Lock()
        key = ("role", "instance", "session", "request")
        record = ("value", "cpu", object(), "session")
        mm.local_mem_pool_rid_record = {key: [record]}
        mm.global_params_rid_record = {}
        pool = mock.Mock()
        pool.free_many.side_effect = [RuntimeError("free failed"), None]
        mm.local_mem_pool_dict = {"cpu": pool}

        with self.assertRaisesRegex(RuntimeError, "free failed"):
            MemoryManager.release_tmp_cache(
                mm, "role", "instance", "request", "session"
            )
        self.assertEqual(mm.local_mem_pool_rid_record[key], [record])

        self.assertIs(
            MemoryManager.release_tmp_cache(
                mm, "role", "instance", "request", "session"
            ),
            True,
        )
        self.assertNotIn(key, mm.local_mem_pool_rid_record)
        self.assertEqual(pool.free_many.call_count, 2)

    def test_overlapping_retry_waits_for_failed_release_to_restore_records(self):
        from unittest import mock

        mm = object.__new__(MemoryManager)
        mm.local_mem_pool_rid_record_lock = threading.Lock()
        mm.global_params_rid_record_lock = threading.Lock()
        key = ("role", "instance", "session", "request")
        record = ("value", "cpu", object(), "session")
        mm.local_mem_pool_rid_record = {key: [record]}
        mm.global_params_rid_record = {}
        first_entered = threading.Event()
        allow_first_failure = threading.Event()
        calls = 0

        def free_many(_allocations):
            nonlocal calls
            calls += 1
            if calls == 1:
                first_entered.set()
                allow_first_failure.wait(timeout=2)
                raise RuntimeError("free failed")

        pool = mock.Mock()
        pool.free_many.side_effect = free_many
        mm.local_mem_pool_dict = {"cpu": pool}
        outcomes = []

        def release():
            try:
                outcomes.append(MemoryManager.release_tmp_cache(
                    mm, "role", "instance", "request", "session"
                ))
            except Exception as exc:
                outcomes.append(type(exc))

        first = threading.Thread(target=release)
        retry = threading.Thread(target=release)
        first.start()
        self.assertTrue(first_entered.wait(timeout=2))
        retry.start()
        allow_first_failure.set()
        first.join(timeout=2)
        retry.join(timeout=2)

        self.assertCountEqual(outcomes, [RuntimeError, True])
        self.assertNotIn(key, mm.local_mem_pool_rid_record)
        self.assertEqual(calls, 2)
        self.assertEqual(mm._tmp_release_locks, {})

    def test_failed_global_param_group_is_restored_for_retry(self):
        from types import SimpleNamespace
        from unittest import mock

        mm = object.__new__(MemoryManager)
        mm.local_mem_pool_rid_record = {}
        mm.local_mem_pool_rid_record_lock = threading.Lock()
        mm.local_mem_pool_dict = {}
        mm.global_params_rid_record_lock = threading.Lock()
        key = ("role", "instance", "session", "request")
        record = SimpleNamespace(name="kv_cache", all_slots=[1, 2])
        mm.global_params_rid_record = {key: [record]}
        manager = mock.Mock()
        manager.free_slots.side_effect = [RuntimeError("slot free failed"), None]
        mm._get_slots_manager = mock.Mock(return_value=manager)

        with self.assertRaisesRegex(RuntimeError, "slot free failed"):
            MemoryManager.release_tmp_cache(
                mm, "role", "instance", "request", "session"
            )
        self.assertEqual(mm.global_params_rid_record[key], [record])

        self.assertIs(
            MemoryManager.release_tmp_cache(
                mm, "role", "instance", "request", "session"
            ),
            True,
        )
        self.assertNotIn(key, mm.global_params_rid_record)
        self.assertEqual(manager.free_slots.call_count, 2)

    def test_release_waits_until_same_key_alloc_is_registered(self):
        """A timeout cleanup must not miss an allocation still being recorded."""
        from unittest import mock

        mm = object.__new__(MemoryManager)
        mm.local_mem_pool_rid_record = {}
        mm.local_mem_pool_rid_record_lock = threading.Lock()
        mm.local_mem_pool_dict = {}
        mm.global_params_rid_record = {}
        mm.global_params_rid_record_lock = threading.Lock()
        mm._mm_rpc_diagnostics_tls = threading.local()

        alloc_entered = threading.Event()
        allow_alloc_to_finish = threading.Event()
        release_started = threading.Event()
        release_finished = threading.Event()
        outcomes = {}

        manager = mock.Mock()

        def match_or_alloc(*_args, **_kwargs):
            alloc_entered.set()
            if not allow_alloc_to_finish.wait(timeout=2):
                raise TimeoutError("test did not release the allocation")
            return [101], [7]

        manager.match_or_alloc.side_effect = match_or_alloc
        mm._get_slots_manager = mock.Mock(return_value=manager)

        def allocate():
            try:
                outcomes["alloc"] = mm.alloc_global_params_by_page_ids(
                    "role", "instance", "kv_cache", [101],
                    alloc_num=0, last_page_need_copy=False,
                    req_id="request", session_id="session",
                )
            except BaseException as exc:
                outcomes["alloc_error"] = exc

        def release():
            release_started.set()
            try:
                outcomes["release"] = mm.release_tmp_cache(
                    "role", "instance", "request", "session",
                )
            except BaseException as exc:
                outcomes["release_error"] = exc
            finally:
                release_finished.set()

        alloc_thread = threading.Thread(target=allocate)
        release_thread = threading.Thread(target=release)
        alloc_thread.start()
        self.assertTrue(alloc_entered.wait(timeout=2))
        release_thread.start()
        self.assertTrue(release_started.wait(timeout=2))

        # The release RPC has arrived while match_or_alloc still owns the same
        # request transaction.  Returning now would observe an empty record and
        # permanently leak the late slot allocation.
        returned_before_registration = release_finished.wait(timeout=0.1)
        allow_alloc_to_finish.set()
        alloc_thread.join(timeout=2)
        release_thread.join(timeout=2)

        self.assertFalse(
            returned_before_registration,
            "same-key release returned before alloc registered its slots",
        )
        self.assertFalse(alloc_thread.is_alive())
        self.assertFalse(release_thread.is_alive())
        self.assertNotIn("alloc_error", outcomes)
        self.assertNotIn("release_error", outcomes)
        self.assertEqual(outcomes["alloc"], ([7], []))
        self.assertIs(outcomes["release"], True)
        manager.free_slots.assert_called_once_with([7], "request")
        self.assertNotIn(
            ("role", "instance", "session", "request"),
            mm.global_params_rid_record,
        )

    def test_cancel_active_allocation_wakes_and_rolls_back_before_release(self):
        """Cancel must stop the allocator without freeing behind its back."""
        from unittest import mock

        mm = object.__new__(MemoryManager)
        mm.local_mem_pool_rid_record = {}
        mm.local_mem_pool_rid_record_lock = threading.Lock()
        mm.local_mem_pool_dict = {}
        mm.global_params_rid_record = {}
        mm.global_params_rid_record_lock = threading.Lock()
        mm._mm_rpc_diagnostics_tls = threading.local()
        mm._tmp_release_registry_lock = threading.Lock()
        mm._tmp_release_locks = {}

        alloc_entered = threading.Event()
        capacity_wake = threading.Event()
        outcomes = {}
        manager = mock.Mock()

        def match_or_alloc(*_args, **kwargs):
            alloc_entered.set()
            if not capacity_wake.wait(timeout=2):
                raise TimeoutError("cancel did not wake allocation")
            kwargs["heartbeat_fn"](0.0)
            raise AssertionError("cancel heartbeat did not stop allocation")

        manager.match_or_alloc.side_effect = match_or_alloc
        manager.notify_capacity_waiters.side_effect = capacity_wake.set
        mm._get_slots_manager = mock.Mock(return_value=manager)

        def allocate():
            try:
                outcomes["allocation"] = mm.alloc_global_params_by_page_ids(
                    "role", "instance", "kv_cache", [],
                    alloc_num=8, req_id="request", session_id="session",
                )
            except BaseException as exc:
                outcomes["allocation_error"] = exc

        allocation_thread = threading.Thread(target=allocate)
        allocation_thread.start()
        self.assertTrue(alloc_entered.wait(timeout=2))

        cancel_result = mm.cancel_request_allocation(
            "role", "instance", "kv_cache", "request", "session"
        )
        allocation_thread.join(timeout=2)

        self.assertEqual(cancel_result, {"signalled": True})
        self.assertFalse(allocation_thread.is_alive())
        self.assertIsInstance(
            outcomes.get("allocation_error"), CancelledError
        )
        self.assertIn("request allocation cancelled", str(
            outcomes.get("allocation_error")))
        manager.notify_capacity_waiters.assert_called_once_with()
        self.assertEqual(mm.global_params_rid_record, {})
        self.assertEqual(mm._tmp_release_locks, {})
        self.assertIs(
            mm.release_tmp_cache(
                "role", "instance", "request", "session"
            ),
            True,
        )


class TestSharedWeights(unittest.TestCase):
    """测试 alloc_shared_weight / get_shared_weight 的完整生命周期。

    覆盖：
      5.1  CPU 权重分配，返回 tensor 正确（shape / dtype / device / ptr 非 0）
      5.2  相同 (name, device) 二次调用命中缓存（物理内存不重新分配）
      5.3  写入数据后重新 get_shared_weight 可读到相同数据（跨 Client 共享验证）
      5.4  不同 name 分配的权重互不干扰
      5.5  get_shared_weight 在未分配时返回 None
      5.6  多线程并发 alloc_shared_weight 幂等（同 name 不崩溃、只有一块内存）
      5.7  两个独立 Client 共享同一 MM 实例，alloc + get 后 data_ptr 相同
    """

    @classmethod
    def setUpClass(cls):
        cls.mm = _start_mm(cpu_capacity_gb=_CPU_BUF_GB)
        cls.client = _make_client(cls.mm)
        # 第二个 Client（同一 MM），用于跨进程共享模拟
        cls.client2 = _make_client(cls.mm)

    @classmethod
    def tearDownClass(cls):
        _stop_mm(cls.mm)

    # -----------------------------------------------------------------------
    # 5.1  基本分配：CPU tensor，shape / dtype 正确
    # -----------------------------------------------------------------------

    def test_5_1_alloc_cpu_tensor_basic(self):
        """alloc_shared_weight 返回正确 shape / dtype 的 CPU tensor。"""
        shape = (128, 256)
        dtype = torch.float16
        name = f"test_weight_{uuid.uuid4().hex[:8]}"

        tensor, _should_load = self.client.alloc_shared_weight(
            name=name,
            shape=shape,
            dtype=dtype,
            device="cpu",
        )
        # owner 必须在 weight 写入后 mark loaded，否则后续同名 alloc 的 follower
        # 会卡在本地 polling 1800s（poll_timeout 默认值）。本测试不写数据，直接 mark。
        self.client.mark_shared_weight_loaded(name=name, device="cpu")

        self.assertIsInstance(tensor, torch.Tensor,
                              "alloc_shared_weight should return a torch.Tensor")
        self.assertEqual(tuple(tensor.shape), shape,
                         f"Expected shape {shape}, got {tuple(tensor.shape)}")
        self.assertEqual(tensor.dtype, dtype,
                         f"Expected dtype {dtype}, got {tensor.dtype}")
        self.assertEqual(str(tensor.device), "cpu",
                         f"Expected CPU tensor, got {tensor.device}")
        self.assertNotEqual(tensor.data_ptr(), 0, "data_ptr should not be 0")
        # 应挂有 __ipc_meta__
        self.assertTrue(hasattr(tensor, "__ipc_meta__"),
                        "tensor should have __ipc_meta__ attribute")

    # -----------------------------------------------------------------------
    # 5.2  相同 (name, device) 重复调用命中缓存 —— 返回同一块物理内存
    # -----------------------------------------------------------------------

    def test_5_2_cache_hit_same_ptr(self):
        """相同 name+device 的两次 alloc_shared_weight 返回相同物理地址（缓存命中）。"""
        name = f"weight_cache_{uuid.uuid4().hex[:8]}"
        shape = (64, 128)
        dtype = torch.float32

        t1, should_load1 = self.client.alloc_shared_weight(name=name, shape=shape,
                                              dtype=dtype, device="cpu")
        # 第一次必为 owner；mark loaded 后第二次 alloc 才不会作为 follower 死循环 polling
        self.assertTrue(should_load1, "first alloc must be owner")
        self.client.mark_shared_weight_loaded(name=name, device="cpu")
        t2, should_load2 = self.client.alloc_shared_weight(name=name, shape=shape,
                                              dtype=dtype, device="cpu")
        self.assertFalse(should_load2, "second alloc must be follower (cache hit)")

        self.assertEqual(t1.shape, t2.shape, "Shape should match on cache hit")
        self.assertEqual(t1.dtype, t2.dtype, "Dtype should match on cache hit")
        # CPU /dev/shm 文件映射：两次 to_tensor() 得到独立 mmap 视图，
        # data_ptr 可能不同，但底层文件相同；用 buffer_name 一致来验证缓存命中
        ipc1 = getattr(t1, "__ipc_meta__")
        ipc2 = getattr(t2, "__ipc_meta__")
        self.assertEqual(ipc1.buffer_name, ipc2.buffer_name,
                         "buffer_name must be identical on cache hit (same physical file)")

    # -----------------------------------------------------------------------
    # 5.3  跨 Client 数据共享：alloc 写入后 get_shared_weight 读到相同数据
    # -----------------------------------------------------------------------

    def test_5_3_cross_client_data_sharing(self):
        """Client-1 alloc 并写入数据，Client-2 get_shared_weight 后读到相同数据。"""
        name = f"weight_share_{uuid.uuid4().hex[:8]}"
        shape = (32, 32)
        dtype = torch.float32
        fill_val = 42.0

        # Client-1 分配并写入
        t1, _ = self.client.alloc_shared_weight(name=name, shape=shape,
                                              dtype=dtype, device="cpu")
        t1.fill_(fill_val)
        # 写完后 mark loaded（client2.get_shared_weight 走的是 meta 查询、不依赖 state，
        # 不 mark 也不会卡；但 mark 是 owner 协议要求，保持测试干净）
        self.client.mark_shared_weight_loaded(name=name, device="cpu")

        # Client-2 获取同一权重
        t2 = self.client2.get_shared_weight(name=name, device="cpu")

        self.assertIsNotNone(t2, "get_shared_weight should return a tensor after alloc")
        self.assertEqual(tuple(t2.shape), shape, f"Shape mismatch: {tuple(t2.shape)} vs {shape}")
        # /dev/shm 文件共享，两个 mmap 视图指向同一文件，数据应一致
        self.assertTrue(
            torch.allclose(t2, torch.full(shape, fill_val, dtype=dtype)),
            f"Data mismatch: expected all {fill_val}, got mean={t2.float().mean().item()}"
        )

    # -----------------------------------------------------------------------
    # 5.4  不同 name 互不干扰
    # -----------------------------------------------------------------------

    def test_5_4_different_names_independent(self):
        """不同 name 的权重互不干扰，各自持有独立物理内存。"""
        base = uuid.uuid4().hex[:8]
        name_a = f"weight_a_{base}"
        name_b = f"weight_b_{base}"
        shape = (16, 16)
        dtype = torch.float32

        ta, _ = self.client.alloc_shared_weight(name=name_a, shape=shape,
                                              dtype=dtype, device="cpu")
        tb, _ = self.client.alloc_shared_weight(name=name_b, shape=shape,
                                              dtype=dtype, device="cpu")
        # 不同 name 各 alloc 一次（owner），mark 一下避免后续测试复用 MM 时遗留脏 state
        self.client.mark_shared_weight_loaded(name=name_a, device="cpu")
        self.client.mark_shared_weight_loaded(name=name_b, device="cpu")

        ta.fill_(1.0)
        tb.fill_(2.0)

        # 读取 A 不影响 B
        ta2 = self.client.get_shared_weight(name=name_a, device="cpu")
        tb2 = self.client.get_shared_weight(name=name_b, device="cpu")

        self.assertIsNotNone(ta2)
        self.assertIsNotNone(tb2)
        self.assertTrue(torch.allclose(ta2, torch.ones(shape, dtype=dtype)),
                        "weight_a should be all-ones")
        self.assertTrue(torch.allclose(tb2, torch.full(shape, 2.0, dtype=dtype)),
                        "weight_b should be all-twos")

        # ipc_meta buffer_name 不同
        ipc_a = getattr(ta, "__ipc_meta__")
        ipc_b = getattr(tb, "__ipc_meta__")
        self.assertNotEqual(ipc_a.buffer_name, ipc_b.buffer_name,
                            "Different weights should have different buffer_names")

    # -----------------------------------------------------------------------
    # 5.5  get_shared_weight 未分配时返回 None
    # -----------------------------------------------------------------------

    def test_5_5_get_nonexistent_returns_none(self):
        """对从未 alloc 过的 name，get_shared_weight 应返回 None 而非抛异常。"""
        name = f"nonexistent_{uuid.uuid4().hex}"
        result = self.client.get_shared_weight(name=name, device="cpu")
        self.assertIsNone(result,
                          f"Expected None for unallocated weight, got {type(result)}")

    # -----------------------------------------------------------------------
    # 5.6  多线程并发 alloc_shared_weight 幂等（同 name）
    # -----------------------------------------------------------------------

    def test_5_6_concurrent_alloc_idempotent(self):
        """16 线程并发对同一 name 调用 alloc_shared_weight，不崩溃，buffer_name 唯一。"""
        name = f"weight_concurrent_{uuid.uuid4().hex[:8]}"
        shape = (64, 64)
        dtype = torch.float16
        errors = []
        buffer_names = []
        owner_count = [0]
        lock = threading.Lock()

        def worker():
            try:
                # poll_interval/poll_timeout 调小：follower 见到 owner mark 之后
                # 立即退出 polling；若 owner 协议出 bug，30s 内 join 也能尽早暴露。
                t, should_load = self.client.alloc_shared_weight(
                    name=name, shape=shape, dtype=dtype, device="cpu",
                    poll_interval=0.05, poll_timeout=20.0,
                )
                if should_load:
                    # 唯一 owner：mark loaded 让其余 15 个 follower 退出 polling
                    with lock:
                        owner_count[0] += 1
                    self.client.mark_shared_weight_loaded(name=name, device="cpu")
                ipc = getattr(t, "__ipc_meta__")
                with lock:
                    buffer_names.append(ipc.buffer_name)
            except Exception as e:
                errors.append(str(e))

        threads = [threading.Thread(target=worker) for _ in range(16)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=30)

        self.assertEqual(errors, [], f"Concurrent alloc raised errors:\n" + "\n".join(errors))
        self.assertEqual(len(buffer_names), 16, "All 16 threads should return a result")
        self.assertEqual(owner_count[0], 1,
                         f"Exactly one thread should be owner, got {owner_count[0]}")

        # 所有线程应获得同一 buffer_name（缓存命中，幂等）
        unique_names = set(buffer_names)
        self.assertEqual(len(unique_names), 1,
                         f"Expected 1 unique buffer_name (idempotent), got: {unique_names}")

    # -----------------------------------------------------------------------
    # 5.7  两个 Client 共享同一 MM：alloc + get 后 __ipc_meta__.buffer_name 相同
    # -----------------------------------------------------------------------

    def test_5_7_two_clients_same_mm(self):
        """两个独立 Client 共享同一 MM，alloc 和 get 返回相同 buffer_name。"""
        name = f"weight_twoclient_{uuid.uuid4().hex[:8]}"
        shape = (8, 8)
        dtype = torch.float32

        # Client-1 alloc
        t_alloc, _ = self.client.alloc_shared_weight(
            name=name, shape=shape, dtype=dtype, device="cpu"
        )
        ipc_alloc = getattr(t_alloc, "__ipc_meta__")
        # mark loaded：client2 走 get_shared_weight 不依赖 state，但保持 owner 协议干净
        self.client.mark_shared_weight_loaded(name=name, device="cpu")

        # Client-2 get
        t_get = self.client2.get_shared_weight(name=name, device="cpu")
        self.assertIsNotNone(t_get, "client2.get_shared_weight should succeed after client1.alloc")
        ipc_get = getattr(t_get, "__ipc_meta__")

        self.assertEqual(ipc_alloc.buffer_name, ipc_get.buffer_name,
                         "alloc and get should reference the same buffer_name")
        self.assertEqual(tuple(t_get.shape), shape,
                         f"Shape mismatch: {tuple(t_get.shape)} vs {shape}")


# ===========================================================================
# Commit 1da2b23 ("support pd on same machine"):
#   MemoryManagerClient.sync_global_params_page_count 新增三个透传参数
#     expected_member_count / member_id / wait_timeout
#   并把 http_timeout 默认从 30s 抬到 660s（≥ wait_timeout 默认 600s）。
#   覆盖：
#     - 新参数完整透传到 _send_request kwargs
#     - 默认值兼容旧调用方（不传新参数也能走通）
# ===========================================================================


class TestBatchMetadataRpcClient(unittest.TestCase):
    """批量 metadata RPC 应去重参数、单次发送并兼容旧 MM 降级。"""

    @classmethod
    def setUpClass(cls):
        cls.mm = _start_mm(cpu_capacity_gb=_CPU_BUF_GB)
        cls.client = _make_client(cls.mm)

    @classmethod
    def tearDownClass(cls):
        _stop_mm(cls.mm)

    def test_batch_subscriber_uses_one_rpc(self):
        from unittest import mock as _mock
        calls = []

        def fake_send(method_name, **kwargs):
            calls.append((method_name, kwargs))
            return {name: True for name in kwargs["param_names"]}

        with _mock.patch.object(self.client, "_send_request", side_effect=fake_send):
            result = self.client.add_session_subscribers(
                ["history_info", "kv_cache", "history_info"],
                "sid", "127.0.0.1", 1234, ipc_path="/tmp/mm", role="llm",
            )

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], "add_session_subscribers")
        self.assertEqual(calls[0][1]["param_names"], ["history_info", "kv_cache"])
        self.assertEqual(result, {"history_info": True, "kv_cache": True})

    def test_batch_purge_falls_back_for_old_server(self):
        from unittest import mock as _mock
        calls = []

        def fake_send(method_name, **kwargs):
            calls.append((method_name, kwargs))
            if method_name == "purge_session_pages_multi":
                return None
            return True

        with _mock.patch.object(self.client, "_send_request", side_effect=fake_send):
            result = self.client.purge_session_pages_multi(
                ["history_info", "kv_cache"], "sid",
            )

        self.assertEqual(
            [method for method, _ in calls],
            ["purge_session_pages_multi", "purge_session_pages", "purge_session_pages"],
        )
        self.assertEqual(result, {"history_info": True, "kv_cache": True})

    def test_batch_remove_empty_is_noop(self):
        from unittest import mock as _mock
        with _mock.patch.object(self.client, "_send_request") as send:
            self.assertEqual(
                self.client.remove_session_subscribers([], "sid", "127.0.0.1", 1234),
                {},
            )
        send.assert_not_called()


class TestSyncGlobalParamsPageCountClientArgs(unittest.TestCase):
    """commit 1da2b23: client.sync_global_params_page_count 参数透传契约。"""

    @classmethod
    def setUpClass(cls):
        cls.mm = _start_mm(cpu_capacity_gb=_CPU_BUF_GB)
        cls.client = _make_client(cls.mm)

    @classmethod
    def tearDownClass(cls):
        _stop_mm(cls.mm)

    def test_client_passes_new_args_to_rpc(self):
        """expected_member_count / member_id / wait_timeout / http_timeout 必须透传。"""
        from unittest import mock as _mock
        captured = {}

        def fake_send(method_name, http_timeout=5.0, **kwargs):
            captured["method_name"] = method_name
            captured["http_timeout"] = http_timeout
            captured["kwargs"] = kwargs
            return {
                "page_count": 64, "page_size": 8,
                "was_first": True, "shrunk": False, "already_allocated": False,
                "member_count": 2, "expected_member_count": 2, "finalized": True,
            }

        self.client.set_global_parameter_recomputability({"kv_cache": True})
        self.client.set_global_parameter_equivalents({})
        with _mock.patch.object(
            self.client, "_send_request_strict", side_effect=fake_send,
        ):
            res = self.client.sync_global_params_page_count(
                name="kv_cache", page_size=8, device="cpu",
                proposed_page_count=64,
                expected_member_count=2,
                member_id="role:inst:cpu",
                wait_timeout=120.0,
                http_timeout=180.0,
            )

        self.assertEqual(captured["method_name"], "sync_global_params_page_count")
        self.assertEqual(captured["kwargs"]["expected_member_count"], 2)
        self.assertEqual(captured["kwargs"]["member_id"], "role:inst:cpu")
        self.assertEqual(captured["kwargs"]["wait_timeout"], 120.0)
        self.assertEqual(captured["kwargs"]["proposed_page_count"], 64)
        self.assertEqual(captured["kwargs"]["page_size"], 8)
        self.assertIs(captured["kwargs"]["recomputable"], True)
        self.assertEqual(captured["http_timeout"], 180.0)
        # 返回值原样回传
        self.assertEqual(res["page_count"], 64)
        self.assertTrue(res["finalized"])

    def test_client_default_args(self):
        """未显式传参时使用协商接口的默认值。"""
        from unittest import mock as _mock
        captured = {}

        def fake_send(_method_name, http_timeout=5.0, **kwargs):
            captured["http_timeout"] = http_timeout
            captured["kwargs"] = kwargs
            return {
                "page_count": 32,
                "member_count": 1,
                "expected_member_count": 1,
                "finalized": True,
            }

        self.client.set_global_parameter_recomputability({})
        with _mock.patch.object(
            self.client, "_send_request_strict", side_effect=fake_send,
        ):
            res = self.client.sync_global_params_page_count(
                name="kv_cache", page_size=8, device="cpu",
                proposed_page_count=32,
            )

        # 默认值
        self.assertEqual(captured["kwargs"]["expected_member_count"], 1)
        self.assertIsNone(captured["kwargs"]["member_id"])
        self.assertEqual(captured["kwargs"]["wait_timeout"], 600.0)
        self.assertIs(captured["kwargs"]["recomputable"], False)
        # http_timeout 默认抬到 660s（≥ wait_timeout 默认 600s）
        self.assertEqual(captured["http_timeout"], 660.0)
        self.assertEqual(res["page_count"], 32)

    def test_client_propagates_page_count_policy_conflict(self):
        """协商失败不得被降级成 None 后继续分配。"""
        error = MemoryManagerRemoteError(
            "sync_global_params_page_count",
            {"success": False, "error": "recomputability mismatch"},
        )
        with mock.patch.object(
            self.client, "_send_request_strict", side_effect=error,
        ), self.assertRaises(MemoryManagerRemoteError) as caught:
            self.client.sync_global_params_page_count(
                name="kv_cache",
                page_size=8,
                device="cpu",
                proposed_page_count=32,
            )
        self.assertIs(caught.exception, error)

    def test_client_rejects_unfinalized_page_count_response(self):
        with mock.patch.object(
            self.client,
            "_send_request_strict",
            return_value={
                "page_count": 32,
                "member_count": 1,
                "expected_member_count": 2,
                "finalized": False,
            },
        ), self.assertRaisesRegex(
            MemoryManagerProtocolError, "did not reach quorum",
        ):
            self.client.sync_global_params_page_count(
                name="kv_cache",
                page_size=8,
                device="cpu",
                proposed_page_count=32,
                expected_member_count=2,
            )

    def test_client_signature_exposes_new_params(self):
        """接口契约：签名必须暴露这三个参数，且 wait_timeout 默认 600s。"""
        import inspect
        sig = inspect.signature(
            type(self.client).sync_global_params_page_count
        )
        params = sig.parameters
        for arg in ("expected_member_count", "member_id", "wait_timeout"):
            self.assertIn(arg, params,
                          f"sync_global_params_page_count 必须暴露 {arg} 参数")
        self.assertEqual(params["expected_member_count"].default, 1)
        self.assertIsNone(params["member_id"].default)
        self.assertEqual(params["wait_timeout"].default, 600.0)
        # http_timeout 默认值必须 ≥ wait_timeout 默认值，否则 RPC 会先于
        # 服务端 wait_timeout 超时。
        self.assertGreaterEqual(
            params["http_timeout"].default, params["wait_timeout"].default,
            "http_timeout 默认值必须 ≥ wait_timeout 默认值，否则 RPC 整体超时早于服务端",
        )

    def test_alloc_rpc_uses_graph_recompute_capability(self):
        from unittest import mock as _mock
        captured = {}

        def fake_send(_method_name, **kwargs):
            captured.update(kwargs)
            return None

        self.client.set_global_parameter_equivalents({})
        self.client.set_global_parameter_recomputability({"kv_cache": True})
        with _mock.patch.object(
            self.client, "_send_request", side_effect=fake_send,
        ), self.assertRaisesRegex(RuntimeError, "returned None"):
            self.client.alloc_global_params(
                "kv_cache", [["layer"]], 8, 4, (1,), [["value"]],
                (1,), torch.float32, "cpu",
            )

        self.assertIs(captured["recomputable"], True)


# ===========================================================================
# commit 7e4b3d9 (fix pd) — BUG-PD-CROSS-DEV writer/target device location 透传契约
# ===========================================================================


class TestWriterDeviceLocationForwarding(unittest.TestCase):
    """Client forwards explicit writer and target physical location lists."""

    @classmethod
    def setUpClass(cls):
        # Device-location forwarding is a pure client contract.  Avoid starting
        # Mooncake/MemoryManager so this regression runs in CPU-only CI too.
        cls.client = MemoryManagerClient.__new__(MemoryManagerClient)
        cls.client.global_params_lock = threading.Lock()
        cls.client.global_params_info = {}
        cls.client.local_mem_pool_dict = {}
        cls.client._owned_device_keys = []
        cls.client._writer_device_keys = ["cpu"]
        cls.client._target_device_keys = ["cpu"]

    def test_location_lists_exist(self):
        self.assertTrue(hasattr(self.client, "_writer_device_keys"))
        self.assertTrue(hasattr(self.client, "_target_device_keys"))
        self.assertEqual(self.client._writer_device_keys, ["cpu"])
        self.assertEqual(self.client._target_device_keys, ["cpu"])

    def test_publish_forwards_parameter_locations(self):
        from unittest import mock as _mock
        captured = {}
        with self.client.global_params_lock:
            self.client.global_params_info["kv_cache"] = {
                "kv-device-5": (None, type("Meta", (), {"device": "cuda:5"})()),
                "kv-device-6": (None, type("Meta", (), {"device": "cuda:6"})()),
            }
        with _mock.patch.object(
                self.client, "_send_request",
                side_effect=lambda method_name, **kwargs: (
                    captured.update(kwargs) or True)):
            self.client.publish_global_params(
                name="kv_cache", session_id="s", req_id="r",
                page_ids=[1], slots=[2], prefix_len=0, end_len=8)
        self.assertEqual(
            captured["writer_device_keys"], ["device:5", "device:6"])

    def test_get_forwards_target_locations(self):
        from unittest import mock as _mock
        captured = {}
        with self.client.global_params_lock:
            self.client.global_params_info["kv_cache"] = {
                "kv-device-7": (None, type("Meta", (), {"device": "cuda:7"})()),
            }
        with _mock.patch.object(
                self.client, "_send_request",
                side_effect=lambda method_name, **kwargs: (
                    captured.update(kwargs) or [])):
            self.client.get_global_params(
                "kv_cache", req_id="r", page_ids=[1])
        self.assertEqual(captured["target_device_keys"], ["device:7"])

    def test_alloc_forwards_target_locations(self):
        from unittest import mock as _mock
        captured = {}
        with self.client.global_params_lock:
            self.client.global_params_info["kv_cache"] = {
                "kv-device-8": (None, type("Meta", (), {"device": "cuda:8"})()),
            }
        with _mock.patch.object(
                self.client, "_send_request",
                side_effect=lambda method_name, **kwargs: (
                    captured.update(kwargs) or ([], []))):
            self.client.alloc_global_params_by_page_ids(
                "kv_cache", [], 0, False, req_id="r")
        self.assertEqual(captured["target_device_keys"], ["device:8"])

    def test_gpu_actor_append_cpu_parameter_uses_cpu_location(self):
        """GPU ownership must not be mistaken for a CPU parameter's residency."""
        from unittest import mock as _mock
        captured = {}
        original_writer_keys = self.client._writer_device_keys
        self.client._writer_device_keys = ["device:0"]
        with self.client.global_params_lock:
            self.client.global_params_info["history_info"] = {
                "history_info_cpu": (
                    None, type("Meta", (), {"device": "cpu"})()),
            }
        try:
            with _mock.patch.object(
                    self.client, "_send_request",
                    side_effect=lambda method_name, **kwargs: (
                        captured.update(kwargs) or True)):
                self.client.append_to_global_parameters(
                    "history_info", "session", "request",
                    {"history_input_ids": torch.tensor([1, 2], dtype=torch.int32)},
                )
        finally:
            self.client._writer_device_keys = original_writer_keys
        self.assertEqual(captured["writer_device_keys"], ["cpu"])

    def test_second_client_fetches_locations_from_mm_on_cache_miss(self):
        """client A 分配后，client B 能从 MM metadata 发现自己的 KV location。"""
        from unittest import mock as _mock
        from omni_flow.data_flow.ipc_meta import IpcMeta
        calls = []
        fake_meta = type("Meta", (), {
            "buffer_name": "kv-cache-device-0",
            "device": "cuda:0",
        })()
        with self.client.global_params_lock:
            self.client.global_params_info.pop("kv_cache", None)
        original_owned = self.client._owned_device_keys
        self.client._owned_device_keys = ["device:0"]

        def send(method_name, **kwargs):
            calls.append((method_name, kwargs))
            if method_name == "get_global_params_buffer_info":
                return [{"fake": "ipc-meta"}]
            if method_name == "alloc_global_params_by_page_ids":
                return ([], [3])
            return None

        try:
            with _mock.patch.object(IpcMeta, "from_dict", return_value=fake_meta), \
                    _mock.patch.object(self.client, "_send_request", side_effect=send):
                result = self.client.alloc_global_params_by_page_ids(
                    "kv_cache", [], 1, False, req_id="r")
        finally:
            self.client._owned_device_keys = original_owned

        self.assertEqual(result, ([], [3]))
        self.assertEqual(
            [name for name, _ in calls],
            ["get_global_params_buffer_info", "alloc_global_params_by_page_ids"],
        )
        self.assertEqual(calls[1][1]["target_device_keys"], ["device:0"])
        with self.client.global_params_lock:
            self.assertIs(
                self.client.global_params_info["kv_cache"]
                ["kv-cache-device-0"][1], fake_meta)

    def test_page_operation_rejects_unregistered_parameter_location(self):
        from unittest import mock as _mock
        with self.client.global_params_lock:
            self.client.global_params_info.pop("unknown-param", None)
        with _mock.patch.object(self.client, "_send_request", return_value=[]), \
                self.assertRaisesRegex(RuntimeError, "no accessible physical location"):
            self.client.publish_global_params(
                name="unknown-param", session_id="s", req_id="r",
                page_ids=[1], slots=[2], prefix_len=0, end_len=8)

    def test_location_aware_signatures(self):
        import inspect
        from omni_flow.data_flow.global_params_memory_pool.memory_pool import (
            GlobalParamsPoolMixin,
        )
        from omni_flow.data_flow.global_params_memory_pool.slots_manager import (
            SlotsManager, LevelStorage,
        )
        self.assertIn(
            "writer_device_keys",
            inspect.signature(GlobalParamsPoolMixin.publish_global_params).parameters)
        self.assertIn(
            "target_device_keys",
            inspect.signature(GlobalParamsPoolMixin.get_global_params).parameters)
        self.assertIn(
            "target_device_keys",
            inspect.signature(SlotsManager.match_or_alloc).parameters)
        self.assertIn(
            "writer_device_indices",
            inspect.signature(LevelStorage.publish).parameters)


if __name__ == "__main__":
    unittest.main(verbosity=2)
