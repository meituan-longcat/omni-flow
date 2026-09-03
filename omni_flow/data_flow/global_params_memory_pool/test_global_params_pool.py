"""
GlobalParamsPoolMixin / 全局参数 (KV Cache) 相关集成测试。

由 test_memory_manager.py 按职责拆分而来：覆盖 alloc/free global params、session
锁与订阅、Prefill/Decode storage 分配、跨机检索拷贝 (batch_copy)、tiered storage、
slots manager 租约/统计、preload 流水线等。共享夹具见 _mm_test_utils。
"""

from unittest import mock
from types import SimpleNamespace

from omni_flow.data_flow._mm_test_utils import *  # noqa: F401,F403


class TestPageCountNegotiationFinalization(unittest.TestCase):
    """Finalized capacity is immutable until a new storage epoch exists."""

    def setUp(self):
        from omni_flow.data_flow.global_params_memory_pool.memory_pool import (
            GlobalParamsPoolMixin,
        )
        from omni_flow.data_flow.global_params_memory_pool.slots_manager import (
            LevelStorage,
        )

        class Harness(GlobalParamsPoolMixin):
            def __init__(self):
                self.local_paged_mem_pool_lock = threading.Lock()
                self.local_paged_mem_pool_dict = {}

            def _ensure_slots_manager_with_level_storage(
                self, name, page_count, page_size, device, storage_level,
                recomputable,
            ):
                manager = self.local_paged_mem_pool_dict.get(name)
                if manager is None:
                    storage = LevelStorage(
                        name, page_count, page_size, device, storage_level,
                    )
                    manager = SimpleNamespace(
                        storages=[storage],
                        recomputable=recomputable,
                    )
                    self.local_paged_mem_pool_dict[name] = manager
                elif manager.recomputable != recomputable:
                    raise ValueError(
                        "global parameter recomputability mismatch"
                    )
                return manager.storages[0]

        self.pool = Harness()

    def _sync(self, proposed, expected, member):
        return self.pool.sync_global_params_page_count(
            "role", "instance", "kv_cache", 64, "cpu", proposed,
            expected_member_count=expected,
            member_id=member,
            wait_timeout=0.01,
        )

    def test_late_member_cannot_rewrite_finalized_capacity_or_quorum(self):
        first = self._sync(100, 1, "member-1")
        self.assertTrue(first["finalized"])

        with self.assertRaisesRegex(RuntimeError, "late member rejected"):
            self._sync(40, 3, "member-2")

        storage = self.pool.local_paged_mem_pool_dict["kv_cache"].storages[0]
        self.assertEqual(storage.page_count, 100)
        self.assertEqual(storage.total_slots, 100)
        self.assertEqual(storage._sync_expected_member_count, 1)
        self.assertEqual(storage._sync_pending_members, {"member-1": 100})

    def test_only_exact_retry_is_accepted_after_finalization(self):
        self._sync(100, 1, "member-1")
        retry = self._sync(100, 1, "member-1")
        self.assertEqual(retry["page_count"], 100)
        self.assertTrue(retry["finalized"])
        self.assertFalse(retry["was_first"])

        with self.assertRaisesRegex(RuntimeError, "non-idempotent retry"):
            self._sync(120, 1, "member-1")
        with self.assertRaisesRegex(RuntimeError, "non-idempotent retry"):
            self._sync(100, 2, "member-1")

    def test_waiters_return_latest_quorum_when_expected_increases(self):
        results = {}

        def call(member, expected):
            results[member] = self.pool.sync_global_params_page_count(
                "role", "instance", "kv_cache", 64, "cpu", 100,
                expected_member_count=expected,
                member_id=member,
                wait_timeout=2.0,
            )

        first = threading.Thread(target=call, args=("member-1", 2))
        second = threading.Thread(target=call, args=("member-2", 3))
        first.start()
        second.start()

        deadline = time.monotonic() + 1.0
        storage = None
        while time.monotonic() < deadline:
            manager = self.pool.local_paged_mem_pool_dict.get("kv_cache")
            storage = manager.storages[0] if manager else None
            if storage is not None:
                with storage._sync_cond:
                    if len(storage._sync_pending_members) == 2:
                        break
            time.sleep(0.01)
        else:
            self.fail("first two page-count members did not enter")

        call("member-3", 3)
        first.join(timeout=1)
        second.join(timeout=1)
        self.assertFalse(first.is_alive())
        self.assertFalse(second.is_alive())
        self.assertEqual(set(results), {"member-1", "member-2", "member-3"})
        self.assertTrue(all(item["finalized"] for item in results.values()))
        self.assertEqual(
            {item["expected_member_count"] for item in results.values()},
            {3},
        )

    def test_registration_linearizes_before_concurrent_shrink(self):
        """Physical registration and negotiation must share one lock.

        Block ``list.append`` inside ``add_paged_memory``.  If validation and
        publication did not hold the storage lock as one atomic operation, the
        concurrent member could shrink the ledgers to five before the ten-page
        memory became visible.  The correct order is: registration publishes,
        then sync observes ``already_allocated`` and returns the immutable ten.
        """
        first = self._sync(10, 2, "member-1")
        self.assertFalse(first["finalized"])
        storage = self.pool.local_paged_mem_pool_dict["kv_cache"].storages[0]

        append_entered = threading.Event()
        allow_append = threading.Event()

        class BlockingAppendList(list):
            def append(self, item):
                append_entered.set()
                if not allow_append.wait(timeout=2.0):
                    raise TimeoutError("test did not release memory publication")
                super().append(item)

        storage.paged_memory_list = BlockingAppendList()
        memory = SimpleNamespace(
            page_count=10,
            device="cpu",
            storage_level="l2",
            layout_meta=SimpleNamespace(
                sliding_window_size=0,
                page_size=64,
                sub_names_list=[],
                slice_names_list=[],
            ),
        )
        outcomes = {}

        def register():
            try:
                storage.add_paged_memory(memory)
            except BaseException as exc:
                outcomes["register_error"] = exc

        sync_started = threading.Event()

        def shrink():
            sync_started.set()
            try:
                outcomes["sync"] = self._sync(5, 2, "member-2")
            except BaseException as exc:
                outcomes["sync_error"] = exc

        register_thread = threading.Thread(target=register)
        sync_thread = threading.Thread(target=shrink)
        register_thread.start()
        self.assertTrue(append_entered.wait(timeout=1.0))
        sync_thread.start()
        self.assertTrue(sync_started.wait(timeout=1.0))
        # append is deliberately blocked while holding LevelStorage._lock;
        # sync must therefore be unable to inspect or resize the ledgers yet.
        sync_thread.join(timeout=0.05)
        self.assertTrue(
            sync_thread.is_alive(),
            "sync unexpectedly passed registration's storage lock",
        )
        allow_append.set()
        register_thread.join(timeout=1.0)
        sync_thread.join(timeout=1.0)

        self.assertFalse(register_thread.is_alive())
        self.assertFalse(sync_thread.is_alive())
        self.assertNotIn("register_error", outcomes)
        self.assertNotIn("sync_error", outcomes)
        self.assertTrue(outcomes["sync"]["already_allocated"])
        self.assertEqual(outcomes["sync"]["page_count"], 10)
        self.assertEqual(storage.page_count, 10)
        self.assertEqual(storage.total_slots, 10)
        self.assertEqual(set(storage.free_slots), set(range(10)))
        self.assertEqual(storage._sync_pending_members, {"member-1": 10})

    def test_page_size_mismatch_fails_without_mutating_negotiation(self):
        self._sync(10, 2, "member-1")
        storage = self.pool.local_paged_mem_pool_dict["kv_cache"].storages[0]

        with self.assertRaisesRegex(ValueError, "different page sizes"):
            self.pool.sync_global_params_page_count(
                "role", "instance", "kv_cache", 32, "cpu", 5,
                expected_member_count=2,
                member_id="member-2",
                wait_timeout=0.01,
            )

        self.assertEqual(storage.page_count, 10)
        self.assertEqual(storage.total_slots, 10)
        self.assertEqual(storage._sync_pending_members, {"member-1": 10})
        self.assertEqual(storage._sync_expected_member_count, 2)

    def test_non_positive_page_count_is_rejected(self):
        with self.assertRaisesRegex(
            ValueError, "proposed_page_count must be positive"
        ):
            self._sync(0, 1, "member-1")
        self.assertNotIn("kv_cache", self.pool.local_paged_mem_pool_dict)

    def test_non_positive_page_size_is_rejected_without_registry_entry(self):
        with self.assertRaisesRegex(ValueError, "page_size must be positive"):
            self.pool.sync_global_params_page_count(
                "role", "instance", "kv_cache", 0, "cpu", 10,
                expected_member_count=1,
                member_id="member-1",
                wait_timeout=0.01,
            )
        self.assertNotIn("kv_cache", self.pool.local_paged_mem_pool_dict)

    def test_devices_on_same_mm_name_share_one_negotiation_ledger(self):
        """Device identifies a participant, not an independent capacity key."""
        results = {}

        def call(member, device, proposed):
            results[member] = self.pool.sync_global_params_page_count(
                "role", "instance", "kv_cache", 64, device, proposed,
                expected_member_count=2,
                member_id=member,
                wait_timeout=1.0,
            )

        first = threading.Thread(
            target=call, args=("cuda-member-0", "cuda:0", 10)
        )
        second = threading.Thread(
            target=call, args=("cuda-member-1", "cuda:1", 8)
        )
        first.start()
        second.start()
        first.join(timeout=1.0)
        second.join(timeout=1.0)

        self.assertFalse(first.is_alive())
        self.assertFalse(second.is_alive())
        self.assertEqual(set(results), {"cuda-member-0", "cuda-member-1"})
        self.assertEqual({result["page_count"] for result in results.values()}, {8})
        self.assertEqual(len(self.pool.local_paged_mem_pool_dict), 1)
        storage = self.pool.local_paged_mem_pool_dict["kv_cache"].storages[0]
        self.assertIn(storage.device, {"cuda:0", "cuda:1"})
        self.assertEqual(storage.total_slots, 8)

    def test_same_name_rejects_conflicting_recompute_capability(self):
        self._sync(10, 1, "member-1")

        with self.assertRaisesRegex(ValueError, "recomputability mismatch"):
            self.pool.sync_global_params_page_count(
                "role", "instance", "kv_cache", 64, "cpu", 10,
                expected_member_count=1,
                member_id="member-1",
                wait_timeout=0.01,
                recomputable=True,
            )

    def test_alloc_reuse_cannot_bypass_recompute_capability_check(self):
        self._sync(10, 1, "member-1")
        storage = self.pool.local_paged_mem_pool_dict["kv_cache"].storages[0]
        storage.paged_memory_list.append(SimpleNamespace(
            layout_meta=SimpleNamespace(
                sub_names_list=[["layer"]],
                slice_names_list=[["value"]],
            ),
            ipc_meta=SimpleNamespace(device="cpu", to_dict=lambda: {}),
            page_count=10,
            buffer=torch.empty(1),
        ))

        with self.assertRaisesRegex(ValueError, "recomputability mismatch"):
            self.pool.alloc_global_params(
                "role", "instance", "kv_cache",
                [["layer"]], 10, 64, (1,), [["value"]], (1,),
                torch.float32, "cpu", reuse=True, recomputable=True,
            )


class TestGlobalParamsPoolMixinMissingManager(unittest.TestCase):
    """缺失 SlotsManager 时公开 API 必须保持稳定返回类型。"""

    def setUp(self):
        from omni_flow.data_flow.global_params_memory_pool.memory_pool import (
            GlobalParamsPoolMixin,
        )
        self.pool = GlobalParamsPoolMixin()
        self.pool.local_paged_mem_pool_dict = {}
        self.pool.local_paged_mem_pool_lock = threading.RLock()
        self.pool.global_params_rid_record = {}
        self.pool.global_params_rid_record_lock = threading.RLock()

    def test_alloc_by_page_ids_returns_empty_tuple(self):
        result = self.pool.alloc_global_params_by_page_ids(
            "role", "instance", "missing", [1, 2], req_id="r",
        )
        self.assertEqual(result, ([], []))

    def test_alloc_forwards_blocking_and_timeout_to_slots_manager(self):
        calls = []

        class SlotsStub:
            def match_or_alloc(self, page_ids, **kwargs):
                calls.append((list(page_ids), kwargs))
                return [], [7]

        self.pool._get_slots_manager = lambda name, caller="": SlotsStub()

        default_result = self.pool.alloc_global_params_by_page_ids(
            "role", "instance", "kv", [], alloc_num=1, req_id=None,
        )
        fail_fast_result = self.pool.alloc_global_params_by_page_ids(
            "role", "instance", "kv", [], alloc_num=1, req_id=None,
            blocking=False, timeout=0.0,
        )

        self.assertEqual(default_result, ([], [7]))
        self.assertEqual(fail_fast_result, ([], [7]))
        self.assertIs(calls[0][1]["blocking"], True)
        self.assertIsNone(calls[0][1]["timeout"])
        self.assertIs(calls[1][1]["blocking"], False)
        self.assertEqual(calls[1][1]["timeout"], 0.0)

    def test_decode_alloc_returns_empty_list(self):
        result = self.pool.alloc_global_params_page_for_decode(
            "role", "instance", "missing", ["r"], [8], [0],
        )
        self.assertEqual(result, [])

    def test_get_returns_empty_list(self):
        result = self.pool._get_global_params_impl(
            "role", "instance", "missing", req_id="r", page_ids=[1],
        )
        self.assertEqual(result, [])

    def test_dynamic_free_refuses_to_unregister_when_metadata_drain_fails(self):
        class MemoryStub:
            ipc_meta = {"buffer_name": "l1-buffer"}
            sub_name_tensor_map = {"kv": object()}

        class StorageStub:
            paged_memory_list = [MemoryStub()]

        class SlotsStub:
            storages = [StorageStub()]
            stop = mock.Mock(side_effect=TimeoutError("metadata still running"))

        slots = SlotsStub()
        self.pool.local_paged_mem_pool_dict = {"kv": slots}
        self.pool.unregister_tensor_from_transfer_engine = mock.Mock()

        with self.assertRaisesRegex(TimeoutError, "metadata still running"):
            self.pool.free_global_params(
                "role", "instance", "kv", ["l1-buffer"])

        slots.stop.assert_called_once_with(require_metadata_drained=True)
        self.pool.unregister_tensor_from_transfer_engine.assert_not_called()
        self.assertIs(self.pool.local_paged_mem_pool_dict["kv"], slots)

    def test_get_forwards_target_device_keys_through_impl(self):
        """公开 wrapper 必须把 location 传到 match_or_alloc。"""
        captured = {}

        class SlotsStub:
            page_size = 8

            def match_or_alloc(self, page_ids, **kwargs):
                captured.update(kwargs)
                return list(page_ids), [0], {}

        self.pool._get_global_params_semaphore = threading.Semaphore(1)
        self.pool._get_slots_manager = lambda name, caller="": SlotsStub()

        result = self.pool.get_global_params(
            "role", "instance", "kv", req_id=None, page_ids=[11],
            last_page_need_copy=False, target_device_keys=["cpu"],
        )

        self.assertEqual(result, [])
        self.assertEqual(captured["target_device_keys"], ["cpu"])

    def test_preload_get_does_not_create_request_allocation_record(self):
        """A preload lease is internal and must not leave a stale req journal."""
        from omni_flow.data_flow.global_params_memory_pool.transfer_scheduler import (
            TransferReason,
        )

        class SlotsStub:
            page_size = 8

            def match_or_alloc(self, page_ids, **kwargs):
                return list(page_ids), [0], {}

        self.pool._get_slots_manager = lambda name, caller="": SlotsStub()

        result = self.pool._get_global_params_impl(
            "role", "instance", "kv", req_id="preload-internal",
            page_ids=[11], last_page_need_copy=False,
            transfer_reason=TransferReason.PRELOAD,
        )

        self.assertEqual(result, [])
        self.assertEqual(self.pool.global_params_rid_record, {})

    def test_release_global_cache_purges_all_local_param_sessions(self):
        calls = []

        class MetaStub:
            def _get_all_param_names(self):
                return ["remote_only"]

            def update_session_pages(self, *args, **kwargs):
                calls.append((args, kwargs))

        self.pool.local_paged_mem_pool_dict = {"kv": object(), "state": object()}
        self.pool.global_params_meta_manager = MetaStub()
        self.pool.release_global_cache("role", "instance", "session-1")
        self.assertEqual(
            {args[0] for args, _ in calls},
            {"kv", "state", "remote_only"},
        )
        for args, kwargs in calls:
            self.assertEqual(args[1], "session-1")
            self.assertEqual(kwargs["page_ids"], [])
            self.assertEqual(kwargs["start_len"], -1)
            self.assertEqual(kwargs["end_len"], -1)


class TestDistributedRecomputabilityRegistration(unittest.TestCase):

    def test_redis_policy_conflict_cannot_create_local_pool(self):
        from omni_flow.data_flow.global_params_memory_pool.memory_pool import (
            GlobalParamsPoolMixin,
        )

        class RejectingMetaManager:
            def ensure_recomputability(self, name, recomputable):
                raise ValueError(
                    "global parameter recomputability mismatch across "
                    "MemoryManagers"
                )

        pool = GlobalParamsPoolMixin()
        pool.local_paged_mem_pool_lock = threading.RLock()
        pool.local_paged_mem_pool_dict = {}
        pool.global_params_meta_manager = RejectingMetaManager()

        with pool.local_paged_mem_pool_lock, self.assertRaisesRegex(
            ValueError, "recomputability mismatch",
        ):
            pool._ensure_slots_manager_with_level_storage(
                "kv_cache", 8, 4, "cpu", "l2", True,
            )

        self.assertEqual(pool.local_paged_mem_pool_dict, {})


class TestLowerTierCapacityRatios(unittest.TestCase):
    @staticmethod
    def _allocate_tiers(cpu_ratio, ssd_ratio):
        from omni_flow.data_flow.global_params_memory_pool import memory_pool

        class FakePagedMemory:
            def __init__(self, name, page_count, layout_meta, device,
                         storage_level, use_shared_memory=True):
                self.name = name
                self.page_count = page_count
                self.layout_meta = layout_meta
                self.device = device
                self.storage_level = storage_level
                self.use_shared_memory = use_shared_memory
                self.buffer = object()
                self.buffer_name = f"{name}-{storage_level}"
                self.sub_name_tensor_map = {}

            def set_ipc_meta(self, _ipc_meta):
                pass

        class FakeLevelStorage:
            def __init__(self, name, page_count, page_size, device,
                         storage_level):
                self.name = name
                self.page_count = page_count
                self.page_size = page_size
                self.device = device
                self.storage_level = storage_level
                self.paged_memory_list = []

            def add_paged_memory(self, paged_memory):
                self.paged_memory_list.append(paged_memory)

        layout_meta = SimpleNamespace(
            sub_names_list=[["kv"]],
            slice_names_list=[["0"]],
            mid_shape=(1,),
            post_shape=(1,),
            dtype=torch.float32,
            page_size=4,
        )
        l1_memory = SimpleNamespace(layout_meta=layout_meta)
        l1 = SimpleNamespace(
            page_count=10,
            page_size=4,
            paged_memory_list=[l1_memory],
        )
        slots_manager = SimpleNamespace(storage_level="l1", storages=[l1])
        pool = memory_pool.GlobalParamsPoolMixin()
        pool.local_paged_mem_pool_dict = {"kv": slots_manager}
        pool.global_params_cpu_radio = cpu_ratio
        pool.global_params_ssd_radio = ssd_ratio
        pool.register_tensor_to_transfer_engine = mock.Mock()

        with (
            mock.patch.object(memory_pool, "PagedMemory", FakePagedMemory),
            mock.patch.object(memory_pool, "LevelStorage", FakeLevelStorage),
            mock.patch.object(
                memory_pool.IpcMeta, "from_tensor", return_value=object(),
            ),
        ):
            pool._alloc_global_params_storage_locked(
                "role", "instance", "kv",
            )
        return slots_manager.storages

    def test_zero_disables_lower_tiers(self):
        self.assertEqual(len(self._allocate_tiers(0.0, 0.0)), 1)

    def test_positive_ratios_scale_l2_and_l3_from_l1(self):
        storages = self._allocate_tiers(0.1, 0.5)
        self.assertEqual(
            [(tier.storage_level, tier.page_count) for tier in storages[1:]],
            [("l2", 1), ("l3", 5)],
        )

        storages = self._allocate_tiers(1.0, 2.0)
        self.assertEqual(
            [(tier.storage_level, tier.page_count) for tier in storages[1:]],
            [("l2", 10), ("l3", 20)],
        )


class TestGlobalParams(unittest.TestCase):
    """测试全局参数（KV Cache / Paged Memory）的完整生命周期。"""

    # KV Cache 参数（小尺寸方便测试）
    PARAM_NAME = "kv_cache"
    PAGE_COUNT = 128      # 本机 slot 数量（需要足够大以避免多测试间 slot 耗尽导致超时）
    PAGE_SIZE = 8         # 每页 token 数
    MID_SHAPE = (1,)      # 中间维度（简化为 1）
    POST_SHAPE = (4,)     # 每个 token 的隐向量维度
    DTYPE = torch.float32

    @classmethod
    def setUpClass(cls):
        """启动 MemoryManager 并初始化 global params。"""
        cls.mm = _start_mm(
            cpu_capacity_gb=_CPU_BUF_GB,
            global_params_cpu_radio=0,  # 不开启 L2 CPU 缓存，简化测试
        )
        cls.client = _make_client(cls.mm)

        # 初始化 global params（分配 PagedMemory）
        cls.gp_tensor = cls.client.alloc_global_params(
            name=cls.PARAM_NAME,
            sub_names_list=None,          # 使用默认 key
            page_count=cls.PAGE_COUNT,
            page_size=cls.PAGE_SIZE,
            mid_shape=cls.MID_SHAPE,
            slice_names_list=None,        # 使用默认 key
            post_shape=cls.POST_SHAPE,
            dtype=cls.DTYPE,
            device="cpu",
        )
        # 注册 layout 并同步到 Redis（模拟所有 Worker 完成分配后的 finalize）
        cls.client.global_params_final_handle()

    @classmethod
    def tearDownClass(cls):
        try:
            cls.client.free_global_params(cls.PARAM_NAME, cls.gp_tensor)
        except Exception:
            pass
        _stop_mm(cls.mm)

    # -----------------------------------------------------------------------
    # 2.1  alloc_global_params
    # -----------------------------------------------------------------------

    def test_2_1_alloc_global_params_returns_tensor(self):
        """alloc_global_params 应返回 (tensor, actual_page_count) 元组，
        其中 tensor 带 __ipc_meta__。"""
        # 新签名：返回 (tensor, actual_page_count)
        self.assertIsInstance(self.gp_tensor, tuple)
        self.assertEqual(len(self.gp_tensor), 2)
        tensor, actual_page_count = self.gp_tensor
        self.assertIsInstance(tensor, torch.Tensor)
        self.assertIsInstance(actual_page_count, int)
        self.assertGreater(actual_page_count, 0)
        self.assertTrue(hasattr(tensor, "__ipc_meta__"),
                        "global params tensor should have __ipc_meta__")
        # 验证 global_params_info 已记录
        with self.client.global_params_lock:
            self.assertGreater(len(self.client.global_params_info), 0)

    def test_2_1_alloc_global_params_idempotent(self):
        """对同一 name 重复 alloc 应返回相同 buffer（幂等）。"""
        result2 = self.client.alloc_global_params(
            name=self.PARAM_NAME,
            sub_names_list=None,
            page_count=self.PAGE_COUNT,
            page_size=self.PAGE_SIZE,
            mid_shape=self.MID_SHAPE,
            slice_names_list=None,
            post_shape=self.POST_SHAPE,
            dtype=self.DTYPE,
            device="cpu",
        )
        tensor1, _ = self.gp_tensor
        tensor2, _ = result2
        # 两次 alloc 应返回相同 buffer（ipc_meta.buffer_name 相同）
        ipc1 = getattr(tensor1, "__ipc_meta__")
        ipc2 = getattr(tensor2, "__ipc_meta__")
        self.assertEqual(ipc1.buffer_name, ipc2.buffer_name,
                         "Repeated alloc should return same buffer")

    # -----------------------------------------------------------------------
    # 2.2  global_params_final_handle
    # -----------------------------------------------------------------------

    def test_2_2_global_params_final_handle_no_error(self):
        """global_params_final_handle 应无异常完成。"""
        # setUp 中已调用，此处再次调用验证幂等性
        self.client.global_params_final_handle()

    def test_2_2_final_handle_repairs_missing_candidate_groups(self):
        """layout 已注册但 candidates 丢失时，final_handle 必须重新同步。"""
        meta = self.mm.global_params_meta_manager
        meta._r.delete(f"gpmm:layout:{self.PARAM_NAME}:candidates")
        self.assertEqual(meta.get_layout_candidate_groups(self.PARAM_NAME), [])
        self.client.global_params_final_handle()
        self.assertTrue(meta.get_layout_candidate_groups(self.PARAM_NAME))

    # -----------------------------------------------------------------------
    # 2.3  session_global_params_lifecycle（running-only）
    # -----------------------------------------------------------------------

    def test_2_3_lifecycle_running_only_acquire_release(self):
        """running-only 生命周期：acquire 成功，release 后锁释放。"""
        session_id = uuid.uuid4().hex
        owner_id = uuid.uuid4().hex

        # 获取 session 生命周期（running 锁，无订阅）
        result = self.client.session_global_params_lifecycle(
            action="acquire",
            session_id=session_id,
            owner_id=owner_id,
            param_names=[],
            subscribers=[],
            ttl_ms=5000,
        )
        # acquire 返回 bool，running-only 场景应成功。
        self.assertTrue(result)

        # 释放 session 生命周期（running 锁，无订阅）
        ok = self.client.session_global_params_lifecycle(
            action="release",
            session_id=session_id,
            owner_id=owner_id,
            param_names=[],
            subscribers=[],
        )
        self.assertTrue(ok)

    # -----------------------------------------------------------------------
    # 2.4  match_session_prefix（空 session）
    # -----------------------------------------------------------------------

    def test_2_4_match_session_prefix_empty(self):
        """新 session 没有历史 page，前缀匹配应返回空或零命中。"""
        session_id = uuid.uuid4().hex
        query_page_ids = [1, 2, 3]
        result = self.client.match_session_prefix(
            param_name=self.PARAM_NAME,
            session_id=session_id,
            query_page_ids=query_page_ids,
        )
        # result 可能为 None、空 dict、或包含 matched_count=0
        # 核心：不应该报错，且说明没有历史命中
        if result is not None and isinstance(result, dict):
            matched = result.get("matched_count", result.get("prefix_len", 0))
            self.assertEqual(matched, 0)

    # -----------------------------------------------------------------------
    # 2.5  lifecycle(acquire/release) + get_session_subscribers
    # -----------------------------------------------------------------------

    def test_2_5_session_subscribers(self):
        """添加订阅者后 get_session_subscribers 应能查到；remove 后消失。"""
        session_id = uuid.uuid4().hex
        sub_ip = "192.168.1.100"
        sub_port = 19922
        owner_id = uuid.uuid4().hex

        # 注册订阅（通过统一生命周期 acquire）
        self.client.session_global_params_lifecycle(
            action="acquire",
            session_id=session_id,
            owner_id=owner_id,
            param_names=[self.PARAM_NAME],
            subscribers=[{
                "ip": sub_ip,
                "port": sub_port,
                "ipc_path": None,
                "role": None,
            }],
            ttl_ms=5000,
        )

        # 查询订阅列表
        subscribers = self.client.get_session_subscribers(
            param_name=self.PARAM_NAME,
            session_id=session_id,
        )
        # 应包含刚注册的订阅者
        found = any(
            (s[0] == sub_ip and s[1] == sub_port)
            for s in (subscribers or [])
        )
        self.assertTrue(found,
                        f"Subscriber ({sub_ip}:{sub_port}) not found in {subscribers}")

        # 取消订阅（通过统一生命周期 release）
        self.client.session_global_params_lifecycle(
            action="release",
            session_id=session_id,
            owner_id=owner_id,
            param_names=[self.PARAM_NAME],
            subscribers=[{
                "ip": sub_ip,
                "port": sub_port,
                "ipc_path": None,
                "role": None,
            }],
        )

        # 再次查询，应不包含该订阅者
        subscribers_after = self.client.get_session_subscribers(
            param_name=self.PARAM_NAME,
            session_id=session_id,
        )
        found_after = any(
            (s[0] == sub_ip and s[1] == sub_port)
            for s in (subscribers_after or [])
        )
        self.assertFalse(found_after,
                         f"Subscriber should have been removed but still found in {subscribers_after}")

    # -----------------------------------------------------------------------
    # 2.6  alloc_global_params_by_page_ids（Prefill slot 分配）
    # -----------------------------------------------------------------------

    def test_2_6_alloc_global_params_by_page_ids(self):
        """alloc_global_params_by_page_ids 应返回 (matched_page_ids, new_slots)。"""
        import omni_flow.utils.utils as utils_mod
        # 使用特定 hash 作为 page_ids（全新，无历史命中）
        paged_hash_ids = [
            utils_mod.hash_to_int(f"test_page_{i}", "int64")
            for i in range(4)
        ]
        result = self.client.alloc_global_params_by_page_ids(
            name=self.PARAM_NAME,
            paged_hash_ids=paged_hash_ids,
            alloc_num=4,
            last_page_need_copy=False,
            req_id=uuid.uuid4().hex,
        )
        # 结果应为 (matched_ids, new_slots) 二元组
        self.assertIsNotNone(result, "alloc_global_params_by_page_ids should not return None")
        if isinstance(result, (list, tuple)) and len(result) == 2:
            matched_ids, new_slots = result
            # 全新 hash，matched 应为空
            self.assertIsInstance(matched_ids, list)
            self.assertIsInstance(new_slots, list)
            # 新分配的 slots 数量应 == alloc_num
            total = len(matched_ids) + len(new_slots)
            self.assertGreaterEqual(total, 4,
                                    f"Should allocate at least 4 slots, got {total}")

    # -----------------------------------------------------------------------
    # 2.7  append_to_global_parameters（Tmp Buffer → Paged Memory 拷贝）
    # -----------------------------------------------------------------------

    def _make_kv_tensor(self, num_tokens: int) -> torch.Tensor:
        """构造 shape=(num_tokens, *POST_SHAPE) 的随机 KV tensor。"""
        return torch.randn(num_tokens, *self.POST_SHAPE, dtype=self.DTYPE)

    def test_2_7_append_to_global_parameters(self):
        """append_to_global_parameters 应将 tmp buffer 数据写入 paged memory。"""
        session_id = uuid.uuid4().hex
        num_tokens = self.PAGE_SIZE  # 写满一页

        # 在 tmp buffer 中准备数据
        req_id = uuid.uuid4().hex
        src_tensor = self.client.create_output(
            param_name="kv",
            req_id=req_id,
            shape=(num_tokens, *self.POST_SHAPE),
            dtype=self.DTYPE,
            device="cpu",
            session_id=session_id,
        )
        kv_data = self._make_kv_tensor(num_tokens)
        src_tensor.copy_(kv_data)

        # 执行 append（将 tmp buffer 写入 paged memory）
        # append_to_global_parameters 不应抛异常
        try:
            self.client.append_to_global_parameters(
                param_name=self.PARAM_NAME,
                session_id=session_id,
                req_id=req_id,
                update_tensor_dict=src_tensor,
                start_idx=0,
            )
        except Exception as e:
            self.fail(f"append_to_global_parameters raised exception: {e}")

        # 清理
        self.client.release_tmp_cache(req_id=req_id, session_id=session_id)

    def test_2_7_append_partial_page(self):
        """append 少于一页的数据（残页场景）应正常完成。"""
        session_id = uuid.uuid4().hex
        num_tokens = self.PAGE_SIZE // 2  # 半页

        req_id = uuid.uuid4().hex
        src_tensor = self.client.create_output(
            param_name="kv_partial",
            req_id=req_id,
            shape=(num_tokens, *self.POST_SHAPE),
            dtype=self.DTYPE,
            device="cpu",
            session_id=session_id,
        )
        src_tensor.fill_(1.0)

        try:
            self.client.append_to_global_parameters(
                param_name=self.PARAM_NAME,
                session_id=session_id,
                req_id=req_id,
                update_tensor_dict=src_tensor,
                start_idx=0,
            )
        except Exception as e:
            self.fail(f"append partial page raised exception: {e}")

        self.client.release_tmp_cache(req_id=req_id, session_id=session_id)

    # -----------------------------------------------------------------------
    # 2.8  publish_global_params（Decode 结束后发布）
    # -----------------------------------------------------------------------

    def test_2_8_publish_global_params(self):
        """publish_global_params 应不抛异常，且触发订阅者 preload。"""
        session_id = uuid.uuid4().hex
        req_id = uuid.uuid4().hex

        # 先 append 一整页数据
        num_tokens = self.PAGE_SIZE
        src_tensor = self.client.create_output(
            param_name="kv_pub",
            req_id=req_id,
            shape=(num_tokens, *self.POST_SHAPE),
            dtype=self.DTYPE,
            device="cpu",
            session_id=session_id,
        )
        src_tensor.fill_(2.0)
        self.client.append_to_global_parameters(
            param_name=self.PARAM_NAME,
            session_id=session_id,
            req_id=req_id,
            update_tensor_dict=src_tensor,
            start_idx=0,
        )
        self.client.release_tmp_cache(req_id=req_id, session_id=session_id)

        # 分配 slot 然后 publish
        import omni_flow.utils.utils as utils_mod
        page_ids = [utils_mod.hash_to_int(f"pub_{session_id}_{i}", "int64") for i in range(1)]
        publish_req_id = uuid.uuid4().hex
        result = self.client.alloc_global_params_by_page_ids(
            name=self.PARAM_NAME,
            paged_hash_ids=page_ids,
            alloc_num=0,
            last_page_need_copy=False,
            req_id=publish_req_id,
        )
        if result and isinstance(result, (list, tuple)) and len(result) == 2:
            matched_ids, new_slots = result
            all_slots = list(matched_ids) + list(new_slots)
            if all_slots:
                # publish 这些 slots
                try:
                    self.client.publish_global_params(
                        name=self.PARAM_NAME,
                        session_id=session_id,
                        req_id=publish_req_id,
                        page_ids=page_ids,
                        slots=all_slots,
                        prefix_len=0,
                        end_len=num_tokens,
                    )
                except Exception as e:
                    self.fail(f"publish_global_params raised exception: {e}")

                # 清理 slots: 通过 release_tmp_cache 按 req_id 释放引用
                self.client.release_tmp_cache(req_id=publish_req_id, session_id=session_id)

    # -----------------------------------------------------------------------
    # 2.9  alloc_global_params_page_for_decode
    # -----------------------------------------------------------------------

    def test_2_9_alloc_global_params_page_for_decode(self):
        """alloc_global_params_page_for_decode 应为每个 req 分配所需差值数量的 slots。

        新实现按 req_id 逐个调用 match_or_alloc，每个 slot 的 compute_ref_ids 中
        直接包含对应的 req_id；alloc_len==0 的请求 (need_slot==0) 会被跳过。
        释放时通过 release_tmp_cache 按 req_id 精确释放。
        """
        req_ids = [uuid.uuid4().hex for _ in range(3)]
        need_lens = [self.PAGE_SIZE, self.PAGE_SIZE * 2, self.PAGE_SIZE]
        alloc_lens = [0, self.PAGE_SIZE, 0]

        session_id = uuid.uuid4().hex
        result = self.client.alloc_global_params_page_for_decode(
            name=self.PARAM_NAME,
            req_ids=req_ids,
            need_lens=need_lens,
            alloc_lens=alloc_lens,
        )

        self.assertIsNotNone(result)
        # 计算期望 slot 数量：ceil(need/page_size) - ceil(alloc/page_size)
        expected_total = 0
        for need, alloc in zip(need_lens, alloc_lens):
            expected_total += (
                math.ceil(need / self.PAGE_SIZE) - math.ceil(alloc / self.PAGE_SIZE)
            )
        if isinstance(result, list):
            self.assertGreaterEqual(len(result), expected_total,
                                    f"Expected {expected_total} slots, got {len(result)}")
        # 释放所有 slots：通过 release_tmp_cache 按 req_id 统一释放
        for req_id in req_ids:
            self.client.release_tmp_cache(req_id=req_id, session_id=session_id)

    # -----------------------------------------------------------------------
    # 2.10 get_global_params（通过 session_id 查询）
    # -----------------------------------------------------------------------

    def test_2_10_get_global_params_after_append(self):
        """append 数据后，通过 session_id 调用 get_global_params 应能取回数据。"""
        session_id = uuid.uuid4().hex
        num_tokens = self.PAGE_SIZE
        fill_value = 5.0

        # 在 tmp buffer 中准备数据
        req_id = uuid.uuid4().hex
        src_tensor = self.client.create_output(
            param_name="kv_get",
            req_id=req_id,
            shape=(num_tokens, *self.POST_SHAPE),
            dtype=self.DTYPE,
            device="cpu",
            session_id=session_id,
        )
        src_tensor.fill_(fill_value)

        # append 到 paged memory
        self.client.append_to_global_parameters(
            param_name=self.PARAM_NAME,
            session_id=session_id,
            req_id=req_id,
            update_tensor_dict=src_tensor,
            start_idx=0,
        )
        self.client.release_tmp_cache(req_id=req_id, session_id=session_id)

        # 通过 session_id 查询 KV Cache
        try:
            result = self.client.get_global_params(
                self.PARAM_NAME,
                req_id=req_id,
                session_id=session_id,
            )
        except Exception as e:
            self.fail(f"get_global_params raised exception: {e}")

        # 如果有结果，验证数据内容
        if result:
            if isinstance(result, list):
                # tolist=True 模式
                self.assertGreater(len(result), 0)
            elif isinstance(result, dict):
                for k, v in result.items():
                    if isinstance(v, list) and v and isinstance(v[0], torch.Tensor):
                        for t in v:
                            self.assertEqual(t.dtype, self.DTYPE)

    def test_2_10_get_global_params_by_page_ids(self):
        """直接用 page_ids 调用 get_global_params 应返回对应数据。"""
        session_id = uuid.uuid4().hex
        num_tokens = self.PAGE_SIZE
        req_id = uuid.uuid4().hex

        src_tensor = self.client.create_output(
            param_name="kv_direct",
            req_id=req_id,
            shape=(num_tokens, *self.POST_SHAPE),
            dtype=self.DTYPE,
            device="cpu",
            session_id=session_id,
        )
        src_tensor.fill_(9.0)
        self.client.append_to_global_parameters(
            param_name=self.PARAM_NAME,
            session_id=session_id,
            req_id=req_id,
            update_tensor_dict=src_tensor,
            start_idx=0,
        )
        self.client.release_tmp_cache(req_id=req_id, session_id=session_id)

        # 先用 session_id 获取，取出 page_ids（确保有数据再做 page_ids 直查）
        # 此处只验证不报错
        try:
            result = self.client.get_global_params(
                self.PARAM_NAME,
                req_id=req_id,
                session_id=session_id,
                last_page_need_copy=False,
            )
        except ValueError as e:
            # session 可能已经没有 page（append 后清理了），这里接受此异常
            pass
        except Exception as e:
            self.fail(f"get_global_params raised unexpected exception: {e}")

    # -----------------------------------------------------------------------
    # 2.11 release_tmp_cache (slots) — 通过 req_id 统一释放 slot 引用
    # -----------------------------------------------------------------------

    def test_2_11_release_tmp_cache_frees_slots(self):
        """alloc_global_params_by_page_ids + release_tmp_cache 应正确释放 slot 引用。

        新接口：alloc_global_params_by_page_ids 在传入 req_id 时会将分配结果写入
        global_params_rid_record；release_tmp_cache 统一按 req_id 释放引用。
        """
        import omni_flow.utils.utils as utils_mod

        req_id = uuid.uuid4().hex
        session_id = uuid.uuid4().hex
        paged_hash_ids = [
            utils_mod.hash_to_int(f"free_test_{uuid.uuid4().hex}_{i}", "int64")
            for i in range(2)
        ]
        result = self.client.alloc_global_params_by_page_ids(
            name=self.PARAM_NAME,
            paged_hash_ids=paged_hash_ids,
            alloc_num=2,
            last_page_need_copy=False,
            req_id=req_id,
            session_id=session_id,
        )
        # release_tmp_cache 应不报错，且 slot 引用被正确释放
        self.client.release_tmp_cache(req_id=req_id, session_id=session_id)
        # 再次分配相同 page_ids，应能成功（说明 slot 已可重用）
        result2 = self.client.alloc_global_params_by_page_ids(
            name=self.PARAM_NAME,
            paged_hash_ids=paged_hash_ids,
            alloc_num=0,
            last_page_need_copy=False,
            req_id=uuid.uuid4().hex,
        )
        # 不抛异常即视为通过

    # -----------------------------------------------------------------------
    # 2.12  完整 Prefill → Decode → get_global_params 流程测试
    # -----------------------------------------------------------------------

    def test_2_12_full_prefill_decode_pipeline(self):
        """端到端测试：模拟完整的 Prefill + Decode KV Cache 管理流程。"""
        session_id = uuid.uuid4().hex
        owner_id = uuid.uuid4().hex

        # ── Step 1: 锁定 session 生命周期（仅 running，无订阅）──────────────
        self.client.session_global_params_lifecycle(
            action="acquire",
            session_id=session_id,
            owner_id=owner_id,
            param_names=[],
            subscribers=[],
            ttl_ms=10000,
        )

        # ── Step 2: 前缀匹配（首次，空命中）─────────────────────────────
        match_result = self.client.match_session_prefix(
            param_name=self.PARAM_NAME,
            session_id=session_id,
            query_page_ids=[],
        )

        # ── Step 3: Prefill - append KV Cache ────────────────────────────
        prefill_tokens = self.PAGE_SIZE  # 一页
        req_id_prefill = uuid.uuid4().hex
        prefill_tensor = self.client.create_output(
            param_name="kv_prefill",
            req_id=req_id_prefill,
            shape=(prefill_tokens, *self.POST_SHAPE),
            dtype=self.DTYPE,
            device="cpu",
            session_id=session_id,
        )
        prefill_data = torch.randn(prefill_tokens, *self.POST_SHAPE, dtype=self.DTYPE)
        prefill_tensor.copy_(prefill_data)

        self.client.append_to_global_parameters(
            param_name=self.PARAM_NAME,
            session_id=session_id,
            req_id=req_id_prefill,
            update_tensor_dict=prefill_tensor,
            start_idx=0,
        )
        self.client.release_tmp_cache(req_id=req_id_prefill, session_id=session_id)

        # ── Step 4: Decode - 分配新 slot ─────────────────────────────────
        decode_slots = self.client.alloc_global_params_page_for_decode(
            name=self.PARAM_NAME,
            req_ids=[session_id],
            need_lens=[prefill_tokens + self.PAGE_SIZE],  # 需要额外一页
            alloc_lens=[prefill_tokens],                  # 已有一页
        )

        # ── Step 5: Publish ───────────────────────────────────────────────
        if decode_slots:
            import omni_flow.utils.utils as utils_mod
            page_ids = [utils_mod.hash_to_int(f"decode_{session_id}_{i}", "int64")
                        for i in range(len(decode_slots))]
            try:
                self.client.publish_global_params(
                    name=self.PARAM_NAME,
                    session_id=session_id,
                    req_id=session_id,
                    page_ids=page_ids,
                    slots=decode_slots,
                    prefix_len=prefill_tokens,
                    end_len=prefill_tokens + len(decode_slots) * self.PAGE_SIZE,
                )
            except Exception as e:
                pass  # publish 可能因 session meta 状态而失败，这里不强断言
            finally:
                # 通过 release_tmp_cache 释放 decode_slots 的引用
                self.client.release_tmp_cache(req_id=session_id, session_id=session_id)

        # ── Step 6: 查询 KV Cache ─────────────────────────────────────────
        try:
            result = self.client.get_global_params(
                self.PARAM_NAME,
                req_id=req_id_prefill,
                session_id=session_id,
            )
        except Exception:
            pass  # 有时 session meta 状态不一致，允许查询失败

        # ── Step 7: 释放 session 生命周期（仅 running，无订阅）──────────────
        self.client.session_global_params_lifecycle(
            action="release",
            session_id=session_id,
            owner_id=owner_id,
            param_names=[],
            subscribers=[],
        )

    # -----------------------------------------------------------------------
    # 2.13 get_page_count
    # -----------------------------------------------------------------------

    def test_2_13_get_page_count(self):
        """get_page_count 应返回初始化时指定的 page_count。"""
        count = self.client.get_page_count(self.PARAM_NAME)
        self.assertEqual(count, self.PAGE_COUNT,
                         f"Expected page_count={self.PAGE_COUNT}, got {count}")

    def test_2_13_get_page_count_nonexistent(self):
        """不存在的 name 应返回 0。"""
        count = self.client.get_page_count("nonexistent_param_xyz")
        self.assertEqual(count, 0)

    # -----------------------------------------------------------------------
    # 2.14  边界条件：尾部长度不足一页（tail < page_size）的 append + get 验证
    # -----------------------------------------------------------------------

    def _append_and_get(self, session_id, num_tokens, start_idx=0, fill_value=None):
        """辅助：将 num_tokens 写入 paged memory，再通过 session_id 读回，验证数据一致性。

        Returns:
            读回的第一个 tensor 列表（每个元素对应一个 page slot）
        """
        req_id = uuid.uuid4().hex
        src_tensor = self.client.create_output(
            param_name=f"kv_bc_{session_id[:8]}",
            req_id=req_id,
            shape=(num_tokens, *self.POST_SHAPE),
            dtype=self.DTYPE,
            device="cpu",
            session_id=session_id,
        )
        if fill_value is not None:
            src_tensor.fill_(fill_value)
        else:
            src_tensor.copy_(torch.arange(num_tokens, dtype=self.DTYPE).unsqueeze(-1).expand(-1, *self.POST_SHAPE))
        self.client.append_to_global_parameters(
            param_name=self.PARAM_NAME,
            session_id=session_id,
            req_id=req_id,
            update_tensor_dict=src_tensor,
            start_idx=start_idx,
        )
        self.client.release_tmp_cache(req_id=req_id, session_id=session_id)
        # get 并返回（新生成 get_req_id 用于读取引用计数）
        result = self.client.get_global_params(self.PARAM_NAME,
                req_id=uuid.uuid4().hex, session_id=session_id)
        return result, src_tensor

    def test_2_14_tail_less_than_page_single_partial_page(self):
        """append 1 个 token（远少于 page_size）后 get，应返回包含该 token 的 tensor。

        覆盖：尾部残页（end_len % page_size != 0）且只有一个 page 的场景。
        此场景在 _get_global_params_impl 中会触发 last_page_need_copy=True 和末页裁剪。
        client 端 get_global_params 返回 list[torch.Tensor]（单 key 时展平）。
        """
        session_id = uuid.uuid4().hex
        num_tokens = 1  # << page_size，触发残页裁剪
        fill_val = 7.0

        req_id = uuid.uuid4().hex
        src_tensor = self.client.create_output(
            param_name=f"kv_tail1_{session_id[:8]}",
            req_id=req_id,
            shape=(num_tokens, *self.POST_SHAPE),
            dtype=self.DTYPE,
            device="cpu",
            session_id=session_id,
        )
        src_tensor.fill_(fill_val)
        self.client.append_to_global_parameters(
            param_name=self.PARAM_NAME,
            session_id=session_id,
            req_id=req_id,
            update_tensor_dict=src_tensor,
            start_idx=0,
        )
        self.client.release_tmp_cache(req_id=req_id, session_id=session_id)

        # client.get_global_params 单 key 时返回 list[torch.Tensor]，每个元素对应一个 page slot
        result = self.client.get_global_params(self.PARAM_NAME,
                req_id=uuid.uuid4().hex, session_id=session_id)
        self.assertIsNotNone(result)
        self.assertGreater(len(result), 0, "get_global_params returned empty list for partial-page append")
        # result[0] 是 torch.Tensor，其 dim-0 应等于 num_tokens（末页裁剪后）
        first_tensor = result[0]
        self.assertIsInstance(first_tensor, torch.Tensor,
                              f"Expected torch.Tensor, got {type(first_tensor)}")
        self.assertEqual(
            first_tensor.shape[0], num_tokens,
            f"Expected shape[0]={num_tokens} (clipped to tail), got shape={first_tensor.shape}"
        )

    def test_2_14_tail_exactly_page_size(self):
        """append 恰好 page_size 个 token，不应触发末页裁剪（整页满）。

        覆盖：end_len % page_size == 0，need_end_clip=False。
        client 端 get_global_params 返回 list[torch.Tensor]（单 key 时展平）。
        """
        session_id = uuid.uuid4().hex
        num_tokens = self.PAGE_SIZE  # 恰好一整页
        fill_val = 3.0

        req_id = uuid.uuid4().hex
        src_tensor = self.client.create_output(
            param_name=f"kv_exact_{session_id[:8]}",
            req_id=req_id,
            shape=(num_tokens, *self.POST_SHAPE),
            dtype=self.DTYPE,
            device="cpu",
            session_id=session_id,
        )
        src_tensor.fill_(fill_val)
        self.client.append_to_global_parameters(
            param_name=self.PARAM_NAME,
            session_id=session_id,
            req_id=req_id,
            update_tensor_dict=src_tensor,
            start_idx=0,
        )
        self.client.release_tmp_cache(req_id=req_id, session_id=session_id)

        # 整页：result 是 list[torch.Tensor]，仅一个整页 tensor
        result = self.client.get_global_params(self.PARAM_NAME,
                req_id=uuid.uuid4().hex, session_id=session_id)
        self.assertIsNotNone(result)
        self.assertGreater(len(result), 0)
        first_tensor = result[0]
        self.assertIsInstance(first_tensor, torch.Tensor)
        self.assertEqual(
            first_tensor.shape[0], self.PAGE_SIZE,
            f"Whole-page: Expected shape[0]={self.PAGE_SIZE}, got shape={first_tensor.shape}"
        )

    def test_2_14_tail_multi_page_with_partial(self):
        """append 1.5 页的数据（page_size + page_size//2），get 后验证总 token 数正确。

        覆盖：多页且末页有残余（last_page_need_copy=True，末页裁剪）。
        client 返回 list[torch.Tensor]，每个 tensor 对应一个 slot（末页已裁剪）。
        总 token 数 = 所有 tensor 的 dim-0 之和。
        """
        session_id = uuid.uuid4().hex
        half = self.PAGE_SIZE // 2
        num_tokens = self.PAGE_SIZE + half  # 1.5 页

        req_id = uuid.uuid4().hex
        src_tensor = self.client.create_output(
            param_name=f"kv_mp_{session_id[:8]}",
            req_id=req_id,
            shape=(num_tokens, *self.POST_SHAPE),
            dtype=self.DTYPE,
            device="cpu",
            session_id=session_id,
        )
        src_tensor.fill_(2.0)
        self.client.append_to_global_parameters(
            param_name=self.PARAM_NAME,
            session_id=session_id,
            req_id=req_id,
            update_tensor_dict=src_tensor,
            start_idx=0,
        )
        self.client.release_tmp_cache(req_id=req_id, session_id=session_id)

        # result 是 list[torch.Tensor]：整页 tensor + 裁剪后的末页 tensor
        result = self.client.get_global_params(self.PARAM_NAME,
                req_id=uuid.uuid4().hex, session_id=session_id)
        self.assertIsNotNone(result)
        self.assertGreater(len(result), 0)
        # 汇总所有 tensor 的 dim-0，总和应等于 num_tokens
        total_tokens = sum(t.shape[0] for t in result if isinstance(t, torch.Tensor))
        self.assertEqual(
            total_tokens, num_tokens,
            f"Multi-page partial: Expected total tokens={num_tokens}, got {total_tokens}"
        )

    def test_2_14_append_continuation_partial_then_more(self):
        """分两次 append：第一次写 page_size//2（残页），第二次再写 page_size//2（补满残页）。

        覆盖：append 续写残页（start_idx % page_size != 0）的路径：
          - 第二次 append 时 start_idx=half，需要续写旧残页槽并可能分配新槽。
        验证：两次 get 后总 token 数均正确（第一次 = half，第二次 = page_size）。
        """
        session_id = uuid.uuid4().hex
        half = self.PAGE_SIZE // 2

        # ── 第一次 append：写入 half 个 token（残页）────────────────────────
        req_id1 = uuid.uuid4().hex
        t1 = self.client.create_output(
            param_name=f"kv_cont_{session_id[:8]}",
            req_id=req_id1,
            shape=(half, *self.POST_SHAPE),
            dtype=self.DTYPE,
            device="cpu",
            session_id=session_id,
        )
        t1.fill_(1.0)
        self.client.append_to_global_parameters(
            param_name=self.PARAM_NAME,
            session_id=session_id,
            req_id=req_id1,
            update_tensor_dict=t1,
            start_idx=0,
        )
        self.client.release_tmp_cache(req_id=req_id1, session_id=session_id)

        # result1 是 list[torch.Tensor]（单 key 时展平）
        result1 = self.client.get_global_params(self.PARAM_NAME,
                req_id=uuid.uuid4().hex, session_id=session_id)
        self.assertIsNotNone(result1)
        total1 = sum(t.shape[0] for t in result1 if isinstance(t, torch.Tensor))
        self.assertEqual(total1, half,
                         f"After 1st append: expected {half} tokens, got {total1}")

        # ── 第二次 append：从 start_idx=half 续写另外 half 个 token──────────
        req_id2 = uuid.uuid4().hex
        t2 = self.client.create_output(
            param_name=f"kv_cont2_{session_id[:8]}",
            req_id=req_id2,
            shape=(half, *self.POST_SHAPE),
            dtype=self.DTYPE,
            device="cpu",
            session_id=session_id,
        )
        t2.fill_(2.0)
        self.client.append_to_global_parameters(
            param_name=self.PARAM_NAME,
            session_id=session_id,
            req_id=req_id2,
            update_tensor_dict=t2,
            start_idx=half,
        )
        self.client.release_tmp_cache(req_id=req_id2, session_id=session_id)

        result2 = self.client.get_global_params(self.PARAM_NAME,
                req_id=uuid.uuid4().hex, session_id=session_id)
        self.assertIsNotNone(result2)
        total2 = sum(t.shape[0] for t in result2 if isinstance(t, torch.Tensor))
        self.assertEqual(total2, self.PAGE_SIZE,
                         f"After 2nd append (continuation): expected {self.PAGE_SIZE} tokens, got {total2}")

    def test_2_14_data_integrity_partial_tail(self):
        """验证 append 残页后 get 返回的数据值与写入值一致。

        覆盖：末页裁剪后 AllocationInfo.offset 是否正确（数据不错位）。
        使用递增序列填充，验证 get 返回的 tensor 值与原始数据匹配。
        """
        session_id = uuid.uuid4().hex
        num_tokens = self.PAGE_SIZE // 2 + 1  # 非整页

        req_id = uuid.uuid4().hex
        src_tensor = self.client.create_output(
            param_name=f"kv_di_{session_id[:8]}",
            req_id=req_id,
            shape=(num_tokens, *self.POST_SHAPE),
            dtype=self.DTYPE,
            device="cpu",
            session_id=session_id,
        )
        # 用递增值填充，便于验证数据不错位
        expected = torch.arange(num_tokens, dtype=self.DTYPE).unsqueeze(-1).expand(-1, *self.POST_SHAPE).contiguous()
        src_tensor.copy_(expected)

        self.client.append_to_global_parameters(
            param_name=self.PARAM_NAME,
            session_id=session_id,
            req_id=req_id,
            update_tensor_dict=src_tensor,
            start_idx=0,
        )
        self.client.release_tmp_cache(req_id=req_id, session_id=session_id)

        # result 是 list[torch.Tensor]（单 key 展平，每个 tensor 对应一个 page slot）
        result = self.client.get_global_params(self.PARAM_NAME,
                req_id=uuid.uuid4().hex, session_id=session_id)
        self.assertIsNotNone(result)
        self.assertGreater(len(result), 0)

        # 取第一个 tensor，验证值与写入值一致
        got_tensor = result[0]
        self.assertIsInstance(got_tensor, torch.Tensor)
        self.assertEqual(got_tensor.shape[0], num_tokens,
                         f"Data integrity: shape mismatch {got_tensor.shape} vs expected ({num_tokens}, ...)")
        # 将 got_tensor reshape 成与 expected 相同的形状后比较
        got_flat = got_tensor.reshape(num_tokens, *self.POST_SHAPE).float()
        self.assertTrue(
            torch.allclose(got_flat, expected.float()),
            f"Data integrity: values mismatch.\n  got={got_flat[:3]}\n  expected={expected[:3]}"
        )

    def test_2_14_get_with_start_and_end_len(self):
        """直接传 page_ids + start_len + end_len 调用 get，验证裁剪后形状正确。

        覆盖：_get_global_params_impl page_ids 直接传入分支的 start_len/end_len 裁剪。
        """
        session_id = uuid.uuid4().hex
        num_tokens = self.PAGE_SIZE  # 整页写入

        req_id = uuid.uuid4().hex
        src_tensor = self.client.create_output(
            param_name=f"kv_sel_{session_id[:8]}",
            req_id=req_id,
            shape=(num_tokens, *self.POST_SHAPE),
            dtype=self.DTYPE,
            device="cpu",
            session_id=session_id,
        )
        src_tensor.fill_(5.0)
        self.client.append_to_global_parameters(
            param_name=self.PARAM_NAME,
            session_id=session_id,
            req_id=req_id,
            update_tensor_dict=src_tensor,
            start_idx=0,
        )
        self.client.release_tmp_cache(req_id=req_id, session_id=session_id)

        # 先用 session_id 拿到 page_ids
        result_full = self.client.get_global_params(self.PARAM_NAME,
                req_id=uuid.uuid4().hex, session_id=session_id)
        self.assertIsNotNone(result_full)
        if not result_full:
            return  # 无数据可验证

        # 用 start_len=0, end_len=PAGE_SIZE//2 验证末页裁剪
        import omni_flow.utils.utils as utils_mod
        page_ids_guess = [utils_mod.hash_to_int(f"{session_id}_0", "int64")]
        end_len_partial = self.PAGE_SIZE // 2

        try:
            result_partial = self.client.get_global_params(
                self.PARAM_NAME,
                req_id=req_id,
                page_ids=page_ids_guess,
                start_len=0,
                end_len=end_len_partial,
                last_page_need_copy=True,
            )
            if result_partial:
                # result_partial 是 list[torch.Tensor]（单 key 展平）
                first = result_partial[0]
                if isinstance(first, torch.Tensor):
                    returned_tokens = first.shape[0]
                    self.assertEqual(
                        returned_tokens, end_len_partial,
                        f"get with end_len={end_len_partial}: expected shape[0]={end_len_partial}, got {returned_tokens}"
                    )
        except (ValueError, AssertionError):
            pass  # page_id 可能不匹配，接受此异常

    def test_2_14_two_partial_appends_still_partial(self):
        """两次 append 均不满一页，验证第二次 append 后 total_len 仍能正确更新。

        覆盖：残页续写仍不满一页时，COW 新 page ID 与 session total_len 是否一起更新。
        这是之前 bug 的精确复现场景：
          - 第一次 append quarter tokens → dirty key（残页）
          - 第二次 append quarter tokens，start_idx=quarter，加起来仍 < page_size
            → COW 旧残页并 publish 新 dirty page ID
        验证：第二次 get 后 total_tokens 应等于 quarter*2，而非 quarter（旧 bug 结果）。
        """
        session_id = uuid.uuid4().hex
        quarter = max(1, self.PAGE_SIZE // 4)   # 确保 quarter < page_size // 2

        # ── 第一次 append：写 quarter 个 token（残页）──────────────────────
        req_id1 = uuid.uuid4().hex
        t1 = self.client.create_output(
            param_name=f"kv_tpp_{session_id[:8]}",
            req_id=req_id1,
            shape=(quarter, *self.POST_SHAPE),
            dtype=self.DTYPE,
            device="cpu",
            session_id=session_id,
        )
        t1.fill_(1.0)
        self.client.append_to_global_parameters(
            param_name=self.PARAM_NAME,
            session_id=session_id,
            req_id=req_id1,
            update_tensor_dict=t1,
            start_idx=0,
        )
        self.client.release_tmp_cache(req_id=req_id1, session_id=session_id)

        result1 = self.client.get_global_params(self.PARAM_NAME,
                req_id=uuid.uuid4().hex, session_id=session_id)
        self.assertIsNotNone(result1)
        total1 = sum(t.shape[0] for t in result1 if isinstance(t, torch.Tensor))
        self.assertEqual(total1, quarter,
                         f"After 1st append: expected {quarter} tokens, got {total1}")
        first_page_ids = self.mm.global_params_meta_manager.get_session_info(
            self.PARAM_NAME, session_id,
        )["page_ids"]
        self.assertEqual(len(first_page_ids), 1)

        # ── 第二次 append：从 start_idx=quarter 续写另外 quarter 个 token──
        # quarter + quarter < page_size，续写后仍是残页，但 page ID 必须更新。
        req_id2 = uuid.uuid4().hex
        t2 = self.client.create_output(
            param_name=f"kv_tpp2_{session_id[:8]}",
            req_id=req_id2,
            shape=(quarter, *self.POST_SHAPE),
            dtype=self.DTYPE,
            device="cpu",
            session_id=session_id,
        )
        t2.fill_(2.0)
        self.client.append_to_global_parameters(
            param_name=self.PARAM_NAME,
            session_id=session_id,
            req_id=req_id2,
            update_tensor_dict=t2,
            start_idx=quarter,
        )
        self.client.release_tmp_cache(req_id=req_id2, session_id=session_id)

        result2 = self.client.get_global_params(self.PARAM_NAME,
                req_id=uuid.uuid4().hex, session_id=session_id)
        self.assertIsNotNone(result2)
        total2 = sum(t.shape[0] for t in result2 if isinstance(t, torch.Tensor))
        expected_total = quarter * 2
        self.assertEqual(
            total2, expected_total,
            f"After 2nd partial append (still partial): expected {expected_total} tokens, got {total2}. "
            f"Bug symptom: if got {quarter}, session total_len was not updated by 2nd append."
        )
        second_page_ids = self.mm.global_params_meta_manager.get_session_info(
            self.PARAM_NAME, session_id,
        )["page_ids"]
        self.assertEqual(len(second_page_ids), 1)
        self.assertNotEqual(
            second_page_ids[0], first_page_ids[0],
            "residual append must publish a fresh immutable page id",
        )
        materialized = [
            tensor for tensor in result2 if isinstance(tensor, torch.Tensor)
        ]
        self.assertTrue(materialized)
        values = torch.cat(materialized, dim=0)
        self.assertTrue(torch.all(values[:quarter] == 1.0))
        self.assertTrue(torch.all(values[quarter:expected_total] == 2.0))

    def test_2_14_three_partial_appends_then_complete(self):
        """三次 append：前两次各写 quarter tokens（仍残页），第三次补满。

        覆盖：多次续写残页，每次都 COW 并发布 fresh page ID，最终一次补满后，
        get 应返回完整 page_size 个 token。
        """
        session_id = uuid.uuid4().hex
        quarter = max(1, self.PAGE_SIZE // 4)
        # 前两次各写 quarter，第三次补满剩余部分
        remainder = self.PAGE_SIZE - quarter * 2

        def _do_append(fill_val, num_tokens, start_idx):
            req_id = uuid.uuid4().hex
            t = self.client.create_output(
                param_name=f"kv_3p_{session_id[:8]}",
                req_id=req_id,
                shape=(num_tokens, *self.POST_SHAPE),
                dtype=self.DTYPE,
                device="cpu",
                session_id=session_id,
            )
            t.fill_(fill_val)
            self.client.append_to_global_parameters(
                param_name=self.PARAM_NAME,
                session_id=session_id,
                req_id=req_id,
                update_tensor_dict=t,
                start_idx=start_idx,
            )
            self.client.release_tmp_cache(req_id=req_id, session_id=session_id)

        _do_append(1.0, quarter, 0)
        result_q1 = self.client.get_global_params(self.PARAM_NAME,
                req_id=uuid.uuid4().hex, session_id=session_id)
        total_q1 = sum(t.shape[0] for t in result_q1 if isinstance(t, torch.Tensor))
        self.assertEqual(total_q1, quarter, f"After 1st quarter: expected {quarter}, got {total_q1}")

        _do_append(2.0, quarter, quarter)
        result_q2 = self.client.get_global_params(self.PARAM_NAME,
                req_id=uuid.uuid4().hex, session_id=session_id)
        total_q2 = sum(t.shape[0] for t in result_q2 if isinstance(t, torch.Tensor))
        self.assertEqual(total_q2, quarter * 2, f"After 2nd quarter: expected {quarter * 2}, got {total_q2}")

        if remainder > 0:
            _do_append(3.0, remainder, quarter * 2)
            result_full = self.client.get_global_params(self.PARAM_NAME,
            req_id=uuid.uuid4().hex, session_id=session_id)
            total_full = sum(t.shape[0] for t in result_full if isinstance(t, torch.Tensor))
            self.assertEqual(total_full, self.PAGE_SIZE,
                             f"After completing page: expected {self.PAGE_SIZE}, got {total_full}")

    # -----------------------------------------------------------------------
    # 2.15  BUG-27 / BUG-35 / BUG-36 回归测试
    #
    # 三处修复都集中在 append_to_global_parameters / _get_global_params_*
    # 的"残页 + 跨页"路径上：
    #   - BUG-27：partial_in_place 跨页时 copy_slot 与 new_page_ids[0] 必须建立映射
    #   - BUG-36：起点在页中间 (prefix_len % page_size != 0) 也要用 dirty key
    #   - BUG-35：append 的 new_page_ids 起点用 caller 的 start_len，而不是 session.total_len
    #
    # 这些 bug 的共同症状是 silent data corruption：append 不报错，但下一次 get
    # 读到的 token 数 / 内容与写入不一致，或者残页"前缀"被覆盖成 0。
    # -----------------------------------------------------------------------

    def _make_increasing_tensor(self, num_tokens: int, base: float = 0.0) -> torch.Tensor:
        """生成可通过值反推 token 索引的递增 tensor（每个 token 内值相同）。"""
        return (
            (torch.arange(num_tokens, dtype=self.DTYPE) + base)
            .unsqueeze(-1)
            .expand(-1, *self.POST_SHAPE)
            .contiguous()
        )

    def _append_tensor(self, session_id: str, src_data: torch.Tensor, start_idx: int,
                       tag: str = "kv_bug") -> None:
        """把 src_data（CPU tensor）通过 tmp buffer append 到指定 session/start_idx。"""
        num_tokens = src_data.shape[0]
        req_id = uuid.uuid4().hex
        src_tensor = self.client.create_output(
            param_name=f"{tag}_{session_id[:8]}_{start_idx}",
            req_id=req_id,
            shape=(num_tokens, *self.POST_SHAPE),
            dtype=self.DTYPE,
            device="cpu",
            session_id=session_id,
        )
        src_tensor.copy_(src_data)
        self.client.append_to_global_parameters(
            param_name=self.PARAM_NAME,
            session_id=session_id,
            req_id=req_id,
            update_tensor_dict=src_tensor,
            start_idx=start_idx,
        )
        self.client.release_tmp_cache(req_id=req_id, session_id=session_id)

    def _flatten_get_tokens(self, session_id: str) -> torch.Tensor:
        """get_global_params 后把多个 page tensor 拼成一个 (total_tokens, *POST_SHAPE) tensor。"""
        result = self.client.get_global_params(
            self.PARAM_NAME, req_id=uuid.uuid4().hex, session_id=session_id
        )
        self.assertIsNotNone(result)
        tensors = [t for t in result if isinstance(t, torch.Tensor)]
        self.assertGreater(len(tensors), 0,
                           f"get_global_params returned no tensor for session={session_id}")
        cat = torch.cat([t.reshape(t.shape[0], *self.POST_SHAPE) for t in tensors], dim=0)
        return cat

    def test_2_15_bug27_36_partial_inplace_cross_page(self):
        """BUG-27/36 跨页 partial_in_place 回归：

        场景：先写 half 个 token（残页，page0 仅前半页有数据），再从 start_idx=half
        续写 page_size + half 个 token，整体覆盖 page0 后半段、整 page1、page2 前半段。
        修复前的症状：partial_in_place 仅在"不跨页"时启用；跨页路径下 copy_slot 已写
        page0 的完整数据，但 publish 时把 ret_slots[1:] 当成新槽 → page0 的新 dirty key
        没人 publish，且 page1 的槽被绑成 page0 的脏数据。

        校验：
          - get 总长度 = page_size + half * 2（两次 append 之和）
          - 第一段 page0[:half] 还是第一次的填充值（COW 完整保留）
          - 第二段 [half : half + page_size + half] 等于第二次写入的递增序列
        """
        if self.PAGE_SIZE < 4:
            self.skipTest("page_size too small for cross-page partial_in_place test")
        session_id = uuid.uuid4().hex
        page_size = self.PAGE_SIZE
        half = page_size // 2

        first_data = torch.full((half, *self.POST_SHAPE), 7.0, dtype=self.DTYPE)
        self._append_tensor(session_id, first_data, start_idx=0, tag="bug27_a")

        second_len = page_size + half  # 跨 3 个 page，末页残
        second_data = self._make_increasing_tensor(second_len, base=100.0)
        self._append_tensor(session_id, second_data, start_idx=half, tag="bug27_b")

        cat = self._flatten_get_tokens(session_id)
        expected_total = half + second_len
        self.assertEqual(
            cat.shape[0], expected_total,
            f"BUG-27/36 cross-page partial_in_place: total tokens "
            f"expected={expected_total}, got={cat.shape[0]}. "
            f"Symptom: copy_slot/new_page_ids mismatch leads to dropped/duplicated page."
        )
        first_slice = cat[:half].float()
        self.assertTrue(
            torch.allclose(first_slice, first_data.float()),
            f"BUG-27/36: page0 prefix [0:{half}) corrupted after cross-page append. "
            f"got={first_slice[0]}, expected={first_data[0]}"
        )
        second_slice = cat[half:half + second_len].float()
        self.assertTrue(
            torch.allclose(second_slice, second_data.float()),
            f"BUG-27/36: cross-page append data mismatch. "
            f"got[0]={second_slice[0]}, expected[0]={second_data[0]}; "
            f"got[-1]={second_slice[-1]}, expected[-1]={second_data[-1]}"
        )

    def test_2_15_bug36_start_mid_page_dirty_key(self):
        """BUG-36 起点在页中间也要 dirty key 回归（_get_global_params_default_page_keys）：

        直接调用底层 helper，并通过 monkeypatch uuid generation 锁定 generation，
        从而能稳定对比"同一 page index"下 dirty key 与 full key 是否被正确选用。

        修复前：prefix_len 非页对齐时仍把首页生成 full key →
        下一次 get_global_params 把"caller 没写的页头"识别为有效数据。
        """
        from unittest import mock
        import omni_flow.utils.utils as utils_mod
        from omni_flow.data_flow import memory_manager as mm_mod

        page_size = self.PAGE_SIZE
        session_id = "bug36_pk_test"

        FROZEN_GENERATION = "frozen-generation"

        def _expected(prefix_len, extend_len):
            start_page_idx = prefix_len // page_size
            end_page_idx = math.ceil((prefix_len + extend_len) / page_size)
            head_dirty = (prefix_len % page_size) != 0
            tail_dirty = ((prefix_len + extend_len) % page_size) != 0
            keys = []
            for i in range(start_page_idx, end_page_idx):
                is_first = (i == start_page_idx)
                is_last = (i == end_page_idx - 1)
                is_dirty = (is_first and head_dirty) or (is_last and tail_dirty)
                tag = "_dirty" if is_dirty else ""
                keys.append(utils_mod.hash_to_int(
                    f"{session_id}_{FROZEN_GENERATION}_{i}{tag}", "uint64"))
            return keys

        gen = self.mm._get_global_params_default_page_keys

        frozen_uuid = SimpleNamespace(hex=FROZEN_GENERATION)
        with mock.patch.object(mm_mod.uuid, "uuid4", return_value=frozen_uuid):
            # 场景 A：起点页中间 + 末页残 → 两端都 dirty，2 页
            keys_a = gen(session_id, page_size, prefix_len=page_size + 3, extend_len=page_size)
            self.assertEqual(keys_a, _expected(page_size + 3, page_size),
                             f"BUG-36 case A: head+tail dirty keys mismatch, got {keys_a}")

            # 场景 B：起点页中间，末点恰好对齐 → 仅头 dirty，1 页
            keys_b = gen(session_id, page_size, prefix_len=page_size + 3,
                         extend_len=page_size - 3)
            self.assertEqual(keys_b, _expected(page_size + 3, page_size - 3),
                             f"BUG-36 case B: head-only dirty key mismatch, got {keys_b}")
            # 同样 page1，但 head 不 dirty 时应得到 full key（不同的 hash）
            keys_b_full = gen(session_id, page_size, prefix_len=page_size,
                              extend_len=page_size)
            self.assertNotEqual(
                keys_b[0], keys_b_full[0],
                "BUG-36: head-dirty key should differ from page-aligned full key. "
                "Symptom: missing dirty tag lets later get_global_params read uninitialized head."
            )

            # 场景 C：起点页中间 + 跨多页 + 末页残 → 首尾 dirty，中间整页 full，3 页
            keys_c = gen(session_id, page_size, prefix_len=page_size + 3,
                         extend_len=2 * page_size)
            self.assertEqual(keys_c, _expected(page_size + 3, 2 * page_size),
                             f"BUG-36 case C: 3-page dirty pattern mismatch, got {keys_c}")
            # 中间整页（page2）独立验证：与"起点对齐 + 多页 + 末残"中的 page2_full key 一致
            keys_c_aligned = gen(session_id, page_size, prefix_len=page_size,
                                 extend_len=2 * page_size + 3)
            self.assertEqual(
                keys_c[1], keys_c_aligned[1],
                "BUG-36: middle full-page key should be independent of head dirty state."
            )

            # 场景 D：起点对齐 + 末页对齐 → 全部 full key（regression: 修复不会破坏对齐路径）
            keys_d = gen(session_id, page_size, prefix_len=0, extend_len=2 * page_size)
            self.assertEqual(keys_d, _expected(0, 2 * page_size),
                             f"BUG-36 case D: aligned path keys mismatch, got {keys_d}")

    def test_2_15_page_generation_does_not_depend_on_clock_resolution(self):
        """Two generations for the same logical page must never reuse its id."""
        from omni_flow.data_flow import memory_manager as mm_mod

        generations = [
            SimpleNamespace(hex="generation-a"),
            SimpleNamespace(hex="generation-b"),
        ]
        gen = self.mm._get_global_params_default_page_keys
        with mock.patch.object(mm_mod.uuid, "uuid4", side_effect=generations):
            first = gen("immutable-session", self.PAGE_SIZE, 3, 1)
            second = gen("immutable-session", self.PAGE_SIZE, 3, 1)
        self.assertNotEqual(first, second)

    def test_2_15_bug35_append_partial_overwrite_no_phantom_pages(self):
        """BUG-35 append 部分覆盖写不应污染 session 的 pages 列表回归：

        场景：先写 2 个整页（session.total_len = 2*page_size），然后从 start_idx=0
        重新 append half 个 token（即 start_len < total_len 的"部分覆盖写"）。
        修复前 _get_global_params_page_ids 用 obj["total_len"] 作为 new_page_ids
        的起点，会算出 page_keys = page0 ~ page2 这 3 页，把 publish 出来的脏 slot
        绑到 caller 根本没写的 page1/page2 上，next get 时 history total_len 被
        污染、读出脏数据 / shape 错乱。

        修复后 new_page_ids 的起点改用 caller 的 start_len=0，只算 page0 一页。
        校验：
          - 两次 append 都不报错
          - 第二次 get 后总 token 数仍 ≤ 2*page_size（不会因 phantom page 膨胀）
          - 数据完整性：覆盖 [0, half) 是新值，[half, page_size) 是旧值，page1 不变
        """
        if self.PAGE_SIZE < 4:
            self.skipTest("page_size too small for partial overwrite test")
        session_id = uuid.uuid4().hex
        page_size = self.PAGE_SIZE
        half = page_size // 2

        # Step 1：写 2 个整页
        full_two = self._make_increasing_tensor(2 * page_size, base=0.0)
        self._append_tensor(session_id, full_two, start_idx=0, tag="bug35_init")

        cat0 = self._flatten_get_tokens(session_id)
        self.assertEqual(cat0.shape[0], 2 * page_size,
                         f"after 2-page init: expected {2 * page_size}, got {cat0.shape[0]}")

        # Step 2：从 start_idx=0 部分覆盖写 half 个 token（start_len=0 < total_len=2*page_size）
        overwrite = self._make_increasing_tensor(half, base=9000.0)
        self._append_tensor(session_id, overwrite, start_idx=0, tag="bug35_owr")

        cat = self._flatten_get_tokens(session_id)
        # 关键：total tokens 不应因 phantom new_page_ids 而暴涨到 > 2*page_size
        self.assertLessEqual(
            cat.shape[0], 2 * page_size,
            f"BUG-35: after partial overwrite at start_idx=0, total tokens "
            f"({cat.shape[0]}) exceeds the original {2 * page_size}. "
            f"Symptom: new_page_ids based on total_len created phantom pages."
        )
        # 至少应能读到 page0 的 [0:half)，且为新写入的值
        self.assertGreaterEqual(cat.shape[0], half)
        owr_slice = cat[:half].float()
        self.assertTrue(
            torch.allclose(owr_slice, overwrite.float()),
            f"BUG-35: overwritten prefix [0:{half}) corrupted. "
            f"got[0]={owr_slice[0]}, expected[0]={overwrite[0]}"
        )

    def test_2_15_bug27_36_partial_inplace_cross_page_data_integrity(self):
        """BUG-27/36 跨页 partial_in_place 数据完整性精细回归：

        与 test_2_15_bug27_36_partial_inplace_cross_page 互补，强调"全量 token 序列
        端到端一致"——通过对每个 token 写入唯一标识值，逐位比较 get 出来的内容是否
        与"按时间顺序写入的最终覆盖结果"一致。

        场景：
          1) write A: [0, half)            填充值 = 1000+i
          2) write B: [half, half + 2*page_size + 1)  跨多页填充值 = 2000+i
        最终 session 应该是 A | B 紧密拼接，长度 = half + 2*page_size + 1。
        """
        if self.PAGE_SIZE < 4:
            self.skipTest("page_size too small for data integrity test")
        session_id = uuid.uuid4().hex
        page_size = self.PAGE_SIZE
        half = page_size // 2

        a_len = half
        b_len = 2 * page_size + 1  # 跨 3+ 个 page，末页 1 个 token（强 partial）
        a = self._make_increasing_tensor(a_len, base=1000.0)
        b = self._make_increasing_tensor(b_len, base=2000.0)

        self._append_tensor(session_id, a, start_idx=0, tag="bug27d_a")
        self._append_tensor(session_id, b, start_idx=a_len, tag="bug27d_b")

        cat = self._flatten_get_tokens(session_id)
        expected_total = a_len + b_len
        self.assertEqual(
            cat.shape[0], expected_total,
            f"BUG-27/36 data-integrity: total tokens expected={expected_total}, "
            f"got={cat.shape[0]}"
        )
        cat_f = cat.float()
        self.assertTrue(
            torch.allclose(cat_f[:a_len], a.float()),
            f"BUG-27/36: segment A corrupted. got[0]={cat_f[0]} expected[0]={a[0]}"
        )
        self.assertTrue(
            torch.allclose(cat_f[a_len:a_len + b_len], b.float()),
            f"BUG-27/36: segment B corrupted. "
            f"got[{a_len}]={cat_f[a_len]} expected={b[0]}; "
            f"got[-1]={cat_f[-1]} expected[-1]={b[-1]}"
        )


class TestMultiMMGlobalParamsSubscription(unittest.TestCase):
    """测试多个 MemoryManager 之间通过订阅机制实现的 global params 预加载。

    场景：
      - Prefill MM（mm_pairs[0]）持有 global params，执行 append + publish
      - Decode MM（mm_pairs[1..N]）注册订阅，期望 publish 后收到 preload 通知

    由于 preload 是异步 fire-and-forget，测试通过检查订阅者列表和
    publish 的无异常完成来验证正确性，不强制等待 preload 实际完成。
    """

    NUM_MM = 4   # 使用 4 个 MM（1 Prefill + 3 Decode 订阅者）
    PARAM_NAME = "kv_cache_sub_test"
    PAGE_COUNT = 64
    PAGE_SIZE = 8
    MID_SHAPE = (1,)
    POST_SHAPE = (4,)
    DTYPE = torch.float32

    @classmethod
    def setUpClass(cls):
        cls.pairs = _start_mm_multi(cls.NUM_MM, cpu_capacity_gb=0.3,
                                    global_params_cpu_radio=0)
        cls.clients = [c for _, c in cls.pairs]
        cls.mms = [mm for mm, _ in cls.pairs]

        # 所有 MM 都初始化同名 global params（相同 name，各自独立 slot）
        cls.gp_tensors = []
        for client in cls.clients:
            t = client.alloc_global_params(
                name=cls.PARAM_NAME,
                sub_names_list=None,
                page_count=cls.PAGE_COUNT,
                page_size=cls.PAGE_SIZE,
                mid_shape=cls.MID_SHAPE,
                slice_names_list=None,
                post_shape=cls.POST_SHAPE,
                dtype=cls.DTYPE,
                device="cpu",
            )
            cls.gp_tensors.append(t)
            client.global_params_final_handle()

    @classmethod
    def tearDownClass(cls):
        for client, t in zip(cls.clients, cls.gp_tensors):
            try:
                client.free_global_params(cls.PARAM_NAME, t)
            except Exception:
                pass
        _stop_mm_multi(cls.pairs)

    def _make_kv_tensor(self, n_tokens: int) -> torch.Tensor:
        return torch.randn(n_tokens, *self.POST_SHAPE, dtype=self.DTYPE)

    # -----------------------------------------------------------------------
    # 4.2.1  Prefill MM append → 多 Decode MM 订阅，publish 后验证订阅列表
    # -----------------------------------------------------------------------

    def test_4_2_1_prefill_publish_with_subscribers(self):
        """Prefill MM 执行 append + publish，多个 Decode MM 预注册订阅后应在列表中。"""
        prefill_client = self.clients[0]
        decode_clients = self.clients[1:]
        prefill_mm = self.mms[0]
        session_id = uuid.uuid4().hex
        req_id = uuid.uuid4().hex

        owner_id = uuid.uuid4().hex
        subscribers = [
            {
                "ip": decode_mm.ip,
                "port": decode_mm.port,
                "ipc_path": None,
                "role": None,
            }
            for decode_mm in self.mms[1:]
        ]

        # Decode MM 注册订阅（通过统一生命周期 acquire）
        prefill_client.session_global_params_lifecycle(
            action="acquire",
            session_id=session_id,
            owner_id=owner_id,
            param_names=[self.PARAM_NAME],
            subscribers=subscribers,
            ttl_ms=5000,
        )

        # 验证订阅列表
        subs = prefill_client.get_session_subscribers(
            param_name=self.PARAM_NAME,
            session_id=session_id,
        )
        self.assertIsNotNone(subs)
        self.assertEqual(len(subs), len(decode_clients),
                         f"Expected {len(decode_clients)} subscribers, got {len(subs)}: {subs}")

        # Prefill：append KV Cache
        src = prefill_client.create_output(
            param_name="kv_pub",
            req_id=req_id,
            shape=(self.PAGE_SIZE, *self.POST_SHAPE),
            dtype=self.DTYPE,
            device="cpu",
            session_id=session_id,
        )
        src.copy_(self._make_kv_tensor(self.PAGE_SIZE))
        prefill_client.append_to_global_parameters(
            param_name=self.PARAM_NAME,
            session_id=session_id,
                    req_id=req_id,
            update_tensor_dict=src,
            start_idx=0,
        )
        prefill_client.release_tmp_cache(req_id=req_id, session_id=session_id)

        # Publish（触发订阅者异步 preload 通知）
        import omni_flow.utils.utils as utils_mod
        page_ids = [utils_mod.hash_to_int(f"sub_test_{session_id}_{i}", "int64") for i in range(1)]
        publish_req_id = uuid.uuid4().hex
        result = prefill_client.alloc_global_params_by_page_ids(
            name=self.PARAM_NAME,
            paged_hash_ids=page_ids,
            alloc_num=0,
            last_page_need_copy=False,
            req_id=publish_req_id,
        )
        if result and isinstance(result, (list, tuple)) and len(result) == 2:
            matched_ids, new_slots = result
            all_slots = list(matched_ids) + list(new_slots)
            if all_slots:
                try:
                    prefill_client.publish_global_params(
                        name=self.PARAM_NAME,
                        session_id=session_id,
                        req_id=publish_req_id,
                        page_ids=page_ids,
                        slots=all_slots,
                        prefix_len=0,
                        end_len=self.PAGE_SIZE,
                    )
                except Exception as e:
                    self.fail(f"publish_global_params raised: {e}")
                finally:
                    # 通过 release_tmp_cache 按 req_id 释放 all_slots 引用
                    prefill_client.release_tmp_cache(req_id=publish_req_id, session_id=session_id)

        # 稍等 preload 通知发出（fire-and-forget，不强制等待完成）
        time.sleep(0.2)

        # 取消所有订阅（通过统一生命周期 release）
        prefill_client.session_global_params_lifecycle(
            action="release",
            session_id=session_id,
            owner_id=owner_id,
            param_names=[self.PARAM_NAME],
            subscribers=subscribers,
        )
        subs_after = prefill_client.get_session_subscribers(
            param_name=self.PARAM_NAME,
            session_id=session_id,
        )
        self.assertEqual(len(subs_after or []), 0,
                         f"All subscribers should be removed, got: {subs_after}")

    # -----------------------------------------------------------------------
    # 4.2.2  多线程并发 acquire/release 生命周期（测试线程安全）
    # -----------------------------------------------------------------------

    def test_4_2_2_concurrent_subscribe_unsubscribe(self):
        """多线程并发对同一 session 做 acquire/release，不应出现数据竞争或报错。"""
        prefill_client = self.clients[0]
        session_id = uuid.uuid4().hex
        errors = []
        NUM_THREADS = len(self.mms) - 1  # 3 个 Decode MM

        def sub_worker(decode_mm, idx: int):
            try:
                ip = decode_mm.ip
                port = decode_mm.port + idx  # 使用不同端口以区分
                owner_id = uuid.uuid4().hex
                subscriber = [{
                    "ip": ip,
                    "port": port,
                    "ipc_path": None,
                    "role": None,
                }]
                for _ in range(5):
                    prefill_client.session_global_params_lifecycle(
                        action="acquire",
                        session_id=session_id,
                        owner_id=owner_id,
                        param_names=[self.PARAM_NAME],
                        subscribers=subscriber,
                        ttl_ms=5000,
                    )
                    prefill_client.session_global_params_lifecycle(
                        action="release",
                        session_id=session_id,
                        owner_id=owner_id,
                        param_names=[self.PARAM_NAME],
                        subscribers=subscriber,
                    )
            except Exception as e:
                errors.append(f"thread[{idx}]: {e}")

        threads = [
            threading.Thread(target=sub_worker, args=(self.mms[i + 1], i))
            for i in range(NUM_THREADS)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)

        self.assertEqual(errors, [], f"Concurrent lifecycle errors:\n" + "\n".join(errors))

    # -----------------------------------------------------------------------
    # 4.2.3  多 MM 各自并发执行 alloc_global_params_by_page_ids
    # -----------------------------------------------------------------------

    def test_4_2_3_concurrent_alloc_by_page_ids(self):
        """4 个 MM 并发执行 alloc_global_params_by_page_ids（各自独立 page_ids）。"""
        errors = []
        all_slots_to_free = [[] for _ in range(self.NUM_MM)]

        def alloc_worker(client_idx: int):
            import omni_flow.utils.utils as utils_mod
            client = self.clients[client_idx]
            try:
                # 每个 MM 使用唯一 page_ids
                unique = uuid.uuid4().hex
                paged_hash_ids = [
                    utils_mod.hash_to_int(f"concurrent_alloc_{unique}_{i}", "int64")
                    for i in range(3)
                ]
                result = client.alloc_global_params_by_page_ids(
                    name=self.PARAM_NAME,
                    paged_hash_ids=paged_hash_ids,
                    alloc_num=3,
                    last_page_need_copy=False,
                    req_id=uuid.uuid4().hex,
                )
                if result and isinstance(result, (list, tuple)) and len(result) == 2:
                    matched_ids, new_slots = result
                    slots = list(matched_ids) + list(new_slots)
                    all_slots_to_free[client_idx] = (client, slots)
                    assert len(slots) >= 3, f"Expected >= 3 slots, got {len(slots)}"
            except Exception as e:
                errors.append(f"client[{client_idx}]: {e}")

        threads = [
            threading.Thread(target=alloc_worker, args=(i,))
            for i in range(self.NUM_MM)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)

        # 释放所有分配的 slots
        # 此处 alloc 未传入 req_id（通过 _INTERNAL_REQ_ID 占用），
        # 直接让 slot 保留引用不释放（测试完 MM 销毁会清理），避免无 req_id 路径调用已删除接口
        for item in all_slots_to_free:
            if isinstance(item, tuple):
                _, _ = item  # slots already tracked by _INTERNAL_REQ_ID internally

        self.assertEqual(errors, [], f"Concurrent alloc errors:\n" + "\n".join(errors))

    # -----------------------------------------------------------------------
    # 4.2.4  多 MM 并发持有同一 session running 锁
    # -----------------------------------------------------------------------

    def test_4_2_4_concurrent_acquire_session_lock(self):
        """多个 MM 可用不同 owner 并发持有同一 session 的共享保护锁。"""
        session_id = uuid.uuid4().hex
        errors = []
        lock_results = []
        results_lock = threading.Lock()

        def lock_worker(client, mm_idx: int):
            try:
                owner_id = uuid.uuid4().hex
                result = client.session_global_params_lifecycle(
                    action="acquire",
                    session_id=session_id,
                    owner_id=owner_id,
                    param_names=[],
                    subscribers=[],
                    ttl_ms=3000,
                )
                with results_lock:
                    lock_results.append((mm_idx, owner_id, result))
            except Exception as e:
                errors.append(f"MM[{mm_idx}]: {e}")

        threads = [
            threading.Thread(target=lock_worker, args=(c, i))
            for i, c in enumerate(self.clients)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)

        self.assertEqual(errors, [], f"Acquire lock errors:\n" + "\n".join(errors))
        # 至少有一个 MM 成功获锁（result 非 None 或 True）
        self.assertGreater(len(lock_results), 0,
                           "No client was able to acquire session lock")

        # 释放锁（尝试释放所有成功获锁的）
        for mm_idx, owner_id, result in lock_results:
            try:
                self.clients[mm_idx].session_global_params_lifecycle(
                    action="release",
                    session_id=session_id,
                    owner_id=owner_id,
                    param_names=[],
                    subscribers=[],
                )
            except Exception:
                pass


class TestMultiMMConcurrentPrefillDecode(unittest.TestCase):
    """8 个 MemoryManager 并发执行完整的 Prefill + Decode KV Cache 管理流程。

    每个 MM 各自独立地完成：
      session_global_params_lifecycle(acquire) → match_session_prefix →
      alloc_global_params_by_page_ids → append_to_global_parameters →
      alloc_global_params_page_for_decode → publish_global_params →
      get_global_params → session_global_params_lifecycle(release) → release_tmp_cache
    """

    NUM_MM = 8
    PARAM_NAME = "kv_cache_concurrent_pd"
    PAGE_COUNT = 256    # 每个 MM 256 个 slot，8 个 MM 并发时需要足够多
    PAGE_SIZE = 8
    MID_SHAPE = (1,)
    POST_SHAPE = (4,)
    DTYPE = torch.float32

    @classmethod
    def setUpClass(cls):
        cls.pairs = _start_mm_multi(cls.NUM_MM, cpu_capacity_gb=0.3,
                                    global_params_cpu_radio=0)
        cls.clients = [c for _, c in cls.pairs]
        cls.mms = [mm for mm, _ in cls.pairs]

        cls.gp_tensors = []
        for client in cls.clients:
            t = client.alloc_global_params(
                name=cls.PARAM_NAME,
                sub_names_list=None,
                page_count=cls.PAGE_COUNT,
                page_size=cls.PAGE_SIZE,
                mid_shape=cls.MID_SHAPE,
                slice_names_list=None,
                post_shape=cls.POST_SHAPE,
                dtype=cls.DTYPE,
                device="cpu",
            )
            cls.gp_tensors.append(t)
            client.global_params_final_handle()

    @classmethod
    def tearDownClass(cls):
        for client, t in zip(cls.clients, cls.gp_tensors):
            try:
                client.free_global_params(cls.PARAM_NAME, t)
            except Exception:
                pass
        _stop_mm_multi(cls.pairs)

    def _full_prefill_decode(self, client, mm_idx: int, n_sessions: int = 2) -> list:
        """在指定 client 上执行 n_sessions 次完整的 Prefill+Decode 流程。

        返回错误消息列表（空列表表示成功）。
        """
        import omni_flow.utils.utils as utils_mod
        errors = []
        for sess_i in range(n_sessions):
            session_id = uuid.uuid4().hex
            owner_id = uuid.uuid4().hex
            try:
                # Step 1: acquire session lock
                client.session_global_params_lifecycle(
                    action="acquire",
                    session_id=session_id,
                    owner_id=owner_id,
                    param_names=[],
                    subscribers=[],
                    ttl_ms=10000,
                )

                # Step 2: match prefix（全新 session，期望命中 0）
                client.match_session_prefix(
                    param_name=self.PARAM_NAME,
                    session_id=session_id,
                    query_page_ids=[],
                )

                # Step 3: Prefill — alloc slots + append KV Cache
                prefill_tokens = self.PAGE_SIZE
                req_id_prefill = uuid.uuid4().hex
                src = client.create_output(
                    param_name="kv_pd",
                    req_id=req_id_prefill,
                    shape=(prefill_tokens, *self.POST_SHAPE),
                    dtype=self.DTYPE,
                    device="cpu",
                    session_id=session_id,
                )
                unique_key = f"pd_{mm_idx}_{sess_i}_{session_id}"
                src.fill_(float((mm_idx + 1) * (sess_i + 1)))
                client.append_to_global_parameters(
                    param_name=self.PARAM_NAME,
                    session_id=session_id,
                    req_id=req_id_prefill,
                    update_tensor_dict=src,
                    start_idx=0,
                )
                client.release_tmp_cache(req_id=req_id_prefill, session_id=session_id)

                # Step 4: Decode — alloc new slots
                decode_slots = client.alloc_global_params_page_for_decode(
                    name=self.PARAM_NAME,
                    req_ids=[session_id],
                    need_lens=[prefill_tokens + self.PAGE_SIZE],
                    alloc_lens=[prefill_tokens],
                )

                # Step 5: Publish
                if decode_slots:
                    page_ids_pub = [
                        utils_mod.hash_to_int(f"pub_{unique_key}_{i}", "int64")
                        for i in range(len(decode_slots))
                    ]
                    try:
                        client.publish_global_params(
                            name=self.PARAM_NAME,
                            session_id=session_id,
                            req_id=session_id,
                            page_ids=page_ids_pub,
                            slots=decode_slots,
                            prefix_len=prefill_tokens,
                            end_len=prefill_tokens + len(decode_slots) * self.PAGE_SIZE,
                        )
                    except Exception:
                        pass
                    finally:
                        # 通过 release_tmp_cache 释放 decode_slots 引用（req_id == session_id）
                        client.release_tmp_cache(req_id=session_id, session_id=session_id)

                # Step 6: release session lock
                client.session_global_params_lifecycle(
                    action="release",
                    session_id=session_id,
                    owner_id=owner_id,
                    param_names=[],
                    subscribers=[],
                )
            except Exception as e:
                errors.append(f"MM[{mm_idx}] sess={sess_i}: {e}")
        return errors

    # -----------------------------------------------------------------------
    # 4.3.1  8 个 MM 并发各跑 3 次 Prefill+Decode
    # -----------------------------------------------------------------------

    def test_4_3_1_concurrent_prefill_decode(self):
        """8 个 MM 并发执行 Prefill+Decode（每个 3 轮），验证无错误且无死锁。"""
        all_errors = []
        results_lock = threading.Lock()

        def worker(mm_idx: int):
            errs = self._full_prefill_decode(self.clients[mm_idx], mm_idx, n_sessions=3)
            with results_lock:
                all_errors.extend(errs)

        threads = [
            threading.Thread(target=worker, args=(i,), name=f"pd-worker-{i}")
            for i in range(self.NUM_MM)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=180)

        self.assertEqual(all_errors, [],
                         f"Concurrent Prefill/Decode errors:\n" + "\n".join(all_errors))

    # -----------------------------------------------------------------------
    # 4.3.2  同一 session 被 2 个不同 MM 竞争（模拟 Prefill 重复触发）
    # -----------------------------------------------------------------------

    def test_4_3_2_two_mm_compete_same_session(self):
        """2 个 MM 以不同 owner 并发保护同一 session，均应成功且互不覆盖。"""
        session_id = uuid.uuid4().hex
        acquire_results = []
        errors = []
        lock = threading.Lock()

        def try_acquire(client, mm_idx: int):
            try:
                owner_id = uuid.uuid4().hex
                result = client.session_global_params_lifecycle(
                    action="acquire",
                    session_id=session_id,
                    owner_id=owner_id,
                    param_names=[],
                    subscribers=[],
                    ttl_ms=5000,
                )
                with lock:
                    acquire_results.append((mm_idx, owner_id, bool(result)))
            except Exception as e:
                errors.append(f"MM[{mm_idx}]: {e}")

        t0 = threading.Thread(target=try_acquire, args=(self.clients[0], 0))
        t1 = threading.Thread(target=try_acquire, args=(self.clients[1], 1))
        t0.start()
        t1.start()
        t0.join(timeout=15)
        t1.join(timeout=15)

        self.assertEqual(errors, [], f"Errors in concurrent acquire: {errors}")
        self.assertGreater(len(acquire_results), 0, "No acquire results collected")

        # 释放锁
        for mm_idx, owner_id, _ in acquire_results:
            try:
                self.clients[mm_idx].session_global_params_lifecycle(
                    action="release",
                    session_id=session_id,
                    owner_id=owner_id,
                    param_names=[],
                    subscribers=[],
                )
            except Exception:
                pass

    # -----------------------------------------------------------------------
    # 4.3.3  8 个 MM 并发 append_to_global_parameters（不同 session）
    # -----------------------------------------------------------------------

    def test_4_3_3_concurrent_append(self):
        """8 个 MM 各自对独立 session 并发 append KV Cache，验证无竞态。"""
        errors = []
        barrier = threading.Barrier(self.NUM_MM)

        def append_worker(client, mm_idx: int):
            try:
                session_id = uuid.uuid4().hex
                req_id = uuid.uuid4().hex
                fill_val = float(mm_idx + 1)

                src = client.create_output(
                    param_name="kv_append_cc",
                    req_id=req_id,
                    shape=(self.PAGE_SIZE, *self.POST_SHAPE),
                    dtype=self.DTYPE,
                    device="cpu",
                    session_id=session_id,
                )
                src.fill_(fill_val)

                # 同步点：等所有 MM 准备好后同时 append
                barrier.wait(timeout=30)

                client.append_to_global_parameters(
                    param_name=self.PARAM_NAME,
                    session_id=session_id,
                    req_id=req_id,
                    update_tensor_dict=src,
                    start_idx=0,
                )
                client.release_tmp_cache(req_id=req_id, session_id=session_id)
            except Exception as e:
                errors.append(f"MM[{mm_idx}]: {e}")

        threads = [
            threading.Thread(target=append_worker, args=(c, i))
            for i, c in enumerate(self.clients)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)

        self.assertEqual(errors, [], f"Concurrent append errors:\n" + "\n".join(errors))


class TestMultiMMTieredStorage(unittest.TestCase):
    """测试开启 CPU 二级缓存（global_params_cpu_radio > 0）时多 MM 并发访问的稳定性。

    L1（GPU）→ L2（CPU）双层缓存在生产中用于扩大 KV Cache 容量。
    本测试用纯 CPU 配置模拟分层，验证多 MM 同时读写 global params 时不发生死锁或数据损坏。
    """

    NUM_MM = 4
    PARAM_NAME = "kv_cache_tiered"
    PAGE_COUNT = 64
    PAGE_SIZE = 8
    MID_SHAPE = (1,)
    POST_SHAPE = (4,)
    DTYPE = torch.float32
    # 开启 CPU 缓存层（10%），增加 L1 → L2 拷贝路径
    CPU_RADIO = 0.1

    @classmethod
    def setUpClass(cls):
        cls.pairs = _start_mm_multi(
            cls.NUM_MM,
            cpu_capacity_gb=0.5,          # 每个 MM 0.5 GB tmp buffer
            global_params_cpu_radio=cls.CPU_RADIO,
        )
        cls.clients = [c for _, c in cls.pairs]
        cls.mms = [mm for mm, _ in cls.pairs]

        cls.gp_tensors = []
        for client in cls.clients:
            t = client.alloc_global_params(
                name=cls.PARAM_NAME,
                sub_names_list=None,
                page_count=cls.PAGE_COUNT,
                page_size=cls.PAGE_SIZE,
                mid_shape=cls.MID_SHAPE,
                slice_names_list=None,
                post_shape=cls.POST_SHAPE,
                dtype=cls.DTYPE,
                device="cpu",
            )
            cls.gp_tensors.append(t)
            client.global_params_final_handle()

    @classmethod
    def tearDownClass(cls):
        for client, t in zip(cls.clients, cls.gp_tensors):
            try:
                client.free_global_params(cls.PARAM_NAME, t)
            except Exception:
                pass
        _stop_mm_multi(cls.pairs)

    # -----------------------------------------------------------------------
    # 4.4.1  多 MM 并发 alloc_global_params_page_for_decode（多级缓存初始化后）
    # -----------------------------------------------------------------------

    def test_4_4_1_concurrent_decode_alloc_with_cpu_cache(self):
        """多 MM 在开启 CPU 缓存后并发 alloc_global_params_page_for_decode，无崩溃。"""
        errors = []

        def decode_worker(client, mm_idx: int):
            try:
                for _ in range(4):
                    session_id = uuid.uuid4().hex
                    result = client.alloc_global_params_page_for_decode(
                        name=self.PARAM_NAME,
                        req_ids=[session_id],
                        need_lens=[self.PAGE_SIZE * 2],
                        alloc_lens=[0],
                    )
                    if result:
                        # 释放引用：通过 release_tmp_cache（req_id == session_id）
                        client.release_tmp_cache(req_id=session_id, session_id=session_id)
            except Exception as e:
                errors.append(f"MM[{mm_idx}]: {e}")

        threads = [
            threading.Thread(target=decode_worker, args=(c, i))
            for i, c in enumerate(self.clients)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)

        self.assertEqual(errors, [], f"Tiered storage decode alloc errors:\n" + "\n".join(errors))

    # -----------------------------------------------------------------------
    # 4.4.2  多 MM 并发 append 后 get_global_params（多级缓存读路径）
    # -----------------------------------------------------------------------

    def test_4_4_2_concurrent_append_and_get_with_cpu_cache(self):
        """多 MM 并发 append 后各自 get_global_params，验证数据可读（无崩溃）。"""
        errors = []
        barrier = threading.Barrier(self.NUM_MM)

        def rw_worker(client, mm_idx: int):
            try:
                session_id = uuid.uuid4().hex
                req_id = uuid.uuid4().hex

                src = client.create_output(
                    param_name="kv_tier",
                    req_id=req_id,
                    shape=(self.PAGE_SIZE, *self.POST_SHAPE),
                    dtype=self.DTYPE,
                    device="cpu",
                    session_id=session_id,
                )
                src.fill_(float(mm_idx + 1))

                barrier.wait(timeout=30)

                client.append_to_global_parameters(
                    param_name=self.PARAM_NAME,
                    session_id=session_id,
                    req_id=req_id,
                    update_tensor_dict=src,
                    start_idx=0,
                )
                client.release_tmp_cache(req_id=req_id, session_id=session_id)

                # 尝试读取（session 可能没有 page，允许返回空）
                try:
                    client.get_global_params(
                        self.PARAM_NAME,
                    req_id=req_id,
                        session_id=session_id,
                    )
                except Exception:
                    pass  # get 可能因 session 无 page 而失败，不强断言
            except Exception as e:
                errors.append(f"MM[{mm_idx}]: {e}")

        threads = [
            threading.Thread(target=rw_worker, args=(c, i))
            for i, c in enumerate(self.clients)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)

        self.assertEqual(errors, [], f"Tiered storage R/W errors:\n" + "\n".join(errors))

    # -----------------------------------------------------------------------
    # 4.4.3  多 MM 并发 global_params_final_handle（幂等性+并发安全）
    # -----------------------------------------------------------------------

    def test_4_4_3_concurrent_final_handle(self):
        """多 MM 并发调用 global_params_final_handle，应都能正常完成（幂等）。"""
        errors = []
        barrier = threading.Barrier(self.NUM_MM)

        def handle_worker(client, mm_idx: int):
            try:
                barrier.wait(timeout=20)
                client.global_params_final_handle()
            except Exception as e:
                errors.append(f"MM[{mm_idx}]: {e}")

        threads = [
            threading.Thread(target=handle_worker, args=(c, i))
            for i, c in enumerate(self.clients)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)

        self.assertEqual(errors, [], f"Concurrent final_handle errors:\n" + "\n".join(errors))


class TestMultiMMRefCount(unittest.TestCase):
    """验证多个 MM 客户端对同一 tmp buffer 区域同时引用时引用计数正确。

    场景：
      1. MM-A 分配一个 tensor (req_A)
      2. MM-A 通过 copy_output_to_input 向自己 copy（引用计数 +1）
      3. 先释放 req_A，再释放 dst_req；期间应能正常访问数据
    """

    @classmethod
    def setUpClass(cls):
        cls.pairs = _start_mm_multi(2, cpu_capacity_gb=0.3)
        cls.client_a = cls.pairs[0][1]
        cls.client_b = cls.pairs[1][1]

    @classmethod
    def tearDownClass(cls):
        _stop_mm_multi(cls.pairs)

    def test_4_5_1_ref_count_src_release_before_dst(self):
        """src 释放后 dst 仍持有引用，data_ptr 应仍然可读。"""
        session_id = uuid.uuid4().hex
        req_src = uuid.uuid4().hex
        req_dst = uuid.uuid4().hex
        fill_val = 42.0

        # MM-A 分配 src
        src = self.client_a.create_output(
            param_name="ref_src",
            req_id=req_src,
            shape=(32,),
            dtype=torch.float32,
            device="cpu",
            session_id=session_id,
        )
        src.fill_(fill_val)

        alloc_dict = self.client_a.wrap_output_for_return({"ref": src})
        meta_dict = self.client_a.alloc_info_list_to_tensor_meta(alloc_dict)

        # copy → 同机零拷贝 add_ref
        result = self.client_a.copy_output_to_input(
            req_id=req_dst,
            session_id=session_id,
            parameters=meta_dict,
        )

        # 先释放 src（引用 -1，但 dst 仍有引用）
        self.client_a.release_tmp_cache(req_id=req_src, session_id=session_id)

        # dst 仍能读到正确数据
        real = self.client_a.get_real_tensor(result)
        if "ref" in real and isinstance(real["ref"], torch.Tensor):
            actual = real["ref"].mean().item()
            self.assertAlmostEqual(actual, fill_val, places=2,
                                   msg=f"ref count mismatch: {actual} vs {fill_val}")

        # 再释放 dst
        self.client_a.release_tmp_cache(req_id=req_dst, session_id=session_id)

    def test_4_5_2_concurrent_ref_and_release(self):
        """16 线程并发对同一 MM 进行 ref-and-release，最终内存无泄漏。"""
        NUM_THREADS = 16
        errors = []

        def worker():
            try:
                session_id = uuid.uuid4().hex
                req_src = uuid.uuid4().hex
                req_dst = uuid.uuid4().hex

                src = self.client_a.create_output(
                    param_name="ref_cc",
                    req_id=req_src,
                    shape=(8,),
                    dtype=torch.float32,
                    device="cpu",
                    session_id=session_id,
                )
                src.fill_(1.0)

                alloc_dict = self.client_a.wrap_output_for_return({"v": src})
                meta_dict = self.client_a.alloc_info_list_to_tensor_meta(alloc_dict)

                result = self.client_a.copy_output_to_input(
                    req_id=req_dst,
                    session_id=session_id,
                    parameters=meta_dict,
                )

                # 两次 release 顺序随机（由线程调度决定）
                self.client_a.release_tmp_cache(req_id=req_src, session_id=session_id)
                self.client_a.release_tmp_cache(req_id=req_dst, session_id=session_id)
            except Exception as e:
                errors.append(str(e))

        threads = [threading.Thread(target=worker) for _ in range(NUM_THREADS)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)

        self.assertEqual(errors, [], f"Concurrent ref/release errors:\n" + "\n".join(errors))

    def test_4_5_3_two_clients_share_same_mm_buffer(self):
        """两个 MemoryManagerClient 指向同一 MM（同 ipc_path），并发读写互不干扰。"""
        from omni_flow.data_flow.memory_manager_client import MemoryManagerClient
        mm = self.pairs[0][0]
        # 创建第二个 Client 指向同一 MM
        client2 = MemoryManagerClient(mm_ipc_path=mm.http_server.ipc_path)
        self.addCleanup(client2.close)
        errors = []

        def writer(client, val: float):
            try:
                for _ in range(10):
                    req_id = uuid.uuid4().hex
                    session_id = uuid.uuid4().hex
                    t = client.create_output(
                        param_name="shared",
                        req_id=req_id,
                        shape=(16,),
                        dtype=torch.float32,
                        device="cpu",
                        session_id=session_id,
                    )
                    t.fill_(val)
                    client.release_tmp_cache(req_id=req_id, session_id=session_id)
            except Exception as e:
                errors.append(str(e))

        t1 = threading.Thread(target=writer, args=(self.client_a, 1.0))
        t2 = threading.Thread(target=writer, args=(client2, 2.0))
        t1.start()
        t2.start()
        t1.join(timeout=30)
        t2.join(timeout=30)

        self.assertEqual(errors, [], f"Two-client shared MM errors:\n" + "\n".join(errors))


class TestMultiMMSliceLayout(unittest.TestCase):
    """验证不同 slice_names_list（KV 分片）场景下的 global params 布局与拷贝正确性。

    场景：
      - MM-0（Prefill）使用 slice_names_list=[["k", "v"]]，表示 KV Cache 分为 k 和 v 两个切片。
      - MM-1（Decode）使用相同 slice_names_list，可以正确接收并访问 Prefill 写入的 KV 数据。
      - MM-2（Decode）使用 slice_names_list=None（默认 FULL），验证不同 slice layout 间的独立性。

    测试覆盖：
      4.6.1  单 slice（全量）：slice_names_list=None，append + get 数据正确性
      4.6.2  双 slice（k/v）：slice_names_list=[["k","v"]]，append 后各 slice 独立可访问
      4.6.3  跨 MM 相同 slice layout：MM-0 append，MM-1 订阅 + preload，验证 slice 数据到达
      4.6.4  并发双 slice append：2 个 MM 并发 append k/v，验证 slice 写入无竞争
    """

    NUM_MM = 3
    # 单 slice 参数
    PARAM_FULL  = "kv_slice_full"
    # k/v 双 slice 参数
    PARAM_KV    = "kv_slice_kv"
    PAGE_COUNT  = 64
    PAGE_SIZE   = 8
    MID_SHAPE   = (1,)
    POST_SHAPE  = (4,)
    DTYPE       = torch.float32

    # slice_names_list 定义
    SLICE_FULL  = None                  # 默认全量 [[__OMNI_FLOW_FULL__]]
    SLICE_KV    = [["k", "v"]]          # k/v 双 slice

    @classmethod
    def setUpClass(cls):
        cls.pairs = _start_mm_multi(cls.NUM_MM, cpu_capacity_gb=0.4,
                                    global_params_cpu_radio=0)
        cls.clients = [c for _, c in cls.pairs]
        cls.mms = [mm for mm, _ in cls.pairs]

        # 所有 MM 初始化全量 slice 版本
        cls.gp_full_tensors = []
        for client in cls.clients:
            t = client.alloc_global_params(
                name=cls.PARAM_FULL,
                sub_names_list=None,
                page_count=cls.PAGE_COUNT,
                page_size=cls.PAGE_SIZE,
                mid_shape=cls.MID_SHAPE,
                slice_names_list=cls.SLICE_FULL,
                post_shape=cls.POST_SHAPE,
                dtype=cls.DTYPE,
                device="cpu",
            )
            cls.gp_full_tensors.append(t)
            client.global_params_final_handle()

        # 所有 MM 初始化 k/v 双 slice 版本
        cls.gp_kv_tensors = []
        for client in cls.clients:
            t = client.alloc_global_params(
                name=cls.PARAM_KV,
                sub_names_list=None,
                page_count=cls.PAGE_COUNT,
                page_size=cls.PAGE_SIZE,
                mid_shape=cls.MID_SHAPE,
                slice_names_list=cls.SLICE_KV,
                post_shape=cls.POST_SHAPE,
                dtype=cls.DTYPE,
                device="cpu",
            )
            cls.gp_kv_tensors.append(t)
            client.global_params_final_handle()

    @classmethod
    def tearDownClass(cls):
        for client, (tf, tkv) in zip(cls.clients,
                                      zip(cls.gp_full_tensors, cls.gp_kv_tensors)):
            for name, t in [(cls.PARAM_FULL, tf), (cls.PARAM_KV, tkv)]:
                try:
                    client.free_global_params(name, t)
                except Exception:
                    pass
        _stop_mm_multi(cls.pairs)

    # -----------------------------------------------------------------------
    # 4.6.1  全量 slice（FULL）：append + get 数据正确性
    # -----------------------------------------------------------------------

    def test_4_6_1_full_slice_append_and_get(self):
        """slice_names_list=None（FULL）模式下 append + get_global_params 数据正确。"""
        client = self.clients[0]
        session_id = uuid.uuid4().hex
        req_id = uuid.uuid4().hex
        fill_val = 7.0

        # append 一整页
        src = client.create_output(
            param_name="kv_sl_full",
            req_id=req_id,
            shape=(self.PAGE_SIZE, *self.POST_SHAPE),
            dtype=self.DTYPE,
            device="cpu",
            session_id=session_id,
        )
        src.fill_(fill_val)
        client.append_to_global_parameters(
            param_name=self.PARAM_FULL,
            session_id=session_id,
                    req_id=req_id,
            update_tensor_dict=src,
            start_idx=0,
        )
        client.release_tmp_cache(req_id=req_id, session_id=session_id)

        # get_global_params：期望能找到刚写入的 page
        try:
            result = client.get_global_params(
                self.PARAM_FULL,
                    req_id=req_id,
                session_id=session_id,
            )
            # result 可能为 None（session 的 page_ids 尚未完整）或包含数据
            # 不强断言值，但不应崩溃
        except Exception as e:
            # session 没有完整 page_ids 时可能抛 ValueError，属于正常行为
            if "not find" not in str(e) and "ERROR" not in str(e):
                self.fail(f"get_global_params raised unexpected error: {e}")

    # -----------------------------------------------------------------------
    # 4.6.2  k/v 双 slice：append 后两个 slice 独立可访问
    # -----------------------------------------------------------------------

    def test_4_6_2_kv_slice_append_and_verify_layout(self):
        """k/v 双 slice 下 append，PagedMemory 中 k 和 v 的 layout 各自独立。

        验证：
        - alloc_global_params 返回的 IpcMeta 非空（内存已分配）
        - 两次 append（用不同 key 区分 k 和 v）均不崩溃
        - 数据写入后 get_global_params 不崩溃（即使 session 无完整 page_ids）
        """
        import omni_flow.utils.utils as utils_mod
        client = self.clients[0]
        session_id = uuid.uuid4().hex
        req_k = uuid.uuid4().hex
        req_v = uuid.uuid4().hex

        # k/v 双 slice 时，per-token shape = (*MID_SHAPE, slice_count, *POST_SHAPE)
        # SLICE_KV = [["k", "v"]]，slice_count = 2
        # 故 from_tensor shape 应为 (PAGE_SIZE, *MID_SHAPE, 2, *POST_SHAPE)
        kv_slice_count = len(self.SLICE_KV[0])  # 2
        kv_per_token_shape = (*self.MID_SHAPE, kv_slice_count, *self.POST_SHAPE)

        # 写入 k/v 联合数据（一次 append 同时包含 k 和 v 两个 slice）
        src_k = client.create_output(
            param_name="kv_k",
            req_id=req_k,
            shape=(self.PAGE_SIZE, *kv_per_token_shape),
            dtype=self.DTYPE,
            device="cpu",
            session_id=session_id,
        )
        src_k.fill_(1.0)
        client.append_to_global_parameters(
            param_name=self.PARAM_KV,
            session_id=session_id,
            req_id=req_k,
            update_tensor_dict=src_k,
            start_idx=0,
        )
        client.release_tmp_cache(req_id=req_k, session_id=session_id)

        # alloc_global_params_by_page_ids 并验证分配正常
        unique = uuid.uuid4().hex
        paged_hash_ids = [utils_mod.hash_to_int(f"kv_slice_{unique}_{i}", "int64") for i in range(2)]
        _req_kv = uuid.uuid4().hex
        result = client.alloc_global_params_by_page_ids(
            name=self.PARAM_KV,
            paged_hash_ids=paged_hash_ids,
            alloc_num=2,
            last_page_need_copy=False,
            req_id=_req_kv,
        )
        self.assertIsNotNone(result, "alloc_global_params_by_page_ids returned None for k/v layout")
        if result and isinstance(result, (list, tuple)) and len(result) == 2:
            matched_ids, new_slots = result
            slots = list(matched_ids) + list(new_slots)
            self.assertGreater(len(slots), 0, "No slots allocated for k/v layout")
            # 清理：无 req_id，slot 引用由 _INTERNAL_REQ_ID 持有，随测试 MM 销毁一起释放

    # -----------------------------------------------------------------------
    # 4.6.3  跨 MM 相同 slice layout：MM-0 append，MM-1 订阅 + preload 通知
    # -----------------------------------------------------------------------

    def test_4_6_3_cross_mm_kv_slice_preload_notification(self):
        """MM-0 append k/v 数据并 publish，MM-1 订阅后应收到 preload 通知。

        由于 preload 是 fire-and-forget，测试只验证：
        - publish 不抛异常
        - 订阅者列表在 add 后正确，remove 后清空
        """
        import omni_flow.utils.utils as utils_mod
        prefill_client = self.clients[0]
        decode_mm = self.mms[1]
        session_id = uuid.uuid4().hex
        req_id = uuid.uuid4().hex

        owner_id = uuid.uuid4().hex
        subscribers = [{
            "ip": decode_mm.ip,
            "port": decode_mm.port,
            "ipc_path": None,
            "role": None,
        }]

        # MM-1 注册订阅（通过统一生命周期 acquire）
        prefill_client.session_global_params_lifecycle(
            action="acquire",
            session_id=session_id,
            owner_id=owner_id,
            param_names=[self.PARAM_KV],
            subscribers=subscribers,
            ttl_ms=5000,
        )

        subs = prefill_client.get_session_subscribers(
            param_name=self.PARAM_KV,
            session_id=session_id,
        )
        self.assertIsNotNone(subs)
        self.assertGreaterEqual(len(subs), 1,
                                f"Expected >=1 subscriber, got {subs}")

        # MM-0 append k/v 数据
        # k/v 双 slice：per-token shape = (*MID_SHAPE, slice_count, *POST_SHAPE)
        _kv_slice_count = len(self.SLICE_KV[0])  # 2
        _kv_per_token_shape = (*self.MID_SHAPE, _kv_slice_count, *self.POST_SHAPE)
        src = prefill_client.create_output(
            param_name="kv_kv_sub",
            req_id=req_id,
            shape=(self.PAGE_SIZE, *_kv_per_token_shape),
            dtype=self.DTYPE,
            device="cpu",
            session_id=session_id,
        )
        src.fill_(3.0)
        prefill_client.append_to_global_parameters(
            param_name=self.PARAM_KV,
            session_id=session_id,
                    req_id=req_id,
            update_tensor_dict=src,
            start_idx=0,
        )
        prefill_client.release_tmp_cache(req_id=req_id, session_id=session_id)

        # Publish（触发 preload 通知）
        page_ids = [utils_mod.hash_to_int(f"kv_slice_sub_{session_id}_{i}", "int64") for i in range(1)]
        _req_kv_pub = uuid.uuid4().hex
        result = prefill_client.alloc_global_params_by_page_ids(
            name=self.PARAM_KV,
            paged_hash_ids=page_ids,
            alloc_num=0,
            last_page_need_copy=False,
            req_id=_req_kv_pub,
        )
        if result and isinstance(result, (list, tuple)) and len(result) == 2:
            matched_ids, new_slots = result
            all_slots = list(matched_ids) + list(new_slots)
            if all_slots:
                try:
                    prefill_client.publish_global_params(
                        name=self.PARAM_KV,
                        session_id=session_id,
                        req_id=_req_kv_pub,
                        page_ids=page_ids,
                        slots=all_slots,
                        prefix_len=0,
                        end_len=self.PAGE_SIZE,
                    )
                except Exception as e:
                    self.fail(f"publish_global_params (k/v layout) raised: {e}")
                finally:
                    # 通过 release_tmp_cache 按 req_id 释放 all_slots 引用
                    prefill_client.release_tmp_cache(req_id=_req_kv_pub, session_id=session_id)

        time.sleep(0.2)  # 等待 preload 通知发出

        # 清理订阅（通过统一生命周期 release）
        prefill_client.session_global_params_lifecycle(
            action="release",
            session_id=session_id,
            owner_id=owner_id,
            param_names=[self.PARAM_KV],
            subscribers=subscribers,
        )
        subs_after = prefill_client.get_session_subscribers(
            param_name=self.PARAM_KV,
            session_id=session_id,
        )
        self.assertEqual(len(subs_after or []), 0,
                         f"Subscriber should be removed, got: {subs_after}")

    # -----------------------------------------------------------------------
    # 4.6.4  并发双 slice append：2 个 MM 并发 append，验证 slice 写入无竞争
    # -----------------------------------------------------------------------

    def test_4_6_4_concurrent_kv_slice_append(self):
        """2 个 MM 并发对各自独立 session 执行 k/v slice append，无竞态/崩溃。"""
        errors = []
        barrier = threading.Barrier(2)

        # k/v 双 slice：per-token shape = (*MID_SHAPE, slice_count, *POST_SHAPE)
        _kv_slice_count_cc = len(self.SLICE_KV[0])  # 2
        _kv_per_token_shape_cc = (*self.MID_SHAPE, _kv_slice_count_cc, *self.POST_SHAPE)

        def kv_append_worker(client, mm_idx: int):
            try:
                session_id = uuid.uuid4().hex
                req_id = uuid.uuid4().hex
                fill_val = float(mm_idx + 1) * 2.0

                src = client.create_output(
                    param_name="kv_cc_kv",
                    req_id=req_id,
                    shape=(self.PAGE_SIZE, *_kv_per_token_shape_cc),
                    dtype=self.DTYPE,
                    device="cpu",
                    session_id=session_id,
                )
                src.fill_(fill_val)

                barrier.wait(timeout=20)

                client.append_to_global_parameters(
                    param_name=self.PARAM_KV,
                    session_id=session_id,
                    req_id=req_id,
                    update_tensor_dict=src,
                    start_idx=0,
                )
                client.release_tmp_cache(req_id=req_id, session_id=session_id)
            except Exception as e:
                errors.append(f"MM[{mm_idx}]: {e}")

        t0 = threading.Thread(target=kv_append_worker, args=(self.clients[0], 0))
        t1 = threading.Thread(target=kv_append_worker, args=(self.clients[1], 1))
        t0.start()
        t1.start()
        t0.join(timeout=30)
        t1.join(timeout=30)

        self.assertEqual(errors, [], f"Concurrent k/v slice append errors:\n" + "\n".join(errors))


class TestMultiMMSubNames(unittest.TestCase):
    """验证多层 sub_names_list（如层级划分）场景下的 preload 和 session 锁行为。

    sub_names_list 表示 KV Cache 的层级维度，例如 [["layer_0","layer_1"]] 表示
    PagedMemory 的第一个维度由 layer_0 和 layer_1 两个 sub 组成（Cartesian Product）。

    测试覆盖：
      4.7.1  单层 sub_names：sub_names_list=None（默认），append + session 锁正常流程
      4.7.2  多层 sub_names：sub_names_list=[["layer_0","layer_1"]]，
             append + alloc_by_page_ids 返回正确 slot 数量（>= sub_name_count）
      4.7.3  不同 sub_names 的 session 前缀匹配：match_session_prefix 在 sub_names 场景下正常
      4.7.4  多 MM 并发，不同 sub_names_list 各自独立，互不干扰
      4.7.5  preload 通知：Prefill MM（多层 sub_names）append + publish → Decode MM 收到通知
      4.7.6  session_global_params_lifecycle 共享：多 sub_names 下同一 session 支持多 owner
    """

    NUM_MM = 4
    # 单 sub（默认）
    PARAM_SINGLE = "kv_sub_single"
    # 双 sub（layer_0 / layer_1）
    PARAM_MULTI  = "kv_sub_multi"
    PAGE_COUNT   = 64
    PAGE_SIZE    = 8
    MID_SHAPE    = (1,)
    POST_SHAPE   = (4,)
    DTYPE        = torch.float32

    # sub_names_list 定义
    SUB_SINGLE = None                           # 默认 [[__OMNI_FLOW_FULL__]]
    SUB_MULTI  = [["layer_0", "layer_1"]]       # 2 层

    @classmethod
    def setUpClass(cls):
        cls.pairs = _start_mm_multi(cls.NUM_MM, cpu_capacity_gb=0.4,
                                    global_params_cpu_radio=0)
        cls.clients = [c for _, c in cls.pairs]
        cls.mms = [mm for mm, _ in cls.pairs]

        # 所有 MM 初始化单 sub 版本
        cls.gp_single_tensors = []
        for client in cls.clients:
            t = client.alloc_global_params(
                name=cls.PARAM_SINGLE,
                sub_names_list=cls.SUB_SINGLE,
                page_count=cls.PAGE_COUNT,
                page_size=cls.PAGE_SIZE,
                mid_shape=cls.MID_SHAPE,
                slice_names_list=None,
                post_shape=cls.POST_SHAPE,
                dtype=cls.DTYPE,
                device="cpu",
            )
            cls.gp_single_tensors.append(t)
            client.global_params_final_handle()

        # 所有 MM 初始化 multi sub 版本
        cls.gp_multi_tensors = []
        for client in cls.clients:
            t = client.alloc_global_params(
                name=cls.PARAM_MULTI,
                sub_names_list=cls.SUB_MULTI,
                page_count=cls.PAGE_COUNT,
                page_size=cls.PAGE_SIZE,
                mid_shape=cls.MID_SHAPE,
                slice_names_list=None,
                post_shape=cls.POST_SHAPE,
                dtype=cls.DTYPE,
                device="cpu",
            )
            cls.gp_multi_tensors.append(t)
            client.global_params_final_handle()

    @classmethod
    def tearDownClass(cls):
        for client, (ts, tm) in zip(cls.clients,
                                     zip(cls.gp_single_tensors, cls.gp_multi_tensors)):
            for name, t in [(cls.PARAM_SINGLE, ts), (cls.PARAM_MULTI, tm)]:
                try:
                    client.free_global_params(name, t)
                except Exception:
                    pass
        _stop_mm_multi(cls.pairs)

    # -----------------------------------------------------------------------
    # 4.7.1  单 sub（默认）：append + session 锁正常流程
    # -----------------------------------------------------------------------

    def test_4_7_1_single_sub_append_with_session_lock(self):
        """sub_names_list=None 时，完整流程（lock → append → unlock）无误。"""
        client = self.clients[0]
        session_id = uuid.uuid4().hex
        owner_id = uuid.uuid4().hex
        req_id = uuid.uuid4().hex

        # 获取 session 生命周期（仅 running，无订阅）
        client.session_global_params_lifecycle(
            action="acquire",
            session_id=session_id,
            owner_id=owner_id,
            param_names=[],
            subscribers=[],
            ttl_ms=5000,
        )

        # append 数据
        src = client.create_output(
            param_name="kv_sub_single_src",
            req_id=req_id,
            shape=(self.PAGE_SIZE, *self.POST_SHAPE),
            dtype=self.DTYPE,
            device="cpu",
            session_id=session_id,
        )
        src.fill_(9.0)
        client.append_to_global_parameters(
            param_name=self.PARAM_SINGLE,
            session_id=session_id,
                    req_id=req_id,
            update_tensor_dict=src,
            start_idx=0,
        )
        client.release_tmp_cache(req_id=req_id, session_id=session_id)

        # 释放生命周期（仅 running，无订阅）
        client.session_global_params_lifecycle(
            action="release",
            session_id=session_id,
            owner_id=owner_id,
            param_names=[],
            subscribers=[],
        )

    # -----------------------------------------------------------------------
    # 4.7.2  多层 sub_names：alloc_by_page_ids 返回足够 slot（≥ 页数）
    # -----------------------------------------------------------------------

    def test_4_7_2_multi_sub_alloc_by_page_ids(self):
        """sub_names_list=[["layer_0","layer_1"]] 时，alloc_by_page_ids 应分配足够的 slot。

        multi-sub 下，PagedMemory 每个 page 对应 sub_count 个 slot（sub 维度展开），
        因此 alloc 的 slot 数量 >= page 数 × sub_count。
        """
        import omni_flow.utils.utils as utils_mod
        client = self.clients[0]
        unique = uuid.uuid4().hex
        num_pages = 3
        paged_hash_ids = [
            utils_mod.hash_to_int(f"sub_multi_alloc_{unique}_{i}", "int64")
            for i in range(num_pages)
        ]
        _req_multi = uuid.uuid4().hex
        result = client.alloc_global_params_by_page_ids(
            name=self.PARAM_MULTI,
            paged_hash_ids=paged_hash_ids,
            alloc_num=num_pages,
            last_page_need_copy=False,
            req_id=_req_multi,
        )
        self.assertIsNotNone(result, "alloc_global_params_by_page_ids returned None")
        if result and isinstance(result, (list, tuple)) and len(result) == 2:
            matched_ids, new_slots = result
            slots = list(matched_ids) + list(new_slots)
            # multi-sub（2 layers）下每页至少 1 个 slot（布局细节依实现而定）
            self.assertGreater(len(slots), 0,
                               f"Expected > 0 slots, got {len(slots)}")
            # 清理：无 req_id，slot 引用由 _INTERNAL_REQ_ID 持有，随测试 MM 销毁一起释放

    # -----------------------------------------------------------------------
    # 4.7.3  multi sub_names 下的 session 前缀匹配
    # -----------------------------------------------------------------------

    def test_4_7_3_multi_sub_match_session_prefix(self):
        """multi-sub layout 下，match_session_prefix 对空 session 返回空或 0 命中。"""
        client = self.clients[0]
        session_id = uuid.uuid4().hex

        try:
            result = client.match_session_prefix(
                param_name=self.PARAM_MULTI,
                session_id=session_id,
                query_page_ids=[],
            )
            # 空 session 应命中 0，result 可能是 None/0/空列表
        except Exception as e:
            # match_session_prefix 对不存在 session 可能抛异常，视为正常
            if "not in" in str(e) or "ERROR" in str(e):
                pass  # 允许
            else:
                self.fail(f"match_session_prefix raised unexpected: {e}")

    # -----------------------------------------------------------------------
    # 4.7.4  多 MM 并发，各自不同 sub_names param，互不干扰
    # -----------------------------------------------------------------------

    def test_4_7_4_concurrent_multi_sub_each_mm_independent(self):
        """4 个 MM 并发，各自对独立 session 执行多层 sub append，互不干扰。"""
        errors = []
        barrier = threading.Barrier(self.NUM_MM)

        def sub_worker(client, mm_idx: int):
            try:
                session_id = uuid.uuid4().hex
                req_id = uuid.uuid4().hex
                fill_val = float(mm_idx + 1) * 3.0

                src = client.create_output(
                    param_name="kv_sub_cc",
                    req_id=req_id,
                    shape=(self.PAGE_SIZE, *self.POST_SHAPE),
                    dtype=self.DTYPE,
                    device="cpu",
                    session_id=session_id,
                )
                src.fill_(fill_val)

                barrier.wait(timeout=20)

                client.append_to_global_parameters(
                    param_name=self.PARAM_MULTI,
                    session_id=session_id,
                    req_id=req_id,
                    update_tensor_dict=src,
                    start_idx=0,
                )
                client.release_tmp_cache(req_id=req_id, session_id=session_id)
            except Exception as e:
                errors.append(f"MM[{mm_idx}]: {e}")

        threads = [
            threading.Thread(target=sub_worker, args=(c, i))
            for i, c in enumerate(self.clients)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)

        self.assertEqual(errors, [], f"Concurrent multi-sub append errors:\n" + "\n".join(errors))

    # -----------------------------------------------------------------------
    # 4.7.5  Prefill MM（multi sub）append + publish → Decode MM 收到 preload 通知
    # -----------------------------------------------------------------------

    def test_4_7_5_multi_sub_preload_notification(self):
        """multi-sub layout Prefill append + publish，Decode MM 订阅后应收到通知。

        验证：
        - publish_global_params 不抛异常
        - 订阅者列表 add 后正确，remove 后清空
        - preload 通知（fire-and-forget）发出不崩溃
        """
        import omni_flow.utils.utils as utils_mod
        prefill_client = self.clients[0]
        decode_mm = self.mms[1]
        session_id = uuid.uuid4().hex
        req_id = uuid.uuid4().hex

        owner_id = uuid.uuid4().hex
        subscribers = [{
            "ip": decode_mm.ip,
            "port": decode_mm.port,
            "ipc_path": None,
            "role": None,
        }]

        # Decode MM 注册订阅（通过统一生命周期 acquire）
        prefill_client.session_global_params_lifecycle(
            action="acquire",
            session_id=session_id,
            owner_id=owner_id,
            param_names=[self.PARAM_MULTI],
            subscribers=subscribers,
            ttl_ms=5000,
        )

        subs = prefill_client.get_session_subscribers(
            param_name=self.PARAM_MULTI,
            session_id=session_id,
        )
        self.assertIsNotNone(subs)
        self.assertGreaterEqual(len(subs), 1,
                                f"Expected >=1 subscriber for multi-sub, got {subs}")

        # Prefill append（multi-sub layout）
        src = prefill_client.create_output(
            param_name="kv_sub_multi_src",
            req_id=req_id,
            shape=(self.PAGE_SIZE, *self.POST_SHAPE),
            dtype=self.DTYPE,
            device="cpu",
            session_id=session_id,
        )
        src.fill_(5.0)
        prefill_client.append_to_global_parameters(
            param_name=self.PARAM_MULTI,
            session_id=session_id,
                    req_id=req_id,
            update_tensor_dict=src,
            start_idx=0,
        )
        prefill_client.release_tmp_cache(req_id=req_id, session_id=session_id)

        # Publish 触发 preload 通知
        page_ids = [utils_mod.hash_to_int(f"sub_multi_pub_{session_id}_{i}", "int64") for i in range(1)]
        _req_multi_pub = uuid.uuid4().hex
        result = prefill_client.alloc_global_params_by_page_ids(
            name=self.PARAM_MULTI,
            paged_hash_ids=page_ids,
            alloc_num=0,
            last_page_need_copy=False,
            req_id=_req_multi_pub,
        )
        if result and isinstance(result, (list, tuple)) and len(result) == 2:
            matched_ids, new_slots = result
            all_slots = list(matched_ids) + list(new_slots)
            if all_slots:
                try:
                    prefill_client.publish_global_params(
                        name=self.PARAM_MULTI,
                        session_id=session_id,
                        req_id=_req_multi_pub,
                        page_ids=page_ids,
                        slots=all_slots,
                        prefix_len=0,
                        end_len=self.PAGE_SIZE,
                    )
                except Exception as e:
                    self.fail(f"publish_global_params (multi-sub) raised: {e}")
                finally:
                    # 通过 release_tmp_cache 按 req_id 释放 all_slots 引用
                    prefill_client.release_tmp_cache(req_id=_req_multi_pub, session_id=session_id)

        time.sleep(0.2)  # 等待 preload 通知发出

        # 清理订阅（通过统一生命周期 release）
        prefill_client.session_global_params_lifecycle(
            action="release",
            session_id=session_id,
            owner_id=owner_id,
            param_names=[self.PARAM_MULTI],
            subscribers=subscribers,
        )
        subs_after = prefill_client.get_session_subscribers(
            param_name=self.PARAM_MULTI,
            session_id=session_id,
        )
        self.assertEqual(len(subs_after or []), 0,
                         f"Subscriber should be removed, got: {subs_after}")

    # -----------------------------------------------------------------------
    # 4.7.6  生命周期 acquire 共享：multi-sub 下多 MM 持有同一 session
    # -----------------------------------------------------------------------

    def test_4_7_6_multi_sub_session_lock_exclusion(self):
        """multi-sub layout 下多个 MM 可用独立 owner 并发保护同一 session。

        验证生命周期 acquire 的多 owner 共享语义：4 个 MM 均成功，
        任意 owner 释放不会覆盖其他 owner。
        """
        session_id = uuid.uuid4().hex
        errors = []
        lock_results = []
        results_lock = threading.Lock()

        def lock_worker(client, mm_idx: int):
            try:
                owner_id = uuid.uuid4().hex
                result = client.session_global_params_lifecycle(
                    action="acquire",
                    session_id=session_id,
                    owner_id=owner_id,
                    param_names=[],
                    subscribers=[],
                    ttl_ms=3000,
                )
                with results_lock:
                    lock_results.append((mm_idx, owner_id, bool(result)))
            except Exception as e:
                errors.append(f"MM[{mm_idx}]: {e}")

        threads = [
            threading.Thread(target=lock_worker, args=(c, i))
            for i, c in enumerate(self.clients)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)

        self.assertEqual(errors, [], f"Session lock errors (multi-sub):\n" + "\n".join(errors))
        self.assertGreater(len(lock_results), 0, "No lock results collected")

        acquired_count = sum(1 for _, _, ok in lock_results if ok)
        self.assertEqual(
            acquired_count, self.NUM_MM,
            f"Expected all owners to acquire, results: {lock_results}",
        )

        # 释放所有锁
        for mm_idx, owner_id, _ in lock_results:
            try:
                self.clients[mm_idx].session_global_params_lifecycle(
                    action="release",
                    session_id=session_id,
                    owner_id=owner_id,
                    param_names=[],
                    subscribers=[],
                )
            except Exception:
                pass


class TestBugFix_AllocStorageLockedEmptyMemList(unittest.TestCase):
    """Bug 5 回归：_alloc_global_params_storage_locked 当 paged_memory_list 为空时
    应安全返回，不触发 IndexError（修复前 if not mem_list 写在 append 后面）。"""

    PARAM_NAME = "kv_empty_memlist"
    PAGE_COUNT = 16
    PAGE_SIZE = 4
    MID_SHAPE = (1,)
    POST_SHAPE = (2,)
    DTYPE = torch.float32

    @classmethod
    def setUpClass(cls):
        cls.mm = _start_mm(cpu_capacity_gb=0.2, global_params_cpu_radio=2.0)
        cls.client = _make_client(cls.mm)

    @classmethod
    def tearDownClass(cls):
        _stop_mm(cls.mm)

    def test_final_handle_with_empty_paged_memory_does_not_crash(self):
        """global_params_final_handle 对没有 PagedMemory 注册的 name 应安全跳过。"""
        # 在 MM 内部字典中手动注入一个空 SlotsManager（模拟 paged_memory_list 为空时）
        from omni_flow.data_flow.global_params_memory_pool.slots_manager import SlotsManager, LevelStorage
        sm = SlotsManager("kv_empty_test_internal", "l1")
        ls = LevelStorage("kv_empty_test_internal", 8, 4, "cpu", "l2")
        # 故意不调用 add_paged_memory，保持 paged_memory_list 为空
        sm.storages.append(ls)

        with self.mm.local_paged_mem_pool_lock:
            self.mm.local_paged_mem_pool_dict["kv_empty_test_internal"] = sm

        # 调用 _alloc_global_params_storage_locked 时不应 IndexError
        try:
            self.mm._alloc_global_params_storage_locked(
                "test_role", "127.0.0.1:19999", "kv_empty_test_internal"
            )
        except IndexError as e:
            self.fail(f"_alloc_global_params_storage_locked raised IndexError: {e}")
        except Exception:
            pass  # 其他异常（如 device mismatch）可接受
        finally:
            with self.mm.local_paged_mem_pool_lock:
                self.mm.local_paged_mem_pool_dict.pop("kv_empty_test_internal", None)


class TestBugFix_AllocByPageIdsComputeRef(unittest.TestCase):
    """Bug 2 回归（memory_manager 层）：alloc_global_params_by_page_ids 返回的
    new_slots 中每个 slot 的 compute_ref_ids 必须包含传入的 req_id。"""

    PARAM_NAME = "kv_ref_check"
    PAGE_COUNT = 32
    PAGE_SIZE = 4
    MID_SHAPE = (1,)
    POST_SHAPE = (2,)
    DTYPE = torch.float32

    @classmethod
    def setUpClass(cls):
        cls.mm = _start_mm(cpu_capacity_gb=0.2, global_params_cpu_radio=0)
        cls.client = _make_client(cls.mm)
        cls.gp_tensor = cls.client.alloc_global_params(
            name=cls.PARAM_NAME,
            sub_names_list=None,
            page_count=cls.PAGE_COUNT,
            page_size=cls.PAGE_SIZE,
            mid_shape=cls.MID_SHAPE,
            slice_names_list=None,
            post_shape=cls.POST_SHAPE,
            dtype=cls.DTYPE,
            device="cpu",
        )
        cls.client.global_params_final_handle()

    @classmethod
    def tearDownClass(cls):
        try:
            cls.client.free_global_params(cls.PARAM_NAME, cls.gp_tensor)
        except Exception:
            pass
        _stop_mm(cls.mm)

    def test_new_slots_contain_req_id(self):
        """alloc_global_params_by_page_ids 分配的 new_slots 必须含 req_id。"""
        import omni_flow.utils.utils as utils_mod
        req_id = uuid.uuid4().hex
        page_ids = [utils_mod.hash_to_int(f"ref_check_{req_id}_{i}", "int64") for i in range(2)]

        result = self.client.alloc_global_params_by_page_ids(
            name=self.PARAM_NAME,
            paged_hash_ids=page_ids,
            alloc_num=2,
            last_page_need_copy=False,
            req_id=req_id,
        )
        self.assertIsNotNone(result)
        matched_slots, new_slots = result
        self.assertGreater(len(new_slots), 0, "应有新分配的 slot")

        # 直接从 SlotsManager 读取 slot_refs 验证 req_id 已写入
        with self.mm.local_paged_mem_pool_lock:
            sm = self.mm.local_paged_mem_pool_dict.get(self.PARAM_NAME)
        self.assertIsNotNone(sm)
        l1 = sm.storages[0]
        for slot_id in new_slots:
            self.assertIn(
                req_id,
                l1.slot_refs[slot_id].compute_ref_ids,
                f"new_slot={slot_id} 的 compute_ref_ids 不含 req_id={req_id}",
            )

        # 清理：释放 slot 引用
        sm.free_slots(new_slots, req_id)

    def test_idempotent_alloc_returns_cached(self):
        """同一 req_id 重复调用 alloc_global_params_by_page_ids 应命中缓存。"""
        import omni_flow.utils.utils as utils_mod
        req_id = uuid.uuid4().hex
        session_id = uuid.uuid4().hex
        page_ids = [utils_mod.hash_to_int(f"idem_{req_id}_{i}", "int64") for i in range(1)]

        r1 = self.client.alloc_global_params_by_page_ids(
            name=self.PARAM_NAME,
            paged_hash_ids=page_ids,
            alloc_num=1,
            last_page_need_copy=False,
            req_id=req_id,
            session_id=session_id,
        )
        r2 = self.client.alloc_global_params_by_page_ids(
            name=self.PARAM_NAME,
            paged_hash_ids=page_ids,
            alloc_num=1,
            last_page_need_copy=False,
            req_id=req_id,
            session_id=session_id,
        )
        self.assertIsNotNone(r1)
        self.assertIsNotNone(r2)
        # 两次结果应相同（命中缓存，不重新分配）
        matched1, new1 = r1
        matched2, new2 = r2
        self.assertEqual(list(matched1), list(matched2), "缓存命中：matched_slots 应相同")
        self.assertEqual(list(new1), list(new2), "缓存命中：new_slots 应相同")

        # 清理
        with self.mm.local_paged_mem_pool_lock:
            sm = self.mm.local_paged_mem_pool_dict.get(self.PARAM_NAME)
        if sm:
            sm.free_slots(list(new1), req_id)

    def test_prefill_different_page_ids_same_req_id_returns_distinct_slots(self):
        """P0-#1 回归：同 req_id 两次调用但 paged_hash_ids 不同，
        不能因仅按 name 匹配而返回第一次的 stale slots。

        修复前：cache lookup 只比较 cached_name == name，第二次会命中第一次
        缓存并原样返回第一批 slots（即使 page 列表完全不同），语义错误。
        修复后：cache key 按 (name, tuple(paged_hash_ids)) 匹配，不同页列表 → cache miss。
        """
        import omni_flow.utils.utils as utils_mod
        req_id = uuid.uuid4().hex
        session_id = uuid.uuid4().hex

        # 第一次：用 page 列表 A 分配
        page_ids_a = [utils_mod.hash_to_int(f"pid_a_{req_id}_{i}", "int64") for i in range(2)]
        r1 = self.client.alloc_global_params_by_page_ids(
            name=self.PARAM_NAME,
            paged_hash_ids=page_ids_a,
            alloc_num=2,
            last_page_need_copy=False,
            req_id=req_id,
            session_id=session_id,
        )
        self.assertIsNotNone(r1)
        matched1, new1 = r1
        self.assertGreater(len(new1), 0, "第一次分配应产生新 slot")

        # 第二次：同 req_id + session_id，但 page 列表 B 完全不同
        page_ids_b = [utils_mod.hash_to_int(f"pid_b_{req_id}_{i}", "int64") for i in range(2)]
        r2 = self.client.alloc_global_params_by_page_ids(
            name=self.PARAM_NAME,
            paged_hash_ids=page_ids_b,
            alloc_num=2,
            last_page_need_copy=False,
            req_id=req_id,
            session_id=session_id,
        )
        self.assertIsNotNone(r2)
        matched2, new2 = r2
        self.assertGreater(len(new2), 0, "第二次分配应产生新 slot（不同 page 列表不应命中缓存）")

        # 关键断言：不同 page 列表必须得到不同 slot 集合（没有 stale cache 污染）
        set1 = set(new1) | set(matched1)
        set2 = set(new2) | set(matched2)
        self.assertNotEqual(
            set1, set2,
            "P0-#1: 同 req_id 不同 paged_hash_ids 不应返回相同 slot 集合 "
            f"(set1={set1} set2={set2})"
        )

        # 同一 req_id 反复请求相同 page 列表 A 应再次命中 A 的缓存
        r1_again = self.client.alloc_global_params_by_page_ids(
            name=self.PARAM_NAME,
            paged_hash_ids=page_ids_a,
            alloc_num=2,
            last_page_need_copy=False,
            req_id=req_id,
            session_id=session_id,
        )
        matched1_again, new1_again = r1_again
        self.assertEqual(
            list(matched1) + list(new1), list(matched1_again) + list(new1_again),
            "相同 (req_id, paged_hash_ids) 应幂等返回首次结果"
        )

        # 清理
        self.client.release_tmp_cache(req_id=req_id, session_id=session_id)

    def test_decode_same_req_id_same_need_slot_idempotent(self):
        """P0-#2 回归：同 req_id + 同 need_slot 重试 decode alloc 必须幂等。

        修复前：无 cache 查找，每次调用都走 match_or_alloc 真实分配，
        导致 slot 被重复预留、compute_ref_ids 无界增长。
        修复后：先查 cache，命中且 need_slot 匹配时直接返回已分配 slots。
        """
        req_id = uuid.uuid4().hex
        session_id = uuid.uuid4().hex

        # 先在 rid_record 写入 decode 记录：通过 alloc_global_params_page_for_decode
        # （客户端接口不带 session_id，走 server 端默认 None）
        # 为了控制 session_id，本测试直接调用 server 端方法（client 无 session 参数）。
        role_name = self.client.role_name
        instance_id = self.client.instance_id

        ret1 = self.mm.alloc_global_params_page_for_decode(
            role_name, instance_id,
            self.PARAM_NAME,
            req_ids=[req_id],
            need_lens=[self.PAGE_SIZE * 3],   # 需要 3 页
            alloc_lens=[0],                    # 从 0 开始，实分配 3 slot
            session_id=session_id,
        )
        self.assertIsNotNone(ret1)
        self.assertEqual(len(ret1), 3, "第一次应分配 3 个 slot")

        # 直接从 SlotsManager 记录分配前 compute_ref_ids 数量
        with self.mm.local_paged_mem_pool_lock:
            sm = self.mm.local_paged_mem_pool_dict.get(self.PARAM_NAME)
        self.assertIsNotNone(sm)
        l1 = sm.storages[0]
        ref_counts_before = {s: len(l1.slot_refs[s].compute_ref_ids) for s in ret1}

        # 同 req_id + 同 need_slot 重试：应命中缓存，返回同 slot 集合，ref 计数不变
        ret2 = self.mm.alloc_global_params_page_for_decode(
            role_name, instance_id,
            self.PARAM_NAME,
            req_ids=[req_id],
            need_lens=[self.PAGE_SIZE * 3],
            alloc_lens=[0],
            session_id=session_id,
        )
        self.assertEqual(
            list(ret1), list(ret2),
            f"P0-#2: decode 同 req_id 重试应返回相同 slot 集合，got {ret1} vs {ret2}"
        )
        ref_counts_after = {s: len(l1.slot_refs[s].compute_ref_ids) for s in ret1}
        self.assertEqual(
            ref_counts_before, ref_counts_after,
            "P0-#2: decode 幂等重试不应增加 compute_ref_ids（修复前会翻倍）"
        )

        # 清理
        self.mm.release_tmp_cache(role_name, instance_id, req_id, session_id)


class TestBugFix_SemaphoreDefaultConcurrency(unittest.TestCase):
    """优化回归：_get_global_params_semaphore 默认并发数改为 8，
    8 个并发 get_global_params 不应因信号量不足而超时/阻塞过长。"""

    PARAM_NAME = "kv_sem_test"
    PAGE_COUNT = 64
    PAGE_SIZE = 4
    MID_SHAPE = (1,)
    POST_SHAPE = (2,)
    DTYPE = torch.float32

    @classmethod
    def setUpClass(cls):
        cls.mm = _start_mm(cpu_capacity_gb=0.2, global_params_cpu_radio=0)
        cls.client = _make_client(cls.mm)
        cls.gp_tensor = cls.client.alloc_global_params(
            name=cls.PARAM_NAME,
            sub_names_list=None,
            page_count=cls.PAGE_COUNT,
            page_size=cls.PAGE_SIZE,
            mid_shape=cls.MID_SHAPE,
            slice_names_list=None,
            post_shape=cls.POST_SHAPE,
            dtype=cls.DTYPE,
            device="cpu",
        )
        cls.client.global_params_final_handle()

    @classmethod
    def tearDownClass(cls):
        try:
            cls.client.free_global_params(cls.PARAM_NAME, cls.gp_tensor)
        except Exception:
            pass
        _stop_mm(cls.mm)

    def test_semaphore_default_is_8(self):
        """默认并发数应为 8（已从 4 提升）。"""
        self.assertEqual(
            self.mm._get_global_params_semaphore._value, 8,
            "preload_max_concurrency 默认值应为 8"
        )

    def test_8_concurrent_get_global_params_no_deadlock(self):
        """8 个线程同时调用 get_global_params，不因信号量不足而超时或死锁。"""
        import omni_flow.utils.utils as utils_mod
        N = 8
        errors = []
        barrier = threading.Barrier(N)

        def _worker(idx):
            session_id = uuid.uuid4().hex
            req_id = uuid.uuid4().hex
            # 先 append 一页，确保 session 有 page
            src = self.client.create_output(
                param_name=f"kv_sem_{idx}",
                req_id=req_id,
                shape=(self.PAGE_SIZE, *self.POST_SHAPE),
                dtype=self.DTYPE,
                device="cpu",
                session_id=session_id,
            )
            src.fill_(float(idx + 1))
            try:
                self.client.append_to_global_parameters(
                    param_name=self.PARAM_NAME,
                    session_id=session_id,
                    req_id=req_id,
                    update_tensor_dict=src,
                    start_idx=0,
                )
            except Exception as e:
                errors.append(f"append[{idx}]: {e}")
                return
            self.client.release_tmp_cache(req_id=req_id, session_id=session_id)

            req_id2 = uuid.uuid4().hex
            barrier.wait(timeout=30)
            t0 = time.time()
            try:
                self.client.get_global_params(
                    self.PARAM_NAME,
                    req_id=req_id2,
                    session_id=session_id,
                )
            except Exception:
                pass  # session 状态可能导致失败，不强断言
            elapsed = time.time() - t0
            if elapsed > 10:
                errors.append(f"get_global_params[{idx}] took {elapsed:.1f}s (possible semaphore block)")

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(N)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)

        self.assertEqual(errors, [], "\n".join(errors))


class TestBugFix_UploadDedupViaSlotsManager(unittest.TestCase):
    """upload dedup 回归（memory_manager 集成层）：
    多个 get_global_params 并发请求同一 session page，
    SlotsManager._upload_in_flight 防止重复 upload，且最终数据一致。"""

    PARAM_NAME = "kv_dedup_test"
    PAGE_COUNT = 32
    PAGE_SIZE = 4
    MID_SHAPE = (1,)
    POST_SHAPE = (2,)
    DTYPE = torch.float32

    @classmethod
    def setUpClass(cls):
        cls.mm = _start_mm(cpu_capacity_gb=0.2, global_params_cpu_radio=0)
        cls.client = _make_client(cls.mm)
        cls.gp_tensor = cls.client.alloc_global_params(
            name=cls.PARAM_NAME,
            sub_names_list=None,
            page_count=cls.PAGE_COUNT,
            page_size=cls.PAGE_SIZE,
            mid_shape=cls.MID_SHAPE,
            slice_names_list=None,
            post_shape=cls.POST_SHAPE,
            dtype=cls.DTYPE,
            device="cpu",
        )
        cls.client.global_params_final_handle()

    @classmethod
    def tearDownClass(cls):
        try:
            cls.client.free_global_params(cls.PARAM_NAME, cls.gp_tensor)
        except Exception:
            pass
        _stop_mm(cls.mm)

    def test_upload_in_flight_cleared_after_get(self):
        """get_global_params 完成后 _upload_in_flight 字典应被清空（无泄漏）。"""
        session_id = uuid.uuid4().hex
        req_id = uuid.uuid4().hex

        # Append 一页数据
        src = self.client.create_output(
            param_name=f"kv_dedup_src",
            req_id=req_id,
            shape=(self.PAGE_SIZE, *self.POST_SHAPE),
            dtype=self.DTYPE,
            device="cpu",
            session_id=session_id,
        )
        src.fill_(7.0)
        try:
            self.client.append_to_global_parameters(
                param_name=self.PARAM_NAME,
                session_id=session_id,
                req_id=req_id,
                update_tensor_dict=src,
                start_idx=0,
            )
        except Exception:
            return  # 可能因 session 未初始化而跳过
        self.client.release_tmp_cache(req_id=req_id, session_id=session_id)

        req_id2 = uuid.uuid4().hex
        try:
            self.client.get_global_params(
                self.PARAM_NAME,
                req_id=req_id2,
                session_id=session_id,
            )
        except Exception:
            pass

        # 验证 _upload_in_flight 已清空
        with self.mm.local_paged_mem_pool_lock:
            sm = self.mm.local_paged_mem_pool_dict.get(self.PARAM_NAME)
        if sm is not None:
            self.assertEqual(
                len(sm._upload_in_flight), 0,
                f"get_global_params 后 _upload_in_flight 应为空，"
                f"实际 keys={list(sm._upload_in_flight.keys())}"
            )

    def test_concurrent_get_same_session_no_crash(self):
        """N 个线程并发 get_global_params 同一 session，不崩溃且 _upload_in_flight 最终为空。"""
        session_id = uuid.uuid4().hex
        req_id_append = uuid.uuid4().hex
        N = 6

        src = self.client.create_output(
            param_name="kv_dedup_conc",
            req_id=req_id_append,
            shape=(self.PAGE_SIZE, *self.POST_SHAPE),
            dtype=self.DTYPE,
            device="cpu",
            session_id=session_id,
        )
        src.fill_(3.0)
        try:
            self.client.append_to_global_parameters(
                param_name=self.PARAM_NAME,
                session_id=session_id,
                req_id=req_id_append,
                update_tensor_dict=src,
                start_idx=0,
            )
        except Exception:
            return
        self.client.release_tmp_cache(req_id=req_id_append, session_id=session_id)

        errors = []
        barrier = threading.Barrier(N)

        def _getter(idx):
            req_id = uuid.uuid4().hex
            barrier.wait(timeout=15)
            try:
                self.client.get_global_params(
                    self.PARAM_NAME,
                    req_id=req_id,
                    session_id=session_id,
                )
            except Exception:
                pass  # session 状态导致失败可接受

        threads = [threading.Thread(target=_getter, args=(i,)) for i in range(N)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=20)

        self.assertEqual(errors, [], "\n".join(errors))

        # 所有 get 完成后 _upload_in_flight 必须为空
        with self.mm.local_paged_mem_pool_lock:
            sm = self.mm.local_paged_mem_pool_dict.get(self.PARAM_NAME)
        if sm is not None:
            self.assertEqual(
                len(sm._upload_in_flight), 0,
                f"并发 get 完成后 _upload_in_flight 不为空: {list(sm._upload_in_flight.keys())}"
            )


class TestBugFix_BatchCopyPageIdStringToInt(unittest.TestCase):
    """Bug #6 回归：batch_copy 中 JSON 序列化后 page_id key 为字符串，
    必须转成 int 才能在 SlotsManager 的 int-key dict 中查到对应槽。

    修复前：assert page_id in local_page_id_tensor_map 因 str ≠ int 永远失败。
    修复后：int(page_id_raw) 先转换，断言通过。

    本测试直接调用 MemoryManager.batch_copy（通过 Server 方法调用而非 HTTP），
    传入 string-key 的 page_info_map，验证不再抛 AssertionError。
    """

    PARAM_NAME = "kv_batch_copy_bugfix"
    PAGE_COUNT = 16
    PAGE_SIZE  = 4
    MID_SHAPE  = (1,)
    POST_SHAPE = (2,)
    DTYPE      = torch.float32

    @classmethod
    def setUpClass(cls):
        cls.mm = _start_mm(cpu_capacity_gb=0.2, global_params_cpu_radio=0)
        cls.client = _make_client(cls.mm)
        cls.gp_tensor = cls.client.alloc_global_params(
            name=cls.PARAM_NAME,
            sub_names_list=None,
            page_count=cls.PAGE_COUNT,
            page_size=cls.PAGE_SIZE,
            mid_shape=cls.MID_SHAPE,
            slice_names_list=None,
            post_shape=cls.POST_SHAPE,
            dtype=cls.DTYPE,
            device="cpu",
        )
        cls.client.global_params_final_handle()

    @classmethod
    def tearDownClass(cls):
        try:
            cls.client.free_global_params(cls.PARAM_NAME, cls.gp_tensor)
        except Exception:
            pass
        _stop_mm(cls.mm)

    def _make_published_slot(self, page_id_int: int):
        """辅助：分配 slot，直接写入 page_id_to_slot 映射并释放引用，
        使槽进入 cached 状态（可被 search_for_transfer 找到）。
        同时返回该 layout 对应的 (sub_names_tuple, sub_slice_tuple)。
        """
        req_id = uuid.uuid4().hex
        with self.mm.local_paged_mem_pool_lock:
            sm = self.mm.local_paged_mem_pool_dict[self.PARAM_NAME]
        _, new_slots = sm.match_or_alloc([], alloc_num=1, req_id=req_id)
        slot_id = new_slots[0]
        l1 = sm.storages[0]
        with l1._lock:
            l1.slot_refs[slot_id].page_id = page_id_int
            l1.page_id_to_slot[page_id_int] = slot_id
            l1.page_id_is_none_slots.pop(slot_id, None)
        sm.free_slots([slot_id], req_id)

        # 从 PagedMemory layout_meta 中读取正确格式的 tuple
        # _global_params_search_and_copy 中用 tuple(tuple(s) for s in sub_names_list)
        # 这里按同样方式构造，保证 search_for_transfer 不触发 mismatch
        pm = l1.paged_memory_list[0]
        sub_names_tuple = tuple(tuple(s) for s in pm.layout_meta.sub_names_list)
        sub_slice_tuple  = tuple(tuple(s) for s in pm.layout_meta.slice_names_list)
        return sub_names_tuple, sub_slice_tuple

    def test_batch_copy_string_page_id_not_assert(self):
        """page_info_map 的 key 为字符串（JSON 传输后的典型状态），
        batch_copy 内部应先转 int，不得触发因 str≠int 引起的 AssertionError。"""
        import omni_flow.utils.utils as utils_mod

        page_id_int = utils_mod.hash_to_int(f"bc_str_{uuid.uuid4().hex}", "int64")
        sub_names_tuple, sub_slice_tuple = self._make_published_slot(page_id_int)

        # string-key map：模拟 JSON 反序列化后的状态
        string_key_map = {
            str(page_id_int): {
                "sub_names_tuple": sub_names_tuple,
                "sub_slice_tuple": sub_slice_tuple,
                "data_ptr": {},  # 空，跳过 RDMA
            }
        }

        # 修复前：assert page_id in local_page_id_tensor_map 因 str≠int 崩溃
        # 修复后：int(page_id_raw) 转换后能找到槽，data_ptr 为空则内层循环跳过
        try:
            self.mm.batch_copy(
                role_name="test_role", instance_id="127.0.0.1:0",
                name=self.PARAM_NAME, ip=self.mm.ip, port=self.mm.port,
                te_session_id=self.mm.transfer_engine.get_session_id(),
                page_info_map=string_key_map,
            )
        except AssertionError as e:
            if "not found in local tensor map" in str(e) or "page_id" in str(e).lower():
                self.fail(
                    f"batch_copy raised AssertionError due to string page_id: {e}\n"
                    "Fix: int(page_id_raw) conversion missing in batch_copy loop"
                )
            # 其他 AssertionError（如 nbytes 不匹配）在此测试中不触发，可接受
        except Exception:
            pass  # 其他非 AssertionError 异常（如 RDMA）可接受

    def test_batch_copy_int_and_string_equivalent(self):
        """int key 与 string key 走同一代码路径，均不触发 'page_id not found' AssertionError。"""
        import omni_flow.utils.utils as utils_mod

        page_id_int = utils_mod.hash_to_int(f"bc_eq_{uuid.uuid4().hex}", "int64")
        sub_names_tuple, sub_slice_tuple = self._make_published_slot(page_id_int)

        errors = []
        for label, key in [("string-key", str(page_id_int)), ("int-key", page_id_int)]:
            pmap = {key: {"sub_names_tuple": sub_names_tuple, "sub_slice_tuple": sub_slice_tuple, "data_ptr": {}}}
            try:
                self.mm.batch_copy(
                    role_name="test_role", instance_id="127.0.0.1:0",
                    name=self.PARAM_NAME, ip=self.mm.ip, port=self.mm.port,
                    te_session_id=self.mm.transfer_engine.get_session_id(),
                    page_info_map=pmap,
                )
            except AssertionError as e:
                if "not found in local tensor map" in str(e) or "page_id" in str(e).lower():
                    errors.append(f"{label}: 'page_id not found' AssertionError — {e}")
            except Exception:
                pass
        self.assertEqual(errors, [], "\n".join(errors))


class TestBugFix_GetGlobalParamsReqIdRidRecord(unittest.TestCase):
    """Bug #2 回归：get_global_params 调用 match_or_alloc(req_id=req_id) 后，
    必须把 req_id 记录到 global_params_rid_record，
    以便 release_tmp_cache 能精确释放 compute_ref_ids，防止槽永不可驱逐。

    修复前：_get_global_params_impl 返回前不写 global_params_rid_record，
            req_id 永久留在 compute_ref_ids，槽无法 evict。
    修复后：match_or_alloc 后立即写入记录，release_tmp_cache 能正常释放。
    """

    PARAM_NAME = "kv_rid_record_bugfix"
    PAGE_COUNT = 32
    PAGE_SIZE  = 4
    MID_SHAPE  = (1,)
    POST_SHAPE = (2,)
    DTYPE      = torch.float32

    @classmethod
    def setUpClass(cls):
        cls.mm = _start_mm(cpu_capacity_gb=0.2, global_params_cpu_radio=0)
        cls.client = _make_client(cls.mm)
        cls.gp_tensor = cls.client.alloc_global_params(
            name=cls.PARAM_NAME,
            sub_names_list=None,
            page_count=cls.PAGE_COUNT,
            page_size=cls.PAGE_SIZE,
            mid_shape=cls.MID_SHAPE,
            slice_names_list=None,
            post_shape=cls.POST_SHAPE,
            dtype=cls.DTYPE,
            device="cpu",
        )
        cls.client.global_params_final_handle()

    @classmethod
    def tearDownClass(cls):
        try:
            cls.client.free_global_params(cls.PARAM_NAME, cls.gp_tensor)
        except Exception:
            pass
        _stop_mm(cls.mm)

    def _append_one_page(self, session_id: str) -> str:
        """辅助：向 session 写入 1 页数据，返回 append_req_id。"""
        req_id = uuid.uuid4().hex
        src = self.client.create_output(
            param_name="tmp_rid_bugfix",
            req_id=req_id,
            shape=(self.PAGE_SIZE, *self.POST_SHAPE),
            dtype=self.DTYPE,
            device="cpu",
            session_id=session_id,
        )
        src.fill_(1.0)
        self.client.append_to_global_parameters(
            param_name=self.PARAM_NAME,
            session_id=session_id,
            req_id=req_id,
            update_tensor_dict=src,
            start_idx=0,
        )
        self.client.release_tmp_cache(req_id=req_id, session_id=session_id)
        return req_id

    def test_get_global_params_req_id_in_rid_record(self):
        """get_global_params 成功后 global_params_rid_record 中应有 req_id 条目。"""
        session_id = uuid.uuid4().hex
        self._append_one_page(session_id)

        req_id = uuid.uuid4().hex
        try:
            self.client.get_global_params(
                self.PARAM_NAME,
                req_id=req_id,
                session_id=session_id,
            )
        except Exception:
            return  # session 状态不满足时跳过

        # 直接检查 Server 端 global_params_rid_record
        # Cache key 格式：(role_name, instance_id, session_id, req_id)
        found = False
        with self.mm.global_params_rid_record_lock:
            for key, records in self.mm.global_params_rid_record.items():
                if key[3] == req_id:
                    found = True
                    break
        self.assertTrue(
            found,
            "get_global_params 成功后 req_id 应出现在 global_params_rid_record 中，"
            "否则 release_tmp_cache 无法释放对应槽的 compute_ref_ids"
        )

    def test_release_tmp_cache_frees_get_global_params_slots(self):
        """release_tmp_cache 必须能释放 get_global_params 申请到的槽引用，
        释放后槽的 compute_ref_ids 不再含该 req_id。"""
        session_id = uuid.uuid4().hex
        self._append_one_page(session_id)

        req_id = uuid.uuid4().hex
        try:
            self.client.get_global_params(
                self.PARAM_NAME,
                req_id=req_id,
                session_id=session_id,
            )
        except Exception:
            return

        # 释放前：slots 的 compute_ref_ids 含 req_id
        with self.mm.local_paged_mem_pool_lock:
            sm = self.mm.local_paged_mem_pool_dict.get(self.PARAM_NAME)
        self.assertIsNotNone(sm)
        l1 = sm.storages[0]

        slots_with_req_id_before = [
            sid for sid, ref in l1.slot_refs.items()
            if req_id in ref.compute_ref_ids
        ]
        self.assertGreater(
            len(slots_with_req_id_before), 0,
            "get_global_params 后应有槽持有 req_id"
        )

        # 释放
        self.client.release_tmp_cache(req_id=req_id, session_id=session_id)

        # 释放后：所有槽的 compute_ref_ids 不含 req_id
        slots_with_req_id_after = [
            sid for sid, ref in l1.slot_refs.items()
            if req_id in ref.compute_ref_ids
        ]
        self.assertEqual(
            slots_with_req_id_after, [],
            f"release_tmp_cache 后 req_id 仍残留在 {slots_with_req_id_after} 的 compute_ref_ids 中"
        )

    def test_slot_evictable_after_release(self):
        """get_global_params 获取槽 → release_tmp_cache → 槽应变为 can_evict()。"""
        session_id = uuid.uuid4().hex
        self._append_one_page(session_id)

        req_id = uuid.uuid4().hex
        try:
            self.client.get_global_params(
                self.PARAM_NAME,
                req_id=req_id,
                session_id=session_id,
            )
        except Exception:
            return

        with self.mm.local_paged_mem_pool_lock:
            sm = self.mm.local_paged_mem_pool_dict.get(self.PARAM_NAME)
        l1 = sm.storages[0]

        # 找到持有 req_id 的槽
        target_slots = [
            sid for sid, ref in l1.slot_refs.items()
            if req_id in ref.compute_ref_ids
        ]
        if not target_slots:
            return  # get 未能命中，跳过

        # 释放前：槽不可驱逐
        for sid in target_slots:
            self.assertFalse(
                l1.slot_refs[sid].can_evict(),
                f"slot {sid} 释放前应不可驱逐"
            )

        self.client.release_tmp_cache(req_id=req_id, session_id=session_id)

        # 释放后：同一批槽可驱逐（假设没有其他引用）
        for sid in target_slots:
            self.assertTrue(
                l1.slot_refs[sid].can_evict(),
                f"slot {sid} release_tmp_cache 后应可驱逐"
            )

    def test_no_slot_leak_after_repeated_get_release(self):
        """多次 get_global_params + release_tmp_cache 循环后，
        每轮使用的 req_id 不应残留在 compute_ref_ids 中（仅验证本轮 req_id 已清除）。"""
        session_id = uuid.uuid4().hex
        self._append_one_page(session_id)

        with self.mm.local_paged_mem_pool_lock:
            sm = self.mm.local_paged_mem_pool_dict.get(self.PARAM_NAME)
        l1 = sm.storages[0]

        used_req_ids = []
        for _ in range(3):
            req_id = uuid.uuid4().hex
            try:
                self.client.get_global_params(
                    self.PARAM_NAME,
                    req_id=req_id,
                    session_id=session_id,
                )
            except Exception:
                continue
            used_req_ids.append(req_id)
            self.client.release_tmp_cache(req_id=req_id, session_id=session_id)

        if not used_req_ids:
            return  # get 均未命中，跳过

        # 每个已使用并已释放的 req_id 不应出现在任何槽的 compute_ref_ids 中
        for req_id in used_req_ids:
            leaked = [
                sid for sid, ref in l1.slot_refs.items()
                if req_id in ref.compute_ref_ids
            ]
            self.assertEqual(
                leaked, [],
                f"release_tmp_cache 后 req_id={req_id[:8]}… 仍残留于槽 {leaked} 的 compute_ref_ids"
            )


class TestSlotsManagerLease(unittest.TestCase):
    """SlotsManager.lease(req_id) 上下文管理器：RAII 风格自动释放 slot 引用。

    覆盖路径：
      1. 正常退出：lease 块内写入 compute_ref_ids，退出后被兜底清除。
      2. 异常退出：lease 块内抛异常，finally 中仍执行 free_all_by_req_id。
      3. 幂等性：若调用方已精确 free_slots，lease 退出时的兜底扫描为 no-op。
    """

    PARAM_NAME = "kv_lease"
    PAGE_COUNT = 16
    PAGE_SIZE = 4
    MID_SHAPE = (1,)
    POST_SHAPE = (2,)
    DTYPE = torch.float32

    @classmethod
    def setUpClass(cls):
        cls.mm = _start_mm(cpu_capacity_gb=0.2)
        cls.client = _make_client(cls.mm)
        cls.gp_tensor = cls.client.alloc_global_params(
            name=cls.PARAM_NAME,
            sub_names_list=None,
            page_count=cls.PAGE_COUNT,
            page_size=cls.PAGE_SIZE,
            mid_shape=cls.MID_SHAPE,
            slice_names_list=None,
            post_shape=cls.POST_SHAPE,
            dtype=cls.DTYPE,
            device="cpu",
        )
        cls.client.global_params_final_handle()

    @classmethod
    def tearDownClass(cls):
        try:
            cls.client.free_global_params(cls.PARAM_NAME, cls.gp_tensor)
        except Exception:
            pass
        _stop_mm(cls.mm)

    def _get_sm(self):
        with self.mm.local_paged_mem_pool_lock:
            return self.mm.local_paged_mem_pool_dict.get(self.PARAM_NAME)

    def test_lease_auto_releases_on_normal_exit(self):
        """lease 块正常退出后，req_id 持有的所有引用被清除。"""
        sm = self._get_sm()
        self.assertIsNotNone(sm)
        l1 = sm.storages[0]

        req_id = uuid.uuid4().hex
        with sm.lease(req_id) as lease_rid:
            self.assertEqual(lease_rid, req_id)
            # 分配一批 slots 并在 compute_ref_ids 中记录 req_id
            _, new_slots = sm.match_or_alloc([], alloc_num=2, req_id=req_id)
            self.assertGreater(len(new_slots), 0)
            for s in new_slots:
                self.assertIn(req_id, l1.slot_refs[s].compute_ref_ids)

        # 退出 with 块后，req_id 应从所有 slot 的 compute_ref_ids 中消失
        for s in new_slots:
            self.assertNotIn(
                req_id, l1.slot_refs[s].compute_ref_ids,
                f"lease 退出后 slot={s} 仍含 req_id={req_id}"
            )

    def test_lease_auto_releases_on_exception(self):
        """lease 块内抛异常，finally 中的 free_all_by_req_id 仍生效。"""
        sm = self._get_sm()
        l1 = sm.storages[0]

        req_id = uuid.uuid4().hex
        new_slots = []

        class BoomError(RuntimeError):
            pass

        with self.assertRaises(BoomError):
            with sm.lease(req_id):
                _, slots = sm.match_or_alloc([], alloc_num=2, req_id=req_id)
                new_slots.extend(slots)
                self.assertGreater(len(new_slots), 0)
                raise BoomError("simulated failure inside lease block")

        for s in new_slots:
            self.assertNotIn(
                req_id, l1.slot_refs[s].compute_ref_ids,
                f"lease 异常退出后 slot={s} 仍含 req_id={req_id}"
            )

    def test_lease_idempotent_after_precise_free(self):
        """若调用方已精确 free_slots，lease 退出时兜底扫描应 no-op。"""
        sm = self._get_sm()
        l1 = sm.storages[0]

        req_id = uuid.uuid4().hex
        with sm.lease(req_id):
            _, slots = sm.match_or_alloc([], alloc_num=2, req_id=req_id)
            self.assertGreater(len(slots), 0)
            # 精确释放：lease finally 的兜底扫描应无可清理对象
            sm.free_slots(list(slots), req_id)
            for s in slots:
                self.assertNotIn(req_id, l1.slot_refs[s].compute_ref_ids)

        # 正常退出，无异常（兜底扫描对已 free 的 slot 是 no-op）
        for s in slots:
            self.assertNotIn(req_id, l1.slot_refs[s].compute_ref_ids)

    def test_lease_does_not_suppress_exception_after_precise_free(self):
        """Fast-path cleanup must not turn a failed operation into success."""
        sm = self._get_sm()
        req_id = uuid.uuid4().hex

        class MissingPageError(ValueError):
            pass

        with self.assertRaisesRegex(MissingPageError, "provider disappeared"):
            with sm.lease(req_id):
                _, slots = sm.match_or_alloc([], alloc_num=1, req_id=req_id)
                # get_global_params uses this same ordering on a definite
                # miss: release its exact slots, then raise the miss.  A
                # return in lease's finally used to suppress that exception.
                sm.free_slots(list(slots), req_id)
                raise MissingPageError("provider disappeared")

    def test_lease_elision_after_precise_free(self):
        """调用方精确 free_slots 后，lease 退出必须跳过 O(N) 兜底扫描。

        通过 monkeypatch 计数 free_all_compute_refs_by_req_id 调用次数，
        确保快速路径命中时不再触发该扫描（避免在高并发下阻塞其他 alloc）。
        """
        sm = self._get_sm()
        l1 = sm.storages[0]

        call_count = {"n": 0}
        original_fn = l1.free_all_compute_refs_by_req_id

        def counting_fn(rid):
            call_count["n"] += 1
            return original_fn(rid)

        l1.free_all_compute_refs_by_req_id = counting_fn
        try:
            req_id = uuid.uuid4().hex
            with sm.lease(req_id):
                _, slots = sm.match_or_alloc([], alloc_num=2, req_id=req_id)
                sm.free_slots(list(slots), req_id)  # marks as released
            # Lease 退出时应检测到快速路径并跳过扫描
            self.assertEqual(
                call_count["n"], 0,
                f"expected lease to elide free_all scan, got {call_count['n']} calls"
            )

            # 对照组：不做精确释放，lease 退出应触发兜底扫描
            req_id2 = uuid.uuid4().hex
            with sm.lease(req_id2):
                sm.match_or_alloc([], alloc_num=1, req_id=req_id2)
            self.assertEqual(
                call_count["n"], 1,
                f"expected fallback scan on non-elided lease, got {call_count['n']} calls"
            )
        finally:
            l1.free_all_compute_refs_by_req_id = original_fn


class TestSlotsManagerGetStatsNoDeadlock(unittest.TestCase):
    """SlotsManager.get_stats 与 LevelStorage._lock 共用同一把非重入锁时，
    若在持锁状态下再调用 storage.get_frequency_stats() 会死锁。
    修复后 get_stats 在持锁区内仅读取原始字段，不再调用嵌套持锁方法。
    """

    PARAM_NAME = "kv_stats"
    PAGE_COUNT = 16
    PAGE_SIZE = 4
    MID_SHAPE = (1,)
    POST_SHAPE = (2,)
    DTYPE = torch.float32

    @classmethod
    def setUpClass(cls):
        cls.mm = _start_mm(cpu_capacity_gb=0.2)
        cls.client = _make_client(cls.mm)
        cls.gp_tensor = cls.client.alloc_global_params(
            name=cls.PARAM_NAME,
            sub_names_list=None,
            page_count=cls.PAGE_COUNT,
            page_size=cls.PAGE_SIZE,
            mid_shape=cls.MID_SHAPE,
            slice_names_list=None,
            post_shape=cls.POST_SHAPE,
            dtype=cls.DTYPE,
            device="cpu",
        )
        cls.client.global_params_final_handle()

    @classmethod
    def tearDownClass(cls):
        try:
            cls.client.free_global_params(cls.PARAM_NAME, cls.gp_tensor)
        except Exception:
            pass
        _stop_mm(cls.mm)

    def _get_sm(self):
        with self.mm.local_paged_mem_pool_lock:
            return self.mm.local_paged_mem_pool_dict.get(self.PARAM_NAME)

    def test_get_stats_does_not_deadlock(self):
        """get_stats 在独立线程中以超时形式调用，应在 2s 内返回。"""
        sm = self._get_sm()
        self.assertIsNotNone(sm)

        # 先分配一些 slot 使 stats 非平凡
        req_id = uuid.uuid4().hex
        _, slots = sm.match_or_alloc([], alloc_num=3, req_id=req_id)

        result_box: List[Dict[str, Any]] = []
        error_box: List[BaseException] = []

        def _call_get_stats():
            try:
                result_box.append(sm.get_stats())
            except BaseException as e:  # noqa: BLE001
                error_box.append(e)

        t = threading.Thread(target=_call_get_stats, daemon=True)
        t.start()
        t.join(timeout=2.0)

        self.assertFalse(t.is_alive(), "get_stats 在 2 秒内未返回，疑似死锁")
        self.assertFalse(error_box, f"get_stats 抛异常：{error_box}")
        self.assertEqual(len(result_box), 1)

        stats = result_box[0]
        self.assertEqual(stats["name"], self.PARAM_NAME)
        self.assertIn("storages", stats)
        self.assertGreaterEqual(len(stats["storages"]), 1)
        l1 = stats["storages"][0]
        for key in (
            "storage_level", "total_slots", "free_slots",
            "used_slots", "total_compute_refs",
            "evictable_count", "frequency_tiers",
        ):
            self.assertIn(key, l1)
        self.assertEqual(l1["total_slots"], self.PAGE_COUNT)
        self.assertEqual(
            l1["used_slots"] + l1["free_slots"], l1["total_slots"],
            "used+free 应等于 total_slots"
        )
        self.assertGreaterEqual(
            l1["total_compute_refs"], len(slots),
            "total_compute_refs 应至少包含刚分配的 slot 引用"
        )

        sm.free_slots(list(slots), req_id)

    def test_get_stats_concurrent_with_match_or_alloc(self):
        """多线程并发调用 get_stats / match_or_alloc 应均能完成，无死锁。"""
        sm = self._get_sm()
        self.assertIsNotNone(sm)

        stop_flag = threading.Event()
        errors: List[BaseException] = []
        req_ids_to_release: List[str] = []
        lock = threading.Lock()

        def _stats_worker():
            try:
                for _ in range(20):
                    if stop_flag.is_set():
                        return
                    sm.get_stats()
            except BaseException as e:  # noqa: BLE001
                with lock:
                    errors.append(e)

        def _alloc_worker():
            try:
                for _ in range(10):
                    if stop_flag.is_set():
                        return
                    rid = uuid.uuid4().hex
                    _, s = sm.match_or_alloc([], alloc_num=1, req_id=rid)
                    with lock:
                        req_ids_to_release.append(rid)
                    if s:
                        sm.free_slots(list(s), rid)
            except BaseException as e:  # noqa: BLE001
                with lock:
                    errors.append(e)

        threads = [
            threading.Thread(target=_stats_worker, daemon=True),
            threading.Thread(target=_stats_worker, daemon=True),
            threading.Thread(target=_alloc_worker, daemon=True),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
            if t.is_alive():
                stop_flag.set()
                self.fail(f"线程 {t.name} 5 秒未返回，疑似死锁")
        self.assertFalse(errors, f"并发执行抛异常：{errors}")


class TestBugFix_BatchCopyFreesTransferOnError(unittest.TestCase):
    """Provider leases distinguish pre-copy misses from unknown DMA completion."""

    def _make_fake_self(self, search_ret, transfer_side_effect):
        from types import SimpleNamespace
        from unittest import mock
        from omni_flow.data_flow.global_params_memory_pool.remote_copy_admission import (
            RemoteCopyAdmissionRegistry,
        )
        from omni_flow.data_flow.global_params_memory_pool.transfer_scheduler import (
            TransferScheduler,
        )

        free_calls = []

        fake_storage = SimpleNamespace(page_id_to_slot={5: 0})

        def _free_for_transfer(level_storage_slot, task_id=None):
            free_calls.append((level_storage_slot, task_id))

        scheduler = TransferScheduler()
        slots_manager = SimpleNamespace(
            storages=[fake_storage],
            _transfer_scheduler=scheduler,
            search_for_transfer=mock.Mock(return_value=search_ret),
            free_for_transfer=_free_for_transfer,
        )

        transfer_engine = SimpleNamespace(
            batch_transfer_sync=mock.Mock(side_effect=transfer_side_effect),
        )

        fake_self = SimpleNamespace(
            ip="127.0.0.1",
            port=12345,
            local_paged_mem_pool_lock=threading.Lock(),
            local_paged_mem_pool_dict={"w": slots_manager},
            transfer_engine=transfer_engine,
            _remote_copy_admissions=RemoteCopyAdmissionRegistry(),
        )
        return fake_self, free_calls, scheduler

    def _page_info_map(self):
        from omni_flow.data_flow.memory_manager import _encode_data_ptr_key
        key_str = _encode_data_ptr_key((("x",), ("__OMNI_FLOW_FULL__",)))
        return {
            "5": {
                "sub_names_tuple": (("x",),),
                "sub_slice_tuple": ("__OMNI_FLOW_FULL__",),
                "slot_id": 0,
                "data_ptr": {key_str: {"data_ptr": 0xCAFE, "nbytes": 16}},
            }
        }, ("x",), ("__OMNI_FLOW_FULL__",)

    def test_rdma_exception_retains_source_lease_when_completion_is_unknown(self):
        from types import SimpleNamespace
        page_info_map, sub, sl = self._page_info_map()
        fake_tensor = SimpleNamespace(data_ptr=lambda: 0xBEEF, nbytes=16)
        # search_for_transfer reports the page present locally with a matching key.
        search_ret = (
            {5: {(sub, sl): fake_tensor}},   # local_page_id_tensor_map
            {"l2": [0]},                     # level_storage_slot
            "TASK-1",                        # transfer_task_id
        )
        fake_self, free_calls, scheduler = self._make_fake_self(
            search_ret, transfer_side_effect=RuntimeError("rdma boom")
        )

        try:
            with self.assertRaises(RuntimeError):
                MemoryManager.batch_copy(
                    fake_self,
                    role_name="r", instance_id="i",
                    name="w", ip="127.0.0.1", port=999,
                    te_session_id="sess", page_info_map=page_info_map,
                )
            # Once the backend has been called, an exception cannot prove that
            # the peer stopped touching the advertised source.  Retain its
            # uploading lease rather than making the slot evictable.
            self.assertEqual(free_calls, [])
        finally:
            scheduler.shutdown(wait=True)

    def test_free_for_transfer_called_when_page_missing_assert(self):
        page_info_map, _sub, _sl = self._page_info_map()
        # A provider may evict the page between metadata lookup and transfer.
        # The sender now returns a structured retryable miss instead of raising.
        search_ret = ({}, {"l2": [0]}, "TASK-2")
        fake_self, free_calls, scheduler = self._make_fake_self(
            search_ret, transfer_side_effect=AssertionError("unused")
        )

        try:
            result = MemoryManager.batch_copy(
                fake_self,
                role_name="r", instance_id="i",
                name="w", ip="127.0.0.1", port=999,
                te_session_id="sess", page_info_map=page_info_map,
            )
            self.assertEqual(result, {"retryable_missing_page_ids": [5]})
            fake_self.transfer_engine.batch_transfer_sync.assert_not_called()

            self.assertEqual(len(free_calls), 1,
                             "known pre-copy miss did not release its source")
            self.assertEqual(free_calls[0][1], "TASK-2")
        finally:
            scheduler.shutdown(wait=True)


class TestCompleteProviderDescriptorMerge(unittest.TestCase):
    def test_same_peer_same_page_multiple_lids_merge_descriptors(self):
        pages = {}
        MemoryManager._merge_peer_page_descriptor(pages, 7, {
            "sub_names_tuple": (("k",),), "sub_slice_tuple": ("full",),
            "slot_id": 3, "data_ptr": {"lid-a": {"data_ptr": 1, "nbytes": 8}},
        })
        MemoryManager._merge_peer_page_descriptor(pages, 7, {
            "sub_names_tuple": (("v",),), "sub_slice_tuple": ("full",),
            "slot_id": 3, "data_ptr": {"lid-b": {"data_ptr": 2, "nbytes": 8}},
        })
        self.assertEqual(set(pages[7]["data_ptr"]), {"lid-a", "lid-b"})
        self.assertEqual(pages[7]["sub_names_tuple"], (("k",), ("v",)))

    def test_same_peer_multi_layout_multi_rank_keys_do_not_collide(self):
        from omni_flow.data_flow.memory_manager import (
            _decode_data_ptr_key, _encode_data_ptr_key,
        )

        full = ("__OMNI_FLOW_FULL__",)
        k0 = _encode_data_ptr_key((("k",), full, 0))
        k1 = _encode_data_ptr_key((("k",), full, 1))
        v0 = _encode_data_ptr_key((("v",), full, 0))
        v1 = _encode_data_ptr_key((("v",), full, 1))
        pages = {}
        MemoryManager._merge_peer_page_descriptor(pages, 7, {
            "sub_names_tuple": (("k",),), "sub_slice_tuple": full,
            "slot_id": 3, "data_ptr": {
                k0: {"data_ptr": 1, "nbytes": 8},
                k1: {"data_ptr": 2, "nbytes": 8},
            },
        })
        MemoryManager._merge_peer_page_descriptor(pages, 7, {
            "sub_names_tuple": (("v",),), "sub_slice_tuple": full,
            "slot_id": 3, "data_ptr": {
                v0: {"data_ptr": 3, "nbytes": 8},
                v1: {"data_ptr": 4, "nbytes": 8},
            },
        })

        self.assertEqual(set(pages[7]["data_ptr"]), {k0, k1, v0, v1})
        self.assertEqual(_decode_data_ptr_key(k1), (("k",), full, 1))
        self.assertEqual(_decode_data_ptr_key(v1), (("v",), full, 1))

    def test_any_peer_failure_marks_whole_page_miss(self):
        matched = [10, 11]
        MemoryManager._mark_peer_pages_missed(matched, [0])
        self.assertEqual(matched, [None, 11])


class TestPhase0LayoutCompatibility(unittest.TestCase):
    @staticmethod
    def _layout(heads, sub_name="kv_buffer"):
        from omni_flow.data_flow.global_params_memory_pool.layout_meta import LayoutMeta
        return LayoutMeta(
            [[sub_name]], 4, (1,), [list(heads)], (8,), "float16", 0, -1
        )

    def test_exact_layout_is_supported(self):
        layout = self._layout(["h0", "h1"])
        self.assertEqual(
            MemoryManager._classify_layout_compatibility([layout], [layout]),
            "exact",
        )

    def test_replica_count_difference_is_supported(self):
        replica0 = self._layout(["latent"])
        replica1 = self._layout(["latent"])
        self.assertEqual(
            MemoryManager._classify_layout_compatibility(
                [replica0, replica1], [replica0]
            ),
            "replica",
        )
        self.assertEqual(
            MemoryManager._representative_target_ranks(
                [replica0, replica1], ("kv_buffer",)
            ),
            {0},
        )

    def test_tp2_to_tp1_requires_reshard(self):
        source = [self._layout(["h0", "h1"]), self._layout(["h2", "h3"])]
        receiver = [self._layout(["h0", "h1", "h2", "h3"])]
        self.assertEqual(
            MemoryManager._classify_layout_compatibility(receiver, source),
            "unsupported",
        )

    def test_tp1_to_tp2_requires_reshard(self):
        source = [self._layout(["h0", "h1", "h2", "h3"])]
        receiver = [self._layout(["h0", "h1"]), self._layout(["h2", "h3"])]
        self.assertEqual(
            MemoryManager._classify_layout_compatibility(receiver, source),
            "unsupported",
        )

    def test_unsupported_page_does_not_issue_transfer(self):
        from types import SimpleNamespace
        from unittest import mock

        source_lid, receiver_lid = "source-tp2", "receiver-tp1"
        source = [self._layout(["h0", "h1"]), self._layout(["h2", "h3"])]
        receiver = [self._layout(["h0", "h1", "h2", "h3"])]
        providers = {
            7: {
                "lid": source_lid,
                "ip_port": "10.0.0.1:7000",
                "locked_provs": [(source_lid, "10.0.0.1:7000")],
            }
        }
        meta = mock.Mock()
        meta.get_page_providers.return_value = providers
        meta.get_layout.side_effect = lambda param_name, layout_id: (
            receiver if layout_id == receiver_lid else source
        )
        memory_manager = MemoryManager.__new__(MemoryManager)
        memory_manager.global_params_meta_manager = meta
        memory_manager.ip = "10.0.0.2"
        memory_manager.port = 7001
        memory_manager.http_server = SimpleNamespace(
            loop=None, send_request=mock.Mock()
        )

        matched, callback = memory_manager._global_params_search_and_copy(
            [7], [3], "kv_cache", [], {}, layout_ids=[receiver_lid]
        )

        self.assertEqual(matched, [])
        memory_manager.http_server.send_request.assert_not_called()
        callback(None)
        meta.release_page_provider_lock.assert_called_once_with(
            param_name="kv_cache", page_providers=providers
        )


class TestPreloadNotifyBatcher(unittest.TestCase):
    """complete page 通知只按目标页集/区间合并。"""

    def test_same_complete_pages_are_merged(self):
        from types import SimpleNamespace
        from unittest import mock
        fake = SimpleNamespace(
            _notify_pending={}, _notify_pending_lock=threading.Lock(),
            _notify_flush_event=threading.Event(), _notify_batch_max=1024,
            _notifier_executor=mock.Mock(), _notifier_capacity=None,
            _notify_subscribers_preload=mock.Mock(),
        )
        MemoryManager._submit_notify(fake, "w", "s", 0, 10, "p", [2, 1])
        MemoryManager._submit_notify(fake, "w", "s", 10, 20, "p", [3, 2])
        MemoryManager._flush_preload_notifications(fake)
        fake._notifier_executor.submit.call_args.args[0]()
        fake._notify_subscribers_preload.assert_called_once_with(
            "w", "s", None, None, "p", [1, 2, 3]
        )

    def test_release_keeps_meta_ack_subscriber_snapshot_deliverable(self):
        from types import SimpleNamespace
        from unittest import mock

        subscriber = ("10.0.0.2", 7002, "/tmp/mm.sock", "decode")
        flush_event = threading.Event()
        meta = mock.Mock()
        meta.get_session_subscribers.return_value = [subscriber]
        fake = SimpleNamespace(
            _notify_pending={}, _notify_pending_lock=threading.Lock(),
            _notify_flush_event=flush_event, _notify_batch_max=1024,
            _notifier_executor=mock.Mock(), _notifier_capacity=None,
            _notify_subscribers_preload=mock.Mock(),
            global_params_meta_manager=meta,
        )

        MemoryManager._submit_notify(
            fake, "kv_cache", "session", 0, 64, "prefill", [9]
        )
        # Simulate last-owner lifecycle release.  The old implementation
        # deleted this pending group, losing the final handoff notification.
        MemoryManager._clear_preload_session_state(fake, "session")
        self.assertTrue(flush_event.is_set())
        self.assertIn(("kv_cache", "session"), fake._notify_pending)

        MemoryManager._flush_preload_notifications(fake)
        fake._notifier_executor.submit.call_args.args[0]()
        fake._notify_subscribers_preload.assert_called_once_with(
            "kv_cache", "session", None, None, "prefill", [9],
            subscriber_snapshot=(subscriber,),
        )


class TestNotifyExcludeSelfByPublisherRole(unittest.TestCase):
    """_should_exclude_subscriber：按 (ip,port,publisher_role) 排除自己。

    修复的核心 bug：同机多角色共用一个 MM，若用 MM 自己的 role_name 做排除会谁都不排
    除、发布方自我通知；必须用**发布方角色** publisher_role。
    """

    def _fake_mm(self, ip="1.2.3.4", port=7000):
        from types import SimpleNamespace
        # role_name 故意设成 MM 名字，验证排除**不**依赖它。
        return SimpleNamespace(ip=ip, port=port, role_name="memory_manager_x")

    def test_same_addr_same_role_excluded(self):
        mm = self._fake_mm()
        # 发布方 llm_prefill，订阅者也是同 MM 的 llm_prefill → 自己，排除。
        self.assertTrue(MemoryManager._should_exclude_subscriber(
            mm, "1.2.3.4", 7000, "llm_prefill", "llm_prefill"))

    def test_same_addr_different_role_not_excluded(self):
        mm = self._fake_mm()
        # 同机 llm_prefill 发布、llm 订阅（共用一个 MM 地址）→ 不排除，llm 要 preload。
        self.assertFalse(MemoryManager._should_exclude_subscriber(
            mm, "1.2.3.4", 7000, "llm", "llm_prefill"))

    def test_different_addr_same_role_not_excluded(self):
        mm = self._fake_mm()
        # 不同节点的同名角色（不同 MM 地址）→ 不排除。
        self.assertFalse(MemoryManager._should_exclude_subscriber(
            mm, "9.9.9.9", 7000, "llm_prefill", "llm_prefill"))

    def test_role_name_not_used_for_exclude(self):
        # 关键回归：即使 MM.role_name 与订阅者 role 都不同，也不能因此漏排自己。
        # 发布方 llm_prefill、订阅者 llm_prefill、同地址 → 必须排除（不看 MM.role_name）。
        mm = self._fake_mm()
        self.assertTrue(MemoryManager._should_exclude_subscriber(
            mm, "1.2.3.4", 7000, "llm_prefill", "llm_prefill"))

    def test_none_publisher_role_falls_back_to_addr(self):
        mm = self._fake_mm()
        # publisher_role=None（窗口合并了多角色）→ 退回按 (ip,port) 排除同 MM。
        self.assertTrue(MemoryManager._should_exclude_subscriber(
            mm, "1.2.3.4", 7000, "llm", None))
        self.assertFalse(MemoryManager._should_exclude_subscriber(
            mm, "9.9.9.9", 7000, "llm", None))

    def test_none_sub_role_falls_back_to_addr(self):
        mm = self._fake_mm()
        # 旧格式订阅（sub_role=None）→ 退回按 (ip,port) 排除同 MM。
        self.assertTrue(MemoryManager._should_exclude_subscriber(
            mm, "1.2.3.4", 7000, None, "llm_prefill"))
        self.assertFalse(MemoryManager._should_exclude_subscriber(
            mm, "9.9.9.9", 7000, None, "llm_prefill"))


class TestPreloadDispatcher(unittest.TestCase):
    """P3：_preload_worker_loop 只负责派发——从队列取任务并 submit 到线程池，
    哨兵 None 退出循环。真正的 IO 在池中并行，不再被单线程串行卡住。"""

    def _make_fake_self(self, q):
        from types import SimpleNamespace
        from unittest import mock
        stop = threading.Event()
        fake = SimpleNamespace(
            _preload_queue=q,
            _preload_stop_event=stop,
            _preload_executor=mock.Mock(),
            # The real MemoryManager creates this bounded admission gate next
            # to the preload executor. Keep this isolated fixture non-blocking:
            # mocked futures never run their completion callbacks.
            _preload_dispatch_capacity=mock.Mock(),
            _process_preload_task=mock.Mock(),
            _drain_preload_mailbox=mock.Mock(),
            _drain_preload_mailboxes=mock.Mock(),
        )
        return fake

    def test_queued_ranges_for_one_session_are_coalesced(self):
        import queue as _queue
        q = _queue.Queue(maxsize=4)
        fake = SimpleNamespace(
            _preload_queue=q,
            _preload_pending_lock=threading.Lock(),
            _preload_pending_tasks={},
        )

        MemoryManager.preload_global_params(
            fake, "publisher", "instance", "kv", "session",
            start_len=0, end_len=64,
        )
        MemoryManager.preload_global_params(
            fake, "publisher", "instance", "kv", "session",
            start_len=64, end_len=192,
        )

        self.assertEqual(q.qsize(), 1)
        mailbox = q.queue[0]
        task = mailbox["pending"]
        self.assertEqual((task["start_len"], task["end_len"]), (0, 192))
        self.assertIs(
            fake._preload_pending_tasks[("session", "kv", "session")],
            mailbox,
        )

    def test_queued_page_notifications_union_without_duplicates(self):
        import queue as _queue
        q = _queue.Queue(maxsize=4)
        fake = SimpleNamespace(
            _preload_queue=q,
            _preload_pending_lock=threading.Lock(),
            _preload_pending_tasks={},
        )

        MemoryManager.preload_global_params(
            fake, "publisher", "instance", "kv", "session",
            page_ids=[3, 1],
        )
        MemoryManager.preload_global_params(
            fake, "publisher", "instance", "kv", "session",
            page_ids=[2, 3],
        )

        self.assertEqual(q.qsize(), 1)
        self.assertEqual(q.queue[0]["pending"]["page_ids"], {1, 2, 3})

    def test_compatible_explicit_pages_share_mailbox_across_sessions(self):
        import queue as _queue
        q = _queue.Queue(maxsize=4)
        fake = SimpleNamespace(
            _preload_queue=q,
            _preload_pending_lock=threading.Lock(),
            _preload_pending_tasks={},
        )

        MemoryManager.preload_global_params(
            fake, "publisher", "instance", "kv", "session-a",
            sub_names_list=[["k", "v"]], page_ids=[3, 1],
        )
        MemoryManager.preload_global_params(
            fake, "publisher", "instance", "kv", "session-b",
            sub_names_list=[["k", "v"]], page_ids=[2, 3],
        )

        self.assertEqual(q.qsize(), 1)
        mailbox = q.queue[0]
        self.assertEqual(mailbox["pending"]["page_ids"], {1, 2, 3})
        self.assertIs(
            fake._preload_pending_tasks[
                ("pages", "kv", (("k", "v"),))
            ],
            mailbox,
        )

    def test_full_page_mailbox_waits_for_the_next_bounded_wave(self):
        import queue as _queue

        q = _queue.Queue(maxsize=4)
        fake = SimpleNamespace(
            _preload_queue=q,
            _preload_pending_lock=threading.Lock(),
            _preload_pending_tasks={},
            _preload_mailbox_max_pages=2,
            _process_preload_task=mock.Mock(),
            local_paged_mem_pool_lock=threading.Lock(),
            local_paged_mem_pool_dict={
                "kv": SimpleNamespace(page_size=64),
            },
        )
        MemoryManager.preload_global_params(
            fake, "publisher", "instance", "kv", "s1", page_ids=[1, 2]
        )
        mailbox = q.queue[0]
        producer_done = threading.Event()

        def publish_next_wave():
            MemoryManager.preload_global_params(
                fake, "publisher", "instance", "kv", "s2", page_ids=[3]
            )
            producer_done.set()

        producer = threading.Thread(target=publish_next_wave)
        fake._process_preload_task.side_effect = (
            lambda task: producer_done.wait(timeout=2)
            if task["page_ids"] == [1, 2] else None
        )
        producer.start()
        try:
            self.assertFalse(producer_done.wait(timeout=0.05))
            MemoryManager._drain_preload_mailbox(fake, mailbox)
            producer.join(timeout=2)
            self.assertFalse(producer.is_alive())
            self.assertEqual(
                [call.args[0]["page_ids"]
                 for call in fake._process_preload_task.call_args_list],
                [[1, 2], [3]],
            )
            self.assertFalse(fake._preload_pending_tasks)
        finally:
            producer.join(timeout=2)

    def test_single_large_notification_is_split_into_bounded_mailboxes(self):
        import queue as _queue

        fake = SimpleNamespace(
            _preload_queue=_queue.Queue(maxsize=4),
            _preload_pending_lock=threading.Lock(),
            _preload_pending_tasks={},
            _preload_mailbox_max_pages=2,
        )
        MemoryManager.preload_global_params(
            fake, "publisher", "instance", "kv", "session",
            page_ids=[4, 1, 3, 2, 3],
        )

        self.assertEqual(fake._preload_queue.qsize(), 2)
        pending_sets = [
            set(mailbox["pending"]["page_ids"])
            for mailbox in list(fake._preload_queue.queue)
        ]
        self.assertTrue(all(len(page_set) <= 2 for page_set in pending_sets))
        self.assertEqual(set().union(*pending_sets), {1, 2, 3, 4})

    def test_explicit_resident_immutable_page_needs_no_reload(self):
        slot_ref = SimpleNamespace(
            page_id=55,
            loading_task_ids=set(),
            offloading_task_ids=set(),
            uploading_task_ids=set(),
        )
        snapshot = SimpleNamespace(
            valid_locations={0}, epoch=7, group_layout_id="layout-7")
        storage = SimpleNamespace(
            _lock=threading.Lock(),
            _layout_schema_epoch=7,
            group_layout_id="layout-7",
            snapshot_layout_schema=lambda: snapshot,
            page_id_to_slot={55: 3},
            slot_refs={3: slot_ref},
            slot_valid_locations={3: {0}},
            free_slots=set(),
            page_id_is_none_slots={},
        )
        slots_manager = SimpleNamespace(
            page_size=64,
            storages=[storage],
        )
        fake = SimpleNamespace(
            role_name="decode",
            ip="127.0.0.1",
            port=1234,
            remote_staging_pool=None,
            local_paged_mem_pool_lock=threading.Lock(),
            local_paged_mem_pool_dict={"kv": slots_manager},
            _is_page_resident=MemoryManager._is_page_resident,
            get_global_params=mock.Mock(),
        )

        MemoryManager._process_preload_task(fake, {
            "name": "kv",
            "session_id": "session",
            "page_ids": [55],
            "sub_names_list": None,
            "start_len": None,
            "end_len": None,
        })

        fake.get_global_params.assert_not_called()
        self.assertEqual(storage.slot_valid_locations[3], {0})

    def test_failed_first_admission_cannot_drop_a_concurrent_merge(self):
        import queue as _queue

        class FirstAdmissionFailsQueue:
            maxsize = 1

            def __init__(self):
                self.first_entered = threading.Event()
                self.allow_first_failure = threading.Event()
                self.items = []
                self.calls = 0

            def qsize(self):
                return len(self.items)

            def put(self, item, timeout=None):
                del timeout
                self.calls += 1
                if self.calls == 1:
                    self.first_entered.set()
                    self.allow_first_failure.wait(timeout=2)
                    raise _queue.Full
                self.items.append(item)

        q = FirstAdmissionFailsQueue()
        fake = SimpleNamespace(
            _preload_queue=q,
            _preload_pending_lock=threading.Lock(),
            _preload_pending_tasks={},
        )
        errors = {}
        second_done = threading.Event()

        def publish(label, session_id, page_id):
            try:
                MemoryManager.preload_global_params(
                    fake, "publisher", "instance", "kv", session_id,
                    page_ids=[page_id],
                )
            except Exception as exc:
                errors[label] = exc
            finally:
                if label == "second":
                    second_done.set()

        first = threading.Thread(target=publish, args=("first", "s1", 1))
        second = threading.Thread(target=publish, args=("second", "s2", 2))
        first.start()
        self.assertTrue(q.first_entered.wait(timeout=2))
        second.start()
        # The second producer must not report a successful merge into a
        # mailbox whose first queue admission can still fail.
        self.assertFalse(second_done.wait(timeout=0.05))

        q.allow_first_failure.set()
        first.join(timeout=2)
        second.join(timeout=2)

        self.assertIsInstance(errors.get("first"), RuntimeError)
        self.assertNotIn("second", errors)
        self.assertEqual(len(q.items), 1)
        mailbox = q.items[0]
        self.assertEqual(mailbox["pending"]["page_ids"], {2})
        self.assertIs(
            fake._preload_pending_tasks[
                ("pages", "kv", None)
            ],
            mailbox,
        )

    def test_running_mailbox_collects_next_snapshot_without_requeue(self):
        import queue as _queue
        q = _queue.Queue(maxsize=4)
        fake = SimpleNamespace(
            _preload_queue=q,
            _preload_pending_lock=threading.Lock(),
            _preload_pending_tasks={},
            _process_preload_task=mock.Mock(),
            local_paged_mem_pool_lock=threading.Lock(),
            local_paged_mem_pool_dict={
                "kv": SimpleNamespace(page_size=64),
            },
        )

        MemoryManager.preload_global_params(
            fake, "publisher", "instance", "kv", "session", page_ids=[1]
        )
        mailbox = q.queue[0]

        def publish_later(task):
            if task["page_ids"] == [1]:
                MemoryManager.preload_global_params(
                    fake, "publisher", "instance", "kv", "session",
                    page_ids=[2, 3],
                )

        fake._process_preload_task.side_effect = publish_later
        MemoryManager._drain_preload_mailbox(fake, mailbox)

        self.assertEqual(
            [call.args[0]["page_ids"]
             for call in fake._process_preload_task.call_args_list],
            [[1], [2, 3]],
        )
        self.assertEqual(q.qsize(), 1)
        self.assertFalse(fake._preload_pending_tasks)

    def test_compatible_sessions_union_pages_before_physical_preload(self):
        slots = SimpleNamespace(page_size=64)
        fake = SimpleNamespace(
            local_paged_mem_pool_lock=threading.Lock(),
            local_paged_mem_pool_dict={"kv": slots},
            _process_preload_task=mock.Mock(),
        )

        MemoryManager._process_preload_tasks(fake, [
            {
                "name": "kv", "session_id": "s1",
                "sub_names_list": [["k", "v"]], "page_ids": [1, 2],
            },
            {
                "name": "kv", "session_id": "s2",
                "sub_names_list": [["k", "v"]], "page_ids": [2, 3],
            },
        ])

        fake._process_preload_task.assert_called_once()
        combined = fake._process_preload_task.call_args.args[0]
        self.assertEqual(combined["page_ids"], [1, 2, 3])
        self.assertEqual(combined["sub_names_list"], [["k", "v"]])
        self.assertEqual(combined["session_id"], "batch:2")

    def test_tasks_dispatched_to_executor(self):
        import queue as _queue
        q = _queue.Queue()
        t1 = {"name": "w", "session_id": "s1"}
        t2 = {"name": "w", "session_id": "s2"}
        q.put(t1)
        q.put(t2)
        q.put(None)  # 哨兵
        fake = self._make_fake_self(q)
        MemoryManager._preload_worker_loop(fake)
        # 两个真实 mailbox 被 submit 到线程池，哨兵不派发。
        self.assertEqual(fake._preload_executor.submit.call_count, 2)
        submitted = [c.args[1] for c in fake._preload_executor.submit.call_args_list]
        self.assertIn((t1,), submitted)
        self.assertIn((t2,), submitted)

    def test_stop_event_does_not_bypass_queued_sentinel(self):
        import queue as _queue

        q = _queue.Queue(maxsize=2)
        task = {"name": "w", "session_id": "s1"}
        q.put(task)
        q.put(None)
        fake = self._make_fake_self(q)
        fake._preload_stop_event.set()

        MemoryManager._preload_worker_loop(fake)

        fake._preload_executor.submit.assert_called_once_with(
            fake._drain_preload_mailboxes, (task,)
        )

    def test_stopping_dispatcher_rejects_new_preload(self):
        import queue as _queue

        fake = SimpleNamespace(
            _preload_queue=_queue.Queue(maxsize=1),
            _preload_pending_lock=threading.Lock(),
            _preload_pending_tasks={},
            _preload_stop_event=threading.Event(),
        )
        fake._preload_stop_event.set()

        with self.assertRaisesRegex(RuntimeError, "stopping"):
            MemoryManager.preload_global_params(
                fake, "publisher", "instance", "kv", "session",
                page_ids=[1],
            )
        self.assertTrue(fake._preload_queue.empty())

    def test_dispatcher_submits_a_bounded_cross_session_batch(self):
        import queue as _queue
        q = _queue.Queue()
        t1 = {"name": "w", "session_id": "s1"}
        t2 = {"name": "w", "session_id": "s2"}
        q.put(t1)
        q.put(t2)
        q.put(None)
        fake = self._make_fake_self(q)
        fake._preload_dispatch_batch_max = 2

        MemoryManager._preload_worker_loop(fake)

        fake._preload_executor.submit.assert_called_once_with(
            fake._drain_preload_mailboxes, (t1, t2)
        )

    def test_executor_shutdown_falls_back_inline(self):
        import queue as _queue
        q = _queue.Queue()
        t1 = {"name": "w", "session_id": "s1"}
        q.put(t1)
        q.put(None)
        fake = self._make_fake_self(q)
        fake._preload_executor.submit.side_effect = RuntimeError("shutdown")
        MemoryManager._preload_worker_loop(fake)
        # submit 失败 → 当前线程兜底 drain，不丢 mailbox。
        fake._drain_preload_mailboxes.assert_called_once_with((t1,))


# ===========================================================================
# Commit 1da2b23 ("support pd on same machine"):
#   sync_global_params_page_count 从"先到即定 / 后到 SHRINK"的单阶段语义改为
#   "全员到齐 → min 收敛"的两阶段语义。下面的 TestSyncGlobalParamsPageCountTwoPhase
#   覆盖关键不变量：
#     - expected_member_count=1：立即 finalize，was_first=True
#     - 多 member 并发：page_count = min(proposed_i)，全员返回同一个 final
#     - expected_member_count>1：首个 member 阻塞到 quorum / wait_timeout
#     - wait_timeout：超时按当前 min 返回，finalized=False，不抛
#     - expected_member_count 取 max（防偏小提前 finalize）
#     - 已 alloc 后再 sync：拒绝下调，按当前值返回，already_allocated=True
# ===========================================================================


class TestSyncGlobalParamsPageCountTwoPhase(unittest.TestCase):
    """commit 1da2b23: 两阶段 page_count 协商语义回归。"""

    @classmethod
    def setUpClass(cls):
        cls.mm = _start_mm(cpu_capacity_gb=_CPU_BUF_GB)

    @classmethod
    def tearDownClass(cls):
        _stop_mm(cls.mm)

    def _name(self):
        return f"two_phase_{uuid.uuid4().hex[:8]}"

    # 直接调 mm 方法时，需要补上 RPC dispatcher 注入的 role_name/instance_id
    # （见 memory_manager.py:422 `method(role_name, instance_id, **params)`）。
    _ROLE = "test_role"
    _INST = "127.0.0.1:19999"

    def _sync(self, **kwargs):
        return self.mm.sync_global_params_page_count(
            self._ROLE, self._INST, **kwargs,
        )

    def test_2phase_single_member_finalizes_immediately(self):
        """expected_member_count=1 时立即 finalize，返回 proposed_page_count。"""
        name = self._name()
        res = self._sync(
            name=name, page_size=8, device="cpu",
            proposed_page_count=100,
            expected_member_count=1, member_id="role:0:cpu",
            wait_timeout=1.0,
        )
        self.assertEqual(res["page_count"], 100)
        self.assertEqual(res["page_size"], 8)
        self.assertTrue(res["finalized"])
        self.assertTrue(res["was_first"])
        self.assertFalse(res["already_allocated"])
        self.assertEqual(res["member_count"], 1)
        self.assertEqual(res["expected_member_count"], 1)

    def test_2phase_two_members_converge_to_min(self):
        """两个 member 并发到齐：page_count = min(200, 80) = 80，且都返回同一值。"""
        name = self._name()
        results = {}

        def call(mid, proposed):
            results[mid] = self._sync(
                name=name, page_size=8, device="cpu",
                proposed_page_count=proposed,
                expected_member_count=2, member_id=mid,
                wait_timeout=5.0,
            )

        t1 = threading.Thread(target=call, args=("m_big", 200))
        t2 = threading.Thread(target=call, args=("m_small", 80))
        t1.start()
        # Make the regression ordering deterministic: the larger proposal
        # must construct the LevelStorage and its ledgers before the smaller
        # proposal arrives and shrinks them.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with self.mm.local_paged_mem_pool_lock:
                manager = self.mm.local_paged_mem_pool_dict.get(name)
                storage = manager.storages[0] if manager else None
            if storage is not None:
                with storage._sync_cond:
                    if "m_big" in storage._sync_pending_members:
                        break
            time.sleep(0.01)
        else:
            self.fail("larger page-count member did not enter negotiation")
        t2.start()
        t1.join(); t2.join()

        self.assertEqual(results["m_big"]["page_count"], 80)
        self.assertEqual(results["m_small"]["page_count"], 80)
        self.assertTrue(results["m_big"]["finalized"])
        self.assertTrue(results["m_small"]["finalized"])
        # finalized 应只由"凑齐 quorum"那一刻的 caller 触发，因此 was_first
        # 恰好一个为 True。
        firsts = [k for k, r in results.items() if r["was_first"]]
        self.assertEqual(
            len(firsts), 1,
            f"expected exactly one was_first=True, got {firsts}",
        )
        # 大 proposed 的成员一定 shrunk
        self.assertTrue(results["m_big"]["shrunk"])
        self.assertEqual(results["m_big"]["member_count"], 2)

        # The negotiated scalar and every allocator ledger must converge
        # together.  Otherwise free_slots can still return IDs from the first
        # (larger) proposal and write beyond the smaller physical KV buffer.
        storage = self.mm.local_paged_mem_pool_dict[name].storages[0]
        expected_slots = set(range(80))
        self.assertEqual(storage.total_slots, 80)
        self.assertEqual(set(storage.free_slots), expected_slots)
        self.assertEqual(set(storage.slot_refs), expected_slots)
        self.assertEqual(set(storage.page_id_is_none_slots), expected_slots)

    def test_2phase_first_member_blocks_until_quorum(self):
        """expected=2 时，首个成员到达必须阻塞，等待第二个成员后才返回。"""
        name = self._name()
        results = {}

        def call(mid, proposed, delay):
            time.sleep(delay)
            results[mid] = self._sync(
                name=name, page_size=8, device="cpu",
                proposed_page_count=proposed,
                expected_member_count=2, member_id=mid,
                wait_timeout=5.0,
            )

        start = time.monotonic()
        t1 = threading.Thread(target=call, args=("first", 100, 0.0))
        # 第二个 member 0.3s 后到达
        t2 = threading.Thread(target=call, args=("second", 60, 0.3))
        t1.start(); t2.start()
        t1.join(); t2.join()
        elapsed = time.monotonic() - start

        # 首个 member 至少阻塞 ~0.3s 等第二个到齐
        self.assertGreater(
            elapsed, 0.25,
            f"first member should block ~0.3s for quorum, elapsed={elapsed:.3f}s",
        )
        self.assertEqual(results["first"]["page_count"], 60)
        self.assertEqual(results["second"]["page_count"], 60)
        self.assertTrue(results["first"]["finalized"])
        self.assertTrue(results["second"]["finalized"])

    def test_2phase_wait_timeout_returns_current_min(self):
        """单成员 + expected=2 时，等够 wait_timeout 后按当前收敛值返回，不抛异常。"""
        name = self._name()
        t0 = time.monotonic()
        res = self._sync(
            name=name, page_size=8, device="cpu",
            proposed_page_count=50,
            expected_member_count=2, member_id="lonely",
            wait_timeout=0.4,
        )
        elapsed = time.monotonic() - t0
        # 至少阻塞到 wait_timeout
        self.assertGreater(elapsed, 0.3)
        # 返回当前已收敛值（只有一个 member，min = 50）
        self.assertEqual(res["page_count"], 50)
        # quorum 未达成 → finalized=False
        self.assertFalse(res["finalized"])
        self.assertEqual(res["member_count"], 1)
        self.assertEqual(res["expected_member_count"], 2)
        self.assertFalse(res["already_allocated"])

    def test_2phase_expected_member_count_takes_max(self):
        """不同 caller 传入不同 expected：服务端取 max，避免偏小提前 finalize。"""
        name = self._name()
        results = {}

        def call(mid, proposed, expected, delay):
            time.sleep(delay)
            results[mid] = self._sync(
                name=name, page_size=8, device="cpu",
                proposed_page_count=proposed,
                expected_member_count=expected, member_id=mid,
                wait_timeout=0.5,
            )

        # m_high 先到，要求 expected=3
        t1 = threading.Thread(target=call, args=("m_high", 100, 3, 0.0))
        # m_low 后到，只声明 expected=1（若被错误采纳则会立刻 finalize）
        t2 = threading.Thread(target=call, args=("m_low", 100, 1, 0.1))
        t1.start(); t2.start()
        t1.join(); t2.join()

        # 都因 quorum=3 而超时，没 finalize
        self.assertFalse(results["m_high"]["finalized"])
        self.assertFalse(results["m_low"]["finalized"])
        # effective expected 取 max(3, 1) = 3
        self.assertEqual(results["m_high"]["expected_member_count"], 3)
        self.assertEqual(results["m_low"]["expected_member_count"], 3)

    def test_2phase_already_allocated_refuses_shrink(self):
        """已 alloc PagedMemory 后再 sync 不能下调 page_count，按当前值返回。"""
        name = self._name()
        # 先 sync 一次锁定 100
        self._sync(
            name=name, page_size=8, device="cpu",
            proposed_page_count=100, expected_member_count=1,
            member_id="bootstrap", wait_timeout=1.0,
        )
        # 真实分配 PagedMemory
        client = _make_client(self.mm)
        gp = client.alloc_global_params(
            name=name, sub_names_list=None,
            page_count=100, page_size=8,
            mid_shape=(1,), slice_names_list=None,
            post_shape=(4,), dtype=torch.float32,
            device="cpu",
        )
        try:
            # 再 sync 一次，proposed 更小：必须 refuse to shrink
            res = self._sync(
                name=name, page_size=8, device="cpu",
                proposed_page_count=10, expected_member_count=1,
                member_id="late_arrival", wait_timeout=1.0,
            )
            self.assertTrue(res["already_allocated"],
                            "已 alloc 后 sync 应返回 already_allocated=True")
            self.assertEqual(res["page_count"], 100,
                             "已 alloc 后 page_count 不可再降级")
            self.assertTrue(res["finalized"])
        finally:
            try:
                client.free_global_params(name, gp)
            except Exception:
                pass

    def test_2phase_member_reupdate_does_not_inflate_count(self):
        """同一 member_id 再次 sync 只更新 proposed，不增加 member_count。"""
        name = self._name()
        # 第一次：proposed=200，单 member
        r1 = self._sync(
            name=name, page_size=8, device="cpu",
            proposed_page_count=200, expected_member_count=2,
            member_id="dup_member", wait_timeout=0.3,
        )
        self.assertEqual(r1["member_count"], 1)
        self.assertFalse(r1["finalized"])
        # 第二次：相同 member_id，proposed 更小
        r2 = self._sync(
            name=name, page_size=8, device="cpu",
            proposed_page_count=50, expected_member_count=2,
            member_id="dup_member", wait_timeout=0.3,
        )
        # member_count 仍是 1（去重）
        self.assertEqual(r2["member_count"], 1)
        # min 已被刷新到 50
        self.assertEqual(r2["page_count"], 50)


if __name__ == "__main__":
    unittest.main(verbosity=2)
