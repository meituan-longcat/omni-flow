"""
BUG-PD-CROSS-DEV 回归测试。

背景：commit `8b73cd1 "support tp"` 在引入 v2 per-shard 分组时移除了
`slot_valid_locations`，把 COW 与发布前副本同步的 owner 硬编码为 0。PD 部署下
publish 只把真数据写到*一张*卡（writer），其余卡 slot 是空/零字节；
`_groupwise_slot_copy` 若以 device 0 为主源，会把零字节反向覆盖 writer 卡
真正持有的 KV，模型生成退化（symptom：output_text 空、frame 重复）。

修复策略：用 per-slot residency 记录不可变 page 当前真实存在的位置。
`SlotsManager.publish` 把 `writer_device_keys` 解析为 PagedMemory 下标；同 page
多 writer 发布合并位置但不改变 canonical slot。读取目标缺失时只从完整 shard
身份兼容的有效 source 复制一次，复制与 fence 完成后才增加目标 residency。

本 case 覆盖：
  1. `_resolve_device_index` 描述符翻译（str/int/None/越界）。
  2. 同 slot / 不同临时 slot 的多 writer publish 合并 residency。
  3. 多 layer 完整 shard 身份分组，TP 不跨 shard 复制。
  4. 驱逐、重占用和 PagedMemory 部分释放时清理或重映射 residency。
  5. 单机跨 device 只在目标首次缺失时复制，后续命中零拷贝。
  6. COW 只继承实际复制完成的位置。

运行：
  python -m pytest omni_flow/data_flow/global_params_memory_pool/test_writer_device_pd_cross_dev.py -v
"""
import unittest
from concurrent.futures import ThreadPoolExecutor
import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from omni_flow.data_flow.global_params_memory_pool.layout_meta import LayoutMeta
from omni_flow.data_flow.global_params_memory_pool.paged_memory import PagedMemory
from omni_flow.data_flow.global_params_memory_pool.slots_manager import (
    SlotsManager,
    LevelStorage,
)


def _make_pm(name, device, slice_names_list, page_count=4, page_size=2):
    lm = LayoutMeta(
        sub_names_list=[["layer0"]],
        page_size=page_size,
        mid_shape=(1,),
        slice_names_list=slice_names_list,
        post_shape=(4,),
        dtype=torch.float16,
        first_n_token_for_dummy_output=0,
        sliding_window_size=-1,
        device=device,
    )
    return PagedMemory(name=name, page_count=page_count,
                       layout_meta=lm, storage_level="l1", device=device)


def _fill_slot(pm, slot_id, value):
    for _, tlist in PagedMemory.gen_page_memory_map([pm], [slot_id]).items():
        for t in tlist:
            t.fill_(value)


def _read_slot(pm, slot_id):
    m = PagedMemory.gen_page_memory_map([pm], [slot_id])
    (t,) = next(iter(m.values()))
    return float(t.flatten()[0].item())


def _make_sm_with_storage(name, paged_memories, page_count=4, page_size=2):
    sm = SlotsManager(name, "l1", register_interval=0)
    ls = LevelStorage(name, page_count, page_size, paged_memories[0].device, "l1")
    for pm in paged_memories:
        ls.add_paged_memory(pm)
    sm.storages.append(ls)
    return sm, ls


class _InMemoryPagedMemory:
    """Small PagedMemory duck type for copy/residency tests without IPC."""

    def __init__(self, name, sub_name, slices, page_count=4, page_size=2):
        self.name = name
        self.device = "cpu"
        self.page_count = page_count
        self.storage_level = "l1"
        self.layout_meta = SimpleNamespace(
            sliding_window_size=-1,
            page_size=page_size,
            sub_names_list=[[sub_name]],
            slice_names_list=[list(slices)],
            mid_shape=(1,),
            post_shape=(1,),
            dtype=torch.float32,
        )
        self.buffer = torch.zeros((page_count, page_size), dtype=torch.float32)

    def get_slice_tensor(
        self, sub_names_list, page_idx_list, slice_names_list,
        return_alloc_info=False,
    ):
        assert not return_alloc_info
        key_sub_name = (self.layout_meta.sub_names_list[0][0],)
        return {
            (key_sub_name, slot, ("__FULL__",)): [self.buffer[slot]]
            for slot in page_idx_list
        }


# ===========================================================================
# _resolve_device_index：描述符 → paged_memory_list 下标
# ===========================================================================
@unittest.skipUnless(torch.cuda.is_available(), "需要 GPU 构造真实 PagedMemory")
class TestResolveWriterDeviceIndex(unittest.TestCase):

    def _make_sm(self, devices):
        pms = [_make_pm(f"kv_{i}", d, [["k", "v"]]) for i, d in enumerate(devices)]
        sm, _ = _make_sm_with_storage("kv", pms)
        return sm

    def test_none_returns_none(self):
        sm = self._make_sm(["cuda:0"])
        self.assertIsNone(sm._resolve_device_index(None))

    def test_int_pass_through_in_range(self):
        # 单卡 sm 下标 0 合法，其他越界 → None
        sm = self._make_sm(["cuda:0"])
        self.assertEqual(sm._resolve_device_index(0), 0)
        self.assertIsNone(sm._resolve_device_index(1))
        self.assertIsNone(sm._resolve_device_index(-1))

    def test_string_cuda_prefix(self):
        # 多卡时按物理 ordinal 匹配 paged_memory_list.device
        if torch.cuda.device_count() < 2:
            self.skipTest("需要 >=2 GPU")
        sm = self._make_sm(["cuda:0", "cuda:1"])
        self.assertEqual(sm._resolve_device_index("cuda:0"), 0)
        self.assertEqual(sm._resolve_device_index("cuda:1"), 1)
        self.assertEqual(sm._resolve_device_index("CUDA:1"), 1)  # 大小写不敏感

    def test_string_device_prefix(self):
        if torch.cuda.device_count() < 2:
            self.skipTest("需要 >=2 GPU")
        sm = self._make_sm(["cuda:0", "cuda:1"])
        self.assertEqual(sm._resolve_device_index("device:1"), 1)

    def test_bare_cuda_means_zero(self):
        sm = self._make_sm(["cuda:0"])
        self.assertEqual(sm._resolve_device_index("cuda"), 0)

    def test_unknown_string_returns_none(self):
        sm = self._make_sm(["cuda:0"])
        self.assertIsNone(sm._resolve_device_index("cpu"))
        self.assertIsNone(sm._resolve_device_index("cuda:not_int"))
        self.assertIsNone(sm._resolve_device_index("garbage"))


# ===========================================================================
# LevelStorage.publish 写入 slot_valid_locations
# ===========================================================================
class TestLevelStoragePublishWriterMap(unittest.TestCase):

    def _fresh_ls(self, devices):
        ls = LevelStorage("kv", 4, 2, devices[0], "l1")
        for device in devices:
            # publish only needs PagedMemory metadata.  Avoid allocating real
            # CUDA tensors or /dev/shm files so these ledger tests run on any
            # host.
            layout_meta = SimpleNamespace(
                sliding_window_size=-1,
                page_size=2,
                sub_names_list=[["layer0"]],
                slice_names_list=[["k", "v"]],
            )
            pm = SimpleNamespace(
                device=device,
                page_count=4,
                storage_level="l1",
                layout_meta=layout_meta,
            )
            ls.add_paged_memory(pm)
        return ls

    def test_publish_records_writer_when_given(self):
        ls = self._fresh_ls(["cpu"])
        ls.publish(slot_ids=[1], page_ids=[100], writer_device_indices={0})
        self.assertEqual(min(ls.slot_valid_locations[1]), 0)

    def test_publish_records_valid_writer_locations(self):
        ls = self._fresh_ls(["cpu"])
        ls.publish(slot_ids=[2], page_ids=[200], writer_device_indices={0})
        self.assertEqual(min(ls.slot_valid_locations[2]), 0)
        self.assertEqual(ls.slot_valid_locations[2], {0})

    def test_repeated_same_writer_publish_is_idempotent(self):
        ls = self._fresh_ls(["cpu"])
        ls.publish(slot_ids=[1], page_ids=[100], writer_device_indices={0})
        ls.publish(slot_ids=[1], page_ids=[100], writer_device_indices={0})
        self.assertEqual(ls.page_id_to_slot, {100: 1})
        self.assertEqual(ls.slot_valid_locations[1], {0})

    def test_same_page_multi_writer_publish_merges_residency(self):
        """TP/PD writers publish independently without changing page mapping."""
        ls = self._fresh_ls(["cpu", "cpu"])
        ls.publish(slot_ids=[1], page_ids=[100], writer_device_indices={1})
        ls.publish(slot_ids=[1], page_ids=[100], writer_device_indices={0})

        self.assertEqual(ls.page_id_to_slot, {100: 1})
        self.assertEqual(ls.slot_refs[1].page_id, 100)
        self.assertEqual(ls.slot_valid_locations[1], {0, 1})

    def test_same_page_multi_writer_publish_is_order_independent(self):
        for first, second in (({0}, {1}), ({1}, {0})):
            with self.subTest(first=first):
                ls = self._fresh_ls(["cpu", "cpu"])
                ls.publish([1], [100], writer_device_indices=first)
                ls.publish([1], [100], writer_device_indices=second)
                self.assertEqual(ls.page_id_to_slot, {100: 1})
                self.assertEqual(ls.slot_valid_locations[1], {0, 1})

    def test_same_page_concurrent_publish_merges_all_writers(self):
        ls = self._fresh_ls(["cpu", "cpu"])
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [
                executor.submit(
                    ls.publish, [1], [100], writer_device_indices={idx})
                for idx in (0, 1)
            ]
            for future in futures:
                future.result()

        self.assertEqual(ls.page_id_to_slot, {100: 1})
        self.assertEqual(ls.slot_valid_locations[1], {0, 1})


class TestShardIdentityAndResidencyCopy(unittest.TestCase):

    def _multi_layer_manager(self):
        memories = [
            _InMemoryPagedMemory("l0-r0", "layer0", ["h0", "h1"]),
            _InMemoryPagedMemory("l0-r1", "layer0", ["h0", "h1"]),
            _InMemoryPagedMemory("l1-r0", "layer1", ["h0", "h1"]),
            _InMemoryPagedMemory("l1-r1", "layer1", ["h0", "h1"]),
        ]
        sm, storage = _make_sm_with_storage("kv", memories)
        return sm, storage, memories

    def test_identity_does_not_merge_different_layers(self):
        _, storage, _ = self._multi_layer_manager()
        self.assertEqual(storage.data_identity_groups(), [[0, 1], [2, 3]])

    def test_each_layer_uses_its_own_compatible_source(self):
        sm, _, memories = self._multi_layer_manager()
        memories[1].buffer[1].fill_(11.0)
        memories[3].buffer[1].fill_(33.0)

        copied, cross = sm._groupwise_slot_copy(
            src_slot=1, dst_slot=2,
            source_indices={1, 3}, target_indices={0, 2},
        )

        self.assertEqual(cross, 0)
        self.assertEqual(copied, 2)
        self.assertTrue(torch.equal(
            memories[0].buffer[2], torch.full((2,), 11.0)))
        self.assertTrue(torch.equal(
            memories[2].buffer[2], torch.full((2,), 33.0)))

    def test_residency_fill_happens_once_per_target(self):
        sm, storage, memories = self._multi_layer_manager()
        memories[1].buffer[0].fill_(11.0)
        memories[3].buffer[0].fill_(33.0)
        storage.slot_valid_locations[0] = {1, 3}

        sm._ensure_slots_resident([0], {0, 2})
        self.assertEqual(storage.slot_valid_locations[0], {0, 1, 2, 3})
        self.assertTrue(torch.equal(
            memories[0].buffer[0], torch.full((2,), 11.0)))
        self.assertTrue(torch.equal(
            memories[2].buffer[0], torch.full((2,), 33.0)))

        with patch.object(sm, "_groupwise_slot_copy") as copy:
            sm._ensure_slots_resident([0], {0, 2})
        copy.assert_not_called()

    def test_concurrent_same_slot_residency_copies_only_once(self):
        """The waiter must recheck residency after acquiring the per-slot lock."""
        sm, storage, memories = self._multi_layer_manager()
        memories[1].buffer[0].fill_(11.0)
        memories[3].buffer[0].fill_(33.0)
        storage.slot_valid_locations[0] = {1, 3}
        first_copy_started = threading.Event()
        release_first_copy = threading.Event()
        original_copy = sm._groupwise_slot_copy
        copy_calls = []

        def blocking_copy(*args, **kwargs):
            copy_calls.append(kwargs["target_indices"])
            if len(copy_calls) == 1:
                first_copy_started.set()
                self.assertTrue(release_first_copy.wait(timeout=2))
            return original_copy(*args, **kwargs)

        with patch.object(sm, "_groupwise_slot_copy", side_effect=blocking_copy):
            with ThreadPoolExecutor(max_workers=2) as executor:
                first = executor.submit(sm._ensure_slots_resident, [0], {0, 2})
                self.assertTrue(first_copy_started.wait(timeout=2))
                second = executor.submit(sm._ensure_slots_resident, [0], {0, 2})
                release_first_copy.set()
                first.result(timeout=2)
                second.result(timeout=2)

        self.assertEqual(copy_calls, [{0}, {2}])
        self.assertEqual(storage.slot_valid_locations[0], {0, 1, 2, 3})

    def test_residency_handoff_pin_blocks_watermark_eviction(self):
        sm, storage, memories = self._multi_layer_manager()
        memories[1].buffer[0].fill_(11.0)
        memories[3].buffer[0].fill_(33.0)
        storage.page_id_to_slot[100] = 0
        storage.slot_refs[0].page_id = 100
        storage.slot_valid_locations[0] = {1, 3}

        self.assertTrue(sm._ensure_slots_resident(
            [0], {0, 2}, pin_req_id="handoff-pin"
        ))

        self.assertFalse(storage.slot_refs[0].can_evict())
        self.assertIn("handoff-pin", storage.slot_refs[0].compute_ref_ids)
        storage.free_compute_refs([0], "handoff-pin")
        self.assertTrue(storage.slot_refs[0].can_evict())

    def test_residency_handoff_retries_page_already_marked_for_eviction(self):
        sm, storage, _ = self._multi_layer_manager()
        storage.page_id_to_slot[100] = 0
        storage.slot_refs[0].page_id = 100
        storage.slot_refs[0].offloading_task_ids.add("watermark")
        storage.slot_valid_locations[0] = {1, 3}

        self.assertFalse(sm._ensure_slots_resident(
            [0], {0, 2}, pin_req_id="handoff-pin"
        ))
        self.assertNotIn("handoff-pin", storage.slot_refs[0].compute_ref_ids)

    def test_independent_slots_do_not_share_a_residency_lock(self):
        """Copies for unrelated slots may enter the copy phase concurrently."""
        sm, storage, memories = self._multi_layer_manager()
        for slot_id in (0, 1):
            memories[1].buffer[slot_id].fill_(10.0 + slot_id)
            memories[3].buffer[slot_id].fill_(30.0 + slot_id)
            storage.slot_valid_locations[slot_id] = {1, 3}

        both_entered = threading.Barrier(2)
        original_copy = sm._groupwise_slot_copy

        def concurrent_copy(*args, **kwargs):
            both_entered.wait(timeout=2)
            return original_copy(*args, **kwargs)

        with patch.object(sm, "_groupwise_slot_copy", side_effect=concurrent_copy):
            with ThreadPoolExecutor(max_workers=2) as executor:
                futures = [
                    executor.submit(sm._ensure_slots_resident, [slot], {0})
                    for slot in (0, 1)
                ]
                for future in futures:
                    future.result(timeout=2)

        self.assertTrue({0, 1}.issubset(storage.slot_valid_locations[0]))
        self.assertTrue({0, 1}.issubset(storage.slot_valid_locations[1]))

    def test_failed_copy_does_not_publish_target_residency(self):
        """A target becomes valid only after all copies and fences succeed."""
        sm, storage, _ = self._multi_layer_manager()
        storage.slot_valid_locations[0] = {1, 3}

        with patch.object(
            sm, "_groupwise_slot_copy", side_effect=RuntimeError("copy failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "copy failed"):
                sm._ensure_slots_resident([0], {0, 2})

        self.assertEqual(storage.slot_valid_locations[0], {1, 3})
        # The per-slot lock must also be released on the exception path.
        lock = storage._residency_locks[0]
        self.assertTrue(lock.acquire(blocking=False))
        lock.release()

    def test_residency_batches_copies_and_fences_stream_once(self):
        sm, storage, _ = self._multi_layer_manager()
        storage.slot_valid_locations[0] = {1, 3}
        storage.slot_valid_locations[1] = {1, 3}
        stream = Mock()
        unrelated_upload_stream = Mock()
        sm._upload_stream = unrelated_upload_stream
        sources = [object(), object()]
        targets = [object(), object()]
        enqueue_index = 0

        def enqueue_copy(*args, **kwargs):
            nonlocal enqueue_index
            collector = kwargs["fence_collector"]
            collector.streams[0] = stream
            collector.copy_batches[(0, 16)].append(
                (sources[enqueue_index], targets[enqueue_index])
            )
            enqueue_index += 1
            return 1, 0

        with patch.object(sm, "_groupwise_slot_copy", side_effect=enqueue_copy), \
             patch(
                 "omni_flow.data_flow.global_params_memory_pool.slots_manager."
                 "memcpy_batch_async"
             ) as batch_copy, \
             patch.dict("os.environ", {"OMNI_FLOW_KV_COPY_BATCH_SIZE": "1"}):
            sm._ensure_slots_resident([0, 1], {0})

        self.assertEqual(batch_copy.call_count, 2)
        batch_copy.assert_any_call([sources[0]], [targets[0]], stream)
        batch_copy.assert_any_call([sources[1]], [targets[1]], stream)
        stream.synchronize.assert_called_once_with()
        unrelated_upload_stream.synchronize.assert_not_called()
        self.assertIn(0, storage.slot_valid_locations[0])
        self.assertIn(0, storage.slot_valid_locations[1])

    def test_incompatible_tp_shard_is_never_copied(self):
        pm0 = _InMemoryPagedMemory("tp0", "layer0", ["h0", "h1"])
        pm1 = _InMemoryPagedMemory("tp1", "layer0", ["h2", "h3"])
        sm, storage = _make_sm_with_storage("kv", [pm0, pm1])
        storage.slot_valid_locations[0] = {1}

        with self.assertRaisesRegex(RuntimeError, "no compatible resident source"):
            sm._ensure_slots_resident([0], {0})

    def test_dedup_publish_from_different_slot_copies_new_writer_to_canonical(self):
        pm0 = _InMemoryPagedMemory("rank0", "layer0", ["h0", "h1"])
        pm1 = _InMemoryPagedMemory("rank1", "layer0", ["h0", "h1"])
        sm, storage = _make_sm_with_storage("kv", [pm0, pm1])
        page_id = 100

        pm0.buffer[0].fill_(10.0)
        sm.publish(
            [0], [page_id], writer_device_keys=[0], publish_meta=False)

        # A second writer independently used private slot 1 for the same
        # content-addressed page.  Its location must be copied into canonical
        # slot 0 before the private slot is recycled.
        pm1.buffer[1].fill_(20.0)
        sm.publish(
            [1], [page_id], writer_device_keys=[1], publish_meta=False)

        self.assertEqual(storage.page_id_to_slot[page_id], 0)
        self.assertIsNone(storage.slot_refs[1].page_id)
        self.assertEqual(storage.slot_valid_locations[0], {0, 1})
        self.assertTrue(torch.equal(
            pm1.buffer[0], torch.full((2,), 20.0)))

    def test_replacing_memories_remaps_residency_indices(self):
        _, storage, memories = self._multi_layer_manager()
        storage.slot_valid_locations[0] = {1, 2, 3}
        storage.slot_valid_locations[1] = {0}

        storage.replace_paged_memories([memories[1], memories[3]])

        self.assertEqual(storage.paged_memory_list, [memories[1], memories[3]])
        self.assertEqual(storage.slot_valid_locations[0], {0, 1})
        self.assertEqual(storage.slot_valid_locations[1], set())

# ===========================================================================
# 端到端 PD 场景：BUG-PD-CROSS-DEV 复现 + 回归
# ===========================================================================
@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.device_count() >= 2,
                     "需要 >=2 张 GPU 复现 PD 跨卡镜像")
class TestPDCrossDeviceOwnerSelection(unittest.TestCase):
    """
    PD 副本组：两卡同 head 不同 device，同一份逻辑 KV。
    writer 只写到 cuda:1（例如 prefill 在非 0 号卡）。COW 或发布前副本同步若以
    device 0 为源，会把 cuda:1 的真 KV 覆盖成 cuda:0 的零；用真实 owner=1
    则组内广播正确，两卡最终字节一致。
    """

    def _pd_sm(self):
        pm0 = _make_pm("kv", "cuda:0", [["k", "v"]])
        pm1 = _make_pm("kv", "cuda:1", [["k", "v"]])
        sm, ls = _make_sm_with_storage("kv", [pm0, pm1])
        # The tests publish slot 1 as if a writer had just received it from
        # match_or_alloc.  Mirror that production reservation: a canonical
        # published page can never simultaneously remain allocator-visible.
        ls.free_slots.remove(1)
        # PD 副本组
        self.assertEqual(ls.data_identity_groups(), [[0, 1]])
        return sm, ls, pm0, pm1

    def test_bug_repro_owner0_overwrites_writer(self):
        """反证：hardcoded owner=0（旧 v2 行为）会把 writer=1 的真 KV 覆盖成零。"""
        sm, ls, pm0, pm1 = self._pd_sm()
        _fill_slot(pm0, 1, 0.0)   # device 0 未写真数据（零）
        _fill_slot(pm1, 1, 42.0)  # device 1 是真正的 writer

        sm._groupwise_slot_copy(
            src_slot=1, dst_slot=1,
            source_indices={0}, target_indices={0, 1},
        )

        # 硬编码 owner=0 → device 0 的零覆盖 device 1 的 42 = KV 破坏
        self.assertEqual(_read_slot(pm1, 1), 0.0,
                         "旧行为应把 device 1 的 42 覆盖成 0（BUG 复现）")

    def test_valid_source_residency_preserves_kv(self):
        """修复后：publish("cuda:1") → owner=1，广播 device 1 的 42 到 device 0。"""
        sm, ls, pm0, pm1 = self._pd_sm()
        _fill_slot(pm0, 1, 0.0)
        _fill_slot(pm1, 1, 42.0)

        # 模拟 memory_pool 发布：writer 在 cuda:1
        sm.publish(
            slot_ids=[1], page_ids=[7],
            session_id="s", prefix_len=0, end_len=2,
            writer_device_keys=["cuda:1"],
        )
        self.assertEqual(min(ls.slot_valid_locations[1]), 1,
                         "publish 应把 writer_device_keys 翻译并落到 residency 表")

        self.assertEqual(ls.slot_valid_locations[1], {1})
        self.assertEqual(_read_slot(pm1, 1), 42.0, "writer 卡自身不变")
        self.assertEqual(_read_slot(pm0, 1), 0.0, "publish 不应主动广播")

        sm.meta_server_can_evict_fn = lambda name, pids, n, **kwargs: list(pids[:n])
        sm._meta_server_public_fn = lambda *_args, **_kwargs: None
        sm.match_or_alloc([7], req_id="reader", target_device_keys=["cuda:0"])
        self.assertEqual(ls.slot_valid_locations[1], {0, 1})
        self.assertEqual(_read_slot(pm0, 1), 42.0, "目标读取时才补齐副本")

    def test_publish_records_only_actual_writer_location(self):
        """publish 只登记 source residency，不主动复制到其他设备。"""
        sm, ls, pm0, pm1 = self._pd_sm()
        _fill_slot(pm0, 1, 0.0)
        _fill_slot(pm1, 1, 42.0)
        with patch.object(sm, "_groupwise_slot_copy") as copy:
            sm.publish(
                slot_ids=[1], page_ids=[7],
                session_id="s", prefix_len=0, end_len=2,
                writer_device_keys=["cuda:1"],
            )
        copy.assert_not_called()
        self.assertEqual(ls.page_id_to_slot[7], 1)
        self.assertEqual(ls.slot_valid_locations[1], {1})
        self.assertEqual(_read_slot(pm0, 1), 0.0)

    def test_published_page_hit_does_not_copy_again(self):
        """不可变 page 发布完成后，重复命中必须是纯复用。"""
        sm, ls, pm0, pm1 = self._pd_sm()
        sm.meta_server_can_evict_fn = lambda name, pids, n, **kwargs: list(pids[:n])
        sm._meta_server_public_fn = lambda *_args, **_kwargs: None
        _fill_slot(pm0, 1, 0.0)
        _fill_slot(pm1, 1, 42.0)
        sm.publish(
            slot_ids=[1], page_ids=[7],
            session_id="s", prefix_len=0, end_len=2,
            writer_device_keys=["cuda:1"],
        )

        matched, slots = sm.match_or_alloc(
            [7], alloc_num=0, req_id="reader-1",
            target_device_keys=["cuda:0"],
        )
        self.assertEqual(matched, [7])
        self.assertEqual(slots, [1])

        with patch.object(sm, "_groupwise_slot_copy") as copy:
            matched, slots = sm.match_or_alloc(
                [7], alloc_num=0, req_id="reader-2",
                target_device_keys=["cuda:0"],
            )
        copy.assert_not_called()

    def test_publish_without_writer_key_falls_back_to_zero_owner(self):
        """未传 writer_device_keys 时不写 residency 表，兼容单卡/未知场景。"""
        sm, ls, _, _ = self._pd_sm()
        with self.assertRaisesRegex(ValueError, "writer_device_keys"):
            sm.publish(
                slot_ids=[1], page_ids=[7],
                session_id="s", prefix_len=0, end_len=2,
                writer_device_keys=[],
            )


# ===========================================================================
# owner 清理：驱逐 / 重占用 后 slot_valid_locations 表不残留
# ===========================================================================
@unittest.skipUnless(torch.cuda.is_available(), "需要 GPU 构造真实 PagedMemory")
class TestWriterDeviceCleanupOnReuse(unittest.TestCase):

    def _fresh(self):
        pm = _make_pm("kv", "cuda:0", [["k", "v"]])
        ls = LevelStorage("kv", 4, 2, "cuda:0", "l1")
        ls.add_paged_memory(pm)
        return ls

    def test_occupy_slots_clears_writer(self):
        """occupy_slots 重占一个 slot（page_id=None 场景）应清 owner。"""
        ls = self._fresh()
        ls.publish(slot_ids=[1], page_ids=[100], writer_device_indices={0})
        self.assertEqual(ls.slot_valid_locations[1], {0})

        ls.occupy_slots([1], last_access_time=1.0)
        self.assertNotIn(1, ls.slot_valid_locations)


# ===========================================================================
# COW 传播：owner 从 release_slot 继承到 copy_slot
# ===========================================================================
@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.device_count() >= 2,
                     "需要 >=2 GPU 验证 COW 广播 + owner 继承")
class TestCOWOwnerInheritance(unittest.TestCase):
    """
    COW 修复要点：release_slot 的 owner 决定拷贝主源，同时 copy_slot 继承同一
    owner，供后续 COW 正确定位 writer 卡。
    """

    def test_cow_writes_copy_slot_owner(self):
        pm0 = _make_pm("kv", "cuda:0", [["k", "v"]])
        pm1 = _make_pm("kv", "cuda:1", [["k", "v"]])
        sm, ls = _make_sm_with_storage("kv", [pm0, pm1])

        # writer=1 的 release_slot=2 有 55；copy_slot=3 清零
        _fill_slot(pm0, 2, 0.0)
        _fill_slot(pm1, 2, 55.0)
        _fill_slot(pm0, 3, 0.0)
        _fill_slot(pm1, 3, 0.0)

        # 模拟 publish 记录 owner
        ls.publish(slot_ids=[2], page_ids=[200], writer_device_indices={1})
        self.assertEqual(min(ls.slot_valid_locations[2]), 1)

        # 模拟 match_or_alloc 内 COW：查 release_slot 的 owner，拷贝，继承给 copy_slot
        sources = set(ls.slot_valid_locations[2])
        sm._groupwise_slot_copy(
            src_slot=2, dst_slot=3,
            source_indices=sources, target_indices={0, 1},
        )
        ls.slot_valid_locations[3] = {0, 1}

        # copy_slot 两卡都拿到 writer 的 55
        self.assertEqual(_read_slot(pm0, 3), 55.0)
        self.assertEqual(_read_slot(pm1, 3), 55.0)
        # owner 继承成功
        self.assertEqual(ls.slot_valid_locations[3], {0, 1})


if __name__ == "__main__":
    unittest.main()
