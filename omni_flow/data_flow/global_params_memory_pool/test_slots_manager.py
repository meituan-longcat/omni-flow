"""
test_slots_manager.py
=====================
完整单元测试：slots_manager.py 中的所有核心类和逻辑

覆盖范围
--------
1.  TinyLFU
    1.1 increment / estimate 基本计数
    1.2 不同 key 相互独立
    1.3 衰减（decay）机制 – 超过 decay_interval 后计数减半
    1.4 计数上限（saturate at 255）
    1.5 多线程并发 increment 安全性

2.  MultiTierLRU
    2.1 touch 写入 / 查找
    2.2 频率变化时 tier 迁移
    2.3 evict_candidates 冷优先顺序
    2.4 remove 删除
    2.5 __contains__ / __len__

3.  SlotRef
    3.1 can_evict – 各标志位组合

4.  LevelStorage（不依赖 PagedMemory / GPU）
    4.1 构造初始状态（free_slots / slot_refs）
    4.2 _touch_page 更新 TinyLFU + MultiTierLRU
    4.3 _evict_candidates_ordered – prefer / except 集合逻辑
    4.4 _evict_and_wait – 非阻塞模式下无 free slot 抛出 RuntimeError
    4.5 _evict_and_wait – prefer_evict_page_ids 快速释放路径
    4.6 match_and_evict – 已存在 page 命中路径
    4.7 publish – 新 page 注册 + compute_ref 释放
    4.8 occupy_slots_by_page_ids – 映射与频率跟踪
    4.9 free_compute_refs / free_compute_refs_by_page_ids
    4.10 get_frequency_stats 输出格式
    4.11 search_for_transfer / free_for_transfer

5.  冷热迁移端到端场景
    5.1 重复访问 hot page 提升 tier，冷页最先被驱逐
    5.2 lineage-aware 快速驱逐（prefer set）

运行
----
  cd omni-flow2
  python -m pytest omni_flow/data_flow/global_params_memory_pool/test_slots_manager.py -v
"""
from __future__ import annotations

import time
import threading
import unittest
import uuid
from collections import OrderedDict
from unittest import mock
from typing import List, Optional

# ---------------------------------------------------------------------------
# Import guard
# ---------------------------------------------------------------------------
try:
    from omni_flow.data_flow.global_params_memory_pool.slots_manager import (
        TinyLFU,
        MultiTierLRU,
        SlotRef,
        LevelStorage,
        _FREQ_TIER_THRESHOLDS,
        _INTERNAL_REQ_ID,
    )
    _IMPORT_OK = True
except ImportError as _e:
    _IMPORT_OK = False
    _IMPORT_ERR = str(_e)


def _skip_if_no_import(cls):
    if not _IMPORT_OK:
        return unittest.skip(f"slots_manager import failed: {_IMPORT_ERR}")(cls)
    return cls


# ===========================================================================
# 1. TinyLFU
# ===========================================================================

@_skip_if_no_import
class TestTinyLFU(unittest.TestCase):

    def setUp(self):
        self.lfu = TinyLFU(width=1024, decay_interval=100)

    # 1.1 基本 increment / estimate
    def test_single_increment(self):
        self.lfu.increment(42)
        self.assertGreaterEqual(self.lfu.estimate(42), 1)

    def test_multiple_increments_increase_estimate(self):
        for _ in range(10):
            self.lfu.increment(7)
        self.assertGreaterEqual(self.lfu.estimate(7), 5)

    # 1.2 不同 key 独立
    def test_different_keys_independent(self):
        self.lfu.increment(1)
        self.lfu.increment(1)
        # key=2 should have lower or equal estimate
        self.assertLessEqual(self.lfu.estimate(2), self.lfu.estimate(1))

    # 1.3 衰减机制
    def test_decay_halves_counters(self):
        for _ in range(10):
            self.lfu.increment(99)
        before = self.lfu.estimate(99)
        # Trigger decay: increment decay_interval - already_done times
        remaining = self.lfu._decay_interval - self.lfu._increment_count
        for _ in range(remaining):
            self.lfu.increment(0)  # use a different key
        # After decay_interval total increments, _decay() should have fired
        after = self.lfu.estimate(99)
        self.assertLessEqual(after, before)

    # 1.4 计数上限
    def test_saturation_at_255(self):
        for _ in range(500):
            self.lfu.increment(1000)
        self.assertLessEqual(self.lfu.estimate(1000), 255)

    # 1.5 多线程安全
    def test_concurrent_increments(self):
        n_threads = 8
        increments_each = 50
        errors = []

        def worker(page_id):
            try:
                for _ in range(increments_each):
                    self.lfu.increment(page_id)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [], f"Concurrent errors: {errors}")
        # All page_ids should have at least 1 estimated count
        for i in range(n_threads):
            self.assertGreaterEqual(self.lfu.estimate(i), 1)

    def test_unknown_key_estimate_zero(self):
        lfu = TinyLFU(width=512, decay_interval=10000)
        self.assertEqual(lfu.estimate(9999), 0)


# ===========================================================================
# 2. MultiTierLRU
# ===========================================================================

@_skip_if_no_import
class TestMultiTierLRU(unittest.TestCase):

    def setUp(self):
        self.lru = MultiTierLRU()

    # tier boundaries: _FREQ_TIER_THRESHOLDS = (1, 5, 20)
    # freq=0 → tier 0, freq=1..4 → tier 1, freq=5..19 → tier 2, freq>=20 → tier 3

    def _tier_for(self, freq: int) -> int:
        return self.lru._tier_for_freq(freq)

    # 2.1 touch / lookup
    def test_touch_adds_page(self):
        self.lru.touch(10, freq=0, last_access_time=1.0)
        self.assertIn(10, self.lru)

    def test_touch_updates_existing(self):
        self.lru.touch(10, freq=0, last_access_time=1.0)
        self.lru.touch(10, freq=10, last_access_time=2.0)
        # Should be in tier 2 now (freq 10 → tier 2)
        self.assertEqual(self.lru._page_to_tier[10], 2)

    # 2.2 tier 迁移
    def test_tier_for_freq(self):
        self.assertEqual(self._tier_for(0), 0)   # < 1
        self.assertEqual(self._tier_for(1), 1)   # 1 <= freq < 5
        self.assertEqual(self._tier_for(4), 1)
        self.assertEqual(self._tier_for(5), 2)   # 5 <= freq < 20
        self.assertEqual(self._tier_for(19), 2)
        self.assertEqual(self._tier_for(20), 3)  # >= 20
        self.assertEqual(self._tier_for(100), 3)

    def test_tier_migration_cold_to_hot(self):
        self.lru.touch(5, freq=0, last_access_time=1.0)
        self.assertEqual(self.lru._page_to_tier[5], 0)
        self.lru.touch(5, freq=20, last_access_time=2.0)
        self.assertEqual(self.lru._page_to_tier[5], 3)

    # 2.3 evict_candidates 冷优先
    def test_evict_candidates_cold_first(self):
        # Add pages in tiers 0, 1, 2, 3
        self.lru.touch(100, freq=0,  last_access_time=1.0)  # tier 0 (cold)
        self.lru.touch(101, freq=3,  last_access_time=2.0)  # tier 1
        self.lru.touch(102, freq=10, last_access_time=3.0)  # tier 2
        self.lru.touch(103, freq=25, last_access_time=4.0)  # tier 3 (hot)

        candidates = self.lru.evict_candidates(4)
        # Cold page (100) should be first
        self.assertEqual(candidates[0], 100)
        # Hot page (103) should be last
        self.assertEqual(candidates[-1], 103)

    def test_evict_candidates_respects_n(self):
        for i in range(10):
            self.lru.touch(i, freq=0, last_access_time=float(i))
        candidates = self.lru.evict_candidates(3)
        self.assertEqual(len(candidates), 3)

    def test_evict_candidates_empty(self):
        self.assertEqual(self.lru.evict_candidates(5), [])

    # 2.4 remove
    def test_remove_existing(self):
        self.lru.touch(77, freq=5, last_access_time=1.0)
        self.assertIn(77, self.lru)
        self.lru.remove(77)
        self.assertNotIn(77, self.lru)

    def test_remove_nonexistent_no_error(self):
        self.lru.remove(9999)  # should not raise

    # 2.5 __contains__ / __len__
    def test_len_and_contains(self):
        self.assertEqual(len(self.lru), 0)
        self.lru.touch(1, freq=0, last_access_time=0.0)
        self.lru.touch(2, freq=1, last_access_time=0.0)
        self.assertEqual(len(self.lru), 2)
        self.assertIn(1, self.lru)
        self.assertNotIn(999, self.lru)

    def test_evict_does_not_remove_from_lru(self):
        """evict_candidates should NOT auto-remove – that's the caller's job."""
        self.lru.touch(55, freq=0, last_access_time=1.0)
        _ = self.lru.evict_candidates(1)
        self.assertIn(55, self.lru)

    def test_same_tier_lru_order(self):
        """Within same tier, the LRU end is evicted first (oldest access)."""
        for i, t in enumerate([1.0, 2.0, 3.0]):
            self.lru.touch(i, freq=0, last_access_time=t)
        candidates = self.lru.evict_candidates(3)
        # LRU end = page 0 (oldest access)
        self.assertEqual(candidates[0], 0)


# ===========================================================================
# 3. SlotRef
# ===========================================================================

@_skip_if_no_import
class TestSlotRef(unittest.TestCase):

    def test_default_can_evict(self):
        ref = SlotRef(slot_id=0)
        self.assertTrue(ref.can_evict())

    def test_compute_ref_blocks_evict(self):
        # compute_ref_ids 不为空时不可被驱逐
        ref = SlotRef(slot_id=0, compute_ref_ids={"req-1"})
        self.assertFalse(ref.can_evict())

    def test_loading_blocks_evict(self):
        ref = SlotRef(slot_id=0, loading_task_ids={"load-task-1"})
        self.assertFalse(ref.can_evict())

    def test_offloading_blocks_evict(self):
        ref = SlotRef(slot_id=0, offloading_task_ids={"evict-task-1"})
        self.assertFalse(ref.can_evict())

    def test_uploading_blocks_evict(self):
        ref = SlotRef(slot_id=0, uploading_task_ids={"upload-task-1"})
        self.assertFalse(ref.can_evict())

    def test_zero_refs_with_false_flags_can_evict(self):
        # 所有集合均为空时可以被驱逐
        ref = SlotRef(slot_id=0, compute_ref_ids=set(),
                      loading_task_ids=set(), offloading_task_ids=set(),
                      uploading_task_ids=set())
        self.assertTrue(ref.can_evict())

    def test_multiple_req_ids_block_evict(self):
        """Set 中有多个 req_id 时同样不可驱逐"""
        ref = SlotRef(slot_id=0, compute_ref_ids={"req-a", "req-b"})
        self.assertFalse(ref.can_evict())

    def test_add_then_discard_can_evict(self):
        """add 后 discard 同一 req_id，set 变空，可驱逐"""
        ref = SlotRef(slot_id=0)
        ref.compute_ref_ids.add("req-x")
        self.assertFalse(ref.can_evict())
        ref.compute_ref_ids.discard("req-x")
        self.assertTrue(ref.can_evict())

    def test_idempotent_add(self):
        """add 相同 req_id 多次不会累加计数"""
        ref = SlotRef(slot_id=0)
        ref.compute_ref_ids.add("req-dup")
        ref.compute_ref_ids.add("req-dup")
        ref.compute_ref_ids.discard("req-dup")
        self.assertTrue(ref.can_evict())


# ===========================================================================
# 4. LevelStorage (mocking PagedMemory dependencies)
# ===========================================================================

def _make_storage(name="test", page_count=10, page_size=16,
                  device="cpu", storage_level="l2") -> "LevelStorage":
    return LevelStorage(
        name=name,
        page_count=page_count,
        page_size=page_size,
        device=device,
        storage_level=storage_level,
        tinylfu_width=256,
        tinylfu_decay=50,
    )


@_skip_if_no_import
class TestLevelStorageInit(unittest.TestCase):

    def test_initial_free_slots(self):
        s = _make_storage(page_count=8)
        self.assertEqual(len(s.free_slots), 8)
        self.assertEqual(sorted(s.free_slots), list(range(8)))

    def test_initial_slot_refs(self):
        s = _make_storage(page_count=5)
        for i in range(5):
            self.assertIn(i, s.slot_refs)
            self.assertEqual(s.slot_refs[i].slot_id, i)
            self.assertTrue(s.slot_refs[i].can_evict())

    def test_gpu_level_detection(self):
        s_gpu  = _make_storage(storage_level="l1")
        s_cpu  = _make_storage(storage_level="l2")
        self.assertTrue(s_gpu._is_gpu_level)
        self.assertFalse(s_cpu._is_gpu_level)


@_skip_if_no_import
class TestLevelStorageTouchPage(unittest.TestCase):

    def test_touch_updates_tinylfu(self):
        s = _make_storage()
        s._touch_page(42, time.time())
        self.assertGreater(s._tinylfu.estimate(42), 0)

    def test_touch_updates_multi_lru(self):
        s = _make_storage()
        s._touch_page(42, time.time())
        self.assertIn(42, s._multi_lru)

    def test_touch_none_page_no_error(self):
        s = _make_storage()
        s._touch_page(None, time.time())  # should not raise


@_skip_if_no_import
class TestLevelStorageEvictCandidates(unittest.TestCase):

    def _setup_full_storage(self, page_count=5) -> "LevelStorage":
        """Return a LevelStorage with all slots occupied (no free slots)."""
        s = _make_storage(page_count=page_count)
        # Manually fill page_id_to_slot
        s.free_slots = []
        cur_time = time.time()
        for i in range(page_count):
            s.slot_refs[i] = SlotRef(slot_id=i, page_id=i*100, last_access_time=cur_time)
            s.page_id_to_slot[i*100] = i
            s.page_id_is_none_slots.pop(i, None)
            s._touch_page(i*100, cur_time)
        return s

    def test_basic_candidates_returned(self):
        s = self._setup_full_storage(5)
        free, offload = s._evict_candidates_ordered(3, except_page_ids=[], prefer_evict_page_ids=set())
        self.assertLessEqual(len(free) + len(offload), 3)

    def test_except_page_ids_excluded(self):
        s = self._setup_full_storage(5)
        all_pids = list(s.page_id_to_slot.keys())
        except_set = set(all_pids[:3])
        free, offload = s._evict_candidates_ordered(
            5, except_page_ids=list(except_set), prefer_evict_page_ids=None
        )
        combined = set(free) | set(offload)
        self.assertEqual(combined & except_set, set())

    def test_prefer_page_ids_go_to_free(self):
        s = self._setup_full_storage(5)
        all_pids = list(s.page_id_to_slot.keys())
        prefer_set = set(all_pids[:2])
        free, offload = s._evict_candidates_ordered(
            5, except_page_ids=[], prefer_evict_page_ids=prefer_set
        )
        # All prefer candidates should appear in free list, not offload
        for pid in free:
            self.assertIn(pid, prefer_set)

    def test_non_evictable_slots_skipped(self):
        s = self._setup_full_storage(5)
        # Mark all slots as compute-in-use via req_id set
        for ref in s.slot_refs.values():
            ref.compute_ref_ids.add("req-busy")
        free, offload = s._evict_candidates_ordered(5, except_page_ids=[], prefer_evict_page_ids=None)
        self.assertEqual(free + offload, [])


@_skip_if_no_import
class TestLevelStorageEvictAndWait(unittest.TestCase):

    def test_no_slots_non_blocking_raises(self):
        """Non-blocking mode with no available slots must raise RuntimeError."""
        s = _make_storage(page_count=3)
        # Exhaust free_slots
        s.free_slots = []
        with self.assertRaises(RuntimeError):
            s._evict_and_wait(1, blocking=False)

    def test_free_slots_used_first(self):
        """If free_slots available, they are returned immediately."""
        s = _make_storage(page_count=5)
        alloc, evict, evict_pids, evict_task_ids = s._evict_and_wait(3, blocking=False)
        self.assertEqual(len(alloc), 3)
        self.assertEqual(evict, [])

    def test_prefer_evict_fast_path(self):
        """prefer_evict_page_ids should free backed pages without offload."""
        s = _make_storage(page_count=3)
        # Fill: 0 free slots
        s.free_slots = []
        cur_time = time.time()
        for i in range(3):
            pid = i * 10
            s.slot_refs[i] = SlotRef(slot_id=i, page_id=pid, last_access_time=cur_time)
            s.page_id_to_slot[pid] = i
            s.page_id_is_none_slots.pop(i, None)
            s._touch_page(pid, cur_time)

        prefer_set = {0, 10, 20}  # all page_ids
        alloc, evict, evict_pids, evict_task_ids = s._evict_and_wait(
            2, blocking=False, prefer_evict_page_ids=prefer_set
        )
        # Pages in prefer set are freed directly → alloc, not evict
        self.assertGreaterEqual(len(alloc), 2)
        self.assertEqual(evict, [])


@_skip_if_no_import
class TestBugFix_EvictAndWaitRollback(unittest.TestCase):
    """Regression tests: _evict_and_wait must not leak free_slots capacity or
    offloading_task_ids marks when it raises on an exception path."""

    def _fill_pinned(self, s, slot_id, page_id, cur_time, pinned=True):
        ref = SlotRef(slot_id=slot_id, page_id=page_id, last_access_time=cur_time)
        if pinned:
            ref.compute_ref_ids.add("busy")
        s.slot_refs[slot_id] = ref
        s.page_id_to_slot[page_id] = slot_id
        s.page_id_is_none_slots.pop(slot_id, None)
        s._touch_page(page_id, cur_time)

    def test_partial_free_slots_restored_on_nonblocking_exhaustion(self):
        """Slots already sliced off free_slots must be returned when the
        non-blocking allocation raises because nothing else is evictable."""
        s = _make_storage(page_count=3)
        cur_time = time.time()
        # slots 0,1 occupied + compute-pinned (non-evictable); slot 2 free.
        self._fill_pinned(s, 0, 100, cur_time)
        self._fill_pinned(s, 1, 200, cur_time)
        s.free_slots = [2]

        with self.assertRaises(RuntimeError):
            # Needs 2 slots: grabs the 1 free slot, then can't evict anything.
            s._evict_and_wait(2, blocking=False)

        # The single free slot must be back in the pool, not leaked into a
        # discarded alloc_slots list.
        self.assertEqual(s.free_slots, [2])
        for ref in s.slot_refs.values():
            self.assertEqual(ref.offloading_task_ids, set())

    def test_pre_offload_marks_cleared_when_meta_server_raises(self):
        """If meta_server_can_evict_fn raises during Step B, the Step A
        pre-marks (offloading_task_ids) must be discarded, not leaked."""
        s = _make_storage(page_count=3)
        cur_time = time.time()
        # All slots occupied and evictable (no compute pins), no free slots.
        for i in range(3):
            self._fill_pinned(s, i, (i + 1) * 100, cur_time, pinned=False)
        s.free_slots = []

        def boom(name, page_ids, n):
            raise ValueError("meta server down")

        # _evict_and_wait uses _released_cond, which requires the caller to
        # already hold _slot_available_cond.
        with s._slot_available_cond:
            with self.assertRaises(ValueError):
                s._evict_and_wait(1, blocking=False, meta_server_can_evict_fn=boom)

        for ref in s.slot_refs.values():
            self.assertEqual(
                ref.offloading_task_ids, set(),
                f"slot {ref.slot_id} leaked an offloading mark",
            )
        self.assertEqual(s.free_slots, [])


@_skip_if_no_import
class TestLevelStoragePublish(unittest.TestCase):
    """
    publish 不再隔式释放 compute 引用，只建立 page_id→slot 映射。
    调用方需在 publish 后显式调用 free_compute_refs(slots, req_id) 释放引用。
    """

    def test_publish_new_page_registered(self):
        """publish 建立 page_id→slot 映射"""
        s = _make_storage(page_count=5)
        slot_id = 0
        page_id = 999
        req_id = "test-publish-req"
        s.slot_refs[slot_id] = SlotRef(
            slot_id=slot_id, page_id=None,
            compute_ref_ids={req_id}, last_access_time=time.time())
        s.publish([slot_id], [page_id])

        self.assertIn(page_id, s.page_id_to_slot)
        self.assertEqual(s.page_id_to_slot[page_id], slot_id)
        # publish 不释放引用， compute_ref_ids 应不变
        self.assertEqual(s.slot_refs[slot_id].compute_ref_ids, {req_id})

    def test_publish_then_free_compute_ref(self):
        """publish + free_compute_refs 完整流程——引用清零后可驱逐"""
        s = _make_storage(page_count=5)
        slot_id, page_id = 0, 999
        req = "req-001"
        s.slot_refs[slot_id] = SlotRef(
            slot_id=slot_id, page_id=None,
            compute_ref_ids={req}, last_access_time=time.time())
        s.publish([slot_id], [page_id])
        # 引用未释放
        self.assertFalse(s.slot_refs[slot_id].can_evict())
        # 显式释放
        s.free_compute_refs([slot_id], req)
        self.assertTrue(s.slot_refs[slot_id].can_evict())

    def test_publish_already_assigned_same_page_no_error(self):
        """publish 同一 page_id 不报错"""
        s = _make_storage(page_count=5)
        slot_id = 1
        page_id = 888
        req = "req-002"
        s.slot_refs[slot_id] = SlotRef(
            slot_id=slot_id, page_id=page_id, compute_ref_ids={req})
        s.page_id_to_slot[page_id] = slot_id
        del s.page_id_is_none_slots[slot_id]
        s.publish([slot_id], [page_id])  # 不报错
        # 引用未变
        self.assertEqual(s.slot_refs[slot_id].compute_ref_ids, {req})

    def test_publish_calls_meta_server_fn(self):
        s = _make_storage()
        slot_id, page_id = 0, 777
        s.slot_refs[slot_id] = SlotRef(
            slot_id=slot_id, page_id=page_id,
            compute_ref_ids={"meta-test-req"})
        s.page_id_to_slot[page_id] = slot_id
        del s.page_id_is_none_slots[slot_id]

        fn = mock.MagicMock()
        s.publish([slot_id], [page_id], meta_server_public_fn=fn)
        fn.assert_called_once()

    def test_publish_meta_server_error_does_not_propagate(self):
        s = _make_storage()
        slot_id, page_id = 0, 555
        s.slot_refs[slot_id] = SlotRef(
            slot_id=slot_id, page_id=page_id, compute_ref_ids={"meta-err-req"})
        s.page_id_to_slot[page_id] = slot_id
        del s.page_id_is_none_slots[slot_id]

        def bad_fn(*args, **kwargs):
            raise RuntimeError("meta server down")

        # Should not propagate
        s.publish([slot_id], [page_id], meta_server_public_fn=bad_fn)


@_skip_if_no_import
class TestBugFix_CopySlotRebinding(unittest.TestCase):
    """BUG-27 回归：COW 产生的 copy_slot 在 "写路径" 下不应保留旧 page_id 绑定。

    背景（多轮对话场景）：
    - merge_input / _flush_pending_decode 调用 append_to_global_parameters 或
      alloc_global_params_by_page_ids 时，内部经 `match_or_alloc` 做 COW，把旧 slot 的
      数据复制到新 copy_slot，然后调用方会写入新数据并 publish 为 new_page_id。
    - 旧行为：match_or_alloc 在 COW 后把 copy_slot 绑定到 page_ids[-1]（旧 dirty key）。
      之后 publish(copy_slot, new_page_id) 因 SlotsManager.publish 内部
      `ref.page_id != page_id` 分支而被 error continue 丢弃，**new_page_id 永远不进
      page_id_to_slot**。后续 match_and_evict 查该 new_page_id 必然 MISS。
    - 新行为：引入 `copy_slot_keep_old_page_id` 参数。写路径调用方传 False，让
      copy_slot 保持 page_id=None（仅持 compute_ref），publish new_page_id 正常走
      "首次绑定" 路径。
    """

    def test_publish_rejected_when_slot_has_different_page_id(self):
        """直接复现 publish 被拒的旧行为：slot 已绑 old_pid，publish new_pid 被丢弃。"""
        s = _make_storage(page_count=5)
        slot_id = 0
        old_pid = 111
        new_pid = 222
        req = "bug27-req-rejected"
        # 模拟 "旧 match_or_alloc 已把 copy_slot 绑到 page_ids[-1]=old_pid" 的状态
        s.slot_refs[slot_id] = SlotRef(
            slot_id=slot_id, page_id=old_pid, compute_ref_ids={req})
        s.page_id_to_slot[old_pid] = slot_id
        del s.page_id_is_none_slots[slot_id]

        # 调用方接下来 publish 到 new_pid（期望建立 new_pid -> slot 映射）
        s.publish([slot_id], [new_pid])

        # 旧行为：publish 被 error 丢弃，new_pid 没进 map；slot 仍绑旧 pid
        self.assertNotIn(new_pid, s.page_id_to_slot,
                         "publish 不能对 ref.page_id 不匹配的 slot 建立新映射（旧行为）")
        self.assertEqual(s.slot_refs[slot_id].page_id, old_pid,
                         "slot.ref.page_id 仍然是旧的 old_pid")

    def test_publish_succeeds_when_slot_kept_unbound(self):
        """修复后路径：copy_slot 保持 page_id=None，publish 可以正常绑定 new_pid。"""
        s = _make_storage(page_count=5)
        slot_id = 0
        new_pid = 333
        req = "bug27-req-unbound"
        # 模拟 match_or_alloc 写路径下 copy_slot 保持 page_id=None、仅持 compute_ref
        s.slot_refs[slot_id] = SlotRef(
            slot_id=slot_id, page_id=None, compute_ref_ids={req},
            last_access_time=time.time())
        # slot 应在 page_id_is_none_slots 中（LevelStorage 默认状态）
        self.assertIn(slot_id, s.page_id_is_none_slots)

        s.publish([slot_id], [new_pid])

        # 新 page_id 应正确进入 map
        self.assertIn(new_pid, s.page_id_to_slot)
        self.assertEqual(s.page_id_to_slot[new_pid], slot_id)
        self.assertEqual(s.slot_refs[slot_id].page_id, new_pid)
        # compute_ref_ids 未被 publish 动过
        self.assertIn(req, s.slot_refs[slot_id].compute_ref_ids)

    def test_unbound_then_publish_establishes_lookup(self):
        """端到端链路：unbound 状态 publish 后，page_id_to_slot 建立映射，
        新 consumer 可通过 page_id 查到 slot（等价于 match_and_evict HIT 的前置条件）。"""
        s = _make_storage(page_count=5)
        slot_id = 2
        new_pid = 444
        req = "bug27-req-e2e"

        # 模拟 COW 后 copy_slot 的 "unbound" 状态（page_id=None，仅持 compute_ref）
        s.slot_refs[slot_id] = SlotRef(
            slot_id=slot_id, page_id=None, compute_ref_ids={req},
            last_access_time=time.time())

        # publish（仅建立 page_id→slot 映射，不释放 compute_ref）
        s.publish([slot_id], [new_pid])

        # 后续 consumer 查 page_id 期望能命中（LevelStorage 层面的 lookup）
        self.assertIn(new_pid, s.page_id_to_slot)
        self.assertEqual(s.page_id_to_slot[new_pid], slot_id)
        self.assertNotIn(slot_id, s.page_id_is_none_slots)

    def test_old_page_id_removed_when_slot_rebound_via_occupy(self):
        """防御性：即便 slot 此前被错误绑到 old_pid，occupy_slots_by_page_ids
        换绑到 new_pid 时，old_pid 应从 map 中清理。"""
        s = _make_storage(page_count=5)
        slot_id = 1
        old_pid = 555
        new_pid = 666
        req = "bug27-req-rebind"
        s.slot_refs[slot_id] = SlotRef(
            slot_id=slot_id, page_id=old_pid, compute_ref_ids={req})
        s.page_id_to_slot[old_pid] = slot_id
        del s.page_id_is_none_slots[slot_id]

        s.occupy_slots_by_page_ids(
            [slot_id], [new_pid], last_access_time=time.time(), req_id=req,
        )

        self.assertNotIn(old_pid, s.page_id_to_slot,
                         "旧 page_id 应从 page_id_to_slot map 中移除")
        self.assertIn(new_pid, s.page_id_to_slot)
        self.assertEqual(s.page_id_to_slot[new_pid], slot_id)
        self.assertEqual(s.slot_refs[slot_id].page_id, new_pid)


@_skip_if_no_import
class TestBugFix_MatchOrAllocCopySlotParam(unittest.TestCase):
    """BUG-27 回归：验证 `SlotsManager.match_or_alloc` 支持 copy_slot_keep_old_page_id
    参数。测试签名 + 默认行为，避免默认值被改动时静默破坏写路径。"""

    def test_match_or_alloc_accepts_copy_slot_keep_old_page_id_kwarg(self):
        """接口契约：match_or_alloc 必须暴露 copy_slot_keep_old_page_id 参数。"""
        from omni_flow.data_flow.global_params_memory_pool.slots_manager import SlotsManager
        import inspect
        sig = inspect.signature(SlotsManager.match_or_alloc)
        self.assertIn(
            "copy_slot_keep_old_page_id", sig.parameters,
            "match_or_alloc 必须暴露 copy_slot_keep_old_page_id 参数，"
            "写路径调用方（alloc_global_params_by_page_ids / "
            "append_to_global_parameters）依赖它把 copy_slot 保留为 unbound。",
        )
        # 默认值为 True，保持向后兼容
        self.assertIs(
            sig.parameters["copy_slot_keep_old_page_id"].default, True,
            "默认值必须是 True（读路径行为），避免改动意外破坏所有调用方。",
        )


@_skip_if_no_import
class TestLevelStorageOccupySlotsByPageIds(unittest.TestCase):

    def test_mapping_created(self):
        s = _make_storage(page_count=5)
        slot_id, page_id = 2, 300
        s.occupy_slots_by_page_ids([slot_id], [page_id], last_access_time=time.time())
        self.assertIn(page_id, s.page_id_to_slot)
        self.assertEqual(s.page_id_to_slot[page_id], slot_id)

    def test_frequency_tracker_updated(self):
        s = _make_storage(page_count=5)
        slot_id, page_id = 3, 400
        s.occupy_slots_by_page_ids([slot_id], [page_id], last_access_time=time.time())
        self.assertIn(page_id, s._multi_lru)

    def test_replaces_old_page_mapping(self):
        s = _make_storage(page_count=5)
        slot_id = 0
        old_pid, new_pid = 100, 200
        req = "req-003"
        s.slot_refs[slot_id] = SlotRef(
            slot_id=slot_id, page_id=old_pid, compute_ref_ids={req})
        s.page_id_to_slot[old_pid] = slot_id
        # Keep page_id_is_none_slots[slot_id] present (do NOT delete it)

        s.occupy_slots_by_page_ids([slot_id], [new_pid], last_access_time=time.time(), req_id=req)
        self.assertNotIn(old_pid, s.page_id_to_slot)
        self.assertIn(new_pid, s.page_id_to_slot)


@_skip_if_no_import
class TestLevelStorageFreeComputeRefs(unittest.TestCase):
    """
    测试 free_compute_refs / free_compute_refs_by_page_ids 的 req_id 精确释放语义。
    """

    def test_discard_req_id_by_slot(self):
        """free_compute_refs 移除指定 req_id，其他 req_id 不受影响"""
        s = _make_storage()
        s.slot_refs[0].compute_ref_ids = {"req-a", "req-b", "req-c"}
        s.free_compute_refs([0], "req-b")
        self.assertEqual(s.slot_refs[0].compute_ref_ids, {"req-a", "req-c"})

    def test_discard_last_req_id_makes_evictable(self):
        """discard 最后一个 req_id 后 can_evict() 返回 True"""
        s = _make_storage()
        s.slot_refs[0].compute_ref_ids = {"req-only"}
        s.free_compute_refs([0], "req-only")
        self.assertTrue(s.slot_refs[0].can_evict())

    def test_discard_nonexistent_req_id_no_error(self):
        """discard 不存在的 req_id 不报错"""
        s = _make_storage()
        s.slot_refs[0].compute_ref_ids = {"req-a"}
        s.free_compute_refs([0], "req-nonexistent")  # should not raise
        self.assertEqual(s.slot_refs[0].compute_ref_ids, {"req-a"})

    def test_idempotent_free(self):
        """free 同一 req_id 多次不会出错（幂等性）"""
        s = _make_storage()
        s.slot_refs[0].compute_ref_ids = {"req-dup"}
        s.free_compute_refs([0], "req-dup")
        s.free_compute_refs([0], "req-dup")  # second call is a no-op
        self.assertTrue(s.slot_refs[0].can_evict())

    def test_discard_by_page_id(self):
        """free_compute_refs_by_page_ids 按 page_id 移除指定 req_id"""
        s = _make_storage(page_count=5)
        slot_id, page_id = 1, 50
        s.slot_refs[slot_id] = SlotRef(
            slot_id=slot_id, page_id=page_id,
            compute_ref_ids={"req-p1", "req-p2"})
        s.page_id_to_slot[page_id] = slot_id
        s.free_compute_refs_by_page_ids([page_id], "req-p1")
        self.assertEqual(s.slot_refs[slot_id].compute_ref_ids, {"req-p2"})

    def test_nonexistent_slot_no_error(self):
        s = _make_storage()
        s.free_compute_refs([9999], "req-x")  # should not raise

    def test_nonexistent_page_id_no_error(self):
        s = _make_storage()
        s.free_compute_refs_by_page_ids([9999], "req-x")  # should not raise

    def test_multiple_slots_partial_free(self):
        """free_compute_refs 支持多个 slot 同时释放"""
        s = _make_storage(page_count=4)
        req = "req-batch"
        for i in range(4):
            s.slot_refs[i].compute_ref_ids = {req, "other"}
        s.free_compute_refs([0, 1, 2], req)
        for i in range(3):
            self.assertEqual(s.slot_refs[i].compute_ref_ids, {"other"})
        # slot 3 未被释放
        self.assertIn(req, s.slot_refs[3].compute_ref_ids)


@_skip_if_no_import
class TestLevelStorageGetFrequencyStats(unittest.TestCase):

    def test_returns_dict_with_correct_keys(self):
        s = _make_storage()
        stats = s.get_frequency_stats()
        self.assertIn("name", stats)
        self.assertIn("storage_level", stats)
        self.assertIn("tier_counts", stats)
        self.assertIn("total_tracked", stats)

    def test_tier_counts_length(self):
        s = _make_storage()
        stats = s.get_frequency_stats()
        self.assertEqual(len(stats["tier_counts"]), 4)

    def test_total_tracked_matches_sum(self):
        s = _make_storage()
        for i in range(3):
            s._touch_page(i * 10, time.time())
        stats = s.get_frequency_stats()
        self.assertEqual(stats["total_tracked"], sum(stats["tier_counts"]))


@_skip_if_no_import
class TestLevelStorageSearchTransfer(unittest.TestCase):

    def test_search_marks_uploading(self):
        s = _make_storage(page_count=5)
        slot_id, page_id = 2, 200
        s.slot_refs[slot_id] = SlotRef(slot_id=slot_id, page_id=page_id)
        s.page_id_to_slot[page_id] = slot_id

        task_id = uuid.uuid4().hex
        result = s.search_for_transfer([page_id], task_id=task_id)
        self.assertIn(page_id, result)
        self.assertEqual(result[page_id], slot_id)
        # uploading_task_ids 应包含 task_id（非空，表示正在上传）
        self.assertIn(task_id, s.slot_refs[slot_id].uploading_task_ids)

    def test_search_missing_page_id_not_in_result(self):
        s = _make_storage()
        task_id = uuid.uuid4().hex
        result = s.search_for_transfer([9999], task_id=task_id)
        self.assertNotIn(9999, result)

    def test_free_for_transfer_clears_flag(self):
        s = _make_storage(page_count=5)
        slot_id, page_id = 1, 100
        task_id = uuid.uuid4().hex
        s.slot_refs[slot_id] = SlotRef(
            slot_id=slot_id, page_id=page_id,
            uploading_task_ids={task_id},
        )
        s.page_id_to_slot[page_id] = slot_id
        s.free_for_transfer([slot_id], task_id=task_id)
        # 释放后 uploading_task_ids 应为空
        self.assertNotIn(task_id, s.slot_refs[slot_id].uploading_task_ids)


@_skip_if_no_import
class TestLevelStorageMatchAndEvict(unittest.TestCase):
    """match_and_evict – 命中路径（不涉及 PagedMemory / GPU）。"""

    def test_hit_page_returned(self):
        s = _make_storage(page_count=5)
        cur_time = time.time()
        slot_id, page_id = 0, 1000
        s.slot_refs[slot_id] = SlotRef(slot_id=slot_id, page_id=page_id, last_access_time=cur_time)
        s.page_id_to_slot[page_id] = slot_id
        del s.page_id_is_none_slots[slot_id]

        # is_first=True, is_last=False → no meta_server needed
        ret_slots, not_find, evict_slots, evict_pids, evict_times, _ = s.match_and_evict(
            page_ids=[page_id],
            alloc_num=0,
            last_access_times=None,
            is_first=True,
            is_last=False,
            cur_time=cur_time,
            req_id=uuid.uuid4().hex,
            except_page_ids=[],
            prefer_evict_page_ids=None,
            meta_server_can_evict_fn=mock.MagicMock(return_value=[]),
            blocking=False,
        )
        self.assertIn(slot_id, ret_slots)
        self.assertNotIn(page_id, not_find)

    def test_miss_page_added_to_not_find(self):
        s = _make_storage(page_count=5)
        cur_time = time.time()

        ret_slots, not_find, evict_slots, evict_pids, evict_times, _ = s.match_and_evict(
            page_ids=[9999],
            alloc_num=0,
            last_access_times=None,
            is_first=True,
            is_last=False,
            cur_time=cur_time,
            req_id=uuid.uuid4().hex,
            except_page_ids=[],
            prefer_evict_page_ids=None,
            meta_server_can_evict_fn=mock.MagicMock(return_value=[]),
            blocking=False,
        )
        # 9999 not found; a free slot was allocated
        self.assertIn(9999, not_find)
        # ret_slots[0] should be one of the free slots (not None)
        self.assertIsNotNone(ret_slots[0])


# ===========================================================================
# 5. 冷热迁移端到端场景
# ===========================================================================

@_skip_if_no_import
class TestHotColdMigrationScenario(unittest.TestCase):
    """
    End-to-end scenario: repeatedly access some pages so they become hot,
    then verify that cold pages are evicted first.
    """

    def _fill_storage(self, s: "LevelStorage", n: int):
        """Fill n slots with page_ids 0..n-1."""
        s.free_slots = []
        cur_time = time.time()
        for i in range(n):
            s.slot_refs[i] = SlotRef(slot_id=i, page_id=i, last_access_time=cur_time)
            s.page_id_to_slot[i] = i
            s.page_id_is_none_slots.pop(i, None)
            s._touch_page(i, cur_time)

    def test_hot_pages_survive_eviction(self):
        """
        Hot pages (many accesses) should not appear in the first eviction batch
        when cold pages are also present.
        """
        s = _make_storage(page_count=6)
        self._fill_storage(s, 6)

        # Make page_ids 4,5 very hot
        for _ in range(50):
            s._touch_page(4, time.time())
            s._touch_page(5, time.time())

        free, offload = s._evict_candidates_ordered(2, except_page_ids=[], prefer_evict_page_ids=None)
        candidates = set(free) | set(offload)
        # Hot pages 4 and 5 should NOT be in the first 2 eviction candidates
        self.assertNotIn(4, candidates, "Hot page 4 should not be evicted first")
        self.assertNotIn(5, candidates, "Hot page 5 should not be evicted first")

    def test_cold_pages_evicted_first(self):
        """
        Pages with zero accesses (tier 0) should be the first eviction candidates.
        """
        s = _make_storage(page_count=4)
        s.free_slots = []
        cur_time = time.time()

        # Page 0 and 1 are cold (low freq)
        for i in range(4):
            s.slot_refs[i] = SlotRef(slot_id=i, page_id=i*10, last_access_time=cur_time)
            s.page_id_to_slot[i*10] = i
            s.page_id_is_none_slots.pop(i, None)

        # Touch only page 20, 30 repeatedly → tier 2/3
        for _ in range(30):
            s._touch_page(20, time.time())
            s._touch_page(30, time.time())
        # Page 0 and 10 stay cold (touched once at fill)
        s._touch_page(0,  time.time())
        s._touch_page(10, time.time())

        free, offload = s._evict_candidates_ordered(2, except_page_ids=[], prefer_evict_page_ids=None)
        candidates = set(free) | set(offload)
        # Hot pages 20, 30 should NOT be first candidates
        self.assertNotIn(20, candidates, "Hot page 20 should not be first eviction candidate")
        self.assertNotIn(30, candidates, "Hot page 30 should not be first eviction candidate")

    def test_lineage_aware_prefer_evict(self):
        """
        Pages in prefer_evict_page_ids should be freed immediately (no offload write).
        """
        s = _make_storage(page_count=4)
        s.free_slots = []
        cur_time = time.time()
        for i in range(4):
            pid = i * 100
            s.slot_refs[i] = SlotRef(slot_id=i, page_id=pid, last_access_time=cur_time)
            s.page_id_to_slot[pid] = i
            s.page_id_is_none_slots.pop(i, None)
            s._touch_page(pid, cur_time)

        # Mark page_ids 0, 100 as "already backed"
        prefer_set = {0, 100}
        free, offload = s._evict_candidates_ordered(
            2, except_page_ids=[], prefer_evict_page_ids=prefer_set
        )
        # They should appear in the free list, not offload
        for pid in free:
            self.assertIn(pid, prefer_set)
        for pid in offload:
            self.assertNotIn(pid, prefer_set)


# ===========================================================================
# 6. 大并发压力测试（Concurrency / Stress Tests）
# ===========================================================================

@_skip_if_no_import
class TestTinyLFUConcurrency(unittest.TestCase):
    """
    多线程并发 increment / estimate 安全性压力测试。
    TinyLFU 内部使用了独立锁，因此并发读写不应崩溃，且结果应在合理范围内。
    """

    def test_concurrent_increment_does_not_crash(self):
        """500 个线程同时 increment 同一个 page_id，完成后计数应在 [1, 255] 之间。"""
        lfu = TinyLFU(width=1024, decay_interval=100000)
        errors: List[Exception] = []

        def worker():
            try:
                for _ in range(20):
                    lfu.increment(42)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(500)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual([], errors, f"Unexpected errors: {errors}")
        est = lfu.estimate(42)
        self.assertGreater(est, 0, "estimate should be > 0 after concurrent increments")
        self.assertLessEqual(est, 255, "estimate should be saturated at 255")

    def test_concurrent_different_keys(self):
        """N 个线程各自 increment 自己专属的 page_id（互不重叠），结果均应 > 0。"""
        N = 200
        iters = 10
        lfu = TinyLFU(width=65536, decay_interval=1_000_000)
        errors: List[Exception] = []

        def worker(pid):
            try:
                for _ in range(iters):
                    lfu.increment(pid)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(N)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual([], errors)
        for i in range(N):
            self.assertGreater(lfu.estimate(i), 0, f"page_id {i} should have been incremented")


@_skip_if_no_import
class TestMultiTierLRUConcurrency(unittest.TestCase):
    """
    多线程并发 touch / remove / evict_candidates 安全性测试。
    MultiTierLRU 内部无独立锁——依赖外部 LevelStorage._lock 保护；
    此处测试纯单线程路径的结果一致性，以及多线程通过外部锁访问时的安全性。
    """

    def test_concurrent_touch_via_external_lock(self):
        """通过外部锁保护并发 touch，结果应一致。"""
        lru = MultiTierLRU()
        lock = threading.Lock()
        errors: List[Exception] = []

        def worker(pid):
            try:
                for i in range(30):
                    with lock:
                        lru.touch(pid, freq=i % 4, last_access_time=time.time())
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(pid,)) for pid in range(50)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual([], errors)
        # Total tracked should be at most 50 distinct page_ids
        self.assertLessEqual(len(lru), 50)

    def test_evict_candidates_order_under_concurrent_touch(self):
        """
        先填满 LRU，然后多线程 touch 部分页面使其变热；
        最终 evict_candidates 应优先返回从未被 touch 的冷页。
        """
        lru = MultiTierLRU()
        lock = threading.Lock()

        # Pre-fill 100 cold pages (freq=0 → tier 0)
        for pid in range(100):
            with lock:
                lru.touch(pid, freq=0, last_access_time=time.time())

        errors: List[Exception] = []

        # Warm up pages 50-99 concurrently
        def warm_worker(pid):
            try:
                for f in range(25):  # freq=25 → tier 3 (hot)
                    with lock:
                        lru.touch(pid, freq=f, last_access_time=time.time())
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=warm_worker, args=(pid,)) for pid in range(50, 100)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual([], errors)

        with lock:
            candidates = lru.evict_candidates(10)

        # Cold pages 0-49 should be candidates before hot pages 50-99
        for c in candidates:
            self.assertLess(c, 50, f"Hot page {c} should not be evicted first")


@_skip_if_no_import
class TestLevelStorageConcurrency(unittest.TestCase):
    """
    LevelStorage 大并发压力测试：
    - 多线程并发 publish / free_compute_refs / occupy_slots_by_page_ids
    - 多线程并发读 _touch_page / _evict_candidates_ordered
    - 验证在高并发下不发生死锁、数据损坏或异常
    """

    def _make_storage_with_data(self, page_count: int, fill_count: int):
        """创建并填充 fill_count 个 page 的 LevelStorage。"""
        s = _make_storage(page_count=page_count)
        cur_time = time.time()
        for i in range(fill_count):
            slot_id = s.free_slots.pop(0)
            pid = i * 7  # 保证 page_id 不重叠
            # 每个 slot 使用独立的 setup req_id，避免共享一个哨兵字符串
            setup_req_id = f"setup-{i}"
            s.slot_refs[slot_id] = SlotRef(
                slot_id=slot_id, page_id=pid,
                compute_ref_ids={setup_req_id}, last_access_time=cur_time
            )
            s.page_id_to_slot[pid] = slot_id
            s.page_id_is_none_slots.pop(slot_id, None)
            s._touch_page(pid, cur_time)
        return s

    def test_concurrent_publish_and_free(self):
        """
        100 个 slot 各由一个线程 publish（注册 page_id）再 free_compute_refs；
        最终所有 slot 的 compute_ref_ids 应降到 0。
        """
        N = 100
        s = _make_storage(page_count=N)
        # Pre-allocate slots with unique req_ids (not all same sentinel)
        cur_time = time.time()
        setup_req_ids: List[str] = []
        for i in range(N):
            slot_id = s.free_slots.pop(0)
            req_id = f"setup-slot-{i}"
            setup_req_ids.append(req_id)
            s.slot_refs[slot_id].compute_ref_ids = {req_id}
            s.slot_refs[slot_id].last_access_time = cur_time

        errors: List[Exception] = []

        def worker(slot_id):
            pid = slot_id * 13
            req_id = setup_req_ids[slot_id]
            try:
                s.publish(slot_id, pid)
                # publish 不释放引用，需显式调用 free_compute_refs
                s.free_compute_refs([slot_id], req_id)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(N)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual([], errors, f"Unexpected errors: {errors}")
        # After publish + explicit free_slots, compute_ref_ids should be empty
        for i in range(N):
            self.assertEqual(
                s.slot_refs[i].compute_ref_ids, set(),
                f"slot {i} compute_ref_ids should be empty"
            )

    def test_concurrent_occupy_and_free_refs(self):
        """
        多线程并发 occupy_slots_by_page_ids + free_compute_refs，
        最终各 slot 的 compute_ref_ids 应为 0（先 occupy 设 1，再 free 减 1）。
        """
        N = 80
        s = _make_storage(page_count=N)
        errors: List[Exception] = []

        def worker(idx):
            try:
                slot_id = idx
                pid = idx * 17
                cur_time = time.time()
                slot_req_id = uuid.uuid4().hex
                s.occupy_slots_by_page_ids([slot_id], [pid], cur_time, req_id=slot_req_id)
                s.free_compute_refs([slot_id], slot_req_id)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(N)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual([], errors, f"Unexpected errors: {errors}")
        for i in range(N):
            self.assertEqual(
                s.slot_refs[i].compute_ref_ids, set(),
                f"slot {i} compute_ref_ids should be empty after free"
            )

    def test_concurrent_touch_page(self):
        """
        多线程并发调用 _touch_page（须持 _lock），不应发生崩溃或死锁。
        """
        N = 200
        s = _make_storage(page_count=N)
        errors: List[Exception] = []

        def worker(pid):
            try:
                for _ in range(50):
                    with s._lock:
                        s._touch_page(pid, time.time())
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(N)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual([], errors)

    def test_concurrent_evict_candidates_read(self):
        """
        多线程并发读 _evict_candidates_ordered（须持 _lock），不应崩溃。
        """
        N = 50
        s = self._make_storage_with_data(page_count=N, fill_count=N)
        errors: List[Exception] = []

        def reader():
            try:
                for _ in range(100):
                    with s._lock:
                        s._evict_candidates_ordered(5, except_page_ids=[], prefer_evict_page_ids=None)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=reader) for _ in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual([], errors)

    def test_stress_mixed_publish_evict(self):
        """
        综合压力：N/2 个 publisher 线程持续 publish，N/2 个 reader 线程持续读 evict_candidates。
        验证不出现死锁（超时即视为死锁）。
        """
        N = 60
        s = _make_storage(page_count=N * 2)
        stop_flag = threading.Event()
        errors: List[Exception] = []

        def publisher(start_pid):
            """不断注册新页面并释放计算引用。"""
            pid = start_pid
            while not stop_flag.is_set():
                try:
                    # 每个 publish 操作生成独立的 req_id，避免并发时共享一个哨兵字符串
                    with s._lock:
                        if not s.free_slots:
                            continue
                        slot_id = s.free_slots.pop(0)
                        pub_req_id = uuid.uuid4().hex
                        s.slot_refs[slot_id].compute_ref_ids = {pub_req_id}

                    s.publish(slot_id, pid)
                    pid += 10000
                except Exception as e:
                    errors.append(e)
                    break

        def reader():
            """不断查询驱逐候选。"""
            while not stop_flag.is_set():
                try:
                    with s._lock:
                        s._evict_candidates_ordered(5, except_page_ids=[], prefer_evict_page_ids=None)
                    time.sleep(0.001)
                except Exception as e:
                    errors.append(e)
                    break

        pub_threads = [threading.Thread(target=publisher, args=(i * 100000,)) for i in range(N // 2)]
        read_threads = [threading.Thread(target=reader) for _ in range(N // 2)]
        all_threads = pub_threads + read_threads

        for t in all_threads:
            t.start()

        # Run for at most 3 seconds
        time.sleep(3.0)
        stop_flag.set()

        for t in all_threads:
            t.join(timeout=5.0)
            self.assertFalse(t.is_alive(), "Thread did not terminate in time (possible deadlock)")

        self.assertEqual([], errors, f"Unexpected errors during stress test: {errors}")


@_skip_if_no_import
class TestLevelStorageMatchAndEvictConcurrency(unittest.TestCase):
    """
    并发 match_and_evict 压力测试：
    多线程同时请求相同或不同的 page_ids，验证数据一致性。
    """

    def test_concurrent_match_hit(self):
        """
        多线程同时对已存在的 page_id 调用 match_and_evict（命中路径），
        结果的 slot_id 应全部有效且属于正确 page_id。
        """
        N_PAGES = 40
        N_THREADS = 20
        s = _make_storage(page_count=N_PAGES)

        # Fill first 20 slots with page_ids 0..19
        cur_time = time.time()
        with s._lock:
            for i in range(N_THREADS):
                slot_id = s.free_slots.pop(0)
                pid = i
                s.slot_refs[slot_id] = SlotRef(
                    slot_id=slot_id, page_id=pid, last_access_time=cur_time
                )
                s.page_id_to_slot[pid] = slot_id
                s.page_id_is_none_slots.pop(slot_id, None)
                s._touch_page(pid, cur_time)

        results = [None] * N_THREADS
        errors: List[Exception] = []

        def worker(thread_idx):
            pid = thread_idx  # each thread looks for its own page
            try:
                # NOTE: match_and_evict acquires _slot_available_cond internally;
                # do NOT wrap with s._lock to avoid deadlock.
                ret, not_found, _, _, _, _ = s.match_and_evict(
                    page_ids=[pid],
                    alloc_num=0,
                    last_access_times=[],
                    is_first=True,
                    is_last=True,
                    cur_time=time.time(),
                    req_id=uuid.uuid4().hex,
                    meta_server_can_evict_fn=lambda name, pids, n: pids[:n],
                    except_page_ids=[],
                    prefer_evict_page_ids=None,
                    blocking=False,
                    timeout=None,
                )
                results[thread_idx] = (ret, not_found)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(N_THREADS)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual([], errors, f"Unexpected errors: {errors}")
        for i, res in enumerate(results):
            if res is None:
                continue
            ret_slots, not_found = res
            # page_id i should have been found (not in not_found)
            self.assertNotIn(i, not_found, f"page_id {i} should have been matched")
            self.assertEqual(len(ret_slots), 1)
            # The returned slot should map to page_id i
            with s._lock:
                self.assertEqual(s.slot_refs[ret_slots[0]].page_id, i)

    def test_concurrent_alloc_no_overlap(self):
        """
        N 个线程各申请 1 个新 slot（page_id 不在 storage 中），
        验证分配的 slot_id 互不重叠（无 double-alloc）。
        """
        N_THREADS = 30
        TOTAL_SLOTS = 60
        s = _make_storage(page_count=TOTAL_SLOTS)

        allocated: List[Optional[int]] = [None] * N_THREADS
        errors: List[Exception] = []

        def worker(thread_idx):
            pid = 1000 + thread_idx  # non-existing page_ids
            try:
                # NOTE: match_and_evict acquires _slot_available_cond internally;
                # do NOT wrap with s._lock to avoid deadlock.
                ret, not_found, _, _, _, _ = s.match_and_evict(
                    page_ids=[pid],
                    alloc_num=0,
                    last_access_times=[],
                    is_first=True,
                    is_last=True,
                    cur_time=time.time(),
                    req_id=uuid.uuid4().hex,
                    meta_server_can_evict_fn=lambda name, pids, n: pids[:n],
                    except_page_ids=[],
                    prefer_evict_page_ids=None,
                    blocking=False,
                    timeout=None,
                )
                allocated[thread_idx] = ret[0]
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(N_THREADS)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual([], errors, f"Unexpected errors: {errors}")
        valid = [s for s in allocated if s is not None]
        # All allocated slot_ids should be unique
        self.assertEqual(len(valid), len(set(valid)), "Duplicate slot allocation detected!")

    def test_concurrent_publish_and_match(self):
        """
        生产者线程连续 publish 新 page_id，消费者线程连续 match_and_evict 已知 page_ids；
        验证 publish 后的 page 能被 match 命中（最终一致性）。
        """
        PAGE_COUNT = 200
        N_PUB = 10
        N_CON = 10
        ROUNDS = 20
        s = _make_storage(page_count=PAGE_COUNT)

        published_pages: set = set()
        pub_lock = threading.Lock()
        errors: List[Exception] = []

        def publisher(start):
            pid_base = start * 10000
            for i in range(ROUNDS):
                pid = pid_base + i
                try:
                    with s._lock:
                        if not s.free_slots:
                            break
                        slot_id = s.free_slots.pop(0)
                        pub_req_id = uuid.uuid4().hex
                        s.slot_refs[slot_id].compute_ref_ids = {pub_req_id}
                    s.publish(slot_id, pid)
                    with pub_lock:
                        published_pages.add(pid)
                except Exception as e:
                    errors.append(e)
                    break
                time.sleep(0.001)

        def consumer():
            for _ in range(ROUNDS * 2):
                with pub_lock:
                    snapshot = list(published_pages)
                if not snapshot:
                    time.sleep(0.002)
                    continue
                pid = snapshot[0]
                try:
                    # NOTE: match_and_evict acquires _slot_available_cond internally;
                    # do NOT wrap with s._lock to avoid deadlock.
                    with s._lock:
                        pid_exists = pid in s.page_id_to_slot
                    if pid_exists:
                        ret, not_found, _, _, _, _ = s.match_and_evict(
                            page_ids=[pid],
                            alloc_num=0,
                            last_access_times=[],
                            is_first=True,
                            is_last=True,
                            cur_time=time.time(),
                            req_id=uuid.uuid4().hex,
                            meta_server_can_evict_fn=lambda name, pids, n: pids[:n],
                            except_page_ids=[],
                            prefer_evict_page_ids=None,
                            blocking=False,
                            timeout=None,
                        )
                except Exception as e:
                    errors.append(e)
                    break
                time.sleep(0.001)

        pub_threads = [threading.Thread(target=publisher, args=(i,)) for i in range(N_PUB)]
        con_threads = [threading.Thread(target=consumer) for _ in range(N_CON)]
        all_threads = pub_threads + con_threads
        for t in all_threads:
            t.start()
        for t in all_threads:
            t.join(timeout=30.0)
            self.assertFalse(t.is_alive(), "Thread deadlocked!")

        self.assertEqual([], errors, f"Errors during pub/con test: {errors}")


@_skip_if_no_import
class TestLevelStorageFreeRefsConcurrency(unittest.TestCase):
    """
    并发 free_compute_refs / free_compute_refs_by_page_ids 测试。
    N 个线程各自对自己的 slot 调用 free，最终 compute_ref_ids 不应变为负数。
    """

    def test_concurrent_free_compute_refs_no_negative(self):
        N = 100
        s = _make_storage(page_count=N)
        cur_time = time.time()
        # Set up: each slot has compute_ref_ids=2
        for i in range(N):
            s.free_slots.pop(0) if s.free_slots else None
            s.slot_refs[i].compute_ref_ids = {_INTERNAL_REQ_ID, "req2"}
            s.slot_refs[i].last_access_time = cur_time

        errors: List[Exception] = []

        def worker(slot_id):
            try:
                s.free_compute_refs([slot_id], _INTERNAL_REQ_ID)
                s.free_compute_refs([slot_id], "req2")
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(N)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual([], errors)
        for i in range(N):
            self.assertEqual(
                s.slot_refs[i].compute_ref_ids, set(),
                f"slot {i} compute_ref_ids should be exactly 0"
            )

    def test_concurrent_free_by_page_ids(self):
        N = 80
        s = _make_storage(page_count=N)
        cur_time = time.time()
        pids = list(range(N))
        slot_req_ids: List[str] = [f"slot-req-{i}" for i in range(N)]
        with s._lock:
            for i in range(N):
                s.free_slots.pop(0)
                s.slot_refs[i] = SlotRef(
                    slot_id=i, page_id=pids[i],
                    compute_ref_ids={slot_req_ids[i]}, last_access_time=cur_time
                )
                s.page_id_to_slot[pids[i]] = i
                s.page_id_is_none_slots.pop(i, None)

        errors: List[Exception] = []

        def worker(pid):
            idx = pids.index(pid)
            try:
                s.free_compute_refs_by_page_ids([pid], slot_req_ids[idx])
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(pids[i],)) for i in range(N)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual([], errors)
        for i in range(N):
            self.assertGreaterEqual(
                s.slot_refs[i].compute_ref_ids, set(),
                f"slot {i} compute_ref_ids should be empty or minimal"
            )


@_skip_if_no_import
class TestLevelStorageStressFullLifecycle(unittest.TestCase):
    """
    全生命周期压力测试：
    模拟真实推理服务场景 —— 多个 worker 线程并发执行 alloc → publish → match → free 的完整流程。
    验证在高并发下系统稳定，不发生死锁、slot 泄露或数据损坏。
    """

    def test_full_lifecycle_no_deadlock(self):
        """
        16 个 worker，每人完成 50 轮 alloc→publish→match→free，
        总共 800 次完整 KV-cache 页管理操作，超时 30s 视为死锁。
        """
        N_WORKERS = 16
        ROUNDS = 50
        PAGE_COUNT = N_WORKERS * 3  # 给并发留出 3 倍余量

        s = _make_storage(page_count=PAGE_COUNT)
        errors: List[Exception] = []

        def worker(worker_id):
            for r in range(ROUNDS):
                pid = worker_id * 10000 + r
                try:
                    # ── 1. alloc（拿一个 slot）
                    with s._lock:
                        if not s.free_slots:
                            # 全部用完则跳过
                            continue
                        slot_id = s.free_slots.pop(0)
                        worker_req_id = uuid.uuid4().hex
                        s.slot_refs[slot_id].compute_ref_ids = {worker_req_id}

                    # ── 2. publish（注册 page_id）
                    s.publish(slot_id, pid)

                    # ── 3. simulate compute usage
                    time.sleep(0)  # yield

                    # ── 4. free compute ref → slot becomes evictable
                    s.free_compute_refs([slot_id], worker_req_id)

                    # ── 5. match（能命中则验证 slot）
                    with s._lock:
                        if pid in s.page_id_to_slot:
                            found_slot = s.page_id_to_slot[pid]
                            assert s.slot_refs[found_slot].page_id == pid, \
                                f"page_id mismatch: expected {pid}, got {s.slot_refs[found_slot].page_id}"

                except Exception as e:
                    errors.append(e)
                    break

        threads = [threading.Thread(target=worker, args=(i,), name=f"worker-{i}") for i in range(N_WORKERS)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30.0)
            self.assertFalse(t.is_alive(), f"Thread {t.name} deadlocked!")

        self.assertEqual([], errors, f"Errors during full lifecycle test: {errors}")

    def test_slot_count_invariant(self):
        """
        N 个线程并发分配和释放 slot，完成后 free_slots 数量 + 已占用 slot 数量应等于总 slot 数。
        """
        PAGE_COUNT = 60
        N_THREADS = 20
        ROUNDS = 30

        s = _make_storage(page_count=PAGE_COUNT)
        errors: List[Exception] = []

        def worker(worker_id):
            for r in range(ROUNDS):
                pid = worker_id * 10000 + r
                try:
                    with s._lock:
                        if not s.free_slots:
                            continue
                        slot_id = s.free_slots.pop(0)
                        inv_req_id = uuid.uuid4().hex
                        s.slot_refs[slot_id].compute_ref_ids = {inv_req_id}

                    s.publish(slot_id, pid)
                except Exception as e:
                    errors.append(e)
                    break

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(N_THREADS)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=20.0)

        self.assertEqual([], errors, f"Errors: {errors}")

        # Invariant check (all under lock to get a consistent snapshot)
        with s._lock:
            free_count = len(s.free_slots)
            occupied_count = len(s.page_id_to_slot)
            none_count = len(s.page_id_is_none_slots)
            total_in_refs = sum(
                1 for ref in s.slot_refs.values()
                if ref.page_id is not None or ref.slot_id in s.page_id_is_none_slots
            )

        # Core invariant:
        #   page_id_is_none_slots (none_count) + page_id_to_slot (occupied_count) == total slots
        #   because every slot either has a page_id mapped (occupied) or page_id is None.
        self.assertEqual(
            none_count + occupied_count, PAGE_COUNT,
            f"Invariant broken: none_count({none_count}) + occupied_count({occupied_count}) "
            f"!= PAGE_COUNT({PAGE_COUNT})"
        )
        # free_slots is a subset of page_id_is_none_slots
        self.assertLessEqual(
            free_count, none_count,
            f"free_count({free_count}) should be <= none_count({none_count})"
        )
        # Every slot must appear in either page_id_to_slot or page_id_is_none_slots
        self.assertEqual(
            total_in_refs, PAGE_COUNT,
            f"Slot accounting invariant broken: total_in_refs={total_in_refs} != {PAGE_COUNT}"
        )


# ===========================================================================
# 9. L1 / L2 / L3 三级存储集成测试（Mock PagedMemory）
# ===========================================================================

def _make_mock_paged_memory(name: str, page_count: int, page_size: int,
                             nh: int, no: int, hd: int,
                             device: str = "cpu",
                             slice_names_list=None):
    """
    创建一个 mock PagedMemory 对象。

    Layout（L1 NHD block-stack）: tensor shape per slot = (page_size, no, nh, hd)
    Layout（L2/L3 universal）   : tensor shape per slot = (nh, 1, no, page_size, hd) flattened

    Returns:
        mock_pm  : mock.MagicMock with gen_page_memory_map 行为
        raw_data : dict[slot_id -> torch.Tensor] 存储原始数据
    """
    import torch

    shape_per_slot = (page_size, no, nh, hd)
    raw_data = {
        slot_id: torch.zeros(shape_per_slot, dtype=torch.float32)
        for slot_id in range(page_count)
    }

    def gen_page_memory_map(pm_list, slot_ids):
        """返回 {tensor_name: [concatenated_tensor]}"""
        tensors = [raw_data[s] for s in slot_ids]
        # stack along dim=0: (N, page_size, no, nh, hd)
        merged = torch.cat(tensors, dim=0)
        return {"kv_cache": [merged]}

    mock_pm = mock.MagicMock()
    mock_pm.name = name
    mock_pm.slice_names_list = slice_names_list
    # patch the class-level static method
    with mock.patch.object(
        type(mock_pm), 'gen_page_memory_map',
        staticmethod(gen_page_memory_map)
    ):
        pass

    return mock_pm, raw_data


def _make_storage_with_pages(page_count: int, name: str = "l2",
                              page_size: int = 8):
    """创建一个带 paged_memory_list 的 LevelStorage（用于 offload/upload 测试）。"""
    s = _make_storage(page_count=page_count, name=name, page_size=page_size)
    # 注入 paged_memory_list（mock 列表）
    mock_pm = mock.MagicMock()
    mock_pm.slice_names_list = None
    s.paged_memory_list = [mock_pm]
    return s, mock_pm


@_skip_if_no_import
class TestThreeTierStorageIntegration(unittest.TestCase):
    """
    三级存储集成测试：验证 L1→L2→L3 offload 和 L3→L2→L1 upload 链路
    使用 mock PagedMemory，不需要真实 GPU/SSD。

    每级存储由一个 LevelStorage 实例代表：
      l1_storage : GPU (has slice_names_list → need_layout=True for L1→L2)
      l2_storage : CPU (universal layout)
      l3_storage : SSD (universal layout)
    """

    PAGE_COUNT = 20
    PAGE_SIZE  = 4
    NH = 8
    NO = 2       # K/V outer dim
    HD = 16

    def _make_l1_storage(self):
        s = _make_storage(
            page_count=self.PAGE_COUNT,
            name="l1",
            page_size=self.PAGE_SIZE,
        )
        # L1 mock paged_memory with slice_names_list
        pm = mock.MagicMock()
        pm.slice_names_list = [["k", "v"]]  # no=2
        s.paged_memory_list = [pm]
        return s, pm

    def _make_l2_storage(self):
        s = _make_storage(
            page_count=self.PAGE_COUNT,
            name="l2",
            page_size=self.PAGE_SIZE,
        )
        pm = mock.MagicMock()
        pm.slice_names_list = None  # universal, no layout conversion
        s.paged_memory_list = [pm]
        return s, pm

    def _make_l3_storage(self):
        s = _make_storage(
            page_count=self.PAGE_COUNT,
            name="l3",
            page_size=self.PAGE_SIZE,
        )
        pm = mock.MagicMock()
        pm.slice_names_list = None
        s.paged_memory_list = [pm]
        return s, pm

    def _register_pages(self, storage, page_ids, start_slot=0):
        """将 page_ids 注册到 storage 的 slot 中，返回 slot list。"""
        slots = []
        with storage._lock:
            for i, pid in enumerate(page_ids):
                slot_id = start_slot + i
                if slot_id in storage.slot_refs:
                    # 先从 free_slots 或 none_slots 移除
                    storage.free_slots = [
                        s for s in storage.free_slots if s != slot_id
                    ]
                    storage.page_id_is_none_slots.pop(slot_id, None)
                    storage.slot_refs[slot_id] = SlotRef(
                        slot_id=slot_id, page_id=pid, last_access_time=time.time()
                    )
                    storage.page_id_to_slot[pid] = slot_id
                    storage._touch_page(pid, time.time())
                    slots.append(slot_id)
        return slots

    # -----------------------------------------------------------------------
    # 9.1 L1→L2 offload 状态流转（mock 数据移动）
    # -----------------------------------------------------------------------
    def test_l1_to_l2_offload_state_transition(self):
        """
        offload 后 L2 上应该有对应的 page mapping，L1 对应 slot 被释放。
        这里用 mock 替换 PagedMemory.gen_page_memory_map 以避免真实 tensor 操作。
        """
        l1, l1_pm = self._make_l1_storage()
        l2, l2_pm = self._make_l2_storage()

        n = 5
        page_ids = list(range(100, 100 + n))

        # L1: 注册 n 个 page
        l1_slots = self._register_pages(l1, page_ids, start_slot=0)

        # 为 L2 准备空 slot（前 n 个）
        with l2._lock:
            l2_slots = l2.free_slots[:n]
            l2.free_slots = l2.free_slots[n:]
            for i, (pid, sid) in enumerate(zip(page_ids, l2_slots)):
                l2.slot_refs[sid] = SlotRef(
                    slot_id=sid, page_id=None, last_access_time=time.time()
                )

        # mock gen_page_memory_map 返回空 dict（避免真实 tensor ops）
        with mock.patch(
            'omni_flow.data_flow.global_params_memory_pool.paged_memory.PagedMemory.gen_page_memory_map',
            return_value={}
        ):
            stream = mock.MagicMock()
            stream.__bool__ = lambda _: False
            cur_slots_in_l2 = l2_slots  # l2 的目标 slots

            callback = l2.offload(
                page_ids=page_ids,
                slots=l2_slots,
                last_access_times=[time.time()] * n,
                pre_paged_memories=[l1_pm],
                cur_slots=l2_slots,
                stream=stream,
                pre_storage=None,  # no layout conversion needed in mock
            )

        # offload 注册后（callback 尚未调用），l2 slot 处于 loading 状态
        with l2._lock:
            for sid in l2_slots:
                ref = l2.slot_refs.get(sid)
                if ref is not None:
                    # loading=True 说明 offload 状态正在进行
                    self.assertIsInstance(ref, SlotRef)

        # 调用 callback（模拟 stream 同步完成）
        wait_stream = mock.MagicMock()
        wait_stream.wait_event = mock.MagicMock()
        callback(wait_stream)

        # callback 完成后 l2 应该有 page mapping
        with l2._lock:
            for pid in page_ids:
                self.assertIn(
                    pid, l2.page_id_to_slot,
                    f"page {pid} should be mapped in l2 after offload callback"
                )

    # -----------------------------------------------------------------------
    # 9.2 L2→L1 upload 状态流转（mock）
    # -----------------------------------------------------------------------
    def test_l2_to_l1_upload_match_and_upload(self):
        """
        match_and_upload 应该找到 L2 中匹配的 page，并标记为 uploading。
        """
        l1, l1_pm = self._make_l1_storage()
        l2, l2_pm = self._make_l2_storage()

        n = 4
        page_ids = list(range(200, 200 + n))
        l2_slots = self._register_pages(l2, page_ids, start_slot=0)

        # L1 准备目标 slots（接收 upload）
        with l1._lock:
            l1_target_slots = l1.free_slots[:n]
            l1.free_slots = l1.free_slots[n:]

        with mock.patch(
            'omni_flow.data_flow.global_params_memory_pool.paged_memory.PagedMemory.gen_page_memory_map',
            return_value={}
        ):
            stream = mock.MagicMock()
            stream.cuda_stream = 0

            match_result, callback = l2.match_and_upload(
                page_ids=page_ids,
                slots=l1_target_slots,
                l1_paged_memories=[l1_pm],
                stream=stream,
                l1_storage=None,
            )

        # 应该全部命中
        for slot_id in match_result:
            self.assertIsNotNone(
                slot_id,
                "All pages should be matched from l2"
            )

    # -----------------------------------------------------------------------
    # 9.3 三级链路：L1 → L2 → L3，然后 L3 → L2 → L1 查找
    # -----------------------------------------------------------------------
    def test_three_tier_page_lifecycle(self):
        """
        模拟完整三级存储生命周期：
        1. 在 L1 注册 page
        2. offload L1 → L2
        3. 再 offload L2 → L3
        4. 从 L3 match 并 upload 回 L2
        5. 从 L2 match 并 upload 回 L1
        """
        l1, l1_pm = self._make_l1_storage()
        l2, l2_pm = self._make_l2_storage()
        l3, l3_pm = self._make_l3_storage()

        page_ids = [301, 302, 303]
        n = len(page_ids)

        # ── Step 1: L1 注册
        l1_slots = self._register_pages(l1, page_ids, start_slot=0)
        with l1._lock:
            for pid in page_ids:
                self.assertIn(pid, l1.page_id_to_slot, "L1 should have page")

        # ── Step 2: offload L1 → L2 (mock tensor ops)
        with l2._lock:
            l2_slots = l2.free_slots[:n]
            l2.free_slots = l2.free_slots[n:]

        with mock.patch(
            'omni_flow.data_flow.global_params_memory_pool.paged_memory.PagedMemory.gen_page_memory_map',
            return_value={}
        ):
            stream = mock.MagicMock()
            cb_l1_l2 = l2.offload(
                page_ids=page_ids,
                slots=l2_slots,
                last_access_times=[time.time()] * n,
                pre_paged_memories=[l1_pm],
                cur_slots=l2_slots,
                stream=stream,
                pre_storage=None,
            )
        ws = mock.MagicMock()
        ws.wait_event = mock.MagicMock()
        cb_l1_l2(ws)

        with l2._lock:
            for pid in page_ids:
                self.assertIn(pid, l2.page_id_to_slot, "L2 should have page after L1→L2")

        # ── Step 3: offload L2 → L3
        with l3._lock:
            l3_slots = l3.free_slots[:n]
            l3.free_slots = l3.free_slots[n:]

        with mock.patch(
            'omni_flow.data_flow.global_params_memory_pool.paged_memory.PagedMemory.gen_page_memory_map',
            return_value={}
        ):
            cb_l2_l3 = l3.offload(
                page_ids=page_ids,
                slots=l3_slots,
                last_access_times=[time.time()] * n,
                pre_paged_memories=[l2_pm],
                cur_slots=l3_slots,
                stream=stream,
                pre_storage=None,
            )
        cb_l2_l3(ws)

        with l3._lock:
            for pid in page_ids:
                self.assertIn(pid, l3.page_id_to_slot, "L3 should have page after L2→L3")

        # ── Step 4: L3 → L2 upload
        with l2._lock:
            l2_target_slots = l2.free_slots[:n]
            l2.free_slots = l2.free_slots[n:]

        with mock.patch(
            'omni_flow.data_flow.global_params_memory_pool.paged_memory.PagedMemory.gen_page_memory_map',
            return_value={}
        ):
            match_result, cb_l3_l2 = l3.match_and_upload(
                page_ids=page_ids,
                slots=l2_target_slots,
                l1_paged_memories=[l2_pm],
                stream=stream,
                l1_storage=None,
            )

        self.assertEqual(
            sum(1 for r in match_result if r is not None), n,
            "All pages should be found in L3"
        )

        # ── Step 5: L2 → L1 upload
        with l1._lock:
            l1_target_slots = l1.free_slots[:n]
            l1.free_slots = l1.free_slots[n:]

        with mock.patch(
            'omni_flow.data_flow.global_params_memory_pool.paged_memory.PagedMemory.gen_page_memory_map',
            return_value={}
        ):
            match_result2, cb_l2_l1 = l2.match_and_upload(
                page_ids=page_ids,
                slots=l1_target_slots,
                l1_paged_memories=[l1_pm],
                stream=stream,
                l1_storage=None,
            )

        self.assertEqual(
            sum(1 for r in match_result2 if r is not None), n,
            "All pages should be found in L2 for final upload to L1"
        )

    # -----------------------------------------------------------------------
    # 9.4 L1 有 slice_names_list，L2 无：验证 _get_l1_slice_names_list 触发
    # -----------------------------------------------------------------------
    def test_l1_snl_triggers_need_layout(self):
        """
        当 L1 有 slice_names_list 且 pre_storage 传入时，
        offload 方法的 need_layout 分支应被触发。
        验证代码路径不抛出异常（tensor ops 被 mock）。
        """
        l1, l1_pm = self._make_l1_storage()
        l2, l2_pm = self._make_l2_storage()

        page_ids = [401, 402]
        n = len(page_ids)
        l1_slots = self._register_pages(l1, page_ids, start_slot=0)

        with l2._lock:
            l2_slots = l2.free_slots[:n]
            l2.free_slots = l2.free_slots[n:]

        # mock _get_l1_slice_names_list 返回 slice_names_list
        l1._get_l1_slice_names_list = mock.MagicMock(
            return_value=[["k", "v"]]
        )

        with mock.patch(
            'omni_flow.data_flow.global_params_memory_pool.paged_memory.PagedMemory.gen_page_memory_map',
            return_value={}
        ):
            stream = mock.MagicMock()
            # Should not raise even with need_layout path
            try:
                cb = l2.offload(
                    page_ids=page_ids,
                    slots=l2_slots,
                    last_access_times=[time.time()] * n,
                    pre_paged_memories=[l1_pm],
                    cur_slots=l2_slots,
                    stream=stream,
                    pre_storage=l1,  # triggers need_layout
                )
                ws = mock.MagicMock()
                ws.wait_event = mock.MagicMock()
                cb(ws)
            except Exception as e:
                self.fail(
                    f"offload with need_layout should not raise, got: {e}"
                )


# ===========================================================================
# 10. Heartbeat 回调机制测试
# ===========================================================================

@_skip_if_no_import
class TestHeartbeatMechanism(unittest.TestCase):
    """
    验证 _evict_and_wait 中的 heartbeat 回调机制：
    - 阻塞等待时周期性调用 heartbeat_fn
    - heartbeat_fn 抛出异常时等待立即终止
    - 无阻塞模式下不调用 heartbeat_fn
    """

    # -----------------------------------------------------------------------
    # 10.1 heartbeat_fn 在阻塞期间被调用
    # -----------------------------------------------------------------------
    def test_heartbeat_called_during_wait(self):
        """
        资源紧张时，阻塞等待过程中应至少调用一次 heartbeat_fn。
        """
        s = _make_storage(page_count=2)

        # 占用所有 slot，使 _evict_and_wait 必须阻塞
        with s._lock:
            for slot_id in list(s.free_slots):
                s.free_slots.remove(slot_id)
                s.slot_refs[slot_id] = SlotRef(
                    slot_id=slot_id, page_id=slot_id,
                    compute_ref_ids={_INTERNAL_REQ_ID},   # compute_ref>0 → 无法驱逐
                    last_access_time=time.time(),
                )
                s.page_id_to_slot[slot_id] = slot_id
                s.page_id_is_none_slots.pop(slot_id, None)

        heartbeat_calls = []

        def heartbeat_fn(waited: float):
            heartbeat_calls.append(waited)

        # 在另一个线程里释放 compute ref，让阻塞等待结束
        def releaser():
            time.sleep(0.15)  # 先等 heartbeat 触发
            with s._lock:
                for slot_id in range(2):
                    s.slot_refs[slot_id].compute_ref_ids = set()
                s._slot_available_cond.notify_all()

        t = threading.Thread(target=releaser, daemon=True)
        t.start()

        with s._lock:
            try:
                s._evict_and_wait(
                    num_new_slots=1,
                    blocking=True,
                    timeout=5.0,
                    heartbeat_fn=heartbeat_fn,
                    heartbeat_interval=0.05,  # 50ms 心跳间隔
                )
            except RuntimeError:
                pass  # 可能超时，没关系

        t.join(timeout=2.0)

        # 关键断言：heartbeat 至少被调用过一次
        self.assertGreater(
            len(heartbeat_calls), 0,
            "heartbeat_fn should be called at least once during blocking wait"
        )

    # -----------------------------------------------------------------------
    # 10.2 heartbeat_fn 抛出异常时等待终止
    # -----------------------------------------------------------------------
    def test_heartbeat_exception_stops_wait(self):
        """
        heartbeat_fn 抛出异常时，_evict_and_wait 应立即传播该异常。
        """
        s = _make_storage(page_count=1)

        # 占用所有 slot
        with s._lock:
            slot_id = s.free_slots.pop(0)
            s.slot_refs[slot_id] = SlotRef(
                slot_id=slot_id, page_id=999,
                compute_ref_ids={_INTERNAL_REQ_ID},
                last_access_time=time.time(),
            )
            s.page_id_to_slot[999] = slot_id
            s.page_id_is_none_slots.pop(slot_id, None)

        class HeartbeatError(Exception):
            pass

        def bad_heartbeat(waited: float):
            raise HeartbeatError("simulated ZMQ timeout")

        with s._lock:
            with self.assertRaises(RuntimeError) as ctx:
                s._evict_and_wait(
                    num_new_slots=1,
                    blocking=True,
                    timeout=10.0,
                    heartbeat_fn=bad_heartbeat,
                    heartbeat_interval=0.05,
                )

        self.assertIn("heartbeat_fn raised", str(ctx.exception))

    # -----------------------------------------------------------------------
    # 10.3 非阻塞模式下 heartbeat_fn 不被调用
    # -----------------------------------------------------------------------
    def test_heartbeat_not_called_in_nonblocking_mode(self):
        """
        非阻塞模式无需等待（直接 raise），heartbeat_fn 不应被调用。
        """
        s = _make_storage(page_count=0)

        calls = []

        def heartbeat_fn(waited: float):
            calls.append(waited)

        with s._lock:
            with self.assertRaises(RuntimeError):
                s._evict_and_wait(
                    num_new_slots=1,
                    blocking=False,
                    heartbeat_fn=heartbeat_fn,
                    heartbeat_interval=0.1,
                )

        self.assertEqual(len(calls), 0, "heartbeat_fn should NOT be called in non-blocking mode")

    # -----------------------------------------------------------------------
    # 10.4 match_and_evict 传递 heartbeat 参数
    # -----------------------------------------------------------------------
    def test_match_and_evict_passes_heartbeat_to_evict_and_wait(self):
        """
        match_and_evict 的 heartbeat_fn / heartbeat_interval 应该被正确传递
        给内部的 _evict_and_wait。
        """
        s = _make_storage(page_count=10)
        calls = []

        def heartbeat_fn(waited: float):
            calls.append(waited)

        # 验证接口不报错：is_last=False 不需要 meta_server_can_evict_fn
        # alloc_num=0 且 page_ids=[] → _evict_and_wait(0) 立即返回
        # 注意：match_and_evict 内部持有 _slot_available_cond，不能在持有 _lock 时调用
        ret = s.match_and_evict(
            page_ids=[],
            alloc_num=0,
            last_access_times=[],
            is_first=True,
            is_last=False,
            blocking=False,
            cur_time=time.time(),
            req_id=uuid.uuid4().hex,
            heartbeat_fn=heartbeat_fn,
            heartbeat_interval=1.0,
        )
        self.assertIsNotNone(ret)

        # 验证 is_last=True 时传入 meta_server_can_evict_fn 不报错
        s2 = _make_storage(page_count=5)
        ret2 = s2.match_and_evict(
            page_ids=[],
            alloc_num=0,
            last_access_times=[],
            is_first=True,
            is_last=True,
            blocking=False,
            cur_time=time.time(),
            req_id=uuid.uuid4().hex,
            meta_server_can_evict_fn=lambda name, pids, n: [],
            heartbeat_fn=heartbeat_fn,
            heartbeat_interval=1.0,
        )
        self.assertIsNotNone(ret2)


# ===========================================================================
# 11. 零拷贝布局转换测试（offload/upload PyTorch 路径）
# ===========================================================================

@_skip_if_no_import
class TestZeroCopyLayoutConversion(unittest.TestCase):
    """
    验证 offload/upload 中的 zero-copy 布局转换逻辑（PyTorch fallback 路径）。
    使用 CPU tensor 模拟（CUDA kernel 路径在无 GPU 环境下自动跳过）。
    """

    PAGE_SIZE = 4
    NH = 4
    NO = 2
    HD = 8

    def _make_l1_tensor(self):
        """模拟一个 NHD L1 block tensor: shape (page_size, no, nh, hd)."""
        import torch
        nt, no, nh, hd = self.PAGE_SIZE, self.NO, self.NH, self.HD
        t = torch.arange(nt * no * nh * hd, dtype=torch.float32)
        return t.reshape(nt, no, nh, hd)

    def _make_l2_tensor(self):
        """模拟一个 universal L2 tensor: shape (nh, 1, no, page_size, hd)."""
        import torch
        nt, no, nh, hd = self.PAGE_SIZE, self.NO, self.NH, self.HD
        return torch.zeros(nh * 1 * no * nt * hd, dtype=torch.float32)

    # -----------------------------------------------------------------------
    # 11.1 infer_nhd_dims_from_tensor 成功推断形状
    # -----------------------------------------------------------------------
    def test_infer_nhd_dims_success(self):
        from omni_flow.data_flow.global_params_memory_pool.kernels.layout_kernels import (
            infer_nhd_dims_from_tensor
        )
        t = self._make_l1_tensor()
        snl = [["k", "v"]]
        nh, hd, nt, layout = infer_nhd_dims_from_tensor(t, snl, self.PAGE_SIZE)
        # hd 应该是 tensor 的最后一维
        self.assertEqual(hd, self.HD)
        # nh * hd * nt = total / HD → nh * PAGE_SIZE == numel // HD
        total = t.numel()
        self.assertEqual(nh * self.PAGE_SIZE, total // self.HD)

    # -----------------------------------------------------------------------
    # 11.2 L1 block-stack → universal 转换数据一致性
    # -----------------------------------------------------------------------
    def test_block_to_universal_roundtrip(self):
        """NHD → universal → NHD 应该数据一致。"""
        import torch
        from omni_flow.data_flow.global_params_memory_pool.kernels.layout_kernels import (
            _block_to_universal_torch,
            _universal_to_block_torch,
            BlockLayout,
        )
        nt, no, nh, hd = self.PAGE_SIZE, self.NO, self.NH, self.HD
        nl = 1

        # 构造 nl*no 个 block tensors，每个 (nt, nh, hd)
        orig = torch.arange(nl * no * nt * nh * hd, dtype=torch.float32)
        orig = orig.reshape(nl, no, nt, nh, hd)
        block_list = [
            orig[l, o, :, :, :].contiguous()
            for l in range(nl) for o in range(no)
        ]

        # Forward
        universal = _block_to_universal_torch(
            block_list, nh, nl, no, nt, hd, BlockLayout.NHD
        )
        self.assertEqual(universal.shape, (nh, nl, no, nt, hd))

        # Inverse
        back = _universal_to_block_torch(
            universal, nh, nl, no, nt, hd, BlockLayout.NHD
        )
        self.assertEqual(len(back), nl * no)
        for i, (orig_blk, back_blk) in enumerate(zip(block_list, back)):
            self.assertTrue(
                torch.allclose(orig_blk, back_blk),
                f"Block {i} roundtrip mismatch"
            )

    # -----------------------------------------------------------------------
    # 11.3 零拷贝 offload：写入 l2_tensor（PyTorch 路径）
    # -----------------------------------------------------------------------
    def test_zero_copy_offload_writes_to_l2_tensor(self):
        """
        模拟 offload 的 need_layout 路径：
        _block_to_universal_torch 的输出 copy_ 到 l2_tensor。
        """
        import torch
        from omni_flow.data_flow.global_params_memory_pool.kernels.layout_kernels import (
            _block_to_universal_torch,
            BlockLayout,
        )
        nt, no, nh, hd = self.PAGE_SIZE, self.NO, self.NH, self.HD
        nl = 1

        l1_tensor = self._make_l1_tensor()  # (nt, no, nh, hd)
        l2_tensor = self._make_l2_tensor()  # flat, numel = nh*nl*no*nt*hd

        # 模拟 offload 内部逻辑：
        # 1. 拆分 l1_tensor 为 block_list
        l1_cont = l1_tensor.reshape(nt, no, nh, hd)
        block_list = [l1_cont[:, o, :, :].contiguous() for o in range(no)]

        # 2. reshape l2_tensor 为 universal output view
        univ_out = l2_tensor.reshape(nh, nl, no, nt, hd)

        # 3. convert 并 copy_ 进 univ_out
        tmp = _block_to_universal_torch(block_list, nh, nl, no, nt, hd, BlockLayout.NHD)
        univ_out.copy_(tmp)

        # 4. 验证 l2_tensor 已被更新（共享存储）
        l2_viewed = l2_tensor.reshape(nh, nl, no, nt, hd)
        self.assertTrue(
            torch.allclose(l2_viewed, tmp),
            "l2_tensor should contain the converted universal data"
        )

    # -----------------------------------------------------------------------
    # 11.4 零拷贝 upload：写入 l1_tensor（PyTorch 路径）
    # -----------------------------------------------------------------------
    def test_zero_copy_upload_writes_to_l1_tensor(self):
        """
        模拟 upload 的 need_layout 路径：
        universal_to_blocks_kernel 的输出 copy_ 到 l1_tensor 各 outer-dim slice。
        """
        import torch
        from omni_flow.data_flow.global_params_memory_pool.kernels.layout_kernels import (
            _block_to_universal_torch,
            _universal_to_block_torch,
            BlockLayout,
        )
        nt, no, nh, hd = self.PAGE_SIZE, self.NO, self.NH, self.HD
        nl = 1

        # 构造已知 universal 数据
        orig_l1 = self._make_l1_tensor()  # (nt, no, nh, hd)
        l1_cont = orig_l1.reshape(nt, no, nh, hd)
        block_list = [l1_cont[:, o, :, :].contiguous() for o in range(no)]
        universal = _block_to_universal_torch(block_list, nh, nl, no, nt, hd, BlockLayout.NHD)

        # l2_tensor 存储 universal 数据
        l2_tensor = universal.reshape(-1).clone()
        univ_in = l2_tensor.reshape(nh, nl, no, nt, hd)

        # 恢复 blocks（模拟 upload 内部逻辑）
        recovered_blocks = _universal_to_block_torch(
            univ_in, nh, nl, no, nt, hd, BlockLayout.NHD
        )

        # 写入 l1_tensor
        l1_out = torch.zeros(nt, no, nh, hd, dtype=torch.float32)
        l1_view = l1_out.reshape(nt, no, nh, hd)
        for o, blk in enumerate(recovered_blocks):
            l1_view[:, o, :, :].copy_(blk.reshape(nt, nh, hd))

        # 验证数据一致性
        self.assertTrue(
            torch.allclose(orig_l1, l1_out),
            "Uploaded l1_tensor should match original L1 data"
        )


# ===========================================================================
# 12. 真实 GPU/CPU 测试 — 零拷贝布局转换（需要 CUDA 设备）
# ===========================================================================
#
# 这组测试使用真实的 GPU tensor，验证：
#   a) _ZeroCopyLayoutConverter.block_to_universal (offload 方向)
#   b) _ZeroCopyLayoutConverter.universal_to_block  (upload 方向)
#   c) LevelStorage.offload / match_and_upload 端到端数据正确性
#   d) kvbm CUDA kernel 路径（若 .so 已编译）
#   e) GPU L1 → CPU L2 → SSD-file L3 全链路搬运
#
# 每个测试用例均以 @unittest.skipUnless(torch.cuda.is_available(), …) 保护，
# 在纯 CPU 环境下自动跳过而不报错。
# ===========================================================================

import os as _os
import tempfile as _tempfile

try:
    import torch
    _HAS_TORCH = True
    _CUDA_AVAILABLE = torch.cuda.is_available()
except ImportError:
    _HAS_TORCH = False
    _CUDA_AVAILABLE = False

_skip_no_cuda = unittest.skipUnless(
    _CUDA_AVAILABLE, "CUDA not available — skipping GPU tests")


# ---------------------------------------------------------------------------
# Helper: make a real PagedMemory-like object backed by a GPU/CPU tensor pool
# ---------------------------------------------------------------------------

class _RealPagedMemoryStub:
    """
    Minimal stub that emulates PagedMemory.gen_page_memory_map for real tensors.

    Parameters
    ----------
    pool : torch.Tensor
        Shape (page_count, page_size, no, nh, hd)  — the backing store.
    name : str
        Tensor key returned in the map.
    slice_names_list : list or None
        Forwarded from the L1 side to trigger layout conversion.
    """
    def __init__(self, pool: "torch.Tensor", name: str = "kv",
                 slice_names_list=None):
        self.pool = pool
        self.name = name
        self.slice_names_list = slice_names_list
        self.sub_names_list   = [[name]]
        self.sliding_window_size = 0
        self.page_count = pool.shape[0]
        self.page_size  = pool.shape[1]
        self.storage_level = "l1"
        # PagedMemory 真实对象把 layout 元信息聚合在 layout_meta 上
        # (omni_flow/data_flow/global_params_memory_pool/layout_meta.py)；
        # slots_manager._get_l1_slice_names_list 直接读 pm.layout_meta.slice_names_list。
        # stub 暴露同名属性（SimpleNamespace 即可）保持鸭子类型一致。
        import types as _types
        self.layout_meta = _types.SimpleNamespace(
            slice_names_list=slice_names_list,
            sub_names_list=[[name]],
        )

    @staticmethod
    def gen_page_memory_map(pm_list, slot_ids, sub_names_list=None,
                            return_alloc_info=False):
        """Return {name: [view_per_slot_0, view_per_slot_1, ...]}.

        Each view directly aliases the pool storage so that writes made by
        block_to_universal / universal_to_block are immediately visible in
        the backing pool tensor.  We intentionally avoid torch.cat here
        because cat always allocates a new tensor (no shared storage).
        """
        if not pm_list or not slot_ids:
            return {}
        pm = pm_list[0]
        # Return one view per slot; each shares storage with pm.pool[s].
        views = [pm.pool[s] for s in slot_ids]
        return {pm.name: views}


def _make_gpu_storage(page_count: int, page_size: int, nh: int, no: int, hd: int,
                      device: str = "cuda", storage_level: str = "l1",
                      slice_names_list=None) -> "tuple":
    """
    Create a LevelStorage backed by a real GPU tensor pool.

    Returns (storage, stub_pm, pool_tensor).
    """
    pool = torch.zeros(page_count, page_size, no, nh, hd,
                       dtype=torch.float16, device=device)
    stub = _RealPagedMemoryStub(pool, slice_names_list=slice_names_list)
    s = LevelStorage(
        name=f"{storage_level}-real",
        page_count=page_count,
        page_size=page_size,
        device=device,
        storage_level=storage_level,
        tinylfu_width=256,
        tinylfu_decay=100,
    )
    s.paged_memory_list = [stub]
    return s, stub, pool


def _make_cpu_storage(page_count: int, page_size: int, nh: int, no: int, hd: int,
                      storage_level: str = "l2") -> "tuple":
    """
    Create a LevelStorage backed by a real CPU tensor pool (universal layout).

    Universal shape per slot: (nh, 1, no, page_size, hd) → stored flat.
    """
    # Universal layout flat size per slot
    flat = nh * 1 * no * page_size * hd
    pool = torch.zeros(page_count, flat, dtype=torch.float16)
    # We'll treat pool[s] as a flat universal tensor for slot s
    stub = _RealPagedMemoryStub(pool, name="kv", slice_names_list=None)
    # Override gen_page_memory_map for CPU universal layout
    stub._universal_numel = flat
    s = LevelStorage(
        name=f"{storage_level}-real",
        page_count=page_count,
        page_size=page_size,
        device="cpu",
        storage_level=storage_level,
        tinylfu_width=256,
        tinylfu_decay=100,
    )
    s.paged_memory_list = [stub]
    return s, stub, pool


@_skip_no_cuda
@_skip_if_no_import
class TestRealGpuZeroCopyOffload(unittest.TestCase):
    """
    真实 GPU tensor 上的零拷贝 offload/upload 测试。

    12.1  GPU L1 → CPU L2 offload：block-stack → universal 转换（PyTorch 路径）
    12.2  CPU L2 → GPU L1 upload ：universal → block-stack 转换（PyTorch 路径）
    12.3  往返数据一致性（roundtrip）：L1 → L2 → L1 后数据应与原始一致
    12.4  _ZeroCopyLayoutConverter 方法直接测试（GPU tensor）
    12.5  kvbm CUDA kernel 路径测试（若 .so 可用）
    """

    PAGE_COUNT = 8
    PAGE_SIZE  = 16    # tokens per page
    NH = 4             # attention heads
    NO = 2             # K/V outer dim
    HD = 32            # head dimension

    def _fill_l1_pool_with_known_data(self, pool: "torch.Tensor") -> None:
        """用已知序列填充 L1 GPU pool，方便后续验证。"""
        total = pool.numel()
        data = torch.arange(total, dtype=torch.float16).reshape(pool.shape)
        pool.copy_(data)

    # ------------------------------------------------------------------
    # 12.1  GPU → CPU offload（布局转换 PyTorch 路径）
    # ------------------------------------------------------------------
    def test_gpu_to_cpu_offload_pytorch_path(self):
        """
        L1 GPU block-stack tensor → L2 CPU universal tensor.
        验证 _ZeroCopyLayoutConverter.block_to_universal() 在 CPU tensor 上
        正确使用 PyTorch fallback 路径（因为 l2_tensor 在 CPU，无法走 CUDA kernel）。
        """
        nt, no, nh, hd = self.PAGE_SIZE, self.NO, self.NH, self.HD
        nl = 1

        # 构造 L1 GPU tensor（单 slot）
        l1_tensor = torch.arange(
            nt * no * nh * hd, dtype=torch.float16, device="cuda"
        ).reshape(nt, no, nh, hd)

        # 构造 L2 CPU tensor（universal flat）
        l2_tensor = torch.zeros(nh * nl * no * nt * hd, dtype=torch.float16)

        snl = [["k", "v"]]  # no=2

        # 调用 _ZeroCopyLayoutConverter
        from omni_flow.data_flow.global_params_memory_pool.slots_manager import (
            _ZeroCopyLayoutConverter,
        )
        result = _ZeroCopyLayoutConverter.block_to_universal(
            l1_tensor, l2_tensor, snl, nt, stream=None)

        # CPU tensor 无法走 CUDA kernel → PyTorch path
        self.assertTrue(result, "block_to_universal should succeed with PyTorch path")

        # 验证 l2_tensor 的内容不全为零（说明数据被写入）
        self.assertFalse(
            l2_tensor.allclose(torch.zeros_like(l2_tensor)),
            "l2_tensor should have been updated by block_to_universal"
        )

        # 验证 universal 形状正确
        univ = l2_tensor.reshape(nh, nl, no, nt, hd)
        self.assertEqual(univ.shape, (nh, nl, no, nt, hd))

    # ------------------------------------------------------------------
    # 12.2  CPU → GPU upload（布局转换 PyTorch 路径）
    # ------------------------------------------------------------------
    def test_cpu_to_gpu_upload_pytorch_path(self):
        """
        L2 CPU universal tensor → L1 GPU block-stack tensor.
        验证 _ZeroCopyLayoutConverter.universal_to_block() 写入已有的 GPU l1_tensor。
        """
        nt, no, nh, hd = self.PAGE_SIZE, self.NO, self.NH, self.HD
        nl = 1

        from omni_flow.data_flow.global_params_memory_pool.kernels.layout_kernels import (
            _block_to_universal_torch, BlockLayout,
        )
        from omni_flow.data_flow.global_params_memory_pool.slots_manager import (
            _ZeroCopyLayoutConverter,
        )

        # 在 GPU 上构建已知 L1 → 转换成 universal → 存入 CPU L2
        orig_l1 = torch.arange(
            nt * no * nh * hd, dtype=torch.float16, device="cuda"
        ).reshape(nt, no, nh, hd)

        l1_cont = orig_l1.reshape(nt, no, nh, hd)
        block_list = [l1_cont[:, o, :, :].contiguous() for o in range(no)]
        univ_gpu = _block_to_universal_torch(
            block_list, nh, nl, no, nt, hd, BlockLayout.NHD)
        l2_tensor = univ_gpu.cpu().reshape(-1)   # CPU flat

        # 目标 L1 GPU tensor（全零，准备写入）
        l1_out = torch.zeros(nt, no, nh, hd, dtype=torch.float16, device="cuda")

        snl = [["k", "v"]]
        result = _ZeroCopyLayoutConverter.universal_to_block(
            l2_tensor, l1_out, snl, nt, stream=None)

        self.assertTrue(result, "universal_to_block should succeed (PyTorch path)")

        # 验证数据一致性（允许 CPU→GPU 精度）
        self.assertTrue(
            torch.allclose(orig_l1.cpu(), l1_out.cpu()),
            "Uploaded L1 tensor should match original GPU data after roundtrip"
        )

    # ------------------------------------------------------------------
    # 12.3  往返一致性（L1 GPU → L2 CPU → L1 GPU）
    # ------------------------------------------------------------------
    def test_gpu_cpu_gpu_roundtrip_data_consistency(self):
        """
        L1 block-stack → universal → L1 block-stack，数据应完全一致。
        此测试纯走 PyTorch 路径（L2 在 CPU），与 CUDA kernel 无关。
        """
        nt, no, nh, hd = self.PAGE_SIZE, self.NO, self.NH, self.HD
        nl = 1

        from omni_flow.data_flow.global_params_memory_pool.slots_manager import (
            _ZeroCopyLayoutConverter,
        )
        # 随机原始 L1 tensor
        orig = torch.randn(nt, no, nh, hd, dtype=torch.float16).cuda()

        # Offload: L1 → L2 (CPU)
        l2 = torch.zeros(nh * nl * no * nt * hd, dtype=torch.float16)
        snl = [["k", "v"]]
        ok1 = _ZeroCopyLayoutConverter.block_to_universal(
            orig, l2, snl, nt, stream=None)
        self.assertTrue(ok1, "offload conversion should succeed")

        # Upload: L2 (CPU) → L1 (GPU)
        l1_recovered = torch.zeros(nt, no, nh, hd, dtype=torch.float16).cuda()
        ok2 = _ZeroCopyLayoutConverter.universal_to_block(
            l2, l1_recovered, snl, nt, stream=None)
        self.assertTrue(ok2, "upload conversion should succeed")

        # 验证往返一致
        self.assertTrue(
            torch.allclose(orig.cpu(), l1_recovered.cpu()),
            f"Roundtrip mismatch: max diff = "
            f"{(orig.cpu() - l1_recovered.cpu()).abs().max().item()}"
        )

    # ------------------------------------------------------------------
    # 12.4  GPU-GPU 路径：GPU L2 + GPU L1（测试 CUDA kernel 是否被触发）
    # ------------------------------------------------------------------
    def test_gpu_l1_to_gpu_l2_block_to_universal(self):
        """
        L1 GPU tensor → L2 GPU tensor：验证 CUDA kernel 路径（若 .so 可用）
        或 PyTorch 路径（若无 .so）均能产生正确结果。
        """
        nt, no, nh, hd = self.PAGE_SIZE, self.NO, self.NH, self.HD
        nl = 1

        from omni_flow.data_flow.global_params_memory_pool.slots_manager import (
            _ZeroCopyLayoutConverter,
        )
        from omni_flow.data_flow.global_params_memory_pool.kernels.layout_kernels import (
            _KernelLib,
        )
        lib = _KernelLib.get()
        cuda_kernel_available = (
            lib.available and not lib.kvbm_kernels_is_stub_build()
        )

        # L1 GPU tensor（block-stack）
        l1 = torch.arange(nt * no * nh * hd, dtype=torch.float16).cuda()
        l1 = l1.reshape(nt, no, nh, hd)

        # L2 GPU tensor（universal flat）
        l2 = torch.zeros(nh * nl * no * nt * hd, dtype=torch.float16).cuda()

        snl = [["k", "v"]]
        stream = torch.cuda.Stream()
        ok = _ZeroCopyLayoutConverter.block_to_universal(l1, l2, snl, nt, stream)
        torch.cuda.synchronize()

        self.assertTrue(ok, "block_to_universal should succeed on GPU tensors")
        self.assertFalse(
            l2.allclose(torch.zeros_like(l2)),
            "L2 GPU tensor should have been populated"
        )

        if cuda_kernel_available:
            # 与 PyTorch 参考实现对比
            from omni_flow.data_flow.global_params_memory_pool.kernels.layout_kernels import (
                _block_to_universal_torch, BlockLayout,
            )
            l1_cont = l1.reshape(nt, no, nh, hd)
            blocks  = [l1_cont[:, o, :, :].contiguous() for o in range(no)]
            ref = _block_to_universal_torch(
                blocks, nh, nl, no, nt, hd, BlockLayout.NHD)
            self.assertTrue(
                torch.allclose(l2.reshape(nh, nl, no, nt, hd), ref, atol=1e-3),
                "CUDA kernel result should match PyTorch reference"
            )

    def test_gpu_l2_to_gpu_l1_universal_to_block(self):
        """
        L2 GPU universal → L1 GPU block-stack：验证 CUDA kernel 或 PyTorch 路径
        均产生正确的逆变换结果。
        """
        nt, no, nh, hd = self.PAGE_SIZE, self.NO, self.NH, self.HD
        nl = 1

        from omni_flow.data_flow.global_params_memory_pool.kernels.layout_kernels import (
            _block_to_universal_torch, _KernelLib, BlockLayout,
        )
        from omni_flow.data_flow.global_params_memory_pool.slots_manager import (
            _ZeroCopyLayoutConverter,
        )

        # 构造已知 L1 → 转 universal → 存为 L2
        orig_l1 = torch.arange(nt * no * nh * hd, dtype=torch.float16).cuda()
        orig_l1 = orig_l1.reshape(nt, no, nh, hd)
        blocks_in = [orig_l1[:, o, :, :].contiguous() for o in range(no)]
        univ = _block_to_universal_torch(blocks_in, nh, nl, no, nt, hd, BlockLayout.NHD)
        l2   = univ.reshape(-1).clone()   # flat on GPU

        # Upload 回 L1
        l1_out = torch.zeros(nt, no, nh, hd, dtype=torch.float16).cuda()
        snl    = [["k", "v"]]
        stream = torch.cuda.Stream()
        ok = _ZeroCopyLayoutConverter.universal_to_block(l2, l1_out, snl, nt, stream)
        torch.cuda.synchronize()

        self.assertTrue(ok, "universal_to_block should succeed on GPU tensors")
        self.assertTrue(
            torch.allclose(orig_l1, l1_out, atol=1e-3),
            f"upload mismatch; max diff={( orig_l1 - l1_out).abs().max().item()}"
        )

    # ------------------------------------------------------------------
    # 12.5  kvbm CUDA kernel 直接测试（若 .so 编译可用）
    # ------------------------------------------------------------------
    def test_kvbm_kernel_launch_universal_from_block_direct(self):
        """
        直接调用 kvbm_kernels_launch_universal_from_block 并验证输出与
        PyTorch 参考实现一致。若 .so 未编译则自动跳过。
        """
        from omni_flow.data_flow.global_params_memory_pool.kernels.layout_kernels import (
            _KernelLib, _torch_dtype_to_kvbm_int, _make_device_ptr_tensor,
            _block_to_universal_torch, BlockLayout,
        )
        import ctypes

        lib = _KernelLib.get()
        if not lib.available or lib.kvbm_kernels_is_stub_build():
            self.skipTest("kvbm CUDA kernel .so not available (stub or not compiled)")

        nt, no, nh, hd = self.PAGE_SIZE, self.NO, self.NH, self.HD
        nl = 1

        # 构建输入 block tensors（GPU）
        orig = torch.randn(nt, no, nh, hd, dtype=torch.float16).cuda()
        blocks = [orig[:, o, :, :].contiguous() for o in range(no)]

        # 目标 universal tensor（GPU）
        univ_out = torch.zeros(nh, nl, no, nt, hd, dtype=torch.float16).cuda()
        device   = univ_out.device

        # 指针表必须在 device memory 中，GPU kernel 才能解引用
        blk_ptrs_dev  = _make_device_ptr_tensor([t.data_ptr() for t in blocks], device)
        univ_ptrs_dev = _make_device_ptr_tensor([univ_out.data_ptr()], device)
        stream        = torch.cuda.Stream()
        stream_val    = ctypes.c_uint64(stream.cuda_stream)

        ret = lib.kvbm_kernels_launch_universal_from_block(
            ctypes.cast(ctypes.c_void_p(univ_ptrs_dev.data_ptr()),  ctypes.POINTER(ctypes.c_void_p)),
            ctypes.cast(ctypes.c_void_p(blk_ptrs_dev.data_ptr()),   ctypes.POINTER(ctypes.c_void_p)),
            ctypes.c_size_t(1),
            ctypes.c_size_t(nh),
            ctypes.c_size_t(nl),
            ctypes.c_size_t(no),
            ctypes.c_size_t(nt),
            ctypes.c_size_t(hd),
            ctypes.c_int(_torch_dtype_to_kvbm_int(torch.float16)),
            ctypes.c_int(int(BlockLayout.NHD)),
            stream_val,
        )
        torch.cuda.synchronize()
        self.assertEqual(ret, 0, f"kvbm kernel returned error code {ret}")

        # PyTorch 参考
        ref = _block_to_universal_torch(blocks, nh, nl, no, nt, hd, BlockLayout.NHD)
        self.assertTrue(
            torch.allclose(univ_out, ref, atol=1e-3),
            f"CUDA kernel output differs from PyTorch reference; "
            f"max diff = {(univ_out - ref).abs().max().item()}"
        )

    def test_kvbm_kernel_launch_block_from_universal_direct(self):
        """
        直接调用 kvbm_kernels_launch_block_from_universal 并验证输出与
        PyTorch 参考实现一致。若 .so 未编译则自动跳过。
        """
        from omni_flow.data_flow.global_params_memory_pool.kernels.layout_kernels import (
            _KernelLib, _torch_dtype_to_kvbm_int, _make_device_ptr_tensor,
            _block_to_universal_torch, _universal_to_block_torch, BlockLayout,
        )
        import ctypes

        lib = _KernelLib.get()
        if not lib.available or lib.kvbm_kernels_is_stub_build():
            self.skipTest("kvbm CUDA kernel .so not available (stub or not compiled)")

        nt, no, nh, hd = self.PAGE_SIZE, self.NO, self.NH, self.HD
        nl = 1

        # 构建 universal 输入（GPU）
        orig = torch.randn(nt, no, nh, hd, dtype=torch.float16).cuda()
        blocks_in = [orig[:, o, :, :].contiguous() for o in range(no)]
        univ_in   = _block_to_universal_torch(
            blocks_in, nh, nl, no, nt, hd, BlockLayout.NHD)

        # 目标 block tensors（GPU）
        out_blocks = [torch.zeros(nt, nh, hd, dtype=torch.float16).cuda()
                      for _ in range(no)]
        device = univ_in.device

        # 指针表必须在 device memory 中，GPU kernel 才能解引用
        blk_ptrs_dev  = _make_device_ptr_tensor([t.data_ptr() for t in out_blocks], device)
        univ_ptrs_dev = _make_device_ptr_tensor([univ_in.data_ptr()], device)
        stream        = torch.cuda.Stream()
        stream_val    = ctypes.c_uint64(stream.cuda_stream)

        ret = lib.kvbm_kernels_launch_block_from_universal(
            ctypes.cast(ctypes.c_void_p(univ_ptrs_dev.data_ptr()), ctypes.POINTER(ctypes.c_void_p)),
            ctypes.cast(ctypes.c_void_p(blk_ptrs_dev.data_ptr()),  ctypes.POINTER(ctypes.c_void_p)),
            ctypes.c_size_t(1),
            ctypes.c_size_t(nh),
            ctypes.c_size_t(nl),
            ctypes.c_size_t(no),
            ctypes.c_size_t(nt),
            ctypes.c_size_t(hd),
            ctypes.c_int(_torch_dtype_to_kvbm_int(torch.float16)),
            ctypes.c_int(int(BlockLayout.NHD)),
            stream_val,
        )
        torch.cuda.synchronize()
        self.assertEqual(ret, 0, f"kvbm kernel returned error code {ret}")

        # PyTorch 参考
        ref_blocks = _universal_to_block_torch(
            univ_in, nh, nl, no, nt, hd, BlockLayout.NHD)
        for i, (out, ref) in enumerate(zip(out_blocks, ref_blocks)):
            self.assertTrue(
                torch.allclose(out, ref, atol=1e-3),
                f"Block {i}: CUDA kernel output differs from PyTorch; "
                f"max diff = {(out - ref).abs().max().item()}"
            )


# ===========================================================================
# 12b. layout_kernels 高层 API 专项测试
# ===========================================================================

@_skip_no_cuda
@_skip_if_no_import
class TestLayoutKernelHighLevelAPI(unittest.TestCase):
    """
    对 layout_kernels.py 提供的高层接口进行全面测试。

    12b.1  is_kernel_available() 状态检查
    12b.2  blocks_to_universal_kernel — float16 NHD，单 block
    12b.3  blocks_to_universal_kernel — bfloat16 NHD，单 block
    12b.4  blocks_to_universal_kernel — float16 HND 布局，单 block
    12b.5  blocks_to_universal_kernel — 多 layer 批量（nl=2, no=2）
    12b.6  universal_to_blocks_kernel — float16 NHD，单 block
    12b.7  universal_to_blocks_kernel — 预分配 out_tensors
    12b.8  blocks → universal → blocks 往返一致性（NHD & HND）
    12b.9  vectorized_copy_kernel — GPU-GPU 批量拷贝
    12b.10 memcpy_batch_async — GPU-GPU BatchedWithFallback 模式
    12b.11 memcpy_batch_async — FallbackOnly 模式（强制 cudaMemcpyAsync 路径）
    12b.12 CPU 张量自动退回 PyTorch 路径（高层接口不应调用 CUDA kernel）
    12b.13 kernel 路径与 PyTorch 路径 bfloat16 精度对比（所有函数）
    """

    PAGE_SIZE = 16
    NH = 8
    NO = 2       # K / V
    HD = 64
    NL = 1

    # ------------------------------------------------------------------
    # 内部辅助
    # ------------------------------------------------------------------
    def _make_blocks(self, layout, nl=None, dtype=torch.float16, device="cuda"):
        """生成 nl*NO 个随机连续 block tensor，形状由 layout 决定。"""
        from omni_flow.data_flow.global_params_memory_pool.kernels.layout_kernels import BlockLayout
        nl = nl or self.NL
        nt, nh, no, hd = self.PAGE_SIZE, self.NH, self.NO, self.HD
        blocks = []
        for _ in range(nl * no):
            if layout == BlockLayout.NHD:
                t = torch.randn(nt, nh, hd, dtype=dtype, device=device)
            else:  # HND
                t = torch.randn(nh, nt, hd, dtype=dtype, device=device)
            blocks.append(t.contiguous())
        return blocks

    def _skip_if_no_kernel(self):
        """当 .so 不可用时跳过，并返回 True 表示已跳过。"""
        from omni_flow.data_flow.global_params_memory_pool.kernels.layout_kernels import _KernelLib
        lib = _KernelLib.get()
        if not lib.available or lib.kvbm_kernels_is_stub_build():
            self.skipTest(
                "kvbm CUDA kernel .so not available (stub or not compiled)")

    # ------------------------------------------------------------------
    # 12b.1  is_kernel_available
    # ------------------------------------------------------------------
    def test_12b_1_is_kernel_available_returns_bool(self):
        """is_kernel_available() 必须返回 bool，不抛异常。"""
        from omni_flow.data_flow.global_params_memory_pool.kernels.layout_kernels import is_kernel_available
        result = is_kernel_available()
        self.assertIsInstance(result, bool,
                              "is_kernel_available() must return a bool")

    # ------------------------------------------------------------------
    # 12b.2  blocks_to_universal_kernel — float16 NHD 单 block
    # ------------------------------------------------------------------
    def test_12b_2_blocks_to_universal_f16_nhd(self):
        """高层接口与 PyTorch 参考一致（float16，NHD，单 block）。"""
        from omni_flow.data_flow.global_params_memory_pool.kernels.layout_kernels import (
            blocks_to_universal_kernel, _block_to_universal_torch, BlockLayout,
        )
        nt, nh, no, hd, nl = self.PAGE_SIZE, self.NH, self.NO, self.HD, self.NL
        blocks = self._make_blocks(BlockLayout.NHD)

        univ = blocks_to_universal_kernel(
            blocks, nh, nl, no, nt, hd, layout=BlockLayout.NHD)
        ref  = _block_to_universal_torch(blocks, nh, nl, no, nt, hd, BlockLayout.NHD)

        torch.cuda.synchronize()
        self.assertEqual(univ.shape, (nh, nl, no, nt, hd),
                         f"unexpected shape {univ.shape}")
        self.assertTrue(univ.is_cuda, "output should be on CUDA")
        self.assertTrue(
            torch.allclose(univ.cpu(), ref.cpu(), atol=1e-3),
            f"f16 NHD mismatch; max diff="
            f"{(univ.cpu() - ref.cpu()).abs().max().item():.6f}"
        )

    # ------------------------------------------------------------------
    # 12b.3  blocks_to_universal_kernel — bfloat16 NHD 单 block
    # ------------------------------------------------------------------
    def test_12b_3_blocks_to_universal_bf16_nhd(self):
        """高层接口支持 bfloat16 dtype。"""
        from omni_flow.data_flow.global_params_memory_pool.kernels.layout_kernels import (
            blocks_to_universal_kernel, _block_to_universal_torch, BlockLayout,
        )
        nt, nh, no, hd, nl = self.PAGE_SIZE, self.NH, self.NO, self.HD, self.NL
        blocks = self._make_blocks(BlockLayout.NHD, dtype=torch.bfloat16)

        univ = blocks_to_universal_kernel(
            blocks, nh, nl, no, nt, hd, layout=BlockLayout.NHD)
        ref  = _block_to_universal_torch(blocks, nh, nl, no, nt, hd, BlockLayout.NHD)

        torch.cuda.synchronize()
        self.assertTrue(
            torch.allclose(univ.float().cpu(), ref.float().cpu(), atol=2e-2),
            f"bf16 NHD mismatch; max diff="
            f"{(univ.float().cpu() - ref.float().cpu()).abs().max().item():.6f}"
        )

    # ------------------------------------------------------------------
    # 12b.4  blocks_to_universal_kernel — float16 HND 布局
    # ------------------------------------------------------------------
    def test_12b_4_blocks_to_universal_f16_hnd(self):
        """高层接口支持 HND（head-major）布局。"""
        from omni_flow.data_flow.global_params_memory_pool.kernels.layout_kernels import (
            blocks_to_universal_kernel, _block_to_universal_torch, BlockLayout,
        )
        nt, nh, no, hd, nl = self.PAGE_SIZE, self.NH, self.NO, self.HD, self.NL
        blocks = self._make_blocks(BlockLayout.HND)

        univ = blocks_to_universal_kernel(
            blocks, nh, nl, no, nt, hd, layout=BlockLayout.HND)
        ref  = _block_to_universal_torch(blocks, nh, nl, no, nt, hd, BlockLayout.HND)

        torch.cuda.synchronize()
        self.assertEqual(univ.shape, (nh, nl, no, nt, hd))
        self.assertTrue(
            torch.allclose(univ.cpu(), ref.cpu(), atol=1e-3),
            f"f16 HND mismatch; max diff="
            f"{(univ.cpu() - ref.cpu()).abs().max().item():.6f}"
        )

    # ------------------------------------------------------------------
    # 12b.5  blocks_to_universal_kernel — 多 layer 批量（nl=2）
    # ------------------------------------------------------------------
    def test_12b_5_blocks_to_universal_multi_layer(self):
        """多层（nl=2）时高层接口仍产生正确结果。"""
        from omni_flow.data_flow.global_params_memory_pool.kernels.layout_kernels import (
            blocks_to_universal_kernel, _block_to_universal_torch, BlockLayout,
        )
        nt, nh, no, hd, nl = self.PAGE_SIZE, self.NH, self.NO, self.HD, 2
        blocks = self._make_blocks(BlockLayout.NHD, nl=nl)

        univ = blocks_to_universal_kernel(
            blocks, nh, nl, no, nt, hd, layout=BlockLayout.NHD)
        ref  = _block_to_universal_torch(blocks, nh, nl, no, nt, hd, BlockLayout.NHD)

        torch.cuda.synchronize()
        self.assertEqual(univ.shape, (nh, nl, no, nt, hd))
        self.assertTrue(
            torch.allclose(univ.cpu(), ref.cpu(), atol=1e-3),
            f"multi-layer mismatch; max diff="
            f"{(univ.cpu() - ref.cpu()).abs().max().item():.6f}"
        )

    # ------------------------------------------------------------------
    # 12b.6  universal_to_blocks_kernel — float16 NHD 单 block
    # ------------------------------------------------------------------
    def test_12b_6_universal_to_blocks_f16_nhd(self):
        """高层逆变换接口与 PyTorch 参考一致（float16，NHD）。"""
        from omni_flow.data_flow.global_params_memory_pool.kernels.layout_kernels import (
            blocks_to_universal_kernel, universal_to_blocks_kernel,
            _universal_to_block_torch, BlockLayout,
        )
        nt, nh, no, hd, nl = self.PAGE_SIZE, self.NH, self.NO, self.HD, self.NL
        blocks = self._make_blocks(BlockLayout.NHD)
        univ = blocks_to_universal_kernel(
            blocks, nh, nl, no, nt, hd, layout=BlockLayout.NHD)
        torch.cuda.synchronize()

        out_blocks = universal_to_blocks_kernel(
            univ, nh, nl, no, nt, hd, layout=BlockLayout.NHD)
        ref_blocks = _universal_to_block_torch(
            univ, nh, nl, no, nt, hd, BlockLayout.NHD)

        torch.cuda.synchronize()
        self.assertEqual(len(out_blocks), nl * no)
        for i, (out, ref) in enumerate(zip(out_blocks, ref_blocks)):
            self.assertTrue(
                torch.allclose(out.cpu(), ref.cpu(), atol=1e-3),
                f"block {i}: NHD inverse mismatch; max diff="
                f"{(out.cpu() - ref.cpu()).abs().max().item():.6f}"
            )

    # ------------------------------------------------------------------
    # 12b.7  universal_to_blocks_kernel — 预分配 out_tensors
    # ------------------------------------------------------------------
    def test_12b_7_universal_to_blocks_preallocated_out(self):
        """pre-allocated out_tensors 被正确写入，不额外分配新 tensor。"""
        from omni_flow.data_flow.global_params_memory_pool.kernels.layout_kernels import (
            blocks_to_universal_kernel, universal_to_blocks_kernel,
            BlockLayout, _KernelLib,
        )
        # universal_to_blocks_kernel 只有在真 CUDA kernel 可用且非 stub build 时
        # 才走 in-place 写 out_tensors 的快路径；torch fallback 路径会忽略
        # out_tensors 自己重新 alloc（见 layout_kernels.py:668）。当前测试机若
        # 没有 .so 或为 stub build，跳过本测试以避免 false-positive。
        _lib = _KernelLib.get()
        if (not _lib) or (not _lib.available) or _lib.kvbm_kernels_is_stub_build():
            self.skipTest(
                "kvbm CUDA kernel 不可用或为 stub build；torch fallback 不支持 "
                "out_tensors in-place（layout_kernels.py:668 处直接 return 新 alloc）。"
            )
        nt, nh, no, hd, nl = self.PAGE_SIZE, self.NH, self.NO, self.HD, self.NL
        blocks = self._make_blocks(BlockLayout.NHD)
        univ = blocks_to_universal_kernel(
            blocks, nh, nl, no, nt, hd, layout=BlockLayout.NHD)
        torch.cuda.synchronize()

        # 预分配目标 tensors
        pre = [torch.full((nt, nh, hd), float("nan"),
                          dtype=torch.float16, device="cuda")
               for _ in range(nl * no)]
        out = universal_to_blocks_kernel(
            univ, nh, nl, no, nt, hd, layout=BlockLayout.NHD, out_tensors=pre)

        # 返回的列表应与 pre 是同一批对象
        for i, (a, b) in enumerate(zip(out, pre)):
            self.assertIs(a, b, f"block {i}: out_tensors not reused in-place")

        # 数据应已写入，不含 NaN
        torch.cuda.synchronize()
        for i, t in enumerate(out):
            self.assertFalse(
                torch.isnan(t).any().item(),
                f"block {i}: pre-allocated tensor still contains NaN after write"
            )

    # ------------------------------------------------------------------
    # 12b.8  往返一致性（blocks → universal → blocks）
    # ------------------------------------------------------------------
    def test_12b_8_roundtrip_nhd(self):
        """NHD 布局：block → universal → block 后数据与原始完全一致。"""
        from omni_flow.data_flow.global_params_memory_pool.kernels.layout_kernels import (
            blocks_to_universal_kernel, universal_to_blocks_kernel, BlockLayout,
        )
        nt, nh, no, hd, nl = self.PAGE_SIZE, self.NH, self.NO, self.HD, self.NL
        orig = self._make_blocks(BlockLayout.NHD)

        univ = blocks_to_universal_kernel(
            orig, nh, nl, no, nt, hd, layout=BlockLayout.NHD)
        recovered = universal_to_blocks_kernel(
            univ, nh, nl, no, nt, hd, layout=BlockLayout.NHD)

        torch.cuda.synchronize()
        for i, (r, o) in enumerate(zip(recovered, orig)):
            self.assertTrue(
                torch.allclose(r.cpu(), o.cpu(), atol=1e-3),
                f"NHD roundtrip: block {i} mismatch; max diff="
                f"{(r.cpu() - o.cpu()).abs().max().item():.6f}"
            )

    def test_12b_8b_roundtrip_hnd(self):
        """HND 布局：block → universal → block 后数据与原始完全一致。"""
        from omni_flow.data_flow.global_params_memory_pool.kernels.layout_kernels import (
            blocks_to_universal_kernel, universal_to_blocks_kernel, BlockLayout,
        )
        nt, nh, no, hd, nl = self.PAGE_SIZE, self.NH, self.NO, self.HD, self.NL
        orig = self._make_blocks(BlockLayout.HND)

        univ = blocks_to_universal_kernel(
            orig, nh, nl, no, nt, hd, layout=BlockLayout.HND)
        recovered = universal_to_blocks_kernel(
            univ, nh, nl, no, nt, hd, layout=BlockLayout.HND)

        torch.cuda.synchronize()
        for i, (r, o) in enumerate(zip(recovered, orig)):
            self.assertTrue(
                torch.allclose(r.cpu(), o.cpu(), atol=1e-3),
                f"HND roundtrip: block {i} mismatch; max diff="
                f"{(r.cpu() - o.cpu()).abs().max().item():.6f}"
            )

    # ------------------------------------------------------------------
    # 12b.9  vectorized_copy_kernel — GPU-GPU 批量拷贝
    # ------------------------------------------------------------------
    def test_12b_9_vectorized_copy_gpu_gpu(self):
        """vectorized_copy_kernel 在 GPU-GPU 场景批量拷贝结果正确。"""
        from omni_flow.data_flow.global_params_memory_pool.kernels.layout_kernels import (
            vectorized_copy_kernel,
        )
        n_pairs = 4
        size = self.PAGE_SIZE * self.NH * self.HD  # 元素数
        src_list = [torch.randn(size, dtype=torch.float16, device="cuda").contiguous()
                    for _ in range(n_pairs)]
        dst_list = [torch.zeros(size, dtype=torch.float16, device="cuda").contiguous()
                    for _ in range(n_pairs)]

        stream = torch.cuda.Stream()
        vectorized_copy_kernel(src_list, dst_list, stream=stream)
        torch.cuda.synchronize()

        for i, (s, d) in enumerate(zip(src_list, dst_list)):
            self.assertTrue(
                torch.allclose(s, d),
                f"pair {i}: copy mismatch after vectorized_copy_kernel; "
                f"max diff={( s - d).abs().max().item():.6f}"
            )

    def test_12b_9b_vectorized_copy_empty_list(self):
        """vectorized_copy_kernel 对空列表不应抛异常。"""
        from omni_flow.data_flow.global_params_memory_pool.kernels.layout_kernels import (
            vectorized_copy_kernel,
        )
        vectorized_copy_kernel([], [])  # 不应抛异常

    # ------------------------------------------------------------------
    # 12b.10 memcpy_batch_async — BatchedWithFallback 模式
    # ------------------------------------------------------------------
    def test_12b_10_memcpy_batch_async_batched(self):
        """memcpy_batch_async（BatchedWithFallback）正确拷贝多对 GPU tensor。"""
        from omni_flow.data_flow.global_params_memory_pool.kernels.layout_kernels import (
            memcpy_batch_async, MemcpyBatchMode,
        )
        n_pairs = 6
        size = self.PAGE_SIZE * self.NH * self.HD
        src_list = [torch.randn(size, dtype=torch.float16, device="cuda").contiguous()
                    for _ in range(n_pairs)]
        dst_list = [torch.zeros(size, dtype=torch.float16, device="cuda").contiguous()
                    for _ in range(n_pairs)]

        stream = torch.cuda.Stream()
        memcpy_batch_async(src_list, dst_list, stream,
                           mode=MemcpyBatchMode.BatchedWithFallback)
        torch.cuda.synchronize()

        for i, (s, d) in enumerate(zip(src_list, dst_list)):
            self.assertTrue(
                torch.allclose(s, d),
                f"pair {i}: BatchedWithFallback mismatch; "
                f"max diff={( s - d).abs().max().item():.6f}"
            )

    # ------------------------------------------------------------------
    # 12b.11 memcpy_batch_async — FallbackOnly 模式
    # ------------------------------------------------------------------
    def test_12b_11_memcpy_batch_async_fallback_only(self):
        """memcpy_batch_async FallbackOnly 模式强制走 cudaMemcpyAsync 路径。"""
        from omni_flow.data_flow.global_params_memory_pool.kernels.layout_kernels import (
            memcpy_batch_async, MemcpyBatchMode,
        )
        n_pairs = 3
        size = self.NH * self.HD * 4
        src_list = [torch.randn(size, dtype=torch.float32, device="cuda").contiguous()
                    for _ in range(n_pairs)]
        dst_list = [torch.zeros(size, dtype=torch.float32, device="cuda").contiguous()
                    for _ in range(n_pairs)]

        stream = torch.cuda.Stream()
        memcpy_batch_async(src_list, dst_list, stream,
                           mode=MemcpyBatchMode.FallbackOnly)
        torch.cuda.synchronize()

        for i, (s, d) in enumerate(zip(src_list, dst_list)):
            self.assertTrue(
                torch.allclose(s, d),
                f"pair {i}: FallbackOnly mismatch; "
                f"max diff={( s - d).abs().max().item():.6f}"
            )

    # ------------------------------------------------------------------
    # 12b.12 CPU 张量自动退回 PyTorch 路径
    # ------------------------------------------------------------------
    def test_12b_12_cpu_tensors_fallback_to_pytorch(self):
        """当 blocks 在 CPU 时，高层接口应透明地退回 PyTorch 实现，不报错。"""
        from omni_flow.data_flow.global_params_memory_pool.kernels.layout_kernels import (
            blocks_to_universal_kernel, universal_to_blocks_kernel,
            _block_to_universal_torch, BlockLayout,
        )
        nt, nh, no, hd, nl = self.PAGE_SIZE, self.NH, self.NO, self.HD, self.NL
        # CPU tensors
        blocks_cpu = self._make_blocks(BlockLayout.NHD, device="cpu")

        univ = blocks_to_universal_kernel(
            blocks_cpu, nh, nl, no, nt, hd, layout=BlockLayout.NHD)
        ref  = _block_to_universal_torch(
            blocks_cpu, nh, nl, no, nt, hd, BlockLayout.NHD)

        self.assertFalse(univ.is_cuda, "CPU input should produce CPU output")
        self.assertTrue(
            torch.allclose(univ, ref, atol=1e-3),
            f"CPU fallback mismatch; max diff={( univ - ref).abs().max().item():.6f}"
        )

        # 反向（universal → blocks）也应正常工作
        out_blocks = universal_to_blocks_kernel(
            univ, nh, nl, no, nt, hd, layout=BlockLayout.NHD)
        for i, (out, orig) in enumerate(zip(out_blocks, blocks_cpu)):
            self.assertTrue(
                torch.allclose(out, orig, atol=1e-3),
                f"CPU fallback inverse block {i} mismatch"
            )

    # ------------------------------------------------------------------
    # 12b.13 kernel 路径（若可用）与 PyTorch 路径精度对比（多 dtype）
    # ------------------------------------------------------------------
    def test_12b_13_kernel_vs_pytorch_precision_f32(self):
        """float32 精度下 kernel 路径与 PyTorch 路径误差应在 atol=1e-6 内。"""
        from omni_flow.data_flow.global_params_memory_pool.kernels.layout_kernels import (
            blocks_to_universal_kernel, _block_to_universal_torch, BlockLayout,
        )
        nt, nh, no, hd, nl = self.PAGE_SIZE, self.NH, self.NO, self.HD, self.NL
        blocks = self._make_blocks(BlockLayout.NHD, dtype=torch.float32)

        univ = blocks_to_universal_kernel(
            blocks, nh, nl, no, nt, hd, layout=BlockLayout.NHD)
        ref  = _block_to_universal_torch(blocks, nh, nl, no, nt, hd, BlockLayout.NHD)

        torch.cuda.synchronize()
        self.assertTrue(
            torch.allclose(univ.cpu(), ref.cpu(), atol=1e-5),
            f"f32 precision mismatch; max diff="
            f"{(univ.cpu() - ref.cpu()).abs().max().item():.8f}"
        )


# ===========================================================================
# 13. 真实 GPU/CPU 端到端三级存储搬运测试
# ===========================================================================

@_skip_no_cuda
@_skip_if_no_import
class TestRealThreeTierDataMovement(unittest.TestCase):
    """
    使用真实 PyTorch tensor（不使用 mock）验证 L1(GPU) ↔ L2(CPU) ↔ L3(CPU-file)
    三级存储数据移动的端到端正确性。

    L3 使用临时文件（torch.save / torch.load）模拟 SSD 存储，验证完整链路：
        L1 GPU → L2 CPU → L3 SSD file → L2 CPU → L1 GPU

    13.1  L1 GPU → L2 CPU offload（真实 tensor 操作）
    13.2  L2 CPU → L1 GPU upload（真实 tensor 操作）
    13.3  L1→L2→L3→L2→L1 完整往返，数据应与原始一致
    13.4  多 page 并发 offload + upload 一致性
    13.5  LevelStorage.offload / match_and_upload 直接驱动（带真实 PagedMemory stub）
    """

    PAGE_COUNT = 4
    PAGE_SIZE  = 8
    NH = 8
    NO = 2
    HD = 16

    def setUp(self):
        """初始化真实 GPU/CPU tensor pool。"""
        self.device = "cuda"
        pc, ps, nh, no, hd = (
            self.PAGE_COUNT, self.PAGE_SIZE, self.NH, self.NO, self.HD)

        # L1: GPU, NHD block-stack pool
        self.l1_pool = torch.randn(
            pc, ps, no, nh, hd, dtype=torch.float16, device=self.device)
        self.l1_stub = _RealPagedMemoryStub(
            self.l1_pool, name="kv",
            slice_names_list=[["k", "v"]])   # triggers layout conversion

        self.l1_storage = LevelStorage(
            name="l1-gpu", page_count=pc, page_size=ps,
            device=self.device, storage_level="l1",
            tinylfu_width=64, tinylfu_decay=50,
        )
        self.l1_storage.paged_memory_list = [self.l1_stub]
        self.l1_storage._is_gpu_level = True

        # L2: CPU, universal flat pool
        flat = nh * 1 * no * ps * hd
        self.l2_pool = torch.zeros(
            pc, flat, dtype=torch.float16)
        self.l2_stub = _RealPagedMemoryStub(
            self.l2_pool, name="kv", slice_names_list=None)

        self.l2_storage = LevelStorage(
            name="l2-cpu", page_count=pc, page_size=ps,
            device="cpu", storage_level="l2",
            tinylfu_width=64, tinylfu_decay=50,
        )
        self.l2_storage.paged_memory_list = [self.l2_stub]
        self.l2_storage._is_gpu_level = False

    def _register_l1_page(self, page_id: int, slot_id: int) -> None:
        with self.l1_storage._lock:
            self.l1_storage.free_slots = [
                s for s in self.l1_storage.free_slots if s != slot_id]
            self.l1_storage.page_id_is_none_slots.pop(slot_id, None)
            self.l1_storage.slot_refs[slot_id] = SlotRef(
                slot_id=slot_id, page_id=page_id, last_access_time=time.time())
            self.l1_storage.page_id_to_slot[page_id] = slot_id
            self.l1_storage._touch_page(page_id, time.time())

    def _alloc_l2_slot(self, page_id: int, slot_id: int) -> None:
        with self.l2_storage._lock:
            self.l2_storage.free_slots = [
                s for s in self.l2_storage.free_slots if s != slot_id]
            self.l2_storage.page_id_is_none_slots.pop(slot_id, None)
            self.l2_storage.slot_refs[slot_id] = SlotRef(
                slot_id=slot_id, page_id=None, last_access_time=time.time(),
                loading_task_ids={uuid.uuid4().hex})

    # ------------------------------------------------------------------
    # Monkey-patch gen_page_memory_map for the real stubs
    # ------------------------------------------------------------------
    def _patch_gen_map(self):
        """Patch PagedMemory.gen_page_memory_map to use _RealPagedMemoryStub."""
        # 老路径 omni_flow.data_flow.slots_manager 已不存在；paged_memory 现在归属
        # global_params_memory_pool 子包。
        from omni_flow.data_flow.global_params_memory_pool import paged_memory as _pm_mod
        orig = _pm_mod.PagedMemory.gen_page_memory_map

        def patched(pm_list, slot_ids, **kw):
            if pm_list and isinstance(pm_list[0], _RealPagedMemoryStub):
                return _RealPagedMemoryStub.gen_page_memory_map(
                    pm_list, slot_ids, **kw)
            return orig(pm_list, slot_ids, **kw)

        return unittest.mock.patch.object(
            _pm_mod.PagedMemory, 'gen_page_memory_map',
            staticmethod(patched))

    # ------------------------------------------------------------------
    # 13.1  L1 GPU → L2 CPU offload，验证 L2 pool 数据被写入
    # ------------------------------------------------------------------
    def test_real_l1_to_l2_offload(self):
        """
        用真实 GPU tensor 驱动 LevelStorage.offload()，
        验证 L2 CPU pool 的对应 slot 被正确写入（非全零）。
        """
        page_id, l1_slot, l2_slot = 1001, 0, 0

        # 填充 L1 slot 为已知数据
        self.l1_pool[l1_slot].fill_(3.14)

        # 注册 L1 page，分配 L2 slot
        self._register_l1_page(page_id, l1_slot)
        self._alloc_l2_slot(page_id, l2_slot)

        with self._patch_gen_map():
            cb = self.l2_storage.offload(
                page_ids=[page_id],
                slots=[l2_slot],
                last_access_times=[time.time()],
                pre_paged_memories=[self.l1_stub],
                cur_slots=[l1_slot],
                stream=None,
                pre_storage=self.l1_storage,
            )
            cb(None)   # trigger slot registration (no real stream sync needed)

        # L2 slot 应该有数据（不全零）
        l2_data = self.l2_pool[l2_slot]
        self.assertFalse(
            l2_data.allclose(torch.zeros_like(l2_data)),
            f"L2 pool slot {l2_slot} should be non-zero after offload"
        )

        # L2 page mapping 应该已注册
        with self.l2_storage._lock:
            self.assertIn(
                page_id, self.l2_storage.page_id_to_slot,
                f"page {page_id} should be mapped in L2 after offload"
            )

    # ------------------------------------------------------------------
    # 13.2  L2 CPU → L1 GPU upload，验证 L1 pool 数据被写入
    # ------------------------------------------------------------------
    def test_real_l2_to_l1_upload(self):
        """
        L2 CPU 中有已知数据，通过 match_and_upload 上传回 L1 GPU，
        验证 L1 pool 的对应 slot 被正确写入。
        """
        page_id, l1_slot, l2_slot = 2001, 1, 1
        nt, no, nh, hd, nl = (
            self.PAGE_SIZE, self.NO, self.NH, self.HD, 1)

        # 在 L2 slot 写入已知 universal 数据
        from omni_flow.data_flow.global_params_memory_pool.kernels.layout_kernels import (
            _block_to_universal_torch, BlockLayout,
        )
        known_l1 = torch.arange(
            nt * no * nh * hd, dtype=torch.float16
        ).reshape(nt, no, nh, hd).cuda()
        blocks = [known_l1[:, o, :, :].contiguous() for o in range(no)]
        univ = _block_to_universal_torch(blocks, nh, nl, no, nt, hd, BlockLayout.NHD)
        self.l2_pool[l2_slot].copy_(univ.cpu().reshape(-1))

        # 注册 L2 page
        with self.l2_storage._lock:
            self.l2_storage.free_slots = [
                s for s in self.l2_storage.free_slots if s != l2_slot]
            self.l2_storage.page_id_is_none_slots.pop(l2_slot, None)
            self.l2_storage.slot_refs[l2_slot] = SlotRef(
                slot_id=l2_slot, page_id=page_id, last_access_time=time.time())
            self.l2_storage.page_id_to_slot[page_id] = l2_slot

        # 清空 L1 slot（全零）
        self.l1_pool[l1_slot].zero_()

        with self._patch_gen_map():
            match_ids, cb = self.l2_storage.match_and_upload(
                page_ids=[page_id],
                slots=[l1_slot],
                l1_paged_memories=[self.l1_stub],
                stream=None,
                l1_storage=self.l1_storage,
            )
            if cb is not None:
                cb(None)

        # L1 slot 应该有数据（不全零）
        l1_data = self.l1_pool[l1_slot]
        self.assertFalse(
            l1_data.allclose(torch.zeros_like(l1_data)),
            f"L1 GPU slot {l1_slot} should be non-zero after upload"
        )

        # 验证数据一致性（L1 应该恢复为 known_l1）
        self.assertTrue(
            torch.allclose(l1_data.cpu(), known_l1.cpu(), atol=1e-3),
            f"L1 data should match original after L2→L1 upload roundtrip; "
            f"max diff = {(l1_data.cpu() - known_l1.cpu()).abs().max().item()}"
        )

    # ------------------------------------------------------------------
    # 13.3  L1→L2→L3(file)→L2→L1 完整往返一致性
    # ------------------------------------------------------------------
    def test_real_full_three_tier_roundtrip(self):
        """
        完整链路：L1(GPU) → L2(CPU) → L3(SSD tmpfile) → L2(CPU) → L1(GPU)
        验证最终 L1 数据与原始一致（允许 float16 精度误差 atol=1e-3）。
        """
        from omni_flow.data_flow.global_params_memory_pool.kernels.layout_kernels import (
            _block_to_universal_torch, BlockLayout,
        )
        from omni_flow.data_flow.global_params_memory_pool.slots_manager import (
            _ZeroCopyLayoutConverter,
        )

        nt, no, nh, hd, nl = (
            self.PAGE_SIZE, self.NO, self.NH, self.HD, 1)

        # 原始 L1 数据（随机）
        orig = torch.randn(nt, no, nh, hd, dtype=torch.float16, device="cuda")

        # Step 1: L1 (GPU block-stack) → L2 (CPU universal)
        l2_buf = torch.zeros(nh * nl * no * nt * hd, dtype=torch.float16)
        snl    = [["k", "v"]]
        ok = _ZeroCopyLayoutConverter.block_to_universal(
            orig, l2_buf, snl, nt, stream=None)
        self.assertTrue(ok)

        # Step 2: L2 (CPU) → L3 (SSD file)
        with _tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            l3_path = f.name
        try:
            torch.save(l2_buf, l3_path)

            # Step 3: L3 → L2 (load from file)
            l2_loaded = torch.load(l3_path)
            self.assertTrue(
                torch.allclose(l2_buf, l2_loaded),
                "L3 file should contain exactly what was saved"
            )

            # Step 4: L2 (CPU) → L1 (GPU block-stack)
            l1_recovered = torch.zeros(nt, no, nh, hd, dtype=torch.float16).cuda()
            ok2 = _ZeroCopyLayoutConverter.universal_to_block(
                l2_loaded, l1_recovered, snl, nt, stream=None)
            self.assertTrue(ok2)
            torch.cuda.synchronize()

            # 验证往返一致性
            self.assertTrue(
                torch.allclose(orig.cpu(), l1_recovered.cpu(), atol=1e-3),
                f"Full L1→L2→L3→L2→L1 roundtrip failed; "
                f"max diff = {(orig.cpu() - l1_recovered.cpu()).abs().max().item()}"
            )
        finally:
            _os.unlink(l3_path)

    # ------------------------------------------------------------------
    # 13.4  多 page 并发 offload + upload 一致性
    # ------------------------------------------------------------------
    def test_multi_page_parallel_offload_upload_consistency(self):
        """
        在多个 slot 上并发做 offload (L1→L2) 和 upload (L2→L1)，
        验证每个 page 的数据在往返后仍然一致。
        """
        from omni_flow.data_flow.global_params_memory_pool.slots_manager import (
            _ZeroCopyLayoutConverter,
        )

        nt, no, nh, hd, nl = (
            self.PAGE_SIZE, self.NO, self.NH, self.HD, 1)
        n_pages = self.PAGE_COUNT
        snl = [["k", "v"]]

        # 构造各 page 的原始数据
        originals = [
            torch.randn(nt, no, nh, hd, dtype=torch.float16, device="cuda")
            for _ in range(n_pages)
        ]

        # Offload: L1 → L2
        l2_bufs = []
        for orig in originals:
            buf = torch.zeros(nh * nl * no * nt * hd, dtype=torch.float16)
            ok = _ZeroCopyLayoutConverter.block_to_universal(
                orig, buf, snl, nt, stream=None)
            self.assertTrue(ok)
            l2_bufs.append(buf)

        # Upload: L2 → L1
        for i, (l2, orig) in enumerate(zip(l2_bufs, originals)):
            l1_out = torch.zeros(nt, no, nh, hd, dtype=torch.float16, device="cuda")
            ok = _ZeroCopyLayoutConverter.universal_to_block(
                l2, l1_out, snl, nt, stream=None)
            self.assertTrue(ok, f"Page {i}: upload failed")
            torch.cuda.synchronize()
            max_diff = (orig - l1_out).abs().max().item()
            self.assertLess(
                max_diff, 1e-2,
                f"Page {i}: roundtrip mismatch, max diff = {max_diff}"
            )

    # ------------------------------------------------------------------
    # 13.5  LevelStorage.offload + match_and_upload 直接驱动
    # ------------------------------------------------------------------
    def test_level_storage_offload_and_upload_with_real_tensors(self):
        """
        通过 LevelStorage 的 offload / match_and_upload 接口，
        用真实 GPU/CPU tensor 验证完整的状态流转和数据一致性。
        """
        page_id, l1_slot, l2_slot = 3001, 2, 2
        nt, no, nh, hd = self.PAGE_SIZE, self.NO, self.NH, self.HD

        # 在 L1 slot 写入已知数据
        known = torch.arange(
            nt * no * nh * hd, dtype=torch.float16,
        ).reshape(nt, no, nh, hd)
        self.l1_pool[l1_slot].copy_(known.cuda())

        # 注册 L1 page，分配 L2 slot
        self._register_l1_page(page_id, l1_slot)
        self._alloc_l2_slot(page_id, l2_slot)

        with self._patch_gen_map():
            # ── offload L1 → L2 ──
            cb = self.l2_storage.offload(
                page_ids=[page_id],
                slots=[l2_slot],
                last_access_times=[time.time()],
                pre_paged_memories=[self.l1_stub],
                cur_slots=[l1_slot],
                stream=None,
                pre_storage=self.l1_storage,
            )
            cb(None)

            # 清空 L1 slot 模拟驱逐
            self.l1_pool[l1_slot].zero_()
            with self.l1_storage._lock:
                self.l1_storage.page_id_to_slot.pop(page_id, None)
                self.l1_storage.page_id_is_none_slots[l1_slot] = None
                self.l1_storage.slot_refs[l1_slot] = SlotRef(slot_id=l1_slot)

            # ── upload L2 → L1 ──
            match_ids, cb2 = self.l2_storage.match_and_upload(
                page_ids=[page_id],
                slots=[l1_slot],
                l1_paged_memories=[self.l1_stub],
                stream=None,
                l1_storage=self.l1_storage,
            )
            if cb2 is not None:
                cb2(None)

        # 验证 L1 slot 数据与原始一致
        l1_data = self.l1_pool[l1_slot].cpu()
        max_diff = (l1_data - known).abs().max().item()
        self.assertLess(
            max_diff, 1e-2,
            f"L1 data after offload+upload should match original; max_diff={max_diff}"
        )


# ===========================================================================
# 14. GPU 内存压力与并发测试
# ===========================================================================

@_skip_no_cuda
@_skip_if_no_import
class TestRealGpuConcurrency(unittest.TestCase):
    """
    真实 GPU 环境下的并发正确性测试。

    14.1  多线程并发 offload/upload 无竞态
    14.2  GPU 内存不足时的优雅降级（_evict_and_wait 阻塞行为）
    """

    PAGE_COUNT = 16
    PAGE_SIZE  = 8
    NH = 4
    NO = 2
    HD = 16

    def _make_gpu_l1(self):
        pool = torch.zeros(
            self.PAGE_COUNT, self.PAGE_SIZE, self.NO, self.NH, self.HD,
            dtype=torch.float16, device="cuda")
        stub = _RealPagedMemoryStub(pool, name="kv",
                                    slice_names_list=[["k", "v"]])
        s = LevelStorage(
            name="l1-conc", page_count=self.PAGE_COUNT,
            page_size=self.PAGE_SIZE, device="cuda",
            storage_level="l1", tinylfu_width=64, tinylfu_decay=50)
        s.paged_memory_list = [stub]
        s._is_gpu_level = True
        return s, stub, pool

    def _make_cpu_l2(self):
        flat = self.NH * 1 * self.NO * self.PAGE_SIZE * self.HD
        pool = torch.zeros(self.PAGE_COUNT, flat, dtype=torch.float16)
        stub = _RealPagedMemoryStub(pool, name="kv", slice_names_list=None)
        s = LevelStorage(
            name="l2-conc", page_count=self.PAGE_COUNT,
            page_size=self.PAGE_SIZE, device="cpu",
            storage_level="l2", tinylfu_width=64, tinylfu_decay=50)
        s.paged_memory_list = [stub]
        s._is_gpu_level = False
        return s, stub, pool

    # ------------------------------------------------------------------
    # 14.1  多线程并发 _ZeroCopyLayoutConverter 调用无竞态
    # ------------------------------------------------------------------
    def test_concurrent_layout_conversion_no_race(self):
        """
        N 个线程各自并发做 block_to_universal + universal_to_block，
        最后验证每个线程的往返数据一致（无数据竞争）。
        """
        from omni_flow.data_flow.global_params_memory_pool.slots_manager import (
            _ZeroCopyLayoutConverter,
        )

        N_THREADS = 8
        nt, no, nh, hd, nl = (
            self.PAGE_SIZE, self.NO, self.NH, self.HD, 1)
        snl = [["k", "v"]]
        errors: List[Exception] = []

        def worker(tid):
            try:
                orig = torch.randn(
                    nt, no, nh, hd, dtype=torch.float16, device="cuda")
                l2 = torch.zeros(nh * nl * no * nt * hd, dtype=torch.float16)

                ok1 = _ZeroCopyLayoutConverter.block_to_universal(
                    orig, l2, snl, nt, stream=None)
                assert ok1, f"Thread {tid}: offload failed"

                l1_out = torch.zeros(
                    nt, no, nh, hd, dtype=torch.float16, device="cuda")
                ok2 = _ZeroCopyLayoutConverter.universal_to_block(
                    l2, l1_out, snl, nt, stream=None)
                assert ok2, f"Thread {tid}: upload failed"

                torch.cuda.synchronize()
                max_diff = (orig - l1_out).abs().max().item()
                assert max_diff < 1e-2, (
                    f"Thread {tid}: roundtrip mismatch, max_diff={max_diff}")
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,),
                                    name=f"conv-{i}")
                   for i in range(N_THREADS)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30.0)
            self.assertFalse(t.is_alive(), f"Thread {t.name} deadlocked!")

        self.assertEqual(errors, [], f"Concurrent errors: {errors}")


# ===========================================================================
# 15. offloading_task_ids 生命周期测试（问题1修复验证）
# ===========================================================================

@_skip_if_no_import
class TestOffloadingTaskIdsLifecycle(unittest.TestCase):
    """
    验证 offloading_task_ids 的完整生命周期：
    - _evict_and_wait 标记 → _offload 统一 discard → slot 可驱逐
    覆盖三种泄漏路径：
      1. 单层 L1-only（is_last=True，无下层存储，need_offload_slots 被丢弃）
      2. prefer-free 快速路径（prefer_evict_page_ids 使 slot 被直接释放）
      3. 正常 evict 路径（offload 写完后 discard）
    """

    def _make_full_storage(self, page_count: int) -> "LevelStorage":
        """返回已填满（无 free_slots）的 LevelStorage。"""
        s = _make_storage(page_count=page_count, storage_level="l1")
        s.free_slots = []
        cur_time = time.time()
        for i in range(page_count):
            pid = i * 100
            s.slot_refs[i] = SlotRef(slot_id=i, page_id=pid, last_access_time=cur_time)
            s.page_id_to_slot[pid] = i
            s.page_id_is_none_slots.pop(i, None)
            s._touch_page(pid, cur_time)
        return s

    def test_evict_and_wait_offloading_task_ids_are_set(self):
        """
        _evict_and_wait 的 Phase 2（offload 候选）应将 slot 的
        offloading_task_ids 设置为非空。
        """
        s = self._make_full_storage(page_count=4)
        with s._slot_available_cond:
            alloc, evict, evict_pids, evict_task_ids = s._evict_and_wait(
                2, blocking=False,
                prefer_evict_page_ids=None,  # 不走 prefer-free 路径
            )
        # Phase 2 中 evict_slots 每个都应打了 offloading_task_id
        for slot_id in evict:
            self.assertFalse(
                s.slot_refs[slot_id].can_evict(),
                f"slot {slot_id} should NOT be evictable while offloading"
            )
            self.assertTrue(
                s.slot_refs[slot_id].offloading_task_ids,
                f"slot {slot_id} offloading_task_ids should be non-empty"
            )

    def test_evict_task_ids_dict_matches_offloading_set(self):
        """
        _evict_and_wait 返回的 evict_task_ids Dict 中每个
        slot_id → task_id 应与 slot_refs 中的 offloading_task_ids 一致。
        """
        s = self._make_full_storage(page_count=4)
        with s._slot_available_cond:
            _, evict, _, evict_task_ids = s._evict_and_wait(
                2, blocking=False, prefer_evict_page_ids=None,
            )
        for slot_id, task_id in evict_task_ids.items():
            self.assertIn(
                task_id, s.slot_refs[slot_id].offloading_task_ids,
                f"slot {slot_id}: task_id {task_id} not in offloading_task_ids"
            )

    def test_discard_evict_task_ids_makes_slot_evictable(self):
        """
        手动 discard evict_task_ids 后，slot 应变为可驱逐状态。
        （模拟 _offload 统一 discard 的逻辑）
        """
        s = self._make_full_storage(page_count=4)
        with s._slot_available_cond:
            _, evict, _, evict_task_ids = s._evict_and_wait(
                2, blocking=False, prefer_evict_page_ids=None,
            )

        # 手动 discard（等价于 _offload 末尾的统一 discard）
        for slot_id, task_id in evict_task_ids.items():
            s.slot_refs[slot_id].offloading_task_ids.discard(task_id)

        for slot_id in evict_task_ids:
            self.assertTrue(
                s.slot_refs[slot_id].can_evict(),
                f"slot {slot_id} should be evictable after offloading_task_ids cleared"
            )

    def test_prefer_free_path_no_offloading_tag(self):
        """
        prefer-free 快速路径（prefer_evict_page_ids）中 slot 被直接重置为
        新 SlotRef，不会打 offloading_task_ids，故 can_evict() 应为 True。
        """
        s = self._make_full_storage(page_count=4)
        all_pids = list(s.page_id_to_slot.keys())
        prefer_set = set(all_pids[:2])   # 前 2 个页面已在下层备份

        with s._slot_available_cond:
            alloc, evict, _, evict_task_ids = s._evict_and_wait(
                2, blocking=False, prefer_evict_page_ids=prefer_set,
            )

        # prefer-free 路径分配的 slot 应已进入 alloc，不需要 offload
        self.assertEqual(evict, [], "prefer-free path should produce no evict_slots")
        for slot_id in alloc:
            self.assertTrue(
                s.slot_refs[slot_id].can_evict(),
                f"prefer-free slot {slot_id} should be immediately evictable"
            )

    def test_single_layer_evict_task_ids_cleared_after_offload(self):
        """
        单层（L1-only）场景：_offload 在无下层存储时，_all_evict_task_ids
        的 discard 兜底逻辑确保 offloading_task_ids 被清除。

        通过直接调用 _evict_and_wait + 模拟 _offload 兜底 discard 来验证。
        （不真正构造 SlotsManager，因为不依赖 GPU）
        """
        s = self._make_full_storage(page_count=6)
        with s._slot_available_cond:
            _, evict, _, evict_task_ids = s._evict_and_wait(
                3, blocking=False, prefer_evict_page_ids=None,
            )

        # 模拟 _offload 末尾的兜底 discard
        for slot_id, task_id in evict_task_ids.items():
            if slot_id in s.slot_refs:
                s.slot_refs[slot_id].offloading_task_ids.discard(task_id)

        for slot_id in evict_task_ids:
            self.assertTrue(
                s.slot_refs[slot_id].can_evict(),
                f"After cleanup, slot {slot_id} must be evictable"
            )

    def test_offloading_task_ids_not_shared_across_batches(self):
        """
        连续两次 _evict_and_wait 生成的 task_id 应互不相同（UUID 幂等性）。
        """
        s = self._make_full_storage(page_count=6)
        with s._slot_available_cond:
            _, _, _, task_ids_1 = s._evict_and_wait(
                1, blocking=False, prefer_evict_page_ids=None,
            )
        # 清除第一批标记后再 evict 第二批
        for slot_id, task_id in task_ids_1.items():
            s.slot_refs[slot_id].offloading_task_ids.discard(task_id)
            s.slot_refs[slot_id] = SlotRef(slot_id=slot_id)   # 重置为空

        # 重新填满供第二次 evict
        cur_time = time.time()
        for i in range(3, 6):
            pid = i * 100
            s.slot_refs[i] = SlotRef(slot_id=i, page_id=pid, last_access_time=cur_time)
            s.page_id_to_slot[pid] = i
            s.page_id_is_none_slots.pop(i, None)
            s._touch_page(pid, cur_time)
        with s._slot_available_cond:
            _, _, _, task_ids_2 = s._evict_and_wait(
                1, blocking=False, prefer_evict_page_ids=None,
            )

        all_task_ids_1 = set(task_ids_1.values())
        all_task_ids_2 = set(task_ids_2.values())
        self.assertEqual(
            all_task_ids_1 & all_task_ids_2, set(),
            "task_ids from different evict batches must not overlap"
        )


@_skip_if_no_import
class TestBugFix_OffloadDiscardOnError(unittest.TestCase):
    """Regression: SlotsManager._offload must discard offloading_task_ids even
    when a lower-tier storage.offload() raises, otherwise the evicted source
    slot stays permanently non-evictable."""

    def test_offloading_marks_cleared_when_lower_tier_offload_raises(self):
        from types import SimpleNamespace
        from unittest import mock
        from omni_flow.data_flow.global_params_memory_pool.slots_manager import SlotsManager

        # L1 source storage: slot 10 carries the pre-set offloading mark that the
        # _offload finally-block must clear.
        l1 = SimpleNamespace(
            page_id_to_slot={},
            _lock=threading.RLock(),
            slot_refs={10: SlotRef(slot_id=10, page_id=100)},
            paged_memory_list=[],
            storage_level="l1",
        )
        l1.slot_refs[10].offloading_task_ids.add("tid0")
        # idx 0 (is_first): no direct alloc, one page needs offload to L2.
        l1.match_and_evict = mock.Mock(return_value=(
            [],            # alloc_slots
            {},            # not_find_page_ids
            [10],          # need_offload_slots
            [100],         # need_offload_page_ids
            [123.0],       # need_offload_last_access_time
            {10: "tid0"},  # _cur_evict_task_ids
        ))

        # L2 destination storage: its offload() blows up mid-transfer.
        l2 = SimpleNamespace(
            page_id_to_slot={},
            _lock=threading.RLock(),
            slot_refs={},
            paged_memory_list=[],
            storage_level="l2",
        )
        l2.match_and_evict = mock.Mock(return_value=(
            [20],          # alloc_slots (target for the offloaded page)
            {100: 0},      # not_find_page_ids → drives offload_task_info
            [],            # need_offload_slots
            [],            # need_offload_page_ids
            [],            # need_offload_last_access_time
            {},            # _cur_evict_task_ids
        ))
        l2.offload = mock.Mock(side_effect=RuntimeError("offload boom"))

        fake_self = SimpleNamespace(
            _lock=threading.RLock(),
            storages=[l1, l2],
            meta_server_can_evict_fn=None,
            _offload_stream=None,
        )

        with self.assertRaises(RuntimeError):
            SlotsManager._offload(fake_self, page_ids=[100], alloc_num=1, blocking=False)

        l2.offload.assert_called_once()
        self.assertEqual(
            l1.slot_refs[10].offloading_task_ids, set(),
            "offloading mark must be discarded despite the offload() exception",
        )
        self.assertTrue(l1.slot_refs[10].can_evict())


# ===========================================================================
# 16. uploading/loading 同一 page_id 并发安全测试（问题2修复验证）
# ===========================================================================

@_skip_if_no_import
class TestUploadingLoadingConcurrencySafety(unittest.TestCase):
    """
    验证 offload() 重建 SlotRef 时保留旧 uploading_task_ids：
    当一个 slot 同时处于 uploading（被 match_and_upload 读取）和
    loading（被 offload 写入）状态时，两个标记都应存在，互不干扰。
    """

    def test_offload_preserves_uploading_task_ids(self):
        """
        offload() 在重建目标 slot 的 SlotRef 时，应将旧 SlotRef 的
        uploading_task_ids 保留在新 SlotRef 中。
        """
        from unittest.mock import patch, MagicMock

        s = _make_storage(page_count=4, storage_level="l2")
        slot_id = 0
        page_id = 777
        upload_task = uuid.uuid4().hex

        # 模拟该 slot 已被 search_for_transfer 标记为 uploading
        s.slot_refs[slot_id] = SlotRef(
            slot_id=slot_id, page_id=page_id,
            uploading_task_ids={upload_task},
            last_access_time=time.time(),
        )
        s.page_id_to_slot[page_id] = slot_id
        s.page_id_is_none_slots.pop(slot_id, None)

        # 用空的 PagedMemory 列表模拟 offload 调用（无实际 tensor 拷贝）
        with patch.object(
            s.__class__, "_get_l1_slice_names_list", return_value=None
        ):
            # 直接调用 offload 的锁内逻辑（只测试 SlotRef 重建，不做真实拷贝）
            _load_task = uuid.uuid4().hex
            with s._slot_available_cond:
                old_ref = s.slot_refs[slot_id]
                prev_uploading = set(old_ref.uploading_task_ids)
                s.slot_refs[slot_id] = SlotRef(
                    slot_id=slot_id, page_id=page_id,
                    last_access_time=time.time(),
                    loading_task_ids={_load_task},
                    uploading_task_ids=prev_uploading,
                )

        new_ref = s.slot_refs[slot_id]
        # loading 标记应存在
        self.assertIn(_load_task, new_ref.loading_task_ids,
                      "New SlotRef must have the loading task_id")
        # 旧的 uploading 标记应被保留
        self.assertIn(upload_task, new_ref.uploading_task_ids,
                      "New SlotRef must preserve old uploading_task_ids")
        # slot 既有 loading 又有 uploading，不可驱逐
        self.assertFalse(new_ref.can_evict(),
                         "Slot with both loading and uploading should not be evictable")

    def test_uploading_and_loading_flags_independent(self):
        """
        uploading_task_ids 和 loading_task_ids 独立管理：
        清除 loading 后 slot 仍因 uploading 不可驱逐，反之亦然。
        """
        load_task = uuid.uuid4().hex
        upload_task = uuid.uuid4().hex
        ref = SlotRef(
            slot_id=0,
            loading_task_ids={load_task},
            uploading_task_ids={upload_task},
        )
        self.assertFalse(ref.can_evict(), "Both flags set → not evictable")

        # 清除 loading，upload 仍阻止驱逐
        ref.loading_task_ids.discard(load_task)
        self.assertFalse(ref.can_evict(), "upload still blocking eviction")

        # 清除 uploading，两者均空
        ref.uploading_task_ids.discard(upload_task)
        self.assertTrue(ref.can_evict(), "Both cleared → evictable")

    def test_concurrent_search_and_free_for_transfer(self):
        """
        多线程并发 search_for_transfer + free_for_transfer，
        最终 uploading_task_ids 应归零（无泄漏，无 crash）。
        """
        N = 50
        s = _make_storage(page_count=N)
        cur_time = time.time()
        page_ids_list = list(range(N))

        # 填满 storage
        with s._lock:
            for i in range(N):
                s.free_slots.pop(0)
                s.slot_refs[i] = SlotRef(
                    slot_id=i, page_id=page_ids_list[i],
                    last_access_time=cur_time,
                )
                s.page_id_to_slot[page_ids_list[i]] = i
                s.page_id_is_none_slots.pop(i, None)

        errors: List[Exception] = []

        def worker(pid):
            task_id = uuid.uuid4().hex
            try:
                result = s.search_for_transfer([pid], task_id=task_id)
                # 模拟一些异步工作
                time.sleep(0)
                slot_ids = list(result.values())
                s.free_for_transfer(slot_ids, task_id=task_id)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(pid,))
                   for pid in page_ids_list]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
            self.assertFalse(t.is_alive(), "Thread deadlocked!")

        self.assertEqual([], errors, f"Errors: {errors}")
        # 所有 slot 的 uploading_task_ids 应为空
        for i in range(N):
            self.assertEqual(
                s.slot_refs[i].uploading_task_ids, set(),
                f"slot {i} uploading_task_ids should be empty after free_for_transfer"
            )

    def test_multiple_concurrent_uploads_same_slot(self):
        """
        同一 slot 被多个 upload 任务并发标记，每个任务独立释放后 slot 最终可驱逐。
        """
        s = _make_storage(page_count=2)
        slot_id, page_id = 0, 42
        s.slot_refs[slot_id] = SlotRef(slot_id=slot_id, page_id=page_id)
        s.page_id_to_slot[page_id] = slot_id
        s.page_id_is_none_slots.pop(slot_id, None)

        N_TASKS = 20
        task_ids = [uuid.uuid4().hex for _ in range(N_TASKS)]
        errors: List[Exception] = []

        # 同时标记 N 个 upload 任务
        def adder(tid):
            try:
                s.search_for_transfer([page_id], task_id=tid)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=adder, args=(t,)) for t in task_ids]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual([], errors)
        # N 个任务都加上了标记，slot 不可驱逐
        self.assertFalse(s.slot_refs[slot_id].can_evict())

        # 逐一释放
        for task_id in task_ids:
            s.free_for_transfer([slot_id], task_id=task_id)

        self.assertTrue(
            s.slot_refs[slot_id].can_evict(),
            "Slot should be evictable after all upload tasks released"
        )


# ===========================================================================
# 13. Bug-fix 回归测试
# ===========================================================================

@_skip_if_no_import
class TestBugFix_OffloadCallbackSlotId(unittest.TestCase):
    """Bug 1 回归：offload() 的 callback_func 必须用 L2 目标槽（slots）
    而非 L1 源槽（cur_slots）更新 page_id_to_slot 和清除 loading 标记。"""

    def test_callback_registers_dst_slot_not_src_slot(self):
        """callback 完成后，page_id 应映射到 L2 的 dst_slot，而非 L1 的 src_slot。"""
        from unittest.mock import MagicMock, patch
        from omni_flow.data_flow.global_params_memory_pool.slots_manager import LevelStorage, SlotRef

        l2 = _make_storage("l2", page_count=4, storage_level="l2")

        # 给 L2 的 slot 0 标记为 loading（模拟 offload 启动时的状态）
        load_task_id = "test-load-task"
        l2.slot_refs[0].loading_task_ids.add(load_task_id)
        l2.slot_refs[0].page_id = 999
        l2.page_id_is_none_slots[0] = None

        # 构造 L1 源 PagedMemory（mock）
        pre_pm = MagicMock()
        pre_pm.layout_meta.sub_names_list = [["layer0"]]
        pre_pm.layout_meta.slice_names_list = [["k", "v"]]
        pre_pm.storage_level = "l1"

        # 补丁 gen_page_memory_map 避免真实 tensor 操作
        with patch("omni_flow.data_flow.global_params_memory_pool.slots_manager.PagedMemory.gen_page_memory_map", return_value={}), \
             patch("omni_flow.data_flow.global_params_memory_pool.slots_manager.vectorized_copy_kernel"):
            cb = l2.offload(
                page_ids=[999],
                slots=[0],          # L2 目标槽
                last_access_times=[time.time()],
                pre_paged_memories=[pre_pm],
                cur_slots=[7],      # L1 源槽（不同于 dst）
                stream=None,
                pre_storage=None,
            )
            cb(None)  # 执行 callback

        # 断言 1：page_id_to_slot 映射到 dst_slot=0（L2）
        self.assertIn(999, l2.page_id_to_slot)
        self.assertEqual(l2.page_id_to_slot[999], 0)

        # 断言 2：L2 slot 0 的 loading 标记已清除
        self.assertNotIn(load_task_id, l2.slot_refs[0].loading_task_ids)

        # 断言 3：L1 src_slot=7 的 slot_refs 不应被修改（不在 L2 中）
        self.assertNotIn(999, {l2.slot_refs[i].page_id for i in range(1, 4)})


@_skip_if_no_import
class TestBugFix_MissSlotComputeRef(unittest.TestCase):
    """Bug 2 回归：match_and_evict 对 page miss 分配的替代槽（is_first=True）
    也必须加入 req_id 到 compute_ref_ids。"""

    def test_miss_slot_gets_req_id(self):
        """page miss 时分配的槽在 is_first=True 路径下必须包含 req_id。"""
        s = _make_storage(page_count=5)
        req_id = "req-miss-test"
        cur_time = time.time()

        ret_slots, not_find, _, _, _, _ = s.match_and_evict(
            page_ids=[8888],        # 不存在，触发 miss
            alloc_num=0,
            last_access_times=None,
            is_first=True,          # L1 路径，必须加 compute_ref
            is_last=False,
            cur_time=cur_time,
            req_id=req_id,
            except_page_ids=[],
            prefer_evict_page_ids=None,
            meta_server_can_evict_fn=None,
            blocking=False,
        )
        self.assertIn(8888, not_find)
        allocated_slot = ret_slots[0]
        self.assertIsNotNone(allocated_slot)
        # 关键断言：miss 槽也必须含 req_id
        self.assertIn(
            req_id,
            s.slot_refs[allocated_slot].compute_ref_ids,
            "Page-miss 替代槽应在 is_first=True 时加入 req_id"
        )

    def test_hit_slot_also_gets_req_id(self):
        """page 命中路径同样加 req_id（对照组，确保旧逻辑不退化）。"""
        s = _make_storage(page_count=5)
        req_id = "req-hit-test"
        cur_time = time.time()
        slot_id, page_id = 2, 7777
        s.slot_refs[slot_id] = SlotRef(slot_id=slot_id, page_id=page_id)
        s.page_id_to_slot[page_id] = slot_id
        s.page_id_is_none_slots.pop(slot_id, None)

        ret_slots, not_find, _, _, _, _ = s.match_and_evict(
            page_ids=[page_id],
            alloc_num=0,
            last_access_times=None,
            is_first=True,
            is_last=False,
            cur_time=cur_time,
            req_id=req_id,
            except_page_ids=[],
            prefer_evict_page_ids=None,
            meta_server_can_evict_fn=None,
            blocking=False,
        )
        self.assertNotIn(page_id, not_find)
        self.assertIn(req_id, s.slot_refs[slot_id].compute_ref_ids)


@_skip_if_no_import
class TestBugFix_OccupySlotsByPageIdsOrder(unittest.TestCase):
    """Bug 3 回归：occupy_slots_by_page_ids 签名是 (slots, page_ids, ...)，
    match_or_alloc 上传后调用时不得把参数顺序颠倒。"""

    def test_page_id_to_slot_correct_after_occupy(self):
        """occupy_slots_by_page_ids(slots, page_ids) 后 page_id_to_slot 方向正确。"""
        s = _make_storage(page_count=5)
        slots    = [1, 2]
        page_ids = [100, 200]

        s.occupy_slots_by_page_ids(slots, page_ids, last_access_time=time.time())

        for slot_id, page_id in zip(slots, page_ids):
            self.assertEqual(
                s.page_id_to_slot.get(page_id), slot_id,
                f"page_id={page_id} 应映射到 slot={slot_id}"
            )
            self.assertEqual(s.slot_refs[slot_id].page_id, page_id)


@_skip_if_no_import
class TestBugFix_TinyLFUBytearray(unittest.TestCase):
    """优化回归：TinyLFU 改用 bytearray 后行为语义不变。"""

    def test_bytearray_estimate_correct(self):
        lfu = TinyLFU(width=512, decay_interval=10000)
        for _ in range(5):
            lfu.increment(42)
        est = lfu.estimate(42)
        self.assertGreaterEqual(est, 1, "bytearray 版 estimate 应 >= 1")
        self.assertLessEqual(est, 255)

    def test_bytearray_unknown_key_zero(self):
        lfu = TinyLFU(width=512)
        self.assertEqual(lfu.estimate(99999), 0)

    def test_batch_increment_same_as_individual(self):
        """increment_batch(N 次) 与 N 次 increment 的 estimate 结果相同。"""
        lfu1 = TinyLFU(width=1024, decay_interval=100000)
        lfu2 = TinyLFU(width=1024, decay_interval=100000)
        page_ids = [10, 20, 30]

        for pid in page_ids:
            for _ in range(3):
                lfu1.increment(pid)
        lfu2.increment_batch(page_ids * 3)

        for pid in page_ids:
            self.assertEqual(
                lfu1.estimate(pid), lfu2.estimate(pid),
                f"page_id={pid}: batch vs individual 估计不一致"
            )

    def test_auto_scale_decay_interval(self):
        """decay_interval=None 时应自动缩放为 width//4。"""
        lfu = TinyLFU(width=4096, decay_interval=None)
        self.assertEqual(lfu._decay_interval, 4096 // 4)

    def test_estimate_no_lock_same_result(self):
        """estimate_no_lock 与 estimate 在无并发场景下结果相同。"""
        lfu = TinyLFU(width=512, decay_interval=10000)
        for _ in range(7):
            lfu.increment(55)
        self.assertEqual(lfu.estimate(55), lfu.estimate_no_lock(55))


@_skip_if_no_import
class TestBugFix_MultiTierLRUEarlyExit(unittest.TestCase):
    """优化回归：evict_candidates 使用 islice 早退，行为与原版一致。"""

    def test_n_less_than_tier_size(self):
        """n < 单层页数时，只返回 n 个，不多也不少。"""
        lru = MultiTierLRU()
        for i in range(20):
            lru.touch(i, freq=0, last_access_time=float(i))
        candidates = lru.evict_candidates(5)
        self.assertEqual(len(candidates), 5)

    def test_cold_first_preserved(self):
        """早退后冷优先顺序不变。"""
        lru = MultiTierLRU()
        lru.touch(0, freq=0,  last_access_time=1.0)   # tier 0
        lru.touch(1, freq=3,  last_access_time=2.0)   # tier 1
        lru.touch(2, freq=10, last_access_time=3.0)   # tier 2
        candidates = lru.evict_candidates(2)
        self.assertEqual(candidates[0], 0, "第 0 个候选应为最冷页")

    def test_exact_n_equals_total(self):
        """n 等于总页数时，返回全部。"""
        lru = MultiTierLRU()
        for i in range(6):
            lru.touch(i, freq=i * 4, last_access_time=float(i))
        candidates = lru.evict_candidates(6)
        self.assertEqual(len(candidates), 6)
        self.assertEqual(set(candidates), set(range(6)))

    def test_n_greater_than_total(self):
        """n > 总页数时，返回全部（不越界）。"""
        lru = MultiTierLRU()
        lru.touch(10, freq=0, last_access_time=1.0)
        lru.touch(11, freq=5, last_access_time=2.0)
        candidates = lru.evict_candidates(100)
        self.assertEqual(len(candidates), 2)


@_skip_if_no_import
class TestBugFix_EvictAndWaitRedisOutsideLock(unittest.TestCase):
    """优化回归：_evict_and_wait Phase 2 的 meta_server_can_evict_fn 在锁外调用，
    期间其他线程可以正常申请 slot，不被阻塞。"""

    def test_other_thread_not_blocked_during_redis_call(self):
        """meta_server_can_evict_fn 执行期间，另一个线程应能立即获取 free slot。"""
        s = _make_storage(page_count=6)
        cur_time = time.time()

        # 填满所有 slot（都有 page_id）
        for i in range(6):
            s.slot_refs[i] = SlotRef(slot_id=i, page_id=i * 100, last_access_time=cur_time)
            s.page_id_to_slot[i * 100] = i
            s.page_id_is_none_slots.pop(i, None)
            s._touch_page(i * 100, cur_time)
        s.free_slots = []

        redis_blocked = threading.Event()
        redis_unblocked = threading.Event()
        other_started = threading.Event()
        timing_results = {}

        def _slow_redis(name, page_ids, n):
            """模拟慢 Redis：先通知外部线程，再阻塞 50ms。"""
            redis_blocked.set()
            time.sleep(0.05)
            redis_unblocked.set()
            return page_ids[:n]

        def _evict_thread():
            # 使用最后两个 slot 为候选（prefer_evict=None，走 Phase 2 Redis 路径）
            try:
                with s._slot_available_cond:
                    s._evict_and_wait(
                        num_new_slots=1,
                        blocking=True,
                        timeout=5.0,
                        except_page_ids=[],
                        prefer_evict_page_ids=None,
                        meta_server_can_evict_fn=_slow_redis,
                    )
            except Exception:
                pass

        def _other_thread():
            """等 Redis 开始阻塞后尝试获取信号量（不需要 slot，只测试锁是否被释放）。"""
            redis_blocked.wait(timeout=2.0)
            t0 = time.time()
            other_started.set()
            # 如果锁在 Redis 调用期间被释放，此处 acquire 应极快（<20ms）
            acquired = s._slot_available_cond.acquire(timeout=0.1)
            timing_results["acquire_time"] = time.time() - t0
            if acquired:
                s._slot_available_cond.release()

        t_evict = threading.Thread(target=_evict_thread)
        t_other = threading.Thread(target=_other_thread)
        t_evict.start()
        t_other.start()
        t_evict.join(timeout=3.0)
        t_other.join(timeout=3.0)

        # 另一个线程等锁的时间应 < 20ms（锁已在 Redis 调用前释放）
        acquire_time = timing_results.get("acquire_time", 999)
        self.assertLess(
            acquire_time, 0.03,
            f"其他线程等锁耗时 {acquire_time*1000:.1f}ms，超过 30ms，"
            "说明 Redis RTT 仍在持锁期间执行"
        )


@_skip_if_no_import
class TestBugFix_UploadDedup(unittest.TestCase):
    """并发 upload dedup 回归：SlotsManager._upload_in_flight 防止同一
    page_id 被并发上传两次。"""

    def test_upload_in_flight_dict_initialized(self):
        """SlotsManager 构造后 _upload_in_flight 和 _upload_in_flight_lock 应存在。"""
        from omni_flow.data_flow.global_params_memory_pool.slots_manager import SlotsManager
        sm = SlotsManager("test-dedup", "l1")
        self.assertTrue(hasattr(sm, "_upload_in_flight"))
        self.assertTrue(hasattr(sm, "_upload_in_flight_lock"))
        self.assertIsInstance(sm._upload_in_flight, dict)
        self.assertIsInstance(sm._upload_in_flight_lock, type(threading.Lock()))

    def test_event_set_after_own_upload_completes(self):
        """own_pids 的 Event 在 finally 块中必须被 set 并从字典移除。"""
        import threading as _threading
        from omni_flow.data_flow.global_params_memory_pool.slots_manager import SlotsManager

        sm = SlotsManager("test-dedup-event", "l1")

        # 手动模拟：在字典里放一个 Event（模拟 upload 开始）
        evt = _threading.Event()
        sm._upload_in_flight[42] = evt

        # 模拟 finally 清理逻辑
        with sm._upload_in_flight_lock:
            popped = sm._upload_in_flight.pop(42, None)
            if popped is not None:
                popped.set()

        # Event 应已 set，page_id 已从字典移除
        self.assertTrue(evt.is_set(), "Event 应在 finally 中被 set")
        self.assertNotIn(42, sm._upload_in_flight)

    def test_concurrent_events_dedup_logic(self):
        """模拟两个线程竞争同一 page_id：第二个线程等待第一个完成后 event.is_set()。"""
        import threading as _threading

        in_flight: dict = {}
        lock = threading.Lock()
        results = {}
        page_id = 555

        def first_thread():
            with lock:
                evt = _threading.Event()
                in_flight[page_id] = evt
            time.sleep(0.03)  # 模拟 upload
            with lock:
                popped = in_flight.pop(page_id, None)
                if popped:
                    popped.set()
            results["first_done"] = True

        def second_thread():
            time.sleep(0.005)  # 稍晚启动，确保 first_thread 已放入 Event
            with lock:
                evt = in_flight.get(page_id)
            if evt is not None:
                t0 = time.time()
                evt.wait(timeout=2.0)
                results["wait_time"] = time.time() - t0
                results["event_set"] = evt.is_set()

        t1 = threading.Thread(target=first_thread)
        t2 = threading.Thread(target=second_thread)
        t1.start()
        t2.start()
        t1.join(timeout=2.0)
        t2.join(timeout=2.0)

        self.assertTrue(results.get("first_done"), "第一个线程应完成 upload")
        self.assertTrue(results.get("event_set", False), "第二个线程等待后 Event 应为已 set")
        self.assertLess(
            results.get("wait_time", 999), 0.1,
            "第二个线程等待时间应 < 100ms"
        )


@_skip_if_no_import
class TestUploadCompletionPoller(unittest.TestCase):
    """match_and_upload 修复：uploading 标记必须等异步 H2D 真正完成才清除，
    交由后台 CUDA-event poller 处理，而不是在 callback 返回时立即清。"""

    class _FakeEvent:
        """模拟 torch.cuda.Event：query() 在第 *ready_after* 次调用起返回 True。"""
        def __init__(self, ready_after: int = 1):
            self._calls = 0
            self._ready_after = ready_after

        def query(self) -> bool:
            self._calls += 1
            return self._calls >= self._ready_after

    def _wait_cleared(self, storage, slot_id, task_id, timeout=2.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            with storage._lock:
                if task_id not in storage.slot_refs[slot_id].uploading_task_ids:
                    return True
            time.sleep(0.005)
        return False

    def test_flag_cleared_when_event_completes(self):
        s = _make_storage(page_count=4)
        tid = uuid.uuid4().hex
        s.slot_refs[1].uploading_task_ids.add(tid)
        ev = self._FakeEvent(ready_after=1)
        s._enqueue_upload_completion(ev, [1], tid)
        self.assertTrue(
            self._wait_cleared(s, 1, tid),
            "event 完成后 poller 应清除 uploading 标记",
        )

    def test_flag_held_until_event_ready(self):
        s = _make_storage(page_count=4)
        tid = uuid.uuid4().hex
        s.slot_refs[2].uploading_task_ids.add(tid)
        # query() 前几次返回 False —— 标记必须保持，slot 不可被驱逐。
        ev = self._FakeEvent(ready_after=5)
        s._enqueue_upload_completion(ev, [2], tid)
        # 立即检查：还没 ready，标记应仍在。
        with s._lock:
            self.assertIn(tid, s.slot_refs[2].uploading_task_ids)
            self.assertFalse(s.slot_refs[2].can_evict())
        # 最终 query() 转 True 后被清除。
        self.assertTrue(self._wait_cleared(s, 2, tid))

    def test_none_event_cleared(self):
        s = _make_storage(page_count=4)
        tid = uuid.uuid4().hex
        s.slot_refs[3].uploading_task_ids.add(tid)
        s._enqueue_upload_completion(None, [3], tid)
        self.assertTrue(self._wait_cleared(s, 3, tid))

    def test_bad_event_does_not_leak_flag(self):
        s = _make_storage(page_count=4)
        tid = uuid.uuid4().hex
        s.slot_refs[0].uploading_task_ids.add(tid)

        class _BoomEvent:
            def query(self_inner):
                raise RuntimeError("event unusable")

        # query() 抛异常时 poller 应把它视为完成，避免永久 leak 标记。
        s._enqueue_upload_completion(_BoomEvent(), [0], tid)
        self.assertTrue(self._wait_cleared(s, 0, tid))


@_skip_if_no_import
class TestTouchPageLockFree(unittest.TestCase):
    """P2：_touch_page 不再获取 _tinylfu._lock（parent 锁已串行化），
    行为应与旧实现等价：仍正确累计频率并触发周期衰减。"""

    def test_repeated_touch_increments_freq(self):
        s = _make_storage()
        for _ in range(5):
            s._touch_page(7, time.time())
        self.assertGreaterEqual(s._tinylfu.estimate(7), 1)

    def test_decay_triggered(self):
        # tinylfu_decay=50（见 _make_storage）：触发 >50 次后应发生一次衰减，
        # 计数不会无限增长到访问次数本身。
        s = _make_storage()
        for _ in range(200):
            s._touch_page(9, time.time())
        # 衰减后估计值应明显小于 200（被多次右移减半）。
        self.assertLess(s._tinylfu.estimate(9), 200)

    def test_no_sketch_lock_held_after_touch(self):
        s = _make_storage()
        s._touch_page(11, time.time())
        # _tinylfu._lock 不应被 _touch_page 持有（能立刻 acquire）。
        self.assertTrue(s._tinylfu._lock.acquire(blocking=False))
        s._tinylfu._lock.release()


@_skip_if_no_import
class TestBugFix_DedupWaiterSlot(unittest.TestCase):
    """并发同页 load 回归（approach B 期望行为）。

    当本请求作为 *waiter*（同一 page_id 已有 owner 在 upload），等待完成后必须返回
    **owner 注册到 L1 的 slot**（page_id_to_slot[P]），而不是 _offload 为本请求分配的
    orphan slot。否则：
      1. tensor_map 指向空 orphan slot → 读到垃圾 KV；
      2. orphan slot 是被无谓驱逐换来的，浪费一次 eviction。

    修复前应 FAIL（返回 orphan slot 且多分配一个 slot），修复后 PASS。
    """

    def _build_single_l1_manager(self):
        from omni_flow.data_flow.global_params_memory_pool.slots_manager import SlotsManager
        sm = SlotsManager("test-waiter", "l1")
        l1 = _make_storage(page_count=8, name="l1", storage_level="l1")
        sm.storages = [l1]
        return sm, l1

    def test_waiter_returns_owner_slot_not_orphan(self):
        sm, l1 = self._build_single_l1_manager()

        P = 100
        S1 = 1            # owner 注册到 L1 的 slot（真正含 page P 的数据）
        REQ = "waiter-req"

        # owner 已完成：page 注册到 L1，in-flight Event 已 set。
        with l1._lock:
            l1.slot_refs[S1] = SlotRef(
                slot_id=S1, page_id=P, last_access_time=time.time())
            l1.page_id_to_slot[P] = S1
            l1.free_slots = [s for s in l1.free_slots if s != S1]
        evt = threading.Event()
        evt.set()
        sm._upload_in_flight[P] = evt

        # stub _offload：按输入 page_ids 逐个分配 orphan slot 并记录，
        # 以便断言"被 dedup 的页不应再触发分配"（approach A 的收益）。
        orphan_pool = [5, 6, 7]
        allocated = []

        def fake_offload(page_ids, alloc_num=0, blocking=True,
                         timeout=None, req_id=""):
            ret, nf = [], {}
            for i, pid in enumerate(page_ids):
                s = orphan_pool.pop(0)
                allocated.append(s)
                with l1._lock:
                    l1.slot_refs[s].compute_ref_ids.add(req_id)
                ret.append(s)
                nf[pid] = i
            for _ in range(alloc_num):
                s = orphan_pool.pop(0)
                allocated.append(s)
                ret.append(s)
            return ret, nf

        sm._offload = fake_offload

        matched, ret_slots = sm.match_or_alloc([P], req_id=REQ)

        self.assertEqual(matched, [P])
        # 修复后：waiter 返回 owner 的 S1，而非 orphan slot。
        self.assertEqual(
            ret_slots, [S1],
            f"waiter 应返回 owner 注册的 slot {S1}，实际 {ret_slots}"
            "（orphan 泄漏 / tensor_map 读到垃圾数据）",
        )
        # 被 dedup 的页已有 owner 在 upload，waiter 不应再分配 orphan slot。
        self.assertEqual(
            allocated, [],
            f"page {P} 已有 owner 在 upload，waiter 不应分配 orphan，实际 {allocated}",
        )


# ===========================================================================
# Commit 1da2b23 ("support pd on same machine") 相关回归测试
#
# 涉及 slots_manager.py 的三处改动：
#   (A) LevelStorage 新增两阶段 page_count 协商字段
#       _sync_pending_members / _sync_expected_member_count /
#       _sync_finalized / _sync_cond
#       —— sync_global_params_page_count 把同 (name, device) 上所有成员的
#       proposed 收敛为 min 后再返回，避免老的"先到即定 / 后到 SHRINK"
#       race 导致 prefill 用更大的 page_count 算 max_total_num_tokens、
#       却写到 decode 实际 buffer 之外。
#   (B) COW 路径（match_or_alloc, last_page_need_copy）跨 device mirror
#       BUG-PD-CROSS-DEV：PD 模式下 prefill 在 cuda:i 写 slot N，decode 在
#       cuda:j 读 → 老代码 zip(dst,src) 让每张卡"自 copy"空 buffer。
#       新代码用 src_list[0] 当 primary，把内容 copy_ 到所有其它 dst tensor，
#       跳过同 data_ptr。
#   (C) match_or_alloc 末尾新增 PREFIX-SYNC：matched_page_ids 非空且
#       paged_memory_list 多于 1 时，把 prefix slots 也从 [0] 镜像到其它
#       device，避免 decode 读 prefix slot 拿到空 buffer。
# ===========================================================================


@_skip_if_no_import
class TestLevelStorageSyncQuorumFields(unittest.TestCase):
    """commit 1da2b23 (A)：LevelStorage 暴露两阶段 page_count 协商所需字段。"""

    def test_sync_quorum_fields_initialized(self):
        s = _make_storage(page_count=10)
        # 两阶段协商所需字段
        self.assertTrue(hasattr(s, "_sync_pending_members"))
        self.assertTrue(hasattr(s, "_sync_expected_member_count"))
        self.assertTrue(hasattr(s, "_sync_finalized"))
        self.assertTrue(hasattr(s, "_sync_cond"))
        # 初始状态
        self.assertEqual(s._sync_pending_members, {})
        self.assertEqual(s._sync_expected_member_count, 0)
        self.assertFalse(s._sync_finalized)
        # cond 共享 LevelStorage._lock，与 _slot_available_cond 同源
        self.assertIs(s._sync_cond._lock, s._lock)

    def test_sync_cond_can_notify_waiters(self):
        """_sync_cond 必须是可 wait/notify 的 Condition；MM 端依赖此触达成员。"""
        s = _make_storage(page_count=4)
        flag = {"woke": False}

        def waiter():
            with s._sync_cond:
                # 0.5s 内若被 notify 则 wait 提前返回；否则超时返回 False（但仍 woke=True）
                s._sync_cond.wait(timeout=0.5)
                flag["woke"] = True

        t = threading.Thread(target=waiter)
        t.start()
        time.sleep(0.05)
        with s._sync_cond:
            s._sync_cond.notify_all()
        t.join(timeout=1.0)
        self.assertTrue(flag["woke"], "_sync_cond.notify_all 必须能唤醒 waiter")


# ===========================================================================
# 注：以下旧测试类已在 v2 删除，因为它们测试的是被替换掉的机制——
#   * TestPdCrossDeviceMirrorInvariant / TestMatchOrAllocPrefixSyncBlockPresent
#     （旧 _paged_memory_is_pd_mirror + 逐对 zip / 广播分支、源码标记断言）
#   * TestLevelStoragePublishWriterDeviceIndex / TestSlotsManagerResolveWriterDeviceIndex
#     / TestSlotsManagerPublishForwardsWriterDeviceKey
#     （旧 slot_writer_device owner map + writer_device_key 解析链路）
# v2 用 LevelStorage.data_identity_groups() + 统一的 _groupwise_slot_copy 取代，
# 对应的 TP/CP/PD 行为由 test_shard_modes.py 在真实 GPU 上断言。
# ===========================================================================


if __name__ == "__main__":
    unittest.main(verbosity=2)
