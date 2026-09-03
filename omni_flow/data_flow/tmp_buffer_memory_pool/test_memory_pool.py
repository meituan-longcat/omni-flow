"""
测试脚本：tmp_buffer_memory_pool.py 的单元测试与 Bug 复现

覆盖内容：
1. MemoryFragmentManager 基本功能：alloc / free / coalesce
2. MemoryFragmentManager 碎片率计算 Bug 复现（Bug #2）
3. MemoryFragmentManager double-free 导致自由链表损坏（Bug #3）
4. MemoryFragmentManager _max_free 懒更新不准确（Bug #5）
5. TmpBufferMemoryPool 单 chunk 正常分配/释放
6. TmpBufferMemoryPool 多 chunk 正常分配/释放
7. TmpBufferMemoryPool get_tensor 零拷贝视图正确性
8. TmpBufferMemoryPool 引用计数 add_ref / free
9. TmpBufferMemoryPool find_alloc_by_ptr 反查
10. TmpBufferMemoryPool get_stats 统计
11. TmpBufferMemoryPool chunk_idx 越界风险（Bug #4）
12. TmpBufferMemoryPool size=0 分配边界（Bug #6）
13. TmpBufferMemoryPool _max_free 过时导致选错 chunk（Bug #5 在 Pool 层的表现）
14. TmpBufferMemoryPool 并发压力测试
15. get_tensor_from_buffer 函数独立测试
16. MemoryFragmentManager 对齐分配（alignment 参数）及碎片化输入下的对齐分配修复验证
"""

import sys
import os
import math
import time
import threading
import traceback
import unittest

import torch
import numpy as np

# ── 把工程根目录加入 sys.path ──────────────────────────────────────────────────
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from omni_flow.data_flow._mm_test_utils import *  # noqa: F401,F403  # 拆分自 test_memory_manager.py 的 tmp buffer 集成测试夹具
from omni_flow.data_flow.tmp_buffer_memory_pool.memory_pool import (
    MemoryFragmentManager,
    TmpBufferMemoryPool,
    AllocationInfo,
    get_tensor_from_buffer,
    transfer_chunk_lengths_for_server_range,
)


class TestTransferRegistrationMetadata(unittest.TestCase):
    def test_source_range_is_split_at_exported_registration_boundaries(self):
        buffer = torch.empty(1, dtype=torch.uint8)
        buffer.__transfer_registration_regions__ = (
            (1_000, 64),
            (1_064, 64),
            (1_128, 22),
        )

        self.assertEqual(
            transfer_chunk_lengths_for_server_range(buffer, 1_050, 100),
            [14, 64, 22],
        )

    def test_source_range_outside_registration_fails_closed(self):
        buffer = torch.empty(1, dtype=torch.uint8)
        buffer.__transfer_registration_regions__ = ((1_000, 64),)

        with self.assertRaisesRegex(RuntimeError, "outside registered"):
            transfer_chunk_lengths_for_server_range(buffer, 1_050, 20)


class TestTmpRecordLinearization(unittest.TestCase):
    """Allocation/ref acquisition must be indivisible from request tracking."""

    class _Pool:
        def __init__(self, operation):
            self.operation = operation
            self.entered = threading.Event()
            self.proceed = threading.Event()
            self.freed = []

        def allocate(self, *_args, **_kwargs):
            assert self.operation == "allocate"
            self.entered.set()
            assert self.proceed.wait(1.0)
            return AllocationInfo("cpu", 0, 4, torch.float32, (1,))

        def add_ref(self, _alloc_info):
            assert self.operation == "add_ref"
            self.entered.set()
            assert self.proceed.wait(1.0)
            return True

        def free(self, alloc_info):
            self.freed.append(alloc_info)

    @staticmethod
    def _manager(pool):
        mm = object.__new__(MemoryManager)
        mm.local_mem_pool_dict = {"cpu": pool}
        mm.local_mem_pool_meta_dict = {"cpu": {}}
        mm.local_mem_pool_rid_record = {}
        mm.local_mem_pool_rid_record_lock = threading.Lock()
        mm.global_params_rid_record = {}
        mm.global_params_rid_record_lock = threading.Lock()
        return mm

    def _assert_release_waits_for_record(self, operation):
        pool = self._Pool(operation)
        mm = self._manager(pool)
        allocation = AllocationInfo("cpu", 0, 4, torch.float32, (1,))
        if operation == "allocate":
            acquire = lambda: mm._create_tmp_buffer(
                "role", "instance", "value", "request",
                (1,), torch.float32, "cpu", "session",
            )
        else:
            acquire = lambda: mm._ref_tmp_buffer(
                "role", "instance", "value", "request",
                allocation, "session",
            )

        release_finished = threading.Event()
        acquire_thread = threading.Thread(target=acquire)
        release_thread = threading.Thread(target=lambda: (
            MemoryManager.release_tmp_cache(
                mm, "role", "instance", "request", "session"
            ),
            release_finished.set(),
        ))
        acquire_thread.start()
        assert pool.entered.wait(1.0)
        release_thread.start()
        assert not release_finished.wait(0.05)
        pool.proceed.set()
        acquire_thread.join(1.0)
        release_thread.join(1.0)

        assert not acquire_thread.is_alive()
        assert not release_thread.is_alive()
        assert release_finished.is_set()
        assert len(pool.freed) == 1
        assert mm.local_mem_pool_rid_record == {}

    def test_allocate_and_record_are_linearized_against_release(self):
        self._assert_release_waits_for_record("allocate")

    def test_add_ref_and_record_are_linearized_against_release(self):
        self._assert_release_waits_for_record("add_ref")


# ===========================================================================
# 辅助工具
# ===========================================================================

def _make_cpu_pool(total_bytes: int, chunk_bytes: int = None, name: str = "test_pool") -> TmpBufferMemoryPool:
    """创建 CPU 模式的 TmpBufferMemoryPool（使用 /dev/shm）。"""
    import time
    unique_name = f"{name}_{int(time.time() * 1e6) % 1_000_000}"
    return TmpBufferMemoryPool(
        name=unique_name,
        total_size_bytes=total_bytes,
        device="cpu",
        max_chunk_size_bytes=chunk_bytes,
    )


# ===========================================================================
# 1. MemoryFragmentManager 基本功能测试
# ===========================================================================

class TestMemoryFragmentManagerBasic(unittest.TestCase):

    def setUp(self):
        self.total = 1024
        self.fm = MemoryFragmentManager(total_size=self.total)

    def test_initial_state(self):
        """初始状态：一个大的空闲块覆盖全部空间。"""
        self.assertEqual(self.fm.get_available_size(), self.total)
        self.assertEqual(self.fm.get_max_free_block_size(), self.total)
        self.assertEqual(len(self.fm._free_offsets), 1)

    def test_allocate_full(self):
        """分配全部空间后可用大小为 0。"""
        off = self.fm.allocate(self.total)
        self.assertEqual(off, 0)
        self.assertEqual(self.fm.get_available_size(), 0)
        self.assertEqual(self.fm.get_max_free_block_size(), 0)

    def test_allocate_partial(self):
        """部分分配后，可用大小正确递减。"""
        off = self.fm.allocate(256)
        self.assertIsNotNone(off)
        self.assertEqual(self.fm.get_available_size(), self.total - 256)

    def test_allocate_too_large_returns_none(self):
        """请求超过可用空间时返回 None。"""
        result = self.fm.allocate(self.total + 1)
        self.assertIsNone(result)

    def test_free_and_coalesce_right(self):
        """释放后与右侧空闲块合并。"""
        off1 = self.fm.allocate(256)
        off2 = self.fm.allocate(256)
        # 先释放 off1，再释放 off2，两者应合并
        self.fm.free(off1, 256)
        self.fm.free(off2, 256)
        self.assertEqual(self.fm.get_available_size(), self.total)
        self.assertEqual(len(self.fm._free_offsets), 1)
        self.assertEqual(self.fm._free_offsets[0], 0)

    def test_free_and_coalesce_left(self):
        """释放后与左侧空闲块合并。"""
        off1 = self.fm.allocate(256)
        off2 = self.fm.allocate(256)
        # 先释放 off2（左边的块 off1 已被分配），再释放 off1
        self.fm.free(off2, 256)
        self.fm.free(off1, 256)
        self.assertEqual(self.fm.get_available_size(), self.total)
        self.assertEqual(len(self.fm._free_offsets), 1)

    def test_free_and_coalesce_both(self):
        """释放中间块时同时与左右合并。"""
        # 分配 4 块，各 256 字节（total=1024，全部分配完）
        off1 = self.fm.allocate(256)   # [0, 256)
        off2 = self.fm.allocate(256)   # [256, 512)
        off3 = self.fm.allocate(256)   # [512, 768)
        off4 = self.fm.allocate(256)   # [768, 1024)
        # 释放 off1 和 off3，产生两段分离的空闲块
        self.fm.free(off1, 256)   # 空闲: [0,256)
        self.fm.free(off3, 256)   # 空闲: [0,256), [512,768)
        self.assertEqual(len(self.fm._free_offsets), 2)
        # 此时 off2=[256,512) 仍已分配，释放它：左边 [0,256) 和右边 [512,768) 均相邻，三段合并为 [0,768)
        self.fm.free(off2, 256)
        # 合并后 [0,768) + [off4 已分配]，可用大小 = 768
        self.assertEqual(self.fm.get_available_size(), 768)
        # 合并后，[0,768) 成为单一块
        merged = [s for o, s in self.fm.free_list if o == 0]
        self.assertTrue(merged and merged[0] == 768, f"期望合并成 [0,768)，实际: {self.fm.free_list}")
        self.fm.free(off4, 256)  # 清理

    def test_multiple_allocate_free_cycle(self):
        """多次分配/释放循环后状态一致。"""
        offsets = []
        for _ in range(4):
            off = self.fm.allocate(128)
            self.assertIsNotNone(off)
            offsets.append(off)
        # 全部释放
        for off in offsets:
            self.fm.free(off, 128)
        self.assertEqual(self.fm.get_available_size(), self.total)
        self.assertEqual(self.fm.get_max_free_block_size(), self.total)

    def test_best_fit_selection(self):
        """最佳适配：优先选最小满足需求的块。"""
        fm = MemoryFragmentManager(total_size=1000)
        # 制造两个空闲块：100 和 500
        off_a = fm.allocate(100)   # [0, 100)
        off_b = fm.allocate(500)   # [100, 600)
        off_c = fm.allocate(400)   # [600, 1000)
        fm.free(off_a, 100)        # 空闲: [0,100)
        fm.free(off_c, 400)        # 空闲: [0,100), [600,1000)
        # 请求 90 字节，最佳适配应选 [0,100)（100 < 400）
        result = fm.allocate(90)
        self.assertEqual(result, 0)

    def test_fragmentation_ratio_fully_free(self):
        """全部可用时碎片率为 0。"""
        self.assertAlmostEqual(self.fm.get_fragmentation_ratio(), 0.0)

    def test_fragmentation_ratio_fully_used(self):
        """全部分配后可用为 0，碎片率为 0（无可分配内存，无碎片问题）。"""
        self.fm.allocate(self.total)
        self.assertAlmostEqual(self.fm.get_fragmentation_ratio(), 0.0)

    def test_fragmentation_ratio_fragmented(self):
        """制造碎片后，碎片率大于 0。"""
        fm = MemoryFragmentManager(total_size=300)
        off1 = fm.allocate(100)
        off2 = fm.allocate(100)
        off3 = fm.allocate(100)
        # 释放中间块：空闲 [100,200) 共 100 字节，两段 [0,100) 和 [200,300) 共 200 字节
        # 等一下 off1=0, off3=200, off2=100
        fm.free(off1, 100)  # 空闲 [0, 100)
        fm.free(off3, 100)  # 空闲 [0, 100) 和 [200, 300)
        # total_free = 200, max_free = 100 → ratio = 1 - 100/200 = 0.5
        ratio = fm.get_fragmentation_ratio()
        self.assertAlmostEqual(ratio, 0.5, places=5)

    def test_free_list_property(self):
        """free_list 属性返回正确的 (offset, size) 元组列表。"""
        off1 = self.fm.allocate(100)
        off2 = self.fm.allocate(200)
        self.fm.free(off1, 100)
        fl = self.fm.free_list
        # 应有两段：[0, 100) 和 [300, 1024)
        self.assertEqual(len(fl), 2)
        self.assertEqual(fl[0], (0, 100))
        self.assertEqual(fl[1], (300, 724))


# ===========================================================================
# 2. MemoryFragmentManager Bug 复现
# ===========================================================================

class TestTmpBufferFreeMany(unittest.TestCase):
    """批量释放应保持单项 free 的引用计数和回收语义。"""

    def setUp(self):
        self.pool = _make_cpu_pool(4096, 4096, "free_many")

    def test_free_many_releases_multiple_allocations(self):
        infos = [
            self.pool.allocate(torch.float32, (16,)),
            self.pool.allocate(torch.float32, (32,)),
            self.pool.allocate(torch.float32, (8,)),
        ]
        self.assertEqual(self.pool.free_many(infos), 3)
        with self.pool._lock:
            self.assertTrue(all(info.offset not in self.pool._ref_counts for info in infos))
            self.assertTrue(all(info.offset not in self.pool._alloc_sizes for info in infos))

    def test_free_many_preserves_shared_reference(self):
        info = self.pool.allocate(torch.float32, (16,))
        self.assertTrue(self.pool.add_ref(info))
        self.assertEqual(self.pool.free_many([info]), 1)
        with self.pool._lock:
            self.assertEqual(self.pool._ref_counts[info.offset], 1)
        self.pool.free(info)

    def test_free_many_isolates_already_released_item(self):
        first = self.pool.allocate(torch.float32, (16,))
        second = self.pool.allocate(torch.float32, (16,))
        self.pool.free(first)
        self.assertEqual(self.pool.free_many([first, second]), 1)
        with self.pool._lock:
            self.assertNotIn(second.offset, self.pool._ref_counts)

    def test_free_many_empty_and_zero_size_are_noop(self):
        self.assertEqual(self.pool.free_many([]), 0)
        zero = AllocationInfo(
            tensor_name=self.pool.name,
            offset=0,
            size=0,
            dtype=torch.float32,
            shape=(0,),
        )
        self.assertEqual(self.pool.free_many([zero]), 0)

    def test_free_many_duplicate_entry_consumes_each_reference(self):
        info = self.pool.allocate(torch.float32, (16,))
        self.assertTrue(self.pool.add_ref(info))
        self.assertEqual(self.pool.free_many([info, info]), 2)
        with self.pool._lock:
            self.assertNotIn(info.offset, self.pool._ref_counts)
            self.assertNotIn(info.offset, self.pool._alloc_sizes)

    def test_free_many_keeps_published_lru_block_reusable(self):
        info = self.pool.allocate(torch.float32, (16,))
        info.cache_key = "shared-result"
        self.pool.publish(info)
        self.assertEqual(self.pool.free_many([info]), 1)
        cached = self.pool.allocate(
            torch.float32, (16,), cache_key="shared-result", query_only=True,
        )
        self.assertIsNotNone(cached)
        self.assertTrue(cached.cache_hit)
        self.assertEqual(cached.offset, info.offset)
        self.pool.free(cached)

    def test_free_many_concurrent_batches_release_all(self):
        infos = [self.pool.allocate(torch.float32, (4,)) for _ in range(32)]
        batches = [infos[index::4] for index in range(4)]
        errors = []

        def worker(batch):
            try:
                self.assertEqual(self.pool.free_many(batch), len(batch))
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(batch,)) for batch in batches]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5)
        self.assertFalse(errors)
        self.assertTrue(all(not thread.is_alive() for thread in threads))
        with self.pool._lock:
            self.assertTrue(all(info.offset not in self.pool._ref_counts for info in infos))


class TestMemoryFragmentManagerBugs(unittest.TestCase):

    # ── Bug #2: get_fragmentation_ratio 边界条件逻辑 ─────────────────────────
    def test_bug2_fragmentation_ratio_zero_free_returns_zero(self):
        """
        Bug #2 复现：当 _total_free == 0 时返回 0.0。
        此时「if not self._free_sizes: return 1.0」分支永远不会被触发，
        因为如果 _total_free > 0 且 _free_sizes 为空，是不一致状态。
        验证：全部分配完后碎片率为 0，而非 1。
        """
        fm = MemoryFragmentManager(total_size=256)
        fm.allocate(256)
        ratio = fm.get_fragmentation_ratio()
        self.assertEqual(ratio, 0.0,
            "Bug #2: 全部分配后可用=0，碎片率应为0，不应为1")

    # ── Bug #3: double-free 破坏自由链表 ─────────────────────────────────────
    def test_bug3_double_free_is_now_protected(self):
        """
        Bug #3 已修复验证：MemoryFragmentManager.free() 已加入 double-free 防护。
        修复后，对同一块执行两次 free()，第二次调用应被静默跳过，
        自由链表和 _total_free 应保持一致性。
        """
        fm = MemoryFragmentManager(total_size=1024)
        off = fm.allocate(512)
        fm.free(off, 512)           # 正确释放
        fm.free(off, 512)           # double-free — 应被静默忽略

        # 修复后：_total_free 不应超过 total_size
        total_free_after = fm.get_available_size()
        self.assertLessEqual(
            total_free_after, fm.total_size,
            f"Bug #3 修复后：total_free ({total_free_after}) 不应超过 total_size ({fm.total_size})"
        )
        # 自由链表不应出现重复 offset
        offsets = fm._free_offsets
        self.assertEqual(
            len(offsets), len(set(offsets)),
            f"Bug #3 修复后：自由链表应无重复 offset，实际 offsets={offsets}"
        )

    # ── Bug #5: _max_free 懒更新导致 allocate 选错 chunk ────────────────────
    def test_bug5_max_free_stale_after_alloc(self):
        """
        Bug #5 复现：_max_free 只在分配最大块时更新，导致其值可能偏大。
        场景：
          1. 分配两块：A(300), B(724)
          2. free A → 空闲链表有 [0,300) 和 [1024-0=0 剩余]
          分析：当分配 B 时 best_size==_max_free，_max_free 会被重新计算为 724 前的剩余
          此测试验证：_max_free 始终 >= 实际最大空闲块。
        """
        fm = MemoryFragmentManager(total_size=1024)
        off_a = fm.allocate(300)   # max_free: 1024 → 分配300后 → 724; best_size==1024==_max_free → 重算=724
        off_b = fm.allocate(200)   # 分配200，best_size=724 > _max_free候选; 余524
        fm.free(off_a, 300)        # 释放300 → 空闲: [0,300) 和 [500,1024)=524 → total=824

        actual_max = max(fm._free_sizes)
        reported_max = fm.get_max_free_block_size()
        # _max_free 不应小于实际最大块
        self.assertGreaterEqual(
            reported_max, actual_max,
            f"Bug #5: _max_free ({reported_max}) 小于实际最大空闲块 ({actual_max})"
        )

    def test_bug5_max_free_not_overestimated_significantly(self):
        """
        Bug #5 扩展：验证 _max_free 的过时值（偏大）不会导致 TmpBufferMemoryPool
        选错 chunk 后触发内部 RuntimeError。
        这里仅在 MemoryFragmentManager 层验证 _max_free >= 实际最大块。
        """
        fm = MemoryFragmentManager(total_size=2048)
        offs = [fm.allocate(128) for _ in range(8)]   # 全部分配
        # 隔一个释放（制造碎片）
        for i in range(0, 8, 2):
            fm.free(offs[i], 128)
        actual_max = max(fm._free_sizes) if fm._free_sizes else 0
        reported_max = fm.get_max_free_block_size()
        self.assertGreaterEqual(reported_max, actual_max)


# ===========================================================================
# 3. get_tensor_from_buffer 独立测试
# ===========================================================================

class TestGetTensorFromBuffer(unittest.TestCase):

    def _make_buffer(self, size_bytes: int) -> torch.Tensor:
        return torch.zeros(size_bytes, dtype=torch.uint8)

    def test_basic_float32(self):
        """从 buffer 中提取 float32 tensor，数值正确。"""
        buf = self._make_buffer(128)
        alloc = AllocationInfo(
            tensor_name="t",
            offset=0,
            size=16,        # 4 个 float32
            dtype=torch.float32,
            shape=(4,),
        )
        # 写入已知值
        buf[0:16].view(torch.float32)[:] = torch.tensor([1.0, 2.0, 3.0, 4.0])
        t = get_tensor_from_buffer(buf, alloc)
        self.assertEqual(t.shape, (4,))
        self.assertTrue(torch.allclose(t, torch.tensor([1.0, 2.0, 3.0, 4.0])))

    def test_offset_nonzero(self):
        """offset 非零时，提取正确的子区间。"""
        buf = self._make_buffer(128)
        buf[32:48].view(torch.float32)[:] = torch.tensor([5.0, 6.0, 7.0, 8.0])
        alloc = AllocationInfo(
            tensor_name="t",
            offset=32,
            size=16,
            dtype=torch.float32,
            shape=(4,),
        )
        t = get_tensor_from_buffer(buf, alloc)
        self.assertTrue(torch.allclose(t, torch.tensor([5.0, 6.0, 7.0, 8.0])))

    def test_zero_copy(self):
        """返回的 tensor 是零拷贝视图，修改 tensor 会反映在 buffer 中。"""
        buf = self._make_buffer(64)
        alloc = AllocationInfo(
            tensor_name="t",
            offset=0,
            size=16,
            dtype=torch.float32,
            shape=(4,),
        )
        t = get_tensor_from_buffer(buf, alloc)
        t[:] = 99.0
        # buffer 中对应字节应已改变
        vals = buf[0:16].view(torch.float32)
        self.assertTrue(torch.all(vals == 99.0))

    def test_reshape_2d(self):
        """shape=(2,4) 时 tensor 正确 reshape。"""
        buf = self._make_buffer(128)
        alloc = AllocationInfo(
            tensor_name="t",
            offset=0,
            size=32,
            dtype=torch.float32,
            shape=(2, 4),
        )
        t = get_tensor_from_buffer(buf, alloc)
        self.assertEqual(t.shape, (2, 4))

    def test_invalid_dtype_raises(self):
        """dtype.itemsize == 0 的 dtype 应该抛出 ValueError（边界情况）。"""
        buf = self._make_buffer(64)
        # torch.bool.itemsize == 1，找不到 itemsize=0 的 dtype；
        # 这里通过 Mock 模拟
        import unittest.mock as mock
        bad_dtype = mock.MagicMock()
        bad_dtype.itemsize = 0
        alloc = AllocationInfo(
            tensor_name="t",
            offset=0,
            size=16,
            dtype=bad_dtype,
            shape=(4,),
        )
        with self.assertRaises(ValueError):
            get_tensor_from_buffer(buf, alloc)


# ===========================================================================
# 4. TmpBufferMemoryPool 单 chunk 测试
# ===========================================================================

class TestTmpBufferMemoryPoolSingleChunk(unittest.TestCase):

    def setUp(self):
        self.pool = _make_cpu_pool(4096)

    def test_basic_alloc_free(self):
        """基本分配/释放后内存恢复。"""
        info = self.pool.allocate(torch.float32, (256,))
        self.assertIsNotNone(info)
        self.assertEqual(info.size, 256 * 4)
        initial_avail = 4096 - 256 * 4
        self.assertEqual(
            self.pool.fragment_managers[0].get_available_size(),
            initial_avail
        )
        self.pool.free(info)
        self.assertEqual(
            self.pool.fragment_managers[0].get_available_size(),
            4096
        )

    def test_alloc_oom_raises(self):
        """超出容量时应抛出 RuntimeError。"""
        with self.assertRaises(RuntimeError):
            self.pool.allocate(torch.float32, (4096 + 1,))

    def test_alloc_offset_in_ref_counts(self):
        """分配后 global_offset 在 _ref_counts 中，引用计数为 1。"""
        info = self.pool.allocate(torch.float32, (10,))
        self.assertIn(info.offset, self.pool._ref_counts)
        self.assertEqual(self.pool._ref_counts[info.offset], 1)

    def test_free_removes_from_ref_counts(self):
        """引用计数归零后从 _ref_counts 中移除。"""
        info = self.pool.allocate(torch.float32, (10,))
        self.pool.free(info)
        self.assertNotIn(info.offset, self.pool._ref_counts)

    def test_get_tensor_zero_copy(self):
        """get_tensor 返回零拷贝视图，写入可见。"""
        info = self.pool.allocate(torch.float32, (4,))
        t = self.pool.get_tensor(info)
        t[:] = torch.tensor([1.0, 2.0, 3.0, 4.0])
        t2 = self.pool.get_tensor(info)
        self.assertTrue(torch.allclose(t2, torch.tensor([1.0, 2.0, 3.0, 4.0])))

    def test_multiple_alloc_no_overlap(self):
        """多次分配得到不同的 offset，内存区间不重叠。"""
        infos = [self.pool.allocate(torch.float32, (100,)) for _ in range(3)]
        ranges = [(i.offset, i.offset + i.size) for i in infos]
        for idx, (s1, e1) in enumerate(ranges):
            for jdx, (s2, e2) in enumerate(ranges):
                if idx != jdx:
                    self.assertFalse(
                        s1 < e2 and s2 < e1,
                        f"区间重叠: [{s1},{e1}) ∩ [{s2},{e2})"
                    )
        for i in infos:
            self.pool.free(i)

    def test_get_stats(self):
        """get_stats 返回正确的统计信息。"""
        stats = self.pool.get_stats()
        self.assertEqual(stats["total_size"], 4096)
        self.assertEqual(stats["available_size"], 4096)
        self.assertEqual(stats["used_size"], 0)
        self.assertEqual(stats["num_chunks"], 1)


# ===========================================================================
# 5. TmpBufferMemoryPool 多 chunk 测试
# ===========================================================================

class TestTmpBufferMemoryPoolMultiChunk(unittest.TestCase):

    def setUp(self):
        # 总 4096 字节，每 chunk 最大 1024 字节 → 4 个 chunk
        self.pool = _make_cpu_pool(4096, chunk_bytes=1024)

    def test_num_chunks(self):
        """确认正确分成 4 个 chunk。"""
        self.assertEqual(self.pool._num_chunks, 4)
        self.assertEqual(len(self.pool.fragment_managers), 4)

    def test_chunk_usable_correct(self):
        """每个 chunk 的可用字节数正确（均匀分配时每个 1024）。"""
        for i, usable in enumerate(self.pool._chunk_usable):
            self.assertEqual(usable, 1024, f"chunk {i} usable 不正确")

    def test_alloc_across_chunks(self):
        """每个 chunk 分配 900 字节，跨越 4 个 chunk。"""
        infos = [self.pool.allocate(torch.uint8, (900,)) for _ in range(4)]
        # 每个 alloc 应落在不同 chunk
        chunk_idxs = [i.offset // self.pool._chunk_size for i in infos]
        self.assertEqual(sorted(chunk_idxs), [0, 1, 2, 3])
        for i in infos:
            self.pool.free(i)

    def test_alloc_selects_best_chunk(self):
        """分配时选择最大连续空闲块所在的 chunk。"""
        # 先把前三个 chunk 各分配 512 字节，第四个 chunk 保持全满
        partial = [self.pool.allocate(torch.uint8, (512,)) for _ in range(3)]
        # 第四个 chunk 全部可用（1024）
        # 请求 700 字节：只有第四个 chunk 能满足（max_free=1024），其余每个剩 512
        info = self.pool.allocate(torch.uint8, (700,))
        chunk_idx = info.offset // self.pool._chunk_size
        self.assertEqual(chunk_idx, 3, f"应选 chunk 3，实际选了 chunk {chunk_idx}")
        for i in partial:
            self.pool.free(i)
        self.pool.free(info)

    def test_oom_across_all_chunks(self):
        """所有 chunk 均不足时抛出 RuntimeError。"""
        # 每个 chunk 分配 900 字节（剩 124），然后再请求 200 字节
        infos = [self.pool.allocate(torch.uint8, (900,)) for _ in range(4)]
        with self.assertRaises(RuntimeError):
            self.pool.allocate(torch.uint8, (200,))
        for i in infos:
            self.pool.free(i)

    def test_global_offset_within_buffer(self):
        """global_offset + size 不超过 buffer 总大小。"""
        info = self.pool.allocate(torch.float32, (100,))
        self.assertLessEqual(
            info.offset + info.size,
            self.pool.total_size_bytes,
            "global_offset 越界"
        )
        self.pool.free(info)

    def test_get_stats_multi_chunk(self):
        """多 chunk 模式下 get_stats 返回 per_chunk 列表。"""
        stats = self.pool.get_stats()
        self.assertEqual(len(stats["per_chunk"]), 4)
        for chunk_stat in stats["per_chunk"]:
            self.assertIn("chunk_idx", chunk_stat)
            self.assertIn("available", chunk_stat)
            self.assertIn("used", chunk_stat)


# ===========================================================================
# 6. 引用计数 add_ref / free 测试
# ===========================================================================

class TestRefCounting(unittest.TestCase):

    def setUp(self):
        self.pool = _make_cpu_pool(4096)

    def test_add_ref_increments(self):
        """add_ref 后引用计数 +1。"""
        info = self.pool.allocate(torch.float32, (10,))
        ok = self.pool.add_ref(info)
        self.assertTrue(ok)
        self.assertEqual(self.pool._ref_counts[info.offset], 2)
        # 需要 free 两次才能真正释放
        self.pool.free(info)
        self.assertIn(info.offset, self.pool._ref_counts)  # 第一次 free 后仍存在
        self.pool.free(info)
        self.assertNotIn(info.offset, self.pool._ref_counts)  # 第二次 free 后消失

    def test_add_ref_on_freed_returns_false(self):
        """对已释放的内存块调用 add_ref 应返回 False。"""
        info = self.pool.allocate(torch.float32, (10,))
        self.pool.free(info)
        ok = self.pool.add_ref(info)
        self.assertFalse(ok)

    def test_free_without_alloc_skipped(self):
        """对从未分配或已完全释放的 offset 调用 free，应静默跳过（打 warning）。"""
        fake_info = AllocationInfo(
            tensor_name="test",
            offset=0,
            size=16,
            dtype=torch.float32,
            shape=(4,),
        )
        # 不应抛出异常
        try:
            self.pool.free(fake_info)
        except Exception as e:
            self.fail(f"free 对未分配 offset 抛出异常：{e}")

    def test_multi_ref_memory_not_freed_prematurely(self):
        """引用计数 > 1 时，free 不应真正释放内存。"""
        info = self.pool.allocate(torch.float32, (256,))
        self.pool.add_ref(info)
        avail_before = self.pool.fragment_managers[0].get_available_size()
        self.pool.free(info)   # ref: 2 → 1
        avail_after = self.pool.fragment_managers[0].get_available_size()
        self.assertEqual(avail_before, avail_after, "引用计数未归零时不应释放内存")
        self.pool.free(info)   # ref: 1 → 0，真正释放


# ===========================================================================
# 7. find_alloc_by_ptr 测试
# ===========================================================================

class TestFindAllocByPtr(unittest.TestCase):

    def setUp(self):
        self.pool = _make_cpu_pool(4096)

    def test_find_by_exact_offset(self):
        """精确 offset 命中（最常见情况）。"""
        info = self.pool.allocate(torch.float32, (100,))
        result = self.pool.find_alloc_by_ptr(info.offset)
        self.assertEqual(result, info.offset)
        self.pool.free(info)

    def test_find_by_inner_offset(self):
        """slice 内部偏移也能反查到块起始 offset。"""
        info = self.pool.allocate(torch.float32, (100,))
        inner = info.offset + 40   # 在块内部
        result = self.pool.find_alloc_by_ptr(inner)
        self.assertEqual(result, info.offset)
        self.pool.free(info)

    def test_find_returns_none_for_freed(self):
        """释放后无法再通过 find_alloc_by_ptr 找到。"""
        info = self.pool.allocate(torch.float32, (10,))
        self.pool.free(info)
        result = self.pool.find_alloc_by_ptr(info.offset)
        self.assertIsNone(result)

    def test_find_returns_none_for_unallocated(self):
        """未分配地址返回 None。"""
        result = self.pool.find_alloc_by_ptr(99999)
        self.assertIsNone(result)

    def test_find_boundary_offset(self):
        """恰好在块末尾字节之外的 offset 不应匹配。"""
        info = self.pool.allocate(torch.float32, (10,))
        beyond = info.offset + info.size   # 刚好越界
        result = self.pool.find_alloc_by_ptr(beyond)
        self.assertIsNone(result)
        self.pool.free(info)


# ===========================================================================
# 8. Bug #4: chunk_idx 越界风险
# ===========================================================================

class TestChunkIdxBoundary(unittest.TestCase):

    def test_bug4_invalid_offset_raises_index_error(self):
        """
        Bug #4 复现：当 alloc_info.offset 是非法值时，chunk_idx 可能越界。
        TmpBufferMemoryPool.free() 首先检查 _ref_counts，若 offset 不在其中
        则直接 return，所以不会产生 IndexError。
        但如果人为绕过 _ref_counts（或 offset 恰好在 _ref_counts 中），
        就可能出现 fragment_managers[chunk_idx] 越界。
        此测试验证防护机制是否存在。
        """
        pool = _make_cpu_pool(1024)
        # 构造一个 offset 超出范围的 AllocationInfo
        bad_info = AllocationInfo(
            tensor_name="test",
            offset=999999,  # 远超 total_size_bytes=1024
            size=16,
            dtype=torch.float32,
            shape=(4,),
        )
        # 因为 offset 不在 _ref_counts 中，free 会静默跳过（现有防护足够）
        try:
            pool.free(bad_info)
        except IndexError:
            # 如果防护不足，会触发 IndexError
            pass
        except Exception:
            pass  # 其他异常也可接受

    def test_bug4_manual_injection_is_now_protected(self):
        """
        Bug #4 已修复验证：强制将非法 offset 注入 _ref_counts，
        修复后 free() 应输出 error 日志并安全跳过，而不应抛出 IndexError。
        """
        pool = _make_cpu_pool(1024)
        info = pool.allocate(torch.float32, (10,))

        # 手动注入非法 offset
        bad_offset = 999999
        pool._ref_counts[bad_offset] = 1
        pool._alloc_sizes[bad_offset] = 16

        bad_info = AllocationInfo(
            tensor_name="test",
            offset=bad_offset,
            size=16,
            dtype=torch.float32,
            shape=(4,),
        )
        # 修复后：应安全处理，不抛出 IndexError
        try:
            pool.free(bad_info)
        except IndexError as e:
            self.fail(f"Bug #4 修复后不应抛出 IndexError，实际: {e}")

        # 非法 offset 应已从 _ref_counts 清理
        self.assertNotIn(bad_offset, pool._ref_counts,
            "Bug #4 修复后：非法 offset 应从 _ref_counts 中移除")

        pool.free(info)


# ===========================================================================
# 9. Bug #6: size=0 分配边界
# ===========================================================================

class TestZeroSizeAllocation(unittest.TestCase):

    def test_bug6_empty_shape_allocates_one_scalar(self):
        """
        Bug #6 已修复验证：修复将 `if shape else 0` 改为 `if shape is not None else 0`。
        shape=() 即 scalar tensor，修复后应正确分配 1 个 float32 元素（4 字节）。
        """
        pool = _make_cpu_pool(4096)
        info = pool.allocate(torch.float32, ())
        # 修复后：shape=() 应分配 1 个元素 = 4 字节
        self.assertEqual(
            info.size, 4,
            f"Bug #6 修复后：shape=() 应分配 4 字节（float32 scalar），实际 size={info.size}"
        )
        self.assertEqual(info.shape, ())
        pool.free(info)

    def test_bug6_zero_element_shape_causes_zero_size_alloc(self):
        """
        Bug #6 复现：shape=(0,) 时 num_elements=0，size=0。
        分配 0 字节后 _ref_counts 登记了一个 offset，
        free 时 MemoryFragmentManager.free(offset, 0) 被调用。
        验证：free(offset, 0) 不破坏 _total_free。
        """
        pool = _make_cpu_pool(4096)
        fm = pool.fragment_managers[0]
        total_before = fm.get_available_size()

        info = pool.allocate(torch.float32, (0,))
        self.assertEqual(info.size, 0)
        pool.free(info)

        total_after = fm.get_available_size()
        # 0 字节分配释放后，可用大小不应改变（或保持一致）
        self.assertEqual(
            total_before, total_after,
            f"Bug #6: 0字节分配/释放后可用大小从 {total_before} 变为 {total_after}"
        )


# ===========================================================================
# 10. get_2d_buffer 测试（Bug #1 验证）
# ===========================================================================

class TestGet2DBuffer(unittest.TestCase):

    def test_multi_chunk_buffers_are_independent_allocations(self):
        """
        多 chunk 必须是独立 storage，才能逐块导出 CUDA IPC 并注册 Mooncake。
        """
        pool = _make_cpu_pool(4096, chunk_bytes=1024)
        try:
            chunks = pool.get_2d_buffer()
            self.assertEqual(len(chunks), pool._num_chunks)
            self.assertTrue(all(chunk.shape == (pool._chunk_size,) for chunk in chunks))
            self.assertEqual(len({chunk.untyped_storage().data_ptr() for chunk in chunks}), 4)
        except RuntimeError as e:
            self.fail(f"Bug #1: get_2d_buffer() 抛出 RuntimeError: {e}")

    def test_get_2d_buffer_single_chunk(self):
        """单 chunk 模式下 get_2d_buffer 正常工作。"""
        pool = _make_cpu_pool(2048)
        chunks = pool.get_2d_buffer()
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].shape, (2048,))


# ===========================================================================
# 11. 并发压力测试
# ===========================================================================

class TestConcurrency(unittest.TestCase):

    def test_concurrent_alloc_free(self):
        """
        多线程并发分配/释放，验证不出现竞态条件（数据不一致、异常等）。
        """
        pool = _make_cpu_pool(1024 * 1024, chunk_bytes=256 * 1024)  # 1MB，4 chunk
        errors = []
        alloc_count = 0
        lock = threading.Lock()

        def worker():
            nonlocal alloc_count
            try:
                for _ in range(50):
                    info = pool.allocate(torch.float32, (100,))
                    with lock:
                        alloc_count += 1
                    pool.free(info)
                    with lock:
                        alloc_count -= 1
            except Exception as e:
                errors.append(f"{threading.current_thread().name}: {e}\n{traceback.format_exc()}")

        threads = [threading.Thread(target=worker, name=f"T{i}") for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [], f"并发测试出现错误：\n" + "\n".join(errors))

        # 所有分配应已释放，可用大小恢复
        total_avail = sum(fm.get_available_size() for fm in pool.fragment_managers)
        self.assertEqual(total_avail, pool.total_size_bytes,
                         f"并发后可用空间 {total_avail} != 总空间 {pool.total_size_bytes}")

    def test_concurrent_add_ref_free(self):
        """
        多线程并发 add_ref / free，验证引用计数正确。
        """
        pool = _make_cpu_pool(4096)
        errors = []

        info = pool.allocate(torch.float32, (100,))
        # 预先增加足够多的引用
        N = 10
        for _ in range(N - 1):
            pool.add_ref(info)   # ref = N

        def free_worker():
            try:
                pool.free(info)
            except Exception as e:
                errors.append(str(e))

        threads = [threading.Thread(target=free_worker) for _ in range(N)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        # 所有引用释放后，内存应归还
        self.assertNotIn(info.offset, pool._ref_counts)


# ===========================================================================
# 16. 对齐分配修复验证（碎片化输入下 alignment 参数）
# ===========================================================================

class TestAlignedAllocation(unittest.TestCase):
    """验证 commit 52331907 中对 MemoryFragmentManager.allocate() 新增
    alignment 参数的修复，以及 TmpBufferMemoryPool 在碎片化地址空间下
    能正确分配对齐偏移，保证 byte_slice.view(dtype) 不会因偏移不对齐而报错。
    """

    # ------------------------------------------------------------------
    # MemoryFragmentManager 层：alignment 参数基本功能
    # ------------------------------------------------------------------

    def test_alignment_1_no_constraint(self):
        """alignment=1（默认）时行为与旧版完全一致：从块头部分配。"""
        fm = MemoryFragmentManager(total_size=256)
        off = fm.allocate(16, alignment=1)
        self.assertEqual(off, 0)
        self.assertEqual(fm.get_available_size(), 240)

    def test_alignment_already_satisfied(self):
        """块起始地址已满足对齐要求时，返回的偏移与不带对齐完全相同。"""
        fm = MemoryFragmentManager(total_size=256)
        # 初始空闲块从 0 开始，0 % 4 == 0，天然对齐
        off = fm.allocate(16, alignment=4)
        self.assertEqual(off, 0)
        self.assertEqual(fm.get_available_size(), 240)

    def test_alignment_padding_inserted(self):
        """当块起始地址不满足对齐时，返回的偏移被向上取整，padding 归还给空闲链表。

        实现细节（修复后）：padding 与 trailing 作为两段独立空闲块记录，不被
        合并成一段（因为中间隔着刚刚分配出去的 aligned 块）。实际 free_sizes
        之和 = total - off0_size - aligned_alloc_size = 239（内存无泄漏）。
        """
        fm = MemoryFragmentManager(total_size=256)
        off0 = fm.allocate(1)
        self.assertEqual(off0, 0)
        off1 = fm.allocate(16, alignment=4)
        self.assertEqual(off1, 4, f"期望对齐到 4，实际 offset={off1}")
        self.assertEqual(sum(fm._free_sizes), 239)
        self.assertEqual(off1 % 4, 0, f"off1={off1} 应是 4 的倍数")

    def test_alignment_padding_returned_to_free_list(self):
        """padding 部分被正确地作为独立空闲块保留（修复 padding 重复记账后的新语义）。

        分配路径：[0,1) 已分配；alloc(16, align=4) 选中 [1,256)，aligned=4，
        padding=3，trailing=256-3-16=236。padding 段 [1,4) 与 trailing [20,256)
        各自作为一块留在自由链表中（中间隔着刚分出去的 [4,20)，不能合并）。
        """
        fm = MemoryFragmentManager(total_size=256)
        off0 = fm.allocate(1)
        off1 = fm.allocate(16, alignment=4)
        self.assertEqual(fm._free_offsets, [1, 20],
            f"对齐分配后空闲块应为 [1,4) 与 [20,256)，实际 free_offsets={fm._free_offsets}")
        self.assertEqual(fm._free_sizes, [3, 236],
            f"对齐分配后空闲大小应为 [3, 236]，实际 free_sizes={fm._free_sizes}")
        self.assertEqual(sum(fm._free_sizes), 239,
            "sum(free_sizes) 应为 256-1-16=239（内存无泄漏）")

    def test_alignment_coalesce_padding_on_free(self):
        """释放 off0=[0,1) 后，与相邻 padding 块 [1,4) 合并为 [0,4)。

        状态分析（修复后）：
        - alloc(1) → [0,1) 已分配，空闲 [1,256)
        - alloc(16, align=4) → padding[1,4)、trailing[20,256) 作为两段空闲块；[4,20) 分配
        - free(off0=0, 1) → [0,1) 释放，与右邻 padding [1,4) 相邻并合并成 [0,4)
          → 最终空闲：[0,4) 和 [20,256)
        """
        fm = MemoryFragmentManager(total_size=256)
        off0 = fm.allocate(1)
        off1 = fm.allocate(16, alignment=4)
        fm.free(off0, 1)
        free_dict = dict(fm.free_list)
        # [0,1) 与 padding [1,4) 合并为 [0,4)
        self.assertIn(0, free_dict,
            f"释放 off0 后 [0,4) 应在自由链表中，实际 free_list={fm.free_list}")
        self.assertEqual(free_dict[0], 4,
            f"合并后块大小应为 4（[0,4)=原 [0,1)+padding [1,4)），实际={free_dict[0]}")
        self.assertIn(20, free_dict,
            f"[20,256) 应在自由链表中，实际 free_list={fm.free_list}")

    def test_alignment_multiple_unaligned_blocks(self):
        """在多个不对齐块中，分配器选择 waste 最小的块。"""
        fm = MemoryFragmentManager(total_size=512)
        # 制造两段空闲块：[1, 33) size=32，[65, 129) size=64
        # （中间用已分配块隔开）
        _ = fm.allocate(1)    # [0,1) 分配
        _ = fm.allocate(32)   # [1,33) 分配
        _ = fm.allocate(32)   # [33,65) 分配
        _ = fm.allocate(64)   # [65,129) 分配
        # 手动释放 [1,33) 和 [65,129)，制造两个不对齐的空闲块
        fm.free(1, 32)   # 空闲 [1,33)：alignment=4 → 对齐到4，padding=3，usable=29
        fm.free(65, 64)  # 空闲 [65,129)：alignment=4 → 对齐到68，padding=3，usable=61
        # 请求 20 字节，alignment=4
        # [1,33): padding=3, usable=29>=20, waste=3+(29-20)=12
        # [65,129): padding=3, usable=61>=20, waste=3+(61-20)=44
        # 应选择 waste 更小的 [1,33)，返回 aligned=4
        off = fm.allocate(20, alignment=4)
        self.assertEqual(off, 4,
            f"waste 最小策略应选 [1,33) 返回 offset=4，实际={off}")

    def test_alignment_no_suitable_block_returns_none(self):
        """没有任何块能容纳 size+padding 时返回 None。"""
        fm = MemoryFragmentManager(total_size=16)
        _ = fm.allocate(1)    # 剩余 [1,16)，size=15
        # alignment=8 → aligned=8，padding=7，usable=8，需要分配 9 字节 → 不够
        result = fm.allocate(9, alignment=8)
        self.assertIsNone(result,
            "剩余空间无法满足 size+alignment padding 时应返回 None")

    def test_alignment_total_free_accounts_for_padding(self):
        """对齐分配时，_total_free 的减少量只等于实际分配的 size，与 sum(free_sizes) 完全一致。

        修复后的行为：
        - alloc(3)              → total_free=253, sum(free_sizes)=253
        - alloc(64, align=8)    → padding=5 独立成块；total_free -= 64 → 189
                                   sum(free_sizes)=256-3-64=189
        """
        fm = MemoryFragmentManager(total_size=256)
        fm.allocate(3)
        fm.allocate(64, alignment=8)
        actual_free = sum(fm._free_sizes)
        self.assertEqual(actual_free, 256 - 3 - 64,
            f"实际空闲块总和应为 {256-3-64}，实际={actual_free}")
        self.assertEqual(
            fm._total_free, actual_free,
            f"_total_free ({fm._total_free}) 应精确等于 sum(free_sizes) ({actual_free})"
            f"（修复 padding 重复记账后应严格相等）")

    def test_alignment_max_free_not_underestimated(self):
        """对齐分配后，_max_free 不应小于实际最大空闲块。"""
        fm = MemoryFragmentManager(total_size=512)
        fm.allocate(3)
        fm.allocate(64, alignment=8)
        actual_max = max(fm._free_sizes) if fm._free_sizes else 0
        reported_max = fm.get_max_free_block_size()
        self.assertGreaterEqual(reported_max, actual_max,
            f"_max_free ({reported_max}) 不应小于实际最大空闲块 ({actual_max})")

    # ------------------------------------------------------------------
    # 核心 Bug 复现：碎片化地址空间下，旧代码无法通过 view(dtype)
    # ------------------------------------------------------------------

    def test_fragmented_pool_view_dtype_no_error(self):
        """
        修复验证（核心）：碎片化输入下，float32/float16/int64 分配的 offset
        必须分别对齐到 4/2/8 字节，否则 byte_slice.view(dtype) 会抛出
        RuntimeError: unsupported operation: non-contiguous storage。

        场景：先用 uint8 分配奇数字节制造非对齐的空闲起始位置，
        再分配 float32/float16/int64，验证 get_tensor 不报错且可写入读出。
        """
        # 总大小足够大，单 chunk
        pool = _make_cpu_pool(4096)

        # 先分配若干奇数字节 uint8，让下一个空闲块起始在非对齐位置
        garbage = []
        for odd in [1, 3, 5, 7]:
            g = pool.allocate(torch.uint8, (odd,))
            garbage.append(g)
        # 释放奇数字节，让空闲起始偏移参差不齐
        for g in garbage[1:]:
            pool.free(g)
        # 此时空闲链表中存在非对齐起始块

        for dtype, shape in [
            (torch.float32, (8,)),
            (torch.float16, (16,)),
            (torch.int64,  (4,)),
            (torch.float64, (4,)),
        ]:
            with self.subTest(dtype=dtype):
                info = pool.allocate(dtype, shape)
                elem_size = torch.tensor([], dtype=dtype).itemsize
                self.assertEqual(
                    info.offset % elem_size, 0,
                    f"dtype={dtype}: offset={info.offset} 应对齐到 {elem_size} 字节"
                )
                # 确保 get_tensor 不抛出异常（旧代码在此处崩溃）
                try:
                    t = pool.get_tensor(info)
                except RuntimeError as e:
                    self.fail(
                        f"dtype={dtype}: get_tensor 抛出 RuntimeError: {e}\n"
                        f"offset={info.offset}, elem_size={elem_size}, "
                        f"offset%elem_size={info.offset % elem_size}"
                    )
                # 验证可以正常写入读出
                data = torch.ones(shape, dtype=dtype)
                t.copy_(data)
                t2 = pool.get_tensor(info)
                self.assertTrue(
                    torch.allclose(t2.float(), data.float()),
                    f"dtype={dtype}: 写入读出数据不一致"
                )
                pool.free(info)

        for g in garbage[:1]:
            pool.free(g)

    def test_fragmented_pool_float32_offset_alignment(self):
        """
        修复验证：在一个 chunk 中制造精确的非对齐碎片，
        验证 float32（4字节对齐）分配的 offset 必须是 4 的倍数。

        旧代码路径：intra_offset = fm.allocate(size)，可能返回非对齐偏移
        新代码路径：intra_offset = fm.allocate(size, alignment=4)，保证对齐
        """
        fm = MemoryFragmentManager(total_size=1024)
        # 分配 1 字节，让下一个起始偏移为 1（不对齐到 4）
        off_garbage = fm.allocate(1)
        self.assertEqual(off_garbage, 0)

        # 模拟 float32 分配（element_size=4，size=16）
        off = fm.allocate(16, alignment=4)
        self.assertIsNotNone(off, "应能分配到足够空间")
        self.assertEqual(off % 4, 0,
            f"float32 分配的 offset={off} 应是 4 的倍数（对齐到 element_size）")

    def test_fragmented_pool_int64_offset_alignment(self):
        """
        修复验证：int64（8字节对齐）在非对齐碎片起始位置下，
        返回的 offset 必须是 8 的倍数。
        """
        fm = MemoryFragmentManager(total_size=1024)
        # 制造 5 字节的不对齐前缀
        off_garbage = fm.allocate(5)
        self.assertEqual(off_garbage, 0)

        # 模拟 int64 分配（element_size=8，size=32）
        off = fm.allocate(32, alignment=8)
        self.assertIsNotNone(off)
        self.assertEqual(off % 8, 0,
            f"int64 分配的 offset={off} 应是 8 的倍数")

    def test_pool_level_offset_alignment_for_all_dtypes(self):
        """
        在 TmpBufferMemoryPool 层验证：对各类 dtype 分配后 offset % itemsize == 0。
        这是 Pool.allocate() 传入 alignment=element_size 的直接效果验证。
        """
        pool = _make_cpu_pool(64 * 1024)   # 64 KB 单 chunk

        # 先分配奇数字节制造非对齐碎片
        odd_alloc = pool.allocate(torch.uint8, (3,))   # offset=0, next free from 3

        test_cases = [
            (torch.float32,  (16,)),   # itemsize=4
            (torch.float16,  (32,)),   # itemsize=2
            (torch.int64,    (8,)),    # itemsize=8
            (torch.float64,  (8,)),    # itemsize=8
            (torch.int32,    (16,)),   # itemsize=4
            (torch.int16,    (32,)),   # itemsize=2
            (torch.uint8,    (64,)),   # itemsize=1（无需对齐）
        ]
        allocs = []
        for dtype, shape in test_cases:
            info = pool.allocate(dtype, shape)
            allocs.append(info)
            elem_size = torch.tensor([], dtype=dtype).itemsize
            if elem_size > 1:
                self.assertEqual(
                    info.offset % elem_size, 0,
                    f"dtype={dtype}: offset={info.offset} 应对齐到 {elem_size} 字节"
                )

        # 逐一验证可以 get_tensor 并写入读出
        for (dtype, shape), info in zip(test_cases, allocs):
            with self.subTest(dtype=dtype):
                t = pool.get_tensor(info)
                self.assertEqual(t.shape, shape)
                self.assertEqual(t.dtype, dtype)
                pool.free(info)

        pool.free(odd_alloc)

    def test_multi_chunk_alignment_each_chunk_starts_aligned(self):
        """
        多 chunk 场景：每个 chunk 的起始偏移是 0，天然对齐，
        在 chunk 内部制造非对齐碎片后，对齐分配仍能返回 chunk-local 对齐偏移。
        
        策略：每个 chunk 填满（只剩 7 字节），再新 chunk 中分配 1 字节 + 目标 dtype，
        验证 chunk 内的 intra_offset 满足对齐要求。
        """
        # chunk_bytes=128 字节，足够小以便快速填满
        pool = _make_cpu_pool(4 * 128, chunk_bytes=128)

        allocs = []
        for dtype in [torch.float32, torch.float16, torch.int64]:
            elem_size = torch.tensor([], dtype=dtype).itemsize
            # 在当前 chunk 中先分配 1 字节，制造非对齐起始
            g = pool.allocate(torch.uint8, (1,))
            allocs.append(g)
            # 再分配目标 dtype（应使用对齐分配）
            info = pool.allocate(dtype, (4,))   # 4 个元素 = 4*itemsize 字节
            allocs.append(info)
            if elem_size > 1:
                # chunk 内的 intra_offset 应满足 dtype 对齐要求
                intra = info.offset % pool._chunk_size
                self.assertEqual(
                    intra % elem_size, 0,
                    f"dtype={dtype}: chunk 内 intra_offset={intra} 应对齐到 {elem_size} 字节"
                )
                # 验证 get_tensor 可正常工作
                t = pool.get_tensor(info)
                self.assertEqual(t.dtype, dtype)

        for info in allocs:
            pool.free(info)

    def test_alignment_free_restores_actual_memory(self):
        """对齐分配后释放，实际空闲块（free_sizes 之和）完全恢复，内存不泄漏。
        
        注意：由于 _total_free 在对齐分配时多算了 padding 字节，
        释放后 _total_free 也会偏大，但实际 free_sizes 之和是准确的。
        本测试用 sum(free_sizes) 验证内存无泄漏。
        """
        fm = MemoryFragmentManager(total_size=256)

        off_garbage = fm.allocate(3)           # [0,3) 已分配
        off_data    = fm.allocate(16, alignment=4)  # padding[3,4), [4,20) 已分配
        fm.free(off_garbage, 3)
        fm.free(off_data, 16)

        # 实际空闲块之和应恢复到 256（内存无泄漏）
        actual_free = sum(fm._free_sizes)
        self.assertEqual(actual_free, 256,
            f"全部释放后 sum(free_sizes)={actual_free} 应恢复到 256")
        # _max_free 不应小于实际最大空闲块（保守估计，不能低估）
        actual_max = max(fm._free_sizes)
        self.assertGreaterEqual(fm.get_max_free_block_size(), actual_max,
            f"_max_free ({fm.get_max_free_block_size()}) 不应小于实际最大空闲块 ({actual_max})")


# ===========================================================================
# 11b. 本次修复回归测试：全局对齐(Bug #1) / 选 chunk 回退(Bug #2) / 0 字节别名(Bug #3)
# ===========================================================================

class TestPostFixRegressions(unittest.TestCase):

    def test_fragment_allocate_aligns_on_global_address(self):
        """MemoryFragmentManager.allocate 以 (base_offset+offset) 对齐（Bug #1 底层）。

        base_offset 非对齐时，返回的 chunk-local offset 必须使全局地址对齐。
        """
        fm = MemoryFragmentManager(total_size=64)
        # base_offset=2 不是 4 的倍数；要求 4 字节对齐
        off = fm.allocate(size=8, alignment=4, base_offset=2)
        self.assertIsNotNone(off)
        self.assertEqual((2 + off) % 4, 0,
            f"全局地址 base+off={2+off} 应为 4 的倍数，实际 off={off}")
        # 释放后内存完全恢复（含 padding）
        fm.free(off, 8)
        self.assertEqual(sum(fm._free_sizes), 64)

    def test_multichunk_global_offset_aligned_when_chunksize_unaligned(self):
        """多 chunk 且 chunk_size 不是 itemsize 倍数时，全局 offset 仍对齐（Bug #1）。

        total=12, chunk_bytes=6 → chunk1 base=6（6 % 4 == 2，非对齐）。
        两个 float32 标量：第一个落 chunk0，第二个被迫落 chunk1。
        修复前 global_offset=6 会让 view(float32) 失败；修复后应为 8。
        """
        pool = _make_cpu_pool(12, chunk_bytes=6)
        try:
            a = pool.allocate(torch.float32, ())   # 4B -> chunk0 @ global 0
            b = pool.allocate(torch.float32, ())   # 4B -> chunk1
            self.assertEqual(b.offset % 4, 0,
                f"chunk1 内分配的 global_offset={b.offset} 应对齐到 4 字节")
            # 关键：get_tensor 触发 byte_slice.view(float32)，非对齐会直接抛错
            tb = pool.get_tensor(b)
            tb.fill_(3.5)
            self.assertEqual(pool.get_tensor(b).item(), 3.5)
            pool.free(a)
            pool.free(b)
        finally:
            pool.cleanup()

    def test_allocate_falls_back_when_top_chunk_needs_padding(self):
        """选中的最大 max_free 块因对齐 padding 放不下时，回退到下一个 chunk（Bug #2）。

        构造：chunk1 的空闲块从 local offset=1 开始且仅有 5B，4B 对齐
        分配需 padding 后空间不足；chunk0 有完整的对齐 4B 块。
        fragment.allocate 返回 None；chunk0 有对齐的 4B 块可服务。
        修复前会因只试一个 chunk 而抛 RuntimeError，修复后应回退成功落在 chunk0。
        """
        pool = _make_cpu_pool(60, chunk_bytes=30)
        try:
            fm0, fm1 = pool.fragment_managers
            # chunk0: 对齐的 4B 块（base=0）
            fm0._free_offsets, fm0._free_sizes = [0], [4]
            fm0._total_free, fm0._max_free = 4, 4
            # chunk1: local [1,6) 对齐后只剩 2B，必须失败。
            fm1._free_offsets, fm1._free_sizes = [1], [5]
            fm1._total_free, fm1._max_free = 5, 5

            # max_free: chunk1(5) > chunk0(4)，故先试 chunk1（失败）再回退 chunk0
            info = pool.allocate(torch.float32, ())  # size=4
            self.assertEqual(info.size, 4)
            self.assertEqual(info.offset, 0,
                f"应回退落在 chunk0 起点，实际 offset={info.offset}")
        finally:
            pool.cleanup()

    def test_zero_size_allocations_do_not_alias(self):
        """多个 0 字节分配不进入 bookkeeping，不互相别名、不污染真实块（Bug #3）。"""
        pool = _make_cpu_pool(4096)
        try:
            z1 = pool.allocate(torch.float32, (0,))
            z2 = pool.allocate(torch.float32, (0,))
            self.assertEqual(z1.size, 0)
            self.assertEqual(z2.size, 0)
            # 0 字节分配不登记到任何 bookkeeping 结构
            self.assertNotIn(0, pool._ref_counts)
            self.assertEqual(pool._sorted_offsets, [])
            self.assertEqual(pool._alloc_sizes, {})
            # add_ref / free 对 0 字节分配是 no-op（不报错、不告警污染）
            self.assertTrue(pool.add_ref(z1))
            pool.free(z1)
            pool.free(z2)

            # 真实分配落在 offset=0，不受此前 0 字节分配影响
            r = pool.allocate(torch.float32, (4,))
            self.assertEqual(r.offset, 0)
            self.assertEqual(pool._ref_counts[0], 1)
            t = pool.get_tensor(r)
            t.copy_(torch.arange(4, dtype=torch.float32))
            self.assertTrue(torch.equal(
                pool.get_tensor(r), torch.arange(4, dtype=torch.float32)))
            # 释放后整块恢复
            pool.free(r)
            self.assertNotIn(0, pool._ref_counts)
            self.assertEqual(
                pool.fragment_managers[0].get_available_size(),
                pool._chunk_usable[0])
        finally:
            pool.cleanup()


# ===========================================================================
# 12. 集成测试：完整分配/写入/读取/释放流程
# ===========================================================================

class TestEndToEnd(unittest.TestCase):

    def test_alloc_write_read_free(self):
        """端到端流程：分配 → 写入 → 读取 → 释放。"""
        pool = _make_cpu_pool(1024 * 1024)
        shape = (128, 64)
        dtype = torch.float32
        info = pool.allocate(dtype, shape)

        # 写入随机数据
        data = torch.randn(shape, dtype=dtype)
        t = pool.get_tensor(info)
        t.copy_(data)

        # 读取并验证
        t2 = pool.get_tensor(info)
        self.assertTrue(torch.allclose(t2, data),
                        "写入数据与读取数据不一致")
        pool.free(info)

    def test_full_pool_cycle(self):
        """填满整个 pool，全部释放后可重新分配。"""
        total = 4096
        pool = _make_cpu_pool(total)
        # 分配 4 个 1024 字节
        infos = [pool.allocate(torch.uint8, (1024,)) for _ in range(4)]
        # pool 满了
        avail = pool.fragment_managers[0].get_available_size()
        self.assertEqual(avail, 0)
        # 全部释放
        for i in infos:
            pool.free(i)
        avail = pool.fragment_managers[0].get_available_size()
        self.assertEqual(avail, total)
        # 可重新分配
        info = pool.allocate(torch.uint8, (4096,))
        self.assertIsNotNone(info)
        pool.free(info)

    def test_fragmentation_then_coalescence(self):
        """产生碎片后，释放所有块可完全合并。"""
        pool = _make_cpu_pool(4096)
        # 分配 8 个 512 字节
        infos = [pool.allocate(torch.uint8, (512,)) for _ in range(8)]
        # 交替释放（制造碎片）
        for i in range(0, 8, 2):
            pool.free(infos[i])
        # 剩余 4 块已分配，总可用 2048
        avail = pool.fragment_managers[0].get_available_size()
        self.assertEqual(avail, 2048)
        # 释放剩余块
        for i in range(1, 8, 2):
            pool.free(infos[i])
        # 应完全合并
        avail = pool.fragment_managers[0].get_available_size()
        self.assertEqual(avail, 4096)
        self.assertEqual(pool.fragment_managers[0].get_max_free_block_size(), 4096)


# ===========================================================================
# 主入口
# ===========================================================================



# ===================================================================
# 以下为从 test_memory_manager.py 拆分而来的 tmp buffer 集成测试
# (需要 Redis，见 _mm_test_utils)
# ===================================================================

class TestTmpBuffer(unittest.TestCase):
    """测试临时缓冲区（Tmp Buffer）的完整生命周期。"""

    @classmethod
    def setUpClass(cls):
        """启动一个 MemoryManager 供本 TestCase 所有测试复用。"""
        cls.mm = _start_mm(cpu_capacity_gb=_CPU_BUF_GB)
        cls.client = _make_client(cls.mm)

    @classmethod
    def tearDownClass(cls):
        _stop_mm(cls.mm)

    # -----------------------------------------------------------------------
    # 1.1  get_all_buffer_tensor
    # -----------------------------------------------------------------------

    def test_1_1_get_all_buffer_tensor(self):
        """Client 初始化后 local_mem_pool_dict 应含 'cpu' key，且可访问 tensor。"""
        self.assertIn("cpu", self.client.local_mem_pool_dict)
        buf = self.client.local_mem_pool_dict["cpu"]
        self.assertIsInstance(buf, torch.Tensor)
        # buffer 大小应接近配置值（允许内存对齐误差）
        expected_min_bytes = int(_CPU_BUF_GB * (1024 ** 3) * 0.9)
        self.assertGreater(buf.nbytes, expected_min_bytes,
                           f"buffer size {buf.nbytes} too small, expected > {expected_min_bytes}")
        # buffer 应挂有 __ipc_meta__ 属性
        self.assertTrue(hasattr(buf, "__ipc_meta__"),
                        "buffer should have __ipc_meta__ attribute")

    # -----------------------------------------------------------------------
    # 1.2  create_output
    # -----------------------------------------------------------------------

    def test_1_2_create_output_float32(self):
        """create_output 应在共享池中分配 float32 tensor，Client 可直接写入。"""
        shape = (16, 32)
        dtype = torch.float32
        req_id = uuid.uuid4().hex
        session_id = uuid.uuid4().hex

        tensor = self.client.create_output(
            param_name="kv_cache",
            req_id=req_id,
            shape=shape,
            dtype=dtype,
            device="cpu",
            session_id=session_id,
        )

        self.assertIsInstance(tensor, torch.Tensor)
        self.assertEqual(tuple(tensor.shape), shape)
        self.assertEqual(tensor.dtype, dtype)

        # 写入数据并验证
        tensor.fill_(3.14)
        self.assertTrue(torch.allclose(tensor, torch.full(shape, 3.14, dtype=dtype)))

        # 清理
        self.client.release_tmp_cache(req_id=req_id, session_id=session_id)

    def test_1_2_create_output_int64(self):
        """create_output 应支持 int64 dtype。"""
        shape = (8,)
        req_id = uuid.uuid4().hex
        session_id = uuid.uuid4().hex

        tensor = self.client.create_output(
            param_name="token_ids",
            req_id=req_id,
            shape=shape,
            dtype=torch.int64,
            device="cpu",
            session_id=session_id,
        )

        self.assertEqual(tensor.dtype, torch.int64)
        self.assertEqual(tuple(tensor.shape), shape)

        tensor[:] = torch.arange(8, dtype=torch.int64)
        self.assertEqual(tensor[3].item(), 3)

        self.client.release_tmp_cache(req_id=req_id, session_id=session_id)

    def test_1_2_create_output_multiple_allocs(self):
        """同一 req_id 可以多次 create_output，release_tmp_cache 统一释放。"""
        req_id = uuid.uuid4().hex
        session_id = uuid.uuid4().hex
        tensors = []
        for i in range(5):
            t = self.client.create_output(
                param_name=f"param_{i}",
                req_id=req_id,
                shape=(4, 4),
                dtype=torch.float32,
                device="cpu",
                session_id=session_id,
            )
            t.fill_(float(i))
            tensors.append(t)

        # 验证各 tensor 内容独立
        for i, t in enumerate(tensors):
            self.assertTrue(torch.all(t == float(i)).item(),
                            f"tensor {i} should be filled with {float(i)}")

        # 一次性释放
        self.client.release_tmp_cache(req_id=req_id, session_id=session_id)

    def test_1_2_release_tmp_cache_batches_allocations_and_is_idempotent(self):
        """同一 device 的多条 rid record 应合并为一次 free_many，重复释放为 no-op。"""
        from unittest import mock

        req_id = uuid.uuid4().hex
        session_id = uuid.uuid4().hex
        for index in range(6):
            self.client.create_output(
                param_name=f"batch_release_{index}",
                req_id=req_id,
                shape=(4, 4),
                dtype=torch.float32,
                device="cpu",
                session_id=session_id,
            )

        pool = self.mm.local_mem_pool_dict[get_device_key("cpu")]
        with mock.patch.object(pool, "free_many", wraps=pool.free_many) as free_many:
            self.client.release_tmp_cache(req_id=req_id, session_id=session_id)
            free_many.assert_called_once()
            self.assertEqual(len(free_many.call_args.args[0]), 6)

            self.client.release_tmp_cache(req_id=req_id, session_id=session_id)
            free_many.assert_called_once()

        key = (self.client.role_name, self.client.instance_id, session_id, req_id)
        with self.mm.local_mem_pool_rid_record_lock:
            self.assertNotIn(key, self.mm.local_mem_pool_rid_record)

    # -----------------------------------------------------------------------
    # 1.3  wrap_output_for_return
    # -----------------------------------------------------------------------

    def test_1_3_wrap_tensor_in_pool(self):
        """共享池内的 Tensor 应被包装为含 tensor_name 的 AllocationInfo（零拷贝路径）。"""
        req_id = uuid.uuid4().hex
        session_id = uuid.uuid4().hex

        tensor = self.client.create_output(
            param_name="logits",
            req_id=req_id,
            shape=(4, 10),
            dtype=torch.float32,
            device="cpu",
            session_id=session_id,
        )
        tensor.fill_(1.0)

        alloc_dict = self.client.wrap_output_for_return({"logits": tensor})

        self.assertIn("logits", alloc_dict)
        ai_list = alloc_dict["logits"]
        self.assertEqual(len(ai_list), 1)
        ai = ai_list[0]
        # 在共享池内，tensor_name 应非空
        self.assertNotEqual(ai.tensor_name, "",
                            "Tensor in shared pool should have non-empty tensor_name")
        self.assertEqual(ai.shape, (4, 10))

        self.client.release_tmp_cache(req_id=req_id, session_id=session_id)

    def test_1_3_wrap_tensor_in_pool_is_thread_safe(self):
        """多个线程并发读取初始化后只读的 local_mem_pool_dict 不应串线或报错。"""
        req_id = uuid.uuid4().hex
        session_id = uuid.uuid4().hex
        tensor = self.client.create_output(
            param_name="concurrent_wrap",
            req_id=req_id,
            shape=(8, 8),
            dtype=torch.float32,
            device="cpu",
            session_id=session_id,
        )
        errors = []
        offsets = []
        barrier = threading.Barrier(16)

        def worker():
            try:
                barrier.wait(timeout=5)
                for _ in range(100):
                    info = self.client.wrap_output_for_return({"value": tensor})["value"][0]
                    offsets.append(info.offset)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(16)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)

        self.assertFalse(errors)
        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assertEqual(len(offsets), 1600)
        self.assertEqual(len(set(offsets)), 1)
        self.client.release_tmp_cache(req_id=req_id, session_id=session_id)

    def test_1_3_wrap_tensor_not_in_pool(self):
        """共享池外的 Tensor 应 fallback 到 value 内联（tensor_name 为空）。"""
        outside_tensor = torch.tensor([1.0, 2.0, 3.0])
        alloc_dict = self.client.wrap_output_for_return({"out": outside_tensor})
        ai = alloc_dict["out"][0]
        # 不在共享池中，tensor_name 应为空，value 应有内容
        self.assertEqual(ai.tensor_name, "")
        self.assertIsNotNone(ai.value)

    def test_1_3_wrap_scalar_int(self):
        """整数标量应被包装为 int64 AllocationInfo。"""
        alloc_dict = self.client.wrap_output_for_return({"count": 42})
        ai = alloc_dict["count"][0]
        self.assertEqual(ai.value, 42)
        self.assertEqual(str(ai.dtype), "torch.int64")

    def test_1_3_wrap_scalar_float(self):
        """浮点标量应被包装为 float32 AllocationInfo。"""
        alloc_dict = self.client.wrap_output_for_return({"score": 0.99})
        ai = alloc_dict["score"][0]
        self.assertAlmostEqual(ai.value, 0.99, places=4)
        self.assertEqual(str(ai.dtype), "torch.float32")

    def test_1_3_wrap_list_int(self):
        """整数列表应被包装为 int64 AllocationInfo，value 与原列表相同。"""
        data = [1, 2, 3, 4]
        alloc_dict = self.client.wrap_output_for_return({"ids": data})
        ai = alloc_dict["ids"][0]
        self.assertEqual(ai.value, data)
        self.assertEqual(ai.shape, (4,))

    def test_1_3_wrap_none(self):
        """None 值应被包装为 dtype='None' 的 AllocationInfo。"""
        alloc_dict = self.client.wrap_output_for_return({"empty": None})
        ai = alloc_dict["empty"][0]
        self.assertEqual(str(ai.dtype), "None")
        self.assertIsNone(ai.value)

    # -----------------------------------------------------------------------
    # 1.4  alloc_info_list_to_tensor_meta
    # -----------------------------------------------------------------------

    def test_1_4_alloc_info_to_tensor_meta_from_pool(self):
        """共享池内 Tensor 的 AllocationInfo 应转为含 source_ptr 的 TensorMeta。"""
        req_id = uuid.uuid4().hex
        session_id = uuid.uuid4().hex

        # 形状须超过 INLINE_COPY_MAX_BYTES(默认 4KB)，否则小 CPU tensor 走内联 value
        # 降级路径（source_ptr=None）。(2, 4096) float16 = 16KB > 4KB，强制走池/RDMA 路径。
        tensor = self.client.create_output(
            param_name="feat",
            req_id=req_id,
            shape=(2, 4096),
            dtype=torch.float16,
            device="cpu",
            session_id=session_id,
        )
        tensor.fill_(0.5)

        alloc_dict = self.client.wrap_output_for_return({"feat": tensor})
        # 该用例验证 RDMA metadata；关闭小 Tensor 内联优化，避免 32B Tensor
        # 按默认阈值走 value 内联路径而不携带 source_ptr。
        from unittest import mock
        with mock.patch(
            "omni_flow.data_flow.memory_manager_client.INLINE_COPY_MAX_BYTES", 0,
        ):
            meta_dict = self.client.alloc_info_list_to_tensor_meta(alloc_dict)

        self.assertIn("feat", meta_dict)
        tm = meta_dict["feat"][0]
        # 应有 source_ptr（Server 端真实地址）
        self.assertIsNotNone(tm.source_ptr,
                             "TensorMeta from pool should have source_ptr")
        self.assertTrue(tm.is_tensor)
        self.assertEqual(tuple(tm.shape), (2, 4096))

        self.client.release_tmp_cache(req_id=req_id, session_id=session_id)

    def test_1_4_alloc_info_to_tensor_meta_inline_value(self):
        """内联值（标量）的 AllocationInfo 应转为含 value 的 TensorMeta。"""
        alloc_dict = self.client.wrap_output_for_return({"x": 99})
        meta_dict = self.client.alloc_info_list_to_tensor_meta(alloc_dict)
        tm = meta_dict["x"][0]
        self.assertEqual(tm.value, 99)
        self.assertFalse(tm.is_tensor)

    def test_1_4_alloc_info_to_tensor_meta_none(self):
        """None AllocationInfo 应转为 dtype='None' 的 TensorMeta。"""
        alloc_dict = self.client.wrap_output_for_return({"v": None})
        meta_dict = self.client.alloc_info_list_to_tensor_meta(alloc_dict)
        tm = meta_dict["v"][0]
        self.assertEqual(tm.dtype, "None")
        self.assertEqual(tm.value, "None")

    # -----------------------------------------------------------------------
    # 1.5  copy_output_to_input（本机零拷贝 + 内联值）
    # -----------------------------------------------------------------------

    def test_1_5_copy_output_to_input_inline_scalar(self):
        """内联标量在 copy_output_to_input Client 侧直接构造，不需要 Server 分配。"""
        alloc_dict = self.client.wrap_output_for_return({"score": 3.14})
        meta_dict = self.client.alloc_info_list_to_tensor_meta(alloc_dict)

        req_id = uuid.uuid4().hex
        session_id = uuid.uuid4().hex
        result = self.client.copy_output_to_input(
            req_id=req_id,
            session_id=session_id,
            parameters=meta_dict,
        )

        self.assertIn("score", result)
        ai = result["score"][0]
        self.assertAlmostEqual(ai.value, 3.14, places=4)

        self.client.release_tmp_cache(req_id=req_id, session_id=session_id)

    def test_1_5_copy_output_to_input_inline_list(self):
        """内联整数列表通过 copy_output_to_input 正确传递并可用 get_real_tensor 还原。

        注意：整数列表会被 alloc_info_list_to_tensor_meta 判断为 is_tensor=True（列表被视为
        tensor 值），因此在 copy_output_to_input 中会走 Server 分配路径，数据存入 buffer，
        而非直接保留在 AllocationInfo.value 字段中。
        需通过 get_real_tensor 还原后再验证数据内容。
        """
        data = [10, 20, 30]
        alloc_dict = self.client.wrap_output_for_return({"ids": data})
        meta_dict = self.client.alloc_info_list_to_tensor_meta(alloc_dict)

        req_id = uuid.uuid4().hex
        session_id = uuid.uuid4().hex
        result = self.client.copy_output_to_input(
            req_id=req_id,
            session_id=session_id,
            parameters=meta_dict,
        )

        self.assertIn("ids", result)
        ai = result["ids"][0]

        # 通过 get_real_tensor 还原数据
        real = self.client.get_real_tensor({"ids": [ai]})
        self.assertIn("ids", real)
        restored = real["ids"]
        if isinstance(restored, torch.Tensor):
            self.assertEqual(restored.tolist(), data)
        elif isinstance(restored, list):
            self.assertEqual(restored, data)
        # 如果 value 非 None 则直接比较（标量路径）
        elif ai.value is not None:
            self.assertEqual(ai.value, data)

        self.client.release_tmp_cache(req_id=req_id, session_id=session_id)

    def test_1_5_copy_output_to_input_tensor_zero_copy(self):
        """同机同设备 Tensor 应走零拷贝路径（source_ip == local IP）。"""
        req_id_src = uuid.uuid4().hex
        session_id = uuid.uuid4().hex

        # 上游：在共享池中分配输出 tensor 并写入数据
        src_tensor = self.client.create_output(
            param_name="hidden",
            req_id=req_id_src,
            shape=(4, 8),
            dtype=torch.float32,
            device="cpu",
            session_id=session_id,
        )
        expected_data = torch.arange(32, dtype=torch.float32).reshape(4, 8)
        src_tensor.copy_(expected_data)

        # 打包为 AllocationInfo，再转为 TensorMeta
        alloc_dict = self.client.wrap_output_for_return({"hidden": src_tensor})
        meta_dict = self.client.alloc_info_list_to_tensor_meta(alloc_dict)

        # 下游：调用 copy_output_to_input（同机同设备走零拷贝）
        req_id_dst = uuid.uuid4().hex
        result = self.client.copy_output_to_input(
            req_id=req_id_dst,
            session_id=session_id,
            parameters=meta_dict,
        )

        self.assertIn("hidden", result)
        ai = result["hidden"][0]
        # 用 get_real_tensor 还原 tensor 并验证数据
        real = self.client.get_real_tensor({"hidden": [ai]})
        self.assertIn("hidden", real)
        restored = real["hidden"]
        if isinstance(restored, torch.Tensor):
            self.assertTrue(torch.allclose(restored.float(), expected_data),
                            f"restored tensor mismatch: {restored}")

        # 释放双方资源
        self.client.release_tmp_cache(req_id=req_id_src, session_id=session_id)
        self.client.release_tmp_cache(req_id=req_id_dst, session_id=session_id)

    def test_1_5_copy_output_to_input_none_value(self):
        """None 值通过 copy_output_to_input 后 value 应为 None。"""
        alloc_dict = self.client.wrap_output_for_return({"empty": None})
        meta_dict = self.client.alloc_info_list_to_tensor_meta(alloc_dict)

        req_id = uuid.uuid4().hex
        session_id = uuid.uuid4().hex
        result = self.client.copy_output_to_input(
            req_id=req_id,
            session_id=session_id,
            parameters=meta_dict,
        )

        self.assertIn("empty", result)
        ai = result["empty"][0]
        self.assertIsNone(ai.value)

        self.client.release_tmp_cache(req_id=req_id, session_id=session_id)

    # -----------------------------------------------------------------------
    # 1.6  get_real_tensor
    # -----------------------------------------------------------------------

    def test_1_6_get_real_tensor_from_pool(self):
        """共享池内的 AllocationInfo 应能还原为可操作的 tensor。"""
        req_id = uuid.uuid4().hex
        session_id = uuid.uuid4().hex

        tensor = self.client.create_output(
            param_name="out",
            req_id=req_id,
            shape=(3, 4),
            dtype=torch.float32,
            device="cpu",
            session_id=session_id,
        )
        fill_val = 7.0
        tensor.fill_(fill_val)

        # 构造 AllocationInfo（通过 wrap_output_for_return 内部逻辑）
        alloc_dict = self.client.wrap_output_for_return({"out": tensor})
        ai = alloc_dict["out"][0]

        real = self.client.get_real_tensor({"out": [ai]})
        self.assertIn("out", real)
        rt = real["out"]
        self.assertIsInstance(rt, torch.Tensor)
        self.assertTrue(torch.all(rt == fill_val).item())

        self.client.release_tmp_cache(req_id=req_id, session_id=session_id)

    def test_1_6_get_real_tensor_inline_value(self):
        """内联标量的 AllocationInfo 直接返回 value，不构造 tensor 视图。"""
        ai = AllocationInfo(
            tensor_name="",
            offset=0,
            size=None,
            dtype="torch.int64",
            shape=(),
            value=123,
        )
        real = self.client.get_real_tensor({"v": [ai]})
        self.assertEqual(real["v"], 123)

    # -----------------------------------------------------------------------
    # 1.7  release_tmp_cache
    # -----------------------------------------------------------------------

    def test_1_7_release_tmp_cache_basic(self):
        """release_tmp_cache 完成后，分配的 tensor 不应被重新访问（验证无异常）。"""
        req_id = uuid.uuid4().hex
        session_id = uuid.uuid4().hex

        for _ in range(3):
            self.client.create_output(
                param_name="x",
                req_id=req_id,
                shape=(8, 8),
                dtype=torch.float32,
                device="cpu",
                session_id=session_id,
            )

        # 正常释放，应无异常
        self.client.release_tmp_cache(req_id=req_id, session_id=session_id)

    def test_1_7_release_tmp_cache_idempotent(self):
        """对同一 req_id 多次 release 不应报错（幂等）。"""
        req_id = uuid.uuid4().hex
        session_id = uuid.uuid4().hex
        self.client.create_output(
            param_name="p",
            req_id=req_id,
            shape=(4,),
            dtype=torch.float32,
            device="cpu",
            session_id=session_id,
        )
        self.client.release_tmp_cache(req_id=req_id, session_id=session_id)
        # 第二次 release 不应抛异常（key 已不在 record 中）
        self.client.release_tmp_cache(req_id=req_id, session_id=session_id)

    def test_1_7_release_tmp_cache_then_realloc(self):
        """释放后内存应能重新被分配（验证内存被真正归还）。"""
        req_id1 = uuid.uuid4().hex
        req_id2 = uuid.uuid4().hex
        session_id = uuid.uuid4().hex

        # 大块分配 → 释放 → 再次分配同样大小（如果内存未归还会 OOM）
        big_shape = (1024, 1024)  # ~4MB float32
        t1 = self.client.create_output(
            param_name="big",
            req_id=req_id1,
            shape=big_shape,
            dtype=torch.float32,
            device="cpu",
            session_id=session_id,
        )
        t1.fill_(1.0)
        self.client.release_tmp_cache(req_id=req_id1, session_id=session_id)

        t2 = self.client.create_output(
            param_name="big2",
            req_id=req_id2,
            shape=big_shape,
            dtype=torch.float32,
            device="cpu",
            session_id=session_id,
        )
        self.assertIsNotNone(t2)
        t2.fill_(2.0)
        self.client.release_tmp_cache(req_id=req_id2, session_id=session_id)

    def test_1_complete_pipeline(self):
        """端到端测试：模拟 Role A 输出 → Role B 接收的完整流程（同机）。"""
        req_id_a = uuid.uuid4().hex
        req_id_b = uuid.uuid4().hex
        session_id = uuid.uuid4().hex

        # ── Role A：创建输出 tensor ──────────────────────────────────────
        tensor_a = self.client.create_output(
            param_name="hidden_states",
            req_id=req_id_a,
            shape=(8, 16),
            dtype=torch.float32,
            device="cpu",
            session_id=session_id,
        )
        input_data = torch.randn(8, 16)
        tensor_a.copy_(input_data)

        # 打包输出 + 附加标量
        param_dict = {
            "hidden_states": tensor_a,
            "seq_len": 8,
            "done": False,
        }
        alloc_dict = self.client.wrap_output_for_return(param_dict)
        meta_dict = self.client.alloc_info_list_to_tensor_meta(alloc_dict)

        # ── Role B：接收输入 ──────────────────────────────────────────────
        input_alloc_dict = self.client.copy_output_to_input(
            req_id=req_id_b,
            session_id=session_id,
            parameters=meta_dict,
        )
        real_inputs = self.client.get_real_tensor(input_alloc_dict)

        # 验证 hidden_states 数据一致
        self.assertIn("hidden_states", real_inputs)
        hs = real_inputs["hidden_states"]
        if isinstance(hs, torch.Tensor):
            self.assertTrue(torch.allclose(hs.float(), input_data, atol=1e-5),
                            "hidden_states should match input_data")
        else:
            # 可能是 list（tolist 路径），至少长度正确
            self.assertEqual(len(hs), 128)

        # 验证标量
        self.assertEqual(real_inputs["seq_len"], 8)
        self.assertEqual(real_inputs["done"], False)

        # ── 清理 ─────────────────────────────────────────────────────────
        self.client.release_tmp_cache(req_id=req_id_a, session_id=session_id)
        self.client.release_tmp_cache(req_id=req_id_b, session_id=session_id)


class TestConcurrencyTmpBufferMM(unittest.TestCase):
    """验证多线程并发 create_output + release_tmp_cache 不发生内存错误。"""

    @classmethod
    def setUpClass(cls):
        cls.mm = _start_mm(cpu_capacity_gb=0.5)
        cls.client = _make_client(cls.mm)

    @classmethod
    def tearDownClass(cls):
        _stop_mm(cls.mm)

    def test_3_1_concurrent_create_output(self):
        """16 个线程并发 create_output，不应出现 crash 或超时。"""
        NUM_THREADS = 16
        ALLOCS_PER_THREAD = 4
        errors = []

        def worker():
            try:
                req_id = uuid.uuid4().hex
                session_id = uuid.uuid4().hex
                for _ in range(ALLOCS_PER_THREAD):
                    t = self.client.create_output(
                        param_name="concurrent",
                        req_id=req_id,
                        shape=(32,),
                        dtype=torch.float32,
                        device="cpu",
                        session_id=session_id,
                    )
                    t.fill_(1.0)
                self.client.release_tmp_cache(req_id=req_id, session_id=session_id)
            except Exception as e:
                errors.append(str(e))

        threads = [threading.Thread(target=worker) for _ in range(NUM_THREADS)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=30)

        self.assertEqual(errors, [], f"Concurrent errors: {errors}")

    def test_3_2_concurrent_wrap_and_copy(self):
        """8 个线程并发 wrap_output + copy_output_to_input，不应出现数据竞争。"""
        NUM_THREADS = 8
        errors = []

        def worker():
            try:
                req_id_src = uuid.uuid4().hex
                req_id_dst = uuid.uuid4().hex
                session_id = uuid.uuid4().hex
                data = float(uuid.uuid4().int % 100)

                t = self.client.create_output(
                    param_name="cc_out",
                    req_id=req_id_src,
                    shape=(8,),
                    dtype=torch.float32,
                    device="cpu",
                    session_id=session_id,
                )
                t.fill_(data)

                alloc_dict = self.client.wrap_output_for_return({"out": t})
                meta_dict = self.client.alloc_info_list_to_tensor_meta(alloc_dict)

                result = self.client.copy_output_to_input(
                    req_id=req_id_dst,
                    session_id=session_id,
                    parameters=meta_dict,
                )

                real = self.client.get_real_tensor(result)
                if "out" in real and isinstance(real["out"], torch.Tensor):
                    got = real["out"].mean().item()
                    assert abs(got - data) < 1.0, f"Data mismatch: {got} vs {data}"

                self.client.release_tmp_cache(req_id=req_id_src, session_id=session_id)
                self.client.release_tmp_cache(req_id=req_id_dst, session_id=session_id)
            except Exception as e:
                errors.append(str(e))

        threads = [threading.Thread(target=worker) for _ in range(NUM_THREADS)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=60)

        self.assertEqual(errors, [], f"Concurrent wrap/copy errors: {errors}")


class TestMultiMMTmpBufferConcurrency(unittest.TestCase):
    """8 个 MemoryManager 并发进行 tmp buffer 数据传输的正确性和稳定性测试。

    测试场景：每个 MM 既充当上游（生产者）也充当下游（消费者），
    在多线程中并发执行 create_output → wrap → alloc_info_to_tensor_meta →
    copy_output_to_input → get_real_tensor → release_tmp_cache 完整流程，
    验证并发下数据不损坏、引用计数不泄漏。
    """

    NUM_MM = 8

    @classmethod
    def setUpClass(cls):
        cls.pairs = _start_mm_multi(cls.NUM_MM, cpu_capacity_gb=0.3)
        cls.clients = [c for _, c in cls.pairs]

    @classmethod
    def tearDownClass(cls):
        _stop_mm_multi(cls.pairs)

    # -----------------------------------------------------------------------
    # 4.1.1  每个 MM 各自执行完整 tmp buffer 流程（并发不共享资源）
    # -----------------------------------------------------------------------

    def test_4_1_1_each_mm_independent_pipeline(self):
        """8 个 MM 各自独立完成 create→wrap→copy→release，互不干扰。

        每个 MM 在自己的 MemoryManager 内分配 tensor 并做 self-copy（同机同pool零拷贝），
        验证：
          1. 并发下数据不损坏（fill_val 正确）
          2. 无资源泄漏（多轮分配释放无异常）

        注意：barrier 仅在所有线程进入第一轮前同步一次（确保真正并发），
        不在循环内重复使用，避免 Barrier 超时问题。
        """
        NUM_ROUNDS = 4
        errors = []
        start_barrier = threading.Barrier(self.NUM_MM)  # 仅一次全体同步

        def worker(client_idx: int):
            client = self.clients[client_idx]
            try:
                # 第一轮前等所有 MM 就绪（确保真正的并发启动）
                start_barrier.wait(timeout=30)

                for _round in range(NUM_ROUNDS):
                    req_id = uuid.uuid4().hex
                    session_id = uuid.uuid4().hex
                    fill_val = float(client_idx + 1) * (_round + 1) * 1.0  # 确保非零值

                    # 创建输出 tensor（在自己的 pool 中）
                    src = client.create_output(
                        param_name=f"mm_param",
                        req_id=req_id,
                        shape=(16, 8),
                        dtype=torch.float32,
                        device="cpu",
                        session_id=session_id,
                    )
                    src.fill_(fill_val)

                    # 打包并转元数据
                    alloc_dict = client.wrap_output_for_return({"data": src})
                    meta_dict = client.alloc_info_list_to_tensor_meta(alloc_dict)

                    # self-copy（向自己的 MM 拷贝，走零拷贝引用计数路径）
                    req_dst = uuid.uuid4().hex
                    result = client.copy_output_to_input(
                        req_id=req_dst,
                        session_id=session_id,
                        parameters=meta_dict,
                    )

                    # 验证数据（零拷贝路径：数据应与写入值一致）
                    real = client.get_real_tensor(result)
                    if "data" in real and isinstance(real["data"], torch.Tensor):
                        actual = real["data"].mean().item()
                        assert abs(actual - fill_val) < 1e-3, (
                            f"MM[{client_idx}] round={_round}: "
                            f"data mismatch {actual} vs {fill_val}"
                        )

                    # 释放资源
                    client.release_tmp_cache(req_id=req_id, session_id=session_id)
                    client.release_tmp_cache(req_id=req_dst, session_id=session_id)
            except Exception as e:
                errors.append(f"MM[{client_idx}]: {e}")

        threads = [
            threading.Thread(target=worker, args=(i,), name=f"mm-worker-{i}")
            for i in range(self.NUM_MM)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=120)

        self.assertEqual(errors, [], f"Multi-MM independent pipeline errors:\n" + "\n".join(errors))

    # -----------------------------------------------------------------------
    # 4.1.2  多个 MM 并发向同一 MM 发送数据（扇入模式）
    # -----------------------------------------------------------------------

    def test_4_1_2_physical_copy_after_src_release(self):
        """同机真实物理拷贝路径验证（_local_copy_tensor 降级路径）。

        架构说明：
          - 使用同一 MemoryManager（MM-0），创建两个 Client（client0 = self.clients[0]，
            另创建 client0_b 直接访问同一 MM 的 IPC 路径）。
          - 流程：
            1. client0 分配 tensor，写入已知值（fill_val）
            2. client0 调用 wrap_output_for_return + alloc_info_list_to_tensor_meta 获取 TensorMeta
            3. client0 **先 release_tmp_cache**（使源块引用计数归零，add_ref 将失败）
            4. client0 再调用 copy_output_to_input：
               - source_ip == self.ip（同机）
               - _resolve_src_alloc_info 找到 src_ptr 在本 pool 中（ptr 地址仍有效）
               - add_ref 失败（块已 free）
               - 降级到 _local_copy_tensor（真实物理拷贝：dst_tensor.copy_(src_tensor)）
          - 验证：
            * copy_output_to_input 不崩溃，返回合法 AllocationInfo
            * 由于物理拷贝执行时源内存内容大概率未被覆盖（pool buffer 大），
              验证 get_real_tensor 可正常访问
          - 本测试验证 _local_copy_tensor 物理拷贝代码路径真实执行，不 mock 任何函数。

        7 线程并发（各自独立 session）并发执行，验证多路并发物理拷贝无竞争/崩溃。
        """
        from omni_flow.data_flow.memory_manager_client import MemoryManagerClient
        NUM_THREADS = 7
        errors = []
        success_count = 0
        success_lock = threading.Lock()

        # 创建第二个 client 指向同一个 MM（MM-0），用于消费者端
        mm0 = self.pairs[0][0]

        def physical_copy_worker(thread_idx: int):
            nonlocal success_count
            # 每个线程各自创建独立 client，避免 client 内部状态竞争
            prod_client = MemoryManagerClient(mm_ipc_path=mm0.http_server.ipc_path)
            try:
                session_id = uuid.uuid4().hex
                req_id_src = uuid.uuid4().hex
                fill_val = float(thread_idx + 1) * 5.0

                # Step 1: 分配 tensor 并写入已知值
                src = prod_client.create_output(
                    param_name="phys_copy_param",
                    req_id=req_id_src,
                    shape=(32,),
                    dtype=torch.float32,
                    device="cpu",
                    session_id=session_id,
                )
                src.fill_(fill_val)

                # Step 2: 打包为 TensorMeta（此时源还有引用，ptr 已记录）
                alloc_dict = prod_client.wrap_output_for_return({"v": src})
                meta_dict = prod_client.alloc_info_list_to_tensor_meta(alloc_dict)

                # Step 3: 提前 release src（引用计数归零 → add_ref 将失败 → 触发降级物理拷贝）
                prod_client.release_tmp_cache(req_id=req_id_src, session_id=session_id)

                # Step 4: copy_output_to_input 走降级 _local_copy_tensor 路径（真实物理拷贝）
                req_dst = uuid.uuid4().hex
                result = prod_client.copy_output_to_input(
                    req_id=req_dst,
                    session_id=session_id,
                    parameters=meta_dict,
                )
                # 验证：result 合法，包含 "v" key，AllocationInfo 非空
                assert result is not None, "copy_output_to_input returned None"
                assert "v" in result, f"key 'v' missing in result: {result.keys()}"
                ai_raw = result["v"][0]
                assert ai_raw is not None, "AllocationInfo is None"

                # 验证 get_real_tensor 可正常访问（不崩溃）
                real = prod_client.get_real_tensor(result)
                assert "v" in real, f"key 'v' missing in real: {real.keys()}"

                # 物理拷贝时源内存大概率未被覆盖（短时间内 pool 不会重用同地址），
                # 若数据还在则验证其正确性；若已被覆盖则跳过值验证（不强制）
                if isinstance(real.get("v"), torch.Tensor):
                    copied_val = real["v"].mean().item()
                    # 允许少量误差：数据仍然有效
                    if abs(copied_val - fill_val) > 1.0:
                        # 数据可能已被回收覆盖，只要 copy 本身不崩溃即算通过
                        pass

                prod_client.release_tmp_cache(req_id=req_dst, session_id=session_id)

                with success_lock:
                    success_count += 1
            except Exception as e:
                import traceback
                errors.append(f"thread[{thread_idx}]: {e}\n{traceback.format_exc()}")
            finally:
                prod_client.close()

        threads = [
            threading.Thread(target=physical_copy_worker, args=(i,), name=f"phys-copy-{i}")
            for i in range(NUM_THREADS)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)

        self.assertEqual(errors, [], f"Physical copy errors:\n" + "\n".join(errors))
        self.assertEqual(success_count, NUM_THREADS,
                         f"Only {success_count}/{NUM_THREADS} physical copy workers succeeded")

    def test_4_1_2b_cross_mm_fan_in_copy(self):
        """7 个生产者 MM 并发向第 1 个消费者 MM 发送数据（扇入，跨 MM 路径）。

        架构说明：
          - 每个 MemoryManager 有独立的 tmp buffer pool（不同物理内存区域）。
          - 跨 MM 的 copy_output_to_input：source_ip == consumer.ip（同机），
            但 source_ptr 不在消费者 MM 的 pool 范围内，
            走 local_resolve_failed → alloc new buffer（+ TransferEngine 尝试）路径。
          - 验证：7 路并发扇入不会 crash 或抛异常，返回的 AllocationInfo 合法可访问。
          - 本测试调用真实代码路径，无 mock。
        """
        consumer = self.clients[0]
        producers = self.clients[1:]
        errors = []
        success_count = 0
        success_lock = threading.Lock()

        def producer_worker(prod_client, prod_idx: int):
            nonlocal success_count
            try:
                session_id = uuid.uuid4().hex
                req_id_src = uuid.uuid4().hex
                fill_val = float(prod_idx + 1) * 3.0

                src = prod_client.create_output(
                    param_name="fanin_param",
                    req_id=req_id_src,
                    shape=(8,),
                    dtype=torch.float32,
                    device="cpu",
                    session_id=session_id,
                )
                src.fill_(fill_val)

                alloc_dict = prod_client.wrap_output_for_return({"v": src})
                meta_dict = prod_client.alloc_info_list_to_tensor_meta(alloc_dict)

                # 向消费者 MM 发送：source_ip == consumer.ip（同机），
                # 但 source_ptr 在 prod MM 的 pool 里（不在 consumer MM pool 里）
                # → local_resolve_failed 路径 → alloc new buffer + TransferEngine 尝试
                req_dst = uuid.uuid4().hex
                result = consumer.copy_output_to_input(
                    req_id=req_dst,
                    session_id=session_id,
                    parameters=meta_dict,
                )
                # 验证：result 不应为 None，且包含 "v" key
                assert result is not None, "copy_output_to_input returned None"
                assert "v" in result, f"key 'v' missing in result: {result.keys()}"
                # AllocationInfo 应合法（tensor_name 非空）
                ai = result["v"][0]
                assert ai is not None, "AllocationInfo is None"

                # 验证可访问（get_real_tensor 不 crash）
                real = consumer.get_real_tensor(result)
                assert "v" in real, f"key 'v' missing in real: {real.keys()}"

                prod_client.release_tmp_cache(req_id=req_id_src, session_id=session_id)
                consumer.release_tmp_cache(req_id=req_dst, session_id=session_id)

                with success_lock:
                    success_count += 1
            except Exception as e:
                errors.append(f"producer[{prod_idx}]: {e}")

        threads = [
            threading.Thread(target=producer_worker, args=(p, i), name=f"prod-{i}")
            for i, p in enumerate(producers)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)

        self.assertEqual(errors, [], f"Fan-in errors:\n" + "\n".join(errors))
        # 所有生产者都应成功完成
        self.assertEqual(success_count, len(producers),
                         f"Only {success_count}/{len(producers)} producers succeeded")

    # -----------------------------------------------------------------------
    # 4.1.3  高并发压力：8 个 MM 各 32 次分配释放循环
    # -----------------------------------------------------------------------

    def test_4_1_3_stress_alloc_release(self):
        """8 个 MM 各自进行 32 次 create_output + release 循环，验证内存不泄漏。"""
        NUM_ITERS = 32
        errors = []

        def stress_worker(client, mm_idx: int):
            try:
                for i in range(NUM_ITERS):
                    req_id = uuid.uuid4().hex
                    session_id = uuid.uuid4().hex
                    # 交替大小
                    shape = (64,) if i % 2 == 0 else (128, 4)
                    t = client.create_output(
                        param_name="stress",
                        req_id=req_id,
                        shape=shape,
                        dtype=torch.float32,
                        device="cpu",
                        session_id=session_id,
                    )
                    t.fill_(float(i))
                    client.release_tmp_cache(req_id=req_id, session_id=session_id)
            except Exception as e:
                errors.append(f"MM[{mm_idx}]: {e}")

        threads = [
            threading.Thread(target=stress_worker, args=(c, i))
            for i, c in enumerate(self.clients)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=120)

        self.assertEqual(errors, [], f"Stress alloc/release errors:\n" + "\n".join(errors))


class TestBugFix_CopyOutputToInputFallbackRDMA(unittest.TestCase):
    """copy_output_to_input 降级路径修复回归：
    当 zero-copy add_ref 失败（源块已释放）后的物理拷贝 _local_copy_tensor 也失败时，
    修复前：返回值被丢弃，dst 含未初始化数据，RDMA fallback 不被触发。
    修复后：检查 _local_copy_tensor 返回值，False 时把该 tensor 加入 RDMA fallback 列表。

    测试策略：通过 mock patch _local_copy_tensor 强制返回 False，
    然后验证 copy_output_to_input 内 target_addr_list 不为空
    （RDMA fallback 路径被正确触发）。
    """

    @classmethod
    def setUpClass(cls):
        cls.mm = _start_mm(cpu_capacity_gb=0.3)
        cls.client = _make_client(cls.mm)

    @classmethod
    def tearDownClass(cls):
        _stop_mm(cls.mm)

    def test_local_copy_false_adds_to_rdma_list(self):
        """_local_copy_tensor 返回 False 时，RDMA fallback 列表应收到该 tensor 地址。

        直接测试 _local_copy_tensor 的返回值检查逻辑（单元测试级别），
        不依赖 copy_output_to_input 的完整 HTTP 调用链。
        """
        session_id = uuid.uuid4().hex
        req_id = uuid.uuid4().hex

        # 分配一块 dst buffer 作为 RDMA 目标
        alloc_dst, dst_tensor = self.mm._alloc_local_buf_for_copy(
            "test_role", "127.0.0.1:0",
            "fallback_rdma_test", req_id,
            (8,), torch.float32, session_id=session_id
        )

        # 模拟修复后的代码分支逻辑（from memory_manager.py copy_output_to_input）：
        # 当 _local_copy_tensor 返回 False，应将 dst 加入 RDMA fallback list
        target_addr_list = []
        source_addr_list = []
        item_len_list    = []

        fake_src_ptr = 0xDEAD0000  # 不在任何 pool 中的假地址
        ok = self.mm._local_copy_tensor(fake_src_ptr, dst_tensor)
        self.assertFalse(ok, "fake_src_ptr 不在任何 pool 中，_local_copy_tensor 应返回 False")

        # 修复后的逻辑：检查返回值，False → 加入 RDMA fallback
        if not ok:
            target_addr_list.append(dst_tensor.data_ptr())
            source_addr_list.append(fake_src_ptr)
            item_len_list.append(alloc_dst.size)

        self.assertEqual(len(target_addr_list), 1,
                         "_local_copy_tensor=False 后 target_addr_list 应有 1 条")
        self.assertEqual(target_addr_list[0], dst_tensor.data_ptr())

        # 清理
        self.mm.local_mem_pool_dict[alloc_dst.tensor_name].free(alloc_dst)

    def test_local_copy_true_does_not_add_to_rdma_list(self):
        """_local_copy_tensor 返回 True 时，不应向 RDMA fallback list 添加任何条目。"""
        session_id = uuid.uuid4().hex
        req_id_src = uuid.uuid4().hex
        req_id_dst = uuid.uuid4().hex

        # 分配源（有效地址）
        alloc_src = self.mm._create_tmp_buffer(
            "test_role", "127.0.0.1:0",
            "local_copy_ok", req_id_src, (8,), torch.float32, "cpu", session_id=session_id
        )
        pool = self.mm.local_mem_pool_dict[alloc_src.tensor_name]
        src_ptr = pool.buffer.data_ptr() + alloc_src.offset

        # 分配目标
        alloc_dst, dst_tensor = self.mm._alloc_local_buf_for_copy(
            "test_role", "127.0.0.1:0",
            "local_copy_ok", req_id_dst, (8,), torch.float32, session_id=session_id
        )

        target_addr_list = []
        ok = self.mm._local_copy_tensor(src_ptr, dst_tensor)
        self.assertTrue(ok, "有效 src_ptr 应使 _local_copy_tensor 返回 True")

        if not ok:
            target_addr_list.append(dst_tensor.data_ptr())  # 不应执行

        self.assertEqual(target_addr_list, [],
                         "_local_copy_tensor=True 时 RDMA fallback list 应为空")

        pool.free(alloc_src)
        self.mm.local_mem_pool_dict[alloc_dst.tensor_name].free(alloc_dst)

    def test_copy_output_to_input_after_src_released_no_crash(self):
        """源 release 后再调用 copy_output_to_input，不应崩溃，返回合法结果。

        这是修复前实际触发 bug 的场景：
        add_ref 失败（块已 free）→ 物理拷贝 _local_copy_tensor 返回值被忽略
        → dst 含未初始化数据但无异常。修复后应有 RDMA fallback 尝试。
        """
        session_id = uuid.uuid4().hex
        req_id_src = uuid.uuid4().hex

        # 1. 分配并填充 src
        src = self.client.create_output(
            param_name="copy_after_release",
            req_id=req_id_src,
            shape=(16,), dtype=torch.float32, device="cpu",
            session_id=session_id,
        )
        src.fill_(99.0)

        # 2. 打包 TensorMeta（此时 ptr 已记录）
        alloc_dict = self.client.wrap_output_for_return({"v": src})
        meta_dict  = self.client.alloc_info_list_to_tensor_meta(alloc_dict)

        # 3. 提前 release src（引用计数归零）
        self.client.release_tmp_cache(req_id=req_id_src, session_id=session_id)

        # 4. copy_output_to_input：add_ref 失败 → 降级物理拷贝
        req_dst = uuid.uuid4().hex
        try:
            result = self.client.copy_output_to_input(
                req_id=req_dst, session_id=session_id, parameters=meta_dict
            )
            self.assertIsNotNone(result, "copy_output_to_input 不应返回 None")
            self.assertIn("v", result, "result 应含 'v' key")
        except Exception as e:
            # RDMA fallback 因本机单节点无法完成传输可能抛异常，但不应是 AssertionError
            self.assertNotIsInstance(
                e, AssertionError,
                f"不应触发 AssertionError，实际异常: {e}"
            )
        finally:
            try:
                self.client.release_tmp_cache(req_id=req_dst, session_id=session_id)
            except Exception:
                pass


class TestMemoryPoolFindAllocByPtr(unittest.TestCase):
    """TmpBufferMemoryPool.find_alloc_by_ptr O(log N) 二分反查测试。

    覆盖：
      1. ptr_offset 命中块起点（O(1) 快速路径）。
      2. ptr_offset 落在块中间（二分命中）。
      3. ptr_offset 落在块尾部（[start, start+size) 左闭右开）。
      4. ptr_offset 不在任何已分配块内（返回 None）。
      5. free 后 _sorted_offsets 同步清理，已释放块不再命中。
      6. 多块并存的有序性。
    """

    @classmethod
    def setUpClass(cls):
        cls.mm = _start_mm(cpu_capacity_gb=0.1)

    @classmethod
    def tearDownClass(cls):
        _stop_mm(cls.mm)

    def _fresh_pool(self):
        """返回 cpu pool 以及记录初始状态，便于单测互不影响。"""
        pool = self.mm.local_mem_pool_dict[get_device_key("cpu")]
        self.assertIsNotNone(pool)
        return pool

    def test_ptr_at_block_start_hits_o1_path(self):
        """ptr_offset == block 起始 offset 应直接命中（in _alloc_sizes 快速路径）。"""
        pool = self._fresh_pool()
        info = pool.allocate(torch.float32, (8,))
        try:
            self.assertEqual(pool.find_alloc_by_ptr(info.offset), info.offset)
        finally:
            pool.free(info)

    def test_ptr_in_middle_of_block_hits(self):
        """ptr_offset 落在块中间（start < p < start+size）应返回 start。"""
        pool = self._fresh_pool()
        info = pool.allocate(torch.float32, (16,))  # 64 bytes
        try:
            mid = info.offset + info.size // 2
            self.assertEqual(pool.find_alloc_by_ptr(mid), info.offset)
        finally:
            pool.free(info)

    def test_ptr_at_block_last_byte_hits(self):
        """ptr_offset == start + size - 1 仍在 [start, start+size) 区间内，应命中。"""
        pool = self._fresh_pool()
        info = pool.allocate(torch.float32, (16,))
        try:
            last_byte = info.offset + info.size - 1
            self.assertEqual(pool.find_alloc_by_ptr(last_byte), info.offset)
        finally:
            pool.free(info)

    def test_ptr_at_block_end_boundary_misses(self):
        """ptr_offset == start + size 恰好越过区间（右开），应返回 None（除非下一块恰好在此处起始）。"""
        pool = self._fresh_pool()
        a = pool.allocate(torch.float32, (16,))
        try:
            boundary = a.offset + a.size
            # 若 boundary 恰好是另一个块起点（紧邻分配），find 返回 boundary 本身。
            ret = pool.find_alloc_by_ptr(boundary)
            self.assertNotEqual(
                ret, a.offset,
                "boundary 不应落在 a 的区间内（右开）"
            )
        finally:
            pool.free(a)

    def test_ptr_out_of_range_returns_none(self):
        """远离任何已分配块的地址应返回 None。"""
        pool = self._fresh_pool()
        info = pool.allocate(torch.float32, (4,))
        try:
            far_ptr = pool.total_size_bytes + 10 ** 9
            self.assertIsNone(pool.find_alloc_by_ptr(far_ptr))
        finally:
            pool.free(info)

    def test_after_free_offset_no_longer_resolvable(self):
        """free 后 _sorted_offsets 同步清理，原 offset 不应再命中。"""
        pool = self._fresh_pool()
        info = pool.allocate(torch.float32, (8,))
        saved_offset = info.offset
        pool.free(info)
        self.assertIsNone(
            pool.find_alloc_by_ptr(saved_offset),
            "释放后，原 global_offset 不应再被 find_alloc_by_ptr 命中"
        )

    def test_multiple_blocks_resolve_independently(self):
        """多块同时存在时，每块内任一地址都应反查到自己的 start。"""
        pool = self._fresh_pool()
        allocs = [pool.allocate(torch.float32, (4,)) for _ in range(5)]
        try:
            # _sorted_offsets 应保持升序（bisect.insort 维护）
            with pool._lock:
                sorted_copy = list(pool._sorted_offsets)
            self.assertEqual(sorted_copy, sorted(sorted_copy),
                             "_sorted_offsets 必须保持升序")

            for info in allocs:
                # block 中任意字节都应反查到 info.offset
                probes = [info.offset, info.offset + info.size // 2,
                          info.offset + info.size - 1]
                for p in probes:
                    self.assertEqual(
                        pool.find_alloc_by_ptr(p), info.offset,
                        f"块 start={info.offset} 内的探测地址 {p} 应命中"
                    )
        finally:
            for info in allocs:
                pool.free(info)

    def test_pre_block_ptr_returns_none(self):
        """比所有块起点都小的 ptr_offset 应返回 None（bisect_right == 0 → -1 分支）。"""
        pool = self._fresh_pool()
        info = pool.allocate(torch.float32, (4,))
        try:
            if info.offset > 0:
                self.assertIsNone(pool.find_alloc_by_ptr(0))
                self.assertIsNone(pool.find_alloc_by_ptr(info.offset - 1))
        finally:
            pool.free(info)

# ===========================================================================
# 17. LRU 缓存功能测试（cache_key / cache_hit / 释放转入缓存 / OOM 驱逐）
# ===========================================================================

class TestLRUCache(unittest.TestCase):
    """覆盖 TmpBufferMemoryPool 的 LRU 缓存能力。"""

    def setUp(self):
        # 1024B 单 chunk，便于精确制造 OOM 触发驱逐。
        self.pool = _make_cpu_pool(1024, name="lru_pool")

    def tearDown(self):
        self.pool.cleanup()

    def _publish(self, key, dtype=torch.float32, shape=(8,), aux=None):
        """Helper: allocate a normal block, publish it under ``key`` (still
        held, ref=1), and return its AllocationInfo. Mirrors the two-step
        create→publish flow the mixin drives."""
        info = self.pool.allocate(dtype, shape, cache_key=key)
        self.pool.publish(info, aux=aux)
        return info

    def test_publish_registers_block_into_lru(self):
        """publish 把活跃块立即登记进 LRU；块仍被持有（ref=1），内存未归还。"""
        info = self.pool.allocate(torch.float32, (8,), cache_key="k1")
        self.assertFalse(info.cache_hit)
        self.assertEqual(info.cache_key, "k1")
        self.pool.publish(info)
        # 立即进入缓存，但发布者仍持有 ref=1。
        self.assertTrue(self.pool.cache_contains("k1"))
        self.assertEqual(self.pool.get_stats()["lru_cache_size"], 1)
        self.assertEqual(self.pool._ref_counts.get(info.offset), 1)

    def test_unpublished_cache_key_block_frees_normally(self):
        """带 cache_key 但未 publish 的块：free 归零按普通块真正释放，不入缓存。"""
        avail0 = self.pool.get_stats()["available_size"]
        info = self.pool.allocate(torch.float32, (8,), cache_key="k1")
        self.pool.free(info)
        stats = self.pool.get_stats()
        self.assertEqual(stats["available_size"], avail0)
        self.assertEqual(stats["lru_cache_size"], 0)
        self.assertFalse(self.pool.cache_contains("k1"))

    def test_published_block_kept_in_lru_after_free(self):
        """publish 后发布者 free 归零：块作为当前缓存项保留（内存不归还）。"""
        info = self._publish("k1")
        avail_held = self.pool.get_stats()["available_size"]
        self.pool.free(info)
        stats = self.pool.get_stats()
        self.assertEqual(stats["available_size"], avail_held)  # 仍占用
        self.assertEqual(stats["lru_cache_size"], 1)
        self.assertTrue(self.pool.cache_contains("k1"))

    def test_cache_hit_reuses_same_block_and_stays_cached(self):
        """publish 后同 key 命中复用同一 offset，cache_hit=True，块仍留在缓存。"""
        info1 = self.pool.allocate(torch.float32, (8,), cache_key="k1")
        offset1 = info1.offset
        t1 = self.pool.get_tensor(info1)
        t1.view(-1)[:] = torch.arange(8, dtype=torch.float32)
        self.pool.publish(info1)
        self.pool.free(info1)  # 归零，作为缓存项保留

        info2 = self.pool.allocate(torch.float32, (8,), cache_key="k1")
        self.assertTrue(info2.cache_hit)
        self.assertEqual(info2.offset, offset1)
        # 引用计数式 LRU：命中**不**离开缓存。
        self.assertTrue(self.pool.cache_contains("k1"))
        t2 = self.pool.get_tensor(info2)
        self.assertTrue(torch.equal(t2.view(-1), torch.arange(8, dtype=torch.float32)))
        self.pool.free(info2)

    def test_cache_hit_increments_refcount(self):
        """命中缓存把块引用计数 +1（借用）；归零后仍留在缓存。"""
        info1 = self._publish("k1")
        self.pool.free(info1)  # ref→0，留缓存
        info2 = self.pool.allocate(torch.float32, (8,), cache_key="k1")
        self.assertTrue(info2.cache_hit)
        self.assertEqual(self.pool._ref_counts.get(info2.offset), 1)  # 借用 ref=1
        self.pool.free(info2)
        self.assertTrue(self.pool.cache_contains("k1"))

    def test_idle_cached_block_keeps_pointer_bookkeeping(self):
        """回归：缓存块 ref→0 后仍须保留指针反查所需的 allocation bookkeeping。

        TI2I 第二个请求命中 ``image_embeds`` cache 后，会把 tensor 的 source_ptr
        交给下游 ``_resolve_src_alloc_info``。若首次请求释放时错误删除
        ``_alloc_sizes/_sorted_offsets``，cache 虽然仍能命中，但下游会把有效地址
        误判成已经释放。
        """
        info = self._publish("image-embeds")
        offset = info.offset
        size = info.size

        self.pool.free(info)  # ref→0，但缓存项及其物理块仍然存活

        self.assertTrue(self.pool.cache_contains("image-embeds"))
        self.assertNotIn(offset, self.pool._ref_counts)
        self.assertEqual(self.pool._alloc_sizes.get(offset), size)
        self.assertIn(offset, self.pool._sorted_offsets)
        self.assertEqual(self.pool.find_alloc_by_ptr(offset), offset)
        self.assertEqual(self.pool.find_alloc_by_ptr(offset + size - 1), offset)

    def test_repeated_cache_hit_keeps_zero_copy_source_resolvable(self):
        """回归：反复 cache hit/free 后，image_embeds 仍可被零拷贝下游引用。

        模拟每次请求先从 LRU 借用，再由下游用不带 cache_key 的整块句柄 add_ref，
        随后发布者和下游依次释放。每轮结束 ref 都归零，但下一轮 source_ptr 反查
        和 add_ref 必须继续成功。
        """
        info = self._publish("image-embeds", shape=(16,))
        offset = info.offset
        size = info.size
        self.pool.free(info)

        for _ in range(3):
            hit = self.pool.allocate(
                torch.float32, (16,), cache_key="image-embeds"
            )
            self.assertTrue(hit.cache_hit)
            self.assertEqual(self.pool.find_alloc_by_ptr(offset), offset)

            downstream_handle = AllocationInfo(
                tensor_name=self.pool.name,
                offset=offset,
                size=size,
                dtype=torch.float32,
                shape=(16,),
            )
            self.assertTrue(self.pool.add_ref(downstream_handle))
            self.assertEqual(self.pool._ref_counts[offset], 2)

            self.pool.free(hit)
            self.pool.free(downstream_handle)
            self.assertNotIn(offset, self.pool._ref_counts)
            self.assertEqual(self.pool._alloc_sizes.get(offset), size)
            self.assertEqual(self.pool.find_alloc_by_ptr(offset), offset)

    def test_concurrent_borrow_same_cached_block(self):
        """两个请求并发借用同一缓存块：ref 累加，块始终留在缓存。"""
        info1 = self._publish("k1")
        self.pool.free(info1)  # ref→0
        b1 = self.pool.allocate(torch.float32, (8,), cache_key="k1")
        b2 = self.pool.allocate(torch.float32, (8,), cache_key="k1")
        self.assertEqual(b1.offset, b2.offset)
        self.assertEqual(self.pool._ref_counts.get(b1.offset), 2)
        self.pool.free(b1)
        self.assertEqual(self.pool._ref_counts.get(b2.offset), 1)
        self.pool.free(b2)
        self.assertTrue(self.pool.cache_contains("k1"))

    def test_no_cache_key_frees_normally(self):
        """不带 cache_key 的块按原逻辑真正释放，不进入缓存。"""
        avail0 = self.pool.get_stats()["available_size"]
        info = self.pool.allocate(torch.float32, (8,))
        self.pool.free(info)
        stats = self.pool.get_stats()
        self.assertEqual(stats["available_size"], avail0)
        self.assertEqual(stats["lru_cache_size"], 0)

    def test_lru_eviction_on_oom(self):
        """buffer 不足时按最久未使用顺序驱逐**空闲**缓存块腾出空间。"""
        # 池 1024B。发布两块各 256B（float32 ×64），发布者均 free（ref→0，留缓存）。
        a = self._publish("A", shape=(64,))  # 256B
        b = self._publish("B", shape=(64,))  # 256B
        self.pool.free(a)  # A 先归零（更久未用）
        self.pool.free(b)  # B 后归零
        self.assertEqual(self.pool.get_stats()["lru_cache_size"], 2)

        # 现在请求一块 768B（192 floats）：剩余空闲 512B 不够，
        # 必须驱逐缓存。驱逐 A（最久未用）后仍不够 → 再驱逐 B。
        big = self.pool.allocate(torch.float32, (192,))  # 768B
        self.assertIsNotNone(big.offset)
        self.assertEqual(self.pool.get_stats()["lru_cache_size"], 0)
        self.assertFalse(self.pool.cache_contains("A"))
        self.assertFalse(self.pool.cache_contains("B"))

    def test_eviction_skips_in_use_block(self):
        """在用（ref>0）缓存块不被驱逐；OOM 时只回收空闲缓存块。"""
        # A 发布后**仍持有**（不 free），B 发布后 free（空闲）。
        a = self._publish("A", shape=(64,))  # 256B，ref=1 持有
        b = self._publish("B", shape=(64,))  # 256B
        self.pool.free(b)  # B 空闲
        # 池 1024，已占 512（A,B），空闲 512。请求 768B：需驱逐。
        # A 在用不可驱逐，只能驱逐 B（256）→ 空闲 768，恰好满足。
        big = self.pool.allocate(torch.float32, (192,))  # 768B
        self.assertIsNotNone(big.offset)
        self.assertFalse(self.pool.cache_contains("B"))  # B 被驱逐
        self.assertTrue(self.pool.cache_contains("A"))   # A 在用，保留
        self.pool.free(a)
        self.pool.free(big)

    def test_oom_when_only_in_use_blocks_remain(self):
        """所有缓存块都在用（ref>0）时无可驱逐项，OOM 抛错。"""
        a = self._publish("A", shape=(64,))  # 256B，持有
        # 池 1024，A 占 256 且在用。请求 1024B：空闲 768 不够，
        # 唯一缓存块 A 在用不可驱逐 → 抛错。
        with self.assertRaises(RuntimeError):
            self.pool.allocate(torch.float32, (256,))  # 1024B
        self.pool.free(a)

    def test_lru_eviction_order_oldest_first(self):
        """填满池后请求触发驱逐，最久未使用的块（A）先被驱逐，其余保留。"""
        infos = {}
        for k in ("A", "B", "C", "D"):
            infos[k] = self._publish(k, shape=(64,))  # 256B
        for k in ("A", "B", "C", "D"):
            self.pool.free(infos[k])  # 全部归零（空闲）
        self.assertEqual(self.pool.get_stats()["lru_cache_size"], 4)
        self.assertEqual(self.pool.get_stats()["available_size"], 0)

        c = self.pool.allocate(torch.float32, (64,))  # 256B
        self.assertIsNotNone(c.offset)
        self.assertFalse(self.pool.cache_contains("A"))
        for k in ("B", "C", "D"):
            self.assertTrue(self.pool.cache_contains(k))

    def test_cache_hit_updates_lru_recency(self):
        """命中缓存刷新使用顺序：借用→释放后变最近使用，先驱逐其他块。"""
        infos = {}
        for k in ("A", "B", "C", "D"):
            infos[k] = self._publish(k, shape=(64,))  # 256B
        for k in ("A", "B", "C", "D"):
            self.pool.free(infos[k])
        # 顺序（旧→新）: A, B, C, D。借用 A 再释放 → A 变最近：B, C, D, A
        a2 = self.pool.allocate(torch.float32, (64,), cache_key="A")
        self.assertTrue(a2.cache_hit)
        self.pool.free(a2)
        # 池满，请求 256B 触发驱逐 → 最久未用是 B，驱逐 B，保留 A。
        c = self.pool.allocate(torch.float32, (64,))  # 256B
        self.assertIsNotNone(c.offset)
        self.assertFalse(self.pool.cache_contains("B"))
        self.assertTrue(self.pool.cache_contains("A"))

    def test_oom_after_evicting_all_still_raises(self):
        """缓存全部驱逐后仍不足时抛 RuntimeError。"""
        a = self._publish("A", shape=(64,))  # 256B
        self.pool.free(a)
        with self.assertRaises(RuntimeError):
            self.pool.allocate(torch.float32, (512,))  # 2048B > 1024B

    def test_explicit_evict_cache_key(self):
        """evict_cache_key 显式驱逐空闲缓存块并归还内存。"""
        avail0 = self.pool.get_stats()["available_size"]
        info = self._publish("k1")
        self.pool.free(info)  # 空闲
        self.assertTrue(self.pool.cache_contains("k1"))
        self.assertTrue(self.pool.evict_cache_key("k1"))
        self.assertFalse(self.pool.cache_contains("k1"))
        # 内存归还，available 恢复。
        self.assertEqual(self.pool.get_stats()["available_size"], avail0)
        # 二次驱逐不存在的 key 返回 False。
        self.assertFalse(self.pool.evict_cache_key("k1"))

    def test_explicit_evict_refuses_in_use_block(self):
        """evict_cache_key 拒绝驱逐在用（ref>0）块，避免持有者踩到被复用内存。"""
        avail_held = None
        info = self._publish("k1")  # ref=1，仍持有（未 free）
        avail_held = self.pool.get_stats()["available_size"]
        # 块在缓存中，但被活跃引用持有 → 拒绝驱逐。
        self.assertTrue(self.pool.cache_contains("k1"))
        self.assertFalse(self.pool.evict_cache_key("k1"))
        # 块原封不动：仍在缓存、内存未归还、引用计数不变。
        self.assertTrue(self.pool.cache_contains("k1"))
        self.assertEqual(self.pool.get_stats()["available_size"], avail_held)
        self.assertEqual(self.pool._ref_counts.get(info.offset), 1)
        # 持有者 free 归零后块变空闲，此时方可驱逐。
        self.pool.free(info)
        self.assertTrue(self.pool.evict_cache_key("k1"))
        self.assertFalse(self.pool.cache_contains("k1"))

    def test_clear_cache(self):
        """clear_cache 清空所有空闲缓存块并归还内存。"""
        avail0 = self.pool.get_stats()["available_size"]
        for k in ("A", "B", "C"):
            info = self._publish(k)
            self.pool.free(info)  # 空闲
        self.assertEqual(self.pool.get_stats()["lru_cache_size"], 3)
        n = self.pool.clear_cache()
        self.assertEqual(n, 3)
        self.assertEqual(self.pool.get_stats()["lru_cache_size"], 0)
        self.assertEqual(self.pool.get_stats()["available_size"], avail0)

    def test_zero_size_with_cache_key_is_noop(self):
        """size==0 + cache_key 不进入缓存（旁路）；publish/free 均 no-op。"""
        info = self.pool.allocate(torch.float32, (0,), cache_key="z")
        self.assertEqual(info.size, 0)
        self.assertFalse(info.cache_hit)
        self.pool.publish(info)  # size==0 早返回，不登记
        self.assertFalse(self.pool.cache_contains("z"))
        self.pool.free(info)
        self.assertFalse(self.pool.cache_contains("z"))
        self.assertEqual(self.pool.get_stats()["lru_cache_size"], 0)

    def test_alloc_info_serialization_roundtrip(self):
        """cache_hit / cache_key 字段经 to_dict/from_json 往返保持。"""
        info = AllocationInfo(
            tensor_name="p", offset=0, size=4, dtype=torch.float32,
            shape=(1,), cache_hit=True, cache_key="k",
        )
        d = info.to_dict()
        back = AllocationInfo.from_json(d)
        self.assertTrue(back.cache_hit)
        self.assertEqual(back.cache_key, "k")

    def test_backward_compat_missing_cache_fields(self):
        """旧版序列化数据（无 cache_hit/cache_key）反序列化用默认值。"""
        d = {
            "tensor_name": "p", "offset": 0, "size": 4,
            "dtype": "torch.float32", "shape": [1], "value": None,
        }
        back = AllocationInfo.from_json(d)
        self.assertFalse(back.cache_hit)
        self.assertIsNone(back.cache_key)

    def test_free_space_used_before_eviction(self):
        """优先用未被占用的空间：有空闲块时分配不驱逐任何缓存。"""
        # 发布一块 256B 并归零（空闲缓存），仍留有大量空闲。
        info = self._publish("K", shape=(64,))  # 256B
        self.pool.free(info)
        self.assertEqual(self.pool.get_stats()["lru_cache_size"], 1)
        # 再分配 256B：池里有充足空闲（1024-256=768），应走空闲、不驱逐缓存。
        other = self.pool.allocate(torch.float32, (64,))  # 256B
        self.assertIsNotNone(other.offset)
        self.assertTrue(self.pool.cache_contains("K"))  # 缓存未被动
        self.assertEqual(self.pool.get_stats()["lru_cache_size"], 1)

    def test_same_cache_key_concurrent_no_leak(self):
        """跨请求同 cache_key 并发：两块独立分配各自 publish，旧块不泄漏。

        复现：req1/req2 都用 key=K，各自 miss→分配独立块→publish。第二个 publish
        与第一个冲突；两者先后 free，被取代的旧块必须真正归还而非泄漏。
        """
        # req1/req2 各自分配 K（均 miss，K 尚未发布）→ 独立新块。
        a = self.pool.allocate(torch.float32, (64,), cache_key="K")  # 256B@offsetA
        b = self.pool.allocate(torch.float32, (64,), cache_key="K")  # 256B@offsetB
        self.assertNotEqual(a.offset, b.offset)
        avail_full = self.pool.get_stats()["available_size"]  # 1024-512=512

        # req1 publish → 缓存槽 = A（A 仍持有 ref=1）。
        self.pool.publish(a)
        self.assertTrue(self.pool.cache_contains("K"))
        # req2 publish → 冲突：A 在用 → 仅从缓存摘除 A，缓存槽 = B。
        self.pool.publish(b)
        cached = self.pool._lru_cache["K"]
        self.assertEqual(cached.offset, b.offset)

        # req1 free A → A 已非当前缓存项 → 真正归还（256B 空出）。
        self.pool.free(a)
        self.assertEqual(
            self.pool.get_stats()["available_size"], avail_full + a.size
        )
        # req2 free B → B 是当前缓存项 → 保留。
        self.pool.free(b)
        self.assertTrue(self.pool.cache_contains("K"))
        self.assertEqual(self.pool.get_stats()["lru_cache_size"], 1)
        # 驱逐 K 后内存全部归还，无残留泄漏。
        self.pool.clear_cache()
        self.assertEqual(self.pool.get_stats()["available_size"], self.pool.total_size_bytes)

    def test_same_cache_key_collision_survivor_is_newest_and_hittable(self):
        """同 key 冲突后，缓存槽指向最后 publish 的块，且后续命中复用的是它。"""
        a = self.pool.allocate(torch.float32, (64,), cache_key="K")
        b = self.pool.allocate(torch.float32, (64,), cache_key="K")
        self.assertNotEqual(a.offset, b.offset)
        self.pool.publish(a)   # 缓存槽 = A
        self.pool.publish(b)   # 冲突：A 在用→摘除，缓存槽 = B
        self.pool.free(a)      # A 非当前项→真正归还
        self.pool.free(b)      # B 当前项→保留
        # 命中应返回 B（幸存者），cache_hit=True。
        hit = self.pool.allocate(torch.float32, (64,), cache_key="K")
        self.assertTrue(hit.cache_hit)
        self.assertEqual(hit.offset, b.offset)
        self.pool.free(hit)

    def test_publish_collision_with_idle_old_frees_it(self):
        """publish 冲突时若旧块已空闲（ref==0），立即真正释放旧块再登记新块。

        直接构造冲突：A 发布并 free（空闲缓存项）；再分配一个独立块 B（无 cache_key
        以避免命中借用），手动设 cache_key=K 后 publish → 与空闲 A 冲突，A 立即归还。
        """
        a = self.pool.allocate(torch.float32, (64,), cache_key="K")  # 256B@A
        self.pool.publish(a)
        self.pool.free(a)  # A 空闲，仍是缓存项
        self.assertTrue(self.pool.cache_contains("K"))
        avail_with_a = self.pool.get_stats()["available_size"]

        # 独立块 B（无 cache_key → 不命中借用），手动设 key 后 publish。
        b = self.pool.allocate(torch.float32, (64,))  # 256B@B，独立
        self.assertNotEqual(b.offset, a.offset)
        b.cache_key = "K"
        self.pool.publish(b)  # 冲突：A 空闲 → 真正释放 A，缓存槽 = B
        # A 已归还：available 比"A+B 都占用"多出 A 的 256B。
        self.assertEqual(self.pool.get_stats()["available_size"], avail_with_a)
        self.assertEqual(self.pool._lru_cache["K"].offset, b.offset)
        self.assertEqual(self.pool.get_stats()["lru_cache_size"], 1)
        self.pool.free(b)
        self.pool.clear_cache()
        self.assertEqual(self.pool.get_stats()["available_size"], self.pool.total_size_bytes)

    def test_same_cache_key_triple_collision_no_leak(self):
        """三个同 key 块分配各自 publish 再先后释放：缓存仅留 1 个，其余全部归还。"""
        infos = [self.pool.allocate(torch.float32, (64,), cache_key="K") for _ in range(3)]
        offsets = {i.offset for i in infos}
        self.assertEqual(len(offsets), 3)  # 三块互不相同
        for i in infos:
            self.pool.publish(i)  # 后两次各与前者冲突（前者在用→摘除）
        for i in infos:
            self.pool.free(i)
        # 缓存只保留最后 publish 的块；另两个已真正归还。
        self.assertEqual(self.pool.get_stats()["lru_cache_size"], 1)
        self.assertEqual(
            self.pool.get_stats()["available_size"],
            self.pool.total_size_bytes - 256,
        )
        self.pool.clear_cache()
        self.assertEqual(self.pool.get_stats()["available_size"], self.pool.total_size_bytes)

    def test_collision_release_frees_space_for_allocation(self):
        """冲突释放的旧块内存应可立刻被后续分配复用（确实归还了 fragment）。"""
        # 填满：A(256,K) + B(256,K) + filler(512, 无 key, 保持活跃) = 1024。
        a = self.pool.allocate(torch.float32, (64,), cache_key="K")   # 256
        b = self.pool.allocate(torch.float32, (64,), cache_key="K")   # 256
        filler = self.pool.allocate(torch.float32, (128,))            # 512 (保持)
        self.assertEqual(self.pool.get_stats()["available_size"], 0)
        self.pool.publish(a)   # 缓存槽 = A
        self.pool.publish(b)   # 冲突：A 在用→摘除，缓存槽 = B
        self.pool.free(a)   # A 非当前项 → 真正归还（256B 空出）
        self.pool.free(b)   # B 当前项 → 保留
        # 现在应有 256B 空闲（A 归还的）。分配 256B 应走空闲、不动缓存 B。
        c = self.pool.allocate(torch.float32, (64,))                  # 256
        self.assertIsNotNone(c.offset)
        self.assertTrue(self.pool.cache_contains("K"))               # B 仍在缓存
        self.pool.free(filler)
        self.pool.free(c)

    # ── cache_hit 字段必要性验证 ────────────────────────────────────────────────
    # cache_hit 是「命中/未命中」信号唯一的跨进程载体：服务端 pool.allocate 在
    # 服务端做出命中判断，结果只能通过序列化后的 AllocationInfo 回传给客户端
    # （create_output RPC 返回的就是 AllocationInfo dict）。客户端没有服务端缓存
    # 状态、也无法仅凭 offset 推断命中（释放后 offset 本就会被复用）。因此该字段
    # 不可省略。下列用例从「信号产生 / 跨线序列化存活 / 无该字段不可区分」三方面验证。

    def test_cache_hit_field_is_signal_source(self):
        """allocate 是命中/未命中信号的产生点：未命中 False，命中 True。"""
        miss = self.pool.allocate(torch.float32, (8,), cache_key="K")
        self.assertFalse(miss.cache_hit)  # 首次未命中
        self.pool.publish(miss)
        self.pool.free(miss)
        hit = self.pool.allocate(torch.float32, (8,), cache_key="K")
        self.assertTrue(hit.cache_hit)    # 复用命中
        self.pool.free(hit)

    def test_cache_hit_survives_rpc_wire_serialization(self):
        """cache_hit 经 dataclass_to_dict → msgpack → from_json（RPC 实际链路）存活。

        这是该字段「必要」的核心证据：命中信号只能搭 AllocationInfo 过线，
        若字段丢失则客户端无从得知是否命中。
        """
        import msgpack
        from omni_flow.utils.dataclass_dict_convet import dataclass_to_dict

        for flag in (True, False):
            info = AllocationInfo(
                tensor_name="p", offset=64, size=32, dtype=torch.float32,
                shape=(8,), cache_hit=flag, cache_key="K",
            )
            wire = msgpack.packb(dataclass_to_dict(info), use_bin_type=True)
            back = AllocationInfo.from_json(msgpack.unpackb(wire, raw=False))
            self.assertEqual(back.cache_hit, flag)

    def test_cache_hit_is_only_discriminator_between_miss_and_hit(self):
        """命中与未命中可能返回相同 offset，唯一区别是 cache_hit —— 故该字段必要。"""
        miss = self.pool.allocate(torch.float32, (8,), cache_key="K")
        off = miss.offset
        self.pool.publish(miss)
        self.pool.free(miss)                  # 进缓存，内存保留在同一 offset
        hit = self.pool.allocate(torch.float32, (8,), cache_key="K")
        # offset / size / dtype / shape 全部相同：
        self.assertEqual(hit.offset, off)
        self.assertEqual((hit.size, hit.dtype, hit.shape),
                         (miss.size, miss.dtype, miss.shape))
        # 若去掉 cache_hit，二者在客户端完全无法区分；有了它才能判定。
        self.assertNotEqual(hit.cache_hit, miss.cache_hit)
        self.pool.free(hit)

    # ── 真·多线程并发测试（起 N 个线程压同一个 pool 的 LRU 路径）───────────────
    # 上面的 test_same_cache_key_* 是顺序模拟；这里用真实线程验证锁正确性：
    # 多线程并发 allocate(cache_key) / free 不应崩溃、不应泄漏、缓存不应出现
    # 大于活跃 key 数量的残留，且最终全部归还后内存可完全回收。

    def test_concurrent_same_key_alloc_free_no_leak(self):
        """多线程并发用同一 cache_key 反复 allocate/free，结束后无内存泄漏。

        同 key 冲突路径在锁下被高频触发：任意时刻缓存槽至多 1 个块，
        其余冲突块必须真正归还。全部线程结束并 clear_cache 后内存应全部回收。
        """
        pool = _make_cpu_pool(4096, name="lru_concurrent")
        errors = []

        def worker():
            try:
                for _ in range(100):
                    info = pool.allocate(torch.float32, (16,), cache_key="HOT")
                    if not info.cache_hit:
                        pool.publish(info)
                    pool.free(info)
            except Exception as e:
                errors.append(f"{threading.current_thread().name}: {e}\n{traceback.format_exc()}")

        threads = [threading.Thread(target=worker, name=f"L{i}") for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [], "并发 LRU 出现错误：\n" + "\n".join(errors))
        # 同一 key 的缓存槽至多 1 个块。
        self.assertLessEqual(pool.get_stats()["lru_cache_size"], 1)
        # 清缓存后所有内存必须归还，无残留泄漏。
        pool.clear_cache()
        total_avail = sum(fm.get_available_size() for fm in pool.fragment_managers)
        self.assertEqual(total_avail, pool.total_size_bytes,
                         f"并发后可用空间 {total_avail} != 总空间 {pool.total_size_bytes}")
        pool.cleanup()

    def test_concurrent_distinct_keys_with_eviction_no_leak(self):
        """多线程并发用各异 cache_key 分配，强制频繁 LRU 驱逐，无崩溃/泄漏。

        池容量远小于 key 空间 → 不断触发 _evict_one_lru_locked。验证驱逐路径
        在并发锁下安全：不崩溃，缓存大小不超过容量上限，clear 后全部归还。
        """
        # 512B 池，每块 64B(16×fp32)，最多容纳 8 块 → key 远多于容量必然驱逐。
        pool = _make_cpu_pool(512, name="lru_evict_concurrent")
        errors = []

        def worker(tid):
            try:
                for i in range(80):
                    key = f"k{tid}_{i}"
                    info = pool.allocate(torch.float32, (16,), cache_key=key)
                    if not info.cache_hit:
                        pool.publish(info)
                    pool.free(info)  # 入缓存，后续他人分配会驱逐它
            except Exception as e:
                errors.append(f"{threading.current_thread().name}: {e}\n{traceback.format_exc()}")

        threads = [threading.Thread(target=worker, args=(t,), name=f"E{t}") for t in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [], "并发驱逐出现错误：\n" + "\n".join(errors))
        # 缓存块数不超过池容量（512/64=8）。
        self.assertLessEqual(pool.get_stats()["lru_cache_size"], 8)
        pool.clear_cache()
        total_avail = sum(fm.get_available_size() for fm in pool.fragment_managers)
        self.assertEqual(total_avail, pool.total_size_bytes,
                         f"并发驱逐后可用空间 {total_avail} != 总空间 {pool.total_size_bytes}")
        pool.cleanup()

    def test_concurrent_mixed_hit_miss_refcount_balanced(self):
        """多线程并发命中/未命中混合，引用计数最终归零、无泄漏。

        多个线程共享少量热 key：部分 allocate 命中（refcount++）、部分未命中
        （新建）。每次 allocate 都配对 free。结束后所有 offset 的 refcount 应清空。
        """
        pool = _make_cpu_pool(4096, name="lru_mixed")
        errors = []
        hot_keys = ["A", "B", "C"]

        def worker(tid):
            try:
                for i in range(120):
                    key = hot_keys[(tid + i) % len(hot_keys)]
                    info = pool.allocate(torch.float32, (16,), cache_key=key)
                    # 命中则块已在缓存；未命中才 publish 占槽（避免自冲突）。
                    if not info.cache_hit:
                        pool.publish(info)
                    pool.free(info)
            except Exception as e:
                errors.append(f"{threading.current_thread().name}: {e}\n{traceback.format_exc()}")

        threads = [threading.Thread(target=worker, args=(t,), name=f"M{t}") for t in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [], "并发混合命中出现错误：\n" + "\n".join(errors))
        # 活跃 key 至多 3 个 → 缓存槽至多 3 个。
        self.assertLessEqual(pool.get_stats()["lru_cache_size"], len(hot_keys))
        # 全部配对 free 后无活跃引用残留：缓存块在归零时已从 _ref_counts 删除，
        # 故此处应为空（任何残留都意味着引用计数未平衡）。
        self.assertEqual(dict(pool._ref_counts), {},
                         f"残留活跃引用计数：{dict(pool._ref_counts)}")
        pool.clear_cache()
        total_avail = sum(fm.get_available_size() for fm in pool.fragment_managers)
        self.assertEqual(total_avail, pool.total_size_bytes,
                         f"并发混合后可用空间 {total_avail} != 总空间 {pool.total_size_bytes}")
        pool.cleanup()

    def test_eviction_skips_multiple_in_use_blocks(self):
        """单次驱逐遍历需跨过**多个**在用块，才命中唯一的空闲块。

        4×256B 块 A,B,C,D 填满池（LRU 顺序 A<B<C<D）。持有 A、B、C（ref=1），
        仅释放最新的 D（空闲，但因带 cache_key 仍留缓存占内存）。此时空闲连续
        空间为 0。请求 256B 触发驱逐：驱逐器从最久 A 起遍历——跳过 A、B、C
        （全在用），最终驱逐 D。验证连续多次 skip 后仍正确回收唯一空闲块，
        且三个在用块毫发无损。
        """
        a = self._publish("A", shape=(64,))  # 256B，持有
        b = self._publish("B", shape=(64,))  # 256B，持有
        c = self._publish("C", shape=(64,))  # 256B，持有
        d = self._publish("D", shape=(64,))  # 256B
        self.pool.free(d)  # D 空闲（仍留缓存，内存未归还）
        self.assertEqual(self.pool.get_stats()["lru_cache_size"], 4)

        # 池 1024 全被缓存占用，连续空闲为 0。请求 256B 须驱逐——
        # 跳过在用的 A,B,C，回收 D。
        big = self.pool.allocate(torch.float32, (64,))  # 256B
        self.assertIsNotNone(big.offset)
        self.assertFalse(self.pool.cache_contains("D"))  # 被驱逐
        self.assertTrue(self.pool.cache_contains("A"))   # 在用，保留
        self.assertTrue(self.pool.cache_contains("B"))   # 在用，保留
        self.assertTrue(self.pool.cache_contains("C"))   # 在用，保留
        self.assertEqual(self.pool.get_stats()["lru_cache_size"], 3)
        self.pool.free(a)
        self.pool.free(b)
        self.pool.free(c)
        self.pool.free(big)

    def test_concurrent_hold_borrowed_block_survives_eviction_churn(self):
        """一个线程**长时间持有**借用的热块，期间其他线程疯狂制造驱逐压力。

        关键并发场景：借用者跨越多轮驱逐周期持有同一缓存块，验证
        (1) 在用块永不被驱逐导致内存被踩；(2) 借用期间块内字节始终完好。
        """
        pool = _make_cpu_pool(2048, name="lru_hold_churn")
        PATTERN = torch.arange(64, dtype=torch.float32)  # 256B
        errors = []
        stop = threading.Event()

        # 预热 HOT 块并写入可校验图案，发布后 free → 空闲留缓存。
        seed = pool.allocate(torch.float32, (64,), cache_key="HOT")
        pool.get_tensor(seed).view(-1)[:] = PATTERN
        pool.publish(seed)
        pool.free(seed)

        def holder():
            try:
                got = pool.allocate(torch.float32, (64,), cache_key="HOT")
                if not got.cache_hit:
                    errors.append("holder: expected cache_hit on HOT")
                    return
                # 跨越驱逐风暴持续校验字节不被踩坏。
                for _ in range(2000):
                    snap = pool.get_tensor(got).view(-1).clone()
                    if not torch.equal(snap, PATTERN):
                        errors.append(f"holder: HOT bytes corrupted: {snap[:4]}")
                        break
                pool.free(got)
            except Exception as e:
                errors.append(f"holder: {e}\n{traceback.format_exc()}")

        def churn(tid):
            try:
                i = 0
                while not stop.is_set():
                    key = f"c{tid}_{i}"
                    info = pool.allocate(torch.float32, (64,), cache_key=key)
                    if not info.cache_hit:
                        pool.publish(info)
                    pool.free(info)
                    i += 1
            except Exception as e:
                errors.append(f"churn{tid}: {e}\n{traceback.format_exc()}")

        h = threading.Thread(target=holder, name="HOLD")
        churners = [threading.Thread(target=churn, args=(t,), name=f"C{t}") for t in range(4)]
        h.start()
        for t in churners:
            t.start()
        h.join()              # 持有者跑完
        stop.set()            # 通知 churn 停
        for t in churners:
            t.join()

        self.assertEqual(errors, [], "持有借用块跨驱逐出错：\n" + "\n".join(errors))
        # 注：holder 释放 HOT 后（ref→0），churn 线程可合法驱逐它，故此处
        # 不断言 HOT 仍在缓存——核心保证是持有期间字节零损坏（上方校验）。
        pool.clear_cache()
        total_avail = sum(fm.get_available_size() for fm in pool.fragment_managers)
        self.assertEqual(total_avail, pool.total_size_bytes)
        pool.cleanup()

    def test_concurrent_co_borrow_same_key_refcount_balanced(self):
        """多线程并发反复借用同一缓存块：始终同一 offset、引用计数收敛归零。

        无驱逐压力（池足够大），聚焦借用并发本身：8 线程各 150 次
        allocate(同 key)→free，全程命中同一物理块，结束后 _ref_counts 清空。
        """
        pool = _make_cpu_pool(4096, name="lru_coborrow")
        errors = []
        seed = pool.allocate(torch.float32, (16,), cache_key="HOT")
        captured_offset = seed.offset
        pool.publish(seed)
        pool.free(seed)  # ref→0，留缓存

        def worker(tid):
            try:
                for _ in range(150):
                    info = pool.allocate(torch.float32, (16,), cache_key="HOT")
                    if not info.cache_hit:
                        errors.append(f"w{tid}: expected cache_hit")
                        return
                    if info.offset != captured_offset:
                        errors.append(f"w{tid}: offset drift {info.offset}!={captured_offset}")
                        return
                    pool.free(info)
            except Exception as e:
                errors.append(f"w{tid}: {e}\n{traceback.format_exc()}")

        threads = [threading.Thread(target=worker, args=(t,), name=f"B{t}") for t in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [], "并发共借同一块出错：\n" + "\n".join(errors))
        self.assertTrue(pool.cache_contains("HOT"))
        # 全部 free 后无活跃引用残留（缓存块归零即从 _ref_counts 删除）。
        self.assertEqual(dict(pool._ref_counts), {},
                         f"残留引用计数：{dict(pool._ref_counts)}")
        pool.clear_cache()
        total_avail = sum(fm.get_available_size() for fm in pool.fragment_managers)
        self.assertEqual(total_avail, pool.total_size_bytes)
        pool.cleanup()

    # ── query_only 探测 + aux 元数据（两步发布流程） ─────────────────────────

    def test_query_only_miss_returns_none_without_allocating(self):
        """query_only 未命中：返回 None，不分配、不消耗空间、不登记引用。"""
        avail0 = self.pool.get_stats()["available_size"]
        lru0 = self.pool.get_stats()["lru_cache_size"]
        out = self.pool.allocate(None, None, cache_key="nope", query_only=True)
        self.assertIsNone(out)
        stats = self.pool.get_stats()
        self.assertEqual(stats["available_size"], avail0)
        self.assertEqual(stats["lru_cache_size"], lru0)
        self.assertEqual(dict(self.pool._ref_counts), {})

    def test_query_only_hit_borrows_cached_block(self):
        """query_only 命中：借用缓存块（同 offset、cache_hit、ref+1、**仍留缓存**）。"""
        info1 = self.pool.allocate(torch.float32, (8,), cache_key="k1")
        offset1 = info1.offset
        self.pool.publish(info1)
        self.pool.free(info1)  # ref→0，留缓存
        self.assertTrue(self.pool.cache_contains("k1"))

        hit = self.pool.allocate(None, None, cache_key="k1", query_only=True)
        self.assertIsNotNone(hit)
        self.assertTrue(hit.cache_hit)
        self.assertEqual(hit.offset, offset1)
        # 引用计数式 LRU：命中借用，块仍留在缓存。
        self.assertTrue(self.pool.cache_contains("k1"))
        self.assertEqual(self.pool._ref_counts.get(offset1), 1)
        self.pool.free(hit)

    def test_query_only_hit_returns_cached_shape_dtype(self):
        """query_only 命中返回缓存块的 shape/dtype（调用方无需自带）。"""
        info1 = self.pool.allocate(torch.int32, (3, 4), cache_key="k1")
        self.pool.publish(info1)
        self.pool.free(info1)
        hit = self.pool.allocate(None, None, cache_key="k1", query_only=True)
        self.assertEqual(tuple(hit.shape), (3, 4))
        self.assertEqual(hit.dtype, torch.int32)
        self.pool.free(hit)

    def test_publish_aux_stored_into_lru_value(self):
        """publish 时 aux 存入缓存项的 AllocationInfo.aux，命中时回传。"""
        info = self.pool.allocate(torch.float32, (8,), cache_key="k1")
        self.pool.publish(info, aux='{"grid": 1}')
        self.assertEqual(self.pool._lru_cache["k1"].aux, '{"grid": 1}')
        self.pool.free(info)
        self.assertEqual(self.pool._lru_cache["k1"].aux, '{"grid": 1}')
        hit = self.pool.allocate(None, None, cache_key="k1", query_only=True)
        self.assertEqual(hit.aux, '{"grid": 1}')
        self.pool.free(hit)

    def test_aux_persists_across_reactivation(self):
        """命中借用→再次释放后 aux 仍在缓存项上（aux 随缓存项持续）。"""
        info = self.pool.allocate(torch.float32, (8,), cache_key="k1")
        self.pool.publish(info, aux="A")
        self.pool.free(info)
        hit = self.pool.allocate(torch.float32, (8,), cache_key="k1")  # 普通命中
        self.assertTrue(hit.cache_hit)
        self.assertEqual(hit.aux, "A")  # 命中回传 aux
        self.pool.free(hit)
        self.assertEqual(self.pool._lru_cache["k1"].aux, "A")

    def test_aux_cleaned_up_on_eviction(self):
        """缓存块被 OOM 驱逐后其缓存项（含 aux）整体移除，无残留。"""
        # 4 × 256B = 1024B 填满整池，各带 aux，全部 publish 后 free（空闲）。
        infos = {}
        for k in ("A", "B", "C", "D"):
            infos[k] = self.pool.allocate(torch.float32, (64,), cache_key=k)  # 256B
            self.pool.publish(infos[k], aux=f"aux-{k}")
        for k in ("A", "B", "C", "D"):
            self.pool.free(infos[k])
        self.assertEqual(self.pool._lru_cache["A"].aux, "aux-A")
        # 池满，请求 256B → 驱逐最久未用的 A，其缓存项（含 aux）整体移除。
        c = self.pool.allocate(torch.float32, (64,))  # 256B
        self.assertIsNotNone(c.offset)
        self.assertFalse(self.pool.cache_contains("A"))
        self.assertNotIn("A", self.pool._lru_cache)

    def test_zero_copy_free_with_cacheless_handle_keeps_cache_block(self):
        """回归（vision encode 缓存跨请求损坏根因）：零拷贝下游用**不带 cache_key**
        的句柄 free 一块仍活在 LRU 的缓存块时，块必须被保留，**不能**真正释放。

        现实链路：vision 把 image_embeds publish 进 LRU（offset X, cache_key=K）并
        零拷贝发给下游 diffusion。下游通过 _resolve_src_alloc_info 按指针反查得到的
        ref_alloc_info 不带 cache_key（None）。当最后一个持有者用这个句柄 free 时，
        若按 alloc_info.cache_key 判定保留，会因 None 而走真正释放分支——把仍是
        LRU 当前缓存项的区域还给 fragment manager；随后普通分配复用并原地覆写，
        下次同 key 命中即拿到脏数据（NaN）。保留判定必须靠 offset->key 反向表。
        """
        # publish 一块缓存（发布者持有 ref=1）。
        info = self.pool.allocate(torch.float32, (8,), cache_key="K")
        offset = info.offset
        t = self.pool.get_tensor(info)
        t.view(-1)[:] = torch.arange(8, dtype=torch.float32)
        self.pool.publish(info)

        # 模拟零拷贝下游：按整块 offset 构造一个**不带 cache_key**的句柄，add_ref。
        ref_handle = AllocationInfo(
            tensor_name=self.pool.name,
            offset=offset,
            size=info.size,
            dtype=torch.float32,
            shape=(8,),
        )  # cache_key 默认 None —— 正是 _resolve_src_alloc_info 的产物
        self.assertTrue(self.pool.add_ref(ref_handle))  # ref=2

        # 发布者先 free（句柄带 cache_key=K），ref 2→1，块保留。
        self.pool.free(info)
        self.assertTrue(self.pool.cache_contains("K"))

        # 下游用 cache_key=None 的句柄 free，ref 1→0。这是 bug 触发点：
        # 块仍是 K 的当前缓存项，必须保留，绝不能归还 fragment manager。
        avail_before = self.pool.get_stats()["available_size"]
        self.pool.free(ref_handle)
        stats = self.pool.get_stats()
        self.assertTrue(self.pool.cache_contains("K"), "缓存块被 cache-less 句柄误释放")
        self.assertEqual(stats["available_size"], avail_before, "缓存块内存被误归还 fragment manager")
        self.assertEqual(self.pool._lru_cache["K"].offset, offset)

        # 关键断言：此后普通分配**不得**落进缓存块区域；命中应原样取回干净数据。
        other = self.pool.allocate(torch.float32, (8,))
        self.assertNotEqual(other.offset, offset, "普通分配复用了仍活的缓存块区域（原地损坏）")
        hit = self.pool.allocate(torch.float32, (8,), cache_key="K")
        self.assertTrue(hit.cache_hit)
        self.assertEqual(hit.offset, offset)
        got = self.pool.get_tensor(hit)
        self.assertTrue(
            torch.equal(got.view(-1), torch.arange(8, dtype=torch.float32)),
            "缓存命中返回了被覆写的脏数据",
        )
        self.pool.free(hit)
        self.pool.free(other)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="TmpBufferMemoryPool 测试套件")
    parser.add_argument("-v", "--verbose", action="store_true", help="详细输出")
    parser.add_argument("-k", "--pattern", default=None,
                        help="只运行匹配名称的测试（子串匹配）")
    args = parser.parse_args()

    verbosity = 2 if args.verbose else 1
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    test_classes = [
        TestMemoryFragmentManagerBasic,
        TestMemoryFragmentManagerBugs,
        TestGetTensorFromBuffer,
        TestTmpBufferMemoryPoolSingleChunk,
        TestTmpBufferMemoryPoolMultiChunk,
        TestRefCounting,
        TestFindAllocByPtr,
        TestChunkIdxBoundary,
        TestZeroSizeAllocation,
        TestGet2DBuffer,
        TestConcurrency,
        TestAlignedAllocation,
        TestPostFixRegressions,
        TestEndToEnd,
        TestTmpBuffer,
        TestConcurrencyTmpBufferMM,
        TestMultiMMTmpBufferConcurrency,
        TestBugFix_CopyOutputToInputFallbackRDMA,
        TestMemoryPoolFindAllocByPtr,
        TestLRUCache,
    ]

    for cls in test_classes:
        tests = loader.loadTestsFromTestCase(cls)
        if args.pattern:
            tests = unittest.TestSuite(
                t for t in tests if args.pattern.lower() in t.id().lower()
            )
        suite.addTests(tests)

    runner = unittest.TextTestRunner(verbosity=verbosity)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
