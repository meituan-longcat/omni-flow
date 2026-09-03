"""
test_groupwise_slot_copy_fence.py
==================================
回归测试：`SlotsManager._groupwise_slot_copy` 跨设备 peer copy 的 fence。

背景
----
PD (Prefill-Decode disaggregation) 双 GPU 下,`_groupwise_slot_copy` 的
跨设备 peer copy 是异步入队到目标设备的 copy engine 的。跨进程 reader
(sglang worker) 通过 CUDA IPC 共享同一物理 buffer,IPC 只共享内存,不传递
CUDA stream 顺序依赖。若 MM 进程在拷贝完成前 `match_or_alloc` 返回、ZMQ
reply 发出,reader 抢跑就会读到部分写入的 KV → 输出 token 错乱 → decode
落入退化循环。

日志现象参考:两 session 并发 round-1 recompute_frame 时,
`[COW][kv_cache] cross_dev=27` 后立即出现 prefill 输出 token 与单 session
情况下不同,decode 4-token 循环。见 BUG_PD_CROSS_DEV_OWNER_FIX.md /
PD_DUAL_GPU_KV_HANDOFF_ANALYSIS.md。

修复
----
`_groupwise_slot_copy` 内:
  1. 跨设备 copy 入队到 **目标设备的专用 copy stream**(而非源 upload_stream)。
  2. source-ready event 把目标 copy stream 排在源侧当前写之后。
  3. 主循环后同步 request-local copy stream，host-block 直到本次 copy 完成
     (不 drain 目标设备上的推理 stream)。
  4. 保留源侧 `_upload_stream.synchronize()`。

测试策略
--------
* Section 1 (无 GPU 也能跑)  —— mock `torch.cuda.Event` / `torch.cuda.Stream`,
  只断言正确的 stream context / event 生命周期(record 与 synchronize
  对齐,且 event.synchronize 在函数返回前完成)。
* Section 2 (需 >=2 GPU)     —— 真实 PagedMemory,跨设备 copy 后立即读,
  内容必须与 owner 端相同。
* Section 3 (需 >=2 GPU)     —— 并发压力:两个线程各自反复调
  `_groupwise_slot_copy` 到不同 dst_slot,断言两条链的 dst 内容都是各自
  owner 的字节(regression against the fence race)。

运行:
  python -m pytest omni_flow/data_flow/global_params_memory_pool/test_groupwise_slot_copy_fence.py -v
"""
from __future__ import annotations

import threading
import unittest
from unittest import mock

import torch

from omni_flow.data_flow.global_params_memory_pool.layout_meta import LayoutMeta
from omni_flow.data_flow.global_params_memory_pool.paged_memory import PagedMemory
from omni_flow.data_flow.global_params_memory_pool.slots_manager import (
    _CudaCopyFence,
    LevelStorage,
    SlotsManager,
)


# ---------------------------------------------------------------------------
# 复用 test_shard_modes.py 的构造辅助(风格一致)
# ---------------------------------------------------------------------------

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


def _make_sm_with_storage(name, paged_memories, page_count=4, page_size=2):
    sm = SlotsManager(name, "l1", register_interval=0)
    ls = LevelStorage(name, page_count, page_size, paged_memories[0].device, "l1")
    for pm in paged_memories:
        ls.add_paged_memory(pm)
    sm.storages.append(ls)
    return sm, ls


def _fill_slot(pm, slot_id, value):
    for _, tlist in PagedMemory.gen_page_memory_map([pm], [slot_id]).items():
        for t in tlist:
            t.fill_(value)


def _read_slot_all(pm, slot_id):
    """返回该 slot 内所有 element(展平后)的浮点值列表 —— 用于断言"整页"字节。"""
    m = PagedMemory.gen_page_memory_map([pm], [slot_id])
    out = []
    for _, tlist in m.items():
        for t in tlist:
            out.extend(t.flatten().tolist())
    return out


# ===========================================================================
# Section 1: fence 生命周期 (无 GPU 也能跑,使用 mock)
# ===========================================================================
#
# 我们不真的做 CUDA 操作 —— 通过 mock `torch.cuda.Event`,验证:
#   (a) 跨设备 copy 有专用目标设备 copy_stream (`torch.cuda.Stream` 被创建过);
#   (b) 每次跨设备 copy 后有 `event.record(copy_stream)`;
#   (c) `_groupwise_slot_copy` 返回前每个 event 都被 `synchronize()` 过。
#
# 由于我们只 mock `torch.cuda.Event`,同一 process 里其它 CUDA 交互(fill、
# copy_)仍需要真实 GPU。因此这个测试段也仍要 `torch.cuda.is_available()`。
# 目的是即使只有单卡 CI 也能覆盖 fence 逻辑 —— 用 same-device 组合(不会走
# cross-dev 分支)+ 单独 unit-level 断言。
#
# ===========================================================================


@unittest.skipUnless(torch.cuda.is_available(), "需要 CUDA(mock 不覆盖 tensor.copy_)")
class TestGroupwiseFenceLifecycle(unittest.TestCase):

    def test_same_device_orders_source_and_fences_private_copy_stream(self):
        """同设备也使用 private stream，必须等待 source-ready 并同步返回。"""
        pm = _make_pm("kv", "cuda:0", [["k", "v"]])
        sm, _ = _make_sm_with_storage("kv", [pm])

        synchronized = []
        original_synchronize = _CudaCopyFence.synchronize

        def synchronize_spy(fence):
            synchronized.append(set(fence.streams))
            return original_synchronize(fence)

        with mock.patch("torch.cuda.Event",
                        wraps=torch.cuda.Event) as m_event, \
             mock.patch.object(
                 _CudaCopyFence, "synchronize", synchronize_spy):
            copy, cross = sm._groupwise_slot_copy(src_slot=1, dst_slot=2,
                                                  source_indices={0},
                                                  target_indices={0})
        self.assertEqual(cross, 0, "单卡不应有 cross_dev")
        self.assertGreaterEqual(
            m_event.call_count, 1,
            "private copy stream 必须用 source-ready event 等待源侧写入",
        )
        self.assertEqual(synchronized, [{0}])

    @unittest.skipUnless(torch.cuda.device_count() >= 2, "需要 >=2 GPU")
    def test_cross_device_event_recorded_and_synchronized(self):
        """跨设备 copy 必须 record event,并且返回前 synchronize 被调用相同次数。"""
        pm0 = _make_pm("kv", "cuda:0", [["k", "v"]])
        pm1 = _make_pm("kv", "cuda:1", [["k", "v"]])
        sm, _ = _make_sm_with_storage("kv", [pm0, pm1])

        recorded = []
        synchronized = []

        real_event = torch.cuda.Event

        class _SpyEvent(real_event):
            def record(self, stream=None):
                recorded.append(id(self))
                return super().record(stream)

        original_synchronize = _CudaCopyFence.synchronize

        def synchronize_spy(fence):
            synchronized.append(set(fence.streams))
            return original_synchronize(fence)

        with mock.patch("torch.cuda.Event", _SpyEvent), \
             mock.patch.object(
                 _CudaCopyFence, "synchronize", synchronize_spy):
            copy, cross = sm._groupwise_slot_copy(src_slot=1, dst_slot=1,
                                                  source_indices={0},
                                                  target_indices={0, 1})

        self.assertGreaterEqual(cross, 1, "PD 双卡 owner 广播应至少 1 次跨设备")
        self.assertGreaterEqual(len(recorded), 1)
        self.assertEqual(
            synchronized, [{1}],
            "返回前必须同步目标 cuda:1 上的 request-local copy stream",
        )

    @unittest.skipUnless(torch.cuda.device_count() >= 2, "需要 >=2 GPU")
    def test_cross_device_uses_per_dst_dev_stream(self):
        """每个目标设备的 copy 应入队到 **该设备**上的专用 stream,而不是
        `_upload_stream`(源侧 stream)。"""
        pm0 = _make_pm("kv", "cuda:0", [["k", "v"]])
        pm1 = _make_pm("kv", "cuda:1", [["k", "v"]])
        sm, _ = _make_sm_with_storage("kv", [pm0, pm1])

        created_streams = []
        real_stream = torch.cuda.Stream

        def _spy_stream(*args, **kwargs):
            s = real_stream(*args, **kwargs)
            created_streams.append(s)
            return s

        # `_upload_stream` 已在 SlotsManager 构造时创建,此处 mock 只拦截
        # `_groupwise_slot_copy` 内为目标设备新建的 stream。
        with mock.patch("torch.cuda.Stream", side_effect=_spy_stream):
            sm._groupwise_slot_copy(
                src_slot=1, dst_slot=1,
                source_indices={0}, target_indices={0, 1},
            )

        # 至少一条 stream 是在 cuda:1(dst)上创建的
        dst_dev_streams = [s for s in created_streams
                           if getattr(s, "device", None) is not None
                           and s.device.index == 1]
        self.assertGreaterEqual(
            len(dst_dev_streams), 1,
            "跨设备 copy 必须在目标设备(cuda:1)上创建专用 copy stream,"
            f"实际创建的 stream: {[s.device for s in created_streams]}",
        )


# ===========================================================================
# Section 2: 跨设备 copy 完成后立即读的字节正确性(需 >=2 GPU)
# ===========================================================================


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.device_count() >= 2,
                     "需要 >=2 GPU")
class TestCrossDeviceCopyByteVisibility(unittest.TestCase):

    def test_dst_visible_immediately_after_return(self):
        """`_groupwise_slot_copy` 返回后,同一进程从目标设备读 dst slot
        应立刻看到 owner 的字节 —— 即 fence 生效,不留任何在途 peer copy。"""
        pm0 = _make_pm("kv", "cuda:0", [["k", "v"]])
        pm1 = _make_pm("kv", "cuda:1", [["k", "v"]])
        sm, _ = _make_sm_with_storage("kv", [pm0, pm1])

        # owner=cuda:0, slot2 填 42.0;目标 slot3 两卡全 0
        _fill_slot(pm0, 2, 42.0)
        _fill_slot(pm1, 2, 0.0)
        _fill_slot(pm0, 3, 0.0)
        _fill_slot(pm1, 3, 0.0)

        copy, cross = sm._groupwise_slot_copy(src_slot=2, dst_slot=3,
                                              source_indices={0},
                                              target_indices={0, 1})
        self.assertGreaterEqual(cross, 1)

        # 立刻(不额外 synchronize)读 cuda:1 目标 slot ——
        # 由 fence 保证 host 已 block 到 copy engine 完成。
        vals_dev1 = _read_slot_all(pm1, 3)
        self.assertTrue(
            all(v == 42.0 for v in vals_dev1),
            f"cuda:1 dst slot 应立即可见 owner 字节 42.0,实际前 8 个: {vals_dev1[:8]}",
        )

    def test_prefix_sync_in_place_cross_device(self):
        """`src_slot==dst_slot` (PREFIX-SYNC 场景):owner 字节应镜像到
        同组其它卡的同 slot。"""
        pm0 = _make_pm("kv", "cuda:0", [["k", "v"]])
        pm1 = _make_pm("kv", "cuda:1", [["k", "v"]])
        sm, _ = _make_sm_with_storage("kv", [pm0, pm1])

        _fill_slot(pm0, 1, 7.0)
        _fill_slot(pm1, 1, 0.0)

        copy, cross = sm._groupwise_slot_copy(src_slot=1, dst_slot=1,
                                              source_indices={0},
                                              target_indices={0, 1})
        self.assertGreaterEqual(cross, 1)
        vals = _read_slot_all(pm1, 1)
        self.assertTrue(
            all(v == 7.0 for v in vals),
            f"PREFIX-SYNC 后 cuda:1 slot1 应等于 owner 7.0,实际前 8 个: {vals[:8]}",
        )


# ===========================================================================
# Section 3: 并发压力(需 >=2 GPU) —— 直接对回归目标 bug 造现场
# ===========================================================================


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.device_count() >= 2,
                     "需要 >=2 GPU")
class TestConcurrentCrossDeviceCopyNoRace(unittest.TestCase):
    """两 session 并发下的原始 bug 现场:两个线程各自调
    `_groupwise_slot_copy`,如果 fence 缺失,某个线程的 dst 可能会读到
    另一个线程 owner 的字节(或部分旧值)。加了 event.synchronize 后
    结果必须稳定。"""

    def test_two_threads_no_data_mixing(self):
        pm0 = _make_pm("kv", "cuda:0", [["k", "v"]], page_count=8)
        pm1 = _make_pm("kv", "cuda:1", [["k", "v"]], page_count=8)
        sm, _ = _make_sm_with_storage("kv", [pm0, pm1], page_count=8)

        errors = []
        iters = 32

        def _worker(src_slot: int, dst_slot: int, value: float, label: str):
            try:
                for _ in range(iters):
                    # 每轮:owner=cuda:0 写标记值,copy 后立即读 cuda:1 目标
                    _fill_slot(pm0, src_slot, value)
                    # 目标 slot 上一轮的残留值提前清成"哨兵"(-1)
                    _fill_slot(pm0, dst_slot, -1.0)
                    _fill_slot(pm1, dst_slot, -1.0)

                    sm._groupwise_slot_copy(src_slot=src_slot,
                                            dst_slot=dst_slot,
                                            source_indices={0},
                                            target_indices={0, 1})
                    vals = _read_slot_all(pm1, dst_slot)
                    if not all(v == value for v in vals):
                        errors.append(
                            (label, value, vals[:8])
                        )
                        return
            except Exception as e:  # noqa: BLE001
                errors.append((label, "exception", repr(e)))

        t1 = threading.Thread(
            target=_worker, args=(1, 3, 11.0, "T1"), name="race-T1")
        t2 = threading.Thread(
            target=_worker, args=(2, 4, 22.0, "T2"), name="race-T2")
        t1.start(); t2.start()
        t1.join(timeout=60); t2.join(timeout=60)

        self.assertFalse(
            errors,
            f"并发 _groupwise_slot_copy 出现数据错乱/异常(fence 未生效?):"
            f" {errors[:4]}",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
