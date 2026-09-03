"""
v2 专项测试：验证 TP / CP / PD 三种部署形态下 data_identity_groups 分组与
_groupwise_slot_copy 同进程跨卡直拷的正确性——全部用**真实 PagedMemory**
（非 mock），在真实 GPU 上断言字节级行为。

运行：
  python -m pytest omni_flow/data_flow/global_params_memory_pool/test_shard_modes.py -v

核心断言（对应用户关注点）：
  * TP（各卡不同 head）：各卡自成一组；同进程直拷绝不把别卡 head 的数据覆盖过来。
  * CP（各卡不同 page）：page_id→slot 账本天然区分，某 page 只在注册它的卡上命中。
  * PD（各卡相同 head、不同 device）：同一份逻辑数据的多卡副本，owner 卡的字节
    在组内拷到另一卡（同进程性能优化），两卡读到一致。
"""
import unittest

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
    """把某 slot 的整页 buffer 填成常量 value。"""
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


# ===========================================================================
# data_identity_groups 分组（只读 slice_names_list，device 用 GPU 避免 shm 权限）
# ===========================================================================
@unittest.skipUnless(torch.cuda.is_available(), "需要 GPU（构造真实 PagedMemory）")
class TestDataIdentityGroups(unittest.TestCase):
    def _ls_with(self, specs):
        """specs: list of slice_names_list；用 cuda:0 PagedMemory 构造。

        分组只依赖 slice_names_list（head 身份），与 device 无关；此处统一用
        cuda:0 仅为构造真实 PagedMemory（CPU shm 在本沙箱无写权限）。
        """
        pms = [
            _make_pm(f"grp{id(self)}_{i}", "cuda:0", snl)
            for i, snl in enumerate(specs)
        ]
        ls = LevelStorage("t", 4, 2, "cuda:0", "l1")
        for pm in pms:
            ls.add_paged_memory(pm)
        return ls

    def test_single_card(self):
        ls = self._ls_with([[["k", "v"]]])
        self.assertEqual(ls.data_identity_groups(), [[0]])

    def test_pd_same_head_grouped(self):
        # 两卡同 head（PD 副本）→ 同组
        ls = self._ls_with([[["k", "v"]], [["k", "v"]]])
        self.assertEqual(ls.data_identity_groups(), [[0, 1]])

    def test_tp_diff_head_separate(self):
        # 两卡不同 head（TP）→ 各自成组
        ls = self._ls_with([[["h0", "h1"]], [["h2", "h3"]]])
        self.assertEqual(ls.data_identity_groups(), [[0], [1]])

    def test_mixed_tp_pd(self):
        # head A、A、B → [[0,1],[2]]
        ls = self._ls_with([[["A"]], [["A"]], [["B"]]])
        self.assertEqual(ls.data_identity_groups(), [[0, 1], [2]])


# ===========================================================================
# _groupwise_slot_copy 字节级行为（需要 GPU）
# ===========================================================================
@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.device_count() >= 2,
                     "需要 >=2 张 GPU")
class TestGroupwiseSlotCopyMultiGPU(unittest.TestCase):

    def test_pd_mirror_owner_broadcasts(self):
        """PD：两卡同 head 不同 device。owner(cuda:0) 写 7.0，组内直拷到 cuda:1。"""
        pm0 = _make_pm("kv", "cuda:0", [["k", "v"]])
        pm1 = _make_pm("kv", "cuda:1", [["k", "v"]])
        sm, ls = _make_sm_with_storage("kv", [pm0, pm1])
        self.assertEqual(ls.data_identity_groups(), [[0, 1]])

        # owner cuda:0 的 slot1 填 7，cuda:1 的 slot1 是 0
        _fill_slot(pm0, 1, 7.0)
        _fill_slot(pm1, 1, 0.0)
        copy, cross = sm._groupwise_slot_copy(
            src_slot=1, dst_slot=1,
            source_indices={0}, target_indices={0, 1},
        )
        # 组内 owner→另一卡，跨 device 一次
        self.assertGreaterEqual(copy, 1)
        self.assertGreaterEqual(cross, 1)
        self.assertEqual(_read_slot(pm1, 1), 7.0)  # 被 owner 字节同步
        self.assertEqual(_read_slot(pm0, 1), 7.0)  # owner 自身不变

    def test_tp_no_cross_card_overwrite(self):
        """TP：两卡不同 head 不同 device。各卡自成一组，绝不互相覆盖。"""
        pm0 = _make_pm("kv", "cuda:0", [["h0", "h1"]])
        pm1 = _make_pm("kv", "cuda:1", [["h2", "h3"]])
        sm, ls = _make_sm_with_storage("kv", [pm0, pm1])
        self.assertEqual(ls.data_identity_groups(), [[0], [1]])

        _fill_slot(pm0, 1, 3.0)   # cuda:0 head0/1 数据
        _fill_slot(pm1, 1, 9.0)   # cuda:1 head2/3 数据（不同 head！）
        copy, cross = sm._groupwise_slot_copy(
            src_slot=1, dst_slot=1,
            source_indices={0, 1}, target_indices={0, 1},
        )
        # 各卡自成一组、src==dst 且 data_ptr 相同 → 零拷贝、零跨卡
        self.assertEqual(cross, 0)
        # 关键：cuda:1 的 head 数据没有被 cuda:0 覆盖
        self.assertEqual(_read_slot(pm0, 1), 3.0)
        self.assertEqual(_read_slot(pm1, 1), 9.0)

    def test_cow_groupwise_copy_pd(self):
        """COW 语义：release_slot 字节按组拷到 copy_slot（不同 slot，PD 多卡）。"""
        pm0 = _make_pm("kv", "cuda:0", [["k", "v"]])
        pm1 = _make_pm("kv", "cuda:1", [["k", "v"]])
        sm, ls = _make_sm_with_storage("kv", [pm0, pm1])

        # release_slot=2 owner=cuda:0 填 5；copy_slot=3 清 0
        _fill_slot(pm0, 2, 5.0)
        _fill_slot(pm1, 2, 0.0)
        _fill_slot(pm0, 3, 0.0)
        _fill_slot(pm1, 3, 0.0)
        sm._groupwise_slot_copy(
            src_slot=2, dst_slot=3,
            source_indices={0}, target_indices={0, 1},
        )
        # copy_slot(3) 两卡都拿到 owner 的 5
        self.assertEqual(_read_slot(pm0, 3), 5.0)
        self.assertEqual(_read_slot(pm1, 3), 5.0)

    def test_cow_tp_shards_copy_on_their_own_devices(self):
        """TP COW copies each shard locally, including non-default cuda:1."""
        pm0 = _make_pm("kv", "cuda:0", [["h0", "h1"]])
        pm1 = _make_pm("kv", "cuda:1", [["h2", "h3"]])
        sm, _ = _make_sm_with_storage("kv", [pm0, pm1])
        _fill_slot(pm0, 2, 3.0)
        _fill_slot(pm1, 2, 9.0)
        _fill_slot(pm0, 3, 0.0)
        _fill_slot(pm1, 3, 0.0)

        copy, cross = sm._groupwise_slot_copy(
            src_slot=2, dst_slot=3,
            source_indices={0, 1}, target_indices={0, 1},
        )

        self.assertGreaterEqual(copy, 2)
        self.assertEqual(cross, 0)
        self.assertEqual(_read_slot(pm0, 3), 3.0)
        self.assertEqual(_read_slot(pm1, 3), 9.0)


# ===========================================================================
# CP：不同卡不同 page，由 page_id→slot 账本承载（单 GPU 即可验证语义）
# ===========================================================================
@unittest.skipUnless(torch.cuda.is_available(), "需要 GPU")
class TestCPPageOwnership(unittest.TestCase):

    def test_cp_pages_registered_per_card(self):
        """CP 语义：各卡只 publish 自己那部分 page，命中各自账本，互不串。"""
        # 两卡同 head（便于聚焦 page 归属），但各注册不同 page_id
        pm0 = _make_pm("kv", "cuda:0", [["k", "v"]])
        ls0 = LevelStorage("kv0", 4, 2, "cuda:0", "l1")
        ls0.add_paged_memory(pm0)

        pm1 = _make_pm("kv", "cuda:1", [["k", "v"]]) \
            if torch.cuda.device_count() >= 2 else _make_pm("kv", "cuda:0", [["k", "v"]])
        ls1 = LevelStorage("kv1", 4, 2, pm1.device, "l1")
        ls1.add_paged_memory(pm1)

        # 卡0 负责偶数 page，卡1 负责奇数 page（CP 切分由调用方决定，账本只记事实）
        ls0.publish(slot_ids=[0], page_ids=[100])   # even
        ls1.publish(slot_ids=[0], page_ids=[101])   # odd

        # 各卡只在自己账本命中
        self.assertIn(100, ls0.page_id_to_slot)
        self.assertNotIn(101, ls0.page_id_to_slot)
        self.assertIn(101, ls1.page_id_to_slot)
        self.assertNotIn(100, ls1.page_id_to_slot)


if __name__ == "__main__":
    unittest.main()
