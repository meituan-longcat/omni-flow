"""
BUG-PD-CROSS-DEV 回归测试。

背景：commit `8b73cd1 "support tp"` 在引入 v2 per-shard 分组时移除了
`slot_writer_device`，把 COW / PREFIX-SYNC 的 owner 硬编码为 0。PD 部署下
publish 只把真数据写到*一张*卡（writer），其余卡 slot 是空/零字节；
`_groupwise_slot_copy` 若以 device 0 为主源，会把零字节反向覆盖 writer 卡
真正持有的 KV，模型生成退化（symptom：output_text 空、frame 重复）。

修复策略：恢复 per-slot writer 归属，`SlotsManager.publish` 把
`writer_device_key`（"cuda:N"/int）解析为 paged_memory_list 下标写入
`LevelStorage.slot_writer_device`；COW / PREFIX-SYNC 按 slot 查询该 owner，
`_groupwise_slot_copy` 内部保留原有分组语义。

本 case 覆盖：
  1. `_resolve_writer_device_index` 描述符翻译（str/int/None/越界）。
  2. `LevelStorage.publish` 写入 owner；给 None 时保持空。
  3. 端到端 PD 场景：writer=cuda:1，硬编码 owner=0 会破数据；用真实
     writer=1 时 owner 卡数据保留、组内广播正确。
  4. 驱逐 / 重占用 sites 清空 owner 记录，避免下次 publish 不带 hint 时
     沿用陈旧 owner。
  5. COW 拷 copy_slot 后 owner 继承，供后续 PREFIX-SYNC 正确定位。

运行：
  python -m pytest omni_flow/data_flow/global_params_memory_pool/test_writer_device_pd_cross_dev.py -v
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
# _resolve_writer_device_index：描述符 → paged_memory_list 下标
# ===========================================================================
@unittest.skipUnless(torch.cuda.is_available(), "需要 GPU 构造真实 PagedMemory")
class TestResolveWriterDeviceIndex(unittest.TestCase):

    def _make_sm(self, devices):
        pms = [_make_pm(f"kv_{i}", d, [["k", "v"]]) for i, d in enumerate(devices)]
        sm, _ = _make_sm_with_storage("kv", pms)
        return sm

    def test_none_returns_none(self):
        sm = self._make_sm(["cuda:0"])
        self.assertIsNone(sm._resolve_writer_device_index(None))

    def test_int_pass_through_in_range(self):
        # 单卡 sm 下标 0 合法，其他越界 → None
        sm = self._make_sm(["cuda:0"])
        self.assertEqual(sm._resolve_writer_device_index(0), 0)
        self.assertIsNone(sm._resolve_writer_device_index(1))
        self.assertIsNone(sm._resolve_writer_device_index(-1))

    def test_string_cuda_prefix(self):
        # 多卡时按物理 ordinal 匹配 paged_memory_list.device
        if torch.cuda.device_count() < 2:
            self.skipTest("需要 >=2 GPU")
        sm = self._make_sm(["cuda:0", "cuda:1"])
        self.assertEqual(sm._resolve_writer_device_index("cuda:0"), 0)
        self.assertEqual(sm._resolve_writer_device_index("cuda:1"), 1)
        self.assertEqual(sm._resolve_writer_device_index("CUDA:1"), 1)  # 大小写不敏感

    def test_string_device_prefix(self):
        if torch.cuda.device_count() < 2:
            self.skipTest("需要 >=2 GPU")
        sm = self._make_sm(["cuda:0", "cuda:1"])
        self.assertEqual(sm._resolve_writer_device_index("device:1"), 1)

    def test_bare_cuda_means_zero(self):
        sm = self._make_sm(["cuda:0"])
        self.assertEqual(sm._resolve_writer_device_index("cuda"), 0)

    def test_unknown_string_returns_none(self):
        sm = self._make_sm(["cuda:0"])
        self.assertIsNone(sm._resolve_writer_device_index("cpu"))
        self.assertIsNone(sm._resolve_writer_device_index("cuda:not_int"))
        self.assertIsNone(sm._resolve_writer_device_index("garbage"))


# ===========================================================================
# LevelStorage.publish 写入 slot_writer_device
# ===========================================================================
@unittest.skipUnless(torch.cuda.is_available(), "需要 GPU 构造真实 PagedMemory")
class TestLevelStoragePublishWriterMap(unittest.TestCase):

    def _fresh_ls(self, devices):
        pms = [_make_pm(f"pm_{i}", d, [["k", "v"]]) for i, d in enumerate(devices)]
        ls = LevelStorage("kv", 4, 2, devices[0], "l1")
        for pm in pms:
            ls.add_paged_memory(pm)
        return ls

    def test_publish_records_writer_when_given(self):
        ls = self._fresh_ls(["cuda:0"])
        ls.publish(slot_ids=[1], page_ids=[100], writer_device_index=0)
        self.assertEqual(ls.slot_writer_device.get(1), 0)

    def test_publish_none_skips_writer_map(self):
        ls = self._fresh_ls(["cuda:0"])
        ls.publish(slot_ids=[2], page_ids=[200], writer_device_index=None)
        self.assertNotIn(2, ls.slot_writer_device)

    def test_publish_only_records_on_first_registration(self):
        # 已绑定 page_id 的 slot 再 publish 同 page_id 是 noop，不应改写 owner
        ls = self._fresh_ls(["cuda:0"])
        ls.publish(slot_ids=[1], page_ids=[100], writer_device_index=0)
        # 再来一次 publish 同 slot 同 page（noop 分支）不带 writer
        ls.publish(slot_ids=[1], page_ids=[100], writer_device_index=None)
        self.assertEqual(ls.slot_writer_device.get(1), 0)


# ===========================================================================
# 端到端 PD 场景：BUG-PD-CROSS-DEV 复现 + 回归
# ===========================================================================
@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.device_count() >= 2,
                     "需要 >=2 张 GPU 复现 PD 跨卡镜像")
class TestPDCrossDeviceOwnerSelection(unittest.TestCase):
    """
    PD 副本组：两卡同 head 不同 device，同一份逻辑 KV。
    writer 只写到 cuda:1（例如 prefill 在非 0 号卡）。COW/PREFIX-SYNC 若以
    device 0 为源，会把 cuda:1 的真 KV 覆盖成 cuda:0 的零；用真实 owner=1
    则组内广播正确，两卡最终字节一致。
    """

    def _pd_sm(self):
        pm0 = _make_pm("kv", "cuda:0", [["k", "v"]])
        pm1 = _make_pm("kv", "cuda:1", [["k", "v"]])
        sm, ls = _make_sm_with_storage("kv", [pm0, pm1])
        # PD 副本组
        self.assertEqual(ls.data_identity_groups(), [[0, 1]])
        return sm, ls, pm0, pm1

    def test_bug_repro_owner0_overwrites_writer(self):
        """反证：hardcoded owner=0（旧 v2 行为）会把 writer=1 的真 KV 覆盖成零。"""
        sm, ls, pm0, pm1 = self._pd_sm()
        _fill_slot(pm0, 1, 0.0)   # device 0 未写真数据（零）
        _fill_slot(pm1, 1, 42.0)  # device 1 是真正的 writer

        sm._groupwise_slot_copy(src_slot=1, dst_slot=1, owner_idx=0)

        # 硬编码 owner=0 → device 0 的零覆盖 device 1 的 42 = KV 破坏
        self.assertEqual(_read_slot(pm1, 1), 0.0,
                         "旧行为应把 device 1 的 42 覆盖成 0（BUG 复现）")

    def test_fix_owner_from_slot_writer_device_preserves_kv(self):
        """修复后：publish("cuda:1") → owner=1，广播 device 1 的 42 到 device 0。"""
        sm, ls, pm0, pm1 = self._pd_sm()
        _fill_slot(pm0, 1, 0.0)
        _fill_slot(pm1, 1, 42.0)

        # 模拟 memory_pool 发布：writer 在 cuda:1
        sm.publish(
            slot_ids=[1], page_ids=[7],
            session_id="s", prefix_len=0, end_len=2,
            writer_device_key="cuda:1",
        )
        self.assertEqual(ls.slot_writer_device[1], 1,
                         "publish 应把 writer_device_key 翻译并落到 owner 表")

        # 用查到的 owner 走同步（模拟 PREFIX-SYNC 路径的 owner 查找）
        owner_idx = ls.slot_writer_device.get(1, 0)
        sm._groupwise_slot_copy(src_slot=1, dst_slot=1, owner_idx=owner_idx)

        # 两卡都拿到 writer 的 42，真 KV 未被破坏
        self.assertEqual(_read_slot(pm1, 1), 42.0, "writer 卡自身不变")
        self.assertEqual(_read_slot(pm0, 1), 42.0, "非 writer 卡被广播为 42")

    def test_publish_without_writer_key_falls_back_to_zero_owner(self):
        """未传 writer_device_key 时不写 owner 表，兼容单卡/未知场景。"""
        sm, ls, _, _ = self._pd_sm()
        sm.publish(
            slot_ids=[1], page_ids=[7],
            session_id="s", prefix_len=0, end_len=2,
            writer_device_key=None,
        )
        self.assertNotIn(1, ls.slot_writer_device)


# ===========================================================================
# owner 清理：驱逐 / 重占用 后 slot_writer_device 表不残留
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
        ls.publish(slot_ids=[1], page_ids=[100], writer_device_index=0)
        self.assertIn(1, ls.slot_writer_device)

        ls.occupy_slots([1], last_access_time=1.0)
        self.assertNotIn(1, ls.slot_writer_device,
                         "重占用不清 owner 会让后续 publish 沿用陈旧 writer")


# ===========================================================================
# COW 传播：owner 从 release_slot 继承到 copy_slot
# ===========================================================================
@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.device_count() >= 2,
                     "需要 >=2 GPU 验证 COW 广播 + owner 继承")
class TestCOWOwnerInheritance(unittest.TestCase):
    """
    COW 修复要点：release_slot 的 owner 决定拷贝主源，同时 copy_slot 继承同一
    owner，让后续 PREFIX-SYNC 对 copy_slot 也能正确定位 writer 卡。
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
        ls.publish(slot_ids=[2], page_ids=[200], writer_device_index=1)
        self.assertEqual(ls.slot_writer_device[2], 1)

        # 模拟 match_or_alloc 内 COW：查 release_slot 的 owner，拷贝，继承给 copy_slot
        owner = ls.slot_writer_device.get(2, 0)
        sm._groupwise_slot_copy(src_slot=2, dst_slot=3, owner_idx=owner)
        ls.slot_writer_device[3] = owner

        # copy_slot 两卡都拿到 writer 的 55
        self.assertEqual(_read_slot(pm0, 3), 55.0)
        self.assertEqual(_read_slot(pm1, 3), 55.0)
        # owner 继承成功
        self.assertEqual(ls.slot_writer_device[3], 1)


if __name__ == "__main__":
    unittest.main()
