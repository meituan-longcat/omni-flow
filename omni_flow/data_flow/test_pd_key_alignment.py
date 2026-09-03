"""
test_pd_key_alignment.py
========================
回归测试：跨机 P/D batch_copy 的 sender ↔ receiver key 对齐。

修过的两个相关 bug：

  Bug A — sender 端 sub_slice_tuple 嵌套错误（memory_manager.py:_global_params_search_and_copy）
    现象：
      kv_cache 的 LayoutMeta.slice_names_list = [['0']] 被
      ``_slice_tuple_for_transfer`` 转成 2-层 tuple ``(('0',),)``；
      但 sender 本地 ``tensor_map`` 是 ``gen_page_memory_map(slice_names_list=None)``
      产出的，slice key 永远是 1-层 ``('__OMNI_FLOW_FULL__',)``。
      sender 的 ``tensor_map.get((combine, slot, sub_slice_tuple))`` 永远 miss，
      data_ptr 字典留空 → receiver 端 batch_copy assert ``available=[]`` 后
      整个 P/D 链路死掉。
    修：sender 强制用 ``(PAGE_MEMORY_DEFAULT_KEY,)`` 作 sub_slice_tuple，
       与本地 tensor_map 的 slice key 严格对齐。

  Bug B — receiver 端 search_for_transfer 错用 sub_names_list（slots_manager.py）
    现象：
      sender 把跨多个 LayoutMeta 的 sub_names 行 union 成
      ``(('history_input_embs',), ('history_input_ids',), ('history_input_hash_ids',))``。
      receiver 的旧实现把它直接当 ``sub_names_list`` 喂给
      ``PagedMemory.gen_page_memory_map``——但 ``gen_page_memory_map`` 内部
      会做 ``get_cartesian_product``，于是这 3 行被错合成一个 3-tuple
      ``('history_input_embs', 'history_input_ids', 'history_input_hash_ids')``，
      没有任何 PagedMemory 的 sub_name_tensor_map 用 3-tuple 作 key，
      整页返空 → batch_copy ``available=[]``。
    修：receiver 改成 ``gen_page_memory_map(sub_names_list=None)``，
       让每个 PagedMemory 用自身注册时的笛卡尔积 key（如
       ``('history_input_embs',)`` 单 sub_name 1-tuple，或
       ``('kv_buffer', '0')`` 多维 2-tuple）。

测试策略
--------
不依赖 Redis / mooncake / Ray。通过：
  1. 直接构造 ``LayoutMeta`` + ``PagedMemory`` + ``LevelStorage``（CPU buffer，
     走 ``torch.from_file`` 的 /dev/shm 路径）。
  2. 把 PagedMemory 注册进 storage、再注册进 SlotsManager、
     调 ``LevelStorage.publish`` 让 page_id_to_slot 写入。
  3. 调 ``SlotsManager.search_for_transfer``，断言返回的 ``ret_tensor_map``
     里每个 page_id 都覆盖了 publisher 期望的 key 集合，且 slice key 是
     ``(PAGE_MEMORY_DEFAULT_KEY,)``。

运行
----
  cd omni-flow2
  python -m pytest omni_flow/data_flow/test_pd_key_alignment.py -v
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
import uuid
from typing import List, Tuple

# 运行时把 OMNI_FLOW_SHM_PREFIX 指到一个进程独占的 tmp 目录，避免污染
# /dev/shm 也避免和生产 / 其它测试用例冲突。
_TEST_SHM_DIR = os.path.join(tempfile.gettempdir(), f"omni_flow_test_pd_keys_{os.getpid()}")
os.makedirs(_TEST_SHM_DIR, exist_ok=True)
os.environ.setdefault("OMNI_FLOW_SHM_PREFIX", _TEST_SHM_DIR)


try:
    import torch
    from omni_flow.data_flow import ipc_meta as _ipc_meta
    # This file may run after another test has already imported ipc_meta, in
    # which case the module-level prefix no longer observes setdefault above.
    _ipc_meta._SHM_PREFIX = _TEST_SHM_DIR
    from omni_flow.data_flow.global_params_memory_pool.layout_meta import LayoutMeta
    from omni_flow.data_flow.global_params_memory_pool.paged_memory import (
        PagedMemory,
        PAGE_MEMORY_DEFAULT_KEY,
        get_cartesian_product,
    )
    from omni_flow.data_flow.global_params_memory_pool.slots_manager import (
        LevelStorage,
        SlotsManager,
    )
    from omni_flow.data_flow.memory_manager import (
        _encode_data_ptr_key,
        _decode_data_ptr_key,
    )
    _IMPORT_OK = True
    _IMPORT_ERR = ""
except Exception as _e:
    _IMPORT_OK = False
    _IMPORT_ERR = repr(_e)


def _skip_if_no_import(cls):
    if not _IMPORT_OK:
        return unittest.skip(f"import failed: {_IMPORT_ERR}")(cls)
    return cls


# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------

def _make_layout(
    sub_names_list: List[List[str]],
    slice_names_list: List[List[str]],
    page_size: int = 4,
    post_shape: Tuple[int, ...] = (8,),
    dtype: str = "float16",
) -> "LayoutMeta":
    """构造一个最小可用 LayoutMeta —— page_size 与 post_shape 都很小，
    避免 /dev/shm 占用过大。"""
    return LayoutMeta(
        sub_names_list=sub_names_list,
        page_size=page_size,
        mid_shape=(),
        slice_names_list=slice_names_list,
        post_shape=post_shape,
        dtype=dtype,
        first_n_token_for_dummy_output=0,
        sliding_window_size=0,
    )


def _make_paged_memory(
    name: str,
    layout_meta: "LayoutMeta",
    page_count: int = 4,
) -> "PagedMemory":
    """构造一个 CPU PagedMemory（使用 /dev/shm 共享文件）。"""
    return PagedMemory(
        name=name,
        page_count=page_count,
        layout_meta=layout_meta,
        storage_level="l1",
        device="cpu",
    )


def _make_storage_with_pm(
    name: str,
    paged_memories: List["PagedMemory"],
    page_count: int = 4,
    page_size: int = 4,
) -> "LevelStorage":
    storage = LevelStorage(
        name=name,
        page_count=page_count,
        page_size=page_size,
        device="cpu",
        storage_level="l1",
        tinylfu_width=64,
        tinylfu_decay=10,
    )
    for pm in paged_memories:
        storage.add_paged_memory(pm)
    return storage


def _make_slots_manager(name: str, storage: "LevelStorage") -> "SlotsManager":
    sm = SlotsManager(name=name, storage_level="l1", register_interval=0.0)
    sm.storages.append(storage)
    return sm


def _seed_page(storage: "LevelStorage", page_id: int, slot_id: int) -> None:
    """Publish a fully resident page through the production ledger path."""
    try:
        storage.free_slots.discard(slot_id)
    except AttributeError:
        try:
            storage.free_slots.remove(slot_id)
        except (ValueError, KeyError):
            pass
    storage.publish([slot_id], [page_id])


# ===========================================================================
# Tests
# ===========================================================================


@_skip_if_no_import
class TestSearchForTransferMultiPagedMemory(unittest.TestCase):
    """SlotsManager.search_for_transfer 修复回归（Bug B）。

    场景模拟生产 history_info：3 个独立 PagedMemory，每个 sub_names_list 是单
    sub_name 单元素列表（[['history_input_embs']] 等），sub_name_tensor_map
    的 key 是单元组 ``('history_input_embs',)`` / ``('history_input_ids',)``
    / ``('history_input_hash_ids',)``。

    sender 把跨 LayoutMeta 的 sub_names 行 union 成
    ``(('history_input_embs',), ('history_input_ids',), ('history_input_hash_ids',))``。
    旧实现把这个直接当 sub_names_list 给 gen_page_memory_map → 错笛卡尔
    积成 3-tuple，命中 0；新实现 sub_names_list=None，每个 PagedMemory
    用自身组合，命中正确。
    """

    def setUp(self):
        # 3 个 PagedMemory，每个一个独立 sub_name
        self.lm_embs = _make_layout(
            [["history_input_embs"]], [[PAGE_MEMORY_DEFAULT_KEY]],
        )
        self.lm_ids = _make_layout(
            [["history_input_ids"]], [[PAGE_MEMORY_DEFAULT_KEY]],
        )
        self.lm_hash = _make_layout(
            [["history_input_hash_ids"]], [[PAGE_MEMORY_DEFAULT_KEY]],
        )
        self.pm_embs = _make_paged_memory("hist_embs_test", self.lm_embs)
        self.pm_ids = _make_paged_memory("hist_ids_test", self.lm_ids)
        self.pm_hash = _make_paged_memory("hist_hash_test", self.lm_hash)
        self.storage = _make_storage_with_pm(
            "hist_storage_test",
            [self.pm_embs, self.pm_ids, self.pm_hash],
        )
        self.sm = _make_slots_manager("hist_sm_test", self.storage)
        # publish 1 个 page 到 slot 0
        self.page_id = 12345
        _seed_page(self.storage, self.page_id, 0)

    def test_returns_tensor_for_each_sub_name(self):
        """publisher 端 union 出的 sub_names_tuple 经过修复后的 search_for_transfer
        应当为每个 sub_name 返回对应的 tensor。"""
        sub_names_tuple = (
            ("history_input_embs",),
            ("history_input_ids",),
            ("history_input_hash_ids",),
        )
        sub_slice_tuple = (PAGE_MEMORY_DEFAULT_KEY,)
        search_info = {
            self.page_id: {
                "sub_names_tuple": sub_names_tuple,
                "sub_slice_tuple": sub_slice_tuple,
            }
        }
        ret_tensor_map, _, _ = self.sm.search_for_transfer(search_info)
        # 关键回归：page_id 必须出现在结果里（旧实现下空 dict）
        self.assertIn(self.page_id, ret_tensor_map)
        page_keys = set(ret_tensor_map[self.page_id].keys())
        # 每个 sub_name 的 (sub_tuple, slice_tuple, rank) key 都应当 hit。
        # 单 PagedMemory 场景 rank 恒为 0(TP=1 语义);TP-fix 后 key 增加了 rank 维度
        # 以兼容 TP>=2 —— 见 TestSearchForTransferTPMultiReplica 的多 rank case。
        expected_keys = {
            (("history_input_embs",), (PAGE_MEMORY_DEFAULT_KEY,), 0),
            (("history_input_ids",), (PAGE_MEMORY_DEFAULT_KEY,), 0),
            (("history_input_hash_ids",), (PAGE_MEMORY_DEFAULT_KEY,), 0),
        }
        self.assertEqual(page_keys, expected_keys)
        for k, t in ret_tensor_map[self.page_id].items():
            self.assertIsInstance(t, torch.Tensor)

    def test_search_info_with_list_form_normalizes(self):
        """JSON 序列化把 tuple 退化成 list；search_info 走过来可能是 list 形式，
        ``_normalize_seq_to_tuple`` 应能归一化。"""
        sub_names_tuple = [
            ["history_input_embs"],
            ["history_input_ids"],
            ["history_input_hash_ids"],
        ]
        sub_slice_tuple = [PAGE_MEMORY_DEFAULT_KEY]
        search_info = {
            self.page_id: {
                "sub_names_tuple": sub_names_tuple,
                "sub_slice_tuple": sub_slice_tuple,
            }
        }
        ret_tensor_map, _, _ = self.sm.search_for_transfer(search_info)
        self.assertIn(self.page_id, ret_tensor_map)
        # 归一化后 key 仍是 (tuple, tuple, rank_int) 3 元组
        for key in ret_tensor_map[self.page_id].keys():
            self.assertEqual(len(key), 3)
            key_sub, key_slice, key_rank = key
            self.assertIsInstance(key_sub, tuple)
            self.assertIsInstance(key_slice, tuple)
            self.assertIsInstance(key_rank, int)


@_skip_if_no_import
class TestSearchForTransferMultiDimSubNames(unittest.TestCase):
    """SlotsManager.search_for_transfer 多 dim sub_names 场景（kv_cache 风格）。

    模拟单个 PagedMemory 用 ``[['kv_buffer'], ['0']]`` 这种二维 sub_names_list
    注册（生产 kv_cache 每层 PagedMemory 就是这种形态）；其
    sub_name_tensor_map 的 key 是 2-tuple ``('kv_buffer', '0')``。

    Bug B 修复后，``search_for_transfer`` 走 ``sub_names_list=None`` 路径，每个
    PagedMemory 用自身的 ``sub_name_combinations``，多维 key 也能正确命中。
    """

    def setUp(self):
        self.lm = _make_layout(
            sub_names_list=[["kv_buffer"], ["0"]],
            slice_names_list=[[PAGE_MEMORY_DEFAULT_KEY]],
        )
        self.pm = _make_paged_memory("kv_layer0_test", self.lm)
        self.storage = _make_storage_with_pm("kv_storage_test", [self.pm])
        self.sm = _make_slots_manager("kv_sm_test", self.storage)
        self.page_id = 67890
        _seed_page(self.storage, self.page_id, 0)

    def test_multi_dim_sub_name_key_hits(self):
        sub_names_tuple = (("kv_buffer",), ("0",))  # sender union 出的 2 行
        sub_slice_tuple = (PAGE_MEMORY_DEFAULT_KEY,)
        search_info = {
            self.page_id: {
                "sub_names_tuple": sub_names_tuple,
                "sub_slice_tuple": sub_slice_tuple,
            }
        }
        ret_tensor_map, _, _ = self.sm.search_for_transfer(search_info)
        self.assertIn(self.page_id, ret_tensor_map)
        # 多维 sub_name 的 sub 部分是 2-tuple；完整 key 是
        # (sub_tuple, slice_tuple, rank)——TP=1 单卡 rank 恒为 0。
        page_keys = set(ret_tensor_map[self.page_id].keys())
        self.assertEqual(
            page_keys,
            {(("kv_buffer", "0"), (PAGE_MEMORY_DEFAULT_KEY,), 0)},
        )


@_skip_if_no_import
class TestSearchForTransferTPMultiReplica(unittest.TestCase):
    """TP>=2 场景回归：同一 storage tier 下同一层 kv_cache 由多张卡各自注册成
    独立的 PagedMemory；``gen_page_memory_map`` 会把它们的 tensor 合成同 key
    下的 ``List[Tensor]``（长度 = TP size）。

    receiver 端 ``search_for_transfer`` 必须按 rank 展开成 3 元组 key
    ``(sub, slice, rank)``，与 sender 侧 ``_global_params_search_and_copy``
    按 rank 独立编码 data_ptr 的 wire format 严格对齐；否则 batch_copy
    lookup 会退化成 rank 0 覆盖 rank 1，导致 rank 1 的目标 tensor 拿不到源
    地址。

    该测试不依赖真实多卡：两张同 layout 的 CPU PagedMemory 就能让
    tensor_list 长度=2，覆盖 rank 枚举分支。
    """

    def setUp(self):
        # 用同 layout 注册两张 "TP 卡"（同 storage tier 下两个 PagedMemory）
        self.lm = _make_layout(
            sub_names_list=[["kv_buffer"], ["0"]],
            slice_names_list=[[PAGE_MEMORY_DEFAULT_KEY]],
        )
        self.pm_rank0 = _make_paged_memory("kv_tp_rank0_test", self.lm)
        self.pm_rank1 = _make_paged_memory("kv_tp_rank1_test", self.lm)
        self.storage = _make_storage_with_pm(
            "kv_tp_storage_test",
            [self.pm_rank0, self.pm_rank1],
        )
        self.sm = _make_slots_manager("kv_tp_sm_test", self.storage)
        self.page_id = 54321
        _seed_page(self.storage, self.page_id, 0)

    def test_rank_dimension_expanded_in_keys(self):
        """两张同 layout PagedMemory → tensor_list len=2 → 结果 key
        以 rank 展开，同时包含 rank=0 和 rank=1。"""
        sub_names_tuple = (("kv_buffer",), ("0",))
        sub_slice_tuple = (PAGE_MEMORY_DEFAULT_KEY,)
        search_info = {
            self.page_id: {
                "sub_names_tuple": sub_names_tuple,
                "sub_slice_tuple": sub_slice_tuple,
            }
        }
        ret_tensor_map, _, _ = self.sm.search_for_transfer(search_info)
        self.assertIn(self.page_id, ret_tensor_map)
        page_keys = set(ret_tensor_map[self.page_id].keys())
        expected_keys = {
            (("kv_buffer", "0"), (PAGE_MEMORY_DEFAULT_KEY,), 0),
            (("kv_buffer", "0"), (PAGE_MEMORY_DEFAULT_KEY,), 1),
        }
        self.assertEqual(page_keys, expected_keys)

    def test_ranks_map_to_distinct_tensors(self):
        """rank=0 和 rank=1 的 tensor 必须来自不同 PagedMemory（distinct
        data_ptr）——否则 sender 按 rank 独立编码 data_ptr 但 receiver 两 rank
        指向同一 buffer，跨卡传输相互覆盖。"""
        sub_names_tuple = (("kv_buffer",), ("0",))
        sub_slice_tuple = (PAGE_MEMORY_DEFAULT_KEY,)
        search_info = {
            self.page_id: {
                "sub_names_tuple": sub_names_tuple,
                "sub_slice_tuple": sub_slice_tuple,
            }
        }
        ret_tensor_map, _, _ = self.sm.search_for_transfer(search_info)
        t0 = ret_tensor_map[self.page_id][
            (("kv_buffer", "0"), (PAGE_MEMORY_DEFAULT_KEY,), 0)
        ]
        t1 = ret_tensor_map[self.page_id][
            (("kv_buffer", "0"), (PAGE_MEMORY_DEFAULT_KEY,), 1)
        ]
        self.assertIsInstance(t0, torch.Tensor)
        self.assertIsInstance(t1, torch.Tensor)
        self.assertNotEqual(
            t0.data_ptr(), t1.data_ptr(),
            "rank=0 和 rank=1 必须映射到不同 PagedMemory 底层 buffer",
        )

    def test_shared_mm_completes_receiver_replica_before_transfer(self):
        """P/D 共用 MM 时只发布 writer replica 也能安全服务 receiver rank。"""
        key = (("kv_buffer", "0"), 0, (PAGE_MEMORY_DEFAULT_KEY,))
        source = PagedMemory.gen_page_memory_map(
            [self.pm_rank0], [0], sub_names_list=None,
        )[key][0]
        target = PagedMemory.gen_page_memory_map(
            [self.pm_rank1], [0], sub_names_list=None,
        )[key][0]
        source.fill_(7)
        target.zero_()
        # Simulate a prefill publication: the canonical page exists, but only
        # the writer-side physical replica is resident.
        self.storage.slot_valid_locations[0] = {0}

        transfer_key = (
            ("kv_buffer", "0"),
            (PAGE_MEMORY_DEFAULT_KEY,),
            1,
        )
        search_info = {
            self.page_id: {
                "sub_names_tuple": (("kv_buffer",), ("0",)),
                "sub_slice_tuple": (PAGE_MEMORY_DEFAULT_KEY,),
                "data_keys": [transfer_key],
            }
        }
        real_copy = self.sm._groupwise_slot_copy

        def assert_pinned(*args, **kwargs):
            slot_id = kwargs["src_slot"]
            with self.storage._lock:
                self.assertTrue(any(
                    str(req_id).startswith("__provider_transfer__:")
                    for req_id in self.storage.slot_refs[
                        slot_id].compute_ref_ids
                ))
            return real_copy(
                *args, **kwargs,
            )

        self.sm._groupwise_slot_copy = assert_pinned
        ret_tensor_map, level_slots, task_id = self.sm.search_for_transfer(
            search_info)
        try:
            self.assertEqual(self.storage.slot_valid_locations[0], {0, 1})
            self.assertFalse(self.storage.slot_refs[0].compute_ref_ids)
            self.assertIn(transfer_key, ret_tensor_map[self.page_id])
            self.assertTrue(torch.equal(
                ret_tensor_map[self.page_id][transfer_key], source))
            self.assertTrue(torch.equal(target, source))
        finally:
            self.sm.free_for_transfer(level_slots, task_id=task_id)

    def test_residual_publish_keeps_old_page_immutable(self):
        """A residual COW publishes a fresh id without mutating old readers."""
        old_ref = self.storage.slot_refs[0]
        old_ref.compute_ref_ids.add("reader")
        old_ref.uploading_task_ids.add("old-transfer")

        dirty_slot = 1
        self.storage.free_slots.remove(dirty_slot)
        self.storage.occupy_slots(
            [dirty_slot], last_access_time=1.0, req_id="writer",
        )
        key = (("kv_buffer", "0"), dirty_slot,
               (PAGE_MEMORY_DEFAULT_KEY,))
        dirty = PagedMemory.gen_page_memory_map(
            [self.pm_rank0], [dirty_slot], sub_names_list=None,
        )[key][0]
        dirty.fill_(9)

        new_page_id = self.page_id + 1
        self.assertTrue(self.sm.publish(
            [dirty_slot], [new_page_id],
            writer_device_keys=[0],
            publish_meta=False,
        ))

        self.assertEqual(
            self.storage.page_id_to_slot[new_page_id], dirty_slot,
        )
        self.assertEqual(self.storage.page_id_to_slot[self.page_id], 0)
        self.assertEqual(self.storage.slot_refs[dirty_slot].page_id, new_page_id)
        self.assertEqual(self.storage.slot_valid_locations[dirty_slot], {0})
        self.assertEqual(old_ref.page_id, self.page_id)
        self.assertNotIn(0, self.storage.free_slots)

        # Draining readers does not change the old page's identity; it remains
        # an independently valid cache entry until ordinary eviction.
        self.storage.free_compute_refs([0], "reader")
        self.assertNotIn(0, self.storage.free_slots)
        self.storage.free_for_transfer([0], task_id="old-transfer")
        self.assertNotIn(0, self.storage.free_slots)
        self.assertEqual(old_ref.page_id, self.page_id)


@_skip_if_no_import
class TestEncodeDecodeDataPtrKey(unittest.TestCase):
    """_encode_data_ptr_key / _decode_data_ptr_key roundtrip。

    sender 把 ``(combine_tuple, sub_slice_tuple)`` 编成 JSON 字符串作为
    data_ptr dict 的 key（JSON 不允许 tuple key）；receiver 解码后必须
    恢复成 tuple-of-tuple 才能命中 local_tensor_map。
    """

    def test_history_info_single_sub_name_roundtrip(self):
        key = (("history_input_embs",), (PAGE_MEMORY_DEFAULT_KEY,))
        s = _encode_data_ptr_key(key)
        self.assertIsInstance(s, str)
        # JSON 字符串应是合法 JSON
        json.loads(s)
        # 解码回去严格相等（包括 tuple 嵌套）
        self.assertEqual(_decode_data_ptr_key(s), key)

    def test_kv_cache_multi_dim_sub_name_roundtrip(self):
        key = (("kv_buffer", "0"), (PAGE_MEMORY_DEFAULT_KEY,))
        s = _encode_data_ptr_key(key)
        self.assertEqual(_decode_data_ptr_key(s), key)

    def test_decode_normalizes_list_back_to_tuple(self):
        """JSON dump 后读取再 dump 在某些 transport 路径上会经过 list 形态；
        decode 必须把所有层都转回 tuple，否则 receiver assert 会比对失败。"""
        # 模拟一个跨进程 list 形态
        list_form = json.dumps([["history_input_embs"], [PAGE_MEMORY_DEFAULT_KEY]])
        decoded = _decode_data_ptr_key(list_form)
        self.assertEqual(decoded, (("history_input_embs",), (PAGE_MEMORY_DEFAULT_KEY,)))
        self.assertIsInstance(decoded, tuple)
        self.assertIsInstance(decoded[0], tuple)
        self.assertIsInstance(decoded[1], tuple)


@_skip_if_no_import
class TestSenderTensorMapKeyAlignment(unittest.TestCase):
    """Bug A 回归：sender 端的 ``data_ptr`` key（slice 部分）必须与本地
    ``tensor_map`` 的 slice key 严格对齐。

    sender 本地 ``tensor_map`` 来自 ``gen_page_memory_map(slice_names_list=None)``，
    其 slice key 永远是 ``(PAGE_MEMORY_DEFAULT_KEY,)``——与 LayoutMeta 自身的
    ``slice_names_list`` 内容**无关**。本测试通过直接调用
    ``gen_page_memory_map`` 验证这一不变量，确保未来重构不再误用
    ``LayoutMeta.slice_names_list`` 去构造 sub_slice_tuple。
    """

    def _gen_keys(self, layout_meta: "LayoutMeta", page_count: int = 2):
        pm = _make_paged_memory(f"keymap_{uuid.uuid4().hex[:6]}", layout_meta, page_count)
        # 直接调 gen_page_memory_map，slice_names_list=None（与生产 sender 一致）
        m = PagedMemory.gen_page_memory_map(
            [pm], slots=[0], sub_names_list=None,
        )
        return list(m.keys())

    def test_kv_cache_layout_slice_key_is_full_marker(self):
        """kv_cache 注册时 slice_names_list = [['0']]（多 slice 维度），但
        sender 本地 tensor_map 只走 full-slice 路径，key 是
        ``(PAGE_MEMORY_DEFAULT_KEY,)``，不是 ``(('0',),)``。"""
        layout = _make_layout(
            sub_names_list=[["kv_buffer"], ["0"]],
            slice_names_list=[["0"]],
        )
        keys = self._gen_keys(layout)
        self.assertTrue(len(keys) >= 1)
        for (sub, slot, slice_key) in keys:
            self.assertEqual(slice_key, (PAGE_MEMORY_DEFAULT_KEY,))
            # sub 维持 sub_name_combinations 形态
            self.assertEqual(sub, ("kv_buffer", "0"))
            self.assertEqual(slot, 0)

    def test_history_info_slice_key_is_full_marker(self):
        """history_info 注册时 slice_names_list = [[PAGE_MEMORY_DEFAULT_KEY]]，
        slice key 同样是 ``(PAGE_MEMORY_DEFAULT_KEY,)``。"""
        layout = _make_layout(
            sub_names_list=[["history_input_embs"]],
            slice_names_list=[[PAGE_MEMORY_DEFAULT_KEY]],
        )
        keys = self._gen_keys(layout)
        for (_sub, _slot, slice_key) in keys:
            self.assertEqual(slice_key, (PAGE_MEMORY_DEFAULT_KEY,))

    def test_data_ptr_key_matches_tensor_map_slice_key(self):
        """端到端校验：把 sender 端 data_ptr 编码 / 解码出的 (combine, slice)
        与 ``gen_page_memory_map`` 产出的 (sub, slot, slice) 中的 (sub, slice)
        部分一致。这是 batch_copy receiver 命中 local_tensor_map 的前提。"""
        layout = _make_layout(
            sub_names_list=[["kv_buffer"], ["0"]],
            slice_names_list=[["0"]],
        )
        pm = _make_paged_memory("e2e_kv_test", layout, page_count=2)
        m = PagedMemory.gen_page_memory_map([pm], slots=[0], sub_names_list=None)
        # tensor_map keys
        for (sub, _slot, slice_key) in m.keys():
            # sender 端 data_ptr key 构造（line ~2602 of memory_manager.py 等价逻辑）
            data_ptr_key_str = _encode_data_ptr_key((sub, (PAGE_MEMORY_DEFAULT_KEY,)))
            decoded_sub, decoded_slice = _decode_data_ptr_key(data_ptr_key_str)
            self.assertEqual(decoded_sub, sub)
            self.assertEqual(decoded_slice, slice_key)
            self.assertEqual(slice_key, (PAGE_MEMORY_DEFAULT_KEY,))


# ===========================================================================
# CPU backing-store regression
# ===========================================================================

@_skip_if_no_import
class TestCpuPagedMemoryBacking(unittest.TestCase):
    def test_private_l2_does_not_create_shm_file(self):
        layout = _make_layout([["kv_buffer"]], [["0"]])
        pm = PagedMemory(
            name=f"private_l2_{uuid.uuid4().hex}",
            page_count=2,
            layout_meta=layout,
            storage_level="l2",
            device="cpu",
            use_shared_memory=False,
        )
        backing_file = os.path.join(_TEST_SHM_DIR, f"{pm.buffer_name}.bin")
        try:
            self.assertEqual(pm.buffer.device.type, "cpu")
            self.assertFalse(os.path.exists(backing_file))
        finally:
            pm.cleanup()

    def test_shared_cpu_buffer_still_uses_shm_file(self):
        layout = _make_layout([["tmp_buffer"]], [["0"]])
        pm = PagedMemory(
            name=f"shared_cpu_{uuid.uuid4().hex}",
            page_count=2,
            layout_meta=layout,
            storage_level="l2",
            device="cpu",
        )
        backing_file = os.path.join(_TEST_SHM_DIR, f"{pm.buffer_name}.bin")
        try:
            self.assertTrue(os.path.exists(backing_file))
        finally:
            pm.cleanup()


# ===========================================================================
# Entry point
# ===========================================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
