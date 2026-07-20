"""sglang_backend_test.py —— DiffusionSglangBackend._alloc_kv_slots 纯单元 parity 测试。

_alloc_kv_slots 是 diffusion 侧 KV cache 复用的核心数据流（match/alloc/pair-up
待 publish 的 (page_id, slot)），完全是 Python 逻辑、不依赖 GPU / 真 MemoryManager。

本测试用一个复刻 MemoryManager.alloc_global_params_by_page_ids 契约的 FakeMM，
对若干典型场景（前缀整页全 HIT / 前缀残页 COW / capping 多命中写页 / 空前缀
recompute）断言 ``_alloc_kv_slots`` 的返回 ``(slots, all_full_paged_hash_ids,
new_pairs)``。它把旧两段式实现的行为固化成 golden，作为位置模型重写的差分守护
（对齐 llm/test_generate.py 的思路）。

运行::

    source omni_flow/deploy/create_env.sh
    python3 -m pytest omni_flow/compute_flow/diffusion/sglang_backend_test.py -v
"""

import unittest
from typing import Any, Dict, List, Tuple

from omni_flow.compute_flow.diffusion.sglang_backend import DiffusionSglangBackend
from omni_flow.compute_flow.utils.gen_page_ids import gen_page_id, gen_page_ids

PAGE_SIZE = 4  # 小页便于手推残页 / capping 场景


class FakeMM:
    """复刻 alloc_global_params_by_page_ids 的页匹配/分配契约，纯内存、确定性。

    命中规则：从头连续命中预置 ``_kv_hit`` 中的 page_id；首个未命中即停。
    未命中页各发一个新 slot；``last_page_need_copy`` 额外加一个 COW slot；
    ``alloc_num`` 再加对应数量空 slot。同 (req_id,name,page_ids) 幂等缓存。
    """

    def __init__(self):
        self._kv_hit: Dict[int, int] = {}
        self._alloc_cache: Dict[Tuple, Tuple[List[int], List[int]]] = {}
        self._next_slot = 1000
        self.publishes: List[Dict[str, Any]] = []

    def seed_kv_hit(self, page_id: int, slot: int):
        self._kv_hit[page_id] = slot

    def _alloc_slot(self) -> int:
        s = self._next_slot
        self._next_slot += 1
        return s

    def alloc_global_params_by_page_ids(self, name, paged_hash_ids, alloc_num,
                                        last_page_need_copy, req_id,
                                        session_id=None):
        key = (name, req_id, tuple(paged_hash_ids))
        if key in self._alloc_cache:
            m, u = self._alloc_cache[key]
            return list(m), list(u)
        match_slots: List[int] = []
        for pid in paged_hash_ids:
            if pid in self._kv_hit:
                match_slots.append(self._kv_hit[pid])
            else:
                break
        n_match = len(match_slots)
        unmatch_slots: List[int] = [self._alloc_slot()
                                    for _ in paged_hash_ids[n_match:]]
        unmatch_slots.extend(self._alloc_slot() for _ in range(alloc_num))
        # COW（真实 MM 契约，slots_manager 全命中分支）：last_page_need_copy 且**全命中**
        # 时，为末页分配一份可写副本**就地替换 match_slots[-1]**（副本留在 matched 段），
        # unmatch 不含副本。非全命中时末页本就是新 slot，无需 COW。
        if last_page_need_copy and paged_hash_ids and n_match == len(paged_hash_ids):
            match_slots[-1] = self._alloc_slot()
        self._alloc_cache[key] = (list(match_slots), list(unmatch_slots))
        return list(match_slots), list(unmatch_slots)

    def publish_global_params(self, *a, **k):
        self.publishes.append(dict(args=a, kwargs=k))

    def release_tmp_cache(self, req_id, session_id):
        if not hasattr(self, "released"):
            self.released: List[str] = []
        self.released.append(req_id)

    # ── history_info（validate 层用；seed_history 预置逐 token hash） ──────
    def seed_history(self, session_id: str, hashes: List[int]):
        if not hasattr(self, "_history"):
            self._history: Dict[str, List[int]] = {}
        self._history[session_id] = list(hashes)

    def get_global_params(self, name, req_id, sub_names_list=None,
                          session_id=None, page_ids=None,
                          last_page_need_copy=True, start_len=None,
                          end_len=None, tensor_buffer=None, tolist=False):
        hist = getattr(self, "_history", {}).get(session_id, [])
        if end_len is not None:
            hist = hist[:end_len]
        return list(hist)


def _call(mm, *, hash_ids, prefix_len, extend_len, max_new_tokens=0,
          session_id="s", rid="r"):
    return DiffusionSglangBackend._alloc_kv_slots(
        mm,
        session_id=session_id, rid=rid, page_size=PAGE_SIZE,
        history_hash_ids=hash_ids,
        prefix_len=prefix_len, extend_len=extend_len,
        max_new_tokens=max_new_tokens,
    )


def _seed_prefix_full_pages(mm, hash_ids, prefix_full_pages):
    """把前 prefix_full_pages 个整页预置为命中，返回它们的 page_ids。"""
    paged = gen_page_ids(hash_ids[: prefix_full_pages * PAGE_SIZE], PAGE_SIZE)
    for i, pid in enumerate(paged):
        mm.seed_kv_hit(pid, 30 + i)  # 命中 slot 用 30,31,... 便于识别
    return paged


class TestAllocKvSlots(unittest.TestCase):
    """新简化模型（prefix 完整匹配或 raise、只分配 extend 新页、new_pairs 升序）。

    page_id 是 ``gen_page_id`` 的确定性 uint64 哈希，可硬编码断言。命中 slot 用
    30,31,...（``seed_kv_hit`` 预置），新分配 slot 从 1000 起。
    """

    def test_empty_prefix(self):
        # 无前缀：全量当 extend 写页。extend=6 = 1 整页 + 残页(2)。
        hash_ids = list(range(1, 7))
        mm = FakeMM()
        slots, page_ids, new_pairs = _call(
            mm, hash_ids=hash_ids, prefix_len=0, extend_len=6)
        self.assertEqual(slots, [1000, 1001])
        self.assertEqual(page_ids, [16529992861381287680])
        # 整页 + extend 末残页各一个新页（残页有独立 page_id，必 publish）。
        self.assertEqual(new_pairs, [
            (16529992861381287680, 1000),
            (17812938987102662428, 1001)])

    def test_prefix_full_pages_hit(self):
        # 前缀 2 整页全 HIT（页对齐），extend 1.5 页(6)。
        hash_ids = list(range(1, 15))
        mm = FakeMM()
        _seed_prefix_full_pages(mm, hash_ids, prefix_full_pages=2)
        slots, page_ids, new_pairs = _call(
            mm, hash_ids=hash_ids, prefix_len=8, extend_len=6)
        self.assertEqual(slots, [30, 31, 1000, 1001])
        self.assertEqual(page_ids, [
            16529992861381287680, 7539660662871648797, 17114075125367844151])
        self.assertEqual(new_pairs, [
            (17114075125367844151, 1000),
            (14652400424053961139, 1001)])

    def test_prefix_aligned_extend_aligned(self):
        # 前缀 1 整页 HIT + extend 1 整页（都页对齐、无残页、无 COW）。
        hash_ids = list(range(1, 9))
        mm = FakeMM()
        _seed_prefix_full_pages(mm, hash_ids, prefix_full_pages=1)
        slots, page_ids, new_pairs = _call(
            mm, hash_ids=hash_ids, prefix_len=4, extend_len=4)
        self.assertEqual(slots, [30, 1000])
        self.assertEqual(page_ids, [
            16529992861381287680, 7539660662871648797])
        self.assertEqual(new_pairs, [(7539660662871648797, 1000)])

    def test_aligned_no_hit(self):
        # prefill 恰好 2 整页、无前缀、无命中。
        hash_ids = list(range(1, 9))
        mm = FakeMM()
        slots, page_ids, new_pairs = _call(
            mm, hash_ids=hash_ids, prefix_len=0, extend_len=8)
        self.assertEqual(slots, [1000, 1001])
        self.assertEqual(page_ids, [
            16529992861381287680, 7539660662871648797])
        self.assertEqual(new_pairs, [
            (16529992861381287680, 1000), (7539660662871648797, 1001)])

    # ── VULN 回归 ─────────────────────────────────────────────────────

    def test_straddle_cow_full_hit(self):
        # VULN-A/B：prefix 非页对齐（1 整页 + 残页），整页与残页均 HIT。
        # 残页需独立 COW slot、new_pairs 按 session 位置升序、不误报 raise。
        hash_ids = list(range(1, 13))
        mm = FakeMM()
        paged = _seed_prefix_full_pages(mm, hash_ids, prefix_full_pages=1)
        rem_pid = gen_page_id(paged[0], hash_ids[4:6])  # prefix 残页 [4:6]
        mm.seed_kv_hit(rem_pid, 40)  # 残页命中（COW 源）
        slots, page_ids, new_pairs = _call(
            mm, hash_ids=hash_ids, prefix_len=6, extend_len=6)
        # slots：page0 复用(30) + straddle COW 副本 + extend 整页。
        # 真实 MM 契约下 straddle COW 副本在 match 段末位、由 MM 最后铸号（slot 号最大），
        # 但**位置**在 write 段最前（session page1）。故 slots = [30, <cow>, <extend>]，
        # 两个新 slot 均 >= 1000，且 cow != extend、cow != 复用源 40。
        self.assertEqual(slots[0], 30, f"page0 复用 slot 应领头, got {slots}")
        self.assertEqual(len(slots), 3, f"1 复用 + 2 写页, got {slots}")
        self.assertTrue(slots[1] >= 1000 and slots[2] >= 1000,
                        f"两个写 slot 均为新分配, got {slots}")
        self.assertNotEqual(slots[1], slots[2], f"straddle 与 extend 不同 slot, got {slots}")
        # new_pairs 按 session 位置升序（page1 straddle 先、page2 extend 后），
        # 且 page_id 逐页链式正确（straddle 页 page_id 含 extend token，extend 整页随后）。
        self.assertEqual([p for p, _ in new_pairs], [
            7539660662871648797,
            17114075125367844151])
        # new_pairs 的 slot 与 slots 写段一一对齐（位置正确，无错位）。
        self.assertEqual([s for _, s in new_pairs], slots[1:])

    def test_prefix_full_page_miss_raises(self):
        # 声明 prefix 2 整页，只命中 1 页 → Plan A 完整匹配失败 → raise。
        hash_ids = list(range(1, 13))
        mm = FakeMM()
        paged = gen_page_ids(hash_ids[: 2 * PAGE_SIZE], PAGE_SIZE)
        mm.seed_kv_hit(paged[0], 30)  # 只命中第 1 页
        with self.assertRaises(RuntimeError):
            _call(mm, hash_ids=hash_ids, prefix_len=8, extend_len=4)

    def test_prefix_remainder_miss_raises(self):
        # prefix 整页 HIT 但残页未命中 → 完整匹配失败 → raise（VULN-A 反例）。
        hash_ids = list(range(1, 13))
        mm = FakeMM()
        _seed_prefix_full_pages(mm, hash_ids, prefix_full_pages=1)
        # 残页 [4:6] 不 seed。
        with self.assertRaises(RuntimeError):
            _call(mm, hash_ids=hash_ids, prefix_len=6, extend_len=6)


class TestResolvePrefixSplit(unittest.TestCase):
    """VULN-F 回归：validate 层的 prefix(history)+extend(合成) 拆分。

    根因（旧）：读 history_info end_len=prefill_len=base_offset+extend_len，而
    history 只有 base_offset 个 token（extend 是 diffusion 新生成、从未写入）→ 必
    raise。新逻辑：prefix 从 history 读 end_len=base_offset、extend 合成。
    """

    @staticmethod
    def _backend(enable_history=True):
        be = DiffusionSglangBackend.__new__(DiffusionSglangBackend)
        be._enable_history_persist = enable_history
        be.history_input_hash_ids_key = "history_input_hash_ids"
        return be

    def test_extend_hashes_deterministic_unique(self):
        be = self._backend()
        a = be._synth_extend_hashes("s1", 8, 4)
        b = be._synth_extend_hashes("s1", 8, 4)
        c = be._synth_extend_hashes("s2", 8, 4)
        self.assertEqual(a, b)          # 同 session 同位置确定
        self.assertNotEqual(a, c)       # 跨 session 隔离
        self.assertEqual(len(a), 4)
        self.assertTrue(all(0 <= x <= 0x7FFFFFFF for x in a))  # int32 范围

    def test_l3_prefix_from_history_extend_synth(self):
        # base_offset=8（2 整页 HIT）+ extend=6。history 只有 8 个 token。
        be = self._backend()
        mm = FakeMM()
        base_offset, extend_len = 8, 6
        prefix_hashes = list(range(1, base_offset + 1))
        mm.seed_history("s", prefix_hashes)
        # 预置 prefix 两整页命中。
        paged = gen_page_ids(prefix_hashes[: 2 * PAGE_SIZE], PAGE_SIZE)
        for i, pid in enumerate(paged):
            mm.seed_kv_hit(pid, 30 + i)
        pa = be._resolve_prefix_alloc_validate(
            mm, session_id="s", rid="r", page_size=PAGE_SIZE,
            base_offset=base_offset, extend_len=extend_len)
        # 不再因双算 raise；prefix 全命中、extend 新分配。
        self.assertEqual(pa.base_offset, 8)
        self.assertEqual(pa.extend_len, 6)
        self.assertEqual(pa.slots[:2], [30, 31])
        # history_hash_ids = prefix(history) + extend(合成)，长度 = prefill_len。
        self.assertEqual(len(pa.history_hash_ids), 14)
        self.assertEqual(pa.history_hash_ids[:8], prefix_hashes)
        self.assertEqual(
            pa.history_hash_ids[8:],
            be._synth_extend_hashes("s", 8, 6))

    def test_l3_prefix_short_raises(self):
        # history 只有 4 个 token，但 base_offset=8 → prefix 不足 → raise。
        be = self._backend()
        mm = FakeMM()
        mm.seed_history("s", list(range(1, 5)))
        with self.assertRaises(RuntimeError):
            be._resolve_prefix_alloc_validate(
                mm, session_id="s", rid="r", page_size=PAGE_SIZE,
                base_offset=8, extend_len=6)


class TestBuildSlotPlanCFG(unittest.TestCase):
    """CFG=2 mixed plan + ``_cfg_reuse_prefix`` 开关。cond 行恒复用 LLM 前缀 KV；
    uncond 行重算自身 extend，开关控制其是否读取同一份 cond 前缀 slot。"""

    @staticmethod
    def _backend(cfg_reuse):
        import torch  # noqa
        be = DiffusionSglangBackend.__new__(DiffusionSglangBackend)
        be._enable_history_persist = True
        be._enable_kv_reuse = True
        be.history_input_hash_ids_key = "history_input_hash_ids"
        be._page_size = PAGE_SIZE
        be._causal_attn = True
        be._cfg_reuse_prefix = cfg_reuse
        return be

    @staticmethod
    def _seed(mm, base_offset):
        prefix_hashes = list(range(1, base_offset + 1))
        mm.seed_history("s", prefix_hashes)
        paged = gen_page_ids(prefix_hashes[: base_offset], PAGE_SIZE)
        for i, pid in enumerate(paged):
            mm.seed_kv_hit(pid, 30 + i)

    def test_cfg2_reuse_on_both_rows_read_prefix(self):
        import torch
        mm = FakeMM(); self._seed(mm, 8)
        be = self._backend(True); be.memory_manager = mm
        plan = be._build_slot_plan(
            session_id="s", rid="r", base_offset=8, n_tokens_per_row=4,
            cfg_factor=2, n_total=8, device=torch.device("cpu"))
        # 两行都读前缀（extend_prefix_lens=[8,8]），seq_lens=[12,12]。
        self.assertEqual(plan.extend_prefix_lens, [8, 8])
        self.assertEqual(plan.seq_lens, [12, 12])
        self.assertEqual(plan.extend_seq_lens, [4, 4])
        self.assertEqual(plan.req_pool_indices, [0, 1])
        self.assertEqual(plan.prefix_slot_ids.shape[0], 16)  # cond8 + uncond8
        # cond/uncond extend slot 物理不重叠（各自独立 MM 申请）。
        sl = plan.slot_ids.tolist()
        cond_ext, uncond_ext = sl[:4], sl[4:]
        self.assertFalse(set(cond_ext) & set(uncond_ext))
        self.assertIsNotNone(plan.prefix_alloc)
        self.assertEqual(plan.uncond_scratch_rid, "r-uncond")
        # 页对齐前缀无残页，cond/uncond 前缀都是命中的复用整页 slot（相同）；
        # 无 COW，故两行前缀 slot 相同是正常（复用同一份 LLM 整页 KV）。
        psl = plan.prefix_slot_ids.tolist()
        self.assertEqual(psl[:8], psl[8:])  # 整页复用，两行读同一命中 slot

    def test_cfg2_reuse_on_remainder_independent_cow(self):
        # 残页场景（你的 page_size=32 prefix=5 等价）：base_offset=6=1整页+残页。
        # 独立 COW：cond / uncond 各自拿**独立**的残页 COW slot（物理不同页）。
        import torch
        mm = FakeMM()
        ph = list(range(1, 7))  # prefix 6 = page0[0:4] + 残页[4:6]
        mm.seed_history("s", ph)
        paged = gen_page_ids(ph[:4], PAGE_SIZE)
        mm.seed_kv_hit(paged[0], 30)                       # 整页命中
        mm.seed_kv_hit(gen_page_id(paged[0], ph[4:6]), 40)  # 残页命中（COW源）
        be = self._backend(True); be.memory_manager = mm
        plan = be._build_slot_plan(
            session_id="s", rid="r", base_offset=6, n_tokens_per_row=4,
            cfg_factor=2, n_total=8, device=torch.device("cpu"))
        self.assertEqual(plan.extend_prefix_lens, [6, 6])
        psl = plan.prefix_slot_ids.tolist()
        cond_prefix, uncond_prefix = psl[:6], psl[6:]
        # 残页 token（位置4,5）落在各自 COW 页：cond / uncond 页号必须不同。
        cond_rem_page = cond_prefix[4] // PAGE_SIZE
        uncond_rem_page = uncond_prefix[4] // PAGE_SIZE
        self.assertNotEqual(cond_rem_page, uncond_rem_page)  # 独立 COW
        # 整页部分（位置0-3）两行都读同一命中 slot 30（复用，非 COW）。
        self.assertEqual(cond_prefix[:4], uncond_prefix[:4])
        # cond/uncond extend slot 无碰撞。
        sl = plan.slot_ids.tolist()
        self.assertFalse(set(sl[:4]) & set(sl[4:]))
        self.assertEqual(plan.uncond_scratch_rid, "r-uncond")

    def test_cfg2_reuse_off_uncond_no_prefix(self):
        import torch
        mm = FakeMM(); self._seed(mm, 8)
        be = self._backend(False); be.memory_manager = mm
        plan = be._build_slot_plan(
            session_id="s", rid="r", base_offset=8, n_tokens_per_row=4,
            cfg_factor=2, n_total=8, device=torch.device("cpu"))
        # cond 行读前缀、uncond 行不读（extend_prefix_lens=[8,0]）。
        self.assertEqual(plan.extend_prefix_lens, [8, 0])
        self.assertEqual(plan.seq_lens, [12, 4])
        # prefix_slot_ids 只含 cond 前缀（len=8）。
        self.assertEqual(plan.prefix_slot_ids.shape[0], 8)
        sl = plan.slot_ids.tolist()
        self.assertFalse(set(sl[:4]) & set(sl[4:]))  # 无碰撞

    def test_cfg1_single_row_reuse(self):
        import torch
        mm = FakeMM(); self._seed(mm, 8)
        be = self._backend(True); be.memory_manager = mm
        plan = be._build_slot_plan(
            session_id="s", rid="r", base_offset=8, n_tokens_per_row=4,
            cfg_factor=1, n_total=4, device=torch.device("cpu"))
        self.assertEqual(plan.extend_prefix_lens, [8])
        self.assertEqual(plan.seq_lens, [12])
        self.assertEqual(plan.req_pool_indices, [0])

    def test_no_prefix_recompute(self):
        import torch
        mm = FakeMM()
        be = self._backend(True); be.memory_manager = mm
        # base_offset=0 → recompute-from-scratch（arange、prefix_alloc=None）。
        plan = be._build_slot_plan(
            session_id="s", rid="r", base_offset=0, n_tokens_per_row=4,
            cfg_factor=2, n_total=8, device=torch.device("cpu"))
        self.assertEqual(plan.extend_prefix_lens, [0, 0])
        self.assertIsNone(plan.prefix_alloc)
        self.assertIsNone(plan.prefix_slot_ids)
        self.assertEqual(plan.slot_ids.tolist(), list(range(8)))


if __name__ == "__main__":
    unittest.main()
