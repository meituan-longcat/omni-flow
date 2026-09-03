"""sglang_backend_test.py —— DiffusionSglangBackend._alloc_kv_slots 纯单元 parity 测试。

_alloc_kv_slots 是 diffusion 侧 KV cache 复用的核心数据流（match/alloc/pair-up
待 publish 的 (page_id, slot)），完全是 Python 逻辑、不依赖 GPU / 真 MemoryManager。

本测试用一个复刻 MemoryManager.allocate_page_intent 契约的 FakeMM，
对若干典型场景（前缀整页全 HIT / 前缀残页 COW / capping 多命中写页 / 空前缀
recompute）断言 ``_alloc_kv_slots`` 的返回 ``(slots, all_full_paged_hash_ids,
new_pairs)``。它把旧两段式实现的行为固化成 golden，作为位置模型重写的差分守护
（对齐 llm/test_generate.py 的思路）。

运行::

    source omni_flow/deploy/create_env.sh
    python3 -m pytest omni_flow/compute_flow/diffusion/sglang_backend_test.py -v
"""

import threading
import unittest
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple
from unittest import mock

import torch

from omni_flow.compute_flow.diffusion.sglang_backend import (
    DiffusionSglangBackend,
    ScratchReleaseError,
)
from omni_flow.control_flow.roles.cancellation import bind_cancel_hook
from omni_flow.compute_flow.utils.gen_page_ids import (
    HISTORY_INPUT_EMBS_KEY,
    HISTORY_INPUT_HASH_IDS_KEY,
    HISTORY_INPUT_IDS_KEY,
    gen_page_id,
    gen_page_ids,
)
from omni_flow.data_flow.global_params_memory_pool.history_snapshot import (
    HistorySessionPlan,
)
from omni_flow.data_flow.global_params_memory_pool.history_schema import (
    HistorySchemaError,
    PersistedHistorySchema,
)
from omni_flow.data_flow.global_params_memory_pool.page_allocation import (
    PageSlotCountError,
)
from omni_flow.data_flow.memory_manager_client import PageAllocationResult

PAGE_SIZE = 4  # 小页便于手推残页 / capping 场景


def _new_backend(backend_cls=DiffusionSglangBackend):
    """Construct a lightweight backend with constructor-owned state present."""
    backend = backend_cls.__new__(backend_cls)
    backend._kv_capacity_initialized = False
    backend._kv_page_count = 0
    backend._kv_capacity_tokens = 0
    backend._scratch_release_quarantine_lock = threading.Lock()
    backend._scratch_release_quarantine = {}
    backend._validated_backbone_history_field_map = {}
    return backend


class TestHistoryStorageSchema(unittest.TestCase):
    @staticmethod
    def _backend(
        memory_manager, *, has_kv_cache,
        backend_cls=DiffusionSglangBackend,
    ):
        backend = _new_backend(backend_cls)
        backend.memory_manager = memory_manager
        backend._has_kv_cache = has_kv_cache
        backend._page_size = 4
        backend.server_args = SimpleNamespace(attn_cp_size=1)
        backend.llm_backbone = SimpleNamespace(model_config={
            "hidden_size": 6, "torch_dtype": "bfloat16",
        })
        backend._llm_backbone_params = {}
        return backend

    @staticmethod
    def _recording_memory_manager():
        class _MM:
            def __init__(self):
                self.allocations = []

            def alloc_global_params(self, **kwargs):
                self.allocations.append(kwargs)
                return torch.empty(0), kwargs["page_count"]

        return _MM()

    def test_diffusion_registers_complete_common_schema_before_llm(self):
        class _MM:
            def __init__(self):
                self.allocations = []

            def alloc_global_params(self, **kwargs):
                self.allocations.append(kwargs)
                return torch.empty(0), kwargs["page_count"]

        class _Backend(DiffusionSglangBackend):
            _HISTORY_EXTRA_STORAGE_SPECS = {
                "modality_codes": (torch.int32, (1,)),
                "forward_positions": (torch.int64, (3,)),
            }

        backend = _new_backend(_Backend)
        backend.memory_manager = _MM()
        backend._has_kv_cache = False
        backend._page_size = 4
        backend.server_args = SimpleNamespace(attn_cp_size=1)
        backend.llm_backbone = SimpleNamespace(model_config={
            "hidden_size": 6, "torch_dtype": "bfloat16",
        })
        backend._llm_backbone_params = {}

        backend._init_history_storage()

        allocations = backend.memory_manager.allocations
        self.assertEqual(
            [item["sub_names_list"] for item in allocations],
            [
                [[HISTORY_INPUT_IDS_KEY]],
                [[HISTORY_INPUT_HASH_IDS_KEY]],
                [[HISTORY_INPUT_EMBS_KEY]],
                [["modality_codes"]],
                [["forward_positions"]],
            ],
        )
        self.assertEqual(
            [(item["dtype"], item["post_shape"]) for item in allocations],
            [
                (torch.int32, (1,)),
                (torch.int32, (1,)),
                (torch.bfloat16, (6,)),
                (torch.int32, (1,)),
                (torch.int64, (3,)),
            ],
        )
        self.assertTrue(all(item["mid_shape"] == (1,) for item in allocations))

    def test_shared_kv_requires_finalized_positive_page_count(self):
        mm = SimpleNamespace(get_page_count=lambda _name: 0)
        backend = self._backend(mm, has_kv_cache=True)
        with self.assertRaisesRegex(RuntimeError, "positive page count"):
            backend._init_kv_capacity()

    def test_kv_only_initializes_capacity_once(self):
        calls = []
        mm = SimpleNamespace(
            get_page_count=lambda name: calls.append(name) or 7,
        )
        backend = self._backend(mm, has_kv_cache=True)
        backend._has_history_info = False
        backend.server_args.attn_cp_size = 2

        self.assertEqual(backend._init_kv_capacity(), 7)
        self.assertEqual(backend._kv_page_count, 7)
        self.assertEqual(backend._kv_capacity_tokens, 7 * 4 * 2)
        self.assertEqual(calls, ["kv_cache"])

        # A repeated explicit capability initialization is idempotent.
        self.assertEqual(backend._init_kv_capacity(), 7)
        self.assertEqual(calls, ["kv_cache"])

    def test_partial_history_schema_is_not_silently_accepted(self):
        class _MM:
            @staticmethod
            def alloc_global_params(**kwargs):
                raise ValueError(kwargs["sub_names_list"])

        backend = self._backend(_MM(), has_kv_cache=False)
        with self.assertRaisesRegex(RuntimeError, "complete diffusion history schema"):
            backend._init_history_storage()

    def test_schema_declaration_errors_fail_before_any_allocation(self):
        class _DuplicateCommonField(DiffusionSglangBackend):
            _HISTORY_EXTRA_STORAGE_SPECS = {
                HISTORY_INPUT_IDS_KEY: (torch.int64, (2,)),
            }

        class _InvalidExtraShape(DiffusionSglangBackend):
            _HISTORY_EXTRA_STORAGE_SPECS = {
                "invalid_shape": (torch.int32, (0,)),
            }

        class _UnknownMappedStorageField(DiffusionSglangBackend):
            def _backbone_history_field_map(self):
                return {"not_persisted": "joined_input_ids"}

        class _DuplicateRequestField(DiffusionSglangBackend):
            def _backbone_history_field_map(self):
                return {
                    HISTORY_INPUT_IDS_KEY: "joined_input",
                    HISTORY_INPUT_EMBS_KEY: "joined_input",
                }

        cases = (
            (_DuplicateCommonField, "duplicates"),
            (_InvalidExtraShape, "invalid diffusion history storage spec"),
            (_UnknownMappedStorageField, "absent from the persisted schema"),
            (_DuplicateRequestField, "duplicate request fields"),
        )
        for backend_cls, message in cases:
            with self.subTest(backend=backend_cls.__name__):
                mm = self._recording_memory_manager()
                backend = self._backend(
                    mm, has_kv_cache=False, backend_cls=backend_cls,
                )
                with self.assertRaisesRegex(HistorySchemaError, message):
                    backend._init_history_storage()
                self.assertEqual(mm.allocations, [])


class FakeMM:
    """复刻 allocate_page_intent 的页匹配/分配契约，纯内存、确定性。

    命中规则：从头连续命中预置 ``_kv_hit`` 中的 page_id；首个未命中即停。
    未命中页各发一个新 slot；``last_page_need_copy`` 额外加一个 COW slot；
    ``alloc_num`` 再加对应数量空 slot。同 (req_id,name,page_ids) 幂等缓存。
    """

    def __init__(self):
        self._kv_hit: Dict[int, int] = {}
        self._alloc_cache: Dict[Tuple, Tuple[List[int], List[int]]] = {}
        self._next_slot = 1000
        self.publishes: List[Dict[str, Any]] = []
        self.history_appends: List[Dict[str, Any]] = []

    def seed_kv_hit(self, page_id: int, slot: int):
        self._kv_hit[page_id] = slot

    def _alloc_slot(self) -> int:
        s = self._next_slot
        self._next_slot += 1
        return s

    def allocate_pages_strict(
        self, name, page_ids, alloc_num, *, req_id, session_id=None,
        copy_last_page=False, blocking=False, timeout=None,
    ):
        del blocking, timeout
        key = (
            name, req_id, session_id, tuple(page_ids), alloc_num,
            copy_last_page,
        )
        if key in self._alloc_cache:
            m, u = self._alloc_cache[key]
            return PageAllocationResult(tuple(m), tuple(u))
        match_slots: List[int] = []
        for pid in page_ids:
            if pid in self._kv_hit:
                match_slots.append(self._kv_hit[pid])
            else:
                break
        n_match = len(match_slots)
        unmatch_slots: List[int] = [self._alloc_slot()
                                    for _ in page_ids[n_match:]]
        unmatch_slots.extend(self._alloc_slot() for _ in range(alloc_num))
        # COW（真实 MM 契约，slots_manager 全命中分支）：last_page_need_copy 且**全命中**
        # 时，为末页分配一份可写副本**就地替换 match_slots[-1]**（副本留在 matched 段），
        # unmatch 不含副本。非全命中时末页本就是新 slot，无需 COW。
        if copy_last_page and page_ids and n_match == len(page_ids):
            match_slots[-1] = self._alloc_slot()
        self._alloc_cache[key] = (list(match_slots), list(unmatch_slots))
        return PageAllocationResult(tuple(match_slots), tuple(unmatch_slots))

    def allocate_page_intent(
        self, name, intent, *, req_id, session_id=None,
        blocking=False, timeout=None,
    ):
        result = self.allocate_pages_strict(
            name,
            list(intent.query_page_ids),
            intent.private_pages,
            req_id=req_id,
            session_id=session_id,
            copy_last_page=intent.copy_last_page,
            blocking=blocking,
            timeout=timeout,
        )
        try:
            return intent.bind(result.matched, result.new)
        except Exception:
            self.release_tmp_cache(req_id=req_id, session_id=session_id)
            raise

    def publish_global_params(self, *a, **k):
        self.publishes.append(dict(args=a, kwargs=k))

    def append_to_global_parameters(self, name, session_id, req_id,
                                    tensor_dict, start_idx=None):
        hashes = tensor_dict["history_input_hash_ids"].view(-1).tolist()
        history = getattr(self, "_history", {}).setdefault(session_id, [])
        write_at = len(history) if start_idx is None else int(start_idx)
        del history[write_at:]
        history.extend(int(value) for value in hashes)
        self.history_appends.append({
            "name": name, "session_id": session_id, "req_id": req_id,
            "start_idx": write_at, "hashes": list(hashes),
        })

    def release_tmp_cache(self, req_id, session_id):
        if not hasattr(self, "released"):
            self.released: List[str] = []
            self.released_refs: List[Tuple[str, str]] = []
        self.released.append(req_id)
        self.released_refs.append((req_id, session_id))
        return True

    # ── history_info（validate 层用；seed_history 预置逐 token hash） ──────
    def seed_history(self, session_id: str, hashes: List[int]):
        if not hasattr(self, "_history"):
            self._history: Dict[str, List[int]] = {}
        self._history[session_id] = list(hashes)

    def get_history_plan_strict(
        self, session_id, start_len=0, end_len=-1, param_name="history_info",
    ):
        del param_name
        history = getattr(self, "_history", {}).get(session_id)
        if history is None:
            return HistorySessionPlan.from_wire(
                session_id, {"exists": False},
            )
        total_len = len(history)
        resolved_end = (
            total_len if end_len in (-1, None) else min(int(end_len), total_len)
        )
        resolved_start = max(0, min(int(start_len or 0), resolved_end))
        start_page = resolved_start // PAGE_SIZE
        end_page = (resolved_end + PAGE_SIZE - 1) // PAGE_SIZE
        return HistorySessionPlan.from_wire(session_id, {
            "exists": True,
            "page_size": PAGE_SIZE,
            "total_len": total_len,
            "storage_page_ids": list(range(900 + start_page, 900 + end_page)),
            "resolved_start_len": resolved_start,
            "resolved_end_len": resolved_end,
            "start_in_page": resolved_start % PAGE_SIZE,
            "end_in_page": resolved_end % PAGE_SIZE,
            "extra_metadata": {},
        })

    def get_global_params(self, name, req_id, sub_names_list=None,
                          session_id=None, page_ids=None,
                          last_page_need_copy=True, start_len=None,
                          end_len=None, tensor_buffer=None, tolist=False):
        hist = getattr(self, "_history", {}).get(session_id, [])
        if start_len is not None:
            hist = hist[start_len:]
        if end_len is not None:
            logical_end = end_len - int(start_len or 0)
            hist = hist[:logical_end]
        return list(hist)

    def read_history_snapshot(
        self, plan, fields, *, req_id, name="history_info", tolist=False,
    ):
        raw_values = self.get_global_params(
            name,
            req_id=req_id,
            sub_names_list=[list(fields)],
            session_id=plan.session_id,
            page_ids=list(plan.storage_page_ids),
            start_len=plan.start_in_page,
            end_len=plan.storage_end_len,
            tolist=tolist,
        )
        return plan.snapshot(fields, raw_values)


def _call(mm, *, hash_ids, prefix_len, extend_len,
          session_id="s", rid="r"):
    return DiffusionSglangBackend._alloc_kv_slots(
        mm,
        session_id=session_id, rid=rid, page_size=PAGE_SIZE,
        history_hash_ids=hash_ids,
        prefix_len=prefix_len, extend_len=extend_len,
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


class TestBackboneHistoryHydration(unittest.TestCase):
    def test_joined_condition_is_loaded_from_authoritative_history(self):
        import torch

        class _HistoryMM:
            def get_history_plan_strict(
                self, session_id, start_len=0, end_len=None,
            ):
                del start_len, end_len
                return HistorySessionPlan.from_wire(session_id, {
                    "exists": True,
                    "page_size": 4,
                    "total_len": 4,
                    "storage_page_ids": [101],
                    "resolved_start_len": 0,
                    "resolved_end_len": 4,
                    "start_in_page": 0,
                    "end_in_page": 0,
                    "extra_metadata": {"mot": {"version": 1}},
                })

            def get_global_params(self, _name, *, sub_names_list, **_kwargs):
                values = {
                    "ids": torch.tensor([10, 11, 12, 13]),
                    "emb": torch.arange(12).reshape(4, 3),
                }
                names = sub_names_list[0]
                return {
                    name: [values[name][:2], values[name][2:]]
                    for name in names
                }

            def read_history_snapshot(
                self, plan, fields, *, req_id, name="history_info",
                tolist=False,
            ):
                del req_id, name, tolist
                raw_values = self.get_global_params(
                    "history_info", sub_names_list=[list(fields)],
                )
                return plan.snapshot(fields, raw_values)

        class _Backend(DiffusionSglangBackend):
            def _backbone_history_field_map(self):
                return {"ids": "joined_ids", "emb": "joined_emb"}

            def _postprocess_backbone_history_inputs(self, norm):
                norm["derived_mask"] = norm["joined_ids"].eq(12)

        backend = _new_backend(_Backend)
        backend._has_history_info = True
        backend.memory_manager = _HistoryMM()
        backend._validated_backbone_history_field_map = {
            "ids": "joined_ids", "emb": "joined_emb",
        }
        norm = {}
        backend._hydrate_backbone_history_inputs(
            norm=norm, session_id="s", rid="r", prefix_len=4,
        )

        self.assertEqual(norm["joined_ids"].tolist(), [10, 11, 12, 13])
        self.assertEqual(tuple(norm["joined_emb"].shape), (4, 3))
        self.assertEqual(norm["derived_mask"].tolist(), [False, False, True, False])
        self.assertEqual(
            norm["history_extra_metadata"], {"mot": {"version": 1}}
        )


class TestResolvePrefixSplit(unittest.TestCase):
    """VULN-F 回归：validate 层的 prefix(history)+extend(合成) 拆分。

    根因（旧）：读 history_info end_len=prefill_len=base_offset+extend_len，而
    history 只有 base_offset 个 token（extend 是 diffusion 新生成、从未写入）→ 必
    raise。新逻辑：prefix 从 history 读 end_len=base_offset、extend 合成。
    """

    @staticmethod
    def _backend(enable_history=True):
        be = _new_backend()
        be._has_history_info = enable_history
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
        be = _new_backend()
        be._has_history_info = True
        be._has_kv_cache = True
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
        self.assertEqual(plan.scratch_refs, [("r-uncond", "s")])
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
        self.assertEqual(plan.scratch_refs, [("r-uncond", "s")])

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

    def test_cfg2_child_allocation_failure_rolls_back_both_reuse_modes(self):
        import torch

        for reuse_prefix in (False, True):
            with self.subTest(reuse_prefix=reuse_prefix):
                mm = FakeMM()
                self._seed(mm, 8)
                allocate = mm.allocate_page_intent

                def _allocate_then_fail(*args, **kwargs):
                    assignment = allocate(*args, **kwargs)
                    if kwargs.get("req_id") == "r-uncond":
                        raise RuntimeError("child allocation committed then failed")
                    return assignment

                mm.allocate_page_intent = _allocate_then_fail
                be = self._backend(reuse_prefix)
                be.memory_manager = mm
                with self.assertRaisesRegex(
                    RuntimeError, "child allocation committed then failed",
                ):
                    be._build_slot_plan(
                        session_id="s", rid="r", base_offset=8,
                        n_tokens_per_row=4, cfg_factor=2, n_total=8,
                        device=torch.device("cpu"),
                    )
                self.assertEqual(mm.released_refs, [("r-uncond", "s")])

    def test_cfg2_local_location_failure_rolls_back_both_reuse_modes(self):
        import torch

        real_empty = torch.empty
        for reuse_prefix in (False, True):
            with self.subTest(reuse_prefix=reuse_prefix):
                mm = FakeMM()
                self._seed(mm, 8)
                be = self._backend(reuse_prefix)
                be.memory_manager = mm
                empty_calls = 0

                def _fail_child_locs(*args, **kwargs):
                    nonlocal empty_calls
                    empty_calls += 1
                    if empty_calls == 2:
                        raise RuntimeError("child token-location build failed")
                    return real_empty(*args, **kwargs)

                with mock.patch.object(
                    torch, "empty", side_effect=_fail_child_locs,
                ):
                    with self.assertRaisesRegex(
                        RuntimeError, "child token-location build failed",
                    ):
                        be._build_slot_plan(
                            session_id="s", rid="r", base_offset=8,
                            n_tokens_per_row=4, cfg_factor=2, n_total=8,
                            device=torch.device("cpu"),
                        )
                self.assertEqual(empty_calls, 2)
                self.assertEqual(mm.released_refs, [("r-uncond", "s")])

    def test_cfg2_cat_failure_rolls_back_both_reuse_modes(self):
        import torch

        for reuse_prefix in (False, True):
            with self.subTest(reuse_prefix=reuse_prefix):
                mm = FakeMM()
                self._seed(mm, 8)
                be = self._backend(reuse_prefix)
                be.memory_manager = mm
                with mock.patch.object(
                    torch, "cat", side_effect=RuntimeError("CFG cat failed"),
                ):
                    with self.assertRaisesRegex(RuntimeError, "CFG cat failed"):
                        be._build_slot_plan(
                            session_id="s", rid="r", base_offset=8,
                            n_tokens_per_row=4, cfg_factor=2, n_total=8,
                            device=torch.device("cpu"),
                        )
                self.assertEqual(mm.released_refs, [("r-uncond", "s")])

    def test_cfg2_release_failure_preserves_primary_and_quarantines(self):
        import torch

        mm = FakeMM()
        self._seed(mm, 8)
        allocate = mm.allocate_page_intent
        release = mm.release_tmp_cache

        def _allocate_then_fail(*args, **kwargs):
            assignment = allocate(*args, **kwargs)
            if kwargs.get("req_id") == "r-uncond":
                raise RuntimeError("primary child allocation failure")
            return assignment

        def _release_then_fail(*args, **kwargs):
            release(*args, **kwargs)
            raise RuntimeError("release acknowledgement failed")

        mm.allocate_page_intent = _allocate_then_fail
        mm.release_tmp_cache = _release_then_fail
        be = self._backend(False)
        be.memory_manager = mm
        with self.assertRaisesRegex(
            RuntimeError, "primary child allocation failure",
        ) as caught:
            be._build_slot_plan(
                session_id="s", rid="r", base_offset=8,
                n_tokens_per_row=4, cfg_factor=2, n_total=8,
                device=torch.device("cpu"),
            )
        self.assertNotIsInstance(caught.exception, ScratchReleaseError)
        notes = " ".join(getattr(caught.exception, "__notes__", ()))
        self.assertIn("scratch cleanup failed", notes)
        self.assertEqual(mm.released_refs, [("r-uncond", "s")])
        self.assertIn(
            ("r-uncond", "s"), be._scratch_release_quarantine,
        )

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

    def test_bidirectional_extend_still_reuses_frozen_llm_prefix(self):
        import torch
        mm = FakeMM(); self._seed(mm, 8)
        be = self._backend(True); be.memory_manager = mm
        be._causal_attn = False
        plan = be._build_slot_plan(
            session_id="s", rid="r", base_offset=8, n_tokens_per_row=4,
            cfg_factor=1, n_total=4, device=torch.device("cpu"))
        self.assertEqual(plan.extend_prefix_lens, [8])
        self.assertEqual(plan.extend_seq_lens, [4])
        self.assertIsNotNone(plan.prefix_slot_ids)
        self.assertIsNotNone(plan.prefix_alloc)

    def test_no_prefix_recompute(self):
        import torch
        mm = FakeMM()
        be = self._backend(True); be.memory_manager = mm
        # base_offset=0 + L2（共享 MM kv_cache 池）→ recompute 走 MM scratch
        # 页（绝不裸 arange 进共享池）；prefix_alloc=None（scratch 不 publish）。
        plan = be._build_slot_plan(
            session_id="s", rid="r", base_offset=0, n_tokens_per_row=4,
            cfg_factor=2, n_total=8, device=torch.device("cpu"))
        self.assertEqual(plan.extend_prefix_lens, [0, 0])
        self.assertIsNone(plan.prefix_alloc)
        self.assertIsNone(plan.prefix_slot_ids)
        # FakeMM 从 1000 起发号：8 token / page_size=4 → 2 页 → slot 1000/1001，
        # 而不是 arange 的物理页 0/1（那才是会被覆写的内容寻址页）。
        sl = plan.slot_ids.tolist()
        self.assertEqual(
            sl,
            [1000 * PAGE_SIZE + i for i in range(4)]
            + [1001 * PAGE_SIZE + i for i in range(4)],
        )

    def test_no_prefix_recompute_l1_keeps_legacy_arange(self):
        import torch
        be = _new_backend()
        be._has_kv_cache = False   # 未绑定 kv_cache：引擎私有池
        be._has_history_info = False
        be._page_size = PAGE_SIZE
        be._causal_attn = True
        be._cfg_reuse_prefix = False
        be.memory_manager = None      # L1 路径不应触达 MM
        plan = be._build_slot_plan(
            session_id="s", rid="r", base_offset=0, n_tokens_per_row=4,
            cfg_factor=2, n_total=8, device=torch.device("cpu"))
        self.assertEqual(plan.extend_prefix_lens, [0, 0])
        self.assertIsNone(plan.prefix_alloc)
        self.assertEqual(plan.slot_ids.tolist(), list(range(8)))

    def test_no_prefix_recompute_strict_failure_propagates(self):
        import torch
        mm = FakeMM()
        def _fail(*_args, **_kwargs):
            raise RuntimeError("strict allocation transport failed")
        mm.allocate_pages_strict = _fail
        be = self._backend(True); be.memory_manager = mm
        with self.assertRaises(RuntimeError) as ctx:
            be._build_slot_plan(
                session_id="s", rid="r", base_offset=0, n_tokens_per_row=4,
                cfg_factor=1, n_total=4, device=torch.device("cpu"))
        self.assertIn("strict allocation transport failed", str(ctx.exception))

    def test_no_prefix_recompute_under_alloc_raises(self):
        import torch
        mm = FakeMM()
        # 需要 2 页（8 token / 4）但 MM 只发 1 个 slot。
        mm.allocate_pages_strict = (
            lambda *a, **k: PageAllocationResult((), (1000,))
        )
        be = self._backend(True); be.memory_manager = mm
        with self.assertRaises(PageSlotCountError) as ctx:
            be._build_slot_plan(
                session_id="s", rid="r", base_offset=0, n_tokens_per_row=8,
                cfg_factor=1, n_total=8, device=torch.device("cpu"))
        self.assertIn("wrong number of private slots", str(ctx.exception))
        self.assertEqual(mm.released_refs, [("r", "s")])

    def test_kv_only_no_prefix_oversize_rejected_before_allocation(self):
        import torch

        class _NoAllocationMM:
            @staticmethod
            def allocate_page_intent(*_args, **_kwargs):
                raise AssertionError("capacity rejection must precede MM allocation")

        be = self._backend(False)
        be._has_history_info = False
        be._kv_capacity_tokens = PAGE_SIZE
        be.memory_manager = _NoAllocationMM()
        with self.assertRaisesRegex(ValueError, "aggregate KV slot demand"):
            be._build_slot_plan(
                session_id="s", rid="r", base_offset=0,
                n_tokens_per_row=PAGE_SIZE + 1,
                cfg_factor=1, n_total=PAGE_SIZE + 1,
                device=torch.device("cpu"),
            )

    def test_no_prefix_capacity_boundary_equal_is_allowed(self):
        import torch

        mm = FakeMM()
        be = self._backend(False)
        be._has_history_info = False
        be._kv_capacity_tokens = 2 * PAGE_SIZE
        be.memory_manager = mm
        plan = be._build_slot_plan(
            session_id="s", rid="r", base_offset=0,
            n_tokens_per_row=2 * PAGE_SIZE,
            cfg_factor=1, n_total=2 * PAGE_SIZE,
            device=torch.device("cpu"),
        )
        self.assertEqual(plan.slot_ids.numel(), 2 * PAGE_SIZE)

    def test_cfg2_aggregate_capacity_counts_both_live_rows(self):
        import torch

        class _NoAllocationMM:
            @staticmethod
            def allocate_page_intent(*_args, **_kwargs):
                raise AssertionError("capacity rejection must precede MM allocation")

        # Each cond row is exactly two pages.  With reuse disabled the
        # independent uncond scratch adds one page; with reuse enabled it adds
        # a second two-page row.  In both cases the old per-row check passed.
        for reuse_prefix, capacity_tokens in ((False, 8), (True, 12)):
            with self.subTest(reuse_prefix=reuse_prefix):
                be = self._backend(reuse_prefix)
                be._kv_capacity_tokens = capacity_tokens
                be.memory_manager = _NoAllocationMM()
                with self.assertRaisesRegex(
                    ValueError, "aggregate KV slot demand",
                ):
                    be._build_slot_plan(
                        session_id="s", rid="r", base_offset=PAGE_SIZE,
                        n_tokens_per_row=PAGE_SIZE,
                        cfg_factor=2, n_total=2 * PAGE_SIZE,
                        device=torch.device("cpu"),
                    )


class TestScratchReleaseContract(unittest.TestCase):
    def test_release_attempts_all_refs_and_aggregates_strict_failures(self):
        calls = []

        class _MM:
            acknowledge_all = False

            def release_tmp_cache(self, req_id, session_id):
                calls.append((req_id, session_id))
                if self.acknowledge_all:
                    return True
                if req_id == "nack":
                    raise RuntimeError("release acknowledgement failed")
                if req_id == "raises":
                    raise OSError("release transport failed")
                return True

        mm = _MM()
        be = _new_backend()
        be.memory_manager = mm
        refs = [
            ("ok", "s"), ("nack", "s"), ("ok", "s"),
            ("raises", "s"),
        ]
        with self.assertRaises(ScratchReleaseError) as caught:
            be._release_scratch_refs(refs, reason="unit-test")

        self.assertEqual(calls, [
            ("ok", "s"), ("nack", "s"), ("raises", "s"),
        ])
        self.assertEqual(
            [ref for ref, _error in caught.exception.failures],
            [("nack", "s"), ("raises", "s")],
        )
        self.assertEqual(set(be._scratch_release_quarantine), {
            ("nack", "s"), ("raises", "s"),
        })

        # A later acknowledged retry is idempotent and clears the local
        # diagnostic quarantine for exactly those owners.
        mm.acknowledge_all = True
        be._release_scratch_refs(
            [("nack", "s"), ("raises", "s")], reason="retry",
        )
        self.assertEqual(be._scratch_release_quarantine, {})


class TestBuildSlotPlanNBranch(unittest.TestCase):
    """BAGEL/Lance-style logical rows over one physical global KV pool."""

    @staticmethod
    def _backend():
        be = _new_backend()
        be._has_history_info = True
        be._has_kv_cache = True
        be.history_input_hash_ids_key = "history_input_hash_ids"
        be._page_size = PAGE_SIZE
        be._kv_capacity_tokens = 0
        return be

    @staticmethod
    def _seed_complete_prefix(mm, hashes, first_slot):
        full_count = len(hashes) // PAGE_SIZE
        full_ids = gen_page_ids(
            hashes[:full_count * PAGE_SIZE], PAGE_SIZE,
        )
        for index, page_id in enumerate(full_ids):
            mm.seed_kv_hit(page_id, first_slot + index)
        remainder = hashes[full_count * PAGE_SIZE:]
        if remainder:
            remainder_id = gen_page_id(
                full_ids[-1] if full_ids else None, remainder,
            )
            mm.seed_kv_hit(remainder_id, first_slot + full_count)

    def test_three_branches_have_independent_prefixes_and_scratch(self):
        import torch
        from omni_flow.compute_flow.diffusion.sglang_backend import KVBranchSpec

        mm = FakeMM()
        cond_hashes = list(range(1, 9))
        text_hashes = list(range(101, 105))
        vision_hashes = list(range(201, 207))
        mm.seed_history("parent", cond_hashes)
        # vision deliberately has no history entry: explicit hashes must win.
        self._seed_complete_prefix(mm, cond_hashes, 30)
        self._seed_complete_prefix(mm, text_hashes, 40)
        self._seed_complete_prefix(mm, vision_hashes, 50)

        be = self._backend()
        be.memory_manager = mm
        branches = [
            KVBranchSpec("cond", 8, "parent", scratch_rid="r-cond"),
            KVBranchSpec(
                "text_uncond", 4, "parent",
                prefix_hash_ids=tuple(text_hashes), scratch_rid="r-text",
            ),
            KVBranchSpec(
                "text_vision_uncond", 6, "parent",
                prefix_hash_ids=tuple(vision_hashes),
                scratch_rid="r-vision",
            ),
        ]
        plan = be._build_slot_plan(
            session_id="parent", rid="r", branches=branches,
            extend_lens=[4, 3, 5], cfg_factor=3, n_total=12,
            device=torch.device("cpu"),
        )

        self.assertEqual(
            plan.branch_names,
            ["cond", "text_uncond", "text_vision_uncond"],
        )
        self.assertEqual(plan.extend_prefix_lens, [8, 4, 6])
        self.assertEqual(plan.extend_seq_lens, [4, 3, 5])
        self.assertEqual(plan.seq_lens, [12, 7, 11])
        self.assertEqual(plan.req_pool_indices, [0, 1, 2])

        self.assertEqual(plan.prefix_slot_ids.numel(), 18)
        self.assertEqual(plan.slot_ids.numel(), 12)
        self.assertIsNone(plan.prefix_alloc)  # branch query KV is not publishable
        self.assertEqual(plan.scratch_refs, [
            ("r-kv-branch-0-cond", "parent"),
            ("r-kv-branch-1-text_uncond", "parent"),
            ("r-kv-branch-2-text_vision_uncond", "parent"),
        ])

        # Every row owns different dynamic-query cache locations even though
        # all rows live in the same physical pool.
        slots = plan.slot_ids.tolist()
        parts = (slots[:4], slots[4:7], slots[7:])
        self.assertFalse(set(parts[0]) & set(parts[1]))
        self.assertFalse(set(parts[0]) & set(parts[2]))
        self.assertFalse(set(parts[1]) & set(parts[2]))

        # Resident prefixes are immutable canonical slots.  In particular the
        # 6-token vision prefix has a residual page; none of its physical pages
        # may double as a writable denoise-query page.
        prefix_pages = {
            loc // PAGE_SIZE for loc in plan.prefix_slot_ids.tolist()
        }
        query_pages = {loc // PAGE_SIZE for loc in slots}
        self.assertFalse(prefix_pages & query_pages)

        be._release_scratch_refs(plan.scratch_refs, reason="test")
        self.assertEqual(set(mm.released_refs), set(plan.scratch_refs))

    def test_branch_allocations_wait_for_shared_transfer_lane(self):
        import torch

        class RecordingMM(FakeMM):
            def __init__(self):
                super().__init__()
                self.blocking_values = []

            def allocate_page_intent(self, *args, **kwargs):
                self.blocking_values.append(kwargs.get("blocking", False))
                return super().allocate_page_intent(*args, **kwargs)

        mm = RecordingMM()
        be = self._backend()
        be.memory_manager = mm
        be._build_slot_plan(
            session_id="parent", rid="r",
            branches=[{"name": "cond", "prefix_len": 0}],
            extend_lens=[1], cfg_factor=1, n_total=1,
            device=torch.device("cpu"),
        )

        self.assertEqual(mm.blocking_values, [True])

    def test_aggregate_capacity_rounds_each_branch_component_separately(self):
        import torch

        class _NoAllocationMM:
            @staticmethod
            def allocate_page_intent(*_args, **_kwargs):
                raise AssertionError("capacity rejection must precede MM allocation")

        be = self._backend()
        be._kv_capacity_tokens = 2 * PAGE_SIZE
        be.memory_manager = _NoAllocationMM()
        # Naively summing logical tokens yields 8 and appears to fit.  Each
        # branch actually holds one immutable prefix page plus one independent
        # scratch page, for four simultaneously-live physical pages.
        with self.assertRaisesRegex(ValueError, "aggregate KV slot demand"):
            be._build_slot_plan(
                session_id="parent", rid="r",
                branches=[
                    {
                        "name": "cond", "prefix_len": 3,
                        "prefix_hash_ids": [1, 2, 3],
                    },
                    {
                        "name": "text_uncond", "prefix_len": 3,
                        "prefix_hash_ids": [101, 102, 103],
                    },
                ],
                extend_lens=[1, 1], cfg_factor=2, n_total=2,
                device=torch.device("cpu"),
            )

    def test_n_branch_capacity_boundary_equal_is_allowed(self):
        import torch

        first_hashes = [1, 2, 3]
        second_hashes = [101, 102, 103]
        mm = FakeMM()
        self._seed_complete_prefix(mm, first_hashes, 30)
        self._seed_complete_prefix(mm, second_hashes, 40)
        be = self._backend()
        be._kv_capacity_tokens = 4 * PAGE_SIZE
        be.memory_manager = mm
        plan = be._build_slot_plan(
            session_id="parent", rid="r",
            branches=[
                {
                    "name": "cond", "prefix_len": 3,
                    "prefix_hash_ids": first_hashes,
                },
                {
                    "name": "text_uncond", "prefix_len": 3,
                    "prefix_hash_ids": second_hashes,
                },
            ],
            extend_lens=[1, 1], cfg_factor=2, n_total=2,
            device=torch.device("cpu"),
        )
        self.assertEqual(plan.prefix_slot_ids.numel(), 6)
        self.assertEqual(plan.slot_ids.numel(), 2)

    def test_branch_build_failure_rolls_back_all_child_refs(self):
        import torch

        mm = FakeMM()
        good_hashes = list(range(1, 5))
        missing_hashes = list(range(101, 105))
        mm.seed_history("parent", good_hashes)
        self._seed_complete_prefix(mm, good_hashes, 30)
        # The second branch provides a valid hash chain whose KV page is
        # intentionally absent.
        be = self._backend()
        be.memory_manager = mm

        with self.assertRaises(RuntimeError):
            be._build_slot_plan(
                session_id="parent", rid="r",
                branches=[
                    {"name": "cond", "prefix_len": 4},
                    {"name": "text_uncond", "prefix_len": 4,
                     "prefix_hash_ids": missing_hashes},
                ],
                extend_lens=[4, 4], cfg_factor=2, n_total=8,
                device=torch.device("cpu"),
            )
        self.assertEqual(set(mm.released_refs), {
            ("r-kv-branch-0-cond", "parent"),
            ("r-kv-branch-1-text_uncond", "parent"),
        })

    def test_branch_tensor_assembly_failure_rolls_back_all_child_refs(self):
        import torch

        mm = FakeMM()
        be = self._backend()
        be.memory_manager = mm
        with mock.patch.object(
            torch, "cat", side_effect=RuntimeError("branch cat failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "branch cat failed"):
                be._build_slot_plan(
                    session_id="parent", rid="r",
                    branches=[
                        {"name": "cond", "prefix_len": 0},
                        {"name": "text_uncond", "prefix_len": 0},
                    ],
                    extend_lens=[2, 2], cfg_factor=2, n_total=4,
                    device=torch.device("cpu"),
                )
        self.assertEqual(set(mm.released_refs), {
            ("r-kv-branch-0-cond", "parent"),
            ("r-kv-branch-1-text_uncond", "parent"),
        })

    def test_branch_release_failure_preserves_plan_failure(self):
        import torch

        mm = FakeMM()
        good_hashes = list(range(1, 5))
        missing_hashes = list(range(101, 105))
        mm.seed_history("parent", good_hashes)
        self._seed_complete_prefix(mm, good_hashes, 30)
        release = mm.release_tmp_cache

        def _release_then_fail(*args, **kwargs):
            release(*args, **kwargs)
            raise RuntimeError("release acknowledgement failed")

        mm.release_tmp_cache = _release_then_fail
        be = self._backend()
        be.memory_manager = mm

        with self.assertRaises(RuntimeError) as caught:
            be._build_slot_plan(
                session_id="parent", rid="r",
                branches=[
                    {"name": "cond", "prefix_len": 4},
                    {
                        "name": "text_uncond", "prefix_len": 4,
                        "prefix_hash_ids": missing_hashes,
                    },
                ],
                extend_lens=[4, 4], cfg_factor=2, n_total=8,
                device=torch.device("cpu"),
            )
        self.assertNotIsInstance(caught.exception, ScratchReleaseError)
        notes = " ".join(getattr(caught.exception, "__notes__", ()))
        self.assertIn("scratch cleanup failed", notes)
        expected_refs = {
            ("r-kv-branch-0-cond", "parent"),
            ("r-kv-branch-1-text_uncond", "parent"),
        }
        self.assertEqual(set(mm.released_refs), expected_refs)
        self.assertEqual(
            set(be._scratch_release_quarantine), expected_refs,
        )

    def test_prefix_free_n_branch_l1_uses_existing_private_layout(self):
        import torch

        be = _new_backend()
        be._has_kv_cache = False
        be._page_size = PAGE_SIZE
        plan = be._build_slot_plan(
            session_id="s", rid="r",
            branches=[
                {"name": "cond", "prefix_len": 0},
                {"name": "text_uncond", "prefix_len": 0},
                {"name": "image_uncond", "prefix_len": 0},
            ],
            extend_lens=[2, 3, 1], cfg_factor=3, n_total=6,
            device=torch.device("cpu"),
        )
        self.assertEqual(plan.slot_ids.tolist(), list(range(6)))
        self.assertEqual(plan.extend_seq_lens, [2, 3, 1])
        self.assertEqual(plan.scratch_refs, [])

    def test_request_branch_plan_is_normalized_once_at_slot_boundary(self):
        be = _new_backend()
        branches = be._collect_kv_branch_specs(
            {
                "kv_branch_plan": {
                    "branches": [
                        {"name": "cond", "prefix_len": 4,
                         "prefix_hash_ids": [1, 2, 3, 4]},
                        {"name": "text_uncond", "prefix_len": 0},
                    ],
                },
            },
            session_id="s", rid="r",
        )
        self.assertIsInstance(branches[0], dict)
        self.assertNotIn("session_id", branches[0])
        self.assertNotIn("scratch_rid", branches[0])

        mm = FakeMM()
        self._seed_complete_prefix(mm, [1, 2, 3, 4], 30)
        be._has_history_info = False
        be._has_kv_cache = True
        be._page_size = PAGE_SIZE
        be.memory_manager = mm
        normalize = mock.Mock(wraps=be._normalize_kv_branches)
        be._normalize_kv_branches = normalize
        plan = be._build_slot_plan(
            session_id="s", rid="r", branches=branches,
            extend_lens=[1, 1], cfg_factor=2, n_total=2,
            device=torch.device("cpu"),
        )

        self.assertEqual(normalize.call_count, 1)
        self.assertEqual(plan.scratch_refs, [
            ("r-kv-branch-0-cond", "s"),
            ("r-kv-branch-1-text_uncond", "s"),
        ])

    def test_cross_session_branch_is_rejected_without_lifecycle_lease(self):
        from omni_flow.compute_flow.diffusion.sglang_backend import KVBranchSpec

        be = _new_backend()
        branches = (
            {"name": "cond", "prefix_len": 0, "session_id": "other"},
            KVBranchSpec("cond", 0, "other"),
        )
        for branch in branches:
            with self.subTest(branch=branch):
                with self.assertRaisesRegex(
                    ValueError, "cross-session KV branches",
                ):
                    be._normalize_kv_branches(
                        [branch], default_session_id="parent", parent_rid="r",
                    )

    def test_external_scratch_rid_collision_is_ignored(self):
        from omni_flow.compute_flow.diffusion.sglang_backend import KVBranchSpec

        be = _new_backend()
        branches = be._normalize_kv_branches(
            [
                KVBranchSpec(
                    "cond", 0, "s",
                    scratch_rid="caller-controlled-collision",
                ),
                KVBranchSpec(
                    "text_uncond", 0, "s",
                    scratch_rid="caller-controlled-collision",
                ),
            ],
            default_session_id="s", parent_rid="request-17",
        )
        self.assertEqual([branch.scratch_rid for branch in branches], [
            "request-17-kv-branch-0-cond",
            "request-17-kv-branch-1-text_uncond",
        ])

    def test_raw_branch_aliases_and_scratch_owner_are_rejected(self):
        be = _new_backend()
        for unsupported in (
            {"hash_ids": [1]},
            {"history_session_id": "s"},
            {"scratch_rid": "caller-controlled"},
        ):
            with self.subTest(unsupported=unsupported):
                with self.assertRaisesRegex(ValueError, "unsupported KV branch"):
                    be._normalize_kv_branches(
                        [{"name": "cond", "prefix_len": 0, **unsupported}],
                        default_session_id="s", parent_rid="r",
                    )


class TestGenerateImageCancellation(unittest.TestCase):
    def test_hook_name_matches_generate_image_interface(self):
        backend = _new_backend()
        stage = SimpleNamespace(interrupt=False)
        backend._stages = [("denoise", stage)]

        hook = bind_cancel_hook(backend, "generate_image")

        self.assertIsNotNone(hook)
        hook.function("session", "rid")
        self.assertTrue(stage.interrupt)


class TestGenerateScratchCleanup(unittest.IsolatedAsyncioTestCase):
    """Child MM refs are released on every post-allocation exit path."""

    @staticmethod
    def _backend(*, stage_mode):
        import torch
        from omni_flow.compute_flow.diffusion.sglang_backend import (
            SlotPlan,
        )

        mm = FakeMM()
        mm.get_real_tensor = lambda value, flatten=True: value
        mm.create_output = lambda _name, **kwargs: torch.empty(
            kwargs["shape"], dtype=kwargs["dtype"], device=kwargs["device"]
        )
        mm.wrap_output_for_return = lambda value: value
        backend = _new_backend()
        backend.memory_manager = mm
        backend.server_args = object()
        backend.llm_backbone = object()
        backend._causal_attn = True
        backend._ensure_pipeline = lambda: None
        # Avoid the production CUDA materialisation; these tests exercise only
        # lifecycle ownership around the model-specific stage callback.
        backend._attach_extra_request_data = lambda req, params: None

        def build_plan(**_kwargs):
            return SlotPlan(
                seq_lens=[1], extend_prefix_lens=[0], extend_seq_lens=[1],
                slot_ids=torch.tensor([7], dtype=torch.int32),
                req_pool_indices=[0], prefix_slot_ids=None,
                prefix_alloc=None,
                scratch_refs=[("child-owner", "branch-session")],
            )

        backend._build_slot_plan = build_plan
        class Stage:
            interrupt = False

            def forward(self, req, _server_args):
                plan = req.extra["slot_plan_builder"](
                    n_tokens_per_row=1, cfg_factor=1, n_total=1,
                    device=torch.device("cpu"),
                )
                if stage_mode != "raise-before-stash":
                    req.extra["slot_plan"] = plan
                if stage_mode == "raise-before-stash":
                    raise RuntimeError("stage exploded")
                req.latents = (
                    None if stage_mode == "missing-latents"
                    else torch.zeros((1, 1), dtype=torch.float32)
                )
                backend.last_req = req
                return req

        backend._stages = [("denoise", Stage())]
        return backend, mm

    @staticmethod
    def _meta():
        from omni_flow.control_flow.roles.role import RequestMeta
        return RequestMeta(session_id="parent-session", gc_id="parent-rid")

    async def test_stage_exception_before_plan_stash_releases_scratch(self):
        backend, mm = self._backend(stage_mode="raise-before-stash")
        stream = backend._run_backbone_generate(
            self._meta(), {"cond_input_ids": [1]},
        )
        with self.assertRaisesRegex(RuntimeError, "stage exploded"):
            await stream.__anext__()
        self.assertEqual(mm.released_refs, [
            ("child-owner", "branch-session"),
        ])

    async def test_wire_format_kv_branches_reach_slot_plan_boundary(self):
        backend, mm = self._backend(stage_mode="raise-before-stash")
        stream = backend._run_backbone_generate(
            self._meta(),
            {
                "cond_input_ids": [[1], [2]],
                "kv_branches": [
                    {"name": "cond", "prefix_len": 0},
                    {"name": "text_uncond", "prefix_len": 0},
                ],
            },
        )
        with self.assertRaisesRegex(RuntimeError, "stage exploded"):
            await stream.__anext__()
        self.assertEqual(mm.released_refs, [
            ("child-owner", "branch-session"),
        ])

    async def test_missing_latents_releases_scratch(self):
        backend, mm = self._backend(stage_mode="missing-latents")
        stream = backend._run_backbone_generate(
            self._meta(), {"cond_input_ids": [1]},
        )
        with self.assertRaisesRegex(RuntimeError, "latents is None"):
            await stream.__anext__()
        self.assertEqual(mm.released_refs, [
            ("child-owner", "branch-session"),
        ])

    async def test_release_failure_aborts_success_before_output_publish(self):
        backend, mm = self._backend(stage_mode="success")
        release = mm.release_tmp_cache

        def _release_then_fail(*args, **kwargs):
            release(*args, **kwargs)
            raise RuntimeError("release acknowledgement failed")

        mm.release_tmp_cache = _release_then_fail
        stream = backend._run_backbone_generate(
            self._meta(), {"cond_input_ids": [1]},
        )
        with self.assertRaises(ScratchReleaseError):
            await stream.__anext__()
        self.assertEqual(mm.released_refs, [
            ("child-owner", "branch-session"),
        ])
        self.assertIn(
            ("child-owner", "branch-session"),
            backend._scratch_release_quarantine,
        )

    async def test_success_drops_request_tensor_refs_before_yield(self):
        backend, _mm = self._backend(stage_mode="success")
        stream = backend._run_backbone_generate(
            self._meta(), {"cond_input_ids": [1]},
        )

        output = await stream.__anext__()

        self.assertIn("latent_handle", output)
        self.assertIsNone(backend.last_req.latents)
        self.assertEqual(backend.last_req.extra, {})

    async def test_release_failure_does_not_mask_stage_exception(self):
        backend, mm = self._backend(stage_mode="raise-before-stash")
        release = mm.release_tmp_cache

        def _release_then_fail(*args, **kwargs):
            release(*args, **kwargs)
            raise RuntimeError("release acknowledgement failed")

        mm.release_tmp_cache = _release_then_fail
        stream = backend._run_backbone_generate(
            self._meta(), {"cond_input_ids": [1]},
        )
        with self.assertRaisesRegex(RuntimeError, "stage exploded") as caught:
            await stream.__anext__()
        self.assertNotIsInstance(caught.exception, ScratchReleaseError)
        notes = " ".join(getattr(caught.exception, "__notes__", ()))
        self.assertIn("scratch cleanup failed", notes)
        self.assertEqual(mm.released_refs, [
            ("child-owner", "branch-session"),
        ])
        self.assertIn(
            ("child-owner", "branch-session"),
            backend._scratch_release_quarantine,
        )


class TestResidentPrefixSlotPlan(unittest.TestCase):
    def test_full_recompute_plan_splits_without_slot_overlap(self):
        import torch
        from omni_flow.compute_flow.diffusion.sglang_backend import SlotPlan

        full = SlotPlan(
            seq_lens=[10], extend_prefix_lens=[0], extend_seq_lens=[10],
            slot_ids=torch.arange(100, 110, dtype=torch.int32),
            req_pool_indices=[0], prefix_slot_ids=None, prefix_alloc=None,
            scratch_refs=[("rid-uncond-recompute", "session")],
        )
        cached = full.with_resident_prefix(6)
        self.assertEqual(cached.seq_lens, [10])
        self.assertEqual(cached.extend_prefix_lens, [6])
        self.assertEqual(cached.extend_seq_lens, [4])
        self.assertEqual(cached.prefix_slot_ids.tolist(), list(range(100, 106)))
        self.assertEqual(cached.slot_ids.tolist(), list(range(106, 110)))
        self.assertFalse(
            set(cached.prefix_slot_ids.tolist()) & set(cached.slot_ids.tolist())
        )
        self.assertEqual(
            cached.scratch_refs, [("rid-uncond-recompute", "session")]
        )

    def test_invalid_prefix_is_rejected(self):
        import torch
        from omni_flow.compute_flow.diffusion.sglang_backend import SlotPlan

        full = SlotPlan(
            seq_lens=[4], extend_prefix_lens=[0], extend_seq_lens=[4],
            slot_ids=torch.arange(4, dtype=torch.int32),
            req_pool_indices=[0], prefix_slot_ids=None, prefix_alloc=None,
        )
        with self.assertRaisesRegex(ValueError, "within"):
            full.with_resident_prefix(4)


class TestDynamicSuffixSplit(unittest.TestCase):
    def test_gen_trailing_is_excluded_from_llm_prefill(self):
        from omni_flow.compute_flow.preprocess.preprocess import (
            _split_prompt_ids_into_runs,
        )

        prompt_ids = list(range(12))
        runs = _split_prompt_ids_into_runs(
            prompt_ids,
            image_data=[], video_data=[], audio_data=[],
            modality_token_ids={},
            segments_override=[
                {"kind": "gen_trailing", "start": 7, "end": 12},
            ],
        )
        self.assertEqual(runs, [("text", 0, 7, None)])
        self.assertEqual(prompt_ids[7:], [7, 8, 9, 10, 11])

    def test_cond_image_prefix_is_kept_before_dynamic_suffix(self):
        from omni_flow.compute_flow.preprocess.preprocess import (
            _split_prompt_ids_into_runs,
        )

        runs = _split_prompt_ids_into_runs(
            list(range(16)),
            image_data=[], video_data=[], audio_data=[],
            modality_token_ids={},
            segments_override=[
                {"kind": "cond_vae_image", "start": 2, "end": 5,
                 "payload": "vae"},
                {"kind": "cond_vit_image", "start": 7, "end": 9,
                 "payload": "vit"},
                {"kind": "gen_trailing", "start": 11, "end": 16},
            ],
        )
        self.assertEqual(runs, [
            ("text", 0, 2, None),
            ("cond_vae_image", 2, 5, "vae"),
            ("text", 5, 7, None),
            ("cond_vit_image", 7, 9, "vit"),
            ("text", 9, 11, None),
        ])


class TestForwardSpecValidation(unittest.TestCase):
    def test_nonzero_prefix_requires_slot_metadata(self):
        from omni_flow.compute_flow.diffusion.llm_backbone import ForwardSpec

        spec = ForwardSpec(
            input_ids_meta=[{}], output_meta={}, slot_ids_meta=[{}],
            forward_mode="extend", batch_size=1,
            seq_lens=[6], extend_seq_lens=[2], extend_prefix_lens=[4],
            req_pool_indices=[0], prefix_slot_ids_meta=None,
        )
        with self.assertRaisesRegex(ValueError, "prefix_slot_ids_meta is missing"):
            spec.validate()


class TestConsumerIpcTopology(unittest.TestCase):
    def test_consumer_index_covers_pipeline_and_tensor_ranks(self):
        from omni_flow.compute_flow.diffusion.llm_backbone import (
            _rpc_consumer_index,
        )

        runner = SimpleNamespace(tp_rank=1, pp_rank=2, tp_size=4)
        self.assertEqual(_rpc_consumer_index(runner), 9)

    def test_output_writer_is_group_leader_of_last_pipeline_stage(self):
        from omni_flow.compute_flow.diffusion.llm_backbone import (
            _is_rpc_output_writer,
        )

        writer = SimpleNamespace(tp_rank=0, pp_rank=2, pp_size=3)
        earlier_stage = SimpleNamespace(tp_rank=0, pp_rank=1, pp_size=3)
        other_group_member = SimpleNamespace(tp_rank=1, pp_rank=2, pp_size=3)

        self.assertTrue(_is_rpc_output_writer(writer))
        self.assertFalse(_is_rpc_output_writer(earlier_stage))
        self.assertFalse(_is_rpc_output_writer(other_group_member))


class TestEngineSlotTranslation(unittest.TestCase):
    def test_dummy_page_offset_applied_without_mutating_actor_slots(self):
        import torch
        from omni_flow.compute_flow.diffusion.llm_backbone import _engine_slot_ids

        class Allocator:
            page_size = 4
            dummy_page_offset = 1

        class Runner:
            token_to_kv_pool_allocator = Allocator()

        actor_slots = torch.tensor([0, 1, 4, 5], dtype=torch.int32)
        engine_slots = _engine_slot_ids(actor_slots, Runner())
        self.assertEqual(engine_slots.tolist(), [4, 5, 8, 9])
        self.assertEqual(actor_slots.tolist(), [0, 1, 4, 5])

    def test_no_dummy_page_is_noop(self):
        import torch
        from omni_flow.compute_flow.diffusion.llm_backbone import _engine_slot_ids

        class Allocator:
            page_size = 4
            dummy_page_offset = 0

        class Runner:
            token_to_kv_pool_allocator = Allocator()

        actor_slots = torch.tensor([2, 3], dtype=torch.int32)
        self.assertIs(_engine_slot_ids(actor_slots, Runner()), actor_slots)

    def test_legacy_allocator_name_remains_supported(self):
        import torch
        from omni_flow.compute_flow.diffusion.llm_backbone import _engine_slot_ids

        class Allocator:
            page_size = 8
            dummy_page_offset = 2

        class Runner:
            kv_allocator = Allocator()

        actor_slots = torch.tensor([0, 7], dtype=torch.int32)
        self.assertEqual(
            _engine_slot_ids(actor_slots, Runner()).tolist(),
            [16, 23],
        )


if __name__ == "__main__":
    unittest.main()
