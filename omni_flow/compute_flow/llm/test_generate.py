"""
test_generate.py —— SglangBackend.generate() 纯单元测试（无 GPU / 无真 Engine）
==============================================================================

目的
----
``generate`` 的核心价值在于 **KV cache slot 的匹配 / 分配 / publish 簿记**，
这部分逻辑完全是 Python 数据流，不依赖 GPU 推理。本测试把
``SglangBackend`` 用 ``object.__new__`` 造出来（绕过会真起 sglang Engine 的
``__init__``），再注入两个 fake：

  * ``FakeMemoryManager`` —— 复刻 MemoryManager 的页匹配/分配/publish 契约：
      - ``history_info``：按 (session) 存 hash_ids 列表，``get_global_params``
        按 ``end_len`` 切片返回。
      - ``kv_cache``：以 page_id -> slot 的字典模拟 radix cache 命中。
        ``alloc_global_params_by_page_ids`` 按 page_id 命中返回 match_slots，
        未命中 + alloc_num 返回新分配的 unmatch_slots，并复刻 **同 req_id 幂等
        缓存**（第二次同 (req_id, name, page_ids) 调用原样返回第一次结果）。
      - ``publish_global_params`` 记录每次 publish 的 (page_ids, slots,
        prefix_len, end_len)，供断言。
  * ``FakeEngine`` —— ``async_generate`` 返回一个可异步迭代的脚本化输出流，
      每个 output 是 sglang 风格的 dict（meta_info / output_ids /
      output_extra_info.output_tensors）。

这样就能对 ``generate`` 的关键路径做**确定性**断言：
  - decode-only / extend / recompute / prefill 各帧类型的 slot 簿记；
  - BUG-46 capping + BUG-50 recompute 残页 slot 排序；
  - history_info 短读 fail-fast；
  - publish 的 page 序列与 session 偏移正确。

运行::

    source omni_flow/deploy/create_env.sh
    python3 -m pytest omni_flow/compute_flow/llm/test_generate.py -v
"""

import asyncio
import json
import math
import unittest
from typing import Any, Dict, List, Optional, Tuple

import torch

from omni_flow.compute_flow.llm.sglang_backend import (
    SglangBackend,
    SglangSessionJobData,
    PendingFlushData,
    SglangBackendException,
)
from omni_flow.control_flow.roles.session_lock import SessionLockManager
from omni_flow.control_flow.roles.role import RequestMeta
from omni_flow.compute_flow.utils.gen_page_ids import (
    gen_page_id,
    gen_page_ids,
    HISTORY_INPUT_IDS_KEY,
    HISTORY_INPUT_HASH_IDS_KEY,
)

PAGE_SIZE = 64


# ===========================================================================
# Fake MemoryManager
# ===========================================================================
class FakeMemoryManager:
    """复刻 generate 用到的 MemoryManager 子集，纯内存、确定性。"""

    def __init__(self, page_size: int = PAGE_SIZE):
        self.page_size = page_size
        # session_id -> List[int] (history_input_hash_ids 的逐 token 值)
        self._history: Dict[str, List[int]] = {}
        # 预置的 kv_cache 命中：page_id -> slot_id（模拟 radix cache / 跨机 transfer）
        self._kv_hit: Dict[int, int] = {}
        # alloc 幂等缓存：(name, req_id, page_ids_tuple) -> (match_slots, unmatch_slots)
        self._alloc_cache: Dict[Tuple, Tuple[List[int], List[int]]] = {}
        self._next_slot = 1000  # 新分配 slot 从这里发号
        # 记录所有 publish 调用，供断言
        self.publishes: List[Dict[str, Any]] = []
        # 记录所有 append_to_global_parameters 调用
        self.appends: List[Dict[str, Any]] = []

    # ---- 测试辅助：写入 history ---------------------------------------
    def seed_history(self, session_id: str, hash_ids: List[int]):
        self._history[session_id] = list(hash_ids)

    def seed_kv_hit(self, page_id: int, slot: int):
        self._kv_hit[page_id] = slot

    def _alloc_slot(self) -> int:
        s = self._next_slot
        self._next_slot += 1
        return s

    # ---- generate 调用的接口 ------------------------------------------
    def get_real_tensor(self, param_dict, flatten: bool = False):
        # 测试里 input_params 本就是 plain dict，原样返回
        return param_dict

    def wrap_output_for_return(self, param_dict: Dict[str, Any]):
        # 测试里不需要真 wrap，原样返回（run() 也直接读 plain dict）
        return dict(param_dict)

    def get_global_params(self, name, req_id, sub_names_list=None,
                          session_id=None, page_ids=None,
                          last_page_need_copy=True, start_len=None,
                          end_len=None, tensor_buffer=None, tolist=False):
        assert name == "history_info"
        hist = self._history.get(session_id, [])
        if end_len is not None:
            hist = hist[:end_len]
        return list(hist)

    def alloc_global_params_by_page_ids(self, name, paged_hash_ids, alloc_num,
                                        last_page_need_copy, req_id,
                                        session_id=None):
        key = (name, req_id, tuple(paged_hash_ids))
        if key in self._alloc_cache:
            m, u = self._alloc_cache[key]
            return list(m), list(u)

        # 命中前缀：从头开始连续命中 _kv_hit 中的 page_id
        match_slots: List[int] = []
        for pid in paged_hash_ids:
            if pid in self._kv_hit:
                match_slots.append(self._kv_hit[pid])
            else:
                break
        n_match = len(match_slots)
        # 未命中的 page 各分配一个新 slot
        unmatch_slots: List[int] = [self._alloc_slot()
                                    for _ in paged_hash_ids[n_match:]]
        # last_page_need_copy 额外加一个 copy slot
        if last_page_need_copy:
            unmatch_slots.append(self._alloc_slot())
        # alloc_num 额外空 slot
        unmatch_slots.extend(self._alloc_slot() for _ in range(alloc_num))

        self._alloc_cache[key] = (list(match_slots), list(unmatch_slots))
        return list(match_slots), list(unmatch_slots)

    def publish_global_params(self, name, session_id, req_id, page_ids, slots,
                              prefix_len, end_len):
        self.publishes.append(dict(
            name=name, session_id=session_id, req_id=req_id,
            page_ids=list(page_ids), slots=list(slots),
            prefix_len=prefix_len, end_len=end_len,
        ))

    def append_to_global_parameters(self, param_name, session_id, req_id,
                                    update_tensor_dict, start_idx=None):
        self.appends.append(dict(
            param_name=param_name, session_id=session_id, req_id=req_id,
            keys=list(update_tensor_dict.keys()), start_idx=start_idx,
        ))


# ===========================================================================
# Fake Engine
# ===========================================================================
class _AsyncList:
    def __init__(self, items):
        self._items = list(items)

    def __aiter__(self):
        self._it = iter(self._items)
        return self

    async def __anext__(self):
        try:
            return next(self._it)
        except StopIteration:
            raise StopAsyncIteration


class _FakeTokenizerManager:
    def __init__(self):
        self.aborted: List[str] = []

    def abort_request(self, rid):
        self.aborted.append(rid)


class FakeEngine:
    """async_generate 返回脚本化输出流。"""

    def __init__(self, outputs: List[Dict[str, Any]]):
        self._outputs = outputs
        self.tokenizer_manager = _FakeTokenizerManager()
        self.calls: List[Dict[str, Any]] = []

    async def async_generate(self, input_ids, sampling_params,
                             input_extra_infos, stream, rid,
                             data_parallel_rank):
        self.calls.append(dict(
            sampling_params=dict(sampling_params),
            input_extra_infos=input_extra_infos,
            rid=rid,
        ))
        return _AsyncList(self._outputs)


# ===========================================================================
# Output builders
# ===========================================================================
def make_output(output_ids: List[int], prefill_len: int,
                completion_tokens: int, finish: bool,
                hash_ids: Optional[List[int]] = None,
                text: str = "", prev_completion: int = 0) -> Dict[str, Any]:
    """构造一个 sglang 风格 output dict。

    契约（与真 engine 对齐）：
      * ``output_extra_info.output_tensors`` 是**累积**张量（从 decode 起点 0
        到 ``completion_tokens``），generate 内部按 ``output_start:output_start+
        output_len`` 切出本回调的 delta。因此这里传入的 ``output_ids`` 是**到目前
        为止的全部 decode token**（累积，长度 == completion_tokens）。
      * ``output["output_ids"]`` 是本回调**新增**的 delta（长度 == output_len ==
        completion_tokens - prev_completion）。

    Args:
        output_ids:      累积 decode token id 列表（长度 == completion_tokens）。
        prev_completion: 上一回调结束时的 completion_tokens（= 本回调 output_start）。
                         单回调场景默认 0。
    """
    assert len(output_ids) == completion_tokens, (
        f"output_ids (cumulative) len {len(output_ids)} != completion_tokens {completion_tokens}"
    )
    if hash_ids is None:
        hash_ids = list(output_ids)
    # 累积张量
    tensors = {
        HISTORY_INPUT_IDS_KEY: torch.tensor(output_ids, dtype=torch.int32).view(-1, 1),
        HISTORY_INPUT_HASH_IDS_KEY: torch.tensor(hash_ids, dtype=torch.int32).view(-1, 1),
    }
    # 本回调 delta
    delta_ids = list(output_ids[prev_completion:completion_tokens])
    finish_reason = {"type": "stop", "message": ""} if finish else None
    return {
        "text": text,
        "output_ids": delta_ids,
        "meta_info": {
            "finish_reason": finish_reason,
            "completion_tokens": completion_tokens,
            "prompt_tokens": prefill_len,
        },
        "output_extra_info": {"output_tensors": tensors},
    }


# ===========================================================================
# Backend factory
# ===========================================================================
def make_backend(mm: FakeMemoryManager, engine: FakeEngine,
                 name: str = "llm",
                 trigger_token_map: Optional[Dict[int, str]] = None) -> SglangBackend:
    """绕过 __init__ 造一个最小可用的 SglangBackend。"""
    be = object.__new__(SglangBackend)
    # session lock 基础设施（来自 SessionLockManager mixin）
    slm = SessionLockManager()
    be.session_job_locks = slm.session_job_locks
    be.session_job_data = slm.session_job_data
    be.session_job_last_access = slm.session_job_last_access
    be.session_job_lock_meta_lock = slm.session_job_lock_meta_lock
    be.get_session_lock = slm.get_session_lock

    be.memory_manager = mm
    be.engine = engine
    be.name = name
    be.stream = True

    # server_args.page_size
    class _SA:
        page_size = PAGE_SIZE
    be.server_args = _SA()

    be.history_input_ids_key = HISTORY_INPUT_IDS_KEY
    be.history_input_hash_ids_key = HISTORY_INPUT_HASH_IDS_KEY
    # 我们让 input_keys / server_output_keys 都包含 ids/hash_ids，
    # 这样 global_params_tensor_dict 会累积它们。
    be.input_keys = [HISTORY_INPUT_IDS_KEY, HISTORY_INPUT_HASH_IDS_KEY]
    be.server_output_keys = [HISTORY_INPUT_IDS_KEY, HISTORY_INPUT_HASH_IDS_KEY]
    be._trigger_token_map = trigger_token_map or {}
    be._trigger_finish_reason_prefix = "trigger_to_"
    return be


def run_generate(be: SglangBackend, meta: RequestMeta,
                 input_params: Dict[str, Any]) -> List[Dict[str, Any]]:
    """同步驱动 generate 异步生成器，收集所有 yield 的 dict。"""
    async def _drive():
        out = []
        async for r in be.generate(meta=meta, input_params=input_params):
            out.append(r)
        return out
    return asyncio.new_event_loop().run_until_complete(_drive())


def make_meta(session_id: str, rid: str,
              config_from_graph: Optional[Dict] = None) -> RequestMeta:
    return RequestMeta(
        session_id=session_id, dp_room=0, rid=rid,
        meta={}, user_meta={},
        config_from_graph=config_from_graph or {},
    )


def seed_prefix_kv(mm: FakeMemoryManager, hash_ids: List[int], prefix_len: int,
                   page_size: int = PAGE_SIZE):
    """把 [0, prefix_len) 对应的所有整页 + 残页 page_id 预置为 kv_cache 命中。

    用于模拟 prefill 角色已 publish + decode 角色 preload 完成的状态，
    让 decode 角色的 PD 契约校验（整页 + 残页都必须 HIT）通过。
    """
    prefix_full_page_count = prefix_len // page_size
    prefix_full_hash = hash_ids[: prefix_full_page_count * page_size]
    paged = gen_page_ids(prefix_full_hash, page_size)
    for pid in paged:
        if pid not in mm._kv_hit:
            mm.seed_kv_hit(pid, mm._alloc_slot())
    # 残页
    remainder = hash_ids[prefix_full_page_count * page_size: prefix_len]
    if remainder:
        rem_pid = gen_page_id(paged[-1] if paged else None, remainder)
        if rem_pid not in mm._kv_hit:
            mm.seed_kv_hit(rem_pid, mm._alloc_slot())


# ===========================================================================
# Tests
# ===========================================================================
class TestFrameTyping(unittest.TestCase):
    """帧类型识别（_is_recompute_frame / _is_intermediate_frame / prefill）。"""

    def test_recompute_frame_suppresses_token(self):
        # recompute 帧：无 need_decode + extend_len>0，max_new_tokens=0。
        # 引擎吐 1 个假 token，必须从输出帧剔除（output_len 归零），
        # generate 不应 yield 任何 token 帧，但应正常结束。
        mm = FakeMemoryManager()
        # 历史里有 100 个 token（prefill_len = prefix(0)+extend(100)）
        hist = list(range(1, 101))
        mm.seed_history("s", hist)
        # 引擎吐一个假 token（completion_tokens=1）然后 finish
        eng = FakeEngine([
            make_output([999], prefill_len=100, completion_tokens=1, finish=True),
        ])
        be = make_backend(mm, eng)
        meta = make_meta("s", "rc0")
        ip = {
            "prefix_len": 0,
            "extend_len": 100,
            "max_new_tokens": 0,
            # 注意：recompute 帧没有 need_decode 字段
            "sampling_params": json.dumps({"max_new_tokens": 0}),
        }
        outs = run_generate(be, meta, ip)
        # recompute 帧不向 entry 发任何 token / finish 帧
        self.assertEqual(outs, [], f"recompute frame should yield nothing, got {outs}")
        # 但 engine 被正常 abort（finally）
        self.assertIn("rc0", eng.tokenizer_manager.aborted)

    def test_prefill_role_via_config_from_graph(self):
        # as_llm_prefill=True 应被识别为 prefill 角色，sampling 固定 max_new_tokens=1
        mm = FakeMemoryManager()
        hist = list(range(1, 11))
        mm.seed_history("s", hist)
        eng = FakeEngine([
            make_output([42], prefill_len=10, completion_tokens=1, finish=True),
        ])
        be = make_backend(mm, eng, name="some_other_name")
        meta = make_meta("s", "pf0", config_from_graph={"as_llm_prefill": True})
        ip = {
            "prefix_len": 0,
            "extend_len": 10,
            "max_new_tokens": 4,
            "need_decode": True,
            "sampling_params": json.dumps({"max_new_tokens": 4, "temperature": 0}),
        }
        run_generate(be, meta, ip)
        # engine 收到的 sampling_params.max_new_tokens 必须被强制为 1
        self.assertEqual(len(eng.calls), 1)
        self.assertEqual(eng.calls[0]["sampling_params"]["max_new_tokens"], 1)


class TestHistoryConsistency(unittest.TestCase):
    """history_info 长度校验。"""

    def test_short_read_fail_fast(self):
        # history 实际只有 50，但 prefill_len 要求 100 → 必须 fail-fast 抛错
        mm = FakeMemoryManager()
        mm.seed_history("s", list(range(1, 51)))  # 只有 50
        eng = FakeEngine([])
        be = make_backend(mm, eng)
        meta = make_meta("s", "short0")
        ip = {
            "prefix_len": 0,
            "extend_len": 100,
            "max_new_tokens": 0,
            "sampling_params": json.dumps({"max_new_tokens": 0}),
        }
        with self.assertRaises(SglangBackendException):
            run_generate(be, meta, ip)
        # engine 从未被调用（在 alloc 之前就 fail）
        self.assertEqual(len(eng.calls), 0)


class TestDecodeOnlyPublish(unittest.TestCase):
    """普通 decode 帧：prefix 整页全 HIT，decode 产生新页时 publish。"""

    def test_decode_publishes_full_page(self):
        # prefix_len = 64 (整一页), 已 HIT；extend_len=0; max_new_tokens 让
        # decode 产生足够 token 跨越下一页边界，验证 publish。
        # prefill_len=64, decode 产 70 个 token → 第 128 token 处触发 1 次 page publish。
        page = PAGE_SIZE
        hist = list(range(1, page + 1))  # 64 个 token = prefix 一整页
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        seed_prefix_kv(mm, hist, prefix_len=page)
        # decode 输出：一次回调吐 70 个 token，completion_tokens=70
        dec_ids = list(range(5000, 5070))
        eng = FakeEngine([
            make_output(dec_ids, prefill_len=page, completion_tokens=70, finish=True),
        ])
        be = make_backend(mm, eng)
        meta = make_meta("s", "dec0")
        ip = {
            "prefix_len": page,
            "extend_len": 0,
            "max_new_tokens": 70,
            "need_decode": True,
            "sampling_params": json.dumps({"max_new_tokens": 70, "temperature": 0}),
        }
        outs = run_generate(be, meta, ip)
        # 应 yield 70 个 token 帧（最后一个带 finish）
        token_frames = [o for o in outs if "output_tokens" in o]
        self.assertEqual(len(token_frames), 70)
        self.assertTrue(outs[-1].get("finish"))
        # decode 跨越第 2 页边界（64->128），至少 publish 了 1 个 decode 页
        decode_pub = [p for p in mm.publishes if p["prefix_len"] >= page]
        self.assertGreaterEqual(len(decode_pub), 1,
                                f"expected >=1 decode page publish, got {mm.publishes}")


class TestBug46Capping(unittest.TestCase):
    """BUG-46 capping + BUG-50 recompute 残页 slot 排序。"""

    def test_capping_recompute_remainder_slot_appended(self):
        # 构造：recompute 帧，prefix_len=64（1 整页），extend 跨到部分第二页，
        # 且第二页（extend 整页）在 kv_cache 中"恰好命中"（来自上轮 session），
        # 触发 match_slots > prefix_full_page_count 的 capping。
        # 再加 prefix 残页 → 走 BUG-50 的 append 分支。
        page = PAGE_SIZE
        # prefill_len = 64*2 + 20 = 148: prefix=80(1整页+16残), extend=68
        # 让 prefix_full_page_count=1, 有 prefix 残页(16)
        prefix_len = 80
        prefill_len = 148
        hist = list(range(1, prefill_len + 1))
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        # 命中 prefix 第一整页 + extend 的第二整页（capping 触发点）
        prefix_full = hist[:page]
        prefix_paged = gen_page_ids(prefix_full, page)
        # all_full_paged = prefix_paged (1) + extend_paged (1, 第二整页 [64:128])
        extend_full = hist[page: 2 * page]
        extend_paged = gen_page_ids(extend_full, page,
                                    pre_page_id=prefix_paged[-1])
        # 命中两整页（prefix 1 + extend 1）→ match_slots=2 > prefix_full_page_count=1
        mm.seed_kv_hit(prefix_paged[0], mm._alloc_slot())
        mm.seed_kv_hit(extend_paged[0], mm._alloc_slot())
        # prefix 残页（[64:80]）也必须命中：recompute 帧虽豁免 PD 契约 assert，
        # 但仍走 generic else 分支 assert(match_slots2==1)，故残页 page_id 必须 HIT。
        rem_hash = hist[page:prefix_len]  # [64:80]
        rem_pid = gen_page_id(prefix_paged[-1], rem_hash)
        mm.seed_kv_hit(rem_pid, mm._alloc_slot())
        eng = FakeEngine([
            make_output([777], prefill_len=prefill_len, completion_tokens=1, finish=True),
        ])
        be = make_backend(mm, eng)
        meta = make_meta("s", "cap0")
        ip = {
            "prefix_len": prefix_len,
            "extend_len": prefill_len - prefix_len,  # 68
            "max_new_tokens": 0,
            # recompute 帧：无 need_decode
            "sampling_params": json.dumps({"max_new_tokens": 0}),
        }
        # 不应抛错；capping + BUG-50 排序 + recompute 豁免应全部走通
        outs = run_generate(be, meta, ip)
        self.assertEqual(outs, [])  # recompute 帧无输出
        # 验证 engine 真被调用（说明 slot 簿记没在 assert 处崩）
        self.assertEqual(len(eng.calls), 1)
        # 验证传给 engine 的 slots 数量 = match(2) + unmatch（capping 后重排）
        slots = eng.calls[0]["input_extra_infos"]["omni_flow"]["slots"]
        self.assertGreater(len(slots), 0)

    def test_bug50_remainder_slot_ordering(self):
        """直接验证 BUG-50：recompute+capping 时残页 slot 必须 append 到末尾，
        而非 prepend 到 unmatch_slots[0]。

        手法：用一个可控的 FakeMemoryManager，使 alloc 返回**确定可识别**的
        slot 号，然后断言传给 engine 的 ``slots`` 列表里残页 copy_slot
        位于末尾（紧邻 match_slots 之后是 capping 出来的 extra_matched slot）。
        """
        page = PAGE_SIZE
        prefix_len = 80          # 1 整页(64) + 残页(16)
        prefill_len = 148        # extend 68 = 第二整页(64) + 残余(4)
        hist = list(range(1, prefill_len + 1))
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)

        prefix_full = hist[:page]
        prefix_paged = gen_page_ids(prefix_full, page)
        extend_full = hist[page: 2 * page]
        extend_paged = gen_page_ids(extend_full, page, pre_page_id=prefix_paged[-1])
        # 用易识别的固定 slot 号
        PREFIX_SLOT = 10
        EXTEND_SLOT = 11   # 这是 capping 会被移到 unmatch 的 extra_matched slot
        REM_SLOT = 12
        mm.seed_kv_hit(prefix_paged[0], PREFIX_SLOT)
        mm.seed_kv_hit(extend_paged[0], EXTEND_SLOT)
        rem_hash = hist[page:prefix_len]
        rem_pid = gen_page_id(prefix_paged[-1], rem_hash)
        mm.seed_kv_hit(rem_pid, REM_SLOT)

        eng = FakeEngine([
            make_output([777], prefill_len=prefill_len, completion_tokens=1, finish=True),
        ])
        be = make_backend(mm, eng)
        meta = make_meta("s", "bug50")
        ip = {
            "prefix_len": prefix_len,
            "extend_len": prefill_len - prefix_len,
            "max_new_tokens": 0,
            "sampling_params": json.dumps({"max_new_tokens": 0}),
        }
        run_generate(be, meta, ip)
        slots = eng.calls[0]["input_extra_infos"]["omni_flow"]["slots"]
        # slots = match_slots + unmatch_slots（之后受 effective_slot_budget 末尾截断）
        #
        # 修复版（append 分支）：
        #   unmatch_slots = [EXTEND_SLOT(capped)] + new_slots + [REM_SLOT]
        #   → slots = [PREFIX_SLOT, EXTEND_SLOT, *new, REM_SLOT]
        #   预算截断把末尾的 REM_SLOT（多余的 matched 残页）丢掉——这是对齐安全的，
        #   引擎改为把残页重算进 COW copy slot。
        # 旧版（buggy prepend 分支）：
        #   unmatch_slots = [REM_SLOT] + [EXTEND_SLOT(capped)] + new_slots
        #   → slots = [PREFIX_SLOT, REM_SLOT, EXTEND_SLOT, *new]
        #   截断丢掉末尾的真实 decode slot，且 EXTEND_SLOT 不再紧邻 match → 整列错位。
        #
        # 关键判别：slots[1] 必须是 capped extend slot（对齐 page[prefix_full+j]），
        # 而不是被 prepend 上来的残页 slot。
        self.assertEqual(slots[0], PREFIX_SLOT,
                         f"match slot should lead, got {slots}")
        self.assertEqual(slots[1], EXTEND_SLOT,
                         f"BUG-50: capped extend slot must immediately follow the "
                         f"prefix match slot to stay aligned with page[prefix_full+j]; "
                         f"a prepended remainder slot here would mean the buggy "
                         f"ordering. got {slots}")
        # 残页 slot 绝不能出现在 unmatch_slots[0]（= slots[1]）这个对齐敏感位置
        self.assertNotEqual(slots[1], REM_SLOT,
                            f"remainder slot must NOT be prepended, got {slots}")


# ===========================================================================
# BUG-52: capping append branch must cover non-recompute extend frames too
# ===========================================================================
class TestBug52Capping(unittest.TestCase):
    """BUG-52 (commit 0f6e072 "fix zmq for concurrency" — sglang_backend.py 改动):

    capping 分支条件由 ``_capped_extra_matched and _is_recompute_frame`` 放宽为
    仅 ``_capped_extra_matched`` —— 普通 (非 recompute) extend 帧在 capping
    触发时,残页 slot 也必须 append 到末尾,而不是 prepend 到 unmatch_slots[0]。

    旧条件下,普通 extend 帧 + 命中 extend 整页(capping) + prefix 残页 的组合
    会走 prepend 分支,导致 extra_matched[j] 与 unmatch_slots[j] 错位一格,
    引擎按 slots[pos//page_size] 写入 KV 时与 publish 期望的 page_id 不一致,
    引发 _flush_pending_decode "page_id mismatch" 报错。
    """

    def _build(self, max_new_tokens: int, completion_tokens: int,
               output_ids: List[int]):
        """构造场景:non-recompute extend 帧 + capping + prefix 残页。

        - prefix_len=80 = 1 整页(64) + 残页(16)
        - prefill_len=148, extend=68 = 第二整页(64) + 残余(4)
        - 命中 prefix[0], extend[0], prefix 残页 → match_slots=2 > prefix_full_page_count=1
          → capping; 同时 prefix 残页 HIT 满足 PD 契约 (match_slots2 == 1)。
        """
        page = PAGE_SIZE
        prefix_len = 80
        prefill_len = 148
        hist = list(range(1, prefill_len + 1))
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)

        prefix_full = hist[:page]
        prefix_paged = gen_page_ids(prefix_full, page)
        extend_full = hist[page: 2 * page]
        extend_paged = gen_page_ids(extend_full, page,
                                    pre_page_id=prefix_paged[-1])

        PREFIX_SLOT = 10
        EXTEND_SLOT = 11   # capping 后被移到 unmatch_slots 的 extra_matched slot
        REM_SLOT = 12      # prefix 残页 slot,旧 buggy 路径下会被 prepend 到 unmatch_slots[0]
        mm.seed_kv_hit(prefix_paged[0], PREFIX_SLOT)
        mm.seed_kv_hit(extend_paged[0], EXTEND_SLOT)
        rem_hash = hist[page:prefix_len]
        rem_pid = gen_page_id(prefix_paged[-1], rem_hash)
        mm.seed_kv_hit(rem_pid, REM_SLOT)

        eng = FakeEngine([
            make_output(output_ids, prefill_len=prefill_len,
                        completion_tokens=completion_tokens, finish=True),
        ])
        be = make_backend(mm, eng)
        meta = make_meta("s", "bug52")
        ip = {
            "prefix_len": prefix_len,
            "extend_len": prefill_len - prefix_len,
            "max_new_tokens": max_new_tokens,
            "need_decode": True,   # 关键:非 recompute 帧
            "sampling_params": json.dumps({"max_new_tokens": max_new_tokens,
                                            "temperature": 0}),
        }
        return be, mm, eng, ip, meta, PREFIX_SLOT, EXTEND_SLOT, REM_SLOT

    def test_non_recompute_capping_appends_remainder_slot(self):
        """关键断言:普通 extend 帧 + capping 时,slots[1] 必须是 capped extend
        slot,与 page[prefix_full+j] 对齐;残页 slot 绝不能 prepend 到 unmatch_slots[0]
        (即 slots[1])。"""
        be, mm, eng, ip, meta, PREFIX_SLOT, EXTEND_SLOT, REM_SLOT = self._build(
            max_new_tokens=1, completion_tokens=1, output_ids=[9001])
        run_generate(be, meta, ip)

        self.assertEqual(len(eng.calls), 1)
        slots = eng.calls[0]["input_extra_infos"]["omni_flow"]["slots"]
        # 修复后:slots = [PREFIX_SLOT(match), EXTEND_SLOT(capped), *new, REM_SLOT]
        self.assertEqual(slots[0], PREFIX_SLOT,
                         f"prefix match slot leads, got {slots}")
        self.assertEqual(slots[1], EXTEND_SLOT,
                         f"BUG-52: non-recompute capping must also append remainder; "
                         f"slots[1] should be capped EXTEND_SLOT={EXTEND_SLOT}, "
                         f"got {slots[1]} (full slots={slots})")
        self.assertNotEqual(slots[1], REM_SLOT,
                            f"BUG-52: remainder slot must NOT be prepended for "
                            f"non-recompute capping frames, got {slots}")

    def test_non_recompute_capping_engine_succeeds(self):
        """整链路冒烟:普通 extend 帧 + capping 不应在 slot 簿记环节抛错,
        engine 被正常调用、token 帧正常 yield、finish 正确合并。"""
        be, mm, eng, ip, meta, PREFIX_SLOT, EXTEND_SLOT, REM_SLOT = self._build(
            max_new_tokens=1, completion_tokens=1, output_ids=[9002])
        outs = run_generate(be, meta, ip)
        # 普通 decode 帧应 yield 1 个 token 帧并带 finish
        tok_frames = [o for o in outs if "output_tokens" in o]
        self.assertEqual(len(tok_frames), 1, f"got outs={outs}")
        self.assertEqual(tok_frames[0]["output_tokens"], [9002])
        self.assertTrue(tok_frames[-1].get("finish"),
                        f"finish should merge into last token frame, got {outs}")
        # engine abort 在 finally 中触发
        self.assertIn("bug52", eng.tokenizer_manager.aborted)

    def test_recompute_capping_still_appends(self):
        """回归保护:recompute + capping 也仍走 append 分支(旧条件原本就覆盖,
        放宽后该路径必须保持原行为)。与 TestBug46Capping.test_bug50_*
        互补:这里额外断言 slots 末尾的残页位置不变。"""
        page = PAGE_SIZE
        prefix_len = 80
        prefill_len = 148
        hist = list(range(1, prefill_len + 1))
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        prefix_paged = gen_page_ids(hist[:page], page)
        extend_paged = gen_page_ids(hist[page: 2 * page], page,
                                    pre_page_id=prefix_paged[-1])
        PREFIX_SLOT = 20
        EXTEND_SLOT = 21
        REM_SLOT = 22
        mm.seed_kv_hit(prefix_paged[0], PREFIX_SLOT)
        mm.seed_kv_hit(extend_paged[0], EXTEND_SLOT)
        rem_pid = gen_page_id(prefix_paged[-1], hist[page:prefix_len])
        mm.seed_kv_hit(rem_pid, REM_SLOT)
        eng = FakeEngine([
            make_output([0], prefill_len=prefill_len, completion_tokens=1, finish=True),
        ])
        be = make_backend(mm, eng)
        meta = make_meta("s", "bug52rc")
        ip = {
            "prefix_len": prefix_len,
            "extend_len": prefill_len - prefix_len,
            "max_new_tokens": 0,
            # recompute 帧:无 need_decode
            "sampling_params": json.dumps({"max_new_tokens": 0}),
        }
        run_generate(be, meta, ip)
        slots = eng.calls[0]["input_extra_infos"]["omni_flow"]["slots"]
        # 仍然 append:slots[1] == EXTEND_SLOT,不是 REM_SLOT
        self.assertEqual(slots[1], EXTEND_SLOT,
                         f"recompute+capping must keep append behavior, got {slots}")
        self.assertNotEqual(slots[1], REM_SLOT,
                            f"recompute+capping must not prepend remainder, got {slots}")


# ===========================================================================
# Batch A: frame typing edges, history truncation, BUG-21 alloc skip
# ===========================================================================
class TestFrameTypingEdges(unittest.TestCase):
    def test_intermediate_frame_not_streamed(self):
        # 中间帧：max_new_tokens=0 且有 need_decode（区别于 recompute 帧——后者
        # 无 need_decode）。引擎吐假 token，但中间帧不把它流到 entry，且 finish
        # 也不发给前端。它仍真做 prefill（_is_recompute_frame=False，不 suppress）。
        page = PAGE_SIZE
        hist = list(range(1, page + 1))  # prefix=0, extend=64 一整页
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        eng = FakeEngine([
            make_output([888], prefill_len=page, completion_tokens=1, finish=True),
        ])
        be = make_backend(mm, eng)
        meta = make_meta("s", "im0")
        ip = {
            "prefix_len": 0,
            "extend_len": page,
            "max_new_tokens": 0,
            "need_decode": True,   # 有 need_decode → 不是 recompute 帧
            "sampling_params": json.dumps({"max_new_tokens": 0}),
        }
        outs = run_generate(be, meta, ip)
        # 中间帧不向 entry 发任何 token / finish 帧
        self.assertEqual(outs, [], f"intermediate frame should yield nothing, got {outs}")
        self.assertIn("im0", eng.tokenizer_manager.aborted)

    def test_prefill_role_by_name(self):
        # name == "llm_prefill" 直接判定为 prefill 角色
        mm = FakeMemoryManager()
        mm.seed_history("s", list(range(1, 11)))
        eng = FakeEngine([
            make_output([7], prefill_len=10, completion_tokens=1, finish=True),
        ])
        be = make_backend(mm, eng, name="llm_prefill")
        meta = make_meta("s", "pfn0")
        ip = {
            "prefix_len": 0,
            "extend_len": 10,
            "max_new_tokens": 5,
            "need_decode": True,
            "sampling_params": json.dumps({"max_new_tokens": 5, "temperature": 0}),
        }
        outs = run_generate(be, meta, ip)
        # prefill 角色 sampling 强制为 1
        self.assertEqual(eng.calls[0]["sampling_params"]["max_new_tokens"], 1)
        # max_new_tokens=5 > 1 → 输出帧带 max_new_tokens = 5-1 = 4
        tok_frames = [o for o in outs if "output_tokens" in o]
        self.assertEqual(len(tok_frames), 1)
        self.assertEqual(tok_frames[0].get("max_new_tokens"), 4)

    def test_prefill_role_max_new_tokens_one_omits_field(self):
        # prefill 角色 max_new_tokens<=1 时不写 max_new_tokens 字段
        # （下游 OR-group 缺字段 → decode 不接力）。
        mm = FakeMemoryManager()
        mm.seed_history("s", list(range(1, 11)))
        eng = FakeEngine([
            make_output([7], prefill_len=10, completion_tokens=1, finish=True),
        ])
        be = make_backend(mm, eng, name="llm_prefill")
        meta = make_meta("s", "pf1")
        ip = {
            "prefix_len": 0,
            "extend_len": 10,
            "max_new_tokens": 1,
            "need_decode": True,
            "sampling_params": json.dumps({"max_new_tokens": 1, "temperature": 0}),
        }
        outs = run_generate(be, meta, ip)
        tok_frames = [o for o in outs if "output_tokens" in o]
        self.assertEqual(len(tok_frames), 1)
        self.assertNotIn("max_new_tokens", tok_frames[0],
                         f"prefill role with max_new_tokens<=1 must omit field, got {tok_frames[0]}")


class TestHistoryTruncation(unittest.TestCase):
    def test_long_read_truncates(self):
        # history 比 prefill_len 多（多写）→ 截断到 prefill_len，正常继续。
        page = PAGE_SIZE
        # prefill_len=64，但 history 有 100 个
        hist = list(range(1, 101))
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        seed_prefix_kv(mm, hist[:page], prefix_len=page)
        eng = FakeEngine([
            make_output([5001], prefill_len=page, completion_tokens=1, finish=True),
        ])
        be = make_backend(mm, eng)
        meta = make_meta("s", "long0")
        ip = {
            "prefix_len": page,
            "extend_len": 0,
            "max_new_tokens": 1,
            "need_decode": True,
            "sampling_params": json.dumps({"max_new_tokens": 1, "temperature": 0}),
        }
        # 不应抛错：截断到 prefill_len=64 后正常走 decode-only
        outs = run_generate(be, meta, ip)
        tok_frames = [o for o in outs if "output_tokens" in o]
        self.assertEqual(len(tok_frames), 1)
        # engine 收到 prefill_len=64
        self.assertEqual(
            eng.calls[0]["input_extra_infos"]["omni_flow"]["prefill_len"], page)


class TestAllocSkip(unittest.TestCase):
    def test_decode_only_prefix_smaller_than_page(self):
        # BUG-21: prefix_len=20 < page_size → all_full_paged_hash_ids 为空，
        # 第一次 alloc 被跳过（避免缓存污染），整条链路应正常走通。
        hist = list(range(1, 21))  # 20 个 token，prefix=20 < 64
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        # prefix_full_page_count=0 → 无整页校验；残页 page_id 需 HIT（decode 角色契约）
        rem_pid = gen_page_id(None, hist[:20])
        mm.seed_kv_hit(rem_pid, mm._alloc_slot())
        eng = FakeEngine([
            make_output([6001, 6002], prefill_len=20, completion_tokens=2, finish=True),
        ])
        be = make_backend(mm, eng)
        meta = make_meta("s", "as0")
        ip = {
            "prefix_len": 20,
            "extend_len": 0,
            "max_new_tokens": 2,
            "need_decode": True,
            "sampling_params": json.dumps({"max_new_tokens": 2, "temperature": 0}),
        }
        outs = run_generate(be, meta, ip)
        tok_frames = [o for o in outs if "output_tokens" in o]
        self.assertEqual(len(tok_frames), 2)
        self.assertTrue(outs[-1].get("finish"))


# ===========================================================================
# Batch B: PD contract asserts + partial prefix hit (else branch)
# ===========================================================================
class TestPDContract(unittest.TestCase):
    def test_decode_missing_prefix_full_page_asserts(self):
        # decode 角色（非 prefill / 非 recompute）的 prefix 整页未 HIT → 必 assert。
        page = PAGE_SIZE
        hist = list(range(1, 2 * page + 1))  # prefix=128 = 2 整页
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        # 故意不 seed 任何 kv_hit → match_slots=0 < prefix_full_page_count=2
        eng = FakeEngine([])
        be = make_backend(mm, eng)
        meta = make_meta("s", "pd_miss")
        ip = {
            "prefix_len": 2 * page,
            "extend_len": 0,
            "max_new_tokens": 1,
            "need_decode": True,
            "sampling_params": json.dumps({"max_new_tokens": 1}),
        }
        with self.assertRaises(AssertionError):
            run_generate(be, meta, ip)
        self.assertEqual(len(eng.calls), 0)

    def test_decode_missing_remainder_page_asserts(self):
        # prefix 整页全 HIT，但 prefix 残页未 HIT → decode 角色契约 assert（match_slots2==1）。
        page = PAGE_SIZE
        prefix_len = page + 20  # 1 整页 + 20 残页
        hist = list(range(1, prefix_len + 1))
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        # 只 seed 整页，不 seed 残页
        prefix_paged = gen_page_ids(hist[:page], page)
        mm.seed_kv_hit(prefix_paged[0], mm._alloc_slot())
        eng = FakeEngine([])
        be = make_backend(mm, eng)
        meta = make_meta("s", "pd_rem")
        ip = {
            "prefix_len": prefix_len,
            "extend_len": 0,
            "max_new_tokens": 1,
            "need_decode": True,
            "sampling_params": json.dumps({"max_new_tokens": 1}),
        }
        with self.assertRaises(AssertionError):
            run_generate(be, meta, ip)


class TestPartialPrefixHit(unittest.TestCase):
    """关于 prefix 部分命中的当前行为记录。

    注意：line 922 的 ``assert len(match_slots) >= prefix_full_page_count`` 是
    **无条件**的（对所有帧类型生效，包括 recompute），且在 BUG-46 capping 之前
    执行。capping 只会把 match_slots 下调到恰好 == prefix_full_page_count，
    因此 line 977 的 ``if len(match_slots) >= prefix_full_page_count`` 永远为真，
    line 1139 的 else 分支（"prefix 整页未全部命中"）在当前代码下**不可达**。

    这两条测试固化该不变量：任何 prefix 整页 MISS 都在 922 处 fail，
    永远不会走进 else 分支去下调 prefix_len/extend_len。
    """

    def test_partial_prefix_hit_asserts_even_for_recompute(self):
        # recompute 帧（豁免后面的 PD 契约），prefix=128(2整页) 只命中第 1 页 →
        # 仍在 line 922 无条件 assert 处 fail。
        page = PAGE_SIZE
        prefix_len = 2 * page   # 128
        prefill_len = 3 * page  # 192 (extend=64)
        hist = list(range(1, prefill_len + 1))
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        # 只命中 prefix 第一整页
        prefix_paged = gen_page_ids(hist[:prefix_len], page)
        mm.seed_kv_hit(prefix_paged[0], mm._alloc_slot())
        eng = FakeEngine([])
        be = make_backend(mm, eng)
        meta = make_meta("s", "pp0")
        ip = {
            "prefix_len": prefix_len,
            "extend_len": prefill_len - prefix_len,
            "max_new_tokens": 0,
            "sampling_params": json.dumps({"max_new_tokens": 0}),
        }
        with self.assertRaises(AssertionError):
            run_generate(be, meta, ip)
        self.assertEqual(len(eng.calls), 0,
                         "must fail before engine call (line 922 guard)")

    def test_full_prefix_hit_recompute_runs(self):
        # 对照：prefix 整页全部命中时 recompute 帧正常走通（不触发 922 assert，
        # prefix_len/extend_len 保持不变）。
        page = PAGE_SIZE
        prefix_len = 2 * page   # 128
        prefill_len = 3 * page  # 192
        hist = list(range(1, prefill_len + 1))
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        # 命中 prefix 两整页
        prefix_paged = gen_page_ids(hist[:prefix_len], page)
        for pid in prefix_paged:
            mm.seed_kv_hit(pid, mm._alloc_slot())
        eng = FakeEngine([
            make_output([999], prefill_len=prefill_len, completion_tokens=1, finish=True),
        ])
        be = make_backend(mm, eng)
        meta = make_meta("s", "pp1")
        ip = {
            "prefix_len": prefix_len,
            "extend_len": prefill_len - prefix_len,
            "max_new_tokens": 0,
            "sampling_params": json.dumps({"max_new_tokens": 0}),
        }
        outs = run_generate(be, meta, ip)
        self.assertEqual(outs, [])
        omni = eng.calls[0]["input_extra_infos"]["omni_flow"]
        # 全命中 → prefix_len / extend_len 不变
        self.assertEqual(omni["prefix_len"], prefix_len)
        self.assertEqual(omni["extend_len"], prefill_len - prefix_len)
        self.assertEqual(omni["prefill_len"], prefill_len)


# ===========================================================================
# Batch C: streaming, finish merge, output accounting, trigger token
# ===========================================================================
class TestStreamingAndFinish(unittest.TestCase):
    def test_multi_callback_streaming(self):
        # 多次 engine 回调（delta 语义）：每次 completion_tokens 累积，
        # output_start/output_len 据此切片。验证总 token 帧数与 step 单调递增。
        page = PAGE_SIZE
        hist = list(range(1, page + 1))  # prefix 一整页
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        seed_prefix_kv(mm, hist, prefix_len=page)
        # 第一回调 2 token（completion=2），第二回调再 2 token（completion=4, finish）
        eng = FakeEngine([
            make_output([5001, 5002], prefill_len=page, completion_tokens=2, finish=False),
            make_output([5001, 5002, 5003, 5004], prefill_len=page,
                        completion_tokens=4, finish=True, prev_completion=2),
        ])
        be = make_backend(mm, eng)
        meta = make_meta("s", "stream0")
        ip = {
            "prefix_len": page,
            "extend_len": 0,
            "max_new_tokens": 4,
            "need_decode": True,
            "sampling_params": json.dumps({"max_new_tokens": 4, "temperature": 0}),
        }
        outs = run_generate(be, meta, ip)
        tok_frames = [o for o in outs if "output_tokens" in o]
        self.assertEqual(len(tok_frames), 4)
        steps = [o["step"] for o in tok_frames]
        self.assertEqual(steps, [page + 1, page + 2, page + 3, page + 4])
        # decode 角色：每帧 max_new_tokens 剩余递减
        self.assertEqual(tok_frames[0]["max_new_tokens"], 3)
        self.assertEqual(tok_frames[-1]["max_new_tokens"], 0)

    def test_finish_merged_into_last_token(self):
        # 终止回调带 token → finish 合并进最后一个 token 帧（不单独发 finish 帧）。
        page = PAGE_SIZE
        hist = list(range(1, page + 1))
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        seed_prefix_kv(mm, hist, prefix_len=page)
        eng = FakeEngine([
            make_output([5001, 5002], prefill_len=page, completion_tokens=2, finish=True),
        ])
        be = make_backend(mm, eng)
        meta = make_meta("s", "fm0")
        ip = {
            "prefix_len": page,
            "extend_len": 0,
            "max_new_tokens": 2,
            "need_decode": True,
            "sampling_params": json.dumps({"max_new_tokens": 2, "temperature": 0}),
        }
        outs = run_generate(be, meta, ip)
        # 恰好 2 个 token 帧，最后一个带 finish；没有独立 finish-only 帧
        tok_frames = [o for o in outs if "output_tokens" in o]
        self.assertEqual(len(tok_frames), 2)
        finish_frames = [o for o in outs if o.get("finish")]
        self.assertEqual(len(finish_frames), 1)
        self.assertIs(finish_frames[0], tok_frames[-1],
                      "finish must be merged into the last token frame")
        # 会话记账：extend_len=1（本帧新增 1 token），prefix_len = step-1
        last = tok_frames[-1]
        self.assertEqual(last["extend_len"], 1)
        self.assertEqual(last["prefix_len"], last["step"] - 1)

    def test_standalone_finish_when_no_token(self):
        # 终止回调不带 token（output_len==0）→ 单独发一帧 finish。
        page = PAGE_SIZE
        hist = list(range(1, page + 1))
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        seed_prefix_kv(mm, hist, prefix_len=page)
        # 第一回调产 1 token，第二回调 completion 不变(=1) 且 finish → output_len=0
        eng = FakeEngine([
            make_output([5001], prefill_len=page, completion_tokens=1, finish=False),
            make_output([5001], prefill_len=page, completion_tokens=1, finish=True,
                        prev_completion=1),
        ])
        be = make_backend(mm, eng)
        meta = make_meta("s", "sf0")
        ip = {
            "prefix_len": page,
            "extend_len": 0,
            "max_new_tokens": 2,
            "need_decode": True,
            "sampling_params": json.dumps({"max_new_tokens": 2, "temperature": 0}),
        }
        outs = run_generate(be, meta, ip)
        tok_frames = [o for o in outs if "output_tokens" in o]
        finish_frames = [o for o in outs if o.get("finish")]
        self.assertEqual(len(tok_frames), 1)
        self.assertEqual(len(finish_frames), 1)
        # 独立 finish 帧不带 output_tokens，extend_len=0
        self.assertNotIn("output_tokens", finish_frames[0])
        self.assertEqual(finish_frames[0]["extend_len"], 0)


class TestTriggerToken(unittest.TestCase):
    def test_trigger_fires_field_and_aborts(self):
        # 配置 trigger_token_map: {128000: "to_diffusion"}。decode 采到 128000 →
        # 该帧带 to_diffusion 字段，引擎 abort，走合成 finish。不发 finish=True
        # （trigger 场景业务还要等下游）。
        page = PAGE_SIZE
        hist = list(range(1, page + 1))
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        seed_prefix_kv(mm, hist, prefix_len=page)
        # 第一个 token 就是 trigger token
        eng = FakeEngine([
            make_output([128000], prefill_len=page, completion_tokens=1, finish=False),
        ])
        be = make_backend(mm, eng, trigger_token_map={128000: "to_diffusion"})
        meta = make_meta("s", "trig0")
        ip = {
            "prefix_len": page,
            "extend_len": 0,
            "max_new_tokens": 16,
            "need_decode": True,
            "sampling_params": json.dumps({"max_new_tokens": 16, "temperature": 0}),
        }
        outs = run_generate(be, meta, ip)
        # 触发帧带 to_diffusion 字段
        trig_frames = [o for o in outs if "to_diffusion" in o]
        self.assertEqual(len(trig_frames), 1)
        self.assertEqual(trig_frames[0]["to_diffusion"], 128000)
        # 引擎被 abort（trigger 的 abort_request + finally 的 abort 都会记录）
        self.assertIn("trig0", eng.tokenizer_manager.aborted)
        # trigger 场景不发 finish=True
        self.assertFalse(any(o.get("finish") for o in outs),
                         "trigger handoff must not emit finish=True")

    def test_non_trigger_token_no_field(self):
        # 普通 token（不在 trigger map）→ 不带触发字段，正常 finish。
        page = PAGE_SIZE
        hist = list(range(1, page + 1))
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        seed_prefix_kv(mm, hist, prefix_len=page)
        eng = FakeEngine([
            make_output([55], prefill_len=page, completion_tokens=1, finish=True),
        ])
        be = make_backend(mm, eng, trigger_token_map={128000: "to_diffusion"})
        meta = make_meta("s", "trig1")
        ip = {
            "prefix_len": page,
            "extend_len": 0,
            "max_new_tokens": 1,
            "need_decode": True,
            "sampling_params": json.dumps({"max_new_tokens": 1, "temperature": 0}),
        }
        outs = run_generate(be, meta, ip)
        self.assertFalse(any("to_diffusion" in o for o in outs))
        self.assertTrue(any(o.get("finish") for o in outs))


# ===========================================================================
# Batch D: pending_flush / early-flush / prefill buffering
# ===========================================================================
class TestEarlyFlush(unittest.TestCase):
    def test_recompute_publishes_prefix_pages_no_history_append(self):
        # BUG-28: recompute 帧不写 history_info（已有完整历史），但必须把纯历史
        # 前缀 hash 对应的 page_id publish 到 kv_cache，供后续 extend 帧 prefix match。
        # 同时 finally early-flush 清空 pending_flush。
        page = PAGE_SIZE
        hist = list(range(1, 101))  # prefill_len=100 = 64 整页 + 36 残
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        eng = FakeEngine([
            make_output([999], prefill_len=100, completion_tokens=1, finish=True),
        ])
        be = make_backend(mm, eng)
        meta = make_meta("s", "rcpub")
        # recompute 帧的真实签名:input_params 带 recompute_len(prefix_matching
        # 只在 recompute_len>0 时单独 yield {prefix_len, recompute_len})。后端据
        # recompute_len 在场识别为 recompute 帧并兜底初始化 extend_len=recompute_len
        # (见 sglang_backend.py _is_recompute_frame / extend_len 初始化)。
        ip = {
            "prefix_len": 0,
            "recompute_len": 100,
            "max_new_tokens": 0,
        }
        run_generate(be, meta, ip)
        # 两页 publish：整页 [0,64) 与残页 [64,100)
        self.assertEqual(len(mm.publishes), 2)
        self.assertEqual(mm.publishes[0]["prefix_len"], 0)
        self.assertEqual(mm.publishes[0]["end_len"], page)
        self.assertEqual(mm.publishes[1]["prefix_len"], page)
        self.assertEqual(mm.publishes[1]["end_len"], 100)
        # recompute 不写 history_info
        self.assertEqual(len(mm.appends), 0)
        # pending_flush 被 early-flush 清空
        with be.get_session_lock("s", "generate", SglangSessionJobData) as sc:
            self.assertIsNone(sc.pending_flush)

    def test_decode_residual_page_early_flushed(self):
        # decode 产出 < page_size 个 token → 残页在 finally early-flush（abort 前）
        # publish 到 kv_cache，history_info 也在 start_idx=prefill_len 处 append。
        page = PAGE_SIZE
        hist = list(range(1, page + 1))
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        seed_prefix_kv(mm, hist, prefix_len=page)
        eng = FakeEngine([
            make_output([7001, 7002, 7003], prefill_len=page,
                        completion_tokens=3, finish=True),
        ])
        be = make_backend(mm, eng)
        meta = make_meta("s", "resid")
        ip = {
            "prefix_len": page,
            "extend_len": 0,
            "max_new_tokens": 3,
            "need_decode": True,
            "sampling_params": json.dumps({"max_new_tokens": 3, "temperature": 0}),
        }
        run_generate(be, meta, ip)
        # 残页 publish：[64, 67)
        resid_pub = [p for p in mm.publishes if p["prefix_len"] == page]
        self.assertEqual(len(resid_pub), 1)
        self.assertEqual(resid_pub[0]["end_len"], page + 3)
        # history_info 在 start_idx=64 处 append 了 3 个 decode token
        self.assertEqual(len(mm.appends), 1)
        self.assertEqual(mm.appends[0]["start_idx"], page)
        # early-flush 清空 pending_flush
        with be.get_session_lock("s", "generate", SglangSessionJobData) as sc:
            self.assertIsNone(sc.pending_flush)

    def test_intermediate_frame_flushes_full_pages(self):
        # 中间帧（max_new_tokens=0 + need_decode）：不产 decode tensor，但其 prefill
        # 写入的多个整页必须在 finally 全部 publish（否则下一帧 prefix match MISS）。
        page = PAGE_SIZE
        # prefill_len = 192 = 3 整页
        hist = list(range(1, 3 * page + 1))
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        eng = FakeEngine([
            make_output([888], prefill_len=3 * page, completion_tokens=1, finish=True),
        ])
        be = make_backend(mm, eng)
        meta = make_meta("s", "imflush")
        ip = {
            "prefix_len": 0,
            "extend_len": 3 * page,
            "max_new_tokens": 0,
            "need_decode": True,  # 中间帧，不是 recompute
            "sampling_params": json.dumps({"max_new_tokens": 0}),
        }
        run_generate(be, meta, ip)
        # 关键不变量：3 个 prefill 整页 [0,64) [64,128) [128,192) 全部 publish，
        # 否则下一帧 prefix match 会 MISS。
        # 注意：中间帧**不 suppress** 引擎的假 token（区别于 recompute 帧），
        # 该假 token 被累积为 decode 并额外 publish 一页 [192,193) + 写一次
        # history_info（start_idx=192）。它只是不被 stream 到 entry。
        ends = sorted(p["end_len"] for p in mm.publishes)
        self.assertEqual(ends[:3], [page, 2 * page, 3 * page],
                         f"3 prefill full pages must all publish, got {ends}")
        self.assertEqual(len(mm.publishes), 4)
        self.assertEqual(ends[3], 3 * page + 1)  # 假 token 残页
        # 假 token 写了一次 history_info（start_idx=prefill_len）
        self.assertEqual(len(mm.appends), 1)
        self.assertEqual(mm.appends[0]["start_idx"], 3 * page)


class TestPrefillBuffering(unittest.TestCase):
    def test_prefill_role_drains_after_flush(self):
        # prefill 角色：迭代中不直接 yield，缓存到 buffer，等 finally early-flush
        # 完成 publish 后再统一 drain。最终调用方仍应收到该 token 帧。
        page = PAGE_SIZE
        hist = list(range(1, page + 1))
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        eng = FakeEngine([
            make_output([42], prefill_len=page, completion_tokens=1, finish=True),
        ])
        be = make_backend(mm, eng, name="llm_prefill")
        meta = make_meta("s", "pfbuf")
        ip = {
            "prefix_len": 0,
            "extend_len": page,
            "max_new_tokens": 4,
            "need_decode": True,
            "sampling_params": json.dumps({"max_new_tokens": 4, "temperature": 0}),
        }
        outs = run_generate(be, meta, ip)
        # prefill 角色仍 yield 出 1 个 token 帧（drain 自 buffer）
        tok_frames = [o for o in outs if "output_tokens" in o]
        self.assertEqual(len(tok_frames), 1)
        self.assertEqual(tok_frames[0]["output_tokens"], [42])
        # prefill 角色 max_new_tokens=4 > 1 → 透传 max_new_tokens-1 = 3
        self.assertEqual(tok_frames[0]["max_new_tokens"], 3)
        # prefill 角色不发独立 finish 帧
        self.assertFalse(any(o.get("finish") for o in outs))


if __name__ == "__main__":
    unittest.main(verbosity=2)
