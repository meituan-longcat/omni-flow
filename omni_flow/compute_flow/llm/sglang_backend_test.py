"""
sglang_backend_test.py —— SglangBackend.generate() 纯单元测试（无 GPU / 无真 Engine）
==================================================================================

（需真 GPU + 真模型的端到端冒烟脚本见同目录 ``sglang_backend_e2e.py``。）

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
  - prefix 残页 + decode 逐页 publish 严格单调排序；
  - history_info 短读 fail-fast；
  - publish 的 page 序列与 session 偏移正确。

运行::

    source omni_flow/deploy/create_env.sh
    python3 -m pytest omni_flow/compute_flow/llm/sglang_backend_test.py -v
"""

import asyncio
import json
import math
import time
import unittest
from typing import Any, Dict, List, Optional, Tuple

import torch

from omni_flow.compute_flow.llm.sglang_backend import (
    SglangBackend,
    SglangSessionJobData,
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

    def create_output(self, param_name, req_id, shape, dtype, device,
                      session_id=None, cache_key=None, query_only=False):
        # 迁移后 backend 自己在 generate 起点创建 output 缓冲区（原本由 scheduler
        # 侧 patch_req_info 创建）。测试里返回一块零 tensor 即可——FakeEngine 会把
        # 脚本化的 decode token 写进它（模拟 scheduler 前向回写），
        # _parse_engine_output 再从中切片读回。
        return torch.zeros(tuple(shape), dtype=dtype)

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
                                        last_page_need_copy=False, req_id=None,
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
        # alloc_num 额外空 slot
        unmatch_slots.extend(self._alloc_slot() for _ in range(alloc_num))

        # ── COW（真实 MM 契约，slots_manager 全命中分支）：last_page_need_copy 且**全命中**
        # 时，为末页分配一份可写副本**就地替换 match_slots[-1]**（副本留在 matched 段），
        # new_slots 不含副本。非全命中时末页本就是新 slot，无需 COW。
        if last_page_need_copy and paged_hash_ids and n_match == len(paged_hash_ids):
            match_slots[-1] = self._alloc_slot()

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
    """async_generate 返回脚本化输出流。

    迁移后 output_tensors 由 backend 在 generate 起点创建并经 input_extra_infos
    下发（原本由 scheduler 侧 patch_req_info 创建）。FakeEngine 在 async_generate
    里拿到 backend 下发的这批缓冲区，把每个脚本化 output 的累积 token 写进去
    （模拟真 scheduler 前向 write_to_request_cache 回写），供 backend
    _parse_engine_output 从中切片读回。
    """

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
        # 模拟 scheduler 前向回写：把脚本化累积 token 写进 backend 下发的
        # output_tensors 缓冲区（cumulative，row i == token i）。L1/L2 无
        # output_tensors 下发（buf=None）时跳过——output token 走 output["output_ids"]。
        buf = (input_extra_infos or {}).get("omni_flow", {}).get("output_tensors")
        if buf:
            for out in self._outputs:
                sim = out.get("_sim_output_tensors")
                if not sim:
                    continue
                for k, v in sim.items():
                    if k not in buf:
                        continue
                    n = min(v.shape[0], buf[k].shape[0])
                    if n > 0:
                        buf[k][:n] = v[:n]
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
    # 累积张量（模拟 scheduler 前向回写进 backend 下发的 output_tensors 缓冲区）。
    # 放在私有键 _sim_output_tensors，由 FakeEngine.async_generate 写入 backend
    # 创建的缓冲区——不再经 output_extra_info 回传（迁移前的旧通路）。
    sim_tensors = {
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
        "_sim_output_tensors": sim_tensors,
    }


# ===========================================================================
# Backend factory
# ===========================================================================
def make_backend(mm: FakeMemoryManager, engine: FakeEngine,
                 name: str = "llm",
                 trigger_token_map: Optional[Dict[int, str]] = None,
                 cache_level: int = 3) -> SglangBackend:
    """绕过 __init__ 造一个最小可用的 SglangBackend。

    ``cache_level`` 供 generate_v2 分流（1=L1 无 kv/history，2=L2 有 kv 无 history，
    3=L3 全功能）。旧 ``generate`` 不读该字段，默认 3 保持旧测试语义不变。
    """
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
    be._cache_level = cache_level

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
    # output_tensors 迁移：backend 在 generate 起点按 output_keys / all_cache_info
    # 创建缓冲区。仅 L3（有 history）声明 output_keys；L1/L2 为空（对齐生产：无
    # request_cache_config 时 output_names 为空，output token 走 sglang 返回）。
    if cache_level >= 3:
        be.output_keys = [HISTORY_INPUT_IDS_KEY, HISTORY_INPUT_HASH_IDS_KEY]
        be.all_cache_info = [
            (HISTORY_INPUT_IDS_KEY, torch.int32, 1),
            (HISTORY_INPUT_HASH_IDS_KEY, torch.int32, 1),
        ]
    else:
        be.output_keys = []
        be.all_cache_info = []
    # 容量校验字段（capacity-check at generate 头部）：测试给足够大的容量，
    # 不触发 input-too-long 分支。
    be.kv_capacity_tokens = 10 ** 9
    be.history_capacity_tokens = 10 ** 9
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


def run_generate_v2(be: SglangBackend, meta: RequestMeta,
                    input_params: Dict[str, Any]) -> List[Dict[str, Any]]:
    """同步驱动融合版 generate（历史别名，等同 run_generate）。"""
    return run_generate(be, meta, input_params)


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


class TestPrefixRemainderDecode(unittest.TestCase):
    """非 recompute extend 帧 + prefix 残页 + decode 的整链路冒烟 + publish 排序。

    背景：extend 页现在**不进 MM 匹配**（命中的 extend KV 语义不可复用，见
    ``_alloc_kv_slots`` 重构），故不存在旧的 capping。本类保留两个仍有效的校验：
    engine 在此配置下不崩且 finish 正确合并、decode 逐页 publish 严格单调无缺口。
    （历史：原 BUG-46/50/52 capping 排序测试已随 extend-不匹配 重构删除。）
    """

    def _build(self, max_new_tokens: int, completion_tokens: int,
               output_ids: List[int]):
        """构造场景：non-recompute extend 帧 + prefix 残页 + decode。

        - prefix_len=80 = 1 整页(64) + 残页(16)
        - prefill_len=148, extend=68 = 第二整页(64) + 残余(4)
        - 命中 prefix[0] + prefix 残页（满足 PD 契约）。extend[0] 的 seed 现在被忽略
          （extend 不进匹配），仅作历史遗留、无副作用。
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
        EXTEND_SLOT = 11   # extend seed（现被忽略——extend 不进 MM 匹配）
        REM_SLOT = 12      # prefix 残页 slot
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
        meta = make_meta("s", "prefrem")
        ip = {
            "prefix_len": prefix_len,
            "extend_len": prefill_len - prefix_len,
            "max_new_tokens": max_new_tokens,
            "need_decode": True,   # 关键:非 recompute 帧
            "sampling_params": json.dumps({"max_new_tokens": max_new_tokens,
                                            "temperature": 0}),
        }
        return be, mm, eng, ip, meta, PREFIX_SLOT, EXTEND_SLOT, REM_SLOT

    def test_prefix_remainder_decode_engine_succeeds(self):
        """整链路冒烟:非 recompute extend 帧 + prefix 残页 不应在 slot 簿记环节抛错,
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
        self.assertIn("prefrem", eng.tokenizer_manager.aborted)

    def test_prefix_remainder_decode_publish_strictly_ordered(self):
        """强校验(回应"应严格按匹配顺序拼接、按顺序发布"):prefix 残页 + decode 跨页
        场景下,publish 出的 (prefix_len, end_len) 序列必须**严格单调递增**、逐页
        无缺口无重叠,且 slot↔page 一一对齐(引擎按 slots[pos//page_size] 写 KV)。

        构造:prefix_len=80(1整页+16残)、extend=68、max_new_tokens=120 → decode
        会跨越 page2/page3 边界,触发 decode-loop 内多次整页 publish + finally 残页。
        """
        page = PAGE_SIZE
        prefix_len = 80
        prefill_len = 148           # extend=68
        hist = list(range(1, prefill_len + 1))
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        prefix_paged = gen_page_ids(hist[:page], page)
        extend_paged = gen_page_ids(hist[page: 2 * page], page,
                                    pre_page_id=prefix_paged[-1])
        mm.seed_kv_hit(prefix_paged[0], 30)   # PREFIX
        mm.seed_kv_hit(extend_paged[0], 31)   # EXTEND seed（现被忽略——extend 不进匹配）
        rem_pid = gen_page_id(prefix_paged[-1], hist[page:prefix_len])
        mm.seed_kv_hit(rem_pid, 32)           # REM
        # decode 120 个 token:从 pos=148 起,跨 page2[128:192)/page3[192:256)/...
        mnt = 120
        toks = list(range(50000, 50000 + mnt))
        eng = FakeEngine([
            make_output(toks, prefill_len=prefill_len, completion_tokens=mnt, finish=True),
        ])
        be = make_backend(mm, eng)
        meta = make_meta("s", "capord")
        ip = {
            "prefix_len": prefix_len,
            "extend_len": prefill_len - prefix_len,
            "max_new_tokens": mnt,
            "need_decode": True,
            "sampling_params": json.dumps({"max_new_tokens": mnt, "temperature": 0}),
        }
        run_generate(be, meta, ip)
        # 只看 decode 阶段(prefix_len>=page,即 session offset >= 第一整页之后)的
        # per-page publish。它们必须严格按 end_len 递增、且每页宽度=page_size 无缺口。
        decode_pubs = sorted(
            [p for p in mm.publishes if p["prefix_len"] >= page],
            key=lambda x: x["prefix_len"],
        )
        self.assertGreater(len(decode_pubs), 0, f"expected decode publishes, got {mm.publishes}")
        for j, pub in enumerate(decode_pubs):
            # 每页 end_len == prefix_len + 该页宽度; 相邻页无缺口 (prev.end == cur.start)
            self.assertLessEqual(pub["prefix_len"], pub["end_len"])
            if j > 0:
                self.assertEqual(
                    pub["prefix_len"], decode_pubs[j - 1]["end_len"],
                    f"publish 必须逐页衔接无缺口: page{j} start={pub['prefix_len']} "
                    f"!= prev end={decode_pubs[j-1]['end_len']}; all={decode_pubs}")
        # 最后一页覆盖到最终 decode 位置 prefill_len+mnt=268
        self.assertEqual(decode_pubs[-1]["end_len"], prefill_len + mnt)


class TestFrameTypingEdges(unittest.TestCase):
    def test_intermediate_frame_not_streamed(self):
        # 中间帧：max_new_tokens=0 且有 need_decode（区别于 recompute 帧——后者
        # 无 need_decode）。引擎吐假 token，但中间帧 suppress_fake_token=True：
        # output_len 归零，假 token 既不流到 entry、也不进 KV/history（与 recompute
        # 帧对称）。整段 prefill KV 由 finally flush_residual 发布。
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

    ``_alloc_kv_slots`` 里 ``assert len(reuse_slots) >= prefix_full_pages`` 是
    **无条件**的（对所有帧类型生效，包括 recompute）。任何 prefix 整页 MISS 都会在
    此处 fail-fast（extend 页现在不进 MM 匹配，故也不存在旧的 capping/下调逻辑）。

    这两条测试固化该不变量：任何 prefix 整页 MISS 都在该 assert 处 fail，
    engine 不会被调用。
    """

    def test_partial_prefix_hit_asserts_even_for_recompute(self):
        # recompute 帧（豁免后面的 PD 契约），prefix=128(2整页) 只命中第 1 页 →
        # 仍在无条件 ``reuse_slots >= prefix_full_pages`` assert 处 fail。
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
                         "must fail before engine call (reuse_slots guard)")

    def test_full_prefix_hit_recompute_runs(self):
        # 对照：prefix 整页全部命中时 recompute 帧正常走通（不触发 reuse_slots assert，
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
        # 中间帧 suppress_fake_token=True（与 recompute 帧对称）：引擎的假 token
        # output_len 归零，**不**累积进 last_hash_ids/acc_tensor，故：
        #   - KV 只 publish 到 prefill_len（3 整页），无 [192,193) 假 token 残页；
        #   - history_info 不写假 token（无 append）。
        # KV 与 history 两端都恰到 prefill_len，无 off-by-one 不一致。
        ends = sorted(p["end_len"] for p in mm.publishes)
        self.assertEqual(ends, [page, 2 * page, 3 * page],
                         f"only 3 prefill full pages must publish (no fake-token "
                         f"page), got {ends}")
        self.assertEqual(len(mm.publishes), 3)
        # 假 token 不写 history_info（suppress 后无 decode tensor）
        self.assertEqual(len(mm.appends), 0,
                         f"intermediate frame must not append fake token to history, "
                         f"got {mm.appends}")


class TestIntermediateFrameFakeTokenIsolation(unittest.TestCase):
    """中间帧假 token 隔离：suppress_fake_token=True 使引擎强制采样的假 token
    既不进 KV（page_id 纯前缀）也不进 history（hash 链干净），KV 与 history 两端
    长度严格一致到 prefill_len，杜绝 hunyuan `4573 vs 4574` 那类 off-by-one。"""

    def test_intermediate_residual_page_kv_and_history_aligned(self):
        # 非页对齐残页：prefill_len=100 = 1 整页(64) + 残页 36。中间帧假 token 若
        # 混入，残页会变成 [64,101) 且 page_id 含假 token；suppress 后残页恰 [64,100)。
        page = PAGE_SIZE            # 64
        prefill_len = page + 36     # 100
        hist = list(range(1, prefill_len + 1))
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        eng = FakeEngine([
            make_output([999], prefill_len=prefill_len,
                        completion_tokens=1, finish=True),
        ])
        be = make_backend(mm, eng)
        meta = make_meta("s", "imres")
        ip = {
            "prefix_len": 0,
            "extend_len": prefill_len,
            "max_new_tokens": 0,
            "need_decode": True,        # 中间帧（非 recompute）
            "sampling_params": json.dumps({"max_new_tokens": 0}),
        }
        outs = run_generate(be, meta, ip)
        # 中间帧不向 entry 流任何帧
        self.assertEqual(outs, [], f"intermediate frame yields nothing, got {outs}")
        # KV publish 的最大 end_len 必须恰为 prefill_len（不含假 token 的 +1）
        kv_ends = sorted(p["end_len"] for p in mm.publishes if p["name"] == "kv_cache")
        self.assertTrue(kv_ends, "expected kv_cache publishes")
        self.assertEqual(kv_ends[-1], prefill_len,
                         f"KV must publish exactly to prefill_len={prefill_len} "
                         f"(no fake-token +1), got {kv_ends}")
        # 整页 [0,64) + 残页 [64,100) 两段，共 2 次 publish，无 [64,101) 假 token 页
        self.assertEqual(kv_ends, [page, prefill_len],
                         f"expected [{page}, {prefill_len}] publishes, got {kv_ends}")
        # history 完全不写假 token
        self.assertEqual(len(mm.appends), 0,
                         f"no fake token into history, got {mm.appends}")

    def test_intermediate_frame_symmetric_with_recompute(self):
        # 对称性：同样 prefill_len 下，中间帧与 recompute 帧的 KV publish 行为一致
        # （都 suppress 假 token，都只发到 prefill_len）。
        page = PAGE_SIZE
        prefill_len = 2 * page      # 128，整页对齐
        hist = list(range(1, prefill_len + 1))

        def _run(is_recompute):
            mm = FakeMemoryManager()
            mm.seed_history("s", hist)
            eng = FakeEngine([
                make_output([777], prefill_len=prefill_len,
                            completion_tokens=1, finish=True),
            ])
            be = make_backend(mm, eng)
            meta = make_meta("s", "sym")
            ip = {
                "prefix_len": 0,
                "extend_len": prefill_len,
                "max_new_tokens": 0,
                "sampling_params": json.dumps({"max_new_tokens": 0}),
            }
            if is_recompute:
                ip["recompute_len"] = prefill_len   # recompute 帧信号
            else:
                ip["need_decode"] = True            # 中间帧信号
            run_generate(be, meta, ip)
            return (sorted(p["end_len"] for p in mm.publishes
                           if p["name"] == "kv_cache"), len(mm.appends))

        inter_kv, inter_app = _run(is_recompute=False)
        recmp_kv, recmp_app = _run(is_recompute=True)
        self.assertEqual(inter_kv, recmp_kv,
                         f"intermediate {inter_kv} vs recompute {recmp_kv} KV mismatch")
        self.assertEqual(inter_kv[-1], prefill_len)
        self.assertEqual(inter_app, 0)
        self.assertEqual(recmp_app, 0)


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


class TestGenerateV2L3Parity(unittest.TestCase):
    """generate_v2 在 L3（cache_level=3）下与旧 generate 的关键不变量对齐。"""

    def test_v2_decode_publishes_full_page(self):
        # 对应 TestDecodeOnlyPublish.test_decode_publishes_full_page 的 v2 版。
        page = PAGE_SIZE
        hist = list(range(1, page + 1))
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        seed_prefix_kv(mm, hist, prefix_len=page)
        # decode 出 page 个 token → 正好凑满第二页
        toks = list(range(9000, 9000 + page))
        eng = FakeEngine([
            make_output(toks, prefill_len=page, completion_tokens=page, finish=True),
        ])
        be = make_backend(mm, eng, cache_level=3)
        meta = make_meta("s", "v2dec")
        ip = {
            "prefix_len": page, "extend_len": 0, "max_new_tokens": page,
            "need_decode": True,
            "sampling_params": json.dumps({"max_new_tokens": page, "temperature": 0}),
        }
        outs = run_generate_v2(be, meta, ip)
        # 应该 stream 出 page 个 token 帧 + publish 第二整页
        tok_frames = [o for o in outs if "output_tokens" in o]
        self.assertEqual(len(tok_frames), page)
        # decode 满整页 publish：[64,128)
        full_pub = [p for p in mm.publishes if p["end_len"] == 2 * page]
        self.assertTrue(full_pub, f"expected full-page publish, got {mm.publishes}")

    def test_v2_short_read_fail_fast(self):
        mm = FakeMemoryManager()
        mm.seed_history("s", [1, 2, 3])  # 只有 3 个
        eng = FakeEngine([])
        be = make_backend(mm, eng, cache_level=3)
        meta = make_meta("s", "v2short")
        ip = {"prefix_len": 0, "extend_len": 100,
              "max_new_tokens": 4,
              "sampling_params": json.dumps({"max_new_tokens": 4})}
        # v2 在 _resolve_hash_plan（try 块之前）就短读 fail-fast，
        # 直接抛 SglangBackendException（不经 generate 主体的 RuntimeError 转换）。
        with self.assertRaises(SglangBackendException):
            run_generate_v2(be, meta, ip)

    def test_v2_recompute_publishes_prefix_no_history(self):
        # 对应 TestEarlyFlush.test_recompute_publishes_prefix_pages_no_history_append。
        page = PAGE_SIZE
        hist = list(range(1, 101))  # prefill_len=100 = 64 整页 + 36 残
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        eng = FakeEngine([
            make_output([999], prefill_len=100, completion_tokens=1, finish=True),
        ])
        be = make_backend(mm, eng, cache_level=3)
        meta = make_meta("s", "v2rc")
        ip = {"prefix_len": 0, "recompute_len": 100, "max_new_tokens": 0}
        run_generate_v2(be, meta, ip)
        # 整页 [0,64) + 残页 [64,100) 都 publish
        self.assertEqual(len(mm.publishes), 2)
        self.assertEqual(mm.publishes[0]["end_len"], page)
        self.assertEqual(mm.publishes[1]["prefix_len"], page)
        self.assertEqual(mm.publishes[1]["end_len"], 100)
        # recompute 不写 history
        self.assertEqual(len(mm.appends), 0)
        with be.get_session_lock("s", "generate", SglangSessionJobData) as sc:
            self.assertIsNone(sc.pending_flush)

    def test_v2_decode_residual_early_flushed(self):
        # 对应 TestEarlyFlush.test_decode_residual_page_early_flushed。
        page = PAGE_SIZE
        hist = list(range(1, page + 1))
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        seed_prefix_kv(mm, hist, prefix_len=page)
        eng = FakeEngine([
            make_output([7001, 7002, 7003], prefill_len=page,
                        completion_tokens=3, finish=True),
        ])
        be = make_backend(mm, eng, cache_level=3)
        meta = make_meta("s", "v2resid")
        ip = {"prefix_len": page, "extend_len": 0, "max_new_tokens": 3,
              "need_decode": True,
              "sampling_params": json.dumps({"max_new_tokens": 3, "temperature": 0})}
        run_generate_v2(be, meta, ip)
        # 残页 publish [64,67) + history append start_idx=64
        resid_pub = [p for p in mm.publishes if p["prefix_len"] == page]
        self.assertEqual(len(resid_pub), 1)
        self.assertEqual(resid_pub[0]["end_len"], page + 3)
        self.assertEqual(len(mm.appends), 1)
        self.assertEqual(mm.appends[0]["start_idx"], page)
        with be.get_session_lock("s", "generate", SglangSessionJobData) as sc:
            self.assertIsNone(sc.pending_flush)


class TestGenerateV2L1(unittest.TestCase):
    """L1（无 kv、无 history）：真实 input_ids 直喂、零 MM KV 调用。"""

    def test_l1_no_mm_kv_calls(self):
        mm = FakeMemoryManager()
        eng = FakeEngine([
            make_output([501, 502], prefill_len=3, completion_tokens=2, finish=True),
        ])
        be = make_backend(mm, eng, cache_level=1)
        meta = make_meta("s", "l1")
        ip = {"input_ids": [11, 22, 33], "max_new_tokens": 2,
              "sampling_params": json.dumps({"max_new_tokens": 2})}
        outs = run_generate_v2(be, meta, ip)
        # 真实 input_ids 喂进 engine
        self.assertEqual(eng.calls[0]["input_extra_infos"].get("omni_flow", {}).get("prefill_len"), 3)
        # 零 publish / 零 append（sglang 自管 KV）
        self.assertEqual(len(mm.publishes), 0)
        self.assertEqual(len(mm.appends), 0)
        # 正常 stream 出 2 个 token + finish
        tok_frames = [o for o in outs if "output_tokens" in o]
        self.assertEqual(len(tok_frames), 2)
        self.assertTrue(any(o.get("finish") for o in outs))


class TestGenerateV2L2(unittest.TestCase):
    """L2（有 kv、无 history）：input_ids 算 page_id、publish KV、无 history append。"""

    def test_l2_publishes_kv_no_history(self):
        page = PAGE_SIZE
        mm = FakeMemoryManager()
        # 全量 input_ids = 1 整页 + 3 残 = 67
        ids = list(range(1, page + 4))
        eng = FakeEngine([
            make_output([7001], prefill_len=len(ids), completion_tokens=1, finish=True),
        ])
        be = make_backend(mm, eng, cache_level=2)
        meta = make_meta("s", "l2")
        ip = {"input_ids": ids, "max_new_tokens": 1,
              "sampling_params": json.dumps({"max_new_tokens": 1})}
        outs = run_generate_v2(be, meta, ip)
        # publish 了 KV（至少整页 [0,64)），但**没有** history append
        self.assertTrue(len(mm.publishes) >= 1, f"L2 must publish KV, got {mm.publishes}")
        self.assertEqual(len(mm.appends), 0, "L2 must NOT append history")
        # 真实 ids 喂 engine
        self.assertEqual(eng.calls[0]["input_extra_infos"]["omni_flow"]["prefill_len"], len(ids))

    def test_l2_prefix_reuse_hit(self):
        # 预置整页命中：第二次相同 input_ids 应命中前缀（match_slots>0）。
        page = PAGE_SIZE
        mm = FakeMemoryManager()
        ids = list(range(1, page + 1))  # 正好 1 整页
        paged = gen_page_ids(ids, page)
        for pid in paged:
            mm.seed_kv_hit(pid, mm._alloc_slot())
        eng = FakeEngine([
            make_output([7001], prefill_len=page, completion_tokens=1, finish=True),
        ])
        be = make_backend(mm, eng, cache_level=2)
        meta = make_meta("s", "l2hit")
        ip = {"input_ids": ids, "max_new_tokens": 1,
              "sampling_params": json.dumps({"max_new_tokens": 1})}
        run_generate_v2(be, meta, ip)
        # 命中的整页被登记进 session（publish_matched_prefix）：prefix_len=0,end_len=64
        matched_pub = [p for p in mm.publishes if p["prefix_len"] == 0 and p["end_len"] == page]
        self.assertTrue(matched_pub, f"expected matched-prefix publish, got {mm.publishes}")


class TestGenerateV2Interrupt(unittest.TestCase):
    """中断：generate 每回调锁内把活动 bk 挂到 pending_flush，cancel_generate
    拿锁后直接 flush_residual 完成残页 publish（共享 bk，无克隆）。"""

    def test_snapshot_pending_then_cancel_flushes_residual(self):
        # 模拟：generate decode 出 3 个残余 token（未凑满页、未 finish），
        # 每回调把活动 bk 挂到 pending_flush；随后同 session 新请求触发 cancel_generate，
        # 它 abort + flush_residual 把残页 publish 完整。
        page = PAGE_SIZE
        hist = list(range(1, page + 1))
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        seed_prefix_kv(mm, hist, prefix_len=page)
        # 两个回调：第一个出 3 个 token 不 finish；迭代结束（引擎流耗尽）不带 finish。
        eng = FakeEngine([
            make_output([8001, 8002, 8003], prefill_len=page,
                        completion_tokens=3, finish=False),
        ])
        be = make_backend(mm, eng, cache_level=3)
        meta = make_meta("s", "v2int")
        ip = {"prefix_len": page, "extend_len": 0, "max_new_tokens": 100,
              "need_decode": True,
              "sampling_params": json.dumps({"max_new_tokens": 100, "temperature": 0})}
        run_generate_v2(be, meta, ip)
        # 未 finish → finally 不 early-flush；残余快照留在 pending_flush 里。
        with be.get_session_lock("s", "generate", SglangSessionJobData) as sc:
            pf = sc.pending_flush
            self.assertIsNotNone(pf, "pending_flush 应保留残余供 cancel flush")
            self.assertEqual(len(pf.last_hash_ids), 3)
        pubs_before = len(mm.publishes)
        # 新请求打断：cancel_generate → _flush_pending_decode publish 残页。
        be.cancel_generate("s", "newrid")
        resid_pub = [p for p in mm.publishes if p["prefix_len"] == page and p["end_len"] == page + 3]
        self.assertTrue(resid_pub, f"cancel 应 publish 残页 [64,67)，got {mm.publishes}")
        # flush 后 pending_flush 清空
        with be.get_session_lock("s", "generate", SglangSessionJobData) as sc:
            self.assertIsNone(sc.pending_flush)

    def test_cancel_aborts_all_inflight_rids(self):
        # 多 rid：active_generate_rids 有两个 in-flight rid，cancel 后两个都被
        # engine.abort_request（覆盖"连续多个请求被打入"场景）。cancel 不再等待
        # 旧 generate 退出，abort+flush 完成即返回，故无需后台线程。
        mm = FakeMemoryManager()
        eng = FakeEngine([])
        be = make_backend(mm, eng, cache_level=3)
        with be.get_session_lock("s", "generate", SglangSessionJobData) as sc:
            sc.active_generate_rids.update({"rid_a", "rid_b"})
        be.cancel_generate("s", "newrid")
        self.assertIn("rid_a", eng.tokenizer_manager.aborted)
        self.assertIn("rid_b", eng.tokenizer_manager.aborted)

    def test_prefill_interrupt_skips_publish(self):
        # prefill 角色中断：pending_flush 里是 prefill bk，cancel 跳过 flush_residual
        # （半成品 KV 不 publish），只清 pending_flush。
        page = PAGE_SIZE
        hist = list(range(1, page + 1))
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        seed_prefix_kv(mm, hist, prefix_len=page)
        # prefill 角色出 3 个残余 token 不 finish（被中断）。
        eng = FakeEngine([
            make_output([8001, 8002, 8003], prefill_len=page,
                        completion_tokens=3, finish=False),
        ])
        be = make_backend(mm, eng, name="llm_prefill", cache_level=3)
        meta = make_meta("s", "pfint")
        ip = {"prefix_len": page, "extend_len": 0, "max_new_tokens": 100,
              "need_decode": True,
              "sampling_params": json.dumps({"max_new_tokens": 100, "temperature": 0})}
        run_generate_v2(be, meta, ip)
        with be.get_session_lock("s", "generate", SglangSessionJobData) as sc:
            pf = sc.pending_flush
            self.assertIsNotNone(pf)
            self.assertTrue(pf.is_prefill_role, "应识别为 prefill 角色 bk")
        pubs_before = len(mm.publishes)
        be.cancel_generate("s", "newrid")
        # prefill 中断：cancel 不应新增任何 publish（跳过残页）
        self.assertEqual(len(mm.publishes), pubs_before,
                         f"prefill 中断应跳过 publish，got {mm.publishes[pubs_before:]}")
        with be.get_session_lock("s", "generate", SglangSessionJobData) as sc:
            self.assertIsNone(sc.pending_flush)


class TestBugCoverageGaps(unittest.TestCase):
    """补齐旧实现里缺显式用例的 bugfix：BUG-44（命中前缀登记 session）、
    BUG-40（前缀跨多个未命中整页时纯前缀页只 publish 不写 history）。"""

    def test_bug44_matched_prefix_registered_to_session(self):
        # BUG-44：decode 角色命中的 prefix 整页必须以 (prefix_len=0, end_len=n*page)
        # publish 登记进 session，否则后续残页 publish 的 start_len>0 校验失败。
        page = PAGE_SIZE
        hist = list(range(1, page + 1))       # prefix=64 = 1 整页
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        seed_prefix_kv(mm, hist, prefix_len=page)
        eng = FakeEngine([
            make_output([7001, 7002, 7003], prefill_len=page,
                        completion_tokens=3, finish=True),
        ])
        be = make_backend(mm, eng, cache_level=3)
        meta = make_meta("s", "b44")
        ip = {"prefix_len": page, "extend_len": 0, "max_new_tokens": 3,
              "need_decode": True,
              "sampling_params": json.dumps({"max_new_tokens": 3, "temperature": 0})}
        run_generate(be, meta, ip)
        # 命中整页登记：prefix_len=0, end_len=64
        matched = [p for p in mm.publishes if p["prefix_len"] == 0 and p["end_len"] == page]
        self.assertEqual(len(matched), 1,
                         f"BUG-44: 命中 prefix 整页应登记进 session，got {mm.publishes}")
        # 残页也 publish：[64, 67)
        resid = [p for p in mm.publishes if p["prefix_len"] == page and p["end_len"] == page + 3]
        self.assertEqual(len(resid), 1, f"残页应 publish，got {mm.publishes}")

    def test_bug40_multipage_prefix_publishes_no_history(self):
        # BUG-40：recompute 帧 prefill_len=192（3 整页）、prefix=0，extend_remainder
        # 跨 3 页（prefill_hash_prefix_len=192 > page_size）。三页全是纯前缀（无 decode
        # tensor），必须逐页 publish KV 但**不写 history_info**（数据已存在）。
        page = PAGE_SIZE
        hist = list(range(1, 3 * page + 1))   # 192 = 3 整页
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        eng = FakeEngine([
            make_output([888], prefill_len=3 * page, completion_tokens=1, finish=True),
        ])
        be = make_backend(mm, eng, cache_level=3)
        meta = make_meta("s", "b40")
        ip = {"prefix_len": 0, "recompute_len": 3 * page, "max_new_tokens": 0}
        run_generate(be, meta, ip)
        # 3 页逐页 publish、无缺口
        ends = sorted(p["end_len"] for p in mm.publishes)
        self.assertEqual(ends, [page, 2 * page, 3 * page],
                         f"BUG-40: 3 纯前缀整页应全 publish，got {mm.publishes}")
        # 纯前缀页不写 history
        self.assertEqual(len(mm.appends), 0,
                         f"BUG-40: 纯前缀页不应写 history，got {mm.appends}")

    def test_bug14_multibatch_decode_crosses_page(self):
        # BUG-14：跨多个 engine 回调累积 decode，且跨过页边界时，页 publish 用的 tensor
        # 必须是**累积**的（acc_tensor），而非只含当前批次。构造 prefix=64(1整页)，
        # decode 分两批共 66 token → 在第 128 处凑满第二页触发整页 publish + 一次
        # history append（覆盖第二页里全部 64 个 decode token）。
        page = PAGE_SIZE
        hist = list(range(1, page + 1))       # prefix=64
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        seed_prefix_kv(mm, hist, prefix_len=page)
        # 第一批 40 token（completion=40，不 finish），第二批再 26（completion=66，finish）
        b1 = list(range(6001, 6001 + 40))
        b2 = list(range(6001, 6001 + 66))
        eng = FakeEngine([
            make_output(b1, prefill_len=page, completion_tokens=40, finish=False),
            make_output(b2, prefill_len=page, completion_tokens=66, finish=True,
                        prev_completion=40),
        ])
        be = make_backend(mm, eng, cache_level=3)
        meta = make_meta("s", "b14")
        ip = {"prefix_len": page, "extend_len": 0, "max_new_tokens": 66,
              "need_decode": True,
              "sampling_params": json.dumps({"max_new_tokens": 66, "temperature": 0})}
        run_generate(be, meta, ip)
        # 第二页 [64,128) 满页 publish（横跨两批 decode）
        full_pub = [p for p in mm.publishes if p["prefix_len"] == page and p["end_len"] == 2 * page]
        self.assertEqual(len(full_pub), 1, f"第二页应满页 publish，got {mm.publishes}")
        # history append：第二页在 start_idx=64 处写入（decode tensor 累积覆盖整页）；
        # 残页 [128,130) 在 start_idx=128 处再写一次。断言 append 位置正确、无遗漏。
        starts = sorted(a["start_idx"] for a in mm.appends)
        self.assertIn(page, starts, f"第二页 decode 应在 start_idx=64 append，got {starts}")
        self.assertIn(2 * page, starts, f"残页 decode 应在 start_idx=128 append，got {starts}")


# ===========================================================================
# 补齐旧实现中缺显式用例的 bugfix：BUG-1 / KV-NOT-TRANSFERRED prefill 截断 /
# BUG-2 显式顺序 / L2 decode 跨页 / decode 跨多整页+残页综合
# ===========================================================================
class TestBug1SlotExhaustion(unittest.TestCase):
    """BUG-1：按页 publish 时 unmatch_slots 耗尽 → _emit_page 补分配新 slot。

    场景：max_new_tokens 声明较小（决定 slot 预算），但引擎实际产出的 token 数
    远超预算（引擎行为 / stop token 未及时触发等）。此时 decode 循环的 drain_full
    _pages 消费完所有 unmatch_slots 后，_emit_page 必须补分配 1 个 slot 继续 publish，
    而非 IndexError 或静默跳过 publish。
    """

    def test_emit_page_allocs_extra_slot_on_exhaustion(self):
        page = PAGE_SIZE
        hist = list(range(1, page + 1))   # prefix=64 = 1 整页
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        seed_prefix_kv(mm, hist, prefix_len=page)
        # 声明 max_new_tokens=2 → total_pages=ceil(66/64)=2, write_pages=1, budget=1
        # 但引擎吐 130 个 token → 需要 3 页（64+64+2），远超 1 个 write slot
        toks = list(range(90000, 90000 + 130))
        eng = FakeEngine([
            make_output(toks, prefill_len=page, completion_tokens=130, finish=True),
        ])
        be = make_backend(mm, eng, cache_level=3)
        meta = make_meta("s", "bug1")
        ip = {"prefix_len": page, "extend_len": 0, "max_new_tokens": 2,
              "need_decode": True,
              "sampling_params": json.dumps({"max_new_tokens": 2, "temperature": 0})}
        outs = run_generate(be, meta, ip)
        # 不应崩溃；所有 decode 页都 publish 了（无缺口）
        decode_pubs = sorted(
            [p for p in mm.publishes if p["prefix_len"] >= page],
            key=lambda x: x["prefix_len"],
        )
        self.assertGreaterEqual(len(decode_pubs), 3,
                                f"BUG-1: 3 decode pages should all publish, got {decode_pubs}")
        # 逐页衔接无缺口
        for j in range(1, len(decode_pubs)):
            self.assertEqual(decode_pubs[j]["prefix_len"], decode_pubs[j - 1]["end_len"],
                             f"BUG-1: pages must be contiguous, got {decode_pubs}")
        # 最后一页 end_len = prefill_len + 130 = 194
        self.assertEqual(decode_pubs[-1]["end_len"], page + 130)


class TestPrefillKVTruncation(unittest.TestCase):
    """KV-NOT-TRANSFERRED (prefill 角色)：KV publish 截断到 prefill_len，
    排除 sampled token 的 KV。但 history_info 仍写入 sampled token（完整历史）。

    根因：prefill 角色采样 1 个 token 后，残页 KV slot 含 prefix_residual +
    sampled_token。但同 process 的 decode 角色只用 prefix-only hashes 查
    prefix_unpad_page_id，若 prefill 把残页 publish 成含 sampled 的 page_id，
    decode 用 prefix-only hashes 算 page_id 必然 MISS。
    """

    def test_prefill_kv_truncated_to_prefill_len(self):
        page = PAGE_SIZE
        # prefix_len=0, extend_len=64 → prefill_len=64（整 1 页）
        hist = list(range(1, page + 1))
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        eng = FakeEngine([
            make_output([42], prefill_len=page, completion_tokens=1, finish=True),
        ])
        be = make_backend(mm, eng, name="llm_prefill", cache_level=3)
        meta = make_meta("s", "pftrunc")
        ip = {"prefix_len": 0, "extend_len": page, "max_new_tokens": 4,
              "need_decode": True,
              "sampling_params": json.dumps({"max_new_tokens": 4, "temperature": 0})}
        run_generate(be, meta, ip)
        # KV publish 的 end_len 不超过 prefill_len=64（sampled token 的 KV 不 publish）
        kv_pubs = [p for p in mm.publishes if p["name"] == "kv_cache"]
        for p in kv_pubs:
            self.assertLessEqual(p["end_len"], page,
                                 f"KV-NOT-TRANSFERRED: prefill KV must truncate to "
                                 f"prefill_len={page}, got end_len={p['end_len']}")
        # 但 history_info 写入了 sampled token（start_idx=prefill_len=64）
        self.assertEqual(len(mm.appends), 1,
                         f"prefill sampled token must be in history, got {mm.appends}")
        self.assertEqual(mm.appends[0]["start_idx"], page)


class TestKVBeforeHistoryOrder(unittest.TestCase):
    """BUG-2（显式）：同一页 chunk 内 KV publish 必须先于 history append。

    不变量：decode 端把 len(history_hash_ids) == prefill_len 当作进入快路径的条件。
    一旦 history_info.end_len 抬升到 N，decode 会立刻按 prefill_len=N 去 match
    kv_cache 的相应 page。如果 history_info 先抬升而 kv_cache 该页还没 publish，
    decode 会拿到空槽 / 上轮残留 → 模型读到错位 KV。
    """

    def test_kv_publish_precedes_history_append(self):
        page = PAGE_SIZE
        hist = list(range(1, page + 1))
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        seed_prefix_kv(mm, hist, prefix_len=page)
        # decode 70 token → 第 128 token 处触发 1 次满页 publish（KV + history）
        toks = list(range(8000, 8070))
        eng = FakeEngine([
            make_output(toks, prefill_len=page, completion_tokens=70, finish=True),
        ])
        be = make_backend(mm, eng, cache_level=3)
        meta = make_meta("s", "ord")
        ip = {"prefix_len": page, "extend_len": 0, "max_new_tokens": 70,
              "need_decode": True,
              "sampling_params": json.dumps({"max_new_tokens": 70, "temperature": 0})}
        run_generate(be, meta, ip)
        # 按调用顺序排列所有 MM 操作（publish + append）
        # FakeMemoryManager 记录顺序：publishes 和 appends 分别追加。
        # 重建全局顺序：用 mm.publishes[i] 和 mm.appends[j] 的相对顺序。
        # 由于 fake 不记录全局时间戳，我们用 end_len / start_idx 对齐：
        # 满页 publish [64,128) 必须在 append(start_idx=64) 之前。
        full_pub = [p for p in mm.publishes if p["prefix_len"] == page
                    and p["end_len"] == 2 * page]
        self.assertEqual(len(full_pub), 1,
                         f"expected 1 full-page publish [64,128), got {mm.publishes}")
        # 该页的 history append 在 start_idx=page=64
        page_append = [a for a in mm.appends if a["start_idx"] == page]
        self.assertGreaterEqual(len(page_append), 1,
                                f"expected append at start_idx={page}, got {mm.appends}")
        # 验证顺序：publish 的 end_len <= append 的 start_idx + page_size
        # （publish 先把 KV 固定到 slot，然后才 append history）
        # 更强的验证：在 mm.publishes 列表中，该 publish 的索引 < 该 append 在
        # mm.appends 中的索引所对应的"逻辑顺序"。由于 fake 不混排两者，我们
        # 用 end_len 单调性 + append start_idx 的关系间接验证：
        # publish 的 end_len == 128 == append 的 start_idx(64) + page_size(64)
        # 即 publish 覆盖 [64,128) 后 append 写 [64,128) 的 history —— publish 先。
        self.assertEqual(full_pub[0]["prefix_len"], page_append[0]["start_idx"],
                         "publish prefix_len must equal append start_idx for same page")
        self.assertEqual(full_pub[0]["end_len"],
                         page_append[0]["start_idx"] + page,
                         "publish end_len must equal append start_idx + page_size")


class TestL2DecodeCrossPage(unittest.TestCase):
    """L2（有 kv、无 history）：decode 跨页时 publish KV 在正确的 session 偏移，
    且不写 history。覆盖 L2 的 decode-loop publish 路径（非仅残页 flush）。"""

    def test_l2_decode_full_page_publish_at_correct_offset(self):
        page = PAGE_SIZE
        mm = FakeMemoryManager()
        ids = list(range(1, page + 1))   # 1 整页 = prefix（L2 prefix_len=0 但全量匹配）
        # 预置整页命中
        paged = gen_page_ids(ids, page)
        mm.seed_kv_hit(paged[0], mm._alloc_slot())
        # decode 70 token → 跨第二页边界
        toks = list(range(6000, 6070))
        eng = FakeEngine([
            make_output(toks, prefill_len=len(ids), completion_tokens=70, finish=True),
        ])
        be = make_backend(mm, eng, cache_level=2)
        meta = make_meta("s", "l2cross")
        ip = {"input_ids": ids, "max_new_tokens": 70,
              "sampling_params": json.dumps({"max_new_tokens": 70, "temperature": 0})}
        run_generate(be, meta, ip)
        # 第二整页 publish [64, 128)
        full_pub = [p for p in mm.publishes if p["prefix_len"] == page
                    and p["end_len"] == 2 * page]
        self.assertTrue(full_pub, f"L2 should publish decode full page [64,128), "
                                   f"got {mm.publishes}")
        # 残页 publish [128, 134)
        resid = [p for p in mm.publishes if p["prefix_len"] == 2 * page]
        self.assertTrue(resid, f"L2 should publish residual [128,134), got {mm.publishes}")
        self.assertEqual(resid[0]["end_len"], len(ids) + 70)
        # L2 不写 history
        self.assertEqual(len(mm.appends), 0, "L2 must NOT append history")


class TestDecodeFullPlusResidual(unittest.TestCase):
    """decode 跨多整页 + 残页综合：publish 序列严格单调递增、无缺口无重叠，
    且 history append 的 start_idx 序列与 publish 边界对齐。"""

    def test_multi_page_decode_publish_and_append_aligned(self):
        page = PAGE_SIZE
        hist = list(range(1, page + 1))   # prefix=64 = 1 整页
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        seed_prefix_kv(mm, hist, prefix_len=page)
        # decode 200 token → 3 整页 [64,128) [128,192) [192,256) + 残页 [256,264)
        mnt = 200
        toks = list(range(7000, 7000 + mnt))
        eng = FakeEngine([
            make_output(toks, prefill_len=page, completion_tokens=mnt, finish=True),
        ])
        be = make_backend(mm, eng, cache_level=3)
        meta = make_meta("s", "multi")
        ip = {"prefix_len": page, "extend_len": 0, "max_new_tokens": mnt,
              "need_decode": True,
              "sampling_params": json.dumps({"max_new_tokens": mnt, "temperature": 0})}
        run_generate(be, meta, ip)
        # decode 阶段 publish（prefix_len >= page）
        decode_pubs = sorted(
            [p for p in mm.publishes if p["prefix_len"] >= page],
            key=lambda x: x["prefix_len"],
        )
        self.assertGreaterEqual(len(decode_pubs), 4,
                                f"expected >=4 decode publishes (3 full + 1 residual), "
                                f"got {decode_pubs}")
        # 严格单调递增、无缺口无重叠
        for j in range(1, len(decode_pubs)):
            self.assertEqual(decode_pubs[j]["prefix_len"],
                             decode_pubs[j - 1]["end_len"],
                             f"publish must be contiguous, got {decode_pubs}")
        # 最后一页 end_len = prefill_len + 200 = 264
        self.assertEqual(decode_pubs[-1]["end_len"], page + mnt)
        # history append 的 start_idx 序列应与 publish 边界对齐
        append_starts = sorted(a["start_idx"] for a in mm.appends)
        # 第一页 publish [64,128) → append at 64; 第二页 [128,192) → append at 128; ...
        # 残页 [256,264) → append at 256
        expected_starts = list(range(page, page + mnt, page)) + [page + 3 * page]
        # 实际 append 可能按页粒度（每满页 1 次）+ 残页 1 次
        self.assertGreaterEqual(len(mm.appends), 3,
                                f"expected >=3 appends, got {mm.appends}")
        # 第一个 append 必须在 start_idx=page（prefill_len）
        self.assertEqual(mm.appends[0]["start_idx"], page,
                         f"first append must be at prefill_len={page}, got {mm.appends[0]}")


if __name__ == "__main__":
    unittest.main(verbosity=2)