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
        按 ``page_ids``/``start_len``/``end_len`` 窗口切片返回（模拟服务端
        首页/末页 token 裁剪）。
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
  - prefix 残页 + decode batch publish 严格单调排序；
  - history_info 短读 fail-fast；
  - publish 的 page 序列与 session 偏移正确。

运行::

    source omni_flow/deploy/create_env.sh
    python3 -m pytest omni_flow/compute_flow/llm/sglang_backend_test.py -v
"""

import asyncio
import json
import math
import os
import threading
import time
import unittest
from unittest import mock
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import torch

from omni_flow.compute_flow.llm.sglang_backend import (
    SglangBackend,
    SglangSessionJobData,
    SglangBackendException,
    _KVExecutorPools,
)
from omni_flow.control_flow.support.session_lock import SessionLockManager
from omni_flow.control_flow.protocol import RequestKey
from omni_flow.control_flow.roles.role import RequestMeta
from omni_flow.control_flow.roles.cancellation import ActivationCancelProbe
from omni_flow.control_flow.timeline.recorder import TimelineRecorder
from omni_flow.compute_flow.utils.gen_page_ids import (
    gen_page_id,
    gen_page_ids,
    HISTORY_INPUT_IDS_KEY,
    HISTORY_INPUT_HASH_IDS_KEY,
    HISTORY_INPUT_EMBS_KEY,
)
from omni_flow.data_flow.memory_manager_client import (
    MemoryManagerProtocolError,
    MemoryManagerRemoteError,
    MemoryManagerTransportError,
    PageAllocationResult,
)
from omni_flow.data_flow.global_params_memory_pool.history_snapshot import (
    HistorySessionPlan,
)
from omni_flow.data_flow.global_params_memory_pool.history_schema import (
    PersistedHistorySchema,
)
PAGE_SIZE = 64


class TestHistoryStorageSchema(unittest.TestCase):
    def test_explicit_history_page_count_is_independent_from_kv(self):
        class _MM:
            def __init__(self):
                self.allocations = []

            def alloc_global_params(self, **kwargs):
                self.allocations.append(kwargs)
                return torch.empty(0), kwargs["page_count"]

        backend = SglangBackend.__new__(SglangBackend)
        backend.memory_manager = _MM()
        backend._has_kv_cache = False
        backend._has_history_info = True
        backend._configured_history_info_page_count = 128
        backend.server_args = SimpleNamespace(page_size=4, max_total_tokens=8)
        backend.model_config = {"max_position_embeddings": 8}
        backend._history_schema = PersistedHistorySchema.from_cache_info(
            [(HISTORY_INPUT_IDS_KEY, torch.int32, 1)],
            input_names=[HISTORY_INPUT_IDS_KEY],
            output_names=[HISTORY_INPUT_IDS_KEY],
            server_output_names=[],
        )

        backend._SglangBackend__init_storage()

        self.assertEqual(backend.page_count, 2)
        self.assertEqual(backend.history_info_page_count, 128)
        self.assertEqual(backend.history_capacity_tokens, 512)
        self.assertEqual(backend.memory_manager.allocations[0]["page_count"], 128)

    def test_output_only_hash_is_part_of_complete_history_schema(self):
        class _MM:
            def __init__(self):
                self.allocations = []

            def alloc_global_params(self, **kwargs):
                self.allocations.append(kwargs)
                return torch.empty(0), kwargs["page_count"]

        backend = SglangBackend.__new__(SglangBackend)
        backend.memory_manager = _MM()
        backend._has_kv_cache = False
        backend._has_history_info = True
        backend.server_args = SimpleNamespace(
            page_size=4, max_total_tokens=8,
        )
        backend.model_config = {"max_position_embeddings": 8}
        backend.input_keys = [
            HISTORY_INPUT_IDS_KEY, HISTORY_INPUT_EMBS_KEY,
        ]
        backend.output_keys = [
            HISTORY_INPUT_IDS_KEY, HISTORY_INPUT_HASH_IDS_KEY,
            HISTORY_INPUT_EMBS_KEY,
        ]
        backend.server_output_keys = []
        backend.all_cache_info = [
            (HISTORY_INPUT_IDS_KEY, torch.int32, 1),
            (HISTORY_INPUT_HASH_IDS_KEY, torch.int32, 1),
            (HISTORY_INPUT_EMBS_KEY, torch.bfloat16, 4),
            ("declared_but_not_persisted", torch.float32, 2),
        ]
        backend._history_schema = PersistedHistorySchema.from_cache_info(
            backend.all_cache_info,
            input_names=backend.input_keys,
            output_names=backend.output_keys,
            server_output_names=backend.server_output_keys,
        )

        backend._SglangBackend__init_storage()

        allocations = backend.memory_manager.allocations
        self.assertEqual(
            [item["sub_names_list"] for item in allocations],
            [
                [[HISTORY_INPUT_IDS_KEY]],
                [[HISTORY_INPUT_EMBS_KEY]],
                [[HISTORY_INPUT_HASH_IDS_KEY]],
            ],
        )
        self.assertEqual(
            [item["post_shape"] for item in allocations],
            [(1,), (4,), (1,)],
        )
        self.assertTrue(all(item["mid_shape"] == (1,) for item in allocations))


class _NoopTimeline:
    """供 object.__new__ 构造的后端测试实例使用的 timeline 替身。"""

    def mark(self, *args, **kwargs):
        pass

    def value(self, *args, **kwargs):
        pass

    def enabled(self) -> bool:
        return False

    def now(self) -> float:
        return time.monotonic()


# ===========================================================================
# Fake MemoryManager
# ===========================================================================
class FakeMemoryManager:
    """复刻 generate 用到的 MemoryManager 子集，纯内存、确定性。"""

    def __init__(self, page_size: int = PAGE_SIZE):
        self.page_size = page_size
        # session_id -> List[int] (history_input_hash_ids 的逐 token 值)
        self._history: Dict[str, List[int]] = {}
        self._history_input_ids: Dict[str, List[int]] = {}
        self._history_metadata: Dict[str, Dict[str, Any]] = {}
        # 预置的 kv_cache 命中：page_id -> slot_id（模拟 radix cache / 跨机 transfer）
        self._kv_hit: Dict[int, int] = {}
        # alloc 幂等缓存：(name, req_id, page_ids_tuple) -> (match_slots, unmatch_slots)
        self._alloc_cache: Dict[Tuple, Tuple[List[int], List[int]]] = {}
        self._next_slot = 1000  # 新分配 slot 从这里发号
        # 记录所有 publish 调用，供断言
        self.publishes: List[Dict[str, Any]] = []
        self.match_calls: List[Dict[str, Any]] = []
        # 记录所有 append_to_global_parameters 调用
        self.appends: List[Dict[str, Any]] = []
        self.fail_publish = False
        self.fail_history_read: Optional[Exception] = None
        self.history_read_count = 0
        self.release_calls: List[Dict[str, str]] = []
        self.allocation_requests: List[Dict[str, Any]] = []
        self.underallocate_by = 0
        self.page_count_results: List[Optional[int]] = [1024]
        self.page_count_calls: List[Dict[str, Any]] = []
        self.readiness_calls: List[Dict[str, Any]] = []

    def get_page_count(self, name: str, http_timeout: float = 5.0):
        assert name == "kv_cache"
        self.page_count_calls.append({"name": name, "http_timeout": http_timeout})
        if len(self.page_count_results) > 1:
            return self.page_count_results.pop(0)
        return self.page_count_results[0]

    def wait_pages_ready_strict(
        self, name: str, session_id: str, page_ids: List[int], timeout: float = 10.0,
    ):
        from omni_flow.data_flow.memory_manager_client import PagesReadyResult

        self.readiness_calls.append({
            "name": name,
            "session_id": session_id,
            "page_ids": list(page_ids),
            "timeout": timeout,
        })
        return PagesReadyResult(
            ready=tuple(page_ids), timed_out=(), missing=(),
        )

    # ---- 测试辅助：写入 history ---------------------------------------
    def seed_history(
        self, session_id: str, hash_ids: List[int], input_ids: Optional[List[int]] = None,
    ):
        self._history[session_id] = list(hash_ids)
        self._history_input_ids[session_id] = list(
            hash_ids if input_ids is None else input_ids
        )

    def merge_session_metadata(self, session_id, namespace, value):
        self._history_metadata.setdefault(session_id, {})[namespace] = value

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

    def get_history_page_plan(self, session_id, start_len=0, end_len=-1):
        hist = self._history.get(session_id)
        if hist is None:
            return {"exists": False, "storage_page_ids": []}
        resolved_end = len(hist) if end_len == -1 else min(end_len, len(hist))
        resolved_start = max(0, min(start_len, resolved_end))
        return {
            "exists": True,
            "page_size": self.page_size,
            "total_len": len(hist),
            "storage_page_ids": list(range(
                resolved_start // self.page_size,
                (resolved_end + self.page_size - 1) // self.page_size,
            )),
            "start_in_page": resolved_start % self.page_size,
            "end_in_page": resolved_end % self.page_size,
            "resolved_start_len": resolved_start,
            "resolved_end_len": resolved_end,
            "extra_metadata": self._history_metadata.get(session_id, {}),
        }

    def get_history_plan_strict(
        self, session_id, start_len=0, end_len=-1, param_name="history_info",
    ):
        assert param_name == "history_info"
        return HistorySessionPlan.from_wire(
            session_id,
            self.get_history_page_plan(
                session_id, start_len=start_len, end_len=end_len,
            ),
        )

    def get_global_params(self, name, req_id, sub_names_list=None,
                          session_id=None, page_ids=None,
                          last_page_need_copy=True, start_len=None,
                          end_len=None, tensor_buffer=None, tolist=False):
        assert name == "history_info"
        self.history_read_count += 1
        if self.fail_history_read is not None:
            raise self.fail_history_read
        hashes = self._history.get(session_id, [])
        ids = self._history_input_ids.get(session_id, hashes)
        # 复刻服务端页裁剪：显式 page_ids 时 start_len/end_len 都是相对
        # 所传页窗口的偏移（见 memory_pool._get_global_params_impl 的断言
        # 0 < end_len <= len(page_ids)*page_size）；session 解析时才是绝对
        # token 偏移。
        abs_start = 0
        abs_end = end_len
        if page_ids:
            base = page_ids[0] * self.page_size
            abs_start = base + (start_len or 0)
            abs_end = base + end_len if end_len is not None else None
        elif start_len:
            abs_start = start_len
        if abs_end is not None:
            hashes = hashes[abs_start:abs_end]
            ids = ids[abs_start:abs_end]
        elif abs_start:
            hashes = hashes[abs_start:]
            ids = ids[abs_start:]
        names = [
            name for dimension in (sub_names_list or [])
            for name in dimension
        ]
        if len(names) > 1:
            return {
                HISTORY_INPUT_IDS_KEY: list(ids),
                HISTORY_INPUT_HASH_IDS_KEY: list(hashes),
            }
        if names and names[0] == HISTORY_INPUT_IDS_KEY:
            return list(ids)
        return list(hashes)

    def read_history_snapshot(
        self, plan, fields, *, req_id, name="history_info", tolist=False,
    ):
        fields = tuple(fields)
        if plan.row_count == 0:
            raw_values = (
                {field: [] for field in fields} if len(fields) != 1 else []
            )
        else:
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

    def match_session_prefix(self, name, session_id, query_page_ids,
                             truncate_mismatch=False, truncate_len=None,
                             check_candidate_groups=True):
        query_page_ids = list(query_page_ids or [])
        self.match_calls.append(dict(
            name=name, session_id=session_id,
            query_page_ids=query_page_ids, truncate_len=truncate_len,
        ))
        matched = 0
        for pid in query_page_ids:
            if pid not in self._kv_hit:
                break
            matched += 1
        history = self._history.get(session_id, [])
        if truncate_len is not None and truncate_len < len(history):
            history = history[:truncate_len]
            self._history[session_id] = history
        prefill_len = len(history)
        return {
            "exists": bool(prefill_len),
            "total_len": prefill_len,
            "page_size": self.page_size,
            "matched_count": matched,
        }

    def match_session_prefix_strict(
        self, name, session_id, query_page_ids,
        truncate_mismatch=False, truncate_len=None,
        check_candidate_groups=True,
    ):
        before_len = len(self._history.get(session_id, ()))
        self.match_session_prefix(
            name,
            session_id,
            query_page_ids,
            truncate_mismatch=truncate_mismatch,
            truncate_len=truncate_len,
            check_candidate_groups=check_candidate_groups,
        )
        history = self._history.get(session_id, [])
        if not history:
            return {
                "exists": False,
                "page_size": 0,
                "total_len": 0,
                "matched_count": 0,
                "matched_page_ids": [],
                "session_page_count": 0,
                "truncated": False,
                "candidate_invalid_at": -1,
            }
        page_count = math.ceil(len(history) / self.page_size)
        storage_page_ids = list(range(page_count))
        return {
            "exists": True,
            "page_size": self.page_size,
            "total_len": len(history),
            "matched_count": page_count,
            "matched_page_ids": storage_page_ids,
            "session_page_count": page_count,
            "truncated": len(history) < before_len,
            "candidate_invalid_at": -1,
        }

    def match_global_page_prefix(self, name, query_page_ids):
        """Fake 的全局内容索引；命中不依赖 session。"""
        matched = 0
        for pid in query_page_ids:
            if pid not in self._kv_hit:
                break
            matched += 1
        return {
            "matched_count": matched,
            "matched_page_ids": list(query_page_ids[:matched]),
            "candidate_invalid_at": matched if matched < len(query_page_ids) else -1,
        }

    def alloc_global_params_by_page_ids(self, name, paged_hash_ids, alloc_num,
                                        last_page_need_copy=False, req_id=None,
                                        session_id=None, blocking=False):
        del blocking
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

        if self.underallocate_by:
            unmatch_slots = unmatch_slots[:-self.underallocate_by]
        self._alloc_cache[key] = (list(match_slots), list(unmatch_slots))
        return list(match_slots), list(unmatch_slots)

    def allocate_pages_strict(
        self, name, page_ids, alloc_num, *, req_id, session_id=None,
        copy_last_page=False, blocking=False, timeout=None,
    ):
        del timeout
        matched, new = self.alloc_global_params_by_page_ids(
            name,
            list(page_ids),
            alloc_num,
            last_page_need_copy=copy_last_page,
            req_id=req_id,
            session_id=session_id,
            blocking=blocking,
        )
        return PageAllocationResult(tuple(matched), tuple(new))

    def allocate_page_intent(
        self, name, intent, *, req_id, session_id=None,
        blocking=False, timeout=None,
    ):
        self.allocation_requests.append({
            "name": name,
            "intent": intent,
            "req_id": req_id,
            "session_id": session_id,
            "blocking": blocking,
            "timeout": timeout,
        })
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

    def release_tmp_cache(self, req_id, session_id):
        self.release_calls.append(dict(req_id=req_id, session_id=session_id))

    def publish_global_params(self, name, session_id, req_id, page_ids, slots,
                              prefix_len, end_len, retain_session_mapping=True):
        if self.fail_publish:
            raise RuntimeError("injected publish failure")
        self.publishes.append(dict(
            name=name, session_id=session_id, req_id=req_id,
            page_ids=list(page_ids), slots=list(slots),
            prefix_len=prefix_len, end_len=end_len,
            retain_session_mapping=retain_session_mapping,
        ))

    def append_to_global_parameters(self, param_name, session_id, req_id,
                                    update_tensor_dict, start_idx=None, session_metadata=None):
        self.appends.append(dict(
            param_name=param_name, session_id=session_id, req_id=req_id,
            keys=list(update_tensor_dict.keys()), start_idx=start_idx,
        ))
        hash_ids = update_tensor_dict.get(HISTORY_INPUT_HASH_IDS_KEY)
        if hash_ids is not None:
            values = hash_ids.flatten().tolist() if isinstance(hash_ids, torch.Tensor) else list(hash_ids)
            history = self._history.setdefault(session_id, [])
            write_at = len(history) if start_idx is None else int(start_idx)
            del history[write_at:]
            history.extend(int(v) for v in values)
        input_ids = update_tensor_dict.get(HISTORY_INPUT_IDS_KEY)
        if input_ids is not None:
            values = input_ids.flatten().tolist() if isinstance(input_ids, torch.Tensor) else list(input_ids)
            history = self._history_input_ids.setdefault(session_id, [])
            write_at = len(history) if start_idx is None else int(start_idx)
            del history[write_at:]
            history.extend(int(v) for v in values)
        if session_metadata is not None:
            namespace, value = session_metadata
            self.merge_session_metadata(session_id, namespace, value)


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
                             data_parallel_rank, audio_data=None):
        self.calls.append(dict(
            input_ids=list(input_ids),
            sampling_params=dict(sampling_params),
            input_extra_infos=input_extra_infos,
            audio_data=audio_data,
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
                 has_history: bool = True,
                 has_kv: bool = True) -> SglangBackend:
    """绕过 __init__，按两个独立能力位构造最小可用后端。"""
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
    be._inbound_resource_lock = threading.Lock()
    be._inbound_tensor_copy_flights = {}
    be._inbound_media_leases = {}
    be.stream = True
    be._has_history_info = bool(has_history)
    be._has_kv_cache = bool(has_kv)
    be._timeline = _NoopTimeline()
    # Unit calls consume the backend directly and therefore have no
    # GraphCallContext idle-resource callback.  Tests that exercise the full
    # two-phase admission fence enable this flag explicitly.
    be._defer_generate_admission_until_tmp_release = False
    # Production backends own two dedicated pools.  Unit backends deliberately
    # use asyncio's shared executor so hundreds of short-lived fixtures do not
    # leak per-instance worker threads.
    be._kv_executors = None
    be._activation_cancel_probe = ActivationCancelProbe(lambda _request: False)

    # server_args.page_size
    class _SA:
        page_size = PAGE_SIZE
    be.server_args = _SA()

    be.history_input_ids_key = HISTORY_INPUT_IDS_KEY
    be.history_input_hash_ids_key = HISTORY_INPUT_HASH_IDS_KEY
    # history 能力打开时 input/output buffer 都包含 ids/hash_ids；关闭时 token
    # 直接走 SGLang 输出，不触达 history_info。
    if has_history:
        be.input_keys = [HISTORY_INPUT_IDS_KEY, HISTORY_INPUT_HASH_IDS_KEY]
        be.server_output_keys = [HISTORY_INPUT_IDS_KEY, HISTORY_INPUT_HASH_IDS_KEY]
        be.output_keys = [HISTORY_INPUT_IDS_KEY, HISTORY_INPUT_HASH_IDS_KEY]
        be.all_cache_info = [
            (HISTORY_INPUT_IDS_KEY, torch.int32, 1),
            (HISTORY_INPUT_HASH_IDS_KEY, torch.int32, 1),
        ]
    else:
        be.input_keys = []
        be.server_output_keys = []
        be.output_keys = []
        be.all_cache_info = []
    be._history_schema = (
        PersistedHistorySchema.from_cache_info(
            be.all_cache_info,
            input_names=be.input_keys,
            output_names=be.output_keys,
            server_output_names=be.server_output_keys,
        )
        if has_history else None
    )
    # 容量校验字段（capacity-check at generate 头部）：测试给足够大的容量，
    # 不触发 input-too-long 分支。
    be.kv_capacity_tokens = 10 ** 9
    be.history_capacity_tokens = 10 ** 9
    be.kv_allocation_timeout = 10.0
    be._timeline = TimelineRecorder(name)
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
        session_id=session_id, dp_room=0, gc_id=rid,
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
class TestStoragePageCount(unittest.TestCase):
    """启动期 KV page_count 查询不能将临时 IPC 超时转成 NoneType 崩溃。"""

    def test_retries_transient_none_and_uses_extended_timeout(self):
        mm = FakeMemoryManager()
        mm.page_count_results = [None, 18002]
        be = make_backend(mm, FakeEngine([]))
        be.kv_page_count_max_attempts = 2
        be.kv_page_count_timeout_seconds = 17.0
        be.kv_page_count_retry_interval_seconds = 0.0

        self.assertEqual(be._get_kv_page_count_for_storage(), 18002)
        self.assertEqual(
            [call["http_timeout"] for call in mm.page_count_calls], [17.0, 17.0]
        )

    def test_raises_actionable_error_after_all_attempts_fail(self):
        mm = FakeMemoryManager()
        mm.page_count_results = [None]
        be = make_backend(mm, FakeEngine([]), name="llm")
        be.kv_page_count_max_attempts = 2
        be.kv_page_count_timeout_seconds = 0.0
        be.kv_page_count_retry_interval_seconds = 0.0

        with self.assertRaisesRegex(
            RuntimeError, r"llm.*kv_cache.*after 2 attempt"
        ):
            be._get_kv_page_count_for_storage()
        self.assertEqual(len(mm.page_count_calls), 2)


class TestFrameTyping(unittest.TestCase):
    """帧类型识别（only_prefill / intermediate / prefill）。"""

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
            "prefill_len": 100,
            "only_prefill": True,
            "sampling_params": json.dumps({"max_new_tokens": 0}),
        }
        outs = run_generate(be, meta, ip)
        # recompute 帧不向 entry 发任何 token / finish 帧
        self.assertEqual(outs, [], f"recompute frame should yield nothing, got {outs}")
        # 正常 terminal callback 已构成 drain barrier，无需再发冗余 abort。
        self.assertNotIn("rc0", eng.tokenizer_manager.aborted)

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
            "prefill_len": 10,
            "max_new_tokens": 4,
            "sampling_params": json.dumps({"max_new_tokens": 4, "temperature": 0}),
        }
        run_generate(be, meta, ip)
        # engine 收到的 sampling_params.max_new_tokens 必须被强制为 1
        self.assertEqual(len(eng.calls), 1)
        self.assertEqual(eng.calls[0]["sampling_params"]["max_new_tokens"], 1)


class TestHistoryConsistency(unittest.TestCase):
    """history_info 长度校验。"""

    def test_merge_input_step_frame_boundary_is_consumed_by_next_run(self):
        """独立 step invocation 的 rollback 边界必须传给后续 run invocation。"""
        mm = FakeMemoryManager()
        mm.seed_history("s", list(range(100)))
        be = make_backend(mm, FakeEngine([]))
        be._emit_recompute_frame = False
        meta = make_meta("s", "rollback")

        self.assertEqual(list(be.merge_input(meta, {"request_step": 50})), [])
        outs = list(be.merge_input(meta, {
            "text_ids": torch.tensor([1001, 1002], dtype=torch.int32),
            "text_emb": torch.ones((2, 4), dtype=torch.float32),
        }))

        self.assertEqual(outs, [{"prefill_len": 52, "kv_prefix_len": 50}])
        self.assertEqual(mm.match_calls[-2]["truncate_len"], 50)
        self.assertIsNone(mm.match_calls[-1]["truncate_len"])
        self.assertEqual(mm.appends[-1]["start_idx"], 50)
        self.assertEqual(mm._history["s"], list(range(50)) + [1001, 1002])
        self.assertFalse(hasattr(be, "_merge_input_step_base_offsets"))
        self.assertEqual(mm.history_read_count, 0)

    def test_merge_input_without_step_appends_at_latest_history_tail(self):
        mm = FakeMemoryManager()
        mm.seed_history("s", list(range(10)))
        be = make_backend(mm, FakeEngine([]))
        be._emit_recompute_frame = False

        first = list(be.merge_input(make_meta("s", "append-1"), {
            "text_ids": torch.tensor([10, 11], dtype=torch.int32),
            "text_emb": torch.ones((2, 4), dtype=torch.float32),
        }))
        second = list(be.merge_input(make_meta("s", "append-2"), {
            "text_ids": torch.tensor([12], dtype=torch.int32),
            "text_emb": torch.ones((1, 4), dtype=torch.float32),
        }))

        self.assertEqual(first, [{"prefill_len": 12, "kv_prefix_len": 10}])
        self.assertEqual(second, [{"prefill_len": 13, "kv_prefix_len": 12}])
        self.assertEqual([a["start_idx"] for a in mm.appends[-2:]], [10, 12])
        self.assertEqual(mm._history["s"], list(range(13)))
        self.assertEqual(mm.history_read_count, 0)

    def test_prefill_only_short_read_returns_virtual_completion(self):
        # merge_input 与 generate 间 history 缺页时，prefill-only 不启动 engine，
        # 但返回逻辑长度完成帧，供图内该中间 invocation 正常收敛。
        mm = FakeMemoryManager()
        mm.seed_history("s", list(range(1, 51)))  # 只有 50
        eng = FakeEngine([])
        be = make_backend(mm, eng)
        meta = make_meta("s", "short0")
        ip = {
            "prefill_len": 100,
            "only_prefill": True,
            "sampling_params": json.dumps({"max_new_tokens": 0}),
        }
        outs = run_generate(be, meta, ip)
        self.assertEqual(outs, [{
            "step": 100,
            "prefill_down": True,
            "prefill_defer_reason": "history_missing",
        }])
        self.assertEqual(len(eng.calls), 0)

    def test_decode_short_read_still_fails_fast(self):
        mm = FakeMemoryManager()
        mm.seed_history("s", list(range(1, 51)))
        be = make_backend(mm, FakeEngine([]))
        with self.assertRaises(SglangBackendException):
            run_generate(be, make_meta("s", "short-decode"), {
                "prefill_len": 100,
                "max_new_tokens": 1,
                "sampling_params": json.dumps({"max_new_tokens": 1}),
            })

    def test_prefill_only_evicted_page_error_returns_virtual_completion(self):
        mm = FakeMemoryManager()
        mm.fail_history_read = ValueError("history page evicted")
        eng = FakeEngine([])
        be = make_backend(mm, eng)
        outs = run_generate(be, make_meta("s", "evicted-prefill"), {
            "prefill_len": 100,
            "only_prefill": True,
        })
        self.assertEqual(outs[0]["step"], 100)
        self.assertTrue(outs[0]["prefill_down"])
        self.assertEqual(outs[0]["prefill_defer_reason"], "history_missing")
        self.assertEqual(eng.calls, [])

    def test_decode_authoritative_missing_uses_public_missing_envelope(self):
        mm = FakeMemoryManager()
        eng = FakeEngine([])
        be = make_backend(mm, eng)

        with self.assertRaises(SglangBackendException) as ctx:
            run_generate(be, make_meta("missing", "decode-missing"), {
                "prefill_len": PAGE_SIZE,
                "max_new_tokens": 1,
            })

        self.assertTrue(ctx.exception.data["task_abort"])
        self.assertEqual(
            ctx.exception.data["__backend_error_kind"],
            "history_session_missing",
        )
        self.assertEqual(
            ctx.exception.data["__backend_error_type"],
            "HistorySessionMissingError",
        )
        self.assertEqual(eng.calls, [])

    def test_prefill_only_rpc_failure_is_not_deferred_as_history_missing(self):
        expected_kinds = {
            MemoryManagerTransportError: "memory_manager_transport",
            MemoryManagerProtocolError: "memory_manager_protocol",
        }
        for error_type, expected_kind in expected_kinds.items():
            with self.subTest(error_type=error_type.__name__):
                mm = FakeMemoryManager()

                def fail_plan(*_args, **_kwargs):
                    raise error_type("get_history_page_plan", "injected")

                mm.get_history_plan_strict = fail_plan
                eng = FakeEngine([])
                be = make_backend(mm, eng)
                with self.assertRaises(SglangBackendException) as ctx:
                    run_generate(be, make_meta("s", "prefill-rpc-failure"), {
                        "prefill_len": PAGE_SIZE,
                        "only_prefill": True,
                    })

                self.assertEqual(
                    ctx.exception.data["__backend_error_kind"], expected_kind,
                )
                self.assertEqual(
                    ctx.exception.data["__backend_error_type"],
                    error_type.__name__,
                )
                self.assertEqual(
                    ctx.exception.data["__backend_operation"],
                    "get_history_page_plan",
                )
                self.assertEqual(eng.calls, [])


    def test_graph_history_metadata_snapshot_checks_length(self):
        mm = FakeMemoryManager()
        mm.seed_history("s", list(range(10)))
        engine = FakeEngine([])
        be = make_backend(mm, engine)
        with self.assertLogs(
            "omni_flow.compute_flow.llm.sglang_backend", level="WARNING"
        ) as logs:
            run_generate(be, make_meta("s", "stale-length"), {
                "prefill_len": 9,
                "history_extra_metadata": {},
                "sampling_params": json.dumps({"max_new_tokens": 1}),
            })
        self.assertTrue(engine.calls)
        self.assertIn("history length mismatch", "\n".join(logs.output))

    def test_graph_history_metadata_snapshot_checks_content(self):
        mm = FakeMemoryManager()
        mm.seed_history("s", list(range(10)))
        mm._history_metadata["s"] = {"layout": {"version": 2}}
        engine = FakeEngine([])
        be = make_backend(mm, engine)
        with self.assertLogs(
            "omni_flow.compute_flow.llm.sglang_backend", level="WARNING"
        ) as logs:
            run_generate(be, make_meta("s", "stale-layout"), {
                "prefill_len": 10,
                "history_extra_metadata": {"layout": {"version": 1}},
                "sampling_params": json.dumps({"max_new_tokens": 1}),
            })
        self.assertTrue(engine.calls)
        self.assertIn("history metadata mismatch", "\n".join(logs.output))


class TestPrefixAdjustmentHook(unittest.TestCase):
    """Generic matching stays content based; model hooks may only roll back."""

    @staticmethod
    def _build(hit_tokens: int):
        mm = FakeMemoryManager()
        history = list(range(1, 6315))
        mm.seed_history("s", history)
        seed_prefix_kv(mm, history, hit_tokens)
        return make_backend(mm, FakeEngine([])), history

    def test_generic_backend_reuses_longest_content_prefix(self):
        be, history = self._build(6272)
        plan = be._resolve_hash_plan(
            make_meta("s", "generic"),
            {"prefill_len": len(history), "max_new_tokens": 2048},
            {"max_new_tokens": 2048, "temperature": 0.0},
        )
        self.assertEqual(plan.prefix_len, 6272)
        self.assertEqual(plan.extend_len, 42)

    def test_pd_handoff_matches_kv_only_through_published_boundary(self):
        # Prefill publishes KV through P, then appends one sampled relay token
        # to history. Decode must read the complete P+1 history while deriving
        # the final short-page content id from only the published P tokens.
        kv_prefix_len = 311
        history = list(range(1, kv_prefix_len + 2))
        mm = FakeMemoryManager()
        mm.seed_history("s", history)
        seed_prefix_kv(mm, history[:kv_prefix_len], kv_prefix_len)
        be = make_backend(mm, FakeEngine([]))

        plan = be._resolve_hash_plan(
            make_meta("s", "pd-seam"),
            {
                "prefill_len": len(history),
                "kv_prefix_len": kv_prefix_len,
                "max_new_tokens": 1023,
            },
            {"max_new_tokens": 1023, "temperature": 0.0},
        )

        self.assertEqual(plan.prefill_len, kv_prefix_len + 1)
        self.assertEqual(plan.prefix_len, kv_prefix_len)
        self.assertEqual(plan.extend_len, 1)
        self.assertFalse(plan.force_copy_last_page)
        self.assertEqual(plan.engine_prefix_len, kv_prefix_len)
        self.assertEqual(plan.engine_extend_len, 1)

    def test_stateless_pd_handoff_matches_final_short_page_through_kv_boundary(self):
        # The KV-only DeepSeek graph carries prompt ids directly instead of via
        # history_info.  P is intentionally not page-aligned: hashing the full
        # P+1 decode input would produce a different final-page id and lose the
        # prefill provider hit.
        kv_prefix_len = PAGE_SIZE + 7
        prompt_ids = list(range(1, kv_prefix_len + 1))
        relay_token = 9001
        mm = FakeMemoryManager()
        seed_prefix_kv(mm, prompt_ids, kv_prefix_len)
        be = make_backend(
            mm, FakeEngine([]), has_history=False, has_kv=True,
        )

        plan = be._resolve_hash_plan(
            make_meta("s", "stateless-pd-short-page"),
            {
                "input_ids": prompt_ids,
                "append_input_ids": [relay_token],
                "prefill_len": kv_prefix_len + 1,
                "kv_prefix_len": kv_prefix_len,
                "max_new_tokens": 16,
            },
            {"max_new_tokens": 16, "temperature": 0.0},
        )

        self.assertEqual(plan.engine_input_ids, prompt_ids + [relay_token])
        self.assertEqual(plan.prefill_len, kv_prefix_len + 1)
        self.assertEqual(plan.prefix_len, kv_prefix_len)
        self.assertEqual(plan.extend_len, 1)
        self.assertEqual(plan.engine_prefix_len, kv_prefix_len)
        self.assertEqual(plan.engine_extend_len, 1)
        self.assertFalse(plan.force_copy_last_page)
        self.assertEqual(
            list(plan.content_page_ids), gen_page_ids(prompt_ids, PAGE_SIZE),
        )

    def test_stateless_pd_handoff_rejects_kv_boundary_past_input(self):
        be = make_backend(
            FakeMemoryManager(), FakeEngine([]),
            has_history=False, has_kv=True,
        )

        with self.assertRaises(SglangBackendException) as raised:
            be._resolve_hash_plan(
                make_meta("s", "bad-stateless-pd-seam"),
                {
                    "input_ids": [11, 22],
                    "append_input_ids": [33],
                    "prefill_len": 3,
                    "kv_prefix_len": 4,
                    "max_new_tokens": 1,
                },
                {"max_new_tokens": 1},
            )
        self.assertIn(
            "invalid kv_prefix_len=4",
            raised.exception.data["__backend_msg"],
        )

    def test_pd_handoff_rejects_kv_boundary_past_input(self):
        mm = FakeMemoryManager()
        mm.seed_history("s", list(range(10)))
        be = make_backend(mm, FakeEngine([]))

        with self.assertRaises(SglangBackendException) as raised:
            be._resolve_hash_plan(
                make_meta("s", "bad-pd-seam"),
                {
                    "prefill_len": 10,
                    "kv_prefix_len": 11,
                    "max_new_tokens": 1,
                },
                {"max_new_tokens": 1},
            )
        self.assertIn(
            "invalid kv_prefix_len=11",
            raised.exception.data["__backend_msg"],
        )

    def test_pd_handoff_hook_cannot_promote_past_published_boundary(self):
        kv_prefix_len = 9
        history = list(range(10))
        mm = FakeMemoryManager()
        mm.seed_history("s", history)
        seed_prefix_kv(mm, history[:kv_prefix_len], kv_prefix_len)
        be = make_backend(mm, FakeEngine([]))
        be._adjust_matched_prefix_len = lambda **_: len(history)

        with self.assertRaisesRegex(ValueError, "published KV prefix"):
            be._resolve_hash_plan(
                make_meta("s", "bad-pd-promotion"),
                {
                    "prefill_len": len(history),
                    "kv_prefix_len": kv_prefix_len,
                    "max_new_tokens": 1,
                },
                {"max_new_tokens": 1},
            )

    def test_model_hook_can_roll_back_to_attention_safe_boundary(self):
        be, history = self._build(6272)
        be._adjust_matched_prefix_len = lambda **_: 6144
        plan = be._resolve_hash_plan(
            make_meta("s", "hook"),
            {"prefill_len": len(history), "max_new_tokens": 2048},
            {"max_new_tokens": 2048, "temperature": 0.0},
        )
        self.assertEqual(plan.prefix_len, 6144)
        self.assertEqual(plan.extend_len, 170)
        self.assertFalse(plan.force_copy_last_page)

    def test_model_hook_preserves_exact_non_aligned_boundary_for_residual_cow(self):
        be, history = self._build(6272)
        be._adjust_matched_prefix_len = lambda **_: 6110
        plan = be._resolve_hash_plan(
            make_meta("s", "hook-residual"),
            {"prefill_len": len(history), "max_new_tokens": 2048},
            {"max_new_tokens": 2048, "temperature": 0.0},
        )
        # Do not round down to page 6080.  The synthetic 30-token page id
        # was never published; reuse/COW the containing canonical page through
        # 6144 while exposing only [6080, 6110) as logical prefix locations.
        self.assertEqual(plan.prefix_len, 6110)
        self.assertEqual(plan.prefix_len % PAGE_SIZE, 30)
        self.assertEqual(plan.prefix_tail_source_end, 6144)
        self.assertEqual(plan.extend_len, len(history) - 6110)
        self.assertFalse(plan.force_copy_last_page)

        synthetic_tail = gen_page_ids(history[:6110], PAGE_SIZE)[-1]
        containing_page = gen_page_ids(history[:6144], PAGE_SIZE)[-1]
        self.assertNotEqual(synthetic_tail, containing_page)

        be._alloc_kv_slots(
            session_id="s", rid="hook-residual", hash_ids=history,
            prefix_len=plan.prefix_len, prefill_len=plan.prefill_len,
            max_new_tokens=plan.max_new_tokens, is_prefill_role=False,
            prefix_tail_source_end=plan.prefix_tail_source_end,
        )
        alloc_page_ids = next(
            key[2] for key in be.memory_manager._alloc_cache
            if key[1] == "hook-residual"
        )
        self.assertEqual(alloc_page_ids[-1], containing_page)

    def test_model_hook_can_promote_to_cached_atomic_block_end(self):
        be, history = self._build(6144)
        be._adjust_matched_prefix_len = lambda **_: 6208
        plan = be._resolve_hash_plan(
            make_meta("s", "promote-hook"),
            {"prefill_len": len(history), "max_new_tokens": 2048},
            {"max_new_tokens": 2048},
        )
        self.assertEqual(plan.prefix_len, 6208)
        self.assertEqual(plan.extend_len, len(history) - 6208)
        self.assertFalse(plan.force_copy_last_page)

    def test_model_hook_boundary_must_be_within_prefill(self):
        be, history = self._build(6144)
        be._adjust_matched_prefix_len = lambda **_: len(history) + 1
        with self.assertRaisesRegex(ValueError, "within the current prefill"):
            be._resolve_hash_plan(
                make_meta("s", "bad-hook"),
                {"prefill_len": len(history), "max_new_tokens": 2048},
                {"max_new_tokens": 2048},
            )

    def test_full_match_hook_sees_seam_shifted_engine_boundary(self):
        # 全命中 + decode：seam(-1) 先平移，hook 审判的是 engine 边界 P-1；
        # hook 保留时 allocation 视图保持原匹配值，engine 字段已物化 P-1/1。
        be, history = self._build(6314)  # 全命中
        seen = {}

        def hook(*, prefix_len, prefill_len, **_):
            seen["prefix_len"] = prefix_len
            return prefix_len

        be._adjust_matched_prefix_len = hook
        plan = be._resolve_hash_plan(
            make_meta("s", "seam"),
            {"prefill_len": len(history), "max_new_tokens": 2048},
            {"max_new_tokens": 2048, "temperature": 0.0},
        )
        self.assertEqual(seen["prefix_len"], 6313)
        self.assertEqual(plan.prefix_len, 6314)
        self.assertEqual(plan.extend_len, 0)
        self.assertTrue(plan.force_copy_last_page)
        # engine 视图已在 _resolve_hash_plan 统一物化：seam 退回 extend。
        self.assertEqual(plan.engine_prefix_len, 6313)
        self.assertEqual(plan.engine_extend_len, 1)

    def test_kv_only_aligned_full_match_shifts_hook_and_cows_last_page(self):
        # Stateless/L2 必须与 history 路径采用同一顺序：完整页命中时，
        # hook 先看到最终 engine seam=P-1；allocation 仍保留 P 的内容命中，
        # 但最后一页必须 COW，不能让 engine 覆写全局只读页。
        input_ids = list(range(1, PAGE_SIZE + 1))
        mm = FakeMemoryManager()
        seed_prefix_kv(mm, input_ids, len(input_ids))
        be = make_backend(
            mm, FakeEngine([]), has_history=False, has_kv=True,
        )
        seen = {}

        def hook(*, prefix_len, **_):
            seen["prefix_len"] = prefix_len
            return prefix_len

        be._adjust_matched_prefix_len = hook
        plan = be._resolve_hash_plan(
            make_meta("s", "kv-only-aligned-seam"),
            {"input_ids": input_ids, "max_new_tokens": 1},
            {"max_new_tokens": 1},
        )

        self.assertEqual(seen["prefix_len"], PAGE_SIZE - 1)
        self.assertEqual(plan.prefix_len, PAGE_SIZE)
        self.assertEqual(plan.extend_len, 0)
        self.assertTrue(plan.force_copy_last_page)
        self.assertEqual(plan.engine_prefix_len, PAGE_SIZE - 1)
        self.assertEqual(plan.engine_extend_len, 1)

        page_id = gen_page_ids(input_ids, PAGE_SIZE)[0]
        immutable_slot = mm._kv_hit[page_id]
        slots, _, prefix_hit_pages, _, _, write_slots = be._alloc_kv_slots(
            session_id="s", rid="kv-only-aligned-seam",
            hash_ids=plan.hash_ids, prefix_len=plan.prefix_len,
            prefill_len=plan.prefill_len,
            max_new_tokens=plan.max_new_tokens,
            is_prefill_role=plan.is_prefill_role,
            force_copy_last_page=plan.force_copy_last_page,
        )
        self.assertEqual(prefix_hit_pages, 0)
        self.assertEqual(write_slots[0], slots[0])
        self.assertNotEqual(slots[0], immutable_slot)

    def test_kv_only_atomic_seam_rolls_back_before_force_cow_decision(self):
        # 原子区间 [48,64) 恰好结束在完整命中页边界。若 hook 错看 P=64，
        # 它会放行；随后普通 force seam 静默改成 63，正好切进原子区间。
        # 正确顺序让 hook 看 63 并回滚到 48，同时复用完整发布页作为 COW source。
        input_ids = list(range(1, PAGE_SIZE + 1))
        mm = FakeMemoryManager()
        seed_prefix_kv(mm, input_ids, len(input_ids))
        be = make_backend(
            mm, FakeEngine([]), has_history=False, has_kv=True,
        )
        seen = {}

        def atomic_hook(*, prefix_len, **_):
            seen["prefix_len"] = prefix_len
            return 48 if 48 < prefix_len < PAGE_SIZE else prefix_len

        be._adjust_matched_prefix_len = atomic_hook
        plan = be._resolve_hash_plan(
            make_meta("s", "kv-only-atomic-seam"),
            {"input_ids": input_ids, "max_new_tokens": 1},
            {"max_new_tokens": 1},
        )

        self.assertEqual(seen["prefix_len"], PAGE_SIZE - 1)
        self.assertEqual(plan.prefix_len, 48)
        self.assertEqual(plan.extend_len, PAGE_SIZE - 48)
        self.assertFalse(plan.force_copy_last_page)
        self.assertEqual(plan.engine_prefix_len, 48)
        self.assertEqual(plan.engine_extend_len, PAGE_SIZE - 48)
        self.assertEqual(plan.prefix_tail_source_end, PAGE_SIZE)

    def test_hook_rollback_beyond_seam_clears_force_copy(self):
        # hook 把边界打回到 seam 之前：allocation 视图同步到回滚后边界，
        # seam 落进长 extend（写页全新分配），COW 补丁清除。
        be, history = self._build(6314)  # 全命中
        be._adjust_matched_prefix_len = lambda **_: 1216
        plan = be._resolve_hash_plan(
            make_meta("s", "seam-rollback"),
            {"prefill_len": len(history), "max_new_tokens": 2048},
            {"max_new_tokens": 2048, "temperature": 0.0},
        )
        self.assertEqual(plan.prefix_len, 1216)
        self.assertEqual(plan.extend_len, len(history) - 1216)
        self.assertFalse(plan.force_copy_last_page)
        # 回滚后 flag 已清，engine 视图与 allocation 视图一致。
        self.assertEqual(plan.engine_prefix_len, 1216)
        self.assertEqual(plan.engine_extend_len, len(history) - 1216)



class TestHunyuanJointFullPolicy(unittest.TestCase):
    @staticmethod
    def _backend(block_ids):
        from omni_flow.examples.hunyuan_image3_pipeline.role_impl.hunyuan_image3_llm import (
            HunyuanImage3LlmBackend,
        )

        mm = FakeMemoryManager()
        mm.seed_history("s", list(block_ids))
        be = object.__new__(HunyuanImage3LlmBackend)
        be.memory_manager = mm
        be.server_args = type("Args", (), {"page_size": PAGE_SIZE})()
        tags = sorted({int(x) for x in block_ids if int(x) >= 0})
        mm._history_metadata["s"] = {"hunyuan_image3": {
            "version": 1,
            "blocks": [{"start": tag >> 32, "end": tag & 0xFFFFFFFF,
                        "attention": "joint_full", "positions": []}
                       for tag in tags],
        }}
        return be

    @staticmethod
    def _pack_block(start: int, end: int) -> int:
        """Per-token packed int64 block tag: ``(start << 32) | end``."""
        return (start << 32) | end

    def test_cut_inside_joint_block_rolls_back_to_exact_start(self):
        # text [0,6110), joint block [6110,6207), text suffix [6207,6314).
        # A 6144-token cache hit lands strictly inside the block — but an
        # in-block page hit is provably partition-identical (hash ids bind
        # image identity + block extent + in-block position, and sequential
        # prefix matching pins the global start), so the match is kept.
        block_ids = [-1] * 6110 + [self._pack_block(6110, 6207)] * 97 + [-1] * 107
        be = self._backend(block_ids)
        adjusted = be._adjust_matched_prefix_len(
            meta=make_meta("s", "joint"), input_params={},
            history_hash_ids=list(range(len(block_ids))),
            prefix_len=6144, prefill_len=len(block_ids),
        )
        self.assertEqual(adjusted, 6110)

    def test_cut_inside_block_promotes_to_exact_cached_block_end(self):
        block_start, block_end, total = 1230, 6351, 10452
        tag = self._pack_block(block_start, block_end)
        block_ids = ([-1] * block_start + [tag] * (block_end - block_start)
                     + [-1] * (total - block_end))
        history_hash_ids = list(range(total))
        be = self._backend(block_ids)
        seed_prefix_kv(be.memory_manager, history_hash_ids, block_end)
        adjusted = be._adjust_matched_prefix_len(
            meta=make_meta("s", "joint-promote"),
            input_params={"only_prefill": True},
            history_hash_ids=history_hash_ids,
            prefix_len=6336, prefill_len=total,
        )
        self.assertEqual(adjusted, block_end)
        self.assertLess(total - adjusted, 8192)

    def test_cut_at_block_end_keeps_exact_boundary(self):
        block_ids = [-1] * 6110 + [self._pack_block(6110, 6208)] * 98 + [-1] * 106
        be = self._backend(block_ids)
        adjusted = be._adjust_matched_prefix_len(
            meta=make_meta("s", "joint-end"), input_params={},
            history_hash_ids=list(range(len(block_ids))),
            prefix_len=6208, prefill_len=len(block_ids),
        )
        self.assertEqual(adjusted, 6208)

    def test_text_suffix_keeps_maximum_prefix(self):
        # The whole block [6110,6207) sits before the 6272-token match:
        # token 6271 (the probe) is plain text, and token equality pins the
        # block end inside the matched region, so the cached block K/V is
        # partition-identical and the match is kept.
        block_ids = [-1] * 6110 + [self._pack_block(6110, 6207)] * 97 + [-1] * 107
        be = self._backend(block_ids)
        adjusted = be._adjust_matched_prefix_len(
            meta=make_meta("s", "contained"), input_params={},
            history_hash_ids=list(range(len(block_ids))),
            prefix_len=6272, prefill_len=len(block_ids),
        )
        self.assertEqual(adjusted, 6272)

    def test_multiple_blocks_with_text_seam_keep_maximum_prefix(self):
        first = self._pack_block(100, 180)
        second = self._pack_block(250, 330)
        block_ids = ([-1] * 100 + [first] * 80 + [-1] * 70 +
                     [second] * 80 + [-1] * 70)
        be = self._backend(block_ids)
        adjusted = be._adjust_matched_prefix_len(
            meta=make_meta("s", "multi"), input_params={},
            history_hash_ids=list(range(len(block_ids))),
            prefix_len=384, prefill_len=len(block_ids),
        )
        self.assertEqual(adjusted, 384)

    def test_multiple_blocks_with_seam_in_last_block_roll_back(self):
        first = self._pack_block(100, 180)
        second = self._pack_block(250, 330)
        block_ids = ([-1] * 100 + [first] * 80 + [-1] * 70 +
                     [second] * 80 + [-1] * 70)
        be = self._backend(block_ids)
        adjusted = be._adjust_matched_prefix_len(
            meta=make_meta("s", "multi-in-block"), input_params={},
            history_hash_ids=list(range(len(block_ids))),
            prefix_len=300, prefill_len=len(block_ids),
        )
        self.assertEqual(adjusted, 250)

    def test_non_overlapping_block_metadata_keeps_causal_seam(self):
        invalid = self._pack_block(200, 250)
        block_ids = [-1] * 191 + [invalid] + [-1] * 108
        be = self._backend(block_ids)
        adjusted = be._adjust_matched_prefix_len(
            meta=make_meta("s", "non-overlap"), input_params={},
            history_hash_ids=list(range(len(block_ids))),
            prefix_len=192, prefill_len=len(block_ids),
        )
        self.assertEqual(adjusted, 192)

    def test_prefix_before_joint_block_is_unchanged(self):
        block_ids = [-1] * 6110 + [self._pack_block(6110, 6207)] * 97 + [-1] * 107
        be = self._backend(block_ids)
        adjusted = be._adjust_matched_prefix_len(
            meta=make_meta("s", "before-joint"), input_params={},
            history_hash_ids=list(range(len(block_ids))),
            prefix_len=6080, prefill_len=len(block_ids),
        )
        self.assertEqual(adjusted, 6080)

    def test_missing_history_plan_keeps_match_in_max_reuse_mode(self):
        # Probe infrastructure failures no longer drop the match (the block
        # tag only feeds observability under the hash-binding proof).
        be = self._backend([])
        adjusted = be._adjust_matched_prefix_len(
            meta=make_meta("unseeded", "no-plan"), input_params={},
            history_hash_ids=[], prefix_len=PAGE_SIZE, prefill_len=PAGE_SIZE,
        )
        self.assertEqual(adjusted, PAGE_SIZE)

    def test_strict_mode_disables_all_prefix_reuse(self):
        block_ids = [-1] * 300
        be = self._backend(block_ids)
        old = os.environ.get("OMNI_FLOW_HUNYUAN3_STRICT_NO_KV_REUSE")
        os.environ["OMNI_FLOW_HUNYUAN3_STRICT_NO_KV_REUSE"] = "1"
        try:
            adjusted = be._adjust_matched_prefix_len(
                meta=make_meta("s", "strict"), input_params={},
                history_hash_ids=list(range(len(block_ids))),
                prefix_len=192, prefill_len=len(block_ids),
            )
        finally:
            if old is None:
                os.environ.pop("OMNI_FLOW_HUNYUAN3_STRICT_NO_KV_REUSE", None)
            else:
                os.environ["OMNI_FLOW_HUNYUAN3_STRICT_NO_KV_REUSE"] = old
        self.assertEqual(adjusted, 0)

    def test_compact_layout_tail_replacement_and_multi_image_append(self):
        be = self._backend([-1] * 1000)
        shape = {"vae_len": 4, "sep_len": 1, "vit_len": 6,
                 "vae_shape": [2, 2], "vit_shape": [2, 3],
                 "source_offset": 0}
        def apply(**kwargs):
            extend_len = int(kwargs["extend_len"])
            has_layout = bool(kwargs["input_params"].get("_hyi3_joint_layout"))
            kwargs["assembled_input_ids"] = list(range(extend_len))
            kwargs["modality_ranges"] = [(0, extend_len)] if has_layout else []
            namespace, value = be._build_history_session_metadata(**kwargs)
            be.memory_manager.merge_session_metadata("s", namespace, value)
        apply(
            session_id="s", req_id="first", prefix_len=100, extend_len=11,
            is_text=False, input_params={"_hyi3_joint_layout": shape}, frame_index=0,
        )
        apply(
            session_id="s", req_id="second", prefix_len=120, extend_len=11,
            is_text=False, input_params={"_hyi3_joint_layout": shape}, frame_index=0,
        )
        blocks = be.memory_manager._history_metadata["s"]["hunyuan_image3"]["blocks"]
        self.assertEqual([(b["start"], b["end"]) for b in blocks],
                         [(100, 111), (120, 131)])
        # A rewrite from inside the first block invalidates it and the tail.
        apply(
            session_id="s", req_id="rollback", prefix_len=105, extend_len=3,
            is_text=True, input_params={}, frame_index=0,
        )
        self.assertEqual(
            be.memory_manager._history_metadata["s"]["hunyuan_image3"]["blocks"], []
        )

    def test_compact_layout_rebuilds_joint_full_mask(self):
        from omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling.hunyuan_image3 import (
            ATTENTION_BLOCK_IDS_KEY, FORWARD_POSITIONS_KEY,
            build_hunyuan_image3_joint_full_mask,
            fill_hunyuan_input_buffer_prefill,
        )
        from omni_flow.compute_flow.utils.sglang_custom_mask import (
            materialize_compact_attention_mask,
        )
        metadata = {"hunyuan_image3": {"version": 1, "blocks": [{
            "start": 3, "end": 5, "attention": "joint_full", "positions": [],
        }]}}
        req = type("Req", (), {"input_extra_infos": {
            "prefill_atomic_ranges": [[3, 5]],
            "omni_flow": {"prefill_len": 6, "history_extra_metadata": metadata},
        }})()
        buffers = {
            FORWARD_POSITIONS_KEY: torch.empty((16, 3), dtype=torch.long),
            ATTENTION_BLOCK_IDS_KEY: torch.empty((16, 1), dtype=torch.int64),
        }
        updates = fill_hunyuan_input_buffer_prefill(
            buffers=buffers, req=req, history_offset=2, buffer_offset=0, length=4,
        )
        fb = type("FB", (), {})()
        fb.request_cache_input = {
            key: buffers[key][:4] if key in buffers and value is True else value
            for key, value in updates.items()
        }
        fb.seq_lens = torch.tensor([6])
        fb.extend_seq_lens = torch.tensor([4])
        ctx = type("Ctx", (), {"enable_deterministic": False,
                                "device": torch.device("cpu"),
                                "mask_indptr_buf": None})()
        compact = build_hunyuan_image3_joint_full_mask(
            fb, torch.tensor([0, 4]), 1, ctx,
        )
        flat, indptr = materialize_compact_attention_mask(
            compact,
            torch.tensor([0, 4]),
            fb.seq_lens,
            fb.extend_seq_lens,
        )
        mask = flat.reshape(4, 6)
        self.assertFalse(bool(mask[0, 3]))
        self.assertTrue(bool(mask[1, 4]))
        self.assertEqual(indptr.tolist(), [0, 24])

    def test_request_cache_hook_runs_without_tensor_input_keys(self):
        from omni_flow.compute_flow.llm.request_cache import (
            FeedbackTensorSpec,
            RequestCache,
        )
        from omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling.hunyuan_image3 import (
            ATTENTION_BLOCK_IDS_KEY, FORWARD_POSITIONS_KEY,
            fill_hunyuan_input_buffer_decode, fill_hunyuan_input_buffer_prefill,
        )
        rc = object.__new__(RequestCache)
        rc.input_keys = []
        rc.model = type("Model", (), {
            "fill_input_buffer_prefill": staticmethod(fill_hunyuan_input_buffer_prefill),
            "fill_input_buffer_decode": staticmethod(fill_hunyuan_input_buffer_decode),
        })()
        rc.run_device = torch.device("cpu")
        rc.input_tensor_specs = (
            FeedbackTensorSpec(FORWARD_POSITIONS_KEY, torch.long, 3),
            FeedbackTensorSpec(ATTENTION_BLOCK_IDS_KEY, torch.int64, 1),
        )
        rc.attn_tp_rank = 0
        rc.attn_tp_size = 1
        fb = type("FB", (), {})()
        metadata = {"hunyuan_image3": {"version": 1, "blocks": [{
            "start": 3, "end": 5, "attention": "joint_full", "positions": [],
        }]}}
        req = type("Req", (), {
            "rid": "hook",
            "input_extra_infos": {
                "prefill_atomic_ranges": [[3, 5]],
                "omni_flow": {"session_id": "s", "prefill_len": 6,
                              "history_extra_metadata": metadata},
            },
        })()
        rc._copy_from_global_params = lambda *args, **kwargs: None
        out = rc.read_from_request_cache(fb, 1, [2], [4], [req])
        self.assertIn("attention_block_ids", out)
        self.assertTrue(out["custom_mask_required"])

    def test_request_cache_hook_rejects_split_joint_block(self):
        from omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling.hunyuan_image3 import (
            ATTENTION_BLOCK_IDS_KEY, FORWARD_POSITIONS_KEY,
            fill_hunyuan_input_buffer_prefill,
        )
        req = type("Req", (), {"input_extra_infos": {
            "prefill_atomic_ranges": [[5, 27]],
            "omni_flow": {"prefill_len": 30, "history_extra_metadata": {}},
        }})()
        buffers = {
            FORWARD_POSITIONS_KEY: torch.empty((64, 3), dtype=torch.long),
            ATTENTION_BLOCK_IDS_KEY: torch.empty((64, 1), dtype=torch.int64),
        }
        with self.assertRaisesRegex(ValueError, "chunk boundary splits"):
            fill_hunyuan_input_buffer_prefill(
                buffers=buffers, req=req, history_offset=10,
                buffer_offset=0, length=20,
            )

    def test_launch_accepts_block_aware_chunked_prefill(self):
        be = self._backend([])
        be.server_args.chunked_prefill_size = 8192
        be._validate_server_args()
        self.assertEqual(
            be._validated_prefill_atomic_ranges({"hunyuan_image3": {
                "version": 1, "blocks": [
                    {"start": 10, "end": 30, "attention": "joint_full"},
                    {"start": 40, "end": 50, "attention": "causal"},
                ],
            }}),
            [[10, 30]],
        )



class TestKVBlockingAllocationTimeout(unittest.TestCase):
    def test_decode_rolls_back_to_contiguous_prefix_on_atomic_miss(self):
        from omni_flow.compute_flow.llm.sglang_backend import (
            _HashPlan,
            _KVBookkeeper,
        )
        from omni_flow.data_flow.global_params_memory_pool.page_allocation import (
            PageAllocationMissError,
        )

        mm = FakeMemoryManager()
        be = make_backend(mm, FakeEngine([]), has_history=False, has_kv=True)
        calls = []

        def allocate(**kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise PageAllocationMissError(
                    "matched=20/21",
                    matched_count=20,
                    expected_count=21,
                    first_missing_page_id=1234,
                )
            return ([10] * 20 + [11], [101] * 21, 20,
                    list(range(64)), 99, [11])

        be._alloc_kv_slots = allocate
        plan = _HashPlan(
            engine_input_ids=list(range(1344)),
            hash_ids=list(range(1344)),
            prefix_len=1344,
            extend_len=0,
            prefill_len=1344,
            max_new_tokens=1,
            engine_prefix_len=1343,
            engine_extend_len=1,
            enable_kv_publish=True,
            force_copy_last_page=True,
            content_page_ids=tuple(range(21)),
            matched_content_pages=21,
        )

        bookkeeper = _KVBookkeeper(be, plan, "session", "request")
        bookkeeper.alloc()

        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1]["prefix_len"], 1280)
        self.assertFalse(calls[1]["force_copy_last_page"])
        self.assertEqual(plan.prefix_len, 1280)
        self.assertEqual(plan.extend_len, 64)
        self.assertEqual(plan.engine_prefix_len, 1280)
        self.assertEqual(plan.engine_extend_len, 64)
        self.assertFalse(plan.force_copy_last_page)
        self.assertEqual(plan.matched_content_pages, 20)

    def test_decode_prefix_uses_combined_operation_timeout(self):
        history = list(range(1, PAGE_SIZE + 1))
        mm = FakeMemoryManager()
        seed_prefix_kv(mm, history, prefix_len=len(history))
        be = make_backend(mm, FakeEngine([]), has_history=False, has_kv=True)
        be.kv_allocation_timeout = 3.5

        be._alloc_kv_slots(
            session_id="s",
            rid="decode-prefix-timeout",
            hash_ids=history,
            prefix_len=len(history),
            prefill_len=len(history),
            max_new_tokens=1,
            is_prefill_role=False,
            force_copy_last_page=True,
        )

        self.assertEqual(len(mm.allocation_requests), 1)
        self.assertEqual(mm.readiness_calls, [])
        request = mm.allocation_requests[0]
        self.assertTrue(request["blocking"])
        self.assertEqual(request["timeout"], 3.5)

    def test_prefill_and_decode_without_prefix_keep_default_timeout(self):
        scenarios = (
            {"rid": "prefill", "prefix_len": PAGE_SIZE,
             "is_prefill_role": True},
            {"rid": "cold-decode", "prefix_len": 0,
             "is_prefill_role": False},
        )
        for scenario in scenarios:
            with self.subTest(rid=scenario["rid"]):
                history = list(range(1, PAGE_SIZE + 1))
                mm = FakeMemoryManager()
                if scenario["prefix_len"]:
                    seed_prefix_kv(mm, history, prefix_len=len(history))
                be = make_backend(
                    mm, FakeEngine([]), has_history=False, has_kv=True,
                )
                be.kv_allocation_timeout = 3.5

                be._alloc_kv_slots(
                    session_id="s",
                    rid=scenario["rid"],
                    hash_ids=history,
                    prefix_len=scenario["prefix_len"],
                    prefill_len=len(history),
                    max_new_tokens=1,
                    is_prefill_role=scenario["is_prefill_role"],
                )

                self.assertEqual(len(mm.allocation_requests), 1)
                request = mm.allocation_requests[0]
                self.assertTrue(request["blocking"])
                self.assertIsNone(request["timeout"])


class TestKVSlotUnderallocation(unittest.TestCase):
    def test_underallocation_is_typed_and_releases_request_slots(self):
        mm = FakeMemoryManager()
        mm.underallocate_by = 1
        eng = FakeEngine([])
        be = make_backend(mm, eng, has_history=False, has_kv=True)

        with self.assertRaises(SglangBackendException) as ctx:
            run_generate(be, make_meta("s", "underalloc"), {
                "input_ids": [1],
                "max_new_tokens": PAGE_SIZE,
            })

        self.assertEqual(
            ctx.exception.data["__backend_error_kind"], "kv_page_allocation",
        )
        self.assertEqual(
            ctx.exception.data["__backend_error_type"], "PageSlotCountError",
        )
        self.assertIn(
            "wrong number of private slots",
            ctx.exception.data["__backend_msg"],
        )
        self.assertEqual(mm.release_calls, [
            {"req_id": "underalloc", "session_id": "s"},
        ])
        self.assertEqual(eng.calls, [])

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
            "prefill_len": page,
            "max_new_tokens": 70,
            "sampling_params": json.dumps({"max_new_tokens": 70, "temperature": 0}),
        }
        outs = run_generate(be, meta, ip)
        # 一次 engine 回调批量合并为一帧，帧内携带全部 token。
        token_frames = [o for o in outs if "output_tokens" in o]
        self.assertEqual(len(token_frames), 1)
        self.assertEqual(len(token_frames[0]["output_tokens"]), 70)
        self.assertTrue(outs[-1].get("finish"))
        # decode 跨越第 2 页边界（64->128），至少 publish 了 1 个 decode 页
        decode_pub = [p for p in mm.publishes if p["prefix_len"] >= page]
        self.assertGreaterEqual(len(decode_pub), 1,
                                f"expected >=1 decode page publish, got {mm.publishes}")


class TestPrefixRemainderDecode(unittest.TestCase):
    """非 recompute extend 帧 + prefix 残页 + decode 的整链路冒烟 + publish 排序。

    背景：extend 页现在**不进 MM 匹配**（命中的 extend KV 语义不可复用，见
    ``_alloc_kv_slots`` 重构），故不存在旧的 capping。本类保留两个仍有效的校验：
    engine 在此配置下不崩且 finish 正确合并、decode batch publish 严格单调无缺口。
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
            "prefill_len": prefill_len,
            "max_new_tokens": max_new_tokens,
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
        # 正常 terminal callback 已构成 drain barrier，无需再发冗余 abort。
        self.assertNotIn("prefrem", eng.tokenizer_manager.aborted)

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
            "prefill_len": prefill_len,
            "max_new_tokens": mnt,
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
        # 最后 sampled token 只在 history，KV 覆盖到 H-1。
        self.assertEqual(decode_pubs[-1]["end_len"], prefill_len + mnt - 1)
        self.assertEqual(len(mm._history["s"]), prefill_len + mnt)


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
            "prefill_len": 0 + page,
            "only_prefill": True,
            "sampling_params": json.dumps({"max_new_tokens": 0}),
        }
        outs = run_generate(be, meta, ip)
        # 中间帧不向 entry 发任何 token / finish 帧
        self.assertEqual(outs, [], f"intermediate frame should yield nothing, got {outs}")
        self.assertNotIn("im0", eng.tokenizer_manager.aborted)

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
            "prefill_len": 10,
            "max_new_tokens": 5,
            "sampling_params": json.dumps({"max_new_tokens": 5, "temperature": 0}),
        }
        outs = run_generate(be, meta, ip)
        # prefill 角色 sampling 强制为 1
        self.assertEqual(eng.calls[0]["sampling_params"]["max_new_tokens"], 1)
        # max_new_tokens=5 > 1 → 输出帧带 max_new_tokens = 5-1 = 4
        tok_frames = [o for o in outs if "output_tokens" in o]
        self.assertEqual(len(tok_frames), 1)
        self.assertEqual(len(outs), 1, "prefill 完成信号必须合并到唯一 token 帧")
        self.assertEqual(tok_frames[0].get("max_new_tokens"), 4)
        self.assertTrue(tok_frames[0].get("finish"))
        self.assertEqual(tok_frames[0]["step"], [11])
        self.assertEqual(tok_frames[0]["prefill_len"], 11)
        self.assertEqual(tok_frames[0]["kv_prefix_len"], 10)
        self.assertNotIn("prefix_len", tok_frames[0])
        self.assertNotIn("extend_len", tok_frames[0])

    def test_prefill_role_split_finish_updates_unique_token_frame(self):
        """token 和 finish 分 callback 时，完成信号应补到已缓冲的唯一帧。"""
        mm = FakeMemoryManager()
        mm.seed_history("s", list(range(1, 11)))
        eng = FakeEngine([
            make_output([7], prefill_len=10, completion_tokens=1, finish=False),
            make_output([7], prefill_len=10, completion_tokens=1, finish=True,
                        prev_completion=1),
        ])
        be = make_backend(mm, eng, name="llm_prefill")
        outs = run_generate(be, make_meta("s", "pfsplit"), {
            "prefill_len": 10,
            "max_new_tokens": 5,
            "sampling_params": json.dumps({"max_new_tokens": 5, "temperature": 0}),
        })
        self.assertEqual(len(outs), 1)
        self.assertEqual(outs[0]["output_tokens"], [7])
        self.assertTrue(outs[0].get("finish"))
        self.assertEqual(outs[0]["prefill_len"], 11)
        self.assertEqual(outs[0]["kv_prefix_len"], 10)
        self.assertEqual(outs[0]["max_new_tokens"], 4)

    def test_prefill_role_zero_budget_suppresses_fake_token(self):
        """max_new_tokens=0 仅允许内部假采样，不输出、不写 history。"""
        mm = FakeMemoryManager()
        mm.seed_history("s", list(range(1, 11)))
        eng = FakeEngine([
            make_output([7], prefill_len=10, completion_tokens=1, finish=True),
        ])
        be = make_backend(mm, eng, name="llm_prefill")
        outs = run_generate(be, make_meta("s", "pfzero"), {
            "prefill_len": 10,
            "max_new_tokens": 0,
            "sampling_params": json.dumps({"max_new_tokens": 0, "temperature": 0}),
        })
        self.assertEqual(len(outs), 1)
        self.assertTrue(outs[0].get("finish"))
        self.assertNotIn("output_tokens", outs[0])
        self.assertEqual(outs[0]["prefill_len"], 10)
        self.assertEqual(mm.appends, [])

    def test_prefill_flush_failure_does_not_emit_handoff(self):
        """KV flush 失败时不能把 finish/KV-ready 成功信号暴露给 decode。"""
        mm = FakeMemoryManager()
        mm.seed_history("s", list(range(1, 11)))
        mm.fail_publish = True
        eng = FakeEngine([
            make_output([7], prefill_len=10, completion_tokens=1, finish=True),
        ])
        be = make_backend(mm, eng, name="llm_prefill")
        with self.assertRaises(SglangBackendException):
            run_generate(be, make_meta("s", "pffail"), {
                "prefill_len": 10,
                "max_new_tokens": 5,
                "sampling_params": json.dumps({"max_new_tokens": 5, "temperature": 0}),
            })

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
            "prefill_len": 10,
            "max_new_tokens": 1,
            "sampling_params": json.dumps({"max_new_tokens": 1, "temperature": 0}),
        }
        outs = run_generate(be, meta, ip)
        tok_frames = [o for o in outs if "output_tokens" in o]
        self.assertEqual(len(tok_frames), 1)
        self.assertEqual(len(outs), 1, "prefill 每次最多输出一帧")
        self.assertTrue(tok_frames[0].get("finish"))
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
            "prefill_len": page,
            "max_new_tokens": 1,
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
            "prefill_len": 20,
            "max_new_tokens": 2,
            "sampling_params": json.dumps({"max_new_tokens": 2, "temperature": 0}),
        }
        outs = run_generate(be, meta, ip)
        tok_frames = [o for o in outs if "output_tokens" in o]
        self.assertEqual(len(tok_frames), 1)
        self.assertEqual(tok_frames[0]["output_tokens"], [6001, 6002])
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
            "prefill_len": 2 * page,
            "max_new_tokens": 1,
            "sampling_params": json.dumps({"max_new_tokens": 1}),
        }
        run_generate(be, meta, ip)
        self.assertEqual(len(eng.calls), 1)
        self.assertEqual(mm.match_calls, [], "KV lookup must not use session chain")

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
            "prefill_len": prefix_len,
            "max_new_tokens": 1,
            "sampling_params": json.dumps({"max_new_tokens": 1}),
        }
        run_generate(be, meta, ip)
        self.assertEqual(len(eng.calls), 1)
        self.assertEqual(mm.match_calls, [], "KV lookup must not use session chain")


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
            "prefill_len": prefill_len,
            "only_prefill": True,
            "sampling_params": json.dumps({"max_new_tokens": 0}),
        }
        outs = run_generate(be, meta, ip)
        self.assertEqual(outs, [])
        self.assertEqual(len(eng.calls), 1)
        omni = eng.calls[0]["input_extra_infos"]["omni_flow"]
        self.assertEqual(omni["prefix_len"], page)
        self.assertEqual(omni["extend_len"], 2 * page)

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
            "prefill_len": prefill_len,
            "only_prefill": True,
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
            "prefill_len": page,
            "max_new_tokens": 4,
            "sampling_params": json.dumps({"max_new_tokens": 4, "temperature": 0}),
        }
        outs = run_generate(be, meta, ip)
        tok_frames = [o for o in outs if "output_tokens" in o]
        self.assertEqual(len(tok_frames), 2)
        self.assertEqual(tok_frames[0]["step"], [page + 1, page + 2])
        self.assertEqual(tok_frames[1]["step"], [page + 3, page + 4])
        # decode 角色：每个 batch 帧携带批末剩余预算。
        self.assertEqual(tok_frames[0]["max_new_tokens"], 2)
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
            "prefill_len": page,
            "max_new_tokens": 2,
            "sampling_params": json.dumps({"max_new_tokens": 2, "temperature": 0}),
        }
        outs = run_generate(be, meta, ip)
        # 一次回调合并为一个 token batch 帧，finish 直接合入该帧。
        tok_frames = [o for o in outs if "output_tokens" in o]
        self.assertEqual(len(tok_frames), 1)
        self.assertEqual(tok_frames[0]["output_tokens"], [5001, 5002])
        finish_frames = [o for o in outs if o.get("finish")]
        self.assertEqual(len(finish_frames), 1)
        self.assertIs(finish_frames[0], tok_frames[-1],
                      "finish must be merged into the last token frame")
        # prefix_len / extend_len 是 backend 内部 KV 记账，不再污染对外输出协议。
        last = tok_frames[-1]
        self.assertNotIn("extend_len", last)
        self.assertNotIn("prefix_len", last)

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
            "prefill_len": page,
            "max_new_tokens": 2,
            "sampling_params": json.dumps({"max_new_tokens": 2, "temperature": 0}),
        }
        outs = run_generate(be, meta, ip)
        tok_frames = [o for o in outs if "output_tokens" in o]
        finish_frames = [o for o in outs if o.get("finish")]
        self.assertEqual(len(tok_frames), 1)
        self.assertEqual(len(finish_frames), 1)
        # 独立 finish 帧只负责终态通知，不携带内部 KV 记账字段。
        self.assertNotIn("output_tokens", finish_frames[0])
        self.assertNotIn("extend_len", finish_frames[0])
        self.assertNotIn("prefix_len", finish_frames[0])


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
            "prefill_len": page,
            "max_new_tokens": 16,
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
            "prefill_len": page,
            "max_new_tokens": 1,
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
        # 当前输入契约不再携带 recompute_len；无输出的 KV 物化统一由
        # only_prefill 表达。
        ip = {
            "prefill_len": 100,
            "only_prefill": True,
        }
        run_generate(be, meta, ip)
        # finally 把整页 [0,64) 与残页 [64,100) 放进同一个 strict batch；
        # page_id/slot 仍逐页一一对应，真实边界仍止于 100。
        self.assertEqual(len(mm.publishes), 1)
        self.assertEqual(mm.publishes[0]["page_ids"], gen_page_ids(hist, page))
        self.assertEqual(len(mm.publishes[0]["slots"]), 2)
        self.assertEqual(mm.publishes[0]["prefix_len"], 0)
        self.assertEqual(mm.publishes[0]["end_len"], 100)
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
            "prefill_len": page,
            "max_new_tokens": 3,
            "sampling_params": json.dumps({"max_new_tokens": 3, "temperature": 0}),
        }
        run_generate(be, meta, ip)
        # 自回归边界 H=K+1：3 个 sampled token 都进入 history，但最后一个尚未
        # 作为输入 forward，KV 只能发布 [64,66)，不得假发布 [66,67)。
        resid_pub = [p for p in mm.publishes if p["prefix_len"] == page]
        self.assertEqual(len(resid_pub), 1)
        self.assertEqual(resid_pub[0]["end_len"], page + 2)
        # materialized 两行与最后 sampled tail 合成一次连续 history append。
        self.assertEqual([a["start_idx"] for a in mm.appends], [page])
        self.assertEqual(len(mm._history["s"]), page + 3)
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
            "prefill_len": 0 + 3 * page,
            "only_prefill": True,
            "sampling_params": json.dumps({"max_new_tokens": 0}),
        }
        run_generate(be, meta, ip)
        # 关键不变量：3 个 prefill 整页 [0,64) [64,128) [128,192) 的
        # page_id/slot 全部在同一个 strict batch 中 publish，否则下一帧 prefix
        # match 会 MISS。
        # 中间帧 suppress_fake_token=True（与 recompute 帧对称）：引擎的假 token
        # output_len 归零，**不**累积进 last_hash_ids/acc_tensor，故：
        #   - KV 只 publish 到 prefill_len（3 整页），无 [192,193) 假 token 残页；
        #   - history_info 不写假 token（无 append）。
        # KV 与 history 两端都恰到 prefill_len，无 off-by-one 不一致。
        self.assertEqual(len(mm.publishes), 1)
        publish = mm.publishes[0]
        self.assertEqual(publish["page_ids"], gen_page_ids(hist, page))
        self.assertEqual(len(publish["slots"]), 3)
        self.assertEqual(publish["prefix_len"], 0)
        self.assertEqual(publish["end_len"], 3 * page)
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
            "prefill_len": 0 + prefill_len,
            "only_prefill": True,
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
        # 整页 [0,64) + 残页 [64,100) 同批 publish，且 batch 中仍有两个
        # content page ID；绝无 [64,101) 假 token 页。
        self.assertEqual(kv_ends, [prefill_len])
        self.assertEqual(mm.publishes[0]["page_ids"], gen_page_ids(hist, page))
        self.assertEqual(len(mm.publishes[0]["slots"]), 2)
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
                "prefill_len": 0 + prefill_len,
                "only_prefill": True,
                "sampling_params": json.dumps({"max_new_tokens": 0}),
            }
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
    def test_long_prefill_final_flush_publishes_one_multi_page_batch(self):
        page = PAGE_SIZE
        hist = list(range(1, 2 * page + 8))
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        eng = FakeEngine([
            make_output([42], prefill_len=len(hist),
                        completion_tokens=1, finish=True),
        ])
        be = make_backend(mm, eng, name="llm_prefill")

        outs = run_generate(be, make_meta("s", "prefill-batch"), {
            "prefill_len": len(hist),
            "max_new_tokens": 4,
            "sampling_params": json.dumps({"max_new_tokens": 4}),
        })

        self.assertEqual(len(outs), 1)
        self.assertTrue(outs[0]["finish"])
        kv_publishes = [
            publish for publish in mm.publishes
            if publish["name"] == "kv_cache"
        ]
        self.assertEqual(len(kv_publishes), 1, kv_publishes)
        publish = kv_publishes[0]
        self.assertEqual(publish["page_ids"], gen_page_ids(hist, page))
        self.assertEqual(len(publish["slots"]), 3)
        self.assertEqual(publish["prefix_len"], 0)
        self.assertEqual(publish["end_len"], len(hist))
        self.assertFalse(publish["retain_session_mapping"])
        # The sampled handoff token is history-only and is committed after the
        # batched KV ACK, before the buffered finish frame becomes visible.
        self.assertEqual(len(mm.appends), 1)
        self.assertEqual(mm.appends[0]["start_idx"], len(hist))
        self.assertEqual(len(mm._history["s"]), len(hist) + 1)
        self.assertEqual(mm._history["s"][-1], 42)

    def test_prefill_handoff_waits_for_publish_completion(self):
        page = PAGE_SIZE
        # Cover a long prompt and the legal split token/terminal callback form.
        # Neither callback may drain a page or expose the buffered frame before
        # the single final strict-batch ACK.
        hist = list(range(1, 2 * page + 8))
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        publish_started = threading.Event()
        allow_publish = threading.Event()
        original_publish = mm.publish_global_params

        def blocking_publish(*args, **kwargs):
            publish_started.set()
            if not allow_publish.wait(timeout=2):
                raise TimeoutError("test did not release KV publish")
            return original_publish(*args, **kwargs)

        mm.publish_global_params = blocking_publish
        eng = FakeEngine([
            make_output([42], prefill_len=len(hist),
                        completion_tokens=1, finish=False),
            make_output([42], prefill_len=len(hist),
                        completion_tokens=1, finish=True,
                        prev_completion=1),
        ])
        be = make_backend(mm, eng, name="llm_prefill")

        async def scenario():
            generator = be.generate(meta=make_meta("s", "ordered-handoff"), input_params={
                "prefill_len": len(hist),
                "max_new_tokens": 4,
                "sampling_params": json.dumps({"max_new_tokens": 4}),
            })
            first_frame = asyncio.create_task(anext(generator))
            for _ in range(200):
                if publish_started.is_set():
                    break
                await asyncio.sleep(0.01)
            self.assertTrue(publish_started.is_set())
            self.assertFalse(first_frame.done())
            self.assertEqual(mm.publishes, [],
                             "prefill callbacks must not publish online")
            allow_publish.set()
            frame = await asyncio.wait_for(first_frame, timeout=2)
            self.assertTrue(frame["finish"])
            self.assertEqual(len(mm.publishes), 1)
            self.assertEqual(
                mm.publishes[0]["page_ids"], gen_page_ids(hist, page),
            )
            await generator.aclose()

        asyncio.run(scenario())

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
            "prefill_len": 0 + page,
            "max_new_tokens": 4,
            "sampling_params": json.dumps({"max_new_tokens": 4, "temperature": 0}),
        }
        outs = run_generate(be, meta, ip)
        # prefill 角色仍 yield 出 1 个 token 帧（drain 自 buffer）
        tok_frames = [o for o in outs if "output_tokens" in o]
        self.assertEqual(len(tok_frames), 1)
        self.assertEqual(tok_frames[0]["output_tokens"], [42])
        # prefill 角色 max_new_tokens=4 > 1 → 透传 max_new_tokens-1 = 3
        self.assertEqual(tok_frames[0]["max_new_tokens"], 3)
        # finish 作为 KV-ready 同步信号合并在唯一 token 帧，不额外发帧。
        self.assertEqual(len(outs), 1)
        self.assertTrue(tok_frames[0].get("finish"))


class TestGenerateV2L3Parity(unittest.TestCase):
    """generate_v2 在 L3（has_history=True, has_kv=True）下与旧 generate 的关键不变量对齐。"""

    def test_new_session_reuses_global_content_addressed_kv_prefix(self):
        """新 session 没有 KV chain 时，仍应按相同 page_id 跨 session 复用。"""
        page = PAGE_SIZE
        hist = list(range(1, 2 * page + 1))
        mm = FakeMemoryManager()
        mm.seed_history("new-session", hist)
        seed_prefix_kv(mm, hist, prefix_len=len(hist))

        def forbidden_kv_session_lookup(*args, **kwargs):
            raise AssertionError("KV 匹配不应读取 session->page_id 映射")

        mm.match_session_prefix = forbidden_kv_session_lookup
        eng = FakeEngine([])
        be = make_backend(mm, eng, has_history=True, has_kv=True)
        meta = make_meta("new-session", "cross-session")
        ip = {
            "prefill_len": len(hist),
            "only_prefill": True,
            "sampling_params": json.dumps({"max_new_tokens": 0}),
        }

        self.assertEqual(run_generate_v2(be, meta, ip), [{
            "step": len(hist),
            "prefill_down": True,
            "prefill_defer_reason": "already_cached",
        }])
        self.assertEqual(eng.calls, [])
        # 已命中的内容页无需重复发布，也不建立 kv_cache session 页链。
        self.assertEqual(mm.publishes, [])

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
        be = make_backend(mm, eng, has_history=True, has_kv=True)
        meta = make_meta("s", "v2dec")
        ip = {
            "prefill_len": page, "max_new_tokens": page,
            "sampling_params": json.dumps({"max_new_tokens": page, "temperature": 0}),
        }
        outs = run_generate_v2(be, meta, ip)
        # 一次回调输出一个 batch 帧。最后 sampled token 只有 history、尚无 KV，
        # 因此第二页是 63-token residual，而不是错误宣称为 64-token 完整 KV 页。
        tok_frames = [o for o in outs if "output_tokens" in o]
        self.assertEqual(len(tok_frames), 1)
        self.assertEqual(len(tok_frames[0]["output_tokens"]), page)
        kv_pub = [p for p in mm.publishes if p["prefix_len"] == page]
        self.assertEqual(len(kv_pub), 1)
        self.assertEqual(kv_pub[0]["end_len"], 2 * page - 1)
        self.assertFalse(kv_pub[0]["retain_session_mapping"])
        self.assertEqual(len(mm._history["s"]), 2 * page)

    def test_v2_short_read_fail_fast(self):
        mm = FakeMemoryManager()
        mm.seed_history("s", [1, 2, 3])  # 只有 3 个
        eng = FakeEngine([])
        be = make_backend(mm, eng, has_history=True, has_kv=True)
        meta = make_meta("s", "v2short")
        ip = {"prefill_len": 100,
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
        be = make_backend(mm, eng, has_history=True, has_kv=True)
        meta = make_meta("s", "v2rc")
        ip = {"prefill_len": 100, "only_prefill": True}
        run_generate_v2(be, meta, ip)
        # 整页 [0,64) + 残页 [64,100) 在一次 strict batch 中 publish。
        self.assertEqual(len(mm.publishes), 1)
        self.assertEqual(mm.publishes[0]["page_ids"], gen_page_ids(hist, page))
        self.assertEqual(len(mm.publishes[0]["slots"]), 2)
        self.assertEqual(mm.publishes[0]["prefix_len"], 0)
        self.assertEqual(mm.publishes[0]["end_len"], 100)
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
        be = make_backend(mm, eng, has_history=True, has_kv=True)
        meta = make_meta("s", "v2resid")
        ip = {"prefill_len": page, "max_new_tokens": 3,
                "sampling_params": json.dumps({"max_new_tokens": 3, "temperature": 0})}
        run_generate_v2(be, meta, ip)
        # H=K+1：KV [64,66)，history [64,67)。materialized rows 与最后
        # sampled tail 在 finalizer 合成一次 append。
        resid_pub = [p for p in mm.publishes if p["prefix_len"] == page]
        self.assertEqual(len(resid_pub), 1)
        self.assertEqual(resid_pub[0]["end_len"], page + 2)
        self.assertEqual([a["start_idx"] for a in mm.appends], [page])
        self.assertEqual(len(mm._history["s"]), page + 3)
        with be.get_session_lock("s", "generate", SglangSessionJobData) as sc:
            self.assertIsNone(sc.pending_flush)


class TestGenerateExecutionTimeMatch(unittest.TestCase):
    def test_prefill_len_is_matched_at_generate_start(self):
        page = PAGE_SIZE
        hist = list(range(1, page + 11))
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        seed_prefix_kv(mm, hist, prefix_len=page)
        eng = FakeEngine([
            make_output([777], prefill_len=len(hist), completion_tokens=1, finish=True),
        ])
        be = make_backend(mm, eng, name="llm_prefill", has_history=True, has_kv=True)
        ip = {
            "prefill_len": len(hist),
            "max_new_tokens": 1,
            "sampling_params": json.dumps({"max_new_tokens": 1}),
        }
        run_generate_v2(be, make_meta("s", "exec-match"), ip)
        self.assertEqual(mm.match_calls, [], "KV lookup must not use session chain")
        self.assertEqual(len(eng.calls), 1)
        omni = eng.calls[0]["input_extra_infos"]["omni_flow"]
        self.assertEqual(omni["prefix_len"], page)
        self.assertEqual(omni["extend_len"], 10)


class TestGenerateV2L1(unittest.TestCase):
    """L1（无 kv、无 history）：真实 input_ids 直喂、零 MM KV 调用。"""

    def test_token_only_output_does_not_require_text(self):
        output = make_output(
            [501, 502], prefill_len=3, completion_tokens=2, finish=True,
        )
        output.pop("text")
        eng = FakeEngine([output])
        be = make_backend(
            FakeMemoryManager(), eng, has_history=False, has_kv=False,
        )

        outs = run_generate_v2(be, make_meta("s", "token-only"), {
            "input_ids": [11, 22, 33],
            "max_new_tokens": 2,
            "sampling_params": json.dumps({"max_new_tokens": 2}),
        })

        token_frame = next(frame for frame in outs if "output_tokens" in frame)
        self.assertEqual(token_frame["output_tokens"], [501, 502])
        self.assertEqual(token_frame["output_text"], "")
        self.assertTrue(token_frame["finish"])

    def test_l1_no_mm_kv_calls(self):
        mm = FakeMemoryManager()
        eng = FakeEngine([
            make_output([501, 502], prefill_len=3, completion_tokens=2, finish=True),
        ])
        be = make_backend(mm, eng, has_history=False, has_kv=False)
        meta = make_meta("s", "l1")
        ip = {"input_ids": [11, 22, 33], "max_new_tokens": 2,
              "sampling_params": json.dumps({"max_new_tokens": 2})}
        outs = run_generate_v2(be, meta, ip)
        # 真实 input_ids 喂进 engine
        self.assertEqual(eng.calls[0]["input_extra_infos"].get("omni_flow", {}).get("prefill_len"), 3)
        # 零 publish / 零 append（sglang 自管 KV）
        self.assertEqual(len(mm.publishes), 0)
        self.assertEqual(len(mm.appends), 0)
        # 正常 stream 出一个含 2 token 的 batch 帧 + finish
        tok_frames = [o for o in outs if "output_tokens" in o]
        self.assertEqual(len(tok_frames), 1)
        self.assertEqual(tok_frames[0]["output_tokens"], [501, 502])
        self.assertTrue(any(o.get("finish") for o in outs))

    def test_model_hook_can_prepare_inputs_and_attach_engine_kwargs(self):
        states = torch.zeros((1500, 1280), dtype=torch.float16)
        eng = FakeEngine([
            make_output([501], prefill_len=4, completion_tokens=1, finish=True),
        ])
        be = make_backend(
            FakeMemoryManager(), eng, has_history=False, has_kv=False,
        )
        be._prepare_generate_input_params = lambda *, input_params: {
            **input_params,
            "prepared_states": input_params["encoder_hidden_states"].contiguous(),
        }
        be._engine_generate_extra_kwargs = lambda *, input_params, plan: {
            "audio_data": [{
                "format": "test_precomputed_embedding",
                "feature": input_params["prepared_states"],
            }]
        }
        ip = {
            "input_ids": [10, 1, 3, 5],
            "encoder_hidden_states": states,
            "max_new_tokens": 1,
            "sampling_params": json.dumps({"max_new_tokens": 1}),
        }

        outs = run_generate_v2(be, make_meta("s", "encoder-states"), ip)

        self.assertEqual(eng.calls[0]["input_ids"], [10, 1, 3, 5])
        audio_data = eng.calls[0]["audio_data"]
        self.assertEqual(len(audio_data), 1)
        self.assertEqual(audio_data[0]["format"], "test_precomputed_embedding")
        self.assertEqual(audio_data[0]["feature"].shape, (1500, 1280))
        self.assertTrue(audio_data[0]["feature"].is_contiguous())
        self.assertTrue(any(frame.get("finish") for frame in outs))

    def test_l1_cumulative_engine_output_ids_are_sliced_to_callback_delta(self):
        first = make_output(
            [501], prefill_len=3, completion_tokens=1, finish=False,
        )
        second = make_output(
            [501, 502, 503], prefill_len=3, completion_tokens=3,
            prev_completion=1, finish=True,
        )
        # SGLang incremental_streaming_output=False returns all tokens so far,
        # while completion_tokens remains cumulative.
        second["output_ids"] = [501, 502, 503]
        be = make_backend(
            FakeMemoryManager(), FakeEngine([first, second]),
            has_history=False, has_kv=False,
        )
        ip = {
            "input_ids": [11, 22, 33],
            "max_new_tokens": 3,
            "sampling_params": json.dumps({"max_new_tokens": 3}),
        }

        outs = run_generate_v2(be, make_meta("s", "l1-cumulative"), ip)

        token_frames = [
            frame["output_tokens"] for frame in outs if "output_tokens" in frame
        ]
        self.assertEqual(token_frames, [[501], [502, 503]])

    def test_engine_output_ids_short_read_fails_fast(self):
        be = make_backend(
            FakeMemoryManager(), FakeEngine([]),
            has_history=False, has_kv=False,
        )
        with self.assertRaisesRegex(
            RuntimeError, "engine output_ids cannot cover callback delta"
        ):
            be._parse_engine_output(
                {"output_ids": [501, 502, 503]},
                output_start=2,
                output_len=2,
                output_tensors={},
            )

    def test_missing_text_hash_falls_back_to_sampled_token(self):
        be = make_backend(
            FakeMemoryManager(), FakeEngine([]),
            has_history=True, has_kv=True,
        )

        output_ids, hash_ids, _, _ = be._parse_engine_output(
            {"output_ids": [501]},
            output_start=0,
            output_len=1,
            output_tensors={},
        )

        self.assertEqual(output_ids, [501])
        self.assertEqual(hash_ids, [501])

    def test_model_hash_is_preserved_in_history_tensor(self):
        be = make_backend(
            FakeMemoryManager(), FakeEngine([]),
            has_history=True, has_kv=True,
        )
        # Match the production contract: hash is an output-only history field,
        # not a tensor consumed by the next model forward.
        be.input_keys = [HISTORY_INPUT_IDS_KEY, "history_input_embs"]
        be.output_keys = [
            HISTORY_INPUT_IDS_KEY,
            HISTORY_INPUT_HASH_IDS_KEY,
            "history_input_embs",
        ]
        be.server_output_keys = []
        be.all_cache_info = [
            (HISTORY_INPUT_IDS_KEY, torch.int32, 1),
            (HISTORY_INPUT_HASH_IDS_KEY, torch.int32, 1),
            ("history_input_embs", torch.bfloat16, 4),
        ]
        be._history_schema = PersistedHistorySchema.from_cache_info(
            be.all_cache_info,
            input_names=be.input_keys,
            output_names=be.output_keys,
            server_output_names=be.server_output_keys,
        )
        model_hash = torch.tensor([[9001], [9002]], dtype=torch.int32)
        output_tensors = {
            HISTORY_INPUT_IDS_KEY: torch.tensor(
                [[501], [502]], dtype=torch.int32
            ),
            HISTORY_INPUT_HASH_IDS_KEY: model_hash,
            "history_input_embs": torch.arange(
                8, dtype=torch.bfloat16
            ).reshape(2, 4),
        }

        output_ids, hash_ids, _, history_tensor = be._parse_engine_output(
            {"output_ids": [501, 502]},
            output_start=0,
            output_len=2,
            output_tensors=output_tensors,
        )

        self.assertEqual(output_ids, [501, 502])
        self.assertEqual(hash_ids, [9001, 9002])
        persisted_hash = history_tensor[HISTORY_INPUT_HASH_IDS_KEY]
        self.assertTrue(torch.equal(persisted_hash, model_hash))
        self.assertEqual(persisted_hash.data_ptr(), model_hash.data_ptr())
        self.assertEqual(
            set(history_tensor),
            {
                HISTORY_INPUT_IDS_KEY,
                HISTORY_INPUT_HASH_IDS_KEY,
                "history_input_embs",
            },
        )

    def test_stateless_joined_inputs_reach_engine_and_request_cache(self):
        mm = FakeMemoryManager()
        eng = FakeEngine([
            make_output([501], prefill_len=3, completion_tokens=1, finish=True),
        ])
        be = make_backend(mm, eng, has_history=False, has_kv=True)
        joined_emb = torch.zeros((3, 8), dtype=torch.bfloat16)
        model_aux = torch.arange(9, dtype=torch.float32).reshape(3, 3)
        be.input_keys = [HISTORY_INPUT_IDS_KEY, "model_aux"]
        ip = {
            "prefill_len": 3,
            "joined_input_ids": [134, 134, 134],
            "joined_hash_ids": [901, 902, 903],
            "joined_emb": joined_emb,
            "model_aux": model_aux,
            "max_new_tokens": 1,
            "sampling_params": json.dumps({"max_new_tokens": 1}),
        }

        outs = run_generate_v2(be, make_meta("s", "stateless-joined"), ip)

        self.assertEqual(eng.calls[0]["input_ids"], [134, 134, 134])
        direct = eng.calls[0]["input_extra_infos"]["omni_flow"][
            "request_cache_input_tensors"
        ]
        self.assertEqual(direct[HISTORY_INPUT_IDS_KEY], [134, 134, 134])
        self.assertEqual(direct[HISTORY_INPUT_HASH_IDS_KEY], [901, 902, 903])
        self.assertIs(direct[HISTORY_INPUT_EMBS_KEY], joined_emb)
        self.assertIs(direct["model_aux"], model_aux)
        self.assertNotIn("multimodal_fill_mask", direct)
        self.assertTrue(any(o.get("finish") for o in outs))

    def test_stateless_joined_hash_length_must_match_input(self):
        be = make_backend(
            FakeMemoryManager(), FakeEngine([]),
            has_history=False, has_kv=False,
        )
        ip = {
            "prefill_len": 3,
            "joined_input_ids": [134, 134, 134],
            "joined_hash_ids": [901, 902],
            "max_new_tokens": 1,
        }

        with self.assertRaises(SglangBackendException) as ctx:
            run_generate_v2(be, make_meta("s", "stateless-bad-hash"), ip)
        self.assertIn(
            "joined hash/input length mismatch",
            ctx.exception.data["__backend_msg"],
        )

    def test_stateless_append_input_ids_are_concatenated_for_pd_decode(self):
        mm = FakeMemoryManager()
        eng = FakeEngine([
            make_output([501], prefill_len=3, completion_tokens=1, finish=True),
        ])
        be = make_backend(mm, eng, has_history=False, has_kv=False)
        ip = {
            "input_ids": [11, 22],
            "append_input_ids": [33],
            "joined_hash_ids": [11, 22],
            "prefill_len": 3,
            "max_new_tokens": 1,
            "sampling_params": json.dumps({"max_new_tokens": 1}),
        }

        plan = be._resolve_hash_plan(
            make_meta("s", "pd-handoff-plan"),
            dict(ip),
            {"max_new_tokens": 1},
        )
        self.assertEqual(plan.engine_input_ids, [11, 22, 33])
        self.assertEqual(plan.hash_ids, [11, 22, 33])

        run_generate_v2(be, make_meta("s", "pd-handoff"), ip)

        self.assertEqual(eng.calls[0]["input_ids"], [11, 22, 33])
        omni = eng.calls[0]["input_extra_infos"]["omni_flow"]
        self.assertEqual(omni["prefill_len"], 3)
        self.assertEqual(omni["extend_len"], 3)


class TestGenerateHistoryOnly(unittest.TestCase):
    """history 与外部 KV 解耦：持久化 history，但完整重算且不访问 MM KV。"""

    def test_history_is_authoritative_for_real_ids_and_content_hashes(self):
        mm = FakeMemoryManager()
        mm.seed_history(
            "s", [901, 902, 903], input_ids=[134, 134, 134],
        )
        eng = FakeEngine([
            make_output([501], prefill_len=3, completion_tokens=1, finish=True),
        ])
        be = make_backend(mm, eng, has_history=True, has_kv=True)

        run_generate_v2(be, make_meta("s", "history-authoritative"), {
            "prefill_len": 3,
            "max_new_tokens": 1,
            "sampling_params": json.dumps({"max_new_tokens": 1}),
        })

        self.assertEqual(eng.calls[0]["input_ids"], [134, 134, 134])
        self.assertNotIn(
            "request_cache_input_tensors",
            eng.calls[0]["input_extra_infos"]["omni_flow"],
        )

    def test_history_rejects_conflicting_direct_model_ids(self):
        mm = FakeMemoryManager()
        mm.seed_history(
            "s", [901, 902, 903], input_ids=[134, 134, 134],
        )
        be = make_backend(mm, FakeEngine([]), has_history=True, has_kv=True)

        with self.assertRaises(SglangBackendException) as ctx:
            run_generate_v2(be, make_meta("s", "history-direct-conflict"), {
                "prefill_len": 3,
                "joined_input_ids": [135, 135, 135],
                "joined_hash_ids": [901, 902, 903],
                "max_new_tokens": 1,
                "sampling_params": json.dumps({"max_new_tokens": 1}),
            })

        self.assertIn(
            "direct/model input mismatch", ctx.exception.data["__backend_msg"]
        )

    def test_history_only_uses_direct_joined_inputs_without_kv_publish(self):
        mm = FakeMemoryManager()
        mm.seed_history("s", [11, 22, 33])
        eng = FakeEngine([
            make_output([501, 502], prefill_len=3, completion_tokens=2, finish=True),
        ])
        be = make_backend(mm, eng, has_history=True, has_kv=False)
        ip = {
            "prefill_len": 3,
            "joined_input_ids": [11, 22, 33],
            "joined_hash_ids": [11, 22, 33],
            "max_new_tokens": 2,
            "sampling_params": json.dumps({"max_new_tokens": 2}),
        }

        outs = run_generate_v2(be, make_meta("s", "history-only"), ip)

        omni = eng.calls[0]["input_extra_infos"]["omni_flow"]
        self.assertEqual(omni["prefix_len"], 0)
        self.assertEqual(omni["extend_len"], 3)
        self.assertIn("request_cache_input_tensors", omni)
        self.assertEqual(mm.publishes, [])
        self.assertTrue(mm.appends, "decode output must still append to history")
        self.assertEqual(mm._history["s"], [11, 22, 33, 501, 502])
        self.assertTrue(any(o.get("finish") for o in outs))

    def test_history_only_rejects_partial_direct_sequence(self):
        mm = FakeMemoryManager()
        mm.seed_history("s", [11, 22, 33])
        be = make_backend(mm, FakeEngine([]), has_history=True, has_kv=False)
        ip = {
            "prefill_len": 3,
            "joined_input_ids": [22, 33],
            "max_new_tokens": 1,
            "sampling_params": json.dumps({"max_new_tokens": 1}),
        }

        with self.assertRaises(SglangBackendException) as ctx:
            run_generate_v2(be, make_meta("s", "history-short"), ip)
        self.assertIn(
            "direct input length mismatch", ctx.exception.data["__backend_msg"]
        )


class TestGenerateV2L2(unittest.TestCase):
    """L2（有 kv、无 history）：input_ids 算 page_id、publish KV、无 history append。"""

    def test_l2_cumulative_stream_does_not_duplicate_kv_publish(self):
        page = PAGE_SIZE
        prompt_ids = list(range(1, page + 1))
        generated = list(range(7001, 7001 + page))
        first = make_output(
            generated[:1], prefill_len=page,
            completion_tokens=1, finish=False,
        )
        second = make_output(
            generated[:32], prefill_len=page,
            completion_tokens=32, prev_completion=1, finish=False,
        )
        third = make_output(
            generated, prefill_len=page,
            completion_tokens=page, prev_completion=32, finish=True,
        )
        # Real SGLang default: every callback carries all generated ids so far.
        second["output_ids"] = generated[:32]
        third["output_ids"] = generated

        mm = FakeMemoryManager()
        be = make_backend(
            mm, FakeEngine([first, second, third]),
            has_history=False, has_kv=True,
        )
        ip = {
            "input_ids": prompt_ids,
            "max_new_tokens": page,
            "sampling_params": json.dumps({"max_new_tokens": page}),
        }

        run_generate_v2(be, make_meta("s", "l2-cumulative"), ip)

        self.assertEqual(
            [item["end_len"] for item in mm.publishes],
            [page, page * 2 - 1],
        )

    def test_l2_publishes_kv_no_history(self):
        page = PAGE_SIZE
        mm = FakeMemoryManager()
        # 全量 input_ids = 1 整页 + 3 残 = 67
        ids = list(range(1, page + 4))
        eng = FakeEngine([
            make_output([7001], prefill_len=len(ids), completion_tokens=1, finish=True),
        ])
        be = make_backend(mm, eng, has_history=False, has_kv=True)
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
        be = make_backend(mm, eng, has_history=False, has_kv=True)
        meta = make_meta("s", "l2hit")
        ip = {"input_ids": ids, "max_new_tokens": 1,
              "sampling_params": json.dumps({"max_new_tokens": 1})}
        run_generate_v2(be, meta, ip)
        # 纯前缀 decode 会把最后一页 COW 后重算 seam token，并发布该可写页；
        # 已命中的共享内容页本身不再重复登记 session。
        seam_pub = [p for p in mm.publishes if p["prefix_len"] == 0 and p["end_len"] == page]
        self.assertTrue(seam_pub, f"expected seam-page publish, got {mm.publishes}")

    def test_joined_hash_ids_drive_external_kv_content_match(self):
        page = PAGE_SIZE
        mm = FakeMemoryManager()
        joined_ids = [134] * page
        joined_hash_ids = list(range(1001, 1001 + page))
        for page_id in gen_page_ids(joined_hash_ids, page):
            mm.seed_kv_hit(page_id, mm._alloc_slot())
        eng = FakeEngine([
            make_output([7001], prefill_len=page, completion_tokens=1, finish=True),
        ])
        be = make_backend(mm, eng, has_history=False, has_kv=True)
        ip = {
            "prefill_len": page,
            "joined_input_ids": joined_ids,
            "joined_hash_ids": joined_hash_ids,
            "max_new_tokens": 1,
            "sampling_params": json.dumps({"max_new_tokens": 1}),
        }

        run_generate_v2(be, make_meta("s", "joined-kv-hit"), ip)

        omni = eng.calls[0]["input_extra_infos"]["omni_flow"]
        self.assertEqual(eng.calls[0]["input_ids"], joined_ids)
        # 内容 hash 整页命中；decode seam 会按既有契约回退一个 token 重算。
        self.assertEqual(omni["prefix_len"], page - 1)

    def test_native_radix_rejects_hash_ids_that_differ_from_input_ids(self):
        mm = FakeMemoryManager()
        joined_ids = [134] * (PAGE_SIZE + 3)
        joined_hash_ids = list(range(2001, 2001 + len(joined_ids)))
        eng = FakeEngine([
            make_output(
                [7001], prefill_len=len(joined_ids),
                completion_tokens=1, finish=True,
            ),
        ])
        be = make_backend(mm, eng, has_history=False, has_kv=False)
        ip = {
            "prefill_len": len(joined_ids),
            "joined_input_ids": joined_ids,
            "joined_hash_ids": joined_hash_ids,
            "max_new_tokens": 1,
            "sampling_params": json.dumps({"max_new_tokens": 1}),
        }

        with self.assertRaises(SglangBackendException) as ctx:
            run_generate_v2(be, make_meta("s", "native-page-keys"), ip)

        self.assertIn("must use the external KV cache", str(ctx.exception.data))
        self.assertEqual(eng.calls, [])
        self.assertFalse(be._has_kv_cache)


class TestGenerateV2Interrupt(unittest.TestCase):
    """中断：abort 先发，SGLang 流 drain 后才处理残留并开放 session。"""

    def test_abnormal_stream_exit_drains_then_flushes_residual(self):
        # 模拟：generate decode 出 3 个残余 token（未凑满页、未 finish），
        # 引擎流异常耗尽。流耗尽本身就是 scheduler terminal boundary，finally
        # 随后 flush_residual；不再把活跃 bk 留给迟到的 cancel hook。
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
        be = make_backend(mm, eng, has_history=True, has_kv=True)
        meta = make_meta("s", "v2int")
        ip = {"prefill_len": page, "max_new_tokens": 100,
                "sampling_params": json.dumps({"max_new_tokens": 100, "temperature": 0})}
        run_generate_v2(be, meta, ip)
        # scheduler 已 drain，decode 残余已经安全发布并清理。
        with be.get_session_lock("s", "generate", SglangSessionJobData) as sc:
            self.assertIsNone(sc.pending_flush)
            self.assertIsNone(sc.active_generate_rid)
        resid_pub = [p for p in mm.publishes
                     if p["prefix_len"] == page and p["end_len"] == page + 2]
        self.assertTrue(resid_pub, f"drain 后应 publish KV [64,66)，got {mm.publishes}")
        self.assertEqual(len(mm._history["s"]), page + 3)

        # 迟到的 cancel 已没有 active engine request，必须是 no-op。
        pubs_before = len(mm.publishes)
        be.cancel_generate("s", "newrid")
        self.assertEqual(len(mm.publishes), pubs_before)

    def test_cancel_aborts_the_only_inflight_rid(self):
        mm = FakeMemoryManager()
        eng = FakeEngine([])
        be = make_backend(mm, eng, has_history=True, has_kv=True)
        lease = asyncio.run(be._acquire_generate_slot("s", "rid_a"))
        try:
            be.cancel_generate("s", "rid_a")
            self.assertIn("rid_a", eng.tokenizer_manager.aborted)
        finally:
            be._release_generate_slot("s", lease)

    def test_cancel_after_waiter_probe_does_not_wait_for_framework_release(self):
        be = make_backend(
            FakeMemoryManager(), FakeEngine([]),
            has_history=False, has_kv=False,
        )
        be._defer_generate_admission_until_tmp_release = True
        active = asyncio.run(be._acquire_generate_slot("s", "stream-rid"))
        probe = be._activation_cancel_probe
        probed = threading.Event()
        resume = threading.Event()
        first_probe = True

        def gated_probe(request):
            nonlocal first_probe
            if first_probe:
                first_probe = False
                observed = probe(request)
                probed.set()
                if not resume.wait(timeout=2.0):
                    raise TimeoutError("test did not resume admission probe")
                return observed
            return probe(request)

        be._activation_cancel_probe = gated_probe
        outcome = {}

        def acquire_waiter():
            try:
                outcome["lease"] = asyncio.run(
                    be._acquire_generate_slot("s", "stream-rid")
                )
            except BaseException as exc:
                outcome["error"] = exc

        waiter = threading.Thread(target=acquire_waiter)
        waiter.start()
        try:
            self.assertTrue(probed.wait(timeout=1.0))
            probe.mark_cancelled(RequestKey("s", "stream-rid"))
            be.cancel_generate("s", "stream-rid")
            resume.set()

            # The waiter sees the cancelled predecessor before choosing a
            # graph-wide release signal, so it cannot deadlock on itself.
            waiter.join(timeout=1.0)
            self.assertFalse(waiter.is_alive())
            self.assertIsInstance(
                outcome.get("error"), asyncio.CancelledError
            )

            lock, leases = be._generate_lease_registry()
            with lock:
                self.assertIs(leases.get("s"), active)
        finally:
            resume.set()
            be._mark_generate_backend_done(active)
            be._mark_generate_framework_resources_released(
                "s", "stream-rid"
            )
            waiter.join(timeout=1.0)

        lock, leases = be._generate_lease_registry()
        with lock:
            self.assertNotIn("s", leases)

    def test_cancel_uses_control_lane_when_mutation_lane_is_blocked(self):
        mm = FakeMemoryManager()
        cancel_called = threading.Event()
        cancel_calls = []

        def cancel_request_allocation(name, *, req_id, session_id):
            cancel_calls.append({
                "name": name,
                "req_id": req_id,
                "session_id": session_id,
                "thread": threading.current_thread().name,
            })
            cancel_called.set()
            if len(cancel_calls) >= 2:
                release_mutation.set()
            return {"signalled": len(cancel_calls) >= 2}

        mm.cancel_request_allocation = cancel_request_allocation
        eng = FakeEngine([])
        be = make_backend(mm, eng, has_history=True, has_kv=True)
        be._kv_executors = _KVExecutorPools(
            "cancel-test", mutation_workers=1,
        )
        mutation_started = threading.Event()
        release_mutation = threading.Event()

        def blocking_mutation():
            mutation_started.set()
            self.assertTrue(release_mutation.wait(timeout=2))

        async def run():
            lease = await be._acquire_generate_slot("s", "rid_a")
            mutation = asyncio.create_task(
                be._run_kv_allocation(lease, blocking_mutation)
            )
            self.assertTrue(
                await asyncio.to_thread(mutation_started.wait, 1)
            )
            try:
                be.cancel_generate("s", "rid_a")
                self.assertTrue(
                    await asyncio.to_thread(cancel_called.wait, 1)
                )
                await mutation
                await be._join_allocation_cancel_cancellation_resilient(lease)
                expected_cancel = {
                    "name": "kv_cache",
                    "req_id": "rid_a",
                    "session_id": "s",
                    "thread": "omni-kv-control-cancel-test_0",
                }
                self.assertEqual(
                    cancel_calls, [expected_cancel, expected_cancel]
                )
                self.assertIn("rid_a", eng.tokenizer_manager.aborted)
            finally:
                release_mutation.set()
                be._release_generate_slot("s", lease)

        try:
            asyncio.run(run())
        finally:
            release_mutation.set()
            be._shutdown_kv_executors()

    def test_cancelled_allocation_response_is_not_a_backend_failure(self):
        async def scenario():
            be = make_backend(
                FakeMemoryManager(), FakeEngine([]),
                has_history=False, has_kv=True,
            )

            async def rejected_allocation(meta, _input_params, _lease):
                be.cancel_generate(meta.session_id, meta.gc_id)
                raise MemoryManagerRemoteError(
                    "alloc_global_params_by_page_ids",
                    {
                        "success": False,
                        "error": "request allocation cancelled",
                        "error_code": "request_allocation_cancelled",
                    },
                )
                yield  # pragma: no cover

            be._generate_admitted = rejected_allocation
            with self.assertRaises(asyncio.CancelledError):
                async for _ in be.generate(
                    make_meta("s", "r"),
                    {"input_ids": [1], "max_new_tokens": 1},
                ):
                    pass

        asyncio.run(scenario())

    def test_saturated_allocations_receive_parallel_control_signals(self):
        """Each blocked mutation needs a control worker available to signal it."""
        mm = FakeMemoryManager()
        cancel_calls = []
        both_cancelled = threading.Event()

        def cancel_request_allocation(name, *, req_id, session_id):
            cancel_calls.append((name, req_id, session_id))
            if len(cancel_calls) == 2:
                both_cancelled.set()
            return {"signalled": True}

        mm.cancel_request_allocation = cancel_request_allocation
        eng = FakeEngine([])
        be = make_backend(mm, eng, has_history=True, has_kv=True)
        be._kv_executors = _KVExecutorPools(
            "cancel-parallel", mutation_workers=2,
        )
        mutation_started = [threading.Event(), threading.Event()]
        release_mutations = threading.Event()

        def blocking_mutation(index):
            mutation_started[index].set()
            self.assertTrue(release_mutations.wait(timeout=2.0))

        async def run():
            leases = [
                await be._acquire_generate_slot("session-1", "rid-1"),
                await be._acquire_generate_slot("session-2", "rid-2"),
            ]
            allocations = [
                asyncio.create_task(be._run_kv_allocation(
                    leases[index],
                    lambda index=index: blocking_mutation(index),
                ))
                for index in range(2)
            ]
            try:
                for started in mutation_started:
                    self.assertTrue(
                        await asyncio.to_thread(started.wait, 1.0)
                    )
                be.cancel_generate("session-1", "rid-1")
                be.cancel_generate("session-2", "rid-2")
                # Do not release either mutation until both control RPCs have
                # run.  A serialized/capped control lane would deadlock here:
                # its first worker waits allocation_done while the second
                # cancel remains queued behind it.
                self.assertTrue(
                    await asyncio.to_thread(both_cancelled.wait, 1.0)
                )
                self.assertCountEqual(cancel_calls, [
                    ("kv_cache", "rid-1", "session-1"),
                    ("kv_cache", "rid-2", "session-2"),
                ])
                release_mutations.set()
                await asyncio.gather(*allocations)
                for lease in leases:
                    await be._join_allocation_cancel_cancellation_resilient(
                        lease
                    )
            finally:
                release_mutations.set()
                for allocation in allocations:
                    if not allocation.done():
                        await allocation
                be._release_generate_slot("session-1", leases[0])
                be._release_generate_slot("session-2", leases[1])

        try:
            asyncio.run(run())
        finally:
            release_mutations.set()
            be._shutdown_kv_executors()

    def test_cancel_before_allocation_worker_starts_skips_mm_call(self):
        mm = FakeMemoryManager()
        mm.cancel_request_allocation = mock.Mock()
        eng = FakeEngine([])
        be = make_backend(mm, eng, has_history=True, has_kv=True)
        be._kv_executors = _KVExecutorPools(
            "cancel-before-start", mutation_workers=1,
        )
        lane_blocked = threading.Event()
        release_lane = threading.Event()
        allocation_called = threading.Event()

        def occupy_lane():
            lane_blocked.set()
            self.assertTrue(release_lane.wait(timeout=2))

        blocker = be._kv_executors.executor(
            _KVExecutorPools.MUTATION,
        ).submit(occupy_lane)
        self.assertTrue(lane_blocked.wait(timeout=1))

        async def run():
            lease = await be._acquire_generate_slot("s", "rid_queued")
            allocation = asyncio.create_task(be._run_kv_allocation(
                lease, allocation_called.set,
            ))
            await asyncio.sleep(0)
            be.cancel_generate("s", "rid_queued")
            self.assertIsNone(lease.allocation_cancel_future)
            release_lane.set()
            with self.assertRaises(asyncio.CancelledError):
                await allocation
            self.assertFalse(allocation_called.is_set())
            mm.cancel_request_allocation.assert_not_called()
            be._release_generate_slot("s", lease)

        try:
            asyncio.run(run())
            blocker.result(timeout=1)
        finally:
            release_lane.set()
            be._shutdown_kv_executors()

    def test_successful_allocation_cancel_is_signalled_only_once(self):
        mm = FakeMemoryManager()
        cancel_called = threading.Event()
        cancel_calls = []

        def cancel_request_allocation(name, *, req_id, session_id):
            cancel_calls.append((name, req_id, session_id))
            cancel_called.set()
            return {"signalled": True}

        mm.cancel_request_allocation = cancel_request_allocation
        eng = FakeEngine([])
        be = make_backend(mm, eng, has_history=True, has_kv=True)
        be._kv_executors = _KVExecutorPools(
            "cancel-once", mutation_workers=1,
        )
        mutation_started = threading.Event()
        release_mutation = threading.Event()

        def blocking_mutation():
            mutation_started.set()
            self.assertTrue(release_mutation.wait(timeout=2))

        async def run():
            lease = await be._acquire_generate_slot("s", "rid-once")
            mutation = asyncio.create_task(
                be._run_kv_allocation(lease, blocking_mutation)
            )
            self.assertTrue(
                await asyncio.to_thread(mutation_started.wait, 1)
            )
            try:
                be.cancel_generate("s", "rid-once")
                self.assertTrue(
                    await asyncio.to_thread(cancel_called.wait, 1)
                )
                await asyncio.sleep(0.2)
                self.assertEqual(cancel_calls, [
                    ("kv_cache", "rid-once", "s")
                ])
                release_mutation.set()
                await mutation
                await be._join_allocation_cancel_cancellation_resilient(lease)
            finally:
                release_mutation.set()
                be._release_generate_slot("s", lease)

        try:
            asyncio.run(run())
        finally:
            release_mutation.set()
            be._shutdown_kv_executors()

    def test_failed_allocation_cancel_has_bounded_backoff(self):
        mm = FakeMemoryManager()
        cancel_attempts = []
        attempts_finished = threading.Event()

        def cancel_request_allocation(name, *, req_id, session_id):
            cancel_attempts.append((name, req_id, session_id))
            if len(cancel_attempts) == 3:
                attempts_finished.set()
            raise RuntimeError("old MemoryManager has no cancel endpoint")

        mm.cancel_request_allocation = cancel_request_allocation
        eng = FakeEngine([])
        be = make_backend(mm, eng, has_history=True, has_kv=True)
        be._kv_executors = _KVExecutorPools(
            "cancel-bounded", mutation_workers=1,
        )
        mutation_started = threading.Event()
        release_mutation = threading.Event()

        def blocking_mutation():
            mutation_started.set()
            self.assertTrue(release_mutation.wait(timeout=2))

        async def run():
            lease = await be._acquire_generate_slot("s", "rid-bounded")
            mutation = asyncio.create_task(
                be._run_kv_allocation(lease, blocking_mutation)
            )
            self.assertTrue(
                await asyncio.to_thread(mutation_started.wait, 1)
            )
            try:
                be.cancel_generate("s", "rid-bounded")
                self.assertTrue(
                    await asyncio.to_thread(attempts_finished.wait, 1)
                )
                await be._join_allocation_cancel_cancellation_resilient(lease)
                self.assertEqual(len(cancel_attempts), 3)
                await asyncio.sleep(0.02)
                self.assertEqual(len(cancel_attempts), 3)
            finally:
                release_mutation.set()
                await mutation
                be._release_generate_slot("s", lease)

        try:
            with mock.patch(
                "omni_flow.compute_flow.llm.sglang_backend."
                "_KV_ALLOCATION_CANCEL_MAX_ATTEMPTS",
                3,
            ), mock.patch(
                "omni_flow.compute_flow.llm.sglang_backend."
                "_KV_ALLOCATION_CANCEL_INITIAL_RETRY_SECONDS",
                0.001,
            ), mock.patch(
                "omni_flow.compute_flow.llm.sglang_backend."
                "_KV_ALLOCATION_CANCEL_MAX_RETRY_SECONDS",
                0.001,
            ):
                asyncio.run(run())
        finally:
            release_mutation.set()
            be._shutdown_kv_executors()

    def test_stale_cancel_cannot_abort_successor(self):
        mm = FakeMemoryManager()
        eng = FakeEngine([])
        be = make_backend(mm, eng, has_history=True, has_kv=True)
        lease = asyncio.run(be._acquire_generate_slot("s", "new-rid"))

        try:
            be.cancel_generate("s", "old-rid")

            self.assertNotIn("new-rid", eng.tokenizer_manager.aborted)
            with be.get_session_lock(
                "s", "generate", SglangSessionJobData,
            ) as sc:
                self.assertEqual(sc.active_generate_rid, "new-rid")
                self.assertIsNone(sc.cancelled_generate_rid)
        finally:
            be._release_generate_slot("s", lease)

    def test_cancel_propagates_abort_failure_after_cleanup(self):
        mm = FakeMemoryManager()
        eng = FakeEngine([])
        be = make_backend(mm, eng, has_history=True, has_kv=True)

        def fail_abort(rid):
            raise OSError("abort transport failed")

        eng.tokenizer_manager.abort_request = fail_abort
        lease = asyncio.run(be._acquire_generate_slot("s", "rid_a"))
        try:
            with self.assertRaisesRegex(RuntimeError, "abort_request.*failed"):
                be.cancel_generate("s", "rid_a")
            with be.get_session_lock(
                "s", "generate", SglangSessionJobData,
            ) as sc:
                self.assertIsNone(sc.pending_flush)
            self.assertTrue(be._generate_was_cancelled(lease))
        finally:
            be._release_generate_slot("s", lease)

    def test_late_callback_after_cancel_cannot_restore_pending_flush(self):
        outputs = [
            make_output([8001], prefill_len=1, completion_tokens=1, finish=False),
            make_output([8001, 8002], prefill_len=1,
                        completion_tokens=2, finish=False),
        ]

        class LateCallbackEngine(FakeEngine):
            backend = None

            async def async_generate(self, *args, **kwargs):
                self.calls.append({"rid": kwargs["rid"]})

                async def stream():
                    yield outputs[0]
                    self.backend.cancel_generate("s", "active-rid")
                    yield outputs[1]

                return stream()

        mm = FakeMemoryManager()
        eng = LateCallbackEngine(outputs)
        be = make_backend(mm, eng, has_history=False, has_kv=False)
        eng.backend = be
        result = run_generate_v2(
            be, make_meta("s", "active-rid"),
            {"input_ids": [1], "max_new_tokens": 10},
        )
        self.assertEqual(len(result), 1)
        with be.get_session_lock("s", "generate", SglangSessionJobData) as sc:
            self.assertIsNone(sc.pending_flush)
            self.assertIsNone(sc.active_generate_rid)
            self.assertIsNone(sc.cancelled_generate_rid)

    def test_generate_blocks_concurrent_same_session(self):
        async def scenario():
            mm = FakeMemoryManager()
            eng = FakeEngine([
                make_output(
                    [9001], prefill_len=1,
                    completion_tokens=1, finish=True,
                ),
            ])
            be = make_backend(mm, eng, has_history=False, has_kv=False)
            old_lease = await be._acquire_generate_slot("s", "old-rid")

            async def collect_successor():
                return [item async for item in be.generate(
                    make_meta("s", "new-rid"),
                    {"input_ids": [1], "max_new_tokens": 1},
                )]

            successor = asyncio.create_task(collect_successor())
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            self.assertFalse(successor.done())
            self.assertEqual(eng.calls, [])

            be._release_generate_slot("s", old_lease)
            result = await asyncio.wait_for(successor, 1.0)
            self.assertTrue(result[-1]["finish"])

        asyncio.run(scenario())

    def test_prefill_interrupt_skips_publish(self):
        # prefill 角色异常结束：先确认流 drain，再丢弃半成品 KV，不 publish。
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
        be = make_backend(mm, eng, name="llm_prefill", has_history=True, has_kv=True)
        meta = make_meta("s", "pfint")
        ip = {"prefill_len": page, "max_new_tokens": 100,
                "sampling_params": json.dumps({"max_new_tokens": 100, "temperature": 0})}
        pubs_before = len(mm.publishes)
        run_generate_v2(be, meta, ip)
        with be.get_session_lock("s", "generate", SglangSessionJobData) as sc:
            self.assertIsNone(sc.pending_flush)
            self.assertIsNone(sc.active_generate_rid)
        self.assertEqual(len(mm.publishes), pubs_before)

        # 迟到的 cancel 不会重新发布任何残留。
        be.cancel_generate("s", "newrid")
        self.assertEqual(len(mm.publishes), pubs_before,
                         f"prefill 中断应跳过 publish，got {mm.publishes[pubs_before:]}")

    def test_cancel_waits_for_stream_drain_and_blocks_same_session_successor(self):
        async def scenario():
            first_output = make_output(
                [8001], prefill_len=1, completion_tokens=1, finish=False,
            )
            second_output = make_output(
                [9001], prefill_len=1, completion_tokens=1, finish=True,
            )

            class DrainTokenizerManager(_FakeTokenizerManager):
                def __init__(self):
                    super().__init__()
                    self.abort_sent = asyncio.Event()

                def abort_request(self, rid):
                    super().abort_request(rid)
                    self.abort_sent.set()

            class DrainAwareEngine(FakeEngine):
                def __init__(self):
                    super().__init__([])
                    self.tokenizer_manager = DrainTokenizerManager()
                    self.first_waiting_for_scheduler = asyncio.Event()
                    self.scheduler_drained = asyncio.Event()

                async def async_generate(self, *args, **kwargs):
                    rid = kwargs["rid"]
                    self.calls.append({"rid": rid})

                    async def stream():
                        if rid == "old-rid":
                            yield first_output
                            self.first_waiting_for_scheduler.set()
                            # Models SGLang's final decode/release work after
                            # AbortReq has been accepted.
                            await self.scheduler_drained.wait()
                            return
                        yield second_output

                    return stream()

            mm = FakeMemoryManager()
            eng = DrainAwareEngine()
            be = make_backend(mm, eng, has_history=False, has_kv=True)
            input_params = {"input_ids": [1], "max_new_tokens": 10}

            async def collect(rid):
                return [item async for item in be.generate(
                    make_meta("same-session", rid), dict(input_params),
                )]

            old_task = asyncio.create_task(collect("old-rid"))
            await asyncio.wait_for(eng.first_waiting_for_scheduler.wait(), 1.0)
            publishes_before_cancel = len(mm.publishes)

            be.cancel_generate("same-session", "old-rid")
            old_task.cancel()
            await asyncio.wait_for(
                eng.tokenizer_manager.abort_sent.wait(), 1.0,
            )
            await asyncio.sleep(0)

            # Scheduler has not acknowledged terminal completion: the owning
            # generator and its active/pending state must remain alive.
            self.assertFalse(old_task.done())
            with be.get_session_lock(
                "same-session", "generate", SglangSessionJobData,
            ) as sc:
                self.assertEqual(sc.active_generate_rid, "old-rid")
                self.assertIsNotNone(sc.pending_flush)
            self.assertEqual(len(mm.publishes), publishes_before_cancel)

            successor_task = asyncio.create_task(collect("new-rid"))
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            self.assertFalse(successor_task.done())
            self.assertEqual([call["rid"] for call in eng.calls], ["old-rid"])

            # Only the scheduler terminal boundary opens cleanup and admission.
            eng.scheduler_drained.set()
            with self.assertRaises(asyncio.CancelledError):
                await old_task
            successor_result = await asyncio.wait_for(successor_task, 1.0)
            self.assertTrue(successor_result[-1]["finish"])
            self.assertEqual(
                [call["rid"] for call in eng.calls], ["old-rid", "new-rid"],
            )
            with be.get_session_lock(
                "same-session", "generate", SglangSessionJobData,
            ) as sc:
                self.assertIsNone(sc.active_generate_rid)
                self.assertIsNone(sc.pending_flush)

        asyncio.run(scenario())


class TestBugCoverageGaps(unittest.TestCase):
    """补齐全局 KV 内容寻址与纯前缀页不重写 history 的边界。"""

    def test_matched_prefix_is_not_bound_to_session(self):
        # 命中的 KV content page 不建立 session chain。纯前缀 decode 为生成起点会
        # COW+forward seam token，因此允许重新发布这一实际重写的末页 provider。
        page = PAGE_SIZE
        hist = list(range(1, page + 1))       # prefix=64 = 1 整页
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        seed_prefix_kv(mm, hist, prefix_len=page)
        eng = FakeEngine([
            make_output([7001, 7002, 7003], prefill_len=page,
                        completion_tokens=3, finish=True),
        ])
        be = make_backend(mm, eng, has_history=True, has_kv=True)
        meta = make_meta("s", "b44")
        ip = {"prefill_len": page, "max_new_tokens": 3,
                "sampling_params": json.dumps({"max_new_tokens": 3, "temperature": 0})}
        run_generate(be, meta, ip)
        seam_cow = [p for p in mm.publishes
                    if p["prefix_len"] == 0 and p["end_len"] == page]
        self.assertEqual(len(seam_cow), 1)
        self.assertFalse(seam_cow[0]["retain_session_mapping"])
        omni = eng.calls[0]["input_extra_infos"]["omni_flow"]
        self.assertEqual(omni["prefix_len"], page - 1)
        self.assertEqual(omni["extend_len"], 1)
        # 全命中 decode 必须把 seam token 放回 extend 段真实 forward；否则第一
        # 个 sampled token 对应的起点 logits 会丢失。
        self.assertEqual(
            omni["prefix_len"] + omni["extend_len"], omni["prefill_len"],
        )
        resid = [p for p in mm.publishes
                 if p["prefix_len"] == page and p["end_len"] == page + 2]
        self.assertEqual(len(resid), 1, f"真实 KV 残页应 publish，got {mm.publishes}")
        self.assertFalse(resid[0]["retain_session_mapping"])

    def test_bug40_multipage_prefix_publishes_no_history(self):
        # BUG-40：recompute 帧 prefill_len=192（3 整页）、prefix=0，extend_remainder
        # 跨 3 页（prefill_hash_prefix_len=192 > page_size）。三页全是纯前缀（无 decode
        # tensor），必须在同一 strict batch 中 publish KV 但**不写 history_info**
        # （数据已存在）。
        page = PAGE_SIZE
        hist = list(range(1, 3 * page + 1))   # 192 = 3 整页
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        eng = FakeEngine([
            make_output([888], prefill_len=3 * page, completion_tokens=1, finish=True),
        ])
        be = make_backend(mm, eng, has_history=True, has_kv=True)
        meta = make_meta("s", "b40")
        ip = {"prefill_len": 3 * page, "only_prefill": True}
        run_generate(be, meta, ip)
        # 一个 RPC 携带 3 页，content hash 链与 slot 数都完整、无缺口。
        self.assertEqual(len(mm.publishes), 1)
        publish = mm.publishes[0]
        self.assertEqual(publish["page_ids"], gen_page_ids(hist, page))
        self.assertEqual(len(publish["slots"]), 3)
        self.assertEqual(publish["prefix_len"], 0)
        self.assertEqual(publish["end_len"], 3 * page)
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
        be = make_backend(mm, eng, has_history=True, has_kv=True)
        meta = make_meta("s", "b14")
        ip = {"prefill_len": page, "max_new_tokens": 66,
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

    def test_decode_persists_input_only_history_axes_with_defaults(self):
        """Input-only token axes are part of the atomic history schema.

        Lance authors modality/mRoPE rows in join_input and reconstructs live
        decode values in its RequestCache hook.  The sampler therefore does
        not output these fields, but every history append must still include
        deterministic rows or MemoryManager rejects the partial schema.
        """
        page = PAGE_SIZE
        hist = list(range(1, page + 1))
        mm = FakeMemoryManager()
        mm.seed_history("s", hist)
        seed_prefix_kv(mm, hist, prefix_len=page)
        toks = list(range(12000, 12000 + 70))
        eng = FakeEngine([
            make_output(
                toks, prefill_len=page, completion_tokens=70, finish=True,
            ),
        ])
        be = make_backend(mm, eng, has_history=True, has_kv=True)
        be.input_keys.append("input_only_axis")
        be.all_cache_info.append(("input_only_axis", torch.int32, 2))
        be.request_cache_input_defaults = {"input_only_axis": [7, 9]}
        be._history_schema = PersistedHistorySchema.from_cache_info(
            be.all_cache_info,
            input_names=be.input_keys,
            output_names=be.output_keys,
            server_output_names=be.server_output_keys,
        )

        run_generate(
            be,
            make_meta("s", "input-only-history"),
            {
                "prefill_len": page,
                "max_new_tokens": 70,
                "sampling_params": json.dumps(
                    {"max_new_tokens": 70, "temperature": 0}
                ),
            },
        )

        decode_appends = [
            item for item in mm.appends if item["start_idx"] >= page
        ]
        self.assertTrue(decode_appends)
        self.assertTrue(all(
            "input_only_axis" in item["keys"] for item in decode_appends
        ))

        completed = be._complete_history_tensors(
            {
                HISTORY_INPUT_IDS_KEY: torch.tensor(
                    [[1], [2]], dtype=torch.int32,
                )
            },
            2,
        )
        self.assertEqual(
            completed["input_only_axis"].tolist(), [[7, 9], [7, 9]],
        )


# ===========================================================================
# 补齐旧实现中缺显式用例的 bugfix：BUG-1 / KV-NOT-TRANSFERRED prefill 截断 /
# BUG-2 显式顺序 / L2 decode 跨页 / decode 跨多整页+残页综合
# ===========================================================================
class TestBug1SlotExhaustion(unittest.TestCase):
    """BUG-1：actor 预分配 slot 耗尽时必须 fail-fast，不能发布未写入的 KV。

    engine 的 ``slots`` 在请求启动时已固定。若 engine 超出声明的 token budget，
    actor 此时单独补一个 slot 并 publish，engine 并没有向该 slot 写入对应 KV，反而会
    把未初始化数据暴露成可复用 cache。正确行为是保留已安全发布的页并终止请求。
    """

    def test_emit_ready_pages_fails_before_publishing_unwritten_emergency_slot(self):
        page = PAGE_SIZE
        hist = list(range(1, page + 1))
        mm = FakeMemoryManager()
        seed_prefix_kv(mm, hist, prefix_len=page)
        # 声明 max_new_tokens=2，只预分配一个 decode 页；engine 异常吐 130 token。
        toks = list(range(90000, 90000 + 130))
        eng = FakeEngine([
            make_output(toks, prefill_len=page, completion_tokens=130, finish=True),
        ])
        # Keep this invariant isolated from history-schema validation: an
        # overproducing engine must exhaust the fixed KV slot plan directly.
        be = make_backend(mm, eng, has_history=False, has_kv=True)
        meta = make_meta("s", "bug1")
        ip = {"input_ids": hist, "max_new_tokens": 2,
              "sampling_params": json.dumps({"max_new_tokens": 2, "temperature": 0})}

        with self.assertRaises(SglangBackendException) as ctx:
            run_generate(be, meta, ip)
        self.assertIn("KV slot overrun", str(ctx.exception.data))

        # The ready-page batch is preflighted atomically.  It needs three
        # slots, so no partial page may become externally visible.
        self.assertEqual(mm.publishes, [])


class TestPrefillKVTruncation(unittest.TestCase):
    """Prefill 角色同样遵循 H=K+1：sampled handoff token只写 history。

    pending tail 状态机从源头阻止 sampled token进入 KV content page ID，不再依赖
    prefill 专属 publish-end 截断。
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
        be = make_backend(mm, eng, name="llm_prefill", has_history=True, has_kv=True)
        meta = make_meta("s", "pftrunc")
        ip = {"prefill_len": page, "max_new_tokens": 4,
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
        # decode 70 token → 当前已就绪的两个整页一次 publish。
        toks = list(range(8000, 8070))
        eng = FakeEngine([
            make_output(toks, prefill_len=page, completion_tokens=70, finish=True),
        ])
        be = make_backend(mm, eng, has_history=True, has_kv=True)
        meta = make_meta("s", "ord")
        ip = {"prefill_len": page, "max_new_tokens": 70,
                "sampling_params": json.dumps({"max_new_tokens": 70, "temperature": 0})}
        run_generate(be, meta, ip)
        full_pub = [p for p in mm.publishes if p["prefix_len"] == 0
                    and p["end_len"] == 2 * page]
        self.assertEqual(len(full_pub), 1, mm.publishes)
        self.assertEqual(len(full_pub[0]["page_ids"]), 2)
        self.assertEqual(len(full_pub[0]["slots"]), 2)
        page_append = [a for a in mm.appends if a["start_idx"] == page]
        self.assertGreaterEqual(len(page_append), 1,
                                f"expected append at start_idx={page}, got {mm.appends}")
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
        be = make_backend(mm, eng, has_history=False, has_kv=True)
        meta = make_meta("s", "l2cross")
        ip = {"input_ids": ids, "max_new_tokens": 70,
              "sampling_params": json.dumps({"max_new_tokens": 70, "temperature": 0})}
        run_generate(be, meta, ip)
        # COW prefix 与 decode 整页合并为 [0, 128)。
        full_pub = [p for p in mm.publishes if p["prefix_len"] == 0
                    and p["end_len"] == 2 * page]
        self.assertTrue(full_pub, f"L2 should batch ready pages [0,128), "
                                   f"got {mm.publishes}")
        self.assertEqual(len(full_pub[0]["page_ids"]), 2)
        # sampled tail 尚无 KV，因此残页只到 133；L2 无 history，但仍不能假发布 KV。
        resid = [p for p in mm.publishes if p["prefix_len"] == 2 * page]
        self.assertTrue(resid, f"L2 should publish residual [128,133), got {mm.publishes}")
        self.assertEqual(resid[0]["end_len"], len(ids) + 70 - 1)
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
        be = make_backend(mm, eng, has_history=True, has_kv=True)
        meta = make_meta("s", "multi")
        ip = {"prefill_len": page, "max_new_tokens": mnt,
                "sampling_params": json.dumps({"max_new_tokens": mnt, "temperature": 0})}
        run_generate(be, meta, ip)
        publishes = sorted(
            mm.publishes,
            key=lambda x: x["prefix_len"],
        )
        self.assertEqual(len(publishes), 2, publishes)
        self.assertEqual(len(publishes[0]["page_ids"]), 4)
        self.assertEqual(len(publishes[0]["slots"]), 4)
        self.assertEqual((publishes[0]["prefix_len"], publishes[0]["end_len"]),
                         (0, 4 * page))
        # 严格单调递增、无缺口无重叠
        for j in range(1, len(publishes)):
            self.assertEqual(publishes[j]["prefix_len"],
                             publishes[j - 1]["end_len"],
                             f"publish must be contiguous, got {publishes}")
        # KV 到 H-1；history 单独包含最后 sampled token。
        self.assertEqual(publishes[-1]["end_len"], page + mnt - 1)
        self.assertEqual(len(mm._history["s"]), page + mnt)
        # history append 的 start_idx 序列应与 publish 边界对齐
        self.assertEqual([a["start_idx"] for a in mm.appends], [page, 4 * page])
        # 第一个 append 必须在 start_idx=page（prefill_len）
        self.assertEqual(mm.appends[0]["start_idx"], page,
                         f"first append must be at prefill_len={page}, got {mm.appends[0]}")




# ===========================================================================
# 流式 prefill：only_prefill 只写输入 KV，不污染 history/hash 链
# ===========================================================================
class TestStreamPrefillFrame(unittest.TestCase):
    """Longcat-Lion 非尾包走 only_prefill 的回归覆盖。"""

    def test_only_prefill_suppresses_fake_token_and_publishes_kv(self):
        page = PAGE_SIZE
        history = list(range(1, page + 1))
        mm = FakeMemoryManager()
        mm.seed_history("s", history)
        eng = FakeEngine([
            make_output([888], prefill_len=page, completion_tokens=1, finish=True),
        ])
        be = make_backend(mm, eng, has_history=True, has_kv=True)
        outs = run_generate(be, make_meta("s", "only-prefill"), {
            "prefill_len": page,
            "max_new_tokens": 0,
            "only_prefill": True,
            "sampling_params": json.dumps({"max_new_tokens": 0}),
        })

        self.assertEqual(outs, [], "ACK belongs to the Triton/client protocol")
        self.assertEqual(mm.appends, [], "fake token must not enter history_info")
        self.assertTrue(mm.publishes, "input KV must be published for the next chunk")
        self.assertEqual(eng.calls[0]["sampling_params"]["max_new_tokens"], 0)
        output_tensors = eng.calls[0]["input_extra_infos"]["omni_flow"]["output_tensors"]
        self.assertTrue(all(t.shape[0] == 0 for t in output_tensors.values()))

    def test_only_prefill_then_decode_keeps_prefix_clean(self):
        page = PAGE_SIZE
        first_chunk = list(range(1, page + 1))
        full_history = list(range(1, page + 11))
        mm = FakeMemoryManager()
        mm.seed_history("s", first_chunk)
        first = make_backend(mm, FakeEngine([
            make_output([999], prefill_len=page, completion_tokens=1, finish=True),
        ]), has_history=True, has_kv=True)
        self.assertEqual(run_generate(first, make_meta("s", "chunk-1"), {
            "prefill_len": page, "max_new_tokens": 0,
            "only_prefill": True,
            "sampling_params": json.dumps({"max_new_tokens": 0}),
        }), [])
        self.assertEqual(mm.appends, [])

        mm.seed_history("s", full_history)
        seed_prefix_kv(mm, first_chunk, prefix_len=page)
        tail = make_backend(mm, FakeEngine([
            make_output([1001, 1002], prefill_len=page + 10,
                        completion_tokens=2, finish=True),
        ]), has_history=True, has_kv=True)
        outs = run_generate(tail, make_meta("s", "chunk-2"), {
            "prefill_len": page + 10, "max_new_tokens": 5,
            "need_decode": True,
            "sampling_params": json.dumps({"max_new_tokens": 5, "temperature": 0}),
        })
        self.assertTrue(
            any("output_tokens" in item for item in outs),
            f"tail chunk should decode normally, got {outs}",
        )

    def test_unmarked_intermediate_keeps_refactored_fake_token_isolation(self):
        page = PAGE_SIZE
        mm = FakeMemoryManager()
        mm.seed_history("s", list(range(1, page + 1)))
        eng = FakeEngine([
            make_output([777], prefill_len=page, completion_tokens=1, finish=True),
        ])
        be = make_backend(mm, eng, has_history=True, has_kv=True)
        outs = run_generate(be, make_meta("s", "legacy-intermediate"), {
            "prefill_len": page, "max_new_tokens": 0,
            "need_decode": True,
            "sampling_params": json.dumps({"max_new_tokens": 0}),
        })
        self.assertEqual(outs, [])
        self.assertEqual(mm.appends, [])
        self.assertEqual(eng.calls[0]["sampling_params"]["max_new_tokens"], 1)


class TestLionMultiSegmentHooks(unittest.TestCase):
    """Lion 将未命中历史并入主帧，避免并发 recompute。"""

    def test_unmatched_history_is_folded_into_extend(self):
        import importlib

        backend_cls = importlib.import_module(
            "omni_flow.examples.longcat_lion.role_impl.sglang_backend_lion"
        ).SglangBackendLion
        backend = object.__new__(backend_cls)
        self.assertEqual(
            backend._aggregate_prefix_extend(
                match_len=0, base_offset=69, total_extend=11,
            ),
            (0, 80),
        )

    def test_lion_does_not_emit_parallel_recompute_frame(self):
        import importlib

        backend_cls = importlib.import_module(
            "omni_flow.examples.longcat_lion.role_impl.sglang_backend_lion"
        ).SglangBackendLion
        backend = object.__new__(backend_cls)
        self.assertFalse(backend._should_emit_recompute_frame({"sampling_params": "{}"}))


if __name__ == "__main__":
    unittest.main(verbosity=2)
