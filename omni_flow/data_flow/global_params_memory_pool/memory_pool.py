"""
GlobalParamsPoolMixin —— MemoryManager 的「全局参数 (KV Cache) 池」功能切片。

本模块承载 MemoryManager 中与 *global params* 相关的全部逻辑，作为 mixin 提供给
MemoryManager 继承；所有方法均运行在 MemoryManager 实例上（``self`` 持有
``__init__`` 中构造的 slots_manager / paged_memory / transfer_engine 等成员）。

职责概览：
- 会话 (session) 前缀匹配、running 引用计数、订阅者管理、页面回收；
- global params slots / page 的申请、释放、发布 (publish) 与最终落盘 (final_handle)；
- Prefill / Decode 两条链路的 storage 分配 (by_page_ids / page_for_decode)；
- 跨机 global params 检索 + 拷贝 (search_and_copy / batch_copy)；
- 预取 (preload) 流水线：队列 + 派发线程 + 线程池 + notify 批处理。

设计约定：方法不依赖独立 ``__init__``——状态全部来自宿主 MemoryManager 实例。
"""

from collections import defaultdict
from dataclasses import dataclass
import os
import torch
import uuid
import time
import threading
import asyncio
import math
import json
import queue
from concurrent.futures import CancelledError, Future as _CFuture
from contextlib import nullcontext
from typing import Callable, Dict, List, Optional, Any, Set, Tuple, Union
from omni_flow.data_flow.ipc_meta import IpcMeta
from omni_flow.data_flow.tmp_buffer_memory_pool.memory_pool import AllocationInfo, get_tensor_from_buffer
from omni_flow.data_flow.global_params_memory_pool.paged_memory import PagedMemory, PAGE_MEMORY_DEFAULT_KEY, get_cartesian_product
from omni_flow.data_flow.global_params_memory_pool.transfer_plan import logical_memory_key
from omni_flow.data_flow.global_params_memory_pool.transfer_scheduler import (
    TRANSFER_DIAGNOSTICS_TASK_KEY,
    TransferBatchDiagnostics,
    TransferKey,
    TransferKind,
    TransferReason,
    TransferState,
    TransferTask,
    transfer_diagnostics_enabled,
)
from omni_flow.data_flow.global_params_memory_pool.remote_copy_admission import (
    RemoteCopyAdmission,
    RemoteCopyAdmissionRegistry,
)
from omni_flow.data_flow.global_params_memory_pool.remote_reshard_runtime import (
    RemoteReshardRuntime,
    ReshardBatchPreparationError,
    SenderReshardRequestV1,
    SenderTransformCompletionUnknown,
    bind_sender_transform_runtime,
    bind_remote_reshard_runtime,
    build_sender_reshard_requester_plan,
    launch_receiver_permute_batch,
    launch_sender_permute_batch,
    source_layout_endpoints,
    target_layout_endpoints,
)
from omni_flow.data_flow.global_params_memory_pool.slots_manager import (
    SlotsManager,
    LevelStorage,
    PartialResidencyError,
    _storage_page_nbytes,
)
from omni_flow.data_flow.global_params_memory_pool.kernels.layout_kernels import batch_copy_local
from omni_flow.data_flow.global_params_memory_pool.layout_meta import LayoutMeta
from omni_flow.utils.utils import hash_to_int


def _sleep_preload_retry(delay: float) -> None:
    """Isolated backoff hook for deterministic preload retry tests."""

    time.sleep(delay)


class _PreloadPageUnavailable(LookupError):
    """A best-effort preload notification outlived every source provider."""

import logging as _logging

from omni_flow.utils import logging

logger = logging.getLogger(__name__)
_dataflow_logger = logging.getLogger("omni_flow.dataflow.global_params_pool")


def _summarize_seq(values, edge: int = 4) -> str:
    """Bound log formatting cost for page/slot sequences on hot paths."""
    if values is None:
        return "None"
    size = len(values)
    if size <= edge * 2:
        return f"n={size} values={list(values)}"
    return f"n={size} head={list(values[:edge])} tail={list(values[-edge:])}"


def _transfer_diagnostic_from_context(context) -> Optional[TransferBatchDiagnostics]:
    if context is None:
        return None
    task = getattr(context, "task", None)
    metadata = getattr(task, "metadata", None)
    if not isinstance(metadata, dict):
        return None
    diagnostic = metadata.get(TRANSFER_DIAGNOSTICS_TASK_KEY)
    return (
        diagnostic
        if isinstance(diagnostic, TransferBatchDiagnostics)
        else None
    )


def _remote_descriptor_summary(
    page_info_map: Dict[str, Any],
) -> Tuple[int, int, int, str]:
    """Return one bounded summary; never enumerate/log individual components."""

    components = 0
    nbytes = 0
    placements: Set[str] = set()
    for page_info in page_info_map.values():
        if not isinstance(page_info, dict):
            placements.add("unknown")
            continue
        mode = page_info.get("transfer_mode")
        placements.add({
            "sender_reshard_v1": "sender_permute",
            "reshard_v1": "receiver_permute",
        }.get(mode, "exact"))
        data_ptr = page_info.get("data_ptr")
        if not isinstance(data_ptr, dict):
            continue
        components += len(data_ptr)
        for tensor_info in data_ptr.values():
            if not isinstance(tensor_info, dict):
                continue
            try:
                nbytes += max(0, int(tensor_info.get("nbytes", 0)))
            except (TypeError, ValueError, OverflowError):
                continue
    if not placements:
        placement = "unknown"
    elif len(placements) == 1:
        placement = next(iter(placements))
    else:
        placement = "mixed:" + "+".join(sorted(placements))
    return len(page_info_map), components, nbytes, placement


def _same_batch_staging_timeout(
    configured_timeout: float,
    *,
    batch_has_lease: bool,
) -> float:
    """Never wait for capacity which this same batch cannot release.

    Receiver and sender permutation runtimes retain their fixed staging leases
    until the whole descriptor batch reaches its DMA/fence callback.  Once the
    batch owns one lease, blocking a later reservation cannot make progress by
    itself: the callback which releases the first lease is after the planning
    loop.  The first reservation may still wait for an unrelated wave to
    finish; every later reservation in this batch is therefore try-once.
    """

    if batch_has_lease:
        return 0.0
    return max(0.0, float(configured_timeout))


def _fixed_staging_preload_wave_pages(storage, staging_pool) -> int:
    """Return a conservative page wave which fits one staging-device arena.

    A receiver-side TP permutation keeps both the native wire image and its
    canonical permutation image until commit.  Their combined size is at most
    twice the complete physical L1 page footprint.  ``reserve`` rounds every
    page independently to fixed chunks, so derive the page count in chunks
    rather than dividing raw byte totals.  This also covers sender placement:
    its canonical plus target-native output is bounded by the same complete
    logical-page footprint.

    A value of one is the fail-closed fallback for an incomplete schema or a
    page larger than the arena.  The actual reservation then reports the
    explicit capacity error without allowing a multi-page batch to self-wait.
    """

    if staging_pool is None:
        return 1
    page_nbytes = _storage_page_nbytes(storage)
    chunk_bytes = max(1, int(getattr(staging_pool, "chunk_bytes", 0) or 0))
    chunk_count = max(0, int(getattr(staging_pool, "chunk_count", 0) or 0))
    if page_nbytes <= 0 or chunk_count <= 0:
        return 1
    chunks_per_page = max(
        1,
        math.ceil((2 * int(page_nbytes)) / chunk_bytes),
    )
    capacity_pages = max(1, chunk_count // chunks_per_page)
    configured_cap = int(os.environ.get(
        "OMNI_FLOW_REMOTE_STAGING_MAX_PAGES_PER_WAVE", "0"
    ))
    if configured_cap > 0:
        capacity_pages = min(capacity_pages, configured_cap)
    return max(1, capacity_pages)


def _normalize_names_list(v) -> List[List[str]]:
    """将各种输入形式规范化为 List[List[str]]。
    - None / [] / [[]] → [[PAGE_MEMORY_DEFAULT_KEY]]
    - int/str          → [[str(v)]]
    - [int/str, ...]   → [[str(x) for x in v]]
    - [[...], ...]     → [[str(x) for x in sub] for sub in v]
    """
    if v is None or v == [] or v == [[]]:
        return [[PAGE_MEMORY_DEFAULT_KEY]]
    if isinstance(v, (int, str)):
        return [[str(v)]]
    if isinstance(v, list):
        if isinstance(v[0], list):
            normalized = [[str(x) for x in sub] for sub in v]
            return [sub if sub else [PAGE_MEMORY_DEFAULT_KEY] for sub in normalized]
        return [[str(x) for x in v]]
    return [[PAGE_MEMORY_DEFAULT_KEY]]

def _normalize_shape(v) -> tuple:
    """将 mid_shape / post_shape 规范化为非空 tuple。
    - None / [] / () → (1,)
    - int            → (int,)
    - list/tuple     → tuple(v)，空时用 (1,)
    """
    if v is None:
        return (1,)
    if isinstance(v, int):
        return (v,)
    t = tuple(v)
    return t if t else (1,)

def _encode_data_ptr_key(key: Tuple) -> str:
    """把 (sub_names_tuple, slice_tuple) 二元组编码成 JSON 字符串，跨进程通过
    ``json.dumps``（TCP）/``msgpack``（IPC）传输时可以作为 dict 的 key 使用。

    JSON 不支持 tuple 作为 dict key —— sender 直接用 tuple 作 key 会触发
    ``TypeError: keys must be str, int, float, bool or None, not tuple``。
    """
    return json.dumps(key, separators=(",", ":"))

def _decode_data_ptr_key(s: str) -> Tuple:
    """:func:`_encode_data_ptr_key` 的反操作。把 JSON 字符串还原为 tuple-of-tuple，
    用于在 receiver 侧匹配 ``local_tensor_map`` 的原始 tuple key。
    """
    obj = json.loads(s)
    # JSON 把 tuple 退化为 list；递归归一化为 tuple-of-tuple
    def _to_tuple(x):
        if isinstance(x, list):
            return tuple(_to_tuple(e) for e in x)
        return x
    return _to_tuple(obj)


@dataclass(frozen=True)
class GlobalParamsAllocRecord:
    """Unified record stored in ``global_params_rid_record``.

    Replaces the former 3-tuple variants (name/matched/new) that had three
    incompatible shapes across Prefill / Decode / get_global_params paths.
    """
    name: str
    paged_hash_ids: Tuple[int, ...]      # () for decode/new-only path
    matched_slots: Tuple[int, ...]
    new_slots: Tuple[int, ...]
    # 请求签名：同 (req_id, paged_hash_ids) 但 alloc_num / last_page_need_copy
    # 不同时是不同次分配（如 recompute 帧alloc_num=5 vs 主帧alloc_num=13，
    # 二者 paged_hash_ids 都为 ()），必须区分，否则幂等缓存误命中、把小
    # alloc 的结果还给大 alloc 的请求（[SLOT-UNDERALLOC] 根因）。
    alloc_num: int = 0
    last_page_need_copy: bool = False

    @property
    def all_slots(self) -> List[int]:
        return list(self.matched_slots) + list(self.new_slots)


class GlobalParamsPoolMixin:
    """Global params (KV Cache) 池逻辑，混入 MemoryManager。"""

    def _gp_cache_lookup(
        self,
        key: Tuple,
        name: str,
        paged_hash_ids_tuple: Tuple[int, ...],
        alloc_num: int = 0,
        last_page_need_copy: bool = False,
    ) -> Optional[GlobalParamsAllocRecord]:
        """Look up an alloc record by (name, paged_hash_ids, alloc_num, last_page_need_copy).

        Matching on all four fields prevents stale-cache hits when the same
        req_id re-requests with a different alloc_num / COW flag — e.g. a
        recompute frame (alloc_num=5, paged_hash_ids=()) followed by the main
        frame (alloc_num=13, paged_hash_ids=()) under the same req_id: without
        alloc_num in the match key the main frame would wrongly hit the
        recompute frame's record and get back only 5 slots ([SLOT-UNDERALLOC]).
        Caller must hold ``global_params_rid_record_lock``.
        """
        for rec in self.global_params_rid_record.get(key, []):
            if (rec.name == name
                    and rec.paged_hash_ids == paged_hash_ids_tuple
                    and rec.alloc_num == alloc_num
                    and rec.last_page_need_copy == last_page_need_copy):
                return rec
        return None

    def _gp_cache_insert(
        self,
        key: Tuple,
        record: GlobalParamsAllocRecord,
    ) -> None:
        """Append *record* to the per-key record list.

        Caller must hold ``global_params_rid_record_lock``.
        """
        self.global_params_rid_record.setdefault(key, []).append(record)

    def match_session_prefix(
            self,
            role_name: str,
            instance_id: str,
            param_name: str,
            session_id: str,
            query_page_ids: List[int],
            truncate_mismatch: bool = False,
            truncate_len: Optional[int] = None,
            check_candidate_groups: bool = True,
    ) -> Dict[str, Any]:
        result = self.global_params_meta_manager.match_session_prefix(
            param_name,
            session_id,
            query_page_ids,
            truncate_mismatch=truncate_mismatch,
            truncate_len=truncate_len,
            check_candidate_groups=check_candidate_groups,
        )
        if result.get("exists") and query_page_ids:
            matched = int(result.get("matched_count", 0))
            first_session_page = None
            if matched == 0:
                info = self.global_params_meta_manager.get_session_info(param_name, session_id)
                pages = info.get("page_ids") or []
                first_session_page = pages[0] if pages else None
            logger.info(
                f"[match_session_prefix][{param_name}] session={session_id} "
                f"matched={matched}/{len(query_page_ids)} "
                f"candidate_invalid_at={result.get('candidate_invalid_at', -1)} "
                f"first_query={query_page_ids[0]} first_session={first_session_page}"
            )
        return result

    def match_global_page_prefix(
            self,
            role_name: str,
            instance_id: str,
            param_name: str,
            query_page_ids: List[int],
    ) -> Dict[str, Any]:
        """按全局内容页探测最长连续可复用前缀，与 session 映射无关。"""
        result = self.global_params_meta_manager.match_global_page_prefix(
            param_name, query_page_ids,
        )
        logger.debug(
            f"[match_global_page_prefix][{param_name}] "
            f"matched={result.get('matched_count', 0)}/{len(query_page_ids or [])} "
            f"candidate_invalid_at={result.get('candidate_invalid_at', -1)}"
        )
        return result

    def session_global_params_lifecycle(
        self,
        role_name: str,
        instance_id: str,
        action: str,
        session_id: str,
        owner_id: str,
        param_names: List[str],
        subscribers: List[Dict[str, Any]],
        ttl_ms: Optional[int] = None,
    ) -> bool:
        """统一处理一次 graph_call 的 running 锁及全部参数订阅。"""
        result = self.global_params_meta_manager.session_global_params_lifecycle(
            action=action,
            session_id=session_id,
            owner_id=owner_id,
            param_names=param_names,
            subscribers=subscribers,
            ttl_ms=ttl_ms,
        )
        # 同一 session 可由多个 owner 共享。仅最后一个 owner release 后清本地状态，
        # 避免一个 graph_call 结束时破坏仍在运行的另一个 owner 的 preload/join。
        if (action == "release"
                and not self.global_params_meta_manager.is_session_running(session_id)):
            self._clear_preload_session_state(session_id)
        return result

    def purge_session_pages(
        self,
        role_name: str,
        instance_id: str,
        param_name: str,
        session_id: str,
    ) -> bool:
        """BUG-31 FIX: 清空 Redis 里指定 param_name+session_id 的 pages 列表与 meta。

        使用场景：preprocess 检测到 Redis 里残留的 round_info 与本地 L1 状态不一致
        （如服务重启后 Redis 未清理），purge round_info 的同时必须也 purge session_info
        的 pages 列表；否则后续 get_global_params 仍读到旧 page_ids，触发远程节点
        upload 到已不存在的旧端口，阻塞 5s 超时。

        调用 update_session_pages 的"清空路径"（page_ids=[], start_len=-1, end_len=-1）
        实现全清（见 meta_manager.py:1325-1343）。
        """
        try:
            # purge 只需要 page_size 用于 update_session_pages；对 kv_cache 这类
            # 「纯元数据 param」（KV 张量归 sglang NPUPagedTokenToKVPool 管，本地无
            # paged pool）缺失是正常状态，不应打 ERROR。这里静默 get，缺失时回退 64。
            with self.local_paged_mem_pool_lock:
                slots_manager = self.local_paged_mem_pool_dict.get(param_name)
            page_size = slots_manager.page_size if slots_manager is not None else 64
            return self.global_params_meta_manager.update_session_pages(
                param_name=param_name,
                session_id=session_id,
                page_size=page_size,
                page_ids=[],  # 空列表 + start=-1 + end=-1 → 全清
                start_len=-1,
                end_len=-1,
            )
        except Exception as e:
            logger.error(
                f"[purge_session_pages] param={param_name} session={session_id} "
                f"failed: {e}"
            )
            return False

    def get_session_subscribers(
        self,
        role_name: str,
        instance_id: str,
        param_name: str,
        session_id: str,
    ) -> List[Tuple[str, int, Optional[str]]]:
        return self.global_params_meta_manager.get_session_subscribers(param_name, session_id)

    def _ensure_slots_manager_with_level_storage(
        self,
        name: str,
        page_count: int,
        page_size: int,
        device,
        storage_level: str,
        recomputable: bool,
    ) -> "LevelStorage":
        """如果 (name) 还没有 SlotsManager，则创建 SlotsManager + 一个 LevelStorage
        作为"page_count slot"。已有则原样返回先到方写入的 LevelStorage——其
        ``page_count`` 即为本 (name) 的最终容量上限。

        前提：调用方已持有 ``self.local_paged_mem_pool_lock``。

        Returns:
            LevelStorage（含 page_count、page_size、device 等元数据；
            paged_memory_list 在 sync 阶段为空，alloc 阶段才填）。
        """
        if not isinstance(recomputable, bool):
            raise ValueError("recomputable must be a boolean")

        manager = self.local_paged_mem_pool_dict.get(name)
        if manager is not None and manager.storages:
            if manager.recomputable != recomputable:
                raise ValueError(
                    "global parameter recomputability mismatch: "
                    f"name={name} existing="
                    f"{manager.recomputable} requested={recomputable}"
                )

        # Every MemoryManager sharing this Redis namespace must make the same
        # eviction decision for one logical parameter. Register before local
        # construction so a conflict cannot create a partially usable pool.
        self.global_params_meta_manager.ensure_recomputability(
            name, recomputable,
        )

        if manager is not None and manager.storages:
            return manager.storages[0]

        # 新建 SlotsManager。这两个 callback 与 alloc_global_params 中原始版本
        # 完全一致，只是抽出来后两条路径都能复用。
        _ip, _port = self.ip, self.port

        def _public_fn_bridge(param_name, layout_id=None, page_ids=None,
                              session_id=None, start_len=None, end_len=None,
                              page_size=None, clear_page_ids=None, session_metadata=None):
            if layout_id is None:
                sm = self.local_paged_mem_pool_dict.get(param_name)
                if sm and sm.storages:
                    layout_id = sm.storages[0].get_group_layout_id()
            if layout_id is None:
                return
            # BUG-50 Failure-B FIX: 调换两个 Redis 写顺序——
            # 先 publish_pages_complete（把 ip:port 加入 cprov），再
            # update_session_pages（把 page_id 写入 session 的 page chain）。
            # 原顺序下两个 Redis 调用之间存在窗口：
            #   ① 已写入 session_pages，cprov 还未注册；
            #   ② 此时并发 evict_pages 检查到这条 cprov 上无该 ip:port，
            #      没有保护可阻止其他 MM evict 自己持有的同 page_id 副本，
            #      整个 page_id 在 cprov 上可能被清空；
            #   ③ 即使本次 publish 后续把 ip:port 加回 cprov，第三方 evict
            #      可能再次抹掉。
            # 结果：decode 端按 session_pages 拿到 page_id 链，去查 cprov
            # 返回 providers=None，page chain 中段出现"无人持有的页"——
            # 即 Failure B 的 head5 正确但 page-4 hash 与 prefill 端不一致
            # （decode 拿到的是 session_pages 里残留的旧 hash，而不是当前
            # publisher 真正写入的页）。
            # 调换后：在 page_id 进入任何 session chain 之前，cprov 就已
            # 包含本 ip:port——session_pages 上线那一刻起，就一定能在
            # cprov 找到至少一个 provider。
            # cprov 可能比 session_pages 多包含若干 page_id（仅 publish_*
            # 完成、update_session_* 未完成的中间态），这些"孤儿 cprov 条目"
            # 不被任何 session 引用，会随常规 LRU 驱逐自然清理，不影响正确性。
            _dataflow_logger.debug(
                f"[DIAG-PUB] publish_pages_complete param={param_name} "
                f"layout_id={layout_id} page_ids_len={len(page_ids)} "
                f"provider=({_ip}:{_port})"
            )
            # provider 与可选 session chain 由同一 Lua/pipeline 联合发布，避免
            # 先 cprov、后 update_session_pages 的第二次 Redis RTT。
            self.global_params_meta_manager.publish_pages_complete(
                param_name, _ip, _port, layout_id, page_ids,
                session_id=session_id,
                page_size=page_size,
                start_len=start_len if start_len is not None else -1,
                end_len=end_len if end_len is not None else -1,
                clear_page_ids=clear_page_ids,
                session_metadata=session_metadata,
            )
            if session_id is None or not page_ids or page_size is None:
                # Provider-only publication and remote-upload republish have
                # no session-chain mutation.  The retry worker only resubmits
                # failed publications; it does not perform periodic full
                # broadcasts.  These page IDs therefore must not advance an
                # arbitrary session.
                logger.debug(
                    f"_public_fn_bridge skipped session update "
                    f"param={param_name} "
                    f"session_id={session_id} page_ids_len={len(page_ids) if page_ids else 0} "
                    f"page_size={page_size}"
                )

        def _evict_pages_for_slots(
            param_name, sorted_page_ids, need_evict_count,
            layout_ids=None, all_or_none=False,
            require_alternate_provider=False, validate_only=False,
        ):
            """Forward one transaction-bounded metadata commit wave."""
            return self.global_params_meta_manager.evict_pages(
                param_name, _ip, _port, sorted_page_ids,
                need_evict_count, layout_ids=layout_ids,
                all_or_none=all_or_none,
                require_alternate_provider=require_alternate_provider,
                validate_only=validate_only,
            )

        slots_manager = SlotsManager(
            name, storage_level,
            meta_server_can_evict_fn=_evict_pages_for_slots,
            meta_server_get_fn=self._global_params_search_and_copy,
            meta_server_public_fn=_public_fn_bridge,
            offload_timeout_s=getattr(self, "offload_timeout_s", None),
            upload_timeout_s=getattr(self, "upload_timeout_s", None),
            offload_metadata_strict=getattr(
                self, "offload_metadata_strict", None),
            recomputable=recomputable,
            offload_metadata_reconcile_timeout_s=getattr(
                self, "offload_metadata_reconcile_timeout_s", None),
            offload_metadata_batch_max_pages=getattr(
                self.global_params_meta_manager,
                "_PAGE_EVICT_BATCH_MAX_PAGES", 128),
            transfer_batch_window_ms=getattr(
                self, "transfer_batch_window_ms", None),
            offload_batch_window_ms=getattr(
                self, "offload_batch_window_ms", None),
            upload_batch_window_ms=getattr(
                self, "upload_batch_window_ms", None),
            remote_copy_batch_window_ms=getattr(
                self, "remote_copy_batch_window_ms", None),
            watermark_offload_enabled=getattr(
                self, "watermark_offload_enabled", None),
            watermark_trigger_free_ratio=getattr(
                self, "watermark_trigger_free_ratio", None),
            watermark_target_free_ratio=getattr(
                self, "watermark_target_free_ratio", None),
            watermark_interval_s=getattr(
                self, "watermark_interval_s", None),
            watermark_max_slots_per_task=getattr(
                self, "watermark_max_slots_per_task", None),
            remote_staging_pool=getattr(self, "remote_staging_pool", None),
        )
        level_storage = LevelStorage(name, page_count, page_size, device, storage_level)
        slots_manager.storages.append(level_storage)
        self.local_paged_mem_pool_dict[name] = slots_manager
        return level_storage

    def sync_global_params_page_count(
        self,
        role_name: str, instance_id: str,
        name: str,
        page_size: int,
        device,
        proposed_page_count: int,
        expected_member_count: int = 1,
        member_id: Optional[str] = None,
        wait_timeout: float = 600.0,
        recomputable: bool = False,
    ) -> dict:
        """两阶段协商同一 MM 内 ``name`` 的 page_count。

        ``SlotsManager`` 按 ``name`` 唯一索引，因此协商域也是
        ``name``；``device`` 是物理分片/副本元数据，应包含在
        ``member_id`` 中以区分参与者，但它不会产生独立账本。

        语义（替换旧的 "先到方决定 / 后到方 SHRINK" 单阶段语义）：

        * 调用方传 ``expected_member_count``（同 MM/name 上预期成员数）与
          ``member_id``（成员唯一标识，建议 ``role_name+instance_id+device``）。
        * MM 端把 ``member_id -> proposed`` 记入 ``LevelStorage._sync_pending_members``。
          每登记一个成员就把 LevelStorage.page_count 收敛到当前所有 pending
          的最小值，然后广播。
        * 当 ``len(pending) >= expected_member_count`` 时提交 final
          （= LevelStorage.page_count）。提交后只接受参数完全一致的幂等重试；
          新成员或变更 proposal/expected 必须使用新的 storage epoch。
        * 否则 **阻塞** 等待其他成员到达；超时按当前已收敛值返回（兼容旧行为）。
        * 若物理 PagedMemory 已分配，容量已不可变；兼容分支只返回
          当前容量，不登记新成员、不改写 quorum。高层调用方仍会校验
          ``member_count/expected_member_count``，不会把未达 quorum 的结果当成成功。

        Why: 老语义里第一个 caller (was_first=True) 拿自己的 proposed 就返回，
        后到方 SHRINK 已经太晚 —— prefill scheduler 已用更大 page_count 算
        ``max_total_num_tokens``，KV 写入 slot/page 索引越过 decode 实际 buffer
        范围。这里把 "全员对齐" 作为 RPC 返回的前置条件。

        前置约束：在任何 alloc_global_params 之前调用；若已 alloc，拒绝下调。
        """
        storage_level = "l1" if device != "cpu" else "l2"
        # member_id 缺省：role+instance+device，已能区分同 RPC server 内多 role 同 device
        mid = member_id or f"{role_name}:{instance_id}:{device}"
        expected = max(int(expected_member_count), 1)
        proposed = int(proposed_page_count)
        requested_page_size = int(page_size)

        # Validate before ``_ensure_slots_manager_with_level_storage`` mutates
        # the name registry.  Validation inside the storage lock is too late for
        # a first caller: a rejected zero-page proposal would otherwise leave a
        # poisoned LevelStorage behind, and an invalid first page_size has no
        # existing value against which the later mismatch check can fail.
        if proposed <= 0:
            raise ValueError(
                f"proposed_page_count must be positive, got {proposed}"
            )
        if requested_page_size <= 0:
            raise ValueError(
                f"page_size must be positive, got {requested_page_size}"
            )

        with self.local_paged_mem_pool_lock:
            level_storage = self._ensure_slots_manager_with_level_storage(
                name, proposed, requested_page_size, device, storage_level,
                recomputable,
            )

        # 用 LevelStorage 自身的 cond 做两阶段同步。注意：这里不要持有
        # local_paged_mem_pool_lock，避免阻塞其他 RPC handler。
        with level_storage._sync_cond:
            already_allocated = bool(level_storage.paged_memory_list)
            existing_ps = level_storage.page_size

            if requested_page_size != int(existing_ps):
                raise ValueError(
                    "cannot negotiate different page sizes for one global "
                    f"parameter: name={name} existing={existing_ps} "
                    f"proposed={page_size}"
                )

            prev = level_storage._sync_pending_members.get(mid)

            # 若已 alloc，拒绝再调整；按当前值返回（与旧版兼容）。
            # 注意不把 mid 写入 pending：物理分配之后的请求只是不可变
            # 容量查询，不是一次新的协商或 quorum 补票。
            if already_allocated:
                final_pc = level_storage.page_count
                if proposed < final_pc:
                    logger.warning(
                        f"sync_global_params_page_count: refuse to shrink, "
                        f"PagedMemory already allocated for name={name} device={device}; "
                        f"returning current page_count={final_pc} "
                        f"(proposed={proposed_page_count} member={mid})"
                    )
                effective_expected = max(
                    int(level_storage._sync_expected_member_count), 1
                )
                level_storage._sync_cond.notify_all()
                return {
                    "page_count": final_pc,
                    "page_size": existing_ps,
                    "was_first": False,
                    "shrunk": False,
                    "already_allocated": True,
                    "member_count": len(level_storage._sync_pending_members),
                    "expected_member_count": effective_expected,
                    "finalized": True,
                }

            # FINALIZED is a commit, not merely a hint to stop waiting.  A
            # changed retry or a previously unseen member must not rewrite the
            # capacity already returned to other runtimes.  Re-negotiation
            # requires a fresh storage/epoch.
            if level_storage._sync_finalized:
                effective_expected = max(
                    int(level_storage._sync_expected_member_count), 1
                )
                if prev is None:
                    raise RuntimeError(
                        "page-count negotiation is already finalized; "
                        f"late member rejected: name={name} member={mid} "
                        f"final={level_storage.page_count}"
                    )
                if proposed != int(prev) or expected != effective_expected:
                    raise RuntimeError(
                        "page-count negotiation is already finalized; "
                        "non-idempotent retry rejected: "
                        f"name={name} member={mid} final={level_storage.page_count} "
                        f"previous_proposed={prev} proposed={proposed} "
                        f"expected={effective_expected} requested_expected={expected}"
                    )
                return {
                    "page_count": level_storage.page_count,
                    "page_size": existing_ps,
                    "was_first": False,
                    "shrunk": level_storage.page_count < proposed,
                    "already_allocated": False,
                    "member_count": len(level_storage._sync_pending_members),
                    "expected_member_count": effective_expected,
                    "finalized": True,
                }

            # 登记/刷新本成员的 proposed。只有 OPEN 状态允许更新。
            level_storage._sync_pending_members[mid] = proposed

            # 把 LevelStorage.page_count 收敛到当前所有 pending 的最小值。
            # 即便后续还有成员未到，先收紧也没坏处（PagedMemory 尚未分配，
            # page_count 只是个计数）。
            min_pc = min(level_storage._sync_pending_members.values())
            shrunk_this_call = (
                min_pc < level_storage.page_count
                or (prev is not None and prev != proposed)
            )
            level_storage._resize_pristine_page_count_locked(min_pc)
            # 更新 expected 取已见过的最大值，防止不同 caller 传入不一致时偏小
            if expected > level_storage._sync_expected_member_count:
                level_storage._sync_expected_member_count = expected
            effective_expected = level_storage._sync_expected_member_count

            current_count = len(level_storage._sync_pending_members)
            # 是否本次调用首次把成员凑齐
            became_finalized = (
                not level_storage._sync_finalized
                and current_count >= effective_expected
            )
            if became_finalized:
                level_storage._sync_finalized = True

            # 广播：要么有新成员加入 / 收敛值变化 / 刚刚 finalized
            level_storage._sync_cond.notify_all()

            logger.info(
                f"sync_global_params_page_count: ENTER name={name} device={device} "
                f"member={mid} proposed={proposed_page_count} "
                f"pending={current_count}/{effective_expected} "
                f"current_min={min_pc} finalized={level_storage._sync_finalized}"
            )

            # 阻塞直到 finalized（即所有 expected 成员都到达）
            deadline = time.monotonic() + wait_timeout
            while not level_storage._sync_finalized:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    logger.warning(
                        f"sync_global_params_page_count: WAIT TIMEOUT name={name} "
                        f"device={device} member={mid} pending="
                        f"{len(level_storage._sync_pending_members)}/"
                        f"{effective_expected}; returning current min "
                        f"page_count={level_storage.page_count}"
                    )
                    break
                level_storage._sync_cond.wait(timeout=min(remaining, 5.0))

            final_pc = level_storage.page_count
            # Another member may have raised the quorum while this caller was
            # asleep.  Return the committed shared value, not the stale local
            # snapshot captured before Condition.wait().
            effective_expected = max(
                int(level_storage._sync_expected_member_count), 1
            )
            was_first = became_finalized
            shrunk = shrunk_this_call or (final_pc < proposed)

            logger.info(
                f"sync_global_params_page_count: EXIT name={name} device={device} "
                f"member={mid} proposed={proposed_page_count} final={final_pc} "
                f"members={len(level_storage._sync_pending_members)}/"
                f"{effective_expected} was_first={was_first} shrunk={shrunk}"
            )

            return {
                "page_count": final_pc,
                "page_size": existing_ps,
                "was_first": was_first,
                "shrunk": shrunk,
                "already_allocated": False,
                "member_count": len(level_storage._sync_pending_members),
                "expected_member_count": effective_expected,
                "finalized": level_storage._sync_finalized,
            }

    def alloc_global_params(self,
            role_name: str, instance_id: str,
            name: str,
            sub_names_list: List[List[str]],
            page_count: int,
            page_size: int,
            mid_shape: Tuple[int, ...],
            slice_names_list: List[List[str]],
            post_shape: Tuple[int, ...],
            dtype: torch.dtype,
            device,
            first_n_token_for_dummy_output=0,
            sliding_window_size=-1,
            reuse: bool = True,
            recomputable: bool = False):
        """
        Allocate static global parameters for shared use across requests
        
        Args:
            name: Parameter name
            sub_names: List of sub-parameter names
            layer_ids: Layer IDs
            page_count: Number of pages (requested; actual may differ when reuse=True)
            page_size: Size of each page
            head_ids: Head IDs
            shapes: Shapes of parameters
            dtype: Data type
            device: Device location
            first_n_token_for_dummy_output: Extra slots for dummy output
            sliding_window_size: Size of sliding window
            注：TP（不同卡不同 head）由 ``slice_names_list`` 自动区分；CP（不同卡
                不同 page）由各卡实际注册的 page_id 体现，二者均无需额外参数声明。
            reuse: If True (default), reuse existing PagedMemory when sub/slice/device match,
                   even if page_count differs — caller must use returned actual_page_count to
                   compute the correct view shape.
                   If False, always allocate a fresh PagedMemory with the requested page_count
                   (old storage is cleared when page_count changes).

        Returns:
            dict with keys:
                "ipc_meta":          IpcMeta serialised dict for the allocated/reused tensor
                "actual_page_count": actual page_count of the returned tensor
        """
        if sliding_window_size is None:
            sliding_window_size = -1
        assert sliding_window_size <= 0, f"not support sliding window, TODO"
        # device_key = get_device_key(device)



        # pool_name = f"{name}_{sub_names}_{layer_ids}_{head_ids}"
        storage_level = "l1" if device != "cpu" else "l2"
        sub_names_list = _normalize_names_list(sub_names_list)
        slice_names_list = _normalize_names_list(slice_names_list)
        mid_shape = _normalize_shape(mid_shape)
        post_shape = _normalize_shape(post_shape)
        logger.info(f"Allocating static global params: {name}, device={device}, {sub_names_list},  page_count={page_count}, "
            f"page_size={page_size}, {mid_shape}, {slice_names_list}, {post_shape}, {dtype}, {device}, reuse={reuse}")

        layout_meta = LayoutMeta(sub_names_list, page_size, mid_shape, slice_names_list, post_shape, dtype, first_n_token_for_dummy_output, sliding_window_size, device=device)
        # TODO(perf): 该临界区过长——持锁跨 PagedMemory(...) GPU 分配 + transfer-
        # engine register_memory（RDMA MR 注册，可达数百 ms），期间所有其他
        # global_params 操作全线阻塞。未来重构方向（参见 dynamo-main/lib/
        # kvbm-logical InactivePool 的 ticket+backend 模式）：
        #   1. 持锁阶段仅抢占 "name 占位 ticket"（dict 中预写 Future/Event）；
        #   2. 出锁执行 PagedMemory() 和 register_memory；
        #   3. 重入锁回填 dict，并 set Event 唤醒其它等待同名的调用方。
        # 当前保留现状以避免高风险重构；新增 per-name lock 可作为中间方案。
        with self.local_paged_mem_pool_lock:
            level_storage = self._ensure_slots_manager_with_level_storage(
                name, page_count, page_size, device, storage_level,
                recomputable,
            )
            # 缓存命中检测：sub_names_list + slice_names_list + device 匹配时进入复用/重建逻辑。
            # 同一 name 下允许不同 device（如 cuda:0 和 cpu）各自独立存在，互不干扰。
            for paged_memory in level_storage.paged_memory_list:
                if paged_memory.layout_meta.sub_names_list == sub_names_list and \
                        paged_memory.layout_meta.slice_names_list == slice_names_list and \
                        paged_memory.ipc_meta.device == device:
                    if reuse:
                        # reuse=True：直接复用，无论 page_count 是否相同。
                        # 通过返回 actual_page_count 告知调用方实际大小，由其自行 reshape。
                        actual_page_count = paged_memory.page_count
                        logger.info(f"alloc_global_params: reuse=True, found existing PagedMemory, "
                            f"name={name}, sub={sub_names_list}, slice={slice_names_list}, "
                            f"device={device}, ptr={paged_memory.buffer.data_ptr():#x}, "
                            f"actual_page_count={actual_page_count} (requested={page_count})")
                        return {"ipc_meta": paged_memory.ipc_meta.to_dict(), "actual_page_count": actual_page_count}
                    # reuse=False：page_count 必须匹配，否则清空并重建 LevelStorage。
                    if paged_memory.page_count == page_count:
                        logger.info(f"alloc_global_params: reuse=False, page_count match, "
                            f"name={name}, sub={sub_names_list}, slice={slice_names_list}, "
                            f"device={device}, ptr={paged_memory.buffer.data_ptr():#x}")
                        return {"ipc_meta": paged_memory.ipc_meta.to_dict(), "actual_page_count": page_count}
                    # page_count 发生变化（如 LLM 重启后 GPU 可用内存不同导致
                    # max_total_num_tokens 改变）。旧 LevelStorage 的 page_count
                    # 已不适用，需要清空并重建。
                    logger.warning(f"alloc_global_params: reuse=False, page_count mismatch "
                        f"(existing={paged_memory.page_count}, requested={page_count}), "
                        f"name={name}, sub={sub_names_list}, slice={slice_names_list}, device={device}. "
                        f"Clearing old storage and allocating a new LevelStorage with the new page_count.")
                    level_storage.clear_paged_memory()
                    level_storage = LevelStorage(
                        name, page_count, page_size, device, storage_level,
                    )
                    self.local_paged_mem_pool_dict[name].storages[0] = level_storage
                    break

            # sync_global_params_page_count 可能已经在 LevelStorage 中锁定了一个
            # 比 caller 传入更小的 page_count（取所有同 name 成员的最小值），
            # 这里以 LevelStorage 为准创建 PagedMemory，避免本 caller 单方面把
            # buffer 撑大、跨 role 复用时其他成员越界。
            effective_page_count = level_storage.page_count
            if effective_page_count != page_count:
                logger.info(
                    f"[alloc_global_params] page_count adjusted by sync slot "
                    f"name={name} device={device} caller={page_count} -> "
                    f"effective={effective_page_count}"
                )

            # 旧条目已释放，现在创建新的 PagedMemory
            mem = PagedMemory(
                name=name,
                page_count=effective_page_count,
                layout_meta=layout_meta,
                storage_level=storage_level,
                device=device,
            )
            ipc_meta_obj = IpcMeta.from_tensor(mem.buffer, mem.buffer_name)
            mem.set_ipc_meta(ipc_meta_obj)
            ipc_meta = ipc_meta_obj.to_dict()

            # 数据身份（head / device）由 mem.layout_meta 自带，LevelStorage 注册时
            # 直接读取做分组；TP（不同 head）与 PD（同 head 多卡）自然区分，CP（不同
            # 卡不同 page）由 page_id→slot 账本承载，均无需在此显式声明。
        level_storage.add_paged_memory(mem)

        logger.info(

                f"[alloc_global_params] about to register name={name} sub={sub_names_list} slice={slice_names_list} "
                f"device={device} buffer_name={mem.buffer_name} "
                f"buffer.data_ptr={mem.buffer.data_ptr():#x} buffer.nbytes={mem.buffer.nbytes} "
                f"sub_name_tensor_map keys={list(mem.sub_name_tensor_map.keys())} "
                f"sub_tensors=[" + ", ".join(
                    f"({k}: ptr={t.data_ptr():#x} end={t.data_ptr()+t.nbytes:#x} shape={t.shape} contiguous={t.is_contiguous()})"
                    for k, t in mem.sub_name_tensor_map.items()
                ) + "]"
        )
        self.register_tensor_to_transfer_engine(mem.sub_name_tensor_map.values())

        return {"ipc_meta": ipc_meta, "actual_page_count": effective_page_count}


    def free_global_params(self,
            role_name, instance_id,
            name, buffer_names):
        logger.info("free global parameters")
        with self.local_paged_mem_pool_lock:
            slots_manager = self.local_paged_mem_pool_dict.get(name, None)
            if slots_manager is None:
                return
            lower_memories = [
                mem
                for storage in slots_manager.storages[1:]
                for mem in storage.paged_memory_list
            ]
            left_mem_list = []
            removed_mem_list = []
            for mem in slots_manager.storages[0].paged_memory_list:
                mem_buf_name = (
                    mem.ipc_meta.get("buffer_name")
                    if isinstance(mem.ipc_meta, dict)
                    else mem.ipc_meta.buffer_name
                )
                if mem_buf_name not in buffer_names:
                    left_mem_list.append(mem)
                else:
                    removed_mem_list.append(mem)
            if len(left_mem_list) > 0:
                # Partial schema replacement retains the existing deployment
                # precondition: request admission has already quiesced this
                # role.  Preserve its legacy registration behaviour.
                for mem in lower_memories:
                    self.unregister_tensor_from_transfer_engine(
                        mem.sub_name_tensor_map.values())
                for mem in removed_mem_list:
                    self.unregister_tensor_from_transfer_engine(
                        mem.sub_name_tensor_map.values())
                slots_manager.storages[0].replace_paged_memories(left_mem_list)
                for mem in left_mem_list:
                    # survivor 原本仍处于注册状态；register 对同 ptr/size 幂等。
                    self.register_tensor_to_transfer_engine(mem.sub_name_tensor_map.values())
            else:
                # Dynamic teardown is not process exit.  Drain every transfer
                # and ordered metadata operation before unregistering a raw
                # address; if Redis completion is unknown, stop() raises and
                # this function deliberately leaves the manager/buffers live.
                slots_manager.stop(require_metadata_drained=True)
                for mem in lower_memories:
                    self.unregister_tensor_from_transfer_engine(
                        mem.sub_name_tensor_map.values())
                for mem in removed_mem_list:
                    self.unregister_tensor_from_transfer_engine(
                        mem.sub_name_tensor_map.values())
                del self.local_paged_mem_pool_dict[name]

    def _get_slots_manager(self, name: str, caller: str = "") -> Optional['SlotsManager']:
        """线程安全地获取指定 name 对应的 SlotsManager。

        在锁保护下查询 local_paged_mem_pool_dict，若 name 不存在则记录 error 并返回 None。
        调用方在收到 None 时应提前 return，从而消除各 global params 方法中重复的
        ``with lock: if name not in ...: return; slots_manager = ...`` 模式。

        Args:
            name:   参数名（paged memory 的 key）。
            caller: 调用方法名，用于 error 日志定位。

        Returns:
            SlotsManager 实例，或 None（name 不存在时）。
        """
        with self.local_paged_mem_pool_lock:
            if name not in self.local_paged_mem_pool_dict:
                logger.error(f"{caller}: {name} not in self.local_paged_mem_pool_dict")
                return None
            return self.local_paged_mem_pool_dict[name]

    def get_page_count(self,  
            role_name, instance_id,
            name):
        with self.local_paged_mem_pool_lock:
            if name in self.local_paged_mem_pool_dict:
                return self.local_paged_mem_pool_dict[name].storages[0].page_count
            return 0

    def global_params_final_handle(self,
            role_name, instance_id,):
        # 先在锁保护下获取 name 列表的快照，避免持锁期间调用 alloc_global_params_storage
        # （后者内部也会获取同一把锁，否则会死锁）
        with self.local_paged_mem_pool_lock:
            names = list(self.local_paged_mem_pool_dict.keys())

        for name in names:
            # helper 明确要求持 local_paged_mem_pool_lock；旧代码在锁外调用会与
            # free_global_params 并发修改 storages/dict。统一走带锁公开入口。
            self.alloc_global_params_storage(role_name, instance_id, name)
            with self.local_paged_mem_pool_lock:
                slots_manager = self.local_paged_mem_pool_dict.get(name)
                if slots_manager is None or not slots_manager.storages:
                    continue
                group_layout_id, layout_metas = (
                    slots_manager.storages[0].get_group_layout_id(
                        return_layout_meta=True)
                )
            layout_metas_dict = self.global_params_meta_manager.get_all_layouts(name)
            if group_layout_id not in layout_metas_dict:
                self.global_params_meta_manager.register_layout(
                    name, layout_metas, group_layout_id=group_layout_id)
                layout_metas_dict[group_layout_id] = layout_metas
            # 即使 layout 已注册，也必须修复/同步 candidate_groups；旧版 continue
            # 会让 Redis candidates 缺失或长期陈旧，running 驱逐失去完整性依据。

            max_retries = 100
            retry_count = 0
            while retry_count < max_retries:
                retry_count += 1
                # Layout definitions intentionally survive worker restarts.  Using
                # every historical definition here can make a dead, disjoint layout
                # a permanent member of every candidate group: session hashes still
                # match, but candidate validation then always stops at page 0.
                # Build availability candidates from layouts that have a provider on a
                # live node, plus the current layout (which may not have published yet).
                # Historical immutable definitions are deliberately excluded; validating
                # against their full ID set would prevent the active candidates from ever
                # replacing a stale group after restart.
                candidate_layouts = self.global_params_meta_manager.get_active_layouts(name)
                candidate_layouts[group_layout_id] = layout_metas
                candidate_groups = PagedMemory.get_candidate_groups(candidate_layouts)
                success = self.global_params_meta_manager.set_layout_candidate_groups(
                    name, candidate_groups,
                )
                if success:
                    break
                layout_metas_dict = self.global_params_meta_manager.get_all_layouts(name)
                # 本地 layout 可能被并发追加，读取时重新持 manager 锁。
                with self.local_paged_mem_pool_lock:
                    current_manager = self.local_paged_mem_pool_dict.get(name)
                    if current_manager is None or not current_manager.storages:
                        break
                    new_group_layout_id, new_layout_metas = (
                        current_manager.storages[0].get_group_layout_id(
                            return_layout_meta=True)
                    )
                if new_group_layout_id != group_layout_id:
                    logger.info(
                        f"[global_params_final_handle] New layout detected for {name}: "
                        f"{group_layout_id} -> {new_group_layout_id}"
                    )
                    self.global_params_meta_manager.register_layout(
                        name, new_layout_metas,
                        group_layout_id=new_group_layout_id,
                    )
                    layout_metas_dict[new_group_layout_id] = new_layout_metas
                    group_layout_id = new_group_layout_id
                    layout_metas = new_layout_metas
            if retry_count >= max_retries:
                logger.warning(f"[global_params_final_handle] Max retries ({max_retries}) reached for {name}, candidate_groups may not be fully synced")

    def _alloc_global_params_storage_locked(self,  
            role_name, instance_id,
            name):
        """Internal version of alloc_global_params_storage that assumes lock is already held.
        
        This is called by global_params_final_handle which already holds local_paged_mem_pool_lock.
        DO NOT call this method directly from outside - use alloc_global_params_storage instead.
        """
        if name not in self.local_paged_mem_pool_dict:
            logger.error(f"alloc_global_params_storage: {name} not in self.local_paged_mem_pool_dict")
        else:
            slots_manager = self.local_paged_mem_pool_dict[name]
            pre_level_storage = slots_manager.storages[0]

            # 建立已有 level storage 的索引，key = storage_level 字符串，用于复用检测
            existing_levels = {s.storage_level: s for s in slots_manager.storages[1:]}

            def add_level_storage(name, page_count_radio, device, storage_level):
                # 已存在该 level 的 storage，直接复用，避免重复注册同一段内存
                if storage_level in existing_levels:
                    logger.info(
                        f"[_alloc_global_params_storage_locked] reuse existing {storage_level} storage for {name}, skip re-alloc"
                    )
                    return

                mem_list = []
                dedup_map = {}
                for mem in pre_level_storage.paged_memory_list:
                    # PD replicas share one lower-tier canonical allocation;
                    # TP shards and incompatible layouts remain independent.
                    # This must use the same identity as the transfer planner.
                    key = logical_memory_key(mem)
                    if key in dedup_map:
                        continue
                    dedup_map[key] = True
                    mem_list.append(mem)
                if not mem_list:
                    return
                # Each PagedMemory is one layout shard with the same logical
                # page axis. L2/L3 ratios scale that page axis independently;
                # dividing one shard's slice count by the number of shards
                # collapses multi-layer KV layouts to zero pages.
                page_count = max(
                    1, int(pre_level_storage.page_count * page_count_radio)
                )
                level_storage = LevelStorage(name, page_count, pre_level_storage.page_size, device, storage_level)
                for mem in mem_list:
                    cpu_mem = PagedMemory(
                        name,
                        page_count=page_count,
                        layout_meta=mem.layout_meta,
                        device=device,
                        storage_level=storage_level,
                        # Auto-created CPU L2 is internal to MemoryManager.
                        # Keep /dev/shm reserved for tmp buffers and explicit
                        # CPU global parameters, whose tensors cross processes.
                        use_shared_memory=(storage_level != "l2"),
                    )
                    ipc_meta_obj = IpcMeta.from_tensor(cpu_mem.buffer, cpu_mem.buffer_name)
                    cpu_mem.set_ipc_meta(ipc_meta_obj)
                    self.register_tensor_to_transfer_engine(cpu_mem.sub_name_tensor_map.values())
                    level_storage.add_paged_memory(cpu_mem)
                slots_manager.storages.append(level_storage)

            if slots_manager.storage_level == "l1":
                if self.global_params_cpu_radio > 0:
                    add_level_storage(name, self.global_params_cpu_radio, "cpu", "l2")
            if slots_manager.storage_level in ["l1", "l2"]:
                if self.global_params_ssd_radio > 0:
                    add_level_storage(name, self.global_params_ssd_radio, "ssd", "l3")

    def alloc_global_params_storage(self,  
            role_name, instance_id,
            name):
        with self.local_paged_mem_pool_lock:
            self._alloc_global_params_storage_locked(role_name, instance_id, name)

    def alloc_global_params_by_page_ids(
            self,
            role_name, instance_id,
            name, paged_hash_ids, alloc_num: int = 0,
            last_page_need_copy=False,
            req_id: Optional[str] = None,
            session_id: Optional[str] = None,
            target_device_keys: Optional[List[Union[str, int]]] = None,
            blocking: bool = True,
            timeout: Optional[float] = None,
        ) -> Tuple[List[int], List[int]]:
        """Serialize one request's allocation through record publication.

        ``release_tmp_cache`` uses the same request-key lifecycle guard.  This
        closes the transport-timeout race where release previously completed as
        a no-op while this method was still waiting for slots and had not yet
        inserted ``global_params_rid_record``.
        """

        request_key = (
            (role_name, instance_id, session_id, req_id)
            if req_id is not None else None
        )
        lifecycle = getattr(self, "_request_resource_lifecycle", None)
        guard = (
            lifecycle(request_key)
            if request_key is not None and callable(lifecycle)
            else nullcontext(None)
        )
        with guard as cancel_event:
            def allocation_heartbeat(_waited_seconds: float) -> None:
                if cancel_event is not None and cancel_event.is_set():
                    raise CancelledError(
                        "request allocation cancelled: "
                        f"session={session_id} req_id={req_id} name={name}"
                    )

            allocation_heartbeat(0.0)
            return self._alloc_global_params_by_page_ids_locked(
                role_name=role_name,
                instance_id=instance_id,
                name=name,
                paged_hash_ids=paged_hash_ids,
                alloc_num=alloc_num,
                last_page_need_copy=last_page_need_copy,
                req_id=req_id,
                session_id=session_id,
                target_device_keys=target_device_keys,
                blocking=blocking,
                timeout=timeout,
                heartbeat_fn=allocation_heartbeat,
            )

    def _alloc_global_params_by_page_ids_locked(self,
            role_name, instance_id, 
            name, paged_hash_ids, alloc_num: int = 0,
            last_page_need_copy=False,
            req_id: Optional[str] = None,
            session_id: Optional[str] = None,
            target_device_keys: Optional[List[Union[str, int]]] = None,
            blocking: bool = True,
            timeout: Optional[float] = None,
            heartbeat_fn: Optional[Callable[[float], None]] = None,
        ) -> Tuple[List[int], List[int]]:
        """根据 paged_hash_ids 匹配或分配 L1 slots。

        当传入 req_id 时：
        - 先查 global_params_rid_record 缓存，命中则幂等返回已缓存结果（不重复增加 compute_ref_ids）；
        - 未命中则执行 match_or_alloc 并将 req_id 写入每个 slot 的 compute_ref_ids；
        - 将结果写入 global_params_rid_record，供 release_tmp_cache 统一释放。
        """
        paged_hash_ids_tuple = tuple(paged_hash_ids)
        cache_key = (role_name, instance_id, session_id, req_id) if req_id is not None else None

        # ── 缓存查找（幂等申请）───────────────────────────────────────────
        # 匹配 (name, paged_hash_ids) 而不仅仅是 name，避免同 req_id 不同 page 列表时误命中。
        # DIAG: 入口参数
        # BUG-45 FIX: 只打长度摘要而非整个 list；page_size=1 时一条 log 可
        # 包含 1k+ int，format 与跨进程传输都会拖慢热路径（详见 slots_manager
        # 同 BUG-45 注释）。需要逐 page 调试时再升级为 debug。
        _dataflow_logger.debug(
            f"[alloc_gp][{name}] entry req_id={req_id} session_id={session_id} "
            f"paged_hash_ids_len={len(paged_hash_ids_tuple)} alloc_num={alloc_num} "
            f"last_page_need_copy={last_page_need_copy}"
        )

        if cache_key is not None:
            with self.global_params_rid_record_lock:
                cached = self._gp_cache_lookup(
                    cache_key, name, paged_hash_ids_tuple, alloc_num, last_page_need_copy)
            if cached is not None:
                _dataflow_logger.debug(
                    f"[alloc_gp][{name}] CACHE HIT req_id={req_id} "
                    f"paged_hash_ids_len={len(paged_hash_ids_tuple)} "
                    f"matched_slots_len={len(cached.matched_slots)} "
                    f"new_slots_len={len(cached.new_slots)}"
                )
                return list(cached.matched_slots), list(cached.new_slots)

        slots_manager = self._get_slots_manager(name, "alloc_global_params_by_page_ids")
        if slots_manager is None:
            return [], []
        # BUG-27 FIX: 写路径（alloc 后会 publish new page_id）下，COW 产生的 copy_slot
        # 不能预绑 page_ids[-1]——否则 publish(copy_slot, new_page_id) 会因
        # ref.page_id != new_page_id 被 SlotsManager.publish 忽略。
        _phase_start = time.monotonic()
        matched_page_ids, ret_slots = slots_manager.match_or_alloc(
            paged_hash_ids, alloc_num=alloc_num,
            last_page_need_copy=last_page_need_copy,
            req_id=req_id,
            copy_slot_keep_old_page_id=False,
            target_device_keys=target_device_keys,
            blocking=blocking,
            timeout=timeout,
            heartbeat_fn=heartbeat_fn,
        )
        getattr(self, "_record_mm_rpc_phase_value", lambda *_: None)(
            "slots_match_or_alloc_execution_ms",
            (time.monotonic() - _phase_start) * 1000,
        )
        first_none_dix = len(matched_page_ids)
        matched_slots = ret_slots[:first_none_dix]
        new_slots = ret_slots[first_none_dix:]

        # DIAG: 真实 alloc 的返回结果（只打长度，原因同上 BUG-45）
        _dataflow_logger.debug(
            f"[alloc_gp][{name}] RESULT req_id={req_id} "
            f"matched_page_ids_len={len(matched_page_ids)} "
            f"matched_slots_len={len(matched_slots)} new_slots_len={len(new_slots)}"
        )

        # ── 写入缓存（供 release_tmp_cache 释放）──────────────────────────────────
        if cache_key is not None:
            record = GlobalParamsAllocRecord(
                name=name,
                paged_hash_ids=paged_hash_ids_tuple,
                matched_slots=tuple(matched_slots),
                new_slots=tuple(new_slots),
                alloc_num=alloc_num,
                last_page_need_copy=last_page_need_copy,
            )
            with self.global_params_rid_record_lock:
                self._gp_cache_insert(cache_key, record)
        return matched_slots, new_slots

    def alloc_global_params_page_for_decode(self,  
            role_name, instance_id, 
            name, req_ids, need_lens, alloc_lens,
            session_id: Optional[str] = None):
        """为 Decode 阶段各请求分配新空 slot（不匹配已有 page_id）。

        每个 req_id 对应一批 slot，分配后以 req_id 为 key 写入
        global_params_rid_record，使 release_tmp_cache 能统一释放引用。

        Args:
            name:       paged memory 名称。
            req_ids:    各请求的 req_id 列表（长度 == need_lens/alloc_lens）。
            need_lens:  各请求目标 KV 长度。
            alloc_lens: 各请求已分配的 KV 长度（差值决定新分配 slot 数量）。
            session_id: 可选 session_id，用于 global_params_rid_record key 构造。
        """
        logger.debug(
            f"Allocating pages for decode: req_ids=({_summarize_seq(req_ids)})"
        )
        slots_manager = self._get_slots_manager(name, "alloc_global_params_page_for_decode")
        if slots_manager is None:
            return []
        page_size = slots_manager.page_size
        need_slot_count = []
        for req_id, need_len, alloc_len in zip(req_ids, need_lens, alloc_lens):
            need_slot_count.append(math.ceil(need_len / page_size) - math.ceil(alloc_len / page_size))
        # Resolve idempotent cache hits first.  All misses are allocated in one
        # match_or_alloc call, reducing lock/eviction setup from O(requests) to
        # O(1); the temporary reference is then atomically rebound per request.
        result_parts = []
        pending = []
        for req_id, need_slot in zip(req_ids, need_slot_count):
            if need_slot <= 0:
                continue
            cache_key = (
                (role_name, instance_id, session_id, req_id)
                if req_id is not None else None
            )
            cached = None
            if cache_key is not None:
                with self.global_params_rid_record_lock:
                    cached = self._gp_cache_lookup(cache_key, name, ())
            if cached is not None and len(cached.new_slots) == need_slot:
                _dataflow_logger.debug(
                    f"[alloc_global_params_page_for_decode] cache hit: "
                    f"req_id={req_id} name={name} need_slot={need_slot}"
                )
                result_parts.append(list(cached.new_slots))
            else:
                result_idx = len(result_parts)
                result_parts.append(None)
                pending.append((req_id, need_slot, cache_key, result_idx))

        total_alloc = sum(item[1] for item in pending)
        if not total_alloc:
            return [slot for part in result_parts for slot in part]

        batch_req_id = f"__decode_batch__{uuid.uuid4().hex}"
        _, batch_slots = slots_manager.match_or_alloc(
            [], alloc_num=total_alloc, req_id=batch_req_id
        )
        slot_groups = []
        records = []
        offset = 0
        for req_id, need_slot, cache_key, result_idx in pending:
            slots_for_req = batch_slots[offset:offset + need_slot]
            offset += need_slot
            result_parts[result_idx] = slots_for_req
            slot_groups.append((slots_for_req, req_id))
            if cache_key is not None:
                records.append((
                    cache_key,
                    GlobalParamsAllocRecord(
                        name=name,
                        paged_hash_ids=(),
                        matched_slots=(),
                        new_slots=tuple(slots_for_req),
                    ),
                ))
        refs_reassigned = False
        inserted_records = []
        try:
            slots_manager.storages[0].reassign_compute_refs(
                slot_groups, batch_req_id
            )
            refs_reassigned = True
            if records:
                with self.global_params_rid_record_lock:
                    for cache_key, record in records:
                        self._gp_cache_insert(cache_key, record)
                        inserted_records.append((cache_key, record))
        except Exception:
            if inserted_records:
                with self.global_params_rid_record_lock:
                    for cache_key, record in inserted_records:
                        current = self.global_params_rid_record.get(cache_key, [])
                        if record in current:
                            current.remove(record)
                        if not current:
                            self.global_params_rid_record.pop(cache_key, None)
            rollback_groups = slot_groups if refs_reassigned else [
                (batch_slots, batch_req_id)
            ]
            slots_manager.storages[0].rollback_reassigned_compute_refs(
                rollback_groups, batch_req_id
            )
            raise
        return [slot for part in result_parts for slot in part]

    def publish_global_params(self,
            role_name, instance_id,
            name, session_id, req_id,
            page_ids, slots,
            prefix_len, end_len,
            writer_device_keys=None,
            retain_session_mapping: bool = True,):
        """
        Publish finished request information

        Args:
            session_id: Request ID
            kv_len: KV cache length
            writer_device_keys: physical locations whose slot bytes are valid.
                Publication records these sources without broadcasting.
        """
        logger.debug(f"Publishing finished request: session_id={session_id}, prefix_len={prefix_len}")
        slots_manager = self._get_slots_manager(name, "publish_global_params")
        if slots_manager is None:
            return

        # Notification is a post-metadata completion action.  In particular,
        # do not wake a subscriber while cprov/session pages are still absent:
        # a preload miss at that point has no later trigger.  SlotsManager
        # retains this callback with a failed publication, so a successful
        # background retry emits the notification as well.
        # The publication callback runs only after provider metadata is
        # committed, so the exact page ids are authoritative even when the
        # session-range mapping is retained.  Sending the explicit set lets a
        # subscriber coalesce pages from many sessions before queueing IO;
        # range-only notifications otherwise create one mailbox per request.
        notify_page_ids = list(page_ids)
        # Capture routing while this graph_call still owns its subscriber
        # lease.  If the initial Redis publication fails, the retry may succeed
        # only after lifecycle release removed the Set members; retaining the
        # snapshot in the success callback prevents that late ACK from becoming
        # an unrouteable notification.
        notify_meta_manager = getattr(
            self, "global_params_meta_manager", None,
        )
        notify_subscriber_snapshot = ()
        if notify_meta_manager is not None:
            try:
                notify_subscriber_snapshot = tuple(
                    notify_meta_manager.get_session_subscribers(
                        name, session_id,
                    )
                )
            except Exception:
                # The snapshot is a late-notification fallback, never a
                # prerequisite for committing locally or in Redis.  A routing
                # read failure is retried by _submit_notify after metadata ACK.
                logger.warning(
                    f"[notify] pre-publish subscriber snapshot failed "
                    f"name={name} session_id={session_id}",
                    exc_info=True,
                )

        def _notify_after_meta_ack() -> None:
            self._submit_notify(
                name, session_id,
                prefix_len if retain_session_mapping else None,
                end_len if retain_session_mapping else None,
                publisher_role=role_name,
                page_ids=notify_page_ids,
                subscriber_snapshot=notify_subscriber_snapshot,
            )

        acknowledged = slots_manager.publish(
            slots, page_ids,
            session_id=session_id, prefix_len=prefix_len, end_len=end_len,
            writer_device_keys=writer_device_keys,
            retain_session_mapping=retain_session_mapping,
            on_meta_published=_notify_after_meta_ack,
        )
        # The RPC ACK now means both local publication and the initial Redis
        # commit completed.  False keeps a transient metadata failure visible
        # to the caller even though the in-process outbox will retry it.
        return acknowledged is True

    def _clear_preload_session_state(self, session_id: str) -> None:
        """Drain, rather than discard, metadata-acknowledged notifications.

        The lifecycle release has already removed Redis subscriber members by
        the time this hook runs.  Pending notifications carry an endpoint
        snapshot taken at metadata ACK, so waking the flusher preserves the
        final handoff without extending the session running lease.
        """

        del session_id  # all pending groups may be flushed early safely
        flush_event = getattr(self, "_notify_flush_event", None)
        if flush_event is not None:
            flush_event.set()

    @staticmethod
    def _get_mem_buffer_name(mem) -> str:
        """兼容 IpcMeta 对象和旧版 dict，统一返回 buffer_name 字符串。"""
        if isinstance(mem.ipc_meta, dict):
            return mem.ipc_meta.get("buffer_name")
        return mem.ipc_meta.buffer_name

    def _clip_alloc_info(
        self,
        slots_manager: 'SlotsManager',
        alloc_info: 'AllocationInfo',
        clip_start: Optional[int],
        clip_end: Optional[int],
    ) -> 'AllocationInfo':
        """对 paged memory 内的 AllocationInfo 做 token 维度裁剪，返回新的 AllocationInfo。

        原始 alloc_info 对应整个 page slot 的起始地址和大小；裁剪后只保留
        [clip_start : clip_start + clip_end]（均为 token 索引，相对于 alloc_info 自身起始）。

        Args:
            slots_manager: 用于查找 buffer 的 SlotsManager。
            alloc_info:     整页 AllocationInfo。
            clip_start:     首 token 偏移（None = 不裁剪头部）。
            clip_end:       从 clip_start 起保留多少 token（None = 保留到末尾）。

        Returns:
            裁剪后的 AllocationInfo（offset/size/shape 均已更新）。
        """
        # 找到对应的 paged memory buffer
        global_buffer = None
        for mem in slots_manager.storages[0].paged_memory_list:
            if self._get_mem_buffer_name(mem) == alloc_info.tensor_name:
                global_buffer = mem.buffer
                break
        assert global_buffer is not None, (
            f"_clip_alloc_info: global_buffer is None for tensor_name={alloc_info.tensor_name}"
        )
        # paged memory buffer 是原始 dtype，先 view uint8 展平，再用 get_tensor_from_buffer 还原
        global_buffer_u8_flat = global_buffer.view(torch.uint8).view(-1)
        tensor = get_tensor_from_buffer(global_buffer_u8_flat, alloc_info)
        # tensor shape: (page_size, *mid_shape, *slice_shape, *post_shape)
        # clip_start / clip_end 均为 token 维（dim-0）的索引
        if clip_start is not None:
            tensor = tensor[clip_start:]
        if clip_end is not None:
            tensor = tensor[:clip_end]
        return AllocationInfo(
            tensor_name=alloc_info.tensor_name,
            # offset 是相对于原始 dtype buffer（非 u8 view）的字节偏移
            offset=tensor.data_ptr() - global_buffer.data_ptr(),
            size=tensor.nbytes,
            dtype=tensor.dtype,
            shape=tuple(tensor.shape),
        )

    def _rename_page_memroy_key(self, sub_names_tuple, slot_id, slice_idx_tuple):
        k = []
        if len(sub_names_tuple) == 1:
            k.append(sub_names_tuple[0])
        else:
            k.append(sub_names_tuple)
        # slice_idx_tuple == (PAGE_MEMORY_DEFAULT_KEY,) 表示整页返回（return_full_slice），
        # 此时 key 只保留 sub_names 部分，不追加 slice 信息；
        # 否则追加 slice_idx_tuple 以区分不同 slice。
        if slice_idx_tuple != (PAGE_MEMORY_DEFAULT_KEY,):
            k.append(slice_idx_tuple)
        
        if len(k) == 1:
            k = k[0]
        else:
            k = tuple(k)
        return k

    def get_global_params(self,
            role_name, instance_id, 
            name, 
            req_id: str,
            sub_names_list: List[List[str]] = None, 
            session_id: str = None,
            page_ids: List[int] = None,
            last_page_need_copy: bool = True,
            start_len: int = None,
            end_len: int = None,
            target_device_keys: Optional[List[Union[str, int]]] = None,
            transfer_reason: TransferReason = TransferReason.DEMAND,
            blocking: bool = True,
            timeout: Optional[float] = None,
        ) -> Dict[str, torch.Tensor]:
        """
        Get global parameters

        并发限制：通过 ``_get_global_params_semaphore`` 限制最大同时执行数量，
        防止大量 preload 请求同时进入导致内存带宽/线程池饱和。
        信号量在真正开始 IO（match_or_alloc）之前获取，在 return/异常后释放。

        Args:
            role_name:            角色名。
            instance_id:          实例 ID。
            name:                 全局参数名。
            req_id:               调用方 req_id（必填），写入 slot 的 compute_ref_ids；
                                  调用方用完后须通过 free_page_ids 或 release_tmp_cache 释放。
            sub_names_list:       需返回的 sub_name 列表，None 表示全量。
            session_id:           与 page_ids 二选一，server 端用于查询 page_ids。
            page_ids:             直接传入 page_ids（与 session_id 二选一）。
            last_page_need_copy:  末页是否需要 copy（默认 True）。
            start_len / end_len:  首/末 token 偏移（可选）。
            blocking / timeout:   upload admission 和实际 tier/remote 传输共享的
                                  单一等待预算。timeout 使用 monotonic 绝对截止，
                                  包含本入口的并发限流等待。

        Returns:
            Dict[sub_name, torch.Tensor] 参数视图。
        """
        started = time.monotonic()
        deadline = (
            started + max(0.0, float(timeout))
            if blocking and timeout is not None else None
        )
        try:
            normalized_reason = (
                transfer_reason
                if isinstance(transfer_reason, TransferReason)
                else TransferReason(transfer_reason)
            )
        except (TypeError, ValueError):
            normalized_reason = TransferReason.DEMAND

        preload_semaphore = (
            getattr(self, "_preload_global_params_semaphore", None)
            if normalized_reason is TransferReason.PRELOAD else None
        )
        preload_acquired = False
        acquired = False

        def acquire_with_budget(semaphore) -> bool:
            if not blocking:
                return semaphore.acquire(blocking=False)
            if deadline is None:
                return semaphore.acquire()
            return semaphore.acquire(
                timeout=max(0.0, deadline - time.monotonic()))

        if preload_semaphore is not None:
            preload_acquired = acquire_with_budget(preload_semaphore)
            if not preload_acquired:
                raise TimeoutError(
                    f"preload admission timed out for {name}"
                )
        try:
            acquired = acquire_with_budget(self._get_global_params_semaphore)
            if not acquired:
                raise TimeoutError(
                    f"get_global_params admission timed out for {name}"
                )
        except BaseException:
            if preload_acquired:
                preload_semaphore.release()
            raise
        try:
            remaining = timeout
            if deadline is not None:
                remaining = max(
                    0.0, deadline - time.monotonic())
            return self._get_global_params_impl(
                role_name=role_name,
                instance_id=instance_id,
                name=name,
                req_id=req_id,
                sub_names_list=sub_names_list,
                session_id=session_id,
                page_ids=page_ids,
                last_page_need_copy=last_page_need_copy,
                start_len=start_len,
                end_len=end_len,
                target_device_keys=target_device_keys,
                transfer_reason=normalized_reason,
                blocking=blocking,
                timeout=remaining,
            )
        finally:
            self._get_global_params_semaphore.release()
            if preload_acquired:
                preload_semaphore.release()

    def _get_global_params_impl(self,
            role_name, instance_id, 
            name, 
            req_id: str,
            sub_names_list: List[List[str]] = None, 
            session_id: str = None,
            page_ids: List[int] = None,
            last_page_need_copy: bool = True,
            start_len: int = None,
            end_len: int = None,
            target_device_keys: Optional[List[Union[str, int]]] = None,
            transfer_reason: TransferReason = TransferReason.DEMAND,
            blocking: bool = True,
            timeout: Optional[float] = None,
        ) -> Dict[str, torch.Tensor]:
        """get_global_params 的实际实现（由 get_global_params 调用，受信号量保护）。"""
        slots_manager = self._get_slots_manager(name, "get_global_params")
        if slots_manager is None:
            return []
        page_size = slots_manager.page_size
        if page_ids is None:
            with self.get_session_lock(session_id=session_id, job_name="global_params", cls=None):
                page_ids, _, start_len, end_len, total_len = self._get_global_params_page_ids(name, session_id, page_size, start_len=start_len, end_len=end_len)
            if end_len % page_size != 0:
                last_page_need_copy = True
        else:
            # page_ids 直接传入：start_len/end_len 是全局 token 偏移，
            # 转换为页内偏移以便后续裁剪。
            total_len = len(page_ids) * page_size
            if start_len is None:
                start_len = 0
            else:
                # start_len 是全局 token 偏移，允许 >= page_size（多页场景）；
                # 合法性：必须指向第一个 page 内（否则 page_ids 应从更靠后的 page 开始）
                assert start_len < page_size, (
                    f"start_len={start_len} must be < page_size={page_size} "
                    f"(start_len should be the offset within the first page)"
                )
            if end_len is None:
                end_len = total_len
            else:
                assert 0 < end_len <= total_len, (
                    f"end_len={end_len} must be in (0, total_len={total_len}]"
                )
                assert end_len > (len(page_ids) - 1) * page_size, (
                    f"end_len={end_len} must be > start of last page "
                    f"({(len(page_ids)-1)*page_size}), otherwise the last page_id is unnecessary"
                )

        _dataflow_logger.debug(
            f"get_global_params: name={name} session_id={session_id} "
            f"page_ids=({_summarize_seq(page_ids)}) start_len={start_len} end_len={end_len} "
            f"last_page_need_copy={last_page_need_copy} sub_names_list={sub_names_list}"
        )
        _phase_start = time.monotonic()
        matched_page_ids, ret_slots, tensor_map = slots_manager.match_or_alloc(
            page_ids, alloc_num=0,
            blocking=blocking,
            timeout=timeout,
            last_page_need_copy=last_page_need_copy,
            return_alloc_info=True,
            sub_names_list=sub_names_list,
            req_id=req_id,
            target_device_keys=target_device_keys,
            transfer_reason=transfer_reason,
        )
        getattr(self, "_record_mm_rpc_phase_value", lambda *_: None)(
            "get_global_params_slots_match_or_alloc_ms",
            (time.monotonic() - _phase_start) * 1000,
        )

        # match_or_alloc 已将 req_id 写入每个 ret_slot 的 compute_ref_ids。
        # 必须立即记录到 global_params_rid_record，以便 release_tmp_cache 能通过
        # req_id 精确释放引用；否则 compute_ref_ids 永久持有 req_id，槽永不可驱逐。
        # Internal PRELOAD calls own a short RAII lease and release their refs
        # before returning to the executor.  They have no request lifecycle
        # that could later consume ``global_params_rid_record``; recording each
        # retry req_id here would therefore retain stale allocation journals.
        is_preload = (
            transfer_reason is TransferReason.PRELOAD
            or transfer_reason == TransferReason.PRELOAD.value
        )
        if req_id is not None and ret_slots and not is_preload:
            cache_key = (role_name, instance_id, session_id, req_id)
            record = GlobalParamsAllocRecord(
                name=name,
                paged_hash_ids=tuple(page_ids),
                matched_slots=tuple(ret_slots),
                new_slots=(),
            )
            with self.global_params_rid_record_lock:
                self._gp_cache_insert(cache_key, record)

        if len(matched_page_ids) != len(page_ids):
            missing_page_ids = page_ids[len(matched_page_ids):]
            slots_manager.free_slots(ret_slots, req_id)
            if is_preload:
                # Publication makes a provider visible before notification,
                # but preload delivery is asynchronous and cache providers
                # remain evictable.  Under sustained capacity pressure the
                # last source may disappear before this best-effort replica
                # starts.  This is a stale notification, not a demand-path KV
                # correctness failure.  Propagate a typed outcome so the
                # preload worker can stop this wave without hiding unrelated
                # exceptions.
                raise _PreloadPageUnavailable(
                    f"stale preload source for {name}: {missing_page_ids}"
                )
            err_msg = (
                f"ERROR {name} {session_id} not find {missing_page_ids}"
            )
            logger.info(err_msg)
            raise ValueError(err_msg)
        
        # ret_slots 前 len(matched_page_ids) 个槽对应已匹配的 page，
        # 剩余槽是新分配的（last_page_need_copy 等场景），不对应任何 matched_page_ids 条目。
        # 因此只遍历前 len(matched_page_ids) 个槽建立 map，避免越界。
        ret_slots_idx_map = {}
        for idx in range(len(matched_page_ids)):
            slot_id = ret_slots[idx]
            ret_slots_idx_map[slot_id] = (idx, matched_page_ids[idx])

        # 计算首页/末页在 page 内的实际 offset
        # start_in_page：首页内数据起始位置（0 = 从页头开始，无需裁剪）
        # end_in_page  ：末页内数据结束位置（0 = 整页满，无需裁剪末页）
        start_in_page = (start_len or 0) % page_size
        end_in_page   = end_len % page_size
        last_slot_idx = len(matched_page_ids) - 1

        ret_tensor_meta = {}  # {k: {slot_idx: [alloc_info per device]}}
        for (sub_names_tuple, slot_id, slice_idx_tuple), alloc_info_list in tensor_map.items():
            k = self._rename_page_memroy_key(sub_names_tuple, slot_id, slice_idx_tuple)
            # 一个 (sub_name, slot, slice) 可能对应**多张卡/多 device** 的 tensor
            # （同一 MM 持有多个 device 的 buffer 时，gen_page_memory_map 会把各卡的
            # PagedMemory extend 进同一 key 的 list）。逐个处理并保留顺序（= paged_
            # memory_list 下标 = TP rank / device 身份），client 端 for alloc_info in
            # alloc_info_list 会逐个消费。历史断言 len==1 仅适用于单 device，现放开。
            if slot_id not in ret_slots_idx_map:
                # 新分配的槽（non-matched，如 last_page_need_copy 场景），跳过
                continue
            slot_idx, page_id = ret_slots_idx_map[slot_id]

            # 判断是否需要对首页/末页做 token 维裁剪（对同 key 的所有 device 一致）。
            need_start_clip = (slot_idx == 0 and start_in_page > 0)
            # end_in_page == 0 表示末页恰好填满，不需要裁剪
            need_end_clip   = (slot_idx == last_slot_idx and end_in_page != 0)
            clip_start = clip_end = None
            if need_start_clip or need_end_clip:
                clip_start = start_in_page if need_start_clip else None
                if need_end_clip:
                    # clip_end 是从 clip_start 起保留多少 token：
                    #   - 首末同页：tensor[start_in_page : end_in_page]，保留 end_in_page - start_in_page 个
                    #   - 仅末页裁剪：tensor[0 : end_in_page]，保留 end_in_page 个
                    clip_end = end_in_page - (start_in_page if need_start_clip else 0)
                    assert clip_end > 0, (
                        f"clip_end={clip_end} <= 0: end_in_page={end_in_page} "
                        f"start_in_page={start_in_page} — "
                        f"end_len={end_len} must be > start_len={start_len} within the same page"
                    )

            per_dev = []
            for alloc_info in alloc_info_list:
                if clip_start is not None or clip_end is not None:
                    alloc_info = self._clip_alloc_info(slots_manager, alloc_info, clip_start, clip_end)
                per_dev.append(alloc_info)

            if k not in ret_tensor_meta:
                ret_tensor_meta[k] = {}
            ret_tensor_meta[k][slot_idx] = per_dev
        # 将每个 key 的 {slot_idx: [alloc_info per device]} 按 slot_idx 升序展平为
        # 一维 alloc_info 列表（slot 升序 × 各 slot 内 device 顺序），序列化返回。
        # client 端 for alloc_info in alloc_info_list 顺序消费（多 device 时逐个拷入）。
        ret = [
            [k, [ai.to_dict() for _, per_dev in sorted(slot_map.items()) for ai in per_dev]]
            for k, slot_map in ret_tensor_meta.items()
        ]
        return ret

    def get_global_params_buffer_info(self,
            role_name, instance_id,
            name: str) -> List[dict]:
        """返回指定 name 的所有 PagedMemory buffer 的 IpcMeta 列表。

        供 MemoryManagerClient 在 get_global_params 时，
        若 global_params_info 缺少对应 buffer，动态填充使用。
        """
        with self.local_paged_mem_pool_lock:
            if name not in self.local_paged_mem_pool_dict:
                logger.error(f"get_global_params_buffer_info: {name} not in local_paged_mem_pool_dict")
                return []
            slots_manager = self.local_paged_mem_pool_dict[name]  # 此处 return [] 与标准 None 不同，保持原样
        ipc_meta_list = []
        for mem in slots_manager.storages[0].paged_memory_list:
            if not hasattr(mem, 'ipc_meta'):
                ipc_meta_list.append(IpcMeta.from_tensor(mem.buffer, mem.buffer_name).to_dict())
            elif isinstance(mem.ipc_meta, dict):
                ipc_meta_list.append(mem.ipc_meta)
            else:
                ipc_meta_list.append(mem.ipc_meta.to_dict())
        return ipc_meta_list

    def append_to_global_parameters(self,
            role_name, instance_id,
            param_name, session_id,
            req_id: str,
            tensor_allocation_info_dict, start_idx=None,
            writer_device_keys=None, session_metadata=None,):
        """
        Append to global parameters
        
        Args:
            param_name: Parameter name
            key: Parameter key
            tensors: Tensors to append (optional)
            return_shape: Whether to return shape
        
        Returns:
            Appended parameter info
        """
        _phase_start = time.monotonic()
        extend_len = None
        tensor_dict = {}
        for k, alloc_info_json in tensor_allocation_info_dict.items():
            alloc_info = AllocationInfo.from_json(alloc_info_json)
            if alloc_info.tensor_name:
                # Tensor 在共享内存池中
                assert alloc_info.tensor_name in self.local_mem_pool_dict, f"not in self.local_mem_pool_dict {alloc_info.tensor_name} {self.local_mem_pool_dict.keys()}"
                buffer_tensor = self.local_mem_pool_dict[alloc_info.tensor_name].buffer
                tensor = get_tensor_from_buffer(buffer_tensor, alloc_info)
            else:
                # 内联值（tensor_name 为空），从 value 重建 tensor
                value = alloc_info.value
                if isinstance(value, (list, tuple)):
                    tensor = torch.tensor(value, dtype=alloc_info.dtype).reshape(alloc_info.shape)
                else:
                    tensor = torch.tensor([value], dtype=alloc_info.dtype).reshape(alloc_info.shape)
            tensor_dict[k] = tensor
            if extend_len is None:
                extend_len = tensor.shape[0]
            else:
                assert extend_len == tensor.shape[0], f"{k} extend_len {extend_len} != tensor.shape[0] {tensor.shape[0]}"
        getattr(self, "_record_mm_rpc_phase_value", lambda *_: None)(
            "append_input_tensor_restore_ms",
            (time.monotonic() - _phase_start) * 1000,
        )
        slots_manager = self._get_slots_manager(param_name, "append_to_global_parameters")
        if slots_manager is None:
            return
        # SlotsManager 的 page_size 属性在 storages[0] 里（与 get_global_params L820 保持一致）
        page_size = slots_manager.page_size
        with self.get_session_lock(session_id=session_id, job_name="global_params", cls=None):
            page_ids, new_page_ids, start_idx, _, _ = self._get_global_params_page_ids(param_name, session_id, page_size, start_len=start_idx, extend_len=extend_len)
            _dataflow_logger.debug(
                f"append_to_global_parameters get_session_info: param_name={param_name}, session_id={session_id}, "
                f"raw page_ids={page_ids}, raw new_page_ids={new_page_ids}, start_idx={start_idx}, extend_len={extend_len}"
            )

            match_page_ids = []
            need_copy_last = False
            # BUG-27 FIX: 标识"残页续写不跨 page 边界"：
            #   写操作整段落在 start_idx 所在的同一个 page 内（end 不超过下一页边界）。
            #   此时 copy_slot 承载全部数据，new_page_ids[0] 实际上是"当前页的新版本 dirty key"，
            #   应把 copy_slot 重新绑定到 new_page_ids[0]，而不是另分配 new_slot 存空数据。
            partial_in_place = False
            if start_idx % page_size != 0:
                # 有历史残页需要续写：匹配第一个旧页（copy 其内容到新槽），其余旧页释放
                if len(page_ids) > 0:
                    match_page_ids.append(page_ids[0])
                    slots_manager.free_page_ids(page_ids[1:], req_id)
                    need_copy_last = True  # 最后匹配的页（残页）需要 copy 到新槽继续写入
                # Published page ids are immutable.  A residual append must
                # therefore produce a fresh id even when the write remains in
                # the same logical page.  Reusing the old id would make remote
                # provider metadata unable to distinguish old and new bytes.
                if need_copy_last:
                    if not new_page_ids:
                        raise RuntimeError(
                            "residual append did not allocate a new page id"
                        )
                    if int(new_page_ids[0]) == int(page_ids[0]):
                        raise RuntimeError(
                            "residual append attempted to reuse an immutable "
                            f"page id: {page_ids[0]}"
                        )
                # BUG-27/36 FIX: 判定 partial_in_place：
                #   - 已匹配旧残页（need_copy_last=True）
                #   - new_page_ids[0] 是续写后内容的新 immutable id
                # 推广：跨页场景（new_page_ids 含多页）也要 partial_in_place，因为 copy_slot 的
                # write 逻辑已把 [0:offset_in_first)+[offset_in_first:page_size) 完整填成 new_page_ids[0]
                # 对应页的数据；后续整页槽（ret_slots[1:]）对应 new_page_ids[1:]。
                # 原来只有单页 partial_in_place 会漏把 copy_slot publish，new_slots=ret_slots[1:]
                # 中第一个槽实际上只写了尾部数据（代表下一页），与 new_page_ids[0] 语义不符 →
                # get_global_params 后续 match 该 page_id 读到脏数据 / miss。
                partial_in_place = need_copy_last
            else:
                # start_idx 对齐到 page 边界，无需 copy 旧页；
                # 也无需过滤 new_page_ids（即使 session_info 里有旧的 dirty key，这次会重新写覆盖）
                slots_manager.free_page_ids(page_ids, req_id)

            # BUG-27/36 FIX: partial_in_place 下 copy_slot 承担 new_page_ids[0]，
            # 只需额外为 new_page_ids[1:] 分配新槽。
            # 注意 copy_slot_keep_old_page_id=False：写路径 copy_slot 不应预绑 page_ids[-1]，
            # 否则后续 publish(copy_slot, new_page_id) 因 ref.page_id != new_page_id 被拒。
            if partial_in_place:
                _alloc_num_for_match = max(0, len(new_page_ids) - 1)
            else:
                _alloc_num_for_match = len(new_page_ids)
            _phase_start = time.monotonic()
            ret_matched_page_ids, ret_slots, tensor_map = slots_manager.match_or_alloc(
                match_page_ids,
                alloc_num=_alloc_num_for_match,
                last_page_need_copy=need_copy_last,
                return_tensor=True,
                sub_names_list=None,
                req_id=req_id,
                copy_slot_keep_old_page_id=False,
                target_device_keys=writer_device_keys,
            )
            getattr(self, "_record_mm_rpc_phase_value", lambda *_: None)(
                "append_slots_match_or_alloc_execution_ms",
                (time.monotonic() - _phase_start) * 1000,
            )
            _phase_start = time.monotonic()

            assert len(ret_matched_page_ids) == len(match_page_ids)

            ret_slots_idx_map = {}
            for idx, slot_id in enumerate(ret_slots):
                ret_slots_idx_map[slot_id] = idx

            # 统一写入公式的预计算量
            # has_partial：是否存在需要续写的历史残页
            # offset_in_first：残页时首槽内已有数据的结束位置（= 续写起点），全新页时为 0
            has_partial = len(match_page_ids) > 0
            offset_in_first = (start_idx % page_size) if has_partial else 0

            for (sub_names_tuple, slot_id, slice_idx_tuple), tensor_list in tensor_map.items():
                k = self._rename_page_memroy_key(sub_names_tuple, slot_id, slice_idx_tuple)
                if len(tensor_list) != 1:
                    # tensor_list 长度 > 1 说明 paged_memory_list 中存在多个相同 (sub_names, slice_names) 的 PagedMemory
                    logger.error(f"tensor_list length != 1 for k={k}, slot_id={slot_id}, len={len(tensor_list)}")
                    for i, t in enumerate(tensor_list):
                        for mem_idx, mem in enumerate(slots_manager.storages[0].paged_memory_list):
                            if t.data_ptr() >= mem.buffer.data_ptr() and t.data_ptr() < mem.buffer.data_ptr() + mem.buffer.nbytes:
                                logger.error(f"  tensor[{i}] from paged_memory[{mem_idx}], sub_names={mem.layout_meta.sub_names_list}, slice_names={mem.layout_meta.slice_names_list}")
                                break
                assert len(tensor_list) == 1
                dst_tensor = tensor_list[0]   # paged memory 目标槽，shape: (page_size, *mid_shape, *slice_shape, *post_shape)
                # 当 sub_names_list 含多个 sub（如 layer_0/layer_1）时，
                # _rename_page_memroy_key 返回的 key（如 "layer_0"）可能不在 tensor_dict 中。
                # 调用方往往只提供一个以 PAGE_MEMORY_DEFAULT_KEY 为 key 的全量 tensor，
                # 此时对所有 sub slot 均使用同一个 tensor 进行写入。
                if k in tensor_dict:
                    from_tensor = tensor_dict[k]
                elif PAGE_MEMORY_DEFAULT_KEY in tensor_dict:
                    from_tensor = tensor_dict[PAGE_MEMORY_DEFAULT_KEY]
                else:
                    assert False, f"{k} not in tensor_dict {tensor_dict.keys()}"
                slot_idx = ret_slots_idx_map[slot_id]

                # dst_tensor 的 per-token shape 可能比 from_tensor 多中间维度，
                # 需要 reshape 使两者 per-token shape 一致后才能赋值。
                dst_per_token_shape = dst_tensor.shape[1:]
                dst_per_token_elems = int(torch.tensor(dst_per_token_shape).prod().item())

                def _src_slice(src_start: int, n: int) -> torch.Tensor:
                    """取 from_tensor[src_start : src_start+n] 并 reshape 成 (n, *dst_per_token_shape)"""
                    chunk = from_tensor[src_start: src_start + n]
                    from_per_token_elems = chunk.numel() // n if n > 0 else dst_per_token_elems
                    assert from_per_token_elems == dst_per_token_elems, (
                        f"per-token element count mismatch: from {from_per_token_elems} vs dst {dst_per_token_elems}"
                    )
                    return chunk.reshape(n, *dst_per_token_shape)

                # ── 统一写入公式 ──────────────────────────────────────────────
                # 两种场景都用同一套公式计算 write_start / src_start：
                #
                #   has_partial=True，slot_idx=0（残页首槽续写）：
                #     write_start = offset_in_first（从残页旧数据末尾开始写）
                #     src_start   = 0（从 from_tensor 开头取数据）
                #
                #   has_partial=True，slot_idx>0（残页后续整槽）：
                #     write_start = 0
                #     src_start   = (page_size - offset_in_first) + (slot_idx-1)*page_size
                #
                #   has_partial=False（全新页，start_idx 页对齐）：
                #     write_start = 0
                #     src_start   = slot_idx * page_size
                #
                # 统一：令 "首槽贡献" = page_size - offset_in_first
                #   src_start = max(0, slot_idx * page_size - offset_in_first)
                #             = 0 if slot_idx==0 else (page_size-offset_in_first) + (slot_idx-1)*page_size
                #   write_start = offset_in_first if (has_partial and slot_idx==0) else 0
                is_first_partial = has_partial and slot_idx == 0
                write_start = offset_in_first if is_first_partial else 0
                src_start   = max(0, slot_idx * page_size - offset_in_first)
                avail_in_dst = page_size - write_start          # 目标槽可写入的行数
                n = min(avail_in_dst, max(0, len(from_tensor) - src_start))
                if n > 0:
                    dst_tensor[write_start: write_start + n] = _src_slice(src_start, n)
                logger.debug(
                    f"append: k={k!r} slot_id={slot_id} slot_idx={slot_idx} "
                    f"write_start={write_start} src_start={src_start} n={n}"
                )
            getattr(self, "_record_mm_rpc_phase_value", lambda *_: None)(
                "append_tensor_write_ms",
                (time.monotonic() - _phase_start) * 1000,
            )
            append_subscriber_snapshot = ()
            try:
                append_subscriber_snapshot = tuple(
                    self.global_params_meta_manager.get_session_subscribers(
                        param_name, session_id,
                    )
                )
            except Exception:
                # Do not strand acquired slots merely because the optional
                # routing snapshot is unavailable.  Notification performs a
                # second subscriber lookup after the metadata commit.
                logger.warning(
                    f"[notify] pre-append subscriber snapshot failed "
                    f"name={param_name} session_id={session_id}",
                    exc_info=True,
                )

            # Every publication carries immutable page ids.  Residual rewrites
            # replace the session's old id with a freshly generated id, so
            # subscribers use the ordinary preload path without version reload.
            append_notify_page_ids = list(new_page_ids)

            def _notify_append_after_meta_ack() -> None:
                self._submit_notify(
                    param_name,
                    session_id,
                    start_idx,
                    start_idx + extend_len,
                    publisher_role=role_name,
                    page_ids=append_notify_page_ids,
                    subscriber_snapshot=append_subscriber_snapshot,
                )

            publish_acknowledged = True
            # 将新分配的槽与 new_page_ids 建立关联，使后续 get_global_params 的 match_or_alloc 能找到这些 page。
            # 注意：ret_slots 前 len(match_page_ids) 个是已匹配的旧槽，后面的是新分配的槽。
            if partial_in_place:
                # BUG-27/36 FIX: need_copy_last 场景 ret_slots[0]=copy_slot 含 page_0 的完整数据：
                #   [0:offset_in_first]                   = COW 自旧 slot
                #   [offset_in_first:page_size]           = 本次写入的新数据前缀
                # 后续 ret_slots[1:] 是为 new_page_ids[1:] 额外分配的新槽，其 write 逻辑已填入对应页数据。
                # match_or_alloc 根据 copy_slot_keep_old_page_id=False 把 copy_slot 保留为
                # page_id=None 的 dirty 状态（只持 compute_ref），直接走标准 publish 把
                # ret_slots[:len(new_page_ids)] 与 new_page_ids 一一绑定。
                publish_slots = ret_slots[: len(new_page_ids)]
                publish_acknowledged = slots_manager.publish(
                    publish_slots, list(new_page_ids),
                    session_id=session_id,
                    prefix_len=start_idx,
                    end_len=start_idx + (extend_len or 0),
                    writer_device_keys=writer_device_keys,
                    clear_page_ids=page_ids[:1],
                    session_metadata=session_metadata,
                    on_meta_published=_notify_append_after_meta_ack,
                )
                slots_manager.free_slots(publish_slots, req_id)
                new_slots = []  # 无单独计算的新分配槽
            else:
                new_slots = ret_slots[len(match_page_ids):]
                # publish 只建立 page_id→slot 映射，不释放引用
                if new_page_ids:
                    publish_acknowledged = slots_manager.publish(
                        new_slots, new_page_ids,
                        session_id=session_id,
                        prefix_len=start_idx,
                        end_len=start_idx + (extend_len or 0),
                        writer_device_keys=writer_device_keys,
                        session_metadata=session_metadata,
                        on_meta_published=_notify_append_after_meta_ack,
                    )
                # 新分配的 slot 用 req_id 申请，publish 完毕后显式释放引用
                if new_slots:
                    slots_manager.free_slots(new_slots, req_id)

            if start_idx % page_size != 0 and len(page_ids) > 0:
                # 旧残页已经被 match_or_alloc copy 到新槽，原槽不再需要，释放
                # page_ids 为空时（session 首次写入），无旧槽需释放
                slots_manager.free_page_ids([page_ids[0]], req_id)

            _dataflow_logger.debug(
                f"append_to_global_parameters: param_name={param_name}, session_id={session_id}, "
                f"start_idx={start_idx}, extend_len={extend_len}, page_size={page_size}, "
                f"new_page_ids={new_page_ids}, "
                f"notify_page_ids={append_notify_page_ids}, "
                f"match_page_ids={match_page_ids}, need_copy_last={need_copy_last}, "
                f"partial_in_place={partial_in_place}, ret_slots={ret_slots}, "
                f"replace_start_len={math.floor(start_idx/page_size)*page_size}, "
                f"replace_end_len={start_idx+extend_len}"
            )

        logger.debug(f"Appending to global parameters: param_name={param_name}, session_id={session_id}")

        # See publish_global_params: mutation completion requires an explicit
        # payload in addition to the generic RPC success envelope.
        return publish_acknowledged is True

    def release_global_cache(self,
            role_name, instance_id,
            session_id):
        """清理 session 页链及反向索引。

        slot 的请求级 compute 引用由 ``release_tmp_cache`` 负责；这里负责把
        session 从 Redis page→sids 反向索引移除，使请求结束后最后副本可被驱逐。
        subscribers/running owner 具有独立生命周期，不在此隐式删除。
        """
        if session_id is None:
            return
        with self.local_paged_mem_pool_lock:
            local_param_names = set(self.local_paged_mem_pool_dict.keys())
        # session 可能引用「纯元数据 param」（本地没有 SlotsManager）。Redis 的
        # layout 索引是当前权威参数集合，与本地集合取并集后再 purge，避免残留
        # page→sids 在该 session 下次运行时误触发 session 级 running 保护。
        redis_param_names = set(
            self.global_params_meta_manager._get_all_param_names())
        param_names = sorted(local_param_names | redis_param_names)
        for param_name in param_names:
            self.global_params_meta_manager.update_session_pages(
                param_name,
                session_id,
                page_size=1,
                page_ids=[],
                start_len=-1,
                end_len=-1,
            )
        self._clear_preload_session_state(session_id)
        logger.info(
            f"Released global cache session={session_id} params={param_names}"
        )

    def _get_global_params_default_page_keys(self, session_id, page_size, prefix_len, extend_len):
        generation = uuid.uuid4().hex
        start_page_idx = prefix_len // page_size
        end_page_idx = math.ceil((prefix_len + extend_len) / page_size)
        end_tail_dirty = (prefix_len + extend_len) % page_size != 0
        # BUG-36 FIX: 起点在页中间（prefix_len 非 page_size 倍数）也要用 dirty_key。
        # 否则 caller 只覆盖 [prefix_len, page_end) 这一部分，之前的 [page_start,
        # prefix_len) 数据会被"新 full key"指向一个还没写入的 slot，引用到脏数据。
        #
        # 举例：page_size=64, start_idx=184, extend_len=14
        # - start_page_idx=2 (page 覆盖 [128, 192))，caller 只写 [184, 192) 的 8 token；
        #   page2 不是整页覆盖 → 必须 dirty_key
        # - end_page_idx=4, need_padding=True, dirty page 是 page3 [192, 256) 的前 6 token
        # 原逻辑会生成 [page2_full_key, page3_dirty_key]，page2_full 对应的
        # slot 没写入 [128, 184) → 下一次 get_global_params 读到脏 slot 触发
        # match_slots2(0) != expected(1)。
        start_head_dirty = prefix_len % page_size != 0
        page_keys = []
        for i in range(start_page_idx, end_page_idx):
            is_first = (i == start_page_idx)
            is_last = (i == end_page_idx - 1)
            is_dirty = (is_first and start_head_dirty) or (is_last and end_tail_dirty)
            if is_dirty:
                page_keys.append(hash_to_int(
                    f"{session_id}_{generation}_{i}_dirty", "uint64"))
            else:
                page_keys.append(hash_to_int(
                    f"{session_id}_{generation}_{i}", "uint64"))
        return page_keys

    def get_history_page_plan(
            self, role_name, instance_id, session_id: str,
            start_len: int = 0, end_len: int = -1,
            param_name: str = "history_info") -> Dict[str, Any]:
        """一次 Redis RTT 获取 history session 的物理页读取计划。"""
        return self.global_params_meta_manager.get_session_page_plan(
            param_name, session_id, start_len=start_len, end_len=end_len,
        )

    def _get_global_params_page_ids(self,
            name,
            session_id: str,
            page_size: int,
            start_len: int = None,
            end_len: int = None,
            extend_len: int = None,
        ) -> List[int]:
        # get_session_info 不接受 None 参数，用其默认值替换 None
        obj = self.global_params_meta_manager.get_session_info(
            param_name=name,
            session_id=session_id,
            start_len=start_len if start_len is not None else 0,
            end_len=end_len if end_len is not None else -1,
        )
        # 优先使用 total_len（精确 token 数），仅在 total_len 为 0（session 空）时回退到
        # end_page_idx * page_size（页对齐值）。
        # 注意：old code 用 end_page_idx * page_size，会把残页向上取整为整页，
        # 导致 get_global_params 时 end_in_page=0，末页裁剪失效。
        session_end_len = obj["total_len"] if obj["total_len"] > 0 else obj["end_page_idx"] * page_size
        # BUG-15 FIX: 如果调用方传入了明确的 end_len（且不是 append 场景），
        # 应以它为上界，防止返回的 session_end_len 超过请求范围。
        # 例：调用方要求 end_len=4（prefill_len），但 session total_len=5
        # （存在残留 flush token），应返回 4 而非 5，否则截断逻辑
        # end_in_page=5%64=5 会供应 5 个 token，与期望的 prefill_len=4 不符。
        if extend_len is None and end_len not in (None, -1) and session_end_len > end_len:
            session_end_len = end_len
        if extend_len is not None:
            # BUG-35 FIX: append 场景下 new_page_ids 的起点必须用 caller 传入的
            # start_len（即"本次写入的起始 token 位置"），而非 session total_len。
            # 否则当 caller 的 start_len < session.total_len（即"部分覆盖写"）时，
            # 用 total_len 算出的 new_page_ids 会跨到 caller 根本没写的后续 page，
            # 在 append_to_global_parameters 里把脏 slot publish 到那些 page_id，
            # 污染 session_info 的 pages 列表（导致下一次 get_global_params
            # 读 history_info 时 total_len 超出实际有效范围）。
            if start_len is not None:
                resolved_start = start_len
            else:
                # 罕见：无 start_len 但传了 extend_len，降级为 session 末尾
                resolved_start = obj["total_len"]
            new_page_ids = self._get_global_params_default_page_keys(
                    session_id, page_size, resolved_start, extend_len)
        else:
            new_page_ids = []
        # 返回的 start_idx（第3个）：
        #   - append 场景（extend_len is not None）：调用方传入 start_len（续写位置，可非页对齐），
        #     直接返回，避免 start_page_idx * page_size 把 4 round down 为 0。
        #   - get 场景（extend_len is None）：
        #     - 若调用方显式传入 start_len（例如 BUG-26：engine 只读取 [19:20] 这段
        #       intra-page 区间），直接返回 start_len，保留页内 offset。
        #     - 否则回退到页对齐值 start_page_idx * page_size，与原有行为兼容。
        # BUG-26 FIX：读路径同样需要保留调用方传入的 start_len，否则
        # start_in_page = start_len % page_size 被错误地计算为 0，服务器返回整页数据，
        # 导致客户端把 20×hidden_dim 的 tensor 拷进 1×hidden_dim 的 buffer 时报 shape 错误。
        if extend_len is not None:
            start_idx_out = start_len if start_len is not None else 0
        elif start_len is not None:
            start_idx_out = start_len
        else:
            start_idx_out = obj["start_page_idx"] * page_size
        return obj["page_ids"], new_page_ids, start_idx_out, session_end_len, obj["total_len"]

    @staticmethod
    def _normalize_provider_to_lid_ip_list(info: Dict[str, Any]) -> List[Tuple[str, str]]:
        """将单个 page provider info 统一规范化为 [(lid, ip_port), ...] 列表。

        provider info 有两种形式：
        - locked_provs 非空：多 lid group，直接返回 locked_provs。
        - 单 lid：从 info["lid"] / info["ip_port"] 构造单元素列表。

        返回空列表表示该 page 没有可用 provider。
        """
        locked_provs = info.get("locked_provs")
        if locked_provs:
            return locked_provs  # [(lid, ip_port), ...]
        lid_val = info.get("lid")
        ip_port_val = info.get("ip_port")
        return [(lid_val, ip_port_val)] if lid_val and ip_port_val else []

    @staticmethod
    def _merge_peer_page_descriptor(peer_pages, page_id, descriptor) -> None:
        """合并同一 peer/page 的多个 complete layout descriptor。"""
        existing = peer_pages.get(page_id)
        if existing is None:
            peer_pages[page_id] = descriptor
            return
        existing["data_ptr"].update(descriptor["data_ptr"])
        rows = list(existing["sub_names_tuple"])
        seen = {tuple(row) for row in rows}
        for row in descriptor["sub_names_tuple"]:
            if tuple(row) not in seen:
                rows.append(tuple(row))
                seen.add(tuple(row))
        existing["sub_names_tuple"] = tuple(rows)

    @staticmethod
    def _mark_peer_pages_missed(match_page_ids, peer_indices) -> None:
        """一个 complete provider peer 失败时，其参与的 page 整页 miss。"""
        for index in peer_indices:
            match_page_ids[index] = None

    @staticmethod
    def _layout_transfer_signature(layout_meta: LayoutMeta) -> Tuple:
        """返回 Phase 0 使用的稳定逻辑/物理布局签名（device 与副本数除外）。"""
        return (
            tuple(tuple(str(v) for v in row) for row in layout_meta.sub_names_list),
            int(layout_meta.page_size),
            tuple(layout_meta.mid_shape),
            tuple(tuple(str(v) for v in row) for row in layout_meta.slice_names_list),
            tuple(layout_meta.post_shape),
            str(layout_meta.dtype).replace("torch.", ""),
            int(layout_meta.sliding_window_size),
        )

    @classmethod
    def _classify_layout_compatibility(
        cls,
        receiver_layouts: List[LayoutMeta],
        source_layouts: List[LayoutMeta],
    ) -> str:
        """Phase 0 布局分类：``exact``、``replica`` 或 ``unsupported``。

        仅允许字节布局完全相同，或仅相同数据身份的副本数量不同。把多个 head
        shard 合并成一个 tensor（以及反向拆分）需要真正的 reshard planner，当前
        必须 fail closed，不能继续依赖 rank 下标和 nbytes 碰运气。
        """
        receiver = [cls._layout_transfer_signature(lm) for lm in receiver_layouts]
        source = [cls._layout_transfer_signature(lm) for lm in source_layouts]
        if not receiver or not source:
            return "unsupported"
        def _dedup_preserving_order(signatures):
            seen = set()
            result = []
            for signature in signatures:
                if signature not in seen:
                    seen.add(signature)
                    result.append(signature)
            return result

        receiver_unique = _dedup_preserving_order(receiver)
        source_unique = _dedup_preserving_order(source)
        if receiver_unique != source_unique:
            return "unsupported"
        if (len(receiver_unique) < len(receiver)
                or len(source_unique) < len(source)):
            return "replica"
        return "exact" if receiver == source else "unsupported"

    @classmethod
    def _representative_target_ranks(
        cls, receiver_layouts: List[LayoutMeta], combine: Tuple[str, ...],
    ) -> Set[int]:
        """为一个 sub-name 组合选择每种数据身份的首个目标副本下标。"""
        matching_layouts = []
        for lm in receiver_layouts:
            combinations = {
                tuple(str(v) for v in values)
                for values in get_cartesian_product(lm.sub_names_list)
            }
            if tuple(str(v) for v in combine) in combinations:
                matching_layouts.append(lm)
        selected: Set[int] = set()
        seen = set()
        for rank, lm in enumerate(matching_layouts):
            identity = cls._layout_transfer_signature(lm)
            if identity not in seen:
                seen.add(identity)
                selected.add(rank)
        return selected

    def _global_params_search_and_copy(
        self, page_ids: List[int], slot_ids: List[int], name: str,
        paged_memory_info, tensor_map: Dict[str, torch.Tensor],
        layout_ids: Optional[List[str]] = None,
        sub_names_list: Optional[List[List[str]]] = None,
        transfer_reason: TransferReason = TransferReason.DEMAND,
    ):
        diagnostics_started_ns = (
            time.perf_counter_ns()
            if transfer_diagnostics_enabled() else None
        )
        ret = self.global_params_meta_manager.get_page_providers(
            param_name=name, page_ids=page_ids, acquire_lock=True,
            layout_ids=layout_ids,
        )
        release_guard = threading.Lock()
        provider_lock_released = False
        launched_tasks_guard = threading.Lock()
        launched_tasks: List[_CFuture] = []
        prepared_reshard_runtimes: List[RemoteReshardRuntime] = []

        def release_provider_lock_once() -> None:
            nonlocal provider_lock_released
            with release_guard:
                if provider_lock_released:
                    return
                # Mark ownership consumed before the external call.  If Redis
                # reports an ambiguous error after applying DECR, retrying here
                # could underflow the provider refcount.  Its TTL is the
                # recovery boundary for a failed release RPC.
                provider_lock_released = True
                self.global_params_meta_manager.release_page_provider_lock(
                    param_name=name,
                    page_providers=ret,
                )

        def register_launched_task(task: _CFuture) -> None:
            with launched_tasks_guard:
                launched_tasks.append(task)

        def register_reshard_runtime(runtime: RemoteReshardRuntime) -> None:
            """Journal fixed staging as soon as it is reserved.

            Descriptor construction still has several fail-closed checks after
            staging is bound.  Keeping this journal outside the helper makes
            every preparation exception transactional, including errors that
            happen before an HTTP coroutine is handed to the event loop.
            """

            prepared_reshard_runtimes.append(runtime)

        def release_provider_lock_after_launched_tasks() -> None:
            """Release now, or defer until every eagerly launched RPC settles."""

            with launched_tasks_guard:
                snapshot = tuple(launched_tasks)

            def release_if_settled(_future=None) -> None:
                if all(task.done() for task in snapshot):
                    release_provider_lock_once()

            pending = [task for task in snapshot if not task.done()]
            if not pending:
                release_provider_lock_once()
                return
            # A preparation failure after the first eager launch cannot hand a
            # callback to SlotsManager.  Keep the provider pin until every
            # already-issued request reaches a terminal Future state; done
            # callbacks cover both success and exception without blocking the
            # allocator thread.
            for task in pending:
                task.add_done_callback(release_if_settled)
            release_if_settled()

        try:
            return self._prepare_global_params_search_and_copy(
                page_ids, slot_ids, name, paged_memory_info, tensor_map,
                layout_ids=layout_ids,
                sub_names_list=sub_names_list,
                transfer_reason=transfer_reason,
                page_providers=ret,
                release_provider_lock_once=release_provider_lock_once,
                register_launched_task=register_launched_task,
                register_reshard_runtime=register_reshard_runtime,
                release_provider_lock_after_launched_tasks=(
                    release_provider_lock_after_launched_tasks),
                diagnostics_started_ns=diagnostics_started_ns,
            )
        except BaseException:
            for runtime in prepared_reshard_runtimes:
                try:
                    runtime.abort_preparation(
                        "remote preparation failed after possible launch")
                except BaseException as cleanup_exc:
                    logger.error(
                        "[_global_params_search_and_copy] failed to clean "
                        f"remote staging page={runtime.page_id}: {cleanup_exc}"
                    )
            # No completion callback was handed to the caller, so preparation
            # still owns the provider lease.  All descriptor/layout validation
            # precedes eager task launch in the helper; release immediately on
            # those synchronous pre-launch failures.
            try:
                release_provider_lock_after_launched_tasks()
            except BaseException as release_exc:
                logger.error(
                    "[_global_params_search_and_copy] failed to release "
                    f"provider lock after preparation error: {release_exc}"
                )
            raise

    def _prepare_global_params_search_and_copy(
        self, page_ids: List[int], slot_ids: List[int], name: str,
        paged_memory_info, tensor_map: Dict[str, torch.Tensor],
        layout_ids: Optional[List[str]] = None,
        sub_names_list: Optional[List[List[str]]] = None,
        transfer_reason: TransferReason = TransferReason.DEMAND,
        *,
        page_providers: Dict[int, Optional[Dict[str, Any]]],
        release_provider_lock_once,
        register_launched_task,
        register_reshard_runtime,
        release_provider_lock_after_launched_tasks,
        diagnostics_started_ns: Optional[int] = None,
    ):
        # Remote cache fill publishes one complete immutable page in L1.  A
        # caller-side tensor-return filter must never narrow the RDMA payload:
        # doing so would advertise untouched fields as resident and a later
        # full-field hit would read stale bytes.  Always transfer the complete
        # PagedMemory schema; filtering remains a local return concern.
        sub_names_list = None
        requested_sub_combos = None
        ret = page_providers

        # Phase 0 builds only semantic topology.  Exact layouts keep the direct
        # final-L1 fast path.  TP degree/order differences are represented as a
        # logical reshard candidate; fixed GPU staging is reserved later, while
        # this already-admitted UPLOAD transaction owns the physical lane.
        layout_cache: Dict[str, Optional[List[LayoutMeta]]] = {}

        def _get_layout(lid: str) -> Optional[List[LayoutMeta]]:
            if lid not in layout_cache:
                layout_cache[lid] = self.global_params_meta_manager.get_layout(
                    param_name=name, layout_id=lid
                )
            return layout_cache[lid]

        receiver_layouts: List[LayoutMeta] = []
        for receiver_lid in layout_ids or []:
            receiver_def = _get_layout(receiver_lid)
            if receiver_def:
                receiver_layouts.extend(receiver_def)
        # One remote lookup commonly returns hundreds of pages with the same
        # provider layout/peer topology.  Endpoint/rank construction is schema
        # work, not page work: snapshot it once per distinct provider set.
        receiver_target_endpoints = target_layout_endpoints(receiver_layouts)
        source_schema_cache: Dict[
            Tuple[str, ...], Tuple[List[LayoutMeta], str]
        ] = {}
        source_endpoint_cache: Dict[Tuple[Tuple[str, str], ...], Any] = {}

        page_compatibility: Dict[int, str] = {}
        page_reshard_endpoint_specs: Dict[int, Tuple[Any, Any]] = {}
        for page_id, info in ret.items():
            if info is None:
                continue
            provider_entries = self._normalize_provider_to_lid_ip_list(info)
            source_lids = list(dict.fromkeys(lid for lid, _ in provider_entries))
            source_schema_key = tuple(source_lids)
            cached_schema = source_schema_cache.get(source_schema_key)
            if cached_schema is None:
                source_layouts: List[LayoutMeta] = []
                for source_lid in source_lids:
                    source_def = _get_layout(source_lid)
                    if source_def:
                        source_layouts.extend(source_def)
                compatibility = self._classify_layout_compatibility(
                    receiver_layouts, source_layouts
                )
                cached_schema = (source_layouts, compatibility)
                source_schema_cache[source_schema_key] = cached_schema
            else:
                source_layouts, compatibility = cached_schema
            if compatibility != "exact":
                endpoint_key = tuple(
                    (str(lid), str(peer))
                    for lid, peer in provider_entries
                )
                source_endpoints = source_endpoint_cache.get(endpoint_key)
                if source_endpoints is None:
                    source_endpoints = source_layout_endpoints(
                        provider_entries,
                        {
                            lid: tuple(_get_layout(lid) or ())
                            for lid in source_lids
                        },
                    )
                    source_endpoint_cache[endpoint_key] = source_endpoints
                if source_endpoints and receiver_target_endpoints:
                    compatibility = "reshard"
                    page_reshard_endpoint_specs[page_id] = (
                        source_endpoints, receiver_target_endpoints)
            page_compatibility[page_id] = compatibility
            if compatibility not in {"exact", "reshard"}:
                logger.warning(
                    "[_global_params_search_and_copy] remote layout is not an "
                    "exact or semantically reshardable match; "
                    f"treating page as miss: param={name} page={page_id} "
                    f"compatibility={compatibility} source_layouts={source_lids} "
                    f"receiver_layouts={layout_ids}"
                )

        # Keep INFO formatting bounded: provider descriptors can cover thousands
        # of pages.  Per-page details remain available at DEBUG level.
        if logger.isEnabledFor(_logging.DEBUG):
            matched_provider_count = sum(info is not None for info in ret.values())
            provider_peers = {
                ip_port
                for info in ret.values() if info is not None
                for _, ip_port in self._normalize_provider_to_lid_ip_list(info)
            }
            logger.debug(
                f"[DIAG-LOOKUP] param={name} requester=({self.ip}:{self.port}) "
                f"pages=({_summarize_seq(page_ids)}) matched={matched_provider_count} "
                f"peers={len(provider_peers)}"
            )
        page_id_to_slot_id_map = {pid: sid for pid, sid in zip(page_ids, slot_ids)}
        full_slice_key: Tuple = (PAGE_MEMORY_DEFAULT_KEY,)
        expected_layout_keys: Set[str] = set()
        ranks_by_sub_key: Dict[Tuple, int] = defaultdict(int)
        for layout in receiver_layouts:
            for combine in get_cartesian_product(layout.sub_names_list):
                sub_key = tuple(combine)
                rank = ranks_by_sub_key[sub_key]
                ranks_by_sub_key[sub_key] += 1
                expected_layout_keys.add(_encode_data_ptr_key(
                    (sub_key, full_slice_key, rank)))
        expected_transfer_keys: Dict[int, Set[str]] = {
            page_id: set(expected_layout_keys) for page_id in page_id_to_slot_id_map
        }
        for page_id, slot_id in page_id_to_slot_id_map.items():
            actual_keys: Set[str] = set()
            for (sub_key, tensor_slot, slice_key), tensor_list in tensor_map.items():
                if tensor_slot != slot_id:
                    continue
                if tuple(slice_key) != full_slice_key:
                    raise RuntimeError(
                        f"remote cache fill requires full-page tensors, got "
                        f"slice={slice_key!r} for page_id={page_id}"
                    )
                for rank, _tensor in enumerate(tensor_list):
                    actual_keys.add(_encode_data_ptr_key(
                        (tuple(sub_key), full_slice_key, rank)))
            if actual_keys != expected_layout_keys:
                logger.warning(
                    "[_global_params_search_and_copy] receiver tensor map does "
                    f"not cover its registered layout; page={page_id} "
                    f"layout_keys={len(expected_layout_keys)} "
                    f"tensor_keys={len(actual_keys)}"
                )
                # A group-layout cache race or an incomplete local
                # registration must fail closed.  Descriptor coverage against
                # the stale expected subset could otherwise pass and publish
                # untouched L1 fields as resident.
                page_compatibility[page_id] = "unsupported"

        page_reshard_runtimes: Dict[int, RemoteReshardRuntime] = {}
        page_sender_reshard_plans: Dict[int, Any] = {}
        staging_pool = getattr(self, "remote_staging_pool", None)
        staging_timeout = max(0.0, float(os.environ.get(
            "OMNI_FLOW_REMOTE_STAGING_TIMEOUT_S",
            str(getattr(self, "remote_staging_timeout_s", 0.0)),
        )))
        for page_id, endpoint_specs in page_reshard_endpoint_specs.items():
            if page_compatibility.get(page_id) != "reshard":
                continue
            try:
                source_endpoints, target_endpoints = endpoint_specs
                sender_plan = build_sender_reshard_requester_plan(
                    slot_id=page_id_to_slot_id_map[page_id],
                    source_endpoints=source_endpoints,
                    target_endpoints=target_endpoints,
                    receiver_tensor_map=tensor_map,
                )
                if sender_plan is not None:
                    page_sender_reshard_plans[page_id] = sender_plan
                    page_compatibility[page_id] = "sender_reshard"
                    expected_transfer_keys[page_id] = set(
                        sender_plan.request.target_wire_keys
                    )
                    continue
                if staging_pool is None:
                    raise RuntimeError(
                        "receiver permutation requires fixed staging"
                    )
                runtime = bind_remote_reshard_runtime(
                    page_id=page_id,
                    slot_id=page_id_to_slot_id_map[page_id],
                    source_endpoints=source_endpoints,
                    target_endpoints=target_endpoints,
                    receiver_tensor_map=tensor_map,
                    staging_pool=staging_pool,
                    timeout=_same_batch_staging_timeout(
                        staging_timeout,
                        batch_has_lease=bool(page_reshard_runtimes),
                    ),
                )
            except BaseException as exc:
                logger.warning(
                    "[_global_params_search_and_copy] semantic TP reshard "
                    f"planning failed page={page_id}: {exc}"
                )
                page_compatibility[page_id] = "unsupported"
                continue
            page_reshard_runtimes[page_id] = runtime
            register_reshard_runtime(runtime)
            expected_transfer_keys[page_id] = runtime.expected_wire_keys

        # 一遍遍历 ret：同时收集所有 lid、构建 send_request_data 和 page_id_to_ip_ports。
        # lid_to_layout 懒加载：首次见到某个 lid 时才查询 Redis，避免重复查询。
        lid_to_layout: Dict[str, Any] = {
            lid: value for lid, value in layout_cache.items() if value is not None
        }
        page_id_to_ip_ports = defaultdict(list)
        send_request_data = defaultdict(dict)

        for page_id, info in ret.items():
            mode = page_compatibility.get(page_id)
            if info is None or mode not in {
                    "exact", "reshard", "sender_reshard"}:
                continue
            assert page_id in page_id_to_slot_id_map
            slot_id = page_id_to_slot_id_map[page_id]

            if mode == "sender_reshard":
                sender_plan = page_sender_reshard_plans.get(page_id)
                if sender_plan is None:
                    continue
                peer = sender_plan.peer
                data_ptr = {
                    entry.wire_key: {
                        "data_ptr": entry.tensor.data_ptr(),
                        "nbytes": entry.tensor.nbytes,
                        "codec": entry.codec.to_wire(),
                        "sender_reshard_request_id": (
                            sender_plan.request.request_id
                        ),
                    }
                    for entry in sender_plan.destinations
                }
                self._merge_peer_page_descriptor(
                    send_request_data[peer], page_id, {
                        "sub_names_tuple": tuple(),
                        "sub_slice_tuple": full_slice_key,
                        "slot_id": slot_id,
                        "data_ptr": data_ptr,
                        "transfer_mode": "sender_reshard_v1",
                        "sender_reshard": sender_plan.request.to_wire(),
                        "sender_reshard_request_id": (
                            sender_plan.request.request_id
                        ),
                    },
                )
                if peer not in page_id_to_ip_ports[page_id]:
                    page_id_to_ip_ports[page_id].append(peer)
                continue

            if mode == "reshard":
                runtime = page_reshard_runtimes.get(page_id)
                if runtime is None:
                    continue
                entries_by_peer: Dict[
                    Tuple[str, int], List[Any]
                ] = defaultdict(list)
                for entry in runtime.wire_entries:
                    entries_by_peer[entry.peer].append(entry)
                for peer, entries in entries_by_peer.items():
                    data_ptr = {
                        entry.wire_key: {
                            "data_ptr": entry.address,
                            "nbytes": entry.nbytes,
                            # Physical provider lookup is explicitly metadata,
                            # never the logical wire identity.
                            "provider_key": _encode_data_ptr_key(
                                entry.provider_key),
                            "source_layout_id": entry.source_layout_id,
                            "logical_endpoint_id": entry.endpoint_id,
                            "sub_labels": list(entry.sub_labels),
                            "codec": dict(entry.codec),
                        }
                        for entry in entries
                    }
                    sub_rows = []
                    seen_rows = set()
                    for entry in entries:
                        row = tuple(entry.sub_labels)
                        if row not in seen_rows:
                            seen_rows.add(row)
                            sub_rows.append(row)
                    self._merge_peer_page_descriptor(
                        send_request_data[peer], page_id, {
                            "sub_names_tuple": tuple(sub_rows),
                            "sub_slice_tuple": full_slice_key,
                            "slot_id": slot_id,
                            "data_ptr": data_ptr,
                            "transfer_mode": "reshard_v1",
                        },
                    )
                    if peer not in page_id_to_ip_ports[page_id]:
                        page_id_to_ip_ports[page_id].append(peer)
                continue

            for lid, ip_port in self._normalize_provider_to_lid_ip_list(info):
                # 懒加载 layout 定义
                if lid not in lid_to_layout:
                    layout_def = _get_layout(lid)
                    if layout_def is None:
                        logger.warning(f"[_global_params_search_and_copy] layout def not found for lid={lid}, skipping")
                        continue
                    lid_to_layout[lid] = layout_def
                # layout_def 是 List[LayoutMeta]，每个 LayoutMeta 描述一个 sub_name 组的存储布局
                layout_def_list = lid_to_layout[lid]

                ip, port_str = ip_port.rsplit(":", 1)
                port = int(port_str)

                # 遍历 layout_def_list 中的每个 LayoutMeta，分别收集 data_ptr 信息
                # 重要：本地 ``tensor_map``（slots_manager.py:2433）是用
                # ``gen_page_memory_map(slice_names_list=None)`` 生成的，所以它的
                # key_slice 总是 ``(PAGE_MEMORY_DEFAULT_KEY,)``——即"整页"标记。
                # data_ptr 的 key 和 rpc 顶层的 ``sub_slice_tuple`` 都必须用同一个
                # 标记，receiver 端 ``search_for_transfer`` 也用 None 走整页路径才能
                # 在两端 key 上对齐。LayoutMeta 自身的 ``slice_names_list``（如
                # kv_cache 的 ``[['0']]``）只描述层维度，不参与 cross-host transfer
                # 的 slice key —— 之前用 ``_slice_tuple_for_transfer`` 把它做成
                # 2 层 tuple ``(('0',),)``，与 tensor_map 的 1 层 ``('__OMNI_FLOW_FULL__',)``
                # 不匹配，sender 端 ``tensor_map.get`` 永远 miss → data_ptr 空字典 →
                # receiver 端 batch_copy 断言 ``available=[]`` 后整个 P/D 链路死掉。
                _full_slice_key = full_slice_key
                data_ptr = {}
                for lm in layout_def_list:
                    for combine in get_cartesian_product(list(lm.sub_names_list)):
                        combine = tuple(combine)
                        if (requested_sub_combos is not None
                                and combine not in requested_sub_combos):
                            continue
                        # tensor_map 来自 PagedMemory.gen_page_memory_map，value 是
                        # ``List[torch.Tensor]``。TP=1 时 list=[t0];TP>=2 时
                        # ``paged_memory_list`` 每张卡各注册一个 PagedMemory,list=[t0,t1,...],
                        # 顺序 = paged_memory_list 下标 = TP rank(_data_identity 分组的 TP 语义)。
                        # sender 必须把每张 TP 卡的 data_ptr 都独立编码,receiver 才能
                        # 按 rank 精确对齐拷贝;否则只发 first,余下 rank 的 KV head 分片丢失,
                        # decode 侧生成会退化(观察到 "the\nthe\n" 循环)。
                        # wire format:key 从 2 元组 ``(combine, slice_key)`` 扩为 3 元组
                        # ``(combine, slice_key, rank)``,JSON 兼容(json.loads 会得 list-of-int,
                        # receiver 端 _decode_data_ptr_key 会归一化回 tuple)。
                        tensor_list = tensor_map.get((combine, slot_id, _full_slice_key))
                        if not tensor_list:
                            continue
                        representative_ranks = None
                        if page_compatibility.get(page_id) == "replica":
                            representative_ranks = self._representative_target_ranks(
                                receiver_layouts, combine
                            )
                        for rank, t in enumerate(tensor_list):
                            if (representative_ranks is not None
                                    and rank not in representative_ranks):
                                continue
                            key = _encode_data_ptr_key(
                                (tuple(combine), _full_slice_key, rank)
                            )
                            # data_ptr 字典需要跨进程通过 JSON 序列化发送,JSON 不允许
                            # tuple 作为 key —— 编码为 JSON 字符串,receiver 解码后
                            # 恢复成 tuple 再去 local_tensor_map 里 lookup。
                            data_ptr[key] = {
                                "data_ptr": t.data_ptr(),
                                "nbytes":   t.nbytes,
                                "source_layout_id": str(lid),
                            }

                # sub_names_tuple / sub_slice_tuple 字段需要覆盖 data_ptr 字典所有 key
                # 涉及的 sub_names —— receiver 用它去 PagedMemory.gen_page_memory_map
                # 构造本地 tensor_map，必须包含全部 sub_names 才能 lookup data_ptr 里
                # 的每个 key。union 所有 LayoutMeta 的 sub_names_list 行。
                # sub_slice_tuple 强制用 (PAGE_MEMORY_DEFAULT_KEY,)，与上面 data_ptr
                # 内单 key 用的 slice 一致；receiver 端 search_for_transfer 也用 None
                # 整页路径，两侧才能严格对齐。
                if not layout_def_list:
                    logger.warning(f"[_global_params_search_and_copy] layout_def_list empty for lid={lid}, skipping")
                    continue
                _all_sub_rows = []
                _seen_sub_rows = set()
                for lm in layout_def_list:
                    for row in lm.sub_names_list:
                        row_t = tuple(row)
                        if row_t not in _seen_sub_rows:
                            _seen_sub_rows.add(row_t)
                            _all_sub_rows.append(row_t)
                sub_names_tuple = (
                    tuple(tuple(row) for row in sub_names_list)
                    if sub_names_list is not None else tuple(_all_sub_rows)
                )
                sub_slice_tuple = _full_slice_key
                if not data_ptr:
                    logger.warning(
                        f"[_global_params_search_and_copy] no requested tensors "
                        f"page={page_id} provider={ip_port} sub_names_list={sub_names_list}"
                    )
                    continue

                self._merge_peer_page_descriptor(
                    send_request_data[(ip, port)], page_id, {
                        "sub_names_tuple": sub_names_tuple,
                        "sub_slice_tuple": sub_slice_tuple,
                        "slot_id": slot_id,
                        "data_ptr": dict(data_ptr),
                    },
                )
                if (ip, port) not in page_id_to_ip_ports[page_id]:
                    page_id_to_ip_ports[page_id].append((ip, port))

        # A page may be assembled from more than one provider, but admission is
        # all-or-nothing: the union of every peer descriptor must cover exactly
        # the receiver's complete tensor map.  Without this gate an empty or
        # partial descriptor can receive a successful RPC response and the
        # caller would publish untouched destination bytes as a full page.
        for page_id in list(page_id_to_ip_ports):
            covered: Set[str] = set()
            for peer_data in send_request_data.values():
                page_info = peer_data.get(page_id)
                if page_info is not None:
                    covered.update(page_info.get("data_ptr", {}))
            expected = expected_transfer_keys.get(page_id, set())
            if expected and covered == expected:
                continue
            logger.warning(
                "[_global_params_search_and_copy] incomplete remote page "
                f"descriptor; treating as miss: param={name} page={page_id} "
                f"expected={len(expected)} covered={len(covered)}"
            )
            page_id_to_ip_ports.pop(page_id, None)
            for peer, peer_data in list(send_request_data.items()):
                peer_data.pop(page_id, None)
                if not peer_data:
                    send_request_data.pop(peer, None)
            runtime = page_reshard_runtimes.pop(page_id, None)
            if runtime is not None:
                runtime.rollback_before_rdma()

        # Descriptor coverage is complete and all work is still pre-launch.
        # Staging becomes RDMA_INFLIGHT only after the corresponding peer
        # coroutine has actually been handed to the HTTP event loop below.
        for page_id, runtime in list(page_reshard_runtimes.items()):
            if page_id not in page_id_to_ip_ports:
                runtime.rollback_before_rdma()
                page_reshard_runtimes.pop(page_id, None)

        tasks = []
        task_peers = []  # 与 tasks 一一对应，用于失败时区分是哪个 peer
        request_diagnostics: Dict[
            Tuple[str, int], TransferBatchDiagnostics
        ] = {}
        # kvbm transfer/context.rs 模式：先 issue 再 poll 完成。send_request 是
        # async def，仅创建 coroutine 并不发包；若等到 callback 里才 gather，所有
        # 跨机 RDMA/HTTP 都被推迟到那一刻才起飞。这里用 run_coroutine_threadsafe
        # 立即把每个 peer 的请求调度到 http_server 事件循环——请求即刻在途，与
        # 其余 descriptor 构建、以及 get_fn 返回到 callback 之间的 caller 处理重叠。
        _eager_loop = getattr(self.http_server, "loop", None)
        _eager = _eager_loop is not None and _eager_loop.is_running()

        async def _two_phase_remote_copy(
            ip, port, descriptor,
            diagnostic: Optional[TransferBatchDiagnostics] = None,
        ):
            """Queue page-only intent, then attach addresses after admission."""

            # In the fallback path the coroutine can remain queued until the
            # completion callback runs.  Mark staging in-flight only when the
            # coroutine is actually entered, never merely because a coroutine
            # object was created.
            for page_id in descriptor:
                runtime = page_reshard_runtimes.get(page_id)
                if runtime is not None:
                    runtime.mark_rdma_started()
            total_timeout = max(0.0, float(os.environ.get(
                "OMNI_FLOW_REMOTE_COPY_TIMEOUT_S",
                str(getattr(self, "remote_copy_timeout_s", 30.0)),
            )))
            deadline = time.monotonic() + total_timeout
            page_search_info = {}
            for page_id, info in descriptor.items():
                if info.get("transfer_mode") == "sender_reshard_v1":
                    sender_request = SenderReshardRequestV1.from_wire(
                        info["sender_reshard"]
                    )
                    page_search_info[page_id] = {
                        "sub_names_tuple": info["sub_names_tuple"],
                        "sub_slice_tuple": info["sub_slice_tuple"],
                        "data_keys": [
                            _encode_data_ptr_key(key)
                            for key in sender_request.source_provider_keys
                        ],
                        "source_layout_ids": list(
                            sender_request.source_layout_ids
                        ),
                        # Phase one binds the strict/versioned placement and
                        # semantic transform topology to the admission token.
                        "sender_reshard": sender_request.to_wire(),
                    }
                else:
                    page_search_info[page_id] = {
                        "sub_names_tuple": info["sub_names_tuple"],
                        "sub_slice_tuple": info["sub_slice_tuple"],
                        # Reshard wire identity is semantic. Provider rank is
                        # a physical lookup hint, not logical identity.
                        "data_keys": [
                            tensor_info.get("provider_key", wire_key)
                            for wire_key, tensor_info
                            in info["data_ptr"].items()
                        ],
                        "source_layout_ids": sorted({
                            str(tensor_info["source_layout_id"])
                            for tensor_info in info["data_ptr"].values()
                        }),
                    }
            prepare_params = {
                "name": name,
                "page_search_info": page_search_info,
                "ip": self.ip,
                "port": self.port,
                "timeout_s": total_timeout,
                "transfer_reason": (
                    transfer_reason.value
                    if isinstance(transfer_reason, TransferReason)
                    else str(transfer_reason)
                ),
            }
            if diagnostic is not None:
                prepare_params["transfer_diagnostics"] = diagnostic.to_wire()
                diagnostic.begin_stage("admission_rpc")
            try:
                prepare_response = await self.http_server.send_request(
                    host=ip,
                    port=port,
                    path="/request",
                    json_data={
                        "method": "prepare_batch_copy",
                        "role_name": self.role_name,
                        "instance_id": f"{self.ip}:{self.port}",
                        "params": prepare_params,
                    },
                    http_timeout=max(0.001, total_timeout),
                    return_error=True,
                )
            finally:
                if diagnostic is not None:
                    diagnostic.finish_stage("admission_rpc")
            try:
                prepare_payload = prepare_response["result"]
                if prepare_payload.get("success") is not True:
                    return prepare_response
                prepare_result = prepare_payload["result"]
                admission_token = prepare_result.get("admission_token")
                provider_diagnostics = prepare_result.get(
                    "transfer_diagnostics", {})
                if diagnostic is not None and isinstance(
                        provider_diagnostics, dict):
                    diagnostic.set_duration_ms(
                        "admission_queue",
                        provider_diagnostics.get("admission_queue_ms"),
                    )
                    diagnostic.set_duration_ms(
                        "prepare", provider_diagnostics.get("prepare_ms"))
            except (KeyError, TypeError, AttributeError):
                return prepare_response
            if not admission_token:
                # A definite pre-admission miss uses the ordinary completion
                # envelope and is classified by the existing callback parser.
                return prepare_response
            remaining = max(0.001, deadline - time.monotonic())
            if diagnostic is not None:
                diagnostic.begin_stage("remote_rpc")
            try:
                return await self.http_server.send_request(
                    host=ip,
                    port=port,
                    path="/request",
                    json_data={
                        "method": "batch_copy",
                        "role_name": self.role_name,
                        "instance_id": f"{self.ip}:{self.port}",
                        "params": {
                            "name": name,
                            "page_info_map": descriptor,
                            "ip": self.ip,
                            "port": self.port,
                            "te_session_id": self.transfer_engine.get_session_id(),
                            "admission_token": admission_token,
                        },
                    },
                    http_timeout=remaining,
                    return_error=True,
                )
            finally:
                if diagnostic is not None:
                    diagnostic.finish_stage("remote_rpc")

        try:
            for (ip, port), v in send_request_data.items():
                diagnostic = None
                if diagnostics_started_ns is not None:
                    pages, components, nbytes, placement = (
                        _remote_descriptor_summary(v))
                    diagnostic = TransferBatchDiagnostics(
                        side="requester",
                        param_name=name,
                        peer=f"{ip}:{port}",
                        pages=pages,
                        nbytes=nbytes,
                        components=components,
                        placement=placement,
                        started_ns=diagnostics_started_ns,
                    )
                    diagnostic.add_duration_ns(
                        "planner",
                        max(0, time.perf_counter_ns() - diagnostics_started_ns),
                    )
                    request_diagnostics[(ip, port)] = diagnostic
                if logger.isEnabledFor(_logging.DEBUG):
                    descriptor_count = sum(
                        len(info["data_ptr"]) for info in v.values())
                    descriptor_bytes = sum(
                        int(tensor["nbytes"])
                        for info in v.values()
                        for tensor in info["data_ptr"].values()
                    )
                    logger.debug(
                        f"rpc_call_map peer={ip}:{port} pages={len(v)} "
                        f"descriptors={descriptor_count} bytes={descriptor_bytes}"
                    )
                coro = _two_phase_remote_copy(ip, port, v, diagnostic)
                if _eager:
                    # concurrent.futures.Future——请求已在事件循环里跑起来。
                    try:
                        task = asyncio.run_coroutine_threadsafe(
                            coro, _eager_loop)
                    except BaseException:
                        close = getattr(coro, "close", None)
                        if close is not None:
                            close()
                        raise
                    register_launched_task(task)
                else:
                    task = coro
                tasks.append(task)
                task_peers.append((ip, port))
        except BaseException:
            for diagnostic in request_diagnostics.values():
                diagnostic.emit_once(logger, status="scheduling_error")
            for runtime in page_reshard_runtimes.values():
                runtime.abort_preparation(
                    "remote request scheduling failed after possible launch")
            raise

        # BUG-32 FIX: page_id_to_ip_ports.keys() 要在 callback 内根据实际
        # 拉取结果裁剪。由于 meta_server_get_fn 必须先返回 match_page_ids，
        # callback 后置运行，我们让 match_page_ids 变成可变 list，callback
        # 内把失败的 page_id 通过引用改成 None——调用方处理 None 跳过。
        match_page_ids_mut = [pid for pid in page_id_to_ip_ports.keys()]
        original_match_page_ids = list(match_page_ids_mut)
        # ip_ports → 它关联的 page_ids 的索引列表（方便失败时批量置 None）
        peer_to_pid_indices: Dict[Tuple[str, int], List[int]] = defaultdict(list)
        for idx, pid in enumerate(match_page_ids_mut):
            for ipp in page_id_to_ip_ports[pid]:
                peer_to_pid_indices[ipp].append(idx)

        def _complete_remote_tasks_impl(stream):
            # 两种 task 形态：
            #  - eager 路径：tasks 是已在事件循环里在途的 concurrent.futures.Future，
            #    这里只需 poll 它们完成（请求早在 get_fn 返回时就起飞了）。
            #  - fallback 路径：tasks 是未调度的 coroutine，需在此 gather。
            if tasks and isinstance(tasks[0], _CFuture):
                results = []
                for fut in tasks:
                    try:
                        # 单个 future 已带 30s http_timeout；这里给足余量兜底，
                        # 真正的超时语义由 send_request 内部控制。
                        results.append(fut.result(timeout=60.0))
                    except Exception as exc:
                        results.append(exc)
            else:
                async def _gather_tasks():
                    # BUG-32 FIX: return_exceptions=True —— 任意一个 peer 连不上
                    # 都不让 gather 抛，这样 Redis 里残留的"已死旧进程"注册只是
                    # 退化为 L1 MISS 触发本地 evict+new_slot，不阻断本次 alloc。
                    return await asyncio.gather(*tasks, return_exceptions=True)

                loop = self.http_server.loop
                if loop is not None and loop.is_running():
                    future = asyncio.run_coroutine_threadsafe(_gather_tasks(), loop)
                    results = future.result()  # block until all HTTP requests finish
                else:
                    # Fallback: if the HttpServer loop isn't available, create a
                    # temporary loop.  This path should never be hit in production.
                    logger.warning(
                        "[_global_params_search_and_copy] HttpServer event loop not running; "
                        "falling back to asyncio.run()"
                    )
                    results = asyncio.run(_gather_tasks())

            # Only the protocol's exact success envelope proves that the
            # advertised destination bytes are complete.  Any malformed or
            # otherwise unexpected response is an unknown completion: the
            # peer may still have written some bytes, so SlotsManager must
            # retain the destination loading lease as a quarantine.
            if results is not None:
                for peer, res in zip(task_peers, results):
                    diagnostic = request_diagnostics.get(peer)
                    peer_pid_indices = peer_to_pid_indices.get(peer, [])
                    peer_page_ids = {
                        original_match_page_ids[pid_idx]
                        for pid_idx in peer_pid_indices
                    }
                    completion = "unknown"
                    retryable_missing: Set[int] = set()
                    failure_reason = None
                    if isinstance(res, Exception):
                        failure_reason = (
                            f"{type(res).__name__}: {res}"
                        )
                    elif not isinstance(res, dict):
                        failure_reason = (
                            f"invalid outer response type {type(res).__name__}"
                        )
                    elif res.get("error"):
                        failure_reason = f"transport error: {res.get('error')}"
                    elif "result" not in res:
                        failure_reason = "outer response is missing result"
                    else:
                        transport_result = res["result"]
                        if not isinstance(transport_result, dict):
                            failure_reason = (
                                "invalid MemoryManager response type "
                                f"{type(transport_result).__name__}"
                            )
                        elif transport_result.get("success") is not True:
                            failure_reason = (
                                "MemoryManager response did not confirm success: "
                                f"{transport_result.get('error')}"
                            )
                        elif "result" not in transport_result:
                            failure_reason = (
                                "MemoryManager success response is missing result"
                            )
                        else:
                            response_payload = transport_result["result"]
                            if (type(response_payload) is int
                                    and response_payload == 0):
                                completion = "success"
                            elif (isinstance(response_payload, dict)
                                  and "retryable_missing_page_ids"
                                  in response_payload):
                                raw_missing = response_payload[
                                    "retryable_missing_page_ids"]
                                if not isinstance(raw_missing, list):
                                    failure_reason = (
                                        "retryable_missing_page_ids must be a list"
                                    )
                                else:
                                    try:
                                        retryable_missing = {
                                            int(page_id)
                                            for page_id in raw_missing
                                        }
                                    except (TypeError, ValueError):
                                        failure_reason = (
                                            "retryable_missing_page_ids contains "
                                            "a non-integer page id"
                                        )
                                    else:
                                        if (not retryable_missing
                                                or not retryable_missing.issubset(
                                                    peer_page_ids)):
                                            failure_reason = (
                                                "retryable missing set is empty or "
                                                "does not belong to this peer request"
                                            )
                                        else:
                                            completion = "known_miss"
                            else:
                                failure_reason = (
                                    "unexpected successful response payload: "
                                    f"{response_payload!r}"
                                )

                    if completion == "unknown":
                        if diagnostic is not None:
                            diagnostic.set_status("completion_unknown")
                        logger.warning(
                            f"[_global_params_search_and_copy] batch_copy to "
                            f"peer={peer} has unknown completion "
                            f"({failure_reason}); quarantining destination pages"
                        )
                        callback._omni_flow_unknown_page_ids.update(
                            original_match_page_ids[pid_idx]
                            for pid_idx in peer_pid_indices
                        )
                        self._mark_peer_pages_missed(
                            match_page_ids_mut, peer_pid_indices
                        )
                    elif completion == "known_miss":
                        if diagnostic is not None:
                            diagnostic.set_status("known_miss")
                        logger.warning(
                            f"[_global_params_search_and_copy] peer={peer} evicted "
                            f"pages={sorted(retryable_missing)} before transfer; "
                            "treating them as definite misses"
                        )
                        for pid_idx in peer_pid_indices:
                            page_id = original_match_page_ids[pid_idx]
                            if page_id in retryable_missing:
                                callback._omni_flow_known_failed_page_ids.add(
                                    page_id)
                                match_page_ids_mut[pid_idx] = None
                            else:
                                # A known-miss envelope does not prove that
                                # any unlisted page was transferred.  Fail
                                # closed for those pages instead of publishing
                                # potentially untouched destination bytes.
                                callback._omni_flow_unknown_page_ids.add(page_id)
                                match_page_ids_mut[pid_idx] = None
                    elif diagnostic is not None:
                        diagnostic.set_status("success")

            # TP mismatch uses a fixed staging lease.  Only after every peer
            # has a proven completion do we run receiver-side semantic
            # gather/scatter and its CUDA fence.  The final L1 slot is still
            # protected by SlotsManager's loading lease until this callback
            # returns and commit_uploaded_slots revalidates the schema epoch.
            page_index = {
                page_id: index
                for index, page_id in enumerate(original_match_page_ids)
            }
            ready_permutations = []
            pending_permutations = []
            permutation_diagnostics = {}
            permute_started_ns = None
            for page_id, runtime in page_reshard_runtimes.items():
                index = page_index.get(page_id)
                if index is None:
                    runtime.finish_known_miss()
                    continue
                if page_id in callback._omni_flow_unknown_page_ids:
                    runtime.quarantine_unknown_rdma(
                        "remote peer completion is unknown")
                    continue
                if match_page_ids_mut[index] is None:
                    runtime.finish_known_miss()
                    continue
                peer_diagnostics = [
                    request_diagnostics[peer]
                    for peer in page_id_to_ip_ports.get(page_id, ())
                    if peer in request_diagnostics
                ]
                if permute_started_ns is None and peer_diagnostics:
                    permute_started_ns = time.perf_counter_ns()
                pending_permutations.append((
                    page_id, index, runtime, peer_diagnostics
                ))
                permutation_diagnostics.update({
                    id(diagnostic): diagnostic
                    for diagnostic in peer_diagnostics
                })

            if pending_permutations:
                try:
                    batch_devices = launch_receiver_permute_batch(tuple(
                        runtime
                        for _page_id, _index, runtime, _diagnostics
                        in pending_permutations
                    ))
                    ready_permutations = [
                        (page_id, index, runtime, batch_devices)
                        for page_id, index, runtime, _diagnostics
                        in pending_permutations
                    ]
                except BaseException as exc:
                    logger.warning(
                        "[_global_params_search_and_copy] receiver TP "
                        f"batched permutation failed pages="
                        f"{_summarize_seq([item[0] for item in pending_permutations])}: "
                        f"{exc}"
                    )
                    for page_id, index, _runtime, peer_diagnostics in (
                            pending_permutations):
                        if isinstance(exc, ReshardBatchPreparationError):
                            _runtime.finish_known_miss()
                        callback._omni_flow_unknown_page_ids.add(page_id)
                        match_page_ids_mut[index] = None
                        for diagnostic in peer_diagnostics:
                            diagnostic.set_status("receiver_permute_error")

            # All pages in one remote upload batch use immutable destination
            # leases. Enqueue their gather/scatter work first, then fence each
            # participating device once. The former per-page device-wide fence
            # made TP2->two-TP1 preload 14-16x slower and filled the bounded
            # preload queue under the normal mixed C16 release workload.
            fence_error = None
            try:
                devices = sorted({
                    device
                    for _page_id, _index, _runtime, runtime_devices
                    in ready_permutations
                    for device in runtime_devices
                }, key=str)
                for device in devices:
                    torch.cuda.synchronize(device)
            except BaseException as exc:
                fence_error = exc

            for page_id, index, runtime, _devices in ready_permutations:
                try:
                    if fence_error is not None:
                        runtime.quarantine_permute(
                            "remote TP permutation batch device fence failed")
                        raise fence_error
                    runtime.complete_permute_after_fence()
                except BaseException as exc:
                    logger.warning(
                        "[_global_params_search_and_copy] receiver TP "
                        f"permutation completion failed page={page_id}: {exc}"
                    )
                    callback._omni_flow_unknown_page_ids.add(page_id)
                    match_page_ids_mut[index] = None
                    for diagnostic in permutation_diagnostics.values():
                        diagnostic.set_status("receiver_permute_error")

            if permute_started_ns is not None:
                duration_ns = max(
                    0, time.perf_counter_ns() - permute_started_ns)
                for diagnostic in permutation_diagnostics.values():
                    diagnostic.add_duration_ns(
                        "receiver_permute", duration_ns)

        def _complete_remote_tasks(stream):
            try:
                return _complete_remote_tasks_impl(stream)
            except BaseException:
                for diagnostic in request_diagnostics.values():
                    diagnostic.set_status("callback_error")
                # A callback failure is still an ownership boundary.  A
                # coroutine which never started owns no external write and can
                # return its fixed chunks; once entered, completion is unknown
                # and its staging address must not be reused.
                for task in tasks:
                    if isinstance(task, _CFuture):
                        continue
                    close = getattr(task, "close", None)
                    if close is not None:
                        try:
                            close()
                        except BaseException:
                            pass
                for runtime in page_reshard_runtimes.values():
                    runtime.abort_preparation(
                        "remote completion callback failed")
                raise
            finally:
                for diagnostic in request_diagnostics.values():
                    diagnostic.emit_once(logger)

        callback_guard = threading.Lock()
        callback_completed = False

        def callback(stream):
            nonlocal callback_completed
            with callback_guard:
                if callback_completed:
                    return
                try:
                    _complete_remote_tasks(stream)
                finally:
                    # Completion (including result-classification failure) is
                    # the provider-lease ownership handoff boundary.  Mark the
                    # callback consumed before release so repeated/concurrent
                    # invocations cannot await a coroutine twice or DECR the
                    # provider lock twice.
                    callback_completed = True
                    release_provider_lock_after_launched_tasks()

        # Mutable completion classification consumed by SlotsManager after the
        # callback returns.  Unknown means a timed-out/failed peer may still
        # write into the advertised destination and therefore requires a
        # retained loading lease (quarantine), not allocator rollback.
        callback._omni_flow_unknown_page_ids = set()
        callback._omni_flow_known_failed_page_ids = set()

        return match_page_ids_mut, callback

    @staticmethod
    def _remote_search_info_from_page_info(
        page_info_map: Dict[str, Any],
    ) -> Dict[int, Dict[str, Any]]:
        """Strip destination addresses from a remote-copy descriptor."""

        search_info: Dict[int, Dict[str, Any]] = {}
        for page_id_raw, page_info in page_info_map.items():
            page_id = int(page_id_raw)
            if page_info.get("transfer_mode") == "sender_reshard_v1":
                request = SenderReshardRequestV1.from_wire(
                    page_info["sender_reshard"]
                )
                search_info[page_id] = {
                    "sub_names_tuple": page_info["sub_names_tuple"],
                    "sub_slice_tuple": page_info["sub_slice_tuple"],
                    "data_keys": list(request.source_provider_keys),
                    "source_layout_ids": list(request.source_layout_ids),
                    "sender_reshard": request.to_wire(),
                }
                continue
            search_info[page_id] = {
                "sub_names_tuple": page_info["sub_names_tuple"],
                "sub_slice_tuple": page_info["sub_slice_tuple"],
                "data_keys": [
                    _decode_data_ptr_key(key)
                    for key in page_info["data_ptr"]
                ],
                "source_layout_ids": sorted({
                    str(tensor_info["source_layout_id"])
                    for tensor_info in page_info["data_ptr"].values()
                    if tensor_info.get("source_layout_id") is not None
                }),
            }
        return search_info

    def prepare_batch_copy(
        self,
        role_name,
        instance_id,
        name,
        ip,
        port,
        page_search_info: Dict[str, Any],
        timeout_s: Optional[float] = None,
        transfer_reason: TransferReason = TransferReason.DEMAND,
        transfer_diagnostics: Optional[Dict[str, Any]] = None,
    ):
        """Admit a logical REMOTE_COPY_TO intent without target pointers.

        The returned token proves that the remote lane is running and the
        provider source page has been resolved/pinned.  Queue entries contain
        only ``name`` plus page/schema keys; requester slots and raw addresses
        are attached by :meth:`batch_copy` in phase two.
        """

        with self.local_paged_mem_pool_lock:
            slots_manager = self.local_paged_mem_pool_dict.get(name)
        if slots_manager is None:
            raise RuntimeError(
                f"prepare_batch_copy: {name} is not registered locally"
            )
        search_info = {
            int(page_id): dict(info)
            for page_id, info in page_search_info.items()
        }
        for info in search_info.values():
            info["data_keys"] = [
                _decode_data_ptr_key(key)
                if isinstance(key, str) else key
                for key in info.get("data_keys", ())
            ]
        sender_request_ids = []
        for page_id, info in search_info.items():
            sender_wire = info.get("sender_reshard")
            if sender_wire is None:
                continue
            sender_request = SenderReshardRequestV1.from_wire(sender_wire)
            expected_peer = f"{self.ip}:{int(self.port)}"
            if sender_request.selected_source_peer != expected_peer:
                raise RuntimeError(
                    "sender placement peer mismatch: "
                    f"request={sender_request.selected_source_peer}, "
                    f"provider={expected_peer}"
                )
            if set(info["data_keys"]) != set(
                    sender_request.source_provider_keys):
                raise RuntimeError(
                    f"sender phase-one source keys mismatch page={page_id}"
                )
            if set(info.get("source_layout_ids", ())) != set(
                    sender_request.source_layout_ids):
                raise RuntimeError(
                    f"sender phase-one layout ids mismatch page={page_id}"
                )
            info["sender_reshard"] = sender_request.to_wire()
            sender_request_ids.append(sender_request.request_id)
        if sender_request_ids and getattr(self, "remote_staging_pool", None) is None:
            # Phase one contains no requester address, therefore this is a
            # definite pre-DMA rejection and the requester may safely use its
            # ordinary local-miss fallback.
            return {"retryable_missing_page_ids": sorted(search_info)}
        configured_timeout = (
            float(os.environ.get(
                "OMNI_FLOW_REMOTE_COPY_TIMEOUT_S",
                str(getattr(self, "remote_copy_timeout_s", 30.0)),
            ))
            if timeout_s is None else float(timeout_s)
        )
        timeout_s = max(0.0, configured_timeout)
        requester = f"{ip}:{int(port)}"
        diagnostic = TransferBatchDiagnostics.from_wire(
            transfer_diagnostics,
            side="provider",
            param_name=name,
            peer=requester,
            pages=len(search_info),
        )
        if diagnostic is None:
            diagnostic = TransferBatchDiagnostics.maybe_create(
                side="provider",
                param_name=name,
                peer=requester,
                pages=len(search_info),
                nbytes=0,
                components=sum(
                    len(info.get("data_keys", ()))
                    for info in search_info.values()
                ),
                placement=(
                    "sender_permute"
                    if sender_request_ids else "unknown"
                ),
            )
        try:
            reason = (
                transfer_reason
                if isinstance(transfer_reason, TransferReason)
                else TransferReason(transfer_reason)
            )
        except (TypeError, ValueError):
            reason = TransferReason.DEMAND
        admission = RemoteCopyAdmission(
            name=name,
            requester=requester,
            search_info=search_info,
            deadline=time.monotonic() + timeout_s,
        )
        registry = getattr(self, "_remote_copy_admissions", None)
        if registry is None:
            registry = self._remote_copy_admissions = (
                RemoteCopyAdmissionRegistry())
        registry.add(admission)

        def execute_remote_copy_to(context=None):
            source_known_safe = True
            try:
                if context is not None:
                    context.transition(TransferState.PLANNING)
                if diagnostic is not None:
                    diagnostic.begin_stage("prepare")
                tensor_map, level_slots, source_task_id = (
                    slots_manager.search_for_transfer(search_info)
                )
                if diagnostic is not None:
                    diagnostic.finish_stage("prepare")
                admission.publish_source(
                    tensor_map, level_slots, source_task_id)
                if context is not None:
                    context.transition(TransferState.RESERVED)
                if diagnostic is not None:
                    diagnostic.begin_stage("descriptor_wait")
                if not admission.descriptor_ready.wait(
                        timeout=admission.remaining()):
                    if diagnostic is not None:
                        diagnostic.finish_stage("descriptor_wait")
                        diagnostic.set_status("descriptor_timeout")
                    return {
                        "retryable_missing_page_ids": list(admission.page_ids)
                    }
                if diagnostic is not None:
                    diagnostic.finish_stage("descriptor_wait")
                descriptor = admission.descriptor
                if descriptor is None:
                    raise RuntimeError(
                        "remote copy admission signaled without a descriptor"
                    )
                result = GlobalParamsPoolMixin._execute_admitted_batch_copy(
                    self, admission, descriptor, context=context)
                source_known_safe = not admission.source_completion_unknown
                if diagnostic is not None:
                    diagnostic.set_status(
                        "success"
                        if type(result) is int and result == 0
                        else "known_miss"
                        if isinstance(result, dict) and
                        "retryable_missing_page_ids" in result
                        else "backend_error"
                    )
                return result
            except BaseException:
                if diagnostic is not None:
                    diagnostic.set_status("exception")
                raise
            finally:
                if diagnostic is not None:
                    # Close any active stage on an exceptional/early-return
                    # path before producing the one provider-side record.
                    for stage in (
                        "prepare", "descriptor_wait", "sender_permute",
                        "rdma", "fence",
                    ):
                        diagnostic.finish_stage(stage)
                if (admission.source_level_slots is not None
                        and admission.source_task_id is not None
                        and source_known_safe
                        and not admission.source_completion_unknown):
                    slots_manager.free_for_transfer(
                        admission.source_level_slots,
                        task_id=admission.source_task_id,
                    )
                admission.finished.set()
                registry.discard(admission.token)
                if diagnostic is not None:
                    diagnostic.emit_once(logger)

        scheduler = getattr(slots_manager, "_transfer_scheduler", None)
        if scheduler is None:
            registry.discard(admission.token)
            raise RuntimeError(
                "prepare_batch_copy requires an initialized transfer scheduler"
            )
        task = TransferTask(
            key=TransferKey(
                page_id=admission.page_ids,
                src_tier="l1",
                dst_tier="remote",
                # One bounded provider/NIC lane per parameter pool.  A lane
                # per requester creates an unbounded number of workers and
                # defeats fixed-wave batching and staging backpressure.
                resource_lane=f"{name}:remote",
                namespace="global-params",
                name=name,
            ),
            kind=TransferKind.REMOTE_COPY_TO,
            reason=reason,
            execute=execute_remote_copy_to,
            deadline=admission.deadline,
            deduplicate=False,
            metadata={
                # Logical-only metadata: never add slot ids or data pointers.
                "page_ids": admission.page_ids,
                "requester": requester,
                **({
                    "sender_reshard_request_ids": tuple(sender_request_ids)
                } if sender_request_ids else {}),
                **({
                    # Process-local observer only; never serialized and never
                    # contains a slot, tensor, or raw address.
                    TRANSFER_DIAGNOSTICS_TASK_KEY: diagnostic,
                } if diagnostic is not None else {}),
            },
        )
        try:
            admission.future = scheduler.submit(task)
        except BaseException:
            # Submission failed before a worker could resolve/pin any source
            # slot.  Do not leave a logical admission token that phase two can
            # later mistake for an active copy.
            registry.discard(admission.token)
            if diagnostic is not None:
                diagnostic.emit_once(logger, status="submission_error")
            raise
        while not admission.admitted.is_set():
            if admission.future.done():
                try:
                    result = admission.future.drain()
                finally:
                    registry.discard(admission.token)
                if diagnostic is not None:
                    diagnostic.emit_once(
                        logger, status="finished_before_admission")
                if isinstance(result, dict):
                    return result
                raise RuntimeError(
                    "remote copy flight finished before source admission"
                )
            remaining = admission.remaining()
            if remaining <= 0:
                cancelled = admission.future.cancel()
                if not cancelled and admission.future.running():
                    admission.future.drain()
                registry.discard(admission.token)
                if diagnostic is not None:
                    diagnostic.emit_once(logger, status="admission_timeout")
                return {
                    "retryable_missing_page_ids": list(admission.page_ids)
                }
            admission.admitted.wait(timeout=min(remaining, 0.01))
        response = {
            "admission_token": admission.token,
            "page_ids": list(admission.page_ids),
        }
        if diagnostic is not None:
            response["transfer_diagnostics"] = {
                "batch_id": diagnostic.batch_id,
                "admission_queue_ms": diagnostic.duration_ms(
                    "admission_queue"),
                "prepare_ms": diagnostic.duration_ms("prepare"),
            }
        return response

    def _execute_admitted_sender_batch_copy(
        self,
        admission: RemoteCopyAdmission,
        descriptor: Dict[str, Any],
        *,
        context=None,
    ):
        """Transform into fixed provider staging, then DMA target-native shards."""

        page_info_map = descriptor["page_info_map"]
        diagnostic = _transfer_diagnostic_from_context(context)
        if diagnostic is not None:
            pages, components, nbytes, placement = (
                _remote_descriptor_summary(page_info_map))
            diagnostic.update_batch(
                pages=pages,
                components=components,
                nbytes=nbytes,
                placement=placement,
            )
            diagnostic.begin_stage("prepare")
        expected_page_ids = set(admission.page_ids)
        try:
            actual_page_ids = {int(page_id) for page_id in page_info_map}
        except (TypeError, ValueError):
            return {"retryable_missing_page_ids": sorted(expected_page_ids)}
        if actual_page_ids != expected_page_ids:
            return {"retryable_missing_page_ids": sorted(expected_page_ids)}

        # Complete phase-two descriptor preflight for every page before
        # reserving/transforming any arena, and well before the first DMA.
        records = []
        try:
            for page_id_raw, page_info in page_info_map.items():
                page_id = int(page_id_raw)
                search_info = admission.search_info[page_id]
                request = SenderReshardRequestV1.from_wire(
                    search_info["sender_reshard"]
                )
                if page_info.get("transfer_mode") != "sender_reshard_v1":
                    raise RuntimeError("sender phase-two transfer mode mismatch")
                if page_info.get("sender_reshard") != request.to_wire():
                    raise RuntimeError(
                        "sender phase-two placement/topology differs from token"
                    )
                if page_info.get("sender_reshard_request_id") != request.request_id:
                    raise RuntimeError("sender phase-two request id mismatch")
                data_ptr = page_info.get("data_ptr")
                if not isinstance(data_ptr, dict) or set(data_ptr) != set(
                        request.target_wire_keys):
                    raise RuntimeError(
                        "sender phase-two target coverage mismatch"
                    )
                target_codecs = request.target_codecs
                expected_fields = {
                    "data_ptr", "nbytes", "codec",
                    "sender_reshard_request_id",
                }
                for wire_key, tensor_info in data_ptr.items():
                    if not isinstance(tensor_info, dict) or set(
                            tensor_info) != expected_fields:
                        raise RuntimeError(
                            "sender phase-two tensor fields mismatch"
                        )
                    codec = target_codecs[wire_key]
                    if tensor_info["codec"] != codec.to_wire():
                        raise RuntimeError(
                            "sender phase-two target codec mismatch"
                        )
                    if int(tensor_info["nbytes"]) != codec.nbytes:
                        raise RuntimeError(
                            "sender phase-two target nbytes mismatch"
                        )
                    if int(tensor_info["data_ptr"]) <= 0:
                        raise RuntimeError(
                            "sender phase-two target address is invalid"
                        )
                    if tensor_info[
                            "sender_reshard_request_id"] != request.request_id:
                        raise RuntimeError(
                            "sender phase-two tensor request id mismatch"
                        )
                local_tensor_map = (
                    admission.source_tensor_map or {}
                ).get(page_id)
                if local_tensor_map is None:
                    raise RuntimeError("sender source page is no longer resident")
                records.append((page_id, request, data_ptr, local_tensor_map))
        except BaseException as exc:
            if diagnostic is not None:
                diagnostic.finish_stage("prepare")
            logger.warning(
                "[sender_reshard] phase-two preflight rejected before DMA: "
                f"{type(exc).__name__}: {exc}"
            )
            return {"retryable_missing_page_ids": sorted(expected_page_ids)}
        if diagnostic is not None:
            diagnostic.finish_stage("prepare")

        staging_pool = getattr(self, "remote_staging_pool", None)
        staging_timeout = max(0.0, float(os.environ.get(
            "OMNI_FLOW_REMOTE_STAGING_TIMEOUT_S",
            str(getattr(self, "remote_staging_timeout_s", 0.0)),
        )))
        runtimes = []
        if diagnostic is not None:
            diagnostic.begin_stage("sender_permute")
        try:
            for page_id, request, data_ptr, local_tensor_map in records:
                runtime = bind_sender_transform_runtime(
                    request=request,
                    local_tensor_map=local_tensor_map,
                    staging_pool=staging_pool,
                    timeout=_same_batch_staging_timeout(
                        min(admission.remaining(), staging_timeout),
                        batch_has_lease=bool(runtimes),
                    ),
                    defer_permute=True,
                )
                runtimes.append((runtime, data_ptr))
            launch_sender_permute_batch(tuple(
                runtime for runtime, _data_ptr in runtimes
            ))
        except SenderTransformCompletionUnknown:
            if diagnostic is not None:
                diagnostic.finish_stage("sender_permute")
            # The transform may still read provider L1.  Preserve its source
            # pin and quarantined arena; no receiver address has been used yet.
            admission.source_completion_unknown = True
            for runtime, _data_ptr in runtimes:
                runtime.rollback_before_dma()
            raise
        except BaseException as exc:
            if diagnostic is not None:
                diagnostic.finish_stage("sender_permute")
            for runtime, _data_ptr in runtimes:
                runtime.rollback_before_dma()
            logger.warning(
                "[sender_reshard] fixed staging/transform rejected before DMA: "
                f"{type(exc).__name__}: {exc}"
            )
            return {"retryable_missing_page_ids": sorted(expected_page_ids)}
        if diagnostic is not None:
            diagnostic.finish_stage("sender_permute")

        buffers = []
        peer_buffer_addresses = []
        lengths = []
        self_copy_devices: List[torch.device] = []
        marked = []
        if diagnostic is not None:
            diagnostic.begin_stage("prepare")
        try:
            for runtime, data_ptr in runtimes:
                runtime.mark_dma_started()
                marked.append(runtime)
                for wire_key in sorted(runtime.outputs):
                    tensor = runtime.outputs[wire_key]
                    tensor_info = data_ptr[wire_key]
                    buffers.append(tensor.data_ptr())
                    peer_buffer_addresses.append(int(tensor_info["data_ptr"]))
                    lengths.append(int(tensor_info["nbytes"]))
                    self_copy_devices.append(tensor.device)
        except BaseException:
            if diagnostic is not None:
                diagnostic.finish_stage("prepare")
            for runtime, _data_ptr in runtimes:
                if runtime in marked:
                    runtime.finish_dma()
                else:
                    runtime.rollback_before_dma()
            return {"retryable_missing_page_ids": sorted(expected_page_ids)}
        if diagnostic is not None:
            diagnostic.finish_stage("prepare")

        if context is not None:
            context.transition(TransferState.COPYING)
        admission.source_completion_unknown = True
        if diagnostic is not None:
            diagnostic.begin_stage("rdma")
        try:
            try:
                if descriptor["is_self_copy"]:
                    ret = batch_copy_local(
                        buffers=buffers,
                        peer_buffer_addresses=peer_buffer_addresses,
                        lengths=lengths,
                        devices=self_copy_devices,
                    )
                else:
                    ret = self.transfer_engine.batch_transfer_sync(
                        session_id=descriptor["te_session_id"],
                        buffers=buffers,
                        peer_buffer_addresses=peer_buffer_addresses,
                        lengths=lengths,
                    )
            except BaseException:
                for runtime, _data_ptr in runtimes:
                    runtime.quarantine_unknown_dma(
                        "sender remote-copy completion unknown"
                    )
                raise
        finally:
            if diagnostic is not None:
                diagnostic.finish_stage("rdma")
        if diagnostic is not None:
            diagnostic.begin_stage("fence")
        if context is not None:
            context.transition(TransferState.FENCING)
        if type(ret) is not int or ret != 0:
            for runtime, _data_ptr in runtimes:
                runtime.quarantine_unknown_dma(
                    "sender remote-copy backend did not confirm completion"
                )
            if diagnostic is not None:
                diagnostic.finish_stage("fence")
            return ret
        for runtime, _data_ptr in runtimes:
            runtime.finish_dma()
        admission.source_completion_unknown = False
        if diagnostic is not None:
            diagnostic.finish_stage("fence")
        return 0

    def _execute_admitted_batch_copy(
        self,
        admission: RemoteCopyAdmission,
        descriptor: Dict[str, Any],
        *,
        context=None,
    ):
        page_info_map = descriptor["page_info_map"]
        diagnostic = _transfer_diagnostic_from_context(context)
        if diagnostic is not None:
            pages, components, nbytes, placement = (
                _remote_descriptor_summary(page_info_map))
            diagnostic.update_batch(
                pages=pages,
                components=components,
                nbytes=nbytes,
                placement=placement,
            )
        te_session_id = descriptor["te_session_id"]
        is_self_copy = bool(descriptor["is_self_copy"])
        local_page_id_tensor_map = admission.source_tensor_map or {}
        sender_pages = {
            int(page_id)
            for page_id, info in admission.search_info.items()
            if info.get("sender_reshard") is not None
        }
        if sender_pages:
            # Hybrid sender/receiver execution in one admission would require
            # two independent completion contracts. Fall back before DMA
            # instead of silently running a partially negotiated placement.
            if sender_pages != set(admission.page_ids):
                return {
                    "retryable_missing_page_ids": list(admission.page_ids)
                }
            return self._execute_admitted_sender_batch_copy(
                admission, descriptor, context=context
            )
        if diagnostic is not None:
            diagnostic.begin_stage("prepare")
        buffers = []
        peer_buffer_addresses = []
        lengths = []
        self_copy_devices: List[torch.device] = []

        # Validate the entire batch before issuing the first DMA.  A missing
        # page is a definite miss only while no operation has started.
        expected_page_ids = set(admission.page_ids)
        try:
            actual_page_ids = {int(page_id) for page_id in page_info_map}
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                "remote phase-two descriptor contains a non-integer page id"
            ) from exc
        if actual_page_ids != expected_page_ids:
            raise RuntimeError(
                "remote phase-two descriptor page coverage mismatch: "
                f"expected={sorted(expected_page_ids)}, "
                f"actual={sorted(actual_page_ids)}"
            )
        for page_id_raw, page_info in page_info_map.items():
            page_id = int(page_id_raw)
            local_tensor_map = local_page_id_tensor_map.get(page_id)
            if local_tensor_map is None:
                if diagnostic is not None:
                    diagnostic.finish_stage("prepare")
                return {
                    "retryable_missing_page_ids": list(admission.page_ids)
                }
            data_ptr = page_info.get("data_ptr")
            if not isinstance(data_ptr, dict) or not data_ptr:
                raise RuntimeError(
                    f"remote phase-two descriptor page={page_id} has no data"
                )
            expected_keys = tuple(
                _decode_data_ptr_key(key)
                if isinstance(key, str) else key
                for key in admission.search_info[page_id].get("data_keys", ())
            )
            actual_keys = tuple(
                _decode_data_ptr_key(
                    tensor_info.get("provider_key", key_str)
                )
                for key_str, tensor_info in data_ptr.items()
            )
            if (not expected_keys
                    or len(set(actual_keys)) != len(actual_keys)
                    or len(set(expected_keys)) != len(expected_keys)
                    or set(actual_keys) != set(expected_keys)):
                raise RuntimeError(
                    "remote phase-two component coverage mismatch for "
                    f"page={page_id}: expected={expected_keys!r}, "
                    f"actual={actual_keys!r}"
                )
            for key_str, tensor_info in data_ptr.items():
                key = _decode_data_ptr_key(
                    tensor_info.get("provider_key", key_str))
                local_tensor = local_tensor_map.get(key)
                if local_tensor is None:
                    raise RuntimeError(
                        f"remote component {key!r} not in provider page; "
                        f"available={list(local_tensor_map)}"
                    )
                if int(tensor_info["nbytes"]) != int(local_tensor.nbytes):
                    raise RuntimeError(
                        f"remote component size mismatch key={key!r}: "
                        f"destination={tensor_info['nbytes']} "
                        f"source={local_tensor.nbytes}"
                    )
                buffers.append(local_tensor.data_ptr())
                peer_buffer_addresses.append(int(tensor_info["data_ptr"]))
                lengths.append(int(tensor_info["nbytes"]))
                if is_self_copy:
                    self_copy_devices.append(local_tensor.device)
        if diagnostic is not None:
            diagnostic.finish_stage("prepare")

        if context is not None:
            context.transition(TransferState.COPYING)
        # From this point an exception/negative backend result is completion-
        # unknown unless the backend provides a stronger fence contract.
        admission.source_completion_unknown = True
        if diagnostic is not None:
            diagnostic.begin_stage("rdma")
        try:
            if is_self_copy:
                ret = batch_copy_local(
                    buffers=buffers,
                    peer_buffer_addresses=peer_buffer_addresses,
                    lengths=lengths,
                    devices=self_copy_devices,
                )
            else:
                ret = self.transfer_engine.batch_transfer_sync(
                    session_id=te_session_id,
                    buffers=buffers,
                    peer_buffer_addresses=peer_buffer_addresses,
                    lengths=lengths,
                )
        finally:
            if diagnostic is not None:
                diagnostic.finish_stage("rdma")
        if diagnostic is not None:
            diagnostic.begin_stage("fence")
        if context is not None:
            context.transition(TransferState.FENCING)
        if type(ret) is not int or ret != 0:
            if diagnostic is not None:
                diagnostic.finish_stage("fence")
            return ret
        admission.source_completion_unknown = False
        if diagnostic is not None:
            diagnostic.finish_stage("fence")
        return 0

    def batch_copy(
        self,
        role_name,
        instance_id,
        name,
        ip,
        port,
        te_session_id,
        page_info_map: Dict[str, Any],
        admission_token: Optional[str] = None,
    ):
        """Attach phase-two addresses and drain an admitted remote transfer."""

        requester = f"{ip}:{int(port)}"
        if admission_token is None:
            # Backward-compatible local/RPC callers still receive strict
            # logical admission; phase one is synthesized before attaching the
            # legacy descriptor, so its queued task never captures pointers.
            prepared = GlobalParamsPoolMixin.prepare_batch_copy(
                self,
                role_name,
                instance_id,
                name,
                ip,
                port,
                GlobalParamsPoolMixin._remote_search_info_from_page_info(
                    page_info_map),
            )
            admission_token = prepared.get("admission_token")
            if admission_token is None:
                return prepared

        registry = getattr(self, "_remote_copy_admissions", None)
        if registry is None:
            raise RuntimeError("remote copy admission registry is unavailable")
        admission = registry.get(
            admission_token, name=name, requester=requester)
        admission.attach_descriptor({
            "page_info_map": page_info_map,
            "te_session_id": te_session_id,
            "is_self_copy": ip == self.ip and int(port) == int(self.port),
        })
        try:
            # After phase-two attach the worker may be copying.  Always drain to
            # its physical fence; caller-side HTTP timeout is not cancellation.
            return admission.future.drain()
        finally:
            if admission.finished.is_set():
                registry.discard(admission.token)
    def preload_global_params(
        self,
        role_name: str,
        instance_id: str,
        name: str,
        session_id: str,
        sub_names_list: Optional[List[List[str]]] = None,
        page_ids: Optional[List[int]] = None,
        start_len: Optional[int] = None,
        end_len: Optional[int] = None,
        _mailbox_shard: Optional[str] = None,
    ) -> None:
        """接收预加载请求，立即返回；实际加载工作由后台工作线程异步完成。

        调用方（通常是远端 MemoryManager 的 publish/append 触发通知）无需等待结果。
        明确 page_ids 的通知按参数布局共享 mailbox，在入队前跨 session 合并；只有
        依赖 session 元数据解析的 range 通知才按 session 建 mailbox。这样同源碎片页
        会在 provider 分组后进入同一个 Transfer Engine batch，而不会先形成大量
        session 级排队项。

        Args:
            name:           全局参数名，与 get_global_params 保持一致。
            session_id:     会话 ID。
            sub_names_list: 需要预加载的 sub_names 列表（None 表示全量）。
            page_ids:       指定 page_id 列表（None 表示由 session 元数据决定）。
            start_len:      页内起始 token 偏移（None 表示从 0 开始）。
            end_len:        页内结束 token 偏移（None 表示到页末）。
        """
        stop_event = getattr(self, "_preload_stop_event", None)
        if stop_event is not None and stop_event.is_set():
            raise RuntimeError("preload dispatcher is stopping")
        _PRELOAD_QUEUE_WARN_SIZE = 64
        mailbox_max_pages = max(
            1, int(getattr(self, "_preload_mailbox_max_pages", 4096)))
        explicit_page_ids = (
            None
            if page_ids is None
            else {int(page_id) for page_id in page_ids}
        )
        if (explicit_page_ids is not None
                and len(explicit_page_ids) > mailbox_max_pages):
            # A notification describes committed provider metadata and cannot
            # be dropped merely because it is larger than one coalescing
            # mailbox. Split it into independently admitted bounded waves.
            # The private shard suffix prevents the second wave from waiting
            # for the first mailbox snapshot before it can enter the public
            # bounded queue.
            batch_id = uuid.uuid4().hex
            ordered_page_ids = sorted(explicit_page_ids)
            for begin in range(
                    0, len(ordered_page_ids), mailbox_max_pages):
                GlobalParamsPoolMixin.preload_global_params(
                    self,
                    role_name=role_name,
                    instance_id=instance_id,
                    name=name,
                    session_id=session_id,
                    sub_names_list=sub_names_list,
                    page_ids=ordered_page_ids[
                        begin:begin + mailbox_max_pages],
                    start_len=start_len,
                    end_len=end_len,
                    _mailbox_shard=f"{batch_id}:{begin // mailbox_max_pages}",
                )
            return None
        task = {
            "name": name,
            "session_id": session_id,
            "sub_names_list": sub_names_list,
            # Keep the pending representation as a set. A hot mailbox may
            # receive many small notifications while an earlier wave is in
            # flight; rebuilding and sorting the complete union on every
            # arrival makes that path quadratic in the backlog size.
            "page_ids": explicit_page_ids,
            "start_len": start_len,
            "end_len": end_len,
        }
        if page_ids is not None:
            task_key = (
                "pages",
                str(name),
                GlobalParamsPoolMixin._preload_sub_names_key(
                    sub_names_list),
            )
            if _mailbox_shard is not None:
                task_key = task_key + (str(_mailbox_shard),)
        else:
            task_key = ("session", str(name), str(session_id))
        pending_lock = getattr(self, "_preload_pending_lock", None)
        pending_tasks = getattr(self, "_preload_pending_tasks", None)
        if pending_lock is None or pending_tasks is None:
            # Compatibility for isolated mixin fixtures and old embedders.
            pending_lock = threading.Lock()
            pending_tasks = {}
            self._preload_pending_lock = pending_lock
            self._preload_pending_tasks = pending_tasks

        # A mailbox becomes mergeable only after its first queue admission is
        # known to have succeeded. Concurrent producers for the same key wait
        # on this per-mailbox event without holding the global pending lock, so
        # unrelated keys and already-admitted mailboxes remain non-blocking.
        admission_deadline = time.monotonic() + 5.0
        while True:
            mailbox_wait = None
            wait_reason = "admission"
            with pending_lock:
                mailbox = pending_tasks.get(task_key)
                if mailbox is not None:
                    admission_event = mailbox.get("admission_event")
                    if (admission_event is not None
                            and not admission_event.is_set()):
                        mailbox_wait = admission_event
                    else:
                        pending = mailbox.get("pending")
                        if pending is None:
                            mailbox["pending"] = task
                            space_event = mailbox.get("space_event")
                            if space_event is not None:
                                space_event.clear()
                        else:
                            merged = GlobalParamsPoolMixin._merge_preload_task(
                                pending, task,
                                max_explicit_pages=mailbox_max_pages,
                            )
                            if not merged:
                                space_event = mailbox["space_event"]
                                space_event.clear()
                                mailbox_wait = space_event
                                wait_reason = "capacity"
                            else:
                                logger.debug(
                                    f"[preload] coalesced name={name} "
                                    f"session_id={session_id} "
                                    f"qsize={self._preload_queue.qsize()}"
                                )
                                return None
                        if pending is None:
                            logger.debug(
                                f"[preload] queued next mailbox wave "
                                f"name={name} session_id={session_id}"
                            )
                            return None
                else:
                    admission_event = threading.Event()
                    mailbox = {
                        "key": task_key,
                        "pending": task,
                        "admission_event": admission_event,
                        "space_event": threading.Event(),
                    }
                    pending_tasks[task_key] = mailbox
                    qsize = self._preload_queue.qsize()
                    break

            remaining = admission_deadline - time.monotonic()
            if remaining <= 0 or not mailbox_wait.wait(remaining):
                raise RuntimeError(
                    f"preload mailbox {wait_reason} timed out name={name} "
                    f"session={session_id}"
                )

        if qsize > _PRELOAD_QUEUE_WARN_SIZE:
            logger.warning(
                f"[preload] queue backlog={qsize} "
                f"(>{_PRELOAD_QUEUE_WARN_SIZE}), consider increasing "
                f"preload_max_concurrency"
            )
        try:
            remaining = max(0.0, admission_deadline - time.monotonic())
            self._preload_queue.put(mailbox, timeout=remaining)
        except queue.Full as exc:
            with pending_lock:
                if pending_tasks.get(task_key) is mailbox:
                    pending_tasks.pop(task_key, None)
            admission_event.set()
            raise RuntimeError(
                f"preload queue is full name={name} session={session_id} "
                f"capacity={self._preload_queue.maxsize}"
            ) from exc
        except BaseException:
            with pending_lock:
                if pending_tasks.get(task_key) is mailbox:
                    pending_tasks.pop(task_key, None)
            admission_event.set()
            raise
        admission_event.set()
        logger.debug(
            f"[preload] enqueued name={name} session_id={session_id} "
            f"start_len={start_len} end_len={end_len} qsize={qsize + 1}"
        )
        return None  # 立即返回（fire-and-forget）

    @staticmethod
    def _merge_preload_task(
        queued: dict,
        incoming: dict,
        *,
        max_explicit_pages: Optional[int] = None,
    ) -> bool:
        """Merge notifications without weakening complete-page coverage."""

        queued_pages = queued.get("page_ids")
        incoming_pages = incoming.get("page_ids")
        if queued_pages is not None and incoming_pages is not None:
            if not isinstance(queued_pages, set):
                queued_pages = {int(page_id) for page_id in queued_pages}
                queued["page_ids"] = queued_pages
            normalized_incoming = {
                int(page_id) for page_id in incoming_pages
            }
            if (max_explicit_pages is not None
                    and len(queued_pages)
                    + len(normalized_incoming - queued_pages)
                    > max_explicit_pages):
                return False
            queued_pages.update(normalized_incoming)
            queued["start_len"] = None
            queued["end_len"] = None
        elif queued_pages is None and incoming_pages is None:
            queued_start, incoming_start = (
                queued.get("start_len"), incoming.get("start_len"))
            queued_end, incoming_end = (
                queued.get("end_len"), incoming.get("end_len"))
            queued["start_len"] = (
                min(int(queued_start), int(incoming_start))
                if queued_start is not None and incoming_start is not None
                else None
            )
            queued["end_len"] = (
                max(int(queued_end), int(incoming_end))
                if queued_end is not None and incoming_end is not None
                else None
            )
        else:
            # Mixed explicit-page/range notifications are rare lifecycle
            # boundaries. A full-session lookup is the conservative union.
            queued["page_ids"] = None
            queued["start_len"] = None
            queued["end_len"] = None

        if queued.get("sub_names_list") != incoming.get("sub_names_list"):
            queued["sub_names_list"] = None
        return True

    def _preload_worker_loop(self) -> None:
        """派发线程主循环：从队列取任务并 submit 到 ``_preload_executor``。

        本循环只负责派发，不执行实际 IO——真正的 preload 工作在线程池中并行
        执行（每个任务内部 get_global_params 仍受 ``_get_global_params_semaphore``
        限流）。这样高频 publish/append 触发的多个 preload 可以重叠，而不是被
        单线程串行卡住。
        """
        logger.info(f"[preload] dispatch thread started")
        # The sentinel is the sole termination condition.  stop() sets the
        # event before enqueueing it to reject new producers; exiting on the
        # event itself could leave a full queue unconsumed and deadlock the
        # blocking sentinel put.
        while True:
            # Reserve executor capacity before removing an item from the
            # bounded public queue.  Otherwise the dispatcher could hide one
            # extra task locally (or drain all tasks into the executor's
            # unbounded work queue), defeating producer backpressure.
            self._preload_dispatch_capacity.acquire()
            try:
                task = self._preload_queue.get(timeout=1.0)
            except queue.Empty:
                self._preload_dispatch_capacity.release()
                continue

            if task is None:
                # 哨兵：stop() 发送，退出循环
                logger.info("[preload] dispatch thread received sentinel, exiting")
                self._preload_queue.task_done()
                self._preload_dispatch_capacity.release()
                break

            mailboxes = [task]
            batch_max = max(
                1, int(getattr(self, "_preload_dispatch_batch_max", 1)))
            saw_sentinel = False
            while len(mailboxes) < batch_max:
                try:
                    queued = self._preload_queue.get_nowait()
                except queue.Empty:
                    break
                if queued is None:
                    self._preload_queue.task_done()
                    saw_sentinel = True
                    break
                mailboxes.append(queued)

            try:
                future = self._preload_executor.submit(
                    self._drain_preload_mailboxes, tuple(mailboxes))

                def _release_dispatch_slot(_future, count=len(mailboxes)):
                    for _ in range(count):
                        self._preload_queue.task_done()
                    self._preload_dispatch_capacity.release()

                future.add_done_callback(_release_dispatch_slot)
            except RuntimeError as e:
                # executor 已 shutdown（进程退出期）：当前线程兜底执行一次。
                logger.warning(
                    f"[preload] executor unavailable ({e}); running inline"
                )
                try:
                    self._drain_preload_mailboxes(tuple(mailboxes))
                finally:
                    for _ in mailboxes:
                        self._preload_queue.task_done()
                    self._preload_dispatch_capacity.release()

            if saw_sentinel:
                logger.info(
                    "[preload] dispatch thread consumed sentinel after batch")
                break

        logger.info("[preload] dispatch thread exited")

    def _drain_preload_mailbox(self, mailbox: dict) -> None:
        """Compatibility wrapper for one mailbox."""

        GlobalParamsPoolMixin._drain_preload_mailboxes(self, (mailbox,))

    def _drain_preload_mailboxes(self, mailboxes) -> None:
        """Drain immutable snapshots while later notifications keep merging.

        The public queue contains one entry per compatible explicit-page
        layout, or per (parameter, session) for unresolved ranges. One bounded
        executor job can additionally combine several range mailboxes. A
        running snapshot is never mutated; arrivals during its transfer become
        the next drain wave.
        """

        pending_lock = getattr(self, "_preload_pending_lock", None)
        pending_tasks = getattr(self, "_preload_pending_tasks", None)
        if pending_lock is None or pending_tasks is None:
            # Compatibility for old embedders which submit raw tasks.
            for task in mailboxes:
                self._process_preload_task(task)
            return

        active = list(mailboxes)
        while True:
            snapshots = []
            next_active = []
            with pending_lock:
                for mailbox in active:
                    task_key = tuple(mailbox["key"])
                    if pending_tasks.get(task_key) is not mailbox:
                        continue
                    task = mailbox.get("pending")
                    if task is None:
                        pending_tasks.pop(task_key, None)
                        continue
                    mailbox["pending"] = None
                    space_event = mailbox.get("space_event")
                    if space_event is not None:
                        space_event.set()
                    snapshots.append(task)
                    next_active.append(mailbox)
            if not snapshots:
                return
            GlobalParamsPoolMixin._process_preload_tasks(self, snapshots)
            active = next_active

    @staticmethod
    def _preload_sub_names_key(sub_names_list):
        if sub_names_list is None:
            return None
        return tuple(tuple(str(name) for name in group)
                     for group in sub_names_list)

    def _process_preload_tasks(self, tasks) -> None:
        """Resolve session ranges, then union pages by compatible request.

        ``get_global_params`` already groups the resulting page set by remote
        provider. Consequently pages from different sessions but the same D
        source share one native Transfer Engine batch without weakening the
        per-page presence/lease completion contract.
        """

        groups = {}
        for task in tasks:
            try:
                name = task["name"]
                with self.local_paged_mem_pool_lock:
                    slots_manager = self.local_paged_mem_pool_dict.get(name)
                if slots_manager is None:
                    continue
                page_ids = task.get("page_ids")
                if page_ids is None:
                    page_ids, _, _, _, _ = self._get_global_params_page_ids(
                        name, task["session_id"], slots_manager.page_size,
                        start_len=task.get("start_len"),
                        end_len=task.get("end_len"),
                    )
                sub_names_list = task.get("sub_names_list")
                key = (
                    str(name),
                    GlobalParamsPoolMixin._preload_sub_names_key(
                        sub_names_list),
                )
                group = groups.setdefault(key, {
                    "name": name,
                    "sub_names_list": sub_names_list,
                    "page_ids": set(),
                    "sessions": 0,
                })
                group["page_ids"].update(int(page_id) for page_id in page_ids)
                group["sessions"] += 1
            except Exception as exc:
                logger.error(
                    f"[preload] selector resolution failed "
                    f"name={task.get('name')} "
                    f"session={task.get('session_id')}: {exc}",
                    exc_info=True,
                )

        for group in groups.values():
            if not group["page_ids"]:
                continue
            self._process_preload_task({
                "name": group["name"],
                "session_id": f"batch:{group['sessions']}",
                "sub_names_list": group["sub_names_list"],
                "page_ids": sorted(group["page_ids"]),
                "start_len": None,
                "end_len": None,
            })

    def _process_preload_task(self, task: dict) -> None:
        """Submit complete pages through the typed PRELOAD single-flight.

        The notification queue only coalesces CPU-side work.  It deliberately
        does not own another in-flight marker: PRELOAD and request DEMAND must
        both reach ``UploadPresenceRegistry`` so they can join one physical
        page flight and exchange priority/deadline information.
        """
        try:
            name = task["name"]
            session_id = task["session_id"]
            page_ids = task.get("page_ids")
            start_len = task.get("start_len")
            end_len = task.get("end_len")
            with self.local_paged_mem_pool_lock:
                slots_manager = self.local_paged_mem_pool_dict.get(name)
            if slots_manager is None:
                return
            if page_ids is None:
                page_ids, _, _, _, _ = self._get_global_params_page_ids(
                    name, session_id, slots_manager.page_size,
                    start_len=start_len, end_len=end_len,
                )
            storage = slots_manager.storages[0] if slots_manager.storages else None
            load_pages = [
                int(pid) for pid in page_ids
                if not self._is_page_resident(storage, int(pid))
            ]
            if not load_pages:
                return
            staging_pool = getattr(self, "remote_staging_pool", None)
            wave_pages = (
                len(load_pages)
                if staging_pool is None
                else _fixed_staging_preload_wave_pages(
                    storage, staging_pool,
                )
            )
            if wave_pages < len(load_pages):
                logger.info(
                    f"[preload] fixed-staging waves name={name} "
                    f"pages={len(load_pages)} wave_pages={wave_pages} "
                    f"l1_page_bytes={_storage_page_nbytes(storage)} "
                    f"staging_bytes={getattr(staging_pool, 'usable_bytes', 0)}"
                )

            # A notification may describe hundreds of freshly published
            # pages.  Each wave gets its own typed UPLOAD/presence flight and
            # therefore releases fixed permutation staging before the next
            # wave plans.  Recheck residency at the boundary: a concurrent
            # DEMAND can complete a later page while this preload is copying
            # the current wave.
            for begin in range(0, len(load_pages), wave_pages):
                wave = [
                    page_id
                    for page_id in load_pages[begin:begin + wave_pages]
                    if not self._is_page_resident(storage, page_id)
                ]
                if not wave:
                    continue
                # TP publishers register one physical slice per rank.  The
                # first metadata ACK can notify a consumer a few milliseconds
                # before its sibling rank has registered the remaining slice.
                # This is a transient provider-publication race, not corrupt
                # data.  Retry only that precise miss; all other failures keep
                # the fail-loud behavior below.
                retry_delays = (0.02, 0.05, 0.10)
                for attempt in range(len(retry_delays) + 1):
                    attempt_wave = [
                        page_id for page_id in wave
                        if not self._is_page_resident(storage, page_id)
                    ]
                    if not attempt_wave:
                        break
                    req_id = uuid.uuid4().hex
                    try:
                        with slots_manager.lease(req_id):
                            self.get_global_params(
                                role_name=self.role_name,
                                instance_id=f"{self.ip}:{self.port}",
                                name=name,
                                req_id=req_id,
                                sub_names_list=task.get("sub_names_list"),
                                page_ids=attempt_wave,
                                last_page_need_copy=False,
                                transfer_reason=TransferReason.PRELOAD,
                            )
                            incomplete = [
                                page_id for page_id in attempt_wave
                                if not self._is_page_resident(storage, page_id)
                            ]
                            if incomplete:
                                raise RuntimeError(
                                    f"preload wave completed without full L1 "
                                    f"residency name={name} pages={incomplete}"
                                )
                            slots_manager.free_page_ids(attempt_wave, req_id)
                        break
                    except Exception as exc:
                        if isinstance(exc, _PreloadPageUnavailable):
                            logger.debug(
                                f"[preload] dropped stale notification "
                                f"name={name} pages="
                                f"{_summarize_seq(attempt_wave)}"
                            )
                            break
                        if (isinstance(exc, PartialResidencyError)
                                and exc.retryable
                                and attempt < len(retry_delays)):
                            # A concurrent DEMAND or sibling publication may
                            # already have completed this wave while the failed
                            # lease was unwinding.  Do not sleep/requery then.
                            if all(
                                self._is_page_resident(storage, page_id)
                                for page_id in attempt_wave
                            ):
                                break
                            delay = retry_delays[attempt]
                            logger.info(
                                f"[preload] waiting for TP sibling provider "
                                f"name={name} pages={_summarize_seq(attempt_wave)} "
                                f"attempt={attempt + 1} delay_s={delay}"
                            )
                            _sleep_preload_retry(delay)
                            continue
                        # Waves have independent typed-presence/slot journals.
                        # A definite failure in one wave must not consume the
                        # notification for every later page; continue after
                        # rollback/quarantine has completed.
                        logger.error(
                            f"[preload] wave failed name={name} "
                            f"pages={_summarize_seq(attempt_wave)}: {exc}",
                            exc_info=True,
                        )
                        break
        except Exception as exc:
            logger.error(
                f"[preload] complete-page load failed name={task.get('name')} "
                f"session={task.get('session_id')}: {exc}", exc_info=True,
            )

    @staticmethod
    def _is_page_resident(storage, page_id: int) -> bool:
        """Return True only for a complete, stable canonical L1 page.

        Preload readiness is a data-plane contract, not a mapping lookup.  A
        page is not ready while its slot is unbound/free, while a mutating
        tier transfer is in flight, after a schema epoch change, or when only
        a subset of TP/PD locations has valid bytes.
        """
        if storage is None:
            return False
        lock = getattr(storage, "_lock", None)
        if lock is None:
            return storage.page_id_to_slot.get(int(page_id)) is not None

        snapshot_fn = getattr(storage, "snapshot_layout_schema", None)
        if snapshot_fn is None:
            # Compatibility for small external/legacy duck stores.  Real
            # LevelStorage always exposes the schema snapshot below.
            with lock:
                slot_id = storage.page_id_to_slot.get(int(page_id))
                if slot_id is None:
                    return False
                ref = storage.slot_refs.get(slot_id)
                return bool(
                    ref is not None
                    and ref.page_id == int(page_id)
                    and not ref.loading_task_ids
                    and not ref.offloading_task_ids
                )

        # snapshot_layout_schema() owns the same non-reentrant storage lock;
        # sample it before entering the residency critical section and verify
        # the epoch again while locked.
        snapshot = snapshot_fn()
        required_locations = set(snapshot.valid_locations)
        if not required_locations:
            return False
        with lock:
            if (getattr(storage, "_layout_schema_epoch", None)
                    != snapshot.epoch):
                return False
            cached_layout_id = getattr(storage, "group_layout_id", None)
            if (cached_layout_id is not None
                    and cached_layout_id != snapshot.group_layout_id):
                return False
            slot_id = storage.page_id_to_slot.get(int(page_id))
            if slot_id is None:
                return False
            ref = storage.slot_refs.get(slot_id)
            valid_locations = set(
                storage.slot_valid_locations.get(slot_id, set()))
            return bool(
                ref is not None
                and ref.page_id == int(page_id)
                and not ref.loading_task_ids
                and not ref.offloading_task_ids
                and slot_id not in storage.free_slots
                and slot_id not in storage.page_id_is_none_slots
                and required_locations.issubset(valid_locations)
            )

    def wait_kv_pages_ready(
        self, role_name: str, instance_id: str, name: str,
        session_id: str, page_ids: List[int], timeout: float = 10.0,
    ) -> dict:
        """Wait for complete pages through the typed DEMAND single-flight."""
        with self.local_paged_mem_pool_lock:
            sm = self.local_paged_mem_pool_dict.get(name)
        storage = sm.storages[0] if sm is not None and sm.storages else None
        deadline = time.monotonic() + max(0.0, timeout)
        ready, timed_out = [], []
        for page_index, pid in enumerate(page_ids):
            pid = int(pid)
            if time.monotonic() >= deadline:
                timed_out.extend(int(rest) for rest in page_ids[page_index:])
                break
            while not self._is_page_resident(storage, pid):
                req_id = uuid.uuid4().hex
                try:
                    if sm is not None:
                        remaining = max(0.0, deadline - time.monotonic())
                        if remaining <= 0:
                            break
                        # If a notification PRELOAD already owns this page,
                        # this call joins/promotes that same physical future;
                        # if DEMAND arrived first, the later PRELOAD likewise
                        # joins instead of being discarded by an outer Event.
                        with sm.lease(req_id):
                            self.get_global_params(
                                role_name=role_name, instance_id=instance_id,
                                name=name, req_id=req_id, page_ids=[pid],
                                last_page_need_copy=False,
                                transfer_reason=TransferReason.DEMAND,
                                blocking=True,
                                timeout=remaining,
                            )
                            sm.free_page_ids([pid], req_id)
                except Exception as exc:
                    logger.warning(f"[preload] active pull page={pid} failed: {exc}")
                    break
                if time.monotonic() >= deadline:
                    break
                # A definite miss/failure returned without publishing the
                # page.  Avoid a hot retry loop; the caller receives it in the
                # timeout/missing set and may retry under a new request.
                if not self._is_page_resident(storage, pid):
                    break
            if self._is_page_resident(storage, pid):
                ready.append(pid)
            else:
                timed_out.append(pid)
        return {"ready": ready, "timeout": timed_out}

    def _submit_notify(
        self,
        name,
        session_id,
        start_len,
        end_len,
        publisher_role=None,
        page_ids=None,
        subscriber_snapshot=None,
    ):
        """在 10ms 窗口内按完整 page 集或 token 区间合并通知。

        Subscriber endpoints are snapshotted synchronously at metadata ACK.
        The graph lifecycle may release Redis subscriptions before the 10 ms
        batch window flushes; retaining this immutable routing snapshot keeps
        the final notification deliverable without prolonging the lease.
        """
        key = (name, session_id)
        pid_set = set(page_ids) if page_ids is not None else None
        subscriber_snapshot = set(subscriber_snapshot or ())
        meta_manager = getattr(self, "global_params_meta_manager", None)
        if meta_manager is not None:
            try:
                subscriber_snapshot.update(
                    meta_manager.get_session_subscribers(name, session_id)
                )
            except Exception:
                # Keep the old asynchronous lookup as a fallback. Publication
                # has already committed, so a routing read failure must not
                # turn an idempotent publish into a false data-plane failure.
                logger.warning(
                    f"[notify] subscriber snapshot failed name={name} "
                    f"session_id={session_id}; deferring lookup",
                    exc_info=True,
                )
        with self._notify_pending_lock:
            groups = self._notify_pending.setdefault(key, [])
            cur = groups[0] if groups else None
            if cur is None:
                groups.append([
                    start_len, end_len, publisher_role, pid_set,
                    subscriber_snapshot,
                ])
            else:
                current_pages = cur[3]
                if current_pages is not None and pid_set is not None:
                    current_pages.update(pid_set)
                    cur[0] = None
                    cur[1] = None
                elif current_pages is None and pid_set is None:
                    cur[0] = (
                        min(int(cur[0]), int(start_len))
                        if cur[0] is not None and start_len is not None
                        else None
                    )
                    cur[1] = (
                        max(int(cur[1]), int(end_len))
                        if cur[1] is not None and end_len is not None
                        else None
                    )
                else:
                    # A page publication and a retained session-range update
                    # cannot be represented as one exact selector. Ask the
                    # receiver for the complete current session instead.
                    cur[0] = None
                    cur[1] = None
                    cur[3] = None
                if cur[2] != publisher_role:
                    cur[2] = None
                cur[4].update(subscriber_snapshot)
            backlog = sum(len(items) for items in self._notify_pending.values())
        if backlog >= self._notify_batch_max:
            self._notify_flush_event.set()

    def _preload_notify_flush_loop(self) -> None:
        while not self._notify_stop:
            self._notify_flush_event.wait(self._notify_batch_window_s)
            self._notify_flush_event.clear()
            self._flush_preload_notifications()
        # 退出前最后冲刷一次，避免丢失在途通知。
        self._flush_preload_notifications()

    def _flush_preload_notifications(self) -> None:
        with self._notify_pending_lock:
            if not self._notify_pending:
                return
            batch = self._notify_pending
            self._notify_pending = {}
        for (name, session_id), groups in batch.items():
            for pending in groups:
                start_len, end_len, publisher_role = pending[0], pending[1], pending[2]
                page_ids = sorted(pending[3]) if pending[3] is not None else None
                subscriber_snapshot = tuple(pending[4]) if len(pending) > 4 else ()
                notify_start = None if page_ids is not None else start_len
                notify_end = None if page_ids is not None else end_len
                capacity = getattr(self, "_notifier_capacity", None)
                if capacity is not None:
                    capacity.acquire()

                def _notify_with_capacity_release(
                    _name=name, _session_id=session_id,
                    _notify_start=notify_start, _notify_end=notify_end,
                    _publisher_role=publisher_role,
                    _page_ids=page_ids,
                    _subscriber_snapshot=subscriber_snapshot,
                    _capacity=capacity,
                ):
                    try:
                        if _subscriber_snapshot:
                            self._notify_subscribers_preload(
                                _name, _session_id, _notify_start, _notify_end,
                                _publisher_role, _page_ids,
                                subscriber_snapshot=_subscriber_snapshot,
                            )
                        else:
                            self._notify_subscribers_preload(
                                _name, _session_id, _notify_start, _notify_end,
                                _publisher_role, _page_ids,
                            )
                    finally:
                        if _capacity is not None:
                            _capacity.release()

                try:
                    self._notifier_executor.submit(_notify_with_capacity_release)
                except RuntimeError as e:
                    if capacity is not None:
                        capacity.release()
                    logger.warning(
                        f"[notify] executor unavailable ({e}); running inline "
                        f"name={name} session_id={session_id}"
                    )
                    if subscriber_snapshot:
                        self._notify_subscribers_preload(
                            name, session_id, notify_start, notify_end,
                            publisher_role, page_ids,
                            subscriber_snapshot=subscriber_snapshot,
                        )
                    else:
                        self._notify_subscribers_preload(
                            name, session_id, notify_start, notify_end,
                            publisher_role, page_ids,
                        )

    def _should_exclude_subscriber(
        self,
        sub_ip: str,
        sub_port: int,
        sub_role: Optional[str],
        publisher_role: Optional[str],
    ) -> bool:
        """判断某订阅者是否是「发布方自己」，需从 preload 通知中排除。

        按 (ip, port, role) **三者共同匹配**：
          * 同机多角色共用一个 MM，(ip,port) 相同——只有 role 也相同才是自己；
            同 (ip,port) 不同 role（如 llm_prefill 发布、llm 订阅）**不排除**，正是本
            特性要打通的同机跨角色 preload。
          * 排除用的 role 是**发布方角色** ``publisher_role``（由 publish_global_params
            的 RPC envelope 透传），**不是** MM 自己的 ``self.role_name``——MM 的
            role_name 是 "memory_manager_..."，永不等于任何订阅方 role，若用它做排除
            等于谁都不排除、发布方会自我通知（冗余 preload）。这是本方法要修的核心 bug。
          * ``sub_role`` 或 ``publisher_role`` 为 None（旧格式订阅 / 窗口合并了多角色发布）
            时，退回按 ``(ip,port)==my_addr`` 排除（保守：至少不给同 MM 发无谓自通知）。
          * 不能只判断 role：不同节点可能有同名角色，(ip,port) 必须一起比。
        """
        if sub_role is not None and publisher_role is not None:
            return (sub_ip, sub_port, sub_role) == (self.ip, self.port, publisher_role)
        return (sub_ip, sub_port) == (self.ip, self.port)

    def _notify_subscribers_preload(
        self,
        name: str,
        session_id: str,
        start_len: Optional[int],
        end_len: Optional[int],
        publisher_role: Optional[str] = None,
        page_ids: Optional[List[int]] = None,
        subscriber_snapshot: Optional[
            Tuple[Tuple[str, int, Optional[str], Optional[str]], ...]
        ] = None,
    ) -> None:
        """查询 session 的订阅者列表，向除自身以外的所有订阅者发送 preload 通知。

        本方法在后台线程中以 fire-and-forget 方式运行，不阻塞主调用链路。

        Args:
            name:       全局参数名。
            session_id: 会话 ID。
            start_len:  本次写入/发布的起始 token 偏移（透传给对方 preload）。
            end_len:    本次写入/发布的结束 token 偏移（透传给对方 preload）。
        """
        try:
            subscribers = list(subscriber_snapshot or ())
            try:
                current_subscribers = (
                    self.global_params_meta_manager.get_session_subscribers(
                        param_name=name, session_id=session_id
                    )
                )
            except Exception:
                if not subscribers:
                    raise
                current_subscribers = []
                logger.warning(
                    f"[preload] current subscriber lookup failed; using "
                    f"metadata-ACK snapshot name={name} session={session_id}",
                    exc_info=True,
                )
            seen_subscribers = set(subscribers)
            for subscriber in current_subscribers:
                if subscriber not in seen_subscribers:
                    seen_subscribers.add(subscriber)
                    subscribers.append(subscriber)
            if not subscribers:
                # 之前是 silent return；改为 INFO 方便定位 "publish 后无 preload" 类故障。
                logger.info(
                    f"[preload] no subscribers for name={name} session_id={session_id} "
                    f"start_len={start_len} end_len={end_len}"
                )
                return

            loop = self.http_server.loop

            for sub_ip, sub_port, sub_ipc_path, sub_role in subscribers:
                # 排除自己：见 _should_exclude_subscriber 的判定说明。
                if self._should_exclude_subscriber(
                    sub_ip, sub_port, sub_role, publisher_role
                ):
                    continue

                payload = {
                    "method": "preload_global_params",
                    "role_name": self.role_name,
                    "instance_id": f"{self.ip}:{self.port}",
                    "params": {
                        "name": name,
                        "session_id": session_id,
                        "start_len": start_len,
                        "end_len": end_len,
                        "page_ids": page_ids,
                    },
                }
                logger.debug(
                    f"[preload] notify subscriber {sub_ip}:{sub_port} "
                    f"ipc={sub_ipc_path} name={name} session_id={session_id} "
                    f"start_len={start_len} end_len={end_len} "
                    f"pages={page_ids if page_ids is None else len(page_ids)}"
                )
                if loop is not None and loop.is_running():
                    # ZmqServer.send_request 在目标是本机且提供 ipc_path 时自动走 IPC 通道。
                    notify_future = asyncio.run_coroutine_threadsafe(
                        self.http_server.send_request(
                            host=sub_ip,
                            port=sub_port,
                            path="/request",
                            json_data=payload,
                            ipc_path=sub_ipc_path,
                        ),
                        loop,
                    )

                    def _observe_notify_result(
                        completed,
                        _target=f"{sub_ip}:{sub_port}",
                        _name=name,
                        _session_id=session_id,
                    ):
                        try:
                            response = completed.result()
                        except BaseException as exc:
                            logger.error(
                                f"[preload] notify transport failed "
                                f"target={_target} name={_name} "
                                f"session={_session_id}: {exc}",
                                exc_info=(type(exc), exc, exc.__traceback__),
                            )
                            return
                        if (not isinstance(response, dict)
                                or response.get("success") is not True):
                            logger.error(
                                f"[preload] notify rejected target={_target} "
                                f"name={_name} session={_session_id} "
                                f"response={response!r}"
                            )

                    notify_future.add_done_callback(_observe_notify_result)
                    # The callback observes failures without blocking this
                    # fire-and-forget publisher thread.
                else:
                    logger.warning(
                        f"[preload] http_server event loop not running, "
                        f"skipping notify for {sub_ip}:{sub_port}"
                    )
        except Exception as e:
            logger.error(
                f"[preload] _notify_subscribers_preload error "
                f"name={name} session_id={session_id}: {e}",
                exc_info=True,
            )
