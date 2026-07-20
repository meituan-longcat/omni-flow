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
import torch
import uuid
import time
import threading
import asyncio
import math
import json
import queue
from concurrent.futures import Future as _CFuture
from typing import Dict, List, Optional, Any, Tuple, Union
from omni_flow.data_flow.ipc_meta import IpcMeta
from omni_flow.data_flow.tmp_buffer_memory_pool.memory_pool import AllocationInfo, get_tensor_from_buffer
from omni_flow.data_flow.global_params_memory_pool.paged_memory import PagedMemory, PAGE_MEMORY_DEFAULT_KEY, get_cartesian_product
from omni_flow.data_flow.global_params_memory_pool.slots_manager import SlotsManager, LevelStorage, _INTERNAL_REQ_ID
from omni_flow.data_flow.global_params_memory_pool.layout_meta import LayoutMeta
from omni_flow.utils.utils import hash_to_int
from omni_flow.utils import logging

logger = logging.getLogger(__name__)
_dataflow_logger = logging.getLogger("omni_flow.dataflow.global_params_pool")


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
        return self.global_params_meta_manager.match_session_prefix(
            param_name,
            session_id,
            query_page_ids,
            truncate_mismatch=truncate_mismatch,
            truncate_len=truncate_len,
            check_candidate_groups=check_candidate_groups,
        )

    def acquire_session_running(
        self,
        role_name: str,
        instance_id: str,
        param_name: str,
        session_id: str,
        owner_id: str,
        ttl_ms: Optional[int] = None,
    ):
        return self.global_params_meta_manager.acquire_session_running(param_name, session_id, owner_id, ttl_ms=ttl_ms)

    def release_session_running(
        self,
        role_name: str,
        instance_id: str,
        param_name: str,
        session_id: str,
        owner_id: str,
    ) -> bool:
        return self.global_params_meta_manager.release_session_running(param_name, session_id, owner_id)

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
            slots_manager = self._get_slots_manager(param_name, "purge_session_pages")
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

    def add_session_subscriber(
        self,
        role_name: str,
        instance_id: str,
        param_name: str,
        session_id: str,
        ip: str,
        port: int,
        ipc_path: Optional[str] = None,
        role: Optional[str] = None,
    ) -> None:
        # ip/port 必须是订阅方 MemoryManager 的 ZMQ server addr（不是 role 端口），
        # 这样 publisher 才能直接向 (ip, port) 发 preload 通知。role 是订阅方角色名，
        # 用于同机多角色共用一个 MM 时 publisher 按 (ip,port,role) 区分自己。
        return self.global_params_meta_manager.add_session_subscriber(
            param_name, session_id, ip, port, ipc_path=ipc_path, role=role,
        )

    def remove_session_subscriber(
        self,
        role_name: str,
        instance_id: str,
        param_name: str,
        session_id: str,
        ip: str,
        port: int,
        ipc_path: Optional[str] = None,
        role: Optional[str] = None,
    ) -> None:
        return self.global_params_meta_manager.remove_session_subscriber(
            param_name, session_id, ip, port, ipc_path=ipc_path, role=role,
        )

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
    ) -> "LevelStorage":
        """如果 (name) 还没有 SlotsManager，则创建 SlotsManager + 一个 LevelStorage
        作为"page_count slot"。已有则原样返回先到方写入的 LevelStorage——其
        ``page_count`` 即为本 (name) 的最终容量上限。

        前提：调用方已持有 ``self.local_paged_mem_pool_lock``。

        Returns:
            LevelStorage（含 page_count、page_size、device 等元数据；
            paged_memory_list 在 sync 阶段为空，alloc 阶段才填）。
        """
        if name in self.local_paged_mem_pool_dict and \
                self.local_paged_mem_pool_dict[name].storages:
            return self.local_paged_mem_pool_dict[name].storages[0]

        # 新建 SlotsManager。这两个 callback 与 alloc_global_params 中原始版本
        # 完全一致，只是抽出来后两条路径都能复用。
        _ip, _port = self.ip, self.port

        def _public_fn_bridge(param_name, layout_id=None, page_ids=None,
                              session_id=None, start_len=None, end_len=None,
                              page_size=None):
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
            self.global_params_meta_manager.publish_pages_complete(
                param_name, _ip, _port, layout_id, page_ids,
            )
            if session_id is not None and page_ids and page_size is not None:
                _dataflow_logger.debug(
                    f"[DIAG-UPDATE-SESSION] update_session_pages param={param_name} "
                    f"session_id={session_id} page_size={page_size} "
                    f"page_ids={list(page_ids)} start_len={start_len} end_len={end_len}"
                )
                self.global_params_meta_manager.update_session_pages(
                    param_name=param_name,
                    session_id=session_id,
                    page_size=page_size,
                    page_ids=list(page_ids),
                    start_len=start_len if start_len is not None else -1,
                    end_len=end_len if end_len is not None else -1,
                )
            else:
                # 无 session_id / page_size 的 publish 是 *合法且预期* 的两种路径：
                #   1) SlotsManager._register_loop 周期性全量广播（每秒一次），用于
                #      让 meta-server 知道本地仍持有这些 layout，没有 session 语义。
                #   2) match_and_upload 在跨节点拉到 page 后向 meta-server 再注册自己
                #      为新的 provider，session 元数据由原 publisher 维护，故意不传。
                # 这两路径的 page_ids 与某条 session 的进度无关，update_session_pages
                # 本来就不应执行。降级为 DEBUG，避免日志被周期性 WARN 刷屏。
                logger.debug(
                    f"[DIAG-UPDATE-SESSION-SKIP] _public_fn_bridge skipping "
                    f"update_session_pages param={param_name} "
                    f"session_id={session_id} page_ids_len={len(page_ids) if page_ids else 0} "
                    f"page_size={page_size}"
                )

        slots_manager = SlotsManager(
            name, storage_level,
            meta_server_can_evict_fn=lambda param_name, sorted_page_ids, need_evict_count, layout_ids=None:
                self.global_params_meta_manager.evict_pages(
                    param_name, _ip, _port, sorted_page_ids, need_evict_count,
                    layout_ids=layout_ids,
                ),
            meta_server_get_fn=self._global_params_search_and_copy,
            meta_server_public_fn=_public_fn_bridge,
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
    ) -> dict:
        """两阶段协商 (name, device) 的 page_count。

        语义（替换旧的 "先到方决定 / 后到方 SHRINK" 单阶段语义）：

        * 调用方传 ``expected_member_count``（同 (name,device) 上预期成员数）与
          ``member_id``（成员唯一标识，建议 ``role_name+instance_id+device``）。
        * MM 端把 ``member_id -> proposed`` 记入 ``LevelStorage._sync_pending_members``。
          每登记一个成员就把 LevelStorage.page_count 收敛到当前所有 pending
          的最小值，然后广播。
        * 当 ``len(pending) >= expected_member_count`` 或已 finalized 时，本次调用
          立即返回 final（= LevelStorage.page_count）。
        * 否则 **阻塞** 等待其他成员到达；超时按当前已收敛值返回（兼容旧行为）。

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

        with self.local_paged_mem_pool_lock:
            level_storage = self._ensure_slots_manager_with_level_storage(
                name, proposed_page_count, page_size, device, storage_level,
            )

        # 用 LevelStorage 自身的 cond 做两阶段同步。注意：这里不要持有
        # local_paged_mem_pool_lock，避免阻塞其他 RPC handler。
        with level_storage._sync_cond:
            already_allocated = bool(level_storage.paged_memory_list)
            existing_ps = level_storage.page_size

            # 登记/刷新本成员的 proposed
            prev = level_storage._sync_pending_members.get(mid)
            level_storage._sync_pending_members[mid] = int(proposed_page_count)

            # 若已 alloc，拒绝再调整；按当前值返回（与旧版兼容）
            if already_allocated:
                final_pc = level_storage.page_count
                if proposed_page_count < final_pc:
                    logger.warning(
                        f"sync_global_params_page_count: refuse to shrink, "
                        f"PagedMemory already allocated for name={name} device={device}; "
                        f"returning current page_count={final_pc} "
                        f"(proposed={proposed_page_count} member={mid})"
                    )
                level_storage._sync_cond.notify_all()
                return {
                    "page_count": final_pc,
                    "page_size": existing_ps,
                    "was_first": False,
                    "shrunk": False,
                    "already_allocated": True,
                    "member_count": len(level_storage._sync_pending_members),
                    "expected_member_count": expected,
                    "finalized": True,
                }

            # 把 LevelStorage.page_count 收敛到当前所有 pending 的最小值。
            # 即便后续还有成员未到，先收紧也没坏处（PagedMemory 尚未分配，
            # page_count 只是个计数）。
            min_pc = min(level_storage._sync_pending_members.values())
            shrunk_this_call = (
                min_pc < level_storage.page_count
                or (prev is not None and prev != int(proposed_page_count))
            )
            level_storage.page_count = min_pc
            level_storage.total_slots = min_pc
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
            was_first = became_finalized
            shrunk = shrunk_this_call or (final_pc < int(proposed_page_count))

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
            reuse: bool = True):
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
            if name in self.local_paged_mem_pool_dict:
                if len(self.local_paged_mem_pool_dict[name].storages):
                    level_storage = self.local_paged_mem_pool_dict[name].storages[0]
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
                            else:
                                # reuse=False：page_count 必须匹配，否则清空并重建 LevelStorage。
                                if paged_memory.page_count == page_count:
                                    logger.info(f"alloc_global_params: reuse=False, page_count match, "
                                        f"name={name}, sub={sub_names_list}, slice={slice_names_list}, "
                                        f"device={device}, ptr={paged_memory.buffer.data_ptr():#x}")
                                    return {"ipc_meta": paged_memory.ipc_meta.to_dict(), "actual_page_count": page_count}
                                else:
                                    # page_count 发生变化（如 LLM 重启后 GPU 可用内存不同导致 max_total_num_tokens 改变）。
                                    # 旧的 LevelStorage 的 page_count 已不适用，需要清空并重建。
                                    logger.warning(f"alloc_global_params: reuse=False, page_count mismatch "
                                        f"(existing={paged_memory.page_count}, requested={page_count}), "
                                        f"name={name}, sub={sub_names_list}, slice={slice_names_list}, device={device}. "
                                        f"Clearing old storage and allocating a new LevelStorage with the new page_count.")
                                    level_storage.clear_paged_memory()
                                    # 重建 LevelStorage 以匹配新的 page_count
                                    new_level_storage = LevelStorage(name, page_count, page_size, device, storage_level)
                                    self.local_paged_mem_pool_dict[name].storages[0] = new_level_storage
                                    break

            self._ensure_slots_manager_with_level_storage(
                name, page_count, page_size, device, storage_level,
            )

            level_storage = self.local_paged_mem_pool_dict[name].storages[0]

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
            left_mem_list = []
            for storage in slots_manager.storages[1:]:
                for mem in storage.paged_memory_list:
                    self.unregister_tensor_from_transfer_engine(mem.sub_name_tensor_map.values())
            for mem in slots_manager.storages[0].paged_memory_list:
                mem_buf_name = (
                    mem.ipc_meta.get("buffer_name")
                    if isinstance(mem.ipc_meta, dict)
                    else mem.ipc_meta.buffer_name
                )
                if mem_buf_name not in buffer_names:
                    left_mem_list.append(mem)
            if len(left_mem_list) > 0:
                slots_manager.storages[0].clear_paged_memory()
                for mem in left_mem_list:
                    self.register_tensor_to_transfer_engine(mem.sub_name_tensor_map.values())
                    slots_manager.storages[0].add_paged_memory(mem)
            else:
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
            # alloc_global_params_storage 内部会获取 local_paged_mem_pool_lock
            self._alloc_global_params_storage_locked(role_name, instance_id, name)
            with self.local_paged_mem_pool_lock:
                if name not in self.local_paged_mem_pool_dict:
                    continue
                slots_manager = self.local_paged_mem_pool_dict[name]
                group_layout_id, layout_metas = slots_manager.storages[0].get_group_layout_id(return_layout_meta=True)
            layout_metas_dict = self.global_params_meta_manager.get_all_layouts(name)
            if group_layout_id in layout_metas_dict:
                continue
            self.global_params_meta_manager.register_layout(name, layout_metas, group_layout_id=group_layout_id)
            layout_metas_dict[group_layout_id] = layout_metas

            max_retries = 100
            retry_count = 0
            while retry_count < max_retries:
                retry_count += 1
                candidate_groups = PagedMemory.get_candidate_groups(layout_metas_dict)
                sccuess = self.global_params_meta_manager.set_layout_candidate_groups(name, candidate_groups, group_layout_ids=layout_metas_dict.keys())
                if sccuess:
                    break
                layout_metas_dict = self.global_params_meta_manager.get_all_layouts(name)
                # 检查是否有新的 layout 被注册，如果有则重新计算 candidate_groups
                new_group_layout_id, new_layout_metas = slots_manager.storages[0].get_group_layout_id(return_layout_meta=True)
                if new_group_layout_id != group_layout_id:
                    # 有新的 layout 被注册，需要重新注册
                    logger.info(f"[global_params_final_handle] New layout detected for {name}: {group_layout_id} -> {new_group_layout_id}")
                    self.global_params_meta_manager.register_layout(name, new_layout_metas, group_layout_id=new_group_layout_id)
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
                    key = str((mem.layout_meta.sub_names_list, mem.layout_meta.slice_names_list))
                    if key in dedup_map:
                        continue
                    dedup_map[key] = True
                    mem_list.append(mem)
                if not mem_list:
                    return
                # 使用 mem_list[0] 计算 slice_names_list 长度，而不是循环结束后的 mem（可能是最后一个遍历元素，不一定在 mem_list 中）
                page_count = len(mem_list[0].layout_meta.slice_names_list) / len(mem_list) * pre_level_storage.page_count * page_count_radio
                page_count = int(page_count)
                level_storage = LevelStorage(name, page_count, pre_level_storage.page_size, device, storage_level)
                for mem in mem_list:
                    cpu_mem = PagedMemory(
                        name,
                        page_count=page_count,
                        layout_meta=mem.layout_meta,
                        device=device,
                        storage_level=storage_level,
                    )
                    ipc_meta_obj = IpcMeta.from_tensor(cpu_mem.buffer, cpu_mem.buffer_name)
                    cpu_mem.set_ipc_meta(ipc_meta_obj)
                    self.register_tensor_to_transfer_engine(cpu_mem.sub_name_tensor_map.values())
                    level_storage.add_paged_memory(cpu_mem)
                slots_manager.storages.append(level_storage)

            if slots_manager.storage_level == "l1":
                if self.global_params_cpu_radio > 1.0:
                    add_level_storage(name, self.global_params_cpu_radio, "cpu", "l2")
            if slots_manager.storage_level in ["l1", "l2"]:
                if self.global_params_ssd_radio > 1.0:
                    add_level_storage(name, self.global_params_ssd_radio, "ssd", "l3")

    def alloc_global_params_storage(self,  
            role_name, instance_id,
            name):
        with self.local_paged_mem_pool_lock:
            self._alloc_global_params_storage_locked(role_name, instance_id, name)

    def alloc_global_params_by_page_ids(self,  
            role_name, instance_id, 
            name, paged_hash_ids, alloc_num: int = 0,
            last_page_need_copy=False,
            req_id: Optional[str] = None,
            session_id: Optional[str] = None) -> Tuple[List[int], List[int]]:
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
            return
        # BUG-27 FIX: 写路径（alloc 后会 publish new page_id）下，COW 产生的 copy_slot
        # 不能预绑 page_ids[-1]——否则 publish(copy_slot, new_page_id) 会因
        # ref.page_id != new_page_id 被 SlotsManager.publish 忽略。
        matched_page_ids, ret_slots = slots_manager.match_or_alloc(
            paged_hash_ids, alloc_num=alloc_num,
            last_page_need_copy=last_page_need_copy,
            req_id=req_id,
            copy_slot_keep_old_page_id=False,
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
        logger.debug(f"Allocating pages for decode: req_ids={req_ids}")
        slots_manager = self._get_slots_manager(name, "alloc_global_params_page_for_decode")
        if slots_manager is None:
            return
        page_size = slots_manager.page_size
        need_slot_count = []
        for req_id, need_len, alloc_len in zip(req_ids, need_lens, alloc_lens):
            need_slot_count.append(math.ceil(need_len / page_size) - math.ceil(alloc_len / page_size))
        # Decode 阶段只分配新空 slot，不匹配已有 page_id。
        # 按 req_id 逐个调用 match_or_alloc，使每个 slot 的 compute_ref_ids 直接包含
        # 对应的 req_id，release_tmp_cache 可精确按 req_id 释放引用。
        ret_slots = []
        for req_id, need_slot in zip(req_ids, need_slot_count):
            if need_slot <= 0:
                continue

            # ── 幂等缓存查找：同 req_id 同 need_slot 重试直接返回已分配结果 ──────
            # 避免在网络重试/客户端重发场景下重复调用 match_or_alloc，
            # 防止 slot 被重复预留、L1 容量浪费、compute_ref_ids 无界增长。
            cache_key = (role_name, instance_id, session_id, req_id) if req_id is not None else None
            if cache_key is not None:
                with self.global_params_rid_record_lock:
                    cached = self._gp_cache_lookup(cache_key, name, ())
                if cached is not None and len(cached.new_slots) == need_slot:
                    _dataflow_logger.debug(
                        f"[alloc_global_params_page_for_decode] cache hit: "
                        f"req_id={req_id} name={name} need_slot={need_slot}"
                    )
                    ret_slots.extend(cached.new_slots)
                    continue

            _, slots_for_req = slots_manager.match_or_alloc(
                [], alloc_num=need_slot, req_id=req_id
            )
            ret_slots.extend(slots_for_req)
            # 将本次分配的 slots 记录到 global_params_rid_record，
            # 供 release_tmp_cache 按 req_id 统一释放引用
            if slots_for_req and cache_key is not None:
                record = GlobalParamsAllocRecord(
                    name=name,
                    paged_hash_ids=(),
                    matched_slots=(),
                    new_slots=tuple(slots_for_req),
                )
                with self.global_params_rid_record_lock:
                    self._gp_cache_insert(cache_key, record)
        return ret_slots

    def publish_global_params(self,
            role_name, instance_id,
            name, session_id, req_id,
            page_ids, slots,
            prefix_len, end_len,
            writer_device_key=None,):
        """
        Publish finished request information

        Args:
            session_id: Request ID
            kv_len: KV cache length
            writer_device_key: BUG-PD-CROSS-DEV. Client 视角的 device 提示
                （"device:<phys>" / "cuda:<phys>" / int），告知 MM 这些 slot 的
                真数据写在哪张物理卡上。多 device 共享 LevelStorage 时，COW /
                PREFIX-SYNC 必须按这个 hint 选镜像主源。单 device 部署可省略。
        """
        logger.debug(f"Publishing finished request: session_id={session_id}, prefix_len={prefix_len}")
        slots_manager = self._get_slots_manager(name, "publish_global_params")
        if slots_manager is None:
            return
        slots_manager.publish(
            slots, page_ids,
            session_id=session_id, prefix_len=prefix_len, end_len=end_len,
            writer_device_key=writer_device_key,
        )

        # 通知订阅者（排除自己）进行预加载，由常驻线程池执行 fire-and-forget。
        self._submit_notify(name, session_id, prefix_len, end_len, publisher_role=role_name)

    def publish_global_params_partial(self,
            role_name, instance_id,
            name, session_id, req_id,
            page_ids, slots,
            sub_names_list,
            prefix_len, end_len,
            writer_device_key=None,
            slice_names_list=None,):
        """分层/分片发布：只发布 ``page_ids`` 中 ``sub_names_list``（+ 可选
        ``slice_names_list``）所指的那部分数据。

        「分层」在此被一般化为「sub_name 组合的子集」：kv_cache 的完整 layout 为
        ``sub_names_list = [sub_names, layer_ids]``，其笛卡尔积即全部
        (sub_name, layer) 组合；一次分层发布传入的 ``sub_names_list`` 只覆盖其中
        若干组合（如 ``[['k','v'], ['3']]`` 即第 3 层的 k、v 两个组合）。因此本方法
        不额外暴露 ``layer_ids`` —— 复用既有 ``sub_names_list`` 表达「本次发布了哪些
        组合」，与 alloc / get_global_params 的入参形状保持一致。

        与 :meth:`publish_global_params` 的差异：
          * **不写本地 slot→page 映射**（那是 role 循环整量 publish 的职责，见下方
            正文注释）；分层发布只做 meta 侧 pprov 累加；
          * meta 侧调用 ``publish_pages_partial`` 而非完整 publish —— 把本次组合累加
            到 partial-provider 集合，直到某 page 凑齐**完整 layout 的全部组合**才由
            Lua 原子晋升为完整副本（``session_id=None``，**不写 session**——session 的
            完整 page 链由 role 循环整量 publish 独占维护）；
          * **每次 partial 发布都发 preload 通知**，且**携带本轮组合键 ``sub_keys``**
            （receiver 驱动的逐层增量 preload）：订阅端据 ``sub_keys`` 与本地 layout 求交，
            增量拉取本轮新增的层/head 组合，在本地账本聚齐完整 layout 即 page ready。
            pprov→cprov 晋升逻辑保留，但只用于跨 rank candidate_groups 完整性兜底，
            **不再是 preload 的触发条件**。

        Args:
            sub_names_list: 本次发布覆盖的 sub_name 组合（``List[List[str]]``）。
            其余参数语义同 :meth:`publish_global_params`。
        """
        slots_manager = self._get_slots_manager(name, "publish_global_params_partial")
        if slots_manager is None:
            return

        # 从 sub_names_list 推导本次发布的「组合键」，并从本地完整 layout 推导晋升
        # 阈值（完整 layout 的组合总数）。
        # 注意：这里 **不** 调用 slots_manager.storages[0].publish 写本地 slot→page
        # 映射——那是 role 循环整量 publish 的职责（同步、在 prefill 关键路径上完成）。
        # 分层发布可能由后台 worker 异步执行、slots 捕获于更早时刻，若在此重写本地
        # slot→page，会与 role 循环的同步 publish 及下一轮对同 slot 的复用竞争，破坏
        # KV（实测多轮对话第二轮输出退化为重复串）。分层发布只做 meta 侧 pprov 累加。
        sub_keys = self._sub_names_list_to_keys(sub_names_list, slice_names_list)
        total_sub_keys = self._full_layout_sub_key_count(name)
        if not sub_keys or total_sub_keys <= 0:
            logger.warning(
                f"[publish_partial] name={name} cannot derive sub_keys/total "
                f"(sub_keys={sub_keys} total={total_sub_keys}); skip meta publish"
            )
            return

        # 1. meta 侧分片发布（凑齐才晋升）。
        #    注意：这里 **不** 联动写回 session page List——session 的完整 page 链
        #    由 role 循环的整量 publish（sglang_backend，CP-agnostic，写全量连续
        #    page）权威维护。分片发布只负责「按 (page_id, layout_id) 注册 provider +
        #    凑齐晋升」。若在此写 session，会有两个问题：
        #      1) CP 下本 rank 只持有轮询过滤后的**非连续** page 子集，而 session
        #         写回的 index 计算（_compute_session_page_args）假设 page 连续、从
        #         start_len 起编号，非连续子集会把 page 写到错误的 List 下标、污染
        #         total_len；
        #      2) 与 role 循环的 session 写回重复。
        #    因此传 session_id=None（纯 provider 注册路径）。接收端预取时：session
        #    page 链读 role 循环写的记录，provider 读这里晋升写的 cprov，二者独立。
        layout_id = slots_manager.storages[0].get_group_layout_id()
        promoted = self.global_params_meta_manager.publish_pages_partial(
            name, self.ip, self.port, layout_id,
            list(page_ids), sub_keys, total_sub_keys,
            session_id=None,
        )

        # 2. **每次 partial 发布都通知**（携带本轮组合键 sub_keys），不再只在晋升时通知。
        #    这是逐层增量 preload 的关键：发布端逐层发布→逐层通知，订阅端据 sub_keys 增量
        #    拉本轮新增的层/组合、在本地账本聚齐即 page ready（完整性判定迁到订阅端）。
        #    发布端的 pprov→cprov 晋升逻辑**保留**（用于跨 rank candidate_groups 完整性兜底
        #    与其它下游 provider 匹配），但**不再是 preload 的触发条件**。
        #    _submit_notify 的批处理窗口会把窗口内多层通知按 [start,end] 取并集、sub_keys
        #    取并集，合并成对每个订阅者的单个请求，避免逐层拆成 27 次 HTTP。
        promoted_count = sum(1 for ok in promoted.values() if ok)
        logger.info(
            f"[publish_partial][{name}] session={session_id} req={req_id} "
            f"lid={layout_id} pages={len(page_ids)} sub_keys={sub_keys} "
            f"total_members={total_sub_keys} promoted={promoted_count}/{len(page_ids)}"
        )
        # 逐层通知：带本轮 sub_keys（订阅端增量拉取本轮组合）。
        self._submit_notify(name, session_id, prefix_len, end_len,
                            publisher_role=role_name, sub_keys=sub_keys)

    @staticmethod
    def _sub_names_list_to_keys(sub_names_list, slice_names_list=None) -> List[str]:
        """把 ``sub_names_list``（+ 可选 ``slice_names_list``）展开为稳定「组合键」列表。

        - 纯 sub 轴（slice=None）：``[['k','v'], ['3']]`` → ``['k\\x1f3', 'v\\x1f3']``。
          用 \\x1f（单元分隔符）连接各轴取值。
        - 含 head 轴（slice_names_list 非空）：把 sub 段与 slice 段用 \\x1e（记录分隔符）
          再连接，得三维联合组合键 ``sub段\\x1e slice段``。例如
          ``[['k','v'],['3']]`` × ``[['h0']]`` → ``['k\\x1f3\\x1eh0', 'v\\x1f3\\x1eh0']``。
          slice 为空/为 None 时退化为纯 sub 组合（向后兼容旧调用与无 head 轴的布局）。
        """
        sub_names_list = _normalize_names_list(sub_names_list)
        sub_combos = get_cartesian_product(sub_names_list)
        sub_keys = ["\x1f".join(map(str, c)) for c in sub_combos]
        sl = _normalize_names_list(slice_names_list) if slice_names_list else None
        if not sl:
            return sub_keys
        slice_combos = get_cartesian_product(sl)
        slice_keys = ["\x1f".join(map(str, c)) for c in slice_combos]
        return [f"{sk}\x1e{slk}" for sk in sub_keys for slk in slice_keys]

    def _full_layout_sub_key_count(self, name: str) -> int:
        """本地完整 layout 的组合键总数（晋升阈值）。

        kv_cache 的完整 layout 是一组 PagedMemory（每个 (sub_name, layer) 对是一个
        独立 PagedMemory，如 k_buffer/0、v_buffer/0、k_buffer/1 …），因此组合键总数
        = 所有 PagedMemory 各自 sub_names_list 笛卡尔积组合的并集大小。
        """
        keys = self._collect_local_sub_keys(name)
        return len(keys) if keys is not None else 0

    def _collect_local_sub_keys(self, name: str) -> Optional[Dict[str, Tuple[str, ...]]]:
        """遍历本地 ``name`` 全部 PagedMemory，收集「联合组合键 → sub 组合元组」并集。

        组合键编码与 :meth:`_sub_names_list_to_keys` 一致：含 head 轴时是
        ``sub段\\x1e slice段``（三维 (sub_name, layer, head-slice)）；无 slice 布局退化为纯
        sub 组合。**value 只存 sub 段的组合元组**（供 :meth:`_combo_keys_to_sub_names_list`
        还原 ``sub_names_list``——slice 段不参与 get_global_params 入参，由本地 PagedMemory
        身份隐式匹配）。不存在 / 无 layout 时返回 ``None``。
        """
        with self.local_paged_mem_pool_lock:
            sm = self.local_paged_mem_pool_dict.get(name)
            if sm is None or not sm.storages or not sm.storages[0].paged_memory_list:
                return None
            layout_axes = [
                (mem.layout_meta.sub_names_list, mem.layout_meta.slice_names_list)
                for mem in sm.storages[0].paged_memory_list
            ]
        combos: Dict[str, Tuple[str, ...]] = {}
        for snl, sll in layout_axes:
            if not snl:
                continue
            sub_combos = list(get_cartesian_product(_normalize_names_list(snl)))
            sl = _normalize_names_list(sll) if sll else None
            slice_combos = list(get_cartesian_product(sl)) if sl else [None]
            for sub_combo in sub_combos:
                sub_seg = "\x1f".join(map(str, sub_combo))
                sub_tuple = tuple(sub_combo)
                for slice_combo in slice_combos:
                    if slice_combo is None:
                        combos[sub_seg] = sub_tuple
                    else:
                        slice_seg = "\x1f".join(map(str, slice_combo))
                        combos[f"{sub_seg}\x1e{slice_seg}"] = sub_tuple
        return combos or None

    @staticmethod
    def _combo_keys_to_sub_names_list(
        combo_keys: List[str],
        combo_map: Dict[str, Tuple[str, ...]],
    ) -> Optional[List[List[str]]]:
        """把一组「联合组合键」还原成 ``get_global_params`` 可用的 ``sub_names_list``。

        ``combo_map`` 是 :meth:`_collect_local_sub_keys` 的 ``{key: sub组合元组}``——
        value 只含 **sub 段**（slice 不进 ``get_global_params`` 入参，由本地 PagedMemory
        身份隐式匹配）。因此本方法只还原 sub 轴：取每个 key 对应的 sub 组合元组，按轴
        聚合各轴取值并保序去重，得 ``[[轴0取值...], [轴1取值...]]``。

        规整性校验：还原出的 sub_names_list 的**笛卡尔积**必须等于**输入 keys 去掉 slice
        段后的 sub 段集合**（同一 sub 段可能对应多个 slice 的 key，去重后比较）。不规整
        （笛卡尔积 != 输入 sub 段集合）→ 返回 None，调用方退回整量拉。

        对 kv_cache：逐层发布一批 combo 是「全部 sub_name × 单层 ×（若干 head-slice）」，
        还原出 ``[[k,v],[L]]``——正好只拉该层（本地所有 slice 由 PagedMemory 覆盖）。
        """
        if not combo_keys:
            return None
        tuples = [combo_map[k] for k in combo_keys if k in combo_map]
        if not tuples:
            return None
        naxis = len(tuples[0])
        axes: List[List[str]] = [[] for _ in range(naxis)]
        seen: List[set] = [set() for _ in range(naxis)]
        for t in tuples:
            if len(t) != naxis:
                return None
            for i, v in enumerate(t):
                if v not in seen[i]:
                    seen[i].add(v)
                    axes[i].append(v)
        # 校验：还原的 sub_names_list 笛卡尔积 == 输入 keys 的**不同 sub 段**集合。
        # 输入 key 形如 ``sub段\x1e slice段``（无 slice 时就是 sub段本身）；取 \x1e 前缀。
        input_sub_segs = {k.split("\x1e", 1)[0] for k in combo_keys}
        import itertools as _it
        prod = {"\x1f".join(map(str, c)) for c in _it.product(*axes)}
        if prod != input_sub_segs:
            return None
        return [list(a) for a in axes]

    def _preload_ledger_entry(self, name: str, session_id: str, page_id: int):
        """取/建某 (name, session, page) 的分层 preload 账本条目（带全局锁保护）。

        条目：``{"loading": set(combo_key), "loaded": set(combo_key),
                 "cond": threading.Condition}``。loading=正在拉、loaded=已拉完。
        当 loaded 覆盖本地完整 layout 的全部组合 → 该 page ready。
        """
        led = getattr(self, "_preload_recv_ledger", None)
        if led is None:
            with self.local_paged_mem_pool_lock:
                led = getattr(self, "_preload_recv_ledger", None)
                if led is None:
                    led = {}
                    self._preload_recv_ledger = led
                    self._preload_recv_ledger_lock = threading.Lock()
        key = (name, session_id, int(page_id))
        with self._preload_recv_ledger_lock:
            e = led.get(key)
            if e is None:
                e = {"loading": set(), "loaded": set(),
                     "cond": threading.Condition(), "waiters": 0}
                led[key] = e
                # 有界：防止长跑泄漏（session 结束不显式清理时的兜底）。
                # 只淘汰既无在途 loading、又无 join 等待者的空闲条目——否则孤立掉
                # 正在加载或正在 wait_kv_pages_ready 上等待的条目，会让等待者永等旧
                # cond（settle/notify 落在新条目上）。全部繁忙则本轮不淘汰。
                if len(led) > 200000:
                    for k, v in led.items():
                        if k is not key and not v["loading"] and not v["waiters"]:
                            led.pop(k)
                            break
            return e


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

        Returns:
            Dict[sub_name, torch.Tensor] 参数视图。
        """
        # 获取并发限制信号量（阻塞直到有空闲槽位）
        self._get_global_params_semaphore.acquire()
        try:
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
            )
        finally:
            self._get_global_params_semaphore.release()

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
        ) -> Dict[str, torch.Tensor]:
        """get_global_params 的实际实现（由 get_global_params 调用，受信号量保护）。"""
        slots_manager = self._get_slots_manager(name, "get_global_params")
        if slots_manager is None:
            return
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
            f"page_ids={page_ids} start_len={start_len} end_len={end_len} "
            f"last_page_need_copy={last_page_need_copy} sub_names_list={sub_names_list}"
        )
        matched_page_ids, ret_slots, tensor_map = slots_manager.match_or_alloc(
            page_ids, alloc_num=0,
            last_page_need_copy=last_page_need_copy,
            return_alloc_info=True,
            sub_names_list=sub_names_list,
            req_id=req_id,
        )

        # match_or_alloc 已将 req_id 写入每个 ret_slot 的 compute_ref_ids。
        # 必须立即记录到 global_params_rid_record，以便 release_tmp_cache 能通过
        # req_id 精确释放引用；否则 compute_ref_ids 永久持有 req_id，槽永不可驱逐。
        if req_id is not None and ret_slots:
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
            err_msg = f"ERROR {name} {session_id} not find {page_ids[len(matched_page_ids):]}"
            logger.info(err_msg)
            slots_manager.free_slots(ret_slots, req_id)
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
            writer_device_key=None,):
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
                # 过滤 new_page_ids：残页续写时，dirty key 会同时出现在 page_ids[0] 和 new_page_ids[0] 中，
                # 此时 new_page_ids[0] 对应的 page 会通过 copy 逻辑写入，不需要额外分配新槽。
                existing_page_id_set = set(page_ids[:1])  # 只排除残页 key（page_ids[0]）
                new_page_ids = [pid for pid in new_page_ids if pid not in existing_page_id_set]
                # BUG-27/36 FIX: 判定 partial_in_place：
                #   - 已匹配旧残页（need_copy_last=True）
                #   - 且 new_page_ids 非空（至少 1 个，表示当前残页的新 dirty key 版本）
                # 推广：跨页场景（new_page_ids 含多页）也要 partial_in_place，因为 copy_slot 的
                # write 逻辑已把 [0:offset_in_first)+[offset_in_first:page_size) 完整填成 new_page_ids[0]
                # 对应页的数据；后续整页槽（ret_slots[1:]）对应 new_page_ids[1:]。
                # 原来只有单页 partial_in_place 会漏把 copy_slot publish，new_slots=ret_slots[1:]
                # 中第一个槽实际上只写了尾部数据（代表下一页），与 new_page_ids[0] 语义不符 →
                # get_global_params 后续 match 该 page_id 读到脏数据 / miss。
                if need_copy_last and len(new_page_ids) >= 1:
                    partial_in_place = True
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
            ret_matched_page_ids, ret_slots, tensor_map = slots_manager.match_or_alloc(
                match_page_ids,
                alloc_num=_alloc_num_for_match,
                last_page_need_copy=need_copy_last,
                return_tensor=True,
                sub_names_list=None,
                req_id=req_id,
                copy_slot_keep_old_page_id=False,
            )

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
                slots_manager.publish(
                    publish_slots, list(new_page_ids),
                    session_id=session_id,
                    prefix_len=start_idx,
                    end_len=start_idx + (extend_len or 0),
                    writer_device_key=writer_device_key,
                )
                slots_manager.free_slots(publish_slots, req_id)
                new_slots = []  # 无单独计算的新分配槽
            else:
                new_slots = ret_slots[len(match_page_ids):]
                # publish 只建立 page_id→slot 映射，不释放引用
                slots_manager.publish(new_slots, new_page_ids, session_id=session_id, prefix_len=start_idx, end_len=start_idx + (extend_len or 0), writer_device_key=writer_device_key)
                # 新分配的 slot 用 req_id 申请，publish 完毕后显式释放引用
                if new_slots:
                    slots_manager.free_slots(new_slots, req_id)

                # 当残页续写仍不满一页时，copy_slot 对应的 dirty page 需要 release compute_ref
                # 同时需要更新 session 的 total_len（因为 new_page_ids 为空，上面的 publish 不会更新）
                if need_copy_last and len(new_page_ids) == 0 and len(match_page_ids) > 0:
                    # copy_slot 在 ret_slots[0]，publish 建立映射后显式释放其 _INTERNAL_REQ_ID 引用
                    slots_manager.publish(
                        ret_slots[:1], match_page_ids[:1],
                        session_id=session_id,
                        prefix_len=start_idx,
                        end_len=start_idx + (extend_len or 0),
                        writer_device_key=writer_device_key,
                    )
                    slots_manager.free_slots(ret_slots[:1], req_id)

            if start_idx % page_size != 0 and len(page_ids) > 0:
                # 旧残页已经被 match_or_alloc copy 到新槽，原槽不再需要，释放
                # page_ids 为空时（session 首次写入），无旧槽需释放
                slots_manager.free_page_ids([page_ids[0]], req_id)

            # 当残页续写仍不满一页时（new_page_ids 为空），copy_slot 对应的 dirty page 需要被更新
            # 此时 match_or_alloc 内部的 copy 逻辑已经更新了 page_id → copy_slot 映射，
            # 但需要把 copy_slot 对应的 page_id 也记录到 session_info 中
            final_new_page_ids = list(new_page_ids)
            if need_copy_last and len(new_page_ids) == 0 and len(match_page_ids) > 0:
                # 残页续写仍不满一页：copy_slot 对应 match_page_ids[0]（dirty page）
                final_new_page_ids = [match_page_ids[0]]

            _dataflow_logger.debug(
                f"append_to_global_parameters: param_name={param_name}, session_id={session_id}, "
                f"start_idx={start_idx}, extend_len={extend_len}, page_size={page_size}, "
                f"new_page_ids={new_page_ids}, final_new_page_ids={final_new_page_ids}, "
                f"match_page_ids={match_page_ids}, need_copy_last={need_copy_last}, "
                f"partial_in_place={partial_in_place}, ret_slots={ret_slots}, "
                f"replace_start_len={math.floor(start_idx/page_size)*page_size}, "
                f"replace_end_len={start_idx+extend_len}"
            )

        logger.debug(f"Appending to global parameters: param_name={param_name}, session_id={session_id}")

        # 通知订阅者（排除自己）进行预加载，由常驻线程池执行 fire-and-forget。
        self._submit_notify(param_name, session_id, start_idx, start_idx + extend_len, publisher_role=role_name)

        return {}

    def release_global_cache(self,  
            role_name, instance_id, 
            session_id):
        """Release global cache"""
        logger.info("Releasing global cache")

    def _get_global_params_default_page_keys(self, session_id, page_size, prefix_len, extend_len):
        cur_time = time.time()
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
                page_keys.append(hash_to_int(f"{session_id}_{cur_time}_{i}_dirty", "uint64"))
            else:
                page_keys.append(hash_to_int(f"{session_id}_{cur_time}_{i}", "uint64"))
        return page_keys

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

    def _global_params_search_and_copy(self, page_ids:List[int], slot_ids:List[int], name:str, paged_memory_info, tensor_map:Dict[str, torch.Tensor], layout_ids: Optional[List[str]] = None):
        ret = self.global_params_meta_manager.get_page_providers(
            param_name=name,
            page_ids=page_ids,
            acquire_lock=True,
            layout_ids=layout_ids,
        )
        # DIAG: log Redis 反查到的 (page_id → providers) 映射 ——
        # 用于和 [DIAG-PUB] 那行做交叉对比，确认 lookup 拿到的 (ip, port)
        # 是不是当前还活着的 publisher。如果 lookup 命中的是上一次进程留下的
        # 老 (ip, port)，那就是 Redis 残留导致 batch_copy 路由错误。
        _provider_summary = {
            pid: (
                self._normalize_provider_to_lid_ip_list(info)
                if info is not None else None
            )
            for pid, info in ret.items()
        }
        logger.info(
            f"[DIAG-LOOKUP] _global_params_search_and_copy param={name} "
            f"requester=({self.ip}:{self.port}) "
            f"page_ids={list(page_ids)} providers={_provider_summary}"
        )
        page_id_to_slot_id_map = {pid: sid for pid, sid in zip(page_ids, slot_ids)}

        # 一遍遍历 ret：同时收集所有 lid、构建 send_request_data 和 page_id_to_ip_ports。
        # lid_to_layout 懒加载：首次见到某个 lid 时才查询 Redis，避免重复查询。
        lid_to_layout: Dict[str, Any] = {}
        page_id_to_ip_ports = defaultdict(list)
        send_request_data = defaultdict(dict)

        for page_id, info in ret.items():
            if info is None:
                continue
            assert page_id in page_id_to_slot_id_map
            slot_id = page_id_to_slot_id_map[page_id]

            for lid, ip_port in self._normalize_provider_to_lid_ip_list(info):
                # 懒加载 layout 定义
                if lid not in lid_to_layout:
                    layout_def = self.global_params_meta_manager.get_layout(
                        param_name=name, layout_id=lid
                    )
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
                _full_slice_key: Tuple = (PAGE_MEMORY_DEFAULT_KEY,)
                data_ptr = {}
                for lm in layout_def_list:
                    sub_names_list = lm.sub_names_list  # List[List[str]]
                    for combine in get_cartesian_product(list(sub_names_list)):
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
                        for rank, t in enumerate(tensor_list):
                            key = _encode_data_ptr_key(
                                (tuple(combine), _full_slice_key, rank)
                            )
                            # data_ptr 字典需要跨进程通过 JSON 序列化发送,JSON 不允许
                            # tuple 作为 key —— 编码为 JSON 字符串,receiver 解码后
                            # 恢复成 tuple 再去 local_tensor_map 里 lookup。
                            data_ptr[key] = {
                                "data_ptr": t.data_ptr(),
                                "nbytes":   t.nbytes,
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
                sub_names_tuple = tuple(_all_sub_rows)
                sub_slice_tuple = _full_slice_key

                send_request_data[(ip, port)][page_id] = {
                    "sub_names_tuple": sub_names_tuple,
                    "sub_slice_tuple": sub_slice_tuple,
                    "slot_id": slot_id,
                    "data_ptr": data_ptr,
                }
                if (ip, port) not in page_id_to_ip_ports[page_id]:
                    page_id_to_ip_ports[page_id].append((ip, port))

        tasks = []
        task_peers = []  # 与 tasks 一一对应，用于失败时区分是哪个 peer
        # kvbm transfer/context.rs 模式：先 issue 再 poll 完成。send_request 是
        # async def，仅创建 coroutine 并不发包；若等到 callback 里才 gather，所有
        # 跨机 RDMA/HTTP 都被推迟到那一刻才起飞。这里用 run_coroutine_threadsafe
        # 立即把每个 peer 的请求调度到 http_server 事件循环——请求即刻在途，与
        # 其余 descriptor 构建、以及 get_fn 返回到 callback 之间的 caller 处理重叠。
        _eager_loop = self.http_server.loop
        _eager = _eager_loop is not None and _eager_loop.is_running()
        for (ip, port), v in send_request_data.items():
            logger.info(f"rpc_call_map: {ip} {port} {v}")
            coro = self.http_server.send_request(
                host=ip,
                port=port,
                path="/request",
                # 服务端 _handle_request 从 request_data 顶层读取 role_name /
                # instance_id，再用 **params 调到 method —— 因此 role_name /
                # instance_id 必须放在顶层，不能再放进 params，否则会触发
                # "got multiple values for argument 'role_name'" TypeError。
                json_data={
                    "method": "batch_copy",
                    "role_name": self.role_name,
                    "instance_id": f"{self.ip}:{self.port}",
                    "params": {
                        "name": name,
                        "page_info_map": v,
                        "ip": self.ip,
                        "port": self.port,
                        "te_session_id": self.transfer_engine.get_session_id()
                    }
                },
                # 远程 upload 超时：曾被压到 1s 让 caller 在 stale Redis 注册时
                # 快速降级为 L1 MISS（BUG-32），但 1s 比首次 mooncake QP 冷启动 +
                # 数十页 RDMA WRITE 都短，会把活节点的合理慢路径误判为失败，
                # 触发 caller 的 fallback 走 "未传输的 KV" 跑空，下游 SglangBackend
                # 的 patch_req_info 断言 input_ids==0 直接把 Ray actor 干崩。
                # 升到 30s 给跨机大块传输充足余量；真正死节点会在 ZMQ socket 层
                # （connect refused / RST）很快出错，仍然能快速降级，不会等满 30s。
                http_timeout=30.0,
                # BUG-32 FIX: 返回 error dict 而非抛异常，统一由 gather
                # (return_exceptions=True) 处理，保证单个 peer 不可达不
                # 阻断整个 alloc 流程。
                return_error=True,
            )
            if _eager:
                # concurrent.futures.Future——请求已在事件循环里跑起来。
                task = asyncio.run_coroutine_threadsafe(coro, _eager_loop)
            else:
                task = coro
            tasks.append(task)
            task_peers.append((ip, port))

        # BUG-32 FIX: page_id_to_ip_ports.keys() 要在 callback 内根据实际
        # 拉取结果裁剪。由于 meta_server_get_fn 必须先返回 match_page_ids，
        # callback 后置运行，我们让 match_page_ids 变成可变 list，callback
        # 内把失败的 page_id 通过引用改成 None——调用方处理 None 跳过。
        match_page_ids_mut = [pid for pid in page_id_to_ip_ports.keys()]
        # ip_ports → 它关联的 page_ids 的索引列表（方便失败时批量置 None）
        peer_to_pid_indices: Dict[Tuple[str, int], List[int]] = defaultdict(list)
        for idx, pid in enumerate(match_page_ids_mut):
            for ipp in page_id_to_ip_ports[pid]:
                peer_to_pid_indices[ipp].append(idx)

        def callback(stream):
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

            # BUG-32 FIX: 对每个失败的 peer，把它承载的所有 page_id 标记为
            # None；调用方 match_and_upload 检查 matched_pid is None 时跳过。
            # 这样 Redis 里的旧/死节点注册只是使对应 page_id 降级为 L1 MISS。
            if results is not None:
                for peer, res in zip(task_peers, results):
                    failed = False
                    if isinstance(res, Exception):
                        logger.warning(
                            f"[_global_params_search_and_copy] batch_copy to "
                            f"peer={peer} failed: {type(res).__name__}: {res}; "
                            f"caller will fall back to local alloc"
                        )
                        failed = True
                    elif isinstance(res, dict) and res.get("error"):
                        logger.warning(
                            f"[_global_params_search_and_copy] batch_copy to "
                            f"peer={peer} returned error: {res.get('error')}; "
                            f"caller will fall back to local alloc"
                        )
                        failed = True
                    if failed:
                        for pid_idx in peer_to_pid_indices.get(peer, []):
                            match_page_ids_mut[pid_idx] = None

            self.global_params_meta_manager.release_page_provider_lock(
                param_name=name,
                page_providers=ret,
            )

        return match_page_ids_mut, callback

    def batch_copy(self,
            role_name, instance_id,
            name, ip, port,
            te_session_id, page_info_map: Dict[str, Any]):
        with self.local_paged_mem_pool_lock:
            if name not in self.local_paged_mem_pool_dict:
                assert False, f"batch_copy: {name} not in self.local_paged_mem_pool_dict"
            else:
                slots_manager = self.local_paged_mem_pool_dict[name]

        search_info = {}
        for page_id_raw, page_info in page_info_map.items():
            # JSON 序列化后 dict key 统一为字符串，而 SlotsManager 内部使用 int page_id，
            # 必须在此处转换，否则 search_for_transfer 找不到对应槽（int ≠ str 不相等）。
            page_id = int(page_id_raw)
            search_info[page_id] = {
                "sub_names_tuple": page_info["sub_names_tuple"],
                "sub_slice_tuple": page_info["sub_slice_tuple"],
            }
        # DIAG: 进入 batch_copy 时立刻 dump 本地 slots_manager 的 page_id_to_slot
        # 全量 keys。如果该集合不包含请求的 page_ids，但发布该 page 的 publisher
        # 是同一个 (ip, port) 的 MM 实例，就说明：
        #   - 要么 publisher 和 receiver 不是同一个 MM 进程（Redis 里 page-provider
        #     的 (ip, port) 注册到了上一次启动的 stale 端口）
        #   - 要么 publish_pages_complete 写 Redis 之前 page_id_to_slot 就被清空
        # 通过 [MM-STARTUP] / [DIAG-PUB] / [DIAG-LOOKUP] 三条日志做交叉验证。
        _local_pid_keys: List[int] = []
        try:
            for storage in slots_manager.storages:
                _local_pid_keys.extend(list(storage.page_id_to_slot.keys()))
        except Exception:
            pass
        logger.info(
            f"[DIAG-RECV] batch_copy receiver=({self.ip}:{self.port}) "
            f"sender_role={role_name} sender_instance={instance_id} "
            f"name={name} requested_page_ids={list(search_info.keys())} "
            f"local_page_id_to_slot_size={len(_local_pid_keys)} "
            f"local_page_id_to_slot_keys={_local_pid_keys[:20]}"
            f"{'...' if len(_local_pid_keys) > 20 else ''}"
        )
        local_page_id_tensor_map, level_storage_slot, transfer_task_id = \
            slots_manager.search_for_transfer(search_info)

        # search_for_transfer 已给命中的 source slot 打上 uploading_task_ids 标记，
        # 必须在所有退出路径（断言失败 / RDMA 抛异常 / 正常完成）下配对清除，
        # 否则该 slot 会因 can_evict() 永远为 False 而永久不可驱逐。
        try:
            buffers = []
            peer_buffer_addresses = []
            lengths = []
            for page_id_raw, page_info in page_info_map.items():
                page_id = int(page_id_raw)
                data_ptr = page_info["data_ptr"]
                assert page_id in local_page_id_tensor_map, \
                    f"batch_copy: page_id={page_id} not found in local tensor map; " \
                    f"available={list(local_page_id_tensor_map.keys())}"
                local_tensor_map = local_page_id_tensor_map[page_id]
                for key_str, tensor_info in data_ptr.items():
                    # sender 把 tuple key 编码为 JSON 字符串以便跨进程 JSON 序列化；
                    # 这里解码回 tuple-of-tuple 后再去 local_tensor_map 里 lookup。
                    key = _decode_data_ptr_key(key_str)
                    assert key in local_tensor_map, f"{key} not in {local_tensor_map.keys()}"
                    local_tensor = local_tensor_map[key]
                    assert tensor_info["nbytes"] == local_tensor.nbytes
                    buffers.append(local_tensor.data_ptr())
                    peer_buffer_addresses.append(tensor_info["data_ptr"])
                    lengths.append(tensor_info["nbytes"])

            ret = self.transfer_engine.batch_transfer_sync(
                session_id=te_session_id,
                buffers=buffers,
                peer_buffer_addresses=peer_buffer_addresses,
                lengths=lengths,
            )
        finally:
            slots_manager.free_for_transfer(level_storage_slot, task_id=transfer_task_id)
        if ret < 0:
            return ret
        else:
            return 0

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
        sub_keys: Optional[List[str]] = None,
    ) -> None:
        """接收预加载请求，立即返回；实际加载工作由后台工作线程异步完成。

        调用方（通常是远端 MemoryManager 的 publish/append 触发通知）无需等待结果。
        若队列已积压过多任务（超过 ``_PRELOAD_QUEUE_WARN_SIZE``），记录警告但仍继续入队，
        不丢弃请求，避免下游命中缺失。

        Args:
            name:           全局参数名，与 get_global_params 保持一致。
            session_id:     会话 ID。
            sub_names_list: 需要预加载的 sub_names 列表（None 表示全量）。
            page_ids:       指定 page_id 列表（None 表示由 session 元数据决定）。
            start_len:      页内起始 token 偏移（None 表示从 0 开始）。
            end_len:        页内结束 token 偏移（None 表示到页末）。
            sub_keys:       本轮发布覆盖的**组合键**列表（layer/slice 子集，逐层发布时是
                            单层）。None=全量。订阅端据此增量拉取本轮新增组合、聚齐即 ready。
        """
        _PRELOAD_QUEUE_WARN_SIZE = 64
        qsize = self._preload_queue.qsize()
        if qsize > _PRELOAD_QUEUE_WARN_SIZE:
            logger.warning(
                f"[preload] queue backlog={qsize} (>{_PRELOAD_QUEUE_WARN_SIZE}), "
                f"consider increasing preload_max_concurrency"
            )
        task = {
            "name": name,
            "session_id": session_id,
            "sub_names_list": sub_names_list,
            "page_ids": page_ids,
            "start_len": start_len,
            "end_len": end_len,
            "sub_keys": sub_keys,
        }
        self._preload_queue.put(task)
        logger.debug(
            f"[preload] enqueued name={name} session_id={session_id} "
            f"start_len={start_len} end_len={end_len} qsize={qsize + 1}"
        )
        return None  # 立即返回（fire-and-forget）

    def _preload_worker_loop(self) -> None:
        """派发线程主循环：从队列取任务并 submit 到 ``_preload_executor``。

        本循环只负责派发，不执行实际 IO——真正的 preload 工作在线程池中并行
        执行（每个任务内部 get_global_params 仍受 ``_get_global_params_semaphore``
        限流）。这样高频 publish/append 触发的多个 preload 可以重叠，而不是被
        单线程串行卡住。
        """
        logger.info(f"[preload] dispatch thread started")
        while not self._preload_stop_event.is_set():
            try:
                task = self._preload_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            if task is None:
                # 哨兵：stop() 发送，退出循环
                logger.info("[preload] dispatch thread received sentinel, exiting")
                self._preload_queue.task_done()
                break

            try:
                self._preload_executor.submit(self._process_preload_task, task)
            except RuntimeError as e:
                # executor 已 shutdown（进程退出期）：当前线程兜底执行一次。
                logger.warning(
                    f"[preload] executor unavailable ({e}); running inline"
                )
                self._process_preload_task(task)

        logger.info("[preload] dispatch thread exited")

    def _process_preload_task(self, task: dict) -> None:
        """在线程池中执行单个 preload 任务，完成后释放引用并标记队列任务完成。

        逐层增量：任务带 ``sub_keys``（本轮发布覆盖的组合键，None=全量）时，按分层账本
        （``_preload_recv_ledger``）**只拉本节点尚未 loading/loaded 的组合**，加载完成后把
        这些组合从 loading 移到 loaded 并唤醒等待者（``wait_kv_pages_ready`` 的 join）。
        当某 page 的 loaded 覆盖本地完整 layout 组合 → 该 page ready。
        """
        _reserved_pages = []  # [(page_id, entry, {combo_key...})] 预占的账本组合（供失败撤回）
        try:
            name = task["name"]
            session_id = task["session_id"]
            sub_names_list = task.get("sub_names_list")
            page_ids = task.get("page_ids")
            start_len = task.get("start_len")
            end_len = task.get("end_len")
            sub_keys = task.get("sub_keys")

            # 分层账本增量：把「本轮组合 ∩ 本地 layout」中尚未 loading/loaded 的组合挑出来，
            # 只拉这些；其余（已在载/已载）跳过。sub_names_list 显式传入时以它为准（兼容旧
            # 调用），否则由 sub_keys 还原。
            if sub_names_list is None:
                combo_map = self._collect_local_sub_keys(name)
                if combo_map:
                    local_keys = set(combo_map.keys())
                    want = set(sub_keys) & local_keys if sub_keys is not None else set(local_keys)
                    # 账本需要 page 列表：page_ids 未知时由 session 元数据解析。
                    # 注意：**只用于账本记账**——不覆盖 page_ids/start_len/end_len，因为
                    # 下游 get_global_params 在 page_ids=None 时会自行解析并把全局 start_len
                    # 转成页内偏移；若在此把解析出的 page_ids 传下去、start_len 仍是全局偏移
                    # （如 24000），会触发 "start_len must be < page_size" 断言。
                    _ledger_pids = page_ids
                    if _ledger_pids is None:
                        with self.local_paged_mem_pool_lock:
                            _sm = self.local_paged_mem_pool_dict.get(name)
                        if _sm is not None:
                            try:
                                _ledger_pids, _, _, _, _ = self._get_global_params_page_ids(
                                    name, session_id, _sm.page_size,
                                    start_len=start_len, end_len=end_len)
                            except Exception:
                                _ledger_pids = None
                    if _ledger_pids:
                        to_load_keys = set()
                        for pid in _ledger_pids:
                            e = self._preload_ledger_entry(name, session_id, pid)
                            with e["cond"]:
                                fresh = {k for k in want
                                         if k not in e["loading"] and k not in e["loaded"]}
                                if fresh:
                                    e["loading"] |= fresh
                                    _reserved_pages.append((pid, e, fresh))
                                    to_load_keys |= fresh
                        if not to_load_keys:
                            logger.info(
                                f"[preload] skip (all combos loading/loaded) name={name} "
                                f"session_id={session_id} pages={len(_ledger_pids)} "
                                f"want={len(want)}"
                            )
                            return
                        # 把要拉的组合键还原成 sub_names_list（规整子集才行，否则退回整量）。
                        snl = self._combo_keys_to_sub_names_list(sorted(to_load_keys), combo_map)
                        sub_names_list = snl  # None → get_global_params 整量
                        logger.info(
                            f"[preload] incremental name={name} session_id={session_id} "
                            f"pages={len(_ledger_pids)} load_combos={len(to_load_keys)}/{len(local_keys)} "
                            f"sub_names_list={sub_names_list}"
                        )

            # preload 每次生成独立 uuid，避免多个并发 preload 任务共享同一 req_id
            # 导致引用计数混乱（一个任务的 free 误释放另一个任务的引用）
            _preload_req_id = uuid.uuid4().hex
            # 提前拿到 slots_manager，以便用 lease 包裹整个 get_global_params 调用。
            # 任何路径下退出（result is None / page_ids 查询失败 / 抛异常）都会由
            # lease.__exit__ 兜底扫描释放 _preload_req_id 的引用，避免 slot 永挂。
            with self.local_paged_mem_pool_lock:
                slots_manager = self.local_paged_mem_pool_dict.get(name)

            try:
                _dataflow_logger.debug(
                    f"[preload] start name={name} session_id={session_id} "
                    f"start_len={start_len} end_len={end_len}"
                )
                _load_ok = True  # get_global_params 返回 None 视为未真正加载

                if slots_manager is None:
                    # 无 slots_manager 时仍调用 get_global_params（它会自行处理），
                    # 但此时不需要释放 slot 引用——不存在该 pool。
                    self.get_global_params(
                        role_name=self.role_name,
                        instance_id=f"{self.ip}:{self.port}",
                        name=name,
                        req_id=_preload_req_id,
                        sub_names_list=sub_names_list,
                        session_id=session_id,
                        page_ids=page_ids,
                        start_len=start_len,
                        end_len=end_len,
                    )
                    _dataflow_logger.debug(
                        f"[preload] done (no slots_manager) name={name} session_id={session_id}"
                    )
                else:
                    # get_global_params 内部以 _preload_req_id 占用 ret_slots 的 compute ref，
                    # 需要在所有退出路径下配对释放。用 lease 统一兜底。
                    with slots_manager.lease(_preload_req_id):
                        # get_global_params 内部会自动获取信号量（并发限制），阻塞直到有槽位
                        result = self.get_global_params(
                            role_name=self.role_name,
                            instance_id=f"{self.ip}:{self.port}",
                            name=name,
                            req_id=_preload_req_id,
                            sub_names_list=sub_names_list,
                            session_id=session_id,
                            page_ids=page_ids,
                            start_len=start_len,
                            end_len=end_len,
                        )
                        if result is None:
                            logger.warning(
                                f"[preload] get_global_params returned None, "
                                f"name={name} session_id={session_id}"
                            )
                            # 未真正加载 → 结算为失败（撤回 loading，不进 loaded），
                            # 否则 page 会被误判 ready；lease.__exit__ 兜底释放 slot 引用。
                            _load_ok = False
                        else:
                            # 精确释放：已知 page_ids 时走 O(k) 路径；lease 兜底
                            # 扫描届时将是 no-op（discard 幂等）。
                            _page_ids = page_ids
                            if _page_ids is None:
                                page_size = slots_manager.page_size
                                try:
                                    _page_ids, _, _, _, _ = self._get_global_params_page_ids(
                                        name, session_id, page_size,
                                        start_len=start_len, end_len=end_len
                                    )
                                except Exception as _e:
                                    logger.warning(
                                        f"[preload] failed to get page_ids for precise release, "
                                        f"falling back to lease-based bulk release: {_e}"
                                    )
                                    _page_ids = []
                            if _page_ids:
                                slots_manager.free_page_ids(_page_ids, _preload_req_id)
                                logger.debug(
                                    f"[preload] released page_ids={_page_ids} "
                                    f"name={name} session_id={session_id}"
                                )
                    _dataflow_logger.debug(
                        f"[preload] done name={name} session_id={session_id}"
                    )
                # ── 落账：本次拉的组合从 loading 移到 loaded，唤醒 join 等待者 ──
                # get_global_params 返回 None（未真正加载）时 ok=False，撤回 loading，
                # 避免把 page 误判为 ready。
                self._settle_preload_ledger(name, session_id, _reserved_pages, ok=_load_ok)
                _reserved_pages = []  # 已结算，避免 finally 重复撤回
            except Exception as e:
                logger.error(
                    f"[preload] error name={name} session_id={session_id}: {e}",
                    exc_info=True,
                )
                # 失败：把本次预占的组合从 loading 撤回（否则后续/join 会误以为在载而永等）。
                self._settle_preload_ledger(name, session_id, _reserved_pages, ok=False)
                _reserved_pages = []
        except Exception as e:
            # 外层（账本预占阶段 / 内层 try 之前）出错也要撤回已预占的 loading，
            # 否则组合永远卡在 loading、wait_kv_pages_ready 永等超时。
            logger.error(
                f"[preload] error(outer) name={task.get('name')} "
                f"session_id={task.get('session_id')}: {e}",
                exc_info=True,
            )
            try:
                self._settle_preload_ledger(
                    task.get("name"), task.get("session_id"), _reserved_pages, ok=False)
            except Exception:
                pass
        finally:
            self._preload_queue.task_done()

    def _settle_preload_ledger(self, name, session_id, reserved_pages, ok: bool) -> None:
        """把本次预占的组合从 loading 结算：成功→移入 loaded，失败→撤回 loading。

        无论成败都 ``cond.notify_all()``，唤醒 ``wait_kv_pages_ready`` 的等待者重新判定
        （失败时等待者会重新发起拉取）。
        """
        if not reserved_pages:
            return
        for pid, e, keys in reserved_pages:
            with e["cond"]:
                e["loading"] -= keys
                if ok:
                    e["loaded"] |= keys
                e["cond"].notify_all()

    def wait_kv_pages_ready(
        self,
        role_name: str,
        instance_id: str,
        name: str,
        session_id: str,
        page_ids: List[int],
        timeout: float = 10.0,
    ) -> dict:
        """请求侧 join：确保 ``page_ids`` 的全部本地 layout 组合都已 preload 完成。

        三种触发统一到同一账本（``_preload_recv_ledger``）：
          * 已 ready（loaded 覆盖本地完整组合）→ 立即返回；
          * 部分组合在 loading（逐层/全量 preload 在途）→ 等在途完成；
          * 有组合既没 loaded 也没 loading（无人预取）→ **主动**入队一个全量 preload
            （sub_keys=None → 拉全部本地组合），再等其完成。
        用于 decode 角色 generate 入口：把「请求来了主动拉起 + 等 preload 全部合并」
        收敛到这里，替代原来「缺则 assert 报错」。

        Returns ``{"ready": [pid...], "timeout": [pid...]}``。
        """
        combo_map = self._collect_local_sub_keys(name)
        if not combo_map:
            # 无本地 layout（未 alloc）→ 无从判定，直接返回 ready（交给下游既有逻辑）。
            return {"ready": list(page_ids), "timeout": []}
        full = set(combo_map.keys())
        # 本地 slot 映射：page 已在本地（同机 PD 由 publish + 跨 device 拷贝直接落到本地
        # buffer，并不经 preload）→ 视为 ready，不必等 preload 账本。
        with self.local_paged_mem_pool_lock:
            _sm = self.local_paged_mem_pool_dict.get(name)
        _local_pages = None
        if _sm is not None and _sm.storages:
            _local_pages = getattr(_sm.storages[0], "page_id_to_slot", None)
        deadline = time.time() + max(0.0, timeout)
        ready, timed_out = [], []
        for pid in page_ids:
            # 快路：page 已在本地 slot 映射 → KV 已落地（publish/跨卡拷贝），直接 ready。
            if _local_pages is not None and int(pid) in _local_pages:
                ready.append(pid)
                continue
            e = self._preload_ledger_entry(name, session_id, pid)
            _MAX_PULLS = 3
            # 标记本 page 有 join 等待者：防止账本淘汰在我们等待期间把该条目摘掉、
            # 使后续 settle/notify 落到新条目而我们永等旧 cond。finally 里必减回。
            with e["cond"]:
                e["waiters"] += 1
            try:
                self._wait_one_page_ready(
                    e, pid, full, _local_pages, deadline, name, session_id,
                    role_name, instance_id, ready, timed_out, _MAX_PULLS,
                )
            finally:
                with e["cond"]:
                    e["waiters"] -= 1
        return {"ready": ready, "timeout": timed_out}

    def _wait_one_page_ready(
        self, e, pid, full, _local_pages, deadline, name, session_id,
        role_name, instance_id, ready, timed_out, _MAX_PULLS,
    ) -> None:
        """wait_kv_pages_ready 的单 page 等待循环（拆出以便 waiters 计数 try/finally）。"""
        triggered = False
        pulls = 0
        while True:
            with e["cond"]:
                # 每轮重查本地 slot：preload 在途时 KV 也可能由 publish 先落地。
                if _local_pages is not None and int(pid) in _local_pages:
                    ready.append(pid)
                    break
                missing = full - e["loaded"]
                if not missing:
                    ready.append(pid)
                    break
                not_loading = missing - e["loading"]
                remaining = deadline - time.time()
                if remaining <= 0:
                    logger.warning(
                        f"[preload] wait_kv_pages_ready TIMEOUT name={name} "
                        f"session={session_id} page={pid} "
                        f"loaded={len(e['loaded'])}/{len(full)} "
                        f"loading={len(e['loading'])}"
                    )
                    timed_out.append(pid)
                    break
                if not_loading and not triggered and pulls < _MAX_PULLS:
                    # 有组合无人预取 → 主动发起一次全量 preload（sub_keys=None）。
                    # 出锁后入队，避免在持 cond 时做重活。
                    triggered = True
                else:
                    # 全部 missing 都在 loading 中，或本轮已触发过 → 等在途完成后重判。
                    e["cond"].wait(timeout=min(remaining, 1.0))
                    # 被唤醒后清 triggered：若在途拉取失败（settle ok=False 撤回
                    # loading），下一轮可对「重新变成无人预取」的组合再拉一次（受
                    # _MAX_PULLS 限）。这兑现 _settle_preload_ledger「失败后重拉」的
                    # 约定，避免瞬时故障硬等到超时。
                    triggered = False
                    continue
            if triggered:
                pulls += 1
                logger.info(
                    f"[preload] wait_kv_pages_ready active-pull name={name} "
                    f"session={session_id} page={pid} attempt={pulls}/{_MAX_PULLS}"
                )
                self.preload_global_params(
                    role_name=role_name, instance_id=instance_id,
                    name=name, session_id=session_id,
                    sub_names_list=None, page_ids=[pid],
                    sub_keys=None,
                )
                # 回到 while：下一轮会走 loading 分支等它完成。

    def _submit_notify(
        self,
        name: str,
        session_id: str,
        start_len: Optional[int],
        end_len: Optional[int],
        publisher_role: Optional[str] = None,
        sub_keys: Optional[List[str]] = None,
    ) -> None:
        """合并同一 ``(name, session_id)`` 在时间窗口内的 preload 通知。

        对照 kvbm ``events/batcher.rs``：高频 append/publish 下，逐条对每个订
        阅者发 HTTP 会打爆网络。这里把窗口内对同一 (name, session_id) 的多次
        通知按 token 区间取并集 ``[min_start, max_end]`` 合成一条——preload 是
        幂等预取，发更大的 superset 区间安全，窗口延迟（默认 10ms）可忽略。
        ``None`` 表示「整段/未知」，对并集是吸收元（任一为 None 则结果为 None）。
        积压 key 数超过阈值时立即唤醒 flush 线程，避免窗口期堆积。

        ``publisher_role``：本次发布方的角色名。同机多角色共用一个 MM，排除自己必须
        按**发布方角色**（不是 MM 自己的 role_name）来判定；窗口内若合并了不同角色的
        发布，则置 None（不排除任何人——安全的 superset）。

        ``sub_keys``：本次发布覆盖的**组合键**列表（layer/slice 子集，逐层发布时是单层
        组合）。窗口内合并时对组合取**并集**；``None`` 表示「全部组合」，是并集的吸收元
        （任一为 None → 结果 None → 订阅端整量拉）。订阅端据此增量拉取本轮新增的组合。
        """
        key = (name, session_id)
        sk_set = set(sub_keys) if sub_keys is not None else None
        with self._notify_pending_lock:
            cur = self._notify_pending.get(key)
            if cur is None:
                self._notify_pending[key] = [start_len, end_len, publisher_role, sk_set]
            else:
                cur[0] = (None if cur[0] is None or start_len is None
                          else min(cur[0], start_len))
                cur[1] = (None if cur[1] is None or end_len is None
                          else max(cur[1], end_len))
                # 发布方角色不一致 → 置 None（合并了多角色，谁都不排除，安全）。
                if cur[2] != publisher_role:
                    cur[2] = None
                # 组合键取并集；任一为 None（全量）则结果 None（吸收元）。
                if cur[3] is None or sk_set is None:
                    cur[3] = None
                else:
                    cur[3] = cur[3] | sk_set
            backlog = len(self._notify_pending)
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
        for (name, session_id), pending in batch.items():
            start_len, end_len, publisher_role = pending[0], pending[1], pending[2]
            sub_keys = sorted(pending[3]) if pending[3] is not None else None
            try:
                self._notifier_executor.submit(
                    self._notify_subscribers_preload,
                    name, session_id, start_len, end_len, publisher_role, sub_keys,
                )
            except RuntimeError as e:
                # executor 已 shutdown：通常在进程退出期间，直接当前线程兜底执行。
                logger.warning(
                    f"[notify] executor unavailable ({e}); running inline "
                    f"name={name} session_id={session_id}"
                )
                self._notify_subscribers_preload(name, session_id, start_len, end_len, publisher_role, sub_keys)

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
        sub_keys: Optional[List[str]] = None,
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
            subscribers = self.global_params_meta_manager.get_session_subscribers(
                param_name=name, session_id=session_id
            )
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
                        # 本轮发布覆盖的组合键（逐层发布时是单层/几层）；None=全量。
                        # 订阅端据此增量拉取本轮新增的组合，聚齐即 page ready。
                        "sub_keys": sub_keys,
                    },
                }
                logger.info(
                    f"[preload] notify subscriber {sub_ip}:{sub_port} "
                    f"ipc={sub_ipc_path} name={name} session_id={session_id} "
                    f"start_len={start_len} end_len={end_len} "
                    f"sub_keys={sub_keys if sub_keys is None else len(sub_keys)}"
                )
                if loop is not None and loop.is_running():
                    # ZmqServer.send_request 在目标是本机且提供 ipc_path 时自动走 IPC 通道。
                    asyncio.run_coroutine_threadsafe(
                        self.http_server.send_request(
                            host=sub_ip,
                            port=sub_port,
                            path="/request",
                            json_data=payload,
                            ipc_path=sub_ipc_path,
                        ),
                        loop,
                    )
                    # 不调用 future.result()，保持 fire-and-forget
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
