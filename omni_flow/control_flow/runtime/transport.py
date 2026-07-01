"""数据帧 schema（§9.3）+ 进程内 Transport 抽象。

本 Phase（Phase 2）只实现进程内消息对象 + 抽象 Transport 接口。HTTP/IPC
真序列化留到 Phase 4/5（接 sglang fork 时再做，§13 schema 兼容问题待拍板）。

核心数据帧 schema 在新命名空间 ``_omni_flow_v2`` 下，含三种 ctrl kind：

    ARRIVED      —— 数据 + 到达通知（input_params 非空）
    SLOT_EOS     —— 本次 yield 对该 slot 完结（input_params 空）
    UNREACHABLE  —— 不可达（含 reason: empty/error/cancel/dead_propagate）

每次 yield 完成发三件套（命中字段）：ARRIVED + 数据 + SLOT_EOS，共享同一
activation_id / producer_yield_idx。不命中字段发 UNREACHABLE(empty)。
"""

from __future__ import annotations

import asyncio
import logging
import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from omni_flow.control_flow.graph.static_plan import (
    EdgeId,
    NodeKey,
    OrGroupId,
    SlotId,
)
from omni_flow.control_flow.runtime.bucket import UnreachableReason
from omni_flow.data_flow.tensor_meta import TensorMeta
from omni_flow.data_flow.tmp_buffer_memory_pool.memory_pool import AllocationInfo

logger = logging.getLogger(__name__)


# ============================================================================
# Frame kind / EdgeKind constants
# ============================================================================

class CtrlKind(str, Enum):
    ARRIVED = "ARRIVED"
    SLOT_EOS = "SLOT_EOS"
    UNREACHABLE = "UNREACHABLE"
    # PARTIAL：multi-yield 某帧字段没带齐该 slot，但上游还没结束、后面可能还有帧。
    # 与 UNREACHABLE 区别：UNREACHABLE 是 slot 级"彻底结束"（0-yield/error/cancel/
    # 耗尽补发），关键 slot 收到才判死；PARTIAL 不是结束，桶收到忽略（不判死、不算
    # 满足），继续等后续帧或真正的 slot-EOS/UNREACHABLE。
    PARTIAL = "PARTIAL"


# ============================================================================
# GraphCallResult（§A.9 / 附录 B）
# ============================================================================

@dataclass
class GraphCallResult:
    """业务侧 ``await graph_call(...)`` async iterator yield 的元素。

    kind:
      - "wait":   wait_outputs_or 路径的 ARRIVED 数据（业务侧每帧消费）
      - "finish": finish_flags_or 路径的 ARRIVED 数据 / system_finish 兜底
      - "error":  forward 抛异常，data 含 traceback / error_msg
    """
    kind: str  # "wait" / "finish" / "error"
    data: Dict[str, Any] = field(default_factory=dict)
    rid: str = ""
    resource_free_fn: Optional[Callable[[], None]] = None


# ============================================================================
# DiamondRootEntry：消息上 diamond_roots 列表元素（§4.1.3）
# ============================================================================

@dataclass(frozen=True)
class DiamondRootEntry:
    """沿路径继承的菱形源链中的一项。"""
    root_node: NodeKey
    root_activation_id: str
    root_producer_yield_idx: int
    or_group_at_join: OrGroupId


# ============================================================================
# FrameMessage：进程内"一帧"对象（§9.3 _omni_flow_v2 字段集）
# ============================================================================

@dataclass
class FrameMessage:
    """进程内传输的一帧消息。

    覆盖 §9.3 ``_omni_flow_v2`` 全部字段；同时持有真实 ``payload``（Dict 数据）
    用于内存调度（实际序列化跨进程时再走 §9.3 schema 转换）。

    一条消息既可携带数据（ARRIVED）也可仅承载控制信号（SLOT_EOS / UNREACHABLE）；
    ctrl_kind 决定 payload 是否非空。
    """

    # ── 路由与身份（必填）─────────────────────────
    gc_rid: str
    graph_id: str
    from_node: NodeKey
    to_node: NodeKey
    or_group: OrGroupId
    slot_id: SlotId
    activation_id: str
    edge_kind: str  # DATA_FORWARD / GC_WAIT / GC_FINISH

    # ── 桶分桶辅助字段（必填）─────────────────────
    producer_yield_idx: int

    # ── 控制信号（必填）─────────────────────────
    ctrl_kind: CtrlKind = CtrlKind.ARRIVED
    reason: Optional[UnreachableReason] = None      # 仅 UNREACHABLE 用
    error_payload: Optional[Dict[str, Any]] = None  # reason=error 时填

    # ── 分段保序标签（可选，框架自动维护）──────────
    seq_id: Optional[Tuple[NodeKey, int]] = None
    first_seq: Optional[Tuple[NodeKey, int]] = None

    # ── 菱形累积辅助字段（框架自动维护）─────────────
    diamond_roots: List[DiamondRootEntry] = field(default_factory=list)

    # ── 业务数据（仅 ARRIVED 携带）────────────────
    payload: Dict[str, Any] = field(default_factory=dict)

    # ── 透传业务字段 ─────────────────────────────
    session_id: Optional[str] = None
    user_meta: Dict[str, Any] = field(default_factory=dict)
    framework_meta: Dict[str, Any] = field(default_factory=dict)


# ============================================================================
# Transport 抽象接口
# ============================================================================

class Transport:
    """Transport 接口：把 FrameMessage 投递给目标节点的入站处理器。

    Phase 2 提供 ``InMemoryTransport``（同进程直投）。
    Phase 4/5 再补 HTTP / IPC 实现（§9.3 跨进程 schema）。
    """

    async def send(
        self,
        msg: FrameMessage,
    ) -> None:
        raise NotImplementedError

    async def flush(self) -> None:
        """等待所有 pending send 完成。`unregister` 在 flush 之后调（§7.3 规则）。"""
        raise NotImplementedError


# ============================================================================
# InMemoryTransport：进程内调度（Phase 2 用）
# ============================================================================

InboundHandler = Callable[[FrameMessage], Awaitable[None]]


class InMemoryTransport(Transport):
    """进程内 Transport：把 FrameMessage 直接 await 到目标节点的 inbound handler。

    设计：
    - ``register_handler(gc_rid, node, handler)``：按 (gc_rid, node) 注册入站处理器
    - ``send(msg)``：按 (msg.gc_rid, msg.to_node) 路由到 handler；可注入 ``delay_fn``
      模拟网络延迟（默认 0）
    - 不真排队——直接 await handler；并发由调用方 await asyncio.gather(...) 控制
    - 提供 ``inflight_count`` 供 ``flush()`` 使用
    """

    def __init__(self, *, delay_fn: Optional[Callable[[FrameMessage], float]] = None):
        # handler 按 (gc_rid, node) 索引：同一 transport 跨多个并发/串行 GC
        # （多个 GraphCallContext）共享时，每个 ctx 的同名 node handler 必须按各自
        # gc_rid 隔离，否则后注册的 GC 会覆盖前者、前一个 GC 残留的 handler 会拦截
        # 后一个 GC 的帧（三图共用 interface node key 时此 bug 必现）。
        self._handlers: Dict[Tuple[str, NodeKey], InboundHandler] = {}
        self._delay_fn = delay_fn or (lambda _msg: 0.0)
        self._inflight: int = 0
        self._idle_event: asyncio.Event = asyncio.Event()
        self._idle_event.set()
        # 调试用：所有发出的消息日志
        self.history: List[FrameMessage] = []

    def register_handler(self, gc_rid: str, node: NodeKey, handler: InboundHandler) -> None:
        self._handlers[(gc_rid, node)] = handler

    def unregister_handler(self, gc_rid: str, node: NodeKey) -> None:
        self._handlers.pop((gc_rid, node), None)

    def has_local_ctx(self, gc_rid: str, node: NodeKey) -> bool:
        return (gc_rid, node) in self._handlers

    def local_gc_rids(self) -> set:
        """当前已注册 handler 的全部 gc_rid 集合（与 ZmqTransport 对齐）。"""
        return {gc_rid for (gc_rid, _node) in self._handlers}

    async def send(
        self,
        msg: FrameMessage,
    ) -> None:
        # InMemoryTransport 是纯同进程路径，不做跨进程序列化
        self.history.append(msg)
        h = self._handlers.get((msg.gc_rid, msg.to_node))
        if h is None:
            logger.warning(
                "[InMemoryTransport] no handler for (gc_rid=%s, node=%s); dropped",
                msg.gc_rid, msg.to_node,
            )
            return
        delay = self._delay_fn(msg)
        if delay:
            await asyncio.sleep(delay)
        self._inflight += 1
        self._idle_event.clear()
        try:
            await h(msg)
        finally:
            self._inflight -= 1
            if self._inflight == 0:
                self._idle_event.set()

    async def flush(self) -> None:
        # InMemoryTransport: send 直接 await handler（同 await 链）—— 不存在
        # 异步 in-flight；flush 立即返回。
        return

    def inflight_count(self) -> int:
        return self._inflight


# ============================================================================
# Wire format（§9.3）——FrameMessage ↔ JSON-able dict
# ============================================================================
# 帧格式与旧版 ZmqServer 完全对齐，确保老 sglang 端收到 v2 帧时按旧字段处理
# 即可工作；v2 新增字段统一收纳在 ``_omni_flow_v2`` 命名空间，老端忽略即可。
# 旧字段： rid / session_id / input_params / dependencies / router_callback_url
#         / ipc_path / meta / parameters
# 新字段： _omni_flow_v2 = {gc_rid, graph_id, from_node, to_node, or_group,
#                          slot_id, activation_id, edge_kind, producer_yield_idx,
#                          ctrl: {kind, reason, error_payload}, seq_id,
#                          first_seq, diamond_roots}
# ============================================================================


def _serialize_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """把 payload 里的 TensorMeta 对象序列化为 dict（JSON 友好）。

    对齐老版本协议：payload 里的值在跨进程传输前已经通过
    alloc_info_list_to_tensor_meta 转成了 TensorMeta 对象（或 List[TensorMeta]），
    这里负责把它们进一步转成 JSON-able dict。
    同进程内直投走 send() 的 local 分支，不经过本函数，保持原始对象。
    """
    result: Dict[str, Any] = {}
    for k, v in payload.items():
        if isinstance(v, TensorMeta):
            result[k] = v.to_dict()
        elif isinstance(v, list) and v and isinstance(v[0], TensorMeta):
            result[k] = [tm.to_dict() for tm in v]
        else:
            # 非 TensorMeta：记录警告，接收方 _deserialize_payload 会走 raw 分支
            logger.warning(
                "[_serialize_payload] key=%r NOT TensorMeta, type=%s repr=%.150r; "
                "receiver will get raw value (not converted via copy_output_to_input)",
                k, type(v).__name__, v,
            )
            result[k] = v
    return result


def _deserialize_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """把 payload 里序列化的 TensorMeta dict 还原为 TensorMeta 对象。

    对齐老版本协议：wire 格式的 input_params 里存的是 List[TensorMeta_dict]，
    接收方要先还原为 TensorMeta 对象，再经 copy_output_to_input → AllocationInfo。
    判断依据：值是 list，元素是含 TensorMeta 必要字段（shape/dtype/device）的 dict。
    """
    result: Dict[str, Any] = {}
    for k, v in payload.items():
        if isinstance(v, list) and v and isinstance(v[0], dict) and "shape" in v[0] and "dtype" in v[0]:
            try:
                result[k] = [TensorMeta.from_json(item) for item in v]
            except Exception as _e:
                logger.warning("[_deserialize_payload] key=%r TensorMeta.from_json failed (%s); kept raw", k, _e)
                result[k] = v
        elif isinstance(v, dict) and "shape" in v and "dtype" in v:
            try:
                result[k] = TensorMeta.from_json(v)
            except Exception as _e:
                logger.warning("[_deserialize_payload] key=%r single TensorMeta.from_json failed (%s); kept raw", k, _e)
                result[k] = v
        else:
            result[k] = v
    return result


def frame_to_wire(msg: FrameMessage) -> Dict[str, Any]:
    """把 FrameMessage 序列化为 JSON-able dict（wire 格式）。

    payload 里的 TensorMeta 对象会被序列化为 dict（对齐老版本 input_params 格式）。
    """
    diamond_roots_wire = [
        {
            "root_node": e.root_node,
            "root_activation_id": e.root_activation_id,
            "root_producer_yield_idx": e.root_producer_yield_idx,
            "or_group_at_join": e.or_group_at_join,
        }
        for e in msg.diamond_roots
    ]

    return {
        # ── 旧版兼容字段（老 sglang / 旧框架照这些字段处理）─────────────
        "rid": msg.activation_id,
        "session_id": msg.session_id or "",
        "input_params": _serialize_payload(msg.payload),  # TensorMeta → dict
        "dependencies": {},                # v2 不用旧依赖体系
        "router_callback_url": None,
        "ipc_path": None,                  # 接收方查服务发现，发送方不填
        "meta": {
            "user_meta": msg.user_meta,
            "meta": msg.framework_meta,
        },
        "parameters": {},
        # ── v2 命名空间（新控制字段）──────────────────────────────────
        "_omni_flow_v2": {
            "gc_rid": msg.gc_rid,
            "graph_id": msg.graph_id,
            "from_node": msg.from_node,
            "to_node": msg.to_node,
            "or_group": msg.or_group,
            "slot_id": msg.slot_id,
            "activation_id": msg.activation_id,
            "edge_kind": msg.edge_kind,
            "producer_yield_idx": msg.producer_yield_idx,
            "ctrl": {
                "kind": msg.ctrl_kind.value,
                "reason": msg.reason.value if msg.reason is not None else None,
                "error_payload": msg.error_payload,
            },
            "seq_id": list(msg.seq_id) if msg.seq_id is not None else None,
            "first_seq": list(msg.first_seq) if msg.first_seq is not None else None,
            "diamond_roots": diamond_roots_wire,
        },
    }


def wire_to_frame(data: Dict[str, Any]) -> Optional[FrameMessage]:
    """从 wire dict 反序列化 FrameMessage。

    没有 ``_omni_flow_v2`` 字段 → 返回 None（旧帧由旧 handler 处理）。
    """
    v2 = data.get("_omni_flow_v2")
    if v2 is None:
        return None

    ctrl = v2.get("ctrl", {})
    ctrl_kind_str = ctrl.get("kind", "ARRIVED")
    try:
        ctrl_kind = CtrlKind(ctrl_kind_str)
    except ValueError:
        ctrl_kind = CtrlKind.ARRIVED

    reason_str = ctrl.get("reason")
    reason: Optional[UnreachableReason] = None
    if reason_str is not None:
        try:
            reason = UnreachableReason(reason_str)
        except ValueError:
            reason = None

    raw_seq = v2.get("seq_id")
    seq_id = tuple(raw_seq) if raw_seq is not None else None
    raw_first = v2.get("first_seq")
    first_seq = tuple(raw_first) if raw_first is not None else None

    diamond_roots = [
        DiamondRootEntry(
            root_node=e["root_node"],
            root_activation_id=e["root_activation_id"],
            root_producer_yield_idx=e["root_producer_yield_idx"],
            or_group_at_join=e.get("or_group_at_join", "_default"),
        )
        for e in v2.get("diamond_roots", [])
    ]

    meta = data.get("meta", {}) or {}

    # input_params 里的值是 TensorMeta dict（对齐老版本协议），还原为 TensorMeta 对象
    raw_payload = data.get("input_params") or {}
    payload = _deserialize_payload(raw_payload)

    return FrameMessage(
        gc_rid=v2["gc_rid"],
        graph_id=v2["graph_id"],
        from_node=v2["from_node"],
        to_node=v2["to_node"],
        or_group=v2["or_group"],
        slot_id=v2["slot_id"],
        activation_id=v2["activation_id"],
        edge_kind=v2["edge_kind"],
        producer_yield_idx=v2["producer_yield_idx"],
        ctrl_kind=ctrl_kind,
        reason=reason,
        error_payload=ctrl.get("error_payload"),
        seq_id=seq_id,
        first_seq=first_seq,
        diamond_roots=diamond_roots,
        payload=payload,
        session_id=data.get("session_id") or None,
        user_meta=(meta.get("user_meta") or {}),
        framework_meta=(meta.get("meta") or {}),
    )


# ============================================================================
# ZmqTransport：跨进程 transport，复用 omni_flow.utils.zmq_server
# ============================================================================
# 发送路径：
#   frame_to_wire(msg) → ZmqServer.send_request(host, port, "/_omni_flow_",
#                                               json_data, ipc_path=ipc_path)
# 接收路径（RoleImpl 在 ZmqServer 上注册路由）：
#   register_route('/_omni_flow_', handler) → handler 内部 wire_to_frame(data)
#   → transport.local_deliver(msg)
# ============================================================================

# 旧版兼容路径常量（必须与老 sglang / 老 role 完全一致）
ROUTE_OMNI_FLOW = "/_omni_flow_"
ROUTE_GRAPH_CALL_CALLBACK = "/_graph_call_callback_"


class ZmqTransport(Transport):
    """跨进程 Transport：本地节点直投，远端节点走 ``omni_flow.utils.zmq_server``。

    - ``register_handler(gc_rid, node, handler)``：本进程节点入站 handler，按
      (gc_rid, node) 索引（同进程帧不走网络）
    - ``register_remote_address(node, ip, port, ipc_path)``：注册下游节点远端地址
    - ``send(msg)``：本地命中（按 msg.gc_rid+to_node）直 await handler；远端走 ZmqServer.send_request
    - ``local_deliver(msg)``：HTTP handler 收到帧后调用此方法本地分发
    - ``unregister_handler(gc_rid, node)``：GC 清理时摘掉本地 handler，避免后续帧打到老 ctx
    """

    def __init__(
        self,
        zmq_server: "Any",              # omni_flow.utils.zmq_server.ZmqServer 实例
        send_timeout: float = 60.0,
        memory_manager: "Any" = None,   # 跨进程出站序列化用：AllocationInfo → TensorMeta
    ):
        self._zmq_server = zmq_server
        self._send_timeout = send_timeout
        self._memory_manager = memory_manager

        # 本进程节点 inbound handler：按 (gc_rid, node) 索引。
        # 单纯按 node 索引会让「先完成的 GC 残留的 handler」拦截「后一个 GC 的同名
        # node 帧」——worker 端 _gc_contexts 从不清理 + 三图共用 interface node key
        # 时此 bug 必现（understand 完后其 ctx 仍占着 llm.parse_request handler，
        # generate 帧被投给 understand 的旧 ctx）。
        self._local_handlers: Dict[Tuple[str, NodeKey], InboundHandler] = {}
        # 保护 _local_handlers 的锁：handler 注册/查询走 ZmqServer 的 IO loop 线程，
        # 而 worker 端 GC idle 清理（RoleImpl._cleanup_idle_gc_contexts）走
        # session_job_cleaner 后台线程——两个线程并发读写同一 dict，必须加锁。
        # 仅在 dict get/set/pop 时持锁，绝不跨 await 持锁（取出 handler 后释放再 await）。
        self._local_handlers_lock = threading.Lock()
        # 下游节点远端地址：node → (ip, port, ipc_path)。地址与 gc_rid 无关，按 node。
        self._remote_addrs: Dict[NodeKey, Tuple[str, int, Optional[str]]] = {}

        self._inflight: int = 0
        self._idle_event: asyncio.Event = asyncio.Event()
        self._idle_event.set()

    # ── 注册接口 ─────────────────────────────────────────────────────

    def register_handler(self, gc_rid: str, node: NodeKey, handler: InboundHandler) -> None:
        with self._local_handlers_lock:
            self._local_handlers[(gc_rid, node)] = handler

    def unregister_handler(self, gc_rid: str, node: NodeKey) -> None:
        with self._local_handlers_lock:
            self._local_handlers.pop((gc_rid, node), None)

    def register_remote_address(
        self,
        node: NodeKey,
        ip: str,
        port: int,
        ipc_path: Optional[str] = None,
    ) -> None:
        self._remote_addrs[node] = (ip, port, ipc_path)
        logger.debug(
            "[ZmqTransport] remote addr: node=%s addr=%s:%s ipc=%s",
            node, ip, port, ipc_path,
        )

    # ── 发送 / 投递 ─────────────────────────────────────────────────

    def has_local_ctx(self, gc_rid: str, node: NodeKey) -> bool:
        """判断该 gc_rid 的节点 handler 是否已在本进程注册。

        替代旧 ``is_local(node)``：旧版只判「node 是否有任意 handler」，会让别的
        gc_rid 残留的 handler 误判本 gc_rid「已 local」，从而跳过本 gc_rid 的 ctx
        懒建，使本 gc_rid 的帧投给旧 ctx。按 (gc_rid, node) 判才正确隔离。
        """
        with self._local_handlers_lock:
            return (gc_rid, node) in self._local_handlers

    def local_gc_rids(self) -> set:
        """当前已注册本地 handler 的全部 gc_rid 集合（worker GC idle 清理用）。"""
        with self._local_handlers_lock:
            return {gc_rid for (gc_rid, _node) in self._local_handlers}

    async def send(
        self,
        msg: FrameMessage,
    ) -> None:
        to_node = msg.to_node

        # 本地命中：直 await handler（同进程同图场景），不做序列化转换。
        # 按 (gc_rid, node) 取——只投给本 gc_rid 自己的 ctx，不会打到别的 GC 残留 handler。
        # 仅在 .get 时持锁，取出后立即释放再 await（绝不跨 await 持锁）。
        with self._local_handlers_lock:
            local_h = self._local_handlers.get((msg.gc_rid, to_node))
        if local_h is not None:
            self._inflight += 1
            self._idle_event.clear()
            try:
                await local_h(msg)
            finally:
                self._inflight -= 1
                if self._inflight == 0:
                    self._idle_event.set()
            return

        # 远端发送
        addr = self._remote_addrs.get(to_node)
        if addr is None:
            logger.warning(
                "[ZmqTransport] no address for node=%s; frame dropped gc_rid=%s",
                to_node, msg.gc_rid,
            )
            return

        # 序列化前把 payload 里的 AllocationInfo 转成 TensorMeta（对齐老版本
        # _process_interface_async 发送前调 alloc_info_list_to_tensor_meta）。
        # 同进程直投走上面的 local 分支，不经过此处，保持原始对象。
        self._serialize_alloc_info_to_tensor_meta(msg)

        ip, port, ipc_path = addr
        wire = frame_to_wire(msg)
        self._inflight += 1
        self._idle_event.clear()
        try:
            result = await self._zmq_server.send_request(
                host=ip,
                port=port,
                path=ROUTE_OMNI_FLOW,
                json_data=wire,
                log_prefix=f"[ZmqTransport→{to_node}]",
                http_timeout=self._send_timeout,
                return_error=True,
                ipc_path=ipc_path,
            )
            if result and result.get("error"):
                logger.warning(
                    "[ZmqTransport] send to node=%s failed: %s gc_rid=%s",
                    to_node, result.get("error"), msg.gc_rid,
                )
        except Exception as exc:
            logger.error(
                "[ZmqTransport] send exception node=%s gc_rid=%s: %s",
                to_node, msg.gc_rid, exc, exc_info=True,
            )
        finally:
            self._inflight -= 1
            if self._inflight == 0:
                self._idle_event.set()

    def _serialize_alloc_info_to_tensor_meta(self, msg: FrameMessage) -> None:
        """跨进程出站序列化：把 payload 里的 AllocationInfo 转成 TensorMeta。

        对齐老版本——发送前调 ``alloc_info_list_to_tensor_meta`` 把
        ``Dict[str, List[AllocationInfo]]`` 转成 ``Dict[str, List[TensorMeta]]``，
        再交给 ``frame_to_wire`` 序列化上线。FrameMessage 是普通 dataclass（非
        frozen），原地改 payload。
        """
        mm = self._memory_manager
        if mm is None or not msg.payload:
            return
        payload = msg.payload
        alloc_keys = {
            k for k, v in payload.items()
            if isinstance(v, AllocationInfo)
            or (isinstance(v, list) and v and isinstance(v[0], AllocationInfo))
        }
        if not alloc_keys:
            return
        alloc_dict = {
            k: (payload[k] if isinstance(payload[k], list) else [payload[k]])
            for k in alloc_keys
        }
        try:
            converted = mm.alloc_info_list_to_tensor_meta(alloc_dict)
            for k, tm_list in converted.items():
                payload[k] = tm_list
        except Exception:
            logger.exception(
                "[ZmqTransport] alloc_info_list_to_tensor_meta failed for node=%s; "
                "sending raw", msg.to_node,
            )

    async def local_deliver(self, msg: FrameMessage) -> None:
        """HTTP handler 收到帧后投递到本地 NodeController。

        与 send() 中本地命中分支等价，但显式拆开供 ``/_omni_flow_`` route
        handler 调用，避免在 handler 里再走一遍 send() 的远端分支判断。
        """
        with self._local_handlers_lock:
            local_h = self._local_handlers.get((msg.gc_rid, msg.to_node))
        if local_h is None:
            logger.warning(
                "[ZmqTransport] local_deliver no handler for node=%s gc_rid=%s; dropped",
                msg.to_node, msg.gc_rid,
            )
            return
        self._inflight += 1
        self._idle_event.clear()
        try:
            await local_h(msg)
        finally:
            self._inflight -= 1
            if self._inflight == 0:
                self._idle_event.set()

    async def flush(self) -> None:
        if self._inflight > 0:
            try:
                await asyncio.wait_for(
                    self._idle_event.wait(),
                    timeout=self._send_timeout + 5,
                )
            except asyncio.TimeoutError:
                logger.warning(
                    "[ZmqTransport] flush timeout, inflight=%d", self._inflight,
                )

    def inflight_count(self) -> int:
        return self._inflight
