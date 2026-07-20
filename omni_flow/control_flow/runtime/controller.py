"""NodeController + GraphCallContext —— 每 GC 的核心调度。

按 REFACTOR_PROMPT.md §5 / §7 / §8.5 / §9.1 实现。

核心数据流（Phase 2 内存版）：

    上游 forward yield 一帧
        │
        ▼
    NodeController._run_forward 内 enumerate_async
        │ multi-yield 自动判定（§5.3）
        ▼
    每帧按 ctrl_edges 路由 → §9.1 字段命中 dispatch
        │  命中字段: ARRIVED + 数据 + SLOT_EOS（共享 activation_id / yield_idx）
        │  不命中:    UNREACHABLE(empty)
        ▼
    Transport.send → 下游 NodeController.on_inbound
        │
        ├── 直连节点：来一帧立即调度 forward（§8.5）
        └── 汇聚节点：进 BucketRegistry；桶 fire 后 forward
"""

from __future__ import annotations

import asyncio
import logging
import traceback
from dataclasses import dataclass, field, replace
from typing import (
    Any, AsyncIterator, Awaitable, Callable, Dict, List, Optional, Set, Tuple,
)

from omni_flow.control_flow.graph.static_plan import (
    ABC_MERGE_GROUP,
    CtrlEdge,
    NodeKey,
    OrGroupId,
    SlotId,
    StaticPlan,
)
from omni_flow.control_flow.runtime.activity import ActivityKey, ActivityTracker
from omni_flow.control_flow import timeline as _timeline
from omni_flow.control_flow.timeline.event import SpanKey as _SpanKey
from omni_flow.control_flow.runtime.bucket import (
    Bucket,
    BucketId,
    BucketRegistry,
    BucketState,
    FramePayload,
    StaticPlanRegistryView,
    UnreachableReason,
    compute_activation_id,
    compute_activation_id_diamond,
)
from omni_flow.control_flow.runtime.slb_controller import (
    ActivationReadyEvent,
    ActivationSLBController,
)
from omni_flow.control_flow.runtime.transport import (
    CtrlKind,
    DiamondRootEntry,
    FrameMessage,
    Transport,
)

logger = logging.getLogger(__name__)


# ============================================================================
# NodeKey 路由辅助
# ============================================================================

def _node_belongs_to_role(node_key: NodeKey, role_name: str) -> bool:
    """NodeKey 形如 ``"role.interface.method"`` / ``"role.graph_call.method"``，
    返回该节点是否属于给定 role（用于 GraphCallContext.local_role 过滤）。
    """
    # 拆 1 段足够判断
    return node_key.split(".", 1)[0] == role_name


def _default_count_decode(field_name: str, value: Any) -> int:
    """将动态 count 的标量或传输包装严格解码为非负整数。

    支持 plain scalar、单元素 list/tuple、带 ``value`` 的传输包装，以及
    提供 ``item()`` 的标量 tensor。非法或有歧义的值必须报错，不能降级为 0；
    否则本应等待输入的字段会被误判为可选并提前触发。
    """
    v = value
    seen_wrappers: Set[int] = set()
    while True:
        if isinstance(v, (list, tuple)):
            if len(v) != 1:
                raise ValueError(
                    f"dynamic count field {field_name!r} expected one value, got {len(v)}"
                )
            wrapper_id = id(v)
            if wrapper_id in seen_wrappers:
                raise ValueError(f"dynamic count field {field_name!r} contains cyclic wrappers")
            seen_wrappers.add(wrapper_id)
            v = v[0]
            continue

        # 跨进程 count 的包装是 AllocationInfo/TensorMeta：两者都有
        # dtype/shape/value。只按这个协议拆 value，避免误拆 Enum 等碰巧有
        # ``value`` 属性的业务对象。
        if all(hasattr(v, attr) for attr in ("dtype", "shape", "value")):
            wrapper_id = id(v)
            if wrapper_id in seen_wrappers:
                raise ValueError(f"dynamic count field {field_name!r} contains cyclic wrappers")
            seen_wrappers.add(wrapper_id)
            v = v.value
            continue

        if hasattr(v, "item"):
            wrapper_id = id(v)
            if wrapper_id in seen_wrappers:
                raise ValueError(f"dynamic count field {field_name!r} contains cyclic wrappers")
            seen_wrappers.add(wrapper_id)
            try:
                item = v.item()
            except (TypeError, ValueError, RuntimeError) as exc:
                raise ValueError(
                    f"dynamic count field {field_name!r} cannot decode {value!r}"
                ) from exc
            if item is not v:
                v = item
                continue
        break

    if isinstance(v, bool):
        raise ValueError(f"dynamic count field {field_name!r} cannot be bool")
    try:
        count = int(v)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"dynamic count field {field_name!r} cannot decode {value!r}"
        ) from exc
    if count < 0 or count != v:
        raise ValueError(
            f"dynamic count field {field_name!r} expected a non-negative integer, got {v!r}"
        )
    return count


# ============================================================================
# Forward callable —— 业务侧接口（保持原 RoleImpl forward 协议）
# ============================================================================

# async def forward(**input_params) -> AsyncIterator[Dict[str, Any]]
ForwardFn = Callable[..., AsyncIterator[Dict[str, Any]]]


# ============================================================================
# Per-node SeqId 状态（§5.3 multi-yield 节点用，跨激活共享）
# ============================================================================

@dataclass
class _NodeSeqState:
    """每个节点 per-GC 的 yield_counter / first_seq —— 跨激活共享。"""
    yield_counter: int = 0
    first_seq: Optional[Tuple[NodeKey, int]] = None


# ============================================================================
# Activation 上下文：每次"forward 调用"持有的状态
# ============================================================================

@dataclass
class _DeferredEos:
    """累积桶边延后 SLOT_EOS 的发送上下文（generator 耗尽时回放）。

    命中帧只发 ARRIVED 不发 SLOT_EOS；末次命中时记下这份上下文，耗尽时用它补发
    一条 SLOT_EOS（用末帧的 act_id / yield_idx / diamond_roots / seq，与 ARRIVED 落
    同一桶同一 slot）。"""
    ce: "CtrlEdge"
    downstream_act_id: str
    producer_yield_idx: int
    outbound_seq: Optional[Tuple[NodeKey, int]]
    outbound_first: Optional[Tuple[NodeKey, int]]
    outbound_diamond_roots: List[DiamondRootEntry]


@dataclass
class _ActivationCtx:
    """一次 forward 调用的全部状态（per activation，§A.2）。"""
    node_key: NodeKey
    activation_id: str            # 本激活的 activation_id（来自上游计算）
    or_group: OrGroupId           # 触发本激活的 OR group
    inbound_seq_id: Optional[Tuple[NodeKey, int]]
    inbound_first_seq: Optional[Tuple[NodeKey, int]]
    inbound_diamond_roots: List[DiamondRootEntry]
    input_params: Dict[str, Any]
    # 业务 meta（透传 session_id / user_meta / framework_meta）
    session_id: Optional[str] = None
    user_meta: Dict[str, Any] = field(default_factory=dict)
    framework_meta: Dict[str, Any] = field(default_factory=dict)
    # name_map_pairs 在本次 forward 实际触发的 output rename（§9.2）——
    # 由 _run_forward 按"input_params 是否带过 input_src"决定，_emit_yield 消费。
    triggered_output_renames: Dict[str, str] = field(default_factory=dict)
    # forward 实际看到的业务参数（完成 name_map_pairs/input_name_map 后、不含框架
    # 保留参数），供 passthrough_keys 在每帧输出 rename 前注入。
    passthrough_inputs: Dict[str, Any] = field(default_factory=dict)
    # 本激活逐边命中跟踪：发过 ARRIVED 的 ctrl_edge 的 slot_id（= edge_id 唯一）。
    ever_arrived_edges: Set[SlotId] = field(default_factory=set)
    # 本激活逐边 pending 跟踪：曾出现过“当前帧未命中，但后续 yield 仍可能命中”的
    # 累积桶 ctrl_edge slot_id。该软状态只在发送端内存中记录，不发送控制帧；
    # generator 耗尽时，对 pending_edges 中**始终没命中**（不在 ever_arrived_edges）
    # 的边补发真·slot 级 UNREACHABLE(empty)，让累积桶能正确收尾/判死。直连节点与
    # per-seq 分裂桶的没命中边走的是即时 UNREACHABLE，不进此集，故耗尽时不重发。
    pending_edges: Set[SlotId] = field(default_factory=set)
    # 延后 SLOT_EOS 的累积桶边：slot_id → 末次命中时的发送上下文（ce + 下游 act_id +
    # diamond_roots + 末帧 seq）。累积桶 + 多 yield 场景下，命中帧只发 ARRIVED 不发
    # SLOT_EOS——把 SLOT_EOS 推迟到 generator 耗尽再发，让桶等齐 presink 所有帧再判
    # fire（消除「ARRIVED+SLOT_EOS 同帧、SLOT_EOS 立刻 fire 丢后续帧」的 race）。
    deferred_eos_edges: Dict[SlotId, "_DeferredEos"] = field(default_factory=dict)


# ============================================================================
# GraphCallContext：每 GC 一份
# ============================================================================

class GraphCallContext:
    """单个 graph_call 实例的所有运行期状态。

    持有：
    - static_plan（共享只读）
    - bucket_registry（私有）
    - activity_tracker（共享）
    - slb_controllers / node_seq_states（私有）
    - transport（共享）
    - 节点 forward 函数表
    """

    def __init__(
        self,
        *,
        gc_rid: str,
        graph_id: str,
        static_plan: StaticPlan,
        activity_tracker: ActivityTracker,
        transport: Transport,
        forward_fns: Dict[NodeKey, ForwardFn],
        local_role: Optional[str] = None,
        release_tmp_cache_fn: Optional[Callable[[str, str], None]] = None,
        count_decode_fn: Optional[Callable[[str, Any], int]] = None,
    ):
        self.gc_rid = gc_rid
        self.graph_id = graph_id
        self.static_plan = static_plan
        self.activity_tracker = activity_tracker
        self.transport = transport
        # 仅注册本进程节点的 controllers / inbound handler；
        # 非本进程节点（local_role 不匹配）由 transport 转发到远端进程。
        # local_role=None 表示单进程测试模式，注册全部节点。
        self.local_role: Optional[str] = local_role
        # forward 结束后释放 MemoryManager 临时缓存（release_tmp_cache）。
        # release_tmp_cache_fn(gc_rid, session_id) 由 RoleImpl 注入（跨进程模式）；
        # 同进程测试模式（_test_mode / InMemoryTransport）下不注入（None）。
        self.release_tmp_cache_fn: Optional[Callable[[str, str], None]] = release_tmp_cache_fn
        # activate_by_count 动态阈值解码（§4.7-count）：count_decode_fn(field_name, value)
        # → int 阈值。RoleImpl 注入（用 memory_manager.get_real_tensor 解码 TensorMeta）；
        # 不注入时用默认解码（处理 plain int / scalar / tensor.item()，测试路径用）。
        self.count_decode_fn: Callable[[str, Any], int] = count_decode_fn or _default_count_decode

        self.bucket_registry = BucketRegistry(
            gc_rid=gc_rid, view=StaticPlanRegistryView(static_plan),
        )
        # 节点 controllers
        self._node_controllers: Dict[NodeKey, "NodeController"] = {}
        # multi-yield 节点 per-GC 状态
        self._node_seq_states: Dict[NodeKey, _NodeSeqState] = {}
        # SLB controllers（仅 SLB 节点有；按 node_key 索引）
        self.slb_controllers: Dict[NodeKey, ActivationSLBController] = {}

        # 循环图 UNREACHABLE 防回路（§9.1 末段）：记录"某来源(origin)的 UNREACHABLE
        # 已沿哪些 (node, or_group) 透传过"。循环图（generate→prefill 回环）里 ctrl_edges
        # 成环，不去重会指数膨胀甚至 RecursionError。键用 (origin, node, or_group)：
        #   - origin = 首个产出该 UNREACHABLE 的 (node, activation_id)，沿环透传中不变，
        #     所以回到已访问的 (node, group) 即识别为环 → 停；
        #   - DAG / multi-yield 不误伤：每个独立 UNREACHABLE 来源（不同 forward 激活 /
        #     不同 DEAD 桶 / 不同 yield）有不同 origin activation_id，键互不撞。
        self._unreachable_visited: set = set()

        # 注册节点 controllers
        for node in static_plan.nodes:
            if local_role is not None and not _node_belongs_to_role(node, local_role):
                continue
            forward_fn = forward_fns.get(node)
            nc = NodeController(
                node_key=node,
                ctx=self,
                forward_fn=forward_fn,
            )
            self._node_controllers[node] = nc
            transport.register_handler(self.gc_rid, node, nc.on_inbound)

        # 不再挂同步 on_fire / on_dead 回调；改用 pending 队列（_drain_pending）
        # 由 NodeController 在信号路由后 await 取出，保证 happens-before。

        # ── graph_call 业务侧出口：wait/finish/error 结果队列 ────────────
        # NodeController 收到 graph_call sink 身份的 group 信号时把结果推这里，
        # graph_call() async generator 从这里 await 拉给业务侧。
        from omni_flow.control_flow.runtime.transport import GraphCallResult
        self._result_queue: asyncio.Queue[GraphCallResult] = asyncio.Queue()
        # 消费侧 loop —— graph_call() 开始拉 result_queue 时绑定（见 graph_call_api）。
        # push_result 可能在另一个 loop（跨进程入站走 ZmqServer IO loop）被调用，
        # 必须用 cross_loop_call 唤醒消费侧 loop，否则 put 不会唤醒对面的 get。
        self._consumer_loop: Optional[asyncio.AbstractEventLoop] = None

    async def push_result(self, result) -> None:
        """NodeController 收到 graph_call 终点信号时调；推一条结果给业务侧。

        push_result 可能在与消费侧不同的 loop 上被调用：跨进程入站帧由 ZmqServer
        IO loop 驱动 on_inbound → push_result，而消费侧 graph_call() 的
        ``result_queue.get()`` 跑在业务 HttpServer loop 上。asyncio.Queue 绑定创建
        它的 loop，跨 loop 直接 put 不会唤醒对面的 getter（帧只堆进 deque，消费侧
        loop 不感知 → 流式输出攒到 GC-idle 才一次性排空）。因此跨 loop 时必须用
        ``cross_loop_call`` 把 ``put_nowait`` 投到消费侧 loop。
        """
        loop = self._consumer_loop
        try:
            current = asyncio.get_running_loop()
        except RuntimeError:
            current = None
        if loop is not None and loop is not current:
            from omni_flow.utils.zmq_server import ZmqServer
            ZmqServer.cross_loop_call(loop, self._result_queue.put_nowait, result)
        else:
            # 同 loop（单进程 / InMemoryTransport 测试）：直接入队。
            self._result_queue.put_nowait(result)

    def get_result_queue(self) -> "asyncio.Queue":
        return self._result_queue

    # ── teardown ────────────────────────────────────────────────────

    def unregister_local_handlers(self) -> None:
        """GC 收尾时调，把本 ctx 注册到 transport 的 inbound handler 全摘掉。

        仅当 transport 支持 unregister_handler（如 ZmqTransport）时才有效；
        InMemoryTransport 单元测试场景下 transport 的 handler 会被下次注册自动覆盖，
        无需主动 unregister。
        """
        unreg = getattr(self.transport, "unregister_handler", None)
        if unreg is None:
            return
        for node in list(self._node_controllers.keys()):
            try:
                unreg(self.gc_rid, node)
            except Exception:
                logger.exception("[GraphCallContext %s] unregister %s failed",
                                 self.gc_rid, node)

    # ── cancel API（§4.4.7）──────────────────────────────────────────

    async def cancel(self, reason: str = "cancelled") -> None:
        """标记本 GC cancel：所有 activity 被打 cancelled = True。

        controller 协程在下次 yield / await 检查点感知后，发 UNREACHABLE
        (reason="cancel") 给所有下游 ctrl_edges 并退出 _run_forward 循环。

        cancel 后 GC 的 activity 由 controller 自然 unregister，最终触发
        ``wait_gc_idle`` 让 graph_call 出口 yield error / cancelled 给业务侧。
        """
        await self.activity_tracker.cancel_gc(self.gc_rid)
        logger.info("[GraphCallContext %s] cancelled (reason=%s)", self.gc_rid, reason)

    def is_cancelled(self) -> bool:
        return self.activity_tracker.is_cancelled(self.gc_rid)

    # ── seq state 工具 ───────────────────────────────────────────────

    def get_seq_state(self, node: NodeKey) -> _NodeSeqState:
        st = self._node_seq_states.get(node)
        if st is None:
            st = _NodeSeqState()
            self._node_seq_states[node] = st
        return st

    # ── 桶 fire / dead 调度（同 await 链）──────────────────────────────

    async def _drain_pending(self) -> None:
        """取出 BucketRegistry 待处理的 fire / dead，await 调度（不分叉 task）。

        循环到队列空 —— 因为 fire 调度过程中可能产生新的 fire/dead（嵌套桶）。
        """
        loop_guard = 1000
        while loop_guard > 0:
            fires = self.bucket_registry.pop_pending_fires()
            deads = self.bucket_registry.pop_pending_deads()
            if not fires and not deads:
                return
            for bucket in fires:
                nc = self._node_controllers[bucket.bucket_id.owner_node]
                try:
                    merged = self._merge_bucket_payloads(bucket)
                    # OR group 独立触发：每个 ready 的 group 都触发一次 forward，
                    # 一个 group 落定不会取消其他 group。SLB 节点在调 forward 前
                    # 会按 seq_id 排队保证跨 yield 顺序。
                    await nc._dispatch_from_bucket(bucket, merged)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    error_payload = {
                        "traceback": traceback.format_exc(),
                        "error_msg": f"{type(exc).__name__}: {exc}",
                    }
                    logger.exception(
                        "[GraphCallContext %s] bucket dispatch failed: %s",
                        self.gc_rid, bucket.bucket_id,
                    )
                    self.bucket_registry.fail_bucket(bucket, error_payload)
            for bucket, reason in deads:
                nc = self._node_controllers[bucket.bucket_id.owner_node]
                await nc._propagate_dead(bucket, reason)
            loop_guard -= 1
        logger.error("[GraphCallContext] _drain_pending exceeded loop guard")

    @staticmethod
    def _merge_bucket_payloads(bucket: Bucket) -> Dict[str, Any]:
        """兼容入口；具体字段聚合规则由 ``Bucket`` 维护。"""
        return bucket.merge_payloads()


# ============================================================================
# NodeController：每节点一个
# ============================================================================

class NodeController:
    """节点级 controller：入站路由 + 调度 forward + 出站三件套。

    设计：
    - ``on_inbound(msg)``：transport 路由进来。按 has_bucket(group) 分两路：
        * 汇聚节点：进 BucketRegistry（_route_to_bucket）
        * 直连节点：直接调度 forward（_dispatch_direct）
    - ``_dispatch_*``：调 forward；按 §9.1 字段命中 dispatch 三件套
    - ``_propagate_dead``：桶 DEAD 时沿 ctrl_edges 传 UNREACHABLE
    """

    def __init__(
        self,
        *,
        node_key: NodeKey,
        ctx: GraphCallContext,
        forward_fn: Optional[ForwardFn],
    ):
        self.node_key = node_key
        self.ctx = ctx
        self.forward_fn = forward_fn
        self.is_slb = ctx.static_plan.is_slb(node_key)

        # SLB 节点：建一个 ActivationSLBController（按"激活粒度"排队）
        # 含"group 落定"机制：每个 OR group 在每 seq 下必有 fire 或 DEAD 落定，
        # SLB 等当前 seq 所有 group 落定才推进到下一帧——保证按 yield 顺序串行。
        if self.is_slb:
            interface_name = node_key.split(".")[-1]
            total_groups = len(ctx.static_plan.or_groups(node_key))
            slb = ActivationSLBController(
                node_key=node_key,
                interface_name=interface_name,
                total_or_groups=total_groups,
                run_activation_fn=self._slb_run_activation,
            )
            ctx.slb_controllers[node_key] = slb
            self._slb = slb
        else:
            self._slb = None

    # ────────── timeline 打点辅助（§5）───────────────────────────────

    def _tl_key(self, activation_id: str, or_group: str = "") -> "_SpanKey":
        """构造本激活的 timeline SpanKey。role 取 ctx.local_role，单进程测试模式
        （local_role=None）回退到节点 key 的 role 前缀。or_group 用于区分同一 node
        不同 OR group 的激活。"""
        role = self.ctx.local_role or self.node_key.split(".", 1)[0]
        return _SpanKey(self.ctx.gc_rid, role, self.node_key, activation_id, or_group or "")

    # ────────── 入站路由 ────────────────────────────────────────────

    async def on_inbound(self, msg: FrameMessage) -> None:
        """入站消息：路由到桶 or 直接调度 forward。

        本方法不再有 ``wait_*/finish_*`` 字符串特例——graph_call 终点身份在
        StaticPlan 层面已经通过"sink 身份的 group 在 ``ctrl_edges`` 表里登记
        为空集"自然实现：当 sink 身份收到 UNREACHABLE 透传时，
        ``_propagate_unreachable_to_downstream`` 遍历 ctrl_edges 是空的，自然
        什么也不发——回路从拓扑上消失，不需要运行期判别。
        """
        plan = self.ctx.static_plan

        # 0) 图作用域协议校验。一次 GC 在入口选定唯一 (graph_id, StaticPlan)，
        # 后续所有帧必须保持该 graph_id；同名 backend handler 不能接收其它图的帧。
        if msg.gc_rid != self.ctx.gc_rid or msg.graph_id != self.ctx.graph_id:
            raise RuntimeError(
                f"[NodeController {self.node_key}] graph scope violation: "
                f"ctx=(gc_rid={self.ctx.gc_rid!r}, graph_id={self.ctx.graph_id!r}) "
                f"msg=(gc_rid={msg.gc_rid!r}, graph_id={msg.graph_id!r})"
            )

        # to_node 必须是本节点
        if msg.to_node != self.node_key:
            logger.error("[NodeController %s] mis-routed msg to_node=%s; dropped",
                         self.node_key, msg.to_node)
            return

        # abc-merge 归一：声明了 activate_by_count 的节点，所有 inputs OR-group 的
        # 入站信号（无论来自哪个 input_N、走桶还是直连）统一改写到合成 group
        # ABC_MERGE_GROUP + 同一 activation_id，落到同一个节点级桶累积，等所有
        # activate_by_count trigger 字段达阈值才 fire 一次。graph_call 终点组
        # （wait/finish sink 身份）不归一——activate_by_count 只作用于 inputs 数据组。
        if plan.is_abc_merge_node(self.node_key) and \
                plan.gc_sink_kind(self.node_key, msg.or_group) is None:
            # 单 fire 节点：activation_id 用常量收敛，让所有 group / 所有上游 yield
            # 落到同一桶（generate_image 每请求只生一图，单激活语义正确）。
            msg = replace(
                msg, or_group=ABC_MERGE_GROUP, activation_id=ABC_MERGE_GROUP,
            )

        group = msg.or_group
        has_bucket = plan.has_bucket(self.node_key, group)

        if has_bucket:
            await self._route_to_bucket(msg)
            return

        # graph_call 终点身份（wait/finish sink 组）：把 ARRIVED 数据推给业务侧
        # async generator；不调本节点 forward。该 group 在 StaticPlan 的
        # ctrl_edges 表里登记为空集，自然不向下游传播。终点识别用结构化
        # gc_sink_kind（源头 edge_kind），不靠 or_group 名前缀。
        # 跨进程路径下，copy_output_to_input 已在 _handle_omni_flow_request 入口处
        # 统一完成（TensorMeta → AllocationInfo），此处 payload 已是 AllocationInfo 格式，
        # 直接推入 result queue 即可。
        gc_kind = plan.gc_sink_kind(self.node_key, msg.or_group)
        if gc_kind is not None and msg.ctrl_kind == CtrlKind.ARRIVED:
            await self._push_gc_result(gc_kind, msg.gc_rid, dict(msg.payload))
            # timeline：graph_call sink 帧（entry 收到的每个 token/结果帧）不跑 forward，
            # 其 span 仅有入站 _arrive/_copy_done。这里补 _pushed 点并 close_span——
            # 否则 sink span 永不 close（close 只在 _run_forward finally），既泄漏又永
            # 不进聚合，导致报表看不到 entry 接收每个 token 的耗时。
            _tl_rec = _timeline.get_recorder()
            if _tl_rec is not None and _timeline.timeline_enabled():
                _sk = self._tl_key(msg.activation_id, msg.or_group)
                _tl_rec.record(_sk, "_pushed")
                _tl_rec.close_span(_sk)
            return

        # 直连节点 —— SLB 与非 SLB 统一走 _dispatch_direct；
        # SLB 节点的"激活粒度排队"在 _dispatch_direct 内部接到 ActivationSLBController。
        if msg.ctrl_kind == CtrlKind.ARRIVED:
            await self._dispatch_direct(msg)
        elif msg.ctrl_kind == CtrlKind.SLOT_EOS:
            # 直连 group 不需要 EOS；迟到或异常路由到这里的帧直接忽略。
            return
        elif msg.ctrl_kind == CtrlKind.UNREACHABLE:
            # 直连节点收 UNREACHABLE：本节点本激活根本不被调。
            # 1) 如果本节点是 SLB，给自己 SLB 发 DEAD 落定（让 SLB 知道这个 group
            #    在该 seq 下不会激活，可参与 next_seq 推进判定）
            if self.is_slb:
                await self._slb.submit_group_dead(
                    seq_id=msg.seq_id,
                    first_seq=msg.first_seq,
                    or_group=msg.or_group,
                    session_id=msg.session_id,
                    gc_rid=msg.gc_rid,
                )
            # 2) 把 UNREACHABLE 沿自己的 ctrl_edges 向下游传
            #    （§9.1 末段：让汇聚下游能正确收尾；graph_call sink 身份的
            #     ctrl_edges 在 StaticPlan 层面就是空集，遍历空 → 自然不发，无回路）
            await self._propagate_unreachable_to_downstream(
                msg, reason=msg.reason or UnreachableReason.DEAD_PROPAGATE,
                error_payload=msg.error_payload,
            )
            return

    async def _route_to_bucket(self, msg: FrameMessage) -> None:
        """汇聚节点：把消息按 ctrl_kind 路由到 BucketRegistry。

        信号入口完成后立即取 pending fires/deads 并 await 调度——保证 happens-before
        在同一条调用链上（不 create_task），上游 send 返回 ⇒ 下游 forward 跑完。
        """
        bid = BucketId(
            gc_rid=msg.gc_rid,
            owner_node=msg.to_node,
            or_group=msg.or_group,
            activation_id=msg.activation_id,
        )
        reg = self.ctx.bucket_registry

        # 先 lazy 建桶 + 把 msg 的稳定字段记下（DEAD 桶 received_inputs 可能为空，
        # 仍要保证 _propagate_dead 时能拿到 session_id/seq_id/diamond_roots 给下游
        # SLB DEAD 落定 + 下游 activation_id 公式 C 算 diamond_root 用）。
        # 注意：不能等到 reg.on_* 之后再 get_bucket —— on_unreachable 关键 slot
        # 不可达时会立刻 _retire 移出 live_buckets，那时 get_bucket 返回 None。
        bucket_pre = reg._get_or_create(bid)
        if bucket_pre is not None:
            if bucket_pre.inbound_session_id is None:
                bucket_pre.inbound_session_id = msg.session_id
            if bucket_pre.inbound_seq_id is None:
                bucket_pre.inbound_seq_id = msg.seq_id
            if bucket_pre.inbound_first_seq is None:
                bucket_pre.inbound_first_seq = msg.first_seq
            # diamond_roots：合并所有进来信号上的 root entries（按 root_node 去重）
            existing_roots = {
                e.root_node for e in bucket_pre.inbound_diamond_roots
                if isinstance(e, DiamondRootEntry)
            }
            for entry in msg.diamond_roots:
                if isinstance(entry, DiamondRootEntry) and entry.root_node not in existing_roots:
                    bucket_pre.inbound_diamond_roots.append(entry)
                    existing_roots.add(entry.root_node)

        if msg.ctrl_kind == CtrlKind.ARRIVED:
            payload = FramePayload(
                data=dict(msg.payload),
                producer_yield_idx=msg.producer_yield_idx,
                seq_id=msg.seq_id,
                first_seq=msg.first_seq,
                diamond_roots=list(msg.diamond_roots),
                meta={"session_id": msg.session_id, **msg.framework_meta},
            )
            reg.on_arrived(
                bid, msg.slot_id, payload,
                implies_eos=msg.arrived_implies_eos,
            )
            # activate_by_count 动态阈值（§4.7-count）：count 字段可能随本帧到达，
            # 解码后写桶阈值，再尝试 fire（on_arrived 内的 fire 早于解析，需补一次）。
            try:
                self._resolve_dynamic_count(bid, msg.payload)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                failed_bucket = reg.get_bucket(bid)
                if failed_bucket is not None:
                    error_payload = {
                        "traceback": traceback.format_exc(),
                        "error_msg": f"{type(exc).__name__}: {exc}",
                    }
                    logger.exception(
                        "[NodeController %s] dynamic count resolution failed for %s",
                        self.node_key, bid,
                    )
                    reg.fail_bucket(failed_bucket, error_payload)
        elif msg.ctrl_kind == CtrlKind.SLOT_EOS:
            reg.on_slot_eos(bid, msg.slot_id)
        elif msg.ctrl_kind == CtrlKind.UNREACHABLE:
            reason = msg.reason or UnreachableReason.DEAD_PROPAGATE
            reg.on_unreachable(
                bid, msg.slot_id, reason, error_payload=msg.error_payload,
            )

        # 取出 pending 调度（同 GC 共享 registry —— 这里只处理由本次信号触发的）
        await self.ctx._drain_pending()

    def _resolve_dynamic_count(self, bid: BucketId, arrived_payload: Dict[str, Any]) -> None:
        """activate_by_count 动态阈值解析（§4.7-count）。

        桶有 slot_dynamic_count（data_slot → count_field_name）时：本帧 payload 若
        带了某 count 字段，解码为 int 阈值写进对应 data_slot，再尝试 fire。
        count 字段可能与 data 字段同帧到达，也可能单独到达——两种都覆盖。
        """
        reg = self.ctx.bucket_registry
        b = reg.get_bucket(bid)
        if b is None or (not b.slot_dynamic_count and not b.field_dynamic_count):
            return

        def _find_count_value(count_field):
            v = arrived_payload.get(count_field)
            if v is not None:
                return v
            for payloads in b.received_inputs.values():
                for p in payloads:
                    if count_field in p.data:
                        return p.data[count_field]
            return None

        changed = False
        for data_slot, count_field in b.slot_dynamic_count.items():
            if data_slot in b.slot_count_thresholds:
                continue  # 已解析
            value = _find_count_value(count_field)
            if value is None:
                continue  # count 字段还没到
            try:
                n = self.ctx.count_decode_fn(count_field, value)
            except Exception as exc:
                raise ValueError(
                    f"node {self.node_key!r} failed to decode dynamic count "
                    f"field {count_field!r}"
                ) from exc
            b.resolve_count_threshold(data_slot, n)
            changed = True
        # abc-merge：字段粒度动态阈值（field_dynamic_count: trigger_field → count_field）。
        # can_fire 走 _field_status，需要把阈值解到 field_count_thresholds 上。
        for trig_field, count_field in b.field_dynamic_count.items():
            if trig_field in b.field_count_thresholds:
                continue  # 已解析
            value = _find_count_value(count_field)
            if value is None:
                continue
            try:
                n = self.ctx.count_decode_fn(count_field, value)
            except Exception as exc:
                raise ValueError(
                    f"node {self.node_key!r} failed to decode dynamic count "
                    f"field {count_field!r}"
                ) from exc
            b.resolve_field_threshold(trig_field, n)
            changed = True
        if changed:
            reg._maybe_fire(b)

    # ────────── SLB 节点：激活就绪事件 → ActivationSLBController ───────

    async def _slb_run_activation(self, ev: ActivationReadyEvent) -> None:
        """SLB 节点：ActivationSLBController 调度 head 时调用本方法。

        ev.run_fn 是 NodeController 在提交时打包好的"调 forward 闭包"——执行它
        即触发本激活的 forward + 三件套发送 + 后续 cleanup（如桶 mark_done）。
        """
        await ev.run_fn()

    def _make_activation_event(
        self,
        actx: "_ActivationCtx",
        *,
        slb_msg: Optional[FrameMessage],
        post_run: Optional[Callable[[], None]] = None,
        debug_tag: str = "",
        seq_range: Optional[List[int]] = None,
        src_yield_idx: Optional[Dict[NodeKey, int]] = None,
    ) -> ActivationReadyEvent:
        """构造一个 ActivationReadyEvent，run_fn 跑 _run_forward + post_run。

        ``seq_range``: 仅汇聚桶 fire 时使用——传入桶里所有 ARRIVED payload 的
        seq 集合，让 SLB 把这些 seq 在该 group 上全部标 settled（pre-sink
        multi-yield M 帧累积场景下保证 SLB 不卡 expected 推进）。
        ``src_yield_idx``: 汇聚桶 fire 时的 (上游节点 → yield 序) 映射，供 SLB 同 seq
        内浮现定序上游做二级保序（直连节点无桶，传 None）。
        """
        async def _do():
            try:
                await self._run_forward(actx, slb_msg=slb_msg)
            finally:
                if post_run is not None:
                    post_run()

        return ActivationReadyEvent(
            seq_id=actx.inbound_seq_id,
            first_seq=actx.inbound_first_seq,
            or_group=actx.or_group,
            run_fn=_do,
            session_id=actx.session_id,
            gc_rid=self.ctx.gc_rid,
            seq_range=seq_range,
            debug_tag=debug_tag,
            src_yield_idx=dict(src_yield_idx) if src_yield_idx else {},
        )

    # ────────── 调度 forward (Path A：直连节点) ─────────────────────

    async def _push_gc_result(
        self, kind: str, rid: str, data: Dict[str, Any],
    ) -> None:
        """把 graph_call 终点组的 ARRIVED 数据推给业务侧 async iterator。

        单生产者（on_inbound 即时）与多生产者（_dispatch_from_bucket 桶 fire）两条
        到达路径共用此出口；``kind`` 由 StaticPlan.gc_sink_kind 给出（wait/finish）。
        """
        from omni_flow.control_flow.runtime.transport import GraphCallResult
        name_map = self.ctx.static_plan.gc_sink_name_map(self.node_key, kind)
        mapped_data = self._apply_name_map(data, name_map)
        await self.ctx.push_result(GraphCallResult(kind=kind, data=mapped_data, rid=rid))

    async def _dispatch_direct(self, msg: FrameMessage) -> None:
        """直连节点：来一帧 ARRIVED 就调 forward，本激活的 activation_id 来自 msg。

        SLB 节点：包成 ActivationReadyEvent 入队，按 seq_id 排序后再 fire。
        非 SLB 节点：直接 await _run_forward。

        graph_call 终点身份的 group（wait_*/finish_*）的 ctrl_edges 是空集
        —— 这是图的"出口通道"（业务侧 graph_call 取结果路径），不应触发本节点
        forward。判定方式：``ctrl_edges(node, group)`` 是空 = 终点 group。
        Phase 4 接业务回调时会把这些信号收集到业务侧；当前直接消费即可。
        """
        plan = self.ctx.static_plan
        # 终点 group：graph_call sink 身份；不调 forward 也不入 SLB 队列
        if not plan.ctrl_edges(self.node_key, msg.or_group):
            # SLB 节点也不入队——这条路径根本不该激活 forward；落定靠 fire/dead
            # 信号即可（终点没有下游需要落定）。Phase 4 再收集到业务回调。
            return

        actx = _ActivationCtx(
            node_key=self.node_key,
            activation_id=msg.activation_id,
            or_group=msg.or_group,
            inbound_seq_id=msg.seq_id,
            inbound_first_seq=msg.first_seq,
            inbound_diamond_roots=list(msg.diamond_roots),
            input_params=dict(msg.payload),
            session_id=msg.session_id,
            user_meta=dict(msg.user_meta),
            framework_meta=dict(msg.framework_meta),
        )

        # timeline §5.2：直连节点无 join，"依赖满足"即单帧到达（与 _arrive 近重合，
        # 区间趋零，语义上表示"无等桶"）。让报表统一有 _dep_ready 点。
        _tl_rec = _timeline.get_recorder()
        if _tl_rec is not None and _timeline.timeline_enabled():
            _tl_rec.record(self._tl_key(msg.activation_id, msg.or_group), "_dep_ready")

        if self.is_slb:
            ev = self._make_activation_event(
                actx, slb_msg=msg,
                debug_tag=f"direct/{msg.or_group}",
            )
            await self._slb.submit_fire(ev)
        else:
            await self._run_forward(actx)

    # ────────── 调度 forward (Path B：汇聚节点) ─────────────────────

    async def _dispatch_from_bucket(
        self,
        bucket: Bucket,
        merged_input: Dict[str, Any],
    ) -> None:
        """汇聚节点：桶 fire 后调 forward。

        SLB 节点：包成 ActivationReadyEvent 入队（与直连分支共享同一个 SLB 队列，
        按 seq_id 串行）。非 SLB 节点：直接 await _run_forward。

        桶 mark_done 在 forward 完成后由 post_run 钩子调（保证 SLB 排队正确串行）。
        """
        bid = bucket.bucket_id
        # has_bucket → 入桶累积（如 auto 路径
        # wait_1=[image_b64(decode), latents_summary(generate_image)]）。GraphCallNode
        # 没有 forward_fn，若走 _run_forward 会被当 0-yield 发 UNREACHABLE，结果永远
        # push 不进 result_queue、client 拿不到图。故这里识别 sink 组后整体 push：
        # 桶 fire = 该组所有前驱都到齐，合并后 push 一条 GraphCallResult。终点识别
        # 用结构化 gc_sink_kind（源头 edge_kind），与单生产者直连 sink（on_inbound
        # 即时 push）共用同一判据 + 同一出口 _push_gc_result。
        gc_kind = self.ctx.static_plan.gc_sink_kind(self.node_key, bid.or_group)
        if gc_kind is not None:
            await self._push_gc_result(gc_kind, bid.gc_rid, dict(merged_input))
            self.ctx.bucket_registry.mark_done(bid)
            return

        # 取桶里末帧的 seq_id / first_seq / diamond_roots —— 作为本激活的 inbound 状态
        last_payload = self._last_payload(bucket)
        # 把所有 slot 末帧的 diamond_roots 合并去重（按 root_node 唯一）
        merged_roots: Dict[str, DiamondRootEntry] = {}
        for slot_payloads in bucket.received_inputs.values():
            for p in slot_payloads:
                for entry in p.diamond_roots:
                    if isinstance(entry, DiamondRootEntry):
                        merged_roots.setdefault(entry.root_node, entry)
        actx = _ActivationCtx(
            node_key=self.node_key,
            activation_id=bucket.bucket_id.activation_id,
            or_group=bucket.bucket_id.or_group,
            inbound_seq_id=last_payload.seq_id if last_payload else None,
            inbound_first_seq=last_payload.first_seq if last_payload else None,
            inbound_diamond_roots=list(merged_roots.values()),
            input_params=merged_input,
            session_id=last_payload.meta.get("session_id") if last_payload else None,
            user_meta={},
            framework_meta={},
        )
        # timeline §5.2：桶 fire = 所有 slot 到齐、序列依赖满足。
        _tl_rec = _timeline.get_recorder()
        if _tl_rec is not None and _timeline.timeline_enabled():
            _tl_rec.record(
                self._tl_key(bucket.bucket_id.activation_id, bucket.bucket_id.or_group),
                "_dep_ready")

        registry = self.ctx.bucket_registry

        # 同 seq 二级保序键：每个上游 src → 触及本桶的 yield 序（同 src 多帧取 min）。
        src_yield_idx: Dict[NodeKey, int] = {}
        for slot, payloads in bucket.received_inputs.items():
            src = bucket.slot_to_src.get(slot)
            if src is None or not payloads:
                continue
            m = min(p.producer_yield_idx for p in payloads)
            if src not in src_yield_idx or m < src_yield_idx[src]:
                src_yield_idx[src] = m

        def _post_run():
            registry.mark_done(bid)

        if self.is_slb:
            # SLB 排队 seq 必须用"请求级"序号 = 菱形 root 的 (node, yield_idx)，
            # **不能**用桶里 payload 的 seq。桶里 payload 的 seq 是上游（含 multi-yield
            # 的 pre-sink）的"帧序号"——§5.4/§5.5：seq_id（SLB 排队）与 producer_yield_idx
            # （桶内排序）各管各的，不可混用。若用 pre-sink 帧序当 SLB seq，会出两个错：
            #   1) pre-sink 的 first_seq=(presink,0) 把 SLB expected 起点钉到 0，但累积
            #      桶只在末帧那个 seq 处 fire 一次 → SLB 永远等不到 seq0 落定 → 卡死；
            #   2) pre-sink 残帧不产生激活，在帧级 seq 空间里留永久空洞，settle
            #      不到 → 即使起点对了，多请求时也会卡在空洞 seq 上。
            # 菱形 root 的 yield 序天生连续、每个累积桶恰好对应 root 的一次 yield（一个
            # 请求单元），用它当 SLB seq 既不漏空洞、又把 pre-sink 帧序彻底隔离在桶内。
            root_seq = self._bucket_root_seq(bucket)
            if root_seq is not None:
                # 正常路径（累积桶 / 菱形 split 桶都有 root）：seq = root 的 (node, idx)，
                # first_seq 锚到 root 第 0 帧（与同源直连组的 first_seq 一致），
                # seq_range 就是这一个 seq（一桶一 root-seq，无需跨多 seq settle）。
                actx.inbound_seq_id = root_seq
                actx.inbound_first_seq = (root_seq[0], 0)
                seq_range: Optional[List[int]] = [root_seq[1]]
            else:
                # 退化路径（罕见的非菱形 join，无 root entry）：保持旧行为——用桶里
                # payload 的 seq 集合当 seq_range，seq_id 取其最小。
                bucket_seqs: set[int] = set()
                for slot_payloads in bucket.received_inputs.values():
                    for p in slot_payloads:
                        if p.seq_id is not None:
                            bucket_seqs.add(p.seq_id[1])
                seq_range = sorted(bucket_seqs) if bucket_seqs else None
                if seq_range:
                    actx.inbound_seq_id = (
                        actx.inbound_seq_id[0] if actx.inbound_seq_id else "__bucket__",
                        seq_range[0],
                    )

            # 构造一个伪 slb_msg（来源于 last_payload）—— 用于 SLB 出站计数器
            slb_msg = FrameMessage(
                gc_rid=self.ctx.gc_rid,
                graph_id=self.ctx.graph_id,
                from_node="__bucket__",
                to_node=self.node_key,
                or_group=bucket.bucket_id.or_group,
                slot_id="__bucket__",
                activation_id=bucket.bucket_id.activation_id,
                edge_kind="DATA_FORWARD",
                producer_yield_idx=last_payload.producer_yield_idx if last_payload else 0,
                ctrl_kind=CtrlKind.ARRIVED,
                seq_id=actx.inbound_seq_id,
                first_seq=actx.inbound_first_seq,
                session_id=actx.session_id,
            )
            ev = self._make_activation_event(
                actx, slb_msg=slb_msg, post_run=_post_run,
                seq_range=seq_range,
                debug_tag=f"bucket/{bucket.bucket_id.or_group}",
                src_yield_idx=src_yield_idx,
            )
            await self._slb.submit_fire(ev)
        else:
            try:
                await self._run_forward(actx)
            finally:
                _post_run()

    def _bucket_root_seq(
        self, bucket: Bucket,
    ) -> Optional[Tuple[NodeKey, int]]:
        """累积/菱形桶 fire 时的 SLB 排队 seq = 菱形 root 的 (node, yield_idx)。

        取桶所属 (owner, group) 的静态菱形 root，再在桶累积到的 inbound_diamond_roots
        里找该 root 对应的 entry，用 entry.root_producer_yield_idx 当 seq 的 int 分量。
        这是"请求级"序号：root 每 yield 一次 = 一个请求单元 = 一个桶，序号天生连续。

        返回 None 表示该 (owner, group) 不是菱形（diamond_root_for 为空）或桶里还没继承
        到 root entry —— 调用方退化用桶内 payload 的 seq（旧行为）。
        """
        plan = self.ctx.static_plan
        root_node = plan.diamond_root_for(
            bucket.bucket_id.owner_node, bucket.bucket_id.or_group,
        )
        if root_node is None:
            return None
        for e in bucket.inbound_diamond_roots:
            if isinstance(e, DiamondRootEntry) and e.root_node == root_node:
                return (root_node, e.root_producer_yield_idx)
        return None

    @staticmethod
    def _last_payload(bucket: Bucket) -> Optional[FramePayload]:
        for slot in sorted(bucket.received_inputs.keys(), reverse=True):
            payloads = sorted(bucket.received_inputs[slot],
                              key=lambda p: p.producer_yield_idx)
            if payloads:
                return payloads[-1]
        return None


    # ────────── _run_forward：multi-yield 自动判定 + 三件套 ───────────

    async def _run_forward(
        self,
        actx: _ActivationCtx,
        *,
        slb_msg: Optional[FrameMessage] = None,
    ) -> None:
        """调 forward generator + 按 §5.3 算法实现 multi-yield 自动判定 + §9.1 三件套。

        §5.3 算法（重述）：
          - local_idx==0：缓冲首帧（buffered_first），暂不发；不知道是否 multi-yield。
          - local_idx==1：来了第二帧 → 确认 multi-yield → 给前两帧追溯打 SeqId 出站。
          - local_idx>=2：正常 multi-yield 路径，每帧出站打新 SeqId。
          - generator 耗尽且 buffered_first 还在 → 仅 1 帧 → 单 yield 退化路径，
            不打新 SeqId，透传入站值。
          - 0 yield：沿 ctrl_edges 发 UNREACHABLE(empty)。
          - 异常：发 UNREACHABLE(error)。
          - cancel：发 UNREACHABLE(cancel)。
        """
        ak = ActivityKey(
            gc_rid=self.ctx.gc_rid,
            owner_node=self.node_key,
            activation_id=actx.activation_id,
        )
        await self.ctx.activity_tracker.register(ak)

        # timeline §5.3：用户激活点 + 设 contextvars 当前 span（供 forward 内 record）。
        _tl_rec = _timeline.get_recorder()
        _tl_on = _tl_rec is not None and _timeline.timeline_enabled()
        _tl_key = self._tl_key(actx.activation_id, actx.or_group) if _tl_on else None
        _tl_token = None
        if _tl_on:
            _tl_rec.record_activate(_tl_key)      # 复用同 key 时先隔离旧激活（防跨激活串）
            _tl_token = _timeline.set_current_span(_tl_key)

        try:
            if self.forward_fn is None:
                # 无 forward 函数（特例：graph_call 入口/出口节点）—— 直接 0 yield
                await self._send_zero_yield_unreachable(actx)
                return

            # 启动 generator
            plan = self.ctx.static_plan
            base_params = actx.input_params
            # name_map_pairs（§9.2）条件式配对 rename：仅当 input_params 实际带过
            # input_src 时，应用该规则的 input rename，并记下对应 output rename。
            # 必须在无条件 input_name_map 之前、用"原始 input_params"判定触发。
            pair_rules = plan.name_map_pairs(self.node_key)
            if pair_rules:
                pair_input_rename: Dict[str, str] = {}
                for in_src, in_dst, out_sub in pair_rules:
                    if in_src in base_params:
                        pair_input_rename[in_src] = in_dst
                        if out_sub:
                            actx.triggered_output_renames.update(out_sub)
                if pair_input_rename:
                    base_params = self._apply_name_map(base_params, pair_input_rename)
            # input_name_map（§9.2）：forward 调用前无条件 rename input_params 的 key。
            # {原名: forward 期望名}；命中则改名，未命中的 key 原样保留。
            input_name_map = plan.input_name_map(self.node_key)
            renamed_params = self._apply_name_map(base_params, input_name_map)
            # passthrough_keys 的 key 约定使用 input_name_map 之后的名称；只保留业务
            # 参数，不把随后注入 call_params 的 _omni_* 框架字段透传到输出。
            actx.passthrough_inputs = dict(renamed_params)
            # 把 actx meta 注入为保留 key，供旧式签名 (meta, input_params) 包装器消费
            call_params = dict(renamed_params)
            call_params["_omni_session_id"] = actx.session_id or ""
            call_params["_omni_user_meta"] = dict(actx.user_meta)
            call_params["_omni_gc_rid"] = self.ctx.gc_rid or ""
            # config_from_graph：本节点所属图（self.ctx.static_plan）定义期静态绑定的
            # config。多图引用同一 forward 时，各 NodeController 持各自图的 plan，
            # 故此处天然按图取值，互不串扰。
            call_params["_omni_config"] = plan.config(self.node_key)
            try:
                gen = self.forward_fn(**call_params)
            except TypeError:
                # forward 不接受这些 kwargs —— 改为 dict 形式调（去掉保留 key）
                call_params.pop("_omni_session_id", None)
                call_params.pop("_omni_user_meta", None)
                call_params.pop("_omni_gc_rid", None)
                call_params.pop("_omni_config", None)
                gen = self.forward_fn(call_params)

            buffered_first: Optional[Dict[str, Any]] = None
            local_idx = 0
            total_yields = 0

            # ── 发送流水线（pipeline）─────────────────────────────────────
            # 把「上一次 yield 的出站发送」与「下一次 yield 的 forward 计算
            # （gen.__anext__，decode 场景即 GPU 算下一个 token）」重叠：上一帧的
            # _emit_yield 作为后台 task 跑，下一帧只需在真正要发送前 await 它完成。
            # 严格保序不变：_pipelined_emit 内部**先 await 上一个 send task 完成，再发
            # 本帧**，故任意时刻至多一个 _emit_yield 在跑（两个 _emit_yield 永不重叠，
            # _compute_outbound_seq 的 yield_counter 不 race），且下一 yield 的发送必等
            # 上一 yield 的发送结束（满足"下一 yield 等前一 yield 完成"）。
            _prev_emit_task: Optional[asyncio.Task] = None

            async def _pipelined_emit(_prev, _out, _yidx, _multi):
                # _prev 是**调度时捕获**的上一帧 send task（不能在协程内读
                # _prev_emit_task——那时它已被赋成本 task 自己，会 await 自身）。
                if _prev is not None:
                    await _prev
                await self._emit_yield(
                    actx, _out, yield_idx=_yidx,
                    multi_yield=_multi, slb_msg=slb_msg,
                )

            def _schedule_emit(_out, *, _yidx, _multi):
                nonlocal _prev_emit_task
                _prev = _prev_emit_task   # 捕获当前 prev，作为新 task 的前驱
                _prev_emit_task = asyncio.create_task(
                    _pipelined_emit(_prev, _out, _yidx, _multi)
                )

            async def _drain_prev_emit():
                """等上一帧后台发送完成（收尾/异常/cancel 前必须调，保证所有
                ARRIVED 已发出，_flush_deferred_eos / unregister / release 时序正确）。

                后台 send task 若抛异常，先 logger.exception 记录再向上抛：正常路径
                异常照常传播到调用方；cancel/exception 收尾路径虽会 ``except: pass``
                吞掉重抛，但 traceback 已落日志，不会静默丢失。
                """
                nonlocal _prev_emit_task
                _t = _prev_emit_task
                if _t is not None:
                    _prev_emit_task = None
                    try:
                        await _t
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        logger.exception(
                            "[NodeController %s] background send task failed",
                            self.node_key,
                        )
                        raise

            # timeline：用户 interface（forward generator）开始执行点。链路里
            # activate→iface_begin（调度到用户代码启动）、iface_begin→iface_end
            # （用户接口本身耗时，含其内部 await / 逐帧 yield+send 交错）、iface_end→end（收尾）。
            if _tl_on:
                _tl_rec.record(_tl_key, "_iface_begin")

            try:
                # 把 anext 与 cancel 信号同时等待——cancel 时业务侧阻塞的
                # await 会被强制 cancel（task.cancel）使其抛 CancelledError，
                # 这样 controller 能及时退出而不是等业务 yield 间隙。
                while True:
                    if self.ctx.activity_tracker.is_activity_cancelled(ak):
                        await _drain_prev_emit()
                        await self._send_unreachable_to_all_ctrl_edges(
                            actx, reason=UnreachableReason.CANCEL,
                            producer_yield_idx=local_idx,
                        )
                        return

                    next_task = asyncio.create_task(gen.__anext__())
                    cancel_wait = asyncio.create_task(
                        self.ctx.activity_tracker.wait_cancelled(self.ctx.gc_rid))
                    try:
                        done, pending = await asyncio.wait(
                            [next_task, cancel_wait],
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        if cancel_wait in done and next_task not in done:
                            # cancel 优先：cancel forward task 让业务 await 抛 CancelledError
                            next_task.cancel()
                            try:
                                await next_task
                            except (asyncio.CancelledError, StopAsyncIteration, Exception):
                                pass
                            await _drain_prev_emit()
                            await self._send_unreachable_to_all_ctrl_edges(
                                actx, reason=UnreachableReason.CANCEL,
                                producer_yield_idx=local_idx,
                            )
                            return
                        # next_task 完成
                        if not cancel_wait.done():
                            cancel_wait.cancel()
                            try:
                                await cancel_wait
                            except asyncio.CancelledError:
                                pass
                        try:
                            output = next_task.result()
                        except StopAsyncIteration:
                            break
                    except StopAsyncIteration:
                        break

                    # timeline §5.3：每次 generator 真实 yield 一点。tag 不带 index
                    # （否则每个 idx 变独立 stat，count=1 碎片化）；idx 收进 attrs，
                    # TPOT 等语义区间由 Span.derived_intervals 从 _yield 序列算。
                    if _tl_on:
                        _tl_rec.record(_tl_key, "_yield", attrs={"yield_idx": local_idx})

                    if local_idx == 0:
                        buffered_first = output
                        local_idx = 1
                        continue

                    if local_idx == 1:
                        # 确认 multi-yield → 追溯发首帧（首帧、本帧按序进流水线；
                        # 第二个 _pipelined_emit 会先 await 第一个完成，保序）。
                        _schedule_emit(buffered_first, _yidx=0, _multi=True)
                        _schedule_emit(output, _yidx=1, _multi=True)
                        buffered_first = None
                        local_idx = 2
                        total_yields = 2
                        continue

                    # local_idx >= 2
                    _schedule_emit(output, _yidx=local_idx, _multi=True)
                    total_yields += 1
                    local_idx += 1

                # generator 耗尽
                # timeline：用户 interface 执行结束点（generator 耗尽 = 用户代码跑完）。
                if _tl_on:
                    _tl_rec.record(_tl_key, "_iface_end")
                if buffered_first is not None:
                    # 单 yield 退化：不打新 SeqId，透传入站
                    _schedule_emit(buffered_first, _yidx=0, _multi=False)
                    total_yields = 1

                # 收尾前必须等所有后台发送完成：_flush_deferred_eos / UNREACHABLE 补发
                # 都依赖本 forward 的全部 ARRIVED 已实际发出（保序、桶正确 fire）。
                await _drain_prev_emit()

                if total_yields == 0:
                    # 0 yield → 沿所有 ctrl_edges 发 UNREACHABLE(empty)
                    # （pending_edges / deferred_eos_edges 必空，覆盖全部边，无需补发）
                    await self._send_zero_yield_unreachable(actx)
                else:
                    # 有 yield、generator 耗尽 = presink 不再 yield → 现在才让累积桶收尾：
                    # 1) 命中过的累积桶边：补发延后的 SLOT_EOS，桶此刻才判 fire（已累积齐
                    #    所有命中帧，保序、不被提前 fire 丢帧）。
                    await self._flush_deferred_eos(actx)
                    # 2) 「本地 pending 但全程没命中」的累积桶边：补发真·UNREACHABLE(empty)
                    #    让这些桶收尾（关键 slot 则正确 DEAD）。直连/分裂桶的没命中边已在
                    #    每帧即时 UNREACHABLE，不在此补发。
                    await self._send_eos_unreachable_for_unhit_edges(
                        actx, producer_yield_idx=local_idx,
                    )

            except asyncio.CancelledError:
                # cancel：先等上一帧后台发送落地（避免其在 unregister 后才碰 transport），
                # 再补发 CANCEL。drain 本身若抛（上一帧发送异常）不应盖住 CancelledError。
                try:
                    await _drain_prev_emit()
                except Exception:
                    pass
                await self._send_unreachable_to_all_ctrl_edges(
                    actx, reason=UnreachableReason.CANCEL,
                    producer_yield_idx=local_idx,
                )
                raise
            except Exception as e:
                try:
                    await _drain_prev_emit()
                except Exception:
                    pass
                error_payload = {
                    "traceback": traceback.format_exc(),
                    "error_msg": f"{type(e).__name__}: {e}",
                }
                logger.exception("[NodeController %s] forward error", self.node_key)
                await self._send_unreachable_to_all_ctrl_edges(
                    actx, reason=UnreachableReason.ERROR,
                    error_payload=error_payload,
                    producer_yield_idx=local_idx,
                )
        finally:
            # 兜底：任何路径退出前确保后台发送 task 不残留（正常/耗尽路径已 drain，
            # 此处覆盖极端早退。await 已完成的 task 是 no-op）。必须在 unregister /
            # release 之前，保证所有在途帧已落地。
            if _prev_emit_task is not None:
                try:
                    await _prev_emit_task
                except asyncio.CancelledError:
                    pass
                except Exception:
                    # finally 里不重抛（否则会覆盖本来正在传播的异常），但必须记录，
                    # 否则后台 send task 的失败在此被静默吞掉。
                    logger.exception(
                        "[NodeController %s] background send task failed (finally drain)",
                        self.node_key,
                    )
                _prev_emit_task = None
            # timeline §5.3：forward 彻底结束（含正常/error/cancel 路径）——打收尾点、
            # 关 span 转交 aggregator、复位 contextvars。close_span 内部对未记录点的
            # span 也安全（关闭态清活跃表）。
            if _tl_on:
                try:
                    _tl_rec.record(_tl_key, "_end")   # 链路终点（forward 返回）
                    _tl_rec.close_span(_tl_key)
                finally:
                    if _tl_token is not None:
                        _timeline.reset_current_span(_tl_token)
            # §7.3：必须等 transport flush 后才 unregister，避免 in_flight 已空
            # 但数据帧还在路上的 race。
            # InMemoryTransport 模式下：send 路径直接 await 下游 handler（同 await 链），
            # 不存在"数据帧在路上"的 race；flush 是 no-op。Phase 4/5 接真 transport
            # 时这里要等 transport buffer 清空。
            await self.ctx.activity_tracker.unregister(ak)
            # 同一 GC 的同一节点可能有多个并发 activation，DynamicBatching 的聚合块
            # 又按 gc_rid 统一持有。若每个 activation 一结束就 release(gc_rid)，先完成者
            # 会释放仍被其它 activation 使用的零拷贝切片。仅在本角色上的 GC 真正 idle
            # 时统一释放；未来若又有新帧激活该 GC，会登记新资源并在下一次 idle 时释放。
            #
            # 不变量（务必保持）：上面的 unregister(ak) 与这里的 is_gc_idle 判定之间
            # **不得插入任何 await**，且本 GC 的所有 ctx 均跑在同一 _gc_runtime_loop 上
            # 串行执行。by_gc 变空只可能经 unregister，因此「谁的 unregister 清空集合、
            # 谁就是唯一的最后一个」——据此恰好释放一次，既不双重释放也不漏释放。
            # 若将来在两者之间引入 await，多个 activation 可能同时看到 idle=True → 双重
            # release(UAF/重复 free)；改动此处前请重新论证该不变量。
            if (self.ctx.release_tmp_cache_fn is not None
                    and self.ctx.activity_tracker.is_gc_idle(self.ctx.gc_rid)):
                try:
                    session_id = actx.session_id or ""
                    self.ctx.release_tmp_cache_fn(self.ctx.gc_rid, session_id)
                except Exception:
                    logger.exception(
                        "[NodeController %s] release_tmp_cache_fn failed", self.node_key
                    )

    # ────────── 单帧 yield 出站（§9.1 三件套）─────────────────────────

    @staticmethod
    def _apply_name_map(
        params: Dict[str, Any], name_map: Dict[str, str],
    ) -> Dict[str, Any]:
        """按 name_map 无条件 rename dict 的 key（§9.2）。

        - name_map 空 → 原样返回（不拷贝外层也行，但为安全返回浅拷贝）。
        - 命中 ``{src: dst}`` 的 key 改名为 dst；未命中的 key 原样保留。
        - dst 与现有未改名 key 冲突时以改名结果为准（后写覆盖），与 control_flow
          的 rename 语义一致。
        """
        if not name_map:
            return dict(params)
        out: Dict[str, Any] = {}
        for k, v in params.items():
            out[name_map.get(k, k)] = v
        return out

    @staticmethod
    def _inject_passthrough(
        output: Dict[str, Any],
        input_params: Dict[str, Any],
        passthrough_spec: Dict[str, Dict],
    ) -> Dict[str, Any]:
        """把配置的输入字段注入单帧输出，并禁止覆盖业务输出。

        ``passthrough_spec`` 的 key 属于 forward 输入命名空间（即 input name map
        之后）。默认仅透传存在的输入；``return_none_if_missing=True`` 时缺失输入
        也注入 ``None``。始终返回浅拷贝，不修改业务 yield 的原 dict。
        """
        result = dict(output)
        for key, attrs in passthrough_spec.items():
            attrs = attrs or {}
            should_inject = key in input_params or attrs.get(
                "return_none_if_missing", False,
            )
            if not should_inject:
                continue
            if key in result:
                raise ValueError(
                    f"passthrough key '{key}' conflict with forward output"
                )
            result[key] = input_params.get(key)
        return result

    async def _emit_yield(
        self,
        actx: _ActivationCtx,
        output: Dict[str, Any],
        *,
        yield_idx: int,
        multi_yield: bool,
        slb_msg: Optional[FrameMessage],
    ) -> None:
        """§9.1：每次 yield 完成立即发三件套（命中字段 → ARRIVED + SLOT_EOS；
        不命中 → UNREACHABLE(empty)）。

        AllocationInfo → TensorMeta 的跨进程出站序列化只在帧走远端路径时由
        ZmqTransport.send 内部按需完成（本地路径直投，不序列化，不转换）。
        """

        # 决定本帧的出站 (seq_id, first_seq, producer_yield_idx)
        outbound_seq, outbound_first = self._compute_outbound_seq(
            actx, yield_idx=yield_idx, multi_yield=multi_yield, slb_msg=slb_msg,
        )

        plan = self.ctx.static_plan
        # passthrough_keys（§9.2.5）：将 forward 实际输入中的指定业务字段注入每一
        # 帧输出。必须早于所有 output rename，使透传字段和业务输出遵循相同映射与
        # 下游字段命中规则；同名冲突直接报错，避免静默覆盖业务值。
        output = self._inject_passthrough(
            output,
            actx.passthrough_inputs,
            plan.passthrough_keys(self.node_key),
        )
        # name_map_pairs 触发的 output rename（§9.2）：仅当本次 forward 的 input
        # 实际带过对应 input_src 才生效（在 _run_forward 收集进 actx）。先于无条件
        # output_name_map 应用。
        if actx.triggered_output_renames:
            output = self._apply_name_map(output, actx.triggered_output_renames)
        # output_name_map（§9.2）：forward 返回后无条件 rename 输出 key，再发下游。
        # {forward 返回名: 下游期望名}。在字段命中 dispatch 之前应用，使下游按
        # 重命名后的字段名匹配 slot。
        output = self._apply_name_map(output, plan.output_name_map(self.node_key))
        # 按激活的 OR group 取 ctrl_edges：GraphCallNode 的 sink 身份（wait_*/finish_*）
        # 在 StaticPlan 表里登记为空集 → 终点节点自然不发任何出站。
        ctrl_edges = plan.ctrl_edges(self.node_key, actx.or_group)
        if not ctrl_edges:
            # 终端节点（无下游 / 或 graph_call sink 身份）—— 不发任何出站
            return

        output_keys = set(output.keys())
        # timeline §5.3：数据发送耗时——本帧出站三件套 begin/done（§(h)）。
        _tl_rec = _timeline.get_recorder()
        _tl_send = _tl_rec is not None and _timeline.timeline_enabled()
        _tl_key = self._tl_key(actx.activation_id, actx.or_group) if _tl_send else None
        if _tl_send:
            _tl_rec.record(_tl_key, "_send_begin", attrs={"yield_idx": yield_idx})
        # yield 内多条边并发发送（yield 之间仍串行 —— 调用方 decode 循环逐帧
        # await _emit_yield，保证 token 按 yield_idx 严格有序）。gather 等齐本 yield
        # 全部出站往返，天然有界（无跨 yield 积压），flush/release 时序不受影响。
        # 单边时退化为单元素 gather，与原串行行为等价。
        await asyncio.gather(*[
            self._dispatch_to_ctrl_edge(
                actx=actx,
                ce=ce,
                output=output,
                output_keys=output_keys,
                producer_yield_idx=yield_idx,
                outbound_seq=outbound_seq,
                outbound_first=outbound_first,
                multi_yield=multi_yield,
            )
            for ce in ctrl_edges
        ])
        if _tl_send:
            _tl_rec.record(_tl_key, "_send_done", attrs={"yield_idx": yield_idx})

    async def _dispatch_to_ctrl_edge(
        self,
        *,
        actx: _ActivationCtx,
        ce: CtrlEdge,
        output: Dict[str, Any],
        output_keys: set,
        producer_yield_idx: int,
        outbound_seq: Optional[Tuple[NodeKey, int]],
        outbound_first: Optional[Tuple[NodeKey, int]],
        multi_yield: bool,
    ) -> None:
        """对一条 ctrl_edge 决定发什么帧。"""
        # 先判定字段命中与累积语义，再生成出站路由元数据。本地 pending 分支没有
        # FrameMessage，必须在 activation_id 哈希和 diamond_roots 拷贝之前直接返回。
        # 判定字段命中——input_* / wait_* / finish_* 三类边**统一全量命中（subset）**。
        #
        # 全量命中：src_fields ⊆ output_keys —— 该 slot 声明的字段必须由本帧**全部**带齐
        # 才发 ARRIVED；部分字段到（含一个都没到）一律发 UNREACHABLE(empty)。
        #
        # 为什么 subset 不是交集（§9.1-bis 同帧不变量）：
        #   - src_fields 是这条边声明的所有字段集合；一条边的多字段由上游**同帧 yield**
        #     一次性产出（同帧不变量，业务侧契约）。
        #   - 部分命中（例如主帧只含 prefix_len 而不含 recompute_len）不应触发该 slot，
        #     应发 UNREACHABLE(empty) 让框架等待带齐的帧或走其他 OR-group。典型 deepseek：
        #     generate group 0 [prefix_len, recompute_len] 同源 prefix_matching,若用交集
        #     命中,只 yield prefix_len 就会误激活。
        #   - wait_*/finish_* 回调路径同理用全量命中:与老控制流 wait_path ⊆ active_path
        #     (依赖全到齐才激活)哲学一致;流式输出由业务侧保证每帧带齐该组全部字段。
        #
        # 若 src_fields 为空（Placeholder 等来源未知字段），退化为"有任意输出就命中"。
        if ce.src_fields:
            full_hit = ce.src_fields <= output_keys
        else:
            full_hit = bool(output_keys)             # src_fields 未知：有任意输出即命中

        is_accumulation = multi_yield and self._is_accumulation_bucket_edge(
            sink=ce.sink, sink_or_group=ce.or_group, actx=actx,
        )
        if not full_hit and is_accumulation:
            # 发送端本地记账即可：pending 不需要通知接收端，也不触发 fire/DEAD。
            # 提前返回还可避免无帧路径上的 activation_id SHA256、
            # diamond_roots list 拷贝以及后续协程调度。
            actx.pending_edges.add(ce.slot_id)
            return

        # 只有确实需要发送 ARRIVED/UNREACHABLE 时才计算 wire 路由元数据。
        downstream_act_id = self._compute_downstream_activation_id(
            sink=ce.sink, sink_or_group=ce.or_group,
            actx=actx, producer_yield_idx=producer_yield_idx,
        )
        outbound_diamond_roots = self._maintain_diamond_roots(
            actx=actx, sink=ce.sink, sink_or_group=ce.or_group,
            producer_yield_idx=producer_yield_idx,
        )

        if full_hit:
            # 命中：发 ARRIVED + 数据（取交集字段）。非累积桶把 EOS 原子合并进
            # ARRIVED；累积桶必须等 generator 耗尽后再发独立 SLOT_EOS。
            sub_payload = {k: output[k] for k in ce.src_fields & output_keys}
            arrived_implies_eos = (
                self.ctx.static_plan.has_bucket(ce.sink, ce.or_group)
                and not is_accumulation
            )
            await self._send_one(
                actx, ce, downstream_act_id, producer_yield_idx,
                outbound_seq, outbound_first, outbound_diamond_roots,
                ctrl_kind=CtrlKind.ARRIVED, payload=sub_payload,
                arrived_implies_eos=arrived_implies_eos,
            )
            # 逐边命中跟踪：本边已命中过 → 耗尽时无需补发 slot 级 UNREACHABLE。
            actx.ever_arrived_edges.add(ce.slot_id)

            if is_accumulation:
                # 累积桶 + 多 yield：**延后 SLOT_EOS 到 generator 耗尽**。
                # 原因：SLOT_EOS 会让桶判该 slot 已结束 → 立刻 _maybe_fire。若每个命中帧
                # 都同帧发 SLOT_EOS，桶会在**第一个**命中帧（另一关键 slot 已就位时）就
                # fire 并 tombstone，丢掉后续命中帧——fire 结果取决于 dispatch 顺序的 race。
                # 业务语义要的是「等 presink 不再 yield，再判桶能否 fire」：所以命中帧只
                # 发 ARRIVED 累积（保序靠 producer_yield_idx），SLOT_EOS 推迟到耗尽时由
                # _flush_deferred_eos 统一补发。注意只记**末次**命中的上下文即可（SLOT_EOS
                # 不带数据，act_id/slot 相同，用末帧 yield_idx 即可让桶收尾）。
                actx.deferred_eos_edges[ce.slot_id] = _DeferredEos(
                    ce=ce, downstream_act_id=downstream_act_id,
                    producer_yield_idx=producer_yield_idx,
                    outbound_seq=outbound_seq, outbound_first=outbound_first,
                    outbound_diamond_roots=outbound_diamond_roots,
                )
            # 非累积桶的 EOS 已由 ARRIVED(arrived_implies_eos=True) 原子提交；
            # 直连 group 不需要 EOS。两类路径都不再发送独立 SLOT_EOS。
        else:
            # 不命中（全量未到 或 交集为空）。发什么取决于下游桶语义——
            # “仍可能命中”的软状态被严格收窄到**唯一**一个场景，其余一律回退老语义
            # UNREACHABLE：菱形 pre-sink 多次 yield 落**同一个**累积桶时，前置残帧
            # 缺字段只是中间态，后面同桶仍可能出现满足帧，不能用 UNREACHABLE 提前
            # 打死关键 slot。该状态只写发送端 pending_edges，不发送网络帧。
            # 真正不可达推迟到 generator
            # 耗尽时，由 _send_eos_unreachable_for_unhit_edges 对全程未命中的边补发。
            # 这既保持 608802f4 的“末帧才满足”语义，又消除每个残帧的一次传输往返。
            #
            # 其余所有情况都发即时 UNREACHABLE(empty)（= 老控制流语义）：
            #   - 直连节点（下游非桶）：本次没命中即本帧的结论，照老语义发 UNREACHABLE，
            #     由下游 _propagate_unreachable_to_downstream 处理。
            #   - per-seq 分裂桶（每次 yield 各落独立桶）：本次没命中即那个桶的终态，
            #     立即 UNREACHABLE 让它收口/判死，SLB 据此 group_dead 推进。
            #   - 单 yield（multi_yield=False）：没有「后续帧救回」一说，没命中即终态。
            await self._send_one(
                actx, ce, downstream_act_id, producer_yield_idx,
                outbound_seq, outbound_first, outbound_diamond_roots,
                ctrl_kind=CtrlKind.UNREACHABLE, reason=UnreachableReason.EMPTY,
            )

    async def _send_one(
        self,
        actx: _ActivationCtx,
        ce: CtrlEdge,
        downstream_act_id: str,
        producer_yield_idx: int,
        outbound_seq: Optional[Tuple[NodeKey, int]],
        outbound_first: Optional[Tuple[NodeKey, int]],
        outbound_diamond_roots: List[DiamondRootEntry],
        *,
        ctrl_kind: CtrlKind,
        payload: Optional[Dict[str, Any]] = None,
        arrived_implies_eos: bool = False,
        reason: Optional[UnreachableReason] = None,
        error_payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        # 发送端图隔离：边必须来自本 GC 唯一绑定的 StaticPlan。禁止调用者构造或
        # 复用其它图的 CtrlEdge；其它图从发送候选集合中就不应存在。ce 命中本 plan
        # 的 ctrl_edges 即已保证 ce.sink 在本 plan 内（边由 _compute_ctrl_edges 从
        # plan 节点集构造），故无需再单独构造 plan.nodes 做 sink 复核（那是每帧现算
        # 两个临时 set 的热路径开销）。
        plan = self.ctx.static_plan
        scoped_edges = plan.ctrl_edges(self.node_key, actx.or_group)
        # CtrlEdge 是 frozen dataclass，普通 ``in`` 使用值相等；两张图若恰有同形边，
        # 跨 plan 的 edge 会被误认为合法。这里要求对象身份来自当前 StaticPlan。
        if not any(ce is scoped_edge for scoped_edge in scoped_edges):
            raise RuntimeError(
                f"[NodeController {self.node_key}] refusing cross-plan edge "
                f"for graph_id={self.ctx.graph_id!r}: sink={ce.sink!r} "
                f"or_group={actx.or_group!r}"
            )

        # dst_field rename：把上游 src_field 名按 src→dst 映射后写到 payload
        # 该映射在 StaticPlan 的 edges 上携带 (src_field, dst_field)。
        # 注：节点级 output_name_map 已在 _emit_yield 入口统一应用（§9.2），
        # 此处的边级 src_field→dst_field rename 仍假设同名（DSL 变量名一致）；
        # 边级异名 rename（同一上游字段在不同下游叫不同名）留待需要时补。
        msg = FrameMessage(
            gc_rid=self.ctx.gc_rid,
            graph_id=self.ctx.graph_id,
            from_node=self.node_key,
            to_node=ce.sink,
            or_group=ce.or_group,
            slot_id=ce.slot_id,
            activation_id=downstream_act_id,
            edge_kind="DATA_FORWARD",  # ctrl_edges 现阶段都按 DATA_FORWARD；
                                       # GC_WAIT/GC_FINISH 区分留 Phase 3
            producer_yield_idx=producer_yield_idx,
            ctrl_kind=ctrl_kind,
            arrived_implies_eos=arrived_implies_eos,
            reason=reason,
            error_payload=error_payload,
            seq_id=outbound_seq,
            first_seq=outbound_first,
            diamond_roots=list(outbound_diamond_roots),
            payload=payload or {},
            session_id=actx.session_id,
            user_meta=dict(actx.user_meta),
            framework_meta=dict(actx.framework_meta),
        )
        # timeline §6：随帧携带本角色发起 wall clock，供下游算跨角色单跳（近似，含 NTP
        # 偏差）。仅打进出站帧的 framework_meta，无 wire schema 改动（已收进 meta.meta）。
        if _timeline.timeline_enabled() and ctrl_kind == CtrlKind.ARRIVED:
            msg.framework_meta["_tl_send_wall"] = _timeline.clock.wall_now()
        await self.ctx.transport.send(msg)

    # ────────── 出站 seq / diamond_roots 计算 ────────────────────────

    def _compute_outbound_seq(
        self,
        actx: _ActivationCtx,
        *,
        yield_idx: int,
        multi_yield: bool,
        slb_msg: Optional[FrameMessage],
    ) -> Tuple[Optional[Tuple[NodeKey, int]], Optional[Tuple[NodeKey, int]]]:
        """决定本帧出站的 (seq_id, first_seq)。

        三种来源（§5.3）：
        1) SLB 节点：用 ActivationSLBController.allocate_outbound_seq —— per qkey 计数器
        2) multi-yield 节点（非 SLB）：用 _NodeSeqState.yield_counter 跨激活共享
        3) 单 yield 退化 / 普通节点：透传入站 seq_id / first_seq
        """
        if self.is_slb and slb_msg is not None:
            return self.ctx.slb_controllers[self.node_key].allocate_outbound_seq(slb_msg)

        if multi_yield:
            st = self.ctx.get_seq_state(self.node_key)
            seq = st.yield_counter
            st.yield_counter = seq + 1
            outbound_seq = (self.node_key, seq)
            if st.first_seq is None:
                st.first_seq = outbound_seq
            return outbound_seq, st.first_seq

        # 单 yield 退化：透传
        return actx.inbound_seq_id, actx.inbound_first_seq

    def _compute_downstream_activation_id(
        self,
        *,
        sink: NodeKey,
        sink_or_group: OrGroupId,
        actx: _ActivationCtx,
        producer_yield_idx: int,
    ) -> str:
        """§4.1 二分公式：下游是否汇聚点决定走规则 A 还是规则 C。"""
        plan = self.ctx.static_plan
        if plan.has_bucket(sink, sink_or_group):
            # 公式 C：使用菱形 root 的 (aid, node, yield_idx)
            root_node = plan.diamond_root_for(sink, sink_or_group)
            root_state = self._lookup_diamond_root(actx, root_node)
            if root_state is None:
                # 当前节点自己就是 root（root_node == self.node_key）
                # —— 用本激活的 (activation_id, node, producer_yield_idx)
                if root_node == self.node_key:
                    return compute_activation_id_diamond(
                        gc_rid=self.ctx.gc_rid,
                        diamond_root_activation_id=actx.activation_id,
                        diamond_root_node=self.node_key,
                        diamond_root_producer_yield_idx=producer_yield_idx,
                        downstream_or_group=sink_or_group,
                        downstream_node=sink,
                    )
                # 没继承到、自己也不是 root：兜底用本激活信息（保守）。
                logger.debug(
                    "[NodeController %s] no diamond_root state for sink=%s/%s root=%s; "
                    "falling back to self activation",
                    self.node_key, sink, sink_or_group, root_node,
                )
                return compute_activation_id_diamond(
                    gc_rid=self.ctx.gc_rid,
                    diamond_root_activation_id=actx.activation_id,
                    diamond_root_node=self.node_key,
                    diamond_root_producer_yield_idx=producer_yield_idx,
                    downstream_or_group=sink_or_group,
                    downstream_node=sink,
                )
            return compute_activation_id_diamond(
                gc_rid=self.ctx.gc_rid,
                diamond_root_activation_id=root_state.root_activation_id,
                diamond_root_node=root_state.root_node,
                diamond_root_producer_yield_idx=root_state.root_producer_yield_idx,
                downstream_or_group=sink_or_group,
                downstream_node=sink,
            )

        # 公式 A：普通递推
        return compute_activation_id(
            gc_rid=self.ctx.gc_rid,
            upstream_activation_id=actx.activation_id,
            upstream_node=self.node_key,
            upstream_producer_yield_idx=producer_yield_idx,
            downstream_or_group=sink_or_group,
            downstream_node=sink,
        )

    def _is_accumulation_bucket_edge(
        self, *, sink: NodeKey, sink_or_group: OrGroupId, actx: _ActivationCtx,
    ) -> bool:
        """这条出边的下游是否是「本节点多次 yield 累积进**同一个**桶」（累积桶）。

        这是本地 pending 唯一允许使用的下游形态。判据复用
        ``_compute_downstream_activation_id`` 公式 C 的菱形 root 语义：

          - 下游不是汇聚桶（直连）→ False。直连下游不归本机制管，其没命中走老语义
            即时 UNREACHABLE（由 _propagate_unreachable_to_downstream 处理）。
          - 下游是汇聚桶，但 diamond_root 是本节点自己 / 未继承到上游 root
            （root_state is None）→ 公式 C 把 ``producer_yield_idx`` 揉进 activation_id
            ⇒ 本节点 K 次 yield 产生 K 个**不同**桶（per-seq 分裂，每桶只被某一次 yield
            触达一次）→ False。这种桶没命中即终态，应即时发送 UNREACHABLE。
          - 下游是汇聚桶，且 diamond_root 继承自更上游（root_state 命中）→
            root_producer_yield_idx 固定 ⇒ 本节点多次 yield 落**同一个**桶累积
            → True。**只有这种**桶，前置残帧缺字段才是本地 pending 中间态，
            真正不可达推迟到耗尽时对全程未命中边补发。

        对应 commit 608802f4 守护的「菱形 pre-sink 多 yield、末帧才带齐桶所需字段」
        场景：source 单 yield → pre-sink 多 yield → sink 累积桶。
        """
        plan = self.ctx.static_plan
        if not plan.has_bucket(sink, sink_or_group):
            return False
        root_node = plan.diamond_root_for(sink, sink_or_group)
        root_state = self._lookup_diamond_root(actx, root_node)
        # root_state 命中（继承上游 root）⇒ 同桶累积 ⇒ 累积桶。
        # root_state is None（自当 root / 没继承）⇒ 公式 C 用本激活 + producer_yield_idx
        # ⇒ 每次 yield 独立桶（分裂），不算累积桶。
        return root_state is not None

    @staticmethod
    def _lookup_diamond_root(
        actx: _ActivationCtx, root_node: Optional[NodeKey],
    ) -> Optional[DiamondRootEntry]:
        if root_node is None:
            return None
        for entry in actx.inbound_diamond_roots:
            if entry.root_node == root_node:
                return entry
        return None

    def _maintain_diamond_roots(
        self,
        *,
        actx: _ActivationCtx,
        sink: NodeKey,
        sink_or_group: OrGroupId,
        producer_yield_idx: int,
    ) -> List[DiamondRootEntry]:
        """§4.1.3 维护规则：

        - 起点：透传入站 diamond_roots（普通节点 / pre-sink 都透传）
        - 本节点若是**任意下游汇聚点 Z** 的 diamond_root → 追加自己一项；
          这条 entry 在本激活的所有出站消息里都携带（不论当前出站边的 sink
          是不是 Z），下游沿路径继承时按 root_node 查找即可。
        - 同 root_node 不重复追加（去重）。
        """
        plan = self.ctx.static_plan

        # 起点：透传入站
        out = list(actx.inbound_diamond_roots)

        # 本节点是否是某下游汇聚点 (Zsink, Zgroup) 的 diamond_root？
        # —— 静态扫描所有汇聚点，凡是 root_node==self.node_key 的，
        #    在本激活的出站消息里追加一条 entry（一份就够；下游按 root_node 查）。
        already_has_self = any(e.root_node == self.node_key for e in out)
        if not already_has_self:
            for (_zsink, zgroup), root_node in plan._diamond_root.items():
                if root_node != self.node_key:
                    continue
                out.append(DiamondRootEntry(
                    root_node=self.node_key,
                    root_activation_id=actx.activation_id,
                    root_producer_yield_idx=producer_yield_idx,
                    or_group_at_join=zgroup,
                ))
                break
        return out

    # ────────── UNREACHABLE 透传 ────────────────────────────────────

    async def _flush_deferred_eos(self, actx: _ActivationCtx) -> None:
        """generator 耗尽：补发累积桶边延后的 SLOT_EOS（命中帧只发了 ARRIVED）。

        此刻 presink 已不再 yield、所有命中帧都已 ARRIVED 累积进桶（保序）。补发
        SLOT_EOS 让桶判该 slot 结束 → 现在才 _maybe_fire。这把「等齐所有帧再判 fire」
        的语义落地，消除「每命中帧同帧发 SLOT_EOS → 第一个命中帧就 fire 丢后续」的 race。
        按 slot_id 排序创建协程保证确定性，并发等待各边发送，避免多远端边 RTT 串联。"""
        deferred = [
            actx.deferred_eos_edges[slot_id]
            for slot_id in sorted(actx.deferred_eos_edges)
        ]
        await asyncio.gather(*(
            self._send_one(
                actx, d.ce, d.downstream_act_id, d.producer_yield_idx,
                d.outbound_seq, d.outbound_first, d.outbound_diamond_roots,
                ctrl_kind=CtrlKind.SLOT_EOS,
            )
            for d in deferred
        ))

    async def _send_zero_yield_unreachable(self, actx: _ActivationCtx) -> None:
        """0 yield：沿所有 ctrl_edges 发 UNREACHABLE(empty)。"""
        await self._send_unreachable_to_all_ctrl_edges(
            actx, reason=UnreachableReason.EMPTY, producer_yield_idx=0,
        )

    async def _send_eos_unreachable_for_unhit_edges(
        self, actx: _ActivationCtx, *, producer_yield_idx: int,
    ) -> None:
        """generator 耗尽（有 yield）：对**曾处于 pending 但全程没命中**的累积桶边
        补发真·slot 级 UNREACHABLE(empty)，让该桶能收尾（关键 slot 则正确 DEAD）。

        目标集严格收窄为 ``pending_edges - ever_arrived_edges``：
          - 只有累积桶边会进 pending_edges（见 _dispatch_to_ctrl_edge 的本地记账
            分支）；命中过的边在 ever_arrived_edges，已 ARRIVED+SLOT_EOS 收尾，跳过。
          - 直连节点 / per-seq 分裂桶的没命中边走的是**即时** UNREACHABLE，不进
            pending_edges，故这里不会对它们重发（避免双发 UNREACHABLE 打乱下游）。

        这是本地 pending 机制的命门——没有它，「累积桶边全程未命中、末帧也没带齐」
        时，下游关键 slot 会永远收不到最终结论而死等。"""
        only_edges = actx.pending_edges - actx.ever_arrived_edges
        if not only_edges:
            return
        await self._send_unreachable_to_all_ctrl_edges(
            actx, reason=UnreachableReason.EMPTY,
            producer_yield_idx=producer_yield_idx,
            only_edges=only_edges,
        )

    async def _send_unreachable_to_all_ctrl_edges(
        self,
        actx: _ActivationCtx,
        *,
        reason: UnreachableReason,
        producer_yield_idx: int = 0,
        error_payload: Optional[Dict[str, Any]] = None,
        only_edges: Optional[Set[SlotId]] = None,
    ) -> None:
        plan = self.ctx.static_plan

        # only_edges 非 None（仅"耗尽补发"路径用）：只发这些 slot_id 的边。
        # only_edges is None（error/cancel/0-yield 路径）：发全部 ctrl_edges。
        target_edges = [
            ce for ce in plan.ctrl_edges(self.node_key, actx.or_group)
            if only_edges is None or ce.slot_id in only_edges
        ]
        # 仅"耗尽补发"路径（only_edges 非 None）在过滤后无边时早返回——不该盖 origin
        # 戳、不该 record_reason，避免给完全成功的节点误记 EMPTY。
        # error/cancel/0-yield 路径（only_edges is None）保持原行为：即使是 ctrl_edges
        # 为空的终端节点，也要 record_reason 让 graph_call_finalize 能正确分流。
        if only_edges is not None and not target_edges:
            return

        # 记录到 ActivityTracker 供 finalize 优先级决策（§4.4.6）。
        # 必须在环路去重早返回**之前**做：record_reason 是幂等 set 写，与"防止
        # UNREACHABLE 帧在环上重复透传"是两件正交的事。若放到去重之后，万一同一
        # (origin, node, group) 上先后出现不同 reason（如先 EMPTY 后 ERROR），
        # 第二个 reason 会被早返回吞掉 → finalize_status 误判（error 被降级成
        # finish_empty）。先记录、后去重，既保证 finalize 优先级正确，又不影响
        # 环路斩断（帧透传仍由下面的早返回阻止）。
        self.ctx.activity_tracker.record_reason(
            self.ctx.gc_rid, reason.value, error_payload=error_payload,
        )

        # 防回路（循环图）：确定本 UNREACHABLE 的 origin（首个产出节点+激活）。
        # 已带 origin 的是透传来的，沿用；否则本节点就是 origin，盖戳。
        origin = actx.framework_meta.get("_unreachable_origin")
        if origin is None:
            origin = (self.node_key, actx.activation_id)
        else:
            # 跨进程透传时 framework_meta 走 wire 序列化（transport），tuple 会被
            # 还原成 list → 不可 hash。统一归一为 tuple，保证 visit_key 可进 set。
            origin = tuple(origin) if isinstance(origin, list) else origin
        visit_key = (origin, self.node_key, actx.or_group)
        if visit_key in self.ctx._unreachable_visited:
            # 同一来源的 UNREACHABLE 已沿本 (node, group) 透传过 → 环上重入，停。
            return
        self.ctx._unreachable_visited.add(visit_key)
        # origin 戳进出站 framework_meta（下游透传时识别同一来源）。actx 在
        # relay/dead 路径里都是新建的，framework_meta 是独立 dict，可原地写。
        actx.framework_meta = {**actx.framework_meta, "_unreachable_origin": origin}

        # 按激活的 OR group 取 ctrl_edges：sink 身份的 group（GraphCallNode 的
        # wait_*/finish_*）登记为空 → 不会向下游传 UNREACHABLE，从根上消除回路。
        # 先按静态边顺序生成不可变发送参数，再并发等待，避免 fan-out 场景将多个
        # 远端 RTT 串联；每条边的 activation/slot 仍独立，协议语义不变。
        sends = []
        for ce in target_edges:
            downstream_act_id = self._compute_downstream_activation_id(
                sink=ce.sink, sink_or_group=ce.or_group,
                actx=actx, producer_yield_idx=producer_yield_idx,
            )
            outbound_diamond_roots = self._maintain_diamond_roots(
                actx=actx, sink=ce.sink, sink_or_group=ce.or_group,
                producer_yield_idx=producer_yield_idx,
            )
            sends.append(self._send_one(
                actx, ce, downstream_act_id, producer_yield_idx,
                actx.inbound_seq_id, actx.inbound_first_seq, outbound_diamond_roots,
                ctrl_kind=CtrlKind.UNREACHABLE, reason=reason,
                error_payload=error_payload,
            ))
        await asyncio.gather(*sends)

    async def _propagate_unreachable_to_downstream(
        self,
        msg: FrameMessage,
        *,
        reason: UnreachableReason,
        error_payload: Optional[Dict[str, Any]],
    ) -> None:
        """直连节点收到 UNREACHABLE：自己不激活，但把 UNREACHABLE 沿 ctrl_edges 传。

        防回路由 _send_unreachable_to_all_ctrl_edges 的 origin 去重统一处理
        （循环图里 ctrl_edges 成环，靠 (origin, node, group) 去重斩断重入）。
        """
        actx = _ActivationCtx(
            node_key=self.node_key,
            activation_id=msg.activation_id,
            or_group=msg.or_group,
            inbound_seq_id=msg.seq_id,
            inbound_first_seq=msg.first_seq,
            inbound_diamond_roots=list(msg.diamond_roots),
            input_params={},
            session_id=msg.session_id,
            user_meta=dict(msg.user_meta),
            framework_meta=dict(msg.framework_meta),
        )
        await self._send_unreachable_to_all_ctrl_edges(
            actx, reason=reason, producer_yield_idx=msg.producer_yield_idx,
            error_payload=error_payload,
        )

    async def _propagate_dead(
        self,
        bucket: Bucket,
        reason: UnreachableReason,
    ) -> None:
        """汇聚桶 DEAD → 沿 ctrl_edges 向下游传 UNREACHABLE（reason 透传/转换）。

        如果本节点是 SLB，先给自己 SLB 发 DEAD 落定（让 SLB 知道这个 group
        在该 seq 下不会激活，参与 next_seq 推进判定）。

        **session_id / seq_id 取值优先级**：
          1. 桶上 NodeController 在 _route_to_bucket 时记录的 inbound_* 字段
             （即使桶里 received_inputs 全空也能取到——关键 slot UNREACHABLE
             场景下 last_payload 为 None，必须用桶记录字段兜底）
          2. last_payload（向后兼容）
        """
        last = self._last_payload(bucket)
        # 优先用桶记录字段（DEAD 桶可能 received 全空）；fallback 到 last_payload
        eff_seq_id = bucket.inbound_seq_id or (last.seq_id if last else None)
        eff_first_seq = bucket.inbound_first_seq or (last.first_seq if last else None)
        eff_session_id = bucket.inbound_session_id or (
            last.meta.get("session_id") if last else None
        )
        # diamond_roots：用桶记录的（覆盖所有进来信号），DEAD 透传时下游 activation_id
        # 仍能正确路由到对应 yield 的下游桶（关键修复：之前写死 [] 导致 DEAD 透传走
        # 错桶——比如 yield #0 的 vision UNREACHABLE 错被路由到 yield #1 generate 桶）
        eff_diamond_roots = list(bucket.inbound_diamond_roots) or (
            list(last.diamond_roots) if last else []
        )
        actx = _ActivationCtx(
            node_key=self.node_key,
            activation_id=bucket.bucket_id.activation_id,
            or_group=bucket.bucket_id.or_group,
            inbound_seq_id=eff_seq_id,
            inbound_first_seq=eff_first_seq,
            inbound_diamond_roots=eff_diamond_roots,
            input_params={},
            session_id=eff_session_id,
        )

        # SLB 节点：发 DEAD 落定到自己的 SLB
        if self.is_slb:
            await self._slb.submit_group_dead(
                seq_id=actx.inbound_seq_id,
                first_seq=actx.inbound_first_seq,
                or_group=bucket.bucket_id.or_group,
                session_id=actx.session_id,
                gc_rid=self.ctx.gc_rid,
            )

        # 单条 error_payload（取桶里第一个）
        err_payload = next(iter(bucket.error_payloads.values()), None) if bucket.error_payloads else None
        await self._send_unreachable_to_all_ctrl_edges(
            actx, reason=reason, producer_yield_idx=bucket.last_producer_yield_idx,
            error_payload=err_payload,
        )
