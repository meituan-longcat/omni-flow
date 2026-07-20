"""端到端测试 harness：把 GraphCallContext 跑起来。

提供：
- ``run_graph(plan, forward_fns, *, gc_rid, graph_id, source_node, payload)``：
  在内存里启动一个 GC，注入"图入口消息"，等所有 activity idle，返回 transport.history。
- ``collect_to_node(history, to_node)``：从 history 抽取所有发到某节点的消息（按到达顺序）。
- ``terminal_outputs(history)``：抽取无下游节点收到的所有 ARRIVED payload（即"出口"）。
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional, Tuple

from omni_flow.control_flow.graph.static_plan import NodeKey, StaticPlan
from omni_flow.control_flow.runtime.activity import ActivityTracker
from omni_flow.control_flow.runtime.controller import (
    ForwardFn,
    GraphCallContext,
)
from omni_flow.control_flow.runtime.transport import (
    CtrlKind,
    DiamondRootEntry,
    FrameMessage,
    InMemoryTransport,
)


async def run_graph(
    *,
    plan: StaticPlan,
    forward_fns: Dict[NodeKey, ForwardFn],
    gc_rid: str = "gc1",
    graph_id: str = "g",
    source_node: NodeKey,
    payload: Dict[str, Any],
    session_id: Optional[str] = "s1",
    extra_source_nodes: Optional[Dict[NodeKey, Dict[str, Any]]] = None,
    timeout: float = 5.0,
) -> Tuple[InMemoryTransport, ActivityTracker]:
    """启动 GC 并跑到 idle。

    ``source_node`` 是"图入口"——它需要一个 ForwardFn 在 forward_fns 里把
    ``payload`` 字段 yield 出去，本 harness 负责模拟一个 inbound 触发它。

    ``extra_source_nodes`` 用于 graph_call 多 Placeholder 字段都从 send_request 出
    的场景：source_node 持 forward_fn，且本 harness 注入入站 ARRIVED 后让它跑。

    返回：transport（含 history）+ tracker（含 in_flight 残余）。
    """
    transport = InMemoryTransport()
    tracker = ActivityTracker()
    await tracker.bind_gc(gc_rid)

    ctx = GraphCallContext(
        gc_rid=gc_rid,
        graph_id=graph_id,
        static_plan=plan,
        activity_tracker=tracker,
        transport=transport,
        forward_fns=forward_fns,
    )

    # 模拟 source_node 收到一帧 inbound（or_group="input_0"）
    # source_node 的入站对应的是图外（graph_call 调用方）的 Placeholder——
    # 这里我们直接走"汇聚 / 直连"的入站逻辑，但 source_node 通常 has_bucket=False
    # 且 input_0 的 direct_predecessors 是空集 —— 该节点本来就没有"上游"。
    # 所以我们走"内部约定"：直接调用其 forward_fn 走 _dispatch_direct，
    # 但需要先注册一个伪 ActivityKey + run_forward 触发链。
    # 简化起见：直接 ctx 内部找到 source_node 的 NodeController，调一个伪 inbound。

    nc = ctx._node_controllers[source_node]
    fake_msg = FrameMessage(
        gc_rid=gc_rid,
        graph_id=graph_id,
        from_node="__driver__",
        to_node=source_node,
        or_group="input_0",
        slot_id="__driver__",
        activation_id="root_act",
        edge_kind="DATA_FORWARD",
        producer_yield_idx=0,
        ctrl_kind=CtrlKind.ARRIVED,
        seq_id=None,
        first_seq=None,
        diamond_roots=[],
        payload=dict(payload),
        session_id=session_id,
    )

    # source_node 必须是 has_bucket=False（图入口不接 join）
    # 直接走 _dispatch_direct 路径
    await nc._dispatch_direct(fake_msg)

    # 等其他 activity 跑完
    try:
        await asyncio.wait_for(tracker.wait_gc_idle(gc_rid), timeout=timeout)
    except asyncio.TimeoutError:
        # 留给调用方诊断
        pass
    await transport.flush()
    return transport, tracker


def collect_to_node(history: List[FrameMessage], to_node: NodeKey) -> List[FrameMessage]:
    return [m for m in history if m.to_node == to_node]


def collect_arrived_to(history: List[FrameMessage], to_node: NodeKey) -> List[FrameMessage]:
    return [m for m in history
            if m.to_node == to_node and m.ctrl_kind == CtrlKind.ARRIVED]


def collect_unreachable_to(history: List[FrameMessage], to_node: NodeKey) -> List[FrameMessage]:
    return [m for m in history
            if m.to_node == to_node and m.ctrl_kind == CtrlKind.UNREACHABLE]
