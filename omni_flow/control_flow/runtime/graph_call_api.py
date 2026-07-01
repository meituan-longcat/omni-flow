"""graph_call 业务侧入口（§A.9 / 附录 B / §1.5 附 8）。

提供两个 API：

- ``graph_call(...)`` async generator：业务侧 ``async for result in graph_call(...)``
  按帧消费 wait / finish / error
- ``graph_call_with_cancel(...)`` 高级 wrapper：封装 ``async for`` 循环 + 超时
  + ``on_result`` 返回 False 时自动 cancel

集成 GCScheduler（§6.6 session-scoped GC 串行）+ ActivityTracker.finalize_status
（§4.4.6 reason 优先级）。
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, Optional

from omni_flow.control_flow.graph.static_plan import NodeKey, StaticPlan
from omni_flow.control_flow.runtime.activity import ActivityTracker
from omni_flow.control_flow.runtime.controller import (
    ForwardFn,
    GraphCallContext,
)
from omni_flow.control_flow.runtime.gc_scheduler import GCScheduler
from omni_flow.control_flow.runtime.transport import (
    CtrlKind,
    FrameMessage,
    GraphCallResult,
    InMemoryTransport,
    Transport,
)

logger = logging.getLogger(__name__)


def _gen_gc_rid() -> str:
    return f"gc_{uuid.uuid4().hex[:12]}"


async def graph_call(
    *,
    plan: StaticPlan,
    transport: Transport,
    activity_tracker: ActivityTracker,
    gc_scheduler: GCScheduler,
    forward_fns: Dict[NodeKey, ForwardFn],
    source_node: NodeKey,
    name: str,
    session_id: Optional[str] = None,
    input_params: Optional[Dict[str, Any]] = None,
    gc_rid: Optional[str] = None,
    graph_id: str = "g",
    local_role: Optional[str] = None,
    release_tmp_cache_fn: Optional[Any] = None,
    cancel_pre_call: bool = True,
) -> AsyncIterator[GraphCallResult]:
    """业务侧 graph_call 入口——async iterator。

    内部流程：
      1. ``GCScheduler.admit(session_id, gc_rid)`` 等队列入场
      2. ``ActivityTracker.bind_gc(gc_rid)``
      3. 创建 ``GraphCallContext`` —— 注册所有节点的 inbound handler
      4. 注入 ``source_node`` 的 inbound 触发整图 forward
      5. 边等 result_queue 边 yield；同时监听 GC idle
      6. GC idle 后按 finalize_status 决定收尾（finish / error / cancelled / empty）
      7. ``GCScheduler.on_gc_finished`` + ``ActivityTracker.cleanup_gc``
    """
    if gc_rid is None:
        gc_rid = _gen_gc_rid()
    if session_id is None:
        session_id = ""
    if input_params is None:
        input_params = {}

    # 跟踪本 GC 是否 yield 过任何 finish 帧（业务 graph 的 finish_flags_or 路径）
    finish_yielded = [False]

    # 1. 入场许可——前面 GC 没结束在这里阻塞
    # cancel_pre_call：先 cancel 同 session 前序 GC，加速其退出（仅加速，不替换
    # admit 的 FIFO 串行不变量）。对齐老版 role.py cancel_pre_call 语义。
    if cancel_pre_call:
        for _prev in await gc_scheduler.prior_rids(session_id, gc_rid):
            await activity_tracker.cancel_gc(_prev)
    await gc_scheduler.admit(session_id, gc_rid)

    try:
        # 2. bind GC
        await activity_tracker.bind_gc(gc_rid)

        # 3. 创建 context
        ctx = GraphCallContext(
            gc_rid=gc_rid, graph_id=graph_id,
            static_plan=plan, activity_tracker=activity_tracker,
            transport=transport, forward_fns=forward_fns,
            local_role=local_role,
            release_tmp_cache_fn=release_tmp_cache_fn,
        )

        # 4. 注入 source 触发图
        nc = ctx._node_controllers[source_node]
        fake_msg = FrameMessage(
            gc_rid=gc_rid, graph_id=graph_id,
            from_node="__driver__", to_node=source_node,
            or_group="input_0", slot_id="__driver__",
            activation_id="root", edge_kind="DATA_FORWARD",
            producer_yield_idx=0, ctrl_kind=CtrlKind.ARRIVED,
            payload=dict(input_params),
            session_id=session_id,
        )

        # 启动 source forward 协程（不 await——让它在后台跑，主协程拉 result_queue）
        async def _drive_source():
            try:
                await nc._dispatch_direct(fake_msg)
            except Exception:
                logger.exception("[graph_call %s] source dispatch raised", gc_rid)

        source_task = asyncio.create_task(_drive_source())

        result_queue = ctx.get_result_queue()
        # 记录消费侧 loop —— push_result 在另一个 loop（跨进程入站 IO loop）被调用时
        # 用 cross_loop_call 唤醒本 loop。对齐 v1 role.py 的 queue_loop 捕获。
        ctx._consumer_loop = asyncio.get_running_loop()

        # 5. 边消费 result 边等 GC idle —— 用两个 task 竞速 + queue.get()
        idle_event = activity_tracker.gc_idle_events.get(gc_rid)

        async def _wait_idle():
            await activity_tracker.wait_gc_idle(gc_rid)

        idle_task = asyncio.create_task(_wait_idle())

        try:
            while True:
                # 拉一条 result，最多等到 idle 触发
                getter = asyncio.create_task(result_queue.get())
                done, pending = await asyncio.wait(
                    [getter, idle_task],
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if getter in done:
                    result: GraphCallResult = getter.result()
                    if result.kind == "finish":
                        finish_yielded[0] = True
                    yield result
                    # 检查 idle 但仍然让 result_queue 排空
                    continue
                # idle 触发——但 result_queue 还可能有残留 result
                getter.cancel()
                try:
                    await getter
                except asyncio.CancelledError:
                    pass
                # 把 queue 里残留的 result 全 yield
                while not result_queue.empty():
                    leftover = result_queue.get_nowait()
                    if leftover.kind == "finish":
                        finish_yielded[0] = True
                    yield leftover
                break

            # 6. finalize：按 reason 优先级 yield 终结 result（如果业务侧没自己 finish）
            status = activity_tracker.finalize_status(gc_rid)
            if status == "error":
                err = activity_tracker.get_error_payload(gc_rid) or {}
                yield GraphCallResult(kind="error", data=dict(err), rid=gc_rid)
            elif status == "cancelled":
                yield GraphCallResult(kind="error",
                                      data={"error_msg": "cancelled"}, rid=gc_rid)
            elif status == "finish_empty":
                yield GraphCallResult(kind="finish",
                                      data={"__system_finish__": []}, rid=gc_rid)
            elif status == "finish_normal" and not finish_yielded[0]:
                # finish_normal 兜底：图没有 finish_flags_or 配置（业务靠 wait_outputs
                # 串流），整 GC 跑完后业务侧需要一帧 finish 信号收尾
                yield GraphCallResult(kind="finish",
                                      data={"__system_finish__": []}, rid=gc_rid)
            # finish_normal + finish_yielded：业务自己 yield 过 finish，无需再发
        finally:
            # 等 source task 收尾（避免泄漏）
            if not source_task.done():
                try:
                    await asyncio.wait_for(source_task, timeout=1.0)
                except asyncio.TimeoutError:
                    source_task.cancel()
                    try:
                        await source_task
                    except asyncio.CancelledError:
                        pass
            if not idle_task.done():
                idle_task.cancel()
                try:
                    await idle_task
                except asyncio.CancelledError:
                    pass
    finally:
        # 7. 清理 + 通知 GCScheduler 推进下一个 GC
        try:
            ctx.unregister_local_handlers()
        except Exception:
            logger.exception("[graph_call %s] unregister_local_handlers failed", gc_rid)
        await activity_tracker.cleanup_gc(gc_rid)
        await gc_scheduler.on_gc_finished(session_id, gc_rid)


# ============================================================================
# graph_call_with_cancel —— 高级 wrapper
# ============================================================================

async def graph_call_with_cancel(
    *,
    plan: StaticPlan,
    transport: Transport,
    activity_tracker: ActivityTracker,
    gc_scheduler: GCScheduler,
    forward_fns: Dict[NodeKey, ForwardFn],
    source_node: NodeKey,
    name: str,
    session_id: str,
    input_params: Dict[str, Any],
    on_result: Callable[[GraphCallResult], Awaitable[bool]],
    on_cancel: Optional[Callable[[], Awaitable[None]]] = None,
    timeout: Optional[float] = None,
    gc_rid: Optional[str] = None,
    graph_id: str = "g",
) -> str:
    """高级 wrapper：封装 ``async for`` 循环 + 超时定时器 + on_result 返回 False
    时触发 cancel。

    返回 GC 终结状态（"finish_normal" / "finish_empty" / "error" / "cancelled"）。
    """
    if gc_rid is None:
        gc_rid = _gen_gc_rid()
    if session_id is None:
        session_id = ""
    cancelled = [False]

    async def _do_cancel():
        cancelled[0] = True
        await activity_tracker.cancel_gc(gc_rid)
        if on_cancel is not None:
            await on_cancel()

    timeout_task = None
    if timeout is not None:
        async def _timeout_watcher():
            try:
                await asyncio.sleep(timeout)
                if not cancelled[0]:
                    logger.info("[graph_call_with_cancel %s] timeout %.1fs → cancel",
                                gc_rid, timeout)
                    await _do_cancel()
            except asyncio.CancelledError:
                pass
        timeout_task = asyncio.create_task(_timeout_watcher())

    # 跟踪 graph_call 内部 yield 的最后一个 status 决定（finalize 在 cleanup_gc
    # 前算好；cleanup 后 collected_reasons 会清，finalize 又会回到 finish_normal）。
    # 所以我们靠 yield 出来的 result 的 kind 反推：error / cancel 优先，其余走 finish。
    saw_error = [False]
    saw_cancel = [False]
    saw_finish = [False]

    try:
        async for result in graph_call(
            plan=plan, transport=transport,
            activity_tracker=activity_tracker, gc_scheduler=gc_scheduler,
            forward_fns=forward_fns, source_node=source_node,
            name=name, session_id=session_id,
            input_params=input_params, gc_rid=gc_rid, graph_id=graph_id,
        ):
            if result.kind == "error":
                if result.data.get("error_msg") == "cancelled":
                    saw_cancel[0] = True
                else:
                    saw_error[0] = True
            elif result.kind == "finish":
                saw_finish[0] = True
            keep = await on_result(result)
            if keep is False and not cancelled[0]:
                logger.info("[graph_call_with_cancel %s] on_result returned False → cancel",
                            gc_rid)
                await _do_cancel()
    finally:
        if timeout_task is not None and not timeout_task.done():
            timeout_task.cancel()
            try:
                await timeout_task
            except asyncio.CancelledError:
                pass

    # 优先级 cancel > error > finish > finish_normal（fallback）
    if saw_cancel[0] or cancelled[0]:
        return "cancelled"
    if saw_error[0]:
        return "error"
    if saw_finish[0]:
        return "finish_normal"
    return "finish_empty"


