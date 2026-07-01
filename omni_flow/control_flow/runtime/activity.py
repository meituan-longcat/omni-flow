"""ActivityTracker（§7）：在飞节点单元集合 + system_finish 监督。

按 REFACTOR_PROMPT.md §7 / §A.5 实现。Phase 2 范围：

实现：
- ActivityKey 3 字段（§A.1：gc_rid / owner_node / activation_id；不含 frame_id —— 新设计已被 activation_id 吸收）
- register / unregister / cancel_gc / wait_gc_idle / cleanup_gc / heartbeat
- 集合空 → 触发 on_gc_idle 钩子（用于 system_finish）

不实现（留 Phase 5）：
- 心跳超时**自动 cancel** 闭环（§7.5）：`find_stuck_activities` 诊断 API 已实现（扫
  in_flight 找超时项），但无 watcher 周期性调它、也无 `heartbeat()` 调用点喂
  `last_progress_ts`（当前恒为 register_ts）。故为可调用的诊断接口，未接成"防 hang
  自动 cancel"。
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Dict, List, NamedTuple, Optional, Set

from omni_flow.control_flow.graph.static_plan import NodeKey

logger = logging.getLogger(__name__)


class ActivityKey(NamedTuple):
    """节点激活身份（§A.1）。

    frame_id 在新设计里已被 activation_id 吸收（§7.1 文档里写 4 字段是历史
    残留，§A.1 已统一为 3 字段）。同一节点同一 activation_id 内只允许一次激活。
    """
    gc_rid: str
    owner_node: NodeKey
    activation_id: str


@dataclass
class ActivityInfo:
    activity_key: ActivityKey
    register_ts: float
    last_progress_ts: float
    cancelled: bool = False


class ActivityTracker:
    """全局唯一在飞集合（一个进程一个）。

    设计：
    - ``in_flight`` 主表
    - ``by_gc`` GC 维度索引（O(1) 判断 GC 是否 idle）
    - ``gc_idle_events`` 每 GC 一个 asyncio.Event，集合空时 set；GCScheduler /
      system_finish_watcher 在等这个
    - ``cancelled_gcs`` 标记已 cancel 的 GC
    """

    def __init__(self):
        self.in_flight: Dict[ActivityKey, ActivityInfo] = {}
        self.by_gc: Dict[str, Set[ActivityKey]] = {}
        self.gc_idle_events: Dict[str, asyncio.Event] = {}
        self.cancelled_gcs: Set[str] = set()
        # 收集每个 GC 上出现过的 UNREACHABLE reason（去重 set）+ 第一条 error_payload
        # —— graph_call 出口 finalize 时按 cancel > error > empty 优先级决策状态
        self.collected_reasons: Dict[str, Set[str]] = {}
        self.first_error_payload: Dict[str, Dict] = {}
        # asyncio.Lock —— 本 Phase 单线程 event loop 内调用足够；多线程外层串行化
        self._lock = asyncio.Lock()

    # ── GC 生命周期 ──────────────────────────────────────────────────

    async def bind_gc(self, gc_rid: str) -> None:
        """graph_call 启动时调用，初始化条目。"""
        async with self._lock:
            self.by_gc.setdefault(gc_rid, set())
            ev = self.gc_idle_events.get(gc_rid)
            if ev is None:
                ev = asyncio.Event()
                self.gc_idle_events[gc_rid] = ev
            # 新建 GC 时 idle 状态：尚未注册任何 activity → set
            ev.set()
            logger.debug("[ActivityTracker] bind_gc %s", gc_rid)

    async def cleanup_gc(self, gc_rid: str) -> None:
        """graph_call 退出时清理。"""
        async with self._lock:
            self.by_gc.pop(gc_rid, None)
            self.gc_idle_events.pop(gc_rid, None)
            self.cancelled_gcs.discard(gc_rid)
            self.collected_reasons.pop(gc_rid, None)
            self.first_error_payload.pop(gc_rid, None)
            stale = [k for k in self.in_flight if k.gc_rid == gc_rid]
            for k in stale:
                self.in_flight.pop(k, None)
            logger.debug("[ActivityTracker] cleanup_gc %s (purged %d stale)", gc_rid, len(stale))

    # ── activity 注册 / 注销 ─────────────────────────────────────────

    async def register(self, key: ActivityKey) -> None:
        """节点进入 FIRING 前调用。"""
        async with self._lock:
            now = time.monotonic()
            self.in_flight[key] = ActivityInfo(key, now, now)
            self.by_gc.setdefault(key.gc_rid, set()).add(key)
            ev = self.gc_idle_events.setdefault(key.gc_rid, asyncio.Event())
            ev.clear()
            logger.debug("[ActivityTracker] register %s (gc inflight=%d)",
                         key, len(self.by_gc[key.gc_rid]))

    async def unregister(self, key: ActivityKey) -> None:
        """forward + 所有 ctrl/数据帧 flush 完成后调用（§7.3 时机要求）。"""
        async with self._lock:
            self.in_flight.pop(key, None)
            gc_set = self.by_gc.get(key.gc_rid)
            if gc_set is not None:
                gc_set.discard(key)
                if not gc_set:
                    ev = self.gc_idle_events.get(key.gc_rid)
                    if ev is not None:
                        ev.set()
                    logger.debug("[ActivityTracker] gc %s idle", key.gc_rid)

    def heartbeat(self, key: ActivityKey) -> None:
        """节点每次 yield 时调用（不加锁——单字段写）。"""
        info = self.in_flight.get(key)
        if info is not None:
            info.last_progress_ts = time.monotonic()

    # ── 查询 ─────────────────────────────────────────────────────────

    def is_gc_idle(self, gc_rid: str) -> bool:
        return not self.by_gc.get(gc_rid)

    def gc_inflight_count(self, gc_rid: str) -> int:
        return len(self.by_gc.get(gc_rid, set()))

    def total_inflight(self) -> int:
        return len(self.in_flight)

    async def wait_gc_idle(self, gc_rid: str) -> None:
        """等 GC 完全 idle。用于 system_finish 与 GCScheduler。

        实现用「快路径 + 轮询」而非直接 ``await gc_idle_events[gc_rid].wait()``：
        ``gc_idle_events`` 的 ``asyncio.Event`` 在创建它的 loop 上绑定，而
        ``register``/``unregister`` 可能在另一个 loop（跨进程 IO loop）上创建/切换它，
        ``wait_gc_idle`` 又在 graph_call 消费 loop 上 await——直接 await 会抛
        ``Event is bound to a different event loop``。``is_gc_idle`` 只读
        ``by_gc`` dict（loop 无关），轮询安全。idle-wait 非热路径（GC 收尾），
        20ms 间隔无感。
        """
        if gc_rid not in self.gc_idle_events:
            # 未 bind 直接返回（已 cleanup 过的也走这里）
            return
        while not self.is_gc_idle(gc_rid):
            await asyncio.sleep(0.02)

    # ── cancel ────────────────────────────────────────────────────────

    async def cancel_gc(self, gc_rid: str) -> None:
        """cancel_graph_call 调用：标记 GC cancel，标记所有 activity cancelled。"""
        async with self._lock:
            self.cancelled_gcs.add(gc_rid)
            for key in self.by_gc.get(gc_rid, set()):
                info = self.in_flight.get(key)
                if info is not None:
                    info.cancelled = True
            logger.debug("[ActivityTracker] cancel_gc %s (marked %d activities)",
                         gc_rid, len(self.by_gc.get(gc_rid, set())))

    async def wait_cancelled(self, gc_rid: str) -> None:
        """等到 GC 被 cancel。controller 用它与 anext 一起 asyncio.wait 监听。

        同 ``wait_gc_idle``：用「轮询只读状态」而非 ``await event.wait()``。
        若用一个 ``asyncio.Event`` 来传 cancel 信号，该 event 在创建它的 loop 上
        绑定，而 controller 的 ``_run_forward`` 可能跑在另一个 loop（跨进程 IO
        loop 与 graph_call 消费 loop 不同）——直接 await 会抛 ``Event is bound to
        a different event loop``。``is_cancelled`` 只读 ``cancelled_gcs`` set
        （loop 无关），轮询安全。cancel 是收尾/异常路径非热路径，20ms 间隔无感。
        """
        while not self.is_cancelled(gc_rid):
            await asyncio.sleep(0.02)

    def is_cancelled(self, gc_rid: str) -> bool:
        return gc_rid in self.cancelled_gcs

    def is_activity_cancelled(self, key: ActivityKey) -> bool:
        info = self.in_flight.get(key)
        return info.cancelled if info is not None else False

    # ── reason 收集 + finalize ───────────────────────────────────────

    def record_reason(self, gc_rid: str, reason: str,
                      error_payload: Optional[Dict] = None) -> None:
        """controller 在发 UNREACHABLE 时调，记录该 GC 上出现过的 reason。"""
        self.collected_reasons.setdefault(gc_rid, set()).add(reason)
        if reason == "error" and error_payload and gc_rid not in self.first_error_payload:
            self.first_error_payload[gc_rid] = error_payload

    def finalize_status(self, gc_rid: str) -> str:
        """按 cancel > error > empty / dead_propagate 优先级决策 GC 终结状态。

        返回 "cancelled" / "error" / "finish_empty" / "finish_normal"。
        """
        reasons = self.collected_reasons.get(gc_rid, set())
        if "cancel" in reasons or gc_rid in self.cancelled_gcs:
            return "cancelled"
        if "error" in reasons:
            return "error"
        if "empty" in reasons or "dead_propagate" in reasons:
            return "finish_empty"
        return "finish_normal"

    def get_error_payload(self, gc_rid: str) -> Optional[Dict]:
        return self.first_error_payload.get(gc_rid)

    # ── 心跳超时检测（§7.5）─────────────────────────────────────────

    def find_stuck_activities(
        self, timeout_sec: float, now: Optional[float] = None,
    ) -> List["StuckActivityReport"]:
        """扫一次 in_flight，找超过 timeout_sec 没 heartbeat 的 activity。

        返回 StuckActivityReport 列表（含 ActivityKey + 卡了多久）。框架/业务层
        可基于此 log warn + dump 桶状态 + 决定是否 auto cancel。
        """
        if now is None:
            now = time.monotonic()
        out: List[StuckActivityReport] = []
        for key, info in self.in_flight.items():
            elapsed = now - info.last_progress_ts
            if elapsed > timeout_sec:
                out.append(StuckActivityReport(
                    activity_key=key,
                    elapsed_sec=elapsed,
                    last_progress_ts=info.last_progress_ts,
                    cancelled=info.cancelled,
                ))
        return out


@dataclass
class StuckActivityReport:
    """心跳超时报告（§7.5）。"""
    activity_key: ActivityKey
    elapsed_sec: float
    last_progress_ts: float
    cancelled: bool
