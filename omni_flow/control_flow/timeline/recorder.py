"""TimelineRecorder（§4.2）——加锁递增记录 + span 管理 + 会话化 profile。

进程级单例（每个 RoleImpl 一个）。职责：
  - 管理"活跃 span 表"，加锁 append Event（单调钳位）。
  - close span 后转交 aggregator（常驻双轨 + 可选 session 专用轨）。
  - §7.5 会话化 profile：begin/end_profile_session 挂/摘 session 专用 aggregator，
    stop 时返回这段 start→stop 的增量快照。

线程模型：record 可能来自 ZmqServer IO loop 线程（入站切面 §5.1）、GC runtime loop
（forward 切面 §5.2/5.3）、业务 forward 内（用户 record）。故用 ``threading.Lock``
（非 asyncio.Lock）跨线程共享。持锁窗口只覆盖 dict/list 操作，绝不跨 IO/await。
"""

from __future__ import annotations

import contextlib
import logging
import threading
from typing import Any, Dict, Optional

from omni_flow.control_flow.timeline import clock, config
from omni_flow.control_flow.timeline.aggregator import Aggregator
from omni_flow.control_flow.timeline.context import get_current_span
from omni_flow.control_flow.timeline.event import Event, Span, SpanKey

logger = logging.getLogger(__name__)


class TimelineRecorder:
    def __init__(self, role: str):
        self._role = role
        self._lock = threading.Lock()
        self._active: Dict[SpanKey, Span] = {}
        self._seq = 0
        # 常驻聚合（累计+滑窗双轨，§4.4）。仅 enabled 时启动后台 flush 线程。
        self._agg = Aggregator()
        # §7.5：session 名 → 专用 aggregator（只吸收该 session 期间的 span）。
        self._sessions: Dict[str, Aggregator] = {}
        self._started = False
        # 陈旧 span 回收阈值（秒）：最后事件早于此值的未 close span 强制 flush。
        self._reap_age_sec = 300.0

    @property
    def role(self) -> str:
        return self._role

    @property
    def aggregator(self) -> Aggregator:
        return self._agg

    def start(self) -> None:
        """启动常驻 aggregator 后台 flush 线程。enabled 时由 RoleImpl 调一次。"""
        if self._started:
            return
        # 后台每轮 flush 前回收陈旧未 close 的 span（§11 防泄漏兜底）。
        self._agg.pre_flush_hook = lambda: self.reap_stale(self._reap_age_sec)
        self._agg.start()
        self._started = True

    def stop(self) -> None:
        self._agg.stop()
        for agg in self._sessions.values():
            agg.stop()
        self._started = False

    # ── 热路径 API ────────────────────────────────────────────────────

    def open_span(
        self, key: SpanKey, *,
        remote_send_wall: Optional[float] = None,
        arrive_wall: Optional[float] = None,
    ) -> None:
        if not config.is_enabled():
            return
        with self._lock:
            sp = self._active.get(key)
            if sp is None:
                self._active[key] = Span(
                    span_key=key, remote_send_wall=remote_send_wall,
                    arrive_wall=arrive_wall,
                )
            else:
                # 已存在（先 record 后 open 的容错路径）：补 wall 锚点。
                if remote_send_wall is not None and sp.remote_send_wall is None:
                    sp.remote_send_wall = remote_send_wall
                if arrive_wall is not None and sp.arrive_wall is None:
                    sp.arrive_wall = arrive_wall

    def record(
        self, key: SpanKey, tag: str, *,
        attrs: Optional[Dict[str, Any]] = None,
        ts: Optional[float] = None,
    ) -> None:
        if not config.is_enabled():
            return
        with self._lock:
            sp = self._active.get(key)
            if sp is None:                       # 未 open 先 record → lazy open
                sp = Span(span_key=key)
                self._active[key] = sp
            now = ts if ts is not None else clock.now()
            if sp.events and now < sp.events[-1].ts:
                now = sp.events[-1].ts           # 单调钳位（§4.2）——保证取差非负
            sp.events.append(Event(tag=tag, ts=now, seq=self._seq, attrs=attrs))
            self._seq += 1

    def record_activate(self, key: SpanKey) -> None:
        """记录 `_activate`，但先隔离"同 span_key 被复用"的污染。

        同一 (gc_rid, node, activation_id, or_group) 可能被 `_run_forward` 复用（SLB
        重放 / DynamicBatching 回填多次触发 / 同 gc_rid 多轮），若旧 span 未 close 就被
        新激活的点追加，一个 span 里会出现两组 activate/iface_begin/iface_end，通用相邻
        取差就产出 `iface_end→activate` / `begin→begin` / `end→end` 这类畸形跨激活区间。

        对策：若当前 key 已有 span 且里面**已含 `_activate`**（= 上一次激活已开始、本次
        是复用），先 close 旧 span（正常 flush 进聚合），再新建，从本次 `_activate` 重新
        开始。首次激活（span 只有入站 `_start`/`_copy_done`/`_dep_ready`，无 `_activate`）
        不切，保留跨阶段语义。
        """
        if not config.is_enabled():
            return
        need_close = False
        with self._lock:
            sp = self._active.get(key)
            if sp is not None and any(e.tag == "_activate" for e in sp.events):
                need_close = True
        if need_close:
            self.close_span(key)                 # flush 旧激活（含它自己的 begin/end）
        self.record(key, "_activate")

    def record_value(self, key: SpanKey, name: str, value: float) -> None:
        """记录一个数值（计数/大小等，如 batch_size=32、n_tokens=128）。

        与时间戳 record 不同：value 不取差，聚合时直接喂进 RunningStat，统计该数字的
        count / avg / min / max / 分位。用于观测吞吐、批大小、token 数等非耗时量。
        """
        if not config.is_enabled():
            return
        try:
            v = float(value)
        except (TypeError, ValueError):
            return
        with self._lock:
            sp = self._active.get(key)
            if sp is None:
                sp = Span(span_key=key)
                self._active[key] = sp
            sp.values.append((name, v))

    # ── 业务便捷 API（contextvars 取当前 span，供 self._timeline.xxx 直接用）──
    # 与显式传 key 的 record/record_value 区分：这些无需传 key，从 forward 的
    # contextvars span 上下文自动取；仅 forward 内 + 开关开启时生效，否则 no-op。

    def enabled(self) -> bool:
        return config.is_enabled()

    @staticmethod
    def now() -> float:
        """进程内单调时钟（秒）。业务侧手动拓时用（如 token 循环相邻取差）。"""
        return clock.now()

    def mark(self, tag: str, *, attrs: Optional[Dict[str, Any]] = None) -> None:
        """打时间戳点（相邻取差得区间）。tag 不带 "_" 前缀（框架保留）。"""
        if not config.is_enabled():
            return
        key = get_current_span()
        if key is None:
            return
        self.record(key, tag[1:] if tag.startswith("_") else tag, attrs=attrs)

    def value(self, name: str, v: float) -> None:
        """记录数值/计数（不取差，统计该数字本身）。"""
        if not config.is_enabled():
            return
        key = get_current_span()
        if key is None:
            return
        self.record_value(key, name[1:] if name.startswith("_") else name, v)

    @contextlib.contextmanager
    def timed(self, name: str):
        """计时上下文：包裹一段代码，退出时把耗时（毫秒）记为 value（name 加 _ms）。

            with self._timeline.timed("kv_alloc"):
                bk.alloc()
        """
        if not config.is_enabled():
            yield
            return
        key = get_current_span()
        if key is None:
            yield
            return
        metric = name if name.endswith("_ms") else f"{name}_ms"
        metric = metric[1:] if metric.startswith("_") else metric
        _t0 = clock.now()
        try:
            yield
        finally:
            self.record_value(key, metric, (clock.now() - _t0) * 1000.0)

    # ── 框架入站切面（§5.1）：封装 open_span + _start + _copy_done ──────
    # RoleImpl._handle_omni_flow_request 调用，无需在 role.py 里直接碰 clock /
    # SpanKey / config，全部收拢到 recorder。返回 span_key 供后续 _copy_done 用。

    def on_inbound_arrive(
        self, *, gc_rid: str, role: str, to_node: str, activation_id: str,
        or_group: str = "", framework_meta: Optional[Dict[str, Any]] = None,
    ) -> Optional[SpanKey]:
        """入站帧接收点（_start）：建 span + 记 _start + 提取上游发起 wall（跨角色单跳）。

        _start = "本角色接收到请求"的时刻，是整条链路的本地起点；跨角色单跳
        _upstream_send→_start = 上游发起 → 本角色接收到。关闭态返回 None。
        """
        if not config.is_enabled():
            return None
        key = SpanKey(gc_rid, role, to_node, activation_id, or_group or "")
        arrive_mono = clock.now()
        send_wall = (framework_meta or {}).get("_tl_send_wall")
        self.open_span(key, remote_send_wall=send_wall, arrive_wall=clock.wall_now())
        self.record(key, "_start", ts=arrive_mono)
        return key

    def close_span(self, key: SpanKey) -> None:
        if not config.is_enabled():
            # 关闭态也要清理可能残留的活跃 span（开关中途被关的情况）。
            with self._lock:
                self._active.pop(key, None)
            return
        with self._lock:
            sp = self._active.pop(key, None)
            session_aggs = list(self._sessions.values())
        if sp is None:
            return
        sp.closed = True
        self._agg.submit(sp)                     # 常驻双轨
        for agg in session_aggs:                 # 各活跃 session 专用轨
            agg.submit(sp)

    def reap_stale(self, max_age_sec: float = 300.0) -> int:
        """回收陈旧未 close 的 span：最后一个事件早于 max_age_sec 的强制 flush。

        兜底"记了点但没 close"的 span（§11 防泄漏）。这类 span 的来源：
          - 汇聚/abc-merge 节点的入站帧 span（入站帧 key ≠ 激活 key，forward 不 close 它）；
          - join-sink 帧、异常路径漏 close 等。
        不回收它们既内存泄漏、又永不进聚合（跨角色单跳 / _start→_copy_done 看不到）。
        由 aggregator 后台线程每次 flush 时调用。返回本次回收数。
        """
        if not config.is_enabled():
            return 0
        now = clock.now()
        with self._lock:
            stale = [k for k, sp in self._active.items()
                     if sp.events and (now - sp.events[-1].ts) > max_age_sec]
            reaped = [self._active.pop(k) for k in stale]
            session_aggs = list(self._sessions.values())
        for sp in reaped:
            sp.closed = True
            self._agg.submit(sp)
            for agg in session_aggs:
                agg.submit(sp)
        if reaped:
            logger.debug("[timeline] reaped %d stale spans (>%.0fs)", len(reaped), max_age_sec)
        return len(reaped)

    # ── 会话化 profile（§7.5）─────────────────────────────────────────

    def begin_profile_session(self, session: str) -> None:
        """打开进程开关 + 挂一个 session 专用 aggregator，只吸收本 session 的 span。"""
        config.set_enabled(True)
        self.start()
        with self._lock:
            if session not in self._sessions:
                agg = Aggregator()
                agg.start()
                self._sessions[session] = agg

    def end_profile_session(self, session: Optional[str]) -> "StatSnapshot":
        """冻结并返回该 session 的增量快照（这段 start→stop 的分布），随后丢弃专用轨。"""
        with self._lock:
            agg = self._sessions.pop(session, None) if session else None
        if agg is None:
            # 无该 session：返回常驻快照兜底（比抛异常友好）。
            return self._agg.snapshot()
        agg.flush()
        snap = agg.snapshot()
        agg.stop()
        return snap

    # ── 快照（§7.2 zmq dump 用）──────────────────────────────────────

    def snapshot(self, session: Optional[str] = None) -> "StatSnapshot":
        """返回快照。session 指定且存在则返回其增量轨，否则返回常驻双轨快照。"""
        if session:
            with self._lock:
                agg = self._sessions.get(session)
            if agg is not None:
                agg.flush()
                return agg.snapshot()
        self._agg.flush()
        return self._agg.snapshot()


# 延迟 import 供类型注解（避免循环）
from omni_flow.control_flow.timeline.aggregator import StatSnapshot  # noqa: E402
