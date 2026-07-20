"""Aggregator（§4.4）——定期合并 Span → 累计/滑窗双轨统计，丢弃原始 Span。

每个 tag_pair 维护：
  - 累计轨（cumulative）：RunningStat，进程启动以来全量，永不清空。
  - 滑窗轨（windowed）：WindowedStat 环形分桶，多窗口 1min/5min/15min（§4.4）。

后台线程周期 drain pending span → 双轨；close 后原始 Span 即丢，内存有界。

StatSnapshot 是回收（§7）用的不可变快照：每 tag_pair 出 {cum, w60, w300, w900}
四份 RunningStat，各自可序列化（t-digest 质心列表）。
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from omni_flow.control_flow.timeline import config
from omni_flow.control_flow.timeline.event import Span
from omni_flow.control_flow.timeline.stats import RunningStat

logger = logging.getLogger(__name__)

# 指标名（metric_intervals 产出的稳定名）。单字符串键，不再是 tag_pair 元组。
MetricName = str

# 跨角色单跳（§6）：上游发起 → 本角色接收到请求（_start）。
CROSS_ROLE_METRIC: MetricName = "_upstream_send→_start"


def _iface_of(node: str) -> str:
    """从 node key 取 interface 短名（末段）。

    node 形如 "llm.interface.generate" / "entry.graph_call.send_request"，取最后一段
    作为 interface 名，让报表按 interface 区分（同 role 多 interface 不再混在一起）。
    """
    return node.rsplit(".", 1)[-1] if node else "?"


def _prefix_of(key: Any) -> str:
    """metric 前缀 = interface 短名 [+ "/" + or_group]。

    or_group 为空（图入口 / 无分组）时省略，前缀就是 interface；否则
    "generate/input_1"，区分同一 interface 下不同 OR group 的激活。
    """
    iface = _iface_of(key.node)
    og = getattr(key, "or_group", "") or ""
    return f"{iface}/{og}" if og else iface


class WindowedStat:
    """环形分桶滑窗（§4.4）。bucket_sec=10, n_buckets=90 → 覆盖最长 900s=15min。

    每桶一个 RunningStat，按 wall-clock 时间片轮转；查询某窗口时 merge 窗口内未过期
    的桶。轮转到新时间片时该桶重置（丢弃 15min 前的数据）。
    """

    __slots__ = ("_bucket_sec", "_n", "_epochs", "_stats")

    def __init__(self, bucket_sec: int = 10, n_buckets: int = 90):
        self._bucket_sec = bucket_sec
        self._n = n_buckets
        self._epochs: List[int] = [-1] * n_buckets     # 每桶当前所属时间片 idx
        self._stats: List[RunningStat] = [RunningStat() for _ in range(n_buckets)]

    def add(self, dt: float, now_wall: float) -> None:
        idx = int(now_wall // self._bucket_sec)
        slot = idx % self._n
        if self._epochs[slot] != idx:               # 轮转到新时间片 → 重置该桶
            self._epochs[slot] = idx
            self._stats[slot] = RunningStat()
        self._stats[slot].add(dt)

    def window(self, span_sec: int, now_wall: float) -> RunningStat:
        """merge 最近 span_sec 内未过期的桶 → 一个合并 RunningStat。"""
        cur_idx = int(now_wall // self._bucket_sec)
        n_span = max(1, span_sec // self._bucket_sec)
        cutoff = cur_idx - n_span
        out = RunningStat()
        for slot in range(self._n):
            if self._epochs[slot] > cutoff:
                out.merge(self._stats[slot])
        return out


@dataclass
class StatSnapshot:
    """回收用不可变快照（§7.2）。metric_name → {window_name: RunningStat}。

    window_name ∈ {"cum", "w60", "w300", "w900"}（键随 windows 配置变化）。
    """
    data: Dict[MetricName, Dict[str, RunningStat]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            name: {win: st.to_dict() for win, st in wins.items()}
            for name, wins in self.data.items()
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "StatSnapshot":
        data: Dict[MetricName, Dict[str, RunningStat]] = {}
        for name, wins in d.items():
            data[name] = {
                win: RunningStat.from_dict(st) for win, st in wins.items()
            }
        return cls(data=data)

    def merge(self, other: "StatSnapshot") -> None:
        """跨角色/跨实例合并（§7.3）：同 metric 同 window 的 RunningStat 逐个 merge。"""
        for name, wins in other.data.items():
            dst = self.data.setdefault(name, {})
            for win, st in wins.items():
                if win in dst:
                    dst[win].merge(st)
                else:
                    cp = RunningStat()
                    cp.merge(st)
                    dst[win] = cp


class Aggregator:
    def __init__(
        self, *,
        flush_interval: Optional[float] = None,
        windows: Optional[Tuple[int, ...]] = None,
        bucket_sec: int = 10,
        max_pending: int = 4096,
    ):
        self._flush_interval = flush_interval if flush_interval is not None else config.flush_interval_sec()
        self._windows = windows if windows is not None else config.windows_sec()
        self._bucket_sec = bucket_sec
        n_buckets = max((max(self._windows) // bucket_sec) + 1, 1) if self._windows else 1
        self._n_buckets = n_buckets
        self._max_pending = max_pending

        self._lock = threading.Lock()
        self._cum: Dict[MetricName, RunningStat] = {}
        self._win: Dict[MetricName, WindowedStat] = {}
        self._pending: List[Span] = []

        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        # 后台线程每轮 flush 前调用的钩子（recorder 用它做陈旧 span 回收）。
        self.pre_flush_hook: Optional[Any] = None

    # ── 生命周期 ──────────────────────────────────────────────────────

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run, name="timeline-aggregator", daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        t = self._thread
        if t is not None:
            t.join(timeout=2.0)
        self._thread = None

    def _run(self) -> None:
        while not self._stop_event.wait(self._flush_interval):
            try:
                if self.pre_flush_hook is not None:
                    self.pre_flush_hook()      # recorder.reap_stale：陈旧 span 兜底回收
                self._flush_once()
            except Exception:
                logger.exception("[timeline] aggregator flush failed")

    # ── 写入 / flush ──────────────────────────────────────────────────

    def submit(self, span: Span) -> None:
        with self._lock:
            self._pending.append(span)
            over = len(self._pending) >= self._max_pending
        if over:
            self._flush_once()

    def flush(self) -> None:
        """显式 flush（快照前调，保证 pending 已并入）。"""
        self._flush_once()

    def _flush_once(self) -> None:
        # drain 与 absorb 都在锁内：_absorb 会新增 dict key / 改 RunningStat /
        # WindowedStat，若不持锁，snapshot（持锁读 _cum/_win）会撞见"dict changed
        # size during iteration"或撕裂读。_absorb 仅纳秒级 add，持锁不影响 submit。
        with self._lock:
            batch, self._pending = self._pending, []
            if not batch:
                return
            now_wall = time.time()
            for sp in batch:
                # 前缀 = interface 短名 + OR group，让同一 role 下不同 interface、
                # 不同 OR group 的同名区间分开统计（"generate/input_0/_activate→..."）。
                prefix = _prefix_of(sp.span_key)
                # 稳定命名区间（§5.3）——不受 multi-yield 缓冲乱序影响。
                for name, dt in sp.metric_intervals():
                    self._absorb(f"{prefix}/{name}", dt, now_wall)
                cross = sp.cross_role_dt()
                if cross is not None:
                    self._absorb(f"{prefix}/{CROSS_ROLE_METRIC}", cross, now_wall)
                # total：整条链路端到端耗时（上游发起 → 最后一个点，O(1)）。
                total = sp.total_dt()
                if total is not None:
                    self._absorb(f"{prefix}/total", total, now_wall)
                # 计数/数值统计（record_value）：直接把数字喂进 RunningStat（非取差）。
                for vname, val in sp.values:
                    self._absorb(f"{prefix}/#{vname}", val, now_wall)

    def _absorb(self, name: MetricName, dt: float, now_wall: float) -> None:
        cum = self._cum.get(name)
        if cum is None:
            cum = RunningStat()
            self._cum[name] = cum
        cum.add(dt)
        win = self._win.get(name)
        if win is None:
            win = WindowedStat(bucket_sec=self._bucket_sec, n_buckets=self._n_buckets)
            self._win[name] = win
        win.add(dt, now_wall)

    # ── 快照 ──────────────────────────────────────────────────────────

    def snapshot(self) -> StatSnapshot:
        now_wall = time.time()
        with self._lock:
            names = list(self._cum.keys())
            snap = StatSnapshot()
            for name in names:
                wins: Dict[str, RunningStat] = {"cum": _clone(self._cum[name])}
                w = self._win.get(name)
                if w is not None:
                    for span_sec in self._windows:
                        wins[f"w{span_sec}"] = w.window(span_sec, now_wall)
                snap.data[name] = wins
        return snap


def _clone(st: RunningStat) -> RunningStat:
    out = RunningStat()
    out.merge(st)
    return out
