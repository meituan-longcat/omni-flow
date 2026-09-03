"""Event / Span 数据结构（§4.1）。

Event = 一个时间戳点；Span = 一次激活（一个 SpanKey）内所有 Event 的有序列表。
区间耗时是派生量：相邻 Event 取差（``Span.intervals``）。单调递增由 recorder 保证
（§4.2 单调钳位），故区间恒非负。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

from omni_flow.control_flow.protocol.ids import RequestKey


class SpanKey(NamedTuple):
    """span 身份（§4.1）：对齐 ActivityKey(gc_id, owner_node, activation_id) 再加
    role + or_group。or_group 带默认值 ""（图入口 / 无分组场景），让同一 node 不同
    OR group 的激活分开统计。"""
    gc_id: str
    role: str
    node: str
    activation_id: str
    or_group: str = ""
    session_id: str = ""

    @classmethod
    def for_request(
        cls,
        request_key: RequestKey,
        role: str,
        node: str,
        activation_id: str,
        or_group: str = "",
    ) -> "SpanKey":
        return cls(
            request_key.gc_id,
            role,
            node,
            activation_id,
            or_group,
            request_key.session_id,
        )

    @property
    def request_key(self) -> Optional[RequestKey]:
        if not self.session_id or not self.gc_id:
            return None
        return RequestKey(self.session_id, self.gc_id)


@dataclass(frozen=True)
class Event:
    tag: str            # 阶段名。框架点带 "_" 前缀（如 "_arrive"）；用户点无前缀。
    ts: float           # time.monotonic()，进程内单调
    seq: int            # 进程内全局递增序号（稳定排序 + 丢点检测）
    attrs: Optional[Dict[str, Any]] = None


@dataclass
class Span:
    span_key: SpanKey
    events: List[Event] = field(default_factory=list)
    # §6：上游注入的"下游发起 wall clock"（跨角色单跳换算用）。
    remote_send_wall: Optional[float] = None
    # 本地抵达 wall clock（与 remote_send_wall 配对算跨角色单跳）。
    arrive_wall: Optional[float] = None
    # 计数/数值统计（record_value）：[(name, value), ...]。与时间戳区间分开，聚合时
    # 直接把 value 喂进 RunningStat（统计该数字的 count/avg/分位），非取差。
    values: List[Tuple[str, float]] = field(default_factory=list)
    closed: bool = False

    def intervals(self) -> List[Tuple[str, str, float]]:
        """相邻取差 → [(from_tag, to_tag, dt_seconds)]。单调保证 dt >= 0。

        原始相邻差：对 single-yield 干净，但 multi-yield 因缓冲首帧的追溯发送会让
        _yield / _send 交错，相邻对语义不稳定。聚合默认用 ``metric_intervals``（稳定
        命名区间）；``intervals`` 保留给调试/需要原始时序的场景。
        """
        out: List[Tuple[str, str, float]] = []
        evs = self.events
        for i in range(1, len(evs)):
            a, b = evs[i - 1], evs[i]
            out.append((a.tag, b.tag, b.ts - a.ts))
        return out

    # 多实例点：一次激活里会出现多次（multi-yield / 逐帧出站），且因缓冲追溯发送
    # 而与其它点交错乱序，不能走"相邻取差"，需按 yield_idx 单独配对。其余点都是
    # 每激活一次、记录顺序即时间顺序，走通用相邻取差——新增点无需改本函数。
    _MULTI = ("_yield", "_send_begin", "_send_done")

    def metric_intervals(self) -> List[Tuple[str, float]]:
        """派生区间（§5.3）——通用相邻取差 + 少数多实例点特殊配对。

        设计（可扩展）：
          1. **通用相邻取差**：把"单次点"（除 _MULTI 外的所有 tag，含框架点与用户
             mark）按记录顺序（events 已按 seq 单调）扫相邻对，产出
             ``<prev>→<next>``。新增任何框架点 / 用户插入点都自动成为链路一段，
             **无需改本函数**。tag 去掉 "_" 前缀更易读。
          2. **多实例点特殊配对**（仅 _MULTI 三个，因缓冲追溯发送而乱序）：
             - ``_yield→_yield``：按 yield_idx 排序的相邻帧间隔（decode TPOT）；
             - ``downstream_dispatch_wait``：_send_begin/_send_done 按 yield_idx 配对的下游 dispatch/反压等待。
        """
        out: List[Tuple[str, float]] = []

        def _label(tag: str) -> str:
            return tag[1:] if tag.startswith("_") else tag

        # 1) 通用相邻取差：过滤掉多实例点，其余按记录顺序相邻配对。
        chain = [e for e in self.events if e.tag not in self._MULTI]
        for i in range(1, len(chain)):
            a, b = chain[i - 1], chain[i]
            dt = b.ts - a.ts
            if dt >= 0:
                out.append((f"{_label(a.tag)}→{_label(b.tag)}", dt))

        # 2) 多实例点特殊配对。
        by_tag: Dict[str, List[Event]] = {}
        for e in self.events:
            if e.tag in self._MULTI:
                by_tag.setdefault(e.tag, []).append(e)

        yields = sorted(
            by_tag.get("_yield", []),
            key=lambda e: (e.attrs or {}).get("yield_idx", e.seq),
        )
        for i in range(1, len(yields)):
            out.append(("_yield→_yield", yields[i].ts - yields[i - 1].ts))

        begins = {(e.attrs or {}).get("yield_idx", e.seq): e for e in by_tag.get("_send_begin", [])}
        for e in by_tag.get("_send_done", []):
            b = begins.get((e.attrs or {}).get("yield_idx", e.seq))
            if b is not None:
                dt = e.ts - b.ts
                out.append(("downstream_dispatch_wait", dt))
                idx = (e.attrs or {}).get("yield_idx", e.seq)
                clear_name = (
                    "first_output_dispatch_wait" if idx == 0
                    else "subsequent_output_dispatch_wait"
                )
                out.append((clear_name, dt))

        return out

    def total_dt(self) -> Optional[float]:
        """整条链路端到端耗时（total）。跨两个时钟域拼接：

            total = (上游发起 → 本地抵达, wall clock)   # cross_role_dt，含 NTP 偏差
                  + (本地首个点 → 本地最后一个点, monotonic)  # 本进程精确

        events 按 seq 单调追加、ts 单调钳位，故首尾即 min/max，**O(1)** 取用（不排序、
        不遍历——大 decode span 每帧一次 close 也无额外开销）。无上游 send wall（图入口）
        时退化为纯本地全程。空 span 返回 None。
        """
        evs = self.events
        if not evs:
            return None
        total = evs[-1].ts - evs[0].ts        # 本地全程（monotonic，O(1)）
        cross = self.cross_role_dt()
        if cross is not None and cross >= 0:
            total += cross                     # 拼上跨角色首跳（wall）
        return total if total >= 0 else None

    def cross_role_dt(self) -> Optional[float]:
        """跨角色单跳（§6）：上游发起 wall → 本地抵达 wall。含 NTP 偏差，近似。"""
        if self.remote_send_wall is not None and self.arrive_wall is not None:
            return self.arrive_wall - self.remote_send_wall
        return None
