"""报表渲染（§10）。

- GlobalReport：回收阶段按 (role, tag_pair) 汇总各角色 StatSnapshot（§7.2），
  merge_role 跨实例/跨角色无损合并；render_text 出文本表。
- render_local：单进程本地快照文本表（调试用，§8.2 get_local_report）。
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from omni_flow.control_flow.timeline.aggregator import StatSnapshot, MetricName
from omni_flow.control_flow.timeline.stats import RunningStat

_PCTS = (0.1, 0.5, 0.9, 0.99)


def _split_group(metric: str) -> Tuple[str, str]:
    """从 metric 名分离 interface/group 前缀。

    结构总是 {iface}[/{or_group}]/{name}，其中 name 可能以 _/#/link: 等开头。
    例:
      "send_request/input_0/_activate→_forward_done" → ("send_request/input_0", "_activate→_forward_done")
      "generate/input_0/#extend_len"               → ("generate/input_0", "#extend_len")
      "generate/input_2/link:kv_alloc_begin→…"     → ("generate/input_2", "link:kv_alloc_begin→…")
      "generate/link:activate→…"                   → ("generate", "link:activate→…")
      "_upstream_send→_arrive"                     → ("", "_upstream_send→_arrive")
    """
    parts = metric.split("/")
    if len(parts) >= 3:
        # iface/or_group/rest…
        group = f"{parts[0]}/{parts[1]}"
        name = "/".join(parts[2:])
        return group, name
    if len(parts) == 2:
        # iface/name
        return parts[0], parts[1]
    return "", metric


def _fmt_ms(sec: float) -> str:
    if sec != sec:  # nan
        return "  -  "
    ms = sec * 1000.0
    if ms >= 1000:
        return f"{ms/1000:.2f}s"
    return f"{ms:.2f}ms"


def _fmt_count(n: int) -> str:
    if n >= 1_000_000:
        return f"{n/1e6:.1f}M"
    if n >= 1000:
        return f"{n/1e3:.1f}k"
    return str(n)


def _fmt_raw(value: float) -> str:
    if value != value:
        return "  -  "
    return f"{value:.2f}"


def _render_rows(data: Dict[MetricName, Dict[str, RunningStat]], windows: List[str]) -> str:
    """渲染一组 metric 的多窗口区间表。"""
    lines: List[str] = []
    header = (f"  {'metric':<34} {'win':<5} {'count':>7} "
              f"{'avg':>9} {'p10':>9} {'p50':>9} {'p90':>9} {'p99':>9} {'max':>9}")
    lines.append(header)
    for name in sorted(data.keys()):
        wins = data[name]
        # record_value metrics already carry their own unit.
        fmt = _fmt_raw if name.rsplit("/", 1)[-1].startswith("#") else _fmt_ms
        first = True
        for win in windows:
            st = wins.get(win)
            if st is None or st.count == 0:
                continue
            p = st.percentiles(_PCTS)
            label = name if first else ""
            first = False
            lines.append(
                f"  {label:<34} {win:<5} {_fmt_count(st.count):>7} "
                f"{_fmt_ms(st.avg):>9} {_fmt_ms(p[0.1]):>9} {_fmt_ms(p[0.5]):>9} "
                f"{_fmt_ms(p[0.9]):>9} {_fmt_ms(p[0.99]):>9} {_fmt_ms(st.vmax):>9}"
            )
    return "\n".join(lines)


def render_local(snap: StatSnapshot, role: str = "", windows: Tuple[str, ...] = ("cum", "w60")) -> str:
    """单进程本地快照文本表（§10.1）。默认展示累计 + 最近 1min。"""
    title = f"=== timeline (role={role or '?'}) ==="
    body = _render_rows(snap.data, list(windows))
    return f"{title}\n{body}" if body else f"{title}\n  (no data)"


class GlobalReport:
    """全集群汇总（§7.2）。role → StatSnapshot（跨实例已 merge）。"""

    def __init__(self):
        self._by_role: Dict[str, StatSnapshot] = {}

    def merge_role(self, role: str, snap: StatSnapshot) -> None:
        existing = self._by_role.get(role)
        if existing is None:
            self._by_role[role] = snap
        else:
            existing.merge(snap)

    @property
    def roles(self) -> List[str]:
        return sorted(self._by_role.keys())

    def snapshot_for(self, role: str) -> StatSnapshot:
        return self._by_role.get(role, StatSnapshot())

    def render_text(self, windows: Tuple[str, ...] = ("cum", "w60")) -> str:
        blocks: List[str] = ["===== GLOBAL TIMELINE ====="]
        for role in self.roles:
            blocks.append(f"\n--- role={role} ---")
            body = _render_rows(self._by_role[role].data, list(windows))
            blocks.append(body if body else "  (no data)")
        return "\n".join(blocks)

    def to_dict(self) -> Dict[str, Dict]:
        """返回 role → group → metric_name → {win: RunningStat.to_dict()} 三层嵌套。

        group 从 metric_name 中提取前缀（e.g. "send_request/input_0"），移除前缀后的短名
        作为 leaf metric name。无前缀的 metric 归入 "" group。
        """
        result: Dict[str, Dict] = {}
        for role, snap in self._by_role.items():
            grouped: Dict[str, Dict] = {}
            for name, wins in snap.data.items():
                group, metric = _split_group(name)
                grouped.setdefault(group, {})[metric] = {
                    win_name: st.to_dict() for win_name, st in wins.items()
                }
            result[role] = grouped
        return result
