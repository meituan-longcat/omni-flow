"""请求级 Timeline 原始 Span 存储。

常规 timeline 在 span close 后只保留聚合统计；RequestTraceRecorder 为显式选中的
请求保留原始事件，按 ``trace_id`` 可跨角色拉取并还原单请求的完整时间线。
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict
import threading
from typing import Any, Dict, Iterable, Optional

from omni_flow.control_flow.timeline.event import Span


class RequestTraceRecorder:
    """有界的请求级原始 timeline 存储。

    每个 trace 通常对应一次 graph_call（``gc_id``）。未启用的请求不会进入该
    存储；达到容量时淘汰最久未访问的整条 trace，保证 trace 功能不会挤占常规
    timeline 的聚合内存。
    """

    def __init__(self, role: str, *, max_traces: int = 128,
                 max_spans_per_trace: int = 8192):
        self._role = role
        self._max_traces = max(1, max_traces)
        self._max_spans = max(1, max_spans_per_trace)
        self._lock = threading.Lock()
        # ``gc_id`` is only stable inside a session in the current protocol.
        # Keep the complete RequestKey identity so two sessions may safely
        # reuse the same caller-provided gc_id.
        self._request_to_trace: Dict[tuple[str, str], str] = {}
        self._traces: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()

    def enable(self, trace_id: str, gc_id: str, *, session_id: str = "",
               request_id: str = "") -> bool:
        """启用一个请求的原始 span 保留；重复调用幂等。"""
        if not trace_id or not gc_id:
            return False
        with self._lock:
            request_key = (session_id, gc_id)
            self._request_to_trace[request_key] = trace_id
            trace = self._traces.get(trace_id)
            if trace is None:
                trace = {
                    "trace_id": trace_id,
                    "gc_id": gc_id,
                    "session_id": session_id,
                    "request_id": request_id,
                    "role": self._role,
                    "spans": [],
                    "dropped_spans": 0,
                }
                self._traces[trace_id] = trace
            else:
                if session_id:
                    trace["session_id"] = session_id
                if request_id:
                    trace["request_id"] = request_id
                self._traces.move_to_end(trace_id)
            while len(self._traces) > self._max_traces:
                old_id, old = self._traces.popitem(last=False)
                old_request = (
                    str(old.get("session_id", "")),
                    str(old.get("gc_id", "")),
                )
                if self._request_to_trace.get(old_request) == old_id:
                    self._request_to_trace.pop(old_request, None)
        return True

    def is_enabled(self, gc_id: str, *, session_id: str = "") -> bool:
        with self._lock:
            return (session_id, gc_id) in self._request_to_trace

    def clear(self) -> None:
        """清空上一轮 profile 的请求明细。仅在新的 profile 开始时调用。"""
        with self._lock:
            self._request_to_trace.clear()
            self._traces.clear()

    @staticmethod
    def serialize_span(span: Span) -> Dict[str, Any]:
        """按常规 timeline 的原始 ``Span`` 结构序列化，不引入 trace 专用打点。"""
        return {
            "span_key": span.span_key._asdict(),
            "remote_send_wall": span.remote_send_wall,
            "arrive_wall": span.arrive_wall,
            "closed": span.closed,
            "events": [asdict(event) for event in span.events],
            "values": list(span.values),
        }

    def request_for(self, trace_id: str) -> Optional[tuple[str, str]]:
        """返回 trace 的 ``(session_id, gc_id)``，供查询在途 span。"""
        with self._lock:
            trace = self._traces.get(trace_id)
            if trace is None:
                return None
            return str(trace.get("session_id", "")), str(trace["gc_id"])

    def capture(self, span: Span) -> None:
        """在 TimelineRecorder close/reap 时保存已有 timeline span 的原始副本。"""
        with self._lock:
            trace_id = self._request_to_trace.get((
                span.span_key.session_id,
                span.span_key.gc_id,
            ))
            if not trace_id:
                return
            trace = self._traces.get(trace_id)
            if trace is None:
                return
            self._traces.move_to_end(trace_id)
            if len(trace["spans"]) >= self._max_spans:
                trace["dropped_spans"] += 1
                return
            trace["spans"].append(self.serialize_span(span))

    def dump(
        self, trace_id: str, *, active_spans: Iterable[Dict[str, Any]] = (),
    ) -> Optional[Dict[str, Any]]:
        """返回可 JSON 序列化的请求 trace 副本。

        ``active_spans`` 是 TimelineRecorder 查询时取得的在途 span 快照，因此一次
        trace 查询可看到与常规 timeline 相同的已记录点（``_start``、``_activate``、
        ``_yield`` 等），无需等到请求结束或增加一套额外打点。
        """
        with self._lock:
            trace = self._traces.get(trace_id)
            if trace is None:
                return None
            self._traces.move_to_end(trace_id)
            return {
                **{key: value for key, value in trace.items() if key != "spans"},
                "spans": [*trace["spans"], *active_spans],
            }

    def summaries(self) -> list[Dict[str, Any]]:
        """返回本角色缓存 trace 的轻量列表（最新访问的排在前面）。"""
        with self._lock:
            return [
                {
                    "trace_id": trace["trace_id"],
                    "gc_id": trace["gc_id"],
                    "session_id": trace["session_id"],
                    "request_id": trace["request_id"],
                    "role": trace["role"],
                    "span_count": len(trace["spans"]),
                    "dropped_spans": trace["dropped_spans"],
                }
                for trace in reversed(self._traces.values())
            ]

    def diagnostics(self) -> Dict[str, int]:
        with self._lock:
            return {
                "request_traces": len(self._traces),
                "traced_gc_ids": len(self._request_to_trace),
                "max_request_traces": self._max_traces,
                "max_spans_per_trace": self._max_spans,
            }
