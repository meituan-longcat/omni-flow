"""分布式回收 + 会话化 profile 编排（§7）。

把 collector 逻辑从 RoleImpl 抽出：广播拉取 / 会话化 start-stop / 汇总 / 导出。
RoleImpl 只做薄封装（传入 zmq_server + server_register + recorder）。

全程走已有 zmq 通道（ZmqServer.send_request，与 ZmqTransport 同一原语），各角色不
额外开对外 http；仅 entry 进程内调 collect / profile_cluster。
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from omni_flow.control_flow.transport import (
    ROUTE_TIMELINE_CTRL,
    ROUTE_TIMELINE_DUMP,
    ROUTE_TIMELINE_REQUEST_TRACE,
)
from omni_flow.control_flow.timeline.aggregator import Aggregator, StatSnapshot
from omni_flow.control_flow.timeline.event import Event, Span, SpanKey
from omni_flow.control_flow.timeline.recorder import TimelineRecorder
from omni_flow.control_flow.timeline.report import GlobalReport

logger = logging.getLogger(__name__)

# 报表导出用的窗口列（累计 + 三档滑窗）。
_EXPORT_WINDOWS = ("cum", "w60", "w300", "w900")


def new_session() -> str:
    """生成 profile session id（无 Date.now 依赖，用 uuid4）。"""
    return f"tl-{uuid.uuid4().hex[:12]}"


# ── zmq route handler（进程内本地，RoleImpl 薄封装转调）───────────────────

def handle_dump(recorder: TimelineRecorder, role: str, instance_id: Optional[str],
                body: Dict[str, Any]) -> Dict[str, Any]:
    """/_timeline_dump_ 只读快照：body 可带 {session} 拉某 session 增量轨。"""
    from omni_flow.control_flow.timeline import config
    session = (body or {}).get("session")
    snap = recorder.snapshot(session=session)
    stats = snap.to_dict()
    logger.debug("[timeline] dump role=%s enabled=%s local_metrics=%d",
                 role, config.is_enabled(), len(stats))
    return {
        "success": True,
        "role": role,
        "instance_id": instance_id,
        "enabled": config.is_enabled(),
        "stats": stats,
        "diagnostics": recorder.diagnostics(),
    }


def handle_ctrl(recorder: TimelineRecorder, role: str, instance_id: Optional[str],
                body: Dict[str, Any]) -> Dict[str, Any]:
    """/_timeline_ctrl_ 会话化 profile：{action: "start"|"stop", session}。"""
    action = (body or {}).get("action", "")
    session = (body or {}).get("session")
    if action == "start":
        session = session or new_session()
        request_timeline = (body or {}).get("request_timeline", True)
        if isinstance(request_timeline, str):
            request_timeline = request_timeline.strip().lower() in ("1", "true", "yes", "on")
        else:
            request_timeline = bool(request_timeline)
        recorder.begin_profile_session(session, request_timeline=request_timeline)
        return {"success": True, "status": "started", "role": role,
                "session": session, "request_timeline": request_timeline}
    elif action == "stop":
        snap = recorder.end_profile_session(session)
        return {"success": True, "status": "stopped", "role": role,
                "instance_id": instance_id, "session": session, "stats": snap.to_dict(),
                "diagnostics": recorder.diagnostics()}
    return {"success": False, "error": f"unknown action: {action!r}"}


# ── broadcast + 汇总（collector 侧，entry 进程内调）───────────────────────

async def _broadcast(zmq_server: Any, server_register: Any, path: str,
                     body: Dict[str, Any], *, timeout: float = 5.0,
                     ) -> List[Tuple[str, Optional[Dict[str, Any]]]]:
    """向服务发现里全部角色实例的某 zmq route 广播，返回 [(role_name, resp_or_None)]。"""
    if server_register is None:
        logger.warning("[timeline] broadcast %s: server_register is None", path)
        return []
    all_roles = server_register.get_all_roles()
    n_inst = sum(len(m) for m in all_roles.values())
    logger.debug("[timeline] broadcast %s → %d roles / %d instances",
                 path, len(all_roles), n_inst)

    async def _one(role_name: str, meta: Any):
        try:
            ip = getattr(meta, "ip", None) or getattr(meta, "host", None)
            port = getattr(meta, "port", None)
            raw = await zmq_server.send_request(
                host=ip, port=port, path=path,
                json_data=body, http_timeout=timeout, return_error=True,
                ipc_path=getattr(meta, "ipc_path", None),
            )
            # return_error=True 时 send_request 把 handler 响应包在 {"result":..,
            # "error":..}。解包出真正的 handler dict；error 非空则视为失败。
            resp = None
            if isinstance(raw, dict):
                if raw.get("error"):
                    logger.warning("[timeline] broadcast %s → %s error: %s",
                                   path, role_name, raw.get("error"))
                else:
                    resp = raw.get("result", raw)
            nkeys = len((resp or {}).get("stats", {})) if isinstance(resp, dict) else 0
            logger.debug("[timeline] broadcast %s → %s@%s:%s ok=%s stats_keys=%d",
                         path, role_name, ip, port,
                         isinstance(resp, dict) and resp.get("success"), nkeys)
            return role_name, resp
        except Exception as e:
            logger.warning("[timeline] broadcast %s → %s failed: %s", path, role_name, e)
            return role_name, None

    tasks = [_one(rn, m) for rn, metas in all_roles.items() for m in metas.values()]
    return list(await asyncio.gather(*tasks))


async def forward_sglang_route(
    zmq_server: Any,
    server_register: Any,
    path: str,
    body: Optional[Dict[str, Any]] = None,
) -> List[Tuple[str, Optional[Dict[str, Any]]]]:
    """Forward an Entry profiler request only to discovered SGLang LLM roles."""
    ttl_loader = getattr(server_register, "get_all_ttl_alive_roles", None)
    all_roles = (
        ttl_loader() if ttl_loader is not None else server_register.get_all_roles()
    )
    llm_roles = {
        role_name: replicas
        for role_name, replicas in all_roles.items()
        if role_name == "llm" or role_name.startswith("llm_")
    }

    class _SelectedRegistry:
        def get_all_roles(self):
            return llm_roles

    return await _broadcast(
        zmq_server, _SelectedRegistry(), path, body or {}, timeout=120.0,
    )


def _merge_results(
    results: List[Tuple[str, Optional[Dict[str, Any]]]],
) -> GlobalReport:
    """把各角色 dump/stop 响应的 stats 汇总成 GlobalReport（跨实例/跨角色 merge）。"""
    report = GlobalReport()
    for role_name, resp in results:
        if resp and resp.get("success") and resp.get("stats") is not None:
            report.merge_role(role_name, StatSnapshot.from_dict(resp["stats"]))
    return report


async def collect_request_trace_summaries(
    zmq_server: Any, server_register: Any,
) -> Dict[str, Any]:
    """拉取各角色本地保留的 trace 摘要，并按 trace id 去重汇总。"""
    results = await _broadcast(
        zmq_server, server_register, ROUTE_TIMELINE_REQUEST_TRACE, {},
    )
    summaries: Dict[str, Dict[str, Any]] = {}
    for role_name, response in results:
        if not response or not response.get("success"):
            continue
        for item in response.get("traces", []):
            trace_id = str(item.get("trace_id") or "")
            if not trace_id:
                continue
            merged = summaries.setdefault(
                trace_id,
                {
                    "trace_id": trace_id,
                    "gc_id": item.get("gc_id", ""),
                    "session_id": item.get("session_id", ""),
                    "request_id": item.get("request_id", ""),
                    "span_count": 0,
                    "dropped_spans": 0,
                    "roles": [],
                },
            )
            merged["span_count"] += int(item.get("span_count", 0))
            merged["dropped_spans"] += int(item.get("dropped_spans", 0))
            merged["roles"].append({
                "role": role_name,
                "instance_id": response.get("instance_id"),
                "span_count": int(item.get("span_count", 0)),
            })
    return {"traces": list(summaries.values())}


def _span_from_request_trace(raw: Dict[str, Any]) -> Span:
    """把 request trace 序列化 span 恢复为常规 Aggregator 可消费的 Span。"""
    key_data = raw.get("span_key") or {}
    key = SpanKey(
        str(key_data.get("gc_id") or ""),
        str(key_data.get("role") or ""),
        str(key_data.get("node") or ""),
        str(key_data.get("activation_id") or ""),
        str(key_data.get("or_group") or ""),
        str(key_data.get("session_id") or ""),
    )
    events = [
        Event(
            tag=str(event.get("tag") or ""),
            ts=float(event.get("ts", 0.0)),
            seq=int(event.get("seq", 0)),
            attrs=event.get("attrs"),
        )
        for event in raw.get("events", [])
    ]
    return Span(
        span_key=key,
        events=events,
        remote_send_wall=raw.get("remote_send_wall"),
        arrive_wall=raw.get("arrive_wall"),
        values=[tuple(value) for value in raw.get("values", [])],
        closed=bool(raw.get("closed")),
    )


def _request_trace_report(traces: List[Dict[str, Any]]) -> GlobalReport:
    """从原始 request spans 复用常规 Aggregator，产出同名的 role/interface 指标。"""
    report = GlobalReport()
    by_role: Dict[str, Aggregator] = {}
    for holder in traces:
        role = str(holder.get("role") or "unknown")
        aggregator = by_role.setdefault(role, Aggregator(flush_interval=3600.0))
        for raw_span in (holder.get("trace") or {}).get("spans", []):
            aggregator.submit(_span_from_request_trace(raw_span))
    for role, aggregator in by_role.items():
        aggregator.flush()
        report.merge_role(role, aggregator.snapshot())
    return report


def _request_trace_payload(trace_id: str, traces: List[Dict[str, Any]]) -> Dict[str, Any]:
    """以一个 trace 为边界构造 timeline 报告，绝不与其它 trace 合并。"""
    report = _request_trace_report(traces)
    return {
        "trace_id": trace_id,
        "traces": traces,
        "report": report.to_dict(),
        "report_text": report.render_text(windows=("cum",)),
    }


async def collect_request_traces(
    zmq_server: Any, server_register: Any,
) -> Dict[str, Any]:
    """拉取所有缓存的原始 trace，并逐条输出普通 timeline 同口径的独立报告。"""
    results = await _broadcast(
        zmq_server, server_register, ROUTE_TIMELINE_REQUEST_TRACE,
        {"include_spans": True},
    )
    by_trace: Dict[str, List[Dict[str, Any]]] = {}
    for role_name, response in results:
        if not response or not response.get("success"):
            continue
        for trace in response.get("traces", []):
            trace_id = str(trace.get("trace_id") or "")
            if not trace_id:
                continue
            by_trace.setdefault(trace_id, []).append({
                "role": role_name,
                "instance_id": response.get("instance_id"),
                "trace": trace,
            })
    return {
        "traces": [
            _request_trace_payload(trace_id, holders)
            for trace_id, holders in sorted(by_trace.items(), reverse=True)
        ],
    }


async def collect_request_trace(
    zmq_server: Any, server_register: Any, *, trace_id: str,
) -> Dict[str, Any]:
    """拉取指定 trace_id 的各角色原始 span，不做跨实例聚合/丢样本。"""
    if not trace_id:
        raise ValueError("trace_id is required")
    results = await _broadcast(
        zmq_server, server_register, ROUTE_TIMELINE_REQUEST_TRACE,
        {"trace_id": trace_id},
    )
    traces: List[Dict[str, Any]] = []
    for role_name, response in results:
        if not response or not response.get("success"):
            continue
        trace = response.get("trace")
        if trace is not None:
            traces.append({
                "role": role_name,
                "instance_id": response.get("instance_id"),
                "trace": trace,
            })
    # 请求级原始事件和常规聚合 timeline 复用完全相同的 metric_intervals /
    # Aggregator 规则，故如 generate/iface_end→end 的名称和统计口径一致。
    return _request_trace_payload(trace_id, traces)


async def collect(
    zmq_server: Any, server_register: Any, *,
    session: Optional[str] = None, output_path: Optional[str] = None,
) -> GlobalReport:
    """broadcast 拉全角色 /_timeline_dump_ → 汇总 GlobalReport（§7.2）。"""
    results = await _broadcast(
        zmq_server, server_register, ROUTE_TIMELINE_DUMP,
        {"session": session} if session else {},
    )
    report = _merge_results(results)
    if output_path:
        export(report, output_path)
    return report


async def profile_cluster(
    zmq_server: Any, server_register: Any,
    run_workload: Optional[Callable[[], Any]] = None, *,
    session: Optional[str] = None, output_path: Optional[str] = None,
) -> GlobalReport:
    """分布式 start/stop_profile（§7.5）：zmq 广播 start → 跑负载 → 广播 stop 收结果。"""
    session = session or new_session()
    await _broadcast(zmq_server, server_register, ROUTE_TIMELINE_CTRL,
                     {"action": "start", "session": session})
    try:
        if run_workload is not None:
            res = run_workload()
            if hasattr(res, "__await__"):
                await res
    finally:
        results = await _broadcast(zmq_server, server_register, ROUTE_TIMELINE_CTRL,
                                   {"action": "stop", "session": session})
    report = _merge_results(results)
    if output_path:
        export(report, output_path)
    return report


async def start_profile(
    zmq_server: Any, server_register: Any, *, session: Optional[str] = None,
    request_timeline: bool = True,
) -> Tuple[str, List[Tuple[str, Optional[Dict[str, Any]]]]]:
    """Open a profile window that remains active while an external workload runs."""
    session = session or new_session()
    if isinstance(request_timeline, str):
        request_timeline = request_timeline.strip().lower() in ("1", "true", "yes", "on")
    else:
        request_timeline = bool(request_timeline)
    results = await _broadcast(
        zmq_server, server_register, ROUTE_TIMELINE_CTRL,
        {"action": "start", "session": session,
         "request_timeline": bool(request_timeline)},
    )
    return session, results


async def stop_profile(
    zmq_server: Any, server_register: Any, *, session: str,
    output_path: Optional[str] = None,
) -> Tuple[GlobalReport, List[Tuple[str, Optional[Dict[str, Any]]]]]:
    """Close an external profile window and collect only that window stats."""
    results = await _broadcast(
        zmq_server, server_register, ROUTE_TIMELINE_CTRL,
        {"action": "stop", "session": session},
    )
    report = _merge_results(results)
    if output_path:
        export(report, output_path)
    return report, results


# ── 导出 ─────────────────────────────────────────────────────────────────

def export(report: GlobalReport, output_path: str) -> None:
    """把 GlobalReport 导出到指定路径：.json → 结构化 dict，其它 → 文本表。

    落盘失败只 log warning，不影响返回的 report（旁路，不阻塞采集）。
    """
    try:
        parent = os.path.dirname(os.path.abspath(output_path))
        os.makedirs(parent, exist_ok=True)
        if output_path.endswith(".json"):
            with open(output_path, "w") as f:
                json.dump(report.to_dict(), f, ensure_ascii=False, indent=2)
        else:
            with open(output_path, "w") as f:
                f.write(report.render_text(windows=_EXPORT_WINDOWS))
        logger.info("[timeline] report exported to %s", output_path)
    except Exception:
        logger.exception("[timeline] export to %s failed", output_path)


# ── 对外 HTTP 挂载（仅 entry 用；aiohttp 风格，复用 entry 已有的 HttpServer）──

def mount_http(role: Any, http_server: Any, *, prefix: str = "/timeline") -> None:
    """在 entry 的对外 HttpServer 上挂两个 route，一行接入 timeline（§7.5.4）。

    - GET  {prefix}          → 拿当前全集群快照（累计+滑窗），不改开关。
    - POST {prefix}/profile  → action=start 打开外部采样窗口；action=stop 回收结果。

    role 需具备 collect_timeline / profile_cluster（即 RoleImpl）。http_server 是
    aiohttp 风格（register_route(method, path, handler)，handler 收 web.Request）。
    aiohttp 仅在此处按需 import，不作为 timeline 硬依赖。
    """
    from aiohttp import web

    async def _get_timeline(web_req):
        try:
            body = await web_req.json()
        except Exception:
            body = {}
        report = await role.collect_timeline(
            session=(body or {}).get("session"),
            output_path=(body or {}).get("output_path"),
        )
        return web.json_response({"success": True, "report": report.to_dict()})

    async def _get_request_trace(web_req):
        trace_id = str(web_req.query.get("trace_id") or "").strip()
        if not trace_id:
            # 页面初始加载只需 trace 摘要；全量原始 span 在高并发下很大，
            # 由 UI 展开单条 trace 时按 trace_id 再拉取。
            return web.json_response({
                "success": True,
                **(await role.collect_request_timeline_summaries()),
            })
        trace = await role.collect_request_timeline(trace_id)
        return web.json_response({"success": True, **trace})

    async def _post_profile(web_req):
        try:
            body = await web_req.json()
        except Exception:
            body = {}
        body = body or {}
        action = str(body.get("action") or "").lower()
        if action == "start":
            request_timeline = body.get("request_timeline", True)
            if isinstance(request_timeline, str):
                request_timeline = request_timeline.strip().lower() in (
                    "1", "true", "yes", "on",
                )
            else:
                request_timeline = bool(request_timeline)
            session, results = await start_profile(
                role.http_server, role.server_register, session=body.get("session"),
                request_timeline=request_timeline,
            )
            roles = [name for name, resp in results if resp and resp.get("success")]
            return web.json_response({
                "success": bool(roles), "status": "started",
                "session": session, "roles": roles,
                "request_timeline": request_timeline,
            })
        if action == "stop":
            session = body.get("session")
            if not session:
                return web.json_response(
                    {"success": False, "error": "session is required for stop"},
                    status=400,
                )
            report, results = await stop_profile(
                role.http_server, role.server_register, session=str(session),
                output_path=body.get("output_path"),
            )
            return web.json_response({
                "success": True, "status": "stopped", "session": session,
                "report": report.to_dict(),
                "diagnostics": {
                    name: (resp or {}).get("diagnostics", {})
                    for name, resp in results
                },
            })
        return web.json_response({
            "success": False, "error": "action must be start or stop",
        }, status=400)

    http_server.register_route("GET", prefix, _get_timeline)
    http_server.register_route("GET", f"{prefix}/request", _get_request_trace)
    http_server.register_route("POST", f"{prefix}/profile", _post_profile)
    logger.info(
        "[timeline] http mounted: GET %s / GET %s/request / POST %s/profile",
        prefix, prefix, prefix,
    )
