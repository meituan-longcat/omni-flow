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

from omni_flow.control_flow.runtime.transport import (
    ROUTE_TIMELINE_CTRL,
    ROUTE_TIMELINE_DUMP,
)
from omni_flow.control_flow.timeline.aggregator import StatSnapshot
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
    }


def handle_ctrl(recorder: TimelineRecorder, role: str, instance_id: Optional[str],
                body: Dict[str, Any]) -> Dict[str, Any]:
    """/_timeline_ctrl_ 会话化 profile：{action: "start"|"stop", session}。"""
    action = (body or {}).get("action", "")
    session = (body or {}).get("session")
    if action == "start":
        session = session or new_session()
        recorder.begin_profile_session(session)
        return {"success": True, "status": "started", "role": role, "session": session}
    elif action == "stop":
        snap = recorder.end_profile_session(session)
        return {"success": True, "status": "stopped", "role": role,
                "instance_id": instance_id, "session": session, "stats": snap.to_dict()}
    return {"success": False, "error": f"unknown action: {action!r}"}


# ── broadcast + 汇总（collector 侧，entry 进程内调）───────────────────────

async def _broadcast(zmq_server: Any, server_register: Any, path: str,
                     body: Dict[str, Any]) -> List[Tuple[str, Optional[Dict[str, Any]]]]:
    """向服务发现里全部角色实例的某 zmq route 广播，返回 [(role_name, resp_or_None)]。"""
    if server_register is None:
        logger.warning("[timeline] broadcast %s: server_register is None", path)
        return []
    all_roles = server_register.get_all_roles()   # discovery/register.py:715
    n_inst = sum(len(m) for m in all_roles.values())
    logger.debug("[timeline] broadcast %s → %d roles / %d instances",
                 path, len(all_roles), n_inst)

    async def _one(role_name: str, meta: Any):
        try:
            ip = getattr(meta, "ip", None) or getattr(meta, "host", None)
            port = getattr(meta, "port", None)
            raw = await zmq_server.send_request(
                host=ip, port=port, path=path,
                json_data=body, http_timeout=5.0, return_error=True,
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


def _merge_results(
    results: List[Tuple[str, Optional[Dict[str, Any]]]],
) -> GlobalReport:
    """把各角色 dump/stop 响应的 stats 汇总成 GlobalReport（跨实例/跨角色 merge）。"""
    report = GlobalReport()
    for role_name, resp in results:
        if resp and resp.get("success") and resp.get("stats") is not None:
            report.merge_role(role_name, StatSnapshot.from_dict(resp["stats"]))
    return report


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
    - POST {prefix}/profile  → 一键 start → 跑负载 → stop → 收结果。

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

    async def _post_profile(web_req):
        try:
            body = await web_req.json()
        except Exception:
            body = {}
        body = body or {}
        report = await role.profile_cluster(
            run_workload=None,        # 由外部压测工具打流量；start/stop 之间采样
            session=body.get("session"),
            output_path=body.get("output_path"),
        )
        return web.json_response({"success": True, "report": report.to_dict()})

    http_server.register_route("GET", prefix, _get_timeline)
    http_server.register_route("POST", f"{prefix}/profile", _post_profile)
    logger.info("[timeline] http mounted: GET %s / POST %s/profile", prefix, prefix)

