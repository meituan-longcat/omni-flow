"""HTTP/application Awaitable boundary for native distributed collection."""
import asyncio
import inspect
import json
import logging
from pathlib import Path
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.protocol import (
    ROUTE_TIMELINE_CTRL,
    ROUTE_TIMELINE_DUMP,
    ROUTE_TIMELINE_REQUEST_TRACE,
)


def _process_identity():
    return native().timeline_operation("process_identity", {})


def _participant_summary(results):
    return native().timeline_operation("participant_summary", results)


def new_session():
    return native().timeline_operation("new_session", {})


def handle_dump(recorder, role, instance_id, body):
    return recorder.call("handle_dump", {"role": role, "instance_id": instance_id, "body": body})


def handle_ctrl(recorder, role, instance_id, body):
    return recorder.call("handle_ctrl", {"role": role, "instance_id": instance_id, "body": body})


def handle_request_trace(recorder, role, instance_id, body):
    return recorder.call("handle_request_trace", {"role": role, "instance_id": instance_id, "body": body})


async def _broadcast(zmq_server, server_register, path, body, *, timeout=5.0, identify_targets=False):
    if server_register is None:
        return []
    raw = await _native_broadcast(zmq_server, server_register, path, body,
                                  timeout, identify_targets, False)
    return [tuple(item) for item in raw]


async def _native_broadcast(server, registry, path, body, timeout, identify, require_route):
    from omni_flow.control_flow.sdk.transport_zmq import ZmqServer
    from omni_flow.utils.native_runtime.asyncio import call_native, CallbackDispatcher, call_native_owned
    from omni_flow.utils.native_runtime.calls import invoke_business
    if type(server) is ZmqServer and isinstance(registry, native().NativeServiceRegistry):
        return await call_native(native().timeline_broadcast_async, native().NativeCompletionPort,
            registry=registry, path=path, body=body, timeout_ms=int(timeout * 1000),
            identify_targets=identify, require_route=require_route)
    loader = (getattr(registry, 'get_all_ttl_alive_roles', None) if require_route else None) or registry.get_all_roles
    roles = await invoke_business(native(), loader)
    binding = CallbackDispatcher(asyncio.get_running_loop(), native().NativeDispatchPort, native().NativeCompletionPort)
    try:
        return await call_native_owned(
            native().timeline_broadcast_sdk_async, native().NativeCompletionPort,
            dispatcher=binding.port, server=server, roles=roles, path=path, body=body,
            timeout=timeout, identify_targets=identify, require_route=require_route)
    finally:
        await binding.close()


def _merge_results(results):
    return native().timeline_merge_results(results)


def _request_trace_report(traces):
    return native().timeline_request_trace_report(traces)


def _request_trace_payload(trace_id, traces):
    return native().timeline_operation("request_trace_payload", {"trace_id": trace_id, "traces": traces})


async def collect_request_trace_summaries(zmq_server, server_register):
    results = await _broadcast(zmq_server, server_register, ROUTE_TIMELINE_REQUEST_TRACE, {})
    return native().timeline_operation("collect_trace_summaries", results)


async def collect_request_traces(zmq_server, server_register):
    results = await _broadcast(zmq_server, server_register, ROUTE_TIMELINE_REQUEST_TRACE, {"include_spans": True})
    return native().timeline_operation("collect_request_traces", {"results": results})


async def collect_request_trace(zmq_server, server_register, *, trace_id):
    if not trace_id:
        raise ValueError("trace_id is required")
    results = await _broadcast(zmq_server, server_register, ROUTE_TIMELINE_REQUEST_TRACE, {"trace_id": trace_id})
    return native().timeline_operation("collect_request_traces", {"results": results, "trace_id": trace_id})


async def collect(zmq_server, server_register, *, session=None, output_path=None):
    report = _merge_results(await _broadcast(zmq_server, server_register, ROUTE_TIMELINE_DUMP,
                                            {"session": session} if session else {}))
    if output_path:
        export(report, output_path)
    return report


async def start_profile(zmq_server, server_register, *, session=None, request_timeline=True):
    session = session or new_session()
    results = await _broadcast(zmq_server, server_register, ROUTE_TIMELINE_CTRL,
                               {"action": "start", "session": session, "request_timeline": request_timeline})
    return session, results


async def stop_profile(zmq_server, server_register, *, session, output_path=None):
    results = await _broadcast(zmq_server, server_register, ROUTE_TIMELINE_CTRL, {"action": "stop", "session": session})
    report = _merge_results(results)
    if output_path:
        export(report, output_path)
    return report, results


async def profile_cluster(zmq_server, server_register, run_workload=None, *, session=None, output_path=None):
    session, _ = await start_profile(zmq_server, server_register, session=session)
    try:
        if run_workload is not None:
            result = run_workload()
            if inspect.isawaitable(result):
                await result
    finally:
        report, _ = await stop_profile(zmq_server, server_register, session=session, output_path=output_path)
    return report


def export(report, output_path):
    try:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2) if output_path.endswith(".json")
                        else report.render_text(windows=("cum", "w60", "w300", "w900")))
    except Exception:
        logging.getLogger(__name__).exception("timeline report export failed")


def _mount(role, server, method, path, operation):
    server.register_route(method, path, role.bind_rust_implementation(
        'core.observability.http', {'operation': operation}))


def mount_http(role, http_server, *, prefix="/timeline"):
    _mount(role, http_server, "GET", prefix, "timeline")
    _mount(role, http_server, "GET", prefix + "/request", "request_trace")
    _mount(role, http_server, "POST", prefix + "/profile", "timeline_profile")


def mount_profiler_http(role, http_server):
    _mount(role, http_server, "POST", "/profiler", "profiler")
