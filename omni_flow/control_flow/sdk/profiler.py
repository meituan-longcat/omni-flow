"""Torch invocation boundary for the native process-profiler owner."""
from omni_flow.utils.native_runtime.asyncio import call_native
import asyncio
import weakref
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.timeline_collector import _process_identity

ROUTE = "/profiler/control"
external_backends = weakref.WeakSet()


ProcessProfiler = native().NativeProcessProfiler

process_profiler = ProcessProfiler()


async def handle_control(owner, request):
    lock = getattr(owner, "_profiler_control_lock", None)
    if lock is None:
        owner._profiler_control_lock = lock = asyncio.Lock()
    async with lock:
        return await _handle_control_locked(owner, request)


async def _handle_control_locked(owner, request):
    try:
        body = await request.json()
    except Exception:
        return {"success": False, "error": "invalid JSON"}
    if not isinstance(body, dict):
        return {"success": False, "error": "JSON body must be an object"}
    role = getattr(owner, "name", None) or getattr(owner, "role_name", "MM")
    result = await call_native(process_profiler.control_async, native().NativeCompletionPort, body=body, role=role)
    backends = tuple(external_backends)
    context = {"body": body, "result": result, "role": role,
               "instance_id": getattr(owner, "instance_id", None),
               "deadline_session": getattr(owner, "_profiler_deadline_session", None),
               "timeline_sessions": list(getattr(owner, "_profiler_timeline_sessions", set())),
               "backend_session": getattr(owner, "_native_backend_profiler_session", None),
               "backend_error": getattr(owner, "_profiler_backend_error", None),
               "external_running": any(getattr(backend, "_profiler_session", None) for backend in tuple(external_backends))}
    external_results = []
    coordinator = native().NativeProfilerControlSession(context)
    callbacks = None
    while True:
        step = coordinator.step(
            callbacks,
            backend_session=getattr(owner, "_native_backend_profiler_session", None),
            external_running=any(getattr(backend, "_profiler_session", None) for backend in tuple(external_backends)),
        )
        state = step["state"]
        owner._profiler_deadline_session = state.get("deadline_session")
        owner._profiler_timeline_sessions = set(state.get("timeline_sessions", []))
        owner._profiler_backend_error = state.get("backend_error")
        if step["done"]:
            result = step["result"]
            break
        callbacks = []
        for action in step["actions"]:
            callback = await _execute_callback(owner, role, action, backends)
            callbacks.append(callback)
            if action["op"] == "external":
                external_results.extend(callback.get("results", []))
    result["external_results"] = external_results
    return result


async def _execute_callback(owner, role, action, backends):
    """Invoke opaque existing application hooks in the order native code selects."""
    from types import SimpleNamespace
    kind = action["op"]
    if kind == "external":
        errors = []
        results = []
        for backend in backends:
            try:
                response = await backend.profiler_control(action["body"])
                if response is not None:
                    results.append(response)
            except Exception as exc:
                errors.append(str(exc))
        return {"op": kind, "errors": errors, "results": results}
    if kind == "arm_timeout":
        async def expire():
            async def stopped():
                return {"action": "stop", "session": action["session"]}
            await handle_control(owner, SimpleNamespace(json=stopped))
        asyncio.get_running_loop().call_later(action["duration_s"], lambda: asyncio.create_task(expire()))
        return {"op": kind}
    try:
        if kind == "native":
            response = await call_native(process_profiler.control_async, native().NativeCompletionPort, body=action["body"], role=role)
        elif kind == "timeline":
            async def json_body():
                return action["body"]
            response = await owner._handle_timeline_ctrl(SimpleNamespace(json=json_body))
        elif kind == "backend":
            hook = getattr(owner, "_profiler_backend_control", None)
            if hook is None:
                return {"op": kind, "skipped": True}
            await hook(action["body"])
            response = None
        else:
            raise ValueError(f"unknown native profiler callback {kind}")
        return {"op": kind, "response": response}
    except Exception as exc:
        return {"op": kind, "error": str(exc)}
