"""按请求启用的 Python 函数调用追踪，输出 Chrome/Perfetto Trace Event JSON。

无需给业务函数逐个埋点。开启后利用 ``sys.setprofile`` 自动记录项目源码中的
call/return；跨 Role 使用同一个 ``trace_id``，各进程文件可合并后上传 Perfetto。
该功能仅用于单请求调试。未携带 ``function_trace_id`` 时不会安装 profiler，
因此无需启动参数；可显式设置 ``OMNI_FLOW_FUNCTION_TRACE=off`` 紧急禁用。
"""

from __future__ import annotations

import argparse
import atexit
import contextvars
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path
from types import FrameType
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

from omni_flow.control_flow.protocol.ids import RequestKey

logger = logging.getLogger(__name__)

_ENV_ENABLED = "OMNI_FLOW_FUNCTION_TRACE"
_ENV_DIR = "OMNI_FLOW_FUNCTION_TRACE_DIR"
_ENV_MAX_EVENTS = "OMNI_FLOW_FUNCTION_TRACE_MAX_EVENTS"
_TRUE = {"1", "on", "true", "yes"}
_DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[2] / "function_traces"

_lock = threading.Lock()
_active: Optional["FunctionCallRecorder"] = None
_role = "unknown"


class TraceContext(NamedTuple):
    trace_id: str
    gc_id: str
    session_id: str

    @property
    def request_key(self) -> Optional[RequestKey]:
        if not self.session_id or not self.gc_id:
            return None
        return RequestKey(self.session_id, self.gc_id)


_context: contextvars.ContextVar[Optional[TraceContext]] = contextvars.ContextVar(
    "omni_flow_function_trace_context", default=None
)


def enabled() -> bool:
    return os.environ.get(_ENV_ENABLED, "on").strip().lower() in _TRUE


def setup(role: str) -> None:
    """保存 Role 名并注册退出导出；只有收到标记请求后才真正开启 profiler。"""
    global _role
    _role = role


def start(
    trace_id: str,
    *,
    gc_id: str = "",
    session_id: str = "",
    request_key: Optional[RequestKey] = None,
) -> bool:
    """为当前进程开启自动函数追踪；同一 trace 重复调用是幂等的。"""
    global _active
    if request_key is not None:
        session_id, gc_id = request_key.session_id, request_key.gc_id
    if not enabled() or not trace_id:
        return False
    with _lock:
        if _active is not None and _active.trace_id == _safe_name(trace_id):
            return True
        if _active is not None:
            # 常驻服务（如 Memory Manager）可能依次处理多个被追踪请求；切换
            # trace_id 时先落盘旧请求，再启用新 recorder。并发追踪仍只支持一个请求。
            _active.stop()
            _active.export()
        recorder = FunctionCallRecorder(
            trace_id=trace_id,
            role=_role,
            gc_id=gc_id,
            session_id=session_id,
        )
        _active = recorder
        recorder.start()
    logger.info("[function-trace] started role=%s trace_id=%s", _role, trace_id)
    return True


def bind_context(
    trace_id: str,
    *,
    gc_id: str = "",
    session_id: str = "",
    request_key: Optional[RequestKey] = None,
):
    """把追踪身份绑定到当前协程上下文，返回供 ``reset_context`` 使用的 token。"""
    if request_key is not None:
        session_id, gc_id = request_key.session_id, request_key.gc_id
    context = TraceContext(_safe_name(trace_id), gc_id, session_id) if trace_id else None
    return _context.set(context)


def reset_context(token) -> None:
    """恢复绑定前的协程追踪上下文。"""
    _context.reset(token)


def current_metadata() -> Dict[str, str]:
    """返回当前请求追踪上下文；未绑定的并发请求不会继承进程级 recorder。"""
    context = _context.get()
    if context is None:
        return {}
    return {
        "trace_id": context.trace_id,
        "gc_id": context.gc_id,
        "session_id": context.session_id,
    }


def attach_current_thread() -> bool:
    """把已存在的 recorder 安装到当前线程（用于既有线程池 worker）。"""
    recorder = _active
    if recorder is None:
        return False
    sys.setprofile(recorder._profile)
    return True


def record_flow(
    phase: str,
    flow_id: str,
    name: str,
    attributes: Optional[Dict[str, Any]] = None,
) -> bool:
    """记录 Perfetto 跨进程连线端点。

    ``phase`` 为 ``start`` / ``step`` / ``end``，同一 ``flow_id`` 的端点在
    合并后的 trace 中会被 Perfetto 连成箭头。调用方应在 wire 中透传 flow_id。
    """
    recorder = _active
    context = _context.get()
    if (recorder is None or context is None
            or context.trace_id != recorder.trace_id or not flow_id):
        return False
    phases = {"start": "s", "step": "t", "end": "f"}
    chrome_phase = phases.get(phase)
    if chrome_phase is None:
        raise ValueError(f"unsupported flow phase: {phase}")
    recorder.add_flow_event(
        phase=chrome_phase,
        flow_id=str(flow_id),
        name=name,
        attributes=attributes or {},
    )
    return True


def snapshot() -> Optional[str]:
    """不中断追踪地写出当前快照，返回文件路径。"""
    recorder = _active
    return recorder.export() if recorder is not None else None


def stop() -> Optional[str]:
    """停止当前进程 profiler 并导出文件。"""
    global _active
    with _lock:
        recorder, _active = _active, None
    if recorder is None:
        return None
    recorder.stop()
    path = recorder.export()
    logger.info("[function-trace] stopped role=%s events=%d output=%s",
                recorder.role, len(recorder.events), path)
    return path


def _stop_at_exit() -> None:
    try:
        stop()
    except Exception:
        logger.exception("[function-trace] export at exit failed")


atexit.register(_stop_at_exit)


class FunctionCallRecorder:
    def __init__(self, *, trace_id: str, role: str, gc_id: str, session_id: str):
        self.trace_id = _safe_name(trace_id)
        self.role = _safe_name(role)
        self.gc_id = gc_id
        self.session_id = session_id
        self.pid = os.getpid()
        self.max_events = int(os.environ.get(_ENV_MAX_EVENTS, "300000"))
        self.events: List[Dict[str, Any]] = []
        # 按 frame 保存目标请求的 call，避免同一 Event Loop 上其他并发请求的
        # coroutine call/return 与目标请求栈互相穿插。
        self._calls: Dict[Tuple[int, int], Tuple[int, str, str, int, TraceContext]] = {}
        # Chrome Trace 的 tid 使用进程内小整数最稳妥；Python get_ident() 在 64 位
        # 环境常是 14~15 位指针值，部分 Perfetto 导入路径会错误隐藏这类线程轨道。
        self._thread_ids: Dict[int, int] = {}
        self._thread_names: Dict[int, str] = {}
        self._thread_native_ids: Dict[int, int] = {}
        self._dropped = 0
        self._running = False
        self._clock_offset_us = time.time_ns() // 1000 - time.perf_counter_ns() // 1000
        self._project_root = str(Path(__file__).resolve().parents[2]) + os.sep

    def start(self) -> None:
        self._running = True
        sys.setprofile(self._profile)
        threading.setprofile(self._profile)

    def stop(self) -> None:
        self._running = False
        sys.setprofile(None)
        threading.setprofile(None)

    def _profile(self, frame: FrameType, event: str, arg: Any) -> None:
        if not self._running or event not in ("call", "return", "exception"):
            return
        filename = frame.f_code.co_filename
        if not filename.startswith(self._project_root):
            return
        # 追踪器自身必须排除，否则 export/profile 会递归制造事件。
        if filename == __file__:
            return
        thread_ident = threading.get_ident()
        frame_key = (thread_ident, id(frame))
        now_us = self._clock_offset_us + time.perf_counter_ns() // 1000
        if event == "call":
            context = _context.get()
            if context is not None and context.trace_id == self.trace_id:
                self._calls[frame_key] = (
                    now_us, frame.f_code.co_name, filename,
                    frame.f_code.co_firstlineno, context,
                )
            return
        if event == "exception":
            return
        call = self._calls.pop(frame_key, None)
        if call is None:
            return
        start_us, func, call_file, line, context = call
        trace_tid = self._trace_tid(thread_ident)
        if len(self.events) >= self.max_events:
            self._dropped += 1
            return
        duration_us = now_us - start_us
        # Perfetto 会把 0 微秒完整事件显示成向上箭头；这类调用没有可见宽度，
        # 对调用耗时分析也没有有效信息，因此不写入追踪文件。
        if duration_us <= 0:
            return
        rel_file = os.path.relpath(call_file, self._project_root)
        self.events.append({
            "name": f"{rel_file}:{line}::{func}",
            "cat": f"python,{self.role}",
            "ph": "X",
            "ts": start_us,
            "dur": duration_us,
            "pid": self.pid,
            "tid": trace_tid,
            "args": {
                "file": rel_file,
                "line": line,
                "function": func,
                "role": self.role,
                "trace_id": context.trace_id,
                "gc_id": context.gc_id,
                "session_id": context.session_id,
            },
        })

    def add_flow_event(
        self,
        *,
        phase: str,
        flow_id: str,
        name: str,
        attributes: Dict[str, Any],
    ) -> None:
        """写入 Chrome Trace Flow Event；使用 wall-clock 对齐不同进程。"""
        if not self._running or len(self.events) >= self.max_events:
            return
        context = _context.get()
        if context is None or context.trace_id != self.trace_id:
            return
        trace_tid = self._trace_tid(threading.get_ident())
        event: Dict[str, Any] = {
            "name": name,
            "cat": "zmq",
            "ph": phase,
            "ts": time.time_ns() // 1000,
            "pid": self.pid,
            "tid": trace_tid,
            # ``id`` 在部分 Chrome/Perfetto 导入路径中按进程局部 ID 解释，
            # 无法连接不同 pid。id2.global 明确声明跨进程全局 flow ID。
            "id2": {"global": flow_id},
            "args": {
                "role": self.role,
                "trace_id": context.trace_id,
                "gc_id": context.gc_id,
                "session_id": context.session_id,
                **attributes,
            },
        }
        # 让结束端绑定到当前 slice；Perfetto 会在两个进程轨道间画箭头。
        if phase == "f":
            event["bp"] = "e"
        self.events.append(event)

    def _trace_tid(self, thread_ident: int) -> int:
        """把 Python 线程标识映射为 Chrome Trace 兼容的进程内小整数。"""
        trace_tid = self._thread_ids.get(thread_ident)
        if trace_tid is None:
            trace_tid = len(self._thread_ids) + 1
            self._thread_ids[thread_ident] = trace_tid
            current = threading.current_thread()
            self._thread_names[trace_tid] = current.name
            self._thread_native_ids[trace_tid] = getattr(
                current, "native_id", None
            ) or thread_ident
        return trace_tid

    def output_path(self) -> Path:
        out_dir = Path(os.environ.get(_ENV_DIR, str(_DEFAULT_OUTPUT_DIR))).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir / f"{self.trace_id}.{self.role}.{self.pid}.json"

    def export(self) -> str:
        was_running = self._running
        if was_running:
            sys.setprofile(None)
        try:
            events = list(self.events)
            events.extend(
                {
                    "name": "thread_name",
                    "ph": "M",
                    "pid": self.pid,
                    "tid": tid,
                    "args": {
                        "name": thread_name,
                        "native_tid": self._thread_native_ids.get(tid),
                    },
                }
                for tid, thread_name in self._thread_names.items()
            )
            events.extend(
                {
                    "name": "thread_sort_index",
                    "ph": "M",
                    "pid": self.pid,
                    "tid": tid,
                    "args": {"sort_index": tid},
                }
                for tid in self._thread_names
            )
            events.extend([
                {"name": "process_name", "ph": "M", "pid": self.pid, "tid": 0,
                 "args": {"name": f"omni-flow-{self.role}"}},
                {"name": "trace_metadata", "ph": "M", "pid": self.pid, "tid": 0,
                 "args": {"trace_id": self.trace_id, "gc_id": self.gc_id,
                          "session_id": self.session_id, "dropped_events": self._dropped}},
            ])
            path = self.output_path()
            tmp = path.with_suffix(path.suffix + ".tmp")
            with tmp.open("w", encoding="utf-8") as f:
                json.dump({"traceEvents": events, "displayTimeUnit": "ms"}, f,
                          ensure_ascii=False, separators=(",", ":"))
            os.replace(tmp, path)
            return str(path)
        finally:
            if was_running and self._running:
                sys.setprofile(self._profile)


def merge_trace_files(input_dir: str, output: str, trace_id: str = "") -> str:
    """合并各 Role/进程的 Chrome Trace 文件。"""
    directory = Path(input_dir)
    pattern = f"{_safe_name(trace_id)}.*.json" if trace_id else "*.json"
    files = sorted(directory.glob(pattern))
    events: List[Dict[str, Any]] = []
    for path in files:
        if path.resolve() == Path(output).resolve():
            continue
        try:
            with path.open(encoding="utf-8") as f:
                events.extend(
                    event
                    for event in json.load(f).get("traceEvents", [])
                    if event.get("ph") != "X" or event.get("dur", 0) > 0
                )
        except (OSError, ValueError) as exc:
            logger.warning("[function-trace] skip invalid file %s: %s", path, exc)
    if not events:
        raise RuntimeError(f"no function trace events found in {directory}")
    out = Path(output).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump({"traceEvents": events, "displayTimeUnit": "ms"}, f,
                  ensure_ascii=False, separators=(",", ":"))
    return str(out)


def _safe_name(value: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in str(value))[:160]


def _main() -> None:
    parser = argparse.ArgumentParser(description="Merge omni-flow function trace files")
    parser.add_argument("--merge", metavar="DIR", help="directory containing per-role trace files")
    parser.add_argument("--output", required=True, help="merged Chrome Trace JSON")
    parser.add_argument("--trace-id", default="", help="only merge this trace id")
    args = parser.parse_args()
    print(merge_trace_files(args.merge, args.output, args.trace_id))


if __name__ == "__main__":
    _main()
