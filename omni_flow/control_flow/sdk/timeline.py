"""Python timeline coroutine contexts around native recording and reporting."""
from contextvars import ContextVar
import contextlib

from omni_flow.control_flow import native

def resolve_enabled(config=None, global_config=None):
    return tuple(native().timeline_config('resolve_enabled', {'config': config, 'global_config': global_config}))

def apply(config=None, global_config=None):
    return native().timeline_config('apply', {'config': config, 'global_config': global_config})

def is_enabled():
    return native().timeline_enabled()

def is_trace():
    return native().timeline_config('is_trace', {})

def request_trace_enabled():
    return native().timeline_request_trace_enabled()

def request_trace_limits():
    return tuple(native().timeline_config('request_trace_limits', {}))

def set_enabled(value):
    native().timeline_config('set_enabled', {'value': value})

def set_request_trace_enabled(value):
    native().timeline_config('set_request_trace_enabled', {'value': value})

def flush_interval_sec():
    return native().timeline_config('flush_interval_sec', {})

def windows_sec():
    return tuple(native().timeline_config('windows_sec', {}))

def tdigest_delta():
    return native().timeline_config('tdigest_delta', {})

def set_trace(value):
    native().timeline_config('set_trace', {'value': value})

def set_request_trace_limits(max_traces, max_spans_per_trace):
    native().timeline_config('set_request_trace_limits', {'max_traces': max_traces, 'max_spans_per_trace': max_spans_per_trace})

def now():
    return native().timeline_config('now', {})

def wall_now():
    return native().timeline_config('wall_now', {})


SpanKey = native().NativeSpanKey
Event = native().NativeTimelineEvent
Span = native().NativeSpan
TDigest = native().NativeTDigest
RunningStat = native().NativeRunningStat
StatSnapshot = native().NativeStatSnapshot


_current_span = ContextVar("omni_flow_rust_span", default=None)


def get_current_span():
    return _current_span.get()


def set_current_span(span):
    return _current_span.set(span)


def reset_current_span(token):
    _current_span.reset(token)


CROSS_ROLE_METRIC = "_upstream_send→_start"


class TimelineRecorder(native().NativeTimelineRecorder):
    def mark(self, tag, *, attrs=None):
        if not is_enabled():
            return
        key = get_current_span()
        if key is not None:
            self.record(key, tag.removeprefix("_"), attrs=attrs)

    def value(self, name, value):
        if not is_enabled():
            return
        key = get_current_span()
        if key is not None:
            self.record_value(key, name.removeprefix("_"), value)

    def value_repeated(self, name, value, count):
        if not is_enabled():
            return
        key = get_current_span()
        if key is not None:
            self.record_value_repeated(key, name.removeprefix("_"), value, count)

    @contextlib.contextmanager
    def timed(self, name):
        if not is_enabled():
            yield
            return
        key = get_current_span()
        if key is None:
            yield
            return
        start = now()
        try:
            yield
        finally:
            metric = name if name.endswith("_ms") else name + "_ms"
            self.record_value(key, metric.removeprefix("_"), (now() - start) * 1000)

    @contextlib.contextmanager
    def request_operation(self, request, node, *, expected_epoch=None):
        raw = self.call("begin_request_operation", {"request": {"session_id": request.session_id, "gc_id": request.gc_id},
                         "node": node, "expected_epoch": expected_epoch})
        key = SpanKey(**raw["key"]) if raw["key"] is not None else None
        token = set_current_span(key)
        try:
            yield
        finally:
            try:
                self.call("end_request_operation", {"operation_id": raw["operation_id"]})
            finally:
                reset_current_span(token)


RequestTraceRecorder = native().NativeRequestTraceRecorder
Aggregator = native().NativeAggregator
WindowedStat = native().NativeWindowedStat

GlobalReport = native().NativeGlobalReport
render_local = native().timeline_render_local


def summarize_report(report, *, window="cum", top=12, budget_ms=None):
    return native().timeline_operation("analyze_summary", {"report": report, "window": window, "top": top, "budget_ms": budget_ms})

_RECORDER = None


def set_recorder(recorder):
    global _RECORDER
    _RECORDER = recorder


def get_recorder():
    return _RECORDER


def setup(role_name, config_arg=None, global_config=None):
    enabled = apply(config_arg, global_config)
    recorder = TimelineRecorder(role_name)
    set_recorder(recorder)
    if enabled:
        recorder.start()
    return recorder


def timeline_enabled():
    return is_enabled()


def record(tag, *, attrs=None):
    if _RECORDER is not None:
        _RECORDER.mark(tag, attrs=attrs)


def record_value(name, value):
    if _RECORDER is not None:
        _RECORDER.value(name, value)


def record_for(span_key, tag, *, attrs=None, ts=None):
    if is_enabled() and _RECORDER is not None:
        _RECORDER.record(span_key, tag.removeprefix("_"), attrs=attrs, ts=ts)


def record_value_for(span_key, name, value):
    if is_enabled() and _RECORDER is not None:
        _RECORDER.record_value(span_key, name.removeprefix("_"), value)


def get_local_report(windows=("cum", "w60")):
    return render_local(_RECORDER.snapshot(), role=_RECORDER.role, windows=windows) if _RECORDER else "(timeline recorder not initialized)"
