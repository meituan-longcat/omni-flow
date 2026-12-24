use serde_json::{Map, Value};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
static ENABLED: AtomicBool = AtomicBool::new(false);
static TRACE: AtomicBool = AtomicBool::new(false);
static REQUEST_TRACE: AtomicBool = AtomicBool::new(false);
static MAX_TRACES: AtomicUsize =
    AtomicUsize::new(crate::hyperparams::observability::REQUEST_TRACE_DEFAULT_MAX_TRACES);
static MAX_SPANS: AtomicUsize =
    AtomicUsize::new(crate::hyperparams::observability::REQUEST_TRACE_DEFAULT_MAX_SPANS);
pub fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::String(s) => matches!(
            s.trim().to_ascii_lowercase().as_str(),
            "1" | "on" | "true" | "yes" | "trace"
        ),
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}
/// Python bool(value), distinct from the string switch parser above.
pub use crate::support::value::python_truthy as value_truthy;
fn merged(role: Option<&Value>, global: Option<&Value>) -> Map<String, Value> {
    let mut out = Map::new();
    for source in [global, role].into_iter().flatten() {
        if let Some(tl) = source.get("timeline").and_then(Value::as_object) {
            out.extend(tl.clone());
        }
    }
    out
}
pub fn resolve_enabled(role: Option<&Value>, global: Option<&Value>) -> (bool, bool) {
    if let Ok(env) = std::env::var("OMNI_FLOW_TIMELINE") {
        return (
            truthy(&Value::String(env.clone())),
            env.trim().eq_ignore_ascii_case("trace"),
        );
    }
    let c = merged(role, global);
    (
        c.get("enabled").is_some_and(truthy),
        c.get("trace").is_some_and(truthy),
    )
}
fn integer(v: &Value) -> Option<usize> {
    let value = match v {
        Value::Bool(b) => Some(i64::from(*b)),
        Value::Number(n) => n.as_i64().or_else(|| n.as_f64().map(|v| v as i64)),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }?;
    Some(value.max(1) as usize)
}
pub fn apply(role: Option<&Value>, global: Option<&Value>) -> bool {
    let (enabled, trace) = resolve_enabled(role, global);
    set_enabled(enabled);
    TRACE.store(trace, Ordering::Relaxed);
    let c = merged(role, global);
    let (mut traces, mut spans) = (
        crate::hyperparams::observability::REQUEST_TRACE_DEFAULT_MAX_TRACES,
        crate::hyperparams::observability::REQUEST_TRACE_DEFAULT_MAX_SPANS,
    );
    if let Some(request) = c.get("request_trace").and_then(Value::as_object) {
        REQUEST_TRACE.store(
            request.get("enabled").is_some_and(truthy),
            Ordering::Relaxed,
        );
        if let (Some(t), Some(s)) = (
            integer(request.get("max_traces").unwrap_or(&Value::from(
                crate::hyperparams::observability::REQUEST_TRACE_DEFAULT_MAX_TRACES,
            ))),
            integer(
                request
                    .get("max_spans_per_trace")
                    .unwrap_or(&Value::from(
                        crate::hyperparams::observability::REQUEST_TRACE_DEFAULT_MAX_SPANS,
                    )),
            ),
        ) {
            traces = t;
            spans = s;
        }
    } else {
        REQUEST_TRACE.store(false, Ordering::Relaxed);
    }
    MAX_TRACES.store(traces, Ordering::Relaxed);
    MAX_SPANS.store(spans, Ordering::Relaxed);
    enabled
}
pub fn is_enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}
pub fn is_trace() -> bool {
    TRACE.load(Ordering::Relaxed)
}
pub fn set_trace(value: bool) {
    TRACE.store(value, Ordering::Relaxed);
}
pub fn set_request_trace_limits(traces: usize, spans: usize) {
    MAX_TRACES.store(traces.max(1), Ordering::Relaxed);
    MAX_SPANS.store(spans.max(1), Ordering::Relaxed);
}
pub fn request_trace_enabled() -> bool {
    REQUEST_TRACE.load(Ordering::Relaxed)
}
pub fn request_trace_limits() -> (usize, usize) {
    (
        MAX_TRACES.load(Ordering::Relaxed),
        MAX_SPANS.load(Ordering::Relaxed),
    )
}
pub fn set_enabled(enabled: bool) {
    ENABLED.store(enabled, Ordering::Relaxed);
}
pub fn set_request_trace_enabled(enabled: bool) {
    REQUEST_TRACE.store(enabled, Ordering::Relaxed);
}
pub fn flush_interval_sec() -> f64 {
    std::env::var("OMNI_FLOW_TIMELINE_FLUSH_SEC")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(crate::hyperparams::observability::TIMELINE_DEFAULT_FLUSH_INTERVAL_S)
}
pub fn tdigest_delta() -> f64 {
    std::env::var("OMNI_FLOW_TIMELINE_TDIGEST_DELTA")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(crate::hyperparams::observability::TIMELINE_DEFAULT_TDIGEST_DELTA)
}
pub fn windows_sec() -> Vec<i64> {
    match std::env::var("OMNI_FLOW_TIMELINE_WINDOWS")
        .ok()
        .filter(|v| !v.is_empty())
    {
        None => crate::hyperparams::observability::TIMELINE_DEFAULT_WINDOWS_S.to_vec(),
        Some(raw) => raw
            .split(',')
            .filter(|v| !v.trim().is_empty())
            .map(|v| v.trim().parse())
            .collect::<Result<Vec<_>, _>>()
            .unwrap_or_else(|_| crate::hyperparams::observability::TIMELINE_DEFAULT_WINDOWS_S.to_vec()),
    }
}
