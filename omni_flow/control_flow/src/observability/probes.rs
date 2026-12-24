//! Production activation probes. The engine owns request arrival anchors and
//! guard lifetimes; neither tracing nor Python callbacks schedule graph work.
use super::{config, monotonic_now, wall_now, SpanKey, TimelineRecorder};
use crate::protocol::events::DataEvent;
use crate::protocol::Index;
use crate::runtime::models::{ActivationRequest, Fields};
use serde_json::{json, Value};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Mutex;

#[derive(Clone)]
pub struct ProbeContext {
    pub recorder: TimelineRecorder,
    pub key: SpanKey,
    pub epoch: u64,
}
impl ProbeContext {
    // Existing activation spans remain in cumulative statistics when a new
    // profile begins; the recorder excludes them from that session itself.
    fn live(&self) -> bool {
        config::is_enabled()
    }
    pub(crate) fn record(&self, tag: &str, attrs: Option<Fields>, ts: Option<f64>) {
        if self.live() {
            self.recorder.record(self.key.clone(), tag, attrs, ts);
        }
    }
}
thread_local! { static CURRENT: RefCell<Option<ProbeContext>> = const { RefCell::new(None) }; }
pub fn current_context() -> Option<ProbeContext> {
    CURRENT.with(|current| current.borrow().clone())
}
pub fn current_wire_context() -> Option<Value> {
    current_context()
        .filter(ProbeContext::live)
        .map(|context| json!({"key":context.key,"epoch":context.epoch}))
}
pub struct ProbeGuard(Option<ProbeContext>);
impl Drop for ProbeGuard {
    fn drop(&mut self) {
        CURRENT.with(|current| current.replace(self.0.take()));
    }
}
pub fn enter(context: Option<ProbeContext>) -> ProbeGuard {
    ProbeGuard(CURRENT.with(|current| current.replace(context)))
}

#[derive(Clone, Copy)]
struct Arrival {
    mono: f64,
    wall: f64,
    send_wall: Option<f64>,
}
pub struct TimelineContext {
    recorder: TimelineRecorder,
    arrivals: Mutex<HashMap<String, Arrival>>,
}
const MAX_ARRIVALS: usize = crate::hyperparams::observability::PROBE_MAX_ARRIVALS;
impl TimelineContext {
    pub fn new(recorder: TimelineRecorder) -> Self {
        Self {
            recorder,
            arrivals: Mutex::new(HashMap::new()),
        }
    }
    /// Call after the context has retained tracing identity, before reducing DATA.
    pub fn ingress(&self, event: &DataEvent, user_meta: &Fields) {
        if !config::is_enabled() {
            return;
        }
        if let Some(trace_id) = user_meta
            .get("_tl_request_trace_id")
            .filter(|value| config::value_truthy(value))
        {
            self.recorder.enable_request_trace(
                &python_string(trace_id),
                event.request.gc_id(),
                event.request.session_id(),
                &user_meta
                    .get("_tl_request_id")
                    .filter(|value| config::value_truthy(value))
                    .map(python_string)
                    .unwrap_or_default(),
            );
        }
        let now_mono = monotonic_now();
        let mut arrivals = self.arrivals.lock().unwrap();
        if arrivals.len() >= MAX_ARRIVALS {
            arrivals.retain(|_, arrival| now_mono - arrival.mono <= 300.0);
            if arrivals.len() >= MAX_ARRIVALS {
                let mut oldest: Vec<(String, f64)> = arrivals
                    .iter()
                    .map(|(delivery_id, arrival)| (delivery_id.clone(), arrival.mono))
                    .collect();
                oldest.sort_by(|left, right| left.1.total_cmp(&right.1));
                let drop_count = arrivals.len() / 2;
                for (delivery_id, _) in oldest.into_iter().take(drop_count) {
                    arrivals.remove(&delivery_id);
                }
            }
        }
        arrivals.insert(
            event.delivery_id.clone(),
            Arrival {
                mono: now_mono,
                wall: wall_now(),
                send_wall: event
                    .framework_meta
                    .get("_tl_send_wall")
                    .and_then(Value::as_f64),
            },
        );
    }
    /// `_start` anchors to the last contribution needed by this activation.
    pub fn activation(&self, action: &ActivationRequest) -> Option<ActivationProbe> {
        if !config::is_enabled() {
            return None;
        }
        let key = SpanKey::for_request(
            &action.request,
            action.node_key.split('.').next().unwrap_or_default(),
            &action.node_key,
            &action.activation_id,
            &action.group_id,
        );
        let arrival = {
            let arrivals = self.arrivals.lock().unwrap();
            action
                .contributing_events
                .iter()
                .filter_map(|event| arrivals.get(&event.delivery_id).copied())
                .max_by(|a, b| a.mono.total_cmp(&b.mono))
        };
        let context = ProbeContext {
            recorder: self.recorder.clone(),
            key: key.clone(),
            epoch: self.recorder.capture_epoch(),
        };
        if let Some(arrival) = arrival {
            self.recorder
                .open_span(key.clone(), arrival.send_wall, Some(arrival.wall));
            context.record("_start", None, Some(arrival.mono));
        }
        context.record("_dep_ready", None, None);
        if context.live() {
            self.recorder.record_activate(key);
        }
        Some(ActivationProbe { context })
    }
    pub fn clear(&self) {
        self.arrivals.lock().unwrap().clear();
    }
    pub fn arrival_count(&self) -> usize {
        self.arrivals.lock().unwrap().len()
    }
}
fn python_string(value: &Value) -> String {
    match value {
        Value::String(value) => value.clone(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Null => "None".into(),
        _ => value.to_string(),
    }
}
pub struct ActivationProbe {
    context: ProbeContext,
}
impl ActivationProbe {
    pub fn enter(&self) -> ProbeGuard {
        enter(Some(self.context.clone()))
    }
    pub fn context(&self) -> &ProbeContext {
        &self.context
    }
}
impl Drop for ActivationProbe {
    fn drop(&mut self) {
        if self.context.live() {
            self.context.record("_end", None, None);
            self.context.recorder.close_span(&self.context.key);
        } else {
            self.context.recorder.discard_span(&self.context.key);
        }
    }
}
pub struct InterfaceProbe(Option<ProbeContext>);
pub fn interface_scope() -> InterfaceProbe {
    if !config::is_enabled() {
        return InterfaceProbe(None);
    }
    let context = current_context();
    if let Some(context) = &context {
        context.record("_iface_begin", None, None);
    }
    InterfaceProbe(context)
}
impl Drop for InterfaceProbe {
    fn drop(&mut self) {
        if let Some(context) = &self.0 {
            context.record("_iface_end", None, None);
        }
    }
}
pub fn yielded(ordinal: &Index) {
    if !config::is_enabled() {
        return;
    }
    if let Some(context) = current_context() {
        context.record("_yield", Some(index_attrs(ordinal)), None);
    }
}
/// Separate native frame preparation from waiting for delivery to be polled.
pub fn frame_prepared(ordinal: &Index) {
    if !config::is_enabled() {
        return;
    }
    if let Some(context) = current_context() {
        context.record("_frame_prepared", Some(index_attrs(ordinal)), None);
    }
}
/// Diagnostic frame preparation boundaries; excluded from the lifecycle chain.
pub fn frame_prepare_stage(ordinal: &Index, route: Option<usize>, stage: &str) {
    if !config::is_enabled() {
        return;
    }
    if let Some(context) = current_context() {
        if context.live() {
            let mut attrs = index_attrs(ordinal);
            if let Some(route) = route { attrs.insert("route_idx".into(), json!(route)); }
            context.record(&format!("_prepare_{stage}"), Some(attrs), None);
        }
    }
}
/// Native route checkpoints, separate from lifecycle metrics.
pub struct RouteProbe(Option<(ProbeContext, Fields)>);
impl RouteProbe {
    pub fn new(operation: &str) -> Self {
        if !config::is_enabled() {
            return Self(None);
        }
        let context = current_context();
        let probe = Self(context.map(|context| {
            static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
            let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            (context, json!({"call_id":id,"operation":operation}).as_object().unwrap().clone())
        }));
        probe.mark("begin");
        probe
    }
    pub fn mark(&self, stage: &str) {
        if let Some((context, attrs)) = &self.0 {
            // Capture before recorder locking to reduce observation distortion.
            let now = monotonic_now();
            context.record(&format!("_route_{stage}"), Some(attrs.clone()), Some(now));
        }
    }
}
impl Drop for RouteProbe {
    fn drop(&mut self) { self.mark("end"); }
}
fn index_attrs(ordinal: &Index) -> Fields {
    json!({"yield_idx":ordinal}).as_object().unwrap().clone()
}
pub struct SendProbe {
    context: Option<ProbeContext>,
    ordinal: Index,
    start: f64,
}
pub fn send_scope(ordinal: &Index) -> SendProbe {
    if !config::is_enabled() {
        return SendProbe {
            context: None,
            ordinal: Index::ZERO,
            start: 0.0,
        };
    }
    let context = current_context();
    let start = if context.is_some() {
        monotonic_now()
    } else {
        0.0
    };
    if let Some(context) = &context {
        context.record("_send_begin", Some(index_attrs(ordinal)), None);
    }
    SendProbe {
        ordinal: if context.is_some() {
            ordinal.clone()
        } else {
            Index::ZERO
        },
        context,
        start,
    }
}
impl Drop for SendProbe {
    fn drop(&mut self) {
        if let Some(context) = &self.context {
            context.record("_send_done", Some(index_attrs(&self.ordinal)), None);
            if self.ordinal == 0 && context.live() {
                context.recorder.record_value(
                    context.key.clone(),
                    "first_frame_transport_round_trip_ms",
                    (monotonic_now() - self.start) * 1000.0,
                );
            }
        }
    }
}
pub fn stamp_send_wall(framework_meta: &mut Fields) {
    if config::is_enabled() {
        framework_meta.insert("_tl_send_wall".into(), json!(wall_now()));
    }
}
