use super::trace::{RequestTrace, RequestTraceRecorder};
use super::{config, monotonic_now, wall_now, Aggregator, Event, Span, SpanKey, StatSnapshot};
use crate::protocol::ids::RequestKey;
use indexmap::IndexMap;
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc, Mutex, RwLock,
};

const ACTIVE_SHARDS: usize = crate::hyperparams::observability::RECORDER_ACTIVE_SHARDS;

#[derive(Default)]
struct SessionState {
    sessions: IndexMap<String, Aggregator>,
    excluded: HashMap<String, HashSet<SpanKey>>,
    enabled_before: Option<bool>,
    trace_before: Option<bool>,
    last_incomplete: usize,
    last_aggregation: Value,
}
struct Inner {
    role: String,
    shards: [Mutex<IndexMap<SpanKey, Span>>; ACTIVE_SHARDS],
    sessions: RwLock<SessionState>,
    seq: AtomicU64,
    clamps: AtomicU64,
    epoch: AtomicU64,
    traces: RequestTraceRecorder,
    agg: Aggregator,
    started: AtomicBool,
    last_reap_ms: AtomicU64,
}
fn shard_index(key: &SpanKey) -> usize {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    key.hash(&mut hasher);
    (hasher.finish() as usize) & (ACTIVE_SHARDS - 1)
}
#[derive(Clone)]
pub struct TimelineRecorder {
    inner: Arc<Inner>,
}
impl TimelineRecorder {
    pub fn new(role: impl Into<String>) -> Self {
        let role = role.into();
        let (t, s) = config::request_trace_limits();
        Self {
            inner: Arc::new(Inner {
                traces: RequestTraceRecorder::new(&role, t, s),
                role,
                shards: std::array::from_fn(|_| Mutex::new(IndexMap::new())),
                sessions: RwLock::new(SessionState {
                    last_aggregation: json!({}),
                    ..SessionState::default()
                }),
                seq: AtomicU64::new(0),
                clamps: AtomicU64::new(0),
                epoch: AtomicU64::new(0),
                agg: Aggregator::default(),
                started: AtomicBool::new(false),
                last_reap_ms: AtomicU64::new(0),
            }),
        }
    }
    fn shard(&self, key: &SpanKey) -> &Mutex<IndexMap<SpanKey, Span>> {
        &self.inner.shards[shard_index(key)]
    }
    fn sessions_for_closed(&self, key: &SpanKey) -> Vec<Aggregator> {
        {
            let sessions = self.inner.sessions.read().unwrap();
            if sessions.sessions.is_empty() {
                return Vec::new();
            }
            if sessions.excluded.values().all(|keys| !keys.contains(key)) {
                return sessions.sessions.values().cloned().collect();
            }
        }
        let mut sessions = self.inner.sessions.write().unwrap();
        let excluded: HashSet<_> = sessions
            .excluded
            .iter_mut()
            .filter_map(|(id, keys)| keys.remove(key).then(|| id.clone()))
            .collect();
        sessions
            .sessions
            .iter()
            .filter(|(id, _)| !excluded.contains(*id))
            .map(|(_, agg)| agg.clone())
            .collect()
    }
    fn finish_span(&self, mut span: Span, sessions: Vec<Aggregator>) {
        span.closed = true;
        self.inner.traces.capture(span.clone());
        for agg in sessions {
            agg.submit(span.clone());
        }
        self.inner.agg.submit(span);
    }
    pub fn role(&self) -> &str {
        &self.inner.role
    }
    pub fn aggregator(&self) -> &Aggregator {
        &self.inner.agg
    }
    pub fn capture_epoch(&self) -> u64 {
        self.inner.epoch.load(Ordering::Acquire)
    }
    pub fn active_spans(&self) -> Vec<Span> {
        let mut out = Vec::new();
        for shard in &self.inner.shards {
            out.extend(shard.lock().unwrap().values().cloned());
        }
        out
    }
    pub fn session_ids(&self) -> Vec<String> {
        self.inner
            .sessions
            .read()
            .unwrap()
            .sessions
            .keys()
            .cloned()
            .collect()
    }
    pub fn discard_span(&self, key: &SpanKey) {
        self.shard(key).lock().unwrap().shift_remove(key);
    }
    pub fn start(&self) {
        if self.inner.started.swap(true, Ordering::AcqRel) {
            return;
        }
        let weak = Arc::downgrade(&self.inner);
        self.inner.agg.set_pre_flush_hook(Some(Arc::new(move || {
            if let Some(inner) = weak.upgrade() {
                let now = monotonic_now();
                let now_ms = (now * 1000.0).max(0.0) as u64;
                let previous_ms = inner.last_reap_ms.load(Ordering::Relaxed);
                if now_ms.saturating_sub(previous_ms) >= 30_000
                    && inner
                        .last_reap_ms
                        .compare_exchange(
                            previous_ms,
                            now_ms,
                            Ordering::AcqRel,
                            Ordering::Relaxed,
                        )
                        .is_ok()
                {
                    TimelineRecorder { inner }.reap_stale_at(300.0, now);
                }
            }
        })));
        self.inner.agg.start();
    }
    pub fn stop(&self) {
        self.inner.agg.stop();
        let sessions: Vec<_> = self
            .inner
            .sessions
            .read()
            .unwrap()
            .sessions
            .values()
            .cloned()
            .collect();
        for agg in sessions {
            agg.stop();
        }
        self.inner.started.store(false, Ordering::Release);
    }
    pub fn enable_request_trace(
        &self,
        trace_id: &str,
        gc_id: &str,
        session_id: &str,
        request_id: &str,
    ) -> bool {
        config::request_trace_enabled()
            && self
                .inner
                .traces
                .enable(trace_id, gc_id, session_id, request_id)
    }
    pub fn request_trace_summaries(&self) -> Vec<Value> {
        self.inner.traces.summaries()
    }
    pub fn request_trace(&self, id: &str) -> Option<RequestTrace> {
        let (session, gc) = self.inner.traces.request_for(id)?;
        let mut active = Vec::new();
        for shard in &self.inner.shards {
            active.extend(
                shard
                    .lock()
                    .unwrap()
                    .values()
                    .filter(|s| s.span_key.session_id == session && s.span_key.gc_id == gc)
                    .cloned(),
            );
        }
        self.inner.traces.dump(id, active)
    }
    pub fn open_span(&self, key: SpanKey, remote: Option<f64>, arrive: Option<f64>) {
        if !config::is_enabled() {
            return;
        }
        let mut active = self.shard(&key).lock().unwrap();
        let span = active
            .entry(key.clone())
            .or_insert_with(|| Span::new(key));
        if span.remote_send_wall.is_none() {
            span.remote_send_wall = remote;
        }
        if span.arrive_wall.is_none() {
            span.arrive_wall = arrive;
        }
    }
    pub fn record(
        &self,
        key: SpanKey,
        tag: impl Into<String>,
        mut attrs: Option<Map<String, Value>>,
        ts: Option<f64>,
    ) {
        if !config::is_enabled() {
            return;
        }
        let mut now = ts.unwrap_or_else(monotonic_now);
        let mut active = self.shard(&key).lock().unwrap();
        let last = active
            .get(&key)
            .and_then(|s| s.events.last())
            .map(|e| e.ts);
        if let Some(last) = last.filter(|last| now < *last) {
            self.inner.clamps.fetch_add(1, Ordering::Relaxed);
            let a = attrs.get_or_insert_with(Map::new);
            a.insert("raw_ts".into(), super::float::value(now));
            a.insert(
                "timestamp_clamp_ms".into(),
                super::float::value((last - now) * 1000.0),
            );
            now = last;
        }
        let seq = self.inner.seq.fetch_add(1, Ordering::Relaxed);
        active
            .entry(key.clone())
            .or_insert_with(|| Span::new(key))
            .events
            .push(Event {
                tag: tag.into(),
                ts: now,
                seq,
                attrs,
            });
    }
    pub fn record_activate(&self, key: SpanKey) {
        self.record_activate_at(key, None);
    }
    pub fn record_activate_at(&self, key: SpanKey, ts: Option<f64>) {
        if !config::is_enabled() {
            return;
        }
        let now = ts.unwrap_or_else(monotonic_now);
        let previous = {
            let mut active = self.shard(&key).lock().unwrap();
            let closing = if active
                .get(&key)
                .is_some_and(|span| span.events.iter().any(|event| event.tag == "_activate"))
            {
                active.shift_remove(&key)
            } else {
                None
            };
            let mut attrs = None;
            let mut adjusted = now;
            if let Some(last) = active
                .get(&key)
                .and_then(|span| span.events.last())
                .map(|event| event.ts)
                .filter(|last| adjusted < *last)
            {
                self.inner.clamps.fetch_add(1, Ordering::Relaxed);
                let map = attrs.get_or_insert_with(Map::new);
                map.insert("raw_ts".into(), super::float::value(adjusted));
                map.insert(
                    "timestamp_clamp_ms".into(),
                    super::float::value((last - adjusted) * 1000.0),
                );
                adjusted = last;
            }
            let seq = self.inner.seq.fetch_add(1, Ordering::Relaxed);
            active
                .entry(key.clone())
                .or_insert_with(|| Span::new(key))
                .events
                .push(Event {
                    tag: "_activate".into(),
                    ts: adjusted,
                    seq,
                    attrs,
                });
            closing
        };
        if let Some(span) = previous {
            let sessions = self.sessions_for_closed(&span.span_key);
            self.finish_span(span, sessions);
        }
    }
    pub fn record_value(&self, key: SpanKey, name: impl Into<String>, value: f64) {
        self.record_value_repeated(key, name, value, 1);
    }
    pub fn record_value_repeated(
        &self,
        key: SpanKey,
        name: impl Into<String>,
        value: f64,
        count: i64,
    ) {
        if !config::is_enabled() || count <= 0 {
            return;
        }
        let name = name.into();
        let mut active = self.shard(&key).lock().unwrap();
        let values = &mut active
            .entry(key.clone())
            .or_insert_with(|| Span::new(key))
            .values;
        values.extend(std::iter::repeat_n((name, value), count as usize));
    }
    pub fn on_inbound_arrive(
        &self,
        key: SpanKey,
        framework_meta: Option<&Value>,
    ) -> Option<SpanKey> {
        if !config::is_enabled() {
            return None;
        }
        let mono = monotonic_now();
        let remote = framework_meta
            .and_then(|v| v.get("_tl_send_wall"))
            .and_then(super::float::number);
        self.open_span(key.clone(), remote, Some(wall_now()));
        self.record(key.clone(), "_start", None, Some(mono));
        Some(key)
    }
    pub fn begin_compute_span(&self, key: SpanKey, attrs: Option<Map<String, Value>>) {
        if !config::is_enabled() {
            return;
        }
        self.enable_request_trace(
            &format!("{}:{}", key.session_id, key.gc_id),
            &key.gc_id,
            &key.session_id,
            "",
        );
        let now = monotonic_now();
        let seq = self.inner.seq.fetch_add(1, Ordering::Relaxed);
        let mut active = self.shard(&key).lock().unwrap();
        active
            .entry(key.clone())
            .or_insert_with(|| Span::new(key))
            .events
            .push(Event {
                tag: "_start".into(),
                ts: now,
                seq,
                attrs,
            });
    }
    pub fn end_compute_span(&self, key: &SpanKey, expected_epoch: u64) {
        if expected_epoch != self.capture_epoch() || !config::is_enabled() {
            self.discard_span(key);
            return;
        }
        let now = monotonic_now();
        let span = {
            let mut active = self.shard(key).lock().unwrap();
            if let Some(span) = active.get_mut(key) {
                let mut adjusted = now;
                let mut attrs = None;
                if let Some(last) = span.events.last().map(|e| e.ts).filter(|last| adjusted < *last) {
                    self.inner.clamps.fetch_add(1, Ordering::Relaxed);
                    let map = attrs.get_or_insert_with(Map::new);
                    map.insert("raw_ts".into(), super::float::value(adjusted));
                    map.insert(
                        "timestamp_clamp_ms".into(),
                        super::float::value((last - adjusted) * 1000.0),
                    );
                    adjusted = last;
                }
                let seq = self.inner.seq.fetch_add(1, Ordering::Relaxed);
                span.events.push(Event {
                    tag: "_end".into(),
                    ts: adjusted,
                    seq,
                    attrs,
                });
            }
            active.shift_remove(key)
        };
        if let Some(span) = span {
            let sessions = self.sessions_for_closed(key);
            self.finish_span(span, sessions);
        }
    }
    pub fn close_span(&self, key: &SpanKey) {
        if !config::is_enabled() {
            self.shard(key).lock().unwrap().shift_remove(key);
            return;
        }
        let span = self.shard(key).lock().unwrap().shift_remove(key);
        if let Some(span) = span {
            let sessions = self.sessions_for_closed(key);
            self.finish_span(span, sessions);
        }
    }
    pub fn reap_stale(&self, max_age: f64) -> usize {
        self.reap_stale_at(max_age, monotonic_now())
    }
    pub fn reap_stale_at(&self, max_age: f64, now: f64) -> usize {
        if !config::is_enabled() {
            return 0;
        }
        let mut spans = Vec::new();
        for shard in &self.inner.shards {
            let mut active = shard.lock().unwrap();
            let keys: Vec<_> = active
                .iter()
                .filter(|(_, sp)| sp.events.last().is_some_and(|e| now - e.ts > max_age))
                .map(|(k, _)| k.clone())
                .collect();
            for key in keys {
                if let Some(span) = active.shift_remove(&key) {
                    spans.push(span);
                }
            }
        }
        let count = spans.len();
        for span in spans {
            let sessions = self.sessions_for_closed(&span.span_key);
            self.finish_span(span, sessions);
        }
        count
    }
    pub fn begin_profile_session(&self, id: &str, request_timeline: bool) {
        {
            let mut state = self.inner.sessions.write().unwrap();
            if state.sessions.is_empty() {
                state.enabled_before = Some(config::is_enabled());
                state.trace_before = Some(config::request_trace_enabled());
                self.inner.traces.clear();
                self.inner.clamps.store(0, Ordering::Relaxed);
                self.inner.epoch.fetch_add(1, Ordering::AcqRel);
            }
        }
        config::set_enabled(true);
        config::set_request_trace_enabled(request_timeline);
        self.start();
        let mut keys = HashSet::new();
        for shard in &self.inner.shards {
            keys.extend(shard.lock().unwrap().keys().cloned());
        }
        let mut state = self.inner.sessions.write().unwrap();
        if !state.sessions.contains_key(id) {
            let agg = Aggregator::default();
            agg.start();
            state.sessions.insert(id.into(), agg);
            state.excluded.insert(id.into(), keys);
        }
    }
    pub fn end_profile_session(&self, id: Option<&str>) -> StatSnapshot {
        let mut active_keys = Vec::new();
        for shard in &self.inner.shards {
            active_keys.extend(shard.lock().unwrap().keys().cloned());
        }
        let (agg, last, enabled, trace) = {
            let mut state = self.inner.sessions.write().unwrap();
            let agg = id.and_then(|id| state.sessions.shift_remove(id));
            let excluded = id
                .and_then(|id| state.excluded.remove(id))
                .unwrap_or_default();
            state.last_incomplete = active_keys
                .iter()
                .filter(|k| !excluded.contains(*k))
                .count();
            let last = state.sessions.is_empty();
            let values = (agg, last, state.enabled_before, state.trace_before);
            if values.0.is_some() && last {
                state.enabled_before = None;
                state.trace_before = None;
            }
            values
        };
        let Some(agg) = agg else {
            return self.inner.agg.snapshot();
        };
        agg.flush();
        let snap = agg.snapshot();
        self.inner.sessions.write().unwrap().last_aggregation = agg.diagnostics();
        agg.stop();
        if last {
            if let Some(enabled) = enabled {
                config::set_enabled(enabled);
                if !enabled {
                    self.stop();
                }
            }
            if let Some(trace) = trace {
                config::set_request_trace_enabled(trace);
            }
        }
        snap
    }
    pub fn profile_status(&self, id: &str) -> Value {
        let state = self.inner.sessions.read().unwrap();
        let excluded = state.excluded.get(id);
        let mut active_spans = 0usize;
        for shard in &self.inner.shards {
            let active = shard.lock().unwrap();
            active_spans += active
                .keys()
                .filter(|k| !excluded.is_some_and(|s| s.contains(*k)))
                .count();
        }
        let mut value = json!({"known_session":state.sessions.contains_key(id),"timestamp_clamps":self.inner.clamps.load(Ordering::Relaxed),"active_spans":active_spans,"aggregation":state.sessions.get(id).map(Aggregator::diagnostics).unwrap_or_else(||json!({}))});
        value
            .as_object_mut()
            .unwrap()
            .extend(self.inner.traces.diagnostics().as_object().unwrap().clone());
        value
    }
    pub fn diagnostics(&self) -> Value {
        let active_spans: usize = self
            .inner
            .shards
            .iter()
            .map(|shard| shard.lock().unwrap().len())
            .sum();
        let state = self.inner.sessions.read().unwrap();
        let mut value = json!({"active_spans":active_spans,"active_sessions":state.sessions.len(),"timestamp_clamps":self.inner.clamps.load(Ordering::Relaxed),"last_profile_incomplete_spans":state.last_incomplete,"started":self.inner.started.load(Ordering::Acquire),"enabled":config::is_enabled(),"aggregation":self.inner.agg.diagnostics(),"last_profile_aggregation":state.last_aggregation});
        value
            .as_object_mut()
            .unwrap()
            .extend(self.inner.traces.diagnostics().as_object().unwrap().clone());
        value
    }
    pub fn snapshot(&self, id: Option<&str>) -> StatSnapshot {
        let agg = id
            .and_then(|id| self.inner.sessions.read().unwrap().sessions.get(id).cloned())
            .unwrap_or_else(|| self.inner.agg.clone());
        agg.flush();
        agg.snapshot()
    }
    pub fn request_operation(
        &self,
        request: &RequestKey,
        node: &str,
        expected_epoch: Option<u64>,
    ) -> RequestOperation {
        let epoch = self.capture_epoch();
        if expected_epoch != Some(epoch) {
            return RequestOperation {
                recorder: self.clone(),
                key: None,
                epoch,
            };
        }
        let activation = super::unique_hex();
        let key = SpanKey::for_request(request, self.role(), node, activation, "");
        self.enable_request_trace(
            &format!("{}:{}", request.session_id(), request.gc_id()),
            request.gc_id(),
            request.session_id(),
            "",
        );
        self.open_span(key.clone(), None, None);
        self.record(key.clone(), "_start", None, None);
        RequestOperation {
            recorder: self.clone(),
            key: Some(key),
            epoch,
        }
    }
}
pub struct RequestOperation {
    recorder: TimelineRecorder,
    pub key: Option<SpanKey>,
    epoch: u64,
}
impl Drop for RequestOperation {
    fn drop(&mut self) {
        if let Some(key) = self.key.take() {
            if self.epoch == self.recorder.capture_epoch() {
                self.recorder.record(key.clone(), "_end", None, None);
                self.recorder.close_span(&key);
            } else {
                self.recorder.discard_span(&key);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reap_stale_respects_profile_session_exclusions() {
        config::set_enabled(true);
        let recorder = TimelineRecorder::new("worker");
        let pre_existing = SpanKey {
            gc_id: "gc-old".into(),
            role: "worker".into(),
            node: "worker.interface.run".into(),
            activation_id: "act-old".into(),
            or_group: String::new(),
            session_id: "sess".into(),
        };
        recorder.record(pre_existing.clone(), "_start", None, Some(10.0));
        recorder.record(pre_existing.clone(), "_end", None, Some(12.0));

        recorder.begin_profile_session("profile-1", false);
        let in_window = SpanKey {
            gc_id: "gc-new".into(),
            role: "worker".into(),
            node: "worker.interface.run".into(),
            activation_id: "act-new".into(),
            or_group: String::new(),
            session_id: "sess".into(),
        };
        recorder.record(in_window.clone(), "_start", None, Some(20.0));
        recorder.record(in_window.clone(), "_end", None, Some(25.0));

        assert_eq!(recorder.reap_stale_at(50.0, 100.0), 2);
        let snapshot = recorder.end_profile_session(Some("profile-1"));
        let total = snapshot
            .data
            .get("run/total")
            .and_then(|wins| wins.get("cum"))
            .expect("in-window span must be recorded");
        assert_eq!(total.count, 1);
        assert!((total.total - 5.0).abs() < 1e-6);
        recorder.stop();
    }

    #[test]
    fn compute_span_single_trip_records_and_discards_on_epoch_rollover() {
        config::set_enabled(true);
        config::set_request_trace_enabled(true);
        let recorder = TimelineRecorder::new("worker");
        let epoch = recorder.capture_epoch();
        let key = SpanKey {
            gc_id: "gc-comp".into(),
            role: "worker".into(),
            node: "compute/encode".into(),
            activation_id: "act-1".into(),
            or_group: String::new(),
            session_id: "sess".into(),
        };
        let mut attrs = Map::new();
        attrs.insert("shared_work".into(), json!(false));
        recorder.begin_compute_span(key.clone(), Some(attrs));
        recorder.end_compute_span(&key, epoch);
        let trace = recorder.request_trace("sess:gc-comp").expect("trace captured");
        assert_eq!(trace.spans.len(), 1);
        assert_eq!(trace.spans[0].events.len(), 2);
        assert_eq!(trace.spans[0].events[0].tag, "_start");
        assert_eq!(trace.spans[0].events[1].tag, "_end");

        let stale = SpanKey {
            activation_id: "act-stale".into(),
            ..key
        };
        recorder.begin_compute_span(stale.clone(), None);
        recorder.end_compute_span(&stale, epoch + 1);
        assert!(recorder.active_spans().is_empty());
        recorder.stop();
    }
}
