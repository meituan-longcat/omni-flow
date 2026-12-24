use super::Span;
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::Mutex;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RequestTrace {
    pub trace_id: String,
    pub gc_id: String,
    pub session_id: String,
    pub request_id: String,
    pub role: String,
    pub spans: Vec<Span>,
    pub dropped_spans: u64,
}
#[derive(Default)]
struct State {
    requests: HashMap<(String, String), String>,
    traces: IndexMap<String, RequestTrace>,
    evicted: u64,
    dropped: u64,
}
pub struct RequestTraceRecorder {
    role: String,
    max_traces: usize,
    max_spans: usize,
    state: Mutex<State>,
}
impl RequestTraceRecorder {
    pub fn new(role: impl Into<String>, max_traces: usize, max_spans: usize) -> Self {
        Self {
            role: role.into(),
            max_traces: max_traces.max(1),
            max_spans: max_spans.max(1),
            state: Mutex::new(State::default()),
        }
    }
    pub fn enable(&self, trace_id: &str, gc_id: &str, session_id: &str, request_id: &str) -> bool {
        if trace_id.is_empty() || gc_id.is_empty() {
            return false;
        }
        let mut s = self.state.lock().unwrap();
        s.requests
            .insert((session_id.into(), gc_id.into()), trace_id.into());
        let mut trace = s
            .traces
            .shift_remove(trace_id)
            .unwrap_or_else(|| RequestTrace {
                trace_id: trace_id.into(),
                gc_id: gc_id.into(),
                session_id: session_id.into(),
                request_id: request_id.into(),
                role: self.role.clone(),
                spans: vec![],
                dropped_spans: 0,
            });
        if !session_id.is_empty() {
            trace.session_id = session_id.into();
        }
        if !request_id.is_empty() {
            trace.request_id = request_id.into();
        }
        s.traces.insert(trace_id.into(), trace);
        while s.traces.len() > self.max_traces {
            let (id, old) = s.traces.shift_remove_index(0).unwrap();
            s.evicted += 1;
            let request = (old.session_id, old.gc_id);
            if s.requests.get(&request) == Some(&id) {
                s.requests.remove(&request);
            }
        }
        true
    }
    pub fn is_enabled(&self, gc_id: &str, session_id: &str) -> bool {
        self.state
            .lock()
            .unwrap()
            .requests
            .contains_key(&(session_id.into(), gc_id.into()))
    }
    pub fn clear(&self) {
        *self.state.lock().unwrap() = State::default();
    }
    pub fn request_for(&self, trace_id: &str) -> Option<(String, String)> {
        self.state
            .lock()
            .unwrap()
            .traces
            .get(trace_id)
            .map(|t| (t.session_id.clone(), t.gc_id.clone()))
    }
    pub fn capture(&self, span: Span) {
        let mut s = self.state.lock().unwrap();
        let Some(id) = s
            .requests
            .get(&(
                span.span_key.session_id.clone(),
                span.span_key.gc_id.clone(),
            ))
            .cloned()
        else {
            return;
        };
        let Some(mut trace) = s.traces.shift_remove(&id) else {
            return;
        };
        if trace.spans.len() >= self.max_spans {
            trace.dropped_spans += 1;
            s.dropped += 1;
        } else {
            trace.spans.push(span);
        }
        s.traces.insert(id, trace);
    }
    pub fn dump(&self, id: &str, active: impl IntoIterator<Item = Span>) -> Option<RequestTrace> {
        let mut s = self.state.lock().unwrap();
        let trace = s.traces.shift_remove(id)?;
        s.traces.insert(id.into(), trace.clone());
        let mut copy = trace;
        copy.spans.extend(active);
        Some(copy)
    }
    pub fn summaries(&self) -> Vec<Value> {
        self.state.lock().unwrap().traces.values().rev().map(|t|json!({"trace_id":t.trace_id,"gc_id":t.gc_id,"session_id":t.session_id,"request_id":t.request_id,"role":t.role,"span_count":t.spans.len(),"dropped_spans":t.dropped_spans})).collect()
    }
    pub fn diagnostics(&self) -> Value {
        let s = self.state.lock().unwrap();
        json!({"request_traces":s.traces.len(),"traced_gc_ids":s.requests.len(),"max_request_traces":self.max_traces,"max_spans_per_trace":self.max_spans,"evicted_request_traces":s.evicted,"dropped_request_spans":s.dropped})
    }
}
