//! Bounded, explicitly enabled dispatch and original-operation observations.
//! No IO ownership, allocator state or completion proof lives here. Dispatch
//! intervals end at RPC return; operation intervals explicitly name their phase.
#[path="observability/operation.rs"] mod operation;
pub use operation::{OperationIdentity,OperationOutcome,OperationSpan};
use crate::types::{DataFlowError, Result};
use parking_lot::Mutex;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::{BTreeMap, HashMap, HashSet, VecDeque}, sync::{Arc, atomic::{AtomicBool, Ordering}}};

const MAX_REQUESTS:usize=4096;
const MAX_TRACES:usize=128;
const MAX_SPANS:usize=32768;
const MAX_TRACE_BYTES:usize=8*1024*1024;
const MAX_SESSIONS:usize=4096;

fn hash_canonical_json(hasher: &mut blake3::Hasher, value: &Value) {
    match value {
        Value::Null => { hasher.update(b"null"); }
        Value::Bool(true) => { hasher.update(b"true"); }
        Value::Bool(false) => { hasher.update(b"false"); }
        Value::Number(_) | Value::String(_) => {
            let _ = serde_json::to_writer(&mut *hasher, value);
        }
        Value::Array(items) => {
            hasher.update(b"[");
            for (index, item) in items.iter().enumerate() {
                if index > 0 { hasher.update(b","); }
                hash_canonical_json(hasher, item);
            }
            hasher.update(b"]");
        }
        Value::Object(map) => {
            hasher.update(b"{");
            let mut keys: Vec<&str> = map.keys().map(String::as_str).collect();
            keys.sort_unstable();
            for (index, key) in keys.into_iter().enumerate() {
                if index > 0 { hasher.update(b","); }
                let _ = serde_json::to_writer(&mut *hasher, key);
                hasher.update(b":");
                hash_canonical_json(hasher, &map[key]);
            }
            hasher.update(b"}");
        }
    }
}

fn json_byte_len(value: &Value) -> usize {
    struct Counter(usize);
    impl std::io::Write for Counter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0 += buf.len();
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
    }
    let mut counter = Counter(0);
    let _ = serde_json::to_writer(&mut counter, value);
    counter.0
}

#[derive(Clone,Deserialize,PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TraceContext {pub session_id:String,pub gc_id:String}
impl TraceContext {
    fn valid(&self)->bool {[&self.session_id,&self.gc_id].into_iter().all(|s|!s.is_empty() && s.len()<=1024 && !s.contains('\0'))}
    fn id(&self)->String {format!("{}:{}",self.session_id,self.gc_id)}
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Query {pub action:String,#[serde(default)] pub session:Option<String>,#[serde(default)] pub trace_id:Option<String>,#[serde(default)] pub include_spans:bool}
#[derive(Default)]
struct State {
    session:Option<String>,retired:HashSet<String>,retired_order:VecDeque<String>,generation:u64,
    requests:HashMap<(u64,u64),TraceContext>,traces:BTreeMap<String,Value>,
    active:usize,active_operations:usize,count:usize,bytes:usize,dropped:usize,links_dropped:usize,next:u64,stopped_incomplete:usize,excluded_polls:usize,
}
impl State {
    fn retire_session(&mut self, session: String) {
        if self.retired.insert(session.clone()) {
            self.retired_order.push_back(session);
            while self.retired_order.len() > MAX_SESSIONS {
                if let Some(evicted) = self.retired_order.pop_front() {
                    self.retired.remove(&evicted);
                }
            }
        }
    }
}
pub struct Observer {enabled:AtomicBool,state:Mutex<State>,endpoint:String,epoch:u64}
pub struct DispatchSpan {observer:Arc<Observer>,generation:u64,context:TraceContext,node:String,id:u64,start:u64,ok:bool,fingerprint:String}

fn clock(id:libc::clockid_t)->u64 {
    let mut ts=libc::timespec {tv_sec:0,tv_nsec:0};
    assert_eq!(unsafe {libc::clock_gettime(id,&mut ts)},0);
    ts.tv_sec as u64*1_000_000_000+ts.tv_nsec as u64
}
pub use crate::util::{monotonic_ns, thread_cpu_ns};
impl Observer {
    pub fn new(endpoint:String,epoch:u64)->Arc<Self> {Arc::new(Self {enabled:AtomicBool::new(false),state:Mutex::new(State::default()),endpoint,epoch})}
    pub fn requests(&self)->Vec<(u64,u64)> {self.state.lock().requests.keys().copied().collect()}
    fn identity(&self)->Value {
        let before=clock(libc::CLOCK_MONOTONIC);let wall=clock(libc::CLOCK_REALTIME);let after=clock(libc::CLOCK_MONOTONIC);
        let mut host=[0u8;256];unsafe {libc::gethostname(host.as_mut_ptr().cast(),host.len());}
        let host=String::from_utf8_lossy(&host[..host.iter().position(|b|*b==0).unwrap_or(host.len())]);
        json!({"host":host,"pid":std::process::id(),"process_id":format!("native-mm:{}:{}",self.epoch,std::process::id()),
            "monotonic_ns":before+(after-before)/2,"wall_ns":wall,"anchor_bracket_ns":after-before})
    }
    pub fn query(&self,query:Query,pending:usize,quarantined:usize)->Result<Value> {
        self.query_with_pending(query, |_|(pending,quarantined))
    }
    pub fn query_with_pending(&self,query:Query,pending:impl FnOnce(&[(u64,u64)])->(usize,usize))->Result<Value> {
        let mut state=self.state.lock();
        // Keep request links stable while sampling the real scheduler. A Begin
        // dispatch cannot finish between a stale link snapshot and this status.
        let (pending,quarantined)=pending(&state.requests.keys().copied().collect::<Vec<_>>());
        let session=query.session.as_deref().unwrap_or("");
        if query.action=="start" {
            if session.is_empty() || session.len()>256 {return Err(DataFlowError::Invalid("capture session bounds".into()));}
            if state.retired.contains(session) {return Err(DataFlowError::Stale("capture session retired".into()));}
            if state.session.as_deref()!=Some(session) {
                if self.enabled.load(Ordering::Acquire) || state.active>0 || pending>0 || quarantined>0 {return Err(DataFlowError::Busy("previous capture or native IO has not drained".into()));}
                state.generation+=1;state.session=Some(session.into());state.requests.clear();state.traces.clear();
                state.count=0;state.bytes=0;state.dropped=0;state.links_dropped=0;state.stopped_incomplete=0;state.excluded_polls=0;
            }
            self.enabled.store(true,Ordering::Release);
        } else if query.action=="stop" {
            if state.session.as_deref()!=Some(session) {return Err(DataFlowError::NotFound("capture session".into()));}
            self.enabled.store(false,Ordering::Release);state.retire_session(session.into());
            state.stopped_incomplete=state.stopped_incomplete.max(state.active+pending+quarantined);
        } else if !["status","dump","traces"].contains(&query.action.as_str()) {
            return Err(DataFlowError::Invalid("capture action".into()));
        }
        let known=state.session.is_some() && (session.is_empty() || state.session.as_deref()==Some(session));
        let enabled=self.enabled.load(Ordering::Acquire);
        let mut result=json!({"success":query.action=="traces" || known,"role":"memory_manager","instance_id":self.endpoint,
            "process":self.identity(),"session":state.session,"stats":{},
            "diagnostics":{"known_session":known,"started":enabled,"enabled":enabled,"active_spans":state.active,
                "inflight_rpcs":state.active-state.active_operations,"active_operation_spans":state.active_operations,"active_internal_operations":pending+quarantined,"quarantined_operations":quarantined,
                "pending_observed_workers":pending,"background_pending":0,"dropped_request_spans":state.dropped,
                "dropped_links":state.links_dropped,"excluded_poll_request_spans":state.excluded_polls,"evicted_request_traces":0,"last_profile_incomplete_spans":state.stopped_incomplete,
                "aggregation":{"pending_spans":0,"dropped_spans":state.dropped},
                "last_profile_aggregation":{"dropped_spans":state.dropped},
                "observation_scope":"native_rpc_dispatch_except_poll_request; pending_and_quarantine_for_linked_requests_only; explicit_operation_phases_only; uninstrumented_worker_phases_not_measured",
                "max_spans":MAX_SPANS,"max_traces":MAX_TRACES,"max_trace_bytes":MAX_TRACE_BYTES,"trace_bytes":state.bytes}});
        if query.action=="traces" {
            if let Some(id)=query.trace_id.filter(|s|!s.is_empty()) {result["trace"]=state.traces.get(&id).cloned().unwrap_or(Value::Null);}
            else {result["traces"]=Value::Array(state.traces.values().map(|trace| {
                let mut value=trace.clone();value["span_count"]=json!(value["spans"].as_array().unwrap().len());
                if !query.include_spans {value.as_object_mut().unwrap().remove("spans");}value
            }).collect());}
        }
        Ok(result)
    }
    pub fn dispatch(self:&Arc<Self>,frame:&[u8])->Option<DispatchSpan> {
        // Default-disabled path: no clock, parse, context allocation or lock.
        if !self.enabled.load(Ordering::Relaxed) {return None;}
        let value:Value=serde_json::from_slice(frame).ok()?;
        let request=value.get("request").filter(|v|v.is_object()).unwrap_or(&value);
        let owner=request.get("owner")?.get("id")?.as_u64()?;let id=request.get("request")?.as_u64()?;
        let method=value.get("method").and_then(Value::as_str).unwrap_or("native_attach");
        let operation=request.get("operation").and_then(Value::as_str).unwrap_or("");
        let (generation, context, sequence) = {
            let mut state=self.state.lock();if !self.enabled.load(Ordering::Acquire) {return None;}
            if operation=="begin_request" {
                if let Some(raw)=request.get("trace") {
                    if let Ok(context)=serde_json::from_value::<TraceContext>(raw.clone()) {
                        if context.valid() {
                            if state.requests.get(&(owner,id)).is_some_and(|existing|existing!=&context) {
                                state.links_dropped+=1;return None;
                            }
                            if (!state.requests.contains_key(&(owner,id)) && state.requests.len()>=MAX_REQUESTS) || (!state.traces.contains_key(&context.id()) && state.traces.len()>=MAX_TRACES) {state.links_dropped+=1;return None;}
                            state.requests.insert((owner,id),context.clone());
                            state.traces.entry(context.id()).or_insert_with(||json!({"trace_id":context.id(),"session_id":context.session_id,
                                "gc_id":context.gc_id,"request_id":context.gc_id,"role":"memory_manager","spans":[],"dropped_spans":0}));
                        }
                    }
                }
            }
            let context=state.requests.get(&(owner,id))?.clone();
            // A single long native publication can generate thousands of cheap
            // status polls. Retaining each poll exhausts the bounded trace before
            // the later publication/completion RPCs arrive. The enclosing SDK
            // interval still measures the full wait; keep an explicit exclusion
            // counter so capture validation can distinguish filtering from drops.
            if method=="transfer" && operation=="poll_request" {
                state.excluded_polls+=1;
                return None;
            }
            if state.count+state.active>=MAX_SPANS {
                state.dropped+=1;
                if let Some(trace)=state.traces.get_mut(&context.id()) {trace["dropped_spans"]=json!(trace["dropped_spans"].as_u64().unwrap_or(0)+1);}
                return None;
            }
            state.next+=1;let sequence=state.next;state.active+=1;
            (state.generation, context, sequence)
        };
        // Canonical JSON digest runs outside the observer mutex without
        // allocating an intermediate canonical JSON string.
        let node=format!("native_rpc.{method}.{operation}");
        let mut hasher = blake3::Hasher::new();
        hash_canonical_json(&mut hasher, &value);
        let fingerprint = hasher.finalize().to_hex()[..32].to_owned();
        Some(DispatchSpan {observer:self.clone(),generation,context,node,id:sequence,start:clock(libc::CLOCK_MONOTONIC),ok:false,fingerprint})
    }
}
impl DispatchSpan {pub fn success(&mut self,success:bool) {self.ok=success;}}
impl Drop for DispatchSpan {
    fn drop(&mut self) {
        let end=clock(libc::CLOCK_MONOTONIC);
        let span=json!({"span_key":{"session_id":self.context.session_id,"gc_id":self.context.gc_id,"role":"memory_manager",
            "node":self.node,"activation_id":self.id.to_string(),"or_group":""},"closed":true,"values":[],
            "remote_send_wall":null,"arrive_wall":null,"events":[
                {"tag":"native_dispatch_start","ts":self.start as f64/1e9,"seq":self.id*2,"attrs":{"scope":"daemon_rpc_dispatch_only","rpc_fingerprint":self.fingerprint}},
                {"tag":"native_dispatch_end","ts":end as f64/1e9,"seq":self.id*2+1,"attrs":{"success":self.ok}}]});
        let bytes=json_byte_len(&span);
        let mut state=self.observer.state.lock();
        if state.generation!=self.generation {return;}
        state.active=state.active.saturating_sub(1);state.count+=1;
        if state.bytes+bytes>MAX_TRACE_BYTES {
            state.dropped+=1;
            if let Some(trace)=state.traces.get_mut(&self.context.id()) {trace["dropped_spans"]=json!(trace["dropped_spans"].as_u64().unwrap_or(0)+1);}
            return;
        }
        state.bytes+=bytes;
        if let Some(trace)=state.traces.get_mut(&self.context.id()) {trace["spans"].as_array_mut().unwrap().push(span);}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn query(action:&str,session:&str)->Query {Query {action:action.into(),session:Some(session.into()),trace_id:None,include_spans:false}}
    fn begin(owner:u64,request:u64,session:&str)->Vec<u8> {serde_json::to_vec(&json!({"method":"transfer","request":{
        "owner":{"id":owner,"epoch":1},"request":request,"operation":"begin_request","trace":{"session_id":session,"gc_id":"gc"}}})).unwrap()}
    #[test]
    fn disabled_stop_and_late_dispatch_never_resurrect_capture() {
        let observer=Observer::new("mm".into(),1);
        assert!(observer.dispatch(&begin(1,1,"request")).is_none());assert!(observer.requests().is_empty());
        let started=observer.query(query("start","capture"),0,0).unwrap();
        assert_eq!(started["process"]["pid"],std::process::id());
        let live=observer.dispatch(&begin(1,1,"request")).unwrap();
        assert_eq!(observer.query(query("status","capture"),2,1).unwrap()["diagnostics"]["active_internal_operations"],3);
        let stop=observer.query(query("stop","capture"),2,1).unwrap();
        assert_eq!(stop["diagnostics"]["last_profile_incomplete_spans"],4);
        assert!(observer.query(query("start","capture"),0,0).is_err());
        assert!(observer.query(query("start","next"),0,0).is_err());
        drop(live);
        assert!(observer.dispatch(&begin(1,2,"late")).is_none());
        assert_eq!(observer.query(query("status","capture"),0,0).unwrap()["diagnostics"]["active_spans"],0);
        assert!(observer.query(query("start","next"),1,0).is_err());
        observer.query(query("start","next"),0,0).unwrap();
        assert!(observer.requests().is_empty());
    }
    #[test]
    fn request_isolation_bounds_and_real_monotonic_spans() {
        let observer=Observer::new("mm".into(),1);observer.query(query("start","capture"),0,0).unwrap();
        for i in 0..MAX_TRACES+1 {drop(observer.dispatch(&begin(1,i as u64,&format!("s{i}"))));}
        let status=observer.query(query("status","capture"),0,0).unwrap();assert_eq!(status["diagnostics"]["dropped_links"],1);
        let mut q=query("traces","capture");q.trace_id=Some("s0:gc".into());
        let trace=observer.query(q,0,0).unwrap();let span=&trace["trace"]["spans"][0];
        assert_eq!(span["span_key"]["session_id"],"s0");assert_eq!(span["closed"],true);
        assert!(span["events"][1]["ts"].as_f64().unwrap()>=span["events"][0]["ts"].as_f64().unwrap());
        observer.state.lock().count=MAX_SPANS;
        assert!(observer.dispatch(&begin(1,0,"s0")).is_none());
        assert_eq!(observer.query(query("status","capture"),0,0).unwrap()["diagnostics"]["dropped_request_spans"],1);
        {let mut state=observer.state.lock();state.count=0;state.bytes=MAX_TRACE_BYTES;}
        drop(observer.dispatch(&begin(1,0,"s0")));
        let status=observer.query(query("status","capture"),0,0).unwrap();
        assert_eq!(status["diagnostics"]["dropped_request_spans"],2);
        assert_eq!(status["diagnostics"]["active_spans"],0);
        let mut q=query("traces","capture");q.trace_id=Some("s0:gc".into());
        assert_eq!(observer.query(q,0,0).unwrap()["trace"]["dropped_spans"],2);
    }
    #[test]
    fn rpc_fingerprint_identifies_same_arguments_without_recording_payloads() {
        let observer=Observer::new("mm".into(),1);
        observer.query(query("start","capture"),0,0).unwrap();
        drop(observer.dispatch(&begin(1,1,"s")));
        let first=br#"{"method":"tmp","request":{"owner":{"id":1,"epoch":1},"request":1,"operation":"retire_operations","operations":[7]}}"#;
        let reordered=br#"{"request":{"operations":[7],"operation":"retire_operations","request":1,"owner":{"epoch":1,"id":1}},"method":"tmp"}"#;
        let different=br#"{"method":"tmp","request":{"owner":{"id":1,"epoch":1},"request":1,"operation":"retire_operations","operations":[8]}}"#;
        for frame in [first.as_slice(),reordered.as_slice(),different.as_slice()] {drop(observer.dispatch(frame));}
        let mut q=query("traces","capture");q.trace_id=Some("s:gc".into());
        let trace=observer.query(q,0,0).unwrap();let spans=trace["trace"]["spans"].as_array().unwrap();
        let digest=|index:usize|spans[index]["events"][0]["attrs"]["rpc_fingerprint"].as_str().unwrap();
        assert_eq!(digest(1).len(),32);
        assert_eq!(digest(1),digest(2));
        assert_ne!(digest(1),digest(3));
        assert!(spans[1]["events"][0]["attrs"].get("request").is_none());
    }
    #[test]
    fn repeated_status_polls_do_not_exhaust_request_trace() {
        let observer=Observer::new("mm".into(),1);
        observer.query(query("start","capture"),0,0).unwrap();
        drop(observer.dispatch(&begin(1,1,"s")));
        let poll=serde_json::to_vec(&json!({"method":"transfer","request":{
            "owner":{"id":1,"epoch":1},"request":1,"operation":"poll_request"}})).unwrap();
        for _ in 0..MAX_SPANS+1 {assert!(observer.dispatch(&poll).is_none());}
        let status=observer.query(query("status","capture"),0,0).unwrap();
        assert_eq!(status["diagnostics"]["excluded_poll_request_spans"],MAX_SPANS+1);
        assert_eq!(status["diagnostics"]["dropped_request_spans"],0);
        let mut q=query("traces","capture");q.trace_id=Some("s:gc".into());
        assert_eq!(observer.query(q,0,0).unwrap()["trace"]["spans"].as_array().unwrap().len(),1);
    }
    #[test]
    fn retired_sessions_evict_fifo_instead_of_exhausting_observer() {
        let observer=Observer::new("mm".into(),1);
        for index in 0..MAX_SESSIONS+3 {
            let session=format!("cap-{index}");
            observer.query(query("start",&session),0,0).unwrap();
            observer.query(query("stop",&session),0,0).unwrap();
        }
        assert!(observer.query(query("start",&format!("cap-{}",MAX_SESSIONS+2)),0,0).is_err());
        observer.query(query("start","cap-0"),0,0).unwrap();
        observer.query(query("stop","cap-0"),0,0).unwrap();
    }
}
