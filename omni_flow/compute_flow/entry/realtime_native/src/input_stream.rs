//! A sequence of requests over one graph call. Transport, ACK, cancellation and
//! session release remain with the shared realtime/GraphClient owners.
use super::{Action, Admission, Business, BusinessFactory, BusinessFuture, GraphTurn, Options};
use omni_flow_control::{
    execution::{invocation::ForwardInvocation, registry::{AsyncEmit, ForwardFuture}, Forward},
    extensions::{Implementation, Registry, Transform},
    protocol::{RequestKey, ResultEnvelope, ResultKind},
    roles::graph_call::OriginFuture,
    runtime::models::{ActivationPayload, Fields},
    transport::http::HttpRequest,
    Error, Result,
};
use omni_flow_data_flow_v2::sdk::{graph_output, output::{self, OutputBridge}};
use serde_json::{json, Value};
use std::{collections::HashMap, sync::{Arc, Mutex}};
use tokio::sync::mpsc;

fn invalid(e: impl ToString) -> Error { Error::Protocol(e.to_string()) }
type Streams = Arc<Mutex<HashMap<RequestKey, Arc<Session>>>>;
struct State {
    sequence: u64,
    inflight: bool,
    graceful: bool,
    sender: Option<mpsc::Sender<Fields>>,
}
struct Session {
    request: RequestKey,
    graph: String,
    session_hold: bool,
    initial_inputs: Fields,
    streams: Streams,
    normalize: Arc<dyn Transform>,
    output: Option<OutputBridge>,
    state: Mutex<State>,
    receiver: Mutex<Option<mpsc::Receiver<Fields>>>,
    stopped: tokio_util::sync::CancellationToken,
}
impl Session {
    fn frame(&self, kind: &str) -> Value {
        json!({"type":kind,"session_id":self.request.session_id(),"gc_id":self.request.gc_id()})
    }
}
struct Factory {
    graph: String,
    session_hold: bool,
    initial_inputs: Fields,
    streams: Streams,
    normalize: Arc<dyn Transform>,
    output: Option<OutputBridge>,
}
impl BusinessFactory for Factory {
    fn execution_contract(&self)->omni_flow_control::extensions::ExecutionContract {
        self.normalize.execution_contract().union(self.output.as_ref().map(OutputBridge::execution_contract)
            .unwrap_or(omni_flow_control::extensions::ExecutionContract::NATIVE))
    }
    fn create(&self, session: &str, _: &HttpRequest) -> Result<Arc<dyn Business>> {
        let request = RequestKey::new(session, omni_flow_compute_entry::http_request::identifier().map_err(crate::entry_err)?)?;
        // One business turn at a time; graph emission ACK remains the downstream
        // backpressure boundary. No unbounded socket-to-graph queue is created.
        let (sender, receiver) = mpsc::channel(1);
        let business = Arc::new(Session {
            request: request.clone(), graph: self.graph.clone(), session_hold:self.session_hold, initial_inputs:self.initial_inputs.clone(), streams: self.streams.clone(),
            normalize: self.normalize.clone(), output: self.output.clone(),
            state: Mutex::new(State {sequence:0, inflight:false, graceful:false, sender:Some(sender)}),
            receiver: Mutex::new(Some(receiver)),
            stopped: tokio_util::sync::CancellationToken::new(),
        });
        self.streams.lock().unwrap().insert(request, business.clone());
        Ok(business)
    }
}
impl Business for Session {
    fn opened(&self) -> BusinessFuture<'_, Vec<Action>> {
        Box::pin(async move {
            let mut inputs = self.initial_inputs.clone();
            inputs.insert("connection_id".into(), json!(self.request.gc_id()));
            Ok(vec![Action::Emit(self.frame("session.created")), Action::Submit(GraphTurn {
            graph:self.graph.clone(), gc_id:self.request.gc_id().into(),
            inputs,
            metadata:json!({"session_hold":self.session_hold}).as_object().unwrap().clone(), timeout:None, cancel_pre_call:false,
        })]) })
    }
    fn message(&self, event: Value) -> BusinessFuture<'_, Vec<Action>> {
        Box::pin(async move {
            let result = async {
            if event["type"] == "session.close" {
                let mut state = self.state.lock().unwrap();
                if state.inflight { return Err(invalid("session.close requires the current response to finish")); }
                state.graceful = true;
                state.sender.take();
                // Closing the input stream lets the original graph naturally
                // drain before the shared owner releases its held parameters.
                return Ok(vec![Action::WaitLane(String::new()), Action::Close]);
            }
            if event["type"] != "request" { return Err(invalid("expected request or session.close")); }
            let sequence = event["sequence"].as_u64().ok_or_else(|| invalid("request sequence must increase by one"))?;
            let body = event["request"].as_object().ok_or_else(|| invalid("request must be an object"))?;
            if body.get("session_id").is_some_and(|v| v.as_str() != Some(self.request.session_id())) {
                return Err(invalid("request session differs from the connection owner"));
            }
            let normalize = self.normalize.clone();
            let body = Value::Object(body.clone());
            let mut body = omni_native_runtime::task::submit_cpu(move || normalize.transform(body))
                .map_err(invalid)?.await.ok_or_else(|| invalid("request normalization stopped"))??;
            body.get_mut("input_extra_infos").and_then(Value::as_object_mut)
                .ok_or_else(|| invalid("request transform must supply input_extra_infos"))?
                .insert("realtime_sequence".into(), json!(sequence));
            let fields = graph_output::fields(json!({"input_request":body}).as_object().unwrap().clone()).map_err(invalid)?;
            let sender = {
                let mut state = self.state.lock().unwrap();
                if state.inflight { return Err(invalid("wait for response.done before sending another request")); }
                if state.sequence.checked_add(1) != Some(sequence) { return Err(invalid("request sequence must increase by one")); }
                let sender = state.sender.clone().ok_or_else(|| invalid("realtime source is closed"))?;
                state.sequence = sequence;
                state.inflight = true;
                sender
            };
            sender.send(fields).await.map_err(|_| invalid("realtime source stopped"))?;
            Ok(vec![])
            }.await;
            Ok(match result {Ok(actions)=>actions, Err(error)=>vec![Action::Emit(json!({"type":"error","message":error.to_string(),"fatal":true})),Action::Close]})
        })
    }
    fn output(&self, envelope: ResultEnvelope) -> OriginFuture<Vec<Value>> {
        let session = self.streams.lock().unwrap().get(&self.request).cloned();
        Box::pin(async move {
            let session = session.ok_or_else(|| invalid("realtime source is detached"))?;
            if envelope.request != session.request { return Err(invalid("realtime graph owner mismatch")); }
            if envelope.kind == ResultKind::Error || envelope.success == Some(false) {
                return Err(Error::Runtime(envelope.error.unwrap_or_else(|| "realtime graph failed".into())));
            }
            let fields = Arc::unwrap_or_clone(envelope.data);
            let values = if let Some(output) = &session.output {
                output.for_request(envelope.request.gc_id(),Some(envelope.request.session_id())).materialize(fields).await.map_err(invalid)?
            } else {
                let plan = output::plan(fields, "cpu").map_err(invalid)?;
                if !plan.reads.is_empty() {return Err(invalid("native MM output service required"));}
                output::finish(plan.fields)
            };
            let mut values = values.as_object().cloned().ok_or_else(|| invalid("invalid graph output"))?;
            let mut state = session.state.lock().unwrap();
            if state.graceful { return Ok(vec![]); }
            values.remove("response_deltas");
            let done = values.remove("turn_done");
            let mut frames = vec![];
            if !values.is_empty() {
                let mut frame = session.frame("response.delta");
                frame["sequence"] = json!(state.sequence);
                frame["data"] = json!(values);
                frames.push(frame);
            }
            if let Some(mut done) = done {
                while let Value::Array(items) = done { done = items.last().cloned().ok_or_else(|| invalid("empty response completion"))?; }
                if done.as_u64() != Some(state.sequence) || !state.inflight { return Err(invalid("response completion sequence mismatch")); }
                state.inflight = false;
                let mut frame = session.frame("response.done");
                frame["sequence"] = json!(state.sequence);
                frames.push(frame);
            }
            Ok(frames)
        })
    }
    fn finished(&self, _: String, result: Result<()>, cancelled: bool) -> OriginFuture<Vec<Value>> {
        self.state.lock().unwrap().sender.take();
        Box::pin(async move { Ok(match result {
            Err(error) if !cancelled => vec![json!({"type":"error","message":error.to_string(),"fatal":true})],
            _=>vec![],
        }) })
    }
    fn stopped(&self) -> BusinessFuture<'_, ()> {
        Box::pin(async move {self.stopped.cancelled().await; Ok(())})
    }
    fn graph_drained(&self) { self.stopped.cancel(); }
    fn cancelling(&self, _: bool) -> Result<()> { self.state.lock().unwrap().sender.take(); Ok(()) }
    fn close_reason(&self) -> Option<&str> { Some("realtime_socket_closed") }
    fn closed(&self) -> OriginFuture<()> {
        self.streams.lock().unwrap().remove(&self.request);
        Box::pin(async { Ok(()) })
    }
    fn closed_frames(&self) -> Result<Vec<Value>> {
        Ok(if self.state.lock().unwrap().graceful {vec![self.frame("session.closed")]} else {vec![]})
    }
}
struct Receive(Streams);
impl Forward for Receive {
    fn execution_contract(&self) -> omni_native_runtime::service_abi::ExecutionContract {
        omni_native_runtime::service_abi::ExecutionContract::NATIVE
    }
    fn nonblocking_start(&self) -> bool { true }
    fn start(&self, _: ActivationPayload, invocation: &ForwardInvocation,
        _: &mut (dyn FnMut(Fields) -> Result<()> + Send), emit: AsyncEmit) -> Result<ForwardFuture> {
        let session = self.0.lock().unwrap().get(&invocation.request).cloned()
            .ok_or_else(|| invalid("realtime connection graph owner mismatch"))?;
        let mut receiver = session.receiver.lock().unwrap().take().ok_or_else(|| invalid("realtime source already running"))?;
        let cancel = invocation.cancellation.clone();
        Ok(Box::pin(async move {
            loop {
                let fields = tokio::select! {biased; _=cancel.when_cancelled()=>return Err(Error::Settled), fields=receiver.recv()=>fields};
                let Some(fields) = fields else { return Ok(()); };
                emit(fields).await?;
            }
        }))
    }
}
pub fn register(registry: &Registry) -> Result<()> {
    let streams = Streams::default();
    let inputs = streams.clone();
    registry.register("entry.realtime_stream.receive", Arc::new(move |_| Ok(Implementation::Forward(Arc::new(Receive(inputs.clone()))))))?;
    registry.register_with_context("entry.realtime_stream.http", Arc::new(move |config, context| {
        if let Some(output) = &context.output {
            output.require_native_framework("Entry realtime stream output", false).map_err(invalid)?;
        }
        let graph = config["graph"].as_str().ok_or_else(|| invalid("stream requires graph"))?.to_owned();
        if !context.graphs.contains_key(&graph) {return Err(invalid("stream graph is not bound"));}
        let session_hold = config.get("session_hold").map(|v| v.as_bool().ok_or_else(|| invalid("session_hold must be boolean"))).transpose()?.unwrap_or(true);
        let initial_inputs = config.get("initial_inputs").map(|v| v.as_object().cloned().ok_or_else(|| invalid("initial_inputs must be an object"))).transpose()?.unwrap_or_default();
        let request = &config["request_transform"];
        let normalize = super::policy::transform(request["implementation"].as_str().ok_or_else(|| invalid("stream requires request transform"))?, request["config"].clone())?;
        Ok(Implementation::Http(super::http_implementation(Arc::new(Factory {graph, session_hold, initial_inputs, streams:streams.clone(), normalize, output:context.output}), context.graphs,
            Options {admission:Admission::Reject, max_message_bytes:16*1024*1024, max_pending_graphs:1, heartbeat_s:Some(20.)})?))
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use omni_flow_control::execution::invocation::CancellationToken;
    struct Normalize;
    impl Transform for Normalize {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

        fn transform(&self, mut body: Value) -> Result<Value> {
            body["input_extra_infos"] = json!({}); Ok(body)
        }
    }
    fn session() -> Arc<Session> {
        let streams = Streams::default();
        let request = RequestKey::new("session", "graph").unwrap();
        let (sender, receiver) = mpsc::channel(1);
        let session = Arc::new(Session {
            request:request.clone(), graph:"chat".into(), session_hold:true, initial_inputs:json!({"input_request":{"sampling_params":{"skip_special_tokens":false}}}).as_object().unwrap().clone(), streams:streams.clone(), normalize:Arc::new(Normalize), output:None,
            state:Mutex::new(State {sequence:0,inflight:false,graceful:false,sender:Some(sender)}),
            receiver:Mutex::new(Some(receiver)),stopped:Default::default(),
        });
        streams.lock().unwrap().insert(request, session.clone());
        session
    }
    fn completion(session: &Session, sequence: u64) -> ResultEnvelope {
        ResultEnvelope {request:session.request.clone(),result_id:"result".into(),sequence:omni_flow_control::protocol::Index::from(0u64),kind:ResultKind::Wait,
            data:Arc::new(json!({"turn_done":[sequence],"step":[[273]],"output_text":["text"]}).as_object().unwrap().clone()),
            success:Some(true),terminal_status:None,error:None}
    }
    #[tokio::test]
    async fn two_turns_share_one_graph_and_finish_after_input_close() {
        let session = session();
        let actions = session.opened().await.unwrap();
        assert_eq!(actions.len(), 2);
        let Action::Submit(turn) = &actions[1] else { panic!("missing graph") };
        assert_eq!(turn.gc_id, "graph");
        assert_eq!(turn.inputs["input_request"]["sampling_params"]["skip_special_tokens"],false);
        assert_eq!(turn.metadata["session_hold"], true);
        let mut receiver = session.receiver.lock().unwrap().take().unwrap();
        for sequence in 1..=2 {
            assert!(session.message(json!({"type":"request","sequence":sequence,"request":{"step":sequence}})).await.unwrap().is_empty());
            let frame = receiver.recv().await.unwrap();
            let projected = output::finish(output::plan(frame,"cpu").unwrap().fields);
            assert_eq!(projected["input_request"]["input_extra_infos"]["realtime_sequence"],sequence);
            let frames = session.output(completion(&session,sequence)).await.unwrap();
            assert_eq!(frames.len(),2);
            assert_eq!(frames[1]["type"],"response.done");
            assert_eq!(frames[1]["gc_id"],"graph");
        }
        let close = session.message(json!({"type":"session.close"})).await.unwrap();
        assert!(matches!(close.as_slice(),[Action::WaitLane(_),Action::Close]));
        assert!(receiver.recv().await.is_none());
        assert_eq!(session.closed_frames().unwrap()[0]["type"],"session.closed");
        // Only the physical owner's close hook removes the live source.
        assert!(session.streams.lock().unwrap().contains_key(&session.request));
        session.closed().await.unwrap();
        assert!(session.streams.lock().unwrap().is_empty());
    }
    #[tokio::test]
    async fn invalid_or_overlapping_request_is_fatal_without_reusing_sequence() {
        for event in [json!({"type":"request","sequence":true,"request":{}}),
            json!({"type":"request","sequence":2,"request":{}}),
            json!({"type":"request","sequence":1,"request":{"session_id":"other"}})] {
            let session = session();
            let actions = session.message(event).await.unwrap();
            assert!(matches!(&actions[0],Action::Emit(v) if v["fatal"]==true));
            assert!(matches!(actions[1],Action::Close));
            assert_eq!(session.state.lock().unwrap().sequence,0);
            session.closed().await.unwrap();
        }
        let session = session();
        session.message(json!({"type":"request","sequence":1,"request":{}})).await.unwrap();
        let actions = session.message(json!({"type":"request","sequence":2,"request":{}})).await.unwrap();
        assert!(matches!(&actions[0],Action::Emit(v) if v["message"].as_str().unwrap().contains("response.done")));
        assert!(session.output(completion(&session,2)).await.is_err());
        session.closed().await.unwrap();
    }
    #[tokio::test]
    async fn source_close_waits_for_the_original_emit_ack() {
        let session = session();
        let cancel = CancellationToken::default();
        let invocation = ForwardInvocation {request:session.request.clone(),node_key:"entry.receive".into(),activation_id:"a".into(),
            group_id:"g".into(),user_meta:Fields::new(),config:Fields::new(),activation_count_fields:vec![],
            passthrough_fields:vec![],base_path:Default::default(),cancellation:cancel.clone()};
        let (sent, receiving) = tokio::sync::oneshot::channel();
        let signal = Arc::new(Mutex::new(Some(sent)));
        let ack = Arc::new(tokio::sync::Notify::new());
        let output_ack = ack.clone();
        let emit: AsyncEmit = Arc::new(move |_| {
            let signal = signal.clone(); let ack = output_ack.clone();
            Box::pin(async move {signal.lock().unwrap().take().unwrap().send(()).unwrap();ack.notified().await;Ok(())})
        });
        let receive = Receive(session.streams.clone());
        let body = receive.start(ActivationPayload::Mapping(Fields::new()),&invocation,&mut |_| Ok(()),emit).unwrap();
        let running = tokio::spawn(body);
        session.message(json!({"type":"request","sequence":1,"request":{}})).await.unwrap();
        receiving.await.unwrap();
        session.cancelling(false).unwrap();
        tokio::task::yield_now().await;
        assert!(!running.is_finished());
        ack.notify_one();
        assert_eq!(running.await.unwrap(),Ok(()));
        session.closed().await.unwrap();
    }
}
