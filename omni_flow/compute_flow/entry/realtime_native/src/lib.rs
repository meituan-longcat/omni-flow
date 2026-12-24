//! Shared native WebSocket/session owner. Business implementations describe
//! actions; graph admission, cancellation and drain remain with GraphClient.
pub mod compute;
pub mod policy;
pub mod playback_ledger;
pub mod turns;
pub mod input_stream;
use futures_util::{stream::FuturesUnordered, StreamExt};
use omni_flow_control::roles::{
    graph_call::{OriginFuture, ResultBinding},
    realtime::SessionRegistry,
    realtime_queue::{OrderedQueue, Runner, Work},
};
use omni_flow_control::{
    execution::invocation::CancellationToken,
    extensions::{GraphClient, GraphRequest},
    protocol::{RequestKey, ResultEnvelope},
    transport::http::{Exchange, Handler, HttpRequest, WebSocket},
    Error, Result,
};
use serde_json::{json, Value};
pub type BusinessFuture<'a, T> =
    std::pin::Pin<Box<dyn std::future::Future<Output = Result<T>> + Send + 'a>>;

pub(crate) fn entry_err(error: omni_flow_compute_entry::Error) -> Error {
    match error {
        omni_flow_compute_entry::Error::Protocol(message) => Error::Protocol(message),
        omni_flow_compute_entry::Error::Runtime(message) => Error::Runtime(message),
    }
}
use std::{collections::HashMap, sync::Arc, time::Duration};
use tokio_tungstenite::tungstenite::Message;

#[derive(Clone)]
pub struct GraphTurn {
    pub graph: String,
    pub gc_id: String,
    pub inputs: omni_flow_control::runtime::models::Fields,
    pub metadata: omni_flow_control::runtime::models::Fields,
    pub timeout: Option<Duration>,
    pub cancel_pre_call: bool,
}
/// Versioned owned media boundary between deployment preprocessing and Entry.
/// PCM is mono S16LE/16kHz; JPEGs are already temporally selected. Keeping owned
/// bytes avoids a base64/JSON round trip within the same native composition.
pub enum PreparedInputV1 {
    SpeechStarted {probability:f64},
    Segment {audio:Vec<u8>,images:Vec<Vec<u8>>,probability:f64},
    Prefill {audio:Vec<u8>,images:Vec<Vec<u8>>},
}
pub enum Action {
    Emit(Value),
    EmitQueue {
        lane: String,
        frame: Value,
    },
    DiscardPending(String),
    Submit(GraphTurn),
    SubmitTo {
        lane: String,
        turn: GraphTurn,
    },
    Cancel(Option<String>),
    Reset(Option<String>),
    CancelLane {
        lane: String,
        reason: Option<String>,
    },
    WaitLane(String),
    NotifyDrained {
        lane: String,
        frame: Value,
    },
    Close,
}
/// Factory and business state are linked Rust implementations. An external
/// cdylib must adapt the versioned native service ABI, never pass this trait.
pub trait BusinessFactory: Send + Sync + 'static {
    fn execution_contract(&self)->omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::UNVERIFIED
    }
    fn create(&self, session: &str, request: &HttpRequest) -> Result<Arc<dyn Business>>;
    fn lanes(&self) -> Vec<String> {
        vec![]
    }
    fn detach_timeout(&self) -> Option<Duration> {
        None
    }
    fn duplicate(&self, _session: &str) -> Option<Value> {
        None
    }
}
/// Methods may run concurrently for input and graph output. Implementations
/// own only business state, and must not hold state locks across native IO.
/// Synchronous decisions must be bounded; model/VAD computation uses explicit
/// compute services rather than blocking the transport runtime.
pub trait Business: Send + Sync + 'static {
    fn opened(&self) -> BusinessFuture<'_, Vec<Action>> {
        Box::pin(async { Ok(vec![]) })
    }
    fn message(&self, value: Value) -> BusinessFuture<'_, Vec<Action>>;
    fn prepared(&self, _input:PreparedInputV1) -> BusinessFuture<'_,Vec<Action>> {
        Box::pin(async {Err(Error::Protocol("prepared media is not supported by this business".into()))})
    }

    /// Read-only graph-policy admission hint for an upstream media adapter.
    /// Entry rechecks at submission; the adapter owns no duplicate prefill gate.
    fn prefill_ready(&self, _audio_ms:i64, _video_frames:i64) -> Result<bool> { Ok(false) }
    fn input_error(&self, error: &Error) -> Value {
        json!({"type":"error","error":{"message":error.to_string()}})
    }
    /// Resolve sequence/history only when this queued turn starts, after the
    /// previous graph's real completion. Never freeze mutable state at enqueue.
    fn prepare(&self, turn: GraphTurn) -> BusinessFuture<'_, GraphTurn> {
        Box::pin(async move { Ok(turn) })
    }
    fn started(&self, _turn: &GraphTurn) -> Result<Vec<Value>> {
        Ok(vec![])
    }
    fn output(&self, value: ResultEnvelope) -> OriginFuture<Vec<Value>>;
    fn finished(
        &self,
        _gc_id: String,
        result: Result<()>,
        _cancelled: bool,
    ) -> OriginFuture<Vec<Value>> {
        Box::pin(async move { result.map(|_| vec![]) })
    }
    /// Optional business lifetime, used by connection-owned streaming graphs.
    fn stopped(&self) -> BusinessFuture<'_, ()> { Box::pin(std::future::pending()) }
    fn graph_drained(&self) {}
    fn reset(&self) -> Result<Vec<Value>> {
        Ok(vec![])
    }
    fn cancelling(&self, _reset: bool) -> Result<()> {
        Ok(())
    }
    fn cancelled(&self) -> Result<Vec<Value>> {
        Ok(vec![])
    }
    fn close_reason(&self) -> Option<&str> {
        None
    }
    fn closed(&self) -> OriginFuture<()> {
        Box::pin(async { Ok(()) })
    }
    /// Final frames are emitted only after physical session release.
    fn closed_frames(&self) -> Result<Vec<Value>> { Ok(vec![]) }
    fn failed(&self, error: &Error) -> Vec<Value> {
        vec![json!({"type":"error","message":error.to_string(),"reset_required":true})]
    }
    fn rejected(&self) -> Value {
        json!({"type":"error","error":{"code":"queue_full","message":"realtime graph queue is full"}})
    }
}
#[derive(Clone, Copy)]
pub enum Admission {
    Wait,
    Reject,
}
#[derive(Clone)]
pub struct Options {
    pub admission: Admission,
    pub max_message_bytes: usize,
    pub max_pending_graphs: usize,
    pub heartbeat_s: Option<f64>,
}
impl Options {
    pub fn validate(&self) -> Result<()> {
        if self.max_message_bytes == 0
            || self.max_pending_graphs == 0
            || self.heartbeat_s.is_some_and(|v| !v.is_finite() || v <= 0.)
        {
            return Err(Error::Protocol("invalid realtime transport bounds".into()));
        }
        Ok(())
    }
}
async fn guarded<T>(
    future: impl std::future::Future<Output = Result<T>>,
    message: &'static str,
) -> Result<T> {
    omni_native_runtime::task::catch_unwind(future)
        .await
        .unwrap_or_else(|_| Err(Error::Runtime(message.into())))
}
fn io(error: std::io::Error) -> Error {
    Error::RpcConnection(error.to_string())
}
async fn emit(socket: &WebSocket, value: Value, cancel: Option<&CancellationToken>) -> Result<()> {
    let message = Message::Text(
        serde_json::to_string(&value)
            .map_err(|e| Error::Protocol(e.to_string()))?
            .into(),
    );
    let send = socket.send(message);
    tokio::pin!(send);
    if let Some(cancel) = cancel {
        // Bytes accepted by the transport have their own physical write owner.
        tokio::select! {biased;_=cancel.when_cancelled()=>Err(Error::Settled),result=&mut send=>result.map_err(io)}
    } else {
        send.await.map_err(io)
    }
}
struct Consumer {
    business: Arc<dyn Business>,
    socket: Arc<WebSocket>,
}
impl ResultBinding for Consumer {
    fn result(&self, envelope: ResultEnvelope, cancel: CancellationToken) -> OriginFuture<bool> {
        let business = self.business.clone();
        let socket = self.socket.clone();
        Box::pin(async move {
            // Do not drop a business Future during cancellation: native IO and
            // any explicit business cleanup remain part of the original fence.
            let frames = business.output(envelope).await?;
            for frame in frames {
                emit(&socket, frame, Some(&cancel)).await?;
            }
            Ok(true)
        })
    }
    fn cancelled(&self) -> OriginFuture<()> {
        Box::pin(async { Ok(()) })
    }
}
struct GraphRunner {
    session: String,
    graphs: HashMap<String, Arc<dyn GraphClient>>,
    business: Arc<dyn Business>,
    socket: Arc<WebSocket>,
}
impl Runner<GraphTurn> for GraphRunner {
    fn run(&self, work: Work<GraphTurn>, cancel: CancellationToken) -> OriginFuture<()> {
        let graph = self.graphs.get(&work.payload.graph).cloned();
        let session = self.session.clone();
        let business = self.business.clone();
        let socket = self.socket.clone();
        Box::pin(async move {
            let gc_id = work.payload.gc_id.clone();
            let result = async {
                let graph =
                    graph.ok_or_else(|| Error::Protocol("undeclared realtime graph".into()))?;
                let turn = business.prepare(work.payload).await?;
                if cancel.is_cancelled() {
                    return Err(Error::Settled);
                }
                for frame in business.started(&turn)? {
                    emit(&socket, frame, Some(&cancel)).await?;
                }
                let token = tokio_util::sync::CancellationToken::new();
                let target = token.clone();
                let _subscription = cancel.subscribe(Arc::new(move || target.cancel()));
                graph
                    .call(
                        GraphRequest {
                            request: RequestKey::new(session, &turn.gc_id)?,
                            inputs: turn.inputs,
                            metadata: turn.metadata,
                            cancel_pre_call: turn.cancel_pre_call,
                            timeout: turn.timeout,
                            cancellation: token,
                        },
                        Arc::new(Consumer {
                            business: business.clone(),
                            socket: socket.clone(),
                        }),
                    )
                    .await
            }
            .await;
            // Preparation and transport failures join the same business fence.
            let frames = business
                .finished(gc_id, result, cancel.is_cancelled())
                .await?;
            if !cancel.is_cancelled() {
                for frame in frames {
                    emit(&socket, frame, Some(&cancel)).await?;
                }
            }
            business.graph_drained();
            // Successful completion of the business hook explicitly handles
            // the graph outcome. Its errors still fail the ordered queue.
            Ok(())
        })
    }
    fn failed(
        &self,
        _work: Work<GraphTurn>,
        error: Error,
        cancel: CancellationToken,
    ) -> OriginFuture<()> {
        let frames = self.business.failed(&error);
        let socket = self.socket.clone();
        Box::pin(async move {
            for frame in frames {
                emit(&socket, frame, Some(&cancel)).await?;
            }
            Err(error)
        })
    }
}
/// Ordinary input may be rejected at the declared graph queue bound; control
/// messages are never queued behind an awaiting admission. This explicit
/// contract must be selected by callers, not silently replace wait admission.
pub fn handler(
    factory: Arc<dyn BusinessFactory>,
    graphs: HashMap<String, Arc<dyn GraphClient>>,
    options: Options,
) -> Result<Handler> {
    factory.execution_contract().require_native_framework("Entry realtime factory",false).map_err(Error::Protocol)?;
    let graphs = graphs.into_iter().map(|(name, graph)| {
        omni_flow_control::extensions::native_graph_client(graph).map(|graph| (name, graph))
    }).collect::<Result<HashMap<_, _>>>()?;
    options.validate()?;
    let mut declared = std::collections::HashSet::new();
    if factory
        .lanes()
        .iter()
        .any(|lane| lane.is_empty() || !declared.insert(lane.clone()))
    {
        return Err(Error::Protocol("duplicate realtime lane".into()));
    }
    let sessions = SessionRegistry::default();
    Ok(Arc::new(move |request, exchange| {
        let factory = factory.clone();
        let graphs = graphs.clone();
        let options = options.clone();
        let sessions = sessions.clone();
        Box::pin(async move {
            factory.execution_contract().require_native_framework("Entry realtime execution",false).map_err(std::io::Error::other)?;
            for graph in graphs.values() {graph.execution_contract().require_native_framework("Entry realtime graph execution",true).map_err(std::io::Error::other)?;}
            let result=serve(factory, graphs, options, sessions, request, exchange).await;
            // A terminal handler failure must remain visible without enabling
            // per-RPC tracing, which changes timing and can drown out the error.
            if let Err(error)=&result {eprintln!("[detail.realtime.error] {error}");}
            result.map_err(std::io::Error::other)
        })
    }))
}
pub fn http_implementation(
    factory: Arc<dyn BusinessFactory>,
    graphs: HashMap<String, Arc<dyn GraphClient>>,
    options: Options,
) -> Result<omni_flow_control::extensions::HttpImplementation> {
    let effects=factory.execution_contract();
    Ok(omni_flow_control::extensions::HttpImplementation::new(handler(factory,graphs,options)?,effects))
}
async fn cancel_active(
    session: &str,
    graphs: &HashMap<String, Arc<dyn GraphClient>>,
    queue: &Arc<OrderedQueue<GraphTurn>>,
    reason: Option<&str>,
) -> Result<()> {
    if let (Some(reason), Some(work)) = (reason, queue.snapshot().3) {
        let graph = graphs
            .get(&work.payload.graph)
            .ok_or_else(|| Error::Protocol("undeclared realtime graph".into()))?;
        graph
            .cancel(omni_flow_control::roles::cancel_coordinator::CancelSpec {
                release_session: false,
                session_id: session.into(),
                gc_id: Some(work.payload.gc_id),
                cancel_id: omni_flow_compute_entry::http_request::identifier().map_err(entry_err)?,
                reason: reason.into(),
                timeout_s: 30.,
                wait: false,
            })
            .await?
            .checked_targets()?;
    }
    Ok(())
}
async fn reset_lanes(
    session: &str,
    graphs: &HashMap<String, Arc<dyn GraphClient>>,
    lanes: &HashMap<String, Arc<OrderedQueue<GraphTurn>>>,
    reason: Option<&str>,
    sequence: bool,
) -> Result<()> {
    let mut result = Ok(());
    for (lane, queue) in lanes {
        let submitted = cancel_active(session, graphs, queue, reason).await;
        // A failed distributed receipt must not bypass local physical drain.
        let drained = queue.reset(sequence, true).await;
        if submitted.is_err() || drained.is_err() {
            eprintln!("[detail.realtime.cancel] {}", json!({"session":session,"lane":lane,
                "submission_error":submitted.as_ref().err().map(ToString::to_string),
                "drain_error":drained.as_ref().err().map(ToString::to_string)}));
        }
        let next = submitted.and(drained.map(|_| ()));
        if result.is_ok() {
            result = next;
        }
    }
    result
}
async fn serve(
    factory: Arc<dyn BusinessFactory>,
    graphs: HashMap<String, Arc<dyn GraphClient>>,
    options: Options,
    sessions: SessionRegistry,
    request: HttpRequest,
    exchange: Arc<Exchange>,
) -> Result<()> {
    let query = request.uri.split_once('?').map(|(_, v)| v).unwrap_or("");
    let session = url::form_urlencoded::parse(query.as_bytes())
        .find(|(key, _)| key == "session_id")
        .map(|(_, v)| v.into_owned())
        .unwrap_or_default();
    let session = omni_flow_control::roles::realtime::session_id(&session)?;
    let attachment_id = omni_flow_compute_entry::http_request::identifier().map_err(entry_err)?;
    let attachment = if let Some(timeout) = factory.detach_timeout() {
        sessions
            .claim_after_detach(
                session.clone(),
                attachment_id,
                timeout,
                CancellationToken::default(),
            )
            .await?
    } else {
        sessions.claim(session.clone(), attachment_id)?
    };
    let Some(attachment) = attachment else {
        if let Some(value) = factory.duplicate(&session) {
            let socket = exchange
                .websocket(options.max_message_bytes, options.heartbeat_s)
                .await
                .map_err(io)?;
            emit(&socket, value, None).await?;
            let closed = socket.send(Message::Close(None)).await.map_err(io);
            socket.cancelled.cancel();
            return closed;
        }
        exchange
            .start(
                409,
                vec![("content-type".into(), "application/json".into())],
            )
            .map_err(io)?;
        exchange
            .write(hyper::body::Bytes::from_static(
                b"{\"error\":\"session already attached\"}",
            ))
            .await
            .map_err(io)?;
        exchange.finish().await.map_err(io)?;
        return Ok(());
    };
    let business = factory.create(&session, &request)?;
    let socket = match exchange
        .websocket(options.max_message_bytes, options.heartbeat_s)
        .await
    {
        Ok(socket) => socket,
        Err(error) => {
            guarded(
                async { business.closed().await },
                "realtime close hook panicked",
            )
            .await?;
            return Err(io(error));
        }
    };
    let queue = OrderedQueue::new(
        options.max_pending_graphs,
        Arc::new(GraphRunner {
            session: session.clone(),
            graphs: graphs.clone(),
            business: business.clone(),
            socket: socket.clone(),
        }),
    )?;
    let mut lanes = HashMap::from([(String::new(), queue.clone())]);
    for lane in factory.lanes() {
        if lane.is_empty() || lanes.contains_key(&lane) {
            return Err(Error::Protocol("duplicate realtime lane".into()));
        }
        lanes.insert(
            lane,
            OrderedQueue::new(
                options.max_pending_graphs,
                Arc::new(GraphRunner {
                    session: session.clone(),
                    graphs: graphs.clone(),
                    business: business.clone(),
                    socket: socket.clone(),
                }),
            )?,
        );
    }
    let mut notifications: FuturesUnordered<OriginFuture<Value>> = FuturesUnordered::new();
    let started = std::time::Instant::now();
    let mut exit_reason = "handler_error";
    let body=guarded(async {
        let mut actions=business.opened().await?;
        loop {
            for action in actions {
                let lane=match &action {Action::SubmitTo{lane,..}=>lane.as_str(),_=>""};
                let queue=lanes.get(lane).ok_or_else(||Error::Protocol("undeclared realtime lane".into()))?;
                match action {
                    Action::Emit(value)=>emit(&socket,value,None).await?,
                    Action::EmitQueue{lane,mut frame}=>{
                        let queue=lanes.get(&lane).ok_or_else(||Error::Protocol("undeclared realtime lane".into()))?;
                        frame["queued_turns"]=json!(queue.snapshot().2);
                        emit(&socket,frame,None).await?;
                    },
                    Action::DiscardPending(lane)=>{
                        lanes.get(&lane).ok_or_else(||Error::Protocol("undeclared realtime lane".into()))?.reset(false,false).await?;
                    },
                    Action::Submit(turn) | Action::SubmitTo {lane:_,turn}=>{
                        let admitted = match options.admission {
                            Admission::Wait => queue.submit(turn).await.map(Some),
                            Admission::Reject => queue.try_submit(turn),
                        };
                        match admitted {
                            Ok(Some(_)) => {},
                            Ok(None) => emit(&socket,business.rejected(),None).await?,
                            Err(error) => {
                                // A failed graph queue is recoverable through
                                // reset. Keep the socket available for control
                                // events; do not close it on the next frame.
                                emit(&socket,business.input_error(&error),None).await?;
                                break;
                            },
                        }
                    },
                    Action::Cancel(reason)=>{business.cancelling(false)?;
                        reset_lanes(&session,&graphs,&lanes,reason.as_deref(),false).await?;
                        for frame in business.cancelled()? {emit(&socket,frame,None).await?;}},
                    Action::Reset(reason)=>{business.cancelling(true)?;
                        reset_lanes(&session,&graphs,&lanes,reason.as_deref(),true).await?;
                        for frame in business.reset()? {emit(&socket,frame,None).await?;}},
                    Action::CancelLane{lane,reason}=>{
                        let queue=lanes.get(&lane).ok_or_else(||Error::Protocol("undeclared realtime lane".into()))?;
                        let submitted=cancel_active(&session,&graphs,queue,reason.as_deref()).await;
                        let drained=queue.reset(false,true).await;
                        submitted.and(drained.map(|_|()))?;
                    },
                    Action::WaitLane(lane)=>{
                        let queue=lanes.get(&lane).ok_or_else(||Error::Protocol("undeclared realtime lane".into()))?;
                        // Dropping this observer does not drop the queue's work.
                        // Disconnect proceeds to the original cancel/drain fence.
                        tokio::select! {biased; _=socket.cancelled.cancelled()=>{exit_reason="transport_cancelled";return Ok(())}, result=queue.drain()=>result?}
                    },
                    Action::NotifyDrained{lane,frame}=>{
                        if notifications.len()>=options.max_pending_graphs {emit(&socket,business.rejected(),None).await?;continue;}
                        let queue=lanes.get(&lane).ok_or_else(||Error::Protocol("undeclared realtime lane".into()))?.clone();
                        notifications.push(Box::pin(async move {queue.drain().await?;Ok(frame)}));
                    },
                    Action::Close=>{exit_reason="business_close";return Ok(())},
                }
            }
            let message=loop {
                tokio::select! {
                    biased;
                    message=socket.receive()=>break message,
                    stopped=business.stopped()=>{stopped?;exit_reason="business_stopped";return Ok(());},
                    Some(notification)=notifications.next(),if !notifications.is_empty()=>{
                        match notification {Ok(frame)=>emit(&socket,frame,None).await?,Err(error)=>emit(&socket,business.input_error(&error),None).await?,}
                    }
                }
            };
            let Some(message)=message else {exit_reason="transport_closed";return Ok(());};
            match message {
                Message::Text(text)=>{
                    let parsed=match serde_json::from_str(&text) {Ok(value)=>business.message(value).await,Err(error)=>Err(Error::Protocol(error.to_string()))};
                    actions=match parsed {Ok(value)=>value,Err(error)=>vec![Action::Emit(business.input_error(&error))]};
                },
                Message::Close(_)=>{exit_reason="peer_close";return Ok(())},
                Message::Ping(_)|Message::Pong(_)=>{actions=vec![];},
                _=>{actions=vec![Action::Emit(json!({"type":"error","error":{"message":"expected JSON text frame"}}))];},
            }
        }
    }, "realtime business input panicked").await;
    // One summary per connection, including successful exits. Log before
    // cleanup so a pending physical fence cannot hide the initiating reason.
    eprintln!("[detail.realtime.exit] {}", json!({"pid":std::process::id(),"session":session,
        "connection":format!("{:p}",Arc::as_ptr(&socket)),
        "elapsed_ms":started.elapsed().as_millis(),"reason":exit_reason,
        "transport_cancelled":socket.cancelled.is_cancelled(),
        "error":body.as_ref().err().map(ToString::to_string)}));
    let closing = guarded(
        async {
            match business.cancelling(false) {
                Ok(()) => {
                    reset_lanes(&session, &graphs, &lanes, business.close_reason(), false).await
                }
                Err(error) => Err(error),
            }
        },
        "realtime cancellation hook panicked",
    )
    .await;
    // Every exit joins the same owners, even when explicit cancel submission
    // fails. A cancellation receipt never substitutes for physical drain.
    let mut drained = Ok(());
    for queue in lanes.values() {
        let result = queue.close().await;
        if drained.is_ok() {
            drained = result;
        }
    }
    // Notification observers cannot outlive the queues they observe.
    while notifications.next().await.is_some() {}
    // Closing the transport ends the session even between graph activations.
    // Reuse distributed cancellation so ACK includes the original MM fences.
    let released = if let Some(reason) = business.close_reason() {
        let mut result = Ok(());
        for graph in graphs.values() {
            let close = graph
                .cancel(omni_flow_control::roles::cancel_coordinator::CancelSpec {
                    release_session: true,
                    session_id: session.clone(),
                    gc_id: None,
                    cancel_id: omni_flow_compute_entry::http_request::identifier().map_err(entry_err)?,
                    reason: reason.into(),
                    timeout_s: 30.,
                    wait: true,
                })
                .await
                .and_then(|receipt| receipt.checked_drained_targets().map(|_| ()));
            if result.is_ok() {
                result = close;
            }
        }
        result
    } else {
        Ok(())
    };
    // Business state and the attachment share the graph's physical fence.
    // An uncertain cancel/release must not invite a new connection to reuse
    // the same session or destroy business buffers still in use by its graph.
    let cleaned = if closing.is_ok() && drained.is_ok() && released.is_ok() {
        guarded(
            async { business.closed().await },
            "realtime close hook panicked",
        )
        .await
    } else {
        Ok(())
    };
    if closing.is_err() || drained.is_err() || released.is_err() || cleaned.is_err() {
        eprintln!("[detail.realtime.cleanup] {}", json!({"pid":std::process::id(),"session":session,
            "connection":format!("{:p}",Arc::as_ptr(&socket)),
            "closing_error":closing.as_ref().err().map(ToString::to_string),
            "drain_error":drained.as_ref().err().map(ToString::to_string),
            "release_error":released.as_ref().err().map(ToString::to_string),
            "business_error":cleaned.as_ref().err().map(ToString::to_string)}));
    }
    if closing.is_ok() && drained.is_ok() && released.is_ok() && cleaned.is_ok() {
        for frame in business.closed_frames()? { emit(&socket, frame, None).await?; }
    }
    if !socket.cancelled.is_cancelled() {
        let _ = socket.send(Message::Close(None)).await;
    }
    socket.cancelled.cancel();
    if closing.is_ok() && drained.is_ok() && released.is_ok() && cleaned.is_ok() {
        drop(attachment);
    } else {
        // Retain the existing owners on unknown physical completion. There is
        // no second session/resource authority; process restart retires these
        // quarantined owners, just as for an uncertain native IO frontier.
        std::mem::forget(attachment);
        std::mem::forget(business);
    }
    body.and(closing).and(drained).and(released).and(cleaned)
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::{SinkExt, StreamExt};
    use std::sync::atomic::{AtomicBool, Ordering};
    #[derive(Default)]
    struct Probe {
        started: tokio::sync::Notify,
        closing: tokio::sync::Notify,
        release: tokio::sync::Notify,
        closed: AtomicBool,
        drained: AtomicBool,
        fail_release: AtomicBool,
    }
    struct Protocol(Arc<Probe>);
    impl BusinessFactory for Protocol {
        fn execution_contract(&self)->omni_flow_control::extensions::ExecutionContract {omni_flow_control::extensions::ExecutionContract::NATIVE}
        fn create(&self, _: &str, _: &HttpRequest) -> Result<Arc<dyn Business>> {
            Ok(Arc::new(Self(self.0.clone())))
        }
    }
    impl Business for Protocol {
        fn close_reason(&self) -> Option<&str> {
            self.0.fail_release.load(Ordering::Acquire).then_some("websocket_closed")
        }
        fn opened(&self) -> BusinessFuture<'_, Vec<Action>> {
            Box::pin(async { Ok(vec![Action::Emit(json!({"type":"created"}))]) })
        }
        fn message(&self, value: Value) -> BusinessFuture<'_, Vec<Action>> {
            Box::pin(async move {
                Ok(match value["type"].as_str() {
                    Some("go") => vec![Action::Submit(GraphTurn {
                        graph: "run".into(),
                        gc_id: omni_flow_compute_entry::http_request::identifier().map_err(entry_err)?,
                        inputs: Default::default(),
                        metadata: Default::default(),
                        timeout: None,
                        cancel_pre_call: false,
                    })],
                    Some("cancel") => vec![
                        Action::Cancel(None),
                        Action::Emit(json!({"type":"cancelled"})),
                    ],
                    Some("close") => vec![Action::Close],
                    Some("panic") => panic!("injected business input panic"),
                    _ => return Err(Error::Protocol("unknown business event".into())),
                })
            })
        }
        fn output(&self, _: ResultEnvelope) -> OriginFuture<Vec<Value>> {
            Box::pin(async { Ok(vec![]) })
        }
        fn closed(&self) -> OriginFuture<()> {
            let probe = self.0.clone();
            Box::pin(async move {
                probe.closed.store(true, Ordering::Release);
                Ok(())
            })
        }
    }
    impl GraphClient for Probe {
        fn execution_contract(&self)->omni_flow_control::extensions::ExecutionContract {omni_flow_control::extensions::ExecutionContract::NATIVE}
        fn call(&self, request: GraphRequest, _: Arc<dyn ResultBinding>) -> OriginFuture<()> {
            // Notifications are shared via the graph wrapper below.
            Box::pin(async move {
                request.cancellation.cancelled().await;
                Err(Error::Settled)
            })
        }
        fn cancel(
            &self,
            _: omni_flow_control::roles::cancel_coordinator::CancelSpec,
        ) -> OriginFuture<omni_flow_control::roles::cancellation::CancelReceipt> {
            Box::pin(async { Err(Error::Protocol("unused explicit cancel".into())) })
        }
    }
    struct Graph(Arc<Probe>);
    impl GraphClient for Graph {
        fn execution_contract(&self)->omni_flow_control::extensions::ExecutionContract {omni_flow_control::extensions::ExecutionContract::NATIVE}
        fn call(&self, request: GraphRequest, _: Arc<dyn ResultBinding>) -> OriginFuture<()> {
            let probe = self.0.clone();
            Box::pin(async move {
                probe.started.notify_one();
                request.cancellation.cancelled().await;
                probe.closing.notify_one();
                probe.release.notified().await;
                probe.drained.store(true, Ordering::Release);
                Err(Error::Settled)
            })
        }
        fn cancel(
            &self,
            spec: omni_flow_control::roles::cancel_coordinator::CancelSpec,
        ) -> OriginFuture<omni_flow_control::roles::cancellation::CancelReceipt> {
            self.0.cancel(spec)
        }
    }
    #[tokio::test]
    async fn saturated_queue_keeps_cancel_live_and_waits_physical_drain() {
        tokio::time::timeout(Duration::from_secs(10), async {
            let probe = Arc::new(Probe::default());
            let route = handler(
                Arc::new(Protocol(probe.clone())),
                HashMap::from([(
                    "run".into(),
                    Arc::new(Graph(probe.clone())) as Arc<dyn GraphClient>,
                )]),
                Options {
                    admission: Admission::Reject,
                    max_message_bytes: 4096,
                    max_pending_graphs: 1,
                    heartbeat_s: None,
                },
            )
            .unwrap();
            let server = omni_flow_control::transport::http::HttpServer::start(
                "127.0.0.1",
                0,
                HashMap::from([(("GET".into(), "/realtime".into()), route)]),
                4096,
            )
            .unwrap();
            let url = format!("ws://{}/realtime?session_id=s", server.address);
            let (mut socket, _) = tokio_tungstenite::connect_async(&url).await.unwrap();
            assert!(socket
                .next()
                .await
                .unwrap()
                .unwrap()
                .into_text()
                .unwrap()
                .contains("created"));
            assert!(tokio_tungstenite::connect_async(&url).await.is_err());
            socket
                .send(Message::Text(r#"{"type":"go"}"#.into()))
                .await
                .unwrap();
            probe.started.notified().await;
            socket
                .send(Message::Text(r#"{"type":"go"}"#.into()))
                .await
                .unwrap();
            socket
                .send(Message::Text(r#"{"type":"go"}"#.into()))
                .await
                .unwrap();
            assert!(socket
                .next()
                .await
                .unwrap()
                .unwrap()
                .into_text()
                .unwrap()
                .contains("queue_full"));
            socket
                .send(Message::Text(r#"{"type":"cancel"}"#.into()))
                .await
                .unwrap();
            probe.closing.notified().await;
            assert!(!probe.drained.load(Ordering::Acquire));
            assert!(
                tokio::time::timeout(Duration::from_millis(20), socket.next())
                    .await
                    .is_err()
            );
            probe.release.notify_one();
            assert!(socket
                .next()
                .await
                .unwrap()
                .unwrap()
                .into_text()
                .unwrap()
                .contains("cancelled"));
            assert!(probe.drained.load(Ordering::Acquire));
            socket
                .send(Message::Text(r#"{"type":"close"}"#.into()))
                .await
                .unwrap();
            let _ = socket.next().await;
            server.stop();
            server.drained().await;
            assert!(probe.closed.load(Ordering::Acquire));
        })
        .await
        .unwrap();
    }
    #[tokio::test]
    async fn panicking_business_input_still_drains_active_graph() {
        tokio::time::timeout(Duration::from_secs(10), async {
            let probe = Arc::new(Probe::default());
            let route = handler(
                Arc::new(Protocol(probe.clone())),
                HashMap::from([(
                    "run".into(),
                    Arc::new(Graph(probe.clone())) as Arc<dyn GraphClient>,
                )]),
                Options {
                    admission: Admission::Reject,
                    max_message_bytes: 4096,
                    max_pending_graphs: 1,
                    heartbeat_s: None,
                },
            )
            .unwrap();
            let server = omni_flow_control::transport::http::HttpServer::start(
                "127.0.0.1",
                0,
                HashMap::from([(("GET".into(), "/realtime".into()), route)]),
                4096,
            )
            .unwrap();
            let (mut socket, _) = tokio_tungstenite::connect_async(format!(
                "ws://{}/realtime?session_id=panic",
                server.address
            ))
            .await
            .unwrap();
            socket.next().await.unwrap().unwrap();
            socket
                .send(Message::Text(r#"{"type":"go"}"#.into()))
                .await
                .unwrap();
            probe.started.notified().await;
            socket
                .send(Message::Text(r#"{"type":"panic"}"#.into()))
                .await
                .unwrap();
            probe.closing.notified().await;
            assert!(!probe.closed.load(Ordering::Acquire));
            assert!(!probe.drained.load(Ordering::Acquire));
            probe.release.notify_one();
            let _ = socket.next().await;
            server.stop();
            server.drained().await;
            assert!(probe.drained.load(Ordering::Acquire));
            assert!(probe.closed.load(Ordering::Acquire));
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn uncertain_session_release_keeps_attachment_and_business_state() {
        tokio::time::timeout(Duration::from_secs(10), async {
            let probe = Arc::new(Probe::default());
            probe.fail_release.store(true, Ordering::Release);
            let route = handler(
                Arc::new(Protocol(probe.clone())),
                HashMap::from([("run".into(), probe.clone() as Arc<dyn GraphClient>)]),
                Options { admission: Admission::Reject, max_message_bytes: 4096,
                    max_pending_graphs: 1, heartbeat_s: None },
            ).unwrap();
            let server = omni_flow_control::transport::http::HttpServer::start(
                "127.0.0.1", 0,
                HashMap::from([(("GET".into(), "/realtime".into()), route)]), 4096,
            ).unwrap();
            let url = format!("ws://{}/realtime?session_id=uncertain", server.address);
            let (mut socket, _) = tokio_tungstenite::connect_async(&url).await.unwrap();
            socket.next().await.unwrap().unwrap();
            socket.send(Message::Text(r#"{"type":"close"}"#.into())).await.unwrap();
            let _ = socket.next().await;
            assert!(!probe.closed.load(Ordering::Acquire));
            assert!(tokio_tungstenite::connect_async(&url).await.is_err());
            server.stop();
            server.drained().await;
        }).await.unwrap();
    }
}
