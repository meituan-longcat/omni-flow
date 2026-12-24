//! Native graph streaming over the retained service ABI. Each ABI call remains
//! unary; this explicit protocol adds per-frame graph ACK and physical join.
//! No Rust trait object or allocator-owned value crosses a cdylib boundary.
//!
//! Providers must return an operation handle before blocking preparation, retain
//! every accepted operation through Join, wake pending Next on Cancel, and keep
//! output resources until Ack or cancelled physical drain. Cancel is submission,
//! never a completion proof. Join is idempotent and includes business cleanup.
use super::{Context, Implementation, Registry};
use crate::execution::{
    invocation::ForwardInvocation,
    registry::{AsyncEmit, ForwardFuture},
    Forward,
};
use crate::runtime::models::{ActivationPayload, Fields};
use crate::{Error, Result};
use omni_native_runtime::service_abi::NativeService;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

pub use omni_native_runtime::graph_protocol::PROTOCOL;
pub type Command = omni_native_runtime::graph_protocol::Command<ActivationPayload, Invocation>;
pub type Envelope = omni_native_runtime::graph_protocol::Envelope<ActivationPayload, Invocation>;
pub type Response = omni_native_runtime::graph_protocol::Response<Fields>;
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Invocation {
    pub request: crate::protocol::RequestKey,
    pub node_key: String,
    pub activation_id: String,
    pub group_id: String,
    pub user_meta: Fields,
    pub config: Fields,
    pub base_path: crate::protocol::TokenPath,
}
#[derive(Clone)]
pub struct ServiceForward {
    service: Arc<NativeService>,
}
fn encode(body: Command) -> Result<Vec<u8>> {
    serde_json::to_vec(&Envelope {
        protocol: PROTOCOL.into(),
        body,
    })
    .map_err(|error| Error::Protocol(error.to_string()))
}
fn decode(value: Vec<u8>) -> Result<Response> {
    serde_json::from_slice(&value).map_err(|error| Error::Protocol(error.to_string()))
}
impl ServiceForward {
    /// Startup negotiation only. Called outside the GIL. No request may fall
    /// back to Python or a unary callback if streaming capabilities are absent.
    pub fn bind(service: Arc<NativeService>) -> Result<Self> {
        service.require_execution_domain().map_err(Error::Protocol)?;
        let response = service
            .call(&encode(Command::Describe)?)
            .blocking_wait()
            .ok_or_else(|| Error::Runtime("native forward negotiation stopped".into()))?
            .map_err(Error::Runtime)?;
        match decode(response)? {
            Response::Capabilities {
                protocol,
                graph_ack: true,
                cancel_wakes_next: true,
                physical_join: true,
                grouped_inputs: true,
                owned_open: true,
                explicit_frame_retirement: true,
            } if protocol == PROTOCOL => Ok(Self { service }),
            _ => Err(Error::Protocol(
                "native forward service lacks required streaming/ownership capabilities".into(),
            )),
        }
    }
    async fn call(&self, body: Command) -> Result<Response> {
        // Cancel is a control signal, not business work. It must reach the
        // provider even when all interface workers are occupied by computation.
        let cancellation = matches!(&body, Command::Cancel { .. });
        let bytes = encode(body)?;
        let pending = if cancellation { self.service.call(&bytes) }
            else { self.service.call_in_domain(&bytes) };
        match decode(
            pending.await
                .ok_or_else(|| Error::Runtime("native forward service stopped".into()))?
                .map_err(Error::Runtime)?,
        )? {
            Response::Rejected { error } => Err(Error::Runtime(error)),
            response => Ok(response),
        }
    }
    async fn cancel(&self, operation: &str) -> Result<()> {
        match self
            .call(Command::Cancel {
                operation: operation.into(),
            })
            .await?
        {
            Response::Accepted => Ok(()),
            _ => Err(Error::Protocol(
                "native forward cancel response mismatch".into(),
            )),
        }
    }
    async fn settle_frame(&self, command: Command) -> Result<()> {
        match self.call(command).await? {
            Response::Accepted => Ok(()),
            _ => Err(Error::Protocol(
                "native forward frame retirement response mismatch".into(),
            )),
        }
    }
    async fn frames(
        &self,
        operation: &str,
        emit: AsyncEmit,
        cancellation: &tokio_util::sync::CancellationToken,
    ) -> Result<()> {
        let mut sequence = 0u64;
        loop {
            if cancellation.is_cancelled() {
                return Err(Error::Settled);
            }
            match self
                .call(Command::Next {
                    operation: operation.into(),
                })
                .await?
            {
                Response::Frame {
                    sequence: actual,
                    fields,
                } => {
                    if actual != sequence {
                        return Err(Error::Protocol(
                            "native forward frame sequence mismatch".into(),
                        ));
                    }
                    if cancellation.is_cancelled() {
                        // Cancel can race a completed Next. No graph consumer
                        // has seen this frame, so return its exact ticket before
                        // Join instead of leaving the producer waiting for ACK.
                        self.settle_frame(Command::Discard {
                            operation: operation.into(),
                            sequence,
                        })
                        .await?;
                        return Err(Error::Settled);
                    }
                    // Both construction and polling of the emitter can panic.
                    // A failed emission is distinct from a successful graph ACK.
                    let emitted = crate::support::task::catch_result(
                        async { emit(fields).await },
                        "native graph emission panicked",
                    )
                    .await;
                    if let Err(error) = emitted {
                        if matches!(error, Error::Settled) && cancellation.is_cancelled() {
                            self.settle_frame(Command::Discard {
                                operation: operation.into(),
                                sequence,
                            })
                            .await?;
                            return Err(Error::Settled);
                        }
                        let failed = self
                            .settle_frame(Command::FrameFailed {
                                operation: operation.into(),
                                sequence,
                                error: error.to_string(),
                            })
                            .await;
                        return match failed {
                            Ok(()) => Err(error),
                            Err(failed) => Err(Error::Runtime(format!(
                                "{error}; frame retirement: {failed}"
                            ))),
                        };
                    }
                    // Success includes the graph's original delivery ACK. No
                    // read-ahead and no second output queue or payload owner.
                    match self
                        .call(Command::Ack {
                            operation: operation.into(),
                            sequence,
                        })
                        .await?
                    {
                        Response::Accepted => {}
                        _ => {
                            return Err(Error::Protocol(
                                "native forward ACK response mismatch".into(),
                            ))
                        }
                    }
                    sequence = sequence.checked_add(1).ok_or_else(|| {
                        Error::Protocol("native forward sequence overflow".into())
                    })?;
                }
                Response::End => return Ok(()),
                _ => {
                    return Err(Error::Protocol(
                        "native forward stream response mismatch".into(),
                    ))
                }
            }
        }
    }
    async fn run(
        &self,
        input: ActivationPayload,
        invocation: Invocation,
        emit: AsyncEmit,
        cancellation: tokio_util::sync::CancellationToken,
    ) -> Result<()> {
        // Never abandon accepted Open. Even a cancellation before its reply
        // must acquire the original handle and cancel/join that exact operation.
        let operation = match self.call(Command::Open { input, invocation }).await {
            Ok(Response::Opened { operation }) if !operation.is_empty() => operation,
            response => {
                // The peer may have accepted resources before its malformed or
                // failed reply. Keep its original owner/library quarantined.
                std::mem::forget(self.service.clone());
                return Err(match response {
                    Err(error) => error,
                    _ => Error::Protocol("native forward open response mismatch".into()),
                });
            }
        };
        let work = crate::support::task::catch_result(
            self.frames(&operation, emit, &cancellation),
            "native graph stream consumer panicked",
        );
        tokio::pin!(work);
        let mut errors = Vec::new();
        let mut cancelled = false;
        let result = tokio::select! {biased;
            _=cancellation.cancelled()=> {
                cancelled=true;
                if let Err(error)=self.cancel(&operation).await {errors.push(error.to_string());}
                // The provider cancellation wakes Next. Retain and join its
                // accepted ABI call (or a currently accepted graph emission).
                work.await
            }
            result=&mut work=>result,
        };
        if let Err(error) = result {
            if !(cancelled && matches!(error, Error::Settled)) {
                errors.push(error.to_string());
            }
            if !cancelled {
                if let Err(error) = self.cancel(&operation).await {
                    errors.push(error.to_string());
                }
            }
        }
        // Join is mandatory even after an End, failed ACK, or failed Cancel.
        let mut physically_joined = false;
        match self
            .call(Command::Join {
                operation: operation.clone(),
            })
            .await
        {
            Ok(Response::Joined { error: None }) => {
                physically_joined = true;
            }
            Ok(Response::Joined { error: Some(error) }) => {
                physically_joined = true;
                errors.push(error);
            }
            Ok(_) => {
                std::mem::forget(self.service.clone());
                errors.push("native forward physical join response mismatch".into());
            }
            Err(error) => {
                std::mem::forget(self.service.clone());
                errors.push(format!("native forward physical join unconfirmed: {error}"));
            }
        }
        if physically_joined {
            if let Err(error) = self
                .settle_frame(Command::Retire {
                    operation: operation.clone(),
                })
                .await
            {
                errors.push(format!("native forward handle retirement: {error}"));
            }
        }
        if errors.is_empty() && !cancelled {
            Ok(())
        } else if errors.is_empty() {
            Err(Error::Settled)
        } else {
            Err(Error::Runtime(errors.join("; ")))
        }
    }
}
impl Forward for ServiceForward {
    fn nonblocking_future(&self)->bool {true}
    fn execution_contract(&self)->omni_native_runtime::service_abi::ExecutionContract {self.service.execution_contract()}
    fn nonblocking_start(&self) -> bool {
        true
    }
    fn start(
        &self,
        input: ActivationPayload,
        invocation: &ForwardInvocation,
        _emit_sync: &mut (dyn FnMut(Fields) -> Result<()> + Send),
        emit: AsyncEmit,
    ) -> Result<ForwardFuture> {
        let cancellation = tokio_util::sync::CancellationToken::new();
        let signal = cancellation.clone();
        let subscription = invocation
            .cancellation
            .subscribe(Arc::new(move || signal.cancel()));
        let mut config = invocation.config.clone();
        if config.contains_key("_omni_activation_passthrough_fields") {
            return Err(Error::Protocol("node configuration replaces activation passthrough metadata".into()));
        }
        if !invocation.passthrough_fields.is_empty() {
            config.insert("_omni_activation_passthrough_fields".into(),
                serde_json::json!(invocation.passthrough_fields));
        }
        if !invocation.activation_count_fields.is_empty() {
            let previous = config.insert("_omni_activation_count_fields".into(),
                serde_json::json!(invocation.activation_count_fields));
            if previous.is_some() {
                return Err(Error::Protocol("node configuration replaces activation count metadata".into()));
            }
        }
        let descriptor = Invocation {
            request: invocation.request.clone(),
            node_key: invocation.node_key.clone(),
            activation_id: invocation.activation_id.clone(),
            group_id: invocation.group_id.clone(),
            user_meta: invocation.user_meta.clone(),
            config,
            base_path: invocation.base_path.clone(),
        };
        let service = self.clone();
        Ok(super::owned_call_in_domain(cancellation, move |token| {
            Box::pin(async move {
                let _subscription = subscription;
                service.run(input, descriptor, emit, token).await
            })
        }))
    }
}
/// Explicit business cancel hook, including state between forward activations.
/// This adapter understands no Compute-specific resources or model semantics.
#[derive(Clone)]
struct ServiceCancel { service:Arc<NativeService> }
impl ServiceCancel {
    fn encode(body:omni_native_runtime::lifecycle_protocol::cancellation::Command)->Result<Vec<u8>> {
        use omni_native_runtime::lifecycle_protocol::cancellation::{Envelope,PROTOCOL};
        serde_json::to_vec(&Envelope {protocol:PROTOCOL.into(),body}).map_err(|e|Error::Protocol(e.to_string()))
    }
    fn response(bytes:Vec<u8>)->Result<omni_native_runtime::lifecycle_protocol::cancellation::Response> {
        serde_json::from_slice(&bytes).map_err(|e|Error::Protocol(e.to_string()))
    }
    fn bind(service:Arc<NativeService>)->Result<Self> {
        use omni_native_runtime::lifecycle_protocol::cancellation::{Command,Response,PROTOCOL};
        let reply=service.call(&Self::encode(Command::Describe)?).blocking_wait()
            .ok_or_else(||Error::Runtime("native cancel negotiation stopped".into()))?.map_err(Error::Runtime)?;
        match Self::response(reply)? {
            Response::Capabilities {protocol,physical_join:true,idle_cleanup:true} if protocol==PROTOCOL=>Ok(Self {service}),
            _=>Err(Error::Protocol("native cancel service lacks physical join or idle cleanup".into())),
        }
    }
}
impl super::Cancel for ServiceCancel {
    fn execution_contract(&self)->omni_native_runtime::service_abi::ExecutionContract {self.service.execution_contract()}
    fn cancel_forward_before_cleanup(&self)->bool {true}
    fn cancel(&self,context:crate::roles::cancellation::InterfaceCancelContext,
        _cancellation:crate::execution::invocation::CancellationToken)->crate::roles::graph_call::OriginFuture<()> {
        let service=self.service.clone();
        Box::pin(async move {
            use omni_native_runtime::lifecycle_protocol::cancellation::{Command,Response};
            let context=serde_json::to_value(context).map_err(|e|Error::Protocol(e.to_string()))?;
            // Timeout/observer cancellation cannot drop accepted physical cleanup.
            let reply=service.call(&Self::encode(Command::Cancel {context})?).await
                .ok_or_else(||Error::Runtime("native cancel completion lost".into()))?.map_err(Error::Runtime)?;
            match Self::response(reply)? {
                Response::Completed=>Ok(()),
                Response::Rejected {error}=>Err(Error::Runtime(error)),
                _=>Err(Error::Protocol("native cancel completion response mismatch".into())),
            }
        })
    }
}
pub(super) fn register(registry: &Registry) -> Result<()> {
    registry.register_with_context("native_service.cancel",Arc::new(|config,context:Context| {
        if !config.is_null() {return Err(Error::Protocol("native cancel accepts no policy overrides".into()));}
        let service=context.forward.ok_or_else(||Error::Protocol("native cancel service is required".into()))?;
        Ok(Implementation::Cancel(Arc::new(ServiceCancel::bind(service)?)))
    }))?;
    registry.register_with_context(
        "native_service.forward",
        Arc::new(|config, context: Context| {
            if !config.is_null() {
                return Err(Error::Protocol(
                    "native service forward accepts no policy overrides".into(),
                ));
            }
            let service = context
                .forward
                .ok_or_else(|| Error::Protocol("native forward service is required".into()))?;
            Ok(Implementation::Forward(Arc::new(ServiceForward::bind(
                service,
            )?)))
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use omni_native_runtime::{
        promise::{promise, Promise, Resolver},
        service_abi::{ExportedService, Service, ServiceFuture},
    };
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Mutex,
    };
    fn wait<T: Send + 'static>(value: Promise<T>) -> T {
        let (send, receive) = std::sync::mpsc::channel();
        crate::support::task::Task::spawn(async move {
            let _ = send.send(value.await);
        });
        receive
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("native stream timeout")
            .expect("native stream completion lost")
    }
    #[test]
    fn native_cancel_preserves_context_and_waits_for_original_cleanup() {
        use omni_native_runtime::lifecycle_protocol::cancellation as c;
        struct CancelPeer {
            context:Arc<Mutex<Option<serde_json::Value>>>,
            entered:Mutex<Option<Resolver<()>>>,
            gate:Mutex<Option<Promise<()>>>,
            supported:bool,
        }
        impl Service for CancelPeer {
            fn call(&self,bytes:Vec<u8>)->ServiceFuture {
                let envelope:c::Envelope=serde_json::from_slice(&bytes).unwrap();
                assert_eq!(envelope.protocol,c::PROTOCOL);
                match envelope.body {
                    c::Command::Describe=>{
                        let supported=self.supported;
                        Box::pin(async move {serde_json::to_vec(&c::Response::Capabilities {
                            protocol:c::PROTOCOL.into(),physical_join:true,idle_cleanup:supported}).unwrap()})
                    }
                    c::Command::Cancel {context}=>{
                        *self.context.lock().unwrap()=Some(context);
                        self.entered.lock().unwrap().take().unwrap().resolve(());
                        let gate=self.gate.lock().unwrap().take().unwrap();
                        Box::pin(async move {gate.await.unwrap();serde_json::to_vec(&c::Response::Completed).unwrap()})
                    }
                }
            }
        }
        let captured=Arc::new(Mutex::new(None));
        let (entered,waiting)=promise();let (release,gate)=promise();
        let exported=ExportedService::new(Arc::new(CancelPeer {context:captured.clone(),
            entered:Mutex::new(Some(entered)),gate:Mutex::new(Some(gate)),supported:true}));
        let service=unsafe {NativeService::import(exported.table(),Arc::new(()))}.unwrap();
        let hook=ServiceCancel::bind(service).unwrap();
        let context=crate::roles::cancellation::InterfaceCancelContext {
            request:crate::protocol::RequestKey::new("session","graph").unwrap(),release_session:true,
            cancel_id:"disconnect".into(),reason:"client_closed".into(),role:"worker".into(),
            interface_name:"generate".into(),node_keys:vec!["node".into()],activation_ids:vec!["activation".into()],dp_indices:vec![2]};
        let expected=serde_json::to_value(&context).unwrap();
        let token=crate::execution::invocation::CancellationToken::default();
        let result=super::super::Cancel::cancel(&hook,context,token.clone());
        let (finished,completion)=promise();
        crate::support::task::Task::spawn(async move {finished.resolve(result.await);});
        wait(waiting);
        token.cancel(); // observing timeout must not abandon the original cleanup
        assert!(!completion.is_ready());
        assert_eq!(captured.lock().unwrap().as_ref(),Some(&expected));
        release.resolve(());wait(completion).unwrap();
        let unsupported=ExportedService::new(Arc::new(CancelPeer {context:captured,
            entered:Mutex::new(None),gate:Mutex::new(None),supported:false}));
        let service=unsafe {NativeService::import(unsupported.table(),Arc::new(()))}.unwrap();
        assert!(ServiceCancel::bind(service).is_err());
    }
    struct Peer {
        next: AtomicUsize,
        calls: Arc<Mutex<Vec<&'static str>>>,
        join: Mutex<Option<Promise<()>>>,
        joined: Mutex<Option<Resolver<()>>>,
    }
    impl Service for Peer {
        fn call(&self, bytes: Vec<u8>) -> ServiceFuture {
            let request: Envelope = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(request.protocol, PROTOCOL);
            let response = match request.body {
                Command::Describe => Response::Capabilities {
                    protocol: PROTOCOL.into(),
                    graph_ack: true,
                    cancel_wakes_next: true,
                    physical_join: true,
                    grouped_inputs: true,
                    owned_open: true,
                    explicit_frame_retirement: true,
                },
                Command::Open { input, invocation } => {
                    assert!(matches!(input, ActivationPayload::Grouped(_)));
                    assert_eq!(invocation.config["_omni_activation_count_fields"], serde_json::json!(["dynamic_count"]));
                    assert_eq!(invocation.config["_omni_activation_passthrough_fields"], serde_json::json!(["business_context"]));
                    self.calls.lock().unwrap().push("open");
                    Response::Opened {
                        operation: "original-operation".into(),
                    }
                }
                Command::Next { operation } => {
                    assert_eq!(operation, "original-operation");
                    self.calls.lock().unwrap().push("next");
                    if self.next.fetch_add(1, Ordering::SeqCst) == 0 {
                        Response::Frame {
                            sequence: 0,
                            fields: serde_json::json!({"score":0.75})
                                .as_object()
                                .unwrap()
                                .clone(),
                        }
                    } else {
                        Response::End
                    }
                }
                Command::Ack {
                    operation,
                    sequence,
                } => {
                    assert_eq!(operation, "original-operation");
                    assert_eq!(sequence, 0);
                    self.calls.lock().unwrap().push("ack");
                    Response::Accepted
                }
                Command::Discard {
                    operation,
                    sequence,
                } => {
                    assert_eq!(operation, "original-operation");
                    assert_eq!(sequence, 0);
                    self.calls.lock().unwrap().push("discard");
                    Response::Accepted
                }
                Command::FrameFailed {
                    operation,
                    sequence,
                    error,
                } => {
                    assert_eq!(operation, "original-operation");
                    assert_eq!(sequence, 0);
                    assert!(!error.is_empty());
                    self.calls.lock().unwrap().push("frame_failed");
                    Response::Accepted
                }
                Command::Cancel { operation } => {
                    assert_eq!(operation, "original-operation");
                    self.calls.lock().unwrap().push("cancel");
                    Response::Accepted
                }
                Command::Retire { .. } => Response::Accepted,
                Command::Join { operation } => {
                    assert_eq!(operation, "original-operation");
                    self.calls.lock().unwrap().push("join");
                    let gate = self.join.lock().unwrap().take().unwrap();
                    self.joined.lock().unwrap().take().unwrap().resolve(());
                    return Box::pin(async move {
                        gate.await;
                        serde_json::to_vec(&Response::Joined { error: None }).unwrap()
                    });
                }
            };
            Box::pin(async move { serde_json::to_vec(&response).unwrap() })
        }
    }
    struct ScopedPeer(Arc<Peer>);
    impl Service for ScopedPeer {
        fn call(&self, bytes: Vec<u8>) -> ServiceFuture {
            let envelope: Envelope = serde_json::from_slice(&bytes).unwrap();
            match envelope.body {
                Command::Describe | Command::Cancel { .. } => {
                    assert!(omni_native_runtime::execution_domain::ExecutionDomain::current().is_none());
                }
                _ => {
                    assert!(omni_native_runtime::execution_domain::ExecutionDomain::current().is_some(),
                        "detached forward owner lost its interface domain");
                    assert!(std::thread::current().name().unwrap().starts_with("control-flow-stream-domain-"));
                }
            }
            self.0.call(bytes)
        }
    }
    #[test]
    fn graph_ack_and_physical_join_boundaries_survive_consumer_failure_and_panic() {
        for mode in 0..3 {
            let calls = Arc::new(Mutex::new(Vec::new()));
            let (release, join) = promise();
            let (joined, joining) = promise();
            let peer = Arc::new(Peer {
                next: AtomicUsize::new(0),
                calls: calls.clone(),
                join: Mutex::new(Some(join)),
                joined: Mutex::new(Some(joined)),
            });
            let exported = ExportedService::new(Arc::new(ScopedPeer(peer)));
            let pool = Arc::new(crate::support::worker::WorkerPool::new(2, "stream-domain").unwrap());
            let domain = omni_native_runtime::execution_domain::ExecutionDomain::new(move |job|
                pool.submit(job).map_err(|error|error.to_string())).with_nonblocking_poll(true);
            let native = unsafe { NativeService::import(exported.table(), Arc::new(())) }.unwrap();
            let service = ServiceForward::bind(native).unwrap();
            let (graph_ack, waiting) = promise();
            let waiting = Arc::new(Mutex::new(Some(waiting)));
            let (emitted, emitting) = promise();
            let emitted = Arc::new(Mutex::new(Some(emitted)));
            let emit: AsyncEmit = Arc::new(move |fields| {
                assert_eq!(fields["score"], serde_json::json!(0.75));
                let waiting = waiting.lock().unwrap().take().unwrap();
                emitted.lock().unwrap().take().unwrap().resolve(());
                Box::pin(async move {
                    waiting.await;
                    match mode {
                        0 => Ok(()),
                        1 => Err(Error::Runtime("consumer failure".into())),
                        _ => panic!("consumer panic"),
                    }
                })
            });
            let invocation = ForwardInvocation {
                request: crate::protocol::RequestKey::new("s", "g").unwrap(),
                node_key: "worker.run".into(),
                activation_id: "a".into(),
                group_id: "group".into(),
                user_meta: Fields::new(),
                config: Fields::new(),
                activation_count_fields: vec!["dynamic_count".into()],passthrough_fields: vec!["business_context".into()],
                base_path: vec![],
                cancellation: Default::default(),
            };
            let mut forged=invocation.clone();
            forged.config.insert("_omni_activation_passthrough_fields".into(),serde_json::json!(["unknown"]));
            assert!(service.start(ActivationPayload::Grouped(Default::default()),
                &forged,&mut |_|Ok(()),emit.clone()).is_err());
            let future = {
                let _scope = omni_native_runtime::execution_domain::ExecutionDomain::enter(Some(domain));
                service.start(
                    ActivationPayload::Grouped(Default::default()),
                    &invocation,
                    &mut |_| Ok(()),
                    emit,
                )
                .unwrap()
            };
            let (finished, done) = promise();
            crate::support::task::Task::spawn(async move {
                finished.resolve(future.await);
            });
            wait(emitting);
            assert_eq!(*calls.lock().unwrap(), vec!["open", "next"]);
            graph_ack.resolve(());
            wait(joining);
            assert!(
                !done.is_ready(),
                "Join submission cannot finish the invocation"
            );
            let expected = if mode == 0 {
                vec!["open", "next", "ack", "next", "join"]
            } else {
                vec!["open", "next", "frame_failed", "cancel", "join"]
            };
            assert_eq!(*calls.lock().unwrap(), expected);
            release.resolve(());
            assert_eq!(wait(done).is_ok(), mode == 0);
        }
    }
}

#[cfg(test)]
mod cancel_tests {
    use super::*;
    use omni_native_runtime::{
        promise::{promise, Promise, Resolver},
        service_abi::{ExportedService, Service, ServiceFuture},
    };
    use std::sync::Mutex;
    struct Race {
        next: Mutex<Option<Promise<()>>>,
        wake_next: Mutex<Option<Resolver<()>>>,
        entered: Mutex<Option<Resolver<()>>>,
        joined: Mutex<Option<Resolver<()>>>,
        calls: Arc<Mutex<Vec<&'static str>>>,
    }
    impl Service for Race {
        fn call(&self, bytes: Vec<u8>) -> ServiceFuture {
            let command: Envelope = serde_json::from_slice(&bytes).unwrap();
            let reply = match command.body {
                Command::Describe => Response::Capabilities {
                    protocol: PROTOCOL.into(),
                    graph_ack: true,
                    cancel_wakes_next: true,
                    physical_join: true,
                    grouped_inputs: true,
                    owned_open: true,
                    explicit_frame_retirement: true,
                },
                Command::Open { .. } => Response::Opened {
                    operation: "race".into(),
                },
                Command::Next { operation } => {
                    assert_eq!(operation, "race");
                    self.calls.lock().unwrap().push("next");
                    let next = self.next.lock().unwrap().take().unwrap();
                    self.entered.lock().unwrap().take().unwrap().resolve(());
                    return Box::pin(async move {
                        next.await;
                        // The read had physically completed before cancellation
                        // arrived, so it returns the original frame, not End.
                        serde_json::to_vec(&Response::Frame {
                            sequence: 0,
                            fields: Fields::new(),
                        })
                        .unwrap()
                    });
                }
                Command::Cancel { operation } => {
                    assert_eq!(operation, "race");
                    self.calls.lock().unwrap().push("cancel");
                    if let Some(wake) = self.wake_next.lock().unwrap().take() {
                        wake.resolve(());
                    }
                    Response::Accepted
                }
                Command::Discard {
                    operation,
                    sequence,
                } => {
                    assert_eq!((operation.as_str(), sequence), ("race", 0));
                    self.calls.lock().unwrap().push("discard");
                    Response::Accepted
                }
                Command::Retire { .. } => Response::Accepted,
                Command::Join { operation } => {
                    assert_eq!(operation, "race");
                    assert_eq!(
                        *self.calls.lock().unwrap(),
                        vec!["next", "cancel", "discard"]
                    );
                    self.calls.lock().unwrap().push("join");
                    self.joined.lock().unwrap().take().unwrap().resolve(());
                    Response::Joined { error: None }
                }
                _ => panic!("unsubmitted cancelled frame must not be ACKed or emitted"),
            };
            Box::pin(async move { serde_json::to_vec(&reply).unwrap() })
        }
    }
    fn wait<T: Send + 'static>(promise: Promise<T>) -> T {
        let (send, recv) = std::sync::mpsc::channel();
        crate::support::task::Task::spawn(async move {
            let _ = send.send(promise.await);
        });
        recv.recv_timeout(std::time::Duration::from_secs(5))
            .unwrap()
            .unwrap()
    }
    #[test]
    fn cancellation_and_observer_drop_return_unsubmitted_frames_before_join() {
        for abandon in [false, true] {
            let (wake_next, next) = promise();
            let (entered, ready) = promise();
            let (joined, retired) = promise();
            let calls = Arc::new(Mutex::new(Vec::new()));
            let peer = Arc::new(Race {
                next: Mutex::new(Some(next)),
                wake_next: Mutex::new(Some(wake_next)),
                entered: Mutex::new(Some(entered)),
                joined: Mutex::new(Some(joined)),
                calls: calls.clone(),
            });
            let exported = ExportedService::new(peer);
            let service = ServiceForward::bind(
                unsafe { NativeService::import(exported.table(), Arc::new(())) }.unwrap(),
            )
            .unwrap();
            let invocation = ForwardInvocation {
                request: crate::protocol::RequestKey::new("s", "g").unwrap(),
                node_key: "n".into(),
                activation_id: "a".into(),
                group_id: "group".into(),
                user_meta: Fields::new(),
                config: Fields::new(),
                activation_count_fields: vec![],passthrough_fields: vec![],
                base_path: vec![],
                cancellation: Default::default(),
            };
            let future = service
                .start(
                    ActivationPayload::Mapping(Fields::new()),
                    &invocation,
                    &mut |_| Ok(()),
                    Arc::new(|_| panic!("cancelled frame entered graph")),
                )
                .unwrap();
            wait(ready);
            if abandon {
                drop(future);
            } else {
                invocation.cancellation.cancel();
                let (done, result) = promise();
                crate::support::task::Task::spawn(async move {
                    done.resolve(future.await);
                });
                assert!(wait(result).is_err());
            }
            wait(retired);
            assert_eq!(
                *calls.lock().unwrap(),
                vec!["next", "cancel", "discard", "join"]
            );
        }
    }

    #[test]
    fn cancellation_during_emit_settled_discards_frame_without_quarantine() {
        let (wake_next, next) = promise();
        let (entered, ready) = promise();
        let (joined, retired) = promise();
        let (emit_started, emitting) = promise();
        let (wake_emit, emit_gate) = promise();
        let calls = Arc::new(Mutex::new(Vec::new()));
        let peer = Arc::new(Race {
            next: Mutex::new(Some(next)),
            wake_next: Mutex::new(None),
            entered: Mutex::new(Some(entered)),
            joined: Mutex::new(Some(joined)),
            calls: calls.clone(),
        });
        let exported = ExportedService::new(peer);
        let service = ServiceForward::bind(
            unsafe { NativeService::import(exported.table(), Arc::new(())) }.unwrap(),
        )
        .unwrap();
        let invocation = ForwardInvocation {
            request: crate::protocol::RequestKey::new("s", "g").unwrap(),
            node_key: "n".into(),
            activation_id: "a".into(),
            group_id: "group".into(),
            user_meta: Fields::new(),
            config: Fields::new(),
            activation_count_fields: vec![],
            passthrough_fields: vec![],
            base_path: vec![],
            cancellation: Default::default(),
        };
        let emit_started = Mutex::new(Some(emit_started));
        let emit_gate = Mutex::new(Some(emit_gate));
        let future = service
            .start(
                ActivationPayload::Mapping(Fields::new()),
                &invocation,
                &mut |_| Ok(()),
                Arc::new(move |_| {
                    emit_started.lock().unwrap().take().unwrap().resolve(());
                    let gate = emit_gate.lock().unwrap().take().unwrap();
                    Box::pin(async move {
                        gate.await;
                        Err(Error::Settled)
                    })
                }),
            )
            .unwrap();
        let (done, result) = promise();
        crate::support::task::Task::spawn(async move {
            done.resolve(future.await);
        });
        wait(ready);
        wake_next.resolve(());
        wait(emitting);
        invocation.cancellation.cancel();
        wake_emit.resolve(());
        assert!(matches!(wait(result), Err(Error::Settled)));
        wait(retired);
        assert_eq!(
            *calls.lock().unwrap(),
            vec!["next", "cancel", "discard", "join"]
        );
    }
}

#[cfg(test)]
#[path = "native_generate_test.rs"]
mod native_generate_test;
