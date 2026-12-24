//! Native generate provider for the shared graph streaming ABI. The table holds
//! original generate operations, not MM allocations. Factories capture a typed
//! Rust Lifecycle without starting IO; GenerateOwner owns preparation and drain.
use crate::generate::{GenerateOwner, Lifecycle, Operation};
#[cfg(test)]
use omni_native_runtime::graph_protocol::{Command, Envelope, Response, PROTOCOL};
use omni_flow_data_flow_v2::{DataFlowError, Result};
use omni_native_runtime::{
    service_abi::{Service, ServiceFuture},
};
use serde::de::DeserializeOwned;
use serde_json::Value;
use std::sync::Arc;
#[cfg(test)] use serde_json::Map;
#[cfg(test)] use std::sync::atomic::{AtomicU64,Ordering};

#[cfg(test)]
type Fields = Map<String, Value>;
#[cfg(test)]
type Reply = Response<Fields>;
pub use crate::graph_output::GraphOutput;
#[cfg(test)] use crate::graph_output::DeliveryFailure;

pub struct Start<L> {
    pub session: String,
    pub request: String,
    pub lifecycle: Arc<L>,
}
/// Implemented by the typed native LLM resource adapter. Capture only: allocation,
/// copying and business preparation belong to Lifecycle::prepare, after the
/// original admission lease has been adopted. No Python runtime hook here.
pub trait Factory: Send + Sync + 'static {
    /// Declare actual input adapter support, not merely protocol decoding.
    /// A graph consumer requiring grouped inputs rejects false at startup.
    const GROUPED_INPUTS: bool;
    /// Capture and lifecycle orchestration are nonblocking; model computation
    /// uses the shared business runner rather than executing in these polls.
    const NONBLOCKING_FUTURE:bool=false;
    const REQUEST_CANCEL: bool = false;
    /// Runs after current operations have physically joined, including when
    /// no operation remains. Original retained owners perform their own fences.
    fn cancel_request(&self,_context:Value)->impl std::future::Future<Output=Result<()>>+Send {
        async {Err(DataFlowError::Invalid("request cancellation is not supported".into()))}
    }
    type Input: DeserializeOwned + Send + 'static;
    type Invocation: DeserializeOwned + Send + 'static;
    type Lifecycle: Lifecycle;
    fn capture(
        &self,
        input: Self::Input,
        invocation: Self::Invocation,
        output: Arc<GraphOutput>,
    ) -> Result<Start<Self::Lifecycle>>;
}
struct Adapter<F> { owner:GenerateOwner, factory:F }
impl crate::graph_service_core::Operation for Operation {
    fn cancel(&self)->Result<()> { Operation::cancel(self) }
    async fn join(&self)->std::result::Result<(),crate::graph_service_core::CompletionFailure> {
        Operation::join(self).await.map_err(|failure|crate::graph_service_core::CompletionFailure {
            quarantined:failure.quarantined,
            message:failure.errors.iter().map(ToString::to_string).collect::<Vec<_>>().join("; "),
        })
    }
}
impl<F:Factory> crate::graph_service_core::Factory for Adapter<F> {
    const GROUPED_INPUTS:bool=F::GROUPED_INPUTS;
    const NONBLOCKING_FUTURE:bool=F::NONBLOCKING_FUTURE;
    const REQUEST_CANCEL:bool=F::REQUEST_CANCEL;
    type Input=F::Input;
    type Invocation=F::Invocation;
    type Operation=Operation;
    async fn cancel_request(&self,context:Value)->Result<()> { self.factory.cancel_request(context).await }
    fn start(&self,input:Self::Input,invocation:Self::Invocation,output:Arc<GraphOutput>)
        ->Result<crate::graph_service_core::Start<Self::Operation>> {
        let captured=self.factory.capture(input,invocation,output)?;
        let backing=captured.lifecycle.clone();
        let operation=self.owner.start(captured.session.clone(),captured.request.clone(),captured.lifecycle)?;
        Ok(crate::graph_service_core::Start {
            session:captured.session,request:captured.request,backing,operation,
        })
    }
}
/// LLM lifecycle adaptation only. Control Flow ACK, cancellation, physical join
/// and protocol retirement use the shared Compute Flow implementation.
pub struct GenerateService<F:Factory> {
    inner:crate::graph_service_core::GenerateService<Adapter<F>>,
}
impl<F:Factory> GenerateService<F> {
    pub fn new(owner:GenerateOwner,factory:F)->Self {
        Self {inner:crate::graph_service_core::GenerateService::new(Adapter {owner,factory})}
    }
    pub fn cancellation_service(&self)->impl Service { self.inner.cancellation_service() }
}
impl<F:Factory> Service for GenerateService<F> {
    fn nonblocking_future(&self)->bool {self.inner.nonblocking_future()}
    fn call(&self,request:Vec<u8>)->ServiceFuture {self.inner.call(request)}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        admission::{Admission, Lease},
        generate::{Deferred, DeferredReason, Prepared},
        output::GenerationFrame,
        Signal, TokenEngine, TokenOutput,
    };
    use omni_native_runtime::{
        promise::Promise,
        service_abi::{ExportedService, NativeService},
    };
    struct Gates {
        finish_enter: Signal,
        finish_release: Signal,
        cleanups:AtomicU64,
    }
    struct Probe {
        output: Arc<GraphOutput>,
        gates: Arc<Gates>,
    }
    impl Lifecycle for Probe {
        async fn prepare(&self, _: &Arc<Lease>) -> Result<Prepared> {
            Ok(Prepared::Deferred(Deferred {
                request: "r".into(),
                prefill_len: 7,
                reason: DeferredReason::AlreadyCached,
            }))
        }
        async fn completed_rows(&self, _: &TokenOutput) -> Result<Option<usize>> {
            unreachable!()
        }
        async fn consume(&self, _: GenerationFrame) -> Result<()> {
            unreachable!()
        }
        async fn consume_deferred(&self, frame: Deferred) -> Result<()> {
            self.output
                .emit(frame.fields().as_object().unwrap().clone())
                .await
        }
        async fn cancel(&self) -> Result<()> {
            self.output.cancel();
            Ok(())
        }
        async fn finish(&self, _: bool) -> Result<()> {
            self.gates.finish_enter.trigger();
            self.gates.finish_release.wait().await;
            Ok(())
        }
    }
    struct Build(Arc<Gates>);
    impl Factory for Build {
        const GROUPED_INPUTS: bool = true;
        const REQUEST_CANCEL: bool = true;
        async fn cancel_request(&self,context:Value)->Result<()> {
            assert_eq!(context["request"]["session_id"],"s");
            self.0.cleanups.fetch_add(1,Ordering::SeqCst);Ok(())
        }
        type Input = Value;
        type Invocation = Value;
        type Lifecycle = Probe;
        fn capture(
            &self,
            input: Value,
            _: Value,
            output: Arc<GraphOutput>,
        ) -> Result<Start<Probe>> {
            assert_eq!(input["kind"], "grouped");
            Ok(Start {
                session: "s".into(),
                request: "r".into(),
                lifecycle: Arc::new(Probe {
                    output,
                    gates: self.0.clone(),
                }),
            })
        }
    }
    fn call(
        service: &Arc<NativeService>,
        command: Command<Value, Value>,
    ) -> Promise<std::result::Result<Vec<u8>, String>> {
        service.call(
            &serde_json::to_vec(&Envelope {
                protocol: PROTOCOL.into(),
                body: command,
            })
            .unwrap(),
        )
    }
    async fn reply(response: Promise<std::result::Result<Vec<u8>, String>>) -> Reply {
        serde_json::from_slice(&response.await.unwrap().unwrap()).unwrap()
    }
    #[test]
    fn provider_uses_original_generate_ack_cleanup_and_explicit_handle_retirement() {
        for (cancel, direct, request_cancel) in [(false, false, false), (true, false, false), (true, true, false), (true, false, true)] {
            let root = format!("/tmp/graph-provider-{}-{cancel}-{direct}-{request_cancel}", std::process::id());
            let engine = Arc::new(
                TokenEngine::bind(
                    &format!("ipc://{root}-in"),
                    &format!("ipc://{root}-out"),
                    4,
                    true,
                    1,
                )
                .unwrap(),
            );
            let admission = Admission::default();
            let gates = Arc::new(Gates {
                finish_enter: Signal::new(),
                finish_release: Signal::new(),
                cleanups:AtomicU64::new(0),
            });
            let service = GenerateService::new(
                GenerateOwner::new(engine.clone(), admission.clone()),
                Build(gates.clone()),
            );
            let inner = service.inner.clone();
            let cancel_export=ExportedService::new(Arc::new(service.cancellation_service()));
            let native_cancel=unsafe {NativeService::import(cancel_export.table(),Arc::new(()))}.unwrap();
            let exported = ExportedService::new(Arc::new(service));
            let native = unsafe { NativeService::import(exported.table(), Arc::new(())) }.unwrap();
            omni_native_runtime::task::block_on(async move {
                let scenario = async move {
                    assert!(matches!(
                        reply(call(&native, Command::Describe)).await,
                        Response::Capabilities {
                            grouped_inputs: true,
                            ..
                        }
                    ));
                    let opened = reply(call(
                        &native,
                        Command::Open {
                            input: serde_json::json!({"kind":"grouped","value":{"groups":[]}}),
                            invocation: Value::Null,
                        },
                    ))
                    .await;
                    let Response::Opened { operation } = opened else {
                        panic!("Open failed");
                    };
                    let first = reply(call(
                        &native,
                        Command::Next {
                            operation: operation.clone(),
                        },
                    ))
                    .await;
                    let Response::Frame {
                        sequence: 0,
                        fields,
                    } = first
                    else {
                        panic!("frame absent");
                    };
                    assert_eq!(fields["step"], 7);
                    // Neither an early Retire nor an incorrect ACK releases the original.
                    assert!(matches!(
                        reply(call(
                            &native,
                            Command::Retire {
                                operation: operation.clone()
                            }
                        ))
                        .await,
                        Response::Rejected { .. }
                    ));
                    assert!(matches!(
                        reply(call(
                            &native,
                            Command::Ack {
                                operation: operation.clone(),
                                sequence: 3
                            }
                        ))
                        .await,
                        Response::Rejected { .. }
                    ));
                    assert!(!gates.finish_enter.is_set());
                    let cancel_call=|request:&str| {
                        use omni_native_runtime::lifecycle_protocol::cancellation as c;
                        native_cancel.call(&serde_json::to_vec(&c::Envelope {protocol:c::PROTOCOL.into(),
                            body:c::Command::Cancel {context:serde_json::json!({"request":{"session_id":"s","gc_id":request},"release_session":true})}}).unwrap())
                    };
                    // Wrong graph identity cannot signal or join this operation.
                    let unrelated=cancel_call("other");
                    let unrelated_reply:omni_native_runtime::lifecycle_protocol::cancellation::Response=serde_json::from_slice(&unrelated.await.unwrap().unwrap()).unwrap();
                    assert!(matches!(unrelated_reply,omni_native_runtime::lifecycle_protocol::cancellation::Response::Completed));
                    assert!(!gates.finish_enter.is_set());
                    let mut cancellation=None;
                    if cancel {
                        if request_cancel {
                            cancellation=Some(cancel_call("r"));
                        } else if direct {
                            admission.cancel("s", "r").unwrap();
                        } else {
                        assert!(matches!(
                            reply(call(
                                &native,
                                Command::Cancel {
                                    operation: operation.clone()
                                }
                            ))
                            .await,
                            Response::Accepted
                        ));
                        }
                        assert!(
                            !gates.finish_enter.is_set(),
                            "cancel must not ACK a delivered frame"
                        );
                    }
                    let settle = if cancel {
                        Command::Discard {
                            operation: operation.clone(),
                            sequence: 0,
                        }
                    } else {
                        Command::Ack {
                            operation: operation.clone(),
                            sequence: 0,
                        }
                    };
                    assert!(matches!(
                        reply(call(&native, settle)).await,
                        Response::Accepted
                    ));
                    gates.finish_enter.wait().await;
                    let join = call(
                        &native,
                        Command::Join {
                            operation: operation.clone(),
                        },
                    );
                    assert!(
                        !join.is_ready(),
                        "token/output completion is not physical Join"
                    );
                    assert_eq!(inner.active_operations(), 1);
                    if let Some(call)=&cancellation {assert!(!call.is_ready(),"cancel hook bypassed physical cleanup");}
                    gates.finish_release.trigger();
                    if let Some(call)=cancellation {
                        use omni_native_runtime::lifecycle_protocol::cancellation::Response as C;
                        assert!(matches!(serde_json::from_slice::<C>(&call.await.unwrap().unwrap()).unwrap(),C::Completed));
                    }
                    assert!(
                        matches!(reply(join).await, Response::Joined { error } if error.is_some() == cancel)
                    );
                    // Rejoin the same original receipt until explicit Retire.
                    assert!(matches!(
                        reply(call(
                            &native,
                            Command::Join {
                                operation: operation.clone()
                            }
                        ))
                        .await,
                        Response::Joined { .. }
                    ));
                    assert!(matches!(
                        reply(call(&native, Command::Retire { operation })).await,
                        Response::Accepted
                    ));
                    assert_eq!(inner.active_operations(), 0);
                    let before=gates.cleanups.load(Ordering::SeqCst);
                    let idle=cancel_call("r").await.unwrap().unwrap();
                    use omni_native_runtime::lifecycle_protocol::cancellation::Response as C;
                    assert!(matches!(serde_json::from_slice::<C>(&idle).unwrap(),C::Completed));
                    assert_eq!(gates.cleanups.load(Ordering::SeqCst),before+1);
                    // Transport retirement does not claim framework Tmp retirement.
                    assert!(admission.try_acquire("s", "next").unwrap().is_none());
                    admission
                        .begin_framework_release("s", "r")
                        .await
                        .unwrap()
                        .unwrap();
                    assert!(admission.framework_done("s", "r").unwrap());
                    engine.close().await.unwrap();
                };
                assert!(omni_native_runtime::io::observe(
                    scenario,
                    Some(std::time::Duration::from_secs(10))
                )
                .await
                .unwrap()
                .is_some());
            });
        }
    }
    #[test]
    fn undispatched_cancellation_wakes_next_and_emitter_without_graph_ack() {
        let output = Arc::new(GraphOutput::default());
        let producer = output.clone();
        let emitted =
            omni_native_runtime::io::submit(async move { producer.emit(Fields::new()).await })
                .unwrap();
        output.cancel();
        omni_native_runtime::task::block_on(async move {
            assert!(matches!(output.next().await.unwrap(), Response::End));
            assert!(matches!(
                emitted.await.unwrap(),
                Err(DataFlowError::Cancelled)
            ));
            assert!(output.validate_drained().is_ok());
        });
    }
    #[test]
    fn failed_graph_delivery_cannot_be_relabelled_as_a_physical_join() {
        let output = Arc::new(GraphOutput::default());
        let producer = output.clone();
        let emitted =
            omni_native_runtime::io::submit(async move { producer.emit(Fields::new()).await })
                .unwrap();
        omni_native_runtime::task::block_on(async move {
            assert!(matches!(
                output.next().await.unwrap(),
                Response::Frame { sequence: 0, .. }
            ));
            output
                .settle(
                    0,
                    Some(DeliveryFailure::Uncertain("consumer fence lost".into())),
                )
                .unwrap();
            assert!(matches!(
                emitted.await.unwrap(),
                Err(DataFlowError::Quarantined(_))
            ));
            output.end();
            assert!(matches!(
                output.validate_drained(),
                Err(DataFlowError::Quarantined(_))
            ));
            assert!(
                output.settle(0, None).is_err(),
                "failed delivery cannot later receive a success ACK"
            );
        });
    }
}
