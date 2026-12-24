//! Shared provider for Control Flow's streaming ABI. The original computation
//! owns preparation and physical drain; this service owns protocol handles only.
use omni_native_runtime::graph_protocol::{Command, Envelope, Response, PROTOCOL};
use omni_flow_data_flow_v2::{DataFlowError, Result};
use omni_native_runtime::{
    service_abi::{Service, ServiceFuture},
};
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc, Mutex,
};

type Fields = Map<String, Value>;
type Reply = Response<Fields>;
pub use crate::graph_output::GraphOutput;
use crate::graph_output::DeliveryFailure;

pub struct CompletionFailure {
    pub quarantined:bool,
    pub message:String,
}
/// Implemented by the original compute operation, never by a second cleanup
/// registry. Cancellation signals its owner; join observes its physical fence.
pub trait Operation:Send+Sync+'static {
    fn cancel(&self)->Result<()>;
    fn join(&self)->impl std::future::Future<Output=std::result::Result<(),CompletionFailure>>+Send;
}
pub struct Start<O> {
    pub session: String,
    pub request: String,
    pub backing:Arc<dyn std::any::Any+Send+Sync>,
    pub operation:O,
}
/// Starting retains the original operation before returning. IO and model
/// work progress through that owner's native future and shared compute bridge.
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
    type Operation:Operation;
    fn start(
        &self,
        input: Self::Input,
        invocation: Self::Invocation,
        output: Arc<GraphOutput>,
    ) -> Result<Start<Self::Operation>>;
}
struct Entry<O> {
    session:String,
    request:String,
    // Original typed lifecycle owner; this Arc stays within the provider's
    // cdylib. Bytes alone cross the ABI. Preserve captures through graph Join,
    // including a lifecycle that returned before an output was settled.
    backing: Arc<dyn std::any::Any + Send + Sync>,
    operation: O,
    output: Arc<GraphOutput>,
    joined: AtomicBool,
}
impl<O> Drop for Entry<O> {
    fn drop(&mut self) {
        if !self.joined.load(Ordering::Acquire) {
            // Destruction/transport failure cannot manufacture physical Join.
            // Retain the original backing, not a reconstructed resource ledger.
            std::mem::forget(self.backing.clone());
        }
    }
}
struct Inner<F:Factory> {
    factory: F,
    sequence: AtomicU64,
    operations: Mutex<HashMap<String, Arc<Entry<F::Operation>>>>,
}
/// Exposed through ExportedService/NativeService; allocator-owned Rust objects
/// stay on this side of the versioned C ABI.
pub struct GenerateService<F:Factory> {
    inner: Arc<Inner<F>>,
}
impl<F:Factory> Clone for GenerateService<F> {
    fn clone(&self)->Self {Self {inner:self.inner.clone()}}
}
impl<F: Factory> GenerateService<F> {
    /// Diagnostic count only; physical completion is proved by Join.
    pub fn active_operations(&self)->usize {self.inner.operations.lock().unwrap().len()}
    /// Separate ABI endpoint over the same owner; ordinary stream calls do not
    /// parse cancellation messages or traverse another dispatcher.
    pub fn cancellation_service(&self)->impl Service { CancellationService {inner:self.inner.clone()} }
    pub fn new(factory: F) -> Self {
        Self {
            inner: Arc::new(Inner {
                factory,
                sequence: AtomicU64::new(1),
                operations: Mutex::new(HashMap::new()),
            }),
        }
    }
}
impl<F: Factory> Inner<F> {
    fn entry(&self, id: &str) -> Result<Arc<Entry<F::Operation>>> {
        self.operations
            .lock()
            .unwrap()
            .get(id)
            .cloned()
            .ok_or_else(|| DataFlowError::Stale("native graph operation absent".into()))
    }
    async fn cancel_request(&self,context:Value)->Result<()> {
        #[derive(serde::Deserialize)]
        struct Target {request:Key}
        #[derive(serde::Deserialize)]
        struct Key {session_id:String,gc_id:String}
        if !F::REQUEST_CANCEL {return Err(DataFlowError::Invalid("request cancellation is not supported".into()));}
        let target:Target=serde_json::from_value(context.clone())?;
        if target.request.session_id.is_empty() || target.request.gc_id.is_empty() {
            return Err(DataFlowError::Invalid("cancel request identity is empty".into()));
        }
        // Capture original operation handles only. Do not release framework
        // admission, retire graph handles, or manufacture output ACKs here.
        let entries=self.operations.lock().unwrap().values().filter(|entry|
            entry.session==target.request.session_id && entry.request==target.request.gc_id)
            .cloned().collect::<Vec<_>>();
        let mut errors=Vec::new();
        for entry in &entries {
            entry.output.cancel();
            if let Err(error)=entry.operation.cancel(){errors.push(error.to_string());}
        }
        for entry in entries {
            if let Err(failure)=entry.operation.join().await {
                if failure.quarantined {errors.push(failure.message);}
            }
            if let Err(error)=entry.output.validate_drained(){errors.push(error.to_string());}
        }
        if !errors.is_empty(){return Err(DataFlowError::Quarantined(errors.join("; ")));}
        self.factory.cancel_request(context).await
    }
    async fn cancel_command(&self,body:omni_native_runtime::lifecycle_protocol::cancellation::Command)
        ->Result<omni_native_runtime::lifecycle_protocol::cancellation::Response> {
        use omni_native_runtime::lifecycle_protocol::cancellation::{Command,Response,PROTOCOL};
        match body {
            Command::Describe=>Ok(Response::Capabilities {protocol:PROTOCOL.into(),physical_join:true,idle_cleanup:F::REQUEST_CANCEL}),
            Command::Cancel {context}=>{self.cancel_request(context).await?;Ok(Response::Completed)}
        }
    }
    async fn call(&self, command: Command<F::Input, F::Invocation>) -> Result<Reply> {
        Ok(match command {
            Command::Describe => Response::Capabilities {
                protocol: PROTOCOL.into(),
                graph_ack: true,
                cancel_wakes_next: true,
                physical_join: true,
                grouped_inputs: F::GROUPED_INPUTS,
                owned_open: true,
                explicit_frame_retirement: true,
            },
            Command::Open { input, invocation } => {
                // IDs are protocol handles only; they never select an algorithm
                // or identify an MM owner. Overflow rejects before capture/IO.
                let id = self
                    .sequence
                    .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_add(1))
                    .map_err(|_| {
                        DataFlowError::Invalid("native graph operation identity exhausted".into())
                    })?
                    .to_string();
                let output = Arc::new(GraphOutput::from_env());
                let start = self.factory.start(input, invocation, output.clone())?;
                self.operations.lock().unwrap().insert(
                    id.clone(),
                    Arc::new(Entry {
                        session:start.session,request:start.request,
                        backing:start.backing,
                        operation:start.operation,
                        output,
                        joined: AtomicBool::new(false),
                    }),
                );
                Response::Opened { operation: id }
            }
            Command::Next { operation } => {
                let entry = self.entry(&operation)?;
                tokio::select! { biased;
                    value = entry.output.next() => value?,
                    _ = entry.operation.join() => {
                        entry.output.end();
                        // Completion carries no authority to ACK an output
                        // the adapter abandoned; Join rejects that invariant.
                        Response::End
                    },
                }
            }
            Command::Ack {
                operation,
                sequence,
            } => {
                self.entry(&operation)?.output.settle(sequence, None)?;
                Response::Accepted
            }
            Command::Discard {
                operation,
                sequence,
            } => {
                self.entry(&operation)?
                    .output
                    .settle(sequence, Some(DeliveryFailure::Cancelled))?;
                Response::Accepted
            }
            Command::FrameFailed {
                operation,
                sequence,
                error,
            } => {
                self.entry(&operation)?.output.settle(
                    sequence,
                    Some(DeliveryFailure::Uncertain(format!(
                        "graph delivery: {error}"
                    ))),
                )?;
                Response::Accepted
            }
            Command::Cancel { operation } => {
                let entry = self.entry(&operation)?;
                entry.output.cancel();
                entry.operation.cancel()?;
                Response::Accepted
            }
            Command::Join { operation } => {
                let entry = self.entry(&operation)?;
                let completion = entry.operation.join().await;
                entry.output.validate_drained()?;
                let error = match completion {
                    Ok(()) => None,
                    Err(failure) => {
                        let message = failure.message;
                        if failure.quarantined {
                            return Err(DataFlowError::Quarantined(message));
                        }
                        Some(message)
                    }
                };
                entry.output.end();
                entry.joined.store(true, Ordering::Release);
                Response::Joined { error }
            }
            Command::Retire { operation } => {
                let entry = {
                    let mut entries = self.operations.lock().unwrap();
                    let entry = entries.get(&operation).ok_or_else(|| {
                        DataFlowError::Stale("native graph operation absent".into())
                    })?;
                    if !entry.joined.load(Ordering::Acquire) {
                        return Err(DataFlowError::Busy(
                            "native graph operation has not physically joined".into(),
                        ));
                    }
                    entries.remove(&operation)
                };
                drop(entry);
                Response::Accepted
            }
        })
    }
}
impl<F: Factory> Service for GenerateService<F> {
    fn nonblocking_future(&self)->bool {F::NONBLOCKING_FUTURE}
    fn call(&self, request: Vec<u8>) -> ServiceFuture {
        let inner = self.inner.clone();
        Box::pin(async move {
            let response = async {
                let envelope: Envelope<F::Input, F::Invocation> = serde_json::from_slice(&request)?;
                if envelope.protocol != PROTOCOL {
                    return Err(DataFlowError::Invalid(
                        "native graph protocol version mismatch".into(),
                    ));
                }
                inner.call(envelope.body).await
            }
            .await
            .unwrap_or_else(|error| Response::Rejected {
                error: error.to_string(),
            });
            serde_json::to_vec(&response).expect("native graph JSON response")
        })
    }
}
struct CancellationService<F:Factory> {inner:Arc<Inner<F>>}
impl<F:Factory> Service for CancellationService<F> {
    fn call(&self,request:Vec<u8>)->ServiceFuture {
        let inner=self.inner.clone();
        Box::pin(async move {
            use omni_native_runtime::lifecycle_protocol::cancellation as c;
            let reply=async {
                let envelope:c::Envelope=serde_json::from_slice(&request)?;
                if envelope.protocol!=c::PROTOCOL {return Err(DataFlowError::Invalid("native cancel protocol mismatch".into()));}
                inner.cancel_command(envelope.body).await
            }.await.unwrap_or_else(|error:DataFlowError|c::Response::Rejected {error:error.to_string()});
            serde_json::to_vec(&reply).expect("native cancel JSON response")
        })
    }
}
impl<F:Factory> Drop for Inner<F> {
    fn drop(&mut self) {
        for entry in self.operations.get_mut().unwrap().values() {
            entry.output.cancel();
            let _ = entry.operation.cancel();
        }
    }
}
