//! Native scheduler frontend over SGLang's primary PUSH/PULL endpoints.
//! No TokenizerManager. Token finish is never an external-tensor IO fence.
use omni_native_runtime::{
    io::zmq::Endpoint,
    promise::{promise, Promise, Resolver},
};
use rmpv::Value;
use std::{
    collections::HashMap,
    io,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex,
    },
};
pub mod accounting;
pub mod hyperparams;
pub mod bookkeeping;
pub mod activation;
pub mod admission;
pub mod control;
pub mod control_transport;
pub mod dp_token_budget;
pub mod forward_ingest;
pub mod forward_metadata;
pub mod generate;
pub mod stream_timing;
pub mod graph_output;
pub mod graph_service_core;
pub mod graph_service;
pub mod generation_protocol;
pub mod generation_client;
pub mod output;
pub mod writers;
pub mod planning;
pub mod prefill;
pub mod proofs;
pub mod publication_plan;
#[cfg(feature = "python")]
mod python;
pub mod request;
pub mod sampling_state;
pub mod retirement;
pub mod sampling;
pub mod text_stop;
pub mod sparse_state;
pub mod sessions;
pub mod slot;
pub mod slot_owner;
#[path = "../../backends/sglang/sampling.rs"]
mod sglang_sampling;
pub mod wire;
#[cfg(test)]
mod native_backend_tests;

pub struct TokenRequest {
    pub rid: String,
    pub input_ids: Vec<i32>,
    pub max_new_tokens: u32,
    /// Request policy; execution budget is projected independently above.
    pub sampling_params: serde_json::Map<String, serde_json::Value>,
    /// Original held generation accepted outputs, never prompt/hash IDs.
    pub sampling_state: Option<sampling_state::Range>,
    pub vocab_size: u32,
    pub input_token_domain: request::InputTokenDomain,
    pub context_len: usize,
    pub routed_dp_rank: Option<u32>,
    pub routing_key: Option<String>,
    pub options: Option<request::SchedulerOptions>,
}
/// Startup-bound computation transport. All implementations share the same
/// generate admission, output consumer and resource lifecycle above this seam.
/// This trait stays within one Rust link unit, never across a service ABI.
pub trait TokenBackend: Send + Sync + 'static {
    fn check_process(&self) -> io::Result<()>;
    fn generate(&self, request: TokenRequest) -> io::Result<Generation>;
}

#[derive(Clone)]
pub struct NativeCancellation(Arc<Pending>);
impl NativeCancellation {
    pub fn is_cancelled(&self) -> bool { self.0.cancel.is_set() }
    pub async fn cancelled(&self) { self.0.cancel.wait().await; }
}
pub struct NativeEmitter(Arc<Pending>);
impl NativeEmitter {
    /// Cancellation suppresses business delivery above this layer, but does
    /// not discard the physical receipts carried by accepted output frames.
    pub async fn send(&self, output: TokenOutput) -> io::Result<()> {
        self.0.outputs.send(Ok(output)).await.map_err(|_| {
            self.0.cancel.trigger();
            io::Error::new(io::ErrorKind::BrokenPipe, "native generation observer dropped")
        })
    }
}
struct Signal {
    set: AtomicBool,
    changed: omni_native_runtime::io::Notify,
}
impl Signal {
    fn new() -> Self {
        Self {
            set: AtomicBool::new(false),
            changed: omni_native_runtime::io::Notify::new(),
        }
    }
    fn trigger(&self) {
        self.set.store(true, Ordering::Release);
        self.changed.notify_waiters();
    }
    fn is_set(&self) -> bool {
        self.set.load(Ordering::Acquire)
    }
    async fn wait(&self) {
        let changed = self.changed.notified();
        tokio::pin!(changed);
        changed.as_mut().enable();
        if !self.is_set() {
            changed.await;
        }
    }
}
/// A row in the original scheduler batch. Opaque columns are retained intact;
/// no incorrect scalar/slice projection of custom output or Pickle fields.
#[derive(Clone, Debug)]
pub struct TokenOutput {
    pub batch: Arc<Value>,
    pub row: usize,
    pub terminal: bool,
}
struct Pending {
    cancel: Signal,
    terminal: Signal,
    outputs: tokio::sync::mpsc::Sender<io::Result<TokenOutput>>,
    complete: Mutex<Option<Resolver<io::Result<()>>>>,
    failure: Mutex<Option<String>>,
    output_uncertain: AtomicBool,
}
impl Pending {
    fn fail(&self, message: String) {
        self.output_uncertain.store(true, Ordering::Release);
        self.failure.lock().unwrap().get_or_insert(message);
        self.cancel.trigger();
    }
    fn finish(&self) {
        self.terminal.trigger();
        let result = if let Some(error) = self.failure.lock().unwrap().take() {
            Err(io::Error::new(io::ErrorKind::InvalidData, error))
        } else if self.cancel.is_set() {
            Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "generation cancelled",
            ))
        } else {
            Ok(())
        };
        let complete = self.complete.lock().unwrap().take();
        if let Some(complete) = complete {
            complete.resolve(result);
        }
    }
}
#[derive(Clone)]
pub(crate) struct GenerationCancellation {
    pending: Arc<Pending>,
}
impl GenerationCancellation {
    pub fn cancel(&self) {
        self.pending.cancel.trigger();
    }
}
pub struct Generation {
    pending: Arc<Pending>,
    outputs: tokio::sync::mpsc::Receiver<io::Result<TokenOutput>>,
    pub completion: Promise<io::Result<()>>,
}
impl Generation {
    /// Drive a native computation on the shared executor. Dropping/cancelling
    /// the observer never drops the runner: it must finish its original IO
    /// fences before returning. Output EOF alone is not a resource receipt.
    pub fn from_native<F, Fut>(capacity: usize, run: F) -> io::Result<Self>
    where F: FnOnce(NativeEmitter, NativeCancellation) -> Fut + Send + 'static,
          Fut: std::future::Future<Output = io::Result<()>> + Send + 'static {
        if capacity == 0 || capacity > tokio::sync::Semaphore::MAX_PERMITS {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid native response capacity"));
        }
        let (complete, completion) = promise();
        let (deliver, outputs) = tokio::sync::mpsc::channel(capacity);
        let pending = Arc::new(Pending {
            cancel: Signal::new(), terminal: Signal::new(), outputs: deliver,
            complete: Mutex::new(Some(complete)), failure: Mutex::new(None),
            output_uncertain: AtomicBool::new(false),
        });
        let runner = pending.clone();
        omni_native_runtime::task::Task::try_spawn_business(async move {
            let result = omni_native_runtime::task::catch_unwind(async {
                run(NativeEmitter(runner.clone()), NativeCancellation(runner.clone())).await
            }).await;
            // A lost runner cannot certify physical completion. Notify the
            // existing observer as uncertain rather than leaving it asleep.
            match result {
                Ok(Ok(())) => {},
                Ok(Err(error)) => runner.fail(error.to_string()),
                Err(()) => runner.fail("native computation panicked; physical completion unconfirmed".into()),
            }
            runner.finish();
        }).map_err(io::Error::other)?;
        Ok(Self { pending, outputs, completion })
    }
    pub(crate) fn output_uncertain(&self) -> bool {
        self.pending.output_uncertain.load(Ordering::Acquire)
    }
    pub(crate) fn cancellation(&self) -> GenerationCancellation {
        GenerationCancellation {
            pending: self.pending.clone(),
        }
    }
    pub async fn next(&mut self) -> Option<io::Result<TokenOutput>> {
        loop {
            match self.outputs.try_recv() {
                Ok(value) => return Some(value),
                Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => return None,
                Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {}
            }
            if self.pending.terminal.is_set() {
                return None;
            }
            tokio::select! {
                value=self.outputs.recv()=>return value,
                _=self.pending.terminal.wait()=>{},
            }
        }
    }
    pub fn cancel(&self) {
        self.pending.cancel.trigger();
    }
}
impl Drop for Generation {
    fn drop(&mut self) {
        self.cancel();
    }
}
/// One lookup's original response observer. Dropping the observer cannot
/// retire in-flight model work; the primary transport owner still drains it.
pub struct EmbeddingLookup {completion:Promise<io::Result<Vec<serde_json::Value>>>}
impl EmbeddingLookup {
    pub async fn join(self)->io::Result<Vec<serde_json::Value>> {
        self.completion.await.unwrap_or_else(||Err(io::Error::other("embedding lookup completion lost")))
    }
}
struct LookupPending {
    expected:usize,
    uncertain:AtomicBool,
    replies:Mutex<Vec<(serde_json::Value,String)>>,
    terminal:Signal,
    complete:Mutex<Option<Resolver<io::Result<Vec<serde_json::Value>>>>>,
}
struct Owner {
    pid: u32,
    protocol_diagnostics: bool,
    input: Arc<Endpoint>,
    output: Endpoint,
    pending: Mutex<HashMap<String, Arc<Pending>>>,
    lookups: Mutex<HashMap<String,Arc<LookupPending>>>,
    completing: AtomicUsize,
    closing: Signal,
    receiver_done: Signal,
    changed: omni_native_runtime::io::Notify,
    poisoned: AtomicBool,
    poison_reason: Mutex<Option<String>>,
}
impl Owner {
    fn check_process(&self) -> io::Result<()> {
        if self.pid != std::process::id() {
            return Err(io::Error::other(
                "native token frontend inherited across fork",
            ));
        }
        Ok(())
    }
    fn begin_close(&self) {
        // A forked child has neither our receiver task nor valid mutex owners.
        if self.check_process().is_err() {
            return;
        }
        self.closing.trigger();
        self.changed.notify_one();
        let entries = self
            .pending
            .lock()
            .unwrap()
            .values()
            .cloned()
            .collect::<Vec<_>>();
        for entry in entries {
            entry.cancel.trigger();
        }
    }
    fn poison(&self, message: String) {
        self.poison_reason.lock().unwrap().get_or_insert_with(||message.clone());
        self.poisoned.store(true, Ordering::Release);
        let pending = self
            .pending
            .lock()
            .unwrap()
            .values()
            .cloned()
            .collect::<Vec<_>>();
        for request in pending {
            request.fail(message.clone());
        }
        for lookup in self.lookups.lock().unwrap().values() {
            lookup.uncertain.store(true,Ordering::Release);
        }
    }
    fn unavailable(&self)->io::Error {
        let reason=self.poison_reason.lock().unwrap();
        let message=match reason.as_deref() {
            Some(reason)=>format!("native scheduler owner closed or unconfirmed: {reason}"),
            None=>"native scheduler owner closed or unconfirmed".into(),
        };
        io::Error::new(io::ErrorKind::BrokenPipe,message)
    }
    async fn receive(self: Arc<Self>) {
        loop {
            let changed = self.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            if self.closing.is_set()
                && self.pending.lock().unwrap().is_empty()
                && self.lookups.lock().unwrap().is_empty()
                && self.completing.load(Ordering::Acquire) == 0
            {
                self.receiver_done.trigger();
                return;
            }
            let frame = tokio::select! {
                frame=self.output.receive()=>match frame {
                    Ok(frame)=>frame,
                    Err(error)=>{self.poison(format!("unconfirmed scheduler transport: {error}"));std::future::pending::<()>().await;unreachable!()},
                },
                _=changed=>continue,
            };
            let (batch, rows) = match wire::scheduler_response(&frame) {
                Ok(wire::SchedulerResponse::Tokens(batch, rows)) => (batch, rows),
                Ok(wire::SchedulerResponse::Embeddings {rid,output,error})=>{
                    let pending=self.lookups.lock().unwrap().get(&rid).cloned();
                    if let Some(pending)=pending {
                        let mut replies=pending.replies.lock().unwrap();
                        if replies.len()>=pending.expected {
                            drop(replies);self.poison("duplicate embedding lookup response".into());
                        } else {
                            replies.push((output,error));
                            if replies.len()==pending.expected {pending.terminal.trigger();}
                        }
                    } else {self.poison("unknown embedding lookup identity".into());}
                    continue;
                }
                Ok(wire::SchedulerResponse::Rejected { rid, reason }) => {
                    if self.protocol_diagnostics {
                        eprintln!("[native.scheduler.protocol] pid={} rejected rid={rid} reason={reason}", self.pid);
                    }
                    let entry = self.pending.lock().unwrap().get(&rid).cloned();
                    if let Some(entry) = entry {
                        let status = reason.as_map().and_then(|fields| fields.iter()
                            .find(|(key, _)| key.as_str() == Some("status_code")))
                            .and_then(|(_, value)| value.as_u64());
                        if status == Some(499) {
                            // Input preparation can acknowledge cancellation
                            // before this owner observes its local cancel signal.
                            entry.cancel.trigger();
                        } else {
                            let message = format!("scheduler rejected generation: {reason}");
                            entry.failure.lock().unwrap().get_or_insert(message.clone());
                            let _ = entry.outputs.try_send(Err(io::Error::other(message)));
                        }
                        // Only the scheduler transport is terminal here. MM/IO
                        // receipts still drain through the lifecycle owner.
                        entry.terminal.trigger();
                    } else {
                        self.poison("unknown scheduler rejection ID".into());
                    }
                    continue;
                }
                Err(error) => {
                    self.poison(error.to_string());
                    continue;
                }
            };
            let batch = Arc::new(batch);
            if self.protocol_diagnostics {
                eprintln!("[native.scheduler.protocol] pid={} receive={rows:?}", self.pid);
            }
            // Resolve the complete batch before delivering any row. Unknown IDs
            // poison admission and abort existing work, never release its owner.
            let entries = {
                let pending = self.pending.lock().unwrap();
                rows.iter()
                    .map(|(rid, _, _)| pending.get(rid).cloned())
                    .collect::<Vec<_>>()
            };
            if entries.iter().any(Option::is_none) {
                let missing = rows.iter().zip(&entries).filter(|(_, entry)| entry.is_none())
                    .map(|((rid, row, terminal), _)| format!("{rid:?}:row={row}:terminal={terminal}"))
                    .take(16).collect::<Vec<_>>();
                self.poison(format!("unknown scheduler request ID: {}", missing.join(", ")));
            }
            for ((_rid, row, terminal), entry) in rows.into_iter().zip(entries) {
                let Some(entry) = entry else {
                    continue;
                };
                // Cancellation suppresses business emission in GenerateOwner,
                // not receipt ingestion: late terminal metadata can carry the
                // only original history/KV proof needed by finalization.
                // Retain the request's finite response budget independently of
                // socket HWM. Never await a business consumer on this shared
                // receiver: sibling terminal/cancel replies must keep flowing.
                // Overflow violates the admitted execution budget; lost physical
                // receipts remain uncertain and must quarantine their owners.
                match entry.outputs.try_send(Ok(TokenOutput {
                    batch: batch.clone(),
                    row,
                    terminal,
                })) {
                    Ok(()) => {}
                    Err(tokio::sync::mpsc::error::TrySendError::Full(_)) => {
                        entry.fail("scheduler exceeded admitted response budget; request cancelled".into())
                    }
                    Err(tokio::sync::mpsc::error::TrySendError::Closed(_)) => {
                        entry.cancel.trigger()
                    }
                }
                if terminal {
                    entry.terminal.trigger();
                }
            }
        }
    }
}
/// One launch owns both primary endpoints. Scheduler and DP-controller PULL
/// connect to ingress; all skip-tokenizer scheduler PUSH sockets connect to
/// output. Python TokenizerManager/MultiTokenizerRouter must not bind them too.
/// This prototype requires skip_tokenizer_init=true and one frontend owner.
pub struct TokenEngine {
    owner: Arc<Owner>,
    dp_token_budget: Mutex<Option<dp_token_budget::DpTokenBudget>>,
}
impl TokenEngine {
    pub fn bind(
        scheduler_ingress: &str,
        tokenizer_output: &str,
        socket_hwm: i32,
        skip_tokenizer_init: bool,
        tokenizer_workers: u32,
    ) -> io::Result<Self> {
        if !skip_tokenizer_init
            || tokenizer_workers != 1
            || socket_hwm <= 0
            || scheduler_ingress == tokenizer_output
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "native token frontend requires skip_tokenizer_init and one primary endpoint owner",
            ));
        }
        let context = zmq::Context::new();
        let input = Arc::new(Endpoint::open(
            &context,
            zmq::PUSH,
            scheduler_ingress,
            true,
            socket_hwm,
        )?);
        let output = Endpoint::open(&context, zmq::PULL, tokenizer_output, true, socket_hwm)?;
        let owner = Arc::new(Owner {
            pid: std::process::id(),
            protocol_diagnostics: std::env::var("OMNI_FLOW_SCHEDULER_PROTOCOL_DIAGNOSTICS").as_deref() == Ok("1"),
            input,
            output,
            pending: Mutex::new(HashMap::new()),
            lookups: Mutex::new(HashMap::new()),
            completing: AtomicUsize::new(0),
            closing: Signal::new(),
            receiver_done: Signal::new(),
            changed: omni_native_runtime::io::Notify::new(),
            poisoned: AtomicBool::new(false),
            poison_reason: Mutex::new(None),
        });
        let receiver = owner.clone();
        omni_native_runtime::io::submit(async move {
            receiver.receive().await;
        })?;
        Ok(Self {
            owner,
            dp_token_budget: Mutex::new(None),
        })
    }

    /// Install a DP-scoped token budget tracker for Data-Flow-disabled mode.
    pub fn set_dp_token_budget(&self, budget: Option<dp_token_budget::DpTokenBudget>) {
        *self.dp_token_budget.lock().unwrap() = budget;
    }

    /// Snapshot current per-DP token load in Control-Flow-compatible JSON shape.
    pub fn dp_token_load_json(&self) -> Option<serde_json::Value> {
        self.dp_token_budget
            .lock()
            .unwrap()
            .as_ref()
            .map(dp_token_budget::DpTokenBudget::load_report_resources_json)
    }
    /// Stop admission, request cancellation, then await the original receive
    /// owner and all request send/cancel fences. This is transport drain only;
    /// the engine request owner must separately join its MM/publication IO.
    /// A lost transport remains pending, never a fabricated close receipt.
    pub async fn close(&self) -> io::Result<()> {
        self.owner.check_process()?;
        self.owner.begin_close();
        self.owner.receiver_done.wait().await;
        if self.owner.poisoned.load(Ordering::Acquire) {
            Err(io::Error::other(
                "scheduler transport closed after protocol failure",
            ))
        } else {
            Ok(())
        }
    }
    pub fn check_process(&self) -> io::Result<()> {
        self.owner.check_process()
    }
    /// Called by the launcher only after model/MM owners have drained. This
    /// joins transport admission and cancellation before sending the standard
    /// scheduler shutdown envelope on the original primary socket. A successful
    /// send is not a process-exit ACK; the launcher still joins its children.
    pub async fn shutdown_scheduler(&self) -> io::Result<()> {
        self.close().await?;
        // Once requests are drained, absence of a live peer is a launcher
        // recovery condition, not a reason to wait forever for socket credit.
        self.owner.input.try_send(&wire::shutdown()?)
    }
    /// Use the existing primary DP-controller boundary, without a Python
    /// TokenizerManager. `replicas` is the startup DP response count, matching
    /// SGLang's existing lookup communicator (TP completion is worker-owned).
    /// Text tokenization precedes this API; outputs must be native metadata,
    /// never pickled tensors. Parent MM owners must join before retiring grants.
    pub fn embedding_lookup(&self,rid:String,rows:Vec<Vec<i32>>,
        aux:serde_json::Map<String,serde_json::Value>,replicas:std::num::NonZeroUsize,
    )->io::Result<EmbeddingLookup> {
        self.owner.check_process()?;
        if replicas.get()>256 {return Err(io::Error::new(io::ErrorKind::InvalidInput,"invalid embedding replica count"));}
        let payload=wire::embedding_lookup(&rid,rows,aux)?;
        let (complete,completion)=promise();
        let pending=Arc::new(LookupPending {expected:replicas.get(),uncertain:AtomicBool::new(false),replies:Mutex::new(Vec::new()),
            terminal:Signal::new(),complete:Mutex::new(Some(complete))});
        {
            // Same lock order as token admission: IDs cannot alias across APIs.
            let tokens=self.owner.pending.lock().unwrap();
            let mut lookups=self.owner.lookups.lock().unwrap();
            if self.owner.closing.is_set() || self.owner.poisoned.load(Ordering::Acquire) {
                return Err(self.owner.unavailable());
            }
            if tokens.contains_key(&rid) || lookups.contains_key(&rid) {
                return Err(io::Error::new(io::ErrorKind::AlreadyExists,"request ID already active"));
            }
            lookups.insert(rid.clone(),pending.clone());
        }
        let owner=self.owner.clone();let dispatch_rid=rid.clone();
        let task=omni_native_runtime::io::submit(async move {
            if let Err(error)=owner.input.send(&payload).await {
                owner.poison(format!("unconfirmed embedding submission: {error}"));
                std::future::pending::<()>().await;
            }
            // Lookup has no scheduler abort ACK. Cancellation of its parent
            // suppresses delivery, but must still join every original reply.
            pending.terminal.wait().await;
            let replies=std::mem::take(&mut *pending.replies.lock().unwrap());
            let failures=replies.iter().filter_map(|(_,error)|(!error.is_empty()).then_some(error.as_str())).collect::<Vec<_>>();
            let outcome=if pending.uncertain.load(Ordering::Acquire) {
                Err(io::Error::new(io::ErrorKind::InvalidData,"unconfirmed embedding lookup response"))
            } else if failures.is_empty(){Ok(replies.into_iter().map(|(value,_)|value).collect())}
                else{Err(io::Error::other(failures.join("; ")))};
            owner.completing.fetch_add(1,Ordering::AcqRel);
            owner.lookups.lock().unwrap().remove(&dispatch_rid);
            let complete=pending.complete.lock().unwrap().take();
            if let Some(complete)=complete {complete.resolve(outcome);}
            owner.completing.fetch_sub(1,Ordering::AcqRel);owner.changed.notify_one();
        });
        if let Err(error)=task {
            self.owner.lookups.lock().unwrap().remove(&rid);self.owner.changed.notify_one();return Err(error);
        }
        Ok(EmbeddingLookup {completion})
    }
    pub fn generate(&self, request: TokenRequest) -> io::Result<Generation> {
        self.owner.check_process()?;
        let input_len=request.input_ids.len();
        let dp_budget_lease = {
            let guard = self.dp_token_budget.lock().unwrap();
            if let Some(budget) = guard.as_ref() {
                let dp_rank = request.routed_dp_rank.unwrap_or(0) as usize;
                let est_tokens = (input_len as u64).saturating_add(request.max_new_tokens.max(0) as u64);
                Some(budget.reserve(dp_rank, est_tokens).map_err(|e| {
                    io::Error::new(io::ErrorKind::InvalidInput, e)
                })?)
            } else {
                None
            }
        };
        crate::generate::GenerateTrace::request_event("transport.encode_begin",&request.rid,None,Some(input_len));
        let payload = wire::request(&request, None)?;
        let abort = wire::abort(&request.rid, None)?;
        crate::generate::GenerateTrace::request_event("transport.encode_end",&request.rid,None,Some(input_len));
        let (complete, completion) = promise();
        // A scheduler step consumes at least one prompt or generated token.
        // Reserve all possible step notifications plus the terminal response,
        // including cancellation, before dispatch. Unlike socket HWM this is a
        // lossless physical-receipt budget, not a business-emission queue.
        let response_capacity = request.input_ids.len()
            .checked_add(request.max_new_tokens as usize)
            .and_then(|steps| steps.checked_add(1))
            .filter(|capacity| *capacity <= tokio::sync::Semaphore::MAX_PERMITS)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput,
                "scheduler response budget overflow"))?;
        let (deliver, outputs) = tokio::sync::mpsc::channel(response_capacity);
        let pending = Arc::new(Pending {
            cancel: Signal::new(),
            terminal: Signal::new(),
            outputs: deliver,
            complete: Mutex::new(Some(complete)),
            failure: Mutex::new(None),
            output_uncertain: AtomicBool::new(false),
        });
        {
            let mut requests = self.owner.pending.lock().unwrap();
            if self.owner.closing.is_set() || self.owner.poisoned.load(Ordering::Acquire) {
                return Err(self.owner.unavailable());
            }
            if requests.contains_key(&request.rid) || self.owner.lookups.lock().unwrap().contains_key(&request.rid) {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "request ID already active",
                ));
            }
            requests.insert(request.rid.clone(), pending.clone());
        }
        let owner = self.owner.clone();
        let entry = pending.clone();
        let rid = request.rid;
        let dispatch_rid = rid.clone();
        let task = omni_native_runtime::io::submit(async move {
            let _dp_budget_lease = dp_budget_lease;
            crate::generate::GenerateTrace::request_event("transport.io_task_begin",&dispatch_rid,None,Some(input_len));
            if owner.protocol_diagnostics {
                eprintln!("[native.scheduler.protocol] pid={} submit={dispatch_rid:?}", owner.pid);
            }
            if let Err(error) = owner.input.send(&payload).await {
                owner.poison(format!("unconfirmed scheduler submission: {error}"));
                std::future::pending::<()>().await;
            }
            crate::generate::GenerateTrace::request_event("transport.send_end",&dispatch_rid,None,Some(input_len));
            tokio::select! {_=entry.terminal.wait()=>{},_=entry.cancel.wait()=>{}}
            if !entry.terminal.is_set() {
                if let Err(error) = owner.input.send(&abort).await {
                    owner.poison(format!("unconfirmed scheduler cancellation: {error}"));
                }
                entry.terminal.wait().await;
            }
            // Retire correlation only after any accepted cancel send is done.
            // Otherwise a late AbortReq could hit a newly reused request ID.
            // Completion may wake a caller that immediately reuses the ID.
            // Retire correlation first, but keep close fenced until the
            // Promise is resolved. Never invoke a waker under the registry lock.
            owner.completing.fetch_add(1, Ordering::AcqRel);
            owner.pending.lock().unwrap().remove(&dispatch_rid);
            if owner.protocol_diagnostics {
                eprintln!("[native.scheduler.protocol] pid={} retire={dispatch_rid:?} cancelled={}", owner.pid, entry.cancel.is_set());
            }
            entry.finish();
            owner.completing.fetch_sub(1, Ordering::AcqRel);
            owner.changed.notify_one();
        });
        if let Err(error) = task {
            self.owner.pending.lock().unwrap().remove(&rid);
            self.owner.changed.notify_one();
            return Err(error);
        }
        Ok(Generation {
            pending,
            outputs,
            completion,
        })
    }
}
impl Drop for TokenEngine {
    fn drop(&mut self) {
        self.owner.begin_close();
    }
}
impl TokenBackend for TokenEngine {
    fn check_process(&self) -> io::Result<()> { TokenEngine::check_process(self) }
    fn generate(&self, request: TokenRequest) -> io::Result<Generation> {
        TokenEngine::generate(self, request)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    pub(super) fn request() -> TokenRequest {
        TokenRequest { sampling_state:None,input_token_domain: Default::default(),
            rid: "req".into(),
            input_ids: vec![1, 2],
            max_new_tokens: 2,
            sampling_params: serde_json::from_value(serde_json::json!({"temperature": 0.0}))
                .unwrap(),
            vocab_size: 10,
            context_len: 8,
            routed_dp_rank: Some(0),
            routing_key: Some("affinity".into()),
            options: None,
        }
    }
    pub(super) fn batch(rids: &[&str], terminal: bool) -> Value {
        let mut fields = vec![Value::Nil; 37];
        fields[0] = "BatchTokenIDOutput".into();
        fields[1] = Value::Array(rids.iter().map(|rid| Value::from(*rid)).collect());
        fields[3] = Value::Array(
            rids.iter()
                .map(|_| {
                    if terminal {
                        Value::Map(vec![
                            ("type".into(), "length".into()),
                            ("length".into(), 1.into()),
                        ])
                    } else {
                        Value::Nil
                    }
                })
                .collect(),
        );
        fields[4] = Value::Ext(1, vec![0, 0, 0, 2, 0xa1, b'q']);
        fields[5] = Value::Array(vec![0.into(); rids.len() + 1]);
        for index in [7, 8, 35, 36] {
            fields[index] = Value::Array(vec![0.into(); rids.len()]);
        }
        Value::Array(fields)
    }
    fn send_batch(socket: &zmq::Socket, value: Value) {
        let mut bytes = Vec::new();
        rmpv::encode::write_value(&mut bytes, &value).unwrap();
        socket.send(bytes, 0).unwrap();
    }
    #[test]
    fn idle_scheduler_batches_have_no_request_receipts() {
        // Attention-DP emits an empty BatchTokenIDOutput for an idle rank.
        // It is valid wire traffic, not a completion for any admitted request.
        let idle = batch(&[], false);
        let encode = |value: &Value| {
            let mut bytes = Vec::new();
            rmpv::encode::write_value(&mut bytes, value).unwrap();
            bytes
        };
        let bytes = encode(&idle);
        assert!(wire::batch_response(&bytes).unwrap().1.is_empty());
        assert!(wire::response(&bytes, "req").is_err());
        for column in [3, 7, 8, 51] {
            let mut malformed = idle.clone();
            let Value::Array(fields) = &mut malformed else { unreachable!() };
            fields.resize(53, Value::Nil);
            fields[column] = Value::Array(vec![Value::Nil]);
            assert!(wire::batch_response(&encode(&malformed)).is_err());
        }
    }
    #[test]
    fn sampling_history_range_wire_preserves_ids_and_request_budget() {
        let mut req=request();req.input_ids=vec![1,2,7,7];
        req.sampling_state=Some(sampling_state::Range {start:2,end:4});
        req.sampling_params.insert("min_new_tokens".into(),0.into());
        let bytes=wire::request(&req,None).unwrap();
        let packet=rmpv::decode::read_value(&mut bytes.as_slice()).unwrap();
        let fields=packet.as_array().unwrap();assert_eq!(fields.len(),33);
        let sampling=fields[8].as_array().unwrap();
        assert_eq!(sampling[0].as_i64(),Some(2));assert_eq!(sampling[11].as_i64(),Some(0));
        let params=sampling[25].as_map().unwrap();assert_eq!(params.len(),1);
        assert_eq!(params[0].0.as_str(),Some(sampling_state::KEY));
        assert_eq!(params[0].1,Value::Map(vec![("end".into(),4.into()),("start".into(),2.into())]));
        let Value::Ext(1,ids)=&fields[4] else {panic!("missing model IDs")};
        assert_eq!(&ids[6..],req.input_ids.iter().flat_map(|id|i64::from(*id).to_ne_bytes()).collect::<Vec<_>>());
        req.sampling_params.insert("custom_params".into(),serde_json::json!({"omni_flow_sampling_history":{"start":0,"end":2}}));
        assert!(wire::request(&req,None).is_err());
    }
    #[test]
    fn native_metadata_is_plain_and_row_aligned() {
        let mut value = batch(&["first", "second"], false);
        let Value::Array(columns) = &mut value else {
            unreachable!()
        };
        columns.resize(52, Value::Nil);
        let metadata = Value::Map(vec![("end".into(), 8.into())]);
        columns[51] = Value::Array(vec![Value::Nil, metadata.clone()]);
        let mut bytes = Vec::new();
        rmpv::encode::write_value(&mut bytes, &value).unwrap();
        let (decoded, rows) = wire::batch_response(&bytes).unwrap();
        assert_eq!(rows.len(), 2);
        let mut cursor = output::OutputCursor::new(accounting::Boundaries {
            prefill: 8,
            page_size: 4,
            verified_kv: 0,
            lookahead: 0,
            intermediate: false,
            prefill_role: false,
            prefill_only: false,
            suppress_sample: false,
        })
        .unwrap();
        let frame = cursor
            .consume(
                TokenOutput {
                    batch: Arc::new(decoded),
                    row: 1,
                    terminal: false,
                },
                None,
            )
            .unwrap();
        assert_eq!(frame.native_metadata().unwrap(), Some(&metadata));
        for bad in [
            Value::Ext(2, vec![1]),
            Value::Map(vec![("x".into(), Value::F64(f64::NAN))]),
            Value::Map(vec![("x".into(), 1.into()), ("x".into(), 2.into())]),
        ] {
            let Value::Array(columns) = &mut value else {
                unreachable!()
            };
            columns[51] = Value::Array(vec![Value::Nil, bad]);
            let mut bytes = Vec::new();
            rmpv::encode::write_value(&mut bytes, &value).unwrap();
            assert!(wire::batch_response(&bytes).is_err());
        }
    }
    #[test]
    fn customized_metadata_is_native_and_rejects_opaque_rows() {
        let mut value = batch(&["first", "second"], false);
        let metadata = Value::Map(vec![(
            "scores".into(),
            Value::Array(vec![Value::Map(vec![
                ("position".into(), 3.into()),
                (
                    "scores".into(),
                    Value::Map(vec![("value".into(), Value::F64(0.25))]),
                ),
            ])]),
        )]);
        let Value::Array(columns) = &mut value else {
            unreachable!()
        };
        columns.resize(53, Value::Nil);
        columns[52] = Value::Array(vec![
            Value::Nil,
            Value::Map(vec![
                ("tokens".into(), Value::Map(vec![])),
                ("request".into(), metadata.clone()),
            ]),
        ]);
        let mut bytes = Vec::new();
        rmpv::encode::write_value(&mut bytes, &value).unwrap();
        let (decoded, _) = wire::batch_response(&bytes).unwrap();
        let mut cursor = output::OutputCursor::new(accounting::Boundaries {
            prefill: 8,
            page_size: 4,
            verified_kv: 0,
            lookahead: 0,
            intermediate: false,
            prefill_role: false,
            prefill_only: false,
            suppress_sample: false,
        })
        .unwrap();
        let frame = cursor
            .consume(
                TokenOutput {
                    batch: Arc::new(decoded),
                    row: 1,
                    terminal: false,
                },
                None,
            )
            .unwrap();
        assert_eq!(frame.request_metadata().unwrap(), Some(&metadata));
        assert_eq!(frame.customized_info().unwrap(), Some(&Value::Map(vec![])));
        assert_eq!(frame.native_metadata().unwrap(), None);
        for invalid in [
            Value::Ext(2, vec![1]),
            Value::Map(vec![("x".into(), Value::F64(f64::INFINITY))]),
        ] {
            let Value::Array(columns) = &mut value else {
                unreachable!()
            };
            columns[52] = Value::Array(vec![Value::Nil, invalid]);
            let mut bytes = Vec::new();
            rmpv::encode::write_value(&mut bytes, &value).unwrap();
            assert!(wire::batch_response(&bytes).is_err());
        }
    }
    fn exercise(mode: u8) {
        let cancel = mode == 1 || mode == 3;
        let malformed = mode == 2;
        let root = format!("/tmp/omni-engine-{}-{}", std::process::id(), mode);
        let scheduler = format!("ipc://{root}-in");
        let output = format!("ipc://{root}-out");
        let context = zmq::Context::new();
        let intake = context.socket(zmq::PULL).unwrap();
        intake.set_rcvtimeo(5000).unwrap();
        intake.connect(&scheduler).unwrap();
        let output_address = output.clone();
        let (release_terminal, terminal_gate) = std::sync::mpsc::channel();
        let peer = std::thread::spawn(move || {
            let bytes = intake.recv_bytes(0).unwrap();
            let value = rmpv::decode::read_value(&mut bytes.as_slice()).unwrap();
            let fields = value.as_array().unwrap();
            assert_eq!(fields[0].as_str(), Some("TokenizedGenerateReqInput"));
            assert_eq!(fields[30].as_u64(), Some(0));
            assert_eq!(fields[32].as_str(), Some("affinity"));
            let Value::Ext(1, ids) = &fields[4] else {
                panic!("token array extension")
            };
            assert_eq!(&ids[..6], &[0, 0, 0, 2, 0xa1, b'q']);
            assert_eq!(&ids[6..14], &1i64.to_ne_bytes());
            let sender = context.socket(zmq::PUSH).unwrap();
            sender.set_sndtimeo(5000).unwrap();
            sender.connect(&output_address).unwrap();
            if malformed {
                sender.send(&[0xc0][..], 0).unwrap();
            }
            if mode == 4 {
                send_batch(&sender, batch(&[], false));
                send_batch(&sender, batch(&["req"], false));
                terminal_gate.recv_timeout(Duration::from_secs(5)).unwrap();
            }
            if mode == 3 {
                let chunk = batch(&["req"], false);
                let mut bytes = Vec::new();
                rmpv::encode::write_value(&mut bytes, &chunk).unwrap();
                sender.send(&bytes, 0).unwrap();
                sender.send(&bytes, 0).unwrap();
            }
            if cancel || malformed {
                let bytes = intake.recv_bytes(0).unwrap();
                let value = rmpv::decode::read_value(&mut bytes.as_slice()).unwrap();
                assert_eq!(value.as_array().unwrap()[0].as_str(), Some("AbortReq"));
            }
            let terminal = batch(&["req"], true);
            let mut bytes = Vec::new();
            rmpv::encode::write_value(&mut bytes, &terminal).unwrap();
            sender.send(bytes, 0).unwrap();
        });
        let engine =
            TokenEngine::bind(&scheduler, &output, if mode == 3 { 1 } else { 8 }, true, 1).unwrap();
        let mut generation = engine.generate(request()).unwrap();
        if cancel {
            if mode == 3 {
                let deadline = std::time::Instant::now() + Duration::from_secs(5);
                while generation.outputs.len() < 2 {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "output channel never filled"
                    );
                    std::thread::yield_now();
                }
            }
            generation.cancel();
        } else if !malformed {
            let output = omni_native_runtime::task::block_on(generation.next()).unwrap();
            assert!(output.is_ok());
            if mode == 4 {
                assert!(!output.unwrap().terminal);
                assert!(!generation.completion.is_ready());
                release_terminal.send(()).unwrap();
            }
        }
        let result = omni_native_runtime::task::block_on(async {
            // Timeout bounds this test only; it never claims remote drain.
            let observed = omni_native_runtime::io::submit(async move {
                tokio::time::timeout(Duration::from_secs(6), &mut generation.completion).await
            })
            .unwrap()
            .await
            .unwrap();
            observed.unwrap().unwrap()
        });
        if mode == 3 {
            assert!(result.is_err());
        } else if cancel {
            assert_eq!(result.unwrap_err().kind(), io::ErrorKind::Interrupted);
        } else if malformed {
            assert_eq!(result.unwrap_err().kind(), io::ErrorKind::InvalidData);
        } else {
            result.unwrap();
        }
        peer.join().unwrap();
        let _ = std::fs::remove_file(format!("{root}-in"));
        let _ = std::fs::remove_file(format!("{root}-out"));
    }
    #[test]
    fn embedding_lookup_shares_transport_and_waits_all_replies_before_failure() {
        let root=format!("/tmp/native-embedding-{}",std::process::id());
        let ingress=format!("ipc://{root}-in");let output=format!("ipc://{root}-out");
        let engine=TokenEngine::bind(&ingress,&output,8,true,1).unwrap();
        let (first_tx,first_rx)=std::sync::mpsc::channel();
        let (release_tx,release_rx)=std::sync::mpsc::channel();
        let peer=std::thread::spawn(move|| {
            let context=zmq::Context::new();let intake=context.socket(zmq::PULL).unwrap();
            intake.set_rcvtimeo(5000).unwrap();intake.connect(&ingress).unwrap();
            let sender=context.socket(zmq::PUSH).unwrap();sender.connect(&output).unwrap();
            let bytes=intake.recv_bytes(0).unwrap();
            let packet=rmpv::decode::read_value(&mut bytes.as_slice()).unwrap();
            let packet=packet.as_array().unwrap();
            assert_eq!(packet[0].as_str(),Some("EmbeddingLookupReqInput"));
            assert_eq!(packet[1].as_str(),Some("lookup"));
            assert!(packet[2].is_nil());
            assert_eq!(packet[3],Value::Array(vec![Value::Array(vec![7.into(),8.into()])]));
            // A settled error from one DP peer is not the other peer's fence.
            send_batch(&sender,Value::Array(vec!["EmbeddingLookupReqOutput".into(),"lookup".into(),
                Value::Nil,Value::Map(vec![]),"worker failed".into()]));
            first_tx.send(()).unwrap();
            release_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            send_batch(&sender,Value::Array(vec!["EmbeddingLookupReqOutput".into(),"lookup".into(),
                Value::Nil,Value::Map(vec![("names".into(),Value::Array(vec!["embedding".into()]))])]));
            let bytes=intake.recv_bytes(0).unwrap();
            let packet=rmpv::decode::read_value(&mut bytes.as_slice()).unwrap();
            assert_eq!(packet.as_array().unwrap()[0].as_str(),Some("TokenizedGenerateReqInput"));
            send_batch(&sender,batch(&["lookup"],true));
        });
        let lookup=engine.embedding_lookup("lookup".into(),vec![vec![7,8]],Default::default(),std::num::NonZeroUsize::new(2).unwrap()).unwrap();
        first_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(!lookup.completion.is_ready());
        let mut token=request();token.rid="lookup".into();
        assert!(matches!(engine.generate(token).err().unwrap().kind(),io::ErrorKind::AlreadyExists));
        release_tx.send(()).unwrap();
        assert!(omni_native_runtime::task::block_on(lookup.join()).unwrap_err().to_string().contains("worker failed"));
        let mut token=request();token.rid="lookup".into();
        let mut generation=engine.generate(token).unwrap();
        omni_native_runtime::task::block_on(async {
            assert!(generation.next().await.unwrap().unwrap().terminal);
            (&mut generation.completion).await.unwrap().unwrap();
            engine.close().await.unwrap();
        });
        peer.join().unwrap();
        let _=std::fs::remove_file(format!("{root}-in"));let _=std::fs::remove_file(format!("{root}-out"));
    }
    #[test]
    fn dropping_lookup_observer_does_not_close_before_model_reply() {
        let root=format!("/tmp/native-embedding-drop-{}",std::process::id());
        let ingress=format!("ipc://{root}-in");let output=format!("ipc://{root}-out");
        let engine=Arc::new(TokenEngine::bind(&ingress,&output,8,true,1).unwrap());
        let context=zmq::Context::new();let intake=context.socket(zmq::PULL).unwrap();
        intake.set_rcvtimeo(5000).unwrap();intake.connect(&ingress).unwrap();
        let sender=context.socket(zmq::PUSH).unwrap();sender.connect(&output).unwrap();
        let lookup=engine.embedding_lookup("lookup".into(),vec![vec![7]],Default::default(),std::num::NonZeroUsize::new(1).unwrap()).unwrap();
        intake.recv_bytes(0).unwrap();drop(lookup);
        assert!(engine.owner.lookups.lock().unwrap().contains_key("lookup"));
        let closing=engine.clone();
        let complete=omni_native_runtime::io::submit(async move {closing.close().await}).unwrap();
        // No elapsed timeout can substitute for the missing physical reply.
        assert!(!complete.is_ready());
        send_batch(&sender,Value::Array(vec!["EmbeddingLookupReqOutput".into(),"lookup".into(),
            Value::Nil,Value::Map(vec![]),"".into()]));
        omni_native_runtime::task::block_on(complete).unwrap().unwrap();
        assert!(engine.owner.lookups.lock().unwrap().is_empty());
        let _=std::fs::remove_file(format!("{root}-in"));let _=std::fs::remove_file(format!("{root}-out"));
    }
    #[test]
    fn lookup_wire_rejects_opaque_values_and_preserves_large_ids() {
        let encode=|output:Value| {
            let mut bytes=Vec::new();rmpv::encode::write_value(&mut bytes,&Value::Array(vec![
                "EmbeddingLookupReqOutput".into(),"r".into(),Value::Nil,output])).unwrap();bytes
        };
        let valid=Value::Map(vec![("owner".into(),u64::MAX.into())]);
        match wire::scheduler_response(&encode(valid)).unwrap() {
            wire::SchedulerResponse::Embeddings {output,error,..}=>{
                assert_eq!(output["owner"].as_u64(),Some(u64::MAX));assert!(error.is_empty());
            },_=>panic!("wrong lookup response"),
        }
        for bad in [Value::Map(vec![("x".into(),Value::Ext(2,vec![0]))]),
            Value::Map(vec![("x".into(),0.into()),("x".into(),1.into())]),
            Value::Map(vec![("x".into(),Value::F64(f64::NAN))])] {
            assert!(wire::scheduler_response(&encode(bad)).is_err());
        }
        assert!(wire::embedding_lookup("r",vec![vec![-1]],Default::default()).is_err());
        assert!(wire::embedding_lookup("",vec![],Default::default()).is_err());
    }
    #[test]
    fn real_zmq_request_roundtrip() {
        exercise(0);
    }
    #[test]
    fn idle_output_does_not_poison_or_finish_pending_generation() {
        exercise(4);
    }
    #[test]
    fn cancellation_sends_abort_and_joins_terminal() {
        exercise(1);
    }
    #[test]
    fn malformed_output_aborts_and_drains() {
        exercise(2);
    }
    #[test]
    fn admission_failure_retains_first_transport_cause() {
        let root=format!("/tmp/omni-engine-poison-reason-{}",std::process::id());
        let engine=TokenEngine::bind(&format!("ipc://{root}-in"),&format!("ipc://{root}-out"),8,true,1).unwrap();
        engine.owner.poison("original malformed response".into());
        engine.owner.poison("later teardown error".into());
        let failure=engine.generate(request()).err().expect("poisoned owner rejects admission");
        assert_eq!(failure.kind(),io::ErrorKind::BrokenPipe);
        assert!(failure.to_string().contains("original malformed response"));
        assert!(!failure.to_string().contains("later teardown"));
        let failure=engine.embedding_lookup("lookup".into(),vec![vec![1]],serde_json::Map::new(),
            std::num::NonZeroUsize::new(1).unwrap()).err().expect("lookup shares admission owner");
        assert!(failure.to_string().contains("original malformed response"));
        assert!(omni_native_runtime::task::block_on(engine.close()).is_err());
    }
    #[test]
    fn cancellation_preserves_queued_completion_rows() {
        exercise(3);
    }
    #[test]
    fn shutdown_stops_admission_and_waits_for_scheduler_terminal() {
        let root = format!("/tmp/omni-engine-close-{}", std::process::id());
        let input = format!("ipc://{root}-in");
        let output = format!("ipc://{root}-out");
        let engine = TokenEngine::bind(&input, &output, 8, true, 1).unwrap();
        let context = zmq::Context::new();
        let intake = context.socket(zmq::PULL).unwrap();
        intake.set_rcvtimeo(5000).unwrap();
        intake.connect(&input).unwrap();
        let sender = context.socket(zmq::PUSH).unwrap();
        sender.set_sndtimeo(5000).unwrap();
        sender.connect(&output).unwrap();
        let mut generation = engine.generate(request()).unwrap();
        intake.recv_bytes(0).unwrap();
        engine.owner.begin_close();
        assert!(engine.generate(request()).is_err());
        let abort = intake.recv_bytes(0).unwrap();
        let abort = rmpv::decode::read_value(&mut abort.as_slice()).unwrap();
        assert_eq!(abort.as_array().unwrap()[0].as_str(), Some("AbortReq"));
        assert!(!engine.owner.receiver_done.is_set());
        send_batch(&sender, batch(&["req"], true));
        let engine = omni_native_runtime::io::submit(async move {
            tokio::time::timeout(Duration::from_secs(5), async {
                engine.close().await.unwrap();
                assert!(generation.completion.is_ready());
                assert_eq!(
                    (&mut generation.completion)
                        .await
                        .unwrap()
                        .unwrap_err()
                        .kind(),
                    io::ErrorKind::Interrupted
                );
                engine.shutdown_scheduler().await.unwrap();
            })
            .await
            .unwrap();
            engine
        })
        .unwrap()
        .blocking_wait()
        .unwrap();
        let shutdown = intake.recv_bytes(0).unwrap();
        let shutdown = rmpv::decode::read_value(&mut shutdown.as_slice()).unwrap();
        assert_eq!(
            shutdown,
            Value::Array(vec!["ShutdownReq".into(), Value::Nil, Value::Nil,])
        );
        drop(engine);
    }
    #[test]
    fn invalid_tokens_do_not_dispatch() {
        let mut req = request();
        req.input_ids[0] = -1;
        assert!(wire::request(&req, None).is_err());
    }
    #[test]
    fn foreign_or_trailing_response_is_rejected() {
        let value = batch(&["other"], false);
        let mut bytes = Vec::new();
        rmpv::encode::write_value(&mut bytes, &value).unwrap();
        assert!(wire::response(&bytes, "req").is_err());
        bytes.push(0);
        assert!(wire::response(&bytes, "other").is_err());
    }
    #[test]
    fn slow_consumer_does_not_block_sibling_terminal_or_cancel() {
        exercise_slow_consumer(false);
    }
    #[test]
    fn exceeding_response_budget_remains_uncertain_without_blocking_siblings() {
        exercise_slow_consumer(true);
    }
    fn exercise_slow_consumer(over_budget:bool) {
        let root = format!("/tmp/omni-engine-multiplex-{}-{over_budget}", std::process::id());
        let input = format!("ipc://{root}-in");
        let output = format!("ipc://{root}-out");
        let engine = TokenEngine::bind(&input, &output, 1, true, 1).unwrap();
        let context = zmq::Context::new();
        let intake = context.socket(zmq::PULL).unwrap();
        intake.set_rcvtimeo(5000).unwrap();
        intake.connect(&input).unwrap();
        let sender = context.socket(zmq::PUSH).unwrap();
        sender.set_sndtimeo(5000).unwrap();
        sender.connect(&output).unwrap();
        let mut a = request();
        a.rid = "a".into();
        let mut b = request();
        b.rid = "b".into();
        let mut a = engine.generate(a).unwrap();
        let mut b = engine.generate(b).unwrap();
        intake.recv_bytes(0).unwrap();
        intake.recv_bytes(0).unwrap();
        // HWM=1 is deliberately smaller than a's valid response budget.
        // The consumer is paused until both request completions arrive.
        for _ in 0..if over_budget {6}else{4} {send_batch(&sender, batch(&["a"], false));}
        if !over_budget {a.cancel();}
        let abort = intake.recv_bytes(0).unwrap();
        let value = rmpv::decode::read_value(&mut abort.as_slice()).unwrap();
        assert_eq!(value.as_array().unwrap()[1].as_str(), Some("a"));
        b.cancel();
        let abort = intake.recv_bytes(0).unwrap();
        let value = rmpv::decode::read_value(&mut abort.as_slice()).unwrap();
        assert_eq!(value.as_array().unwrap()[1].as_str(), Some("b"));
        send_batch(&sender, batch(&["b", "a"], true));
        let done = omni_native_runtime::io::submit(async move {
            let a_result = tokio::time::timeout(Duration::from_secs(5), &mut a.completion)
                .await
                .unwrap()
                .unwrap();
            let b_result = tokio::time::timeout(Duration::from_secs(5), &mut b.completion)
                .await
                .unwrap()
                .unwrap();
            let mut received=Vec::new();
            while let Some(row)=a.next().await {received.push(row.unwrap().terminal);}
            assert_eq!(received,if over_budget {vec![false;5]}else{vec![false,false,false,false,true]});
            assert_eq!(a.output_uncertain(),over_budget);
            assert!(!b.output_uncertain());
            (a_result, b_result)
        })
        .unwrap()
        .blocking_wait()
        .unwrap();
        assert_eq!(done.0.unwrap_err().kind(), if over_budget {io::ErrorKind::InvalidData}else{io::ErrorKind::Interrupted});
        assert_eq!(done.1.unwrap_err().kind(), io::ErrorKind::Interrupted);
    }
    #[test]
    fn scheduler_rejection_is_scoped_to_one_request() {
        exercise_scheduler_rejection(false, Some(400), false);
    }
    #[test]
    fn queued_abort_without_reason_is_scoped_to_one_request() {
        exercise_scheduler_rejection(true, Some(400), false);
    }
    #[test]
    fn input_preparation_cancellation_preserves_terminal_category() {
        for cancelled in [false, true] {
            exercise_scheduler_rejection(false, Some(499), cancelled);
        }
        exercise_scheduler_rejection(true, Some(400), true);
    }
    #[test]
    fn cancellation_does_not_hide_scheduler_rejection() {
        for status in [Some(400), Some(500), None] {
            exercise_scheduler_rejection(false, status, true);
        }
    }
    #[test]
    fn queued_abort_requires_valid_request_envelope() {
        let valid = vec!["AbortReq".into(), "req".into(), Value::Nil, false.into(), Value::Nil];
        for (index, invalid) in [(1, Value::from("")), (3, Value::from(true)),
            (4, Value::from("invalid reason"))] {
            let mut fields = valid.clone();
            fields[index] = invalid;
            let mut bytes = Vec::new();
            rmpv::encode::write_value(&mut bytes, &Value::Array(fields)).unwrap();
            assert!(wire::scheduler_response(&bytes).is_err());
        }
    }
    fn exercise_scheduler_rejection(omitted_reason:bool, status:Option<u16>, cancelled:bool) {
        let root = format!("/tmp/omni-engine-rejected-{}-{omitted_reason}-{status:?}-{cancelled}", std::process::id());
        let input = format!("ipc://{root}-in");
        let output = format!("ipc://{root}-out");
        let engine = TokenEngine::bind(&input, &output, 8, true, 1).unwrap();
        let context = zmq::Context::new();
        let intake = context.socket(zmq::PULL).unwrap();
        intake.set_rcvtimeo(5000).unwrap();
        intake.connect(&input).unwrap();
        let sender = context.socket(zmq::PUSH).unwrap();
        sender.set_sndtimeo(5000).unwrap();
        sender.connect(&output).unwrap();
        let mut other = request();
        other.rid = "other".into();
        let mut rejected = engine.generate(request()).unwrap();
        let mut accepted = engine.generate(other).unwrap();
        intake.recv_bytes(0).unwrap();
        intake.recv_bytes(0).unwrap();
        if cancelled {
            rejected.cancel();
            intake.recv_bytes(0).unwrap();
        }
        send_batch(
            &sender,
            Value::Array(vec![
                "AbortReq".into(),
                "req".into(),
                Value::Nil,
                false.into(),
                if omitted_reason {Value::Nil}else{Value::Map(vec![
                    ("type".into(), "abort".into()),
                    ("status_code".into(), status.map(Value::from).unwrap_or(Value::Nil)),
                    ("message".into(), "invalid prefill range".into()),
                ])},
            ]),
        );
        send_batch(&sender, batch(&["other"], true));
        let done = omni_native_runtime::io::submit(async move {
            tokio::time::timeout(Duration::from_secs(5), async {
                let expected_cancel = status == Some(499) || omitted_reason;
                let output = rejected.next().await;
                if expected_cancel {assert!(output.is_none());}
                else {assert!(output.unwrap().is_err());}
                assert!(accepted.next().await.unwrap().is_ok());
                let error = (&mut rejected.completion).await.unwrap().unwrap_err();
                assert_eq!(error.kind(), if expected_cancel {io::ErrorKind::Interrupted}
                    else {io::ErrorKind::InvalidData});
                assert!(!rejected.output_uncertain());
                assert!((&mut accepted.completion).await.unwrap().is_ok());
            })
            .await
            .unwrap();
        })
        .unwrap();
        done.blocking_wait().unwrap();
        assert!(!engine.owner.poisoned.load(Ordering::Acquire));
    }
    #[test]
    fn native_metadata_and_output_options_project_without_pickle() {
        let mut req = request();
        req.options = Some(request::SchedulerOptions {
            return_hidden_states: request::HiddenStates::Last,
            bootstrap_host: Some("127.0.0.1".into()),
            bootstrap_port: Some(1234),
            input_extra_infos: Some(
                serde_json::from_value(serde_json::json!({
                "omni_flow":{"prefix_len":16,"extend_len":4}}))
                .unwrap(),
            ),
            ..Default::default()
        });
        let bytes = wire::request(&req, None).unwrap();
        let value = rmpv::decode::read_value(&mut bytes.as_slice()).unwrap();
        let fields = value.as_array().unwrap();
        assert_eq!(fields.len(), 55);
        // SGLang concatenates these with its array('q') output token sequence.
        let Value::Ext(1, ids) = &fields[4] else {panic!("token array extension absent")};
        assert_eq!(&ids[..6], &[0, 0, 0, 2, 0xa1, b'q']);
        assert_eq!(&ids[6..], req.input_ids.iter().flat_map(|id|i64::from(*id).to_ne_bytes()).collect::<Vec<_>>());
        assert_eq!(fields[10].as_i64(), Some(-1));
        assert_eq!(fields[16].as_str(), Some("last"));
        assert_eq!(fields[26].as_u64(), Some(1234));
        assert!(fields[51].is_nil());
        assert!(fields[54].as_map().is_some());
    }
    #[test]
    fn non_speculative_empty_metrics_do_not_hide_terminal_rows() {
        let mut value=batch(&["req"],true);
        let Value::Array(fields)=&mut value else {panic!("batch must be an array")};
        fields.resize(53,Value::Nil);
        for field in &mut fields[40..=45] {*field=Value::Array(vec![]);}
        let encode=|value:&Value| {let mut bytes=vec![];rmpv::encode::write_value(&mut bytes,value).unwrap();bytes};
        assert!(wire::response(&encode(&value),"req").unwrap().1);
        // Optional metrics still reject nonempty cardinality mismatches, and
        // completion-bearing columns never acquire the empty-column exception.
        let Value::Array(fields)=&mut value else {unreachable!()};
        fields[40]=Value::Array(vec![0.into(),0.into()]);
        assert!(wire::response(&encode(&value),"req").is_err());
        let Value::Array(fields)=&mut value else {unreachable!()};
        fields[40]=Value::Array(vec![]);
        fields[3]=Value::Array(vec![]);
        assert!(wire::response(&encode(&value),"req").is_err());
    }
    #[test]
    fn malformed_schema_cannot_complete_request() {
        for value in [
            Value::Array(vec![
                "BatchTokenIDOutput".into(),
                Value::Array(vec!["req".into()]),
                Value::Nil,
                Value::Array(vec![Value::Map(vec![])]),
            ]),
            {
                let mut value = batch(&["req"], true);
                if let Value::Array(fields) = &mut value {
                    fields[3] = Value::Array(vec![Value::Map(vec![])]);
                }
                value
            },
            {
                let mut value = batch(&["req"], true);
                if let Value::Array(fields) = &mut value {
                    fields[5] = Value::Array(vec![]);
                }
                value
            },
        ] {
            let mut bytes = Vec::new();
            rmpv::encode::write_value(&mut bytes, &value).unwrap();
            assert!(wire::batch_response(&bytes).is_err());
        }
    }
    #[test]
    fn correlation_is_retained_until_outbound_submission_finishes() {
        let root = format!("/tmp/omni-engine-send-fence-{}", std::process::id());
        let input = format!("ipc://{root}-in");
        let output = format!("ipc://{root}-out");
        let engine = TokenEngine::bind(&input, &output, 1, true, 1).unwrap();
        let context = zmq::Context::new();
        let sender = context.socket(zmq::PUSH).unwrap();
        sender.set_sndtimeo(5000).unwrap();
        sender.connect(&output).unwrap();
        let mut generation = engine.generate(request()).unwrap();
        // No scheduler input peer exists yet, so native outbound send remains
        // pending. An early terminal may not retire that correlation owner.
        send_batch(&sender, batch(&["req"], true));
        let entry = generation.pending.clone();
        omni_native_runtime::io::submit(async move {
            tokio::time::timeout(Duration::from_secs(5), entry.terminal.wait())
                .await
                .unwrap();
        })
        .unwrap()
        .blocking_wait()
        .unwrap();
        assert!(!generation.completion.is_ready());
        assert!(engine.generate(request()).is_err());
        let intake = context.socket(zmq::PULL).unwrap();
        intake.set_rcvtimeo(5000).unwrap();
        intake.connect(&input).unwrap();
        intake.recv_bytes(0).unwrap();
        omni_native_runtime::io::submit(async move {
            tokio::time::timeout(Duration::from_secs(5), &mut generation.completion)
                .await
                .unwrap()
                .unwrap()
                .unwrap();
        })
        .unwrap()
        .blocking_wait()
        .unwrap();
    }
}

pub mod settlement;

pub mod output_ids;

pub mod emission;

pub mod held_finalizer;

pub mod framework_release;

pub mod input_assembly;
pub mod assembly_fields;
