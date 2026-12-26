//! Owned generate orchestration. No Python executor, iterator, queue or callback
//! is part of this contract. Implementations borrow the existing MM owners and
//! graph emitter; neither token termination nor cancellation proves MM drain.
use crate::{
    accounting::Boundaries,
    admission::{Admission, Lease},
    output::{GenerationFrame, OutputCursor},
    Signal, TokenBackend, TokenEngine, TokenOutput, TokenRequest,
};
use omni_flow_data_flow_v2::{DataFlowError, Result};
use omni_native_runtime::{io::receipt::Receipt, promise::promise};
use std::{
    collections::BTreeMap,
    future::Future,
    sync::{Arc, Mutex},
    time::Instant,
};

pub use omni_native_runtime::metrics::{MetricDigest as TelemetryDigest, WindowedMetricStore};

#[derive(Default)]
pub struct GenerateTelemetry {
    store: WindowedMetricStore,
    inflight_uncached_tokens: std::sync::atomic::AtomicUsize,
}

impl GenerateTelemetry {
    pub fn add_inflight_uncached_tokens(&self, tokens: usize) {
        if tokens > 0 {
            self.inflight_uncached_tokens
                .fetch_add(tokens, std::sync::atomic::Ordering::AcqRel);
        }
    }

    pub fn sub_inflight_uncached_tokens(&self, tokens: usize) {
        if tokens > 0 {
            let _ = self.inflight_uncached_tokens.try_update(
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
                |cur| Some(cur.saturating_sub(tokens)),
            );
        }
    }

    pub fn inflight_uncached_tokens(&self) -> usize {
        self.inflight_uncached_tokens
            .load(std::sync::atomic::Ordering::Acquire)
    }

    pub fn record_request(
        &self,
        is_prefill_stage: bool,
        ttft_ms: Option<f64>,
        tpot_ms: Option<f64>,
        prompt_tokens: usize,
        cached_tokens: usize,
        output_tokens: usize,
    ) {
        let mut samples: Vec<(&'static str, f64)> = Vec::with_capacity(6);
        if let Some(val) = ttft_ms {
            samples.push(("ttft_ms", val));
        }
        if prompt_tokens > 0 {
            samples.push(("input_tokens", prompt_tokens as f64));
        }
        if is_prefill_stage {
            if prompt_tokens > 0 {
                samples.push(("cached_tokens", cached_tokens as f64));
                let hit_pct = (100.0 * (cached_tokens.min(prompt_tokens) as f64))
                    / (prompt_tokens as f64);
                samples.push(("cache_hit_pct", hit_pct));
            }
        } else {
            if let Some(val) = tpot_ms {
                samples.push(("tpot_ms", val));
            }
            if output_tokens > 0 {
                samples.push(("output_tokens", output_tokens as f64));
            }
            if prompt_tokens > 0 && cached_tokens > 0 {
                samples.push(("cached_tokens", cached_tokens as f64));
                let hit_pct = (100.0 * (cached_tokens.min(prompt_tokens) as f64))
                    / (prompt_tokens as f64);
                samples.push(("cache_hit_pct", hit_pct));
            }
        }
        self.store.record_batch(&samples);
    }

    pub fn snapshot_digests(&self) -> BTreeMap<String, TelemetryDigest> {
        let mut digests = self.store.snapshot_digests();
        let live = self.inflight_uncached_tokens() as f64;
        digests.insert(
            omni_native_runtime::limits::INFLIGHT_UNCACHED_TOKENS_METRIC.to_owned(),
            TelemetryDigest {
                n: 1,
                sum: live,
                sum_sq: live * live,
                min: live,
                max: live,
                bins: vec![(omni_native_runtime::metrics::value_to_bin(live), 1)],
            },
        );
        digests
    }

    pub fn snapshot(&self) -> BTreeMap<String, f64> {
        let mut means = self.store.snapshot_means();
        means.insert(
            omni_native_runtime::limits::INFLIGHT_UNCACHED_TOKENS_METRIC.to_owned(),
            self.inflight_uncached_tokens() as f64,
        );
        means
    }
}

pub struct Scheduled {
    pub request: TokenRequest,
    pub boundaries: Boundaries,
}
/// A logical prefill acknowledgement is not a token terminal or a PD handoff.
/// In particular it must not manufacture KV progress from missing history.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeferredReason {
    HistoryMissing,
    AlreadyCached,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Deferred {
    pub request: String,
    pub prefill_len: usize,
    pub reason: DeferredReason,
}
impl Deferred {
    /// Match the existing public output exactly: no tokens, finish reason,
    /// sampling budget or PD prefill/KV prefix fields.
    pub fn fields(&self) -> serde_json::Value {
        serde_json::json!({
            "step": self.prefill_len,
            "prefill_down": true,
            "prefill_defer_reason": match self.reason {
                DeferredReason::HistoryMissing => "history_missing",
                DeferredReason::AlreadyCached => "already_cached",
            },
        })
    }
}
pub enum Prepared {
    /// An empty assembly iterator completes without scheduler IO or a synthetic
    /// prefill acknowledgement. Captured inputs still require activation cleanup.
    Exhausted { request: String },
    Scheduled(Scheduled),
    Deferred(Deferred),
}
impl Prepared {
    fn request(&self) -> &str {
        match self {
            Self::Exhausted { request } => request,
            Self::Scheduled(value) => &value.request.rid,
            Self::Deferred(value) => &value.request,
        }
    }
}
/// The concrete Data Flow/Compute implementation must retain every accepted
/// allocation, copy and publication before awaiting it. Cancellation records a
/// tombstone before signalling allocations which may still be in preparation.
/// consume includes native output writes/publication submission and the existing
/// graph emitter's ACK. finish joins all receipts and physical accesses, including
/// partial preparation and writes accepted before a consume error.
/// Each instance belongs to exactly one start operation. Before prepare has
/// acquired a lease, cancel/finish may only retire that instance's captured
/// inputs; they must not resolve or cancel another activation by session name.
/// Both are also called when admission fails or queued admission is cancelled.
#[derive(Default)]
pub struct CompletedIds {
    pub ids: Option<Vec<i128>>,
    pub hashes: Option<Vec<i128>>,
}
/// Coupled requests share only cancellation, never admission or MM ownership.
/// The same signal is observed by each original generate owner, including while
/// preparing resources or waiting for output ACKs.
#[derive(Clone)]
pub struct Cancellation(Arc<Signal>);
impl Default for Cancellation { fn default()->Self {Self(Arc::new(Signal::new()))} }
impl Cancellation {
    pub fn cancel(&self) {self.0.trigger();}
    pub fn is_cancelled(&self)->bool {self.0.is_set()}
}
pub trait Lifecycle: Send + Sync + 'static {
    fn cancellation(&self)->Option<Cancellation> {None}
    fn prepare(&self, lease: &Arc<Lease>) -> impl Future<Output = Result<Prepared>> + Send;
    /// Advance assembly within the same graph activation after scheduler IO for
    /// the previous round has drained. Implementations must retain or settle its
    /// accepted MM receipts before replacing round state. None ends assembly;
    /// finish remains the single activation-wide physical completion fence.
    fn prepare_next(&self, _lease: &Arc<Lease>) -> impl Future<Output = Result<Option<Prepared>>> + Send {
        async { Ok(None) }
    }
    /// Ingest native metadata/receipts for every response, including cancelled
    /// drain. This must not emit business output or require graph consumer ACKs.
    fn completed_rows(
        &self,
        output: &TokenOutput,
    ) -> impl Future<Output = Result<Option<usize>>> + Send;
    /// Read only completed callback slices from the original prepared stream.
    /// Resource receipts are ingested first, including on the cancellation path.
    fn completed_ids(&self, _output: &TokenOutput, _start: usize, _count: usize) -> impl Future<Output = Result<CompletedIds>> + Send {
        async { Ok(CompletedIds::default()) }
    }
    /// A business trigger stops sampling successfully. The owner still aborts
    /// and drains scheduler IO, ingests trailing receipts, and runs finish(false).
    fn stop_after_output(&self) -> impl Future<Output = bool> + Send { async { false } }
    fn on_submitted(&self) -> impl Future<Output = Result<()>> + Send { async { Ok(()) } }
    fn consume(&self, frame: GenerationFrame) -> impl Future<Output = Result<()>> + Send;
    /// Non-blocking observation hook for prefill compute calibration (shared
    /// across SGLang, TokenSpeed, and any future token engine).
    fn observe_prefill_compute(
        &self,
        _prefix_tokens: usize,
        _extend_tokens: usize,
        _compute_us: f64,
        _active_inflight: usize,
    ) {}
    /// Cached completion describes the leased snapshot, not a new publication
    /// acknowledgement. Submit pending work before delivery; prepare_next/finish
    /// must join its receipts, including delivery failure and cancellation.
    /// Do not retire activation resources while assembly may continue. The
    /// emitter keeps its ACK contract; missing history proves no materialized KV.
    fn consume_deferred(&self, frame: Deferred) -> impl Future<Output = Result<()>> + Send;
    fn cancel(&self) -> impl Future<Output = Result<()>> + Send;
    fn finish(&self, cancelled: bool) -> impl Future<Output = Result<()>> + Send;
}
#[derive(Debug)]
pub struct Failure {
    pub errors: Vec<Arc<DataFlowError>>,
    /// Cleanup uncertainty keeps admission closed; it is not an ordinary model
    /// error with a confirmed backend/resource fence.
    pub quarantined: bool,
}
type Outcome = std::result::Result<(), Arc<Failure>>;
/// Catch construction as well as polling inside the supplied async block. A
/// panic is not proof of physical completion; preserve it as quarantine even
/// when a later cleanup hook reports success. Accepted scheduler IO is drained
/// by stream's ordinary error path instead of dropping the entire stream.
fn lifecycle_call<T>(
    stage: &'static str,
    future: impl Future<Output = Result<T>>,
) -> impl Future<Output = Result<T>> {
    // Each lifecycle can own a large composed preparation Future. Keep that
    // state behind one stable allocation before nesting it in catch_unwind
    // and the concurrent cancellation driver; inline debug poll frames can
    // otherwise exhaust a native worker stack before the first IO await.
    let future = Box::pin(future);
    async move { omni_native_runtime::task::catch_unwind(future)
        .await
        .unwrap_or_else(|()| {
            Err(DataFlowError::Quarantined(format!(
                "generate lifecycle {stage} panicked"
            )))
        })
    }
}
/// Optional observation only: the counter distinguishes repeated calls with
/// the same request ID. It never participates in admission or resource lookup.
pub struct GenerateTrace { id:u64, request:String, session:String, scope:&'static str }
impl GenerateTrace {
    pub fn enabled()->bool {
        use std::sync::OnceLock;
        static ENABLED:OnceLock<bool>=OnceLock::new();
        // Lifecycle-only tracing keeps per-RPC/pool polling diagnostics disabled.
        *ENABLED.get_or_init(||matches!(std::env::var("OMNI_FLOW_RPC_STAGE_DIAGNOSTICS").as_deref(),Ok("1"|"lifecycle")))
    }
    pub fn new(request:&str,session:&str,scope:&'static str)->Option<Self> {
        use std::sync::atomic::{AtomicU64,Ordering};
        static NEXT:AtomicU64=AtomicU64::new(1);
        if !Self::enabled() {return None;}
        Some(Self {id:NEXT.fetch_add(1,Ordering::Relaxed),request:request.into(),session:session.into(),scope})
    }
    pub fn mark(&self,phase:&str) {
        self.details(phase, serde_json::Value::Null);
    }
    pub fn details(&self,phase:&str,details:serde_json::Value) {
        use std::io::Write;
        let timestamp=omni_flow_data_flow_v2::service::observability::monotonic_ns();
        // Format before writing: serde's Display otherwise emits fragments,
        // which interleave with Python logging to this same worker stderr.
        let line=format!("[detail.llm.generate] {}\n",serde_json::json!({
            "pid":std::process::id(),"call":self.id,"request":self.request,"session":self.session,
            "scope":self.scope,"phase":phase,"details":details,"monotonic_ns":timestamp,"is_completion_proof":false}));
        let _=std::io::stderr().write_all(line.as_bytes());
    }
    /// The outputs-only mode records bounded owner/view counters without the
    /// per-forward stage trace or tensor payloads. It is observation only.
    pub fn output_diagnostics_enabled()->bool {
        use std::sync::OnceLock;
        static ENABLED:OnceLock<bool>=OnceLock::new();
        *ENABLED.get_or_init(||matches!(std::env::var("OMNI_FLOW_RPC_STAGE_DIAGNOSTICS").as_deref(),Ok("1"|"outputs")))
    }
    /// Default-off scalar observation of an existing request boundary. No
    /// request registry, wakeup, IO fence or lifetime is owned by this trace.
    pub fn request_event(phase:&str,rid:&str,entry:Option<u64>,input_len:Option<usize>) {
        if !Self::output_diagnostics_enabled() {return;}
        Self::output_event(phase,serde_json::json!({"rid":rid,"entry":entry,"input_len":input_len,
            "thread":format!("{:?}",std::thread::current().id()),
            "thread_cpu_ns":omni_flow_data_flow_v2::service::observability::thread_cpu_ns()}));
    }
    pub fn output_event(phase:&str,details:serde_json::Value) {
        if !Self::output_diagnostics_enabled(){return;}
        use std::io::Write;
        let line=format!("[detail.llm.prepared_output] {}\n",serde_json::json!({
            "pid":std::process::id(),"phase":phase,"details":details,"is_completion_proof":false,
            "monotonic_ns":omni_flow_data_flow_v2::service::observability::monotonic_ns()}));
        let _=std::io::stderr().write_all(line.as_bytes());
    }
}
struct Control {
    trace:Option<GenerateTrace>,
    pid: u32,
    cancel: Arc<Signal>,
    coupled: bool,
    scheduler: Mutex<Option<crate::GenerationCancellation>>,
}
pub struct Operation {
    control: Arc<Control>,
    receipt: Receipt<Outcome>,
}
impl Operation {
    pub fn cancel(&self) -> Result<()> {
        if self.control.pid != std::process::id() {
            return Err(DataFlowError::Invalid(
                "generate operation inherited across fork".into(),
            ));
        }
        self.control.cancel.trigger();
        if let Some(scheduler) = self.control.scheduler.lock().unwrap().as_ref() {
            scheduler.cancel();
        }
        Ok(())
    }
    /// Observe cancellation before physical completion. Dependent business
    /// operations may signal peers immediately, then still join every owner.
    pub async fn cancelled(&self) {
        self.control.cancel.wait().await;
    }
    /// Dropping this observer never drops accepted IO. The caller may rejoin the
    /// same cached receipt; framework Tmp retirement remains a separate fence.
    pub async fn join(&self) -> Outcome {
        self.receipt
            .observe(true)
            .await
            .map_err(|error| {
                Arc::new(Failure {
                    errors: vec![Arc::new(DataFlowError::Quarantined(error.to_string()))],
                    quarantined: true,
                })
            })?
            .ok_or_else(|| {
                Arc::new(Failure {
                    errors: vec![Arc::new(DataFlowError::Quarantined(
                        "generate completion absent".into(),
                    ))],
                    quarantined: true,
                })
            })?
    }
}
impl Drop for Operation {
    fn drop(&mut self) {
        let _ = self.cancel();
    }
}
#[derive(Clone)]
pub struct GenerateOwner {
    engine: Arc<dyn TokenBackend>,
    admission: Admission,
    telemetry: Arc<GenerateTelemetry>,
    active_prefills: Arc<std::sync::atomic::AtomicUsize>,
}
struct PrefillInflightGuard {
    counter: Arc<std::sync::atomic::AtomicUsize>,
    telemetry: Arc<GenerateTelemetry>,
    uncached_tokens: usize,
    observed_inflight: usize,
}
impl PrefillInflightGuard {
    fn enter(
        counter: &Arc<std::sync::atomic::AtomicUsize>,
        telemetry: &Arc<GenerateTelemetry>,
        uncached_tokens: usize,
    ) -> Self {
        let observed_inflight = counter.fetch_add(1, std::sync::atomic::Ordering::AcqRel) + 1;
        telemetry.add_inflight_uncached_tokens(uncached_tokens);
        Self {
            counter: counter.clone(),
            telemetry: telemetry.clone(),
            uncached_tokens,
            observed_inflight,
        }
    }
    fn observed_inflight(&self) -> usize {
        self.observed_inflight
    }
}
impl Drop for PrefillInflightGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
        self.telemetry
            .sub_inflight_uncached_tokens(self.uncached_tokens);
    }
}
impl GenerateOwner {
    pub fn new(engine: Arc<TokenEngine>, admission: Admission) -> Self {
        Self {
            engine,
            admission,
            telemetry: Arc::new(GenerateTelemetry::default()),
            active_prefills: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        }
    }
    pub fn with_backend(engine: Arc<dyn TokenBackend>, admission: Admission) -> Self {
        Self {
            engine,
            admission,
            telemetry: Arc::new(GenerateTelemetry::default()),
            active_prefills: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        }
    }
    pub fn with_telemetry(
        engine: Arc<dyn TokenBackend>,
        admission: Admission,
        telemetry: Arc<GenerateTelemetry>,
    ) -> Self {
        Self {
            engine,
            admission,
            telemetry,
            active_prefills: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        }
    }
    pub fn start<L: Lifecycle>(
        &self,
        session: String,
        request: String,
        lifecycle: Arc<L>,
    ) -> Result<Operation> {
        self.engine
            .check_process()
            .map_err(|e| DataFlowError::Invalid(e.to_string()))?;
        if session.is_empty() || request.is_empty() {
            return Err(DataFlowError::Invalid("generate identity is empty".into()));
        }
        let cancellation=lifecycle.cancellation();
        let control = Arc::new(Control {
            coupled:cancellation.is_some(),
            trace:GenerateTrace::new(&request,&session,"generate"),
            pid: std::process::id(),
            cancel: cancellation.map_or_else(||Arc::new(Signal::new()),|signal|signal.0),
            scheduler: Mutex::new(None),
        });
        let (complete, pending) = promise();
        let operation = Operation {
            control: control.clone(),
            receipt: Receipt::new(pending),
        };
        let owner = self.clone();
        if let Some(trace)=&control.trace {trace.mark("submitted");}
        // Preparation and output consumption include CPU metadata work. Keep
        // those continuations off IO readiness workers; native IO adapters
        // retain their own reactor and original physical completion fences.
        omni_native_runtime::task::submit_in_domain(async move {
            let result = owner
                .run(session, request, lifecycle.clone(), control.clone())
                .await;
            if result.as_ref().is_err_and(|failure| failure.quarantined) {
                // Admission poisoning prevents reuse, but does not retain
                // captured inputs or provider backing. An uncertain fence must
                // keep the original owner alive even after observers disappear.
                // No alternate resource registry or completion is invented.
                std::mem::forget(lifecycle);
            }
            complete.resolve(result);
        })
        .map_err(|error| DataFlowError::Invalid(error.to_string()))?;
        Ok(operation)
    }
    async fn run<L: Lifecycle>(
        &self,
        session: String,
        request: String,
        lifecycle: Arc<L>,
        control: Arc<Control>,
    ) -> Outcome {
        if let Some(trace)=&control.trace {trace.mark("run_begin");}
        let reservation = tokio::select! {
            biased;
            _ = control.cancel.wait() => Err(DataFlowError::Cancelled),
            value = self.admission.acquire(session, request.clone()) => value,
        };
        if let Some(trace)=&control.trace {trace.mark(if reservation.is_ok() {"admitted"}else{"admission_failed"});}
        let mut reservation = match reservation {
            Ok(reservation) => reservation,
            Err(error) => {
                // Notify dependent operations before draining captured inputs.
                // This is this operation's signal, never the previous session
                // occupant's admission lease or scheduler cancellation.
                control.cancel.trigger();
                // Admission has not transferred a lease to this operation.
                // Captured inputs can nevertheless already own physical IO.
                // Join their lifecycle without cancelling/poisoning the prior
                // activation occupying this session's admission lane.
                let (cancel, finish) = tokio::join!(
                    lifecycle_call("cancel before admission", async {
                        lifecycle.cancel().await
                    }),
                    lifecycle_call("finish before admission", async {
                        lifecycle.finish(true).await
                    }),
                );
                let finish_quarantined = finish.as_ref().is_err_and(|error| {
                    !matches!(
                        error,
                        DataFlowError::Exhausted(_) | DataFlowError::OperationFailed(_)
                    )
                });
                let quarantined = cancel.is_err()
                    || finish_quarantined
                    || matches!(&error, DataFlowError::Quarantined(_));
                let mut errors = vec![Arc::new(error)];
                errors.extend(cancel.err().into_iter().chain(finish.err()).map(Arc::new));
                return Err(Arc::new(Failure {
                    errors,
                    quarantined,
                }));
            }
        };
        let lease = reservation.adopt();
        let work_done = Signal::new();
        let work = async {
            let mut errors = Vec::new();
            let mut first = true;
            while !control.cancel.is_set() && !lease.status().cancelled {
                let epoch = match self.admission.begin_allocation(&lease) {
                    Ok(epoch) => epoch,
                    Err(error) => { errors.push(Arc::new(error)); break; }
                };
                if let Some(trace)=&control.trace {trace.mark("prepare_begin");}
                let prepared = if first {
                    first = false;
                    lifecycle_call("prepare", async { lifecycle.prepare(&lease).await.map(Some) }).await
                } else {
                    lifecycle_call("prepare next", async { lifecycle.prepare_next(&lease).await }).await
                };
                if let Some(trace)=&control.trace {trace.mark(if prepared.is_ok() {"prepare_returned"}else{"prepare_failed"});}
                epoch.finish();
                let prepared = match prepared {
                    Ok(Some(prepared)) => prepared,
                    Ok(None) => break,
                    Err(error) => { errors.push(Arc::new(error)); break; }
                };
                if prepared.request() != request {
                    errors.push(Arc::new(DataFlowError::Invalid(
                        "prepared request identity changed".into(),
                    )));
                    break;
                }
                if control.cancel.is_set() || lease.status().cancelled { break; }
                let result = match prepared {
                    Prepared::Exhausted { .. } => break,
                    Prepared::Scheduled(prepared) => self.stream(prepared, &*lifecycle, &control).await,
                    Prepared::Deferred(frame) => lifecycle_call("deferred output", async {
                        lifecycle.consume_deferred(frame).await
                    }).await,
                };
                if let Err(error) = result {
                    errors.push(Arc::new(error));
                    break;
                }
            }
            if !errors.is_empty() {
                control.cancel.trigger();
            }
            let cancelled = control.cancel.is_set() || lease.status().cancelled;
            let cleanup =
                lifecycle_call("finish", async { lifecycle.finish(cancelled).await }).await;
            if let Some(trace)=&control.trace {trace.details("lifecycle_finish_returned",serde_json::json!({"failed":cleanup.is_err()}));}
            work_done.trigger();
            (errors, cleanup)
        };
        // Cancellation progresses beside preparation, a blocked graph ACK and
        // cleanup. It never drops those Futures or their physical ownership.
        let cancellation = async {
            tokio::select! {
                biased;
                _=async {
                    tokio::select! {
                        _=control.cancel.wait()=>{},
                        _=lease.wait_cancelled()=>{},
                    }
                }=>{
                    // Direct admission cancellation must wake blocked prepare,
                    // graph delivery and scheduler waits just like Operation.
                    control.cancel.trigger();
                    if let Some(scheduler)=control.scheduler.lock().unwrap().as_ref() {scheduler.cancel();}
                    let admission=self.admission.cancel(&lease.session,&lease.request);
                    let resource=lifecycle_call("cancel", async { lifecycle.cancel().await }).await;
                    (admission.err(),resource.err())
                },
                _=work_done.wait()=>(None,None),
            }
        };
        let ((mut errors, cleanup), (admission_error, cancel_error)) =
            tokio::join!(work, cancellation);
        if let Some(trace)=&control.trace {trace.mark("cancellation_observer_returned");}
        // Propagate a failed physical fence to peers after this operation's
        // callback pump has stopped: do not call Cancel after Finish locally.
        if cleanup.is_err() && control.coupled {control.cancel.trigger();}
        let cleanup_quarantined = cleanup.as_ref().is_err_and(|error| {
            !matches!(
                error,
                DataFlowError::Exhausted(_) | DataFlowError::OperationFailed(_)
            )
        });
        let quarantined = cleanup_quarantined
            || admission_error.is_some()
            || cancel_error.is_some()
            || errors
                .iter()
                .any(|error| matches!(error.as_ref(), DataFlowError::Quarantined(_)));
        errors.extend(
            cleanup
                .err()
                .into_iter()
                .chain(admission_error)
                .chain(cancel_error)
                .map(Arc::new),
        );
        if control.cancel.is_set() && errors.is_empty() {
            errors.push(Arc::new(DataFlowError::Cancelled));
        }
        if quarantined {
            if let Err(error) = self.admission.poison(&lease) {
                errors.push(Arc::new(error));
            }
        }
        // Wake framework observers even on failure, matching the existing
        // admission contract. Poison still prevents release or a successor;
        // the framework must inspect it before attempting Tmp retirement.
        if let Err(error) = self.admission.backend_done(&lease, true) {
            errors.push(Arc::new(error));
            return Err(Arc::new(Failure {
                errors,
                quarantined: true,
            }));
        }
        if let Some(trace)=&control.trace {trace.mark("backend_done");}
        if errors.is_empty() {
            Ok(())
        } else {
            Err(Arc::new(Failure {
                errors,
                quarantined,
            }))
        }
    }
    async fn stream<L: Lifecycle>(
        &self,
        prepared: Scheduled,
        lifecycle: &L,
        control: &Control,
    ) -> Result<()> {
        let is_prefill_stage =
            prepared.boundaries.prefill_role || prepared.boundaries.prefill_only;
        let stream_started_at = Instant::now();
        let mut first_token_at: Option<Instant> = None;
        let mut last_token_at: Option<Instant> = None;
        let mut observed_prompt_tokens: usize = prepared.boundaries.prefill;
        let mut observed_cached_tokens: usize = 0;
        let mut observed_output_tokens: usize = 0;
        let uncached_prefill_tokens = prepared
            .boundaries
            .prefill
            .saturating_sub(prepared.boundaries.verified_kv);
        let mut cursor = OutputCursor::new(prepared.boundaries)
            .map_err(|e| DataFlowError::Invalid(e.to_string()))?;
        let mut prefill_guard = Some(PrefillInflightGuard::enter(
            &self.active_prefills,
            &self.telemetry,
            uncached_prefill_tokens,
        ));
        let inflight_at_prefill = prefill_guard
            .as_ref()
            .map_or(1, PrefillInflightGuard::observed_inflight);
        if let Some(trace)=&control.trace {trace.mark("scheduler_submit");}
        let mut generation = self
            .engine
            .generate(prepared.request)
            .map_err(|e| DataFlowError::Invalid(e.to_string()))?;
        let engine_submitted_at = Instant::now();
        {
            let mut scheduler = control.scheduler.lock().unwrap();
            *scheduler = Some(generation.cancellation());
            if control.cancel.is_set() {
                generation.cancel();
            }
        }
        let mut failure = None;
        let mut draining = false;
        let mut business_stopped = false;
        let mut first_output = true;
        use crate::stream_timing::{measure, Stage, StreamTiming};
        let mut timing=control.trace.as_ref().map(StreamTiming::new);
        if !control.cancel.is_set() {
            if let Err(error) = lifecycle_call("on_submitted", async { lifecycle.on_submitted().await }).await {
                failure = Some(error);
                generation.cancel();
                draining = true;
            } else if control.cancel.is_set() {
                generation.cancel();
                draining = true;
            }
        } else {
            draining = true;
        }
        loop {
            let output = if draining {
                measure(&mut timing,Stage::Next,generation.next()).await
            } else {
                tokio::select! {
                    biased;
                    _=control.cancel.wait()=>{generation.cancel();draining=true;continue;},
                    value=measure(&mut timing,Stage::Next,generation.next())=>value,
                }
            };
            let Some(output) = output else {
                break;
            };
            if let Some(timing)=&mut timing {timing.response(draining);}
            if first_output {if let Some(trace)=&control.trace {trace.mark("first_scheduler_response");}}
            let result = async {
                let output = output.map_err(|e| DataFlowError::Invalid(e.to_string()))?;
                let completed = measure(&mut timing,Stage::Receipts,lifecycle_call("output receipts", async {
                    lifecycle.completed_rows(&output).await
                })).await?;
                if draining || control.cancel.is_set() {
                    return Ok(());
                }
                if let Some(message) = crate::output::abort_message(&output)
                    .map_err(|e| DataFlowError::Invalid(e.to_string()))?
                {
                    return Err(DataFlowError::Invalid(message));
                }
                let (start, count) = cursor.sample_range(&output)
                    .map_err(|e| DataFlowError::Invalid(e.to_string()))?;
                if let Some(timing)=&mut timing {timing.rows(count);}
                let ids = measure(&mut timing,Stage::Ids,lifecycle_call("completed output IDs", async {
                    lifecycle.completed_ids(&output, start, count).await
                })).await?;
                let frame = measure(&mut timing,Stage::Cursor,async {cursor
                    .consume_completed(output, completed, ids.ids.as_deref(), ids.hashes.as_deref())
                    .map_err(|e| DataFlowError::Invalid(e.to_string()))}).await?;
                if frame.prompt_tokens > 0 {
                    observed_prompt_tokens = frame.prompt_tokens;
                }
                observed_cached_tokens = frame.cached_tokens;
                let frame_tokens = frame.token_ids.len();
                if frame_tokens > 0 || first_token_at.is_none() {
                    let now = Instant::now();
                    if first_token_at.is_none() {
                        first_token_at = Some(now);
                        prefill_guard.take();
                    }
                    if frame_tokens > 0 {
                        last_token_at = Some(now);
                        observed_output_tokens = observed_output_tokens.saturating_add(frame_tokens);
                    }
                }
                if !control.cancel.is_set() {
                    if first_output {if let Some(trace)=&control.trace {trace.mark("first_delivery_begin");}}
                    measure(&mut timing,Stage::Consume,lifecycle_call("output", async { lifecycle.consume(frame).await })).await?;
                    if first_output {if let Some(trace)=&control.trace {trace.mark("first_delivery_returned");}}
                    if measure(&mut timing,Stage::Stop,lifecycle_call("output stop policy", async { Ok(lifecycle.stop_after_output().await) })).await? {
                        business_stopped = true;
                        generation.cancel();
                        draining = true;
                    }
                }
                Ok::<_, DataFlowError>(())
            }
            .await;
            first_output = false;
            if let Err(error) = result {
                // Keep an earlier failure, but never hide later physical
                // uncertainty behind an ordinary output/cancellation error.
                if matches!(&error, DataFlowError::Quarantined(_)) || failure.is_none() {
                    failure = Some(error);
                }
                control.cancel.trigger();
                generation.cancel();
                draining = true;
            }
        }
        // Token terminal only fences the scheduler. Lifecycle.finish below is
        // still mandatory for history/KV/temporary writes and publication ACKs.
        let terminal = measure(&mut timing,Stage::Terminal,&mut generation.completion).await.ok_or_else(|| {
            DataFlowError::Quarantined("scheduler completion owner stopped".into())
        })?;
        control.scheduler.lock().unwrap().take();
        if failure.is_none() && !control.cancel.is_set() {
            if let Some(first_at) = first_token_at {
                let ttft_ms = Some(first_at.saturating_duration_since(stream_started_at).as_secs_f64() * 1000.0);
                let tpot_ms = if !is_prefill_stage && observed_output_tokens > 1 {
                    last_token_at.map(|last_at| {
                        (last_at.saturating_duration_since(first_at).as_secs_f64() * 1000.0)
                            / ((observed_output_tokens - 1) as f64)
                    })
                } else {
                    None
                };
                self.telemetry.record_request(
                    is_prefill_stage,
                    ttft_ms,
                    tpot_ms,
                    observed_prompt_tokens,
                    observed_cached_tokens,
                    observed_output_tokens,
                );
                if let Some(ttft_ms_val) = ttft_ms {
                    let extend_tokens = observed_prompt_tokens.saturating_sub(observed_cached_tokens);
                    let compute_us = first_at
                        .saturating_duration_since(engine_submitted_at)
                        .as_secs_f64()
                        * 1_000_000.0;
                    if extend_tokens > 0
                        && (is_prefill_stage || observed_output_tokens > 0)
                        && ttft_ms_val > 0.0
                        && compute_us > 0.0
                    {
                        lifecycle.observe_prefill_compute(
                            observed_cached_tokens,
                            extend_tokens,
                            compute_us,
                            inflight_at_prefill,
                        );
                    }
                }
            }
        }
        if generation.output_uncertain() {
            if let Some(timing)=&mut timing {timing.outcome("uncertain");}
            return Err(DataFlowError::Quarantined(format!(
                "scheduler output receipts were lost or invalid: {}; terminal={terminal:?}",
                failure
                    .as_ref()
                    .map(ToString::to_string)
                    .unwrap_or_default(),
            )));
        }
        if let Some(error) = failure {
            if let Some(timing)=&mut timing {timing.outcome("failed");}
            return Err(error);
        }
        let result=match terminal {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {
                if business_stopped && !control.cancel.is_set() { Ok(()) }
                else { Err(DataFlowError::Cancelled) }
            }
            Err(error) => Err(DataFlowError::Invalid(error.to_string())),
        };
        if let Some(timing)=&mut timing {timing.outcome(if result.is_ok() {"completed"}else{"failed"});}
        result
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    include!("generate_domain_tests.rs");
    #[test]
    fn lifecycle_boundary_does_not_inline_large_preparation_state() {
        let payload=[7u8;256*1024];
        let future=lifecycle_call("large preparation",async move {
            assert_eq!(std::hint::black_box(&payload)[payload.len()-1],7);
            Ok(())
        });
        // The wrapper is nested in panic capture and cancellation polling.
        // Its size must depend on the owner pointer, not the captured payload.
        assert!(std::mem::size_of_val(&future)<256);
        omni_native_runtime::task::block_on(future).unwrap();
    }
    struct Probe {
        consume_enter: Signal,
        consume_release: Signal,
        finish_enter: Signal,
        finish_release: Signal,
        cancel_calls: AtomicUsize,
        observed_rows: AtomicUsize,
        fail_finish: bool,
    }
    impl Lifecycle for Probe {
        async fn prepare(&self, _lease: &Arc<Lease>) -> Result<Prepared> {
            Ok(Prepared::Scheduled(Scheduled {
                request: crate::tests::request(),
                boundaries: Boundaries {
                    prefill: 2,
                    page_size: 2,
                    verified_kv: 0,
                    lookahead: 0,
                    intermediate: false,
                    prefill_role: false,
                    prefill_only: false,
                    suppress_sample: false,
                },
            }))
        }
        async fn completed_rows(&self, _output: &TokenOutput) -> Result<Option<usize>> {
            self.observed_rows.fetch_add(1, Ordering::SeqCst);
            Ok(None)
        }
        async fn consume(&self, _frame: GenerationFrame) -> Result<()> {
            self.consume_enter.trigger();
            self.consume_release.wait().await;
            Ok(())
        }
        async fn consume_deferred(&self, _frame: Deferred) -> Result<()> {
            unreachable!("scheduler probe cannot defer")
        }
        async fn cancel(&self) -> Result<()> {
            self.cancel_calls.fetch_add(1, Ordering::SeqCst);
            self.consume_release.trigger();
            Ok(())
        }
        async fn finish(&self, _cancelled: bool) -> Result<()> {
            self.finish_enter.trigger();
            self.finish_release.wait().await;
            if self.fail_finish {
                Err(DataFlowError::Quarantined(
                    "injected cleanup uncertainty".into(),
                ))
            } else {
                Ok(())
            }
        }
    }
    struct SequentialProbe {
        base: Probe,
        next_enter: Signal,
        next_release: Signal,
        next_calls: AtomicUsize,
        finish_calls: AtomicUsize,
        fail_next: bool,
        deferred_first: bool,
    }
    impl Lifecycle for SequentialProbe {
        async fn prepare(&self, lease: &Arc<Lease>) -> Result<Prepared> {
            if self.deferred_first {
                Ok(Prepared::Deferred(Deferred {request: "req".into(), prefill_len: 2, reason: DeferredReason::AlreadyCached}))
            } else { self.base.prepare(lease).await }
        }
        async fn prepare_next(&self, lease: &Arc<Lease>) -> Result<Option<Prepared>> {
            if self.next_calls.fetch_add(1, Ordering::SeqCst) != 0 { return Ok(None); }
            self.next_enter.trigger();
            self.next_release.wait().await;
            if self.fail_next { return Err(DataFlowError::Invalid("second preparation failed".into())); }
            self.base.prepare(lease).await.map(Some)
        }
        async fn completed_rows(&self, output: &TokenOutput) -> Result<Option<usize>> { self.base.completed_rows(output).await }
        async fn consume(&self, frame: GenerationFrame) -> Result<()> { self.base.consume(frame).await }
        async fn consume_deferred(&self, _: Deferred) -> Result<()> {
            assert!(self.deferred_first);
            assert_eq!(self.finish_calls.load(Ordering::SeqCst), 0);
            Ok(())
        }
        async fn cancel(&self) -> Result<()> {
            self.next_release.trigger();
            self.base.cancel().await
        }
        async fn finish(&self, cancelled: bool) -> Result<()> {
            self.finish_calls.fetch_add(1, Ordering::SeqCst);
            self.base.finish(cancelled).await
        }
    }
    fn exercise_sequential(cancel: bool, fail_next: bool, deferred_first: bool, admission_cancel: bool) {
        let root = format!("/tmp/generate-sequential-{}-{cancel}-{fail_next}-{deferred_first}-{admission_cancel}", std::process::id());
        let input = format!("ipc://{root}-in");
        let output = format!("ipc://{root}-out");
        let context = zmq::Context::new();
        let intake = context.socket(zmq::PULL).unwrap();
        intake.set_rcvtimeo(5000).unwrap();
        intake.connect(&input).unwrap();
        let sender = context.socket(zmq::PUSH).unwrap();
        sender.set_sndtimeo(5000).unwrap();
        sender.connect(&output).unwrap();
        let rounds = (if cancel || fail_next { 1 } else { 2 }) - usize::from(deferred_first);
        let peer = std::thread::spawn(move || {
            for _ in 0..rounds {
                intake.recv_bytes(0).unwrap();
                let mut bytes = Vec::new();
                rmpv::encode::write_value(&mut bytes, &crate::tests::batch(&["req"], true)).unwrap();
                sender.send(bytes, 0).unwrap();
            }
        });
        let engine = Arc::new(TokenEngine::bind(&input, &output, 4, true, 1).unwrap());
        let admission = Admission::default();
        let owner = GenerateOwner::new(engine.clone(), admission.clone());
        let lifecycle = Arc::new(SequentialProbe {
            base: Probe {
                consume_enter: Signal::new(), consume_release: Signal::new(),
                finish_enter: Signal::new(), finish_release: Signal::new(),
                cancel_calls: AtomicUsize::new(0), observed_rows: AtomicUsize::new(0), fail_finish: false,
            },
            next_enter: Signal::new(), next_release: Signal::new(),
            next_calls: AtomicUsize::new(0), finish_calls: AtomicUsize::new(0), fail_next, deferred_first,
        });
        lifecycle.base.consume_release.trigger();
        let operation = owner.start("s".into(), "req".into(), lifecycle.clone()).unwrap();
        omni_native_runtime::task::block_on(async move {
            let test = async move {
                lifecycle.next_enter.wait().await;
                assert!(!lifecycle.base.finish_enter.is_set());
                assert!(admission.try_acquire("s", "next").unwrap().is_none());
                if cancel {
                    if admission_cancel { admission.cancel("s", "req").unwrap(); }
                    else { operation.cancel().unwrap(); }
                }
                else { lifecycle.next_release.trigger(); }
                lifecycle.base.finish_enter.wait().await;
                assert!(admission.try_acquire("s", "next").unwrap().is_none());
                assert_eq!(lifecycle.base.observed_rows.load(Ordering::SeqCst), rounds);
                lifecycle.base.finish_release.trigger();
                let result = operation.join().await;
                if cancel || fail_next { assert!(!result.unwrap_err().quarantined); }
                else { result.unwrap(); }
                assert_eq!(lifecycle.finish_calls.load(Ordering::SeqCst), 1);
                admission.begin_framework_release("s", "req").await.unwrap().unwrap();
                assert!(admission.framework_done("s", "req").unwrap());
                engine.close().await.unwrap();
            };
            assert!(omni_native_runtime::io::observe(test, Some(std::time::Duration::from_secs(10))).await.unwrap().is_some());
        });
        peer.join().unwrap();
    }
    #[test]
    fn sequential_generations_share_admission_and_finish_once() { exercise_sequential(false, false, false, false); }
    #[test]
    fn cancellation_during_next_preparation_drains_before_release() { exercise_sequential(true, false, false, false); }
    #[test]
    fn admission_cancellation_wakes_next_preparation_before_physical_release() {
        exercise_sequential(true, false, false, true);
    }
    #[test]
    fn next_preparation_failure_finishes_original_activation() { exercise_sequential(false, true, false, false); }
    #[test]
    fn cached_round_does_not_finish_activation_before_next_generation() { exercise_sequential(false, false, true, false); }
    #[test]
    fn cancellation_between_cached_and_scheduled_rounds_sends_no_scheduler_request() { exercise_sequential(true, false, true, false); }
    struct EmptyProbe { base: Probe }
    impl Lifecycle for EmptyProbe {
        async fn prepare(&self, _: &Arc<Lease>) -> Result<Prepared> {
            Ok(Prepared::Exhausted { request: "req".into() })
        }
        async fn prepare_next(&self, _: &Arc<Lease>) -> Result<Option<Prepared>> { panic!("assembly exhausted"); }
        async fn completed_rows(&self, _: &TokenOutput) -> Result<Option<usize>> { unreachable!() }
        async fn consume(&self, _: GenerationFrame) -> Result<()> { unreachable!() }
        async fn consume_deferred(&self, _: Deferred) -> Result<()> { unreachable!() }
        async fn cancel(&self) -> Result<()> { self.base.cancel().await }
        async fn finish(&self, cancelled: bool) -> Result<()> {
            assert!(!cancelled);
            self.base.finish(cancelled).await
        }
    }
    #[test]
    fn empty_assembly_still_joins_activation_cleanup_without_output() {
        let root = format!("/tmp/generate-empty-{}", std::process::id());
        let input = format!("ipc://{root}-in");
        let output = format!("ipc://{root}-out");
        let context = zmq::Context::new();
        let intake = context.socket(zmq::PULL).unwrap();
        intake.connect(&input).unwrap();
        let engine = Arc::new(TokenEngine::bind(&input, &output, 4, true, 1).unwrap());
        let admission = Admission::default();
        let owner = GenerateOwner::new(engine.clone(), admission.clone());
        let lifecycle = Arc::new(EmptyProbe { base: Probe {
            consume_enter: Signal::new(), consume_release: Signal::new(),
            finish_enter: Signal::new(), finish_release: Signal::new(),
            cancel_calls: AtomicUsize::new(0), observed_rows: AtomicUsize::new(0), fail_finish: false,
        }});
        let operation = owner.start("s".into(), "req".into(), lifecycle.clone()).unwrap();
        omni_native_runtime::task::block_on(async move {
            let test = async move {
                lifecycle.base.finish_enter.wait().await;
                assert!(admission.try_acquire("s", "next").unwrap().is_none());
                lifecycle.base.finish_release.trigger();
                operation.join().await.unwrap();
                admission.begin_framework_release("s", "req").await.unwrap().unwrap();
                assert!(admission.framework_done("s", "req").unwrap());
                engine.close().await.unwrap();
            };
            assert!(omni_native_runtime::io::observe(test, Some(std::time::Duration::from_secs(10))).await.unwrap().is_some());
        });
        assert_eq!(intake.recv_bytes(zmq::DONTWAIT).unwrap_err(), zmq::Error::EAGAIN);
    }
    struct StoppedProbe { base: Probe, text_stop:Mutex<crate::text_stop::Stream> }
    impl Lifecycle for StoppedProbe {
        async fn prepare(&self, lease: &Arc<Lease>) -> Result<Prepared> { self.base.prepare(lease).await }
        async fn completed_rows(&self, output: &TokenOutput) -> Result<Option<usize>> {
            self.base.completed_rows(output).await
        }
        async fn completed_ids(&self, _: &TokenOutput, start:usize, count:usize) -> Result<CompletedIds> {
            assert_eq!((start,count),(0,1));
            Ok(CompletedIds { ids: Some(vec![91]), hashes: Some(vec![u64::MAX as i128]) })
        }
        async fn consume(&self, frame: GenerationFrame) -> Result<()> {
            assert_eq!(frame.token_ids, [91]);
            assert_eq!(frame.hash_ids, [u64::MAX as i128]);
            self.text_stop.lock().unwrap().append(&frame.token_ids,false).unwrap();
            self.base.consume(frame).await
        }
        async fn stop_after_output(&self) -> bool { self.text_stop.lock().unwrap().matched() }
        async fn consume_deferred(&self, _: Deferred) -> Result<()> { unreachable!() }
        async fn cancel(&self) -> Result<()> { self.base.cancel().await }
        async fn finish(&self, cancelled: bool) -> Result<()> {
            assert!(!cancelled, "business stop must finalize accepted output successfully");
            self.base.finish(cancelled).await
        }
    }
    #[test]
    fn literal_stop_stops_successfully_but_drains_trailing_metadata() {
        let root = format!("/tmp/generate-business-stop-{}", std::process::id());
        let input = format!("ipc://{root}-in");
        let output = format!("ipc://{root}-out");
        let context = zmq::Context::new();
        let intake = context.socket(zmq::PULL).unwrap();
        intake.set_rcvtimeo(5000).unwrap();
        intake.connect(&input).unwrap();
        let sender = context.socket(zmq::PUSH).unwrap();
        sender.set_sndtimeo(5000).unwrap();
        sender.connect(&output).unwrap();
        let peer = std::thread::spawn(move || {
            intake.recv_bytes(0).unwrap();
            let send = |terminal| {
                let mut bytes = Vec::new();
                let mut batch = crate::tests::batch(&["req"], terminal);
                let rmpv::Value::Array(columns) = &mut batch else { unreachable!() };
                columns[8] = rmpv::Value::Array(vec![1.into()]);
                rmpv::encode::write_value(&mut bytes, &batch).unwrap();
                sender.send(bytes, 0).unwrap();
            };
            send(false);
            let abort = intake.recv_bytes(0).unwrap();
            let abort = rmpv::decode::read_value(&mut abort.as_slice()).unwrap();
            assert_eq!(abort.as_array().unwrap()[0].as_str(), Some("AbortReq"));
            send(true);
        });
        let engine = Arc::new(TokenEngine::bind(&input, &output, 4, true, 1).unwrap());
        let admission = Admission::default();
        let owner = GenerateOwner::new(engine.clone(), admission.clone());
        let vocab:tokenizers::models::bpe::Vocab=(0..92).map(|i|(if i==91 {"END".to_owned()}else{format!("token{i}")},i)).collect();
        let tokenizer=tokenizers::Tokenizer::new(tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab,vec![]).build().unwrap());
        let lifecycle = Arc::new(StoppedProbe {text_stop:Mutex::new(crate::text_stop::Stream::new(
            Arc::new(tokenizer),vec!["END".into()],true,false)),base: Probe {
            consume_enter: Signal::new(), consume_release: Signal::new(),
            finish_enter: Signal::new(), finish_release: Signal::new(),
            cancel_calls: AtomicUsize::new(0), observed_rows: AtomicUsize::new(0), fail_finish: false,
        }});
        lifecycle.base.consume_release.trigger();
        let operation = owner.start("s".into(), "req".into(), lifecycle.clone()).unwrap();
        omni_native_runtime::task::block_on(async move {
            let test = async move {
                lifecycle.base.finish_enter.wait().await;
                assert_eq!(lifecycle.base.observed_rows.load(Ordering::SeqCst), 2);
                assert_eq!(lifecycle.base.cancel_calls.load(Ordering::SeqCst), 0);
                assert!(admission.try_acquire("s", "next").unwrap().is_none());
                lifecycle.base.finish_release.trigger();
                operation.join().await.unwrap();
                operation.join().await.unwrap();
                admission.begin_framework_release("s", "req").await.unwrap().unwrap();
                assert!(admission.framework_done("s", "req").unwrap());
                engine.close().await.unwrap();
            };
            assert!(omni_native_runtime::io::observe(test, Some(std::time::Duration::from_secs(10)))
                .await.unwrap().is_some());
        });
        peer.join().unwrap();
    }
    struct DeferredProbe {
        base: Probe,
        reason: DeferredReason,
        wrong_request: bool,
    }
    impl Lifecycle for DeferredProbe {
        async fn prepare(&self, _lease: &Arc<Lease>) -> Result<Prepared> {
            Ok(Prepared::Deferred(Deferred {
                request: if self.wrong_request { "other" } else { "req" }.into(),
                prefill_len: 37,
                reason: self.reason,
            }))
        }
        async fn completed_rows(&self, _output: &TokenOutput) -> Result<Option<usize>> {
            panic!("deferred request must not receive scheduler output")
        }
        async fn consume(&self, _frame: GenerationFrame) -> Result<()> {
            panic!("deferred request must not generate tokens")
        }
        async fn consume_deferred(&self, frame: Deferred) -> Result<()> {
            assert_eq!(frame.prefill_len, 37);
            assert_eq!(frame.reason, self.reason);
            self.base.consume_enter.trigger();
            self.base.consume_release.wait().await;
            Ok(())
        }
        async fn cancel(&self) -> Result<()> {
            self.base.cancel().await
        }
        async fn finish(&self, cancelled: bool) -> Result<()> {
            self.base.finish(cancelled).await
        }
    }
    fn exercise_deferred(reason: DeferredReason, cancel: bool, wrong_request: bool) {
        let root = format!(
            "/tmp/generate-deferred-{}-{reason:?}-{cancel}-{wrong_request}",
            std::process::id()
        );
        let input = format!("ipc://{root}-in");
        let output = format!("ipc://{root}-out");
        let context = zmq::Context::new();
        let intake = context.socket(zmq::PULL).unwrap();
        intake.connect(&input).unwrap();
        let engine = Arc::new(TokenEngine::bind(&input, &output, 4, true, 1).unwrap());
        let admission = Admission::default();
        let owner = GenerateOwner::new(engine.clone(), admission.clone());
        let lifecycle = Arc::new(DeferredProbe {
            reason,
            wrong_request,
            base: Probe {
                consume_enter: Signal::new(),
                consume_release: Signal::new(),
                finish_enter: Signal::new(),
                finish_release: Signal::new(),
                cancel_calls: AtomicUsize::new(0),
                observed_rows: AtomicUsize::new(0),
                fail_finish: false,
            },
        });
        if !cancel {
            lifecycle.base.consume_release.trigger();
        }
        let operation = owner
            .start("s".into(), "req".into(), lifecycle.clone())
            .unwrap();
        omni_native_runtime::task::block_on(async move {
            let test = async move {
                if !wrong_request {
                    lifecycle.base.consume_enter.wait().await;
                }
                if cancel {
                    operation.cancel().unwrap();
                }
                lifecycle.base.finish_enter.wait().await;
                // No engine request does not mean no physical resource fence.
                assert!(admission.try_acquire("s", "next").unwrap().is_none());
                lifecycle.base.finish_release.trigger();
                let result = operation.join().await;
                if cancel || wrong_request {
                    let error = result.unwrap_err();
                    assert!(!error.quarantined);
                    assert!(Arc::ptr_eq(&error, &operation.join().await.unwrap_err()));
                    if wrong_request {
                        assert!(error
                            .errors
                            .iter()
                            .any(|error| error.to_string().contains("identity changed")));
                        assert!(!lifecycle.base.consume_enter.is_set());
                    }
                } else {
                    result.unwrap();
                }
                admission
                    .begin_framework_release("s", "req")
                    .await
                    .unwrap()
                    .unwrap();
                assert!(admission.framework_done("s", "req").unwrap());
                engine.close().await.unwrap();
            };
            assert!(omni_native_runtime::io::observe(
                test,
                Some(std::time::Duration::from_secs(10))
            )
            .await
            .unwrap()
            .is_some());
        });
        assert_eq!(
            intake.recv_bytes(zmq::DONTWAIT).unwrap_err(),
            zmq::Error::EAGAIN,
            "deferred completion must not send generate or abort to SGLang"
        );
    }
    #[test]
    fn deferred_output_is_not_a_decode_handoff() {
        for (reason, expected) in [
            (DeferredReason::HistoryMissing, "history_missing"),
            (DeferredReason::AlreadyCached, "already_cached"),
        ] {
            let frame = Deferred {
                request: "req".into(),
                prefill_len: 37,
                reason,
            };
            assert_eq!(
                frame.fields(),
                serde_json::json!({
                    "step": 37, "prefill_down": true, "prefill_defer_reason": expected,
                })
            );
        }
    }
    #[test]
    fn deferred_branches_skip_scheduler_but_keep_cleanup_and_framework_fences() {
        exercise_deferred(DeferredReason::HistoryMissing, false, false);
        exercise_deferred(DeferredReason::AlreadyCached, false, false);
    }
    #[test]
    fn deferred_ack_cancellation_drains_without_scheduler_abort() {
        exercise_deferred(DeferredReason::AlreadyCached, true, false);
    }
    #[test]
    fn deferred_identity_mismatch_does_not_emit_success() {
        exercise_deferred(DeferredReason::HistoryMissing, false, true);
    }
    fn exercise(cancel: bool, fail_finish: bool, admission_cancel: bool) {
        let root = format!(
            "/tmp/generate-owner-{}-{cancel}-{fail_finish}-{admission_cancel}",
            std::process::id()
        );
        let input = format!("ipc://{root}-in");
        let output = format!("ipc://{root}-out");
        let context = zmq::Context::new();
        let intake = context.socket(zmq::PULL).unwrap();
        intake.set_rcvtimeo(5000).unwrap();
        intake.connect(&input).unwrap();
        let sender = context.socket(zmq::PUSH).unwrap();
        sender.set_sndtimeo(5000).unwrap();
        sender.connect(&output).unwrap();
        let abort_seen = Arc::new(Signal::new());
        let observed = abort_seen.clone();
        let peer = std::thread::spawn(move || {
            let request = intake.recv_bytes(0).unwrap();
            let request = rmpv::decode::read_value(&mut request.as_slice()).unwrap();
            assert_eq!(
                request.as_array().unwrap()[0].as_str(),
                Some("TokenizedGenerateReqInput")
            );
            let send = |terminal| {
                let mut bytes = Vec::new();
                rmpv::encode::write_value(&mut bytes, &crate::tests::batch(&["req"], terminal))
                    .unwrap();
                sender.send(bytes, 0).unwrap();
            };
            if cancel {
                send(false);
                let abort = intake.recv_bytes(0).unwrap();
                let abort = rmpv::decode::read_value(&mut abort.as_slice()).unwrap();
                assert_eq!(abort.as_array().unwrap()[0].as_str(), Some("AbortReq"));
                observed.trigger();
            }
            send(true);
        });
        let engine = Arc::new(TokenEngine::bind(&input, &output, 4, true, 1).unwrap());
        let admission = Admission::default();
        let owner = GenerateOwner::new(engine.clone(), admission.clone());
        let lifecycle = Arc::new(Probe {
            consume_enter: Signal::new(),
            consume_release: Signal::new(),
            finish_enter: Signal::new(),
            finish_release: Signal::new(),
            cancel_calls: AtomicUsize::new(0),
            observed_rows: AtomicUsize::new(0),
            fail_finish,
        });
        if !cancel {
            lifecycle.consume_release.trigger();
        }
        let operation = owner
            .start("s".into(), "req".into(), lifecycle.clone())
            .unwrap();
        omni_native_runtime::task::block_on(async move {
            let test = async move {
                lifecycle.consume_enter.wait().await;
                if cancel {
                    if admission_cancel {
                        admission.cancel("s", "stale-request").unwrap();
                        assert_eq!(lifecycle.cancel_calls.load(Ordering::SeqCst), 0);
                        admission.cancel("s", "req").unwrap();
                        admission.cancel("s", "req").unwrap();
                    } else {
                        operation.cancel().unwrap();
                        operation.cancel().unwrap();
                    }
                    abort_seen.wait().await;
                }
                lifecycle.finish_enter.wait().await;
                assert_eq!(
                    lifecycle.observed_rows.load(Ordering::SeqCst),
                    if cancel { 2 } else { 1 },
                    "cancelled terminal metadata must reach the native resource owner"
                );
                assert!(admission.try_acquire("s", "next").unwrap().is_none());
                lifecycle.finish_release.trigger();
                let result = operation.join().await;
                if cancel || fail_finish {
                    let failure = result.unwrap_err();
                    assert_eq!(failure.quarantined, fail_finish);
                    assert!(Arc::ptr_eq(&failure, &operation.join().await.unwrap_err()));
                } else {
                    result.unwrap();
                }
                assert!(admission.try_acquire("s", "next").unwrap().is_none());
                let fenced = admission
                    .begin_framework_release("s", "req")
                    .await
                    .unwrap()
                    .unwrap();
                assert_eq!(fenced.status().poisoned, fail_finish);
                assert_eq!(admission.framework_done("s", "req").unwrap(), !fail_finish);
                assert_eq!(
                    admission.try_acquire("s", "next").unwrap().is_some(),
                    !fail_finish
                );
                assert_eq!(
                    lifecycle.cancel_calls.load(Ordering::SeqCst),
                    usize::from(cancel)
                );
                engine.close().await.unwrap();
            };
            assert!(omni_native_runtime::io::observe(
                test,
                Some(std::time::Duration::from_secs(10))
            )
            .await
            .unwrap()
            .is_some());
        });
        peer.join().unwrap();
    }
    #[test]
    fn abort_without_sample_rows_preserves_message_and_drains_resources() {
        use rmpv::Value;
        let root = format!("/tmp/generate-empty-abort-{}", std::process::id());
        let input = format!("ipc://{root}-in");
        let output = format!("ipc://{root}-out");
        let context = zmq::Context::new();
        let intake = context.socket(zmq::PULL).unwrap();
        intake.set_rcvtimeo(5000).unwrap();
        intake.connect(&input).unwrap();
        let sender = context.socket(zmq::PUSH).unwrap();
        sender.set_sndtimeo(5000).unwrap();
        sender.connect(&output).unwrap();
        let peer = std::thread::spawn(move || {
            intake.recv_bytes(0).unwrap();
            let mut value = crate::tests::batch(&["req"], true);
            let Value::Array(columns) = &mut value else {
                unreachable!()
            };
            columns[3] = Value::Array(vec![Value::Map(vec![
                ("type".into(), "abort".into()),
                ("message".into(), "worker copy rejected".into()),
            ])]);
            columns[4] = Value::Ext(1, vec![0, 0, 0, 2, 0xa1, b'q']);
            columns[5] = Value::Array(vec![0.into(), 0.into()]);
            columns[8] = Value::Array(vec![3.into()]);
            let mut bytes = Vec::new();
            rmpv::encode::write_value(&mut bytes, &value).unwrap();
            sender.send(bytes, 0).unwrap();
        });
        let engine = Arc::new(TokenEngine::bind(&input, &output, 4, true, 1).unwrap());
        let admission = Admission::default();
        let owner = GenerateOwner::new(engine.clone(), admission.clone());
        let lifecycle = Arc::new(Probe {
            consume_enter: Signal::new(),
            consume_release: Signal::new(),
            finish_enter: Signal::new(),
            finish_release: Signal::new(),
            cancel_calls: AtomicUsize::new(0),
            observed_rows: AtomicUsize::new(0),
            fail_finish: false,
        });
        let operation = owner
            .start("s".into(), "req".into(), lifecycle.clone())
            .unwrap();
        omni_native_runtime::task::block_on(async move {
            let test = async move {
                lifecycle.finish_enter.wait().await;
                assert!(!lifecycle.consume_enter.is_set());
                assert_eq!(lifecycle.observed_rows.load(Ordering::SeqCst), 1);
                assert!(admission.try_acquire("s", "next").unwrap().is_none());
                lifecycle.finish_release.trigger();
                let failure = operation.join().await.unwrap_err();
                assert!(!failure.quarantined);
                assert!(failure
                    .errors
                    .iter()
                    .any(|error| error.to_string().contains("worker copy rejected")));
                assert!(!failure
                    .errors
                    .iter()
                    .any(|error| error.to_string().contains("IDs cannot cover")));
                admission.begin_framework_release("s", "req").await.unwrap();
                assert!(admission.framework_done("s", "req").unwrap());
                engine.close().await.unwrap();
            };
            assert!(omni_native_runtime::io::observe(
                test,
                Some(std::time::Duration::from_secs(10))
            )
            .await
            .unwrap()
            .is_some());
        });
        peer.join().unwrap();
    }
    #[test]
    fn queued_cancellation_joins_inputs_without_touching_prior_activation() {
        for fail_finish in [false, true] {
            let root = format!("/tmp/generate-queued-{}-{fail_finish}", std::process::id());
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
            let mut previous = admission.try_acquire("s", "prior").unwrap().unwrap();
            let previous = previous.adopt();
            let owner = GenerateOwner::new(engine.clone(), admission.clone());
            let lifecycle = Arc::new(Probe {
                consume_enter: Signal::new(),
                consume_release: Signal::new(),
                finish_enter: Signal::new(),
                finish_release: Signal::new(),
                cancel_calls: AtomicUsize::new(0),
                observed_rows: AtomicUsize::new(0),
                fail_finish,
            });
            let operation = owner
                .start("s".into(), "queued".into(), lifecycle.clone())
                .unwrap();
            operation.cancel().unwrap();
            omni_native_runtime::task::block_on(async move {
                let scenario = async move {
                    lifecycle.finish_enter.wait().await;
                    assert_eq!(lifecycle.cancel_calls.load(Ordering::SeqCst), 1);
                    assert!(!previous.status().cancelled);
                    assert!(!previous.status().backend_done);
                    assert!(!previous.status().poisoned);
                    assert!(admission.try_acquire("s", "next").unwrap().is_none());
                    assert!(
                        operation.receipt.observe(false).await.unwrap().is_none(),
                        "cancelled observer must still wait for captured input drain"
                    );
                    lifecycle.finish_release.trigger();
                    let failure = operation.join().await.unwrap_err();
                    assert_eq!(failure.quarantined, fail_finish);
                    assert!(matches!(
                        failure.errors[0].as_ref(),
                        DataFlowError::Cancelled
                    ));
                    assert_eq!(failure.errors.len(), 1 + usize::from(fail_finish));
                    assert!(Arc::ptr_eq(&failure, &operation.join().await.unwrap_err()));
                    assert!(!previous.status().cancelled);
                    assert!(!previous.status().poisoned);
                    admission.backend_done(&previous, true).unwrap();
                    admission
                        .begin_framework_release("s", "prior")
                        .await
                        .unwrap();
                    assert!(admission.framework_done("s", "prior").unwrap());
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
    fn generate_keeps_backend_and_framework_retirement_separate() {
        exercise(false, false, false);
    }
    #[test]
    fn cancellation_aborts_scheduler_while_consumer_ack_is_blocked() {
        exercise(true, false, false);
    }
    #[test]
    fn admission_cancellation_aborts_scheduler_while_consumer_ack_is_blocked() {
        exercise(true, false, true);
    }
    #[test]
    fn cleanup_uncertainty_quarantines_admission_after_token_terminal() {
        exercise(false, true, false);
    }
    struct PanicProbe {
        stage: &'static str,
        output_enter: Signal,
        output_release: Signal,
        finish_enter: Signal,
        finish_release: Signal,
        cancel_calls: AtomicUsize,
    }
    impl Lifecycle for PanicProbe {
        fn prepare(&self, _lease: &Arc<Lease>) -> impl Future<Output = Result<Prepared>> + Send {
            if self.stage == "prepare construction" {
                panic!("prepare construction");
            }
            async move {
                if self.stage == "prepare poll" {
                    panic!("prepare poll");
                }
                Ok(Prepared::Deferred(Deferred {
                    request: "req".into(),
                    prefill_len: 3,
                    reason: DeferredReason::AlreadyCached,
                }))
            }
        }
        async fn completed_rows(&self, _: &TokenOutput) -> Result<Option<usize>> {
            unreachable!("deferred panic probe must not reach scheduler")
        }
        async fn consume(&self, _: GenerationFrame) -> Result<()> {
            unreachable!()
        }
        async fn consume_deferred(&self, _: Deferred) -> Result<()> {
            self.output_enter.trigger();
            if self.stage == "output" {
                panic!("output");
            }
            if self.stage.starts_with("cancel") {
                self.output_release.wait().await;
            }
            Ok(())
        }
        fn cancel(&self) -> impl Future<Output = Result<()>> + Send {
            self.cancel_calls.fetch_add(1, Ordering::SeqCst);
            self.output_release.trigger();
            if self.stage == "cancel construction" {
                panic!("cancel construction");
            }
            async move {
                if self.stage == "cancel poll" {
                    panic!("cancel poll");
                }
                Ok(())
            }
        }
        async fn finish(&self, _: bool) -> Result<()> {
            self.finish_enter.trigger();
            self.finish_release.wait().await;
            if self.stage == "finish" {
                panic!("finish");
            }
            Ok(())
        }
    }
    #[test]
    fn lifecycle_panics_preserve_cleanup_and_quarantine_the_original_owner() {
        for (index, stage) in [
            "prepare construction",
            "prepare poll",
            "output",
            "cancel construction",
            "cancel poll",
            "finish",
        ]
        .into_iter()
        .enumerate()
        {
            let root = format!("/tmp/generate-panic-{}-{index}", std::process::id());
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
            let owner = GenerateOwner::new(engine.clone(), admission.clone());
            let lifecycle = Arc::new(PanicProbe {
                stage,
                output_enter: Signal::new(),
                output_release: Signal::new(),
                finish_enter: Signal::new(),
                finish_release: Signal::new(),
                cancel_calls: AtomicUsize::new(0),
            });
            let operation = owner
                .start("s".into(), "req".into(), lifecycle.clone())
                .unwrap();
            omni_native_runtime::task::block_on(async move {
                let scenario = async move {
                    if stage.starts_with("cancel") {
                        lifecycle.output_enter.wait().await;
                        operation.cancel().unwrap();
                    }
                    lifecycle.finish_enter.wait().await;
                    assert!(operation.receipt.observe(false).await.unwrap().is_none());
                    assert!(admission.try_acquire("s", "next").unwrap().is_none());
                    lifecycle.finish_release.trigger();
                    let failure = operation.join().await.unwrap_err();
                    assert!(failure.quarantined);
                    assert!(failure
                        .errors
                        .iter()
                        .any(|error| error.to_string().contains("panicked")));
                    assert!(Arc::ptr_eq(&failure, &operation.join().await.unwrap_err()));
                    let fenced = admission
                        .begin_framework_release("s", "req")
                        .await
                        .unwrap()
                        .unwrap();
                    assert!(fenced.status().poisoned);
                    assert!(!admission.framework_done("s", "req").unwrap());
                    drop(operation);
                    // The task keeps the original owner even when a caller has
                    // observed the error and dropped its operation handle.
                    assert!(Arc::strong_count(&lifecycle) >= 2);
                    engine.close().await.unwrap();
                };
                assert!(omni_native_runtime::io::observe(
                    scenario,
                    Some(std::time::Duration::from_secs(10)),
                )
                .await
                .unwrap()
                .is_some());
            });
        }
    }
    struct CoupledProbe {
        cancellation:Cancellation,request:String,fail:bool,fail_finish:bool,
        entered:Signal,prepared:Signal,cancelled:Signal,finishing:Signal,finished:Signal,
    }
    impl Lifecycle for CoupledProbe {
        fn cancellation(&self)->Option<Cancellation> {Some(self.cancellation.clone())}
        async fn prepare(&self,_:&Arc<Lease>)->Result<Prepared> {
            self.entered.trigger();self.prepared.wait().await;
            if self.fail {Err(DataFlowError::Invalid("peer preparation failed".into()))}
            else {Ok(Prepared::Exhausted {request:self.request.clone()})}
        }
        async fn completed_rows(&self,_:&TokenOutput)->Result<Option<usize>> {unreachable!()}
        async fn consume(&self,_:GenerationFrame)->Result<()> {unreachable!()}
        async fn consume_deferred(&self,_:Deferred)->Result<()> {unreachable!()}
        async fn cancel(&self)->Result<()> {self.cancelled.trigger();Ok(())}
        async fn finish(&self,_:bool)->Result<()> {
            self.finishing.trigger();self.finished.wait().await;
            if self.fail_finish {Err(DataFlowError::Quarantined("peer cleanup failed".into()))}else{Ok(())}
        }
    }
    #[test]
    fn coupled_cancellation_preserves_each_admission_and_physical_prepare_fence() {
        for stage in ["cancel","prepare","finish"] {
            let root=format!("/tmp/generate-coupled-{}-{stage}",std::process::id());
            let engine=Arc::new(TokenEngine::bind(&format!("ipc://{root}-in"),&format!("ipc://{root}-out"),4,true,1).unwrap());
            let admission=Admission::default();let owner=GenerateOwner::new(engine.clone(),admission.clone());
            let cancellation=Cancellation::default();
            let lifecycle=|request:&str,fail,fail_finish|Arc::new(CoupledProbe {cancellation:cancellation.clone(),request:request.into(),fail,fail_finish,
                entered:Signal::new(),prepared:Signal::new(),cancelled:Signal::new(),finishing:Signal::new(),finished:Signal::new()});
            let primary=lifecycle("primary",stage=="prepare",stage=="finish");let sibling=lifecycle("sibling",false,false);
            let primary_op=owner.start("primary-session".into(),"primary".into(),primary.clone()).unwrap();
            let sibling_op=owner.start("sibling-session".into(),"sibling".into(),sibling.clone()).unwrap();
            omni_native_runtime::task::block_on(async move {
                let test=async move {
                    primary.entered.wait().await;sibling.entered.wait().await;
                    if stage!="cancel" {primary.prepared.trigger();}else{primary_op.cancel().unwrap();}
                    if stage=="finish" {primary.finishing.wait().await;primary.finished.trigger();}
                    else {primary.cancelled.wait().await;}
                    sibling.cancelled.wait().await;
                    assert!(!sibling.finishing.is_set(),"cancellation must not drop accepted preparation");
                    assert!(admission.try_acquire("sibling-session","next").unwrap().is_none());
                    primary.prepared.trigger();sibling.prepared.trigger();
                    primary.finishing.wait().await;sibling.finishing.wait().await;
                    primary.finished.trigger();
                    assert_eq!(primary_op.join().await.unwrap_err().quarantined,stage=="finish");
                    assert!(admission.try_acquire("sibling-session","next").unwrap().is_none());
                    sibling.finished.trigger();assert!(!sibling_op.join().await.unwrap_err().quarantined);
                    for (session,request) in [("primary-session","primary"),("sibling-session","sibling")] {
                        let lease=admission.begin_framework_release(session,request).await.unwrap().unwrap();
                        if stage=="finish" && request=="primary" {assert!(admission.framework_done_owned(&lease).is_err());}
                        else {assert!(admission.framework_done_owned(&lease).unwrap());}
                    }
                    engine.close().await.unwrap();
                };
                assert!(omni_native_runtime::io::observe(test,Some(std::time::Duration::from_secs(10))).await.unwrap().is_some());
            });
        }
    }

    #[test]
    fn generate_telemetry_records_prefill_and_decode_interface_metrics() {
        let prefill_tel = GenerateTelemetry::default();
        prefill_tel.record_request(true, Some(120.5), None, 2048, 1536, 1);
        let prefill_snap = prefill_tel.snapshot();
        assert_eq!(prefill_snap.get("ttft_ms"), Some(&120.5));
        assert_eq!(prefill_snap.get("input_tokens"), Some(&2048.0));
        assert_eq!(prefill_snap.get("cached_tokens"), Some(&1536.0));
        assert_eq!(prefill_snap.get("cache_hit_pct"), Some(&75.0));
        assert!(!prefill_snap.contains_key("tpot_ms"));

        let decode_tel = GenerateTelemetry::default();
        decode_tel.record_request(false, Some(15.0), Some(10.25), 512, 0, 64);
        let decode_snap = decode_tel.snapshot();
        assert_eq!(decode_snap.get("tpot_ms"), Some(&10.25));
        assert_eq!(decode_snap.get("output_tokens"), Some(&64.0));
        assert_eq!(decode_snap.get("input_tokens"), Some(&512.0));
        let decode_digests = decode_tel.snapshot_digests();
        assert_eq!(decode_digests["input_tokens"].n, 1);
        assert!(!decode_digests["tpot_ms"].bins.is_empty());
    }

    #[test]
    fn prefill_inflight_guard_tracks_and_releases_live_uncached_tokens() {
        let counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let telemetry = Arc::new(GenerateTelemetry::default());
        let key = omni_native_runtime::limits::INFLIGHT_UNCACHED_TOKENS_METRIC;
        assert_eq!(telemetry.inflight_uncached_tokens(), 0);
        assert_eq!(telemetry.snapshot().get(key), Some(&0.0));

        let g1 = PrefillInflightGuard::enter(&counter, &telemetry, 4096);
        let g2 = PrefillInflightGuard::enter(&counter, &telemetry, 512);
        assert_eq!(g2.observed_inflight(), 2);
        assert_eq!(telemetry.inflight_uncached_tokens(), 4608);
        assert_eq!(telemetry.snapshot().get(key), Some(&4608.0));
        let digests = telemetry.snapshot_digests();
        assert_eq!(digests[key].n, 1);
        assert_eq!(digests[key].sum, 4608.0);

        drop(g1);
        assert_eq!(telemetry.inflight_uncached_tokens(), 512);
        drop(g2);
        assert_eq!(telemetry.inflight_uncached_tokens(), 0);
        assert_eq!(telemetry.snapshot().get(key), Some(&0.0));
    }
}
