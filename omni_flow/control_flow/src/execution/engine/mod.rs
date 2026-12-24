//! Compiled graph orchestration with request-local state, fixed worker pools,
//! and event-driven futures for asynchronous execution and delivery waits.
use super::coordinator::NodeExecutionCoordinator;
use omni_native_runtime::service_abi::ExecutionContract;
use super::invocation::{self, CancellationToken, ForwardInvocation};
use super::models::{GraphCallHandle, LeaseMembership, OrderMembership};
use super::registry::{AsyncEmit, Forward, ForwardFuture, ForwardRegistry};
use crate::graph::compiler::{CompiledGraph, GroupKind, GroupPlan};
use crate::observability::{
    probes::{self, TimelineContext},
    TimelineRecorder,
};
use crate::protocol::ids::*;
use crate::protocol::*;
use crate::runtime::{activity::GraphLifecycle, models::*, node::NodeRuntime, work::WorkLedger};
use crate::support::promise::{promise, Promise, Resolver};
use crate::{Error, Result};
use ahash::AHashMap;
use ahash::AHashSet;
use indexmap::IndexMap;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet, VecDeque};
#[cfg(test)]
use std::sync::mpsc;
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc, Condvar, Mutex, Weak,
};
use std::thread;
use std::{
    future::Future,
    pin::Pin,
    task::{Context, Poll},
};
#[cfg(test)]
#[path = "tests/fence_contract_tests.rs"]
mod fence_contract_tests;
pub(crate) mod inbound;
#[cfg(test)]
#[path = "tests/reader_contract_tests.rs"]
mod reader_contract_tests;
mod remote_retirement;
#[cfg(test)]
#[path = "tests/tail_contract_tests.rs"]
mod tail_contract_tests;

mod activation;
mod completion;
mod context;
mod delivery;
mod lifecycle;

pub use super::transport::ExecutionTransport;

#[derive(Clone, Debug)]
pub struct EngineOptions {
    pub graph_id: String,
    pub local_role: Option<String>,
    pub worker_count: usize,
    pub max_pending_activations: usize,
    pub max_pending_controls: usize,
    pub max_work_items: usize,
    /// Substitute only the existing environment TTL input in clock fixtures.
    #[cfg(test)]
    pub(crate) retirement_ttls: Option<(std::time::Duration, std::time::Duration)>,
}
impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            graph_id: "default".into(),
            local_role: None,
            worker_count: thread::available_parallelism().map_or(
                crate::hyperparams::engine::DEFAULT_MIN_WORKERS,
                |n| n.get().clamp(
                    crate::hyperparams::engine::DEFAULT_MIN_WORKERS,
                    crate::hyperparams::engine::DEFAULT_MAX_WORKERS,
                ),
            ),
            max_pending_activations: crate::hyperparams::engine::DEFAULT_MAX_PENDING_ACTIVATIONS,
            max_pending_controls: crate::hyperparams::engine::DEFAULT_MAX_PENDING_CONTROLS,
            max_work_items: crate::hyperparams::engine::DEFAULT_MAX_WORK_ITEMS,
            #[cfg(test)]
            retirement_ttls: None,
        }
    }
}
use crate::support::worker::WorkerPool;
#[cfg(test)]
use crate::support::worker::WorkerWait;

#[derive(Clone)]
struct Route {
    route_id: String,
    target_node: String,
    group_id: String,
    slot_id: String,
    mapping: IndexMap<String, String>,
    required_source_fields: Vec<String>,
    move_fields: Vec<bool>,
    entries: Vec<(String, String, bool)>,
    all_identity_move: bool,
    lane: String,
    parallel_group_ids: Value,
    has_parallel_group_ids: bool,
    delivery_suffix_zero: crate::protocol::ids::DeliverySuffix,
}
// Ownership follows the immutable compiled route order. A field is copied
// for earlier readers and moved only into its final projection.
fn compile_route_ownership(routes: &mut [Route]) {
    let mut seen = HashSet::new();
    for route in routes.iter_mut().rev() {
        route.move_fields = route.mapping.keys().map(|key| seen.insert(key.clone())).collect();
        route.entries = route
            .mapping
            .iter()
            .zip(&route.move_fields)
            .map(|((src, dst), last)| (src.clone(), dst.clone(), *last))
            .collect();
        route.all_identity_move = route
            .entries
            .iter()
            .all(|(src, dst, last)| *last && src == dst);
    }
    let mut parallel: HashMap<(String, String), HashSet<String>> = HashMap::new();
    for route in routes.iter() {
        parallel
            .entry((route.target_node.clone(), route.lane.clone()))
            .or_default()
            .insert(route.group_id.clone());
    }
    for route in routes.iter_mut() {
        let mut expected: Vec<String> = parallel[&(route.target_node.clone(), route.lane.clone())]
            .iter()
            .cloned()
            .collect();
        expected.sort();
        // `OrderBarrier::register` always inserts the route's own `group_id`.
        // Only emit `parallel_group_ids` when multiple sibling groups share the
        // same `(target_node, lane)`, avoiding allocating and serializing
        // `framework_meta` on every single-group frame.
        if expected.len() > 1 {
            route.parallel_group_ids = Value::Array(expected.into_iter().map(Value::String).collect());
            route.has_parallel_group_ids = true;
        } else {
            route.parallel_group_ids = Value::Array(Vec::new());
            route.has_parallel_group_ids = false;
        }
    }
}
impl Route {
    #[inline]
    fn project_owned_fields(&self, fields: &mut Fields) -> Fields {
        if fields.is_empty() || self.entries.is_empty() {
            return Fields::new();
        }
        if !self.required_source_fields.is_empty()
            && !self
                .required_source_fields
                .iter()
                .all(|source| fields.contains_key(source.as_str()))
        {
            for (source, _, last) in &self.entries {
                if *last {
                    fields.remove(source);
                }
            }
            return Fields::new();
        }
        if fields.len() == 1 {
            let single_key = fields.keys().next().unwrap().as_str();
            for (source, target, last) in &self.entries {
                if source.as_str() == single_key {
                    if *last && source == target {
                        return std::mem::take(fields);
                    }
                    let value = if *last {
                        std::mem::take(fields).into_iter().next().unwrap().1
                    } else {
                        fields.values().next().unwrap().clone()
                    };
                    let mut out = Fields::with_capacity(1);
                    out.insert(target.clone(), value);
                    return out;
                }
            }
            return Fields::new();
        }
        if self.all_identity_move
            && fields.len() <= self.entries.len()
            && fields
                .keys()
                .all(|key| self.entries.iter().any(|(src, _, _)| src == key))
        {
            return std::mem::take(fields);
        }
        let mut out: Option<Fields> = None;
        for (source, target, last) in &self.entries {
            let value = if *last {
                fields.remove(source)
            } else {
                fields.get(source).cloned()
            };
            if let Some(value) = value {
                out.get_or_insert_with(|| Fields::with_capacity(self.entries.len().min(fields.len() + 1)))
                    .insert(target.clone(), value);
            }
        }
        out.unwrap_or_default()
    }
}
#[derive(Clone)]
enum DeliveryTarget {
    SkippedNoTarget,
    Fanout(Vec<PreparedSend>),
    Local(Option<Arc<dyn ExecutionTransport>>),
    Remote {
        transport: Arc<dyn ExecutionTransport>,
        work_id: String,
        endpoint: Option<crate::transport::Endpoint>,
    },
}
#[derive(Clone)]
struct PreparedSend {
    event: Event,
    target: String,
    destination: DeliveryTarget,
}
struct DeferredWorkAnnouncement {
    context: std::sync::Weak<GraphCallContext>,
    key: (String, String),
    work_id: String,
    flight: Arc<WorkAnnouncement>,
    settled: bool,
}
impl DeferredWorkAnnouncement {
    fn complete(mut self, result: Result<()>) {
        self.settled = true;
        if result.is_err() {
            if let Some(context) = self.context.upgrade() {
                let mut state = context.state.lock().unwrap();
                if state
                    .work_announcements
                    .get(&self.key)
                    .is_some_and(|old| Arc::ptr_eq(old, &self.flight))
                {
                    state.work_announcements.remove(&self.key);
                }
            }
        }
        self.flight.complete(result);
    }
}
impl Drop for DeferredWorkAnnouncement {
    fn drop(&mut self) {
        if !self.settled {
            if let Some(context) = self.context.upgrade() {
                let mut state = context.state.lock().unwrap();
                if state
                    .work_announcements
                    .get(&self.key)
                    .is_some_and(|old| Arc::ptr_eq(old, &self.flight))
                {
                    state.work_announcements.remove(&self.key);
                }
            }
            self.flight
                .complete(Err(Error::Runtime("deferred work announcement dropped".into())));
        }
    }
}
struct DraftFrame {
    deliveries: Vec<(Event, String, Vec<LeaseMembership>, LeaseOutcome)>,
    roots: Vec<LeaseMembership>,
    inline_incoming_seals: Vec<LeaseMembership>,
    inline_work_eligible: bool,
    ordinal: Index,
    probe: Option<probes::ProbeContext>,
}
pub(crate) struct PreparedFrame {
    deliveries: Vec<(PreparedSend, Vec<LeaseMembership>, LeaseOutcome)>,
    roots: Vec<LeaseMembership>,
    inline_incoming_seals: Vec<LeaseMembership>,
    inline_work_eligible: bool,
    deferred_announcements: Vec<DeferredWorkAnnouncement>,
    ordinal: Index,
    probe: Option<probes::ProbeContext>,
}
enum ActivationExecution {
    Complete,
    Pending {
        future: ForwardFuture,
    },
}
/// Thread-local SDK metadata belongs to each poll, not to the thread on which
/// an activation happened to begin. No TLS guard is retained while pending.
struct ScopedForwardFuture {
    future: ForwardFuture,
    invocation: Arc<ForwardInvocation>,
    probe: Option<probes::ProbeContext>,
}
impl Future for ScopedForwardFuture {
    type Output = Result<()>;
    fn poll(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
        let _invocation = invocation::enter_shared(self.invocation.clone());
        let _probe = probes::enter(self.probe.clone());
        self.future.as_mut().poll(context)
    }
}
struct EngineState {
    native_diagnostic_borrows:usize,
    native_scopes: HashMap<RequestKey, usize>,
    contexts: HashMap<RequestKey, Arc<GraphCallContext>>,
    // Failed initialization is invisible to request dispatch, while its
    // physical resource tail remains an engine-owned shutdown obligation.
    initialization_rollbacks: HashMap<usize, Arc<GraphCallContext>>,
    sessions: HashMap<String, VecDeque<RequestKey>>,
    accepting: bool,
    bindings_sealed: bool,
}
/// Paired admission constraint on the original context owner.
pub struct NativeEngineScope {owner:Weak<EngineInner>,request:RequestKey}
impl Drop for NativeEngineScope {
    fn drop(&mut self) {if let Some(owner)=self.owner.upgrade() {
        let mut state=owner.state.write().unwrap();
        if let Some(count)=state.native_scopes.get_mut(&self.request) {*count-=1;if *count==0 {state.native_scopes.remove(&self.request);}}
    }}
}
struct EngineInner {
    plan: Arc<CompiledGraph>,
    forwards: ForwardRegistry,
    options: EngineOptions,
    work_limit: std::sync::atomic::AtomicUsize,
    transport: Option<Arc<dyn ExecutionTransport>>,
    routes: AHashMap<String, Vec<Route>>,
    anchored_prefix_groups: AHashMap<String, Vec<(GroupPlan, String, String)>>,
    runtimes: AHashMap<String, super::coordinator::NodeRuntimePartitions>,
    accepting: AtomicBool,
    state: std::sync::RwLock<EngineState>,
    context_shards: [parking_lot::RwLock<AHashMap<RequestKey, Arc<GraphCallContext>>>; crate::hyperparams::engine::CONTEXT_SHARDS],
    pool: Arc<WorkerPool>,
    interface_pools: Mutex<HashMap<String, (Option<usize>, Arc<WorkerPool>)>>,
    control_pool: WorkerPool,
    tail_pool: WorkerPool,
    context_initializer: Mutex<Option<ContextInitialization>>,
    context_initializer_effects: Mutex<ExecutionContract>,
    context_initializer_export: Mutex<Option<ContextInitializerExport>>,
    async_context_initializer: Mutex<Option<(AsyncContextInitializer, ExecutionContract)>>,
    async_context_initializer_export: Mutex<Option<NativeAsyncContextInitializerFactory>>,
    scheduler: Mutex<crate::support::gc_scheduler::GCScheduler>,
    cancel_probe: Mutex<Option<CancelProbe>>,
    inbound_materializer: Mutex<Option<InboundBoundary>>,
    has_inbound_materializer: AtomicBool,
    inbound_export:Mutex<Option<NativeInboundFactory>>,
    timeline: Mutex<Option<TimelineRecorder>>,
    diagnostic_effects: Mutex<ExecutionContract>,
    downstream_wait_counter: Mutex<Option<Arc<std::sync::atomic::AtomicUsize>>>,
}
impl EngineInner {
    #[inline]
    fn context_shard_index(request: &RequestKey) -> usize {
        (request.fast_hash() as usize) & (crate::hyperparams::engine::CONTEXT_SHARDS - 1)
    }
    #[inline]
    pub(super) fn lookup_context(&self, request: &RequestKey) -> Option<Arc<GraphCallContext>> {
        self.context_shards[Self::context_shard_index(request)]
            .read()
            .get(request)
            .cloned()
    }
    pub(super) fn index_context(&self, request: &RequestKey, context: &Arc<GraphCallContext>) {
        self.context_shards[Self::context_shard_index(request)]
            .write()
            .insert(request.clone(), context.clone());
    }
    pub(super) fn unindex_context_if(&self, request: &RequestKey, context: &Arc<GraphCallContext>) {
        let mut shard = self.context_shards[Self::context_shard_index(request)].write();
        if shard
            .get(request)
            .is_some_and(|current| Arc::ptr_eq(current, context))
        {
            shard.remove(request);
        }
    }
}
#[derive(Clone)]
pub struct ControlFlowEngine {
    inner: Arc<EngineInner>,
}
#[derive(Clone)]
pub struct WeakControlFlowEngine {
    inner: Weak<EngineInner>,
}
impl WeakControlFlowEngine {
    pub fn upgrade(&self) -> Option<ControlFlowEngine> {
        self.inner
            .upgrade()
            .map(|inner| ControlFlowEngine { inner })
    }
}
type Finalizer = Box<dyn FnOnce() -> Result<()> + Send>;
type AsyncFinalizer = Box<dyn FnOnce() -> Pin<Box<dyn Future<Output = Result<()>> + Send>> + Send>;
enum TailFinalizer { Sync(Finalizer), Async(AsyncFinalizer) }
pub type AsyncCancelProbe = Arc<dyn Fn(RequestKey, CancellationToken) ->
    Pin<Box<dyn Future<Output = Result<bool>> + Send>> + Send + Sync>;
#[derive(Clone)]
enum CancelProbe {
    Sync(Arc<dyn Fn(&RequestKey) -> Result<bool> + Send + Sync>),
    Async(AsyncCancelProbe),
}
pub type ContextInitializer = Arc<dyn Fn(&Arc<GraphCallContext>) -> Result<()> + Send + Sync>;
#[derive(Default)]
pub(crate) struct ContextSetup {
    pub retain_results: bool,
    pub skip_async_initializer: bool,
    pub execution_transport: Option<Arc<dyn ExecutionTransport>>,
    pub native_execution: Option<Arc<NativeExecutionBindings>>,
    pub callback: Option<ContextInitialization>,
}
impl From<Option<ContextInitializer>> for ContextSetup {
    fn from(callback: Option<ContextInitializer>) -> Self {
        Self { retain_results: false, skip_async_initializer: false, execution_transport: None, native_execution: None, callback: callback.map(ContextInitialization::Worker) }
    }
}

/// Native registration may run on the current owner; synchronous extensions
/// retain the control-worker contract. A mixed chain stays on one worker so
/// registration order and extension thread affinity are preserved.
#[derive(Clone)]
pub enum ContextInitialization {
    Native(ContextInitializer),
    Worker(ContextInitializer),
}
impl ContextInitialization {
    fn is_native(&self) -> bool { matches!(self, Self::Native(_)) }
    fn run(&self, context: &Arc<GraphCallContext>) -> Result<()> {
        let (Self::Native(callback) | Self::Worker(callback)) = self;
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| callback(context)))
            .unwrap_or_else(|_| Err(Error::Runtime("context initializer panicked".into())))
    }
    fn and_then(self, next: Self) -> Self {
        let native = self.is_native() && next.is_native();
        let callback: ContextInitializer = Arc::new(move |context| {
            self.run(context)?;
            next.run(context)
        });
        if native { Self::Native(callback) } else { Self::Worker(callback) }
    }
}
pub type NativeContextInitializerFactory = Arc<dyn Fn() -> Result<(ContextInitializer, ExecutionContract)> + Send + Sync>;
type ContextInitializerExport = Arc<dyn Fn() -> Result<(ContextInitialization, ExecutionContract)> + Send + Sync>;
pub type NativeAsyncContextInitializerFactory = Arc<dyn Fn() -> Result<(AsyncContextInitializer, ExecutionContract)> + Send + Sync>;
/// Immutable execution bindings of the same original graph owner. This owns no
/// request state, lifecycle ledger, MM allocation, ACK or cancellation authority.
struct NativeDiagnosticBinding {owner:Weak<EngineInner>}
impl Drop for NativeDiagnosticBinding {fn drop(&mut self) {if let Some(owner)=self.owner.upgrade() {owner.state.write().unwrap().native_diagnostic_borrows-=1;}}}
pub struct NativeExecutionBindings {
    _diagnostic:NativeDiagnosticBinding,
    initializer: Option<ContextInitialization>,
    async_initializer: Option<AsyncContextInitializer>,
    inbound:Option<AsyncInboundMaterializer>,
    transport: Option<Arc<dyn ExecutionTransport>>,
    forwards: ForwardRegistry,
    effects: ExecutionContract,
}
impl NativeExecutionBindings { pub fn execution_contract(&self) -> ExecutionContract { self.effects } }
pub type AsyncContextInitializer = Arc<dyn Fn(Arc<GraphCallContext>) -> Pin<Box<dyn Future<Output=Result<()>> + Send>> + Send + Sync>;
pub type InboundMaterializer =
    Arc<dyn Fn(&DataEvent, &CompiledGraph) -> Result<DataEvent> + Send + Sync>;
pub type AsyncInboundMaterializer = Arc<dyn Fn(DataEvent, Arc<CompiledGraph>, Arc<GraphCallContext>)
    -> Pin<Box<dyn Future<Output=Result<DataEvent>> + Send>> + Send + Sync>;
pub type NativeInboundFactory=Arc<dyn Fn()->Result<(AsyncInboundMaterializer,ExecutionContract)>+Send+Sync>;
#[derive(Clone)]
enum InboundBoundary { Sync(InboundMaterializer), Async(AsyncInboundMaterializer) }
pub type IdleCompletion = Box<dyn FnOnce(Result<()>) + Send>;
pub type IdleReleaser = Arc<dyn Fn(IdleCompletion) -> Result<()> + Send + Sync>;
pub type ResourceUncertain = Arc<dyn Fn(String) -> Result<()> + Send + Sync>;
struct Initialization {
    // Native transport setup is complete before the initialization receipt is
    // published. Cancellation may now record its existing lifecycle outcome.
    transport_ready: bool,
    done: bool,
    error: Option<Error>,
    waiters: Vec<Resolver<Result<()>>>,
}
/// One physical cleanup owner publishes completion only after its callbacks.
/// Observers share that result; taking an empty finalizer list is not drain.
struct FinalizationFlight {
    state: Mutex<(Option<Result<()>>, Vec<Resolver<Result<()>>>)>,
    #[cfg(test)]
    observed: Condvar,
}
impl FinalizationFlight {
    fn new() -> Self {
        Self {
            state: Mutex::new((None, vec![])),
            #[cfg(test)]
            observed: Condvar::new(),
        }
    }
    fn future(&self) -> Promise<Result<()>> {
        let (ready, done) = promise();
        let result = {
            let mut state = self.state.lock().unwrap();
            if let Some(result) = &state.0 {
                Some(result.clone())
            } else {
                state.1.push(ready);
                #[cfg(test)]
                self.observed.notify_all();
                return done;
            }
        };
        ready.resolve(result.unwrap());
        done
    }
    fn complete(&self, result: Result<()>) {
        let waiters = {
            let mut state = self.state.lock().unwrap();
            state.0 = Some(result.clone());
            std::mem::take(&mut state.1)
        };
        for waiter in waiters {
            waiter.resolve(result.clone());
        }
    }
    fn wait(&self) -> Result<()> {
        self.future()
            .blocking_wait()
            .unwrap_or_else(|| Err(Error::Runtime("physical finalization owner stopped".into())))
    }
}
struct WorkAnnouncement {
    result: Mutex<Option<Result<()>>>,
    waiters: Mutex<Vec<Resolver<Result<()>>>>,
    ready: Condvar,
    #[cfg(test)]
    observers: std::sync::atomic::AtomicUsize,
}
impl WorkAnnouncement {
    fn new() -> Self {
        Self {
            result: Mutex::new(None),
            waiters: Mutex::new(Vec::new()),
            ready: Condvar::new(),
            #[cfg(test)]
            observers: std::sync::atomic::AtomicUsize::new(0),
        }
    }
    fn complete(&self, result: Result<()>) {
        let waiters = {
            let mut state = self.result.lock().unwrap();
            *state = Some(result.clone());
            std::mem::take(&mut *self.waiters.lock().unwrap())
        };
        self.ready.notify_all();
        for waiter in waiters { waiter.resolve(result.clone()); }
    }
    fn wait_async(&self) -> Promise<Result<()>> {
        let (ready, done) = promise();
        let state = self.result.lock().unwrap();
        if let Some(result) = state.as_ref() {
            let result = result.clone();
            drop(state);
            ready.resolve(result);
        } else {
            #[cfg(test)] {
                self.observers.fetch_add(1, Ordering::SeqCst);
                self.ready.notify_all();
            }
            self.waiters.lock().unwrap().push(ready);
        }
        done
    }

}
fn fresh_work_instance() -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos()
        .to_string();
    deterministic_id(
        "execution-work-instance",
        vec![
            now.into(),
            u64::from(std::process::id()).into(),
            NEXT.fetch_add(1, Ordering::Relaxed).into(),
        ],
    )
    .expect("work instance identity is canonical")
}
struct ContextState {
    lifecycle: GraphLifecycle,
    work: WorkLedger,
    serial: u64,
    inputs: Option<Vec<Fields>>,
    rename_source_inputs: bool,
    user_meta: Fields,
    sys_prompt_hash: Option<String>,
    route_hints: Option<Value>,
    pending_activations: usize,
    sink_activations: VecDeque<ActivationRequest>,
    sink_running: bool,
    idle_releaser: Option<IdleReleaser>,
    retain_results: bool,
    consumed_results: usize,
    resource_epoch: u64,
    resource_free_waits: AHashSet<String>,
    idle_attempted: Option<u64>,
    idle_releasing: bool,
    idle_release_result: Option<Result<()>>,
    inbound_delivery_depth: usize,
    resource_release_waiters: Vec<Resolver<Result<()>>>,
    work_incomplete: bool,
    work_incomplete_waiters: Vec<Resolver<()>>,
    work_aborted: bool,
    work_aborted_waiters: Vec<Resolver<()>>,
    work_idle_waiters: Vec<(bool, Resolver<()>)>,
    resource_uncertain: bool,
    uncertain_callbacks: Vec<ResourceUncertain>,
    started: bool,
    source_scheduled: bool,
    source_drained: bool,
    source_waiters: Vec<Resolver<()>>,
    activation_waiters: Vec<Resolver<()>>,
    finishing: bool,
    finished: bool,
    tail_ready: bool,
    tail_running: bool,
    drained: bool,
    heavy_state_drained: bool,
    #[cfg(test)]
    tail_discard_hook: Option<tail_contract_tests::DiscardHook>,
    #[cfg(test)]
    tail_heavy_hook: Option<Arc<dyn Fn() -> Result<()> + Send + Sync>>,
    lane_tails: AHashMap<String, String>,
    logical_order_tails: AHashMap<String, String>,
    occurrence_base_prefixes: AHashMap<String, AHashMap<String, crate::protocol::ids::OccurrenceBasePrefix>>,
    open_leases: AHashMap<String, LeaseMembership>,
    sealed_leases: AHashSet<String>,
    sealing_leases: AHashMap<String, LeaseSeal>,
    children: AHashMap<String, AHashSet<String>>,
    started_waiters: Vec<Resolver<bool>>,
    finished_waiters: Vec<Resolver<Vec<ResultEnvelope>>>,
    result_waiters: Vec<(usize, Resolver<Option<ResultEnvelope>>)>,
    result_consumption_waiters: Vec<(usize, Resolver<()>)>,
    drained_waiters: Vec<Resolver<Result<()>>>,
    heavy_drained_waiters: Vec<Resolver<()>>,
    finalizers: Vec<TailFinalizer>,
    finalizer_flight: Option<Arc<FinalizationFlight>>,
    remote_retire_flight: Option<Arc<FinalizationFlight>>,
    cleanup_errors: Vec<String>,
    work_inputs: AHashSet<String>,
    work_outputs: AHashSet<String>,
    failed_work_batches: Vec<WorkBatch>,
    work_announcements: AHashMap<(String, String), Arc<WorkAnnouncement>>,
    sent_remote_targets: AHashSet<String>,
    remote_flushing: bool,
    remote_idle_waiters: Vec<Resolver<()>>,
    registration_pending: bool,
    initialization_failed: bool,
    initialization_cleanup_owned: bool,
    started_coordinators: AHashSet<String>,
}
impl ContextState {
    fn resource_quiescent(&self) -> bool {
        let counts = self.lifecycle.activity.counts();
        counts.iter().all(|(kind, count)| kind == "activation" && *count == self.resource_free_waits.len() as u64)
    }

    /// Necessary local conditions only: retained coordinator inputs must still
    /// be checked before committing the release under this same state lock.
    fn can_attempt_idle_release(&self) -> bool {
        !self.resource_uncertain
            && self.resource_epoch != 0
            && !(self.retain_results
                && self.consumed_results < self.lifecycle.results.results().len())
            && self.resource_quiescent()
            && !self.idle_releasing
            && self.idle_attempted != Some(self.resource_epoch)
            && self.idle_releaser.is_some()
    }
}
pub struct GraphCallContext {
    // Immutable execution binding, retaining the same transport/resource owner.
    execution_transport: Option<Arc<dyn ExecutionTransport>>,
    native_execution: Option<Arc<NativeExecutionBindings>>,
    execution_constraints: Mutex<Vec<Box<dyn Send + Sync>>>,
    engine: Weak<EngineInner>,
    pub request: RequestKey,
    result_id_prefix: std::sync::OnceLock<crate::protocol::ids::ResultIdPrefix>,
    lease_id_prefix: std::sync::OnceLock<crate::protocol::ids::RequestLeasePrefix>,
    execution_work_prefix: std::sync::OnceLock<crate::protocol::ids::ExecutionWorkPrefix>,
    pub graph_call: String,
    pub remote: bool,
    pub coordinators: HashMap<String, NodeExecutionCoordinator>,
    work_instance: String,
    initialization: (Mutex<Initialization>, Condvar),
    state: Mutex<ContextState>,
    cancellation: CancellationToken,
    closing: AtomicBool,
    retirement: Mutex<remote_retirement::Retirement>,
    timeline: Option<TimelineContext>,
}

fn continues(route: &Route, sink: &str, slot: &str, target_slice: &[String]) -> bool {
    if route.target_node == sink {
        route.slot_id == slot
    } else {
        target_slice.iter().any(|node| node == &route.target_node)
    }
}
fn event_memberships(event: &Event) -> Result<Vec<LeaseMembership>> {
    match event {
        Event::DataEvent(event) => data_event_memberships(event),
        Event::DataEventBatch(batch) => {
            let mut out = Vec::new();
            for item in &batch.events {
                out.extend(data_event_memberships(item)?);
            }
            Ok(out)
        }
        _ => return Ok(vec![]),
    }
}
fn data_event_memberships(event: &DataEvent) -> Result<Vec<LeaseMembership>> {
    if !event.inline_lease_memberships.is_empty()
        && !event.framework_meta.contains_key("lease_memberships")
    {
        return Ok(event.inline_lease_memberships.clone());
    }
    if event.framework_meta.is_empty() {
        return Ok(Vec::new());
    }
    event.framework_meta.get("lease_memberships")
        .map(|v| serde::Deserialize::deserialize(v).map_err(|e| Error::Protocol(e.to_string())))
        .unwrap_or_else(|| Ok(vec![]))
}
fn memberships_for_action(action: &ActivationRequest) -> Result<Vec<LeaseMembership>> {
    if action
        .contributing_events
        .iter()
        .all(|event| event.inline_lease_memberships.is_empty() && event.framework_meta.is_empty())
    {
        return Ok(Vec::new());
    }
    if action.contributing_events.len() == 1 {
        let event = &action.contributing_events[0];
        if !event.inline_lease_memberships.is_empty()
            && !event.framework_meta.contains_key("lease_memberships")
        {
            if event.inline_lease_memberships.len() == 1 {
                let member = &event.inline_lease_memberships[0];
                return Ok(if member.sink_node != action.node_key {
                    vec![member.clone()]
                } else {
                    Vec::new()
                });
            }
        }
    }
    let mut memberships = IndexMap::new();
    for event in &action.contributing_events {
        for member in data_event_memberships(event)? {
            if member.sink_node != action.node_key {
                memberships.insert(member.lease_id.clone(), member);
            }
        }
    }
    Ok(memberships.into_values().collect())
}
fn order_memberships_for_action(action: &ActivationRequest) -> Result<Vec<OrderMembership>> {
    if action
        .contributing_events
        .iter()
        .all(|event| event.inline_order_memberships.is_empty() && event.framework_meta.is_empty())
    {
        return Ok(Vec::new());
    }
    let mut memberships = IndexMap::new();
    for event in &action.contributing_events {
        if !event.inline_order_memberships.is_empty()
            && !event.framework_meta.contains_key("order_memberships")
        {
            for member in &event.inline_order_memberships {
                if member.sink_node != action.node_key {
                    memberships.insert(
                        (member.scope_id.clone(), member.slot_id.clone()),
                        member.clone(),
                    );
                }
            }
            continue;
        }
        if event.framework_meta.is_empty() {
            continue;
        }
        let members: Vec<OrderMembership> = event
            .framework_meta
            .get("order_memberships")
            .map(|v| serde::Deserialize::deserialize(v).map_err(|e| Error::Protocol(e.to_string())))
            .unwrap_or_else(|| Ok(vec![]))?;
        for member in members {
            if member.sink_node != action.node_key {
                memberships.insert((member.scope_id.clone(), member.slot_id.clone()), member);
            }
        }
    }
    Ok(memberships.into_values().collect())
}
fn rename_fields(payload: Fields, mapping: &IndexMap<String, String>) -> Fields {
    if mapping.is_empty() {
        return payload;
    }
    payload
        .into_iter()
        .map(|(key, value)| (mapping.get(&key).cloned().unwrap_or(key), value))
        .collect()
}
fn rename_payload(
    payload: ActivationPayload,
    mapping: &IndexMap<String, String>,
) -> ActivationPayload {
    if mapping.is_empty() {
        return payload;
    }
    match payload {
        ActivationPayload::Mapping(fields) => {
            ActivationPayload::Mapping(rename_fields(fields, mapping))
        }
        ActivationPayload::SharedMapping(fields) => ActivationPayload::SharedMapping(fields.renamed(mapping)),
        ActivationPayload::Grouped(grouped) => ActivationPayload::Grouped(GroupedInputs {
            groups: grouped
                .groups
                .into_iter()
                .map(|group| rename_fields(group, mapping))
                .collect::<Vec<_>>()
                .into(),
            extras: rename_fields(grouped.extras, mapping),
        }),
    }
}
fn prepare_forward_input(
    plan: &CompiledGraph,
    node: &str,
    payload: ActivationPayload,
) -> (ActivationPayload, IndexMap<String, String>, Fields) {
    let mut pair_input = IndexMap::new();
    let mut pair_output = IndexMap::new();
    for raw in plan.name_map_pairs_ref(node) {
        let (input, output) = raw
            .split_once(':')
            .map_or((raw.as_str(), None), |(input, output)| {
                (input, Some(output))
            });
        let Some((source, target)) = input.split_once("->") else {
            continue;
        };
        if source.is_empty() || target.is_empty() {
            continue;
        }
        let output = match output {
            None => None,
            Some(output) => match output.split_once("->") {
                Some((source, target)) if !source.is_empty() && !target.is_empty() => {
                    Some((source, target))
                }
                _ => continue,
            },
        };
        if payload.contains_field(source) {
            pair_input.insert(source.into(), target.into());
            if let Some((source, target)) = output {
                pair_output.insert(source.into(), target.into());
            }
        }
    }
    let value = if pair_input.is_empty() {
        payload
    } else {
        rename_payload(payload, &pair_input)
    };
    let value = if let Some(input_map) = plan.input_name_map_ref(node) {
        rename_payload(value, input_map)
    } else {
        value
    };
    let passthrough = if let Some(selected) = plan.passthrough_keys_ref(node) {
        value.selected_fields(&selected.keys().map(String::as_str).collect())
    } else {
        Fields::new()
    };
    let value = if let Some(config_map) = plan.config_for_ref(node) {
        let config: Fields = config_map
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        match value {
            ActivationPayload::Mapping(mut fields) => {
                for (key, value) in config {
                    fields.entry(key).or_insert(value);
                }
                ActivationPayload::Mapping(fields)
            }
            ActivationPayload::SharedMapping(fields) => {
                ActivationPayload::SharedMapping(fields.with_defaults(config))
            }
            ActivationPayload::Grouped(mut grouped) => {
                for (key, value) in config {
                    grouped.extras.entry(key).or_insert(value);
                }
                ActivationPayload::Grouped(grouped)
            }
        }
    } else {
        value
    };
    (value, pair_output, passthrough)
}
fn inject_passthrough(
    mut output: Fields,
    input: &Fields,
    spec: &IndexMap<String, IndexMap<String, Value>>,
) -> Result<Fields> {
    for (key, attributes) in spec {
        if !input.contains_key(key)
            && attributes.get("return_none_if_missing") != Some(&Value::Bool(true))
        {
            continue;
        }
        if output.contains_key(key) {
            return Err(Error::Runtime(format!(
                "passthrough key '{key}' conflict with forward output"
            )));
        }
        output.insert(key.clone(), input.get(key).cloned().unwrap_or(Value::Null));
    }
    Ok(output)
}

#[cfg(test)]
#[path = "tests/engine_tests.rs"]
mod tests;

#[cfg(test)]
#[path="tests/transport_fixture.rs"]
mod transport_fixture;

#[cfg(test)]
#[path="tests/result_ack_contract_tests.rs"]
mod result_ack_contract_tests;

#[cfg(test)]
#[path = "tests/interface_worker_tests.rs"]
mod interface_worker_tests;
