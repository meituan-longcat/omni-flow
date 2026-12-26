//! Shared compute residency state machine. MM remains the allocation and
//! lifetime authority. Execution finalizers are explicit typed implementations;
//! this module never imports Python or owns a second resource ledger.
use omni_flow_data_flow_v2::{
    sdk::RpcClient,
    types::{DataFlowError, Result},
};
use omni_native_runtime::io::{AsyncMutex, Notify, StateMutex};
use std::{
    collections::HashMap,
    future::Future,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};
/// Shared native async lock for typed LLM session state. Unlike a recursive
/// thread lock, its guard may follow a Future between worker threads. It is
/// non-reentrant: release it before callbacks, graph ACK waits, or resource IO.
/// This is the existing runtime lock, not another lock manager or MM registry.
pub use omni_native_runtime::io::StateMutex as SessionLock;

pub fn is_capacity_pressure_error(error: &DataFlowError) -> bool {
    match error {
        DataFlowError::Busy(_) => true,
        DataFlowError::OperationFailed(message) => {
            message.contains("Expired")
                || message.contains("capacity")
                || message.contains("insufficient")
                || message.contains("busy")
        }
        _ => false,
    }
}

/// Accepted generation output owned by the original running execution. Model
/// IDs, content identities and pending prefill frames share one snapshot lock.
/// Held executions may retain this value under Sessions' existing compute_state;
/// the lock itself never allocates, expires or releases history/KV resources.
pub struct GenerationState {
    pub emission: crate::emission::Emission,
    /// A projection under the same original Execution lifetime.
    pub sampling: Option<crate::sampling_state::Shared>,
    pub hashes: Vec<i128>,
    pub buffered: Vec<serde_json::Map<String, serde_json::Value>>,
    pub request_metadata: serde_json::Map<String, serde_json::Value>,
    pub first_output_metadata: serde_json::Map<String, serde_json::Value>,
}
impl GenerationState {
    pub fn new(policy: crate::emission::Policy, triggers: std::collections::BTreeMap<i64,String>) -> Self {
        Self { emission: crate::emission::Emission::with_triggers(policy,triggers), sampling: None,
            hashes: Vec::new(), buffered: Vec::new(), request_metadata: Default::default(), first_output_metadata: Default::default() }
    }
}

pub type Retirement = crate::retirement::Retirement;
pub trait ResidencyLease: Clone + Send + Sync + 'static {
    fn uses_client(&self, client: &Arc<RpcClient>) -> bool;
    fn has_allocation(&self) -> impl Future<Output = bool> + Send;
    /// Actual token-page geometry from the retained allocation ACK. None means
    /// a fixed opaque workspace, whose physical units cannot grow as tokens.
    fn token_capacity(&self) -> impl Future<Output = Result<Option<(usize, usize)>>> + Send;
    fn verify_serving_revision(
        &self,
        serving_request: u64,
        epoch: u64,
    ) -> impl Future<Output = Result<()>> + Send;
    fn allocate_empty_span_checkpoint(
        &self,
        tokens: usize,
    ) -> impl Future<Output = Result<Self>> + Send;
    fn same_state(&self, other: &Self) -> bool;
    fn set_retained(&self, retained: bool) -> impl Future<Output = ()> + Send;
    fn close_native(&self) -> impl Future<Output = Result<()>> + Send;
    fn retire_private_native(&self) -> impl Future<Output = Result<()>> + Send;
}
pub trait SessionFinalizer: Clone + Send + Sync + 'static {
    type State: Send + Sync + 'static;
    /// Join this graph call without retiring the session's reusable writer.
    fn quiesce(&self, value: Option<Arc<Self::State>>) -> impl Future<Output=Result<()>> + Send;
    fn run(
        &self,
        session: String,
        gc: String,
        value: Option<Arc<Self::State>>,
        cancelled: bool,
        truncate_to: Option<usize>,
        end_business: bool,
    ) -> impl Future<Output = Result<()>> + Send;
}
// Both transitions exclude admission and retain physical ownership. Only a
// reset mutates execution state; joining completed IO cannot cancel computation.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
enum Transition { Idle, Reset, Quiesce }
impl Transition {
    fn busy(self)->bool {self!=Self::Idle}
    fn interrupts_execution(self)->bool {self==Self::Reset}
}
struct Entry<L: ResidencyLease, F: SessionFinalizer> {
    checkpoint: Option<Arc<CheckpointState<L, F>>>,
    finalizer: Option<F>,
    physical_finalized: bool,
    graph_terminal_done: bool,
    business_finalized: bool,
    compute_state: Option<Arc<F::State>>,
    spans: Vec<L>,
    growth: Arc<StateMutex<()>>,
    retirements: Vec<Retirement>,
    name: String,
    request: u64,
    gc: String,
    first_gc: String,
    active: bool,
    transition: Transition,
    closing: bool,
    interrupted: bool,
    end_business: bool,
    preserve_on_cancel: bool,
    has_committed_turn: bool,
    idle: Instant,
    reaping: bool,
    lease: Option<L>,
    release_gate: Arc<AsyncMutex<()>>,
}
impl<L: ResidencyLease, F: SessionFinalizer> Entry<L,F> {
    // Observation of the existing owner only; no new lifecycle state or IO.
    fn trace(&self,session:&str,phase:&str) {
        if let Some(trace)=crate::generate::GenerateTrace::new(&self.gc,session,"session_state") {
            trace.details(phase,serde_json::json!({"mm_request":self.request,"active":self.active,
                "resetting":self.transition.busy(),"transition":format!("{:?}",self.transition),"closing":self.closing,"interrupted":self.interrupted,
                "graph_terminal_done":self.graph_terminal_done,"physical_finalized":self.physical_finalized,
                "business_finalized":self.business_finalized,"end_business":self.end_business,
                "retirements":self.retirements.len(),"has_execution":self.compute_state.is_some()}));
        }
    }
}
struct Inner<L: ResidencyLease, F: SessionFinalizer> {
    closed: AtomicBool,
    starting: AtomicUsize,
    allocation_wait_ms: [u64; 2],
    client: Arc<RpcClient>,
    entries: StateMutex<HashMap<String, Entry<L, F>>>,
    changed: Notify,
    timeout: Duration,
    admission: omni_native_runtime::keyed_gate::KeyedGate,
}
impl<L: ResidencyLease, F: SessionFinalizer> Drop for Inner<L, F> {
    fn drop(&mut self) {
        for (session, entry) in self.entries.get_mut().drain() {
            if entry.compute_state.is_some() {
                self.client.mark_resident_session_inactive(&session);
            }
        }
    }
}
// Only tracks begin futures for owner shutdown; allocations stay in Entry<L,F>/MM.
struct Starting<L: ResidencyLease, F: SessionFinalizer>(Arc<Inner<L, F>>);
impl<L: ResidencyLease, F: SessionFinalizer> Drop for Starting<L, F> {
    fn drop(&mut self) {
        self.0.starting.fetch_sub(1, Ordering::AcqRel);
        self.0.changed.notify_waiters();
    }
}
pub struct Sessions<L: ResidencyLease, F: SessionFinalizer> {
    inner: Arc<Inner<L, F>>,
}
/// Borrows the existing residency leases and original MM operations. This
/// immutable local token cannot invent a source span or another session owner.
pub struct CheckpointActivation<L: ResidencyLease, F: SessionFinalizer> {
    inner: Arc<CheckpointState<L, F>>,
}
struct CheckpointState<L: ResidencyLease, F: SessionFinalizer> {
    sessions: std::sync::Weak<Inner<L, F>>,
    session: String,
    gc: String,
    extension_used: AtomicBool,
    finishing: AtomicBool,
    lane: AsyncMutex<()>,
}
impl<L: ResidencyLease, F: SessionFinalizer> CheckpointActivation<L, F> {
    pub async fn finish_owned(&self) -> Result<()> {
        let _lane = self.inner.lane.lock().await;
        self.inner.finishing.store(true, Ordering::Release);
        if let Some(sessions) = self.inner.sessions.upgrade() {
            let mut entries = sessions.entries.lock_async().await;
            if let Some(entry) = entries.get_mut(&self.inner.session) {
                if entry
                    .checkpoint
                    .as_ref()
                    .is_some_and(|value| Arc::ptr_eq(value, &self.inner))
                {
                    entry.checkpoint = None;
                }
            }
        }
        Ok(())
    }
    pub fn extension(
        &self,
        owner: &Sessions<L, F>,
        session: &str,
        gc: &str,
    ) -> Result<()> {
        let sessions = self
            .inner
            .sessions
            .upgrade()
            .ok_or_else(|| DataFlowError::Stale("checkpoint residency expired".into()))?;
        if !Arc::ptr_eq(&sessions, &owner.inner)
            || self.inner.session != session
            || self.inner.gc != gc
            || self.inner.finishing.load(Ordering::Acquire)
        {
            return Err(DataFlowError::Stale(
                "checkpoint activation does not identify this residency activation".into(),
            ));
        }
        if self.inner.extension_used.swap(true, Ordering::AcqRel) {
            return Err(DataFlowError::Invalid(
                "checkpoint extension reservation already consumed".into(),
            ));
        }
        Ok(())
    }
}

impl<L: ResidencyLease, F: SessionFinalizer> Clone for Sessions<L, F> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}
impl<L: ResidencyLease, F: SessionFinalizer> Clone for CheckpointActivation<L, F> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}
impl<L: ResidencyLease, F: SessionFinalizer> Sessions<L, F> {
    pub fn same_owner(&self,other:&Self)->bool {Arc::ptr_eq(&self.inner,&other.inner)}
    /// Abort an exact graph invocation even after its compute activation went
    /// idle. Its failed/cancelled completion must not trigger normal tail
    /// publication against an already cancelled MM context. Ordinary idle
    /// session close keeps its existing completed-prefix publication behavior.
    pub async fn abort_invocation(&self, session: &str, gc: &str) -> Result<bool> {
        self.signal_execution(session, gc, true).await?;
        self.release(session, Some(gc), true).await
    }
    pub async fn signal(&self, session: &str, gc: &str) -> Result<bool> {
        self.signal_execution(session, gc, false).await
    }
    async fn signal_execution(&self, session: &str, gc: &str, include_idle: bool) -> Result<bool> {
        let _admission = self
            .inner
            .admission
            .lease_native(session.into(), None)
            .await
            .map_err(DataFlowError::Invalid)?;
        let name = {
            let mut entries = self.inner.entries.lock_async().await;
            if let Some(entry)=entries.get(session) {entry.trace(session,"signal_observed");}
            let Some(entry) = entries
                .get_mut(session)
                .filter(|e| e.gc == gc && (include_idle || e.active || e.transition.interrupts_execution()
                    || (e.finalizer.is_some() && !e.physical_finalized && !e.graph_terminal_done)))
            else {
                return Ok(false);
            };
            let preserve = !include_idle
                && !entry.closing
                && entry.preserve_on_cancel
                && entry.has_committed_turn
                && entry.compute_state.is_some()
                && !entry.physical_finalized;
            if preserve {
                entry.trace(session,"signal_preserved_on_cancel");
                return Ok(false);
            }
            entry.closing = true;
            entry.interrupted = true;
            entry.trace(session,"signal_marked_interrupted");
            entry.name.clone()
        };
        self.inner
            .client
            .interrupt_named_request_capacity_waits_async(&name, Some(session), None)
            .await?;
        Ok(true)
    }
    pub async fn begin(&self, session: &str, gc: &str) -> Result<u64> {
        self.inner.starting.fetch_add(1, Ordering::AcqRel);
        let _starting = Starting(self.inner.clone());
        if self.inner.closed.load(Ordering::Acquire) {
            return Err(DataFlowError::Stale(
                "compute session owner is closed".into(),
            ));
        }
        let _admission = self
            .inner
            .admission
            .lease_native(session.into(), None)
            .await
            .map_err(DataFlowError::Invalid)?;
        let mut entries = self.inner.entries.lock_async().await;
        if let Some(entry) = entries.get_mut(session) {
            entry.trace(session,"begin_observed");
            if entry.transition.busy() {
                return Err(DataFlowError::Busy("compute execution transition is in progress".into()));
            }
            if entry.closing {
                return Err(DataFlowError::Stale("compute session is closing".into()));
            }
            // An idle engine segment can still have downstream consumers and
            // business state. Only graph terminal may retire that finalizer.
            if entry.gc != gc
                && (entry.active || (entry.finalizer.is_some() && !entry.physical_finalized && !entry.graph_terminal_done))
            {
                return Err(DataFlowError::Busy(
                    "compute session awaits previous graph-call terminal".into(),
                ));
            }
            entry.gc = gc.into();
            entry.graph_terminal_done = false;
            entry.active = true;
            entry.trace(session,"begin_reused");
            return Ok(entry.request);
        }
        drop(entries);
        let id = self.inner.client.next_request_id()?;
        let name = format!("compute-residency-{id}");
        struct PendingRequestGuard {
            client: Arc<RpcClient>,
            name: String,
            session: String,
            armed: bool,
        }
        impl Drop for PendingRequestGuard {
            fn drop(&mut self) {
                if !self.armed {
                    return;
                }
                let client = self.client.clone();
                let name = std::mem::take(&mut self.name);
                let session = std::mem::take(&mut self.session);
                omni_native_runtime::task::Task::spawn_background(async move {
                    let _ = client
                        .finish_named_request_async(&name, Some(&session), true)
                        .await;
                });
            }
        }
        let mut cleanup_guard = PendingRequestGuard {
            client: self.inner.client.clone(),
            name: name.clone(),
            session: session.to_owned(),
            armed: true,
        };
        let request = match self
            .inner
            .client
            .begin_named_request_with_allocation_wait_async(
                &name,
                Some(session),
                Some(self.inner.allocation_wait_ms),
            )
            .await
        {
            Ok(request) => request,
            Err(error) => {
                cleanup_guard.armed = false;
                return Err(error);
            }
        };
        self.inner.entries.lock_async().await.insert(
            session.into(),
            Entry {
                checkpoint: None,
                finalizer: None,
                physical_finalized: false,
                graph_terminal_done: false,
                business_finalized: false,
                compute_state: None,
                spans: Vec::new(),
                growth: Arc::new(StateMutex::new(())),
                retirements: Vec::new(),
                name,
                request,
                gc: gc.into(),
                first_gc: gc.into(),
                active: true,
                transition: Transition::Idle,
                closing: false,
                interrupted: false,
                end_business: false,
                preserve_on_cancel: false,
                has_committed_turn: false,
                reaping: false,
                idle: Instant::now(),
                lease: None,
                release_gate: Arc::new(AsyncMutex::new(())),
            },
        );
        cleanup_guard.armed = false;
        Ok(request)
    }
    pub async fn service_id(&self, session: &str, request: u64, service: &str) -> Result<String> {
        let entries = self.inner.entries.lock_async().await;
        let entry = entries
            .get(session)
            .filter(|entry| entry.request == request && !entry.closing && !entry.transition.busy())
            .ok_or_else(|| DataFlowError::Stale("compute session owner changed".into()))?;
        // Stable across activations and ranks, fresh after expiry/final release.
        Ok(serde_json::to_string(&(&entry.first_gc, service))?)
    }
    pub async fn predecessor(&self, session: &str, request: u64) -> Result<Option<L>> {
        let entries = self.inner.entries.lock_async().await;
        let entry = entries
            .get(session)
            .filter(|e| e.request == request && !e.closing && !e.transition.busy())
            .ok_or_else(|| DataFlowError::Stale("compute session owner changed".into()))?;
        Ok(entry.lease.clone())
    }
    pub async fn retain(&self, session: &str, request: u64, lease: L) -> Result<()> {
        lease.set_retained(true).await;
        let installed = {
            let mut entries = self.inner.entries.lock_async().await;
            entries
                .get_mut(session)
                .filter(|e| e.request == request && !e.closing && !e.transition.busy())
                .map(|entry| entry.lease.replace(lease.clone()))
        };
        let Some(previous) = installed else {
            lease.set_retained(false).await;
            lease.close_native().await?;
            return Err(DataFlowError::Stale(
                "compute session closed during allocation".into(),
            ));
        };
        if let Some(previous) = previous {
            if !previous.same_state(&lease) {
                previous.set_retained(false).await;
                previous.close_native().await?;
            }
        }
        Ok(())
    }
    pub async fn retain_span(&self, session: &str, request: u64, span: L) -> Result<()> {
        span.set_retained(true).await;
        let installed = {
            let mut entries = self.inner.entries.lock_async().await;
            entries
                .get_mut(session)
                .filter(|entry| entry.request == request && !entry.closing && !entry.transition.busy())
                .map(|entry| entry.spans.push(span.clone()))
                .is_some()
        };
        if !installed {
            span.set_retained(false).await;
            span.close_native().await?;
            return Err(DataFlowError::Stale(
                "compute session closed during peer span adoption".into(),
            ));
        }
        Ok(())
    }
    pub async fn finish(&self, session: &str, gc: &str) -> Result<()> {
        let closing = {
            let mut entries = self.inner.entries.lock_async().await;
            let Some(entry) = entries.get_mut(session).filter(|e| e.gc == gc) else {
                return Ok(());
            };
            entry.trace(session,"finish_observed");
            let was_active = entry.active;
            if was_active {
                entry.active = false;
                entry.idle = Instant::now();
            }
            entry.trace(session,"finish_idle");
            was_active && entry.closing
        };
        self.inner.changed.notify_waiters();
        if closing {
            self.release(session, Some(gc), false).await?;
        }
        Ok(())
    }
    // Retire a completed execution while keeping its confirmed read owner alive.
    // Reset requires a finished activation. Its explicit native phase remains
    // a physical fence even if the Python observer is cancelled. A successor
    // must begin after reset returns; reset itself never reactivates business.
    // release_gate serializes callbacks, cleanup retries and reset completion.
    pub async fn reset_execution(
        &self,
        session: &str,
        gc: &str,
        truncate_to: Option<usize>,
    ) -> Result<()> {
        let gate = {
            let entries = self.inner.entries.lock_async().await;
            entries
                .get(session)
                .filter(|e| !e.active && !e.closing && !e.transition.busy() && e.gc == gc)
                .ok_or_else(|| DataFlowError::Stale("compute execution changed".into()))?
                .release_gate
                .clone()
        };
        let owner = self.clone();
        let session_owned = session.to_owned();
        let gc_owned = gc.to_owned();
        let (resolver, completion) = omni_native_runtime::promise::promise();
        // Detach the transition onto a background task so cancelling/dropping
        // the caller Future can never leave `entry.transition == Transition::Reset`
        // stuck forever and hang `release_scoped` / `Sessions::close`.
        omni_native_runtime::task::Task::spawn_background(async move {
            let _reset = gate.lock().await;
            let name = {
                let mut entries = owner.inner.entries.lock_async().await;
                let Some(entry) = entries.get_mut(&session_owned).filter(|e| {
                    !e.active
                        && !e.closing
                        && !e.transition.busy()
                        && e.gc == gc_owned
                        && Arc::ptr_eq(&e.release_gate, &gate)
                }) else {
                    resolver.resolve(Err(DataFlowError::Stale("compute execution changed".into())));
                    return;
                };
                entry.transition = Transition::Reset;
                entry.name.clone()
            };
            let result: Result<()> = match omni_native_runtime::task::catch_unwind(async {
                owner.prepare_finalizer_retirements(&session_owned, &name).await?;
                let finalize = {
                    let entries = owner.inner.entries.lock_async().await;
                    let entry = entries
                        .get(&session_owned)
                        .filter(|e| e.name == name)
                        .ok_or_else(|| DataFlowError::Stale("compute execution owner changed".into()))?;
                    entry
                        .finalizer
                        .clone()
                        .filter(|_| !entry.physical_finalized)
                        .map(|callback| (callback, entry.compute_state.clone(), entry.interrupted))
                };
                if let Some((callback, value, interrupted)) = finalize {
                    callback
                        .run(
                            session_owned.clone(),
                            gc_owned.clone(),
                            value,
                            interrupted,
                            truncate_to,
                            false,
                        )
                        .await?;
                    if let Some(entry) = owner
                        .inner
                        .entries
                        .lock_async()
                        .await
                        .get_mut(&session_owned)
                        .filter(|e| e.name == name)
                    {
                        entry.physical_finalized = true;
                    }
                }
                owner.finish_finalizer_retirements(&session_owned, &name).await?;
                let (lease, spans) = {
                    let entries = owner.inner.entries.lock_async().await;
                    let entry = entries
                        .get(&session_owned)
                        .filter(|e| e.name == name)
                        .ok_or_else(|| DataFlowError::Stale("compute execution owner changed".into()))?;
                    (entry.lease.clone(), entry.spans.clone())
                };
                for span in spans {
                    if lease.as_ref().is_some_and(|lease| lease.same_state(&span)) {
                        continue;
                    }
                    span.set_retained(false).await;
                    span.close_native().await?;
                }
                if let Some(lease) = lease {
                    lease.retire_private_native().await?;
                }
                let request = owner
                    .inner
                    .entries
                    .lock_async()
                    .await
                    .get(&session_owned)
                    .filter(|e| e.name == name)
                    .ok_or_else(|| DataFlowError::Stale("compute execution owner changed".into()))?
                    .request;
                owner
                    .inner
                    .client
                    .release_session_cache_protection_async(request, &session_owned)
                    .await?;
                Ok(())
            })
            .await
            {
                Ok(outcome) => outcome,
                Err(_) => Err(DataFlowError::Quarantined(
                    "compute session reset panicked".into(),
                )),
            };
            let final_outcome = {
                let mut entries = owner.inner.entries.lock_async().await;
                let Some(entry) = entries.get_mut(&session_owned).filter(|e| e.name == name) else {
                    owner.inner.changed.notify_waiters();
                    resolver.resolve(Err(DataFlowError::Stale(
                        "compute execution owner changed".into(),
                    )));
                    return;
                };
                entry.transition = Transition::Idle;
                if result.is_ok() {
                    entry.idle = Instant::now();
                }
                if result.is_err() {
                    entry.closing = true;
                } else {
                    if entry.compute_state.take().is_some() {
                        owner.inner.client.mark_resident_session_inactive(&session_owned);
                    }
                    entry.has_committed_turn = false;
                    entry.spans.clear();
                }
                let closed = entry.closing;
                drop(entries);
                owner.inner.changed.notify_waiters();
                match result {
                    Err(err) => Err(err),
                    Ok(()) if closed => Err(DataFlowError::Stale(
                        "compute execution closed during reset".into(),
                    )),
                    Ok(()) => Ok(()),
                }
            };
            resolver.resolve(final_outcome);
        });
        completion
            .await
            .unwrap_or_else(|| Err(DataFlowError::Stopping))
    }
    /// Drain one graph call while retaining its original session allocation,
    /// partial-page writer and content bookkeeping for the next graph call.
    /// This is not final resource retirement; reset/release still own that fence.
    pub async fn graph_terminal(&self, session:&str, gc:&str)->Result<()> {
        self.quiesce(session,gc,true).await
    }
    /// Join an idle activation's accepted IO before request Tmp is reclaimed.
    /// Downstream graph consumers still own this graph call: this fence must
    /// not authorize a different graph call to reuse the retained execution.
    pub async fn quiesce_activation(&self,session:&str,gc:&str)->Result<()> {
        self.quiesce(session,gc,false).await
    }
    async fn quiesce(&self,session:&str,gc:&str,terminal:bool)->Result<()> {
        let trace=crate::generate::GenerateTrace::new(gc,session,if terminal {"graph_quiesce"}else{"activation_quiesce"});
        if let Some(trace)=&trace {trace.mark("begin");}
        let gate = {
            let entries=self.inner.entries.lock_async().await;
            let Some(entry)=entries.get(session).filter(|entry|entry.gc==gc) else {return Ok(());};
            entry.release_gate.clone()
        };
        let owner = self.clone();
        let session_owned = session.to_owned();
        let gc_owned = gc.to_owned();
        let (resolver, completion) = omni_native_runtime::promise::promise();
        // Detach quiesce onto a background task so cancelling/dropping the
        // caller Future never leaves `entry.transition == Transition::Quiesce`
        // permanently stuck and blocking `release_scoped` / `Sessions::close`.
        omni_native_runtime::task::Task::spawn_background(async move {
            let _terminal=gate.lock().await;
            if let Some(trace)=&trace {trace.mark("gate_acquired");}
            let (retirements,finalizer,value) = {
                let mut entries=owner.inner.entries.lock_async().await;
                let Some(entry)=entries.get_mut(&session_owned).filter(|entry|entry.gc==gc_owned && Arc::ptr_eq(&entry.release_gate,&gate)) else {
                    resolver.resolve(Ok(()));
                    return;
                };
                entry.trace(&session_owned,"quiesce_observed");
                if entry.graph_terminal_done {
                    resolver.resolve(Ok(()));
                    return;
                }
                if entry.active || entry.transition.busy() {
                    resolver.resolve(Err(DataFlowError::Busy("compute graph terminal requires an idle execution".into())));
                    return;
                }
                entry.transition=Transition::Quiesce;
                entry.trace(&session_owned,"quiesce_entered");
                (entry.retirements.clone(),entry.finalizer.clone(),entry.compute_state.clone())
            };
            let result:Result<()> = match omni_native_runtime::task::catch_unwind(async {
                let mut errors=vec![];
                if let Some(limit)=std::num::NonZeroUsize::new(retirements.len().min(16)) {
                    let outcomes=omni_native_runtime::task::collect_bounded(
                        retirements.into_iter().enumerate().map(|(index,retirement)| {
                            let trace=trace.as_ref();
                            async move {
                                if let Some(trace)=trace {trace.details("writer_begin",serde_json::json!({"index":index}));}
                                let result=retirement.quiesce().await;
                                if let Some(trace)=trace {trace.details("writer_returned",serde_json::json!({"index":index,"error":result.as_ref().err().map(ToString::to_string)}));}
                                result
                            }
                        }),
                        limit,
                    ).await;
                    for result in outcomes {
                        if let Err(error)=result {errors.push(error);}
                    }
                }
                if let Some(finalizer)=finalizer {
                    if let Some(trace)=&trace {trace.mark("finalizer_begin");}
                    let result=finalizer.quiesce(value).await;
                    if let Some(trace)=&trace {trace.details("finalizer_returned",serde_json::json!({"error":result.as_ref().err().map(ToString::to_string)}));}
                    if let Err(error)=result {errors.push(error);}
                }
                if errors.is_empty() {Ok(())} else {Err(DataFlowError::Quarantined(
                    errors.iter().map(ToString::to_string).collect::<Vec<_>>().join("; ")))}
            }).await {
                Ok(outcome)=>outcome,
                Err(_)=>Err(DataFlowError::Quarantined("compute graph terminal quiesce panicked".into())),
            };
            let mut entries=owner.inner.entries.lock_async().await;
            let Some(entry)=entries.get_mut(&session_owned).filter(|entry|entry.gc==gc_owned && Arc::ptr_eq(&entry.release_gate,&gate)) else {
                drop(entries);
                owner.inner.changed.notify_waiters();
                resolver.resolve(Err(DataFlowError::Stale("compute graph terminal owner changed".into())));
                return;
            };
            entry.trace(&session_owned,"quiesce_drain_returned");
            entry.transition=Transition::Idle;
            if result.is_ok() {
                if terminal {
                    entry.graph_terminal_done = true;
                    if entry.compute_state.is_some() && !entry.closing && !entry.interrupted {
                        entry.has_committed_turn = true;
                    }
                }
                entry.idle = Instant::now();
            }
            else {entry.closing=true;entry.interrupted=true;}
            entry.trace(&session_owned,"quiesce_settled");
            let closing=entry.closing;
            drop(entries);
            owner.inner.changed.notify_waiters();
            if let Some(trace)=&trace {trace.details("completed",serde_json::json!({"closing":closing,"error":result.as_ref().err().map(ToString::to_string)}));}
            resolver.resolve(result);
        });
        completion
            .await
            .unwrap_or_else(|| Err(DataFlowError::Stopping))
    }
    pub async fn rewind_private_tail(
        &self,
        session: &str,
        gc: &str,
        target: usize,
        kv: usize,
        history: usize,
        sync: impl Future<Output = Result<()>> + Send,
        callback: F,
    ) -> Result<bool> {
        let gate = {
            let entries = self.inner.entries.lock_async().await;
            entries
                .get(session)
                .filter(|e| !e.active && !e.closing && !e.transition.busy() && e.gc == gc)
                .ok_or_else(|| DataFlowError::Stale("compute execution changed".into()))?
                .release_gate
                .clone()
        };
        let _transition = gate.lock().await;
        let (lease, retirements, value) = {
            let mut entries = self.inner.entries.lock_async().await;
            let entry = entries
                .get_mut(session)
                .filter(|e| !e.active && !e.closing && !e.transition.busy() && e.gc == gc && Arc::ptr_eq(&e.release_gate,&gate))
                .ok_or_else(|| DataFlowError::Stale("compute execution changed".into()))?;
            let Some(lease) = entry.lease.clone() else {
                return Ok(false);
            };
            if entry.compute_state.is_none()
                || entry.retirements.is_empty()
                || entry.retirements.iter().any(|r| r.writer.is_none())
            {
                return Ok(false);
            }
            entry.transition = Transition::Reset;
            (
                lease,
                entry.retirements.clone(),
                entry.compute_state.clone(),
            )
        };
        struct RewindTransitionGuard<L: ResidencyLease, F: SessionFinalizer> {
            owner: Sessions<L, F>,
            session: String,
            gc: String,
            armed: bool,
        }
        impl<L: ResidencyLease, F: SessionFinalizer> Drop for RewindTransitionGuard<L, F> {
            fn drop(&mut self) {
                if !self.armed {
                    return;
                }
                let owner = self.owner.clone();
                let session = std::mem::take(&mut self.session);
                let gc = std::mem::take(&mut self.gc);
                omni_native_runtime::task::Task::spawn_background(async move {
                    let mut entries = owner.inner.entries.lock_async().await;
                    if let Some(entry) = entries.get_mut(&session).filter(|e| e.gc == gc) {
                        entry.transition = Transition::Idle;
                        entry.closing = true;
                        entry.interrupted = true;
                    }
                    drop(entries);
                    owner.inner.changed.notify_waiters();
                });
            }
        }
        let mut transition_guard = RewindTransitionGuard {
            owner: self.clone(),
            session: session.to_owned(),
            gc: gc.to_owned(),
            armed: true,
        };
        let result: Result<bool> = async {
            // No new activation can enter while resetting. Join original
            // provider receipts without closing their handles or allocation.
            sync.await?;
            let _ = (&lease, target, kv, history, &retirements, &callback, &value);
            Ok(false)
        }
        .await;
        let mut entries = self.inner.entries.lock_async().await;
        transition_guard.armed = false;
        let entry = entries
            .get_mut(session)
            .ok_or_else(|| DataFlowError::Stale("compute execution disappeared".into()))?;
        entry.transition = Transition::Idle;
        // A transition is active physical work, not elapsed idle time. Give
        // its successor the normal idle window after successful completion.
        if result.is_ok() {
            entry.idle = Instant::now();
        }
        if result.is_err() {
            entry.closing = true;
            entry.interrupted = true;
        } else if matches!(result, Ok(true)) {
            entry.retirements.clear();
        }
        self.inner.changed.notify_waiters();
        let applied = result?;
        if entry.closing {
            return Err(DataFlowError::Stale(
                "compute session closed during private tail transition".into(),
            ));
        }
        Ok(applied)
    }
    pub async fn release(&self, session: &str, gc: Option<&str>, cancel: bool) -> Result<bool> {
        self.release_scoped(session, gc, cancel, cancel || gc.is_none())
            .await
    }
    // Resource retirement at graph terminal does not end business state owned
    // by the session. Explicit cancellation, whole-session close and idle
    // expiry do. Keep this scope in the existing owner across finish/retries.
    async fn release_scoped(
        &self,
        session: &str,
        gc: Option<&str>,
        cancel: bool,
        end_business: bool,
    ) -> Result<bool> {
        let (name, gate, was_active) = {
            let _admission = self
                .inner
                .admission
                .lease_native(session.into(), None)
                .await
                .map_err(DataFlowError::Invalid)?;
            let mut entries = self.inner.entries.lock_async().await;
            let Some(entry) = entries
                .get_mut(session)
                .filter(|e| gc.is_none_or(|gc| e.gc == gc))
            else {
                return Ok(false);
            };
            entry.trace(session,if cancel {"release_cancel_observed"}else{"release_observed"});
            entry.closing = true;
            entry.end_business |= end_business;
            // Engine idle is not graph completion: terminal output/business
            // callbacks can still be in flight and cancelled by this owner.
            entry.interrupted |= cancel && (entry.active || entry.transition.interrupts_execution()
                || (entry.finalizer.is_some() && !entry.physical_finalized && !entry.graph_terminal_done));
            entry.trace(session,"release_marked");
            (
                entry.name.clone(),
                entry.release_gate.clone(),
                entry.active || entry.transition.interrupts_execution(),
            )
        };
        // Interrupt capacity waits without revoking completed publication IO.
        // Final MM cancellation follows the active compute/publication fence.
        if cancel && was_active {
            self.inner
                .client
                .interrupt_named_request_capacity_waits_async(&name, Some(session), None)
                .await?;
        }
        loop {
            let changed = self.inner.changed.notified();
            let mut changed = std::pin::pin!(changed);
            changed.as_mut().enable();
            let active = {
                let entries = self.inner.entries.lock_async().await;
                match entries.get(session) {
                    Some(e) if e.name == name => e.active || e.transition.busy(),
                    _ => return Ok(true),
                }
            };
            if !active {
                break;
            }
            // Register before testing on the next iteration; Notify's stored
            // permit also covers completion between inspection and await.
            changed.await;
        }
        let _release = gate.lock().await;
        // Another release may have drained this owner while we waited.
        if !self
            .inner
            .entries
            .lock_async()
            .await
            .get(session)
            .is_some_and(|e| e.name == name)
        {
            return Ok(true);
        }
        self.prepare_finalizer_retirements(session,&name).await?;
        self.finalize_release(session, &name).await?;
        self.finish_finalizer_retirements(session,&name).await?;
        let lease = {
            let entries = self.inner.entries.lock_async().await;
            entries.get(session).and_then(|e| e.lease.clone())
        };
        let spans = {
            let entries = self.inner.entries.lock_async().await;
            entries
                .get(session)
                .map(|entry| entry.spans.clone())
                .unwrap_or_default()
        };
        for span in spans {
            span.set_retained(false).await;
            span.close_native().await?;
        }
        if let Some(lease) = lease {
            lease.set_retained(false).await;
            lease.close_native().await?;
        }
        self.inner
            .client
            .finish_named_request_async(&name, Some(session), cancel)
            .await?;
        loop {
            // A close/cancel can upgrade the scope during physical cleanup.
            // Recheck and remove atomically, so no accepted business cleanup
            // request can be lost between the callback and owner retirement.
            self.finalize_release(session, &name).await?;
            let mut entries = self.inner.entries.lock_async().await;
            let Some(entry) = entries.get(session).filter(|e| e.name == name) else {
                return Ok(true);
            };
            if entry.finalizer.is_some()
                && (entry.end_business || entry.interrupted)
                && !entry.business_finalized
            {
                continue;
            }
            if let Some(removed) = entries.remove(session) {
                if removed.compute_state.is_some() {
                    self.inner.client.mark_resident_session_inactive(session);
                }
            }
            self.inner.changed.notify_waiters();
            return Ok(true);
        }
    }
    /// A typed writer's finalizer may still submit its private tail. Fence the
    /// original activation first, but retain the writer and retirement roster
    /// until final publication has joined. No new grant or owner is created.
    async fn prepare_finalizer_retirements(&self,session:&str,name:&str)->Result<()> {
        let (preserve,retirements)={
            let entries=self.inner.entries.lock_async().await;
            let entry=entries.get(session).filter(|entry|entry.name==name)
                .ok_or_else(||DataFlowError::Stale("finalizer retirement owner changed".into()))?;
            (entry.finalizer.is_some() && entry.compute_state.is_some() && !entry.physical_finalized && !entry.interrupted,
                entry.retirements.clone())
        };
        for retirement in retirements {
            if preserve && retirement.writer.is_some() {retirement.quiesce().await?;}
            else {retirement.run().await?;}
        }
        Ok(())
    }
    async fn finish_finalizer_retirements(&self,session:&str,name:&str)->Result<()> {
        loop {
            let retirement={
                let entries=self.inner.entries.lock_async().await;
                let entry=entries.get(session).filter(|entry|entry.name==name)
                    .ok_or_else(||DataFlowError::Stale("finalizer retirement owner changed".into()))?;
                entry.retirements.first().cloned()
            };
            let Some(retirement)=retirement else {return Ok(());};
            retirement.run().await?;
            let mut entries=self.inner.entries.lock_async().await;
            let entry=entries.get_mut(session).filter(|entry|entry.name==name)
                .ok_or_else(||DataFlowError::Stale("finalizer retirement owner changed".into()))?;
            entry.retirements.remove(0);
        }
    }
    async fn finalize_release(&self, session: &str, name: &str) -> Result<()> {
        loop {
            let finalize = {
                let entries = self.inner.entries.lock_async().await;
                entries
                    .get(session)
                    .filter(|e| e.name == name)
                    .and_then(|entry| {
                        entry.trace(session,"finalize_release_observed");
                        let end_business = entry.end_business || entry.interrupted;
                        entry
                            .finalizer
                            .clone()
                            .filter(|_| {
                                !entry.physical_finalized
                                    || (end_business && !entry.business_finalized)
                            })
                            .map(|callback| {
                                (
                                    callback,
                                    entry.gc.clone(),
                                    if entry.physical_finalized {
                                        None
                                    } else {
                                        entry.compute_state.clone()
                                    },
                                    entry.interrupted,
                                    end_business,
                                )
                            })
                    })
            };
            let Some((callback, gc, value, interrupted, end_business)) = finalize else {
                return Ok(());
            };
            callback
                .run(session.into(), gc, value, interrupted, None, end_business)
                .await?;
            let mut entries = self.inner.entries.lock_async().await;
            if let Some(entry) = entries.get_mut(session).filter(|e| e.name == name) {
                entry.physical_finalized = true;
                entry.business_finalized |= end_business;
            }
        }
    }
    pub async fn sweep(&self) {
        let expired = {
            let mut entries = self.inner.entries.lock_async().await;
            entries
                .iter_mut()
                .filter(|(_, e)| {
                    !e.active
                        && !e.transition.busy()
                        && !e.reaping
                        && e.idle.elapsed() >= self.inner.timeout
                })
                .map(|(s, e)| {
                    e.closing = true;
                    e.end_business = true;
                    e.reaping = true;
                    (s.clone(), e.gc.clone(), e.name.clone())
                })
                .collect::<Vec<_>>()
        };
        for (session, gc, name) in expired {
            let owner = self.clone();
            // A physical fence may take arbitrarily long. It must not delay
            // unrelated sessions, or spawn duplicate retries for this owner.
            omni_native_runtime::task::Task::spawn_background(async move {
                let _ = owner.reap_marked_victim(session, gc, name, "idle release").await;
            });
        }
    }
    async fn reap_marked_victim(
        &self,
        session: String,
        gc: String,
        name: String,
        context: &'static str,
    ) -> bool {
        let released = match omni_native_runtime::task::catch_unwind(
            self.release_scoped(&session, Some(&gc), false, true),
        )
        .await
        {
            Ok(Ok(true)) => true,
            Ok(Ok(false)) => false,
            Ok(Err(error)) => {
                eprintln!("compute session {context}: {error}");
                false
            }
            Err(_) => {
                eprintln!("compute session {context}: release task panicked");
                false
            }
        };
        if !released {
            let mut entries = self.inner.entries.lock_async().await;
            if let Some(entry) = entries.get_mut(&session).filter(|e| e.name == name) {
                entry.reaping = false;
            }
        }
        self.inner.changed.notify_waiters();
        released
    }
    /// Evict oldest idle graph-terminal held sessions under capacity pressure.
    /// Active and mid-graph-call (`!graph_terminal_done`) sessions are never evicted.
    pub async fn has_evictable_idle_sessions(&self, exclude_session: &str) -> bool {
        let entries = self.inner.entries.lock_async().await;
        entries.iter().any(|(session, entry)| {
            session.as_str() != exclude_session
                && (entry.reaping
                    || (!entry.active
                        && !entry.transition.busy()
                        && (!entry.closing || entry.release_gate.try_lock().is_ok())
                        && entry.graph_terminal_done))
        })
    }
    pub async fn retry_with_capacity_eviction<T, Op, Fut>(
        &self,
        exclude_session: &str,
        mut op: Op,
    ) -> Result<T>
    where
        Op: FnMut() -> Fut,
        Fut: Future<Output = Result<T>>,
    {
        self.retry_with_capacity_eviction_and_wait(exclude_session, move |_| op())
            .await
    }
    pub async fn retry_with_capacity_eviction_and_wait<T, Op, Fut>(
        &self,
        exclude_session: &str,
        mut op: Op,
    ) -> Result<T>
    where
        Op: FnMut(Option<u64>) -> Fut,
        Fut: Future<Output = Result<T>>,
    {
        let mut attempt = 0usize;
        loop {
            let wait_override = (attempt < crate::hyperparams::SESSION_CAPACITY_EVICT_MAX_RETRIES
                && self.has_evictable_idle_sessions(exclude_session).await)
                .then_some(0u64);
            match op(wait_override).await {
                Ok(value) => return Ok(value),
                Err(error)
                    if attempt < crate::hyperparams::SESSION_CAPACITY_EVICT_MAX_RETRIES
                        && is_capacity_pressure_error(&error) =>
                {
                    if self.evict_idle_for_capacity(exclude_session).await? {
                        attempt += 1;
                        continue;
                    }
                    if wait_override.is_some() {
                        return op(None).await;
                    }
                    return Err(error);
                }
                Err(error) => return Err(error),
            }
        }
    }
    pub async fn evict_idle_for_capacity(&self, exclude_session: &str) -> Result<bool> {
        let reaping_wait_timeout =
            Duration::from_secs(crate::hyperparams::SESSION_EVICT_REAPING_WAIT_TIMEOUT_S);
        let victims = {
            let mut entries = self.inner.entries.lock_async().await;
            let mut candidates: Vec<(Instant, String)> = entries
                .iter()
                .filter(|(s, e)| {
                    s.as_str() != exclude_session
                        && !e.active
                        && !e.transition.busy()
                        && (!e.closing || e.release_gate.try_lock().is_ok())
                        && !e.reaping
                        && e.graph_terminal_done
                })
                .map(|(s, e)| (e.idle, s.clone()))
                .collect();
            if candidates.is_empty() {
                let reaping = entries
                    .iter()
                    .any(|(s, e)| s.as_str() != exclude_session && e.reaping);
                if reaping {
                    let notified = self.inner.changed.notified();
                    let mut notified = std::pin::pin!(notified);
                    notified.as_mut().enable();
                    drop(entries);
                    return match omni_native_runtime::io::timeout_future(
                        reaping_wait_timeout,
                        notified,
                    ) {
                        Ok(waiter) => Ok(waiter.await.is_ok()),
                        Err(_) => Ok(false),
                    };
                }
                return Ok(false);
            }
            candidates.sort_by_key(|(idle, _)| *idle);
            let take_count = ((candidates.len() + 1) / 2).max(4).min(candidates.len());
            let mut selected = Vec::with_capacity(take_count);
            for (_, session) in candidates.into_iter().take(take_count) {
                if let Some(entry) = entries.get_mut(&session) {
                    entry.closing = true;
                    entry.end_business = true;
                    entry.reaping = true;
                    selected.push((session, entry.gc.clone(), entry.name.clone()));
                }
            }
            selected
        };
        if victims.is_empty() {
            return Ok(false);
        }
        let limit = std::num::NonZeroUsize::new(victims.len().min(8)).unwrap();
        let (resolver, completion) = omni_native_runtime::promise::promise();
        let owner = self.clone();
        // Detach victim teardown onto background tasks so cancelling/dropping
        // the foreground caller never strands victims in `reaping = true` or
        // leaves concurrent capacity waiters blocked forever.
        omni_native_runtime::task::Task::spawn_background(async move {
            let outcomes = omni_native_runtime::task::collect_bounded(
                victims.into_iter().map(|(session, gc, name)| {
                    let victim_owner = owner.clone();
                    async move {
                        victim_owner
                            .reap_marked_victim(session, gc, name, "capacity eviction")
                            .await
                    }
                }),
                limit,
            )
            .await;
            owner.inner.changed.notify_waiters();
            resolver.resolve(outcomes.into_iter().any(|released| released));
        });
        Ok(completion.await.unwrap_or(false))
    }
}
impl<L: ResidencyLease, F: SessionFinalizer> Sessions<L, F> {
    pub fn new(
        client: Arc<RpcClient>,
        idle_timeout_s: f64,
        initial_allocation_timeout_ms: f64,
        growth_allocation_timeout_ms: f64,
    ) -> Result<Self> {
        if !idle_timeout_s.is_finite() || !(0.001..=86400.).contains(&idle_timeout_s) {
            return Err(DataFlowError::Invalid(
                "session_hold_idle_timeout_s must be within 0.001..86400".into(),
            ));
        }
        let waits = [initial_allocation_timeout_ms, growth_allocation_timeout_ms];
        if waits
            .iter()
            .any(|value| !value.is_finite() || !(0.0..=86400000.0).contains(value))
        {
            return Err(DataFlowError::Invalid(
                "session hold allocation timeouts must be within 0..86400000 milliseconds".into(),
            ));
        }
        let allocation_wait_ms = waits.map(|value| value.ceil() as u64);
        let owner = Self {
            inner: Arc::new(Inner {
                closed: AtomicBool::new(false),
                starting: AtomicUsize::new(0),
                allocation_wait_ms,
                client,
                entries: StateMutex::new(HashMap::new()),
                admission: Default::default(),
                changed: Notify::new(),
                timeout: Duration::from_secs_f64(idle_timeout_s),
            }),
        };
        let weak = Arc::downgrade(&owner.inner);
        let interval = owner.inner.timeout.min(Duration::from_secs(1));
        omni_native_runtime::task::Task::spawn_background(async move {
            loop {
                if omni_native_runtime::io::sleep(interval).await.is_err() {
                    break;
                }
                let Some(inner) = weak.upgrade() else { break };
                if inner.client.owner().is_err() {
                    break;
                }
                (Sessions { inner }).sweep().await;
            }
        });
        Ok(owner)
    }
    pub async fn close(&self) -> Result<()> {
        let owner = self.clone();
        owner.inner.closed.store(true, Ordering::Release);
        // Join admissions already inside begin before snapshotting owners.
        // A later begin sees closed before creating any MM request.
        loop {
            let changed = owner.inner.changed.notified();
            let mut changed = std::pin::pin!(changed);
            changed.as_mut().enable();
            if owner.inner.starting.load(Ordering::Acquire) == 0 {
                break;
            }
            changed.await;
        }
        let sessions = {
            let entries = owner.inner.entries.lock_async().await;
            entries.keys().cloned().collect::<Vec<_>>()
        };
        let pending = sessions
            .iter()
            .map(|session| owner.release(session, None, false))
            .collect::<Vec<_>>();
        let outcomes = omni_native_runtime::task::collect_bounded(
            pending,
            std::num::NonZeroUsize::new(16).unwrap(),
        )
        .await;
        let failures = outcomes
            .into_iter()
            .filter_map(|result| result.err())
            .map(|error| error.to_string())
            .collect::<Vec<_>>();
        if failures.is_empty() {
            Ok(())
        } else {
            Err(DataFlowError::Quarantined(failures.join("; ")))
        }
    }
    pub async fn add_retirement(
        &self,
        session: String,
        gc: String,
        retirement: Retirement,
    ) -> Result<Retirement> {
        let owner = self.clone();
        let mut entries = owner.inner.entries.lock_async().await;
        let entry = entries
            .get_mut(&session)
            .filter(|entry| entry.active && !entry.closing && !entry.transition.busy() && entry.gc == gc)
            .ok_or_else(|| {
                DataFlowError::Stale("compute session retirement owner changed".into())
            })?;
        if let Some(existing) = entry
            .retirements
            .iter()
            .find(|item| item.payload == retirement.payload)
        {
            existing.check_same_binding(&retirement)?;
            return Ok(existing.clone());
        } else {
            entry.retirements.push(retirement.clone());
        }
        Ok(retirement)
    }
}

impl<L: ResidencyLease, F: SessionFinalizer> Sessions<L, F> {
    pub async fn reserve_checkpoint_activation(
        &self,
        session: String,
        gc: String,
        serving_request: u64,
        epoch: u64,
    ) -> Result<CheckpointActivation<L, F>> {
        let owner = self.clone();
        let _admission = owner
            .inner
            .admission
            .lease_native(session.clone(), None)
            .await
            .map_err(DataFlowError::Invalid)?;
        let (anchor, mut sources) = {
            let entries = owner.inner.entries.lock_async().await;
            let entry = entries
                .get(&session)
                .filter(|entry| entry.active && !entry.closing && entry.gc == gc)
                .ok_or_else(|| {
                    DataFlowError::Stale("checkpoint residency activation changed".into())
                })?;
            if entry.checkpoint.is_some() {
                return Err(DataFlowError::Busy(
                    "checkpoint activation already reserved; finish the original envelope".into(),
                ));
            }
            let anchor = entry.lease.clone().ok_or_else(|| {
                DataFlowError::Invalid("initial session allocation absent".into())
            })?;
            (anchor, entry.spans.clone())
        };
        sources.push(anchor.clone());
        let mut unique: Vec<L> = Vec::new();
        for source in sources {
            if !source.uses_client(&owner.inner.client) {
                return Err(DataFlowError::Invalid(
                    "checkpoint source belongs to another native client".into(),
                ));
            }
            if !unique.iter().any(|old| old.same_state(&source)) && source.has_allocation().await {
                unique.push(source);
            }
        }
        for source in unique {
            source.verify_serving_revision(serving_request, epoch).await?;
        }
        anchor.verify_serving_revision(serving_request, epoch).await?;
        let inner = Arc::new(CheckpointState {
            sessions: Arc::downgrade(&owner.inner),
            session: session.clone(),
            gc,
            extension_used: AtomicBool::new(false),
            finishing: AtomicBool::new(false),
            lane: AsyncMutex::new(()),
        });
        // Original residency owns the accepted envelope even if its Python
        // observer is cancelled. Never allow a second reservation to replace
        // the source leases' still-live operation handles.
        owner
            .inner
            .entries
            .lock_async()
            .await
            .get_mut(&session)
            .expect("admission retains residency")
            .checkpoint = Some(inner.clone());
        Ok(CheckpointActivation { inner })
    }
    /// Grow the original retained request. Both the capacity decision and its
    /// dependent history reservation run on native Futures. A span is installed
    /// by allocate_span before any later fallible IO, so cleanup always sees it.
    pub async fn grow(
        &self,
        session: String,
        gc: String,
        total: usize,
        budget: i64,
        allocation_chunk: usize,
        history_start: Option<usize>,
        checkpoint_activation: Option<CheckpointActivation<L, F>>,
    ) -> Result<Option<L>> {
        let gate = {
            let entries = self.inner.entries.lock_async().await;
            entries
                .get(&session)
                .filter(|entry| {
                    entry.active && !entry.closing && !entry.transition.busy() && entry.gc == gc
                })
                .ok_or_else(|| DataFlowError::Stale("compute session growth owner changed".into()))?
                .growth
                .clone()
        };
        let _growth = gate.lock_async().await;
        let (lease, spans) = {
            let entries = self.inner.entries.lock_async().await;
            let entry = entries
                .get(&session)
                .filter(|entry| {
                    entry.active
                        && !entry.closing
                        && !entry.transition.busy()
                        && entry.gc == gc
                        && Arc::ptr_eq(&entry.growth, &gate)
                })
                .ok_or_else(|| {
                    DataFlowError::Stale("compute session growth owner changed".into())
                })?;
            (
                entry.lease.clone().ok_or_else(|| {
                    DataFlowError::Invalid("initial session allocation absent".into())
                })?,
                entry.spans.clone(),
            )
        };
        let geometry = lease.token_capacity().await?;
        let Some((size, mut pages)) = geometry else {
            // The original allocation already covers the consumer's fixed
            // arena bound. Only history grows; never invent a token-page span.
            if !spans.is_empty() {
                return Err(DataFlowError::Invalid("opaque workspace cannot have token growth spans".into()));
            }
            let capacity=total.checked_add(usize::try_from(budget.max(0))
                .map_err(|_|DataFlowError::Invalid("history capacity overflow".into()))?)
                .ok_or_else(||DataFlowError::Invalid("history capacity overflow".into()))?;
            if let Some(start)=history_start {
                if start>capacity {
                    return Err(DataFlowError::Invalid("history reservation starts beyond retained capacity".into()));
                }
            }
            return Ok(None);
        };
        for span in spans {
            let (span_size, span_pages) = span.token_capacity().await?
                .ok_or_else(||DataFlowError::Invalid("token growth span cannot be an opaque workspace".into()))?;
            if size != span_size {
                return Err(DataFlowError::Invalid(
                    "retained token-page geometry differs".into(),
                ));
            }
            pages = pages
                .checked_add(span_pages)
                .ok_or_else(|| DataFlowError::Invalid("retained page count overflow".into()))?;
        }
        let tokens = crate::planning::HeldCapacity {
            total,
            budget,
            page_size: size,
            allocated_pages: pages,
            allocation_chunk,
        }
        .additional_tokens()
        .map_err(|error| DataFlowError::Invalid(error.to_string()))?;
        let capacity = pages
            .checked_mul(size)
            .and_then(|value| value.checked_add(tokens))
            .ok_or_else(|| DataFlowError::Invalid("retained capacity overflow".into()))?;
        if history_start.is_some_and(|start| start > capacity) {
            return Err(DataFlowError::Invalid(
                "history reservation starts beyond retained capacity".into(),
            ));
        }
        let span = if tokens == 0 {
            None
        } else {
            let allocated = self
                .retry_with_capacity_eviction(&session, || {
                    self.allocate_span_inner(
                        session.clone(),
                        gc.clone(),
                        tokens,
                        checkpoint_activation.clone(),
                        &gate,
                    )
                })
                .await?;
            Some(allocated)
        };
        Ok(span)
    }
    pub async fn allocate_span(
        &self,
        session: String,
        gc: String,
        tokens: usize,
        checkpoint_activation: Option<CheckpointActivation<L, F>>,
    ) -> Result<L> {
        let gate = {
            let entries = self.inner.entries.lock_async().await;
            entries
                .get(&session)
                .filter(|entry| {
                    entry.active && !entry.closing && !entry.transition.busy() && entry.gc == gc
                })
                .ok_or_else(|| DataFlowError::Stale("compute session span owner changed".into()))?
                .growth
                .clone()
        };
        let _growth = gate.lock_async().await;
        self.allocate_span_inner(session, gc, tokens, checkpoint_activation, &gate)
            .await
    }
    async fn allocate_span_inner(
        &self,
        session: String,
        gc: String,
        tokens: usize,
        checkpoint_activation: Option<CheckpointActivation<L, F>>,
        gate: &Arc<StateMutex<()>>,
    ) -> Result<L> {
        let owner = self.clone();
        let (request, lease) = {
            let entries = owner.inner.entries.lock_async().await;
            let entry = entries
                .get(&session)
                .filter(|entry| {
                    entry.active
                        && !entry.closing
                        && !entry.transition.busy()
                        && entry.gc == gc
                        && Arc::ptr_eq(&entry.growth, gate)
                })
                .ok_or_else(|| DataFlowError::Stale("compute session span owner changed".into()))?;
            (
                entry.request,
                entry.spans.last().cloned().or_else(||entry.lease.clone()).ok_or_else(|| {
                    DataFlowError::Invalid("initial session allocation absent".into())
                })?,
            )
        };
        let span = match checkpoint_activation {
            Some(activation) => {
                let _lane = activation.inner.lane.lock().await;
                activation.extension(&owner, &session, &gc)?;
                lease.allocate_empty_span_checkpoint(tokens).await?
            }
            None => lease.allocate_empty_span_checkpoint(tokens).await?,
        };
        let installed = {
            let mut entries = owner.inner.entries.lock_async().await;
            entries
                .get_mut(&session)
                .filter(|entry| entry.request == request && !entry.closing && !entry.transition.busy())
                .map(|entry| entry.spans.push(span.clone()))
                .is_some()
        };
        if !installed {
            span.set_retained(false).await;
            span.close_native().await?;
            return Err(DataFlowError::Stale(
                "compute session closed during span allocation".into(),
            ));
        }
        Ok(span)
    }
}
impl<L: ResidencyLease, F: SessionFinalizer> Sessions<L, F> {
    pub async fn set_finalizer(&self, session: &str, gc: &str, finalizer: F) -> Result<()> {
        let mut entries = self.inner.entries.lock_async().await;
        let entry = entries
            .get_mut(session)
            .filter(|entry| entry.active && !entry.closing && !entry.transition.busy() && entry.gc == gc)
            .ok_or_else(|| DataFlowError::Stale("compute finalizer owner changed".into()))?;
        if entry.finalizer.is_none() || entry.physical_finalized {
            entry.finalizer = Some(finalizer);
            entry.physical_finalized = false;
            entry.business_finalized = false;
        }
        Ok(())
    }
    pub async fn set_preserve_on_cancel(&self, session: &str, gc: &str, preserve: bool) -> Result<()> {
        let mut entries = self.inner.entries.lock_async().await;
        let entry = entries
            .get_mut(session)
            .filter(|entry| entry.active && !entry.closing && !entry.transition.busy() && entry.gc == gc)
            .ok_or_else(|| DataFlowError::Stale("compute execution owner changed".into()))?;
        entry.preserve_on_cancel = preserve;
        Ok(())
    }
    pub async fn can_preserve_on_cancel(&self, session: &str, gc: &str) -> bool {
        let entries = self.inner.entries.lock_async().await;
        entries.get(session).is_some_and(|entry| {
            entry.gc == gc
                && !entry.closing
                && entry.preserve_on_cancel
                && entry.has_committed_turn
                && entry.compute_state.is_some()
                && !entry.physical_finalized
        })
    }
    pub async fn execution_state(&self, session: &str, gc: &str) -> Result<Option<Arc<F::State>>> {
        let entries = self.inner.entries.lock_async().await;
        let entry = entries
            .get(session)
            .filter(|entry| entry.active && !entry.closing && !entry.transition.busy() && entry.gc == gc)
            .ok_or_else(|| DataFlowError::Stale("compute execution owner changed".into()))?;
        Ok(entry.compute_state.clone())
    }
    pub async fn execution_state_for_gc(&self, session: &str, gc: &str) -> Result<Option<Arc<F::State>>> {
        let entries = self.inner.entries.lock_async().await;
        let entry = entries
            .get(session)
            .filter(|entry| !entry.closing && !entry.transition.busy() && entry.gc == gc)
            .ok_or_else(|| DataFlowError::Stale("compute execution owner changed".into()))?;
        Ok(entry.compute_state.clone())
    }
    pub async fn request_name(&self, session: &str, gc: &str) -> Result<String> {
        let entries = self.inner.entries.lock_async().await;
        let entry = entries
            .get(session)
            .filter(|entry| entry.active && !entry.closing && !entry.transition.busy() && entry.gc == gc)
            .ok_or_else(|| DataFlowError::Stale("compute resource owner changed".into()))?;
        Ok(entry.name.clone())
    }
    pub async fn retain_execution(
        &self,
        session: &str,
        gc: &str,
        value: Arc<F::State>,
    ) -> Result<()> {
        let mut entries = self.inner.entries.lock_async().await;
        let entry = entries
            .get_mut(session)
            .filter(|entry| entry.active && !entry.closing && !entry.transition.busy() && entry.gc == gc)
            .ok_or_else(|| DataFlowError::Stale("compute execution owner changed".into()))?;
        if entry.compute_state.is_some() {
            return Err(DataFlowError::Invalid(
                "compute execution already installed".into(),
            ));
        }
        entry.compute_state = Some(value);
        self.inner.client.mark_resident_session_active(session);
        Ok(())
    }
    pub async fn held_sequence(&self, session: &str, gc: &str) -> Option<L> {
        let mut entries = self.inner.entries.lock_async().await;
        let entry = entries
            .get_mut(session)
            .filter(|entry| !entry.closing && !entry.transition.busy() && entry.active && entry.gc == gc)?;
        entry.idle = Instant::now();
        entry.lease.clone()
    }
    pub fn downgrade(&self) -> WeakSessions<L, F> {
        WeakSessions {
            inner: Arc::downgrade(&self.inner),
        }
    }
}
pub struct WeakSessions<L: ResidencyLease, F: SessionFinalizer> {
    inner: std::sync::Weak<Inner<L, F>>,
}
impl<L: ResidencyLease, F: SessionFinalizer> Clone for WeakSessions<L, F> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}
impl<L: ResidencyLease, F: SessionFinalizer> WeakSessions<L, F> {
    pub fn upgrade(&self) -> Option<Sessions<L, F>> {
        self.inner.upgrade().map(|inner| Sessions { inner })
    }
}

#[cfg(test)]
mod capacity_eviction_tests {
    use super::*;
    use omni_flow_data_flow_v2::sdk::RpcLimits;
    use omni_native_runtime::task::block_on;
    use std::{
        io::Write,
        os::unix::net::UnixListener,
        sync::{
            atomic::{AtomicU64, Ordering},
            Mutex,
        },
    };

    struct OwnerSocketGuard {
        owner_path: std::path::PathBuf,
        _keepalive: std::thread::JoinHandle<()>,
    }

    impl Drop for OwnerSocketGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.owner_path);
        }
    }

    fn test_rpc_client() -> (Arc<RpcClient>, OwnerSocketGuard) {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let base = std::env::temp_dir().join(format!(
            "omni-sessions-test-{}-{}",
            std::process::id(),
            seq
        ));
        let mut owner_os = base.as_os_str().to_os_string();
        owner_os.push(".owner");
        let owner_path = std::path::PathBuf::from(owner_os);
        let _ = std::fs::remove_file(&owner_path);
        let listener = UnixListener::bind(&owner_path).expect("bind owner socket");
        let keepalive = std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let greeting =
                    b"{\"status\":\"ok\",\"data\":{\"owner\":{\"epoch\":1,\"id\":1},\"endpoint\":\"test-mm\",\"wire_revision\":1}}\n";
                let _ = stream.write_all(greeting);
                let _ = stream.flush();
                let mut buf = [0u8; 16];
                let _ = std::io::Read::read(&mut stream, &mut buf);
            }
        });
        let client = Arc::new(
            RpcClient::connect(&base, RpcLimits::default()).expect("connect test RpcClient"),
        );
        (
            client,
            OwnerSocketGuard {
                owner_path,
                _keepalive: keepalive,
            },
        )
    }

    #[derive(Clone)]
    struct MockLease {
        id: String,
        closed: Arc<Mutex<Vec<String>>>,
        fail_alloc_while_closed_under: Option<usize>,
        alloc_attempts: Arc<AtomicUsize>,
    }

    impl MockLease {
        fn new(id: &str, closed: Arc<Mutex<Vec<String>>>) -> Self {
            Self {
                id: id.into(),
                closed,
                fail_alloc_while_closed_under: None,
                alloc_attempts: Arc::new(AtomicUsize::new(0)),
            }
        }
    }

    impl ResidencyLease for MockLease {
        fn uses_client(&self, _client: &Arc<RpcClient>) -> bool {
            true
        }
        async fn has_allocation(&self) -> bool {
            true
        }
        async fn token_capacity(&self) -> Result<Option<(usize, usize)>> {
            Ok(Some((16, 1)))
        }
        async fn verify_serving_revision(&self, _serving_request: u64, _epoch: u64) -> Result<()> {
            Ok(())
        }
        async fn allocate_empty_span_checkpoint(&self, _tokens: usize) -> Result<Self> {
            self.alloc_attempts.fetch_add(1, Ordering::SeqCst);
            if let Some(threshold) = self.fail_alloc_while_closed_under {
                if self.closed.lock().unwrap().len() < threshold {
                    return Err(DataFlowError::OperationFailed(
                        "predecessor job 1 did not commit: Expired".into(),
                    ));
                }
            }
            Ok(Self::new(&format!("{}-span", self.id), self.closed.clone()))
        }
        fn same_state(&self, other: &Self) -> bool {
            self.id == other.id
        }
        async fn set_retained(&self, _retained: bool) {}
        async fn close_native(&self) -> Result<()> {
            self.closed.lock().unwrap().push(self.id.clone());
            Ok(())
        }
        async fn retire_private_native(&self) -> Result<()> {
            Ok(())
        }
    }

    #[derive(Clone)]
    struct MockFinalizer {
        runs: Arc<Mutex<Vec<(String, bool)>>>,
        delay_ms: u64,
    }

    impl SessionFinalizer for MockFinalizer {
        type State = ();
        async fn quiesce(&self, _value: Option<Arc<Self::State>>) -> Result<()> {
            if self.delay_ms > 0 {
                let _ = omni_native_runtime::io::sleep(Duration::from_millis(self.delay_ms)).await;
            }
            Ok(())
        }
        async fn run(
            &self,
            session: String,
            _gc: String,
            _value: Option<Arc<Self::State>>,
            _cancelled: bool,
            _truncate_to: Option<usize>,
            end_business: bool,
        ) -> Result<()> {
            if self.delay_ms > 0 {
                let _ = omni_native_runtime::io::sleep(Duration::from_millis(self.delay_ms)).await;
            }
            self.runs.lock().unwrap().push((session, end_business));
            Ok(())
        }
    }

    fn insert_entry(
        sessions: &Sessions<MockLease, MockFinalizer>,
        session: &str,
        gc: &str,
        active: bool,
        graph_terminal_done: bool,
        idle: Instant,
        lease: MockLease,
        finalizer: MockFinalizer,
    ) {
        block_on(async {
            sessions.inner.entries.lock_async().await.insert(
                session.into(),
                Entry {
                    checkpoint: None,
                    finalizer: Some(finalizer),
                    physical_finalized: false,
                    graph_terminal_done,
                    business_finalized: false,
                    compute_state: None,
                    spans: Vec::new(),
                    growth: Arc::new(StateMutex::new(())),
                    retirements: Vec::new(),
                    name: format!("test-residency-{session}"),
                    request: 1,
                    gc: gc.into(),
                    first_gc: gc.into(),
                    active,
                    transition: Transition::Idle,
                    closing: false,
                    interrupted: false,
                    end_business: false,
                    preserve_on_cancel: false,
                    has_committed_turn: true,
                    idle,
                    reaping: false,
                    lease: Some(lease),
                    release_gate: Arc::new(AsyncMutex::new(())),
                },
            );
        });
    }

    #[test]
    fn capacity_pressure_error_classification_is_specific() {
        assert!(is_capacity_pressure_error(&DataFlowError::Busy("pool full".into())));
        assert!(is_capacity_pressure_error(&DataFlowError::OperationFailed(
            "predecessor job 48 did not commit: Expired".into()
        )));
        assert!(is_capacity_pressure_error(&DataFlowError::OperationFailed(
            "insufficient capacity".into()
        )));
        assert!(!is_capacity_pressure_error(&DataFlowError::Invalid("bad arg".into())));
        assert!(!is_capacity_pressure_error(&DataFlowError::Stale("owner changed".into())));
        assert!(!is_capacity_pressure_error(&DataFlowError::OperationFailed(
            "checksum mismatch".into()
        )));
    }

    #[test]
    fn evict_idle_for_capacity_selects_oldest_terminal_idle_and_protects_active_or_mid_graph() {
        let (client, _guard) = test_rpc_client();
        let sessions: Sessions<MockLease, MockFinalizer> =
            Sessions::new(client, 60.0, 1000.0, 0.0).unwrap();
        let closed = Arc::new(Mutex::new(Vec::new()));
        let runs = Arc::new(Mutex::new(Vec::new()));
        let fin = MockFinalizer { runs: runs.clone(), delay_ms: 0 };
        let now = Instant::now();

        for idx in 0..6u64 {
            let sid = format!("idle-{idx}");
            insert_entry(
                &sessions,
                &sid,
                "gc",
                false,
                true,
                now - Duration::from_secs(60 - idx * 5),
                MockLease::new(&sid, closed.clone()),
                fin.clone(),
            );
        }
        insert_entry(&sessions, "active-s", "gc", true, false, now - Duration::from_secs(50), MockLease::new("active-s", closed.clone()), fin.clone());
        insert_entry(&sessions, "mid-graph-s", "gc", false, false, now - Duration::from_secs(55), MockLease::new("mid-graph-s", closed.clone()), fin.clone());
        insert_entry(&sessions, "caller-s", "gc", false, true, now - Duration::from_secs(59), MockLease::new("caller-s", closed.clone()), fin.clone());

        let evicted = block_on(sessions.evict_idle_for_capacity("caller-s")).unwrap();
        assert!(evicted);
        let remaining: Vec<String> = block_on(async {
            let mut keys: Vec<_> = sessions.inner.entries.lock_async().await.keys().cloned().collect();
            keys.sort();
            keys
        });
        assert_eq!(remaining, vec!["active-s", "caller-s", "idle-4", "idle-5", "mid-graph-s"]);
        let mut closed_ids = closed.lock().unwrap().clone();
        closed_ids.sort();
        assert_eq!(closed_ids, vec!["idle-0", "idle-1", "idle-2", "idle-3"]);
        assert!(runs.lock().unwrap().iter().all(|(_, end_business)| *end_business));

        assert!(block_on(sessions.evict_idle_for_capacity("caller-s")).unwrap());
        assert!(!block_on(sessions.evict_idle_for_capacity("caller-s")).unwrap());
        let final_remaining: Vec<String> = block_on(async {
            let mut keys: Vec<_> = sessions.inner.entries.lock_async().await.keys().cloned().collect();
            keys.sort();
            keys
        });
        assert_eq!(final_remaining, vec!["active-s", "caller-s", "mid-graph-s"]);
    }

    #[test]
    fn grow_retries_after_capacity_eviction_and_concurrent_waiter_wakes() {
        let (client, _guard) = test_rpc_client();
        let sessions: Sessions<MockLease, MockFinalizer> =
            Sessions::new(client, 60.0, 1000.0, 0.0).unwrap();
        let closed = Arc::new(Mutex::new(Vec::new()));
        let runs = Arc::new(Mutex::new(Vec::new()));
        let slow_fin = MockFinalizer { runs: runs.clone(), delay_ms: 40 };
        let now = Instant::now();

        insert_entry(&sessions, "victim-1", "gc", false, true, now - Duration::from_secs(30), MockLease::new("victim-1", closed.clone()), slow_fin.clone());
        let mut growing_lease = MockLease::new("grower", closed.clone());
        growing_lease.fail_alloc_while_closed_under = Some(1);
        let attempts = growing_lease.alloc_attempts.clone();
        insert_entry(&sessions, "grower", "gc-grow", true, false, now, growing_lease, slow_fin);

        let session_a = sessions.clone();
        let session_b = sessions.clone();
        block_on(async move {
            let grow_fut = session_a.grow("grower".into(), "gc-grow".into(), 32, 32, 16, None, None);
            let waiter_fut = async {
                let _ = omni_native_runtime::io::sleep(Duration::from_millis(10)).await;
                session_b.evict_idle_for_capacity("grower").await
            };
            let (grow_res, waiter_res) = tokio::join!(grow_fut, waiter_fut);
            assert!(grow_res.unwrap().is_some());
            assert!(waiter_res.unwrap());
        });
        assert_eq!(attempts.load(Ordering::SeqCst), 2);
        assert_eq!(closed.lock().unwrap().as_slice(), &["victim-1"]);
    }

    #[test]
    fn cancelled_capacity_eviction_completes_detached_and_never_hangs_waiters() {
        let (client, _guard) = test_rpc_client();
        let sessions: Sessions<MockLease, MockFinalizer> =
            Sessions::new(client, 60.0, 1000.0, 0.0).unwrap();
        let closed = Arc::new(Mutex::new(Vec::new()));
        let runs = Arc::new(Mutex::new(Vec::new()));
        let slow_fin = MockFinalizer {
            runs: runs.clone(),
            delay_ms: 50,
        };
        let now = Instant::now();

        insert_entry(
            &sessions,
            "victim-cancel",
            "gc",
            false,
            true,
            now - Duration::from_secs(30),
            MockLease::new("victim-cancel", closed.clone()),
            slow_fin,
        );

        block_on(async {
            let timed = omni_native_runtime::io::timeout_future(
                Duration::from_millis(10),
                sessions.evict_idle_for_capacity("caller-a"),
            )
            .unwrap()
            .await;
            assert!(timed.is_err(), "foreground caller dropped mid-eviction");

            let second = omni_native_runtime::io::timeout_future(
                Duration::from_secs(2),
                sessions.evict_idle_for_capacity("caller-b"),
            )
            .unwrap()
            .await
            .expect("second caller must not hang after first caller cancelled")
            .unwrap();
            assert!(second);

            let entries = sessions.inner.entries.lock_async().await;
            assert!(entries.is_empty(), "detached victim teardown must complete");
        });
        assert_eq!(closed.lock().unwrap().as_slice(), &["victim-cancel"]);
    }

    #[test]
    fn non_releasing_reap_resets_reaping_flag_and_wakes_waiters() {
        let (client, _guard) = test_rpc_client();
        let sessions: Sessions<MockLease, MockFinalizer> =
            Sessions::new(client, 60.0, 1000.0, 0.0).unwrap();
        let closed = Arc::new(Mutex::new(Vec::new()));
        let runs = Arc::new(Mutex::new(Vec::new()));
        let fin = MockFinalizer {
            runs,
            delay_ms: 0,
        };
        let now = Instant::now();

        insert_entry(
            &sessions,
            "mismatch-victim",
            "gc-real",
            false,
            true,
            now - Duration::from_secs(30),
            MockLease::new("mismatch-victim", closed),
            fin,
        );

        block_on(async {
            {
                let mut entries = sessions.inner.entries.lock_async().await;
                entries.get_mut("mismatch-victim").unwrap().reaping = true;
            }
            let released = sessions
                .reap_marked_victim(
                    "mismatch-victim".into(),
                    "gc-stale".into(),
                    "test-residency-mismatch-victim".into(),
                    "unit test",
                )
                .await;
            assert!(!released);
            let entries = sessions.inner.entries.lock_async().await;
            assert!(
                !entries["mismatch-victim"].reaping,
                "Ok(false) release must reset reaping flag"
            );
        });
    }

    #[test]
    fn cancelled_quiesce_completes_detached_and_never_hangs_release_or_close() {
        let (client, _guard) = test_rpc_client();
        let sessions: Sessions<MockLease, MockFinalizer> =
            Sessions::new(client, 60.0, 1000.0, 0.0).unwrap();
        let closed = Arc::new(Mutex::new(Vec::new()));
        let runs = Arc::new(Mutex::new(Vec::new()));
        let slow_fin = MockFinalizer {
            runs,
            delay_ms: 50,
        };
        let now = Instant::now();
        insert_entry(
            &sessions,
            "quiesce-cancel",
            "gc-q",
            false,
            false,
            now,
            MockLease::new("quiesce-cancel", closed.clone()),
            slow_fin,
        );
        block_on(async {
            let timed = omni_native_runtime::io::timeout_future(
                Duration::from_millis(10),
                sessions.graph_terminal("quiesce-cancel", "gc-q"),
            )
            .unwrap()
            .await;
            assert!(timed.is_err(), "quiesce observer cancelled mid-flight");

            // Sessions::close must complete cleanly without hanging on stuck Transition::Quiesce.
            omni_native_runtime::io::timeout_future(Duration::from_secs(2), sessions.close())
                .unwrap()
                .await
                .expect("Sessions::close must not hang after cancelled quiesce")
                .unwrap();
        });
        assert_eq!(closed.lock().unwrap().as_slice(), &["quiesce-cancel"]);
    }

    #[test]
    fn evict_idle_for_capacity_retries_closing_victim_after_transient_reap_failure() {
        let (client, _guard) = test_rpc_client();
        let sessions: Sessions<MockLease, MockFinalizer> =
            Sessions::new(client, 60.0, 1000.0, 0.0).unwrap();
        let closed = Arc::new(Mutex::new(Vec::new()));
        let runs = Arc::new(Mutex::new(Vec::new()));
        let now = Instant::now();
        insert_entry(
            &sessions,
            "failed-reap-victim",
            "gc-fail",
            false,
            true,
            now,
            MockLease::new("failed-reap-victim", closed.clone()),
            MockFinalizer {
                runs,
                delay_ms: 0,
            },
        );
        block_on(async {
            // Simulate a victim left with closing=true, reaping=false after a
            // prior transient reap_marked_victim failure (release_gate is free).
            {
                let mut entries = sessions.inner.entries.lock_async().await;
                let entry = entries.get_mut("failed-reap-victim").unwrap();
                entry.closing = true;
                entry.reaping = false;
            }
            let evicted = sessions
                .evict_idle_for_capacity("caller-session")
                .await
                .unwrap();
            assert!(evicted, "closing idle victim with free release_gate must be re-evictable");
            assert!(sessions.inner.entries.lock_async().await.is_empty());
            sessions.close().await.unwrap();
        });
        assert_eq!(closed.lock().unwrap().as_slice(), &["failed-reap-victim"]);
    }

    #[test]
    fn retry_with_capacity_eviction_and_wait_probes_zero_ms_while_idle_sessions_exist_and_falls_back_on_race() {
        let (client, _guard) = test_rpc_client();
        let sessions: Sessions<MockLease, MockFinalizer> =
            Sessions::new(client, 60.0, 1000.0, 0.0).unwrap();
        let closed = Arc::new(Mutex::new(Vec::new()));
        let runs = Arc::new(Mutex::new(Vec::new()));
        let fin = MockFinalizer { runs, delay_ms: 0 };
        let now = Instant::now();
        insert_entry(
            &sessions,
            "idle-victim",
            "gc-idle",
            false,
            true,
            now - Duration::from_secs(10),
            MockLease::new("idle-victim", closed.clone()),
            fin.clone(),
        );
        insert_entry(
            &sessions,
            "active-peer",
            "gc-active",
            true,
            false,
            now,
            MockLease::new("active-peer", closed.clone()),
            fin,
        );
        let observed_waits = Arc::new(Mutex::new(Vec::new()));
        block_on(async {
            assert!(sessions.has_evictable_idle_sessions("caller").await);
            let waits_ref = observed_waits.clone();
            let result = sessions
                .retry_with_capacity_eviction_and_wait("caller", move |wait_ms| {
                    let waits = waits_ref.clone();
                    async move {
                        let idx = {
                            let mut guard = waits.lock().unwrap();
                            guard.push(wait_ms);
                            guard.len()
                        };
                        if idx == 1 {
                            Err(DataFlowError::Busy("pool full".into()))
                        } else {
                            Ok(42usize)
                        }
                    }
                })
                .await
                .unwrap();
            assert_eq!(result, 42);
            assert!(!sessions.has_evictable_idle_sessions("caller").await);

            // Race case: victim disappears concurrently between zero-ms probe and eviction;
            // helper must issue one final attempt with None (configured initial wait).
            insert_entry(
                &sessions,
                "raced-victim",
                "gc-race",
                false,
                true,
                now - Duration::from_secs(5),
                MockLease::new("raced-victim", closed.clone()),
                MockFinalizer {
                    runs: Arc::new(Mutex::new(Vec::new())),
                    delay_ms: 0,
                },
            );
            let race_waits = Arc::new(Mutex::new(Vec::new()));
            let sessions_clone = sessions.clone();
            let race_waits_ref = race_waits.clone();
            let race_res = sessions
                .retry_with_capacity_eviction_and_wait("caller", move |wait_ms| {
                    let waits = race_waits_ref.clone();
                    let s = sessions_clone.clone();
                    async move {
                        waits.lock().unwrap().push(wait_ms);
                        if wait_ms == Some(0) {
                            s.inner.entries.lock_async().await.remove("raced-victim");
                            Err(DataFlowError::Busy("stolen by concurrent caller".into()))
                        } else {
                            Ok(99usize)
                        }
                    }
                })
                .await
                .unwrap();
            assert_eq!(race_res, 99);
            assert_eq!(*race_waits.lock().unwrap(), vec![Some(0), None]);
            assert_eq!(closed.lock().unwrap().as_slice(), &["idle-victim"]);
            {
                let mut entries = sessions.inner.entries.lock_async().await;
                let active = entries.get_mut("active-peer").unwrap();
                active.active = false;
                active.graph_terminal_done = true;
            }
            sessions.close().await.unwrap();
        });
        assert_eq!(*observed_waits.lock().unwrap(), vec![Some(0), None]);
        assert_eq!(closed.lock().unwrap().as_slice(), &["idle-victim", "active-peer"]);
    }

    #[test]
    fn resident_session_tracking_updates_rpc_client_on_retain_reset_release_and_drop() {
        let (client, _guard) = test_rpc_client();
        let data_path = client.socket().to_path_buf();
        let _ = std::fs::remove_file(&data_path);
        let data_listener = UnixListener::bind(&data_path).expect("bind test data socket");
        let data_responder = std::thread::spawn(move || {
            if let Ok((mut stream, _)) = data_listener.accept() {
                let mut reader = std::io::BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                let _ = std::io::BufRead::read_line(&mut reader, &mut line);
                let _ = stream.write_all(b"{\"status\":\"ok\",\"data\":{\"released\":0}}\n");
                let _ = stream.flush();
            }
        });
        let sessions_a: Sessions<MockLease, MockFinalizer> =
            Sessions::new(client.clone(), 60.0, 1000.0, 0.0).unwrap();
        let sessions_b: Sessions<MockLease, MockFinalizer> =
            Sessions::new(client.clone(), 60.0, 1000.0, 0.0).unwrap();
        let closed = Arc::new(Mutex::new(Vec::new()));
        let runs = Arc::new(Mutex::new(Vec::new()));
        let fin = MockFinalizer {
            runs,
            delay_ms: 0,
        };
        let now = Instant::now();

        assert!(!client.is_resident_session_active("sess-track"));
        insert_entry(
            &sessions_a,
            "sess-track",
            "gc-1",
            true,
            false,
            now,
            MockLease::new("lease-a", closed.clone()),
            fin.clone(),
        );
        // Turn 1 before `retain_execution`: not yet active resident, so Turn 1
        // early KV prefetch stays enabled.
        assert!(!client.is_resident_session_active("sess-track"));

        block_on(async {
            sessions_a
                .retain_execution("sess-track", "gc-1", Arc::new(()))
                .await
                .unwrap();
            assert!(client.is_resident_session_active("sess-track"));

            // Second Sessions owner sharing the same RpcClient refcounts cleanly.
            insert_entry(
                &sessions_b,
                "sess-track",
                "gc-b1",
                true,
                false,
                now,
                MockLease::new("lease-b", closed.clone()),
                fin.clone(),
            );
            sessions_b
                .retain_execution("sess-track", "gc-b1", Arc::new(()))
                .await
                .unwrap();
            assert!(client.is_resident_session_active("sess-track"));

            // Resetting sessions_a clears only sessions_a's refcount.
            {
                let mut entries = sessions_a.inner.entries.lock_async().await;
                entries.get_mut("sess-track").unwrap().active = false;
            }
            sessions_a
                .reset_execution("sess-track", "gc-1", None)
                .await
                .unwrap();
            assert!(client.is_resident_session_active("sess-track"));

            // Re-retaining on sessions_a and closing sessions_a leaves sessions_b active.
            {
                let mut entries = sessions_a.inner.entries.lock_async().await;
                entries.get_mut("sess-track").unwrap().active = true;
            }
            sessions_a
                .retain_execution("sess-track", "gc-1", Arc::new(()))
                .await
                .unwrap();
            {
                let mut entries = sessions_a.inner.entries.lock_async().await;
                let entry = entries.get_mut("sess-track").unwrap();
                entry.active = false;
                entry.graph_terminal_done = true;
            }
            sessions_a.close().await.unwrap();
            assert!(client.is_resident_session_active("sess-track"));
        });

        // Dropping sessions_b directly without explicit close() must still clear
        // the refcount via Inner::drop.
        drop(sessions_b);
        assert!(!client.is_resident_session_active("sess-track"));
        let _ = data_responder.join();
        let _ = std::fs::remove_file(&data_path);
    }
}
