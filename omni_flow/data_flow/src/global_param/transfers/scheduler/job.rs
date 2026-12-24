//! Scheduler-owned data and a projection of the shared execution reducer.
//! Queue membership/tickets describe scheduling, not a second lifecycle state.
use super::*;

pub(super) enum Outcome {
    NativeProducerGroup(Arc<producer_group::NativeProducerGroup>),
    NativeOperation(NativeReceipt),
    Complete { allocation: Allocation, source_retired: bool, retirement_error: Option<String> },
    Prepared { branches: Arc<[super::super::allocation_group::AllocationSummary]> },
    NativeProduced(Arc<super::super::request_refs::StagedRankPages>),
    NativeRangesFrozen(Arc<super::super::request_refs::CompletedRequestRanges>),
    NativeRead,
    PoolClosed,
    MetadataSynced(bool),
    ResourcesReleased,
    TensorReady(TensorReceipt),
    Resharded(Vec<Allocation>),
    PrefixMatched(usize),
    Failed(String),
    Cancelled,
    Expired,
}
impl Outcome {
    pub(crate) fn from_error(error:DataFlowError)->Self {
        match error {DataFlowError::Cancelled=>Self::Cancelled,error=>Self::Failed(error.to_string())}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::{Location,StorageMedium};
    fn queued()->(Job,Arc<AtomicBool>) {
        let source=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,
            pool:"a".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let mut target=source.clone();target.location.pool="b".into();
        let plan=TransferPlan {page:PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),
            component:"kv".into(),page_id:1},source,target,kind:TransferKind::Demand,retire_source:false,queue_timeout:None};
        let mut job=Job::new(Pending {plan:WorkPlan::Copy(plan),bytes:8,waiting_for:None,after:Vec::new(),frontier:Vec::new()},Instant::now(),None,false);
        let closed=Arc::new(AtomicBool::new(false));job.owner_closed=Some(closed.clone());(job,closed)
    }
    #[test]
    fn dependency_failure_chain_preserves_cause_without_repeated_escaping() {
        let root = "native IO failed: \"device\" at C:\\pool\\page\n原因";
        for quarantined in [false, true] {
            let mut status = TransferStatus::Failed {error: root.into(), quarantined};
            for predecessor in 0..64 {
                let (mut job, _) = queued();
                job.reject_dependency(predecessor, &status);
                status = job.status();
                let TransferStatus::Failed {error, quarantined: false} = &status else {panic!("descendant has no physical IO");};
                assert!(error.contains(root));
                assert_eq!(error.matches("predecessor job ").count(), predecessor as usize + 1);
                assert!(error.len() <= root.len() + (predecessor as usize + 1) * 64);
                assert_eq!(error.contains("quarantined:"), quarantined);
            }
        }
        for status in [TransferStatus::Expired] {
            let (mut job, _) = queued(); job.reject_dependency(1, &status);
            let TransferStatus::Failed {error, ..} = job.status() else {panic!()};
            assert!(error.ends_with(&format!("{status:?}")));
        }
        let (mut job,_)=queued();job.reject_dependency(1,&TransferStatus::Cancelled);
        assert!(matches!(job.status(),TransferStatus::Cancelled));assert!(!job.publication_failed());
    }
    #[test]
    fn queued_dependency_abort_preserves_typed_cancel_and_unknown_predecessor() {
        for closed in [false,true] {
            for cause in [TransferStatus::Cancelled,TransferStatus::CancelRequested,
                TransferStatus::Failed {error:"physical predecessor unknown".into(),quarantined:true}] {
                let (mut job,owner_closed)=queued();owner_closed.store(closed,Ordering::Release);
                let cancelled=matches!(cause,TransferStatus::Cancelled|TransferStatus::CancelRequested);
                job.reject_dependency(9,&cause);
                // Same order as worker::take: reject before removing pending.
                assert!(!job.releasable());let _pending=job.pending.take().unwrap();
                assert!(job.releasable());assert_eq!(job.publication_failed(),!cancelled);
                if cancelled {assert!(matches!(job.status(),TransferStatus::Cancelled));}
                else {let TransferStatus::Failed {error,quarantined:false}=job.status() else {panic!("unsubmitted descendant must fail without claiming predecessor drain")};
                    assert!(error.contains("quarantined: physical predecessor unknown"));}
            }
        }
    }
    #[test]
    fn cancellation_does_not_erase_typed_physical_failure() {
        for failure in [false,true] {
            let (mut job,closed)=queued();job.launch();
            let _pending=job.pending.take().expect("worker owns launched pending until completion");
            closed.store(true,Ordering::Release);
            let error=if failure {DataFlowError::Io(std::io::Error::other("real IO failure"))}else{DataFlowError::Cancelled};
            job.finish(Event::AbortConfirmed,Some(Outcome::from_error(error)));
            assert!(job.releasable());assert_eq!(job.publication_failed(),failure);
            if failure {assert!(matches!(job.status(),TransferStatus::Failed {quarantined:false,..}));}
            else {assert!(matches!(job.status(),TransferStatus::Cancelled));}
        }
    }

    #[test]
    fn owner_eof_after_selection_cannot_split_launch_or_fake_a_commit() {
        let (mut job,closed)=queued();assert!(!job.cancelled());
        closed.store(true,Ordering::Release); // EOF after scheduler selection
        job.launch();job.pending.take();
        assert!(matches!(job.status(),TransferStatus::CancelRequested));
        assert!(!job.admit_publication());
        job.finish(Event::AbortConfirmed,None);
        assert!(matches!(job.status(),TransferStatus::Cancelled));assert!(job.releasable());
    }
    #[test]
    fn delegated_consumer_exit_cancels_work_without_claiming_io_completion() {
        let (mut job, parent_closed)=queued();
        let consumer_closed=Arc::new(AtomicBool::new(false));
        job.consumer=Some((OwnerToken {epoch:1,id:2},consumer_closed.clone()));
        job.launch();job.pending.take();
        consumer_closed.store(true,Ordering::Release);
        assert!(!parent_closed.load(Ordering::Acquire));
        assert!(!job.releasable());
        assert!(!job.admit_publication());
        job.finish(Event::AbortConfirmed,None);
        assert!(job.releasable());
        assert!(matches!(job.status(),TransferStatus::Cancelled));
    }
    #[test]
    fn owner_eof_after_expiry_selection_cannot_panic_the_worker() {
        let (mut job,closed)=queued();assert!(!job.cancelled());
        closed.store(true,Ordering::Release);job.expire();job.pending.take();
        assert!(matches!(job.status(),TransferStatus::Expired));assert!(job.releasable());
    }
    #[test]
    fn cancelled_capacity_continuation_can_relaunch_to_drain_its_native_fence() {
        for eof in [false,true] {
            let (mut job,closed)=queued();
            job.launch();let pending=job.pending.take().unwrap();
            if eof {closed.store(true,Ordering::Release);} else {job.cancel();}
            // Native IO may require another worker pass after a capacity
            // continuation. Reproduce complete()'s actual defer/requeue order.
            job.defer();job.pending=Some(pending);
            assert!(!job.releasable());
            job.launch();job.pending.take();
            assert!(!job.admit_publication());
            job.finish(Event::AbortConfirmed,None);
            assert!(matches!(job.status(),TransferStatus::Cancelled));
            assert!(job.releasable());
        }
    }
    #[test]
    fn capacity_continuation_yields_equal_priority_to_never_selected_work() {
        let (mut repeated,_)=queued();
        let (fresh,_)=queued();
        repeated.launch();repeated.defer();
        assert!(fresh.last_selected.is_none());
        assert!(repeated.last_selected.is_some());
        assert!(fresh.last_selected<repeated.last_selected);
    }
}

// Wake observers of this original job, independently of pool capacity changes.
// The ledger remains authoritative; removal only invalidates its observers.
#[derive(Default)]
struct JobSignal(Arc<omni_native_runtime::io::Notify>);
impl Drop for JobSignal {fn drop(&mut self) {self.0.notify_waiters();}}

pub(super) struct Job {
    pub prefix_declaration:Option<Arc<prefix::PrefixGroups>>,
    signal: JobSignal,
    // Service-owned reporting drains during shutdown, never owns compute pages.
    pub shutdown_owned:bool,
    pub cleanup:bool,
    pub computation:bool,
    // Failed physical allocation evidence survives selection/retry, but never its job.
    pub capacity_pressure:Vec<crate::memory::Location>,
    pub capacity_busy_at:Option<Instant>,
    pub allocation_released:bool,
    pub preload:Option<Arc<preload_source::Mailbox>>,
    // Reference to the original pending/active receiver, not another owner.
    pub preload_receiver:Option<std::sync::Weak<preload_batch::Commands>>,
    pub preload_receiver_slots:usize,
    pub preload_demand_boost:bool,
    pub receipt_retirable:bool,
    // Same-request retirement attachment; never a second result/owner table.
    pub receipt_owner:Option<u64>,
    pub preparation_batch:Option<Arc<super::requests::preparation_batch::PreparationBatch>>,
    // Immutable borrowed cleanup provenance from actual original DAG edges.
    // Only cross-batch sources with mandatory cleanup are retained here.
    pub preparation_borrows:Vec<Arc<super::requests::preparation_batch::PreparationBatch>>,
    pub native_reader:bool,
    pub staged_producer:bool,
    producer_result:Option<Arc<std::sync::OnceLock<Arc<super::super::request_refs::StagedRankPages>>>>,
    // Immutable selection from the original producer plan; no readiness authority.
    pub(super) producer_selections:Vec<super::super::request_refs::RankSelection>,
    pub binding: Option<Binding>,
    pub owner_closed: Option<Arc<AtomicBool>>,
    pub consumer:Option<(OwnerToken,Arc<AtomicBool>)>,
    execution: ExecutionState,
    cancelled: bool,
    outcome: Option<Outcome>,
    pub pending: Option<Pending>,
    // Unknown publication retains its input leases. Copy/allocation backends
    // already retain exact IO sources; do not retain unrelated match snapshots.
    pub quarantined: Option<Pending>,
    pub created: Instant,
    pub last_selected: Option<Instant>,
    // Original dependency provenance survives clearing ready edges. This hint
    // grants scheduling preference, never dependency or physical readiness.
    pub dependency_continuation:bool,
    pub deadline: Option<Instant>,
    pub synchronous: bool,
    // Bytes remain charged while this same job waits for a native fence.
    pub admission: Option<ByteCharge>,
    // Immutable identity of the single publication batch. Assigned
    // only when that group is admitted; no separate registration authority.
    pub publication_batch:Option<Arc<producer_group::PublicationBatchBinding>>,
    pub publication_group:Option<Arc<producer_group::PublicationBatchBinding>>,
    pub allocation_parent:Option<u64>,
    pub allocation_closing:bool,
    pub(super) publication_context:Option<super::requests::publication_context::PublicationAttachment>,
    pub(super) publication_slots:Vec<super::requests::publication_context::PublicationSlotRange>,
    pub(super) publication_extents:Vec<super::requests::publication_context::PublicationRange>,
    pub allocation_pools:Arc<[crate::memory::Location]>,
    // Immutable original-plan projection, shared by scheduling observations.
    // These original fields are the only projection; Arc grants no capacity.
    // Tuple is (pool, physical page bytes, new slots); unknown geometry
    // disables the optional scheduling hint and retains ordinary FIFO.
    pub allocation_write_needs:Option<Arc<[(crate::memory::Location,usize,usize)]>>,
    pub allocation_scope:Option<Arc<crate::lifecycle::RequestScope>>,
    pub allocation_growth:bool,
    pub allocation_read_pools:Vec<crate::memory::Location>,
    // Unique blocked target pools, a subset of allocation_pools for Allocation.
    pub allocation_blocked:Vec<(crate::memory::Location,CapacityTicket)>,
    // Immutable admission projection for Prefix -> PrepareAllocation -> initial Allocation
    // so concurrent newcomers cannot saturate a pool with read leases before an Allocation commits.
    pub prepare_prefix_pools:Arc<[crate::memory::Location]>,
    pub prepare_prefix_pages:usize,
    pub prepare_prefix_capacity:usize,
    pub prepare_prefix_signature:Option<[u64;4]>,
}

pub(super) struct AllocationScheduling {
    pools:Arc<[crate::memory::Location]>,
    needs:Option<Arc<[(crate::memory::Location,usize,usize)]>>,
    scope:Option<Arc<crate::lifecycle::RequestScope>>,growth:bool,readers:Vec<crate::memory::Location>,
}
impl AllocationScheduling {
    pub(super) fn from_plan(plan:&WorkPlan)->Self {
        let allocation_write_needs:Option<Vec<(crate::memory::Location,usize,usize)>>=if let WorkPlan::Allocation(work)=plan {(|| {
            let mut needs:HashMap<crate::memory::Location,(usize,usize)>=HashMap::new();
            for branch in &work.plan.branches {
                let reused=work.plan.reuse.as_ref().and_then(|reuse|reuse.branches.iter()
                    .find(|selected|selected.branch==branch.branch)).map_or(0,|selected|selected.indices.len());
                let count=branch.plan.cow_sources.len().checked_add(branch.plan.scratch_pages)?.checked_sub(reused)?;
                if count==0 {continue;}
                let entry=needs.entry(branch.plan.target.location.clone()).or_insert((branch.plan.page_bytes,0));
                if entry.0!=branch.plan.page_bytes {return None;}
                entry.1=entry.1.checked_add(count)?;
            }
            Some(needs.into_iter().map(|(pool,(bytes,count))|(pool,bytes,count)).collect())
        })()} else {Some(Vec::new())};
        let (allocation_pools,allocation_scope,allocation_growth,allocation_read_pools)=match plan {
            WorkPlan::Allocation(work)=>{let pools:Vec<_>=work.plan.write_locations().into_iter().cloned().collect();
                let growth=work.refs.holds_allocation_capacity(&work.scope,&pools);
                let mut readers=work.refs.allocation_read_locations(&work.scope);
                if let Some(resources)=work.plan.resources() {readers.extend(resources.capacity_locations().collect::<HashSet<_>>().into_iter().cloned());}
                readers.retain(|location|pools.contains(location));readers.sort();readers.dedup();
                (pools,Some(work.scope.clone()),growth,readers)},
            _=>(Vec::new(),None,false,Vec::new()),
        };
        Self {pools:allocation_pools.into(),needs:allocation_write_needs.map(Into::into),scope:allocation_scope,growth:allocation_growth,readers:allocation_read_pools}
    }
}

impl Job {
    pub(super) fn install_allocation_scheduling(&mut self,allocation:AllocationScheduling) {
        self.allocation_pools=allocation.pools;self.allocation_write_needs=allocation.needs;
        self.allocation_scope=allocation.scope;self.allocation_growth=allocation.growth;self.allocation_read_pools=allocation.readers;
        self.allocation_blocked.clear();
        // Resolution did not attempt physical allocation. Its first actual
        // capacity selection remains subject to ordinary FIFO and admission;
        // only genuine allocation retries retain the rotation timestamp.
        self.last_selected=None;
    }

    pub(super) fn install_prepared_producer(&mut self,plan:&WorkPlan)->Result<()> {
        let WorkPlan::Producer(work)=plan else {return Err(DataFlowError::Invalid("prepared producer plan".into()));};
        self.producer_result=Some(work.result.clone());self.allocation_parent=Some(work.allocation_operation);
        self.producer_selections=work.selections.clone();
        self.staged_producer=work.staging && work.request_coverage.is_none();
        if let Some(attachment)=&mut self.publication_context {
            attachment.selections=work.selections.clone();
            attachment.slots.retain(|slot|attachment.selections.iter().any(|rank|rank.participant==slot.participant && rank.branch==slot.branch && rank.indices.contains(&slot.index)));
        }
        // Producer completion, not its registration receipt, retires this job.
        self.receipt_retirable=false;
        Ok(())
    }

    pub(super) fn observation_signal(&self)->Arc<omni_native_runtime::io::Notify> {self.signal.0.clone()}
    pub fn reserved_bytes(&self)->usize {self.admission.as_ref().map_or(0,ByteCharge::bytes)}

    pub fn producer_dependency(&self)->Result<Arc<std::sync::OnceLock<Arc<super::super::request_refs::StagedRankPages>>>> {
        self.producer_result.clone().ok_or_else(||DataFlowError::Invalid("dependency is not a native producer operation".into()))
    }
    pub fn native_read_committed(&self)->bool {
        self.progress()==Progress::Committed && matches!(&self.outcome,Some(Outcome::NativeRead))
    }
    pub fn frozen_ranges(&self)->Result<Arc<super::super::request_refs::CompletedRequestRanges>> {
        match &self.outcome {
            Some(Outcome::NativeRangesFrozen(ranges)) if self.progress()==Progress::Committed=>Ok(ranges.clone()),
            _=>Err(DataFlowError::Busy("native private ranges not frozen".into())),
        }
    }
    pub fn producer_group(&self)->Result<Arc<producer_group::NativeProducerGroup>> {
        match &self.outcome {
            Some(Outcome::NativeProducerGroup(group)) if self.progress()==Progress::Committed=>Ok(group.clone()),
            _=>Err(DataFlowError::Busy("native producer group not committed".into())),
        }
    }
    pub fn produced(&self)->Result<Arc<super::super::request_refs::StagedRankPages>> {
        match &self.outcome {
            Some(Outcome::NativeProduced(pages)) if self.progress()==Progress::Committed=>Ok(pages.clone()),
            _=>Err(DataFlowError::Busy("native producer not committed".into())),
        }
    }
    pub fn new(pending: Pending, created: Instant, deadline: Option<Instant>, synchronous: bool) -> Self {
        let prefix_declaration=match &pending.plan {WorkPlan::Prefix(work)=>Some(work.declaration()),_=>None};
        let publication_group=match &pending.plan {WorkPlan::ProducerGroup(work)=>Some(work.binding.clone()),_=>None};
        let cleanup=matches!(&pending.plan,WorkPlan::Cleanup(_));
        let computation=matches!(&pending.plan,WorkPlan::Computation(_));
        let consumer=None;
        let preload=match &pending.plan {WorkPlan::PreloadSource(work)=>Some(work.mailbox.clone()),_=>None};
        let preload_receiver=match &pending.plan {WorkPlan::Preload(work)=>Some(Arc::downgrade(&work.control)),_=>None};
        let preload_receiver_slots=match &pending.plan {WorkPlan::Preload(work)=>work.control.reserved_connections(),_=>0};
        let native_reader=matches!(&pending.plan,WorkPlan::Reader(work) if !work.pool)
            || matches!(&pending.plan,WorkPlan::Tensor(work) if work.is_remote_source());
        // A computation has a physical completion receipt, not produced pages.
        // The shared retirement gate still requires its real fence to be releasable.
        let receipt_owner=match &pending.plan {WorkPlan::NativeOperation(work)=>work.operation.retirement_owner(),_=>None};
        let receipt_retirable=matches!(&pending.plan,WorkPlan::NativeOperation(_)|WorkPlan::Tensor(_)|WorkPlan::Reader(_)|WorkPlan::Prefix(_)|WorkPlan::Computation(_));
        let producer_result=match &pending.plan {WorkPlan::Producer(work)=>Some(work.result.clone()),_=>None};
        let producer_selections=match &pending.plan {WorkPlan::Producer(work)=>work.selections.clone(),_=>vec![]};
        let staged_producer=matches!(&pending.plan,WorkPlan::Producer(work) if work.staging && work.request_coverage.is_none());
        let allocation_parent=match &pending.plan {WorkPlan::DeferredProducer(work)=>Some(work.allocation_operation),WorkPlan::ProducerGroup(work)=>Some(work.allocation_operation),WorkPlan::Producer(work)=>Some(work.allocation_operation),WorkPlan::Landing(work)=>Some(work.allocation_operation),WorkPlan::RemoteSource(work)=>work.allocation_operation,_=>None};
        let allocation=AllocationScheduling::from_plan(&pending.plan);
        let (prepare_prefix_pools,prepare_prefix_pages,prepare_prefix_capacity,prepare_prefix_signature)=match &pending.plan {
            WorkPlan::Prefix(work)=>(work.target_locations().into(),work.target_page_count(),work.target_pool_capacity(),Some(work.prefix_signature())),
            WorkPlan::PrepareAllocation(work)=>(work.prefix_pools.clone(),work.prefix_pages,work.prefix_capacity,work.prefix_signature),
            WorkPlan::Allocation(work) if !work.scope.allocation_admitted()=>{
                let pages=work.plan.branches.iter().map(|b|b.plan.read_pages.len()+b.plan.cow_sources.len()+b.plan.scratch_pages).max().unwrap_or(0);
                (allocation.pools.clone(),pages,usize::MAX,None)
            },
            _=>(Arc::from([]),0,usize::MAX,None),
        };
        Self { prefix_declaration,publication_context:None,publication_slots:vec![],publication_extents:vec![],signal:JobSignal::default(),shutdown_owned:matches!(&pending.plan,WorkPlan::MetadataSync(_)),publication_batch:None,publication_group,cleanup,computation,capacity_pressure:Vec::new(),capacity_busy_at:None,allocation_released:false,allocation_closing:false,preload,preload_receiver,preload_receiver_slots,preload_demand_boost:false,receipt_retirable,receipt_owner,preparation_batch:None,preparation_borrows:Vec::new(),native_reader,staged_producer,producer_result,producer_selections, binding: None, owner_closed: None, consumer, execution: ExecutionState::new(), cancelled: false, outcome: None,
            dependency_continuation:!pending.after.is_empty() || !pending.frontier.is_empty(),pending: Some(pending), quarantined:None, created, last_selected:None, deadline, synchronous, admission:None,allocation_parent,allocation_pools:allocation.pools,allocation_write_needs:allocation.needs,allocation_scope:allocation.scope,allocation_growth:allocation.growth,allocation_read_pools:allocation.readers,allocation_blocked:Vec::new(),
            prepare_prefix_pools,prepare_prefix_pages,prepare_prefix_capacity,prepare_prefix_signature }
    }
    pub(super) fn progress(&self) -> Progress { self.execution.snapshot(self.cancelled()).progress }
    fn apply(&mut self, event: Event) {
        // Only the scheduler holding its state lock calls these methods. A
        // violation is an executor bug, never an untrusted client transition.
        self.execution.apply(event, self.cancelled()).expect("physical execution transition");
    }
    pub fn cancelled(&self) -> bool {
        !self.cleanup && (self.consumer_closed() || self.cancelled || self.owner_closed.as_ref().is_some_and(|closed| closed.load(Ordering::Acquire)))
    }
    pub fn consumer_closed(&self)->bool {
        self.consumer.as_ref().is_some_and(|(_,closed)|closed.load(Ordering::Acquire))
    }
    // A close flag can project queued work as Cancelled before the bounded
    // drain removes its queue/target admission. Never reap that work early.
    pub fn releasable(&self) -> bool { self.pending.is_none() && self.progress().terminal() }
    pub(super) fn is_producer(&self) -> bool { self.producer_result.is_some() }
    pub(super) fn diagnostic_error(&self) -> Option<&str> {
        match self.outcome.as_ref() {
            Some(Outcome::Failed(message)) => Some(message.as_str()),
            Some(Outcome::Expired) => Some("expired"),
            _ => None,
        }
    }
/// Batch cancellation also revokes future admission through already
/// terminal preparation members, without rewriting their physical outcome.
pub(super) fn close_preparation_admission(&mut self) {
    self.cancel();self.cancelled=true;
}
    pub(super) fn preparation_admission_closed(&self)->bool {self.cancelled && self.preparation_batch.is_some()}
    /// Whether cancel can affect this original physical lifecycle. Unknown
    /// effects and mandatory cleanup cannot be changed by cancellation intent.
    pub(super) fn accepts_cancellation(&self)->bool {
        !self.cleanup && !self.releasable() && self.progress()!=Progress::Quarantined
    }
    pub fn cancel(&mut self) {
        if self.accepts_cancellation() { self.cancelled = true;
            self.signal.0.notify_waiters();
            if let Some(fence)=self.pending.as_ref().and_then(|p|p.plan.native_events()) {fence.notify();}
        }
    }
    pub fn take_cancelled_pending(&mut self) -> Option<Pending> {
        // These buffers were exposed to a producer before queue admission.
        // Cancellation must go through the real event watcher and worker.
        if self.pending.as_ref().is_some_and(|p| p.plan.owns_producer()) { return None; }
        if self.progress() == Progress::Cancelled { self.pending.take() } else { None }
    }
    pub fn expire(&mut self) {
        self.execution.apply(Event::AbortConfirmed, false).expect("queued expiry");
        self.outcome = Some(Outcome::Expired);
        self.signal.0.notify_waiters();
    }
    pub fn launch(&mut self) {
        // Scheduler selected this job under its lock. Owner EOF can concurrently
        // flip its shared flag; it cannot split one launch decision into an
        // invalid reducer transition. Later gates still observe cancellation.
        self.execution.apply(Event::Reserve, false).expect("selected reserve");
        self.execution.apply(Event::Launch, false).expect("selected launch");
        self.last_selected=Some(Instant::now());
    }
    pub fn admit_publication(&mut self) -> bool {
        self.apply(Event::Fence);
        if self.cancelled() { false } else {
            self.execution.apply(Event::BeginCommit, false).expect("fenced commit admission");true
        }
    }
    pub fn defer(&mut self) {
        // A native continuation can still own exposed grants and must re-enter
        // the worker after its real fence. Cancellation is an intent/projection
        // here, not a terminal reducer event that would forbid that re-entry.
        // Non-native cancelled work is dropped by complete() without requeue.
        self.execution.apply(Event::CapacityUnavailable,false).expect("physical capacity continuation");
    }
    pub fn reject_dependency(&mut self, predecessor: u64, cause: &TransferStatus) {
        // No physical effect exists. A concurrent owner EOF may flip the close
        // flag without this lock; record the rejection against the underlying
        // queued reducer, not its transient cancellation projection.
        assert_eq!(self.execution.snapshot(false).progress, Progress::WaitingCapacity);
        let cancelled=matches!(cause,TransferStatus::Cancelled|TransferStatus::CancelRequested);
        self.execution.apply(Event::AbortConfirmed, cancelled).expect("queued dependency rejection");
        // Record typed cancellation only after aborting the underlying queued
        // state; its cancellation projection is already terminal, not an IO fence.
        self.cancelled |= cancelled;
        // Debug-formatting an existing Failed string escapes every earlier
        // backslash again. Preserve its text so a dependency chain grows only
        // by one predecessor label per hop, including the original IO cause.
        let cause = match cause {
            TransferStatus::Failed {error, quarantined: false} => error.clone(),
            TransferStatus::Failed {error, quarantined: true} => format!("quarantined: {error}"),
            status => format!("{status:?}"),
        };
        self.outcome=Some(if cancelled {Outcome::Cancelled}else{Outcome::Failed(format!("predecessor job {predecessor} did not commit: {cause}"))});
        self.signal.0.notify_waiters();
    }
    pub fn finish(&mut self, event: Event, outcome: Option<Outcome>) {
        if matches!(&outcome,Some(Outcome::Cancelled)) {self.cancelled=true;}
        self.apply(event);
        self.outcome = outcome;
        self.signal.0.notify_waiters();
    }
    pub(super) fn publication_failed(&self)->bool {
        matches!(&self.outcome,Some(Outcome::Failed(_)|Outcome::Expired))
    }
    pub fn status(&self) -> TransferStatus {self.status_projection(false)}
    // Derived from the same physical fence and execution state as full reports.
    // None means a retained producer still prevents terminal observation.
    pub(super) fn observation_progress(&self)->Option<Progress> {
        if self.pending.as_ref().is_some_and(|p|p.plan.owns_producer())
            && (self.cancelled() || !self.pending.as_ref().unwrap().plan.native_ready()) {return None;}
        Some(self.progress())
    }
    pub fn status_projection(&self,native_completion:bool) -> TransferStatus {
        let Some(progress)=self.observation_progress() else {
            return if self.cancelled() {TransferStatus::CancelRequested} else {TransferStatus::Running};
        };
        match progress {
            Progress::WaitingCapacity => {
                if self.pending.as_ref().is_some_and(|p| !p.after.is_empty() || !p.frontier.is_empty()) {
                    TransferStatus::WaitingDependencies
                } else if self.pending.as_ref().is_some_and(|p| p.waiting_for.is_some()) {
                    TransferStatus::WaitingCapacity
                } else { TransferStatus::Queued }
            }
            Progress::Reserved | Progress::InFlight | Progress::Fenced | Progress::MetadataPending => {
                if self.cancelled() { TransferStatus::CancelRequested } else { TransferStatus::Running }
            }
            Progress::Cancelled => match self.outcome.as_ref() {
                Some(Outcome::Failed(error))=>TransferStatus::Failed {error:error.clone(),quarantined:false},
                Some(Outcome::Expired)=>TransferStatus::Expired,
                _=>TransferStatus::Cancelled,
            },
            Progress::Committed => match self.outcome.as_ref().expect("committed copy receipt") {
                Outcome::NativeRangesFrozen(ranges)=>TransferStatus::NativeRangesFrozen {ranges:ranges.rows().map(crate::service::remote::FrozenRangeDescriptor::from).collect(),cancel_requested:self.cancelled()},
                Outcome::NativeOperation(receipt)=>TransferStatus::NativeOperation {receipt:receipt.clone(),cancel_requested:self.cancelled()},
                Outcome::NativeRead=>TransferStatus::NativeRead {cancel_requested:self.cancelled()},
                Outcome::MetadataSynced(pending)=>TransferStatus::MetadataSynced {pending:*pending},
                Outcome::ResourcesReleased=>TransferStatus::ResourcesReleased,
                Outcome::PoolClosed=>TransferStatus::PoolClosed {cancel_requested:self.cancelled()},
                Outcome::TensorReady(receipt)=>TransferStatus::TensorReady {receipt:receipt.clone(),cancel_requested:self.cancelled()},
                Outcome::Resharded(allocations)=>TransferStatus::Resharded {allocations:allocations.clone(),cancel_requested:self.cancelled()},
                Outcome::PrefixMatched(pages)=>TransferStatus::PrefixMatched {pages:*pages,cancel_requested:self.cancelled()},
                Outcome::Complete { allocation, source_retired, retirement_error } => TransferStatus::Complete {
                    allocation: allocation.clone(), source_retired: *source_retired,
                    retirement_error: retirement_error.clone(), cancel_requested: self.cancelled(),
                },
                Outcome::Prepared {branches} if branches.len()==1 && branches[0].branch==0 => TransferStatus::Prepared {
                    read_pages:branches[0].read_pages,pages:branches[0].pages,page_bytes:branches[0].page_bytes,
                    assignment:branches[0].assignment.clone(),
                    cancel_requested:self.cancelled(),
                },
                Outcome::Prepared {branches} => TransferStatus::PreparedGroup {branches:branches.clone(),cancel_requested:self.cancelled()},
                Outcome::NativeProducerGroup(group)=>TransferStatus::NativeProducerGroup {
                    allocation_operation:group.allocation_operation,
                    producer_operations:group.producers.iter().map(|(operation,_)|*operation).collect(),
                    page_count:group.producers.iter().map(|(_,rows)|rows.rows.len()).sum(),cancel_requested:self.cancelled(),
                },
                Outcome::NativeProduced(pages) if native_completion=>TransferStatus::NativeProducedSummary {
                    page_count:pages.rows.len(),cancel_requested:self.cancelled(),
                },
                Outcome::NativeProduced(pages)=>TransferStatus::NativeProduced {
                    allocation_operation:pages.allocation_operation,
                    pages:pages.rows.iter().map(|(page,replica,allocation)|ProducedPage {page:page.clone(),replica:replica.clone(),allocation:allocation.clone()}).collect(),
                    allocation_members:{
                        let mut indices=BTreeMap::<_,Vec<usize>>::new();
                        for (index,participant) in pages.row_participants.iter().enumerate() {
                            indices.entry(*participant).or_default().push(index);
                        }
                        pages.allocated_members.iter().map(|(participant,replica)|ProducedMember {
                            participant:*participant,replica:replica.clone(),
                            page_indices:indices.remove(participant).unwrap_or_default(),
                        }).collect()
                    },
                    cancel_requested:self.cancelled(),
                },
                _ => unreachable!("commit requires confirmed receipt"),
            },
            Progress::Failed | Progress::Quarantined => match self.outcome.as_ref().expect("failed copy evidence") {
                Outcome::Expired => TransferStatus::Expired,
                Outcome::Failed(error) => TransferStatus::Failed {
                    error: error.clone(), quarantined: self.progress() == Progress::Quarantined,
                },
                _ => unreachable!("failure requires failure evidence"),
            },
        }
    }
}
