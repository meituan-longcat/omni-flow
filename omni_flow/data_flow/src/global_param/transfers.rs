//! Bounded scheduling over real physical replicas, never the prototype slot ledger.
#[path="transfers/scheduler/byte_budget.rs"]
mod byte_budget;
use byte_budget::ByteBudget;
pub(crate) use byte_budget::ByteCharge;
#[path="transfers/io/published_read.rs"]
pub mod published_read;
#[path="transfers/io/landing.rs"]
mod landing;
pub use landing::{LandingCopy,LandingPlan,LandingSlot,FrozenSourceIndex,FrozenLandingTarget,FrozenLandingPlan,RequestCopyGrant};
#[path="transfers/preload/preload_protocol.rs"]
mod preload_protocol;
pub use preload_protocol::{PreloadDirection,PreloadPlacement,PreloadTarget};
#[path="transfers/preload/staged.rs"]
pub mod staged_preload;
pub use staged_preload::{
    ProductionStageSchedule, ProductionStageSpec, StageStepCounter, target_uses_staged_preload,
};
#[path="transfers/preload/preload_control.rs"]
mod preload_control;
#[path="transfers/preload/preload_batch.rs"]
mod preload_batch;
pub use preload_batch::{PreloadSourceMember,PreloadSourceAssignment,PreloadProducer};
#[path="transfers/preload/preload.rs"]
mod preload;
#[path="transfers/preload/source.rs"]
mod preload_source;
pub use preload::PreloadBinding;
pub(crate) use preload_source::LocalPreloadBindings;
use super::replicas::{ReplicaStore, ReplicaKey, PageIdentity, Allocation};
use crate::types::{DataFlowError, Result, TransferKind};
use crate::core::lifecycle::{Event, ExecutionState, Progress};
use parking_lot::Mutex;
use crate::memory::{CapacityEvents, CapacityTicket};
use serde::{Deserialize, Serialize};
use serde_json::{json,Value};
use std::{collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque}, sync::{Arc, atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering}}, time::{Duration, Instant}};

#[derive(Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct TransferLimits {
    pub workers: usize,
    /// Admission budget for work awaiting execution or actively executing.
    /// Parked native grants retain record/byte charges until their real fence.
    /// Fence completions can return already-admitted work above this watermark;
    /// new work is then rejected until the scheduler drains below it.
    pub capacity: usize, pub reserved_demand: usize,
    pub max_records: usize, pub max_active_bytes: usize, pub aging_ms: u64,
}
impl Default for TransferLimits {
    fn default() -> Self {
        Self {
            workers: 32,
            capacity: 2048,
            reserved_demand: 256,
            max_records: crate::global_param::limits::DEFAULT_TABLE_LIMIT,
            max_active_bytes: 64usize * 1024 * 1024 * 1024,
            aging_ms: 100,
        }
    }
}
impl TransferLimits {
    pub fn validate(&self) -> Result<()> {
        if self.workers == 0 || self.workers > 64 || self.capacity == 0 || self.capacity > 4096
            || self.reserved_demand >= self.capacity || self.max_records < self.capacity
            || self.max_records > crate::global_param::limits::DEFAULT_TABLE_LIMIT || self.max_active_bytes == 0 || !(1..=crate::global_param::limits::MAX_TRANSFER_AGING_MS).contains(&self.aging_ms) {
            return Err(DataFlowError::Invalid("physical transfer limits".into()));
        }
        Ok(())
    }
}
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct TransferToken { pub epoch: u64, pub id: u64 }
/// Generic native operation receipt: holds a compact JSON envelope (directly
/// readable via `Deref<Target = Value>`) plus optional typed `TransferStatus`
/// attachments serialized inline at their matching envelope keys without
/// materializing intermediate `serde_json::Value` trees.
#[derive(Clone, Debug)]
pub struct NativeReceipt {
    envelope: Arc<Value>,
    attachments: Arc<[(&'static str, TransferStatus)]>,
    publication_context: Option<Arc<crate::service::resource_prepare::CompactPublicationContext>>,
    compact_aligned: bool,
}
impl NativeReceipt {
    pub fn from_value(value: Value) -> Self {
        Self { envelope: Arc::new(value), attachments: Arc::from([]), publication_context: None, compact_aligned: false }
    }
    pub fn with_attachments(envelope: Value, attachments: Vec<(&'static str, TransferStatus)>) -> Self {
        Self { envelope: Arc::new(envelope), attachments: attachments.into(), publication_context: None, compact_aligned: false }
    }
    pub fn with_compact_attachments(envelope: Value, attachments: Vec<(&'static str, TransferStatus)>, compact_aligned: bool) -> Self {
        Self { envelope: Arc::new(envelope), attachments: attachments.into(), publication_context: None, compact_aligned }
    }
    pub fn with_compact_preparation_attachments(
        envelope: Value,
        attachments: Vec<(&'static str, TransferStatus)>,
        publication_context: Option<crate::service::resource_prepare::CompactPublicationContext>,
        compact_aligned: bool,
    ) -> Self {
        Self {
            envelope: Arc::new(envelope),
            attachments: attachments.into(),
            publication_context: publication_context.map(Arc::new),
            compact_aligned,
        }
    }
    pub fn into_value(self) -> Value {
        Arc::unwrap_or_clone(self.envelope)
    }
}
impl From<Value> for NativeReceipt {
    fn from(value: Value) -> Self { Self::from_value(value) }
}
impl From<Arc<Value>> for NativeReceipt {
    fn from(envelope: Arc<Value>) -> Self { Self { envelope, attachments: Arc::from([]), publication_context: None, compact_aligned: false } }
}
impl std::ops::Deref for NativeReceipt {
    type Target = Value;
    fn deref(&self) -> &Value { &self.envelope }
}
struct CompactPreparedGroup<'a> {
    branches: &'a [super::allocation_group::AllocationSummary],
    cancel_requested: bool,
}
struct CompactBranch<'a> {
    summary: &'a super::allocation_group::AllocationSummary,
    include_assignment: bool,
}
impl Serialize for CompactBranch<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(Some(5))?;
        map.serialize_entry("branch", &self.summary.branch)?;
        map.serialize_entry("read_pages", &self.summary.read_pages)?;
        map.serialize_entry("pages", &self.summary.pages)?;
        map.serialize_entry("page_bytes", &self.summary.page_bytes)?;
        if self.include_assignment {
            map.serialize_entry("assignment", &self.summary.assignment)?;
        } else {
            map.serialize_entry("assignment", &Option::<()>::None)?;
        }
        map.end()
    }
}
impl Serialize for CompactPreparedGroup<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::{SerializeMap, SerializeSeq};
        struct Branches<'a>(&'a [super::allocation_group::AllocationSummary]);
        impl Serialize for Branches<'_> {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
                let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
                for (idx, summary) in self.0.iter().enumerate() {
                    seq.serialize_element(&CompactBranch { summary, include_assignment: idx == 0 })?;
                }
                seq.end()
            }
        }
        let mut map = serializer.serialize_map(Some(4))?;
        map.serialize_entry("state", "prepared_group")?;
        map.serialize_entry("shared_assignment", &true)?;
        map.serialize_entry("branches", &Branches(self.branches))?;
        map.serialize_entry("cancel_requested", &self.cancel_requested)?;
        map.end()
    }
}
impl Serialize for NativeReceipt {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        if self.attachments.is_empty() && self.publication_context.is_none() {
            return self.envelope.serialize(serializer);
        }
        let Some(map) = self.envelope.as_object() else {
            return self.envelope.serialize(serializer);
        };
        use serde::ser::SerializeMap;
        let mut state = serializer.serialize_map(Some(map.len()))?;
        for (key, value) in map {
            if key == "publication_context" {
                if let Some(compact_ctx) = &self.publication_context {
                    state.serialize_entry(key, compact_ctx.as_ref())?;
                    continue;
                }
            }
            if let Some((_, status)) = self.attachments.iter().find(|(name, _)| *name == key.as_str()) {
                if self.compact_aligned {
                    if let TransferStatus::PreparedGroup { branches, cancel_requested } = status {
                        if branches.len() > 1
                            && branches[0].assignment.is_some()
                            && branches[1..].iter().all(|b| b.assignment == branches[0].assignment)
                        {
                            state.serialize_entry(key, &CompactPreparedGroup { branches, cancel_requested: *cancel_requested })?;
                            continue;
                        }
                    }
                }
                state.serialize_entry(key, status)?;
            } else {
                state.serialize_entry(key, value)?;
            }
        }
        state.end()
    }
}

#[derive(Clone, Debug, Serialize)]
#[serde(tag="state", rename_all="snake_case")]
pub enum TransferStatus {
    NativeOperation {receipt:NativeReceipt,cancel_requested:bool},
    Queued, WaitingCapacity, WaitingDependencies, Running, CancelRequested, Cancelled, Expired,
    Complete { allocation: Allocation, source_retired: bool, retirement_error: Option<String>, cancel_requested: bool },
    /// Held prefix + unpublished writes, not a producer/provider Ready receipt.
    Prepared { read_pages: usize, pages: usize, page_bytes: usize, assignment:Option<super::allocation_plan::PageSlotAssignment>, cancel_requested: bool },
    PreparedGroup { branches: Arc<[super::allocation_group::AllocationSummary]>, cancel_requested: bool },
    NativeProduced { pages:Vec<ProducedPage>, allocation_operation:u64, allocation_members:Vec<ProducedMember>, cancel_requested:bool },
    /// The same committed producer receipt, projected without resource descriptors.
    /// Page ownership and physical completion remain in the original job.
    #[serde(rename="native_produced")]
    NativeProducedSummary { page_count:usize, cancel_requested:bool },
    NativeRangesFrozen {ranges:Vec<crate::service::remote::FrozenRangeDescriptor>,cancel_requested:bool},
    NativeProducerGroup {allocation_operation:u64,producer_operations:Vec<u64>,page_count:usize,cancel_requested:bool},
    NativeRead {cancel_requested:bool},
    PoolClosed {cancel_requested:bool},
    MetadataSynced {pending:bool},
    ResourcesReleased,
    TensorReady {receipt:TensorReceipt,cancel_requested:bool},
    Resharded {allocations:Vec<Allocation>,cancel_requested:bool},
    PrefixMatched {pages:usize,cancel_requested:bool},
    Failed { error: String, quarantined: bool },
}
impl TransferStatus {
    // An unknown outcome can be returned, but is not a release boundary.
    fn has_result(&self) -> bool { !matches!(self,Self::Queued|Self::WaitingCapacity|Self::WaitingDependencies|Self::Running|Self::CancelRequested) }
}
#[derive(Serialize)]
pub struct TransferPlan {
    pub page: PageIdentity, pub source: ReplicaKey, pub target: ReplicaKey,
    pub kind: TransferKind, pub retire_source: bool, pub queue_timeout: Option<Duration>,
}
#[path="transfers/scheduler/work.rs"]
mod work;
#[path="transfers/scheduler/deferred_allocation.rs"]
mod deferred_allocation;
pub(crate) use deferred_allocation::{PreparationSource,DeferredAllocationResolver,DeferredPreparationAllocation};
#[cfg(test)]
pub(crate) use deferred_allocation::DeferredPreparationProducer;
#[path="transfers/io/reshard.rs"]
mod reshard;
#[path="transfers/publication/native_fence.rs"]
mod native_fence;
#[path="transfers/publication/producer.rs"]
mod producer;
#[path="transfers/publication/producer_group.rs"]
mod producer_group;
pub use producer_group::{NativeProducerGroup,MAX_PUBLICATION_BATCH_PRODUCERS};
#[path="transfers/io/reader.rs"]
mod reader;
#[path="transfers/io/reader_remote.rs"]
mod reader_remote;
pub use reader_remote::RemoteSourcePlan;
#[path="transfers/matching/prefix.rs"]
mod prefix;
#[path="transfers/matching/materializer.rs"]
mod sequence_materializer;
pub(crate) use sequence_materializer::{SequenceFence,SequenceConsumer,joined_copy};
#[path="transfers/tiering/tiers.rs"]
mod tiers;
pub use tiers::{TierMaintenance,TierPolicy,LayoutMergePolicy,TierTick};
pub use sequence_materializer::{MaterializerFuture,PreparedMaterialization,SequenceMaterializer,SequenceMaterialization,SequencePageTarget};
#[path="transfers/tensor/tensor_resources.rs"]
mod tensor_resources;
#[path="transfers/tensor/tensor_remote.rs"]
mod tensor_remote;
pub use tensor_remote::{RemoteTensorSelector,TensorAllocationDescriptor};
pub use tensor_resources::{TmpTensorPlan,WeightTensorPlan,TensorReceipt,TensorView,TmpTensorMutation,TensorRefTarget};
pub use producer::{ProducerPlan,ProducedPage,ProducedMember};
use work::{WorkPlan, AllocationWork};
// `after` contains request operation IDs during preflight, scheduler job IDs
// after admission. Registered producer batches may add backward in-batch edges;
// all other edges require an already-admitted operation of this request.
struct Pending {
    plan: WorkPlan, bytes: usize, waiting_for: Option<Vec<CapacityTicket>>,
    after: Vec<u64>, frontier: Vec<ProducerToken>,
}
#[path="transfers/scheduler/job.rs"]
mod job;
use job::{Job, Outcome};
#[path="transfers/scheduler/requests.rs"]
mod requests;
pub use requests::{ChildBatchLifecycle,CheckpointStagingDeclaration,OwnerToken, OperationReport,RequestChildRelease,ComputationPlan,ServingDeclaration,ServingBorrow,ServingParticipant};
pub use requests::{PublicationAllocationExpectation,PublicationSlotRange,PublicationDomain,PublicationIdentity,PublicationKind,PublicationAllocation,PublicationContextLane,PublicationRange,PublicationContextDeclaration,PublicationLane,PublicationContextRef,PublicationCompletion};
pub(crate) use requests::{PublicationContextAdmission,SharedIdentityValue};
pub use requests::{ProducerSpec,ProducerToken,ProducerProgress,PublicationDrain,PublicationReport,PublicationRetirement};
use requests::{Owner, Binding};
pub(crate) use requests::OwnerResources;
// Disjoint states of the original pending queue, not a second scheduling
// index. Parked IO retains its job/ownership and stays visible to drain and
// accounting. Selecting executable work never walks that parked population.
fn transfer_monotonic_ms() -> u64 {
    static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64
}
struct TransferProgressMirror {
    active: AtomicUsize,
    last_progress_ms: AtomicU64,
}
impl Default for TransferProgressMirror {
    fn default() -> Self {
        Self {
            active: AtomicUsize::new(0),
            last_progress_ms: AtomicU64::new(transfer_monotonic_ms()),
        }
    }
}
impl TransferProgressMirror {
    fn note_progress(&self) {
        self.last_progress_ms.store(transfer_monotonic_ms(), Ordering::Release);
    }
}
#[derive(Default)]
struct PendingQueue {runnable:BTreeSet<u64>,native:BTreeSet<u64>,runnable_hint:Option<Arc<AtomicUsize>>,progress:Option<Arc<TransferProgressMirror>>}
impl PendingQueue {
    #[cfg(test)]
    fn with_hint(hint:Arc<AtomicUsize>)->Self {Self {runnable:BTreeSet::new(),native:BTreeSet::new(),runnable_hint:Some(hint),progress:None}}
    fn with_hints(hint:Arc<AtomicUsize>,progress:Arc<TransferProgressMirror>)->Self {Self {runnable:BTreeSet::new(),native:BTreeSet::new(),runnable_hint:Some(hint),progress:Some(progress)}}
    fn sync_hint(&self) {
        if let Some(hint)=&self.runnable_hint {
            let len=self.runnable.len();
            if len>0 && hint.load(Ordering::Relaxed)==0 {
                if let Some(progress)=&self.progress {progress.note_progress();}
            }
            hint.store(len,Ordering::Release);
        }
    }
    fn insert(&mut self,id:u64)->bool {
        if self.native.contains(&id) {false} else {let changed=self.runnable.insert(id);if changed {self.sync_hint();} changed}
    }
    fn remove(&mut self,id:&u64)->bool {
        let runnable=self.runnable.remove(id);if runnable {self.sync_hint();} self.native.remove(id)||runnable
    }
    fn contains(&self,id:&u64)->bool {self.runnable.contains(id)||self.native.contains(id)}
    fn len(&self)->usize {self.runnable.len()+self.native.len()}
    fn is_empty(&self)->bool {self.runnable.is_empty()&&self.native.is_empty()}
    fn iter(&self)->impl Iterator<Item=&u64> {self.runnable.union(&self.native)}
    #[cfg(test)]
    fn first(&self)->Option<&u64> {self.iter().next()}
    fn retain(&mut self,mut keep:impl FnMut(&u64)->bool) {self.runnable.retain(&mut keep);self.native.retain(keep);self.sync_hint();}
    #[cfg(test)]
    fn clear(&mut self) {self.runnable.clear();self.native.clear();self.sync_hint();}
    fn park(&mut self,id:u64) {if self.runnable.remove(&id) {self.sync_hint();} self.native.insert(id);}
    fn unpark(&mut self,id:u64) {if self.native.remove(&id) {self.runnable.insert(id);self.sync_hint();}}
}
impl FromIterator<u64> for PendingQueue {
    fn from_iter<T:IntoIterator<Item=u64>>(ids:T)->Self {Self {runnable:ids.into_iter().collect(),native:BTreeSet::new(),runnable_hint:None,progress:None}}
}
struct State {
    next_owner: u64, owners: HashMap<u64, Owner>, requests: usize, closing: VecDeque<u64>,
    next: u64, jobs: HashMap<u64,Job>, queue: PendingQueue, active: usize, bytes: Arc<ByteBudget>,
    progress: Option<Arc<TransferProgressMirror>>,
    // Derived original execution IDs only. Job/ExecutionState retains every
    // resource, cancellation, receipt and physical fence. PendingQueue's APIs
    // stay pending-only; retained terminal/unknown evidence remains in jobs.
    executing_ids:BTreeSet<u64>,
    background: usize, pages: HashSet<PageIdentity>, targets: HashMap<(PageIdentity,ReplicaKey),usize>, stopping: bool,
    preload_sessions:HashMap<String,BTreeSet<u64>>,
    // Derived lookup only. Jobs retain all ownership, cancellation and IO fences.
    preload_receivers:BTreeSet<u64>,
    // Derived scheduling obligations only; native fence ownership stays in jobs.
    native_obligations:BTreeSet<u64>,
    native_obligations_hint:Option<Arc<AtomicUsize>>,
    // Negative scheduling observation, invalidated by the existing event revision
    // or its deadline. Never owns resources or determines physical completion.
    idle_scan:Option<(u64,Option<Instant>)>,
    // Separate negative scan cache for FastForeground workers so skipping
    // slow/IO work never poisons the All-worker `idle_scan` while peer
    // FastForeground workers avoid repeated full queue rescans on the same revision.
    idle_scan_fast:Option<(u64,Option<Instant>)>,
    // One preferred dependency continuation wave, then ordinary FIFO, per
    // priority rank. Derived fairness only; jobs retain every resource/fence.
    continuation_deferred:[bool;256],
    /// Scoped multi-stage preparation footprints (e.g. `prepare_checkpoint_resources`
    /// holding Stage-1 `Prefix` read pins across checkpoint materialization until
    /// Stage-2 `Allocation` admits or the preparation drains).
    multistage_prepares: HashMap<requests::Binding, MultistagePrepareFootprint, ahash::RandomState>,
}
struct MultistagePrepareFootprint {
    refcount: usize,
    scope: Option<Arc<crate::lifecycle::RequestScope>>,
    pools: Arc<[crate::memory::Location]>,
    pages: usize,
    signature: Option<[u64; 4]>,
    stage1_committed: bool,
}
/// RAII guard retaining a request's committed Stage-1 `Prefix` slot footprint
/// inside `worker.rs`'s `active_prepare` admission gate across multi-stage
/// preparations until Stage-2 `Allocation` commits or the RPC drains.
pub(crate) struct MultistagePrepareGuard {
    shared: Arc<Shared>,
    binding: requests::Binding,
}
impl Drop for MultistagePrepareGuard {
    fn drop(&mut self) {
        let mut state = self.shared.state.lock();
        let removed = if let Some(entry) = state.multistage_prepares.get_mut(&self.binding) {
            entry.refcount = entry.refcount.saturating_sub(1);
            if entry.refcount == 0 {
                state.multistage_prepares.remove(&self.binding);
                true
            } else {
                false
            }
        } else {
            false
        };
        if removed {
            state.idle_scan = None;
            state.idle_scan_fast = None;
            drop(state);
            self.shared.events.notify();
        }
    }
}
impl State {
    fn begin_execution(&mut self,id:u64) {
        let fresh=self.executing_ids.insert(id);debug_assert!(fresh,"original job launched twice");
        self.active+=1;
        if let Some(progress)=&self.progress {
            progress.note_progress();
            progress.active.store(self.active,Ordering::Release);
        }
    }
    fn end_execution(&mut self,id:u64) {
        let existed=self.executing_ids.remove(&id);debug_assert!(existed,"original executing job missing");
        self.active-=1;
        if let Some(progress)=&self.progress {
            progress.note_progress();
            progress.active.store(self.active,Ordering::Release);
        }
    }
    fn pending_jobs(&self)->impl Iterator<Item=(&u64,&Job)> {
        self.queue.iter().map(|id|(id,self.jobs.get(id).expect("pending original job missing")))
    }
    fn execution_jobs(&self)->impl Iterator<Item=(&u64,&Job)> {
        self.queue.iter().chain(self.executing_ids.iter())
            .map(|id|(id,self.jobs.get(id).expect("pending/executing original job missing")))
    }
    #[cfg(test)]
    fn assert_execution_partition(&self) {
        let pending=self.queue.iter().copied().collect::<BTreeSet<_>>();
        assert!(pending.is_disjoint(&self.executing_ids));
        assert_eq!(self.active,self.executing_ids.len());
        for (id,job) in &self.jobs {
            // A cancelled queued projection may already look terminal while
            // its original pending buffer/producer still requires real drain.
            let live=job.pending.is_some() || (!job.progress().terminal() && job.progress()!=Progress::Quarantined);
            assert_eq!(live,pending.contains(id)||self.executing_ids.contains(id),"original job {id} coverage");
            if self.executing_ids.contains(id) {assert!(job.pending.is_none());}
            if pending.contains(id) {assert!(job.pending.is_some());}
        }
        for id in pending.iter().chain(self.executing_ids.iter()) {assert!(self.jobs.contains_key(id));}
    }
    fn blocks_pool_retirement(&self, locations:&[crate::memory::Location]) -> bool {
        self.active>0 || self.bytes.quarantined()>0 || self.queue.iter().any(|id| {
            if !self.queue.native.contains(id) {return true;}
            match self.jobs.get(id).and_then(|job|job.pending.as_ref()).map(|pending|&pending.plan) {
                Some(WorkPlan::Reader(reader::ReaderWork {pool:true,pool_location:Some(location),..})) => locations.contains(location),
                Some(WorkPlan::Tensor(work))=>work.blocks_pool_retirement(locations),
                _ => true,
            }
        })
    }
    fn park_native(&mut self,id:u64) {
        self.queue.park(id);
        let job=&self.jobs[&id];
        let pending=job.pending.as_ref().expect("parked native work");
        if job.deadline.is_some() || !pending.after.is_empty() || !pending.frontier.is_empty()
            || pending.waiting_for.is_some() || pending.plan.retry_at().is_some() {
            if self.native_obligations.insert(id) {
                if let Some(hint)=&self.native_obligations_hint {hint.store(self.native_obligations.len(),Ordering::Release);}
            }
        }
    }
    fn clear_native(&mut self,id:u64) {
        self.queue.unpark(id);
        if self.native_obligations.remove(&id) {
            if let Some(hint)=&self.native_obligations_hint {hint.store(self.native_obligations.len(),Ordering::Release);}
        }
    }
    fn maintenance_queue(&self)->Vec<u64> {
        // Keep the remote's flat snapshot and the original pending queue's
        // disjoint IO partition: neither tree allocation nor parked-IO scans.
        if self.native_obligations.is_empty() {
            return self.queue.runnable.iter().copied().collect();
        }
        let mut ids:Vec<_>=self.queue.runnable.iter().copied()
            .chain(self.native_obligations.iter().copied().filter(|id|self.queue.contains(id))).collect();
        ids.sort_unstable();ids.dedup();ids
    }

    fn admission_load(&self)->usize {
        debug_assert!(self.queue.runnable.is_disjoint(&self.queue.native));
        // A completed reader only retires an already admitted physical grant.
        // A burst of read fences becoming ready must not reclaim execution
        // admission slots that were released when those readers were parked.
        // The job/owner record bound and actual physical drain still apply.
        self.queue.runnable.iter().filter(|id| {
            !matches!(self.jobs[id].pending.as_ref().map(|p|&p.plan),Some(WorkPlan::Reader(_)))
        }).count()+self.active
    }
    fn remove_job(&mut self,id:u64)->Option<Job> {
        debug_assert!(!self.executing_ids.contains(&id),"running original job cannot be reaped");
        let job=self.jobs.remove(&id)?;
        self.executing_ids.remove(&id);
        self.preload_receivers.remove(&id);
        if let Some(mailbox)=&job.preload {
            if let Some(ids)=self.preload_sessions.get_mut(mailbox.session()) {
                ids.remove(&id);
                if ids.is_empty() {self.preload_sessions.remove(mailbox.session());}
            }
        }
        self.clear_native(id);
        Some(job)
    }
}
#[path="transfers/scheduler/native_ready.rs"]
mod native_ready;

/// Direct peer fine-page discovery for sub-macro prefixes and sub-macro tails
/// that are intentionally kept local (not published to Redis) when logical
/// macro-page publication is enabled.
pub trait PeerPageLookup: Send + Sync {
    fn lookup_peer_pages<'a>(
        &'a self,
        peers: Vec<String>,
        parameter: String,
        revision: String,
        schema: String,
        components: Vec<String>,
        page_ids: Vec<u64>,
    ) -> std::pin::Pin<
        Box<
            dyn std::future::Future<
                    Output = Result<
                        HashMap<
                            (Arc<str>, u64),
                            Vec<crate::global_param::metadata::redis::PublishedReplica>,
                        >,
                    >,
                > + Send
                + 'a,
        >,
    >;
    /// Best-effort asynchronous acknowledgement releasing remote Prefill handoff
    /// pins once speculatively preloaded pages are consumed locally by foreground
    /// Decode. Default no-op keeps unit test mocks lightweight.
    fn ack_handoff_exported<'a>(
        &'a self,
        _provider: String,
        _expected_epoch: u64,
        _parameter: String,
        _revision: String,
        _schema: String,
        _components: Vec<String>,
        _page_ids: Vec<u64>,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<()>> + Send + 'a>> {
        Box::pin(async { Ok(()) })
    }
}

struct Shared {
    tier_routes:Mutex<Option<std::sync::Weak<TierMaintenance>>>,
    preload_receiver_capacity:std::sync::OnceLock<usize>,
    peer_sessions:std::sync::OnceLock<std::sync::Weak<crate::global_param::peer_session::PeerSessionRegistry>>,
    peer_page_lookup:std::sync::OnceLock<Arc<dyn PeerPageLookup>>,
    native_ready: Arc<native_ready::NativeReady>,
    store: Arc<ReplicaStore>,
    limits: TransferLimits,
    state: Mutex<State>,
    events: Arc<CapacityEvents>,
    // Lock-free seqlock mirror of `state.idle_scan` / `state.idle_scan_fast`
    // (`u64::MAX` when unset; deadline_ns == 0 means no deadline). Any
    // queue/capacity/completion mutation advances `events.revision`,
    // automatically invalidating stale mirrors.
    idle_rev_all: AtomicU64,
    idle_deadline_all_ns: AtomicU64,
    idle_rev_fast: AtomicU64,
    idle_deadline_fast_ns: AtomicU64,
    // Disposable burst capacity-prefix cache keyed by `events.observe()`
    // revision. Reused only when `hint.valid(&state)` holds under `state.lock()`,
    // eliminating redundant 60-pool re-samples across concurrent worker launches.
    cached_capacity_hint: Mutex<Option<(u64, worker::AllocationCapacityHint)>>,
    // Lock-free hints mirrored from `State` under `state.lock()` so idle
    // workers and the native watcher skip acquiring `shared.state.lock()` when
    // the runnable queue is empty, and per-class scan gates prevent multiple
    // workers from piling onto `shared.state.lock()` simultaneously.
    runnable_hint: Arc<AtomicUsize>,
    native_obligations_hint: Arc<AtomicUsize>,
    stopping_hint: AtomicBool,
    progress: Arc<TransferProgressMirror>,
    scanning_all: AtomicBool,
    scanning_fast: AtomicBool,
    scan_bounced_all: AtomicBool,
    scan_bounced_fast: AtomicBool,
    owner_ready: omni_native_runtime::io::Notify,
    #[cfg(test)] owner_drain_stats:requests::OwnerDrainStats,
}
#[path="transfers/scheduler/shutdown.rs"]
mod shutdown;
#[path="transfers/scheduler/metadata_sync.rs"]
mod metadata_sync;
pub struct PhysicalTransfers { epoch:u64, shared:Arc<Shared>, tasks:omni_native_runtime::io::AsyncMutex<shutdown::TaskDrains> }

impl PhysicalTransfers {
    /// Bounded, read-only scheduler evidence for a stalled model request.
    /// Pool names and counts are sufficient to distinguish capacity waits
    /// from dependency waits without exposing owner or session identities.
    pub fn allocation_diagnostics(&self)->Value {
        let state=self.shared.state.lock();
        let mut statuses=BTreeMap::<&str,usize>::new();
        let mut blocked_pools=BTreeMap::<String,usize>::new();
        let mut oldest_pending_ms=0u128;
        let mut blocked_growth=0usize;
        let mut blocked_read_holder=0usize;
        let mut blocked_needs=Vec::<(crate::memory::Location,usize)>::new();
        let mut pending_kinds=BTreeMap::<&str,usize>::new();
        let mut pending_waits=BTreeMap::<&str,usize>::new();
        let active_bytes=state.bytes.active();
        let quarantined_bytes=state.bytes.quarantined();
        let max_active_bytes=self.shared.limits.max_active_bytes;
        let available_bytes=state.bytes.available(max_active_bytes);
        let mut preload_descriptor_leases=0usize;
        let mut remote_source_pages=0usize;
        for job in state.jobs.values() {
            let Some(pending)=&job.pending else {continue};
            // Non-exclusive blockers: a job may await both native completion
            // and a predecessor. These are observations, not lifecycle states.
            if !pending.plan.native_ready() {*pending_waits.entry("native_fence").or_default()+=1;}
            if pending.bytes.saturating_sub(job.reserved_bytes())>available_bytes {
                *pending_waits.entry("active_byte_budget").or_default()+=1;
            }
            if !pending.after.is_empty() || !pending.frontier.is_empty() {*pending_waits.entry("dependencies").or_default()+=1;}
            if pending.waiting_for.as_ref().is_some_and(|tickets|tickets.iter().all(CapacityTicket::unchanged)) {
                *pending_waits.entry("capacity_event").or_default()+=1;
            }
            match &pending.plan {
                WorkPlan::Preload(work)=>preload_descriptor_leases+=work.diagnostic_descriptor_leases().unwrap_or(0),
                WorkPlan::RemoteSource(work)=>remote_source_pages+=work.diagnostic_pages(),
                _=>{},
            }
            let kind=pending.plan.diagnostic_kind();
            *pending_kinds.entry(kind).or_default()+=1;
        }
        for job in state.jobs.values().filter(|job|job.allocation_scope.is_some()) {
            let label=match job.progress() {
                Progress::WaitingCapacity if job.pending.as_ref().is_some_and(|pending|
                    !pending.after.is_empty() || !pending.frontier.is_empty())=>"waiting_dependencies",
                Progress::WaitingCapacity if job.pending.as_ref().is_some_and(|pending|
                    pending.waiting_for.is_some())=>"waiting_capacity",
                Progress::WaitingCapacity=>"queued",
                Progress::Reserved|Progress::InFlight|Progress::Fenced|Progress::MetadataPending
                    if job.cancelled()=>"cancel_requested",
                Progress::Reserved|Progress::InFlight|Progress::Fenced|Progress::MetadataPending=>"running",
                _=>continue,
            };
            *statuses.entry(label).or_default()+=1;
            oldest_pending_ms=oldest_pending_ms.max(job.created.elapsed().as_millis());
            if !job.allocation_blocked.is_empty() {
                blocked_growth+=usize::from(job.allocation_growth);
                blocked_read_holder+=usize::from(!job.allocation_read_pools.is_empty());
            }
            for (location,_) in &job.allocation_blocked {
                *blocked_pools.entry(location.pool.clone()).or_default()+=1;
            }
            if blocked_needs.is_empty() && !job.allocation_blocked.is_empty() {
                if let Some(Pending {plan:WorkPlan::Allocation(work),..})=&job.pending {
                    let mut needs=HashMap::<crate::memory::Location,usize>::new();
                    for branch in &work.plan.branches {
                        *needs.entry(branch.plan.target.location.clone()).or_default()+=
                            branch.plan.cow_sources.len()+branch.plan.scratch_pages;
                    }
                    blocked_needs=job.allocation_blocked.iter().take(4).filter_map(|(location,_)|
                        needs.get(location).map(|need|(location.clone(),*need))).collect();
                }
            }
        }
        let queue=state.queue.len();let active=state.active;
        let records=state.jobs.len();let native_events=state.queue.native.len();let background=state.background;
        let admission_load=state.admission_load();
        drop(state);
        let samples=blocked_needs.into_iter().filter_map(|(location,need)|
            self.shared.store.pool_usage(&location).ok().map(|usage|
                json!({"pool":location.pool,"need":need,"available":usage.available,"capacity":usage.capacity})))
            .collect::<Vec<_>>();
        json!({"statuses":statuses,"blocked_pool_count":blocked_pools.len(),
            "completed_sequence_operations":0,"completed_sequence_resources":0,"oldest_sequence_ms":0,
            "pending_kinds":pending_kinds,"pending_waits":pending_waits,
            "active_bytes":active_bytes,"quarantined_bytes":quarantined_bytes,"max_active_bytes":max_active_bytes,"available_bytes":available_bytes,
            "records":records,"native_events":native_events,"background":background,"admission_load":admission_load,
            "sequence_descriptor_leases":0,
            "preload_descriptor_leases":preload_descriptor_leases,"remote_source_pages":remote_source_pages,
            "blocked_pool_examples":blocked_pools.into_iter().take(4).collect::<BTreeMap<_,_>>(),
            "blocked_pool_samples":samples,
            "blocked_growth":blocked_growth,"blocked_read_holder":blocked_read_holder,
            "oldest_pending_ms":oldest_pending_ms,"queue":queue,"active":active})
    }
    pub fn register_component_layout(&self,id:String,component:String,spec:crate::core::layout::LayoutSpec)->Result<()> {
        self.shared.store.register_component_layout(id,component,spec)
    }
    /// Borrow the service's authoritative tier topology; never duplicate routes.
    pub fn bind_tier_maintenance(&self, tiers:&Arc<TierMaintenance>) {
        *self.shared.tier_routes.lock()=Some(Arc::downgrade(tiers));
    }
    pub fn register_layout(&self,id:String,spec:crate::core::layout::LayoutSpec)->Result<()> {self.shared.store.register_layout(id,spec)}
    /// Startup-only reservation bound, shared by installed and legacy receivers.
    /// Count original live jobs, so quarantine cannot silently return capacity.
    pub fn set_preload_receiver_capacity(&self,capacity:usize)->Result<()> {
        let state=self.shared.state.lock();
        if capacity==0 || !state.jobs.is_empty() {return Err(DataFlowError::Invalid("preload receiver capacity must be set before admission".into()));}
        self.shared.preload_receiver_capacity.set(capacity).map_err(|_|DataFlowError::Invalid("preload receiver capacity already configured".into()))
    }
    pub(crate) fn begin_multistage_prepare(&self, owner: OwnerToken, request: u64) -> MultistagePrepareGuard {
        let binding = requests::Binding { owner: owner.id, request };
        let mut state = self.shared.state.lock();
        let entry = state
            .multistage_prepares
            .entry(binding)
            .or_insert_with(|| MultistagePrepareFootprint {
                refcount: 0,
                scope: None,
                pools: Arc::from([]),
                pages: 0,
                signature: None,
                stage1_committed: false,
            });
        entry.refcount += 1;
        MultistagePrepareGuard {
            shared: self.shared.clone(),
            binding,
        }
    }
    pub fn new(epoch: u64, store: Arc<ReplicaStore>, limits: TransferLimits) -> Result<Self> {
        limits.validate()?;
        if epoch == 0 { return Err(DataFlowError::Invalid("zero transfer epoch".into())); }
        let events = store.capacity_events().ok_or_else(|| DataFlowError::Invalid("physical scheduler requires pool capacity notifications".into()))?;
        events.attach_worker_scheduler();
        let native_ready=native_ready::NativeReady::new(events.clone(),limits.max_records);
        let runnable_hint=Arc::new(AtomicUsize::new(0));
        let native_obligations_hint=Arc::new(AtomicUsize::new(0));
        let progress=Arc::new(TransferProgressMirror::default());
        let shared = Arc::new(Shared {tier_routes:Mutex::new(None),preload_receiver_capacity:std::sync::OnceLock::new(),peer_sessions:std::sync::OnceLock::new(),peer_page_lookup:std::sync::OnceLock::new(),store,limits,state:Mutex::new(State {next_owner:1,owners:HashMap::new(),requests:0,closing:VecDeque::new(),next:1,jobs:HashMap::new(),queue:PendingQueue::with_hints(runnable_hint.clone(),progress.clone()),active:0,progress:Some(progress.clone()),executing_ids:BTreeSet::new(),
            bytes:ByteBudget::new(events.clone()),background:0,pages:HashSet::new(),targets:HashMap::new(),preload_sessions:HashMap::new(),preload_receivers:BTreeSet::new(),native_obligations:BTreeSet::new(),native_obligations_hint:Some(native_obligations_hint.clone()),idle_scan:None,idle_scan_fast:None,continuation_deferred:[false;256],multistage_prepares:HashMap::with_hasher(ahash::RandomState::new()),stopping:false}),native_ready,events,idle_rev_all:AtomicU64::new(u64::MAX),idle_deadline_all_ns:AtomicU64::new(0),idle_rev_fast:AtomicU64::new(u64::MAX),idle_deadline_fast_ns:AtomicU64::new(0),cached_capacity_hint:Mutex::new(None),runnable_hint,native_obligations_hint,stopping_hint:AtomicBool::new(false),progress,scanning_all:AtomicBool::new(false),scanning_fast:AtomicBool::new(false),scan_bounced_all:AtomicBool::new(false),scan_bounced_fast:AtomicBool::new(false),owner_ready:omni_native_runtime::io::Notify::new(),#[cfg(test)] owner_drain_stats:requests::OwnerDrainStats::default()});
        let mut result=Self {epoch,shared,tasks:omni_native_runtime::io::AsyncMutex::new(shutdown::TaskDrains::default())};
        let shared=result.shared.clone();
        result.tasks.get_mut().start(async move {requests::drain(shared).await})?;
        let shared=result.shared.clone();
        result.tasks.get_mut().start(async move {native_ready::watch(shared).await;Ok(())})?;
        for _ in 0..result.shared.limits.workers {
            let shared=result.shared.clone();
            result.tasks.get_mut().start(async move {worker::run(shared).await;Ok(())})?;
        }
        if result.shared.limits.workers > 1 {
            for _ in 0..result.shared.limits.workers {
                let shared=result.shared.clone();
                result.tasks.get_mut().start(async move {worker::run_fast_foreground(shared).await;Ok(())})?;
            }
        }
        Ok(result)
    }
    pub fn submit(&self, plan: TransferPlan) -> Result<TransferToken> {
        self.submit_inner(plan,false)
    }
    fn submit_inner(&self, plan: TransferPlan, synchronous: bool) -> Result<TransferToken> {
        Ok(self.submit_batch_inner(vec![plan],synchronous)?.remove(0))
    }
    /// Atomic queue admission. Workers drain bounded waves without waiting to
    /// fill a batch. Queue records do not retain source replicas; execution
    /// reacquires and validates them after admission.
    pub fn submit_batch(&self, plans: Vec<TransferPlan>) -> Result<Vec<TransferToken>> {
        self.submit_batch_inner(plans,false)
    }
    fn submit_batch_inner(&self, plans: Vec<TransferPlan>, synchronous: bool) -> Result<Vec<TransferToken>> {
        let mut pending = self.prepare_batch(plans)?;
        let mut state = self.shared.state.lock();
        let tokens = self.enqueue(&mut state, &mut pending, synchronous)?;
        drop(state);self.shared.events.notify();Ok(tokens)
    }
    fn prepare_batch(&self, plans: Vec<TransferPlan>) -> Result<Vec<Pending>> {
        if plans.is_empty() || plans.len()>crate::global_param::limits::DEFAULT_WIRE_BATCH_ROWS {return Err(DataFlowError::Invalid("transfer batch must have 1..256 items".into()));}
        let mut targets=HashSet::new();
        for plan in &plans {
            plan.page.validate()?;plan.source.validate()?;plan.target.validate()?;
            if plan.source==plan.target || plan.source.layout!=plan.target.layout
                || plan.queue_timeout.is_some_and(|t|t.is_zero() || t>Duration::from_secs(crate::global_param::limits::MAX_TRANSFER_QUEUE_TIMEOUT_SECS))
                || (plan.retire_source && plan.kind!=TransferKind::Offload)
                || !targets.insert((plan.page.clone(),plan.target.clone())) {
                return Err(DataFlowError::Invalid("physical transfer plan or duplicate target".into()));
            }
        }
        let mut pending=Vec::with_capacity(plans.len());
        for plan in plans {
            let bytes=self.shared.store.ready_bytes(&plan.page,&plan.source)?;
            if bytes>self.shared.limits.max_active_bytes {return Err(DataFlowError::Exhausted("transfer exceeds active byte budget".into()));}
            pending.push(Pending {plan:WorkPlan::Copy(plan),bytes,waiting_for:None,after:Vec::new(),frontier:Vec::new()});
        }
        Ok(pending)
    }
    fn enqueue(&self, state: &mut State, pending: &mut Vec<Pending>, synchronous: bool) -> Result<Vec<TransferToken>> {
        if let Some(limit)=self.shared.preload_receiver_capacity.get() {
            let added=pending.iter().map(|item|match &item.plan {WorkPlan::Preload(work)=>work.control.reserved_connections(),_=>0}).sum::<usize>();
            if added>0 {
                let live=state.jobs.values().filter(|job|!job.releasable()).map(|job|job.preload_receiver_slots).sum::<usize>();
                if live.saturating_add(added)>*limit {return Err(DataFlowError::Capacity("preload receiver connection/metadata reservations".into()));}
            }
        }
        let source_limits:Vec<_>=pending.iter().filter_map(|p|match &p.plan {WorkPlan::PreloadSource(work)=>Some(work.connection_limit()),_=>None}).collect();
        if let Some(limit)=source_limits.iter().min() {
            let live=state.jobs.values().filter(|job|job.preload.is_some() && !job.releasable()).count();
            if live.saturating_add(source_limits.len())>*limit {return Err(DataFlowError::Capacity("preload source connection/metadata budget".into()));}
        }
        let background=pending.iter().filter(|p|p.plan.background()).count();
        if state.stopping { return Err(DataFlowError::Stopping); }
        for item in pending.iter() {
            if let Some(page)=item.plan.page() {
                if state.pages.contains(page) && state.jobs.values().any(|job|job.quarantined.as_ref().is_some_and(|p|p.plan.page()==Some(page))) {
                    return Err(DataFlowError::Busy("page has quarantined physical IO".into()));
                }
            }
        }
        // Future producer work must still be able to enter a queue occupied by
        // early consumers. Keep one admission slot for dependency-free work;
        // ordinary backward-only batches retain their existing full capacity.
        // This is backpressure, not extra capacity or timer-based batching.
        let waits=|p:&Pending|p.after.iter().any(|id|state.jobs.get(id).is_none_or(|job|job.progress()!=Progress::Committed))
            || !requests::frontiers::resolve(state,&p.frontier).0;
        let admission_load=state.admission_load();
        if admission_load+pending.len()==self.shared.limits.capacity && pending.iter().any(waits)
            && (pending.iter().any(|p|!p.frontier.is_empty()) || state.queue.iter().any(|id|
                !state.jobs[id].pending.as_ref().unwrap().frontier.is_empty())) {
            return Err(DataFlowError::Exhausted("publication predecessor admission reserve".into()));
        }
        let records_full=state.jobs.len()+pending.len()>self.shared.limits.max_records;
        let inflight_full=admission_load+pending.len()>self.shared.limits.capacity;
        let background_full=state.background+background>self.shared.limits.capacity-self.shared.limits.reserved_demand;
        if records_full || inflight_full || background_full {
            // Preserve the error class. Capture all admission limits
            // at the rejecting lock boundary; a later diagnostic RPC can see a
            // different queue. Formatting is confined to the failure path.
            return Err(DataFlowError::Exhausted(format!(
                "transfer admission capacity: records_full={records_full} inflight_full={inflight_full} background_full={background_full}; admission_load={admission_load} parked_native={} records={}/{} queued={} active={} incoming={} capacity={} background={} incoming_background={} background_limit={}",
                state.queue.native.len(),state.jobs.len(),self.shared.limits.max_records,state.queue.len(),state.active,pending.len(),
                self.shared.limits.capacity,state.background,background,self.shared.limits.capacity-self.shared.limits.reserved_demand)));
        }
        // Each caller owns its ordinary job/cancellation. The existing page
        // execution lane serializes producers; followers reuse canonical Ready
        // without another copy. Counts retain watermark de-dup until all waiters
        // have drained, rather than rejecting demand behind a preload.
        let native_bytes=pending.iter().filter(|p|p.plan.owns_producer()).try_fold(0usize,|n,p|n.checked_add(p.bytes))
            .ok_or_else(||DataFlowError::Exhausted("native byte reservation overflow".into()))?;
        let mut admission=state.bytes.reserve(native_bytes,self.shared.limits.max_active_bytes)
            .ok_or_else(||DataFlowError::Exhausted("native in-flight byte budget".into()))?;
        let end=state.next.checked_add(pending.len() as u64).ok_or_else(||DataFlowError::Exhausted("transfer sequence".into()))?;
        let first=state.next;state.next=end;state.background+=background;
        let now=Instant::now();let mut tokens=Vec::with_capacity(pending.len());
        for (id,pending) in (first..end).zip(pending.drain(..)) {
            let deadline=pending.plan.timeout().map(|t|now+t);
            if let Some(target)=pending.plan.residency_target() {*state.targets.entry(target).or_default()+=1;}
            state.queue.insert(id);
            let native=!pending.plan.native_ready();
            if native {
                if let Some(fence)=pending.plan.native_events() {self.shared.native_ready.register(id,&fence);}
            }
            let held=if pending.plan.owns_producer() {pending.bytes} else {0};
            let mut job=Job::new(pending,now,deadline,synchronous);job.admission=Some(admission.split(held));
            if let Some(mailbox)=&job.preload {state.preload_sessions.entry(mailbox.session().into()).or_default().insert(id);}
            if job.preload_receiver.is_some() {state.preload_receivers.insert(id);}
            state.jobs.insert(id,job);
            if native {state.park_native(id);}
            tokens.push(TransferToken {epoch:self.epoch,id});
        }
        Ok(tokens)
    }
    fn check(&self, token: TransferToken) -> Result<()> {
        if token.epoch != self.epoch { return Err(DataFlowError::Stale("transfer epoch".into())); } Ok(())
    }
    pub fn status(&self, token: TransferToken) -> Result<TransferStatus> {
        Ok(self.status_batch(&[token])?.remove(0))
    }
    pub fn status_batch(&self, tokens: &[TransferToken]) -> Result<Vec<TransferStatus>> {
        self.check_batch(tokens)?;
        let state=self.shared.state.lock();
        tokens.iter().map(|t| {
            let job=state.jobs.get(&t.id).ok_or_else(||DataFlowError::NotFound("transfer record".into()))?;
            if job.binding.is_some() {return Err(DataFlowError::Invalid("use owner/request API".into()));}
            Ok(job.status())
        }).collect()
    }
    fn check_batch(&self,tokens:&[TransferToken])->Result<()> {
        if tokens.is_empty() || tokens.len()>256 {return Err(DataFlowError::Invalid("transfer token batch".into()));}
        let mut seen=HashSet::new();
        for token in tokens {self.check(*token)?;if !seen.insert(token.id) {return Err(DataFlowError::Invalid("duplicate transfer token".into()));}}
        Ok(())
    }
    /// One cancellation decision for the entire batch. Active work remains
    /// nonterminal and pinned until its physical outcome is known. Cancelling
    /// is not a DMA abort or a rollback of already published cache replicas.
    pub fn cancel_batch(&self,tokens:&[TransferToken])->Result<Vec<TransferStatus>> {
        self.check_batch(tokens)?;
        let mut retired=Vec::new();let mut state=self.shared.state.lock();
        for token in tokens {
            let job=state.jobs.get(&token.id).ok_or_else(||DataFlowError::NotFound("transfer record".into()))?;
            if job.binding.is_some() {return Err(DataFlowError::Invalid("use owner/request API".into()));}
            if job.synchronous {return Err(DataFlowError::Invalid("internal synchronous transfer".into()));}
        }
        let mut removed=HashSet::new();let mut result=Vec::with_capacity(tokens.len());
        for token in tokens {
            let job=state.jobs.get_mut(&token.id).unwrap();
            job.cancel();
            if let Some(pending) = job.take_cancelled_pending() {
                release_target(&mut state,&pending.plan);retired.push(pending);removed.insert(token.id);
            }
            result.push(state.jobs[&token.id].status());
        }
        for id in removed { state.queue.remove(&id); }
        drop(state);drop(retired);self.shared.events.notify();Ok(result)
    }
    /// Cancellation never claims to abort active native I/O or release its pins.
    pub fn cancel(&self, token: TransferToken) -> Result<bool> {
        Ok(matches!(self.cancel_batch(&[token])?[0],TransferStatus::Cancelled))
    }
    pub fn forget(&self, token: TransferToken) -> Result<()> {
        self.forget_batch(&[token])
    }
    /// Discard resolved results, never unresolved execution evidence. Preflight
    /// the entire batch before removing any neighbor's record.
    pub fn forget_batch(&self, tokens: &[TransferToken]) -> Result<()> {
        self.check_batch(tokens)?; let mut state = self.shared.state.lock();
        for token in tokens {
            let job = state.jobs.get(&token.id).ok_or_else(||DataFlowError::NotFound("transfer record".into()))?;
            if job.binding.is_some() {return Err(DataFlowError::Invalid("use owner/request API".into()));}
            if job.synchronous {return Err(DataFlowError::Invalid("internal synchronous transfer".into()));}
            if !job.releasable() { return Err(DataFlowError::Busy("transfer still owns work or unresolved IO".into())); }
        }
        for token in tokens { state.remove_job(token.id); }
        Ok(())
    }
    /// The original Copy ledger owns the operation; observation suspends on
    /// its canonical revision without occupying a physical or service worker.
    pub async fn copy(&self, plan: TransferPlan) -> Result<Allocation> {
        let token = self.submit_inner(plan,true)?;
        loop {
            let observed = self.shared.events.observe();
            {let mut state = self.shared.state.lock();
            let status = state.jobs[&token.id].status();
            if status.has_result() {
                // Return an unknown outcome to the caller, but retain its
                // execution evidence and byte/page quarantine until MM exit.
                if state.jobs[&token.id].releasable() { state.remove_job(token.id); }
                return match status {TransferStatus::Complete {allocation,..}=>Ok(allocation),
                    other=>Err(DataFlowError::Transfer(format!("physical copy outcome: {other:?}")))};
            }
            }
            self.shared.events.wait_changed_async(observed).await;
        }
    }
    pub fn active(&self) -> bool { let state=self.shared.state.lock(); state.active>0 || !state.queue.is_empty() || state.bytes.quarantined()>0 }
    pub fn inflight_hint(&self) -> usize {
        self.shared.progress.active.load(Ordering::Acquire)
            .saturating_add(self.shared.runnable_hint.load(Ordering::Acquire))
    }
    /// Lock-free check for active or runnable transfer work stuck without progress.
    /// Parked native GPU compute fences (`state.queue.native`) are intentionally excluded.
    pub fn stall_status(&self, timeout: Duration) -> Option<(usize, Duration)> {
        let inflight = self.inflight_hint();
        if inflight == 0 {
            return None;
        }
        let now_ms = transfer_monotonic_ms();
        let last_ms = self.shared.progress.last_progress_ms.load(Ordering::Acquire);
        let elapsed_ms = now_ms.saturating_sub(last_ms);
        if elapsed_ms > timeout.as_millis() as u64 {
            Some((inflight, Duration::from_millis(elapsed_ms)))
        } else {
            None
        }
    }
    /// Shutdown admission excludes only service-owned reporting. It remains
    /// active in the shared ledger and shutdown() still joins its actual IO.
    pub fn blocks_shutdown(&self)->bool {
        let state=self.shared.state.lock();
        state.bytes.quarantined()>0 || state.jobs.values().any(|job|
            job.progress()==Progress::Quarantined || (!job.shutdown_owned && !job.releasable()))
    }
    /// Pool mappings are long-lived readers, not work on every registration.
    /// Only an explicitly located, parked mapping of another pool can be
    /// excluded. Running work, unknown IO and every other queued operation
    /// retain the conservative scheduler drain requirement. Physical retirement
    /// still checks the target pool's actual pins and allocation ownership.
    pub fn blocks_pool_retirement(&self, locations:&[crate::memory::Location]) -> bool {
        let state=self.shared.state.lock();
        state.blocks_pool_retirement(locations)
    }

    pub fn pool_retirement_blockers(&self, locations:&[crate::memory::Location]) -> Option<String> {
        let state=self.shared.state.lock();
        if !state.blocks_pool_retirement(locations) {return None;}
        Some(format!("active={}, quarantined_bytes={}, queued={}, parked_native={}",
            state.active,state.bytes.quarantined(),state.queue.len(),state.queue.native.len()))
    }

    pub fn quarantined_bytes(&self) -> usize {self.shared.state.lock().bytes.quarantined()}
}
fn release_target(state: &mut State, plan: &WorkPlan) {
    if let Some(target)=plan.residency_target() {
        let count=state.targets.get_mut(&target).expect("residency waiter admission");*count-=1;
        if *count==0 {state.targets.remove(&target);}
        // A canonical result can satisfy a waiter without any free-slot event.
        let queued:Vec<_>=state.queue.iter().copied().collect();
        for id in queued {let job=state.jobs.get_mut(&id).unwrap();
            if let Some(pending)=&mut job.pending {
                if pending.plan.residency_target().as_ref()==Some(&target) {pending.waiting_for=None;}
            }
        }
    }
    state.background -= usize::from(plan.background());
}
#[path="transfers/scheduler/worker.rs"]
mod worker;
#[path="transfers/scheduler/reclaim_wave.rs"]
mod reclaim_wave;
#[path="transfers/scheduler/capacity_hint.rs"]
mod capacity_hint;
impl PhysicalTransfers {
    /// Read-only admission feedback, never a reservation. Retrying work retains
    /// its evidence even while pending is moved into a worker. Evidence expires
    /// after four configured retry intervals; reading it never renews its age.
    /// Cancellation and terminal states stop contributing immediately. Expiry
    /// permits a fresh allocation attempt; it does not release physical slots.
    pub fn capacity_pressure(&self,locations:&HashSet<crate::memory::Location>,recovery:Duration)->Vec<crate::memory::Location> {
        let state=self.shared.state.lock();
        let mut blocked=HashSet::new();
        for job in state.jobs.values() {
            if job.capacity_busy_at.is_none_or(|at|at.elapsed()>=recovery)
                || job.capacity_pressure.is_empty() || job.cancelled() || job.progress().terminal() || job.progress()==Progress::Quarantined
                || job.allocation_scope.as_ref().is_some_and(|s|s.check().is_err()) {continue;}
            blocked.extend(job.capacity_pressure.iter().filter(|p|locations.contains(*p)).cloned());
        }
        blocked.into_iter().collect()
    }

    pub(crate) fn capacity_events(&self) -> Arc<CapacityEvents> {
        self.shared.events.clone()
    }

    pub(crate) fn bind_peer_sessions(
        &self,
        registry: &Arc<crate::global_param::peer_session::PeerSessionRegistry>,
    ) {
        let _ = self.shared.peer_sessions.set(Arc::downgrade(registry));
    }

    pub(crate) fn bind_peer_page_lookup(&self, lookup: Arc<dyn PeerPageLookup>) {
        let _ = self.shared.peer_page_lookup.set(lookup);
    }

    pub(crate) fn try_existing_request_scope(
        &self,
        owner: OwnerToken,
        request: u64,
    ) -> Option<Arc<crate::lifecycle::RequestScope>> {
        let state = self.shared.state.lock();
        self.try_existing_request_scope_locked(&state, owner, request)
    }

    pub(crate) fn request_capacity_waits_closed(&self, owner: OwnerToken, request: u64) -> bool {
        let state = self.shared.state.lock();
        requests::is_request_capacity_waits_closed(&state, owner.id, request)
    }

    /// Reuse the scheduler's canonical cache-reclaim path for direct pool
    /// reservations (such as symmetric PeerSession slot allocation).
    pub(crate) async fn reclaim_capacity_for_targets(
        &self,
        targets: &[(ReplicaKey, usize)],
    ) -> Result<()> {
        if targets.is_empty() {
            return Ok(());
        }
        let mut mapped = Vec::with_capacity(targets.len());
        for (key, count) in targets {
            if *count > 0 {
                mapped.push((key.clone(), *count, *count));
            }
        }
        if mapped.is_empty() {
            return Ok(());
        }
        reclaim_wave::reclaim_capacity(&self.shared, &mapped, &HashSet::new(), false).await
    }

    /// Stop admission and request cancellation; ownership remains with the
    /// original jobs and native tasks until their real IO/metadata completion.
    pub fn stop(&self) {requests::stop(&self.shared);}
    /// A cancelled observer leaves the owned task futures and completion slots
    /// intact. Concurrent shutdown callers serialize on this async mutex.
    pub async fn shutdown(&self)->Result<()> {
        self.stop();
        self.tasks.lock().await.wait().await?;
        let state=self.shared.state.lock();
        if state.bytes.quarantined()!=0 || state.active!=0 || !state.queue.is_empty() {
            return Err(DataFlowError::Quarantined("physical transfer shutdown has unconfirmed IO".into()));
        }
        Ok(())
    }
}
impl Drop for PhysicalTransfers {
    fn drop(&mut self) {
        self.stop();
        self.shared.events.detach_worker_scheduler();
    }
}

#[path="transfers/scheduler/request_cleanup.rs"]
mod request_cleanup;
pub use request_cleanup::RequestCleanup;
#[path="transfers/scheduler/native_operation.rs"]
mod native_operation;
pub(crate) use native_operation::{NativeRequestOperation,NativeOperationPriority,NativePrefixSource};
#[cfg(test)]
pub(crate) use native_operation::MasterCopyDispatch;

#[path="transfers/scheduler/preparation_commit.rs"]
mod preparation_commit;

/// Cancellation either drained this exact declaration or left a different
/// original declaration untouched. No error kind implies a completed drain.
#[derive(Clone,Copy,Debug,PartialEq,Eq,serde::Serialize,serde::Deserialize)]
#[serde(rename_all="snake_case")]
pub enum PreparationCancellation {Drained,DeclarationConflict}

#[cfg(test)]
mod stall_status_tests {
    use super::*;
    use crate::global_param::local_transport::LocalTransport;

    #[test]
    fn transfer_stall_status_ignores_idle_and_parked_native_and_detects_active_or_runnable_hang() {
        let transport = Arc::new(LocalTransport::for_endpoint("stall-node", 1).unwrap());
        let store = Arc::new(ReplicaStore::new(transport));
        let transfers = PhysicalTransfers::new(
            1,
            store,
            TransferLimits {
                workers: 1,
                capacity: 8,
                reserved_demand: 1,
                max_records: 32,
                max_active_bytes: 1024,
                aging_ms: 100,
            },
        )
        .unwrap();

        assert_eq!(transfers.inflight_hint(), 0);
        assert!(transfers.stall_status(Duration::from_millis(1)).is_none());

        // Parked native work (GPU compute fence) must not count as a Data Flow stall.
        {
            let mut state = transfers.shared.state.lock();
            state.queue.park(10);
        }
        assert_eq!(transfers.inflight_hint(), 0);
        std::thread::sleep(Duration::from_millis(15));
        assert!(transfers.stall_status(Duration::from_millis(5)).is_none());

        // Unparking into runnable starts the stall clock and detects stuck queue.
        {
            let mut state = transfers.shared.state.lock();
            state.queue.unpark(10);
        }
        assert_eq!(transfers.inflight_hint(), 1);
        assert!(transfers.stall_status(Duration::from_secs(10)).is_none());
        std::thread::sleep(Duration::from_millis(20));
        let stalled = transfers.stall_status(Duration::from_millis(10));
        assert!(stalled.is_some(), "stuck runnable transfer must trigger stall_status");
        assert_eq!(stalled.unwrap().0, 1);

        // Launching onto a worker resets progress clock, then detects worker IO hang.
        {
            let mut state = transfers.shared.state.lock();
            state.queue.remove(&10);
            state.begin_execution(10);
        }
        assert_eq!(transfers.inflight_hint(), 1);
        assert!(transfers.stall_status(Duration::from_secs(10)).is_none());
        std::thread::sleep(Duration::from_millis(20));
        assert!(transfers.stall_status(Duration::from_millis(10)).is_some());

        // Completing execution clears inflight and returns to healthy idle.
        {
            let mut state = transfers.shared.state.lock();
            state.end_execution(10);
        }
        assert_eq!(transfers.inflight_hint(), 0);
        assert!(transfers.stall_status(Duration::from_millis(1)).is_none());
    }
}
