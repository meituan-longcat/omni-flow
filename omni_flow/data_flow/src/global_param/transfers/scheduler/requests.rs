//! Request identity/index over the real scheduler jobs, not a second executor.
//! No operation progress or result is copied here. All mutations use the same
//! scheduler lock; source inspection, copy and metadata IO remain outside it.
use super::*;
#[path="request_disposal.rs"]
mod request_disposal;
pub(super) use request_disposal::Disposals;
#[path="request_reap.rs"]
mod request_reap;
pub(super) use request_reap::{cancel_jobs, drain, reap_consumer, reap_request, stop};
use request_reap::{retire_native_ready, shutdown_disposals_ready};
#[cfg(test)]
use request_reap::drain_one;
use std::collections::BTreeMap;
// Shared immutable identity tree for replay digest serialization. Avoids deep
// cloning shared schema Values across multiple operations in an atomic batch
// while producing byte-identical JSON output.
pub(crate) enum SharedIdentityValue {
    Owned(Value),
    Shared(Arc<Value>),
    EncodedJson(Arc<[u8]>),
    Object(Vec<(&'static str, SharedIdentityValue)>),
    Array(Vec<SharedIdentityValue>)}
impl From<Value> for SharedIdentityValue {
    fn from(value: Value) -> Self { Self::Owned(value) }
}
fn write_shared_identity(value: &SharedIdentityValue, out: &mut Vec<u8>) -> Result<()> {
    match value {
        SharedIdentityValue::Owned(val) => serde_json::to_writer(&mut *out, val)?,
        SharedIdentityValue::Shared(val) => serde_json::to_writer(&mut *out, val.as_ref())?,
        SharedIdentityValue::EncodedJson(raw) => out.extend_from_slice(raw),
        SharedIdentityValue::Object(fields) => {
            out.push(b'{');
            for (idx, (key, field_val)) in fields.iter().enumerate() {
                if idx > 0 {
                    out.push(b',');
                }
                serde_json::to_writer(&mut *out, key)?;
                out.push(b':');
                write_shared_identity(field_val, out)?;
            }
            out.push(b'}');
        }
        SharedIdentityValue::Array(items) => {
            out.push(b'[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(b',');
                }
                write_shared_identity(item, out)?;
            }
            out.push(b']');
        }
    }
    Ok(())
}
impl serde::Serialize for SharedIdentityValue {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        match self {
            Self::Owned(value) => value.serialize(serializer),
            Self::Shared(value) => value.serialize(serializer),
            Self::EncodedJson(raw) => {
                let parsed: Value = serde_json::from_slice(raw).map_err(serde::ser::Error::custom)?;
                parsed.serialize(serializer)
            }
            Self::Object(fields) => {
                use serde::ser::SerializeMap;
                let mut state = serializer.serialize_map(Some(fields.len()))?;
                for (key, value) in fields {
                    state.serialize_entry(key, value)?;
                }
                state.end()
            }
            Self::Array(items) => {
                use serde::ser::SerializeSeq;
                let mut state = serializer.serialize_seq(Some(items.len()))?;
                for item in items {
                    state.serialize_element(item)?;
                }
                state.end()
            }
        }
    }
}

// Only serde can construct the encoded declaration; this is temporary admission
// material, never externally supplied bytes or a second replay registry.
pub(super) struct PreparationEncoding(Vec<u8>);
impl PreparationEncoding {
    pub(super) fn new<T:Serialize+?Sized>(value:&T)->Result<Self> {Ok(Self(serde_json::to_vec(value)?))}
    pub(super) fn new_shared(value:&SharedIdentityValue)->Result<Self> {
        let mut out=Vec::with_capacity(8192);
        write_shared_identity(value,&mut out)?;
        Ok(Self(out))
    }
    pub(super) fn append_tagged(&self,tag:u8,out:&mut Vec<u8>)->Result<()> {
        serde_json::to_writer(&mut *out,&(tag,))?;
        assert_eq!(out.pop(),Some(b']'));out.push(b',');out.extend_from_slice(&self.0);out.push(b']');Ok(())
    }
}
fn encoded_payload<P:Serialize+?Sized,T>(prefix:&P,plan:&T,encode:&dyn Fn(&T,&mut Vec<u8>)->Result<()>)->Result<Vec<u8>> {
    let mut payload=serde_json::to_vec(prefix)?;
    assert_eq!(payload.first(),Some(&b'['));assert_eq!(payload.pop(),Some(b']'));
    payload.push(b',');encode(plan,&mut payload)?;payload.push(b']');Ok(payload)
}
fn encoded_prefix<P:Serialize+?Sized>(prefix:&P)->Result<Vec<u8>> {
    let mut bytes=serde_json::to_vec(prefix)?;
    assert_eq!(bytes.first(),Some(&b'['));assert_eq!(bytes.pop(),Some(b']'));
    bytes.push(b',');
    Ok(bytes)
}


use crate::lifecycle::RequestScope;
#[path="request_timing.rs"]
pub(super) mod request_timing;
#[path="request_children.rs"]
mod request_children;
#[path="preparation_batch.rs"]
pub(super) mod preparation_batch;
#[path="serving_revision.rs"]
mod serving_revision;
#[path="checkpoint_staging.rs"]
mod checkpoint_staging;
pub use checkpoint_staging::CheckpointStagingDeclaration;
#[path="serving_computation.rs"]
pub(super) mod serving_computation;
pub use serving_computation::ComputationPlan;
pub use serving_revision::{ServingDeclaration,ServingBorrow,ServingParticipant};
pub(super) use request_children::{family_scopes,cleanup_ready,child_of};
#[path="publication_context.rs"]
pub(super) mod publication_context;
pub use publication_context::{PublicationAllocationExpectation,PublicationSlotRange,PublicationDomain,PublicationIdentity,PublicationKind,PublicationAllocation,PublicationContextLane,PublicationRange,PublicationContextDeclaration,PublicationLane,PublicationContextRef,PublicationCompletion};
pub(crate) use publication_context::PublicationContextAdmission;
#[path="producers.rs"]
mod producers;
pub use producers::{ProducerSpec,ProducerToken,ProducerProgress,PublicationDrain,PublicationReport,PublicationRetirement};
pub(super) use producers::{ProducerBatch,note_publication_failure};
pub(super) use producers::frontiers;

pub use crate::lifecycle::OwnerToken;
/// Persistent families retain exact batch replay after child retirement.
/// Ephemeral families bound live membership and reject retired batches as Stale.
#[derive(Clone,Copy,Debug,Default,PartialEq,Eq,serde::Serialize,serde::Deserialize)]
#[serde(rename_all="snake_case")]
pub enum ChildBatchLifecycle {#[default] Persistent,Ephemeral}


// Live operations and compact retired ranges share one bounded request index.
// A completed resource must not stay pinned just because its IDs are sparse.
use crate::global_param::limits::REQUEST_OPERATION_LIMIT;

/// Checked release of a dedicated child containing at most this operation.
/// This is an admission constraint, not proof that physical work has drained.
#[derive(Clone,Copy,Debug,serde::Serialize,serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RequestChildRelease {pub parent:u64,pub operation:u64}

#[derive(Debug, Serialize)]
pub struct OperationReport { pub operation: u64, pub status: TransferStatus }

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Binding { pub owner: u64, pub request: u64 }
/// Diagnostic projection from the original ledger, never an authorization or
/// cached identity. Multiple aliases deliberately remain unbound operation 0.
pub(crate) fn diagnostic_point(state:&State,id:u64)->Option<crate::diagnostics::Point> {
    crate::diagnostics::Point::capture_lookup(|| {
        let Some(binding)=state.jobs.get(&id).and_then(|job|job.binding) else {return (Default::default(),0,0)};
        let Some(request)=state.owners.get(&binding.owner).and_then(|owner|owner.requests.get(&binding.request)) else {return (Default::default(),0,0)};
        let mut matched=0;let mut operation=0;
        for (candidate,entry) in &request.operations {
            if entry.job==id {matched+=1;operation=*candidate;}
        }
        (crate::diagnostics::Identity {request:binding.request,
            operation:if matched==1 {operation} else {0}},request.operations.len(),matched)
    })
}
pub(super) fn request_queued_jobs(state:&State,binding:Binding)->Vec<u64> {
    state.owners.get(&binding.owner)
        .and_then(|owner|owner.requests.get(&binding.request))
        .map(|record|record.operations.values().map(|entry|entry.job).filter(|job|state.queue.contains(job)).collect())
        .unwrap_or_default()
}
pub(super) fn request_sealed_staged_producers(state:&State,owner:OwnerToken,request:u64)->Vec<u64> {
    state.owners.get(&owner.id)
        .and_then(|owner|owner.requests.get(&request))
        .map(|record|record.operations.values().map(|entry|entry.job).filter(|id| {
            state.jobs.get(id).is_some_and(|job| {
                job.staged_producer
                    && !job.progress().terminal()
                    && job.progress()!=Progress::Quarantined
                    && match job.pending.as_ref().map(|p|&p.plan) {
                        Some(WorkPlan::Producer(work))=>work.pages.get().is_some_and(|seal|!seal.freeze && !seal.pages.is_empty()),
                        Some(_)=>false,
                        None=>true}
            })
        }).collect())
        .unwrap_or_default()
}
pub(in crate::global_param::transfers) struct Entry { job: u64, digest: [u8;32], copy_grant:Option<Arc<super::landing::RequestCopyGrant>> }
#[derive(Default)]
pub(in crate::global_param::transfers) struct Request {
    checkpoint_staging:Option<checkpoint_staging::Staging>,
    serving:Option<serving_revision::ServingState>,serving_borrows:BTreeMap<u64,ServingBorrow>,abandoned_serving:BTreeMap<u64,ServingBorrow>,
    cancelled: bool, releasing: bool, released: bool,
    inflight_disposals:usize, reclaiming:bool, reclaim_failed:bool, reclaim_failure_epoch:u64,
    capacity_waits_closed: bool,
    parent: Option<u64>, children: std::collections::BTreeSet<u64>,
    // Immutable admission digests for repeatable child batches. Children and
    // physical retirement remain in this same request-family ledger.
    child_batches: BTreeMap<u64,[u8;32]>,
    // Explicit ephemeral-family contract. Monotone admission watermark rejects
    // retired batch replay without retaining every historical child roster.
    ephemeral_child_high: Option<u64>,
    ephemeral_batch: Option<u64>,
    operations: BTreeMap<u64, Entry>,
    retired_operation: Option<u64>,
    // Inclusive end and successful empty private-producer disposition.
    retired_native:BTreeMap<u64,(u64,bool)>,
    scope: Option<Arc<RequestScope>>,
    producers:Option<producers::Registry>,
    // Cancellation ownership survives completion/retirement of its operation.
    exclusive_receiver:bool}
/// Existing owner binding also retires request references. Implementations
/// operate off the scheduler lock; actual IO retains its own physical guards.
pub(crate) trait OwnerResources:Send+Sync {
    fn release_request(&self,request:u64)->Result<()>;
}
#[cfg(test)]
impl OwnerResources for () {fn release_request(&self,_:u64)->Result<()> {Ok(())}}
#[derive(Default)]
pub(super) struct Owner {
    closed: Arc<AtomicBool>, draining: bool, drain_after: u64, inflight_disposals:usize,
    retired_through: u64, retired_ranges:BTreeMap<u64,u64>, unreleased: usize, requests: BTreeMap<u64, Request>,
    // One aggregate facade guard, installed before the owner greeting. Its
    // destructor runs on the drain lane, never under the scheduler lock.
    resources: Option<Arc<dyn OwnerResources>>}
impl Owner {
    fn closed(&self)->bool {self.closed.load(Ordering::Acquire)}
    fn is_retired(&self,id:u64)->bool {
        id<=self.retired_through || self.retired_ranges.range(..=id).next_back().is_some_and(|(_,end)|id<=*end)
    }
    // Compact only IDs which were actually retired. Unadmitted/live gaps never
    // enter an interval, even if a higher request completes first.
    fn retire(&mut self,id:u64) {
        let (mut start,mut end)=(id,id);
        if let Some((&a,&b))=self.retired_ranges.range(..id).next_back() {
            if b.checked_add(1)==Some(id) {start=a;self.retired_ranges.remove(&a);}
        }
        if let Some((&a,&b))=self.retired_ranges.range(id..).next() {
            if end.checked_add(1)==Some(a) {end=b;self.retired_ranges.remove(&a);}
        }
        self.retired_ranges.insert(start,end);
        if self.retired_through.checked_add(1)==Some(start) {self.retired_through=end;self.retired_ranges.remove(&start);}
    }
}

impl PhysicalTransfers {
    /// Read-only proof from request intervals or complete owner drain.
    /// Owner IDs are issued once per epoch; an issued ID leaves the owner map
    /// only after all its jobs drain. Unknown IDs / epochs and EOF are not proof.
    pub fn request_retired(&self,owner:OwnerToken,request:u64)->bool {
        owner.epoch==self.epoch && owner.id!=0 && request!=0
            && retired_request(&self.shared.state.lock(),owner,request)
    }
    /// Observation reads original execution records; RPC completion is not an
    /// IO fence. Unknown/quarantined work prevents a clean capture drain.
    pub fn observation_pending(&self,requests:&[(u64,u64)])->(usize,usize) {
        let keys:HashSet<_>=requests.iter().copied().collect();
        let state=self.shared.state.lock();let mut pending=0;let mut quarantined=0;
        for job in state.jobs.values() {
            if job.binding.is_some_and(|b|keys.contains(&(b.owner,b.request))) {
                if job.progress()==Progress::Quarantined {quarantined+=1;}
                else if !job.releasable() {pending+=1;}
            }
        }
        (pending,quarantined)
    }
    /// Retire reader capabilities independently of their containing request.
    /// This only revokes admission; the original native fence still drains any
    /// exported mapping. The caller observes completion before consuming jobs.
    pub fn release_native_readers(&self,owner:OwnerToken,request:u64,operations:Vec<u64>)->Result<()> {
        if request==0 || operations.is_empty() || operations.len()>256 {
            return Err(DataFlowError::Invalid("reader release bounds".into()));
        }
        let mut state=self.shared.state.lock();self.check_owner(&state,owner)?;
        if retired_request(&state,owner,request) {return Ok(());}
        let mut ids=Vec::new();
        for operation in operations {
            if retired_native_operation(&state,owner,request,operation) {continue;}
            let id=operation_job(&state,owner,request,operation)?;
            let job=&state.jobs[&id];
            if !job.native_reader {return Err(DataFlowError::Invalid("operation is not a native reader".into()));}
            if job.progress()==Progress::Quarantined {return Err(DataFlowError::Quarantined("reader completion unknown".into()));}
            if !job.cancelled() && !job.releasable() {ids.push(id);}
        }
        if ids.is_empty() {return Ok(());}
        // Validate every operation first. Existing scheduler ownership and
        // event watchers handle attached, unattached and racing imports alike.
        for id in &ids {
            if let Some(events)=state.jobs[id].pending.as_ref().and_then(|p|p.plan.native_events()) {
                events.reject();
            }
        }
        let pending=cancel_jobs(&mut state,&ids);
        drop(state);pending.dispose(&self.shared);self.shared.events.notify();Ok(())
    }
    pub async fn release_native_readers_and_wait(&self,owner:OwnerToken,request:u64,operations:&[u64])->Result<()> {
        // Revocation is monotonic for these exact operation IDs. Submit once:
        // a mixed completed/in-flight batch must not wake itself repeatedly
        // while the original physical reader fences still need executor turns.
        self.release_native_readers(owner,request,operations.to_vec())?;
        loop {
            let observed=self.shared.events.observe();
            match self.retire_native_operations(owner,request,operations.to_vec()) {
                Ok(_)=>return Ok(()),
                Err(DataFlowError::Busy(_))=>self.shared.events.wait_changed_async(observed).await,
                Err(error)=>return Err(error)}
        }
    }
    /// Consume successful native producer receipts after the caller has
    /// transferred every needed proof to its successor. Sparse intervals are
    /// part of this original request, never a second result/ownership table.
    /// Returns the number reclaimed. If the compact index is full, successful
    /// receipts stay in their original jobs until a later ACK or request drain.
    pub fn retire_native_operations(&self,owner:OwnerToken,request:u64,operations:Vec<u64>)->Result<usize> {
        Ok(self.retire_native_operations_with_publication_flag(owner,request,operations)?.0)
    }
    pub fn retire_native_operations_with_publication_flag(&self,owner:OwnerToken,request:u64,operations:Vec<u64>)->Result<(usize,bool)> {
        if operations.is_empty() || operations.len()>256 {return Err(DataFlowError::Invalid("native operation ACK batch".into()));}
        if request==0 {return Err(DataFlowError::Invalid("zero cleanup request".into()));}
        let mut timing=request_timing::Trace::new(owner.id,request,"retire_native");
        let (garbage, published_batch);let mut state=self.shared.state.lock();
        if let Some(timing)=&mut timing {timing.mark("lock");}
        self.check_owner(&state,owner)?;
        if state.owners[&owner.id].is_retired(request) {return Ok((0, false));}
        (garbage, published_batch)=retire_native_ready(&mut state,Binding {owner:owner.id,request},operations)?;
        let reclaimed=garbage.len();
        drop(state);if let Some(timing)=&mut timing {timing.mark("detach");}
        self.shared.events.batch_notifications(||garbage.dispose(&self.shared));if let Some(timing)=&mut timing {timing.mark("destroy");}
        self.shared.events.notify();Ok((reclaimed, published_batch))
    }
    /// Exact successful private receipt, retained in the original bounded ACK
    /// index. Whole-request retirement, unknown IDs and published results are
    /// deliberately not proof that this producer finished privately.
    pub fn private_native_producer_retired(&self,owner:OwnerToken,request:u64,operation:u64)->Result<bool> {
        let state=self.shared.state.lock();self.check_owner(&state,owner)?;
        let record=state.owners[&owner.id].requests.get(&request)
            .ok_or_else(||DataFlowError::NotFound("private receipt request".into()))?;
        if let Some((_,(end,private)))=record.retired_native.range(..=operation).next_back() {
            if operation<=*end {
                return if *private {Ok(true)} else {Err(DataFlowError::Stale("retired receipt is not a private producer".into()))};
            }
        }
        if record.operations.contains_key(&operation) {Ok(false)}
        else {Err(DataFlowError::NotFound("private receipt operation".into()))}
    }
    /// Facades borrow this request's admission flag. Batch preflight shares the
    /// existing request quota/retirement watermark; no parallel identity issuer.
    pub fn request_scopes(&self, requests: &[(OwnerToken,u64)]) -> Result<Vec<Arc<RequestScope>>> {
        if requests.is_empty() || requests.len()>256 {
            return Err(DataFlowError::Invalid("request scope batch".into()));
        }
        let mut state=self.shared.state.lock();
        if state.stopping { return Err(DataFlowError::Stopping); }
        let mut missing=HashSet::new();
        for &(owner,request) in requests {
            self.check_owner(&state,owner)?;
            let record=&state.owners[&owner.id];
            if request==0 || record.is_retired(request) || record.closed() {
                return Err(DataFlowError::Stale("closed owner or retired request".into()));
            }
            if let Some(existing)=record.requests.get(&request) {
                if existing.releasing { return Err(DataFlowError::Stale("released request".into())); }
                if existing.cancelled { return Err(DataFlowError::Cancelled); }
            } else {

                missing.insert((owner.id,request));
            }
        }
        if state.requests+missing.len()>self.shared.limits.max_records {
            return Err(DataFlowError::Exhausted("transfer requests".into()));
        }
        for (owner,request) in missing {
            let record=state.owners.get_mut(&owner).unwrap();
            record.requests.insert(request,Request::default());record.unreleased+=1;
            state.requests+=1;
        }
        Ok(requests.iter().map(|&(owner,request)| {
            let record=state.owners.get_mut(&owner.id).unwrap(); let closed=record.closed.clone();
            record.requests.get_mut(&request).unwrap().scope
                .get_or_insert_with(||Arc::new(RequestScope::new(owner,request,closed))).clone()
        }).collect())
    }
    /// Borrow an admitted scope without creating a request as a side effect.
    /// Retirement operations must not manufacture an owner for an unknown ID.
    pub fn existing_request_scope(&self,owner:OwnerToken,request:u64)->Result<Arc<RequestScope>> {
        let state=self.shared.state.lock();
        self.existing_request_scope_locked(&state,owner,request)
    }
    pub(super) fn existing_request_scope_locked(&self,state:&State,owner:OwnerToken,request:u64)->Result<Arc<RequestScope>> {
        if state.stopping {return Err(DataFlowError::Stopping);}
        self.check_owner(&state,owner)?;
        let record=state.owners[&owner.id].requests.get(&request)
            .ok_or_else(||DataFlowError::Stale("request scope was not admitted".into()))?;
        if record.releasing || record.released {return Err(DataFlowError::Stale("released request".into()));}
        if record.cancelled {return Err(DataFlowError::Cancelled);}
        let scope=record.scope.clone().ok_or_else(||DataFlowError::Stale("request scope was not admitted".into()))?;
        scope.check()?;Ok(scope)
    }
    pub(super) fn try_existing_request_scope_locked(&self,state:&State,owner:OwnerToken,request:u64)->Option<Arc<RequestScope>> {
        if state.stopping {return None;}
        let record=state.owners.get(&owner.id)?.requests.get(&request)?;
        if record.releasing || record.released || record.cancelled {return None;}
        let scope=record.scope.clone()?;
        scope.check().ok()?;
        Some(scope)
    }
    pub fn open_owner(&self) -> Result<OwnerToken> {
        let mut state = self.shared.state.lock();
        if state.stopping { return Err(DataFlowError::Stopping); }
        if state.owners.len() >= self.shared.limits.max_records {
            return Err(DataFlowError::Exhausted("transfer owners".into()));
        }
        let id = state.next_owner;
        state.next_owner = id.checked_add(1).ok_or_else(|| DataFlowError::Exhausted("owner sequence".into()))?;
        state.owners.insert(id, Owner::default());
        Ok(OwnerToken { epoch: self.epoch, id })
    }
    pub(super) fn check_owner(&self, state: &State, owner: OwnerToken) -> Result<()> {
        if owner.epoch != self.epoch || !state.owners.contains_key(&owner.id) {
            return Err(DataFlowError::Stale("transfer owner".into()));
        }
        Ok(())
    }
    pub(super) fn consumer_owner(&self,owner:OwnerToken)->Result<(OwnerToken,Arc<AtomicBool>)> {
        let state=self.shared.state.lock();self.check_owner(&state,owner)?;
        let record=&state.owners[&owner.id];
        if record.closed() {return Err(DataFlowError::Stale("closed consumer owner".into()));}
        Ok((owner,record.closed.clone()))
    }
    pub(crate) fn bind_owner_resources(&self, owner: OwnerToken,
        bind: impl FnOnce(Arc<AtomicBool>) -> Result<Arc<dyn OwnerResources>>) -> Result<()> {
        let closed = {
            let state = self.shared.state.lock(); self.check_owner(&state, owner)?;
            let scope = &state.owners[&owner.id];
            if scope.closed() { return Err(DataFlowError::Stale("closed owner".into())); }
            if scope.resources.is_some() { return Err(DataFlowError::Busy("owner resources already bound".into())); }
            scope.closed.clone()
        };
        // Facade registration may take its own locks. If close wins during
        // registration, dropping this guard rolls it back outside our lock.
        let resources = bind(closed)?;
        let mut state = self.shared.state.lock(); self.check_owner(&state, owner)?;
        let scope = state.owners.get_mut(&owner.id).unwrap();
        if scope.closed() { return Err(DataFlowError::Stale("closed owner".into())); }
        if scope.resources.is_some() { return Err(DataFlowError::Busy("owner resources already bound".into())); }
        scope.resources = Some(resources); Ok(())
    }
    /// Request IDs start at 1. Contiguous released IDs compact automatically;
    /// out-of-order release keeps bounded tombstones until gaps are released.
    /// No extra ACK/Retire RPC, timeout, or restart replay is involved.
    pub fn submit_request(&self, owner: OwnerToken, request: u64,
        operations: Vec<(u64, TransferPlan)>) -> Result<Vec<OperationReport>> {
        self.submit_request_work(owner,request,"copy",operations,|operations| {
            self.prepare_batch(operations.into_iter().map(|(_,plan)|plan).collect())
        })
    }
    /// Internal dependency seam for the shared executor. Dependencies are
    /// already-admitted operation IDs in this exact owner/request, not external
    /// fences. They are part of replay identity and never wait on a worker.
    /// This is not producer sealing or a publication/physical-ready receipt.
    pub fn submit_request_after(&self, owner: OwnerToken, request: u64,
        operations: Vec<(u64, TransferPlan, Vec<u64>)>) -> Result<Vec<OperationReport>> {
        let operations=operations.into_iter().map(|(id,plan,after)|(id,(plan,after))).collect();
        self.submit_request_work(owner,request,"dependent_copy",operations,|operations| {
            let mut plans=Vec::with_capacity(operations.len());
            let mut dependencies=Vec::with_capacity(operations.len());
            for (_, (plan,after)) in operations {
                let mut seen=HashSet::new();
                if after.len()>256 || after.iter().any(|id|!seen.insert(*id)) {
                    return Err(DataFlowError::Invalid("operation dependency batch".into()));
                }
                plans.push(plan);dependencies.push(after);
            }
            let mut pending=self.prepare_batch(plans)?;
            for (work,after) in pending.iter_mut().zip(dependencies) {work.after=after;}
            Ok(pending)
        })
    }
    /// Prefix + write preparation uses the same job table, admission, replay,
    /// poll and cancellation as residency work. No slots or pins at submission.
    pub fn submit_allocation_request(&self, owner:OwnerToken, request:u64,
        operations:Vec<(u64,super::super::replicas::AllocationPlan)>,
        refs:Arc<super::super::request_refs::GlobalRequestRefs>) -> Result<Vec<OperationReport>> {
        self.submit_allocation_groups(owner,request,operations.into_iter().map(|(id,p)|(id,p.into())).collect(),refs)
    }
    /// Related CFG/component branches share one commit and cancellation boundary.
    /// Independent operation entries still succeed/fail independently.
    pub fn submit_allocation_groups(&self, owner:OwnerToken, request:u64,
        operations:Vec<(u64,super::super::allocation_group::AllocationGroup)>,
        refs:Arc<super::super::request_refs::GlobalRequestRefs>) -> Result<Vec<OperationReport>> {
        self.submit_allocation_submissions(owner,request,operations.into_iter().map(|(id,p)|(id,p.into())).collect(),refs)
    }
    /// Scheduler-only idempotent release. Capture the existing borrow revision
    /// before checking counts, so the last physical drop cannot lose a wake.
    pub(crate) fn release_prepared_allocation_retry(&self,owner:OwnerToken,request:u64,operation:u64,
        refs:&super::super::request_refs::GlobalRequestRefs)->Result<()> {
        let scope=self.request_scopes(&[(owner,request)])?.remove(0);
        let ticket=refs.allocation_release_ticket(&scope,operation)?;
        match self.release_prepared_allocation(owner,request,operation,refs) {
            Err(DataFlowError::Busy(error))=>match ticket {
                Some(ticket)=>Err(DataFlowError::DeviceCapacity(ticket)),
                None=>Err(DataFlowError::Busy(error))},result=>result}
    }
    /// Event-driven wait over the existing scheduler/borrow event clock.
    /// Returning Ok(false) on bounded expiry leaves all physical pins intact.
    pub async fn release_prepared_allocation_and_wait(&self,owner:OwnerToken,request:u64,operation:u64,
        refs:&super::super::request_refs::GlobalRequestRefs,retire_receipt:bool)->Result<()> {
        loop {
            let observed=self.shared.events.observe();
            match self.release_prepared_allocation_inner(owner,request,operation,refs,retire_receipt) {
                Ok(())=>return Ok(()),
                Err(DataFlowError::Busy(_))=>self.shared.events.wait_changed_async(observed).await,
                Err(error)=>return Err(error)}
        }
    }
    pub fn release_prepared_allocation(&self,owner:OwnerToken,request:u64,operation:u64,
        refs:&super::super::request_refs::GlobalRequestRefs)->Result<()> {
        self.release_prepared_allocation_inner(owner,request,operation,refs,false)
    }
    pub fn release_prepared_allocation_with_retire(&self,owner:OwnerToken,request:u64,operation:u64,
        refs:&super::super::request_refs::GlobalRequestRefs,retire_receipt:bool)->Result<()> {
        self.release_prepared_allocation_inner(owner,request,operation,refs,retire_receipt)
    }
    fn release_prepared_allocation_inner(&self,owner:OwnerToken,request:u64,operation:u64,
        refs:&super::super::request_refs::GlobalRequestRefs,retire_receipt:bool)->Result<()> {
        if !refs.uses_store(&self.shared.store) {return Err(DataFlowError::Invalid("private inventory belongs to another store".into()));}
        let (scope,already_released)={let state=self.shared.state.lock();self.check_owner(&state,owner)?;
            if state.stopping {return Err(DataFlowError::Stopping);}
            if state.owners[&owner.id].is_retired(request) {return Ok(());}
            // The original record can be detached for off-lock destruction.
            // Its operations are then absent, but physical retirement has not
            // committed. Do not turn this window into NotFound or success.
            let record=state.owners[&owner.id].requests.get(&request);
            if record.is_some_and(|record|
                record.reclaiming || (record.releasing && record.inflight_disposals!=0)) {
                return Err(DataFlowError::Busy("original request resources still retiring".into()));
            }
            if record.is_some_and(|record|
                record.retired_native.range(..=operation).next_back().is_some_and(|(_,(end,_))|operation<=*end)) {return Ok(());}
            if record.is_some_and(|record|record.operations.values().any(|entry| {let job=&state.jobs[&entry.job];job.allocation_parent==Some(operation) && job.progress()==Progress::Quarantined})) {
                return Err(DataFlowError::Quarantined("allocation producer completion is unknown".into()));
            }
            let id=operation_job(&state,owner,request,operation)?;
            if state.jobs[&id].progress()==Progress::Quarantined {return Err(DataFlowError::Quarantined("allocation preparation completion is unknown".into()));}
            if !matches!(state.jobs[&id].status(),TransferStatus::Prepared {..}|TransferStatus::PreparedGroup {..}|TransferStatus::Cancelled) {
                return Err(DataFlowError::Busy("allocation is not prepared".into()));
            }
            (record.and_then(|r|r.scope.clone()).ok_or_else(||DataFlowError::Stale("allocation request scope".into()))?,state.jobs[&id].allocation_released)
        };
        let result=if already_released {Ok(())} else {refs.release_prepared_allocation(&scope,operation)};
        if result.is_ok() || matches!(result,Err(DataFlowError::Busy(_))) {
            let mut state=self.shared.state.lock();let mut unknown=false;
            let mut draining=false;
            let mut cancelled_any=false;
            let State {jobs,owners,..}=&mut *state;
            // Request cleanup may retire this record while refs release runs
            // outside the scheduler lock. Absence adds no new success claim:
            // the original refs result below still decides release.
            for entry in owners.get(&owner.id).and_then(|owner|owner.requests.get(&request))
                .into_iter().flat_map(|record|record.operations.values()) {
                let job=jobs.get_mut(&entry.job).ok_or_else(||DataFlowError::Stale("original allocation child disappeared".into()))?;
                if job.allocation_parent==Some(operation) {
                    unknown|=job.progress()==Progress::Quarantined;
                    if !job.releasable() {
                        draining=true;
                        if !job.cancelled() {job.cancel();cancelled_any=true;}
                    }
                }
            }
            if !unknown && !draining && result.is_ok() {
                if let Ok(id)=operation_job(&state,owner,request,operation) {
                    state.jobs.get_mut(&id).unwrap().allocation_released=true;
                }
            }
            drop(state);
            if cancelled_any {self.shared.events.notify();}
            if unknown {return Err(DataFlowError::Quarantined("allocation producer completion is unknown".into()));}
            if draining {return Err(DataFlowError::Busy("allocation producer still draining".into()));}
        }
        result?;
        refs.forget_retired_allocation(&scope,operation)?;
        let mut state=self.shared.state.lock();
        let mut receipt_live=false;
        if let Ok(id)=operation_job(&state,owner,request,operation) {
            let job=state.jobs.get_mut(&id).unwrap();
            job.allocation_released=true;
            job.receipt_retirable=true;
            receipt_live=true;
        }
        if let Some(record)=state.owners.get_mut(&owner.id).and_then(|owner|owner.requests.get_mut(&request)) {record.serving_borrows.remove(&operation);}
        // A committed source can still be needed by the running terminal
        // resolver. Release never consumes one sibling ahead of that resolver.
        if state.owners.get(&owner.id).and_then(|owner|owner.requests.get(&request)).is_some_and(|record|
            record.operations.values().any(|entry| {
                let job=&state.jobs[&entry.job];job.receipt_owner==Some(operation) && !job.releasable()
            })) {return Err(DataFlowError::Busy("allocation preparation attachments still draining".into()));}
        let mut to_retire=state.owners.get(&owner.id).and_then(|owner|owner.requests.get(&request)).map_or_else(Vec::new,|record|
            record.operations.iter().filter_map(|(id,entry)| {
                let job=&state.jobs[&entry.job];
                (job.receipt_owner==Some(operation) && job.progress()==Progress::Committed && !job.cancelled())
                    .then_some(*id)
            }).collect::<Vec<_>>());
        if retire_receipt && receipt_live {
            to_retire.push(operation);
        }
        let garbage=if to_retire.is_empty() {Disposals::default()} else {retire_native_ready(&mut state,Binding {owner:owner.id,request},to_retire)?.0};
        drop(state);self.shared.events.batch_notifications(||garbage.dispose(&self.shared));self.shared.events.notify();
        Ok(())
    }
    pub fn submit_session_allocation(&self,allocation:super::super::session_allocation::SessionAllocation,
        refs:Arc<super::super::request_refs::GlobalRequestRefs>)->Result<Vec<OperationReport>> {
        let scope=allocation.resources()?.scope().clone();
        allocation.resources()?.check(&scope,&self.shared.store)?;
        let canonical=self.request_scopes(&[(scope.owner(),scope.request())])?.remove(0);
        allocation.resources()?.check(&canonical,&self.shared.store)?;
        self.submit_allocation_submissions(scope.owner(),scope.request(),vec![(allocation.operation,allocation.submission)],refs)
    }
    fn submit_allocation_submissions(&self, owner:OwnerToken, request:u64,
        operations:Vec<(u64,super::super::session_allocation::AllocationSubmission)>,
        refs:Arc<super::super::request_refs::GlobalRequestRefs>) -> Result<Vec<OperationReport>> {
        if !refs.uses_store(&self.shared.store) {
            return Err(DataFlowError::Invalid("private inventory belongs to another store".into()));
        }
        self.submit_request_work(owner,request,"allocation",operations,|operations| {
            // Reject the complete declaration before creating a request scope.
            // Deferred jobs already own a scope and reuse the same validation.
            let sizes=operations.iter().map(|(operation,submission)|
                deferred_allocation::validate_allocation_submission(&self.shared,owner,request,*operation,submission,&refs))
                .collect::<Result<Vec<_>>>()?;
            let scope=self.request_scopes(&[(owner,request)])?.remove(0);
            operations.into_iter().zip(sizes).map(|((operation,submission),bytes)|
                deferred_allocation::prepare_validated_pending(&self.shared,scope.clone(),operation,submission,refs.clone(),bytes,None)).collect()
        })
    }

    /// Observe an identical original operation before touching its sources.
    /// This shares admission's digest and retirement rules; it never admits work.
    pub(super) fn replay_request_work<P:Serialize>(&self,owner:OwnerToken,request:u64,
        kind:&str,operation:u64,plan:&P)->Result<Option<Vec<OperationReport>>> {
        self.replay_request_work_serving(owner,request,kind,&[],operation,plan)
    }
    /// Exact digest parity with submit_request_work_attached's no-attachment
    /// serving path; empty bindings preserve legacy operation identities.
    pub(super) fn replay_request_work_serving<P:Serialize>(&self,owner:OwnerToken,request:u64,
        kind:&str,serving:&[(u64,ServingBorrow)],operation:u64,plan:&P)->Result<Option<Vec<OperationReport>>> {
        let (digest, _) = if serving.is_empty() {
            crate::util::hash_json_bounded(&(kind, plan), 8 * 1024 * 1024)?
        } else {
            crate::util::hash_json_bounded(&(kind, serving, plan), 8 * 1024 * 1024)?
        };
        let specs=[(operation,digest)];
        let state=self.shared.state.lock();
        let missing=self.check_submission(&state,owner,request,&specs)?;
        producers::check_submission(&state,owner,request,kind,None,&specs)?;
        Ok(missing.is_empty().then(||reports(&state,owner.id,request,&specs)))
    }
    pub(super) fn submit_request_work<P:Serialize>(&self, owner:OwnerToken, request:u64, kind:&str,
        operations:Vec<(u64,P)>, prepare:impl FnOnce(Vec<(u64,P)>)->Result<Vec<Pending>>) -> Result<Vec<OperationReport>> {
        self.submit_producer_work(owner,request,kind,None,operations,prepare)
    }
    pub(super) fn submit_request_work_with_scope<P:Serialize>(&self, owner:OwnerToken, request:u64, kind:&str,
        serving:Vec<(u64,ServingBorrow)>, complete_batch:bool, operations:Vec<(u64,P)>,
        prepare:impl FnOnce(Vec<(u64,P)>,Option<Arc<RequestScope>>)->Result<Vec<Pending>>) -> Result<Vec<OperationReport>> {
        self.submit_producer_work_encoded_scoped(owner,request,kind,None,serving,Vec::new(),complete_batch,None,None,Vec::new(),operations,None,prepare)
    }
    pub(super) fn submit_producer_work<P:Serialize>(&self, owner:OwnerToken, request:u64, kind:&str,
        producer:Option<ProducerBatch>,operations:Vec<(u64,P)>,
        prepare:impl FnOnce(Vec<(u64,P)>)->Result<Vec<Pending>>) -> Result<Vec<OperationReport>> {
        self.submit_producer_work_admitted(owner,request,kind,producer,Vec::new(),Vec::new(),false,None,None,Vec::new(),operations,prepare)
    }
    /// Preparation declares all original allocation borrows and operations as
    /// one batch. Replay does not reopen admission or recreate released borrows.
    pub(super) fn submit_request_work_serving<P:Serialize>(&self,owner:OwnerToken,request:u64,kind:&str,
        serving:Vec<(u64,ServingBorrow)>,operations:Vec<(u64,P)>,
        prepare:impl FnOnce(Vec<(u64,P)>)->Result<Vec<Pending>>)->Result<Vec<OperationReport>> {
        self.submit_request_work_attached(owner,request,kind,serving,vec![],operations,prepare)
    }
    pub(super) fn submit_request_work_attached<P:Serialize>(&self,owner:OwnerToken,request:u64,kind:&str,
        serving:Vec<(u64,ServingBorrow)>,attachments:Vec<(u64,u64)>,operations:Vec<(u64,P)>,
        prepare:impl FnOnce(Vec<(u64,P)>)->Result<Vec<Pending>>)->Result<Vec<OperationReport>> {
        self.submit_producer_work_admitted(owner,request,kind,None,serving,attachments,true,None,None,Vec::new(),operations,prepare)
    }
    /// Preparation may register its canonical publication context in the same
    /// original transaction as every source/allocation/receipt operation.
    pub(super) fn submit_request_work_with_context<P:Serialize>(&self,owner:OwnerToken,request:u64,kind:&str,
        serving:Vec<(u64,ServingBorrow)>,attachments:Vec<(u64,u64)>,
        context:Option<publication_context::PublicationContextAdmission>,preparation_receipt:u64,prefix_sources:Vec<(u64,Vec<crate::global_param::request_refs::PageRef>,Option<Vec<crate::service::models::PageStripe>>,Vec<u64>)>,operations:Vec<(u64,P)>,
        prepare:impl FnOnce(Vec<(u64,P)>)->Result<Vec<Pending>>)->Result<Vec<OperationReport>> {
        self.submit_producer_work_admitted(owner,request,kind,None,serving,attachments,true,context,Some(preparation_receipt),prefix_sources,operations,prepare)
    }
    pub(super) fn submit_request_work_with_encoded_context<P:Serialize>(&self,owner:OwnerToken,request:u64,kind:&str,
        serving:Vec<(u64,ServingBorrow)>,attachments:Vec<(u64,u64)>,
        context:Option<publication_context::PublicationContextAdmission>,preparation_receipt:u64,prefix_sources:Vec<(u64,Vec<crate::global_param::request_refs::PageRef>,Option<Vec<crate::service::models::PageStripe>>,Vec<u64>)>,operations:Vec<(u64,P)>,
        encoder:&dyn Fn(&P,&mut Vec<u8>)->Result<()>,prepare:impl FnOnce(Vec<(u64,P)>)->Result<Vec<Pending>>)->Result<Vec<OperationReport>> {
        self.submit_producer_work_encoded(owner,request,kind,None,serving,attachments,true,context,Some(preparation_receipt),prefix_sources,operations,Some(encoder),prepare)
    }
    fn submit_producer_work_admitted<P:Serialize>(&self,owner:OwnerToken,request:u64,kind:&str,
        producer:Option<ProducerBatch>,serving:Vec<(u64,ServingBorrow)>,attachments:Vec<(u64,u64)>,complete_batch:bool,context:Option<publication_context::PublicationContextAdmission>,preparation_receipt:Option<u64>,prefix_sources:Vec<(u64,Vec<crate::global_param::request_refs::PageRef>,Option<Vec<crate::service::models::PageStripe>>,Vec<u64>)>,
        operations:Vec<(u64,P)>,prepare:impl FnOnce(Vec<(u64,P)>)->Result<Vec<Pending>>)->Result<Vec<OperationReport>> {
        self.submit_producer_work_encoded(owner,request,kind,producer,serving,attachments,complete_batch,context,preparation_receipt,prefix_sources,operations,None,prepare)
    }
    fn submit_producer_work_encoded<P:Serialize>(&self,owner:OwnerToken,request:u64,kind:&str,
        producer:Option<ProducerBatch>,serving:Vec<(u64,ServingBorrow)>,attachments:Vec<(u64,u64)>,complete_batch:bool,context:Option<publication_context::PublicationContextAdmission>,preparation_receipt:Option<u64>,prefix_sources:Vec<(u64,Vec<crate::global_param::request_refs::PageRef>,Option<Vec<crate::service::models::PageStripe>>,Vec<u64>)>,
        operations:Vec<(u64,P)>,encoder:Option<&dyn Fn(&P,&mut Vec<u8>)->Result<()>>,prepare:impl FnOnce(Vec<(u64,P)>)->Result<Vec<Pending>>)->Result<Vec<OperationReport>> {
        self.submit_producer_work_encoded_scoped(owner,request,kind,producer,serving,attachments,complete_batch,context,preparation_receipt,prefix_sources,operations,encoder,|plans,_|prepare(plans))
    }
    fn submit_producer_work_encoded_scoped<P:Serialize>(&self,owner:OwnerToken,request:u64,kind:&str,
        producer:Option<ProducerBatch>,mut serving:Vec<(u64,ServingBorrow)>,mut attachments:Vec<(u64,u64)>,complete_batch:bool,context:Option<publication_context::PublicationContextAdmission>,preparation_receipt:Option<u64>,prefix_sources:Vec<(u64,Vec<crate::global_param::request_refs::PageRef>,Option<Vec<crate::service::models::PageStripe>>,Vec<u64>)>,
        operations:Vec<(u64,P)>,encoder:Option<&dyn Fn(&P,&mut Vec<u8>)->Result<()>>,prepare:impl FnOnce(Vec<(u64,P)>,Option<Arc<RequestScope>>)->Result<Vec<Pending>>)->Result<Vec<OperationReport>> {
        attachments.sort_unstable();
        if attachments.len()>operations.len() || attachments.windows(2).any(|pair|pair[0].0==pair[1].0)
            || attachments.iter().any(|(child,parent)|*parent==0 || child==parent || !operations.iter().any(|(id,_)|id==child)) {
            return Err(DataFlowError::Invalid("receipt attachments must name unique original batch operations".into()));
        }
        serving.sort_unstable_by_key(|(operation,_)|*operation);
        if serving.len()>operations.len() || serving.windows(2).any(|pair|pair[0].0==pair[1].0)
            || serving.iter().any(|(operation,_)|*operation==0 || !operations.iter().any(|(id,_)|id==operation)) {
            return Err(DataFlowError::Invalid("serving admissions must name unique batch operations".into()));
        }
        let mut timing=request_timing::Trace::new(owner.id,request,kind);
        if operations.is_empty() || operations.len() > 256 {
            return Err(DataFlowError::Invalid("request operation batch".into()));
        }
        let mut seen = HashSet::new(); let mut bytes = 0usize;
        // When a batch shares an encoder (e.g. resource preparation), compute
        // the common JSON prefix once and stream each entry directly into
        // blake3 without reallocating a full multi-KB payload buffer per entry.
        let shared_prefix=if encoder.is_some() && producer.is_none() {
            let prefix=if let Some(context)=&context {encoded_prefix(&(kind,&serving,&attachments,context))?}
            else if !attachments.is_empty() {encoded_prefix(&(kind,&serving,&attachments))?}
            else if serving.is_empty() {encoded_prefix(&(kind,))?}
            else {encoded_prefix(&(kind,&serving))?};
            let mut hasher=blake3::Hasher::new();
            hasher.update(&prefix);
            Some((prefix.len(),hasher))
        } else {None};
        let mut scratch=Vec::new();
        let specs = operations.iter().enumerate().map(|(index,(operation, plan))| {
            if !seen.insert(*operation) { return Err(DataFlowError::Invalid("duplicate request operation".into())); }
            if let Some(encode)=encoder {
                if let Some((prefix_len,base_hasher))=&shared_prefix {
                    scratch.clear();
                    encode(plan,&mut scratch)?;
                    let len=prefix_len.saturating_add(scratch.len()).saturating_add(1);
                    bytes=bytes.saturating_add(len);
                    if bytes > 8 * 1024 * 1024 { return Err(DataFlowError::Invalid("request payload bounds".into())); }
                    let mut hasher=base_hasher.clone();
                    hasher.update(&scratch);
                    hasher.update(b"]");
                    return Ok((*operation, *hasher.finalize().as_bytes()));
                }
                let payload = if let Some(batch)=producer {
                    let sequence=batch.first.checked_add(index as u64).ok_or_else(||DataFlowError::Invalid("producer sequence overflow".into()))?;
                    encoded_payload(&(kind,batch.token,sequence),plan,encode)?
                } else {unreachable!("non-producer encoder uses shared prefix")};
                bytes = bytes.saturating_add(payload.len());
                if bytes > 8 * 1024 * 1024 { return Err(DataFlowError::Invalid("request payload bounds".into())); }
                return Ok((*operation, *blake3::hash(&payload).as_bytes()));
            }
            let remaining = (8 * 1024 * 1024usize).saturating_sub(bytes);
            let (digest, len) = if let Some(context)=&context {
                crate::util::hash_json_bounded(&(kind,&serving,&attachments,context,plan), remaining)?
            } else if let Some(batch)=producer {
                let sequence=batch.first.checked_add(index as u64).ok_or_else(||DataFlowError::Invalid("producer sequence overflow".into()))?;
                crate::util::hash_json_bounded(&(kind,batch.token,sequence,plan), remaining)?
            } else if !attachments.is_empty() {
                crate::util::hash_json_bounded(&(kind,&serving,&attachments,plan), remaining)?
            } else if serving.is_empty() {
                crate::util::hash_json_bounded(&(kind,plan), remaining)?
            } else {
                crate::util::hash_json_bounded(&(kind,&serving,plan), remaining)?
            };
            bytes = bytes.saturating_add(len);
            if bytes > 8 * 1024 * 1024 { return Err(DataFlowError::Invalid("request payload bounds".into())); }
            Ok((*operation, digest))
        }).collect::<Result<Vec<_>>>()?;
        if let Some(timing)=&mut timing {timing.mark("encode");}
        let (missing, existing_scope) = {
            let state = self.shared.state.lock();
            if let Some(timing)=&mut timing {timing.mark("first_lock");}
            let missing = self.check_submission(&state, owner, request, &specs)?;
            producers::check_submission(&state,owner,request,kind,producer,&specs)?;
            if missing.is_empty() { return Ok(reports(&state, owner.id, request, &specs)); }
            if complete_batch && missing.len()!=specs.len() {
                return Err(DataFlowError::Invalid("preparation batch was partially admitted".into()));
            }
            let existing_scope = self.try_existing_request_scope_locked(&state, owner, request);
            (missing, existing_scope)
        };
        if let Some(timing)=&mut timing {timing.mark("first_check");}
        let selected: HashSet<_> = missing.iter().copied().collect();
        let plans = operations.into_iter().enumerate().filter_map(|(index, operation)|
            selected.contains(&index).then_some(operation)).collect();
        // Identical replay checks precede source inspection: completed offload
        // may already have withdrawn its source. No pin is retained here.
        let prefix_sources=prefix_sources.into_iter().map(|(operation,templates,stripes,ids)|
            self.prepare_prefix_source_validation_striped(owner,request,operation,&templates,stripes.as_deref(),&ids)).collect::<Result<Vec<_>>>()?;
        let prepared = prepare(plans, existing_scope);
        if let Some(timing)=&mut timing {timing.mark("prepare");}
        // All escrow containers precede the lock guard: every early return,
        // replay loser and rejected batch drops source/resources leases unlocked.
        let mut pending:HashMap<usize,Pending>=HashMap::new();
        let mut work=Vec::new();
        let mut state = self.shared.state.lock();
        if let Some(timing)=&mut timing {timing.mark("second_lock");}
        let remaining = self.check_submission(&state, owner, request, &specs)?;
        producers::check_submission(&state,owner,request,kind,producer,&specs)?;
        if remaining.is_empty() { return Ok(reports(&state, owner.id, request, &specs)); }
        if complete_batch && remaining.len()!=specs.len() {
            return Err(DataFlowError::Invalid("preparation batch raced a partial admission".into()));
        }
// An existing prefix may change while CPU preparation runs outside the
// lock. Revalidate original capability, including readonly admissions.
for proof in &prefix_sources {
    self.validate_prefix_source_admission_locked(&state,owner,request,proof)?;
}
        pending.extend(missing.into_iter().zip(prepared?));
        work.extend(remaining.iter().map(|index| pending.remove(index).expect("new operations only shrink on replay")));
        // Recheck existing future admissions under the enqueue lock. Exact
        // replay returned above and does not need a still-live producer loan.
        for item in &work {
            if let WorkPlan::NativeOperation(native)=&item.plan {
                self.validate_existing_serving_dependencies_locked(&state,owner,request,
                    &native.operation.existing_serving_dependencies())?;
            }
        }
        // Freeze only original exhausted allocations, under the same lock as
        // producer admission. Exact replay returned above. Already admitted
        // deferred producers retain their authority and become D dependencies.
        let mut closing_allocations=Vec::new();
        for item in &mut work {
            if let WorkPlan::NativeOperation(native)=&item.plan {
                for allocation in native.operation.closing_allocations() {
                    let allocation_id=operation_job(&state,owner,request,allocation)?;
                    if state.jobs[&allocation_id].allocation_closing {
                        return Err(DataFlowError::Stale("allocation completion already admitted".into()));
                    }
                    if !closing_allocations.contains(&allocation_id) {closing_allocations.push(allocation_id);}
                    for (operation,entry) in &state.owners[&owner.id].requests[&request].operations {
                        if state.jobs[&entry.job].allocation_parent==Some(allocation) && !item.after.contains(operation) {
                            item.after.push(*operation);
                        }
                    }
                }
            }
        }
        for item in &work {
            let allocation=match &item.plan {
                WorkPlan::DeferredProducer(work)=>Some(work.allocation_operation),
                WorkPlan::ProducerGroup(work)=>Some(work.allocation_operation),
                WorkPlan::Producer(work)=>Some(work.allocation_operation),
                WorkPlan::Landing(work)=>Some(work.allocation_operation),
                WorkPlan::RemoteSource(work)=>work.allocation_operation,_=>None};
            if let Some(allocation)=allocation {
                if let Ok(id)=operation_job(&state,owner,request,allocation) {
                    if state.jobs[&id].allocation_closing || closing_allocations.contains(&id) {
                        return Err(DataFlowError::Stale("allocation writer admission closed".into()));
                    }
                }
            }
        }
        let exclusive_receiver=validate_receiver_scope(&state,owner,request,&work)?;
        // Resolve before enqueue. Edges require an admitted operation or an earlier member of this
        // atomic batch. Forward edges are rejected for every work kind.
        // Operation edges point backwards; producer frontiers can point to
        // future work, so validate their combined graph before admission.
        // Confirmed publication prefixes may be retired while the request lives.
        for (position,item) in work.iter_mut().enumerate() {
            if let Some(batch)=producer {
                if let Some(previous)=producers::predecessor(&state,owner,request,batch,&specs,remaining[position]) {
                    if !item.after.contains(&previous) {item.after.push(previous);}
                }
            }
            for operation in &mut item.after {
                *operation=state.owners[&owner.id].requests.get(&request)
                    .and_then(|r|r.operations.get(operation)).map(|entry|entry.job)
                    .or_else(||remaining[..position].iter().position(|index|specs[*index].0==*operation)
                        .and_then(|offset|state.next.checked_add(offset as u64)))
                    .ok_or_else(||DataFlowError::Invalid("dependency must be admitted in the same request".into()))?;if state.jobs.get(operation).is_some_and(|job|job.preparation_batch.is_some() && job.cancelled() || job.preparation_borrows.iter().any(|batch|preparation_batch::closed(&state,Binding {owner:owner.id,request},batch))) {
    return Err(DataFlowError::Cancelled);
}

            }
        }
        frontiers::validate(&state,owner,request,producer,&work)?;
        // A request writer's terminal receipt includes every admitted child.
        // Use the original scheduler edges, whose success retirement and failure
        // propagation already preserve native physical completion boundaries.
        let mut publication_parents=Vec::new();
        for (position,item) in work.iter().enumerate() {
            let WorkPlan::Producer(child)=&item.plan else {continue};
            let Some((operation,parent))=child.publication_parent() else {continue};
            let id=operation_job(&state,owner,request,operation)?;
            let registered=&state.jobs[&id];
            let Some(WorkPlan::Producer(current))=registered.pending.as_ref().map(|pending|&pending.plan) else {
                return Err(DataFlowError::Stale("publication parent already draining".into()));
            };
            if registered.cancelled() || !Arc::ptr_eq(current,parent) || !current.accepts_publications() {
                return Err(DataFlowError::Stale("publication parent admission closed".into()));
            }
            // Publication fences have no predecessor/frontier of their own.
            // In particular they cannot depend on the parent that must drain them.
            if !item.after.is_empty() || !item.frontier.is_empty() {
                return Err(DataFlowError::Invalid("publication fence dependency cycle".into()));
            }
            publication_parents.push((position,id));
        }
        // Group membership and group enqueue commit under the same scheduler
        // lock. Preparation must not claim members: quota/admission failure
        // would otherwise leave producers attached to a nonexistent batch.
        let mut batch_members=Vec::new();
        let mut batch_bindings=BTreeMap::new();
        let mut claimed=HashSet::new();
        for (position,item) in work.iter().enumerate() {
            let WorkPlan::ProducerGroup(group)=&item.plan else {continue;};
            batch_bindings.insert(position,group.binding.clone());
            for member in &item.after {
                let job=&state.jobs[member];
                // Seal and admission both hold this scheduler lock. A sealed,
                // running or completed producer may already have notified a
                // subscriber; it cannot be retroactively made a batch member.
                if job.cancelled() || !matches!(job.pending.as_ref().map(|pending|&pending.plan),
                    Some(WorkPlan::Producer(work)) if work.pages.get().is_none()) {
                    return Err(DataFlowError::Stale("publication batch must be declared before producer seal".into()));
                }
                if job.publication_batch.is_some() || !claimed.insert(*member) {
                    return Err(DataFlowError::Invalid("producer already belongs to a publication batch".into()));
                }
                batch_members.push((position,*member));
            }
        }
        if !serving.is_empty() {
            self.validate_serving_admissions_locked(&state,owner,request,&serving)?;
        }
        // Retirement attachments must name a real original operation in this
        // same atomic admission/request. Auxiliary receipts cannot own each
        // other; rejecting chains also prevents retirement cycles.
        let retirement_owner=|position:usize|->Result<Option<u64>> {
            let declared=attachments.iter().find(|(child,_)|*child==specs[remaining[position]].0).map(|(_,parent)|*parent);
            let inherent=match &work[position].plan {WorkPlan::NativeOperation(native)=>native.operation.retirement_owner(),_=>None};
            if declared.is_some() && inherent.is_some() && declared!=inherent {
                return Err(DataFlowError::Invalid("receipt attachment changes inherent owner".into()));
            }
            Ok(declared.or(inherent))
        };
        let receipt_owners=(0..work.len()).map(retirement_owner).collect::<Result<Vec<_>>>()?;
        for (position,parent) in receipt_owners.iter().enumerate() {
            let Some(parent)=*parent else {continue};
            let operation=specs[remaining[position]].0;
            if parent==0 || parent==operation {return Err(DataFlowError::Invalid("receipt retirement owner identity".into()));}
            if let Some(parent_position)=remaining.iter().position(|index|specs[*index].0==parent) {
                if receipt_owners[parent_position].is_some() {
                    return Err(DataFlowError::Invalid("receipt retirement attachment chain".into()));
                }
            } else {
                let parent_job=operation_job(&state,owner,request,parent)?;
                if state.jobs[&parent_job].receipt_owner.is_some() {
                    return Err(DataFlowError::Invalid("receipt retirement attachment chain".into()));
                }
            }
        }
        publication_context::reclaim_completed_contexts(&mut state,owner,request);
        let staged_context=if let Some(admission)=&context {
            let allocation_operations=remaining.iter().enumerate().filter_map(|(position,index)|matches!(&work[position].plan,WorkPlan::Allocation(_)|WorkPlan::PrepareAllocation(_)).then_some(specs[*index].0)).collect::<Vec<_>>();
            self.stage_context_admission_locked(&state,owner,request,admission,&allocation_operations)?
        }else{None};
        let mut publication_attachments=work.iter().enumerate().filter_map(|(position,pending)|match &pending.plan {
            WorkPlan::Producer(producer)=>producer.publication_context.get().cloned().map(|reference|(position,reference,producer.allocation_operation,producer.selections.clone())),_=>None
        }).map(|(position,reference,allocation,selections)|publication_context::prepare_producer_attachment_locked(&state,reference,PublicationAllocation {request,operation:allocation},selections).map(|attachment|(position,attachment))).collect::<Result<Vec<_>>>()?;
        if let Some(admission)=&context {
            for (position,pending) in work.iter().enumerate() {
                if let WorkPlan::DeferredProducer(producer)=&pending.plan {
                    let attachment=publication_context::deferred_preparation_attachment_locked(&state,staged_context.as_ref(),admission,PublicationAllocation {request,operation:producer.allocation_operation})?;
                    publication_attachments.push((position,attachment));
                }
            }
        }
        for (position,pending) in work.iter().enumerate() {
            if let WorkPlan::ProducerGroup(group)=&pending.plan {
                if let Some(attachment)=publication_context::prepare_group_attachment_locked(&state,&pending.after,PublicationAllocation {request,operation:group.allocation_operation})? {publication_attachments.push((position,attachment));}
            }
        }
        for (position,parent) in receipt_owners.iter().enumerate() {
            if publication_attachments.iter().any(|(registered,_)|*registered==position) {continue;}
            if let Some(parent)=parent {
                if !remaining.iter().any(|index|specs[*index].0==*parent) {
                    if let Some(attachment)=publication_context::inherit_retirement_attachment_locked(&state,owner,request,*parent)? {publication_attachments.push((position,attachment));}
                }
            }
        }
        let preparation_batch=if let Some(receipt)=preparation_receipt {
            let native=remaining.iter().enumerate().find_map(|(position,index)|
                (specs[*index].0==receipt).then(||match &work[position].plan {WorkPlan::NativeOperation(native)=>Some(native),_=>None}).flatten())
                .ok_or_else(||DataFlowError::Invalid("preparation receipt must be in original batch".into()))?;
            let parent=if let Some(parent)=native.operation.preparation_parent() {
                let id=operation_job(&state,owner,request,parent)?;
                let job=&state.jobs[&id];
                if job.preparation_admission_closed() {return Err(DataFlowError::Cancelled);}
                let batch=job.preparation_batch.as_ref().filter(|batch|batch.receipt==parent)
                    .ok_or_else(||DataFlowError::Invalid("preparation parent is not an original receipt".into()))?;
                if !Arc::ptr_eq(&batch.scope,native.operation.scope()) || preparation_batch::closed(&state,Binding {owner:owner.id,request},batch) {
                    return Err(DataFlowError::Stale("preparation parent scope closed or changed".into()));
                }
                let mut ancestor=Some(batch.as_ref());
                while let Some(current)=ancestor {
                    let root=operation_job(&state,owner,request,current.receipt)?;
                    if state.jobs[&root].preparation_admission_closed()
                        || !state.jobs[&root].preparation_batch.as_ref().is_some_and(|held|std::ptr::eq(held.as_ref(),current)) {
                        return Err(DataFlowError::Cancelled);
                    }
                    ancestor=current.parent.as_deref();
                }
                Some(batch.clone())
            }else {None};
            Some(Arc::new(preparation_batch::PreparationBatch {
                scope:native.operation.scope().clone(),parent,coordinator_identity:native.operation.preparation_identity(),
                created_context:match &context {Some(PublicationContextAdmission::Create {context,..})=>Some(PublicationContextRef {owner,request,context:*context}),_=>None},receipt,operations:remaining.iter().map(|index|specs[*index].0).collect(),
                cleanup_operations:remaining.iter().enumerate().filter_map(|(position,index)|matches!(&work[position].plan,WorkPlan::Cleanup(_)).then_some(specs[*index].0)).collect(),
                allocations:remaining.iter().enumerate().filter_map(|(position,index)|matches!(&work[position].plan,WorkPlan::Allocation(_)|WorkPlan::PrepareAllocation(_)).then_some(specs[*index].0)).collect()}))
        } else {None};
        let tokens = self.enqueue(&mut state, &mut work, false)?;
        for id in closing_allocations {state.jobs.get_mut(&id).unwrap().allocation_closing=true;}
        let publication_attachments=publication_attachments.into_iter().map(|(position,attachment)|(tokens[position].id,attachment)).collect::<Vec<_>>();
        for (position,binding) in &batch_bindings {binding.job.set(tokens[*position].id).expect("new batch admission");}
        for (position,member) in batch_members {
            state.jobs.get_mut(&member).unwrap().publication_batch=Some(batch_bindings[&position].clone());
        }
        if !state.owners[&owner.id].requests.contains_key(&request) {
            let scope = state.owners.get_mut(&owner.id).unwrap();
            scope.requests.insert(request, Request::default()); scope.unreleased += 1;
            state.requests += 1;
        }
        if !serving.is_empty() {
            Self::commit_serving_admissions_locked(&mut state,owner,request,&serving);
        }
        if let Some(context)=staged_context {context.commit(&mut state);}
        if exclusive_receiver {
            state.owners.get_mut(&owner.id).unwrap().requests.get_mut(&request).unwrap().exclusive_receiver=true;
        }
        let mut publication_parents=publication_parents.into_iter().peekable();
        for (position,(index,token)) in remaining.into_iter().zip(tokens).enumerate() {
            if publication_parents.peek().is_some_and(|(at,_)|*at==position) {
                let (_,parent)=publication_parents.next().unwrap();
                state.jobs.get_mut(&parent).unwrap().pending.as_mut().unwrap().after.push(token.id);
            }
            let closed = state.owners[&owner.id].closed.clone();
            let job = state.jobs.get_mut(&token.id).unwrap();
            job.receipt_owner=receipt_owners[position];
            job.preparation_batch=preparation_batch.clone();
            job.binding = Some(Binding { owner: owner.id, request }); job.owner_closed = Some(closed);
            // Immutable authority stays on this original operation after its
            // running plan moves out or the writer finishes. No resource pin.
            let copy_grant=match job.pending.as_ref().map(|pending|&pending.plan) {
                Some(WorkPlan::Landing(work))=>work.copy_grant(),_=>None};
            let (operation, digest) = specs[index];
            state.owners.get_mut(&owner.id).unwrap().requests.get_mut(&request).unwrap()
                .operations.insert(operation, Entry { job: token.id, digest, copy_grant });
            let record=state.owners.get_mut(&owner.id).unwrap().requests.get_mut(&request).unwrap();
            if let Some(batch)=producer {record.producers.as_mut().unwrap().lanes[batch.token.index()].operations.push(operation);}
            preparation_batch::retain_borrows(&mut state,token.id);
        }
        for (id,attachment) in publication_attachments {publication_context::commit_attachment_locked(&mut state,id,attachment);}
        let reply = reports(&state, owner.id, request, &specs);
        drop(state);
        if let Some(timing)=&mut timing {timing.mark("commit");}
        self.shared.events.notify(); Ok(reply)
    }
    pub(super) fn submit_immediate_tensor_alias(&self,owner:OwnerToken,request:u64,operation:u64,digest:[u8;32],
        pending:Pending,auto_retire:bool,publish:impl FnOnce()->Result<TensorReceipt>)->Result<(Vec<OperationReport>,bool)> {
        let specs=[(operation,digest)];
        let mut state=self.shared.state.lock();
        let remaining=self.check_submission(&state,owner,request,&specs)?;
        if remaining.is_empty() {return Ok((reports(&state,owner.id,request,&specs),false));}
        let mut work=vec![pending];
        let tokens=self.enqueue(&mut state,&mut work,false)?;
        let token_id=tokens[0].id;
        if !state.owners[&owner.id].requests.contains_key(&request) {
            let scope=state.owners.get_mut(&owner.id).unwrap();
            scope.requests.insert(request,Request::default());scope.unreleased+=1;
            state.requests+=1;
        }
        let closed=state.owners[&owner.id].closed.clone();
        let job=state.jobs.get_mut(&token_id).unwrap();
        job.binding=Some(Binding {owner:owner.id,request});
        job.owner_closed=Some(closed);
        state.owners.get_mut(&owner.id).unwrap().requests.get_mut(&request).unwrap()
            .operations.insert(operation,Entry {job:token_id,digest,copy_grant:None});
        state.queue.remove(&token_id);
        let job=state.jobs.get_mut(&token_id).unwrap();
        job.launch();
        let taken=job.pending.take();
        let admit=job.admit_publication();
        state.begin_execution(token_id);
        drop(state);
        let (event,outcome)=if !admit {
            (Event::AbortConfirmed,Some(Outcome::Cancelled))
        } else {
            match publish() {
                Ok(receipt)=>(Event::CommitConfirmed,Some(Outcome::TensorReady(receipt))),
                Err(error)=>(Event::AbortConfirmed,Some(Outcome::from_error(error)))}
        };
        let mut state=self.shared.state.lock();
        state.end_execution(token_id);
        let job=state.jobs.get_mut(&token_id).unwrap();
        job.finish(event,outcome);
        let binding=job.binding;
        let mut retired=Disposals::default();
        if let Some(binding)=binding {retired.extend(reap_request(&mut state,binding));}
        let reply=reports(&state,owner.id,request,&specs);
        let mut did_retire=false;
        if auto_retire && reply.len()==1 && matches!(reply[0].status,TransferStatus::TensorReady {cancel_requested:false,..}) {
            if let Some(binding)=binding {
                if !state.owners[&binding.owner].is_retired(binding.request) {
                    if let Ok((garbage, _))=retire_native_ready(&mut state,binding,vec![operation]) {
                        retired.extend(garbage);
                        did_retire=true;
                    }
                }
            }
        }
        drop(state);
        drop(taken);
        retired.dispose(&self.shared);
        Ok((reply,did_retire))
    }
    pub(crate) fn install_borrowed_peer_allocation(
        &self,
        owner: OwnerToken,
        request: u64,
        operation: u64,
        aligned: bool,
        branches_spec: Vec<(u64, ReplicaKey, usize, Vec<crate::memory::Allocation>)>,
        refs: &Arc<super::super::request_refs::GlobalRequestRefs>,
    ) -> Result<TransferStatus> {
        if !refs.uses_store(&self.shared.store) {
            return Err(DataFlowError::Invalid("borrowed peer allocation store mismatch".into()));
        }
        if operation == 0 || request == 0 || branches_spec.is_empty() {
            return Err(DataFlowError::Invalid("borrowed peer allocation identity".into()));
        }
        let mut summary_key = Vec::with_capacity(branches_spec.len());
        let mut summaries = Vec::with_capacity(branches_spec.len());
        for (branch_id, replica_key, page_bytes, allocs) in &branches_spec {
            let private_slots: Vec<u32> = allocs.iter().map(|alloc| alloc.slot).collect();
            summary_key.push((*branch_id, &replica_key.location.pool, *page_bytes, private_slots.clone()));
            summaries.push(crate::global_param::allocation_group::AllocationSummary {
                branch: *branch_id,
                read_pages: 0,
                pages: private_slots.len(),
                page_bytes: *page_bytes,
                assignment: Some(crate::global_param::allocation_plan::PageSlotAssignment {
                    read_slots: Vec::new(),
                    cow_slot: None,
                    private_slots,
                }),
            });
        }
        let (digest, _) = crate::util::hash_json_bounded(&("peer_session_borrowed_alloc", aligned, &summary_key), 1024 * 1024)?;
        let specs = [(operation, digest)];
        let scope = self.request_scopes(&[(owner, request)])?.remove(0);
        struct BorrowedPeerCleanup {
            scope: Arc<RequestScope>,
        }
        impl request_cleanup::RequestCleanup for BorrowedPeerCleanup {
            fn scope(&self) -> &Arc<RequestScope> {
                &self.scope
            }
            fn identity(&self) -> Result<serde_json::Value> {
                Ok(serde_json::json!("peer_session_borrowed_alloc"))
            }
            fn close(&self) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<()>> + Send + '_>> {
                Box::pin(async { Ok(()) })
            }
        }
        {
            let state = self.shared.state.lock();
            let remaining = self.check_submission(&state, owner, request, &specs)?;
            if remaining.is_empty() {
                let reply = reports(&state, owner.id, request, &specs);
                return Ok(reply.into_iter().next().unwrap().status);
            }
        }
        let installed = refs.install_borrowed_peer_allocation(&scope, operation, aligned, branches_spec)?;
        let outcome = Outcome::Prepared {
            branches: summaries.clone().into(),
        };
        let mut state = self.shared.state.lock();
        let remaining = match self.check_submission(&state, owner, request, &specs) {
            Ok(remaining) => remaining,
            Err(error) => {
                drop(state);
                drop(installed);
                let _ = refs.release_prepared_allocation(&scope, operation);
                let _ = refs.forget_retired_allocation(&scope, operation);
                return Err(error);
            }
        };
        if remaining.is_empty() {
            let reply = reports(&state, owner.id, request, &specs);
            return Ok(reply.into_iter().next().unwrap().status);
        }
        let dummy_pending = Pending {
            plan: WorkPlan::Cleanup(Arc::new(BorrowedPeerCleanup {
                scope: scope.clone(),
            })),
            bytes: 0,
            waiting_for: None,
            after: Vec::new(),
            frontier: Vec::new(),
        };
        let mut work = vec![dummy_pending];
        let tokens = match self.enqueue(&mut state, &mut work, false) {
            Ok(tokens) => tokens,
            Err(error) => {
                drop(state);
                drop(installed);
                let _ = refs.release_prepared_allocation(&scope, operation);
                let _ = refs.forget_retired_allocation(&scope, operation);
                return Err(error);
            }
        };
        let token_id = tokens[0].id;
        if !state.owners[&owner.id].requests.contains_key(&request) {
            let owner_record = state.owners.get_mut(&owner.id).unwrap();
            owner_record.requests.insert(request, Request::default());
            owner_record.unreleased += 1;
            state.requests += 1;
        }
        let closed = state.owners[&owner.id].closed.clone();
        let job = state.jobs.get_mut(&token_id).unwrap();
        job.binding = Some(Binding { owner: owner.id, request });
        job.owner_closed = Some(closed);
        state
            .owners
            .get_mut(&owner.id)
            .unwrap()
            .requests
            .get_mut(&request)
            .unwrap()
            .operations
            .insert(operation, Entry { job: token_id, digest, copy_grant: None });
        state.queue.remove(&token_id);
        let job = state.jobs.get_mut(&token_id).unwrap();
        job.launch();
        let taken = job.pending.take();
        let admit = job.admit_publication();
        if admit {
            job.finish(Event::CommitConfirmed, Some(outcome));
        } else {
            job.finish(Event::AbortConfirmed, Some(Outcome::Cancelled));
        }
        let status = state.jobs[&token_id].status();
        drop(state);
        drop(taken);
        drop(installed);
        if !admit {
            let _ = refs.release_prepared_allocation(&scope, operation);
            let _ = refs.forget_retired_allocation(&scope, operation);
            return Err(DataFlowError::Cancelled);
        }
        Ok(status)
    }
    pub(super) fn reports_for(state:&State,owner:u64,request:u64,specs:&[(u64,[u8;32])])->Vec<OperationReport> {
        reports(state,owner,request,specs)
    }
    pub(super) fn check_submission(&self, state: &State, owner: OwnerToken, request: u64,
        specs: &[(u64, [u8;32])]) -> Result<Vec<usize>> {
        self.check_owner(state, owner)?;
        if state.stopping { return Err(DataFlowError::Stopping); }
        let owner = &state.owners[&owner.id];
        if request == 0 || owner.is_retired(request) || owner.closed() {
            return Err(DataFlowError::Stale("closed owner or retired request".into()));
        }
        let existing = owner.requests.get(&request);

        if existing.is_some_and(|r| r.releasing) { return Err(DataFlowError::Stale("released request".into())); }
        if existing.is_none() && state.requests >= self.shared.limits.max_records {
            return Err(DataFlowError::Exhausted("transfer requests".into()));
        }
        let mut missing = Vec::new();
        for (index, (operation, digest)) in specs.iter().enumerate() {
            if let Some(entry) = existing.and_then(|r| r.operations.get(operation)) {
                if &entry.digest != digest { return Err(DataFlowError::Invalid("operation payload changed".into())); }
            } else {
                if existing.is_some_and(|r|r.abandoned_serving.contains_key(operation)) {
                    return Err(DataFlowError::Stale("abandoned serving operation".into()));
                }
                if existing.and_then(|r|r.retired_operation).is_some_and(|floor|*operation<=floor) {
                    return Err(DataFlowError::Stale("retired operation ID range".into()));
                }
                if existing.is_some_and(|r|r.retired_native.range(..=operation).next_back().is_some_and(|(_,(end,_))|operation<=end)) {
                    return Err(DataFlowError::Stale("retired native operation".into()));
                }
                if existing.is_some_and(|r| r.cancelled) { return Err(DataFlowError::Cancelled); }
                missing.push(index);
            }
        }
        // Charge retired ranges to the same index budget as live operations.
        // Retirement replaces entries; it never needs to retain resource-bearing
        // jobs to satisfy an independent, smaller compaction quota.
        let indexed=existing.map_or(0,|r|r.operations.len()+r.retired_native.len()+r.abandoned_serving.len()
            +r.serving_borrows.keys().filter(|op|!r.operations.contains_key(op)).count());
        let extra=missing.iter().filter(|index|!existing.is_some_and(|r|r.serving_borrows.contains_key(&specs[**index].0))).count();
        if indexed + extra > REQUEST_OPERATION_LIMIT {
            return Err(DataFlowError::Exhausted("request operation limit".into()));
        }
        Ok(missing)
    }
    pub fn poll_request(&self, owner: OwnerToken, request: u64) -> Result<Vec<OperationReport>> {
        self.poll_request_operation(owner, request, None)
    }
    /// A selected operation uses the same authority/retirement checks as a
    /// full observation, without cloning unrelated receipts under the lock.
    /// An absent operation remains an empty report, as when filtering a full poll.
    pub fn poll_request_operation(&self, owner: OwnerToken, request: u64, operation: Option<u64>) -> Result<Vec<OperationReport>> {
        self.poll_request_selected(owner, request, operation.as_ref().map(std::slice::from_ref))
    }
    /// A bounded selection shares the full request's lifecycle checks. Missing
    /// IDs are omitted; duplicate IDs produce one report, in operation order.
    pub fn poll_request_selected(&self, owner: OwnerToken, request: u64, operations: Option<&[u64]>) -> Result<Vec<OperationReport>> {
        self.poll_request_projection(owner,request,operations,false)
    }
    /// Copy-only cancellation/observation must survive original writer closure.
    /// Admission remains fenced by its live writer; this path cannot add IO.
    pub fn authorize_copy_operation(&self,grant:&super::landing::RequestCopyGrant,operation:u64,cancel:bool)->Result<()> {
        let mut state=self.shared.state.lock();self.check_owner(&state,grant.owner)?;
        let entry=state.owners.get(&grant.owner.id).and_then(|owner|owner.requests.get(&grant.request))
            .and_then(|request|request.operations.get(&operation))
            .ok_or_else(||DataFlowError::NotFound("original copy operation".into()))?;
        entry.copy_grant.as_ref().ok_or_else(||DataFlowError::Invalid("operation has no copy-only authority".into()))?.check(grant)?;
        let id=entry.job;
        if cancel {
            let job=state.jobs.get_mut(&id).unwrap();
            if !job.releasable() {job.cancel();}
            drop(state);self.shared.events.notify();
        }
        Ok(())
    }
    pub fn poll_request_projection(&self, owner:OwnerToken, request:u64, operations:Option<&[u64]>, native_completion:bool) -> Result<Vec<OperationReport>> {
        Ok(self.poll_request_projection_inner(owner,request,operations,native_completion,false)?.expect("unconditional projection"))
    }
    // With wait_ready, IDs are already sorted/deduplicated by the owned waiter.
    // Keep lifecycle validation and projection under the same original lock.
    fn poll_request_projection_inner(&self,owner:OwnerToken,request:u64,operations:Option<&[u64]>,native_completion:bool,wait_ready:bool)->Result<Option<Vec<OperationReport>>> {
        if operations.is_some_and(|ids| ids.len() > 256) {
            return Err(DataFlowError::Invalid("operation poll selection bound".into()));
        }
        let state = self.shared.state.lock(); self.check_owner(&state, owner)?;
        let scope = &state.owners[&owner.id];
        if request == 0 || scope.is_retired(request) { return Err(DataFlowError::Stale("retired request".into())); }
        let record = scope.requests.get(&request).ok_or_else(|| if scope.closed() {
            DataFlowError::Stale("closed owner request".into())
        } else { DataFlowError::NotFound("transfer request".into()) })?;
        if record.released { return Err(DataFlowError::Stale("released request".into())); }
        if wait_ready {
            let mut all=true;let mut failed=false;
            for operation in operations.expect("wait selection") {
                let entry=record.operations.get(operation).ok_or_else(||DataFlowError::Stale("missing observed operation".into()))?;
                let progress=state.jobs[&entry.job].observation_progress();
                let error=matches!(progress,Some(Progress::Failed|Progress::Quarantined|Progress::Cancelled));
                all&=error || progress==Some(Progress::Committed);failed|=error;
            }
            if !all && !failed {return Ok(None);}
        }
        let report = |operation, entry: &Entry| OperationReport {
            operation, status: state.jobs[&entry.job].status_projection(native_completion)};
        Ok(Some(match operations {
            Some(ids) if wait_ready=>ids.iter().filter_map(|id|record.operations.get(id).map(|entry|report(*id,entry))).collect(),
            Some([id]) => record.operations.get(id).map(|entry| report(*id, entry)).into_iter().collect(),
            Some(ids) => ids.iter().copied().collect::<BTreeSet<_>>().into_iter()
                .filter_map(|id| record.operations.get(&id).map(|entry| report(id, entry))).collect(),
            None => record.operations.iter().map(|(id, entry)| report(*id, entry)).collect()}))
    }
    /// Observe the authoritative operation ledger without a polling timer or a
    /// blocked worker. This is observation only: dropping it never cancels work.
    /// A failed member returns promptly even if another member is still pending.
    /// Callers must bound concurrent observations at their admission boundary.
    pub async fn wait_request_selected(&self, owner: OwnerToken, request: u64, operations: &[u64]) -> Result<Vec<OperationReport>> {
        self.wait_request_projection(owner,request,operations,false).await
    }
    pub async fn wait_request_projection(&self,owner:OwnerToken,request:u64,operations:&[u64],native_completion:bool)->Result<Vec<OperationReport>> {
        if operations.is_empty() || operations.len() > 256 {
            return Err(DataFlowError::Invalid("operation wait selection bound".into()));
        }
        let operations=operations.iter().copied().collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>();
        let mut signals=Vec::new();
        loop {
            // Register before projecting the ledger: completion/removal between
            // these two steps cannot be lost. No capacity event wakes this wait.
            let mut changed=signals.iter().map(|signal:&Arc<omni_native_runtime::io::Notify>|
                Box::pin(signal.clone().notified_owned())).collect::<Vec<_>>();
            for notification in &mut changed {notification.as_mut().enable();}
            let projection_timer=crate::diagnostics::Timer::wall(request,
                if operations.len()==1 {operations[0]} else {0},"mm.observe.projection");
            let projected=self.poll_request_projection_inner(owner,request,Some(&operations),native_completion,true);
            projection_timer.finish(projected.is_ok());
            if let Some(reports)=projected? {
                // Projection already released the original State mutex. This
                // point proves only ledger observation, not socket delivery.
                if crate::diagnostics::enabled() {
                    for report in &reports {
                        if let Some(point)=crate::diagnostics::Point::capture(
                            crate::diagnostics::Identity {request,operation:report.operation}) {
                            point.record("mm.observe.ready",!matches!(report.status,
                                TransferStatus::Failed {..}|TransferStatus::Cancelled|TransferStatus::Expired));
                        }
                    }
                }
                return Ok(reports);
            }
            if signals.is_empty() {
                let state=self.shared.state.lock();
                let record=state.owners.get(&owner.id).and_then(|scope|scope.requests.get(&request))
                    .ok_or_else(||DataFlowError::Stale("removed observed request".into()))?;
                for operation in operations.iter().copied() {
                    let job=record.operations.get(&operation).and_then(|entry|state.jobs.get(&entry.job))
                        .ok_or_else(||DataFlowError::Stale("removed observed operation".into()))?;
                    signals.push(job.observation_signal());
                }
                // Install notifications, then recheck instead of trusting the
                // earlier projection or retaining the scheduler lock in await.
                continue;
            }
            std::future::poll_fn(|cx| {
                use std::{future::Future,task::Poll};
                for notification in &mut changed {
                    if notification.as_mut().poll(cx).is_ready() {return Poll::Ready(());}
                }
                Poll::Pending
            }).await;
        }
    }

    /// Read the original retirement intervals; cancellation or a completed
    /// operation is insufficient evidence that the complete request drained.
    pub fn request_release_status(&self, owner: OwnerToken, request: u64) -> Result<bool> {
        let state=self.shared.state.lock();
        if owner.epoch!=self.epoch || owner.id==0 || owner.id>=state.next_owner || request==0 {
            return Err(DataFlowError::Stale("request release observation identity".into()));
        }
        if retired_request(&state,owner,request) { return Ok(true); }
        let record=state.owners.get(&owner.id).and_then(|scope|scope.requests.get(&request))
            .ok_or_else(||DataFlowError::NotFound("unadmitted request release observation".into()))?;
        if !record.releasing && !state.owners[&owner.id].closed() {
            return Err(DataFlowError::Invalid("request release has not been submitted".into()));
        }
        Ok(false)
    }
    /// Bounded read-only evidence from the same authoritative retirement ledger.
    /// It neither retries release nor treats logical cancellation as completion.
    pub fn request_release_observation(&self, owner:OwnerToken, request:u64)->Result<Value> {
        if self.request_release_status(owner,request)? {return Ok(json!({"released":true}));}
        let state=self.shared.state.lock();
        if retired_request(&state,owner,request) {return Ok(json!({"released":true}));}
        let record=state.owners.get(&owner.id).and_then(|scope|scope.requests.get(&request))
            .ok_or_else(||DataFlowError::NotFound("release observation request".into()))?;
        let mut pending=Vec::new();let mut pending_count=0;
        for (&operation,entry) in &record.operations {
            let job=&state.jobs[&entry.job];
            if job.releasable() {continue;}
            pending_count+=1;
            if pending.len()<16 {
                pending.push(json!({"operation":operation,"progress":format!("{:?}",job.progress()),
                    "cancelled":job.cancelled(),
                    "kind":job.pending.as_ref().map(|p|p.plan.diagnostic_kind()),
                    "native_ready":job.pending.as_ref().map(|p|p.plan.native_ready()),
                    "error":job.diagnostic_error(),
                    "age_ms":job.created.elapsed().as_millis()}));
            }
        }
        Ok(json!({"released":false,"pending_operations":pending_count,
            "pending_children":record.children.iter().filter(|child|state.owners[&owner.id].requests.contains_key(child)).count(),
            "reclaim_failed":record.reclaim_failed,
            "inflight_disposals":record.inflight_disposals,
            "operations":pending}))
    }
    /// Observe original scope cancellation/release on the scheduler's existing
    /// event revision. Registration borrowers do not create a second liveness loop.
    pub async fn wait_scope_ended(&self,scopes:&[Arc<RequestScope>])->Result<()> {
        if scopes.is_empty() {return Err(DataFlowError::Invalid("empty scope observation".into()));}
        loop {
            let observed=self.shared.events.observe();
            if scopes.iter().any(|scope|scope.check().is_err() || scope.released()) {return Ok(());}
            self.shared.events.wait_changed_async(observed).await;
        }
    }
    pub async fn wait_request_released(&self, owner: OwnerToken, request: u64) -> Result<()> {
        loop {
            let observed=self.shared.events.observe();
            if self.request_release_status(owner,request)? { return Ok(()); }
            self.shared.events.wait_changed_async(observed).await;
        }
    }
    /// Stop capacity waits while retaining the original request's IO and
    /// publication authority. Compute cancellation still owes every physical
    /// fence; only final release/cancel revokes resources. No completed job or
    /// active transfer is cancelled merely because computation has stopped.
    pub fn interrupt_request_capacity_waits(&self,owner:OwnerToken,request:u64)->Result<()> {
        let mut state=self.shared.state.lock();self.check_owner(&state,owner)?;
        if state.owners[&owner.id].is_retired(request) {return Ok(());}
        let record=state.owners[&owner.id].requests.get(&request)
            .ok_or_else(||DataFlowError::NotFound("request is not admitted".into()))?;
        let family=std::iter::once(request).chain(record.children.iter().copied()).collect::<Vec<_>>();
        let mut ids=Vec::new();
        for member in family {
            if let Some(record)=state.owners.get_mut(&owner.id).unwrap().requests.get_mut(&member) {
                record.capacity_waits_closed=true;
                ids.extend(record.operations.values().map(|entry|entry.job));
            }
        }
        ids.retain(|id|state.jobs[id].pending.as_ref().is_some_and(|pending|
            state.jobs[id].capacity_busy_at.is_some() || pending.bytes.saturating_sub(state.jobs[id].reserved_bytes())
                > state.bytes.available(self.shared.limits.max_active_bytes)));
        let pending=cancel_jobs(&mut state,&ids);
        drop(state);pending.dispose(&self.shared);self.shared.events.notify();Ok(())
    }
    pub fn cancel_request(&self, owner: OwnerToken, request: u64) -> Result<()> {
        self.end_request(owner, request, false).map(|_| ())
    }
    /// Release includes cancellation and automatic result reclamation after
    /// drain. False means accepted but still draining/quarantined, not retry IO.
    pub fn release_request(&self, owner: OwnerToken, request: u64) -> Result<bool> {
        self.end_request(owner, request, true)
    }
    pub fn release_request_checked(&self,owner:OwnerToken,request:u64,child:Option<RequestChildRelease>)->Result<bool> {
        self.end_request_checked(owner,request,true,child)
    }
    /// Verify that all global_param publications and producers bound to this
    /// request have reached a confirmed terminal state before final teardown.
    /// Fail-closed on quarantined jobs or incomplete publication contexts.
    pub fn verify_request_global_integrity(&self,owner:OwnerToken,request:u64)->Result<()> {
        let state=self.shared.state.lock();
        self.check_owner(&state,owner)?;
        if request==0 {return Err(DataFlowError::Invalid("zero request sequence".into()));}
        if state.owners[&owner.id].is_retired(request) {return Ok(());}
        let Some(record)=state.owners[&owner.id].requests.get(&request) else {return Ok(());};
        for entry in record.operations.values() {
            let job=&state.jobs[&entry.job];
            if job.progress()==Progress::Quarantined {
                return Err(DataFlowError::Quarantined("request has quarantined global_param operation".into()));
            }
            if record.cancelled {
                continue;
            }
            if job.releasable() {
                continue;
            }
            if job.is_producer()
                || matches!(job.pending.as_ref().map(|p|&p.plan),Some(WorkPlan::Producer(_)))
            {
                return Err(DataFlowError::Busy("request has unretired global_param producer".into()));
            }
        }
        Ok(())
    }
    /// Inspect request integrity under the scheduler lock. Returns `Ok(true)`
    /// when all mandatory producers have settled (best-effort `PreloadSource`
    /// cache warming never blocks or fails request release; downstream roles
    /// re-match and pull on demand if a preload misses), `Ok(false)` when a
    /// sealed/executing `Producer` must be awaited, or `Err(...)` on terminal
    /// quarantine or an unsealed producer.
    fn inspect_request_global_integrity_locked(&self, state: &State, owner: OwnerToken, request: u64) -> Result<bool> {
        self.check_owner(state, owner)?;
        if request == 0 {
            return Err(DataFlowError::Invalid("zero request sequence".into()));
        }
        if state.owners[&owner.id].is_retired(request) {
            return Ok(true);
        }
        let Some(record) = state.owners[&owner.id].requests.get(&request) else {
            return Ok(true);
        };
        for entry in record.operations.values() {
            let job = &state.jobs[&entry.job];
            if job.progress() == Progress::Quarantined {
                return Err(DataFlowError::Quarantined("request has quarantined global_param operation".into()));
            }
            if record.cancelled {
                continue;
            }
            if job.releasable() {
                continue;
            }
            if job.is_producer() {
                match job.pending.as_ref().map(|p| &p.plan) {
                    None => return Ok(false),
                    Some(WorkPlan::Producer(work)) if work.pages.get().is_some() || job.cancelled() => return Ok(false),
                    Some(WorkPlan::Producer(_)) => {
                        return Err(DataFlowError::Busy("request has unretired global_param producer".into()));
                    }
                    _ => {}
                }
            }
        }
        Ok(true)
    }
    /// Diagnostic snapshot for integrity timeout reporting when mandatory
    /// producer publication fails to settle before the release deadline.
    fn integrity_timeout_diagnostic_locked(&self, state: &State, owner: OwnerToken, request: u64) -> String {
        let Some(record) = state.owners.get(&owner.id).and_then(|s| s.requests.get(&request)) else {
            return "request record absent".into();
        };
        let mut details = Vec::new();
        for (&op, entry) in &record.operations {
            let job = &state.jobs[&entry.job];
            if job.releasable() {
                continue;
            }
            if job.is_producer() {
                let status = match job.pending.as_ref().map(|p| &p.plan) {
                    None => "producer_executing",
                    Some(WorkPlan::Producer(work)) if work.pages.get().is_some() => "producer_sealed_pending",
                    Some(WorkPlan::Producer(_)) => "producer_unsealed",
                    Some(_) => "producer_other"};
                details.push(format!("op={op}:{status}"));
            }
            if details.len() >= 8 {
                break;
            }
        }
        format!("global_param producer did not settle before deadline (request={request}, pending=[{}])", details.join(", "))
    }
    pub async fn wait_request_preloads_delivered(&self, owner: OwnerToken, request: u64, timeout: Duration) -> Result<()> {
        let deadline = Instant::now() + timeout;
        loop {
            let observed = self.shared.events.observe();
            let ready = {
                let state = self.shared.state.lock();
                self.inspect_request_global_integrity_locked(&state, owner, request)?
            };
            if ready {
                return Ok(());
            }
            if Instant::now() >= deadline {
                let state = self.shared.state.lock();
                return Err(DataFlowError::Busy(self.integrity_timeout_diagnostic_locked(&state, owner, request)));
            }
            let wake_at = (Instant::now() + Duration::from_millis(10)).min(deadline);
            self.shared.events.wait_until_async(observed, Some(wake_at)).await;
        }
    }
    /// Atomically wait for mandatory request global_param integrity (when enabled)
    /// and submit request release under the same scheduler lock. Best-effort
    /// `PreloadSource` cache warming is cancelled cleanly on release rather than
    /// blocking or failing request completion.
    pub async fn release_request_verified_async(
        &self,
        owner: OwnerToken,
        request: u64,
        child: Option<RequestChildRelease>,
        verify_global_integrity: bool,
        timeout: Duration,
    ) -> Result<bool> {
        if !verify_global_integrity {
            return self.end_request_checked(owner, request, true, child);
        }
        let deadline = Instant::now() + timeout;
        loop {
            let observed = self.shared.events.observe();
            {
                let state = self.shared.state.lock();
                if self.inspect_request_global_integrity_locked(&state, owner, request)? {
                    return self.end_request_checked_locked(state, owner, request, true, child);
                }
            };
            if Instant::now() >= deadline {
                let state = self.shared.state.lock();
                return Err(DataFlowError::Busy(self.integrity_timeout_diagnostic_locked(&state, owner, request)));
            }
            let wake_at = (Instant::now() + Duration::from_millis(10)).min(deadline);
            self.shared.events.wait_until_async(observed, Some(wake_at)).await;
        }
    }
    fn end_request(&self, owner: OwnerToken, request: u64, release: bool) -> Result<bool> {
        self.end_request_checked(owner,request,release,None)
    }
    fn end_request_checked(&self, owner:OwnerToken,request:u64,release:bool,child:Option<RequestChildRelease>)->Result<bool> {
        let state = self.shared.state.lock();
        self.end_request_checked_locked(state, owner, request, release, child)
    }
    fn end_request_checked_locked(&self, mut state: parking_lot::MutexGuard<'_, State>, owner:OwnerToken,request:u64,release:bool,child:Option<RequestChildRelease>)->Result<bool> {
        let mut timing=request_timing::Trace::new(owner.id,request,"end_request");
        if let Some(timing)=&mut timing {timing.mark("lock");}
        self.check_owner(&state, owner)?;
        if request == 0 { return Err(DataFlowError::Invalid("zero request sequence".into())); }
        if state.owners[&owner.id].is_retired(request) { return Ok(true); }
        if let Some(child)=child {
            let record=state.owners[&owner.id].requests.get(&request)
                .ok_or_else(||DataFlowError::Stale("release child was not admitted".into()))?;
            if child.parent==0 || child.operation==0 || record.parent!=Some(child.parent)
                || !record.children.is_empty() || record.operations.keys().any(|id|*id!=child.operation)
                || record.retired_operation.is_some() || !record.retired_native.is_empty()
                || record.serving.is_some() || !record.serving_borrows.is_empty() || !record.abandoned_serving.is_empty()
                || record.producers.is_some() {
                return Err(DataFlowError::Invalid("release requires the dedicated original child and operation".into()));
            }
        }
        if !state.owners[&owner.id].requests.contains_key(&request) {

            if state.owners[&owner.id].closed() { return Err(DataFlowError::Stale("closed owner".into())); }
            if state.requests >= self.shared.limits.max_records { return Err(DataFlowError::Exhausted("transfer requests".into())); }
            state.requests += 1;
            state.owners.get_mut(&owner.id).unwrap().unreleased += 1;
        }
        let mut family = state.owners[&owner.id].requests.get(&request)
            .map(|record|record.children.iter().copied().collect::<Vec<_>>()).unwrap_or_default();
        family.push(request);
        // Snapshot whether each member was already explicitly cancelled BEFORE
        // this call sets `record.cancelled = true`. Normal post-Prefill
        // `release_request` (release == true, prior_cancelled == false) keeps
        // bounded handoff protection alive until Decode exports or TTL expires;
        // explicit `cancel_request` clears handoff protection immediately.
        let cancelled_members: Vec<u64> = family
            .iter()
            .copied()
            .filter(|member| {
                !release
                    || state.owners[&owner.id]
                        .requests
                        .get(member)
                        .is_some_and(|r| r.cancelled)
            })
            .collect();
        let mut ids=Vec::new();
        for &id in &family {
            if state.owners[&owner.id].is_retired(id) {continue;}
            let record=state.owners.get_mut(&owner.id).unwrap().requests.entry(id).or_default();
            record.cancelled=true;
            if let Some(scope)=&record.scope {scope.cancel();}
            ids.extend(record.operations.values().map(|entry|entry.job));
        }
        let cleanup_epochs=family.iter().filter_map(|member|state.owners[&owner.id].requests.get(member).map(|record|(*member,record.reclaim_failure_epoch))).collect::<Vec<_>>();
        let resources=state.owners[&owner.id].resources.clone();
        let pending=cancel_jobs(&mut state,&ids);
        let mut releasing=Disposals::default();
        for member in &family {if state.owners[&owner.id].requests.contains_key(member) {releasing.hold(&mut state,Some(Binding {owner:owner.id,request:*member}));}}
        drop(state);
        for &member in &family {
            self.shared.store.clear_staged_sources_for_request(owner, member);
            if cancelled_members.contains(&member) {
                self.shared.store.discard_request_external_kv(owner, member);
            } else {
                self.shared.store.flush_request_external_kv(owner, member);
            }
        }
        for member in cancelled_members {
            self.shared.store.clear_handoff_protections_for_request(owner, member);
        }
        pending.dispose(&self.shared);
        // Revoke lookup references before admitting retirement. IO guards keep
        // active/unknown transfers safe; failed cleanup cannot report release.
        let mut cleanup_error=None;
        if let Some(resources)=resources {
            for member in &family {
                if let Err(error)=resources.release_request(*member) {
                    if cleanup_error.is_none() {cleanup_error=Some(error);}
                }
            }
        }
        if let Some(error)=cleanup_error {
            {let mut state=self.shared.state.lock();for member in &family {
                if let Some(record)=state.owners.get_mut(&owner.id).and_then(|owner|owner.requests.get_mut(member)) {record.reclaim_failed=true;record.reclaim_failure_epoch=record.reclaim_failure_epoch.checked_add(1).expect("resource release failure epoch");}
            }}
            releasing.dispose(&self.shared);self.shared.events.notify();return Err(error);
        }
        let mut state=self.shared.state.lock();
        for (member,prior_epoch) in &cleanup_epochs {
            if let Some(record)=state.owners.get_mut(&owner.id).and_then(|owner|owner.requests.get_mut(member)) {
                // A successful explicit retry may clear failure only when this
                // is the sole outstanding disposal wave. Concurrent failure
                // cannot be overwritten by an earlier successful release.
                if release && record.inflight_disposals==1 && *prior_epoch==record.reclaim_failure_epoch {record.reclaim_failed=false;}
                record.releasing|=release;
            }
        }
        let mut retired=Disposals::default();
        for &id in &family {retired.extend(reap_request(&mut state,Binding {owner:owner.id,request:id}));}
        drop(state);if let Some(timing)=&mut timing {timing.mark("detach");}
        self.shared.events.batch_notifications(||{retired.dispose(&self.shared);releasing.dispose(&self.shared);});if let Some(timing)=&mut timing {timing.mark("retired_destroy");}
        self.shared.events.notify(); Ok(retired_request(&self.shared.state.lock(),owner,request))
    }
    /// Explicit owner close only. Poll socket EOF is not an owner close event.
    /// Record intent only; jobs observe the same flag before launch, publication
    /// and retirement. A separate bounded drain never waits for an IO worker.
    pub fn close_owner(&self, owner: OwnerToken) -> Result<()> {
        let mut state = self.shared.state.lock();
        if owner.epoch == self.epoch && owner.id > 0 && owner.id < state.next_owner
            && !state.owners.contains_key(&owner.id) { return Ok(()); }
        self.check_owner(&state, owner)?;
        let scope = state.owners.get_mut(&owner.id).unwrap();
        if !scope.closed.swap(true, Ordering::AcqRel) {
            if scope.inflight_disposals==0 && scope.requests.is_empty() && scope.retired_ranges.is_empty() && scope.resources.is_none() { state.owners.remove(&owner.id); }
            else { scope.draining = true; state.closing.push_back(owner.id); }
        }
        // Delegated matches remain original request operations, but their
        // actual consumer is the downstream process. Owner exit revokes only
        // that consumer's operations; active readers retain their own IO pins.
        let ids:Vec<_>=state.jobs.iter().filter(|(_,job)|job.consumer.as_ref().is_some_and(|(consumer,_)|*consumer==owner))
            .map(|(&id,_)|id).collect();
        let observers:Vec<_>=state.jobs.values().filter(|job|job.binding.is_some_and(|binding|binding.owner==owner.id))
            .map(Job::observation_signal).collect();
        let computations:Vec<_>=state.jobs.values().filter_map(|job|match job.pending.as_ref().map(|p|&p.plan) {
            Some(WorkPlan::Computation(work)) if work.worker_closed(owner)=>Some(work.events.clone()),_=>None}).collect();
        let pending=cancel_jobs(&mut state,&ids);
        let mut retired=Disposals::default();
        for id in ids {retired.extend(reap_consumer(&mut state,id));}
        drop(state);pending.dispose(&self.shared);retired.dispose(&self.shared);
        self.shared.store.clear_staged_sources_for_owner(owner);
        self.shared.store.clear_handoff_protections_for_owner(owner);
        self.shared.store.discard_external_kv_for_owner(owner);
        for observer in observers {observer.notify_waiters();}
        for fence in computations {fence.notify();}
        self.shared.events.notify(); self.shared.owner_ready.notify_one(); Ok(())
    }
}

fn reports(state: &State, owner: u64, request: u64, specs: &[(u64,[u8;32])]) -> Vec<OperationReport> {
    let record = &state.owners[&owner].requests[&request];
    specs.iter().map(|(operation, _)| OperationReport {
        operation: *operation, status: state.jobs[&record.operations[operation].job].status()}).collect()
}
pub(super) fn operation_job(state:&State,owner:OwnerToken,request:u64,operation:u64)->Result<u64> {
    state.owners.get(&owner.id).and_then(|o|o.requests.get(&request))
        .and_then(|r|r.operations.get(&operation)).map(|e|e.job)
        .ok_or_else(||DataFlowError::NotFound("request operation".into()))
}
pub(super) fn retired_native_operation(state:&State,owner:OwnerToken,request:u64,operation:u64)->bool {
    state.owners.get(&owner.id).and_then(|owner|owner.requests.get(&request))
        .is_some_and(|record|record.retired_native.range(..=operation).next_back().is_some_and(|(_,(end,_))|operation<=*end))
}
/// Caller must verify the MM epoch before consulting process-local identity.
/// This proves no request work remains or can be admitted, not that an arbitrary
/// request number once existed. For a drained owner the proof covers all IDs.
pub(super) fn retired_request(state:&State,owner:OwnerToken,request:u64)->bool {
    request!=0 && match state.owners.get(&owner.id) {
        // Closed owners may drop each physically drained record before their
        // remaining requests finish. Absence then carries the same fence as
        // eventual owner removal; unknown IO retains its request record.
        Some(scope)=>scope.is_retired(request) || (scope.closed() && !scope.requests.contains_key(&request)),
        // open_owner issues every ID below next_owner exactly once. The only
        // removal paths require a closed owner with no remaining requests;
        // Unknown/Quarantined jobs keep their request and owner present.
        None=>owner.id>0 && owner.id<state.next_owner}
}
pub(super) fn had_foreground_preload_subscription(state:&State,binding:Binding)->bool {
    let is_foreground = |job: &Job| -> bool {
        job.preload.as_ref().is_some_and(|mailbox| {
            let target = mailbox.target();
            target.direction != crate::global_param::transfers::PreloadDirection::Reverse
                && target.placement != crate::global_param::transfers::PreloadPlacement::BelowL1
        })
    };
    let Some(request)=state.owners.get(&binding.owner).and_then(|owner|owner.requests.get(&binding.request)) else {return false};
    if let Some(session)=request.scope.as_ref().and_then(|scope|scope.session_id()) {
        if let Some(ids) = state.preload_sessions.get(session) {
            if ids.iter().any(|id| state.jobs.get(id).is_some_and(is_foreground)) {
                return true;
            }
        }
    }
    request.operations.values().any(|entry| {
        state.jobs.get(&entry.job).is_some_and(is_foreground)
    })
}
pub(super) fn request_has_session(state:&State,binding:Binding)->bool {
    state.owners.get(&binding.owner).and_then(|owner|owner.requests.get(&binding.request)).and_then(|r|r.scope.as_ref()).is_some_and(|s|s.session_id().is_some())
}
pub(super) fn preload_mailboxes(state:&State,binding:Binding)->Vec<Arc<preload_source::Mailbox>> {
    let Some(request)=state.owners.get(&binding.owner).and_then(|owner|owner.requests.get(&binding.request)) else {return vec![]};
    // Graph-call subscriptions and compute-residency publications may have
    // distinct request owners. This is only a session routing index; each job
    // retains its original owner, cancellation and physical completion fence.
    let ids=if let Some(session)=request.scope.as_ref().and_then(|scope|scope.session_id()) {
        state.preload_sessions.get(session).map(|ids|ids.iter().copied().collect::<Vec<_>>()).unwrap_or_default()
    } else {request.operations.values().map(|entry|entry.job).collect()};
    ids.into_iter().filter_map(|id|state.jobs.get(&id).filter(|job|!job.cancelled() && !job.releasable())
        .and_then(|job|job.preload.clone())).collect()
}
pub(super) fn has_pending_downstream_preload(state: &State, binding: Binding) -> bool {
    preload_mailboxes(state, binding)
        .into_iter()
        .any(|mailbox| mailbox.is_downstream() && mailbox.has_undelivered_preload())
}
pub(super) fn capacity_waits_closed(state:&State,binding:Binding)->bool {
    state.owners[&binding.owner].requests[&binding.request].capacity_waits_closed
}

pub(in crate::global_param::transfers) fn is_request_capacity_waits_closed(
    state: &State,
    owner: u64,
    request: u64,
) -> bool {
    state
        .owners
        .get(&owner)
        .and_then(|record| record.requests.get(&request))
        .is_some_and(|req| req.capacity_waits_closed)
}

#[cfg(test)]
#[derive(Default)]
pub(super) struct OwnerDrainStats {
    pub wakes:std::sync::atomic::AtomicUsize,
    pub sweeps:std::sync::atomic::AtomicUsize,
    pub owner_turns:std::sync::atomic::AtomicUsize,
    pub completion_signals:std::sync::atomic::AtomicUsize}

#[cfg(test)]
#[path = "requests_tests.rs"]
mod tests;

/// Called under the original admission lock after replay filtering. Assigned
/// receivers own their request cancellation scope, never another operation's.
fn validate_receiver_scope(state:&State,owner:OwnerToken,request:u64,work:&[Pending])->Result<bool> {
    let original=state.owners.get(&owner.id).and_then(|owner|owner.requests.get(&request));
    let installing=work.iter().any(|pending|matches!(&pending.plan,WorkPlan::Preload(receiver) if matches!(receiver.control.as_ref(),preload_batch::Commands::Batch(..))));
    let existing=original.is_some_and(|request|request.exclusive_receiver);
    if existing || (installing && (work.len()!=1 || original.is_some_and(|request|!request.operations.is_empty() || request.retired_operation.is_some() || !request.retired_native.is_empty()))) {
        return Err(DataFlowError::Invalid("assigned preload receiver requires a dedicated request scope".into()));
    }
    Ok(installing)
}

pub(super) fn publication_operation_jobs(state:&State,owner:OwnerToken,request:u64)->Result<Vec<(u64,u64)>> {
    let record=state.owners.get(&owner.id).and_then(|owner|owner.requests.get(&request))
        .ok_or_else(||DataFlowError::NotFound("publication request".into()))?;
    Ok(record.operations.iter().map(|(operation,entry)|(*operation,entry.job)).collect())
}
