//! Atomically installed prefix readers + COW/private writes in the common
//! request inventory. No second executor, request lifecycle or physical pool.
use super::*;
use crate::global_param::replicas::{PrivateBatch,PrivateCharge};
#[cfg(test)]
use crate::global_param::replicas::AllocationPlan;
use crate::global_param::allocation_plan::{PageAllocationIntent,PageSlotAssignment};
use std::sync::OnceLock;
use crate::global_param::allocation_group::AllocationGroup;
use std::ops::Range;
#[path = "device_write.rs"]
mod device_write;
pub use device_write::RequestDeviceWrite;
#[path = "ranks.rs"]
mod ranks;
pub use ranks::{RankComponent,RankSelection,RequestRankWrites,StagedRankPages,CompletedRequestRanges,CompletedRequestRange,CompletedRangeRead};
#[path = "landing.rs"]
mod landing;
pub use landing::RequestLandingTargets;

/// Internal physical-IO protection shared by source and destination tasks.
/// No slot allocation or wire authority lives here. Unknown completion retains
/// the original resources; only an actual IO fence permits their release.
struct RequestIoRetention {
    allocations:Vec<crate::memory::AllocationRetention>,
    readers:Vec<PreparedReadRef>,
    copy_sources:Vec<Arc<ReplicaLease>>,
    source_leases:Vec<crate::global_param::replicas::SourceLease>,
    exposed:bool,
    safe:bool}
impl RequestIoRetention {
    fn new(allocations:Vec<crate::memory::AllocationRetention>,readers:Vec<PreparedReadRef>)->Self {
        Self {allocations,readers,copy_sources:Vec::new(),source_leases:Vec::new(),exposed:false,safe:true}
    }
    fn validate_read(&self)->Result<()> {
        for reader in &self.readers {reader.validate_read()?;}
        for source in &self.source_leases {source.validate_read()?;}
        Ok(())
    }
    fn arm(&mut self)->Result<()> {
        self.validate_read()?;
        if !self.exposed {
            for allocation in &mut self.allocations {allocation.expose()?;}
            self.exposed=true;
        }
        self.safe=false;Ok(())
    }
    fn fenced(&mut self) {self.safe=true;}
}
impl Drop for RequestIoRetention {
    fn drop(&mut self) {
        if self.safe {for allocation in &mut self.allocations {unsafe {allocation.retire();}}}
        self.allocations.clear();
        if !self.safe {std::mem::forget((std::mem::take(&mut self.readers),std::mem::take(&mut self.copy_sources),std::mem::take(&mut self.source_leases)));}
    }
}

/// A physical allocation borrow, retaining the same original Arc. The last
/// external borrow wakes the existing memory capacity scheduler after dropping
/// its reference; neither a timer nor a second lifetime ledger is involved.
pub struct AllocationBorrow<T> { inner:Option<Arc<AllocationBorrowValue<T>>> }
struct AllocationBorrowValue<T> {value:T,wake:Arc<AllocationBorrowWake>}
struct AllocationBorrowWake { revision:Arc<AtomicU64>,events:Option<Arc<crate::memory::CapacityEvents>> }
impl<T> AllocationBorrow<T> {
    fn new(value:T,wake:Arc<AllocationBorrowWake>)->Self {Self {inner:Some(Arc::new(AllocationBorrowValue {value,wake}))}}
    fn strong_count(&self)->usize {Arc::strong_count(self.inner.as_ref().unwrap())}
    pub(crate) fn ptr_eq(&self,other:&Self)->bool {Arc::ptr_eq(self.inner.as_ref().unwrap(),other.inner.as_ref().unwrap())}
}
impl<T> Clone for AllocationBorrow<T> {fn clone(&self)->Self {Self {inner:self.inner.clone()}}}
impl<T> std::ops::Deref for AllocationBorrow<T> {type Target=T;fn deref(&self)->&T {&self.inner.as_ref().unwrap().value}}
impl<T> Drop for AllocationBorrow<T> {fn drop(&mut self) {
    let inner=self.inner.take().unwrap();let remaining=Arc::downgrade(&inner);
    drop(inner);
    // Checking after decrement handles two concurrent final borrowers. Copy
    // the wake owner only on the last-borrow path, and drop the temporary
    // upgrade before notifying so the woken release cannot observe our pin.
    if remaining.strong_count()==1 {
        if let Some(stored)=remaining.upgrade() {
            let wake=stored.wake.clone();drop(stored);
            wake.revision.fetch_add(1,Ordering::Release);
            if let Some(events)=&wake.events {events.notify();}
        }
    }
}}
pub(super) struct AllocationEntry {
    wake:Arc<AllocationBorrowWake>,
    plan: Arc<AllocationGroup>,
    // Empty only during preparation. Concurrent identical callers get Busy,
    // never wait holding a lock or allocate a duplicate batch at full capacity.
    prepared: OnceLock<crate::global_param::request_refs::AllocationBorrow<PreparedAllocationGroup>>,
    retiring:std::sync::atomic::AtomicBool,
    continuing:std::sync::atomic::AtomicBool}
/// One installed group. Branch order and IDs are exactly the submitted order.
/// Borrowing a branch retains the group's shared physical batch until last use.
pub struct PreparedAllocationGroup {
    scope:Arc<RequestScope>, operation:u64, branches:Vec<(u64,crate::global_param::request_refs::AllocationBorrow<PreparedAllocation>)>,aligned:bool,owner_groups:Vec<Vec<u64>>}
impl PreparedAllocationGroup {
    pub fn branches(&self)->Result<&[(u64,crate::global_param::request_refs::AllocationBorrow<PreparedAllocation>)]> {
        self.scope.check()?;Ok(&self.branches)
    }
    pub(crate) fn is_aligned(&self)->bool { self.aligned }
}
/// Native result for one exact target pool. Keep this handle through every
/// read/write; it is not a GPU fence or a serializable wire capability.
pub struct PreparedAllocation {
    scope:Arc<RequestScope>, target:ReplicaKey, reads:PreparedReadColumn,
    public_reads:OnceLock<Vec<Arc<RequestReplicaLease>>>,
    writes:Arc<PrivateBatch>, range:Range<usize>, intent:Option<PageAllocationIntent>,
    staged_write_ids:Mutex<Vec<Option<u64>>>}
impl PreparedAllocation {
    pub(crate) fn read_count(&self) -> usize { self.reads.len() }
    /// Record newly staged `(logical_pos, page_id)` pairs produced against this
    /// allocation (including incremental chunked-prefill batches where each
    /// chunk stages fewer pages than a macro block) and return the contiguous
    /// logical page-ID prefix known from position 0.
    pub(crate) fn record_staged_write_sequence(&self, writes: &[(u32, u64)]) -> Vec<u64> {
        let read_len = self.reads.len();
        let mut staged = self.staged_write_ids.lock();
        if staged.len() < self.range.len() {
            staged.resize(self.range.len(), None);
        }
        for &(pos, page_id) in writes {
            if let Some(write_idx) = (pos as usize).checked_sub(read_len) {
                if write_idx >= staged.len() {
                    staged.resize(write_idx + 1, None);
                }
                staged[write_idx] = Some(page_id);
            }
        }
        let contiguous_writes = staged.iter().take_while(|slot| slot.is_some()).count();
        let mut seq = Vec::with_capacity(read_len + contiguous_writes);
        for ridx in 0..read_len {
            let Some(id) = self.read_identity(ridx) else {
                return Vec::new();
            };
            seq.push(id.page_id);
        }
        for slot in &staged[..contiguous_writes] {
            if let Some(pid) = *slot {
                seq.push(pid);
            }
        }
        seq
    }
    /// Installation already matched each selected plan identity to this exact
    /// original lease. Borrow its immutable canonical identity without keeping
    /// a second expanded metadata matrix. This is not permission to issue IO.
    pub(crate) fn read_identity(&self,index:usize)->Option<&PageIdentity> {Some(self.reads.lease_at(index)?.identity())}
    /// Only a declared contiguous read-prefix/COW/private intent defines a
    /// sequence coordinate. Arbitrary multi-seam allocations retain no claim.
    pub(crate) fn canonical_read_position(&self,index:usize)->Result<Option<usize>> {
        if index>=self.reads.len() {return Err(DataFlowError::Invalid("read coordinate outside original range".into()));}
        // install_reads preserves AllocationPlan.read_pages order, including
        // repeated physical leases. A selection may reorder these rows but
        // cannot renumber them. Multi-COW plans make no sequence claim.
        Ok(self.intent.as_ref().map(|_|index))
    }
    pub(crate) fn canonical_write_position(&self,index:usize)->Result<Option<usize>> {
        if index>=self.range.len() {return Err(DataFlowError::Invalid("private coordinate outside original range".into()));}
        self.intent.as_ref().map(|_|self.reads.len().checked_add(index)
            .ok_or_else(||DataFlowError::Exhausted("canonical position overflow".into()))).transpose()
    }

    pub fn allocations(&self)->Result<&[super::super::replicas::Allocation]> {Ok(&self.writes.allocations()?[self.range.clone()])}
    pub fn read_leases(&self)->Result<&[Arc<RequestReplicaLease>]> {
        self.scope.check()?;
        let readers=self.reads.materialize(&self.public_reads);
        self.scope.check()?;Ok(readers)
    }
    pub fn target(&self)->Result<&ReplicaKey> {self.scope.check()?;Ok(&self.target)}
    /// Contiguous SGLang/diffusion assignment in this target pool. General COW
    /// fan-out has multiple seams and must use the ordered native allocations.
    pub fn assignment(&self)->Result<PageSlotAssignment> {
        self.scope.check()?;
        let intent=self.intent.as_ref().ok_or_else(||DataFlowError::Invalid("multiple COW seams are not a contiguous assignment".into()))?;
        let cow_pages=usize::from(intent.cow_source_page_id.is_some());
        let writes=self.allocations()?;
        let matched=self.reads.slots()
            .chain(writes[..cow_pages].iter().map(|a|a.slot)).collect();
        intent.bind(matched,writes[cow_pages..].iter().map(|a|a.slot).collect())
    }
    pub(crate) fn matches_aligned_assignment(&self, reference: &PageSlotAssignment) -> bool {
        if self.scope.check().is_err() {return false;}
        let Some(intent) = self.intent.as_ref() else {return false;};
        let cow_pages = usize::from(intent.cow_source_page_id.is_some());
        let Ok(writes) = self.allocations() else {return false;};
        if intent.read_page_ids.len() != reference.read_slots.len()
            || intent.private_pages != reference.private_slots.len()
            || cow_pages != usize::from(reference.cow_slot.is_some())
            || writes.len() != cow_pages + reference.private_slots.len()
            || self.reads.len() != reference.read_slots.len()
        {
            return false;
        }
        if cow_pages == 1 && reference.cow_slot != Some(writes[0].slot) {
            return false;
        }
        self.reads.slots().eq(reference.read_slots.iter().copied())
            && writes[cow_pages..].iter().map(|a| a.slot).eq(reference.private_slots.iter().copied())
    }
}
// Roll back an uninstalled reservation placeholder on errors AND unwinding.
// The physical batch separately owns pins/slots and its completion boundary.
struct Preparing {
    owner:Arc<Mutex<Owner>>, request:u64, operation:u64, entry:Arc<AllocationEntry>}
struct Continuing {entry:Arc<AllocationEntry>,group:crate::global_param::request_refs::AllocationBorrow<PreparedAllocationGroup>}
impl Continuing {
    fn commit(&self) {self.entry.retiring.store(true,Ordering::Release);}
}
impl Drop for Continuing {fn drop(&mut self) {self.entry.continuing.store(false,Ordering::Release);}}
impl Drop for Preparing {
    fn drop(&mut self) {
        if self.entry.prepared.get().is_some() {return;}
        let retired={
            let mut owner=self.owner.lock();
            owner.requests.get_mut(&self.request).and_then(|r| {
                if r.allocations.get(&self.operation).is_some_and(|stored|Arc::ptr_eq(stored,&self.entry)) {
                    r.allocations.remove(&self.operation)
                } else {None}
            })
        };
        drop(retired);
    }
}

impl GlobalRequestRefs {
    /// Read the original request inventory, not caller-supplied owner labels.
    /// Only retained private spans permit holder continuation priority; shared
    /// immutable prefix readers must not serialize otherwise independent users.
    pub(crate) fn holds_allocation_capacity(&self,scope:&Arc<RequestScope>,locations:&[crate::memory::Location])->bool {
        let Ok(owner)=self.owner(scope.owner()) else {return false;};let owner=owner.lock();
        let Some(request)=owner.requests.get(&scope.request()).filter(|request|Arc::ptr_eq(&request.scope,scope)) else {return false;};
        request.allocations.values().filter_map(|entry|entry.prepared.get()).any(|group|group.branches.iter()
                .any(|(_,branch)|locations.contains(&branch.target.location) && branch.writes.owns_range(branch.range.clone())))
    }
    /// Read pins become growth dependencies only after a real arena admission
    /// fails. A cache hit alone must never exclude another satisfiable request.
    pub(crate) fn holds_allocation_read_capacity(&self,scope:&Arc<RequestScope>,locations:&[crate::memory::Location])->bool {
        let Ok(owner)=self.owner(scope.owner()) else {return false;};let owner=owner.lock();
        let Some(request)=owner.requests.get(&scope.request()).filter(|request|Arc::ptr_eq(&request.scope,scope)) else {return false;};
        request.pages.keys().any(|address|locations.contains(&address.replica().location))
            || request.group_locations().any(|location|locations.contains(location))
    }
    pub(crate) fn allocation_read_locations(&self,scope:&Arc<RequestScope>)->Vec<crate::memory::Location> {
        let Ok(owner)=self.owner(scope.owner()) else {return Vec::new();};let owner=owner.lock();
        let Some(request)=owner.requests.get(&scope.request()).filter(|request|Arc::ptr_eq(&request.scope,scope)) else {return Vec::new();};
        request.pages.keys().map(|address|&address.replica().location).chain(request.group_locations()).collect::<std::collections::HashSet<_>>().into_iter().cloned().collect()
    }
    pub(crate) fn uses_store(&self,store:&Arc<ReplicaStore>)->bool {Arc::ptr_eq(&self.store,store)}
    /// Resolve pre-publish physical allocations from this request's active
    /// `PreparedAllocationGroup`s for a forward layer-wise staged preload wave,
    /// register them in `ReplicaStore::staged_sources` (with `AllocationRetention`
    /// pinning each slot without entering `PageDirectory` / `Ready` visibility),
    /// and return their exact `PublishedReplica` descriptors keyed by `PageIdentity`.
    pub(crate) fn export_staged_sources_for_pages(
        &self,
        owner_token: OwnerToken,
        request_id: u64,
        pages: &[PageIdentity],
        device_ordinal: Option<u32>,
    ) -> Result<std::collections::BTreeMap<PageIdentity, Vec<crate::global_param::metadata::redis::PublishedReplica>>> {
        self.export_staged_sources_for_pages_at(owner_token, request_id, pages, device_ordinal, None)
    }
    pub(crate) fn export_staged_sources_for_pages_at(
        &self,
        owner_token: OwnerToken,
        request_id: u64,
        pages: &[PageIdentity],
        device_ordinal: Option<u32>,
        page_offset: Option<usize>,
    ) -> Result<std::collections::BTreeMap<PageIdentity, Vec<crate::global_param::metadata::redis::PublishedReplica>>> {
        Ok(self
            .export_staged_sources_with_indices_at(owner_token, request_id, pages, device_ordinal, page_offset)?
            .0)
    }
    pub(crate) fn export_staged_sources_with_indices_at(
        &self,
        owner_token: OwnerToken,
        request_id: u64,
        pages: &[PageIdentity],
        device_ordinal: Option<u32>,
        page_offset: Option<usize>,
    ) -> Result<(
        std::collections::BTreeMap<PageIdentity, Vec<crate::global_param::metadata::redis::PublishedReplica>>,
        std::collections::BTreeMap<PageIdentity, u32>,
    )> {
        use crate::global_param::metadata::redis::PublishedReplica;
        use std::collections::{BTreeMap, HashMap};
        if pages.is_empty() {
            return Ok((BTreeMap::new(), BTreeMap::new()));
        }
        // Collect active allocation snapshots under the owner lock without
        // doing any transport/retention work while holding the mutex.
        let mut groups: Vec<(Arc<AllocationGroup>, AllocationBorrow<PreparedAllocationGroup>)> = Vec::new();
        {
            let Ok(owner) = self.owner(owner_token) else {
                return Ok((BTreeMap::new(), BTreeMap::new()));
            };
            let owner = owner.lock();
            if owner.closed || owner.parent_closed.load(Ordering::Acquire) {
                return Ok((BTreeMap::new(), BTreeMap::new()));
            }
            let Some(req) = owner.requests.get(&request_id) else {
                return Ok((BTreeMap::new(), BTreeMap::new()));
            };
            if req.scope.check().is_err() {
                return Ok((BTreeMap::new(), BTreeMap::new()));
            }
            for entry in req.allocations.values() {
                if entry.retiring.load(Ordering::Acquire) || entry.continuing.load(Ordering::Acquire) {
                    continue;
                }
                if let Some(prepared) = entry.prepared.get() {
                    groups.push((entry.plan.clone(), prepared.clone()));
                }
            }
        }
        if groups.is_empty() {
            return Ok((BTreeMap::new(), BTreeMap::new()));
        }
        // Index unique page_ids in order per (parameter, revision, schema, component).
        let mut pages_by_comp: HashMap<(&str, &str, &str, &str), Vec<&PageIdentity>, ahash::RandomState> =
            HashMap::with_hasher(ahash::RandomState::new());
        for page in pages {
            pages_by_comp
                .entry((
                    page.parameter.as_ref(),
                    page.revision.as_ref(),
                    page.schema.as_ref(),
                    page.component.as_ref(),
                ))
                .or_default()
                .push(page);
        }
        let mut source_map: BTreeMap<PageIdentity, Vec<PublishedReplica>> = BTreeMap::new();
        let mut resolved_indices: BTreeMap<PageIdentity, u32> = BTreeMap::new();
        let mut staged_registrations = Vec::new();
        for (plan, group) in &groups {
            let Ok(branches) = group.branches() else {
                continue;
            };
            for (plan_branch, (_, prepared_branch)) in plan.branches.iter().zip(branches.iter()) {
                let Some(template) = plan_branch.plan.read_pages.uniform_template()
                    .or_else(|| plan_branch.plan.cow_sources.first().map(|(p, _)| p))
                else {
                    continue;
                };
                let comp_key = (
                    template.parameter.as_ref(),
                    template.revision.as_ref(),
                    template.schema.as_ref(),
                    template.component.as_ref(),
                );
                let Some(wanted_pages) = pages_by_comp.get(&comp_key) else {
                    continue;
                };
                let Ok(target_key) = prepared_branch.target() else {
                    continue;
                };
                if let Some(expected_dev) = device_ordinal {
                    if let crate::memory::StorageMedium::Device { device } = target_key.location.storage {
                        if device != expected_dev {
                            continue;
                        }
                    }
                }
                let Ok(writes) = prepared_branch.allocations() else {
                    continue;
                };
                let read_len = prepared_branch.reads.len();
                // Only contiguous sequence-intent allocations (uniform read prefix
                // + at most one COW seam + scratch writes) define a canonical
                // logical-page sequence coordinate. Verify EVERY prefix read page
                // matches its exact `page_id` before exporting any subsequent
                // private write slot; never guess indices on partial/chunked
                // subsets or non-contiguous COW plans.
                if prepared_branch.intent.is_none() {
                    continue;
                }
                let start_pos = page_offset.unwrap_or(0);
                let stripe = self.store.registered_target_page_stripe(target_key);
                let stripe_stride = stripe.stride as usize;
                let stripe_first = stripe.first as usize;
                // For striped DCP branches, callers may pass either the full global
                // sequence (`wanted_pages` contains all stripes) or only this rank's
                // stripe-local subset. Detect global-sequence mode when `wanted_pages`
                // exceeds local branch capacity or its global stripe slot matches `reads[0]`.
                let local_total = read_len.saturating_add(writes.len());
                let wanted_is_global_for_stripe = !stripe.is_full() && {
                    if read_len > 0 {
                        let first_global_read = stripe_first;
                        if first_global_read >= start_pos {
                            wanted_pages
                                .get(first_global_read - start_pos)
                                .zip(prepared_branch.read_identity(0))
                                .is_some_and(|(w, a)| w.page_id == a.page_id)
                                && (stripe_first > 0 || wanted_pages.len() > local_total)
                        } else {
                            wanted_pages.len() > local_total
                        }
                    } else {
                        wanted_pages.len() > local_total
                    }
                };
                let prefix_overlap_ok = if stripe.is_full() || !wanted_is_global_for_stripe {
                    (start_pos..read_len).all(|logical_pos| {
                        wanted_pages
                            .get(logical_pos - start_pos)
                            .zip(prepared_branch.read_identity(logical_pos))
                            .is_some_and(|(wanted, actual)| wanted.page_id == actual.page_id)
                    })
                } else {
                    (0..read_len).all(|local_pos| {
                        let global_pos = local_pos * stripe_stride + stripe_first;
                        if global_pos < start_pos {
                            return true;
                        }
                        wanted_pages
                            .get(global_pos - start_pos)
                            .zip(prepared_branch.read_identity(local_pos))
                            .is_some_and(|(wanted, actual)| wanted.page_id == actual.page_id)
                    })
                };
                if !prefix_overlap_ok {
                    continue;
                }
                for (rel_pos, page) in wanted_pages.iter().enumerate() {
                    let (local_pos, global_pos) = if stripe.is_full() {
                        let p = start_pos + rel_pos;
                        (p, p)
                    } else if wanted_is_global_for_stripe {
                        let gpos = start_pos + rel_pos;
                        if !stripe.owns(gpos) {
                            continue;
                        }
                        (gpos / stripe_stride, gpos)
                    } else {
                        let lpos = start_pos + rel_pos;
                        (lpos, lpos * stripe_stride + stripe_first)
                    };
                    resolved_indices.entry((*page).clone()).or_insert(global_pos as u32);
                    if local_pos < read_len {
                        // Prefix-hit page already Ready in PageDirectory; emit its exact descriptor.
                        if let Some(read_lease) = prepared_branch.reads.lease_at(local_pos) {
                            if let Ok(desc) = PublishedReplica::from_allocation(read_lease.replica(), read_lease.allocation()) {
                                let entry = source_map.entry((*page).clone()).or_default();
                                if !entry.contains(&desc) {
                                    entry.push(desc);
                                }
                            }
                        }
                        continue;
                    }
                    let write_idx = local_pos - read_len;
                    let Some(alloc) = writes.get(write_idx) else {
                        continue;
                    };
                    let Ok(desc) = PublishedReplica::from_allocation(target_key, alloc) else {
                        continue;
                    };
                    // Retain this write slot physically until staged preload
                    // finishes or TTL expires; never modifies AllocationBorrow
                    // strong_count so release_prepared_allocation stays non-blocking.
                    let Ok(retention) = self.store.retain_copy_allocations(std::slice::from_ref(alloc), &[0]) else {
                        continue;
                    };
                    let entry = source_map.entry((*page).clone()).or_default();
                    if !entry.contains(&desc) {
                        entry.push(desc.clone());
                    }
                    staged_registrations.push(((*page).clone(), target_key.clone(), alloc.clone(), desc, retention));
                }
            }
        }
        if !staged_registrations.is_empty() {
            self.store.register_staged_sources(owner_token, request_id, staged_registrations);
        }
        Ok((source_map, resolved_indices))
    }
    pub(crate) fn allocation_release_ticket(&self,scope:&Arc<RequestScope>,operation:u64)->Result<Option<crate::memory::CapacityTicket>> {
        let owner=self.owner(scope.owner())?;let owner=owner.lock();
        let Some(request)=owner.requests.get(&scope.request()) else {return Ok(None);};
        if !Arc::ptr_eq(&request.scope,scope) {return Err(DataFlowError::Stale("allocation release scope".into()));}
        Ok(request.allocations.get(&operation).map(|entry|crate::memory::CapacityTicket::from_revision(entry.wake.revision.clone())))
    }
    /// Native consumers borrow the reservation installed by the scheduler;

    /// polling a Prepared receipt alone is not a physical capability.
    pub fn borrow_allocation(&self,scope:&Arc<RequestScope>,operation:u64)->Result<crate::global_param::request_refs::AllocationBorrow<PreparedAllocation>> {
        let group=self.borrow_allocation_group(scope,operation)?;
        if group.branches.len()!=1 {return Err(DataFlowError::Invalid("use grouped allocation capability".into()));}
        Ok(group.branches[0].1.clone())
    }
    pub fn borrow_allocation_group(&self,scope:&Arc<RequestScope>,operation:u64)->Result<crate::global_param::request_refs::AllocationBorrow<PreparedAllocationGroup>> {
        let owner=self.owner(scope.owner())?;let owner=owner.lock();Self::active(&owner,scope)?;
        let entry=owner.requests.get(&scope.request()).and_then(|r|r.allocations.get(&operation))
            .ok_or_else(||DataFlowError::NotFound("private reservation".into()))?;
        if entry.retiring.load(Ordering::Acquire) {return Err(DataFlowError::Stale("private reservation retired".into()));}
        if entry.continuing.load(Ordering::Acquire) {return Err(DataFlowError::Busy("private reservation continuation in progress".into()));}
        entry.prepared.get().cloned().ok_or_else(||DataFlowError::Busy("private preparation in progress".into()))
    }
    /// Retire this allocation only, leaving its parent request and replay plan.
    /// A borrowed branch owns its actual producer/read fence. No timeout or
    /// cancellation flag substitutes for releasing that physical capability.
pub fn release_prepared_allocation(&self,scope:&Arc<RequestScope>,operation:u64)->Result<()> {
    self.release_prepared_allocation_inner(scope,operation,false)
}
/// Only the scheduler's physically drained original allocation job may
/// use this: a deferred resolver can fail before installing its entry.
pub(crate) fn release_cancelled_preparation_allocation(&self,scope:&Arc<RequestScope>,operation:u64)->Result<()> {
    self.release_prepared_allocation_inner(scope,operation,true)
}
fn release_prepared_allocation_inner(&self,scope:&Arc<RequestScope>,operation:u64,uninstalled:bool)->Result<()> {
        self.store.clear_staged_sources_for_request(scope.owner(), scope.request());

        let owner=match self.owner(scope.owner()) {Ok(owner)=>owner,Err(DataFlowError::Stale(_)) if scope.check().is_err()=>return Ok(()),Err(error)=>return Err(error)};
        let retired={let mut owner=owner.lock();
            if owner.requests.get(&scope.request()).is_some_and(|r|!Arc::ptr_eq(&r.scope,scope)) {return Err(DataFlowError::Stale("global reference request identity".into()));}
            let Some(entry)=owner.requests.get_mut(&scope.request()).and_then(|r|r.allocations.get_mut(&operation)) else {
                return if uninstalled || scope.check().is_err() {Ok(())} else {Err(DataFlowError::NotFound("private reservation".into()))};
            };
            entry.retiring.store(true,Ordering::Release);
            let entry=Arc::get_mut(entry).ok_or_else(||DataFlowError::Busy("allocation worker still owns reservation".into()))?;
            if let Some(group)=entry.prepared.get() {
                if group.strong_count()!=1 || group.branches.iter().any(|(_,branch)|branch.strong_count()!=1) {
                    return Err(DataFlowError::Busy("allocation native consumers have not drained".into()));
                }
            }
            entry.prepared.take()
        };
        drop(retired);Ok(())
    }
    /// Remove only an already-drained original allocation replay entry. The
    /// scheduler must retain its operation until this succeeds, then install
    /// the original retired-operation interval before accepting another ID.
    pub(crate) fn forget_retired_allocation(&self,scope:&Arc<RequestScope>,operation:u64)->Result<()> {
        let owner=match self.owner(scope.owner()) {Ok(owner)=>owner,Err(DataFlowError::Stale(_)) if scope.check().is_err()=>return Ok(()),Err(error)=>return Err(error)};
        let retired={let mut owner=owner.lock();
            let Some(request)=owner.requests.get_mut(&scope.request()) else {return Ok(());};
            if !Arc::ptr_eq(&request.scope,scope) {return Err(DataFlowError::Stale("global reference request identity".into()));}
            let Some(entry)=request.allocations.get(&operation) else {return Ok(());};
            if !entry.retiring.load(Ordering::Acquire) || entry.prepared.get().is_some() || Arc::strong_count(entry)!=1 {
                return Err(DataFlowError::Busy("allocation replay entry still owns resources".into()));
            }
            request.allocations.remove(&operation)
        };
        drop(retired);Ok(())
    }
    /// Prepare one bounded wave on a configured pool. Successful operation IDs
    /// replay the same capability and require an identical plan. Unadmitted
    /// failures remove their placeholder; the scheduler may retry Capacity.
    /// No RPC worker may loop/wait here for capacity or for Busy preparation.
    /// COW awaits native physical completion; no scheduler worker blocks on IO.
    #[cfg(test)]
    pub(crate) fn prepare_allocation(self:&Arc<Self>, scope:&Arc<RequestScope>, operation:u64,
        plan:AllocationPlan) -> Result<crate::global_param::request_refs::AllocationBorrow<PreparedAllocation>> {
        Ok(self.prepare_allocation_group(scope,operation,plan.into())?.branches[0].1.clone())
    }
    #[cfg(test)]
    pub(crate) fn prepare_allocation_group(self:&Arc<Self>, scope:&Arc<RequestScope>, operation:u64,
        plan:AllocationGroup) -> Result<crate::global_param::request_refs::AllocationBorrow<PreparedAllocationGroup>> {
        omni_native_runtime::task::block_on(self.prepare_allocation_group_from_resources(scope,operation,plan.into()))
    }
    pub(crate) async fn prepare_allocation_group_from_resources(self:&Arc<Self>,scope:&Arc<RequestScope>,operation:u64,
        selection:crate::global_param::session_allocation::AllocationSubmission)->Result<crate::global_param::request_refs::AllocationBorrow<PreparedAllocationGroup>> {
        if omni_native_runtime::task::in_native_execution() {
            return self.prepare_allocation_owned(scope,operation,selection).await;
        }
        let refs=self.clone();let scope=scope.clone();
        // Preparation includes potentially wide CPU metadata phases. Keep them
        // off readiness threads while retaining independently owned physical
        // completion when an observer is dropped during an asynchronous COW.
        omni_native_runtime::task::submit_owned(async move {refs.prepare_allocation_owned(&scope,operation,selection).await})
            .map_err(|_|DataFlowError::Stopping)?.await
            .ok_or_else(||DataFlowError::Quarantined("native allocation preparation completion lost".into()))?
    }
    async fn prepare_allocation_owned(&self, scope:&Arc<RequestScope>, operation:u64,
        selection:crate::global_param::session_allocation::AllocationSubmission) -> Result<crate::global_param::request_refs::AllocationBorrow<PreparedAllocationGroup>> {
        selection.check_resources(scope,&self.store)?;
        let (plan,resources)=selection.parts();
        let trace=std::env::var_os("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS").as_deref()==Some(std::ffi::OsStr::new("1"));
        let started=trace.then(std::time::Instant::now);
        let (count,_)=plan.counts()?;
        let mut owner_groups=Vec::new();
        {
            let mut checked:std::collections::HashSet<crate::memory::Location,ahash::RandomState>=std::collections::HashSet::with_capacity_and_hasher(plan.branches.len(),ahash::RandomState::new());
            let branch_by_location:HashMap<&crate::memory::Location,u64,ahash::RandomState>=plan.branches.iter()
                .map(|b|(&b.plan.target.location,b.branch)).collect();
            for branch in &plan.branches {
                if !checked.insert(branch.plan.target.location.clone()) {continue;}
                let locations=self.store.aligned_locations(&branch.plan.target.location)?;
                if locations.is_empty() {owner_groups.push(vec![branch.branch]);continue;}
                let members=locations.iter().map(|location|branch_by_location.get(location).copied()
                    .ok_or_else(||DataFlowError::Invalid("allocation omits registered slot owner member".into())))
                    .collect::<Result<Vec<_>>>()?;
                plan.check_reuse_members(&members)?;
                owner_groups.push(members);
                checked.extend(locations);
            }
        }
        let count=count.checked_sub(plan.reuse.as_ref().map_or(0,|r|r.branches.iter().map(|b|b.indices.len()).sum()))
            .ok_or_else(||DataFlowError::Invalid("allocation reuse exceeds writes".into()))?;
        if plan.reuse.as_ref().is_some_and(|reuse|reuse.operation==operation) {return Err(DataFlowError::Invalid("allocation cannot reuse itself".into()));}
        if let Some(resources)=&resources {resources.check(scope,&self.store)?;}
        if operation==0 {return Err(DataFlowError::Invalid("zero private operation".into()));}
        let owner=self.owner(scope.owner())?;
        let entry;
        let charge;
        {
            let mut owner=owner.lock();Self::active(&owner,scope)?;
            if let Some(existing)=owner.requests.get(&scope.request()).and_then(|r|r.allocations.get(&operation)) {
                if existing.retiring.load(Ordering::Acquire) {return Err(DataFlowError::Stale("private reservation retired".into()));}
                if existing.continuing.load(Ordering::Acquire) {return Err(DataFlowError::Busy("private reservation continuation in progress".into()));}
                if existing.plan!=plan {
                    return Err(DataFlowError::Invalid("private operation plan changed".into()));
                }
                return existing.prepared.get().cloned().ok_or_else(||DataFlowError::Busy("private preparation in progress".into()));
            }
            self.private_used.try_update(Ordering::AcqRel,Ordering::Acquire,|n|
                n.checked_add(count).filter(|n|*n<=self.read_limit))
                .map_err(|_|DataFlowError::Exhausted("private request page records".into()))?;
            charge=PrivateCharge::new(self.private_used.clone(),self.private_quarantined.clone(),count);
            entry=Arc::new(AllocationEntry {wake:Arc::new(AllocationBorrowWake {revision:Arc::new(AtomicU64::new(0)),events:self.store.capacity_events()}),plan,prepared:OnceLock::new(),retiring:std::sync::atomic::AtomicBool::new(false),continuing:std::sync::atomic::AtomicBool::new(false)});
            owner.requests.entry(scope.request()).or_insert_with(||HeldRequest::new(scope))
                .allocations.insert(operation,entry.clone());
        }
        let _preparing=Preparing {owner:owner.clone(),request:scope.request(),operation,entry:entry.clone()};
        let continuing=if let Some(reuse)=&entry.plan.reuse {
            let owner=owner.lock();Self::active(&owner,scope)?;
            let prior=owner.requests.get(&scope.request()).and_then(|r|r.allocations.get(&reuse.operation))
                .ok_or_else(||DataFlowError::NotFound("allocation predecessor".into()))?;
            if prior.retiring.load(Ordering::Acquire) {return Err(DataFlowError::Stale("allocation predecessor retired".into()));}
            let group=prior.prepared.get().ok_or_else(||DataFlowError::Busy("allocation predecessor preparing".into()))?;
            if group.strong_count()!=1 || group.branches.iter().any(|(_,b)|b.strong_count()!=1)
                || prior.continuing.load(Ordering::Acquire) {
                return Err(DataFlowError::Busy("allocation predecessor consumers have not drained".into()));
            }
            if group.aligned!=entry.plan.aligned
                || group.branches.len()!=entry.plan.branches.len()
                || entry.plan.branches.iter().any(|new|!group.branches.iter().any(|(id,old)|*id==new.branch && old.target==new.plan.target)) {
                return Err(DataFlowError::Invalid("allocation predecessor publication layout".into()));
            }
            for selected in &reuse.branches {
                let old=&group.branches.iter().find(|(id,_)|*id==selected.branch)
                    .ok_or_else(||DataFlowError::Invalid("allocation predecessor branch".into()))?.1;
                let new=&entry.plan.branches.iter().find(|b|b.branch==selected.branch).unwrap().plan;
                if old.target!=new.target || selected.indices.iter().any(|i|*i>=old.range.len()) {
                    return Err(DataFlowError::Invalid("allocation predecessor geometry".into()));
                }
                let indices=selected.indices.iter().map(|i|old.range.start+i).collect::<Vec<_>>();
                old.writes.check_selection(&indices)?;
                let rows=old.allocations()?;
                if selected.indices.iter().any(|i|rows[*i].bytes!=new.page_bytes) {
                    return Err(DataFlowError::Invalid("allocation predecessor page size".into()));
                }
            }
            prior.continuing.store(true,Ordering::Release);
            Some(Continuing {entry:prior.clone(),group:group.clone()})
        } else {None};
        let registered=started.map(|at|at.elapsed());
        let events=self.store.capacity_events().ok_or_else(||DataFlowError::Invalid("allocation requires registered pools".into()))?;
        let sync_started=||trace.then(||(std::time::Instant::now(),crate::util::thread_cpu_ns()));
        let sync_elapsed=|phase:Option<(std::time::Instant,u64)>|phase.map_or((0.,0.),|(at,cpu)|
            (at.elapsed().as_secs_f64()*1000.,(crate::util::thread_cpu_ns()-cpu) as f64/1e6));
        // Same synchronous work/authority as before. These diagnostic windows
        // never cross an await or infer that cached geometry is physical Ready.
        let phase=sync_started();selection.check_footprint(&events)?;let footprint_phase=sync_elapsed(phase);
        // Physical alloc/copy/free and source pin acquisition never hold the
        // owner/registry/scheduler mutex. The local batch owns cleanup on error.
        // Return physical errors directly: Unknown must not be masked by Cancelled.
        // The immutable entry owns every identity and target through preparation.
        // Existing group readers only need borrowed keys; materialize owned
        // PageRefs solely for the canonical acquisition fallback.
        let phase=sync_started();
        let read_count=entry.plan.read_count();
        let map_phase=sync_elapsed(phase);let phase=sync_started();
        let mut projected=self.project_group_plan_columns(&owner,scope,&entry.plan)?;
        if projected.is_none() && resources.is_none() && entry.plan.aligned && read_count>0 {
            if let Some((_,first_ids))=entry.plan.branches.first().and_then(|b|b.plan.read_pages.uniform_parts()) {
                if !first_ids.is_empty() && entry.plan.branches.iter().all(|b|b.plan.read_pages.uniform_parts().is_some_and(|(_,ids)|ids.as_ref()==first_ids.as_ref())) {
                    let templates:Vec<PageRef>=entry.plan.branches.iter().map(|b|{
                        let (t,_)=b.plan.read_pages.uniform_parts().unwrap();
                        (t.clone(),b.plan.target.clone())
                    }).collect();
                    if let Some(prefix)=self.prepare_aligned_prefix_compact(scope,&templates,first_ids,first_ids.len())? {
                        if prefix.len()==first_ids.len() {
                            self.install_aligned_prefix(scope,&prefix)?;
                            projected=self.project_group_plan_columns(&owner,scope,&entry.plan)?;
                        }
                    }
                }
            }
        }
        let projection_phase=sync_elapsed(phase);let phase=sync_started();
        let fallback_items=projected.is_none().then(|| {
            let mut items=Vec::with_capacity(read_count);
            entry.plan.visit_reads::<std::convert::Infallible>(|page,target|{items.push((page.clone(),target.clone()));Ok(())}).unwrap();items
        });
        let reads=fallback_items.as_ref().map(|items|
            self.prepare_reads_from(&owner,scope,items,None,resources.as_ref().map(|s|s.sources()))).transpose()?;
        let fallback_phase=sync_elapsed(phase);
        let reads_ready=started.map(|at|at.elapsed());
        if trace {eprintln!("[detail.mm.allocation.reads] request={} operation={} rows={} projected={} footprint_ms={:.6} footprint_cpu_ms={:.6} map_ms={:.6} map_cpu_ms={:.6} projection_ms={:.6} projection_cpu_ms={:.6} fallback_ms={:.6} fallback_cpu_ms={:.6}",
            scope.request(),operation,read_count,usize::from(projected.is_some()),footprint_phase.0,footprint_phase.1,
            map_phase.0,map_phase.1,projection_phase.0,projection_phase.1,fallback_phase.0,fallback_phase.1);}
        // Prefix readers already own their pins in prepared/request inventory.
        // Copy only actual COW sources into the private allocation's source map.
        // COW sources are few and need an identity lookup. Ordered prefix
        // validation below uses indices, avoiding a quadratic prefix scan.
        let source=|item:&PageRef|projected.as_ref().and_then(|cols| {
            let mut offset = 0usize;
            let pos = entry.plan.read_position(&item.0, &item.1)?;
            for col in cols {
                let len = col.len();
                if pos < offset + len {
                    return col.lease_at(pos - offset);
                }
                offset += len;
            }
            None
        })
            .or_else(||reads.as_ref().and_then(|reads|reads.get(item)))
            .or_else(||resources.as_ref().and_then(|resources|resources.source(item)));
        let mut shared_sources=HashMap::new();
        let mut read_offset=0;
        for (branch_idx, branch) in entry.plan.branches.iter().enumerate() {
            let branch_len = branch.plan.read_pages.len();
            if let Some(cols) = &projected {
                let col = &cols[branch_idx];
                let mut skip_shared_uniform = false;
                if matches!(col, PreparedReadColumn::SharedGroup { .. }) {
                    if let Some(first) = col.lease_at(0) {
                        if first.allocation().bytes != branch.plan.page_bytes {
                            return Err(DataFlowError::Invalid("prefix page size".into()));
                        }
                        if branch_len > 1 {
                            let last = col.lease_at(branch_len - 1).expect("prepared prefix reader");
                            if last.allocation().bytes == branch.plan.page_bytes
                                && first.allocation().location == last.allocation().location {
                                skip_shared_uniform = true;
                            }
                        } else {
                            skip_shared_uniform = true;
                        }
                    }
                }
                if !skip_shared_uniform {
                    for local_idx in 0..branch_len {
                        let reader = col.lease_at(local_idx).expect("prepared prefix reader");
                        if reader.allocation().bytes != branch.plan.page_bytes {
                            return Err(DataFlowError::Invalid("prefix page size".into()));
                        }
                    }
                }
            } else if let Some(reads) = &reads {
                for index in read_offset..read_offset+branch_len {
                    let reader = reads.reader_at(index).expect("prepared prefix reader");
                    if reader.allocation().bytes != branch.plan.page_bytes {
                        return Err(DataFlowError::Invalid("prefix page size".into()));
                    }
                }
            }
            read_offset+=branch_len;
            for item in &branch.plan.cow_sources {
                if let Some(lease)=source(item) {shared_sources.entry(item.clone()).or_insert_with(||lease.clone());}
            }
        }
        let delta=if let Some(reuse)=&entry.plan.reuse {
            let mut delta=(*entry.plan).clone();delta.reuse=None;
            for selected in &reuse.branches {
                delta.branches.iter_mut().find(|b|b.branch==selected.branch).unwrap().plan.scratch_pages-=selected.indices.len();
            }
            std::borrow::Cow::Owned(delta)
        } else {std::borrow::Cow::Borrowed(&*entry.plan)};
        let fresh=Arc::new(if continuing.is_some() {self.store.prepare_private_delta(scope.clone(),&delta,charge,shared_sources).await?}
            else {self.store.prepare_private_group(scope.clone(),&delta,charge,shared_sources).await?});
        let writes=if let Some(continuing)=&continuing {
            let mut parts=Vec::new();let mut offset=0;
            for branch in &delta.branches {
                let cows=branch.plan.cow_sources.len();let count=cows+branch.plan.scratch_pages;
                if cows>0 {parts.push((fresh.clone(),(offset..offset+cows).collect()));}
                if let Some(selected)=entry.plan.reuse.as_ref().unwrap().branches.iter().find(|b|b.branch==branch.branch) {
                    let old=&continuing.group.branches.iter().find(|(id,_)|*id==branch.branch).unwrap().1;
                    parts.push((old.writes.clone(),selected.indices.iter().map(|i|old.range.start+i).collect()));
                }
                if count>cows {parts.push((fresh.clone(),(offset+cows..offset+count).collect()));}
                offset+=count;
            }
            Arc::new(PrivateBatch::join(scope.clone(),parts)?)
        } else {fresh};
        let writes_ready=started.map(|at|at.elapsed());
        let mut reads=reads.map(PreparedReads::into_install);
        let mut owner=owner.lock();Self::active(&owner,scope)?;
        if continuing.as_ref().is_some_and(|prior|prior.entry.retiring.load(Ordering::Acquire)) {
            return Err(DataFlowError::Stale("allocation predecessor closed during continuation".into()));
        }
        let held_columns: Vec<PreparedReadColumn> = match projected {
            Some(cols) => cols,
            None => {
                let installed: Vec<PreparedReadRef> = self.install_reads(&mut owner,scope,reads.as_mut().unwrap())?
                    .into_iter().map(PreparedReadRef::Direct).collect();
                assert_eq!(installed.len(), read_count, "installed read coverage must preserve caller order");
                let mut iter = installed.into_iter();
                entry.plan.branches.iter().map(|branch| {
                    PreparedReadColumn::Rows(iter.by_ref().take(branch.plan.read_pages.len()).collect())
                }).collect()
            }
        };
        assert_eq!(held_columns.len(), entry.plan.branches.len(), "installed read column count must match branches");
        let mut write_offset=0;
        let branches=entry.plan.branches.iter().zip(held_columns).map(|(branch, branch_reads)| {
            let plan=&branch.plan;let count=plan.cow_sources.len()+plan.scratch_pages;
            let intent=(plan.cow_sources.len()<=1).then(||PageAllocationIntent {
                read_page_ids:plan.read_pages.page_ids().collect(),
                cow_source_page_id:plan.cow_sources.first().map(|(p,_)|p.page_id),private_pages:plan.scratch_pages,
                cow_valid_bytes:plan.cow_copy_bytes.first().copied().flatten()});
            let result=AllocationBorrow::new(PreparedAllocation {scope:scope.clone(),target:plan.target.clone(),
                reads:branch_reads,public_reads:OnceLock::new(),writes:writes.clone(),
                range:write_offset..write_offset+count,intent,
                staged_write_ids:Mutex::new(Vec::new())},entry.wake.clone());
            write_offset+=count;(branch.branch,result)
        }).collect();
        let batch=AllocationBorrow::new(PreparedAllocationGroup {scope:scope.clone(),operation,branches,aligned:entry.plan.aligned,
            owner_groups},entry.wake.clone());
        // Cancellation cleanup cannot remove the entry under the owner lock.
        assert!(entry.prepared.set(batch.clone()).is_ok());
        if let Some(continuing)=&continuing {continuing.commit();}
        drop(owner);drop(reads);
        if let (Some(started),Some(registered),Some(reads_ready),Some(writes_ready))=(started,registered,reads_ready,writes_ready) {
            eprintln!("[ttft.v2.kv.allocation.phases] request={} branches={} register_ms={:.3} reads_ms={:.3} reserve_ms={:.3} commit_ms={:.3}",
                scope.request(),batch.branches.len(),registered.as_secs_f64()*1000.0,
                (reads_ready-registered).as_secs_f64()*1000.0,(writes_ready-reads_ready).as_secs_f64()*1000.0,
                (started.elapsed()-writes_ready).as_secs_f64()*1000.0);
        }
        Ok(batch)
    }
    pub(crate) fn install_borrowed_peer_allocation(
        &self,
        scope: &Arc<RequestScope>,
        operation: u64,
        aligned: bool,
        branches_spec: Vec<(u64, ReplicaKey, usize, Vec<crate::memory::Allocation>)>,
    ) -> Result<AllocationBorrow<PreparedAllocationGroup>> {
        use crate::global_param::allocation_group::{AllocationBranch, AllocationGroup};
        use crate::global_param::allocation_plan::{AllocationPlan, ReadPages};
        if operation == 0 || branches_spec.is_empty() {
            return Err(DataFlowError::Invalid("borrowed peer allocation identity".into()));
        }
        let mut plan_branches = Vec::with_capacity(branches_spec.len());
        let mut flat_allocations = Vec::new();
        let mut branch_ranges = Vec::with_capacity(branches_spec.len());
        let mut owner_groups = Vec::new();
        for (branch_id, target, page_bytes, allocs) in &branches_spec {
            let count = allocs.len();
            if count == 0 {
                return Err(DataFlowError::Invalid("borrowed peer allocation requires nonempty slots".into()));
            }
            let start = flat_allocations.len();
            flat_allocations.extend(allocs.iter().cloned());
            branch_ranges.push((
                *branch_id,
                target.clone(),
                start..start + count,
                count,
            ));
            plan_branches.push(AllocationBranch {
                branch: *branch_id,
                plan: AllocationPlan {
                    target: target.clone(),
                    page_bytes: *page_bytes,
                    read_pages: ReadPages::default(),
                    cow_sources: Vec::new(),
                    scratch_pages: count,
                    cow_copy_bytes: Vec::new(),
                },
            });
        }
        if aligned {
            let mut checked = std::collections::HashSet::with_capacity_and_hasher(
                plan_branches.len(),
                ahash::RandomState::new(),
            );
            let branch_by_location: HashMap<&crate::memory::Location, u64, ahash::RandomState> =
                plan_branches
                    .iter()
                    .map(|branch| (&branch.plan.target.location, branch.branch))
                    .collect();
            for branch in &plan_branches {
                if !checked.insert(branch.plan.target.location.clone()) {
                    continue;
                }
                let locations = self.store.aligned_locations(&branch.plan.target.location)?;
                if locations.is_empty() {
                    owner_groups.push(vec![branch.branch]);
                    continue;
                }
                let members = locations
                    .iter()
                    .map(|location| {
                        branch_by_location.get(location).copied().ok_or_else(|| {
                            DataFlowError::Invalid("borrowed allocation omits registered slot owner member".into())
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                owner_groups.push(members);
                checked.extend(locations);
            }
        }
        let plan = Arc::new(AllocationGroup {
            branches: plan_branches,
            aligned,
            persistent_workspace: false,
            reuse: None,
        });
        let writes = Arc::new(PrivateBatch::borrowed_external(
            scope.clone(),
            &self.store,
            flat_allocations,
        ));
        let owner = self.owner(scope.owner())?;
        let mut owner_guard = owner.lock();
        Self::active(&owner_guard, scope)?;
        if let Some(existing) = owner_guard
            .requests
            .get(&scope.request())
            .and_then(|req| req.allocations.get(&operation))
        {
            if existing.retiring.load(Ordering::Acquire) {
                return Err(DataFlowError::Stale("borrowed peer reservation retired".into()));
            }
            return existing
                .prepared
                .get()
                .cloned()
                .ok_or_else(|| DataFlowError::Busy("borrowed peer reservation preparing".into()));
        }
        let wake = Arc::new(AllocationBorrowWake {
            revision: Arc::new(AtomicU64::new(0)),
            events: self.store.capacity_events(),
        });
        let entry = Arc::new(AllocationEntry {
            wake: wake.clone(),
            plan,
            prepared: OnceLock::new(),
            retiring: std::sync::atomic::AtomicBool::new(false),
            continuing: std::sync::atomic::AtomicBool::new(false),
        });
        let branches = branch_ranges
            .into_iter()
            .map(|(branch_id, target, range, count)| {
                let intent = Some(PageAllocationIntent {
                    read_page_ids: Vec::new(),
                    cow_source_page_id: None,
                    private_pages: count,
                    cow_valid_bytes: None,
                });
                let prepared = AllocationBorrow::new(
                    PreparedAllocation {
                        scope: scope.clone(),
                        target,
                        reads: PreparedReadColumn::Rows(Vec::new()),
                        public_reads: OnceLock::new(),
                        writes: writes.clone(),
                        range,
                        intent,
                        staged_write_ids: Mutex::new(Vec::new()),
                    },
                    wake.clone(),
                );
                (branch_id, prepared)
            })
            .collect();
        let group = AllocationBorrow::new(
            PreparedAllocationGroup {
                scope: scope.clone(),
                operation,
                branches,
                aligned,
                owner_groups,
            },
            wake,
        );
        assert!(entry.prepared.set(group.clone()).is_ok());
        owner_guard
            .requests
            .entry(scope.request())
            .or_insert_with(|| HeldRequest::new(scope))
            .allocations
            .insert(operation, entry);
        Ok(group)
    }
    /// Includes in-flight preparation and handles retained beyond cancellation;
    /// this is record accounting, NOT an additional physical capacity allocator.
    pub fn private_reserved_pages(&self)->usize {self.private_used.load(Ordering::Acquire)}
    pub fn private_quarantined_pages(&self)->usize {self.private_quarantined.load(Ordering::Acquire)}
}

#[cfg(test)]
#[path="private_tests.rs"]
mod tests;

#[cfg(test)]
#[path="compact_fallback_tests.rs"]
mod compact_fallback_tests;

#[cfg(test)]
mod allocation_borrow_wake_tests {
    use super::*;
    #[test]
    fn original_borrow_ticket_waits_for_last_clone_and_actual_retention() {
        let wake=Arc::new(AllocationBorrowWake {revision:Arc::new(AtomicU64::new(0)),events:None});
        let stored=AllocationBorrow::new(7,wake.clone());
        let physical=stored.clone();let copy=physical.clone();
        let ticket=crate::memory::CapacityTicket::from_revision(wake.revision.clone());
        drop(copy);assert!(ticket.unchanged());
        assert_eq!(*physical,7);drop(physical);assert!(!ticket.unchanged());
    }
    #[test]
    fn simultaneous_last_borrow_drops_cannot_lose_wake() {
        for _ in 0..64 {
            let wake=Arc::new(AllocationBorrowWake {revision:Arc::new(AtomicU64::new(0)),events:None});
            let stored=AllocationBorrow::new(7,wake.clone());
            let left=stored.clone();let right=stored.clone();
            let ticket=crate::memory::CapacityTicket::from_revision(wake.revision.clone());
            std::thread::scope(|scope| {scope.spawn(move ||drop(left));scope.spawn(move ||drop(right));});
            assert!(!ticket.unchanged());assert_eq!(stored.strong_count(),1);
        }
    }    #[test]
    #[ignore="manual local borrow/return cost comparison; not model CI"]
    fn allocation_borrow_clone_drop_cost() {
        use std::{hint::black_box,time::Instant};
        for width in [1,16,256] {
            let wake=Arc::new(AllocationBorrowWake {revision:Arc::new(AtomicU64::new(0)),events:None});
            let guarded=AllocationBorrow::new(7u64,wake);
            let plain=Arc::new(7u64);let iterations=100_000/width;
            let start=Instant::now();
            for _ in 0..iterations {let refs=(0..width).map(|_|plain.clone()).collect::<Vec<_>>();black_box(&refs);drop(refs);}
            let plain_ns=start.elapsed().as_nanos();
            let start=Instant::now();
            for _ in 0..iterations {let refs=(0..width).map(|_|guarded.clone()).collect::<Vec<_>>();black_box(&refs);drop(refs);}
            let guarded_ns=start.elapsed().as_nanos();
            eprintln!("allocation_borrow width={width} iterations={iterations} plain_ns={plain_ns} guarded_ns={guarded_ns}");
        }
    }

}
