use super::types::*;
use crate::global_param::metadata::ReplicaMetadata;
use crate::{transport::Transport, types::{DataFlowError, Result}};
use parking_lot::Mutex;
use std::{collections::{HashMap,BTreeMap}, hash::{Hash, Hasher}, sync::Arc};

#[path = "batch.rs"]
mod batch;
#[path = "private.rs"]
mod private;
#[path = "adoption.rs"]
mod adoption;
#[cfg(test)]
#[path="retirement_tests.rs"]
mod retirement_tests;
#[cfg(test)]
#[path="ready_demand_tests.rs"]
mod ready_demand_tests;
#[path="retirement.rs"]
mod retirement;
#[path="slot_copy.rs"]
mod slot_copy;
#[path="layout.rs"]
mod layout;
pub use layout::ReshardRequest;
pub(super) fn layout_limits()->crate::core::layout::LayoutLimits {layout::limits()}
#[path="incoming.rs"]
mod incoming;
#[path = "macro_ops.rs"]
mod macro_ops;
#[path = "export_source.rs"]
mod export_source;
#[path="external_kv.rs"]
mod external_kv;
#[path="session_protection.rs"]
mod session_protection;
#[path="column_read.rs"]
mod column_read;
pub(crate) use column_read::ColdTemplateResolution;
#[path="staging.rs"]mod staging;

/// Outcome of retiring an offloaded source page under tiering (`retire_source = true`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum OffloadRetirement {
    Retired,
    DeferredPartialMacro,
    Failed(String),
}
#[path="reclaim.rs"]mod reclaim;
#[path="macro_page.rs"]pub mod macro_page;
#[path="pool_observation.rs"]mod pool_observation;
#[path="release.rs"]mod release;
pub(crate) use staging::StagingBuffers;
pub(crate) use incoming::{IncomingReplicas, SourceLease, StagedIncomingReservation, StagedReservationSlot, staged_stream_ttl};
pub(crate) use session_protection::{SessionPageProtection, handoff_protection_ttl};
pub(crate) use private::PrivateBatch;
pub use crate::global_param::allocation_plan::AllocationPlan;
pub(crate) use private::PrivateCharge;

/// Redis `maxmemory-policy=noeviction` rejects write commands / Lua `EVALSHA`
/// with OOM before mutating keys (or `strict.lua` rolls back any partial OOM
/// mutation atomically and replies with `OOM_ROLLED_BACK:`).
pub(crate) fn is_definite_pre_execution_oom(error: &DataFlowError) -> bool {
    matches!(
        error,
        DataFlowError::Metadata(message)
            if message.contains("command not allowed when used memory > 'maxmemory'")
                || message.contains("OOM command not allowed")
                || message.contains("OOM: command not allowed")
                || message.contains("OOM_ROLLED_BACK:")
    )
}

struct AlignedColumnMember {
    pub(super) page: PageHandle,
    pub(super) key: Arc<ReplicaKey>,
    pub(super) allocation: Arc<Allocation>,
    pub(super) heat: Arc<reclaim::DemandHeat>,
}

struct AlignedColumnView {
    pub(super) members: Vec<AlignedColumnMember>,
    pub(super) group_gate: Arc<crate::core::memory::AlignedSlotGate>,
    pub(super) anchor_allocation: Arc<Allocation>,
}

struct ColumnGateGuard {
    pub(super) group_gate: Arc<crate::core::memory::AlignedSlotGate>,
    pub(super) anchor_page: PageHandle,
    pub(super) anchor_key: Arc<ReplicaKey>,
    pub(super) anchor_allocation: Arc<Allocation>,
    pub(super) locations: Vec<Location>,
    pub(super) transport: Arc<dyn Transport>,
}

impl Drop for ColumnGateGuard {
    fn drop(&mut self) {
        let mut page = self.anchor_page.state.lock();
        self.group_gate.release();
        let content = self.anchor_allocation.content();
        let unprotected = self.anchor_page.protection_count.load(std::sync::atomic::Ordering::Acquire) == 0;
        let mut became_idle = false;
        let mut reclaimable = false;
        let scan_notify = if let Some(entry) = page.replicas.get_mut(&self.anchor_key) {
            if entry.owns(content) {
                entry._scan_membership.heat.flush_into(&mut entry.touched, &mut entry._scan_membership.frequency);
            }
            let owns_ready = entry.owns(content)
                && entry.readers() == 0
                && entry.phase() == ReplicaPhase::Ready
                && entry.publication_owner.is_none();
            if owns_ready {
                became_idle = true;
                reclaimable = unprotected;
                Some((entry._scan_membership.changes.clone(), entry._scan_membership.slot.get()))
            } else { None }
        } else { None };
        drop(page);
        if became_idle {
            if let Some((changes, Some(slot))) = scan_notify { changes.notify(slot); }
        }
        if reclaimable {
            if let Some(events) = self.transport.capacity_events() {
                events.reclaimable(&self.locations);
            }
        }
    }
}

struct Entry {
    _scan_membership: ReplicaIndexMembership,
    publication_owner:Option<Arc<adoption::PublicationOwner>>,
    touched:std::time::Instant,
    // Immutable descriptor shared by all readers; physical ownership stays in
    // phase/references and transport IO fences, never the Arc strong count.
    allocation: Option<Arc<Allocation>>,
    /// Cached immutable aligned-column view anchored on layer 0 so subsequent
    /// aligned column reads take 1 anchor lock + 1 `AlignedSlotGate` CAS instead
    /// of `L` per-layer mutexes and `L` per-layer CAS operations.
    column_view: Option<Arc<AlignedColumnView>>,
    pending_failed:bool,
    metadata_published:bool,
    /// Lazily allocated session-lease table so cached cold pages pay only
    /// 8 bytes inline instead of a 48-byte empty `HashMap`.
    sessions: Option<Box<HashMap<Arc<String>,std::sync::Weak<ReplicaLease>>>>,
    // A pending/uncertain copy owns a reference on this source replica.
    source: Option<Arc<crate::core::memory::SlotContent>>}

impl Entry {
    #[inline]
    fn session_get(&self, session: &Arc<String>) -> Option<&std::sync::Weak<ReplicaLease>> {
        self.sessions.as_deref().and_then(|map| map.get(session))
    }
    #[inline]
    fn session_insert(&mut self, session: Arc<String>, lease: std::sync::Weak<ReplicaLease>) {
        self.sessions.get_or_insert_with(|| Box::new(HashMap::new())).insert(session, lease);
    }
    #[inline]
    fn session_remove_if_ptr(&mut self, session: &Arc<String>, identity: *const ReplicaLease) {
        if let Some(map) = self.sessions.as_deref_mut() {
            if map.get(session).is_some_and(|lease| lease.as_ptr() == identity) {
                map.remove(session);
            }
            if map.is_empty() {
                self.sessions = None;
            }
        }
    }
    fn phase(&self)->ReplicaPhase {
        self.allocation.as_ref().map_or(if self.pending_failed {ReplicaPhase::Quarantined}else{ReplicaPhase::Allocating},|allocation|allocation.content().phase())
    }
    fn set_phase(&mut self,phase:ReplicaPhase) {
        if let Some(allocation)=&self.allocation {allocation.content().set_phase(phase);}
        else {
            assert!(matches!(phase,ReplicaPhase::Allocating|ReplicaPhase::Quarantined),"unallocated claim phase");
            self.pending_failed=phase==ReplicaPhase::Quarantined;
        }
    }
    fn set_publication_owner(&mut self,owner:Option<Arc<adoption::PublicationOwner>>) {
        if let Some(allocation)=&self.allocation {allocation.content().set_publication_owned(owner.is_some());}
        self.publication_owner=owner;
    }
    fn references(&self)->&Arc<crate::core::memory::SlotContent> {
        self.allocation.as_ref().expect("content references require original slot").content()
    }
    fn owns(&self,content:&Arc<crate::core::memory::SlotContent>)->bool {self.allocation.as_ref().is_some_and(|allocation|Arc::ptr_eq(allocation.content(),content))}
    fn readers(&self)->u32 {self.allocation.as_ref().map_or(0,|allocation|allocation.content().count())}
    /// Publication exposes immutable content. All receive/copy/adoption paths
    /// close write admission on the original slot before making it readable.
    /// Private adoption may already have transferred that same slot record.
    fn mark_ready(&mut self) {
        let allocation=self.allocation.as_ref().expect("Ready replica has original allocation");
        if allocation.writable() {allocation.handoff();}
        self.set_phase(ReplicaPhase::Ready);
    }
    fn public_allocation(&self)->Option<&Allocation> {
        (self.phase()==ReplicaPhase::Ready && self.publication_owner.is_none()).then_some(self.allocation.as_deref()).flatten()
    }
    fn record_access(&mut self) {
        self.record_access_at(std::time::Instant::now());
    }
    fn record_access_at(&mut self,now:std::time::Instant) {
        self.touched=now;
        self._scan_membership.frequency.access(&self._scan_membership.changes);
    }

    // Caller owns the original completed IO proof. Keep an existing source
    // reference until target revocation confirms, so an ambiguous target cannot
    // make last-copy eviction discard the only successfully published source.
    fn fail_completed_publication(&mut self,owner:Arc<adoption::PublicationOwner>) {
        self.set_phase(ReplicaPhase::Quarantined);self.set_publication_owner(Some(owner));
    }
}

#[derive(Default)]
// Each armed, non-Clone protection owns one original PageHandle. Names and
// request inventories remain in metadata::hosts; canonical reclamation needs
// only the exact number of these independently owned guards.
struct Page { replicas: InlineMap<Arc<ReplicaKey>, Entry> }
// Every mutable canonical access invalidates subscribed candidate views. This
// wraps the existing Page lock; it is not another lifecycle authority.
pub(super) struct PageCell {identity:PageIdentity,state:Mutex<Page>,authority:Arc<()>,
    protection_count:std::sync::atomic::AtomicU32,
    has_removing:std::sync::atomic::AtomicBool,
    events:Option<Arc<crate::memory::CapacityEvents>>,
    // Lazily allocated notification clock so uncontended cached pages avoid a
    // separate per-page heap `Arc<AtomicU64>` allocation and atomic RMW.
    revision:std::sync::OnceLock<Arc<std::sync::atomic::AtomicU64>>}
impl PageCell {
    #[inline]
    pub(super) fn bump_revision(&self) {
        if let Some(rev) = self.revision.get() {
            rev.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    }
    #[inline]
    pub(super) fn revision_arc(&self) -> Arc<std::sync::atomic::AtomicU64> {
        self.revision
            .get_or_init(|| Arc::new(std::sync::atomic::AtomicU64::new(0)))
            .clone()
    }
}

type PageHandle = Arc<PageCell>;
/// Opaque canonical page handle borrowed from a live lease. Grants no IO or
/// reader pin; `ReplicaStore` still checks store authority and page phase.
#[derive(Clone)]
pub struct ResolvedPageHandle(PageHandle);
/// In-process canonical page locator. This is neither a physical read grant nor
/// a wire identity; retaining it prevents directory ABA, not allocation reuse.
#[derive(Clone)]
pub(crate) struct ReplicaAddress {page:PageHandle,key:Arc<ReplicaKey>,key_hash:u64}
impl PartialEq for ReplicaAddress {
    fn eq(&self,other:&Self)->bool {Arc::ptr_eq(&self.page,&other.page) && (Arc::ptr_eq(&self.key,&other.key) || self.key==other.key)}
}
impl Eq for ReplicaAddress {}
impl Hash for ReplicaAddress {
    #[inline]
    fn hash<H:Hasher>(&self,state:&mut H) {Arc::as_ptr(&self.page).hash(state);self.key_hash.hash(state);}
}
fn hash_replica_key(key:&ReplicaKey)->u64 {
    let mut hasher = ahash::AHasher::default();
    key.hash(&mut hasher);
    hasher.finish()
}
impl ReplicaAddress {
    fn new(page:PageHandle,key:Arc<ReplicaKey>)->Self {
        let key_hash = hash_replica_key(&key);
        Self {page,key,key_hash}
    }
    pub(crate) fn identity(&self)->&PageIdentity {&self.page.identity}
    pub(crate) fn replica(&self)->&ReplicaKey {&self.key}
    pub(crate) fn accepts(&self,lease:&ReplicaLease)->bool {Arc::ptr_eq(&self.page,&lease.page) && (Arc::ptr_eq(&self.key,&lease.key) || self.key==lease.key)}
}

struct PageGuard<'a> {cell:&'a PageCell,state:parking_lot::MutexGuard<'a,Page>,changed:bool}
impl PageCell {
    fn lock(&self)->PageGuard<'_> {PageGuard {cell:self,state:self.state.lock(),changed:false}}
}
impl PageGuard<'_> {
    #[inline]
    fn protection_count(&self)->usize {
        self.cell.protection_count.load(std::sync::atomic::Ordering::Acquire) as usize
    }
    /// One eligibility predicate for foreground reclamation and background
    /// tiering. Selection remains advisory; retirement revalidates under lock.
    fn idle_replica(&self,key:&ReplicaKey)->Option<&Entry> {
        if self.protection_count()!=0 {return None;}
        self.state.replicas.get(key).filter(|entry|entry.readers()==0 && entry.public_allocation().is_some())
    }
    /// Eligibility predicate for tier offload or backed retirement. Session
    /// protection prevents deleting the last local replica, NOT offloading to
    /// a lower tier or retiring a replica once a complete local backup exists.
    fn unleased_replica(&self,key:&ReplicaKey)->Option<&Entry> {
        self.state.replicas.get(key).filter(|entry|entry.readers()==0 && entry.public_allocation().is_some())
    }
}
impl Entry {
    #[cfg(test)]
    fn effective_touched(&self) -> std::time::Instant {
        self._scan_membership.heat.effective(self.touched, self._scan_membership.frequency).0
    }
}
impl std::ops::Deref for PageGuard<'_> {type Target=Page;fn deref(&self)->&Page {&self.state}}
impl std::ops::DerefMut for PageGuard<'_> {
    fn deref_mut(&mut self)->&mut Page {self.changed=true;&mut self.state}
}
impl Drop for PageGuard<'_> {
    fn drop(&mut self) {
        if self.changed {
            let removing=self.state.replicas.values().any(|entry|entry.phase()==ReplicaPhase::Removing);
            let cleared=self.cell.has_removing.swap(removing,std::sync::atomic::Ordering::SeqCst) && !removing;
            for entry in self.state.replicas.values() {
            let membership=&entry._scan_membership;
            if let Some(previous)=membership.update_allocation(entry.allocation.as_deref()) {membership.changes.notify(previous);}
            membership.changed();
        }
            if cleared {
                if let Some(events)=&self.cell.events {events.notify();}
            }
        }
    }
}

// A canonical batch has already applied all state transitions. Release every
// page mutex before publishing derived reclaim invalidations. These carry only
// slot IDs; candidate selection still revalidates the original entries.
fn release_pages<'a>(guards:impl IntoIterator<Item=PageGuard<'a>>) {
    let mut changes=reclaim::ChangeBatch::default();
    let mut notify_events:Option<Arc<crate::memory::CapacityEvents>>=None;
    for mut guard in guards {
        if guard.changed {
            let removing=guard.state.replicas.values().any(|entry|entry.phase()==ReplicaPhase::Removing);
            if guard.cell.has_removing.swap(removing,std::sync::atomic::Ordering::SeqCst) && !removing && notify_events.is_none() {
                notify_events=guard.cell.events.clone();
            }
            for entry in guard.state.replicas.values() {
                let membership=&entry._scan_membership;
                if let Some(previous)=membership.update_allocation(entry.allocation.as_deref()) {changes.record(&membership.changes,previous);}
                if let Some(slot)=membership.slot.get() {changes.record(&membership.changes,slot);}
            }
            guard.changed=false;
        }
        // Unchanged Drop now only unlocks; the batch notifies after all guards.
    }
    drop(changes);
    if let Some(events)=notify_events {events.notify();}
}

#[path = "page_directory.rs"]
mod page_directory;
use page_directory::{PageDirectory,page_shard};

// Store-only ordering groups components of one logical page contiguously.
// Keep the public identity, its hash and its wire representation unchanged.
#[derive(Clone, Debug, Eq, PartialEq)]
struct PageIndexKey(PageIdentity);
impl PageIndexKey {
    fn fields(&self) -> (&str, &str, &str, u64, &str) {
        let id = &self.0;
        (&id.parameter, &id.revision, &id.schema, id.page_id, &id.component)
    }
}
impl Ord for PageIndexKey {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering { self.fields().cmp(&other.fields()) }
}
impl PartialOrd for PageIndexKey {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> { Some(self.cmp(other)) }
}


// A lookup index only: no allocation, phase, lease or residency authority.
// Every canonical Entry owns its membership, including failed/aborted writes.
#[derive(Clone)]
struct IndexedPage {page:std::sync::Weak<PageCell>, token:std::sync::Weak<()>}
type ScanKey=(u32,PageIndexKey);
type SlotLocatorKey=(usize,Arc<ReplicaKey>);
#[path="inline_map.rs"]
mod inline_map;
use inline_map::InlineMap;
type SlotLocators=InlineMap<SlotLocatorKey,IndexedPage>;

#[derive(Default)]
pub(super) struct PoolInventory {
    // Physical lookup uses the original PageCell address, not another identity
    // snapshot. Weak locators keep that address allocated without owning pages.
    // Ordered scans carry their locator directly; no second hash lookup is needed.
    rows:HashMap<u32,SlotLocators,ahash::RandomState>,
    scans:HashMap<ReplicaKey,BTreeMap<ScanKey,IndexedPage>>}
impl PoolInventory {
    // Snapshot one weak locator without a temporary heap vector. Multiple
    // incarnations still require the ordinary canonical coverage path.
    fn single_locator(&self,slot:u32)->Option<(Arc<ReplicaKey>,IndexedPage)> {
        let rows=self.rows.get(&slot).filter(|rows|rows.len()==1)?;
        let ((_,key),locator)=rows.iter().next().unwrap();Some((key.clone(),locator.clone()))
    }
}
type PhysicalSlotIndex=Arc<Mutex<PoolInventory>>;
#[derive(Clone,Default)]
pub(super) struct ReplicaPoolIndex {
    inventory:PhysicalSlotIndex,
    changes:Arc<reclaim::ReclaimChanges>,
    first_key:Arc<std::sync::OnceLock<Arc<ReplicaKey>>>,
}
impl ReplicaPoolIndex {
    // A batch-local projection of the original pool index, not another owner.
    // Its live allocations retain registration through publication/rollback.
    fn membership(&self,key:Arc<ReplicaKey>,page:&PageHandle)->ReplicaIndexMembership {
        ReplicaIndexMembership {inventory:self.inventory.clone(),slot:std::cell::Cell::new(None),key,page:Arc::downgrade(page),
            frequency:reclaim::Frequency::default(),heat:Arc::new(reclaim::DemandHeat::new(self.changes.clone())),identity:PageIndexKey(page.identity.clone()),token:Arc::new(()),changes:self.changes.clone()}
    }
}
struct ReplicaIndexMembership {inventory:PhysicalSlotIndex,slot:std::cell::Cell<Option<u32>>,key:Arc<ReplicaKey>,page:std::sync::Weak<PageCell>,frequency:reclaim::Frequency,heat:Arc<reclaim::DemandHeat>,identity:PageIndexKey,token:Arc<()>,changes:Arc<reclaim::ReclaimChanges>}
pub(super) struct PendingSlotIndexInsert {
    page_ptr: usize,
    page: std::sync::Weak<PageCell>,
    token: std::sync::Weak<()>,
    key: Arc<ReplicaKey>,
    identity: PageIndexKey,
    changes: Arc<reclaim::ReclaimChanges>,
    slot: u32}
pub(super) struct PendingSlotIndexRemove {
    page_ptr: usize,
    token: Arc<()>,
    key: Arc<ReplicaKey>,
    identity: PageIndexKey,
    changes: Arc<reclaim::ReclaimChanges>,
    slot: u32}
impl PoolInventory {
    /// Apply a pre-stamped `ReplicaIndexMembership` insertion without ever
    /// acquiring `PageCell::state` under `PoolInventory`'s mutex (preserving
    /// strict `PageCell -> PoolInventory` lock ordering).
    fn insert_batched(
        &mut self,
        item: PendingSlotIndexInsert,
        changes: &mut reclaim::ChangeBatch,
    ) {
        if item.token.upgrade().is_none() {
            return;
        }
        let locator = IndexedPage {
            page: item.page,
            token: item.token};
        self.rows
            .entry(item.slot)
            .or_default()
            .insert((item.page_ptr, item.key.clone()), locator.clone());
        self.scans
            .get_mut(item.key.as_ref())
            .expect("registered replica scan")
            .insert((item.slot, item.identity), locator);
        changes.record(&item.changes, item.slot);
    }
    pub(super) fn remove_batched(
        &mut self,
        item: PendingSlotIndexRemove,
        changes: &mut reclaim::ChangeBatch,
    ) {
        use std::collections::hash_map::Entry;
        changes.record(&item.changes, item.slot);
        let owns = |row: &IndexedPage| std::ptr::eq(row.token.as_ptr(), Arc::as_ptr(&item.token));
        let removed = {
            let Entry::Occupied(mut occupied) = self.rows.entry(item.slot) else { return; };
            let rows = occupied.get_mut();
            if rows.len() == 1 {
                if !owns(rows.values().next().unwrap()) { return; }
                occupied.remove();
                true
            } else {
                let key = (item.page_ptr, item.key.clone());
                let removed = rows.get(&key).is_some_and(owns);
                if removed { rows.remove(&key); }
                if rows.is_empty() { occupied.remove(); }
                removed
            }
        };
        if removed {
            if let Some(scan) = self.scans.get_mut(item.key.as_ref()) {
                scan.remove(&(item.slot, item.identity));
            }
        }
    }
}
impl ReplicaIndexMembership {
    fn owns(&self,row:&IndexedPage)->bool {
        // This membership keeps the token alive; old Weak tokens prevent ABA.
        std::ptr::eq(row.token.as_ptr(),Arc::as_ptr(&self.token))
    }
    fn remove_slot(&self,inventory:&mut PoolInventory,slot:u32) {
        use std::collections::hash_map::Entry;
        let removed={
            let Entry::Occupied(mut occupied)=inventory.rows.entry(slot) else {return;};
            let rows=occupied.get_mut();
            if rows.len()==1 {
                if !self.owns(rows.values().next().unwrap()) {return;}
                occupied.remove();true
            } else {
                let key=(self.page.as_ptr() as usize,self.key.clone());
                let removed=rows.get(&key).is_some_and(|row|self.owns(row));
                if removed {rows.remove(&key);}
                if rows.is_empty() {occupied.remove();}
                removed
            }
        };
        // A stale destructor must not remove the replacement's scan key.
        if removed {if let Some(scan)=inventory.scans.get_mut(self.key.as_ref()) {scan.remove(&(slot,self.identity.clone()));}}
    }
    fn update_allocation(&self,allocation:Option<&Allocation>)->Option<u32> {
        let next=allocation.map(|a|a.slot);
        if self.slot.get()==next {return None;}
        let previous=self.slot.replace(next);
        {
            let mut inventory=self.inventory.lock();
            if let Some(slot)=previous {self.remove_slot(&mut inventory,slot);}
            if let Some(slot)=next {
                let locator=IndexedPage {page:self.page.clone(),token:Arc::downgrade(&self.token)};
                inventory.rows.entry(slot).or_default().insert((self.page.as_ptr() as usize,self.key.clone()),locator.clone());
                inventory.scans.get_mut(self.key.as_ref()).expect("registered replica scan")
                    .insert((slot,self.identity.clone()),locator);
            }
        }
        previous
    }
    /// Stamp `self.slot = Some(slot)` while the caller holds `PageCell::state`
    /// and return a lock-free descriptor to insert into `PoolInventory` in one
    /// batched lock acquisition after all page locks are released.
    pub(super) fn prepare_batched_insert(&self, slot: u32) -> PendingSlotIndexInsert {
        let previous = self.slot.replace(Some(slot));
        debug_assert!(previous.is_none(), "fresh membership must have no prior slot");
        PendingSlotIndexInsert {
            page_ptr: self.page.as_ptr() as usize,
            page: self.page.clone(),
            token: Arc::downgrade(&self.token),
            key: self.key.clone(),
            identity: self.identity.clone(),
            changes: self.changes.clone(),
            slot}
    }
    pub(super) fn prepare_batched_remove(&self) -> Option<(PhysicalSlotIndex, PendingSlotIndexRemove)> {
        let slot = self.slot.replace(None)?;
        Some((
            self.inventory.clone(),
            PendingSlotIndexRemove {
                page_ptr: self.page.as_ptr() as usize,
                token: self.token.clone(),
                key: self.key.clone(),
                identity: self.identity.clone(),
                changes: self.changes.clone(),
                slot,
            },
        ))
    }
    fn changed(&self) {if let Some(slot)=self.slot.get() {self.changes.notify(slot);}}
}
impl Drop for ReplicaIndexMembership {
    fn drop(&mut self) {
        self.changed();
        if let Some(slot)=self.slot.get() {self.remove_slot(&mut self.inventory.lock(),slot);}
    }
}

// Change notification over the canonical page itself, never a second waiter
// registry or allocation promise. Capture before checking its state.
struct CanonicalWake {pages:Vec<PageHandle>,events:Option<Arc<crate::memory::CapacityEvents>>}
impl Drop for CanonicalWake {
    fn drop(&mut self) {
        for page in &self.pages {page.bump_revision();}
        if let Some(events)=&self.events {events.notify();}
    }
}


/// A ready replica cannot be evicted while a lease exists. There is no public
/// constructor and no release-by-bare-page-ID on this physical API.
pub struct ReplicaLease {
    page: PageHandle,
    key: Arc<ReplicaKey>,
    allocation: Arc<Allocation>,
    heat: Arc<reclaim::DemandHeat>,
    session:std::sync::OnceLock<Arc<String>>,
    column_gate: Option<Arc<ColumnGateGuard>>,
    transport: Arc<dyn Transport>}

impl ReplicaLease {
    /// Immutable metadata on this exact original canonical page. Reading an
    /// identity grants no IO permission; validate_read/publication fences keep
    /// their existing duties and callers retain this same physical lease.
    pub(crate) fn identity(&self)->&PageIdentity {&self.page.identity}
    pub(crate) fn resolved_page(&self)->ResolvedPageHandle {ResolvedPageHandle(self.page.clone())}
    pub(crate) fn replica(&self)->&ReplicaKey {&self.key}
    pub(crate) fn shared_replica(&self)->Arc<ReplicaKey> {self.key.clone()}
    pub(crate) fn transport_ref(&self)->&Arc<dyn Transport> {&self.transport}
    fn references(&self)->&Arc<crate::core::memory::SlotContent> {self.allocation.content()}
    /// A business consumer reuses an already pinned exact source. No new pin or
    /// independent access ledger is created, and discovery probes do not call it.
    pub(crate) fn record_demand(&self)->Result<()> {
        self.record_demand_at(std::time::Instant::now())
    }
    pub(crate) fn record_demand_at(&self, now: std::time::Instant)->Result<()> {
        if self.allocation.content().phase() != ReplicaPhase::Ready {
            return Err(DataFlowError::Stale("demand reader incarnation changed".into()));
        }
        self.heat.record_at(now);
        Ok(())
    }
    pub(crate) fn record_demand_at_deferred_clock(&self, now: std::time::Instant)->Result<()> {
        self.record_demand_at_ns_deferred_clock(reclaim::DemandHeat::now_ns(now))
    }
    pub(crate) fn demand_now_ns(now: std::time::Instant) -> u64 {
        reclaim::DemandHeat::now_ns(now)
    }
    pub(crate) fn record_demand_at_ns_deferred_clock(&self, now_ns: u64)->Result<()> {
        if self.allocation.content().phase() != ReplicaPhase::Ready {
            return Err(DataFlowError::Stale("demand reader incarnation changed".into()));
        }
        self.heat.record_local_at_ns(now_ns);
        Ok(())
    }
    pub(crate) fn advance_demand_clock(&self, count: u64) {
        self.heat.advance_clock(count);
    }
    /// A retained allocation is a lifetime fence, not perpetual permission to
    /// consume its contents. Failed/replaced incarnations cannot issue reads.
    /// Read the original canonical publication authority, never a cached nonce
    /// or a second published flag. Physical readability alone is insufficient.
    pub(crate) fn validate_published(&self)->Result<()> {
        let page=self.page.lock();
        let entry=page.replicas.get(&self.key)
            .filter(|entry|entry.owns(&self.references())
                && entry.allocation.as_ref()==Some(&self.allocation))
            .ok_or_else(||DataFlowError::Stale("published replica incarnation changed".into()))?;
        if entry.phase()!=ReplicaPhase::Ready || entry.publication_owner.is_some() {
            return Err(DataFlowError::Busy("replica publication is not committed".into()));
        }
        Ok(())
    }

    pub(crate) fn validate_read(&self) -> Result<()> {
        let page=self.page.lock();
        let entry=page.replicas.get(&self.key)
            .filter(|entry|entry.owns(&self.references())
                && entry.allocation.as_ref()==Some(&self.allocation))
            .ok_or_else(||DataFlowError::Stale("replica allocation was invalidated or replaced".into()))?;
        if entry.phase()!=ReplicaPhase::Ready {
            return Err(DataFlowError::Stale("replica content is no longer readable".into()));
        }
        Ok(())
    }
    pub(crate) fn prepare_remote_source(leases:&[Arc<Self>])->Result<crate::memory::RemoteSource> {
        let first=leases.first().ok_or_else(||DataFlowError::Invalid("empty remote source batch".into()))?;
        if leases.iter().any(|lease|!Arc::ptr_eq(&first.transport,&lease.transport)) {return Err(DataFlowError::Invalid("remote source transport mismatch".into()));}
        for lease in leases {lease.validate_read()?;}
        let prepared=first.transport.prepare_remote_source(&leases.iter().map(|lease|lease.allocation.as_ref().clone()).collect::<Vec<_>>())?;
        for lease in leases {lease.validate_read()?;}
        Ok(prepared)
    }
    pub(crate) fn prepare_host_read(leases:&[Arc<Self>])->Result<crate::memory::HostRead> {
        let first=leases.first().ok_or_else(||DataFlowError::Invalid("empty held Host reader".into()))?;
        if leases.iter().any(|lease|!Arc::ptr_eq(&lease.transport,&first.transport)) {return Err(DataFlowError::Invalid("held Host readers span transports".into()));}
        for lease in leases {lease.validate_read()?;}
        let prepared=first.transport.prepare_host_read(&leases.iter().map(|lease|lease.allocation.as_ref().clone()).collect::<Vec<_>>())?;
        for lease in leases {lease.validate_read()?;}
        Ok(prepared)
    }
    pub(crate) fn prepare_device_read(leases:&[Arc<Self>])->Result<crate::memory::DeviceRead> {
        let first=leases.first().ok_or_else(||DataFlowError::Invalid("empty reader batch".into()))?;
        if leases.iter().any(|lease|!Arc::ptr_eq(&first.transport,&lease.transport)) {return Err(DataFlowError::Invalid("reader transport mismatch".into()));}
        for lease in leases {lease.validate_read()?;}
        let prepared=first.transport.prepare_device_read(&leases.iter().map(|lease|lease.allocation.as_ref().clone()).collect::<Vec<_>>())?;
        for lease in leases {lease.validate_read()?;}
        Ok(prepared)
    }
    /// Compare a bounded prefix through the actual mapped Host capability.
    /// This performs synchronous CPU reads only. File/Device backings without
    /// Host views fail before exposure; no synchronous IO fallback is allowed.
    pub(crate) fn host_prefix_equal(first:&Arc<Self>,second:&Arc<Self>,bytes:usize)->Result<bool> {
        let mut reader=Self::prepare_host_read(&[first.clone(),second.clone()])?;
        // SAFETY: Both immutable leases and the shared physical pins remain
        // live. Slices are local to this expression, with no DMA or user code.
        let same=unsafe {
            let views=reader.views()?;
            views.len()==2 && views.iter().all(|view|view.bytes>=bytes)
                && std::slice::from_raw_parts(views[0].address as *const u8,bytes)
                    ==std::slice::from_raw_parts(views[1].address as *const u8,bytes)
        };
        // SAFETY: Every borrowed slice is dead before finishing the CPU pin.
        unsafe {reader.finish()?;}
        first.validate_read()?;second.validate_read()?;
        Ok(same)
    }
    pub fn allocation(&self) -> &Allocation { &self.allocation }
    pub(crate) fn replica_key(&self)->&ReplicaKey {&self.key}
    pub(crate) fn capacity_events(&self) -> Option<Arc<crate::memory::CapacityEvents>> {
        self.transport.capacity_events()
    }
    pub fn read(&self) -> Result<Vec<u8>> {
        self.validate_read()?;
        let bytes=self.transport.read_replica(&self.allocation)?;
        self.validate_read()?;
        Ok(bytes)
    }
    pub fn try_read(&self) -> Result<Option<Vec<u8>>> {
        self.validate_read()?;
        let bytes=self.transport.try_read_replica(&self.allocation)?;
        self.validate_read()?;
        Ok(bytes)
    }
    /// Consume the reader into a native IO operation. Its physical reference
    /// survives observer cancellation until the syscall actually returns.
    pub async fn read_owned(self) -> Result<Vec<u8>> {
        if let Some(bytes)=self.try_read()? { return Ok(bytes); }
        omni_native_runtime::io::submit_blocking(move || self.read())?.await
            .ok_or_else(||DataFlowError::Transfer("native read completion unavailable".into()))?
    }

}

impl Drop for ReplicaLease {
    fn drop(&mut self) {
        if let Some(gate) = self.column_gate.take() {
            drop(gate);
            return;
        }
        // Serialize with acquisition/eviction, but release the exact allocation
        // record: the active lookup may already point to another generation.
        let mut page = self.page.state.lock();
        self.references().release();
        let identity = self as *const Self;
        let content=self.allocation.content();
        let mut became_idle = false;
        let mut reclaimable = false;
        if let Some(session)=self.session.get() {
            if let Some(entry)=page.replicas.get_mut(&self.key).filter(|entry|entry.owns(content)) {
                entry.session_remove_if_ptr(session, identity);
            }
        }
        let unprotected = self.page.protection_count.load(std::sync::atomic::Ordering::Acquire) == 0;
        let scan_notify = if let Some(entry) = page.replicas.get_mut(&self.key) {
            if entry.owns(content) {
                entry._scan_membership.heat.flush_into(&mut entry.touched, &mut entry._scan_membership.frequency);
            }
            let owns_ready = entry.owns(content)
                && entry.readers() == 0
                && entry.phase() == ReplicaPhase::Ready
                && entry.publication_owner.is_none();
            if owns_ready {
                became_idle = true;
                reclaimable = unprotected;
                Some((entry._scan_membership.changes.clone(), entry._scan_membership.slot.get()))
            } else { None }
        } else { None };
        drop(page);
        if became_idle {
            if let Some((changes, Some(slot))) = scan_notify { changes.notify(slot); }
        }
        if reclaimable {if let Some(events)=self.transport.capacity_events() {events.reclaimable(std::slice::from_ref(&self.key.location));}}
    }
}

/// Sharded logical identities, then a short per-page metadata lock. Allocation,
/// copy, producer writes, reads and free execute without holding metadata locks.
/// The native transport, not this registry, owns per-location capacity.
pub struct ReplicaStore {
    replica_index:Mutex<HashMap<Location,ReplicaPoolIndex>>,
    replica_index_epoch:std::sync::atomic::AtomicU64,
    peer_device_pool_cache:parking_lot::RwLock<(u64,Option<bool>,HashMap<Location,bool,ahash::RandomState>)>,
    reclaim_indexes:reclaim::ReclaimIndexes,
    reclaim_inflight:Mutex<HashMap<Location,Arc<reclaim::ReclaimInflight>>>,
    macro_policy: parking_lot::RwLock<macro_page::MacroPagePolicy>,
    macro_directory: macro_page::MacroDirectory,
    prefix_topology: Arc<super::prefix_topology::PrefixTopology>,
    matching_policies: parking_lot::RwLock<HashMap<String, crate::global_param::policy::MatchPolicy>>,
    source_tier_cache: crate::global_param::tier_cost::SourceDescriptorCache,
    tier_cost_tracker: Arc<crate::global_param::tier_cost::RuntimeTierCostTracker>,
    primary_l1_locations: parking_lot::RwLock<std::collections::HashSet<Location, ahash::RandomState>>,
    deferred_releases:Arc<release::DeferredReleases>,
    layout_plans:std::sync::OnceLock<crate::core::layout::PlanCache>,
    layouts:parking_lot::RwLock<HashMap<String,HashMap<String,Arc<crate::core::layout::Layout>,ahash::RandomState>,ahash::RandomState>>,
    compiled_layout_intern:parking_lot::RwLock<HashMap<Vec<u8>,Arc<crate::core::layout::Layout>,ahash::RandomState>>,
    layout_count:std::sync::atomic::AtomicUsize,
    reshard_selection_cache:parking_lot::RwLock<(usize,HashMap<(usize,Vec<(usize,u64)>),Option<Vec<usize>>,ahash::RandomState>)>,
    replica_id_cache:parking_lot::RwLock<HashMap<ReplicaKey,(Arc<str>,Arc<str>),ahash::RandomState>>,
    handoff_protections:session_protection::HandoffProtections,
    pre_exported_handoff_pages:Mutex<HashMap<PageIdentity,(usize,std::time::Instant),ahash::RandomState>>,
    preloaded_remote_handoffs:Mutex<HashMap<PageIdentity,(String,u64,std::time::Instant),ahash::RandomState>>,
    preloaded_remote_count:std::sync::atomic::AtomicUsize,
    staged_reservations:Mutex<incoming::StagedReservationRegistry>,
    staged_sources:Mutex<incoming::StagedSourceRegistry>,
    publication_cursor:Mutex<PublicationCursor>,
    authority: Arc<()>,
    pages: Vec<Mutex<PageDirectory>>,
    transport: Arc<dyn Transport>,
    metadata: Option<Arc<dyn ReplicaMetadata>>,
    external_kv: std::sync::OnceLock<Arc<crate::memory::ExternalKvStore>>,
    pending_request_external_flushes: Mutex<HashMap<(crate::lifecycle::OwnerToken, u64), Vec<(PageIdentity, ReplicaKey)>>>,
}
#[derive(Default)]
pub(crate) struct ReplicaScanCursor {after:Option<ScanKey>,wrapped:bool}
#[derive(Default)]
struct PublicationCursor {shard:usize,after:Option<PageIndexKey>}
impl ReplicaScanCursor {
    pub(crate) fn finished(&self)->bool {self.wrapped}
    pub(crate) fn is_mid_scan(&self)->bool {self.after.is_some() && !self.wrapped}
}

impl ReplicaStore {
    pub(crate) async fn retire_pool_replicas(&self,locations:&[Location])->Result<()> {
        if locations.is_empty() {return Ok(());}
        // Purge idle staged preload reservations/sources on retiring pools first;
        // any in-flight staged wave still rejects retirement with Busy.
        self.clear_staged_reservations_for_locations(locations)?;
        self.clear_staged_sources_for_locations(locations);
        let mut retiring_pages = Vec::new();
        for shard in &self.pages {
            let mut after = None;
            loop {
                let rows = shard.lock().after(after.as_ref(), 256);
                if rows.is_empty() { break; }
                after = rows.last().map(|(id, _)| id.clone());
                for (id, page) in rows {
                    if page.lock().replicas.keys().any(|k| locations.contains(&k.location)) {
                        retiring_pages.push(id.0);
                    }
                }
            }
        }
        // Release handoff-grace pins on retiring pools/pages before eviction so
        // role conversion never stalls behind 15s handoff TTLs.
        self.clear_handoff_protections_for_retirement(locations, &retiring_pages);
        for shard in &self.pages {
            let mut after=None;
            loop {
                let rows=shard.lock().after(after.as_ref(),256);
                if rows.is_empty() {break;}
                after=rows.last().map(|(id,_)|id.clone());
                for (id,page) in rows {
                    let keys=page.lock().replicas.keys().filter(|k|locations.contains(&k.location)).cloned().collect::<Vec<_>>();
                    for key in keys {
                        // An earlier aligned-group eviction may already have
                        // withdrawn this component. No bare-ID physical frees.
                        if page.lock().replicas.contains_key(&key) {self.evict(&id.0,&key).await?;}
                    }
                }
            }
        }
        // Registration retirement already fenced new users and completed all
        // physical evictions. Drop derived locators with the same pool lifetime.
        self.reclaim_indexes.lock().retain(|(key,members),_|!locations.contains(&key.location)
            && !members.iter().any(|member|locations.contains(member)));
        {
            let mut index = self.replica_index.lock();
            let before = index.len();
            index.retain(|location, _| !locations.contains(location));
            if index.len() != before {
                self.replica_index_epoch.fetch_add(1, std::sync::atomic::Ordering::Release);
            }
        }
        let _ = self.reap_publications().await;
        Ok(())
    }
    /// Optional immutable readers need no simultaneous page-lock wave: each
    /// acquired pin keeps its incarnation alive while later pages are examined.
    /// Complete-column selection and atomic request quota commit belong to the
    /// caller. Never hold an unrelated page lock while acquiring or dropping a pin.
    pub(crate) fn acquire_available_batch<'a>(&self,items:impl IntoIterator<Item=&'a (PageIdentity,ReplicaKey)>)->Result<Vec<Option<ReplicaLease>>> {
        let items=items.into_iter();
        let trace=crate::util::ttft_diagnostics_enabled();
        let started=trace.then(std::time::Instant::now);
        let mut validated=Vec::with_capacity(items.size_hint().1.unwrap_or(256).min(256));
        for (identity,key) in items {
            if validated.len()==256 {return Err(DataFlowError::Invalid("optional replica batch bound".into()));}
            identity.validate()?;key.validate()?;
            validated.push((identity,key));
        }
        let handles=self.find_existing_page_refs(validated.iter().map(|(id,_)|*id));
        // Preserve unknown-read policy freezing once per missing parameter,
        // outside every directory lock.
        let mapped=started.map(|at|at.elapsed());
        let mut lock_time=std::time::Duration::ZERO;
        let mut pin_time=std::time::Duration::ZERO;
        let mut unlock_time=std::time::Duration::ZERO;
        let mut output=Vec::with_capacity(validated.len());
        for ((_,key),handle) in validated.iter().zip(&handles) {
            let Some(handle)=handle else {output.push(None);continue;};
            let locking=trace.then(std::time::Instant::now);
            let mut page=handle.lock();
            let pinning=trace.then(std::time::Instant::now);
            let lease=if page.replicas.get(*key).is_none_or(|entry|entry.phase()!=ReplicaPhase::Ready || entry.publication_owner.is_some()) {
                Ok(None)
            } else {self.lease(handle,&mut page,key).map(|lease| {
                page.replicas.get_mut(*key).unwrap().record_access();Some(lease)
            })};
            let unlocking=trace.then(std::time::Instant::now);
            drop(page);
            if let (Some(locking),Some(pinning),Some(unlocking))=(locking,pinning,unlocking) {
                lock_time+=pinning-locking;pin_time+=unlocking-pinning;unlock_time+=unlocking.elapsed();
            }
            // On error the current page lock is already gone before provisional
            // readers drop; duplicates may refer to that same canonical page.
            output.push(lease?);
        }
        if let Some(mapped)=mapped {
            eprintln!("[ttft.v2.replica.batch] rows={} found={} map_ms={:.3} lock_ms={:.3} pin_ms={:.3} unlock_ms={:.3}",
                validated.len(),handles.iter().filter(|handle|handle.is_some()).count(),mapped.as_secs_f64()*1000.0,
                lock_time.as_secs_f64()*1000.0,pin_time.as_secs_f64()*1000.0,unlock_time.as_secs_f64()*1000.0);
        }
        Ok(output)
    }
    /// Non-blocking check for in-flight local reclaim (`Removing`) on any
    /// candidate page so prefix discovery can await settlement instead of
    /// observing a transient miss before a leased page rolls back to `Ready`.
    pub(crate) fn has_removing_any<'a>(&self, pages: impl IntoIterator<Item = &'a PageIdentity>) -> Result<bool> {
        let pages: Vec<&PageIdentity> = pages.into_iter().collect();
        if pages.is_empty() {return Ok(false);}
        for handle in self.find_existing_page_refs(pages.into_iter()) {
            if let Some(handle) = handle {
                if handle.has_removing.load(std::sync::atomic::Ordering::SeqCst) {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }
    /// Pin actual Ready local alternatives before consulting an eventual directory.
    pub(crate) fn acquire_ready_candidates(&self,identity:&PageIdentity)->Result<Vec<(ReplicaKey,crate::global_param::metadata::redis::PublishedReplica,ReplicaLease)>> {
        let handle=match self.page(identity,false) {Ok(h)=>h,Err(DataFlowError::NotFound(_))=>return Ok(vec![]),Err(e)=>return Err(e)};
        let mut descriptors=crate::global_param::metadata::redis::PublicationDescriptors::default();
        self.acquire_ready_candidates_from_handle(&handle,&mut descriptors)
    }
    pub(crate) fn acquire_ready_candidates_batch<'a>(&self,identities:impl ExactSizeIterator<Item=&'a PageIdentity>)->Result<Vec<Vec<(ReplicaKey,crate::global_param::metadata::redis::PublishedReplica,ReplicaLease)>>> {
        let handles=self.find_existing_page_refs(identities);
        let mut output=Vec::with_capacity(handles.len());
        let mut descriptors=crate::global_param::metadata::redis::PublicationDescriptors::default();
        for handle in handles {
            match handle {
                Some(handle)=>output.push(self.acquire_ready_candidates_from_handle(&handle,&mut descriptors)?),
                None=>output.push(Vec::new())}
        }
        Ok(output)
    }
    fn acquire_ready_candidates_from_handle(
        &self,
        handle:&PageHandle,
        descriptors:&mut crate::global_param::metadata::redis::PublicationDescriptors,
    )->Result<Vec<(ReplicaKey,crate::global_param::metadata::redis::PublishedReplica,ReplicaLease)>> {
        let mut page=handle.lock();
        let mut keys=page.replicas.iter().filter(|(_,e)|e.phase()==ReplicaPhase::Ready && e.publication_owner.is_none() && e.allocation.is_some())
            .map(|(k,_)|k.clone()).collect::<Vec<_>>();
        if keys.len()>256 {return Err(DataFlowError::Exhausted("local replica candidate bound".into()));}
        if keys.len()>1 {
            keys.sort_by(|a,b| {
                let rank=|k:&ReplicaKey| match k.location.storage {StorageMedium::Device {..}=>0u8,StorageMedium::Host {..}=>1,StorageMedium::File {..}=>2};
                rank(a).cmp(&rank(b))
                    .then_with(||a.layout.cmp(&b.layout))
                    .then_with(||a.location.pool.cmp(&b.location.pool))
            });
        }
        let mut output=Vec::with_capacity(keys.len());let mut error=None;
        for key in keys {
            let result=self.cached_replica_id_and_epoch(&key)
                .and_then(|(id, epoch)| descriptors.describe_precomputed(&key, &id, &epoch, page.replicas[&key].allocation.as_ref().unwrap()))
                .and_then(|row|self.lease(&handle,&mut page,&key).map(|lease|(row,lease)));
            match result {Ok((row,lease))=>output.push((key.as_ref().clone(),row,lease)),Err(e)=>{error=Some(e);break;}}
        }
        drop(page);
        match error {Some(error)=>Err(error),None=>Ok(output)}
    }
    /// Snapshot currently `Ready` local replicas for a bounded peer lookup
    /// (`components x page_ids`) without acquiring read leases across RPCs.
    /// Returns interned `(id, provider, epoch, layout, bytes)` templates plus
    /// compact `(component_idx, page_idx, template_idx, generation, slot)` tuples.
    pub(crate) fn describe_ready_replicas_for_peer(
        &self,
        parameter: &str,
        revision: &str,
        schema: &str,
        components: &[String],
        page_ids: &[u64],
    ) -> Result<(
        Vec<(Arc<str>, String, String, String, String)>,
        Vec<(u32, u32, u32, u64, u32)>,
    )> {
        if parameter.is_empty()
            || revision.is_empty()
            || schema.is_empty()
            || components.len() > 4096
            || page_ids.len() > 4096
            || components.len().saturating_mul(page_ids.len()) > 262_144
        {
            return Err(DataFlowError::Invalid("peer page lookup bounds".into()));
        }
        if components.is_empty() || page_ids.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let param_arc: Arc<str> = parameter.into();
        let rev_arc: Arc<str> = revision.into();
        let schema_arc: Arc<str> = schema.into();
        let comp_arcs: Vec<Arc<str>> = components.iter().map(|c| Arc::<str>::from(c.as_str())).collect();
        let mut identities = Vec::with_capacity(components.len() * page_ids.len());
        for comp in &comp_arcs {
            for &page_id in page_ids {
                identities.push(PageIdentity {
                    parameter: param_arc.clone(),
                    revision: rev_arc.clone(),
                    schema: schema_arc.clone(),
                    component: comp.clone(),
                    page_id,
                });
            }
        }
        let handles = self.find_existing_page_refs(identities.iter());
        let mut descriptors = crate::global_param::metadata::redis::PublicationDescriptors::default();
        let mut template_index: HashMap<(ReplicaKey, usize), u32, ahash::RandomState> = HashMap::default();
        let mut templates: Vec<(Arc<str>, String, String, String, String)> = Vec::new();
        let mut entries: Vec<(u32, u32, u32, u64, u32)> = Vec::new();
        let mut matched_pages: Vec<PageIdentity> = Vec::new();
        let num_pages = page_ids.len();
        for (flat_idx, maybe_handle) in handles.into_iter().enumerate() {
            let Some(handle) = maybe_handle else { continue };
            let comp_idx = (flat_idx / num_pages) as u32;
            let page_idx = (flat_idx % num_pages) as u32;
            let page = handle.lock();
            let mut candidates: Vec<(&ReplicaKey, &Allocation)> = page
                .replicas
                .iter()
                .filter_map(|(key, entry)| {
                    (entry.phase() == ReplicaPhase::Ready && entry.publication_owner.is_none())
                        .then(|| entry.allocation.as_deref().map(|alloc| (key.as_ref(), alloc)))
                        .flatten()
                })
                .collect();
            if candidates.len() > 1 {
                candidates.sort_by(|(a, _), (b, _)| {
                    let rank = |k: &ReplicaKey| match k.location.storage {
                        StorageMedium::Device { .. } => 0u8,
                        StorageMedium::Host { .. } => 1,
                        StorageMedium::File { .. } => 2,
                    };
                    rank(a)
                        .cmp(&rank(b))
                        .then_with(|| a.layout.cmp(&b.layout))
                        .then_with(|| a.location.pool.cmp(&b.location.pool))
                });
            }
            let mut matched_any = false;
            for (key, alloc) in candidates {
                if alloc.bytes == 0 || alloc.generation == 0 {
                    continue;
                }
                matched_any = true;
                let tpl_idx = match template_index.get(&(key.clone(), alloc.bytes)) {
                    Some(&idx) => idx,
                    None => {
                        let (id, epoch) = descriptors.precompute_key(key)?;
                        let idx = templates.len() as u32;
                        templates.push((
                            id,
                            key.location.endpoint.clone(),
                            epoch,
                            key.layout.clone(),
                            alloc.bytes.to_string(),
                        ));
                        template_index.insert((key.clone(), alloc.bytes), idx);
                        idx
                    }
                };
                entries.push((comp_idx, page_idx, tpl_idx, alloc.generation, alloc.slot));
            }
            if matched_any {
                matched_pages.push(identities[flat_idx].clone());
            }
        }
        if !matched_pages.is_empty() {
            self.refresh_handoff_protections_for_pages(&matched_pages);
        }
        Ok((templates, entries))
    }
    pub(crate) fn pool_usage(&self,location:&Location)->Result<crate::memory::PoolUsage> {self.transport.pool_usage(location)}
    /// Execute a compiled `PackedTransformPlan` (same-topology fast path,
    /// shard->canonical merge, canonical->shard split, or direct shard-N->shard-M
    /// reshard) across canonical `ReplicaStore` replicas and publish the targets.
    pub async fn transform_packed_state(
        self: &Arc<Self>,
        plan: &crate::core::memory::PackedTransformPlan,
        sources: &std::collections::BTreeMap<u32, (PageIdentity, ReplicaKey)>,
        targets: &std::collections::BTreeMap<u32, (PageIdentity, ReplicaKey, usize)>,
    ) -> Result<std::collections::BTreeMap<u32, ReplicaLease>> {
        if sources.is_empty() || targets.is_empty() {
            return Err(DataFlowError::Invalid("packed state transform requires sources and targets".into()));
        }
        let mut rows: Vec<(PageIdentity, ReplicaKey, usize)> = Vec::with_capacity(targets.len());
        let mut target_ranks: Vec<u32> = Vec::with_capacity(targets.len());
        for (&rank, (page, key, bytes)) in targets {
            rows.push((page.clone(), key.clone(), *bytes));
            target_ranks.push(rank);
        }
        let mut incoming = self.prepare_incoming(&rows)?;
        if incoming.targets().len() != 0 {
            let mut source_leases: Vec<Arc<ReplicaLease>> = Vec::with_capacity(sources.len());
            let mut src_allocs: std::collections::BTreeMap<u32, Allocation> = std::collections::BTreeMap::new();
            for (&rank, (page, key)) in sources {
                let lease = Arc::new(self.pin_replica(page, key)?);
                src_allocs.insert(rank, lease.allocation().clone());
                source_leases.push(lease);
            }
            let mut dst_allocs: std::collections::BTreeMap<u32, Allocation> = std::collections::BTreeMap::new();
            let mut target_lookup: HashMap<(PageIdentity, ReplicaKey), u32> = HashMap::with_capacity(targets.len());
            for (&rank, (page, key, _)) in targets {
                target_lookup.insert((page.clone(), key.clone()), rank);
            }
            for (page, key, alloc) in incoming.targets() {
                let rank = *target_lookup
                    .get(&(page.clone(), key.clone()))
                    .ok_or_else(|| DataFlowError::Invalid("packed state incoming target rank lookup".into()))?;
                dst_allocs.insert(rank, alloc.clone());
            }
            incoming.arm_with_sources(source_leases);
            incoming.complete_io(self.transport.transform_packed_state(plan, &[(src_allocs, dst_allocs)]))?;
        }
        incoming.publish().await?;
        let mut out = std::collections::BTreeMap::new();
        for (&rank, (page, key, _)) in targets {
            out.insert(rank, self.pin_replica(page, key)?);
        }
        Ok(out)
    }
    pub(crate) fn is_idle_replica(&self,identity:&PageIdentity,key:&ReplicaKey)->bool {
        self.page(identity,false).ok().is_some_and(|page| {
            page.lock().unleased_replica(key).is_some()
        })
    }
    pub(crate) fn has_replica_entry(&self, identity: &PageIdentity, key: &ReplicaKey) -> bool {
        self.page(identity, false).ok().is_some_and(|page| {
            page.lock().replicas.contains_key(key)
        })
    }
    #[cfg(test)]
    pub(crate) fn idle_pages(&self,key:&ReplicaKey,limit:usize,budget:usize,cursor:&mut ReplicaScanCursor)->Vec<PageIdentity> {
        self.idle_pages_missing(key,None,limit,budget,cursor)
    }
    /// Backup scans exclude committed destinations before choosing LRU pages.
    /// Otherwise already-backed old pages can hide every unbacked candidate.
    /// Session-protected pages remain eligible for offload to a lower tier
    /// (protection forbids deleting the last copy, not moving across tiers).
    #[cfg(test)]
    pub(crate) fn idle_pages_missing(&self,key:&ReplicaKey,target:Option<&ReplicaKey>,limit:usize,budget:usize,cursor:&mut ReplicaScanCursor)->Vec<PageIdentity> {
        self.idle_pages_missing_filtered(key, target, false, None, limit, budget, cursor)
    }
    pub(crate) fn idle_pages_missing_filtered(
        &self,
        key: &ReplicaKey,
        target: Option<&ReplicaKey>,
        exclude_macro_mounted: bool,
        in_flight_pages: Option<&std::collections::HashSet<u64, ahash::RandomState>>,
        limit: usize,
        budget: usize,
        cursor: &mut ReplicaScanCursor,
    ) -> Vec<PageIdentity> {
        self.idle_pages_missing_matching(
            key,
            target,
            exclude_macro_mounted,
            in_flight_pages,
            limit,
            budget,
            cursor,
            |_| true,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn idle_pages_missing_matching(
        &self,
        key: &ReplicaKey,
        target: Option<&ReplicaKey>,
        exclude_macro_mounted: bool,
        in_flight_pages: Option<&std::collections::HashSet<u64, ahash::RandomState>>,
        limit: usize,
        budget: usize,
        cursor: &mut ReplicaScanCursor,
        mut accept: impl FnMut(&PageIdentity) -> bool,
    ) -> Vec<PageIdentity> {
        use std::ops::Bound::{Excluded,Unbounded};
        if limit == 0 {
            return Vec::new();
        }
        if cursor.wrapped {cursor.after=None;}
        cursor.wrapped=false;
        let inventory=self.replica_index.lock().get(&key.location).map(|pool|pool.inventory.clone());
        let Some(inventory)=inventory else {cursor.wrapped=true;return Vec::new();};
        // Copy only a bounded key-scoped window under the inventory lock;
        // release it before locking canonical pages (writers use Page -> inventory).
        let (rows,last,visited)={
            let inventory=inventory.lock();
            let Some(scan)=inventory.scans.get(key) else {cursor.wrapped=true;return Vec::new();};
            let mut rows=Vec::new();let mut last=None;let mut visited=0;
            for ((slot,id),locator) in scan.range((cursor.after.as_ref().map_or(Unbounded,Excluded),Unbounded)).take(budget) {
                visited+=1;last=Some((*slot,id.clone()));
                rows.push((id.clone(),locator.clone()));
            }
            (rows,last,visited)
        };
        cursor.wrapped=visited<budget;
        if let Some(last)=last {cursor.after=Some(last);}
        let mut candidates=std::collections::BinaryHeap::new();
        let anchor_loc = self.anchor_location_for(&key.location);
        let members = if exclude_macro_mounted {
            self.aligned_locations(&key.location).unwrap_or_default()
        } else {
            Vec::new()
        };
        let retiring = target.is_none();
        for (identity,locator) in rows {
            if in_flight_pages.is_some_and(|set| set.contains(&identity.0.page_id)) {
                continue;
            }
            if exclude_macro_mounted && self.is_macro_mounted_fine_page(&identity.0, key, &members) {
                continue;
            }
            if !accept(&identity.0) {
                continue;
            }
            let Some(handle)=locator.page.upgrade() else {continue;};
            let page=handle.lock();
            if let Some(target) = target {
                let tier_rank = |storage: &StorageMedium| match storage {
                    StorageMedium::Device { .. } => 0u8,
                    StorageMedium::Host { .. } => 1,
                    StorageMedium::File { .. } => 2,
                };
                let source_rank = tier_rank(&key.location.storage);
                let target_rank = tier_rank(&target.location.storage);
                let already_backed = page.replicas.get(target).is_some_and(|entry| entry.public_allocation().is_some())
                    || (target_rank > source_rank
                        && page.replicas.iter().any(|(other, entry)| {
                            other.as_ref() != key
                                && entry.public_allocation().is_some()
                                && other.layout == target.layout
                                && other.location.endpoint == target.location.endpoint
                                && other.location.epoch == target.location.epoch
                                && tier_rank(&other.location.storage) >= target_rank
                        }));
                if already_backed {
                    continue;
                }
            }
            if let Some(entry)=page.unleased_replica(key).filter(|entry|entry._scan_membership.owns(&locator) && (target.is_none() || entry.metadata_published || self.metadata.is_none() || self.macro_page_policy().enabled())) {
                let ns = super::prefix_topology::PrefixNamespace::new(
                    identity.0.parameter.clone(),
                    identity.0.revision.clone(),
                    identity.0.schema.clone(),
                );
                let policy = self.match_policy_for(&identity.0.parameter).eviction_policy;
                if retiring
                    && !self.prefix_topology.can_evict_fine_page(
                        &ns,
                        identity.0.page_id,
                        &anchor_loc,
                        true,
                        policy,
                    )
                {
                    continue;
                }
                let (touched, frequency) = entry._scan_membership.heat.effective(entry.touched, entry._scan_membership.frequency);
                let (topo_touched, depth) = self
                    .prefix_topology
                    .node_touched_and_depth(&ns, identity.0.page_id)
                    .map(|(t, d)| (t.max(touched), d))
                    .unwrap_or((touched, 0));
                candidates.push((frequency.tier(entry._scan_membership.changes.epoch()), topo_touched, std::cmp::Reverse(depth), identity.0));
                if candidates.len()>limit {candidates.pop();}
            }
        }
        let leaves: Vec<PageIdentity> = candidates
            .into_sorted_vec()
            .into_iter()
            .map(|(_, _, _, page)| page)
            .collect();
        if !retiring || leaves.is_empty() {
            return leaves;
        }
        let mut out = Vec::with_capacity(limit);
        let mut seen: std::collections::HashSet<PageIdentity, ahash::RandomState> =
            std::collections::HashSet::with_capacity_and_hasher(limit, Default::default());
        for leaf in leaves {
            if out.len() >= limit {
                break;
            }
            if !seen.insert(leaf.clone()) {
                continue;
            }
            out.push(leaf.clone());
            let remaining = limit - out.len();
            if remaining == 0 {
                break;
            }
            let ns = super::prefix_topology::PrefixNamespace::new(
                leaf.parameter.clone(),
                leaf.revision.clone(),
                leaf.schema.clone(),
            );
            let policy = self.match_policy_for(&leaf.parameter).eviction_policy;
            let chain = self.prefix_topology.peel_tail_chain(
                &ns,
                leaf.page_id,
                &anchor_loc,
                true,
                policy,
                remaining + 1,
            );
            for &ancestor_pid in chain.iter().skip(1) {
                if out.len() >= limit {
                    break;
                }
                if in_flight_pages.is_some_and(|set| set.contains(&ancestor_pid)) {
                    break;
                }
                let ancestor = PageIdentity {
                    parameter: leaf.parameter.clone(),
                    revision: leaf.revision.clone(),
                    schema: leaf.schema.clone(),
                    component: leaf.component.clone(),
                    page_id: ancestor_pid,
                };
                if seen.contains(&ancestor) {
                    break;
                }
                if exclude_macro_mounted && self.is_macro_mounted_fine_page(&ancestor, key, &members) {
                    break;
                }
                if !accept(&ancestor) {
                    break;
                }
                let Ok(handle) = self.page(&ancestor, false) else {
                    break;
                };
                let eligible = handle.lock().unleased_replica(key).is_some();
                if !eligible {
                    break;
                }
                seen.insert(ancestor.clone());
                out.push(ancestor);
            }
        }
        out
    }
    pub(crate) unsafe fn prepare_remote_read(&self,allocations:&[Allocation],descriptor:crate::memory::RemoteDescriptor,channel:std::net::TcpStream)->Result<crate::memory::RemoteRead> {
        self.transport.prepare_remote_read(allocations,descriptor,channel)
    }
    pub(crate) unsafe fn prepare_remote_read_selected(&self,allocations:&[Allocation],descriptor:crate::memory::RemoteDescriptor,
        source_indices:&[usize],channel:std::net::TcpStream)->Result<crate::memory::RemoteRead> {
        self.transport.prepare_remote_read_selected(allocations,descriptor,source_indices,channel)
    }
    pub(crate) unsafe fn prepare_remote_read_packed(&self,allocation:&Allocation,slices:&[(usize,usize)],
        descriptor:crate::memory::RemoteDescriptor,channel:std::net::TcpStream)->Result<crate::memory::RemoteRead> {
        self.transport.prepare_remote_read_packed(allocation,slices,descriptor,channel)
    }
    pub(crate) unsafe fn prepare_remote_read_packed_selected(&self,allocation:&Allocation,slices:&[(usize,usize)],
        descriptor:crate::memory::RemoteDescriptor,source_indices:&[usize],channel:std::net::TcpStream)->Result<crate::memory::RemoteRead> {
        self.transport.prepare_remote_read_packed_selected(allocation,slices,descriptor,source_indices,channel)
    }
    pub(crate) fn prepare_completed_range_source(&self,read:&crate::global_param::request_refs::CompletedRangeRead)->Result<crate::memory::RemoteSource> {
        if !read.uses_store(self) {return Err(DataFlowError::Invalid("frozen ranges belong to another replica store".into()));}
        read.validate_read()?;
        let prepared=self.transport.prepare_remote_source(&read.rows().map(|row|row.allocation.clone()).collect::<Vec<_>>())?;
        read.validate_read()?;
        Ok(prepared)
    }
    pub(crate) fn remote_device_allowed(&self)->bool {self.transport.remote_device_allowed()}
    pub(crate) fn remote_protocol(&self)->Option<crate::transfer_engine::Protocol> {self.transport.remote_protocol()}
    pub(crate) fn remote_direct(&self,location:&Location)->Result<bool> {self.transport.remote_direct(location)}
    pub(crate) fn remote_direct_for(&self,location:&Location,allow_device:bool)->Result<bool> {
        if !allow_device && matches!(location.storage,crate::memory::StorageMedium::Device {..}) {return Ok(false);}
        self.remote_direct(location)
    }
    pub(crate) fn remote_needs_staging<'a>(&self,locations:impl IntoIterator<Item=&'a Location>,allow_device:bool)->Result<bool> {
        for location in locations {if !self.remote_direct_for(location,allow_device)? {return Ok(true);}}
        Ok(false)
    }
    #[cfg(test)]
    pub(crate) fn prepare_master_copy(&self,ranges:&[(Allocation,crate::core::memory::Access)])->Result<crate::memory::RemoteCopyLease> {
        self.transport.prepare_master_copy(ranges)
    }
    pub(crate) fn retain_copy_allocations(&self,allocations:&[Allocation],indices:&[usize])->Result<crate::memory::AllocationRetention> {
        self.transport.retain_allocations(allocations,indices)
    }
    pub(super) fn begin_local_copy_guards<'a>(
        &self,
        items: impl Iterator<Item = (&'a Location, usize)>,
    ) -> Vec<crate::global_param::tier_cost::InflightTransferGuard> {
        let mut bytes_by_tier = [0u64; crate::global_param::tier_cost::SourceTier::COUNT];
        for (src_loc, bytes) in items {
            let tier = crate::global_param::tier_cost::SourceTier::from_locality_and_storage(
                true,
                &src_loc.storage,
            );
            bytes_by_tier[tier.index()] = bytes_by_tier[tier.index()].saturating_add(bytes as u64);
        }
        let mut guards = Vec::new();
        for tier in crate::global_param::tier_cost::SourceTier::ALL {
            let total = bytes_by_tier[tier.index()];
            if total > 0 {
                guards.push(self.tier_cost_tracker.begin_transfer(tier, None, total));
            }
        }
        guards
    }
    pub(crate) async fn copy_allocations(&self,copies:&[(Allocation,Allocation)])->Completion {
        let mut guards = self.begin_local_copy_guards(copies.iter().map(|(s, _)| (&s.location, s.bytes)));
        let outcome = self.transport.clone().copy_replicas_async(copies.to_vec()).await;
        if matches!(outcome, Completion::Complete) {
            for g in &mut guards { g.mark_completed(); }
        }
        outcome
    }
    pub(crate) async fn copy_allocations_bounded(&self,copies:&[(Allocation,Allocation,usize)])->Completion {
        let mut guards = self.begin_local_copy_guards(copies.iter().map(|(s, _, b)| (&s.location, *b)));
        let outcome = self.transport.clone().copy_replicas_bounded_async(copies.to_vec()).await;
        if matches!(outcome, Completion::Complete) {
            for g in &mut guards { g.mark_completed(); }
        }
        outcome
    }
    pub(crate) async fn copy_allocations_sliced(&self,copies:&[(Allocation,usize,Allocation,usize,usize)])->Completion {
        let mut guards = self.begin_local_copy_guards(copies.iter().map(|(s, _, _, _, b)| (&s.location, *b)));
        let outcome = self.transport.clone().copy_replicas_sliced_async(copies.to_vec()).await;
        if matches!(outcome, Completion::Complete) {
            for g in &mut guards { g.mark_completed(); }
        }
        outcome
    }
    pub(crate) async fn copy_allocations_to_packed(&self, target: &Allocation, copies: &[(Allocation, usize, usize)]) -> Completion {
        let mut guards = self.begin_local_copy_guards(copies.iter().map(|(source, _, bytes)| (&source.location, *bytes)));
        let outcome = self.transport.clone().copy_replicas_to_packed_async(target.clone(), copies.to_vec()).await;
        if matches!(outcome, Completion::Complete) {
            for guard in &mut guards { guard.mark_completed(); }
        }
        outcome
    }
    pub(crate) fn defer_busy_allocations(&self, allocations: Vec<Allocation>) {
        if allocations.is_empty() {
            return;
        }
        self.deferred_releases.retain_busy(release::DeferredOwner::Staging {
            transport: self.transport.clone(),
            allocations,
        });
    }
    pub(crate) fn retain_quarantined_allocations(&self, allocations: Vec<Allocation>) {
        if allocations.is_empty() {
            return;
        }
        self.deferred_releases.retain_unknown(release::DeferredOwner::Staging {
            transport: self.transport.clone(),
            allocations,
        });
    }
    pub(crate) fn retain_unknown_source_readers(&self, sources: Vec<SourceLease>) {
        if sources.is_empty() {
            return;
        }
        self.deferred_releases.retain_unknown(release::DeferredOwner::SourceReaders(sources));
    }
    pub(crate) fn deferred_release_counts(&self) -> (usize, usize) {
        self.deferred_releases.counts()
    }
    pub(crate) async fn prepare_allocation_remote_source(
        &self,
        allocations: &[Allocation],
        allow_device: bool,
        staging_location: Option<&Location>,
    ) -> Result<(crate::memory::RemoteSource, Option<StagingBuffers>)> {
        let needs_staging =
            self.remote_needs_staging(allocations.iter().map(|alloc| &alloc.location), allow_device)?;
        let (mut source, staging) = if needs_staging {
            let stage_loc = staging_location.ok_or_else(|| {
                DataFlowError::Invalid("remote source export requires registered Host staging".into())
            })?;
            let sizes: Vec<usize> = allocations.iter().map(|alloc| alloc.bytes).collect();
            let mut staging = self.reserve_staging(stage_loc, &sizes)?;
            let copies: Vec<(Allocation, Allocation)> = allocations
                .iter()
                .cloned()
                .zip(staging.allocations().iter().cloned())
                .collect();
            staging.copy_from_allocations(copies).await?;
            let prepared = staging.source()?;
            (prepared, Some(staging))
        } else {
            (self.transport.prepare_remote_source(allocations)?, None)
        };
        source.verify_before_export().await?;
        Ok((source, staging))
    }
    pub(crate) fn map_pool(&self,location:&crate::memory::Location)->Result<crate::memory::PoolMapping> {self.transport.map_pool(location)}
    pub(crate) fn capacity_events(&self) -> Option<Arc<crate::memory::CapacityEvents>> { self.transport.capacity_events() }
    pub fn new(transport: Arc<dyn Transport>) -> Self {
        Self::with_metadata(transport, None)
    }
    pub fn with_metadata(transport: Arc<dyn Transport>, metadata: Option<Arc<dyn ReplicaMetadata>>) -> Self {
        Self { deferred_releases:Arc::default(),reclaim_indexes:Mutex::default(),reclaim_inflight:Mutex::default(),macro_policy:parking_lot::RwLock::new(macro_page::MacroPagePolicy::from_env()),macro_directory:macro_page::MacroDirectory::default(),prefix_topology:Arc::default(),matching_policies:parking_lot::RwLock::default(),source_tier_cache:crate::global_param::tier_cost::SourceDescriptorCache::default(),tier_cost_tracker:Arc::default(),primary_l1_locations:parking_lot::RwLock::new(std::collections::HashSet::with_hasher(ahash::RandomState::new())),replica_index:Mutex::default(),replica_index_epoch:std::sync::atomic::AtomicU64::new(0),peer_device_pool_cache:parking_lot::RwLock::new((0,None,HashMap::with_hasher(ahash::RandomState::new()))),layout_plans:std::sync::OnceLock::new(),layouts:parking_lot::RwLock::new(HashMap::with_hasher(ahash::RandomState::new())),compiled_layout_intern:parking_lot::RwLock::new(HashMap::with_hasher(ahash::RandomState::new())),layout_count:std::sync::atomic::AtomicUsize::new(0),reshard_selection_cache:parking_lot::RwLock::new((0,HashMap::with_hasher(ahash::RandomState::new()))),replica_id_cache:parking_lot::RwLock::new(HashMap::with_hasher(ahash::RandomState::new())),handoff_protections:session_protection::HandoffProtections::default(),pre_exported_handoff_pages:Mutex::default(),preloaded_remote_handoffs:Mutex::default(),preloaded_remote_count:std::sync::atomic::AtomicUsize::new(0),staged_reservations:Mutex::default(),staged_sources:Mutex::default(),publication_cursor:Mutex::default(),authority: Arc::new(()), pages: (0..64).map(|_| Mutex::new(PageDirectory::default())).collect(), transport, metadata, external_kv: std::sync::OnceLock::new(), pending_request_external_flushes: Mutex::default() }
    }
    pub(crate) fn cached_replica_id_and_epoch(&self, key: &ReplicaKey) -> Result<(Arc<str>, Arc<str>)> {
        if let Some(cached) = self.replica_id_cache.read().get(key) {
            return Ok((cached.0.clone(), cached.1.clone()));
        }
        key.validate()?;
        let id = crate::global_param::metadata::redis::PublishedReplica::id_for(key)?;
        let epoch: Arc<str> = key.location.epoch.to_string().into();
        let mut cache = self.replica_id_cache.write();
        if cache.len() >= 16_384 {
            cache.clear();
        }
        cache.insert(key.clone(), (id.clone(), epoch.clone()));
        Ok((id, epoch))
    }
    pub fn macro_page_policy(&self) -> macro_page::MacroPagePolicy {
        *self.macro_policy.read()
    }
    pub fn set_macro_page_policy(&self, policy: macro_page::MacroPagePolicy) {
        *self.macro_policy.write() = policy;
    }
    pub fn macro_directory(&self) -> &macro_page::MacroDirectory {
        &self.macro_directory
    }
    pub fn prefix_topology(&self) -> &Arc<super::prefix_topology::PrefixTopology> {
        &self.prefix_topology
    }
    pub fn source_tier_cache(&self) -> &crate::global_param::tier_cost::SourceDescriptorCache {
        &self.source_tier_cache
    }
    pub fn tier_cost_tracker(&self) -> &Arc<crate::global_param::tier_cost::RuntimeTierCostTracker> {
        &self.tier_cost_tracker
    }
    pub fn record_compute_observation(
        &self,
        parameter: &str,
        prefix_tokens: usize,
        extend_tokens: usize,
        compute_us: f64,
        active_inflight: usize,
    ) {
        self.tier_cost_tracker.record_compute_observation(
            parameter,
            prefix_tokens,
            extend_tokens,
            compute_us,
            active_inflight,
        );
    }
    pub fn tier_cost_snapshot(
        &self,
        parameter: Option<&str>,
    ) -> crate::global_param::tier_cost::RuntimeCostSnapshot {
        let cfg = parameter
            .map(|p| self.match_policy_for(p).prefix_cost)
            .unwrap_or_default();
        self.tier_cost_tracker.snapshot(&cfg)
    }
    pub fn set_matching_config(&self, config: crate::global_param::policy::MatchingConfig) {
        *self.matching_policies.write() = config.parameters;
        self.reshard_selection_cache.write().1.clear();
    }
    pub fn set_parameter_match_policy(
        &self,
        parameter: impl Into<String>,
        policy: crate::global_param::policy::MatchPolicy,
    ) {
        self.matching_policies.write().insert(parameter.into(), policy);
        self.reshard_selection_cache.write().1.clear();
    }
    pub fn match_policy_for(&self, parameter: &str) -> crate::global_param::policy::MatchPolicy {
        self.matching_policies
            .read()
            .get(parameter)
            .copied()
            .unwrap_or_default()
    }
    pub(crate) fn anchor_location_for(&self, location: &Location) -> Location {
        self.transport
            .aligned_group_locations(location)
            .unwrap_or_default()
            .into_iter()
            .min()
            .unwrap_or_else(|| location.clone())
    }
    /// Mark `location` as an active primary L1 pool (which may reside on GPU/NPU
    /// `Device` or CPU `Host` for Hi-Sparse heterogeneous layer placement).
    pub fn register_primary_l1_location(&self, location: &Location) {
        self.primary_l1_locations.write().insert(location.clone());
    }
    pub fn unregister_primary_l1_locations(&self, locations: &[Location]) {
        if locations.is_empty() {
            return;
        }
        let mut guard = self.primary_l1_locations.write();
        for location in locations {
            guard.remove(location);
        }
    }
    /// Return whether `location` belongs to an active L1 primary tier (explicitly
    /// registered primary pool, a `Device` pool, or bound in the same unified
    /// aligned slot group as a primary / `Device` pool — e.g. Hi-Sparse CPU+GPU L1).
    pub fn is_primary_l1_location(&self, location: &Location) -> bool {
        if matches!(location.storage, StorageMedium::Device { .. }) {
            return true;
        }
        {
            let guard = self.primary_l1_locations.read();
            if guard.contains(location) {
                return true;
            }
            if let Ok(members) = self.transport.aligned_group_locations(location) {
                if members.iter().any(|member| {
                    matches!(member.storage, StorageMedium::Device { .. })
                        || guard.contains(member)
                }) {
                    return true;
                }
            }
        }
        false
    }
    pub fn pool_tier_role(&self, location: &Location) -> crate::global_param::tier_cost::PoolTierRole {
        if self.is_primary_l1_location(location) {
            crate::global_param::tier_cost::PoolTierRole::PrimaryL1
        } else {
            crate::global_param::tier_cost::PoolTierRole::ColdTier
        }
    }
    /// True if `location` or any member of its unified aligned slot group is a
    /// `Device` pool (so heterogeneous `[Host, Device]` L1 groups still yield to
    /// foreground accelerator compute even when the lexicographic anchor is Host).
    pub fn aligned_group_has_device(&self, location: &Location) -> bool {
        if matches!(location.storage, StorageMedium::Device { .. }) {
            return true;
        }
        self.transport
            .aligned_group_locations(location)
            .unwrap_or_default()
            .iter()
            .any(|member| matches!(member.storage, StorageMedium::Device { .. }))
    }
    pub(crate) fn mark_pages_resident_in_topology(
        &self,
        rows: &[(PageIdentity, ReplicaKey)],
    ) {
        self.mark_pages_resident_in_topology_refs(rows.iter().map(|(page, key)| (page, key)), rows.len());
    }
    pub(crate) fn mark_pages_resident_in_topology_refs<'a>(
        &self,
        rows: impl Iterator<Item = (&'a PageIdentity, &'a ReplicaKey)>,
        capacity_hint: usize,
    ) {
        let mut anchor_cache: HashMap<&'a Location, Location, ahash::RandomState> =
            HashMap::with_hasher(ahash::RandomState::default());
        let mut grouped: HashMap<(&'a str, &'a str, &'a str, Location), (super::prefix_topology::PrefixNamespace, Vec<u64>), ahash::RandomState> =
            HashMap::with_hasher(ahash::RandomState::default());
        let mut single_fast: Option<(&'a str, &'a str, &'a str, Location, super::prefix_topology::PrefixNamespace, Vec<u64>)> = None;
        for (page, key) in rows {
            let anchor = if let Some(cached) = anchor_cache.get(&key.location) {
                cached
            } else {
                let resolved = self.anchor_location_for(&key.location);
                anchor_cache.entry(&key.location).or_insert(resolved)
            };
            if let Some((param, rev, schema, ref fast_anchor, _, ref mut ids)) = single_fast {
                if param == page.parameter.as_ref()
                    && rev == page.revision.as_ref()
                    && schema == page.schema.as_ref()
                    && fast_anchor == anchor
                {
                    ids.push(page.page_id);
                    continue;
                }
            } else if grouped.is_empty() {
                let ns = super::prefix_topology::PrefixNamespace::new(
                    page.parameter.clone(),
                    page.revision.clone(),
                    page.schema.clone(),
                );
                let mut ids = Vec::with_capacity(capacity_hint.min(256));
                ids.push(page.page_id);
                single_fast = Some((
                    page.parameter.as_ref(),
                    page.revision.as_ref(),
                    page.schema.as_ref(),
                    anchor.clone(),
                    ns,
                    ids,
                ));
                continue;
            }
            if let Some((param, rev, schema, fast_anchor, fast_ns, fast_ids)) = single_fast.take() {
                grouped.insert((param, rev, schema, fast_anchor), (fast_ns, fast_ids));
            }
            grouped
                .entry((page.parameter.as_ref(), page.revision.as_ref(), page.schema.as_ref(), anchor.clone()))
                .or_insert_with(|| {
                    (
                        super::prefix_topology::PrefixNamespace::new(
                            page.parameter.clone(),
                            page.revision.clone(),
                            page.schema.clone(),
                        ),
                        Vec::new(),
                    )
                })
                .1
                .push(page.page_id);
        }
        if let Some((_, _, _, anchor, ns, mut page_ids)) = single_fast {
            page_ids.sort_unstable();
            page_ids.dedup();
            self.prefix_topology.mark_resident_batch(&ns, &page_ids, &anchor);
        } else {
            for ((_, _, _, anchor), (ns, mut page_ids)) in grouped {
                page_ids.sort_unstable();
                page_ids.dedup();
                self.prefix_topology.mark_resident_batch(&ns, &page_ids, &anchor);
            }
        }
    }
    /// Refresh both unified prefix-topology ancestor heat and `MacroDirectory`
    /// block LRU timestamps on read hits (ensuring root blocks stay hotter than tails).
    pub(crate) fn record_prefix_hit(
        &self,
        namespace: &super::prefix_topology::PrefixNamespace,
        anchor_location: &Location,
        hit_page_ids: &[u64],
    ) {
        if hit_page_ids.is_empty() {
            return;
        }
        let now = std::time::Instant::now();
        self.prefix_topology.touch_prefix(namespace, hit_page_ids, now);
        if self.macro_page_policy().enabled() {
            let scope = macro_page::MacroScope {
                parameter: namespace.parameter.clone(),
                revision: namespace.revision.clone(),
                schema: namespace.schema.clone(),
                anchor_location: anchor_location.clone(),
            };
            self.macro_directory
                .touch_fine_pages_batch(&scope, hit_page_ids, now);
        }
    }

    /// Acquire ready local replicas, optionally allowing a zero-copy in-place
    /// local Host replica when `allow_in_place_host` is enabled for a Device
    /// target (Hi-Sparse CPU+GPU co-resident KV).
    pub(crate) fn acquire_available_or_in_place_batch(
        &self,
        rows: &[(PageIdentity, ReplicaKey)],
        allow_in_place_host: bool,
    ) -> Result<Vec<Option<ReplicaLease>>> {
        let mut leases = self.acquire_available_batch(rows)?;
        if !allow_in_place_host {
            return Ok(leases);
        }
        for ((page, target), slot) in rows.iter().zip(leases.iter_mut()) {
            if slot.is_some() {
                continue;
            }
            if !matches!(target.location.storage, StorageMedium::Device { .. }) {
                continue;
            }
            let Ok(handle) = self.page(page, false) else {
                continue;
            };
            let mut guard = handle.lock();
            let candidate_key = guard
                .replicas
                .iter()
                .find_map(|(rk, entry)| {
                    let is_local_host = rk.location.endpoint == target.location.endpoint
                        && rk.location.epoch == target.location.epoch
                        && rk.layout == target.layout
                        && matches!(rk.location.storage, StorageMedium::Host { .. });
                    (is_local_host
                        && entry.phase() == ReplicaPhase::Ready
                        && entry.publication_owner.is_none()
                        && entry.allocation.is_some())
                    .then(|| rk.as_ref().clone())
                });
            if let Some(host_key) = candidate_key {
                if let Ok(host_lease) = self.lease_and_access(&handle, &mut guard, &host_key) {
                    *slot = Some(host_lease);
                }
            }
        }
        Ok(leases)
    }
    pub(crate) fn independent_publication(&self)->bool {
        self.metadata.as_ref().is_some_and(|metadata|metadata.independent_publication())
    }
    pub(crate) fn has_shared_metadata(&self) -> bool {
        self.metadata.as_ref().is_some_and(|metadata|metadata.has_remote_handoff())
    }
    /// True when this MM hosts another independent device pool on a different
    /// GPU outside `location`'s aligned slot group (e.g. single-node shared-MM
    /// Prefill+Decode where local GPU-to-GPU handoff skips TCP preload).
    pub(crate) fn has_peer_device_pool(&self, location: &Location) -> bool {
        let crate::memory::StorageMedium::Device { device: self_dev } = location.storage else {
            return false;
        };
        let epoch = self.replica_index_epoch.load(std::sync::atomic::Ordering::Acquire);
        {
            let cache = self.peer_device_pool_cache.read();
            if cache.0 == epoch {
                if let Some(&cached) = cache.2.get(location) {
                    return cached;
                }
            }
        }
        let aligned = self.transport.aligned_group_locations(location).unwrap_or_default();
        let (found, observed_epoch) = {
            let index = self.replica_index.lock();
            let current_epoch = self.replica_index_epoch.load(std::sync::atomic::Ordering::Acquire);
            let found = index.keys().any(|other| {
                matches!(other.storage, crate::memory::StorageMedium::Device { device } if device != self_dev)
                    && !aligned.contains(other)
            });
            (found, current_epoch)
        };
        let mut cache = self.peer_device_pool_cache.write();
        if cache.0 < observed_epoch {
            cache.0 = observed_epoch;
            cache.1 = None;
            cache.2.clear();
        }
        if cache.0 == observed_epoch {
            cache.2.insert(location.clone(), found);
        }
        found
    }
    /// True when this MM hosts at least two independent device pools on
    /// distinct GPUs outside each other's aligned slot group (e.g. shared-MM
    /// 1P1D, as opposed to single-role TP2 whose GPUs share one aligned group).
    pub(crate) fn has_any_peer_device_pool(&self) -> bool {
        let epoch = self.replica_index_epoch.load(std::sync::atomic::Ordering::Acquire);
        {
            let cache = self.peer_device_pool_cache.read();
            if cache.0 == epoch {
                if let Some(cached) = cache.1 {
                    return cached;
                }
            }
        }
        let (device_locs, observed_epoch): (Vec<(u32, Location)>, u64) = {
            let index = self.replica_index.lock();
            let current_epoch = self.replica_index_epoch.load(std::sync::atomic::Ordering::Acquire);
            let locs = index
                .keys()
                .filter_map(|loc| match loc.storage {
                    crate::memory::StorageMedium::Device { device } => Some((device, loc.clone())),
                    _ => None,
                })
                .collect();
            (locs, current_epoch)
        };
        let mut found = false;
        'outer: for (i, (dev_a, loc_a)) in device_locs.iter().enumerate() {
            let aligned = self.transport.aligned_group_locations(loc_a).unwrap_or_default();
            for (dev_b, loc_b) in &device_locs[i + 1..] {
                if dev_a != dev_b && !aligned.contains(loc_b) {
                    found = true;
                    break 'outer;
                }
            }
        }
        let mut cache = self.peer_device_pool_cache.write();
        if cache.0 < observed_epoch {
            cache.0 = observed_epoch;
            cache.1 = None;
            cache.2.clear();
        }
        if cache.0 == observed_epoch {
            cache.1 = Some(found);
        }
        found
    }
    /// True when publications into `location` can be consumed by another local
    /// role on this same MM daemon (either another GPU device pool for device
    /// KV pools, or a shared Host pool such as `sequence_checkpoint` on a
    /// multi-GPU shared-MM PD daemon).
    pub(crate) fn has_peer_handoff_pool(&self, location: &Location) -> bool {
        match location.storage {
            crate::memory::StorageMedium::Device { .. } => self.has_peer_device_pool(location),
            crate::memory::StorageMedium::Host { .. } => self.has_any_peer_device_pool(),
            _ => false,
        }
    }
    pub(crate) fn retain_request_pages(self:&Arc<Self>,scope:&Arc<crate::lifecycle::RequestScope>,pages:&[PageIdentity])->Result<()> {
        if let Some(metadata)=&self.metadata {metadata.retain_request_pages(scope,self,pages)?;}Ok(())
    }
    pub(crate) fn retain_request_pages_lazy(self:&Arc<Self>,scope:&Arc<crate::lifecycle::RequestScope>,
        page_count:usize,mut pages:impl FnMut()->Vec<PageIdentity>)->Result<()> {
        if let Some(metadata)=&self.metadata {metadata.retain_request_pages_lazy(scope,self,page_count,&mut pages)?;}Ok(())
    }
    pub(crate) fn retain_request_pages_compact(
        self:&Arc<Self>,
        scope:&Arc<crate::lifecycle::RequestScope>,
        templates:&[PageIdentity],
        ids:&[u64],
        ids_unique:bool,
        mut resolved:impl FnMut(usize,usize)->Option<ResolvedPageHandle>,
    )->Result<()> {
        if let Some(metadata)=&self.metadata {
            metadata.retain_request_pages_compact(scope,self,templates,ids,ids_unique,&mut resolved)?;
        }
        Ok(())
    }

    fn create_page_cached_policy(&self,identity:&PageIdentity,_last_frozen:&mut Option<Arc<str>>)->Result<PageHandle> {
        identity.validate()?;
        let directory=&self.pages[page_shard(identity.page_id,self.pages.len())];
        let events=self.capacity_events();
        directory.lock().get(identity,true,&self.authority,&events)
    }
    fn index_pool(&self,key:&ReplicaKey)->ReplicaPoolIndex {
        let pool={
            let mut pools=self.replica_index.lock();
            let before = pools.len();
            let pool = pools.entry(key.location.clone()).or_default().clone();
            if pools.len() != before {
                self.replica_index_epoch.fetch_add(1, std::sync::atomic::Ordering::Release);
            }
            pool
        };
        if pool.changes.configured() && pool.first_key.get().is_some_and(|cached| cached.as_ref() == key) {
            return pool;
        }
        self.ensure_pool_indexed(&pool, key);
        pool
    }
    fn ensure_pool_indexed(&self, pool: &ReplicaPoolIndex, key: &ReplicaKey) -> Arc<ReplicaKey> {
        let cold={
            let mut inventory=pool.inventory.lock();
            inventory.scans.entry(key.clone()).or_default();
            inventory.rows.capacity()==0
        };
        if cold || !pool.changes.configured() {if let Ok(usage)=self.transport.pool_usage(&key.location) {
            pool.changes.configure(usage.capacity);
            if cold {
                let used=usage.capacity.saturating_sub(usage.available);
                let mut inventory=pool.inventory.lock();
                if inventory.rows.capacity()<used {let additional=used.saturating_sub(inventory.rows.len());inventory.rows.reserve(additional);}
            }
        }}
        let shared = Arc::new(key.clone());
        if pool.first_key.get().is_none() {
            let _ = pool.first_key.set(shared.clone());
        }
        shared
    }
    pub(super) fn index_pools_batch<'a>(
        &self,
        rows: &'a [(PageIdentity, ReplicaKey, Allocation)],
        capacity_hint: usize,
    ) -> ahash::AHashMap<&'a ReplicaKey, (ReplicaPoolIndex, Arc<ReplicaKey>)> {
        self.index_pools_batch_keys(rows.iter().map(|(_, key, _)| key), capacity_hint)
    }
    pub(super) fn index_pools_batch_keys<'a>(
        &self,
        keys: impl Iterator<Item = &'a ReplicaKey>,
        capacity_hint: usize,
    ) -> ahash::AHashMap<&'a ReplicaKey, (ReplicaPoolIndex, Arc<ReplicaKey>)> {
        let mut unique_keys: Vec<&'a ReplicaKey> = Vec::with_capacity(capacity_hint);
        let mut seen: ahash::AHashSet<&'a ReplicaKey> = ahash::AHashSet::with_capacity(capacity_hint);
        for key in keys {
            if seen.insert(key) {
                unique_keys.push(key);
            }
        }
        let pools_resolved: Vec<(&'a ReplicaKey, ReplicaPoolIndex)> = {
            let mut pools = self.replica_index.lock();
            let before = pools.len();
            let mut resolved = Vec::with_capacity(unique_keys.len());
            for key in unique_keys {
                let pool = match pools.get(&key.location) {
                    Some(existing) => existing.clone(),
                    None => pools.entry(key.location.clone()).or_default().clone(),
                };
                resolved.push((key, pool));
            }
            if pools.len() != before {
                self.replica_index_epoch.fetch_add(1, std::sync::atomic::Ordering::Release);
            }
            resolved
        };
        let mut indexes = ahash::AHashMap::with_capacity(pools_resolved.len());
        for (key, pool) in pools_resolved {
            let shared_key = if pool.changes.configured() {
                if let Some(cached) = pool.first_key.get().filter(|cached| cached.as_ref() == key) {
                    cached.clone()
                } else {
                    self.ensure_pool_indexed(&pool, key)
                }
            } else {
                self.ensure_pool_indexed(&pool, key)
            };
            indexes.insert(key, (pool, shared_key));
        }
        indexes
    }
    fn index_replica(&self,key:&ReplicaKey,page:&PageHandle)->ReplicaIndexMembership {
        self.index_pool(key).membership(Arc::new(key.clone()),page)
    }

    fn page(&self, identity: &PageIdentity, create: bool) -> Result<PageHandle> {
        identity.validate()?;
        let directory=&self.pages[page_shard(identity.page_id,self.pages.len())];
        if !create {
            return directory.lock().get(identity,false,&self.authority,&None);
        }
        let events=self.capacity_events();
        directory.lock().get(identity,true,&self.authority,&events)
    }

    /// Derived physical-slot locators only. Canonical entries and the transport
    /// remain the authorities; callers retain/validate these exact capabilities
    /// before IO or retirement. No index lock is held while acquiring Page locks.
    pub(super) fn slot_records(&self,identity:&PageIdentity,key:&ReplicaKey)->Result<Vec<(PageIdentity,ReplicaKey,Allocation)>> {
        self.slot_records_checked(identity,key,false,true)
    }
    #[cfg(test)]
    fn idle_slot_records(&self,identity:&PageIdentity,key:&ReplicaKey)->Result<Vec<(PageIdentity,ReplicaKey,Allocation)>> {
        self.slot_records_checked(identity,key,true,false)
    }
    fn idle_slot_records_with_handles(&self,identity:&PageIdentity,key:&ReplicaKey,allow_protected:bool)->Result<Vec<(PageIdentity,Arc<ReplicaKey>,Arc<Allocation>,PageHandle)>> {
        self.slot_records_checked_with_handles(identity,key,true,allow_protected)
    }
    pub(super) fn resolve_slot_member_inventories(&self,location:&Location)->Result<Vec<(Location,PhysicalSlotIndex)>> {
        let mut members=self.aligned_locations(location)?;
        if members.is_empty() {members.push(location.clone());}
        let pools=self.replica_index.lock();
        members.into_iter().map(|member| {
            let inv=pools.get(&member).map(|pool|pool.inventory.clone())
                .ok_or_else(||DataFlowError::Busy("slot member inventory unavailable".into()))?;
            Ok((member,inv))
        }).collect()
    }
    pub(super) fn idle_slot_records_with_inventories(&self,identity:&PageIdentity,key:&ReplicaKey,
        member_inventories:&[(Location,PhysicalSlotIndex)],allow_protected:bool)->Result<Vec<(PageIdentity,Arc<ReplicaKey>,Arc<Allocation>,PageHandle)>> {
        self.slot_records_with_inventories(identity,key,member_inventories,true,allow_protected)
    }
    pub(super) fn idle_slot_records_batch_with_inventories(
        &self,
        queries: &[(&PageIdentity, bool)],
        key: &ReplicaKey,
        member_inventories: &[(Location, PhysicalSlotIndex)],
    ) -> Vec<Option<Vec<(PageIdentity, Arc<ReplicaKey>, Arc<Allocation>, PageHandle)>>> {
        let mut results: Vec<Option<Vec<(PageIdentity, Arc<ReplicaKey>, Arc<Allocation>, PageHandle)>>> =
            vec![None; queries.len()];
        if queries.is_empty() {
            return results;
        }
        let mut active: Vec<(usize, Arc<Allocation>)> = Vec::with_capacity(queries.len());
        for (query_idx, &(identity, _)) in queries.iter().enumerate() {
            let Ok(anchor) = self.page(identity, false) else { continue; };
            let allocation = anchor
                .lock()
                .replicas
                .get(key)
                .and_then(|entry| entry.allocation.clone());
            if let Some(allocation) = allocation {
                active.push((query_idx, allocation));
            }
        }
        if active.is_empty() {
            return results;
        }
        let mut outputs: Vec<Vec<(PageIdentity, Arc<ReplicaKey>, Arc<Allocation>, PageHandle)>> =
            (0..active.len())
                .map(|_| Vec::with_capacity(member_inventories.len()))
                .collect();
        let mut failed = vec![false; active.len()];
        let mut alive = active.len();
        let mut per_query_rows = Vec::with_capacity(active.len());
        for (member, index) in member_inventories {
            if alive == 0 {
                break;
            }
            per_query_rows.clear();
            {
                let guard = index.lock();
                for (pos, &(_, ref allocation)) in active.iter().enumerate() {
                    if failed[pos] {
                        per_query_rows.push((None, Vec::new()));
                        continue;
                    }
                    let entry = match guard.rows.get(&allocation.slot) {
                        None => (None, Vec::new()),
                        Some(slot_rows) if slot_rows.len() == 1 => {
                            let (row_key, locator) = slot_rows.iter().next().unwrap();
                            (Some((row_key.clone(), locator.clone())), Vec::new())
                        }
                        Some(slot_rows) => (
                            None,
                            slot_rows
                                .iter()
                                .map(|(row_key, locator)| (row_key.clone(), locator.clone()))
                                .collect::<Vec<_>>(),
                        ),
                    };
                    per_query_rows.push(entry);
                }
            }
            for (pos, (single_row, multi_rows)) in per_query_rows.drain(..).enumerate() {
                if failed[pos] {
                    continue;
                }
                let (query_idx, ref allocation) = active[pos];
                let (identity, allow_protected) = queries[query_idx];
                let output = &mut outputs[pos];
                let before = output.len();
                let mut ok = true;
                for ((_, replica), locator) in single_row.into_iter().chain(multi_rows) {
                    let Some(handle) = locator.page.upgrade() else { continue; };
                    let id = &handle.identity;
                    let page = handle.state.lock();
                    let entry = if !allow_protected
                        && handle.protection_count.load(std::sync::atomic::Ordering::Acquire) != 0
                    {
                        None
                    } else {
                        page.replicas
                            .get(&replica)
                            .filter(|entry| entry.readers() == 0 && entry.public_allocation().is_some())
                    };
                    let Some(entry) = entry else { continue; };
                    if !entry._scan_membership.owns(&locator) { continue; }
                    let Some(current) = entry.allocation.as_ref() else { continue; };
                    if current.slot != allocation.slot { continue; }
                    if &replica.location == member
                        && current.generation < allocation.generation
                        && entry.phase() == ReplicaPhase::Removing
                    {
                        continue;
                    }
                    if &replica.location != member
                        || current.generation != allocation.generation
                        || id.parameter != identity.parameter
                        || id.revision != identity.revision
                        || id.schema != identity.schema
                        || id.page_id != identity.page_id
                    {
                        ok = false;
                        break;
                    }
                    let current_alloc = current.clone();
                    drop(page);
                    output.push((id.clone(), replica, current_alloc, handle));
                }
                if !ok || output.len() != before + 1 {
                    failed[pos] = true;
                    alive -= 1;
                    output.clear();
                }
            }
        }
        for (pos, output) in outputs.into_iter().enumerate() {
            if failed[pos] {
                continue;
            }
            let (query_idx, ref allocation) = active[pos];
            let (identity, _) = queries[query_idx];
            if output.iter().any(|(id, replica, current, _)| {
                id == identity
                    && replica.as_ref() == key
                    && current.as_ref() == allocation.as_ref()
            }) {
                results[query_idx] = Some(output);
            }
        }
        results
    }
    fn slot_records_checked(&self,identity:&PageIdentity,key:&ReplicaKey,idle:bool,allow_protected:bool)->Result<Vec<(PageIdentity,ReplicaKey,Allocation)>> {
        Ok(self.slot_records_checked_with_handles(identity,key,idle,allow_protected)?.into_iter().map(|(id,key,allocation,_)|(id,key.as_ref().clone(),allocation.as_ref().clone())).collect())
    }
    fn slot_records_checked_with_handles(&self,identity:&PageIdentity,key:&ReplicaKey,idle:bool,allow_protected:bool)->Result<Vec<(PageIdentity,Arc<ReplicaKey>,Arc<Allocation>,PageHandle)>> {
        let member_inventories=self.resolve_slot_member_inventories(&key.location)?;
        self.slot_records_with_inventories(identity,key,&member_inventories,idle,allow_protected)
    }
    pub(super) fn slot_records_with_inventories(&self,identity:&PageIdentity,key:&ReplicaKey,
        member_inventories:&[(Location,PhysicalSlotIndex)],idle:bool,allow_protected:bool)->Result<Vec<(PageIdentity,Arc<ReplicaKey>,Arc<Allocation>,PageHandle)>> {
        let anchor=self.page(identity,false)?;
        let allocation=anchor.lock().replicas.get(key).and_then(|entry|entry.allocation.clone())
            .ok_or_else(||DataFlowError::NotFound("slot anchor".into()))?;
        let mut output=Vec::with_capacity(member_inventories.len());
        for (member,index) in member_inventories {
            let (single_row, multi_rows) = {
                let guard = index.lock();
                match guard.rows.get(&allocation.slot) {
                    None => (None, Vec::new()),
                    Some(slot_rows) if slot_rows.len() == 1 => {
                        let (key, row) = slot_rows.iter().next().unwrap();
                        (Some((key.clone(), row.clone())), Vec::new())
                    }
                    Some(slot_rows) => (
                        None,
                        slot_rows.iter().map(|(key, row)| (key.clone(), row.clone())).collect::<Vec<_>>(),
                    ),
                }
            };
            let before=output.len();
            for ((_,replica),locator) in single_row.into_iter().chain(multi_rows) {
                let Some(handle)=locator.page.upgrade() else {continue;};
                let id=&handle.identity;
                let page=handle.state.lock();
                // Cached reclaim ordering may predate a new reader, session
                // pin or Removing transition. Only reclaim selection requires
                // idle members; explicit retirement still resolves all states.
                let entry=if idle {
                    if !allow_protected && handle.protection_count.load(std::sync::atomic::Ordering::Acquire)!=0 {None}
                    else {page.replicas.get(&replica).filter(|entry|entry.readers()==0 && entry.public_allocation().is_some())}
                } else {page.replicas.get(&replica)};
                let Some(entry)=entry else {continue;};
                if !entry._scan_membership.owns(&locator) {continue;}
                let Some(current)=entry.allocation.as_ref() else {continue;};
                if current.slot!=allocation.slot {continue;}
                // Physical free precedes canonical Removing-record settlement.
                // The allocator may already have issued this slot's next
                // generation while the old locator is still present. Only a
                // retiring older incarnation is irrelevant to this lookup;
                // same/newer generations and every live identity still fence it.
                if &replica.location==member && current.generation<allocation.generation
                    && entry.phase()==ReplicaPhase::Removing {continue;}
                if &replica.location!=member || current.generation!=allocation.generation
                    || id.parameter!=identity.parameter || id.revision!=identity.revision || id.schema!=identity.schema || id.page_id!=identity.page_id {
                    return Err(DataFlowError::Busy("slot member incarnation changed".into()));
                }
                let current_alloc = current.clone();
                drop(page);
                output.push((id.clone(),replica,current_alloc,handle));
            }
            if output.len()!=before+1 {return Err(DataFlowError::Busy("slot member coverage incomplete".into()));}
        }
        if !output.iter().any(|(id,replica,current,_)|id==identity && replica.as_ref()==key && current.as_ref()==allocation.as_ref()) {
            return Err(DataFlowError::Busy("slot anchor changed during lookup".into()));
        }
        Ok(output)
    }

    fn lease(&self, handle: &PageHandle, page: &mut Page, key: &ReplicaKey) -> Result<ReplicaLease> {
        let entry = page.replicas.get_mut(key).ok_or_else(|| DataFlowError::NotFound("replica".into()))?;
        if entry.phase() != ReplicaPhase::Ready || entry.publication_owner.is_some() { return Err(DataFlowError::Busy("replica is not public ready".into())); }
        entry.references().acquire()?;
        Ok(ReplicaLease { page: handle.clone(), key: entry._scan_membership.key.clone(),
            allocation: entry.allocation.clone().expect("ready allocation"), heat: entry._scan_membership.heat.clone(), session:std::sync::OnceLock::new(),column_gate:None,transport: self.transport.clone() })
    }
    fn lease_and_access(&self, handle: &PageHandle, page: &mut Page, key: &ReplicaKey) -> Result<ReplicaLease> {
        let entry = page.replicas.get_mut(key).ok_or_else(|| DataFlowError::NotFound("replica".into()))?;
        if entry.phase() != ReplicaPhase::Ready || entry.publication_owner.is_some() { return Err(DataFlowError::Busy("replica is not public ready".into())); }
        entry.references().acquire()?;
        entry.record_access();
        Ok(ReplicaLease { page: handle.clone(), key: entry._scan_membership.key.clone(),
            allocation: entry.allocation.clone().expect("ready allocation"), heat: entry._scan_membership.heat.clone(), session:std::sync::OnceLock::new(),column_gate:None,transport: self.transport.clone() })
    }

    fn pin_replica(&self,identity:&PageIdentity,key:&ReplicaKey)->Result<ReplicaLease> {
        let handle=self.page(identity,false)?;let mut page=handle.lock();self.lease(&handle,&mut page,key)
    }

    pub(crate) fn shared_copy(&self,identity:&PageIdentity,key:&ReplicaKey)->Option<(Arc<crate::global_param::transfers::SequenceFence>,usize)> {
        let handle=self.page(identity,false).ok()?;let page=handle.lock();let entry=page.replicas.get(key)?;
        if !matches!(entry.phase(),ReplicaPhase::Writing|ReplicaPhase::Ready) || entry.publication_owner.is_some() {return None;}
        let allocation=entry.allocation.as_ref()?;Some((allocation.content().shared_copy()?,allocation.bytes))
    }
    pub(crate) fn shared_copies_batch<'a>(&self,items:impl ExactSizeIterator<Item=(&'a PageIdentity,&'a ReplicaKey)>)->Vec<Option<(Arc<crate::global_param::transfers::SequenceFence>,usize)>> {
        let pairs:Vec<_>=items.collect();
        let handles=self.find_existing_page_refs(pairs.iter().map(|(id,_)|*id));
        pairs.into_iter().zip(handles).map(|((_,key),handle)| {
            let handle=handle?;
            let page=handle.lock();
            let entry=page.replicas.get(key)?;
            if !matches!(entry.phase(),ReplicaPhase::Writing|ReplicaPhase::Ready) || entry.publication_owner.is_some() {return None;}
            let allocation=entry.allocation.as_ref()?;
            Some((allocation.content().shared_copy()?,allocation.bytes))
        }).collect()
    }
    #[allow(dead_code)]
    pub(crate) fn shared_copy_attached<'a>(&self,targets:impl Iterator<Item=(&'a PageIdentity,&'a ReplicaKey,&'a Allocation)>) {
        let ids:Vec<&PageIdentity>=targets.map(|(identity,_,_)|identity).collect();
        for handle in self.find_existing_page_refs(ids.into_iter()).into_iter().flatten() {
            handle.lock().changed=true;
        }
        if let Some(events)=self.capacity_events() {events.notify();}
    }
    pub(crate) fn resolve_replica(&self,identity:&PageIdentity,key:&ReplicaKey)->Result<ReplicaAddress> {
        key.validate()?;Ok(ReplicaAddress::new(self.page(identity,false)?,key.clone().into()))
    }
    pub(crate) fn address_from_source(&self,identity:&PageIdentity,key:&ReplicaKey,source:&ReplicaLease)->Result<ReplicaAddress> {
        self.check_source_matches(identity,key,source)?;
        Ok(ReplicaAddress::new(source.page.clone(),source.key.clone()))
    }
    /// Like `address_from_source`, but also accepts an authoritative local Host
    /// replica lease when targeting a local Device pool with identical page &
    /// layout (Hi-Sparse `InPlaceLocalHostOrDevice` CPU+GPU co-residency).
    pub(crate) fn address_from_source_or_in_place_host(
        &self,
        identity: &PageIdentity,
        key: &ReplicaKey,
        source: &ReplicaLease,
    ) -> Result<ReplicaAddress> {
        if self.check_source_matches(identity, key, source).is_ok() {
            return Ok(ReplicaAddress::new(source.page.clone(), source.key.clone()));
        }
        let same_str = |left: &Arc<str>, right: &Arc<str>| Arc::ptr_eq(left, right) || left == right;
        let actual = &source.page.identity;
        if Arc::ptr_eq(&source.page.authority, &self.authority)
            && actual.page_id == identity.page_id
            && same_str(&actual.component, &identity.component)
            && same_str(&actual.parameter, &identity.parameter)
            && same_str(&actual.revision, &identity.revision)
            && same_str(&actual.schema, &identity.schema)
            && source.key.layout == key.layout
            && source.key.location.endpoint == key.location.endpoint
            && source.key.location.epoch == key.location.epoch
            && matches!(key.location.storage, StorageMedium::Device { .. })
            && matches!(source.key.location.storage, StorageMedium::Host { .. })
        {
            return Ok(ReplicaAddress::new(source.page.clone(), source.key.clone()));
        }
        Err(DataFlowError::Stale("source differs from canonical page or store".into()))
    }
    #[inline]
    pub(crate) fn check_lease_authority(&self,source:&ReplicaLease)->Result<()> {
        if !Arc::ptr_eq(&source.page.authority,&self.authority) {
            return Err(DataFlowError::Stale("source differs from canonical page or store".into()));
        }
        Ok(())
    }
    pub(crate) fn address_from_own_lease(&self,source:&ReplicaLease)->Result<ReplicaAddress> {
        self.check_lease_authority(source)?;
        Ok(ReplicaAddress::new(source.page.clone(),source.key.clone()))
    }
    /// Validate an existing physical reader without constructing a disposable
    /// directory locator. This neither reacquires nor authorizes another IO.
    pub(crate) fn check_source_matches(&self,identity:&PageIdentity,key:&ReplicaKey,source:&ReplicaLease)->Result<()> {
        let same_str=|left:&Arc<str>,right:&Arc<str>|Arc::ptr_eq(left,right) || left==right;
        let actual=&source.page.identity;
        if !Arc::ptr_eq(&source.page.authority,&self.authority)
            || actual.page_id!=identity.page_id
            || !same_str(&actual.component,&identity.component)
            || !same_str(&actual.parameter,&identity.parameter)
            || !same_str(&actual.revision,&identity.revision)
            || !same_str(&actual.schema,&identity.schema)
            || source.key.as_ref()!=key {
            return Err(DataFlowError::Stale("source differs from canonical page or store".into()));
        }
        Ok(())
    }
    /// Verify that an aligned PhysicalReadGroup member still belongs to this
    /// store and is publicly Ready, caching both the shared Arc<ReplicaKey> and
    /// canonical namespace Arc<str> pointers across pages in the same column.
    /// Fast aligned-column verification after the first column has already
    /// validated every branch's template/key against this immutable ReadLayout.
    #[inline]
    pub(crate) fn check_aligned_lease_ready_bytes(
        source: &ReplicaLease,
        page_id: u64,
        expected_bytes: usize,
    ) -> bool {
        let content = source.allocation.content();
        source.page.identity.page_id == page_id
            && content.phase() == ReplicaPhase::Ready
            && !content.publication_owned()
            && source.allocation.bytes == expected_bytes
    }
    pub(crate) fn ready_bytes_from_aligned_source(
        &self,
        template:&PageIdentity,
        page_id:u64,
        key:&ReplicaKey,
        source:&ReplicaLease,
        verified_key:&mut Option<Arc<ReplicaKey>>,
        verified_ns:&mut Option<(Arc<str>,Arc<str>,Arc<str>,Arc<str>)>,
    )->Result<usize> {
        let actual=&source.page.identity;
        if !Arc::ptr_eq(&source.page.authority,&self.authority) || actual.page_id!=page_id {
            return Err(DataFlowError::Stale("source differs from canonical page or store".into()));
        }
        let key_ok=match verified_key.as_ref() {
            Some(cached) if Arc::ptr_eq(&source.key,cached)=>true,
            _ if source.key.as_ref()==key=>{*verified_key=Some(source.key.clone());true}
            _=>false};
        if !key_ok {
            return Err(DataFlowError::Stale("source differs from canonical page or store".into()));
        }
        let ns_ok=match verified_ns.as_ref() {
            Some((c,p,r,s)) if Arc::ptr_eq(&actual.component,c)
                && Arc::ptr_eq(&actual.parameter,p)
                && Arc::ptr_eq(&actual.revision,r)
                && Arc::ptr_eq(&actual.schema,s)=>true,
            _ if (Arc::ptr_eq(&actual.component,&template.component) || actual.component==template.component)
                && (Arc::ptr_eq(&actual.parameter,&template.parameter) || actual.parameter==template.parameter)
                && (Arc::ptr_eq(&actual.revision,&template.revision) || actual.revision==template.revision)
                && (Arc::ptr_eq(&actual.schema,&template.schema) || actual.schema==template.schema)=>{
                *verified_ns=Some((actual.component.clone(),actual.parameter.clone(),actual.revision.clone(),actual.schema.clone()));
                true
            }
            _=>false};
        if !ns_ok {
            return Err(DataFlowError::Stale("source differs from canonical page or store".into()));
        }
        let content=source.allocation.content();
        if content.phase()==ReplicaPhase::Ready && !content.publication_owned() {
            return Ok(source.allocation.bytes);
        }
        Self::ready_bytes_on_page(&source.page,&source.key)
    }
    pub(crate) fn acquire_resolved(&self,address:&ReplicaAddress)->Result<ReplicaLease> {
        if !Arc::ptr_eq(&address.page.authority,&self.authority) {
            return Err(DataFlowError::Stale("replica address belongs to another store".into()));
        }
        let mut page=address.page.lock();
        self.lease_and_access(&address.page,&mut page,&address.key)
    }
    pub fn acquire(&self, identity: &PageIdentity, key: &ReplicaKey) -> Result<ReplicaLease> {
        self.acquire_resolved(&self.resolve_replica(identity,key)?)
    }

    /// One physical usage pin per business session and exact local replica.
    /// Arc sharing covers role/interface handoff without per-page counter churn.
    pub(crate) fn acquire_session_with_source(&self,identity:&PageIdentity,key:&ReplicaKey,session:&Arc<String>,
        source:Option<Arc<ReplicaLease>>)->Result<Arc<ReplicaLease>> {
        self.acquire_session_source(identity,key,session,source,false,std::time::Instant::now())
    }
    /// Selection proved public visibility earlier, not forever. Preserve the
    /// same session cache and incarnation checks, then require current public
    /// Ready before adopting a source in place of the original fresh lease.
    pub(crate) fn acquire_session_with_selected_source(&self,identity:&PageIdentity,key:&ReplicaKey,session:&Arc<String>,
        source:Arc<ReplicaLease>)->Result<Arc<ReplicaLease>> {
        self.acquire_session_source(identity,key,session,Some(source),true,std::time::Instant::now())
    }
    pub(crate) fn acquire_session_with_selected_source_at(&self,identity:&PageIdentity,key:&ReplicaKey,session:&Arc<String>,
        source:Arc<ReplicaLease>,now:std::time::Instant)->Result<Arc<ReplicaLease>> {
        self.acquire_session_source(identity,key,session,Some(source),true,now)
    }
    fn acquire_session_source(&self,identity:&PageIdentity,key:&ReplicaKey,session:&Arc<String>,
        source:Option<Arc<ReplicaLease>>,selected:bool,now:std::time::Instant)->Result<Arc<ReplicaLease>> {
        if session.is_empty() || session.len()>4096 {return Err(DataFlowError::Invalid("page session identity".into()));}
        // An owned source already names its canonical PageCell. Validate its
        // store capability before using it; checking the exact entry below
        // replaces a second index lookup, not the incarnation/readability check.
        let handle=if let Some(source)=source.as_ref() {
            if !Arc::ptr_eq(&source.page.authority,&self.authority) || source.key.as_ref()!=key {
                return Err(DataFlowError::Stale("held session source store or replica".into()));
            }
            if source.session.get()==Some(session)
                && source.page.identity==*identity
                && source.allocation.content().phase()==ReplicaPhase::Ready
                && (!selected || !source.allocation.content().publication_owned())
            {
                return Ok(source.clone());
            }
            source.page.clone()
        } else {self.page(identity,false)?};
        let mut page=handle.state.lock();
        let entry=page.replicas.get_mut(key).ok_or_else(||DataFlowError::NotFound("replica".into()))?;
        if entry.phase()!=ReplicaPhase::Ready {
            return Err(DataFlowError::Stale("session replica content is no longer readable".into()));
        }
        if let Some(source)=source.as_ref() {
            if &entry._scan_membership.identity.0!=identity
                || !entry.owns(&source.references())
                || entry.allocation.as_ref()!=Some(&source.allocation) {
                return Err(DataFlowError::Stale("held session page incarnation".into()));
            }
        }
        entry.record_access_at(now);
        if let Some(lease)=entry.session_get(session).and_then(std::sync::Weak::upgrade) {return Ok(lease);}
        if selected && entry.publication_owner.is_some() {return Err(DataFlowError::Busy("replica is not public ready".into()));}
        if let Some(source)=source.as_ref() {
            if source.session.get().is_none_or(|bound|bound==session) {
                let _=source.session.set(session.clone());
                entry.session_insert(session.clone(),Arc::downgrade(source));
                return Ok(source.clone());
            }
        }
        let lease=self.lease(&handle,&mut page,key)?;
        lease.session.set(session.clone()).expect("new lease is not yet session-bound");
        let lease=Arc::new(lease);
        page.replicas.get_mut(key).unwrap().session_insert(session.clone(),Arc::downgrade(&lease));
        Ok(lease)
    }

    /// Same current public-Ready and demand accounting as acquire_resolved,
    /// but retain the selected physical pin instead of manufacturing another.
    pub(crate) fn reuse_selected_source(
        &self,
        identity: &PageIdentity,
        key: &ReplicaKey,
        source: Arc<ReplicaLease>,
    ) -> Result<Arc<ReplicaLease>> {
        self.reuse_selected_source_at(identity, key, source, reclaim::DemandHeat::now_ns(std::time::Instant::now()))
    }
    pub(crate) fn reuse_selected_source_at(
        &self,
        identity: &PageIdentity,
        key: &ReplicaKey,
        source: Arc<ReplicaLease>,
        now_ns: u64,
    ) -> Result<Arc<ReplicaLease>> {
        self.check_source_matches(identity, key, &source)?;
        // A live ReplicaLease pins the exact physical SlotContent against
        // eviction/removal. Phase and publication_owner transitions mirror
        // atomically onto SlotContent, so the public Ready fast path needs no
        // per-page mutex or replica map lookup.
        let content = source.allocation.content();
        if content.phase() == ReplicaPhase::Ready && !content.publication_owned() {
            source.heat.record_local_at_ns(now_ns);
            source.heat.advance_clock(1);
            return Ok(source);
        }
        let mut page = source.page.state.lock();
        let entry = page
            .replicas
            .get_mut(key)
            .ok_or_else(|| DataFlowError::NotFound("replica".into()))?;
        if entry.phase() != ReplicaPhase::Ready || entry.publication_owner.is_some() {
            return Err(DataFlowError::Busy("replica is not public ready".into()));
        }
        if !entry.owns(&source.references())
            || entry.allocation.as_ref() != Some(&source.allocation)
        {
            return Err(DataFlowError::Stale(
                "selected source incarnation changed".into(),
            ));
        }
        entry.record_access();
        drop(page);
        Ok(source)
    }
    /// Scheduling hint only, not a lease. The admitted wave must reacquire.
    pub(crate) fn ready_bytes(&self, identity: &PageIdentity, key: &ReplicaKey) -> Result<usize> {
        let handle = self.page(identity, false)?;
        Self::ready_bytes_on_page(&handle,key)
    }
    /// The original pinned PageCell is only a directory locator. Inspect the
    /// current canonical entry exactly as ready_bytes does; an old lease's
    /// allocation size or readiness is never used as a source-read proof.
    pub(crate) fn ready_bytes_from_source(&self,identity:&PageIdentity,key:&ReplicaKey,source:&ReplicaLease)->Result<usize> {
        self.check_source_matches(identity,key,source)?;
        // A live ReplicaLease pins the exact physical SlotContent against
        // eviction/removal. Phase and publication_owner transitions mirror
        // atomically onto SlotContent, so the public Ready fast path needs no
        // per-page mutex or replica map lookup.
        let content=source.allocation.content();
        if content.phase()==ReplicaPhase::Ready && !content.publication_owned() {
            return Ok(source.allocation.bytes);
        }
        Self::ready_bytes_on_page(&source.page,&source.key)
    }
    fn ready_bytes_on_page<K:Eq+Hash+?Sized>(handle:&PageHandle,key:&K)->Result<usize>
        where Arc<ReplicaKey>:std::borrow::Borrow<K> {
        let page = handle.state.lock();
        let entry = page.replicas.get(key).ok_or_else(|| DataFlowError::NotFound("source replica".into()))?;
        if entry.phase() != ReplicaPhase::Ready || entry.publication_owner.is_some() { return Err(DataFlowError::Busy("source is not public ready".into())); }
        Ok(entry.allocation.as_ref().unwrap().bytes)
    }

    // Frozen pre-optimization read path for controlled actual-MM local A/B.
    // This is never compiled into a production service or SDK.
    #[cfg(test)]
    pub(crate) fn ready_bytes_with_repeated_policy(&self,identity:&PageIdentity,key:&ReplicaKey)->Result<usize> {
        identity.validate()?;
        let handle=self.pages[page_shard(identity.page_id,self.pages.len())].lock().get(identity,false,&self.authority,&None)?;
        let page=handle.lock();
        let entry=page.replicas.get(key).ok_or_else(||DataFlowError::NotFound("source replica".into()))?;
        if entry.phase()!=ReplicaPhase::Ready || entry.publication_owner.is_some() {return Err(DataFlowError::Busy("source is not public ready".into()));}
        Ok(entry.allocation.as_ref().unwrap().bytes)
    }

    /// Immutable producer commit: actual native writes precede Ready. Repeated
    /// initialization must acquire the existing page, never overwrite readers.
    pub async fn initialize(&self, identity: &PageIdentity, key: &ReplicaKey, bytes: &[u8]) -> Result<ReplicaLease> {
        key.validate()?;
        if bytes.is_empty() { return Err(DataFlowError::Invalid("empty physical page".into())); }
        let handle = self.page(identity, true)?;
        let _wake=CanonicalWake {pages:vec![handle.clone()],events:self.capacity_events()};
        {
            let mut page = handle.lock();
            if !page.replicas.is_empty() { return Err(DataFlowError::Busy("logical page already initialized; use copy or acquire".into())); }
            let membership=self.index_replica(key,&handle);
            page.replicas.insert(membership.key.clone(), Entry { _scan_membership:membership,publication_owner:None,touched:std::time::Instant::now(),allocation: None, column_view:None, pending_failed:false,
                metadata_published: self.metadata.is_some(), sessions:None,source: None });
        }
        let allocation = self.allocate(&handle, key, bytes.len())?;
        let result = self.transport.write_replica(&allocation, bytes);
        self.finish(identity, &handle, key, result).await
    }

    /// Single-item convenience uses the same batch execution path.
    pub async fn copy(&self, identity: &PageIdentity, source: &ReplicaKey, target: &ReplicaKey) -> Result<ReplicaLease> {
        self.copy_batch(&[(identity.clone(), source.clone(), target.clone())]).await?.remove(0)
    }

    fn release_source(page: &mut Page, key: &ReplicaKey) {
        if let Some(source) = page.replicas.get_mut(key).unwrap().source.take() {
            source.release();
        }
    }

    fn allocate(&self, handle: &PageHandle, key: &ReplicaKey, bytes: usize) -> Result<Allocation> {
        match self.transport.allocate_replica(&key.location, bytes) {
            Ok(allocation) => {
                let mut page = handle.lock();
                let entry = page.replicas.get_mut(key).unwrap();
                entry.allocation = Some(Arc::new(allocation.clone())); entry.set_phase(ReplicaPhase::Writing);
                Ok(allocation)
            }
            Err(error) => {
                let mut page = handle.lock();
                Self::release_source(&mut page, key);
                page.replicas.remove(key);
                Err(error)
            }
        }
    }

    async fn finish(&self, identity: &PageIdentity, handle: &PageHandle, key: &ReplicaKey, result: Completion) -> Result<ReplicaLease> {
        match result {
            Completion::Complete => {
                if let Some(metadata) = &self.metadata {
                    let allocation = handle.lock().replicas[key].allocation.clone().unwrap();
                    if let Err(error) = metadata.publish(identity, key, &allocation).await {
                        // Keep the exact completed target with the common
                        // publication cleanup worker until revocation confirms.
                        let owner=adoption::PublicationOwner::failed(vec![(identity.clone(),key.clone(),allocation.as_ref().clone())]);
                        handle.lock().replicas.get_mut(key).unwrap().fail_completed_publication(owner);
                        return Err(DataFlowError::Quarantined(format!("metadata publication unconfirmed: {error}")));
                    }
                }
                let mut page = handle.lock();
                Self::release_source(&mut page, key);
                page.replicas.get_mut(key).unwrap().mark_ready();
                let lease = self.lease(handle, &mut page, key);
                drop(page);
                if lease.is_ok() {
                    self.mark_pages_resident_in_topology(&[(identity.clone(), key.clone())]);
                }
                lease
            }
            Completion::FailedSafe(_) | Completion::Unavailable(_) => {
                let error = match result {
                    Completion::Unavailable(ticket) => DataFlowError::DeviceCapacity(ticket),
                    Completion::FailedSafe(message) => DataFlowError::Transfer(message), _ => unreachable!()};
                let allocation = handle.lock().replicas[key].allocation.clone().unwrap();
                let freed = self.transport.free_group(std::slice::from_ref(&allocation));
                let mut page = handle.lock();
                Self::release_source(&mut page, key);
                match freed {
                    Ok(()) => { page.replicas.remove(key); Err(error) }
                    Err(error) => {
                        if matches!(error,DataFlowError::Busy(_)) {
                            page.replicas.get_mut(key).unwrap().fail_completed_publication(adoption::PublicationOwner::unpublished(
                                vec![(identity.clone(),key.clone(),allocation.as_ref().clone())]));
                        } else {page.replicas.get_mut(key).unwrap().set_phase(ReplicaPhase::Quarantined);}
                        Err(DataFlowError::Quarantined(format!("target cleanup failed: {error}")))
                    }
                }
            }
            Completion::Unknown(message) => {
                // Do not release the source reference: hardware may still read
                // it, even though no consumer can acquire the destination.
                handle.lock().replicas.get_mut(key).unwrap().set_phase(ReplicaPhase::Quarantined);
                Err(DataFlowError::Quarantined(format!("completion unknown: {message}")))
            }
        }
    }

    pub(crate) fn aligned_locations(&self,location:&Location)->Result<Vec<Location>> {self.transport.aligned_group_locations(location)}
    pub async fn evict(&self,identity:&PageIdentity,key:&ReplicaKey)->Result<()> {
        self.retire_replica_checked(identity,key,None).await
    }
    /// Synchronous zero-copy exclusive takeover for local-only (never published
    /// to Metaserver) idle partial replicas. Zero Metaserver RPC, zero slot
    /// allocation, zero byte copy.
    pub fn try_takeover_local_exclusive(
        &self,
        identity: &PageIdentity,
        key: &ReplicaKey,
        max_frequency: u32,
    ) -> Result<Option<Allocation>> {
        let handle = match self.page(identity, false) {
            Ok(h) => h,
            Err(DataFlowError::NotFound(_)) => return Ok(None),
            Err(err) => return Err(err)};
        let anchor = self.anchor_location_for(&key.location);
        let macro_scope = self.macro_page_policy().enabled().then(|| macro_page::MacroScope {
            parameter: identity.parameter.clone(),
            revision: identity.revision.clone(),
            schema: identity.schema.clone(),
            anchor_location: anchor.clone(),
        });
        struct TakeoverMacroGuard<'a> {
            directory: &'a macro_page::MacroDirectory,
            scope: macro_page::MacroScope,
            macro_page_id: u64,
            armed: bool,
        }
        impl Drop for TakeoverMacroGuard<'_> {
            fn drop(&mut self) {
                if self.armed {
                    self.directory.abort_evict_block(&self.scope, self.macro_page_id);
                }
            }
        }
        let mut macro_guard = if let Some(ref scope) = macro_scope {
            match self.macro_directory.begin_takeover_incomplete_tail(scope, identity.page_id) {
                Ok(Some(mid)) => Some(TakeoverMacroGuard {
                    directory: &self.macro_directory,
                    scope: scope.clone(),
                    macro_page_id: mid,
                    armed: true,
                }),
                Ok(None) => None,
                Err(_) => return Ok(None),
            }
        } else {
            None
        };
        let allocation = {
            let mut page = handle.lock();
            let Some(entry) = page.replicas.get_mut(key) else {
                return Ok(None);
            };
            if entry.metadata_published
                || entry.phase() != ReplicaPhase::Ready
                || entry.publication_owner.is_some()
                || entry.source.is_some()
                || entry.readers() != 0
            {
                return Ok(None);
            }
            let (_, freq) = entry._scan_membership.heat.effective(entry.touched, entry._scan_membership.frequency);
            let observed_hits = freq.tier(entry._scan_membership.changes.epoch());
            if u32::from(observed_hits) > max_frequency {
                return Ok(None);
            }
            let Some(alloc) = entry.allocation.as_deref().cloned() else {
                return Ok(None);
            };
            entry.set_phase(ReplicaPhase::Removing);
            alloc
        };
        let reopened = match self.transport.reopen_exclusive_writable(&allocation) {
            Ok(reopened) => reopened,
            Err(_) => {
                let mut page = handle.lock();
                if let Some(entry) = page.replicas.get_mut(key) {
                    if entry.phase() == ReplicaPhase::Removing && entry.allocation.as_deref() == Some(&allocation) {
                        entry.set_phase(ReplicaPhase::Ready);
                    }
                }
                return Ok(None);
            }
        };
        let removed = {
            let mut page = handle.lock();
            if page.replicas.get(key).is_some_and(|e| e.phase() == ReplicaPhase::Removing && e.allocation.as_deref() == Some(&allocation)) {
                page.replicas.remove(key);
                true
            } else {
                false
            }
        };
        if removed {
            if let Some(mut guard) = macro_guard.take() {
                guard.armed = false;
                if let Some(unmounted) = self.macro_directory.commit_evict_block(&guard.scope, guard.macro_page_id) {
                    self.mark_unmounted_macro_slots_dirty(&guard.scope, &unmounted);
                }
            }
            let ns = super::prefix_topology::PrefixNamespace::new(
                identity.parameter.clone(),
                identity.revision.clone(),
                identity.schema.clone(),
            );
            self.prefix_topology.mark_evicted_batch(&ns, &[identity.page_id], &anchor);
        }
        Ok(Some(reopened))
    }
    /// Tier-1 zero-copy exclusive takeover of a local idle partial replica.
    ///
    /// Succeeds only when the replica is `Ready`, has zero readers, has no
    /// in-flight publication/copy owner, and its access frequency is at most
    /// `max_frequency` (protecting hot shared prefixes like system prompts from
    /// being stolen). On success, withdraws metadata (if configured), atomically
    /// reopens the exact physical slot with an incremented generation and fresh
    /// writable `SlotContent`, removes the old catalog entry, and returns the
    /// writable `Allocation` without allocating or copying a single byte.
    /// On contention, hot prefix, or metadata refusal, restores `Ready` and
    /// returns `Ok(None)` so the caller falls back to Tier-2 valid-prefix COW.
    pub async fn try_takeover_exclusive(
        &self,
        identity: &PageIdentity,
        key: &ReplicaKey,
        max_frequency: u32,
    ) -> Result<Option<Allocation>> {
        let handle = match self.page(identity, false) {
            Ok(h) => h,
            Err(DataFlowError::NotFound(_)) => return Ok(None),
            Err(err) => return Err(err)};
        let anchor = self.anchor_location_for(&key.location);
        let macro_scope = self.macro_page_policy().enabled().then(|| macro_page::MacroScope {
            parameter: identity.parameter.clone(),
            revision: identity.revision.clone(),
            schema: identity.schema.clone(),
            anchor_location: anchor.clone(),
        });
        struct TakeoverMacroGuard<'a> {
            directory: &'a macro_page::MacroDirectory,
            scope: macro_page::MacroScope,
            macro_page_id: u64,
            armed: bool,
        }
        impl Drop for TakeoverMacroGuard<'_> {
            fn drop(&mut self) {
                if self.armed {
                    self.directory.abort_evict_block(&self.scope, self.macro_page_id);
                }
            }
        }
        let mut macro_guard = if let Some(ref scope) = macro_scope {
            match self.macro_directory.begin_takeover_incomplete_tail(scope, identity.page_id) {
                Ok(Some(mid)) => Some(TakeoverMacroGuard {
                    directory: &self.macro_directory,
                    scope: scope.clone(),
                    macro_page_id: mid,
                    armed: true,
                }),
                Ok(None) => None,
                Err(_) => return Ok(None),
            }
        } else {
            None
        };
        let (allocation, metadata_published) = {
            let mut page = handle.lock();
            let Some(entry) = page.replicas.get_mut(key) else {
                return Ok(None);
            };
            if entry.phase() != ReplicaPhase::Ready
                || entry.publication_owner.is_some()
                || entry.source.is_some()
                || entry.readers() != 0
            {
                return Ok(None);
            }
            let (_, freq) = entry._scan_membership.heat.effective(entry.touched, entry._scan_membership.frequency);
            let observed_hits = freq.tier(entry._scan_membership.changes.epoch());
            if u32::from(observed_hits) > max_frequency {
                return Ok(None);
            }
            let Some(alloc) = entry.allocation.as_deref().cloned() else {
                return Ok(None);
            };
            let published = entry.metadata_published;
            entry.set_phase(ReplicaPhase::Removing);
            (alloc, published)
        };
        if metadata_published {
            if let Some(metadata) = &self.metadata {
                if metadata.withdraw(identity, key, &allocation).await.is_err() {
                    let mut page = handle.lock();
                    if let Some(entry) = page.replicas.get_mut(key) {
                        if entry.phase() == ReplicaPhase::Removing && entry.allocation.as_deref() == Some(&allocation) {
                            entry.set_phase(ReplicaPhase::Ready);
                        }
                    }
                    return Ok(None);
                }
            }
        }
        let reopened = match self.transport.reopen_exclusive_writable(&allocation) {
            Ok(reopened) => reopened,
            Err(_) => {
                let mut page = handle.lock();
                if let Some(entry) = page.replicas.get_mut(key) {
                    if entry.phase() == ReplicaPhase::Removing && entry.allocation.as_deref() == Some(&allocation) {
                        entry.set_phase(ReplicaPhase::Ready);
                    }
                }
                return Ok(None);
            }
        };
        let removed = {
            let mut page = handle.lock();
            if page.replicas.get(key).is_some_and(|e| e.phase() == ReplicaPhase::Removing && e.allocation.as_deref() == Some(&allocation)) {
                page.replicas.remove(key);
                true
            } else {
                false
            }
        };
        if removed {
            if let Some(mut guard) = macro_guard.take() {
                guard.armed = false;
                if let Some(unmounted) = self.macro_directory.commit_evict_block(&guard.scope, guard.macro_page_id) {
                    self.mark_unmounted_macro_slots_dirty(&guard.scope, &unmounted);
                }
            }
            let ns = super::prefix_topology::PrefixNamespace::new(
                identity.parameter.clone(),
                identity.revision.clone(),
                identity.schema.clone(),
            );
            self.prefix_topology.mark_evicted_batch(&ns, &[identity.page_id], &anchor);
        }
        Ok(Some(reopened))
    }
    /// Retire a replica (and its aligned physical slot group, if any) only if a
    /// complete local backup exists on another tier. Because the backup is
    /// pinned across metadata withdrawal and physical free, session-protected
    /// pages may offload from GPU -> CPU -> SSD without ever deleting their
    /// last local copy.
    pub async fn evict_if_backed(&self,identity:&PageIdentity,key:&ReplicaKey)->Result<()> {
        let members=self.aligned_locations(&key.location)?;
        if self.is_macro_mounted_fine_page(identity, key, &members) {
            return Err(DataFlowError::Busy("fine page is mounted in a live macro block".into()));
        }
        let backups=self.retain_reclaim_backups(std::slice::from_ref(identity),key,&members)?;
        self.retire_replica_checked(identity,key,Some(&backups)).await
    }

    /// Batch-retire multiple aligned slots of the same resource/source key in
    /// one metadata withdrawal transaction (`withdraw_batch` up to
    /// `MAX_EVICTION_ROWS`) while pinning complete local cold backups for every
    /// component across withdrawal and physical free.
    pub async fn evict_if_backed_batch(&self,identities:&[PageIdentity],key:&ReplicaKey)->Result<()> {
        if identities.is_empty() {return Ok(());}
        if identities.len()==1 {return self.evict_if_backed(&identities[0],key).await;}
        let members=self.aligned_locations(&key.location)?;
        if identities.iter().any(|identity| self.is_macro_mounted_fine_page(identity, key, &members)) {
            return Err(DataFlowError::Busy("fine page batch includes a live macro block member".into()));
        }
        if members.is_empty() {
            for identity in identities {self.evict_if_backed(identity,key).await?;}
            return Ok(());
        }
        let backups=self.retain_reclaim_backups(identities,key,&members)?;
        self.claim_retirement_slots(identities,key,&members,Some(&backups))?.retire().await
    }

    pub fn snapshot(&self, identity: &PageIdentity) -> Result<Vec<ReplicaSnapshot>> {
        let handle = self.page(identity, false)?;
        let page = handle.lock();
        Ok(page.replicas.iter().map(|(key, entry)| ReplicaSnapshot {
            key: key.as_ref().clone(), phase: entry.phase(), allocation: entry.allocation.as_deref().cloned(), readers: entry.readers()}).collect())
    }

    /// Reclaim empty logical records after churn. Taking the shard lock excludes
    /// new handles; strong_count == 1 proves no operation has an older handle
    /// that could repopulate the record after it is removed.
    pub fn collect_empty(&self) -> usize {
        let mut removed = 0;
        for shard in &self.pages {
            removed += shard.lock().collect_empty();
        }
        removed
    }

    /// Incrementally reclaim empty `PageCell` records across a bounded window of
    /// `PageDirectory` shards so long-running daemons bound heap growth without
    /// locking all shards at once. Returns `(removed, next_shard_cursor)`.
    pub fn collect_empty_shards(&self, start: usize, count: usize) -> (usize, usize) {
        let total = self.pages.len();
        if total == 0 || count == 0 {
            return (0, 0);
        }
        let step = count.min(total);
        let mut removed = 0;
        for offset in 0..step {
            let idx = (start + offset) % total;
            removed += self.pages[idx].lock().collect_empty();
        }
        (removed, (start + step) % total)
    }

    /// Partial-progress batch retirement for offloaded pages: if the whole batch
    /// fails because a subset was transiently leased, already evicted, or mounted
    /// in a live macro block, filter out those members so the remaining idle pages
    /// still retire in ONE atomic metadata+free transaction instead of falling back
    /// to N single-page retirements.
    /// Returns per-index `Option<String>` error matching `identities`.
    pub async fn evict_if_backed_batch_partial(&self, identities: &[PageIdentity], key: &ReplicaKey) -> Vec<Option<String>> {
        let mut errors: Vec<Option<String>> = vec![None; identities.len()];
        if identities.is_empty() {
            return errors;
        }
        let members = self.aligned_locations(&key.location).unwrap_or_default();
        if identities.len() > 1 && !members.is_empty() {
            if self.evict_if_backed_batch(identities, key).await.is_ok() {
                return errors;
            }
            if let Ok(member_inventories) = self.resolve_slot_member_inventories(&key.location) {
                let (mut idle_indices, mut idle_pages) = (
                    Vec::with_capacity(identities.len()),
                    Vec::with_capacity(identities.len()),
                );
                for (idx, id) in identities.iter().enumerate() {
                    if self.is_macro_mounted_fine_page(id, key, &members) {
                        errors[idx] = Some("fine page is mounted in a live macro block".into());
                        continue;
                    }
                    match self.idle_slot_records_with_inventories(id, key, &member_inventories, true) {
                        Ok(rows) if rows.len() == members.len() => {
                            idle_indices.push(idx);
                            idle_pages.push(id.clone());
                        }
                        Ok(_) => errors[idx] = Some("retirement slot incomplete or leased".into()),
                        Err(err) => errors[idx] = Some(err.to_string()),
                    }
                }
                if idle_pages.is_empty() || self.evict_if_backed_batch(&idle_pages, key).await.is_ok() {
                    return errors;
                }
                for idx in idle_indices {
                    errors[idx] = self.evict_if_backed(&identities[idx], key).await.err().map(|e| e.to_string());
                }
                return errors;
            }
        }
        for (idx, id) in identities.iter().enumerate() {
            errors[idx] = self.evict_if_backed(id, key).await.err().map(|e| e.to_string());
        }
        errors
    }
}

#[cfg(test)]
mod scan_tests {
    use super::*;
    use crate::global_param::local_transport::LocalTransport;

    fn identity(page_id: u64, component: &str) -> PageIdentity {
        PageIdentity { parameter: "resource".into(), revision: "v1".into(),
            schema: "rows".into(), component: component.into(), page_id }
    }

    #[test]
    fn optional_batch_pins_do_not_hold_previous_page_lock_while_waiting() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());
        let key=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"optional-lock".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        transport.register_location(key.location.clone(),2,8).unwrap();
        let store=Arc::new(ReplicaStore::new(transport));
        let ids=[identity(1,"a"),identity(2,"a")];
        for id in &ids {drop(store.initialize(id,&key,&[id.page_id as u8;8]).await.unwrap());}
        let first=store.page(&ids[0],false).unwrap();let second=store.page(&ids[1],false).unwrap();
        let blocked=second.lock();
        let copy=store.clone();let rows=vec![(ids[0].clone(),key.clone()),(ids[1].clone(),key.clone())];
        let worker=std::thread::spawn(move ||copy.acquire_available_batch(&rows));
        let deadline=std::time::Instant::now()+std::time::Duration::from_secs(3);
        let mut pinned=false;
        while std::time::Instant::now()<deadline {
            if first.state.try_lock().is_some_and(|page|page.replicas[&key].references().count()==1) {pinned=true;break;}
            std::thread::yield_now();
        }
        // Always unblock the worker before asserting, including failure paths.
        drop(blocked);
        let readers=worker.join().unwrap().unwrap();
        assert!(pinned,"an acquired pin must release its page lock before waiting on the next page");
        assert_eq!(readers[0].as_ref().unwrap().read().unwrap(),vec![1;8]);
        assert_eq!(readers[1].as_ref().unwrap().read().unwrap(),vec![2;8]);
        assert!(store.evict(&ids[0],&key).await.is_err());
        drop(readers);store.evict(&ids[0],&key).await.unwrap();
    });}

    #[test]
    fn optional_batch_error_drops_duplicate_readers_after_unlocking() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());
        let key=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"optional-error".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        transport.register_location(key.location.clone(),2,8).unwrap();
        let store=ReplicaStore::new(transport);let first=identity(1,"a");let last=identity(2,"a");
        for id in [&first,&last] {drop(store.initialize(id,&key,&[1;8]).await.unwrap());}
        let repeated=(first.clone(),key.clone());
        let oversized=std::iter::repeat(&repeated).take(257).filter(|_|true);
        assert!(matches!(store.acquire_available_batch(oversized),Err(DataFlowError::Invalid(_))));
        assert_eq!(store.snapshot(&first).unwrap()[0].readers,0);
        assert!(store.acquire_available_batch(std::iter::empty()).unwrap().is_empty());
        let last_handle=store.page(&last,false).unwrap();
        let references=last_handle.lock().replicas[&key].references().clone();
        references.set_readers_for_test(u32::MAX-1);
        let result=store.acquire_available_batch(&[(first.clone(),key.clone()),(first.clone(),key.clone()),(last.clone(),key.clone())]);
        references.set_readers_for_test(0);
        assert!(matches!(result,Err(DataFlowError::Exhausted(_))));
        assert_eq!(store.page(&first,false).unwrap().lock().replicas[&key].references().count(),0);
        let rows=store.acquire_available_batch(&[(first.clone(),key.clone()),(identity(3,"a"),key.clone()),(first.clone(),key.clone())]).unwrap();
        assert!(rows[1].is_none());assert_eq!(store.page(&first,false).unwrap().lock().replicas[&key].references().count(),2);
        drop(rows);store.evict(&first,&key).await.unwrap();
    });}

    #[test]
    fn stale_index_membership_drop_preserves_replacement_and_neighbors() {
        for with_neighbor in [false,true] {
            let store=ReplicaStore::new(Arc::new(LocalTransport::default()));
            let key=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,
                pool:"index".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
            let id=identity(1,"a");let page=Arc::new(PageCell {identity:id.clone(),state:Mutex::default(),authority:Arc::new(()),protection_count:std::sync::atomic::AtomicU32::new(0),has_removing:std::sync::atomic::AtomicBool::new(false),events:None,revision:std::sync::OnceLock::new()});
            let old=store.index_replica(&key,&page);old.slot.set(Some(0));
            let current=store.index_replica(&key,&page);current.slot.set(Some(0));
            let inventory=current.inventory.clone();
            let neighbor=with_neighbor.then(|| {
                let neighbor_page=Arc::new(PageCell {identity:identity(2,"b"),state:Mutex::default(),authority:Arc::new(()),protection_count:std::sync::atomic::AtomicU32::new(0),has_removing:std::sync::atomic::AtomicBool::new(false),events:None,revision:std::sync::OnceLock::new()});
                let member=store.index_replica(&key,&neighbor_page);
                member.slot.set(Some(0));member
            });
            for member in std::iter::once(&current).chain(neighbor.iter()) {
                let mut inventory=inventory.lock();
                let locator=IndexedPage {page:member.page.clone(),token:Arc::downgrade(&member.token)};
                inventory.rows.entry(0).or_default().insert((member.page.as_ptr() as usize,member.key.clone()),locator.clone());
                inventory.scans.entry(key.clone()).or_default().insert((0,member.identity.clone()),locator);
            }
            drop(old);
            assert!(current.owns(&inventory.lock().rows[&0][&(current.page.as_ptr() as usize,current.key.clone())]));
            assert_eq!(inventory.lock().rows[&0].len(),1+usize::from(with_neighbor));
            drop(current);
            assert_eq!(inventory.lock().scans[&key].len(),usize::from(with_neighbor));
            if with_neighbor {assert_eq!(inventory.lock().rows[&0].len(),1);} else {assert!(inventory.lock().rows.is_empty());}
            drop(neighbor);
            assert!(inventory.lock().rows.is_empty());assert!(inventory.lock().scans[&key].is_empty());
        }
    }

    #[test]
    fn slot_locators_follow_canonical_replacement_without_retaining_old_pages() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());
        let key=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"slot-index".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        transport.register_location(key.location.clone(),1,8).unwrap();
        let store=ReplicaStore::new(transport.clone());
        let first=identity(1,"a");let second=identity(2,"b");
        let lease=store.initialize(&first,&key,&[1;8]).await.unwrap();
        let old=lease.allocation().clone();drop(lease);
        assert_eq!(store.slot_records(&first,&key).unwrap(),vec![(first.clone(),key.clone(),old.clone())]);
        store.evict(&first,&key).await.unwrap();
        assert!(store.replica_index.lock()[&key.location].inventory.lock().rows.is_empty());
        let lease=store.initialize(&second,&key,&[2;8]).await.unwrap();
        assert_eq!(lease.allocation().slot,old.slot);assert!(lease.allocation().generation>old.generation);
        let current=lease.allocation().clone();drop(lease);
        assert!(store.slot_records(&first,&key).is_err());
        assert_eq!(store.slot_records(&second,&key).unwrap(),vec![(second.clone(),key.clone(),current)]);
        store.collect_empty();
        store.evict(&second,&key).await.unwrap();
        assert!(store.replica_index.lock()[&key.location].inventory.lock().rows.is_empty());
        assert_eq!(transport.pool_usage(&key.location).unwrap().available,1);
    })}

    #[test]
    fn shared_session_key_follows_physical_holders_without_global_interning() {
        omni_native_runtime::task::block_on(async {
            let transport=Arc::new(LocalTransport::default());
            let key=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"shared-session".into(),
                storage:StorageMedium::Host {numa:None,pinned:false}}};
            transport.register_location(key.location.clone(),2,8).unwrap();
            let store=ReplicaStore::new(transport);
            let request=crate::lifecycle::RequestScope::new(crate::lifecycle::OwnerToken {epoch:1,id:1},1,
                Arc::new(std::sync::atomic::AtomicBool::new(false)));
            request.bind_session("shared").unwrap();
            let session=request.session_key().unwrap().clone();let lifetime=Arc::downgrade(&session);
            let mut leases=Vec::new();
            for page in 1..=2 {
                let id=identity(page,"k");
                let source=Arc::new(store.initialize(&id,&key,&[page as u8;8]).await.unwrap());
                let lease=store.acquire_session_with_source(&id,&key,&session,Some(source)).unwrap();
                assert!(Arc::ptr_eq(lease.session.get().unwrap(),&session));
                let page=lease.page.lock();let sessions=page.replicas[&lease.key].sessions.as_deref().unwrap();
                assert!(Arc::ptr_eq(sessions.get_key_value(&session).unwrap().0,&session));
                drop(page);leases.push(lease);
            }
            request.bind_session("shared").unwrap();
            assert!(Arc::ptr_eq(request.session_key().unwrap(),&session));
            assert!(request.bind_session("different").is_err());
            let equal_text=Arc::new("shared".to_owned());
            let again=store.acquire_session_with_source(&identity(1,"k"),&key,&equal_text,None).unwrap();
            assert!(Arc::ptr_eq(&again,&leases[0]),"lookup remains content-based");
            drop(again);drop(equal_text);drop(request);drop(session);
            assert!(lifetime.upgrade().is_some(),"physical holders retain the session key");
            assert_eq!(leases[1].read().unwrap(),vec![2;8]);
            drop(leases);
            assert!(lifetime.upgrade().is_none(),"no global intern table or stale weak index owns the text");
            for page in 1..=2 {assert_eq!(store.snapshot(&identity(page,"k")).unwrap()[0].readers,0);}
        });
    }

    #[test]
    fn held_session_sources_validate_store_page_and_replica_before_cached_reuse() {
        omni_native_runtime::task::block_on(async {
            let transport=Arc::new(LocalTransport::default());
            let key=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"held".into(),
                storage:StorageMedium::Host {numa:None,pinned:false}}};
            transport.register_location(key.location.clone(),4,8).unwrap();
            let store=ReplicaStore::new(transport.clone());let other=ReplicaStore::new(transport);
            let id=identity(1,"k");let second=identity(2,"k");
            let source=Arc::new(store.initialize(&id,&key,&[1;8]).await.unwrap());
            let wrong_page=Arc::new(store.initialize(&second,&key,&[2;8]).await.unwrap());
            let foreign=Arc::new(other.initialize(&id,&key,&[3;8]).await.unwrap());
            let bound=store.acquire_session_with_source(&id,&key,&Arc::new("reader".to_owned()),Some(source.clone())).unwrap();
            assert!(Arc::ptr_eq(&bound,&source));assert_eq!(source.references().count(),1);
            // A cached session never legitimizes a mismatched supplied capability.
            for invalid in [wrong_page,foreign] {
                assert!(matches!(store.acquire_session_with_source(&id,&key,&Arc::new("reader".to_owned()),Some(invalid)),Err(DataFlowError::Stale(_))));
            }
            let mut wrong_key=key.clone();wrong_key.layout="different".into();
            assert!(matches!(store.acquire_session_with_source(&id,&wrong_key,&Arc::new("reader".to_owned()),Some(source.clone())),Err(DataFlowError::Stale(_))));
            let again=store.acquire_session_with_source(&id,&key,&Arc::new("reader".to_owned()),Some(source.clone())).unwrap();
            assert!(Arc::ptr_eq(&again,&source));
            let second_session=store.acquire_session_with_source(&id,&key,&Arc::new("another".to_owned()),Some(source.clone())).unwrap();
            assert!(!Arc::ptr_eq(&second_session,&source));assert_eq!(second_session.read().unwrap(),vec![1;8]);
            assert!(Arc::ptr_eq(&second_session.allocation,&source.allocation));
            assert!(Arc::ptr_eq(&source.allocation,store.page(&id,false).unwrap().lock().replicas[&key].allocation.as_ref().unwrap()));
            assert_eq!(source.references().count(),2);
            drop(second_session);assert_eq!(source.references().count(),1);
        });
    }

    #[test]
    fn retired_incarnation_lease_and_copy_release_do_not_touch_replacement() {
        omni_native_runtime::task::block_on(async {
            let transport = Arc::new(LocalTransport::default());
            let key = ReplicaKey {layout:"rows".into(),location:Location {
                endpoint:"local".into(),epoch:1,pool:"generations".into(),
                storage:StorageMedium::Host {numa:None,pinned:false}}};
            transport.register_location(key.location.clone(),2,8).unwrap();
            let store = ReplicaStore::new(transport.clone());let id = identity(1,"k");
            drop(store.initialize(&id,&key,&[1;8]).await.unwrap());
            let old = store.acquire_session_with_source(&id,&key,&Arc::new("reader".to_owned()),None).unwrap();
            let handle = store.page(&id,false).unwrap();
            // Failure invalidates content even while an old session keeps its
            // physical lifetime reference. No new read or session reuse may pass.
            handle.lock().replicas.get_mut(&key).unwrap().set_phase(ReplicaPhase::Quarantined);
            assert!(matches!(old.read(),Err(DataFlowError::Stale(_))));
            assert!(matches!(store.acquire_session_with_source(&id,&key,&Arc::new("reader".to_owned()),None),Err(DataFlowError::Stale(_))));
            assert!(matches!(store.acquire_session_with_source(&id,&key,&Arc::new("new-reader".to_owned()),Some(old.clone())),
                Err(DataFlowError::Stale(_))));
            assert!(matches!(ReplicaLease::prepare_host_read(&[old.clone()]),Err(DataFlowError::Stale(_))));
            // The recovery owner retains the complete old entry and its actual
            // allocation while the canonical lookup admits a new incarnation.
            let retired = handle.lock().replicas.remove(&key).unwrap();
            retired.references().acquire().unwrap(); // an in-flight source copy
            let new = store.initialize(&id,&key,&[2;8]).await.unwrap();
            let new_session = store.acquire_session_with_source(&id,&key,&Arc::new("reader".to_owned()),None).unwrap();
            assert_eq!(new.read().unwrap(),vec![2;8]);
            assert!(matches!(old.read(),Err(DataFlowError::Stale(_))));
            assert!(matches!(old.try_read(),Err(DataFlowError::Stale(_))));
            assert!(matches!(ReplicaLease::prepare_host_read(&[old.clone()]),Err(DataFlowError::Stale(_))));
            assert!(matches!(ReplicaLease::prepare_device_read(&[old.clone()]),Err(DataFlowError::Stale(_))));
            assert!(matches!(ReplicaLease::prepare_remote_source(&[old.clone()]),Err(DataFlowError::Stale(_))));
            assert!(matches!(store.acquire_session_with_source(&id,&key,&Arc::new("late".to_owned()),
                Some(old.clone())),Err(DataFlowError::Stale(_))));
            drop(old);
            assert_eq!(retired.references().count(),1);
            assert!(retired.sessions.as_deref().is_none_or(|m| m.values().all(|lease|lease.upgrade().is_none())));
            assert_eq!(new.references().count(),2);
            // Copy completion also releases its exact source incarnation.
            retired.references().release();
            assert_eq!(retired.references().count(),0);
            assert_eq!(new.references().count(),2);
            assert!(Arc::ptr_eq(&store.acquire_session_with_source(&id,&key,&Arc::new("reader".to_owned()),None).unwrap(),&new_session));
            transport.free_replica(retired.allocation.as_ref().unwrap()).unwrap();
            drop(retired);
            drop(new_session);drop(new);
            store.evict(&id,&key).await.unwrap();
            assert_eq!(transport.pool_usage(&key.location).unwrap().available,2);
        });
    }

    #[derive(Default)]
    struct PublicationCount(std::sync::atomic::AtomicUsize);
    #[async_trait::async_trait]
    impl ReplicaMetadata for PublicationCount {
        async fn publish(&self,_:&PageIdentity,_:&ReplicaKey,_:&Allocation)->Result<()> {
            self.0.fetch_add(1,std::sync::atomic::Ordering::Relaxed);Ok(())
        }
        async fn publish_batch(&self,rows:&[(PageIdentity,ReplicaKey,Allocation)])->Result<()> {
            self.0.fetch_add(rows.len(),std::sync::atomic::Ordering::Relaxed);Ok(())
        }
        async fn publish_requests(&self,requests:&[crate::global_param::metadata::Publication])->Result<Vec<Result<()>>> {
            self.0.fetch_add(requests.iter().map(|request|request.pages.len()).sum(),std::sync::atomic::Ordering::Relaxed);
            Ok(requests.iter().map(|_|Ok(())).collect())
        }
        async fn withdraw(&self,_:&PageIdentity,_:&ReplicaKey,_:&Allocation)->Result<()> {Ok(())}
    }
    #[test]
    fn invalidated_copy_source_never_publishes_and_fenced_target_returns_capacity() {
        omni_native_runtime::task::block_on(async {
            for route in 0..4 {
                let transport=Arc::new(LocalTransport::default());
                let source=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,
                    pool:"source".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
                let mut target=source.clone();target.location.pool="target".into();
                for key in [&source,&target] {transport.register_location(key.location.clone(),2,8).unwrap();}
                let metadata=Arc::new(PublicationCount::default());
                let store=Arc::new(ReplicaStore::with_metadata(transport.clone(),Some(metadata.clone())));
                let id=identity(3,"k");
                if route==2 {
                    transport.bind_aligned_group(std::slice::from_ref(&source.location)).unwrap();
                    let allocation=transport.allocate_aligned_group(&[(source.location.clone(),8,1)]).unwrap().remove(0).remove(0);
                    assert!(matches!(transport.write_replica(&allocation,&[4;8]),Completion::Complete));
                    drop(store.adopt_completed(&[(id.clone(),source.clone(),allocation)],||{}).await.unwrap());
                } else {drop(store.initialize(&id,&source,&[4;8]).await.unwrap());}
                let handle=store.page(&id,false).unwrap();
                let invalidate=|| {handle.lock().replicas.get_mut(&source).unwrap().set_phase(ReplicaPhase::Quarantined);true};
                match route {
                    0=>{
                        let results=store.copy_batch_with_gate(&[(id.clone(),source.clone(),target.clone())],
                            |indices|vec![invalidate();indices.len()]).await.unwrap();
                        assert!(results[0].is_err());
                    },
                    1=>{
                        let spec=serde_json::from_value(serde_json::json!({"version":2,"sub_axes":[["k"]],"slice_axes":[["0"]],
                            "tensor":{"page_size":1,"mid_shape":[],"post_shape":[8],"dtype":"u8","dummy_prefix_rows":0,"sliding_window":null},
                            "codec":{"kind":"l1_block"}})).unwrap();
                        store.register_component_layout("rows".into(),"k".into(),spec).unwrap();
                        assert!(store.reshard_with_gate(&ReshardRequest {sources:vec![(id.clone(),source.clone())],
                            targets:vec![(id.clone(),target.clone())]},invalidate).await.is_err());
                    },
                    2=>assert!(store.copy_aligned_with_gate(&id,&source,&[(source.clone(),target.clone())],invalidate).await.is_err()),
                    _=>{
                        let results=store.copy_batch_with_gate(&[(id.clone(),source.clone(),source.clone())],
                            |indices|vec![invalidate();indices.len()]).await.unwrap();
                        assert!(results[0].is_err(),"cache hit must not return an invalidated lease");
                    }}
                assert_eq!(metadata.0.load(std::sync::atomic::Ordering::Relaxed),1);
                assert!(store.acquire(&id,&target).is_err());
                assert_eq!(transport.pool_usage(&target.location).unwrap().available,2);
                assert_eq!(handle.lock().replicas[&source].phase(),ReplicaPhase::Quarantined);
                assert_eq!(handle.lock().replicas[&source].references().count(),0);
            }
        });
    }

    #[derive(Default)]
    struct InvalidateOnRead {
        local:LocalTransport,
        after:Mutex<Option<Box<dyn FnOnce()+Send>>>}
    impl InvalidateOnRead {
        fn invalidate(&self) {let callback=self.after.lock().take();if let Some(callback)=callback {callback();}}
    }
    impl Transport for InvalidateOnRead {
        fn allocate_replica(&self,location:&Location,bytes:usize)->Result<Allocation> {
            self.local.allocate_replica(location,bytes)
        }
        fn write_replica(&self,allocation:&Allocation,bytes:&[u8])->Completion {
            self.local.write_replica(allocation,bytes)
        }
        fn read_replica(&self,allocation:&Allocation)->Result<Vec<u8>> {
            let result=self.local.read_replica(allocation);self.invalidate();result
        }
        fn try_read_replica(&self,allocation:&Allocation)->Result<Option<Vec<u8>>> {
            let result=self.local.try_read_replica(allocation);self.invalidate();result
        }
        fn prepare_host_read(&self,allocations:&[Allocation])->Result<crate::memory::HostRead> {
            let result=self.local.prepare_host_read(allocations);self.invalidate();result
        }
    }
    #[test]
    fn invalidation_during_read_or_prepare_never_returns_bytes_or_a_grant() {
        omni_native_runtime::task::block_on(async {
            let transport=Arc::new(InvalidateOnRead::default());
            let key=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,
                pool:"invalidation".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
            transport.local.register_location(key.location.clone(),1,8).unwrap();
            let store=ReplicaStore::new(transport.clone());let id=identity(2,"k");
            let lease=Arc::new(store.initialize(&id,&key,&[3;8]).await.unwrap());
            let allocation=lease.allocation().clone();
            let page=store.page(&id,false).unwrap();
            for operation in 0..3 {
                page.lock().replicas.get_mut(&key).unwrap().set_phase(ReplicaPhase::Ready);
                let (page,key)=(page.clone(),key.clone());
                *transport.after.lock()=Some(Box::new(move || {
                    page.lock().replicas.get_mut(&key).unwrap().set_phase(ReplicaPhase::Quarantined);
                }));
                let result=match operation {
                    0=>lease.read().map(|_|()),
                    1=>lease.try_read().map(|_|()),
                    _=>ReplicaLease::prepare_host_read(&[lease.clone()]).map(|_|())};
                assert!(matches!(result,Err(DataFlowError::Stale(_))));
                assert!(transport.after.lock().is_none());
            }
            drop(lease);
            // The aborted Host preparation was never exposed. Its actual pin
            // must have dropped; no synthetic quarantine or lost capacity.
            transport.local.free_replica(&allocation).unwrap();
            assert_eq!(transport.local.pool_usage(&key.location).unwrap().available,1);
        });
    }

    #[test]
    fn publication_notification_does_not_wait_for_page_metadata_lock() {
        let store=ReplicaStore::new(Arc::new(LocalTransport::default()));
        let handle=store.page(&identity(1,"a"),true).unwrap();
        let guard=handle.lock();
        let rev=handle.revision_arc();
        let before=rev.load(std::sync::atomic::Ordering::Acquire);
        let wake=CanonicalWake {pages:vec![handle.clone()],events:None};
        let (sent,received)=std::sync::mpsc::channel();
        let worker=std::thread::spawn(move || {drop(wake);sent.send(()).unwrap();});
        received.recv_timeout(std::time::Duration::from_secs(1)).expect("notification must not wait for unrelated metadata work");
        assert_eq!(rev.load(std::sync::atomic::Ordering::Acquire),before+1);
        drop(guard);worker.join().unwrap();
    }

    #[test]
    fn slot_lookup_isolates_resource_revision_schema_and_page_boundaries() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());
        let key=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"boundaries".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        transport.register_location(key.location.clone(),20,8).unwrap();
        let store=ReplicaStore::new(transport);
        let mut identities=Vec::new();
        for page_id in [0,1,u64::MAX-1,u64::MAX] {for component in ["a","aa","z","组件"] {identities.push(identity(page_id,component));}}
        for field in 0..3 {
            let mut other=identity(u64::MAX,"other");
            match field {0=>other.parameter="resource-other".into(),1=>other.revision="other".into(),_=>other.schema="other".into()};
            identities.push(other);
        }
        for id in &identities {drop(store.initialize(id,&key,&[1;8]).await.unwrap());}
        for id in &identities {
            let lease=store.acquire(id,&key).unwrap();
            assert_eq!(store.slot_records(id,&key).unwrap(),vec![(id.clone(),key.clone(),lease.allocation().clone())]);
        }
        for id in &identities {store.evict(id,&key).await.unwrap();}
        store.collect_empty();
        assert!(store.replica_index.lock()[&key.location].inventory.lock().rows.is_empty());
    })}

    #[test]
    fn replica_index_tracks_failed_allocations_copies_readers_and_eviction() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());
        let key=|pool:&str|ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,
            pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let hot=key("hot");let cold=key("cold");
        for key in [&hot,&cold] {transport.register_location(key.location.clone(),1,8).unwrap();}
        let store=ReplicaStore::new(transport);
        let page=|id|PageIdentity {parameter:"parameter".into(),revision:"r".into(),schema:"s".into(),component:"field".into(),page_id:id};
        let reader=store.initialize(&page(0),&hot,&[7;8]).await.unwrap();
        assert!(store.initialize(&page(1),&hot,&[8;8]).await.is_err());
        assert_eq!(store.replica_index.lock()[&hot.location].inventory.lock().scans[&hot].len(),1,"failed allocation must not leave a scan member");
        assert!(store.idle_pages(&hot,1,16,&mut Default::default()).is_empty(),"live reader remains authoritative");
        drop(reader);
        drop(store.copy(&page(0),&hot,&cold).await.unwrap());
        assert!(store.idle_pages_missing(&hot,Some(&cold),1,16,&mut Default::default()).is_empty());
        store.evict(&page(0),&hot).await.unwrap();
        assert!(store.replica_index.lock()[&hot.location].inventory.lock().scans[&hot].is_empty());
        drop(store.copy(&page(0),&cold,&hot).await.unwrap());
        assert_eq!(store.idle_pages(&hot,1,16,&mut Default::default()),vec![page(0)]);
        assert_eq!(store.acquire(&page(0),&hot).unwrap().read().unwrap(),vec![7;8]);
        store.evict(&page(0),&hot).await.unwrap();store.evict(&page(0),&cold).await.unwrap();
        assert!(store.replica_index.lock().values().all(|pool|pool.inventory.lock().scans.values().all(|scan|scan.is_empty())));
    })}

    #[test]
    fn bounded_scan_revisits_reused_slots_after_wrap() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());
        let key=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,
            pool:"scan-reuse".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        transport.register_location(key.location.clone(),2,8).unwrap();
        let store=ReplicaStore::new(transport);
        for id in 10..12 {drop(store.initialize(&identity(id,"a"),&key,&[1;8]).await.unwrap());}
        let mut cursor=ReplicaScanCursor::default();
        let first=store.idle_pages(&key,1,1,&mut cursor).pop().unwrap();
        let old=store.acquire(&first,&key).unwrap().allocation().clone();
        store.evict(&first,&key).await.unwrap();
        let replacement=identity(0,"new");
        let lease=store.initialize(&replacement,&key,&[2;8]).await.unwrap();
        assert_eq!(lease.allocation().slot,old.slot);assert!(lease.allocation().generation>old.generation);drop(lease);
        let mut wrapped=false;let mut found=false;
        for _ in 0..4 {
            let pages=store.idle_pages(&key,1,1,&mut cursor);
            assert!(!pages.contains(&first));
            if pages.contains(&replacement) {assert!(wrapped);found=true;break;}
            wrapped|=cursor.finished();
        }
        assert!(found,"reusing a slot behind the cursor must not lose it");
    })}

    #[test]
    fn tier_scan_unrelated_inventory_probe() { omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());
        let key=|pool:&str|ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,
            pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let unrelated=key("weights");let target=key("target");
        transport.register_location(unrelated.location.clone(),4096,8).unwrap();
        transport.register_location(target.location.clone(),2,8).unwrap();
        let store=ReplicaStore::new(transport);
        let page=|id|PageIdentity {parameter:"parameter".into(),revision:"r".into(),schema:"s".into(),component:"field".into(),page_id:id};
        for id in 0..4096 {drop(store.initialize(&page(id),&unrelated,&[1;8]).await.unwrap());}
        let wanted=page(10000);drop(store.initialize(&wanted,&target,&[2;8]).await.unwrap());
        let started=std::time::Instant::now();let mut scans=0;
        for _ in 0..30 {
            let mut cursor=ReplicaScanCursor::default();let mut found=false;
            for _ in 0..1000 {
                scans+=1;
                if store.idle_pages(&target,1,16,&mut cursor).contains(&wanted) {found=true;break;}
            }
            assert!(found);assert_eq!(store.acquire(&wanted,&target).unwrap().read().unwrap(),vec![2;8]);
        }
        eprintln!("tier_scan_probe unrelated=4096 repetitions=30 budget=16 scans={} elapsed_ms={:.3}",scans,started.elapsed().as_secs_f64()*1000.0);
    })}

    #[test]
    fn indexed_idle_scan_skips_unrelated_replicas_and_reports_full_cycle() { omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());
        let location=Location {endpoint:"local".into(),epoch:1,pool:"scan".into(),
            storage:StorageMedium::Host {numa:None,pinned:false}};
        transport.register_location(location.clone(),2,8).unwrap();
        let store=ReplicaStore::new(transport);
        let in_shard=|parameter:&str,shard:usize| {
            (0..10_000).map(|page_id|PageIdentity {parameter:parameter.into(),revision:"v1".into(),
                schema:"rows".into(),component:"data".into(),page_id})
                .find(|page| {
                    page_shard(page.page_id,store.pages.len())==shard
                }).unwrap()
        };
        let dummy=in_shard("other",0);
        let target=in_shard("kv",store.pages.len()-1);
        let other_key=ReplicaKey {location:location.clone(),layout:"other".into()};
        let target_key=ReplicaKey {location,layout:"target".into()};
        drop(store.initialize(&dummy,&other_key,&[1;8]).await.unwrap());
        drop(store.initialize(&target,&target_key,&[2;8]).await.unwrap());

        let mut cursor=ReplicaScanCursor::default();
        assert_eq!(store.idle_pages(&target_key,1,1,&mut cursor),vec![target]);
        assert!(!cursor.finished());
        assert!(store.idle_pages(&target_key,1,1,&mut cursor).is_empty());
        assert!(cursor.finished());
    }) }
}

#[cfg(test)]
mod session_protection_tests {
    use super::*;
    use std::{io::Read,os::unix::net::UnixStream};
    fn protected_pages(count:usize)->(ReplicaStore,ReplicaKey,Vec<PageIdentity>) {
        omni_native_runtime::task::block_on(async {
            let transport=Arc::new(crate::global_param::local_transport::LocalTransport::default());
            let key=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,
                pool:"p".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
            transport.register_location(key.location.clone(),count,8).unwrap();
            let store=ReplicaStore::new(transport);let pages=(0..count).map(|id|PageIdentity {parameter:"resource".into(),revision:"r".into(),
                schema:"s".into(),component:"x".into(),page_id:id as u64}).collect::<Vec<_>>();
            for page in &pages {drop(store.initialize(page,&key,&[1;8]).await.unwrap());}
            (store,key,pages)
        })
    }
    #[test]
    fn incremental_protection_keeps_prefix_and_original_error_order() {
        let (store,key,pages)=protected_pages(3);
        let removing=store.page(&pages[1],false).unwrap();
        removing.lock().replicas.get_mut(&key).unwrap().set_phase(ReplicaPhase::Removing);
        let cold=PageIdentity {parameter:"unprocessed".into(),page_id:99,..pages[0].clone()};
        let invalid=PageIdentity {parameter:"".into(),..cold.clone()};
        let mut accepted=Vec::new();
        assert!(matches!(store.protect_session_pages_into("s",vec![pages[0].clone(),pages[0].clone(),pages[1].clone(),cold.clone(),invalid.clone()],
            |identity,guard|accepted.push((identity,guard))),Err(DataFlowError::Busy(_))));
        assert_eq!(accepted.len(),2);
        assert_eq!(store.page(&pages[0],false).unwrap().lock().protection_count(),2);
        assert!(store.find_existing_pages(std::slice::from_ref(&cold))[0].is_none(),"future misses must not create pages");assert!(matches!(store.protect_session_pages_into("s",vec![invalid,pages[1].clone()],|_,_|panic!("invalid first input")),Err(DataFlowError::Invalid(_))));
        drop(accepted);
        removing.lock().replicas.get_mut(&key).unwrap().set_phase(ReplicaPhase::Ready);
        let mut accepted=Vec::new();
        store.protect_session_pages_into("s",vec![cold.clone(),pages[2].clone()],|id,guard|accepted.push((id,guard))).unwrap();
        assert_eq!(accepted.iter().map(|(id,_)|id).collect::<Vec<_>>(),vec![&cold,&pages[2]]);
        drop(accepted);
        assert!(store.protect_session_pages_into("",vec![],|_,_|unreachable!()).is_ok());
        assert!(store.protect_session_pages_into("",vec![pages[0].clone()],|_,_|unreachable!()).is_err());
        for page in &pages {assert!(store.page(page,false).unwrap().lock().protection_count()==0);}
    }
    #[test]
    #[ignore="isolated canonical guard acquisition; not IO or end-to-end throughput"]
    fn incremental_protection_batch_local_cost() {
        use std::{hint::black_box,time::Instant};
        let concurrency=std::env::var("PROTECTION_BENCH_CONCURRENCY").map(|v|v.parse::<usize>().unwrap()).unwrap_or(1);
        assert!((1..=128).contains(&concurrency));
        for fields in [1,27] {
            let store=ReplicaStore::new(Arc::new(crate::global_param::local_transport::LocalTransport::default()));
            let pages=(0..fields).flat_map(|field|(0..960).map(move |page_id|PageIdentity {
                parameter:"qualified.parameter.for.shared.layout".into(),revision:"revision".into(),schema:"schema".into(),
                component:format!("component-{field}").into(),page_id})).collect::<Vec<_>>();
            let locators=store.create_pages(pages.iter()).unwrap();
            for round in 0..6 {for mode in [round%2,1-round%2] {
                let barrier=std::sync::Barrier::new(concurrency);
                let times=std::thread::scope(|scope| {
                    let tasks=(0..concurrency).map(|_|scope.spawn(|| {
                        let input=pages.clone();let mut held=Vec::with_capacity(input.len());barrier.wait();
                        let start=Instant::now();let cpu=crate::util::thread_cpu_ns();
                        if mode==0 {for id in input {let guard=store.protect_session_page("holder",&id).unwrap();held.push((id,guard));}}
                        else {store.protect_session_pages_into("holder",input,|id,guard|held.push((id,guard))).unwrap();}
                        let elapsed=(start.elapsed().as_secs_f64()*1000.,(crate::util::thread_cpu_ns()-cpu) as f64/1e6);
                        black_box(&held);SessionPageProtection::release_many(held.into_iter().map(|(_,guard)|guard));elapsed
                    })).collect::<Vec<_>>();
                    tasks.into_iter().map(|task|task.join().unwrap()).collect::<Vec<_>>()
                });
                let (wall,cpu)=times.into_iter().fold((0.,0.),|(w,c),(nw,nc)|(w+nw,c+nc));
                eprintln!("incremental_protection fields={fields} pages=960 concurrency={concurrency} round={round} mode={mode} task_wall_ms={:.6} cpu_ms={:.6}",wall/concurrency as f64,cpu/concurrency as f64);
                assert!(locators.iter().all(|page|page.lock().protection_count()==0));
            }}
        }
    }
    #[test]
    fn batch_release_notifies_each_original_owner_and_keeps_remaining_guards() {
        let owners=[protected_pages(4),protected_pages(4)];
        let mut reads=Vec::new();let mut writes=Vec::new();let mut guards=Vec::new();let mut retained=Vec::new();
        for (store,_,pages) in &owners {
            let (read,write)=UnixStream::pair().unwrap();read.set_nonblocking(true).unwrap();write.set_nonblocking(true).unwrap();
            let write=Arc::new(write);store.capacity_events().unwrap().attach_reactor(&write);
            reads.push(read);writes.push(write);
            retained.push(store.protect_session_page("retained",&pages[0]).unwrap());
            guards.extend(pages.iter().map(|page|store.protect_session_page("released",page).unwrap()));
        }
        SessionPageProtection::release_many(guards);
        for ((store,key,pages),read) in owners.iter().zip(&mut reads) {
            assert_eq!(read.read(&mut [0;64]).unwrap(),1,"one wake per original capacity owner");
            assert_eq!(store.page(&pages[0],false).unwrap().lock().protection_count(),1);
            assert!(store.page(&pages[1],false).unwrap().lock().protection_count()==0);
            omni_native_runtime::task::block_on(async {
                assert!(store.evict(&pages[0],key).await.is_err());
                store.evict(&pages[1],key).await.unwrap();
            });
        }
        SessionPageProtection::release_many(retained);
        for (store,key,pages) in owners {
            omni_native_runtime::task::block_on(store.evict(&pages[0],&key)).unwrap();
        }
    }
    #[test]
    #[ignore="isolated real session-guard release and native wake benchmark"]
    fn batched_protection_release_local_cost() {
        use std::{hint::black_box,time::Instant};
        let (store,_,pages)=protected_pages(26000);
        let (mut read,write)=UnixStream::pair().unwrap();read.set_nonblocking(true).unwrap();write.set_nonblocking(true).unwrap();
        let write=Arc::new(write);store.capacity_events().unwrap().attach_reactor(&write);
        let mut times=[Vec::new(),Vec::new()];
        for round in 0..8 {
            for mode in [round%2,1-round%2] {
                while read.read(&mut [0;8192]).is_ok() {}
                let guards=pages.iter().map(|p|store.protect_session_page("release",p).unwrap()).collect::<Vec<_>>();
                let start=Instant::now();
                if mode==0 {drop(guards);}else{SessionPageProtection::release_many(guards);}
                times[mode].push(start.elapsed().as_secs_f64()*1000.);
                black_box(store.page(&pages[0],false).unwrap().lock().protection_count()==0);
            }
        }
        println!("session_guard_release pages=26000 pairs=8 per_page_wake_ms={:?} batched_wake_ms={:?}",times[0],times[1]);
    }
    #[test]
    fn batch_protection_keeps_duplicates_and_rolls_back_partial_failure() {
        let (store,key,pages)=protected_pages(3);
        let mut ids=pages.clone();ids.push(pages[0].clone());
        let mut guards=store.protect_session_pages("shared",ids.iter()).unwrap();
        assert_eq!(guards.len(),4);
        assert_eq!(store.page(&pages[0],false).unwrap().lock().protection_count(),2);
        drop(guards.pop());
        assert!(omni_native_runtime::task::block_on(store.evict(&pages[0],&key)).is_err());
        SessionPageProtection::release_many(guards);
        let removing=store.page(&pages[1],false).unwrap();
        removing.lock().replicas.get_mut(&key).unwrap().set_phase(ReplicaPhase::Removing);
        assert!(matches!(store.protect_session_pages("partial",pages.iter()),Err(DataFlowError::Busy(_))));
        for page in &pages {assert!(store.page(page,false).unwrap().lock().protection_count()==0);}
        removing.lock().replicas.get_mut(&key).unwrap().set_phase(ReplicaPhase::Ready);
        assert!(store.protect_session_pages("",pages.iter()).is_err());
        for page in &pages {omni_native_runtime::task::block_on(store.evict(page,&key)).unwrap();}
    }
    #[test]
    #[ignore="isolated canonical session protection directory benchmark"]
    fn batched_protection_acquire_local_cost() {
        use std::{hint::black_box,time::Instant};
        let (store,_,pages)=protected_pages(26000);
        let mut times=[Vec::new(),Vec::new()];
        for round in 0..8 {
            for mode in [round%2,1-round%2] {
                let start=Instant::now();
                let guards=if mode==0 {
                    pages.iter().map(|p|store.protect_session_page("acquire",p).unwrap()).collect()
                } else {store.protect_session_pages("acquire",pages.iter()).unwrap()};
                times[mode].push(start.elapsed().as_secs_f64()*1000.);
                black_box(&guards);SessionPageProtection::release_many(guards);
            }
        }
        println!("session_guard_acquire pages=26000 pairs=8 single_ms={:?} batch_ms={:?}",times[0],times[1]);
    }
    #[test]
    fn different_holders_of_one_session_share_protection_until_last_release() { omni_native_runtime::task::block_on(async {
        let transport=Arc::new(crate::global_param::local_transport::LocalTransport::default());
        let key=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"p".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        transport.register_location(key.location.clone(),1,8).unwrap();
        let store=ReplicaStore::new(transport);let page=PageIdentity {parameter:"arbitrary".into(),revision:"r".into(),schema:"s".into(),component:"x".into(),page_id:1};
        drop(store.initialize(&page,&key,&[1;8]).await.unwrap());
        let upstream=store.protect_session_page("session",&page).unwrap();
        let downstream=store.protect_session_page("session",&page).unwrap();
        assert_eq!(store.page(&page,false).unwrap().lock().protection_count(),2);
        drop(upstream);assert!(store.evict(&page,&key).await.is_err());
        let independent=store.protect_session_page("another-session",&page).unwrap();
        assert_eq!(store.page(&page,false).unwrap().lock().protection_count(),2);
        drop(downstream);assert!(store.evict(&page,&key).await.is_err());
        drop(independent);assert!(store.page(&page,false).unwrap().lock().protection_count()==0);
        store.evict(&page,&key).await.unwrap();
    }) }
    #[test]
    fn tier1_exclusive_takeover_reuses_physical_slot_zero_copy_and_blocks_readers_or_hot_prefix() { omni_native_runtime::task::block_on(async {
        let transport=Arc::new(crate::global_param::local_transport::LocalTransport::default());
        let key=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"p".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        // Pool has ONLY 1 slot: proves takeover allocates ZERO extra slots and performs ZERO copies.
        transport.register_location(key.location.clone(),1,64).unwrap();
        let store=ReplicaStore::new(transport.clone());let page=PageIdentity {parameter:"kv_cache".into(),revision:"r".into(),schema:"s".into(),component:"full".into(),page_id:42};
        let mut payload=vec![0u8;64];
        for (idx,b) in payload[..16].iter_mut().enumerate() {*b=(idx+1) as u8;}
        let lease=store.initialize(&page,&key,&payload).await.unwrap();
        let orig_slot=lease.allocation().slot;
        let orig_gen=lease.allocation().generation;
        // While a reader holds the replica, Tier-1 takeover MUST refuse (return None).
        assert!(store.try_takeover_exclusive(&page,&key,1).await.unwrap().is_none());
        drop(lease);
        // With zero readers and frequency <= 1, Tier-1 takeover succeeds in place on the exact slot.
        let reopened=store.try_takeover_exclusive(&page,&key,1).await.unwrap().expect("expected zero-copy takeover");
        assert_eq!(reopened.slot,orig_slot);
        assert!(reopened.generation>orig_gen);
        assert!(reopened.writable());
        // Verify valid prefix bytes [0..16) are preserved in-place without any copy!
        let preserved=transport.read_replica(&reopened).unwrap();
        assert_eq!(&preserved[..16],&payload[..16]);
        // Old replica entry is gone from catalog.
        assert!(store.acquire(&page,&key).is_err());
        transport.free_replica(&reopened).unwrap();
    }) }
    #[test]
    fn tier1_local_takeover_unmounts_scheme_a_incomplete_tail_and_rejects_complete_macro_block() { omni_native_runtime::task::block_on(async {
        let transport=Arc::new(crate::global_param::local_transport::LocalTransport::default());
        let key=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"p".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        transport.register_location(key.location.clone(),8,64).unwrap();
        let store=ReplicaStore::with_metadata(transport.clone(),None);
        store.set_macro_page_policy(macro_page::MacroPagePolicy::with_macro_pages(4).unwrap());
        let mk=|pid:u64| PageIdentity {parameter:"kv_cache".into(),revision:"r".into(),schema:"s".into(),component:"full".into(),page_id:pid};
        let scope=macro_page::MacroScope {parameter:"kv_cache".into(),revision:"r".into(),schema:"s".into(),anchor_location:key.location.clone()};

        // 1. Complete macro block [1..=4]: takeover MUST refuse so macro integrity stays intact.
        for pid in 1..=4u64 {
            drop(store.initialize(&mk(pid),&key,&[pid as u8;64]).await.unwrap());
        }
        store.macro_directory().mount_block(scope.clone(),4,vec![1,2,3,4],"full".into(),key.clone(),0,false).unwrap();
        assert!(store.try_takeover_local_exclusive(&mk(4),&key,1).unwrap().is_none());
        assert!(store.macro_directory().get_block(&scope,4).is_some());

        // 2. Incomplete Scheme-A partial tail [10, 11]: takeover on tail 11 must succeed AND cleanly unmount block 11.
        for pid in [10u64,11u64] {
            drop(store.initialize(&mk(pid),&key,&[pid as u8;64]).await.unwrap());
        }
        store.macro_directory().mount_block_with_options(scope.clone(),11,vec![10,11],"full".into(),key.clone(),1,false,false,false,100).unwrap();
        // Non-tail page 10 inside incomplete block must NOT be stolen.
        assert!(store.try_takeover_local_exclusive(&mk(10),&key,1).unwrap().is_none());
        let reopened=store.try_takeover_local_exclusive(&mk(11),&key,1).unwrap().expect("tail takeover");
        assert!(store.macro_directory().get_block(&scope,11).is_none(),"takeover must unmount superseded incomplete tail block");
        assert_eq!(store.macro_directory().fine_page_refcount(&scope,10),0);
        assert_eq!(store.macro_directory().fine_page_refcount(&scope,11),0);
        transport.free_replica(&reopened).unwrap();
    }) }
    #[test]
    fn tier2_valid_prefix_cow_copies_only_valid_bytes_and_preserves_source() { omni_native_runtime::task::block_on(async {
        let transport=Arc::new(crate::global_param::local_transport::LocalTransport::default());
        let key=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"p".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        transport.register_location(key.location.clone(),2,64).unwrap();
        let store=ReplicaStore::new(transport.clone());let page=PageIdentity {parameter:"kv_cache".into(),revision:"r".into(),schema:"s".into(),component:"full".into(),page_id:7};
        let mut payload=vec![0xAAu8;64];
        for (idx,b) in payload[..16].iter_mut().enumerate() {*b=(idx+10) as u8;}
        let src_lease=store.initialize(&page,&key,&payload).await.unwrap();
        // Allocate a second target slot, pre-fill with 0x55 sentinel, and copy only the 16-byte valid prefix!
        let dst=transport.allocate_replicas(&key.location,64,1).unwrap().remove(0);
        assert!(matches!(transport.write_replica(&dst,&vec![0x55u8;64]),crate::memory::Completion::Complete));
        let comp=transport.clone().copy_replicas_bounded_async(vec![(src_lease.allocation().clone(),dst.clone(),16)]).await;
        assert!(matches!(comp,crate::memory::Completion::Complete));
        let copied=transport.read_replica(&dst).unwrap();
        assert_eq!(&copied[..16],&payload[..16],"valid prefix must match source");
        assert_eq!(&copied[16..],&vec![0x55u8;48][..],"tail beyond valid_bytes must remain untouched (not copied)");
        drop(src_lease);
        transport.free_replica(&dst).unwrap();
    }) }
    #[test]
    fn local_partial_adoption_skips_metaserver_and_reuses_in_place_without_metadata_rpc() { omni_native_runtime::task::block_on(async {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct CountingMeta { publishes: AtomicUsize, withdraws: AtomicUsize }
        #[async_trait::async_trait]
        impl crate::global_param::metadata::ReplicaMetadata for CountingMeta {
            async fn publish(&self, _: &PageIdentity, _: &ReplicaKey, _: &Allocation) -> Result<()> {
                self.publishes.fetch_add(1, Ordering::Relaxed); Ok(())
            }
            async fn withdraw(&self, _: &PageIdentity, _: &ReplicaKey, _: &Allocation) -> Result<()> {
                self.withdraws.fetch_add(1, Ordering::Relaxed); Ok(())
            }
            async fn publish_batch(&self, _: &[(PageIdentity, ReplicaKey, Allocation)]) -> Result<()> {
                self.publishes.fetch_add(1, Ordering::Relaxed); Ok(())
            }
            async fn publish_requests(&self, reqs: &[crate::global_param::metadata::Publication]) -> Result<Vec<Result<()>>> {
                self.publishes.fetch_add(reqs.len(), Ordering::Relaxed);
                Ok(reqs.iter().map(|_| Ok(())).collect())
            }
        }
        let transport = Arc::new(crate::global_param::local_transport::LocalTransport::default());
        let key = ReplicaKey { layout: "full".into(), location: Location { endpoint: "local".into(), epoch: 1, pool: "l1".into(), storage: StorageMedium::Host { numa: None, pinned: false } } };
        transport.register_location(key.location.clone(), 2, 64).unwrap();
        let meta = Arc::new(CountingMeta { publishes: AtomicUsize::new(0), withdraws: AtomicUsize::new(0) });
        let store = ReplicaStore::with_metadata(transport.clone(), Some(meta.clone()));
        let partial_page = PageIdentity { parameter: "kv_cache".into(), revision: "r".into(), schema: "s".into(), component: "full".into(), page_id: 99 };
        let alloc = transport.allocate_replicas(&key.location, 64, 1).unwrap().remove(0);
        let orig_slot = alloc.slot;
        assert!(matches!(transport.write_replica(&alloc, &[0xABu8; 64]), crate::memory::Completion::Complete));
        // Local-only adoption for a partial tail: ZERO Metaserver publish calls.
        let leases = store.adopt_completed_local(&[(partial_page.clone(), key.clone(), alloc)], |_| {}).await.unwrap();
        assert_eq!(meta.publishes.load(Ordering::Relaxed), 0);
        assert_eq!(meta.withdraws.load(Ordering::Relaxed), 0);
        drop(leases);
        // First reuse hits Tier-1 zero-copy in-place takeover: ZERO Metaserver withdraw calls.
        let reopened = store.try_takeover_local_exclusive(&partial_page, &key, 1).unwrap().expect("local partial takeover");
        assert_eq!(reopened.slot, orig_slot);
        assert_eq!(meta.publishes.load(Ordering::Relaxed), 0);
        assert_eq!(meta.withdraws.load(Ordering::Relaxed), 0);
        // Re-adopt locally and evict: ZERO Metaserver withdraw calls.
        let leases2 = store.adopt_completed_local(&[(partial_page.clone(), key.clone(), reopened)], |_| {}).await.unwrap();
        drop(leases2);
        store.evict(&partial_page, &key).await.unwrap();
        assert_eq!(meta.publishes.load(Ordering::Relaxed), 0);
        assert_eq!(meta.withdraws.load(Ordering::Relaxed), 0);
    }) }
    #[test]
    fn exclusive_takeover_marks_partial_tail_evicted_in_prefix_topology() { omni_native_runtime::task::block_on(async {
        let transport = Arc::new(crate::global_param::local_transport::LocalTransport::default());
        let key = ReplicaKey {
            layout: "full".into(),
            location: Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "l1".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            },
        };
        transport.register_location(key.location.clone(), 4, 64).unwrap();
        let store = ReplicaStore::new(transport.clone());
        let mk = |pid: u64| PageIdentity {
            parameter: "kv_cache".into(),
            revision: "r".into(),
            schema: "s".into(),
            component: "full".into(),
            page_id: pid,
        };
        let ns = crate::global_param::replicas::prefix_topology::PrefixNamespace::new("kv_cache".into(), "r".into(), "s".into());
        store.prefix_topology().register_sequence(&ns, &[10, 11]);
        let p10 = mk(10);
        let p11 = mk(11);
        let l10 = store.initialize(&p10, &key, &[1u8; 64]).await.unwrap();
        let l11 = store.initialize(&p11, &key, &[2u8; 64]).await.unwrap();
        drop(l10);
        drop(l11);
        // While p11 is resident, parent p10 cannot be evicted under PrefixTailOnly.
        assert!(!store.prefix_topology().can_evict_fine_page(
            &ns, 10, &key.location, false, crate::global_param::tier_cost::TierEvictionPolicy::PrefixTailOnly
        ));
        // Exclusive takeover removes p11 from PageDirectory AND PrefixTopology,
        // immediately unblocking parent p10 (no immortal ghost child).
        let reopened = store.try_takeover_local_exclusive(&p11, &key, 1).unwrap().expect("takeover p11");
        assert!(store.prefix_topology().can_evict_fine_page(
            &ns, 10, &key.location, false, crate::global_param::tier_cost::TierEvictionPolicy::PrefixTailOnly
        ));
        transport.free_replica(&reopened).unwrap();

        // Verify async try_takeover_exclusive clears PrefixTopology too.
        store.prefix_topology().register_sequence(&ns, &[10, 12]);
        let p12 = mk(12);
        let l12 = store.initialize(&p12, &key, &[3u8; 64]).await.unwrap();
        drop(l12);
        assert!(!store.prefix_topology().can_evict_fine_page(
            &ns, 10, &key.location, false, crate::global_param::tier_cost::TierEvictionPolicy::PrefixTailOnly
        ));
        let reopened2 = store.try_takeover_exclusive(&p12, &key, 1).await.unwrap().expect("takeover p12");
        assert!(store.prefix_topology().can_evict_fine_page(
            &ns, 10, &key.location, false, crate::global_param::tier_cost::TierEvictionPolicy::PrefixTailOnly
        ));
        transport.free_replica(&reopened2).unwrap();
    }) }
    #[test]
    fn ready_bytes_published_hint_falls_back_to_offloaded_local_host_replica() { omni_native_runtime::task::block_on(async {
        let transport = Arc::new(crate::global_param::local_transport::LocalTransport::default());
        let ssd_dir = tempfile::tempdir().unwrap();
        let primary_key = ReplicaKey {
            layout: "ml-d-00112233".into(),
            location: Location { endpoint: "local".into(), epoch: 1, pool: "primary0".into(), storage: StorageMedium::Host { numa: None, pinned: false } }};
        let host_key = ReplicaKey {
            layout: "ml-d-00112233".into(),
            location: Location { endpoint: "local".into(), epoch: 1, pool: "host0".into(), storage: StorageMedium::Host { numa: None, pinned: false } }};
        let ssd_key = ReplicaKey {
            layout: "ml-d-00112233".into(),
            location: Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "ssd0".into(),
                storage: StorageMedium::File { volume: "ssd".into() },
            },
        };
        transport.register_location(primary_key.location.clone(), 4, 64).unwrap();
        transport.register_location(host_key.location.clone(), 4, 64).unwrap();
        transport
            .register_pool(
                ssd_key.location.clone(),
                4,
                64,
                crate::memory::PhysicalPoolConfig::File {
                    directory: ssd_dir.path().to_path_buf(),
                    durability: crate::memory::FileDurability::SyncData,
                },
            )
            .unwrap();
        let store = ReplicaStore::new(transport);let page = PageIdentity { parameter: "kv_cache".into(), revision: "r".into(), schema: "s".into(), component: "l0".into(), page_id: 7 };
        drop(store.initialize(&page, &primary_key, &[0x5Au8; 64]).await.unwrap());
        // Offload primary -> cold Host and evict primary copy (simulating reclaim before async Redis sync flushes).
        drop(store.copy(&page, &primary_key, &host_key).await.unwrap());
        store.evict(&page, &primary_key).await.unwrap();
        // Remote export admission querying the stale primary (or Device) ReplicaKey must resolve the offloaded Host copy.
        let stale_dev_key = ReplicaKey {
            layout: "ml-d-00112233".into(),
            location: Location { endpoint: "local".into(), epoch: 1, pool: "gpu0".into(), storage: StorageMedium::Device { device: 0 } }};
        assert_eq!(store.ready_bytes_published_hint(&page, &primary_key).unwrap(), 64);
        assert_eq!(store.ready_bytes_published_hint(&page, &stale_dev_key).unwrap(), 64);
        assert_eq!(
            store.ready_bytes_published_hint_batch(std::iter::once((&page, &stale_dev_key))).unwrap(),
            vec![(64, host_key.location.clone())]
        );
        // Different layout must NOT match the offloaded fallback.
        let wrong_layout = ReplicaKey { layout: "ml-d-other".into(), location: stale_dev_key.location.clone() };
        assert!(store.ready_bytes_published_hint(&page, &wrong_layout).is_err());

        // Offload Host -> File (SSD) and evict Host: remote export admission and
        // acquisition must fall back to the Ready File replica and report the
        // File Location so remote staging admission budgets packed Host staging.
        drop(store.copy(&page, &host_key, &ssd_key).await.unwrap());
        store.evict(&page, &host_key).await.unwrap();
        assert_eq!(store.ready_bytes_published_hint(&page, &host_key).unwrap(), 64);
        assert_eq!(
            store.ready_bytes_published_hint_batch(std::iter::once((&page, &host_key))).unwrap(),
            vec![(64, ssd_key.location.clone())]
        );
        let expected_host = crate::global_param::metadata::redis::PublishedReplica {
            id: crate::global_param::metadata::redis::PublishedReplica::id_for(&host_key).unwrap(),
            provider: "local".into(),
            epoch: "1".into(),
            layout: "ml-d-00112233".into(),
            generation: "1".into(),
            slot: "0".into(),
            bytes: "64".into(),
            state: "ready".into(),
        };
        let fallback_lease = store
            .acquire_offloaded_host_fallback(
                None,
                &page,
                &host_key,
                &expected_host,
                crate::global_param::tier_cost::AllowedSourceMedia::ALL,
            )
            .expect("must fall back from evicted Host replica to Ready File (SSD) replica");
        assert_eq!(fallback_lease.allocation().location, ssd_key.location);
        let disallow_file = crate::global_param::tier_cost::AllowedSourceMedia {
            device: true,
            host: true,
            file: false,
        };
        assert!(
            store
                .acquire_offloaded_host_fallback(None, &page, &host_key, &expected_host, disallow_file)
                .is_none(),
            "must refuse silent SSD fallback when consumer disallowed File media"
        );
    }) }

    #[test]
    fn select_reshard_sources_never_selects_stale_self_target_and_local_export_falls_back_or_marks_stale() {
        omni_native_runtime::task::block_on(async {
            use crate::core::layout::{Codec, DType, LayoutSpec, TensorSchema};
            use crate::global_param::local_transport::LocalTransport;
            use crate::global_param::metadata::redis::PublishedReplica;
            let transport = Arc::new(LocalTransport::default());
            let target_key = ReplicaKey {
                layout: "cp0".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "gpu0".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false }}};
            let host_key = ReplicaKey {
                layout: "cp0".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "host0".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false }}};
            let remote_key = ReplicaKey {
                layout: "cp0".into(),
                location: Location {
                    endpoint: "10.0.0.2:5000".into(),
                    epoch: 1,
                    pool: "gpu0".into(),
                    storage: StorageMedium::Device { device: 0 }}};
            transport.register_location(target_key.location.clone(), 4, 16).unwrap();
            transport.register_location(host_key.location.clone(), 4, 16).unwrap();
            let store = Arc::new(ReplicaStore::new(transport.clone()));
            let spec = LayoutSpec {
                version: 2,
                sub_axes: vec![vec!["k".into()]],
                slice_axes: vec![vec!["h0".into()]],
                tensor: TensorSchema {
                    page_size: 4,
                    mid_shape: vec![],
                    post_shape: vec![2],
                    dtype: DType::Bf16,
                    dummy_prefix_rows: 0,
                    sliding_window: None},
                codec: Codec::L1Block {}};
            store.register_component_layout("cp0".into(), "l0".into(), spec).unwrap();
            let page = PageIdentity {
                parameter: "kv".into(),
                revision: "r1".into(),
                schema: "s1".into(),
                component: "l0".into(),
                page_id: 7};
            let stale_self = PublishedReplica {
                id: PublishedReplica::id_for(&target_key).unwrap(),
                provider: target_key.location.endpoint.clone(),
                epoch: target_key.location.epoch.to_string(),
                layout: target_key.layout.clone(),
                generation: "1".into(),
                slot: "0".into(),
                bytes: "16".into(),
                state: "ready".into()};
            let remote_desc = PublishedReplica {
                id: PublishedReplica::id_for(&remote_key).unwrap(),
                provider: remote_key.location.endpoint.clone(),
                epoch: remote_key.location.epoch.to_string(),
                layout: remote_key.layout.clone(),
                generation: "1".into(),
                slot: "0".into(),
                bytes: "16".into(),
                state: "ready".into()};

            assert!(
                store.select_reshard_sources(&page, &target_key, std::slice::from_ref(&stale_self)).unwrap().is_none(),
                "stale self-target must be filtered out"
            );
            let chosen = store
                .select_reshard_sources(&page, &target_key, &[stale_self.clone(), remote_desc.clone()])
                .unwrap()
                .expect("remote peer must still be selected");
            assert_eq!(chosen.len(), 1);
            assert_eq!(chosen[0].id, remote_desc.id);

            let scope = Arc::new(crate::lifecycle::RequestScope::new(
                crate::lifecycle::OwnerToken { epoch: 1, id: 1 },
                1,
                Arc::new(std::sync::atomic::AtomicBool::new(false)),
            ));
            let incoming = store.prepare_incoming(&[(page.clone(), target_key.clone(), 16)]).unwrap();
            let err = store
                .acquire_local_export_source_exact(&scope, &page, &target_key, &stale_self)
                .await
                .err()
                .expect("Writing local source without fallback must fail");
            assert!(matches!(err, DataFlowError::Stale(_)), "expected Stale, got {err:?}");
            drop(incoming);

            // Now initialize on host_key first, then start a concurrent Writing incoming on target_key.
            let _host_lease = store.initialize(&page, &host_key, &[0x5au8; 16]).await.unwrap();
            let incoming = store.prepare_incoming(&[(page.clone(), target_key.clone(), 16)]).unwrap();
            let fallback = store
                .acquire_local_export_source_exact(&scope, &page, &target_key, &stale_self)
                .await
                .expect("Writing local GPU source should fall back to Ready local Host copy");
            assert_eq!(fallback.allocation().location, host_key.location);
            let ready_page = PageIdentity {
                parameter: "kv".into(),
                revision: "v1".into(),
                schema: "paged".into(),
                component: "layer.0.k".into(),
                page_id: 42,
            };
            let ready_lease = store.initialize(&ready_page, &host_key, &[0x3cu8; 16]).await.unwrap();
            let ready_desc = crate::global_param::metadata::redis::PublishedReplica::from_allocation(
                &host_key,
                ready_lease.allocation(),
            )
            .unwrap();
            let batched = store
                .acquire_local_export_source_exact_batch(
                    &scope,
                    &[
                        (ready_page.clone(), host_key.clone(), ready_desc),
                        (page.clone(), target_key.clone(), stale_self.clone()),
                    ],
                )
                .await
                .expect("batched exact export should combine ready fast path and fallback");
            assert_eq!(batched.len(), 2);
            assert_eq!(batched[0].allocation().slot, ready_lease.allocation().slot);
            assert_eq!(batched[1].allocation().location, host_key.location);
            drop(batched);
            drop(ready_lease);
            drop(incoming);
        });
    }

    #[test]
    fn packed_state_reshard_merges_tp2_shards_into_canonical_container() {
        omni_native_runtime::task::block_on(async {
            use crate::core::memory::{
                derive_canonical_manifest, plan_packed_transform,
                PackedContainerManifest, PackedFieldPartition, PackedStateRange};
            let transport = Arc::new(crate::global_param::local_transport::LocalTransport::default());
            let store = Arc::new(ReplicaStore::new(transport.clone()));let loc_full = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "full_pool".into(),
                storage: StorageMedium::Host { numa: None, pinned: false }};
            let loc_state_tp2 = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "state_tp2".into(),
                storage: StorageMedium::Host { numa: None, pinned: false }};
            let loc_state_canon = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "state_canon".into(),
                storage: StorageMedium::Host { numa: None, pinned: false }};
            transport.register_location(loc_full.clone(), 4, 128).unwrap();
            transport.register_location(loc_state_tp2.clone(), 4, 64).unwrap();
            transport.register_location(loc_state_canon.clone(), 4, 128).unwrap();

            let key_full = ReplicaKey { layout: "ml-d-full".into(), location: loc_full.clone() };
            let key_tp2 = ReplicaKey { layout: "ml-d-tp2".into(), location: loc_state_tp2.clone() };
            let key_canon = ReplicaKey { layout: "ml-d-canon".into(), location: loc_state_canon.clone() };
            let mk_page = |comp: &str, id: u64| PageIdentity {
                parameter: "hybrid_kv".into(),
                revision: "r1".into(),
                schema: "s1".into(),
                component: comp.into(),
                page_id: id};

            let full0 = store.initialize(&mk_page("full", 0), &key_full, &[0x11u8; 128]).await.unwrap();
            let mut rank0_bytes = vec![0u8; 64];
            let mut rank1_bytes = vec![0u8; 64];
            for i in 0..32 {
                rank0_bytes[i] = (i as u8).wrapping_add(1);
                rank1_bytes[i] = (i as u8).wrapping_add(101);
            }
            for i in 0..16 {
                rank0_bytes[32 + i] = 0xB0 + i as u8;
                rank1_bytes[32 + i] = 0xB0 + i as u8;
            }
            let r0 = store.initialize(&mk_page("state_r0", 10), &key_tp2, &rank0_bytes).await.unwrap();
            let r1 = store.initialize(&mk_page("state_r1", 10), &key_tp2, &rank1_bytes).await.unwrap();

            let tp2_manifests: Vec<PackedContainerManifest> = (0..2)
                .map(|rank| {
                    PackedContainerManifest::pack(
                        rank as u32,
                        64,
                        16,
                        vec![
                            (
                                "conv".into(),
                                vec![2, 4],
                                4,
                                PackedFieldPartition::Sharded {
                                    axis: 1,
                                    full_size: 8,
                                    ranges: vec![PackedStateRange { start: rank * 4, length: 4 }]},
                            ),
                            ("bias".into(), vec![4], 4, PackedFieldPartition::Replicated),
                        ],
                    )
                    .unwrap()
                })
                .collect();
            let mut canonical_manifest = derive_canonical_manifest(&tp2_manifests, 16, 16).unwrap();
            canonical_manifest.container_bytes = 128;
            let merge_plan = plan_packed_transform(&tp2_manifests, std::slice::from_ref(&canonical_manifest)).unwrap();

            let sources = BTreeMap::from([
                (0u32, (mk_page("state_r0", 10), key_tp2.clone())),
                (1u32, (mk_page("state_r1", 10), key_tp2.clone())),
            ]);
            let targets = BTreeMap::from([(0u32, (mk_page("state_canon", 10), key_canon.clone(), 128usize))]);
            let merged = store.transform_packed_state(&merge_plan, &sources, &targets).await.unwrap();
            let merged_bytes = merged[&0].read().unwrap();
            // derive_canonical_manifest sorts fields canonically ("bias" first at 0..16, "conv" next at 16..80).
            let bias_off = canonical_manifest.fields.iter().find(|f| f.field_id == "bias").unwrap().container_offset;
            let conv_off = canonical_manifest.fields.iter().find(|f| f.field_id == "conv").unwrap().container_offset;
            assert_eq!(&merged_bytes[bias_off..bias_off + 16], &rank0_bytes[32..48]);
            assert_eq!(&merged_bytes[conv_off..conv_off + 16], &rank0_bytes[0..16]);
            assert_eq!(&merged_bytes[conv_off + 16..conv_off + 32], &rank1_bytes[0..16]);
            assert_eq!(&merged_bytes[conv_off + 32..conv_off + 48], &rank0_bytes[16..32]);
            assert_eq!(&merged_bytes[conv_off + 48..conv_off + 64], &rank1_bytes[16..32]);

            // Verify full0 bytes were completely isolated and untouched on the shared slab.
            assert_eq!(full0.read().unwrap(), vec![0x11u8; 128]);

            drop((full0, r0, r1, merged));
            store.evict(&mk_page("full", 0), &key_full).await.unwrap();
            store.evict(&mk_page("state_r0", 10), &key_tp2).await.unwrap();
            store.evict(&mk_page("state_r1", 10), &key_tp2).await.unwrap();
            store.evict(&mk_page("state_canon", 10), &key_canon).await.unwrap();
            transport.retire_pool(&loc_full).unwrap();
            transport.retire_pool(&loc_state_tp2).unwrap();
            transport.retire_pool(&loc_state_canon).unwrap();
        })
    }

    #[test]
    fn select_reshard_sources_ranks_six_tiers_by_configured_cost_and_skips_disabled_tiers() {
        use crate::core::layout::{Codec, DType, LayoutSpec, TensorSchema};
        use crate::global_param::local_transport::LocalTransport;
        use crate::global_param::metadata::redis::PublishedReplica;
        use crate::global_param::policy::MatchPolicy;
        use crate::global_param::tier_cost::PrefixCostConfig;

        let transport = Arc::new(LocalTransport::default());
        let store = Arc::new(ReplicaStore::new(transport));
        let spec = LayoutSpec {
            version: 2,
            sub_axes: vec![vec!["k".into()]],
            slice_axes: vec![vec!["h0".into()]],
            tensor: TensorSchema {
                page_size: 4,
                mid_shape: vec![],
                post_shape: vec![2],
                dtype: DType::Bf16,
                dummy_prefix_rows: 0,
                sliding_window: None,
            },
            codec: Codec::L1Block {},
        };
        store.register_component_layout("full".into(), "l0".into(), spec).unwrap();
        let page = PageIdentity {
            parameter: "kv".into(),
            revision: "r1".into(),
            schema: "s1".into(),
            component: "l0".into(),
            page_id: 9,
        };
        let target = ReplicaKey {
            layout: "full".into(),
            location: Location {
                endpoint: "node-a:4000".into(),
                epoch: 1,
                pool: "gpu0".into(),
                storage: StorageMedium::Device { device: 0 },
            },
        };
        let mk_rep = |ep: &str, epoch: u64, pool: &str, storage: StorageMedium| {
            let key = ReplicaKey {
                layout: "full".into(),
                location: Location {
                    endpoint: ep.into(),
                    epoch,
                    pool: pool.into(),
                    storage,
                },
            };
            PublishedReplica {
                id: PublishedReplica::id_for(&key).unwrap(),
                provider: ep.into(),
                epoch: epoch.to_string(),
                layout: "full".into(),
                generation: "1".into(),
                slot: "0".into(),
                bytes: "16".into(),
                state: "ready".into(),
            }
        };
        let remote_file = mk_rep("node-b:4000", 2, "ssd0", StorageMedium::File { volume: "ssd".into() });
        let local_file = mk_rep("node-a:4000", 1, "ssd0", StorageMedium::File { volume: "ssd".into() });
        let remote_dev = mk_rep("node-b:4000", 2, "gpu0", StorageMedium::Device { device: 0 });
        let local_host = mk_rep("node-a:4000", 1, "host0", StorageMedium::Host { numa: None, pinned: true });

        // Worst-first order: select_reshard_sources must rank LocalHost cheapest!
        let chosen = store
            .select_reshard_sources(&page, &target, &[remote_file.clone(), local_file.clone(), remote_dev.clone(), local_host.clone()])
            .unwrap()
            .unwrap();
        assert_eq!(chosen[0].id, local_host.id);

        // Without LocalHost, RemoteDevice (RDMA) beats LocalFile (SSD) under default cost profile!
        let chosen_no_host = store
            .select_reshard_sources(&page, &target, &[remote_file.clone(), local_file.clone(), remote_dev.clone()])
            .unwrap()
            .unwrap();
        assert_eq!(chosen_no_host[0].id, remote_dev.id);

        // When prefix_cost.enabled = true and RemoteDevice is disabled, falls back to LocalFile!
        let mut cfg = PrefixCostConfig::default();
        cfg.enabled = true;
        cfg.remote_device.enabled = false;
        store.set_parameter_match_policy(
            "kv",
            MatchPolicy {
                prefix_cost: cfg,
                ..Default::default()
            },
        );
        let chosen_disabled = store
            .select_reshard_sources(&page, &target, &[remote_file, local_file.clone(), remote_dev])
            .unwrap()
            .unwrap();
        assert_eq!(chosen_disabled[0].id, local_file.id);
    }
}

#[cfg(test)]
#[path = "selected_tests.rs"]
mod selected_tests;

#[cfg(test)]
#[path = "session_protection_hash_tests.rs"]
mod session_protection_hash_tests;

#[cfg(test)]
#[path="protection_counter_tests.rs"]
mod protection_counter_tests;
