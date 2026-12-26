//! Incremental ordered logical-slot candidates, never a residency authority.
//! Canonical mutations invalidate pool subscribers; withdrawal still revalidates
//! actual readers, generations, aligned components and metadata protection.
use super::*;
use std::{collections::{HashSet,BTreeSet},time::Instant};

const RECLAIM_MAINTENANCE_SLICE: usize = 256;
const RECLAIM_CHANGE_NOTIFY_WAVE: usize = 256;
const RECLAIM_MIN_ACCESS_INTERVAL: u64 = 1000;
const RECLAIM_CURSOR_MIN_BATCH: usize = crate::global_param::limits::DEFAULT_PAGE_WAVE;
const RECLAIM_YIELD_STRIDE: usize = crate::global_param::limits::DEFAULT_PAGE_WAVE;
const RECLAIM_BACKUP_PROOF_CACHE: usize = crate::global_param::limits::DEFAULT_PAGE_WAVE;

// Randomized hashing for derived, capacity-bounded candidate bookkeeping.
// Full identities/equality and canonical incarnation checks remain unchanged;
// hashes never become content IDs, wire values or ownership capabilities.
type IndexMap<K,V> = HashMap<K,V,ahash::RandomState>;
type IndexSet<K> = HashSet<K,ahash::RandomState>;

#[cfg(test)]
#[path="reclaim_anchor_tests.rs"]
mod anchor_tests;

#[cfg(test)]
struct Slot {
    identity:PageIdentity,
    anchor:Option<PageIdentity>,
    locations:HashSet<Location>,
    touched:Instant,
    idle:bool,
    backed:bool,
    tier:u8}

// Dirty slot IDs refer to the original physical inventory. No copied page,
// allocation, or reference record is retained by the eviction index.
#[derive(Default)]
struct PendingSlots {slots:indexmap::IndexSet<u32,ahash::RandomState>,reset:bool,bound:usize}
impl PendingSlots {
    fn record(&mut self,slot:u32) {
        if self.reset || self.slots.contains(&slot) {return;}
        if self.slots.len()<self.bound {self.slots.insert(slot);}
        else {self.slots.clear();self.reset=true;}
    }
}
#[derive(Default)]
pub(super) struct ReclaimChanges {ever_subscribed:std::sync::atomic::AtomicBool,accesses:std::sync::atomic::AtomicU64,interval:std::sync::atomic::AtomicU64,listeners:Mutex<Vec<std::sync::Weak<Mutex<PendingSlots>>>>}
impl ReclaimChanges {
    pub(super) fn configured(&self)->bool {self.interval.load(std::sync::atomic::Ordering::Relaxed)!=0}
    pub(super) fn configure(&self,capacity:usize) {
        let _=self.interval.compare_exchange(0,(capacity as u64).saturating_mul(10).max(RECLAIM_MIN_ACCESS_INTERVAL),std::sync::atomic::Ordering::Relaxed,std::sync::atomic::Ordering::Relaxed);
    }
    fn interval(&self)->u64 {self.interval.load(std::sync::atomic::Ordering::Relaxed).max(RECLAIM_MIN_ACCESS_INTERVAL)}
    pub(super) fn epoch(&self)->u64 {self.accesses.load(std::sync::atomic::Ordering::Relaxed)/self.interval()}
    pub(super) fn is_subscribed(&self)->bool {self.ever_subscribed.load(std::sync::atomic::Ordering::Acquire)}

    pub(super) fn notify(&self,slot:u32) {
        // Before the first subscription there is no derived view to invalidate.
        // A subscriber publishes this monotonic hint under the registry lock,
        // then scans canonical pages. Mutations racing that first publication
        // are either visible to that scan or take the ordinary locked path.
        if !self.ever_subscribed.load(std::sync::atomic::Ordering::Acquire) {return;}
        self.notify_slots(std::iter::once(slot));
    }
    fn notify_slots(&self,slots:impl Iterator<Item=u32>+Clone) {
        self.listeners.lock().retain(|listener|match listener.upgrade() {
            Some(pending)=>{let mut pending=pending.lock();for slot in slots.clone() {pending.record(slot);}true},None=>false});
    }
    fn subscribe(&self,pending:&Arc<Mutex<PendingSlots>>) {
        let mut listeners=self.listeners.lock();listeners.retain(|listener|listener.strong_count()>0);
        let pending=Arc::downgrade(pending);
        if !listeners.iter().any(|listener|listener.ptr_eq(&pending)) {listeners.push(pending);}
        // Never reset: a stale false read must not miss a later subscriber.
        self.ever_subscribed.store(true,std::sync::atomic::Ordering::Release);
    }
}
// A bounded canonical mutation batch owns only deferred invalidations, never
// pages, allocations or leases. The collector is dropped after page guards;
// subscriber locking is amortized over each original pool notification clock.
#[derive(Default)]
pub(in crate::global_param::replicas) struct ChangeBatch {changes:InlineMap<usize,(Arc<ReclaimChanges>,Vec<u32>)>}
impl ChangeBatch {
    pub(super) fn record(&mut self,changes:&Arc<ReclaimChanges>,slot:u32) {
        // If the first subscription races this check, its initial scan must
        // acquire the page mutex still held by the caller and sees this update.
        if !changes.ever_subscribed.load(std::sync::atomic::Ordering::Acquire) {return;}
        let clock=Arc::as_ptr(changes) as usize;
        if let Some((_,slots))=self.changes.get_mut(&clock) {slots.push(slot);}
        else {self.changes.insert(clock,(changes.clone(),vec![slot]));}
    }
}
impl Drop for ChangeBatch {
    fn drop(&mut self) {
        for (changes,slots) in self.changes.values() {
            // Bound subscriber lock occupancy even for large multi-rank
            // promotions. All canonical page mutexes have been released.
            for wave in slots.chunks(RECLAIM_CHANGE_NOTIFY_WAVE) {changes.notify_slots(wave.iter().copied());}
        }
    }
}
// Resident access frequency, not a TinyLFU admission sketch. Exact canonical
// entry ownership bounds storage; expired incarnations retain no history.
#[derive(Clone,Copy,Default)]
pub(super) struct Frequency {count:u8,epoch:u64}
impl Frequency {
    fn value(self,epoch:u64)->u8 {self.count.checked_shr(epoch.saturating_sub(self.epoch).min(8) as u32).unwrap_or(0)}
    pub(super) fn access(&mut self,clock:&ReclaimChanges) {
        let epoch=clock.accesses.fetch_add(1,std::sync::atomic::Ordering::Relaxed).saturating_add(1)/clock.interval();
        self.count=self.value(epoch).saturating_add(1);self.epoch=epoch;
    }
    pub(super) fn merge_recorded_accesses(&mut self, epoch: u64, accesses: u32) {
        if accesses == 0 { return; }
        self.count = self.value(epoch).saturating_add(accesses.min(u8::MAX as u32) as u8);
        self.epoch = epoch;
    }
    pub(super) fn tier(self,epoch:u64)->u8 {match self.value(epoch) {0=>0,1..=4=>1,5..=19=>2,_=>3}}
}

pub(super) struct DemandHeat {
    changes: Arc<ReclaimChanges>,
    pending_accesses: std::sync::atomic::AtomicU32,
    touched_ns: std::sync::atomic::AtomicU64}
impl DemandHeat {
    fn base_instant() -> Instant {
        static BASE: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
        *BASE.get_or_init(Instant::now)
    }
    pub(super) fn new(changes: Arc<ReclaimChanges>) -> Self {
        Self {
            changes,
            pending_accesses: std::sync::atomic::AtomicU32::new(0),
            touched_ns: std::sync::atomic::AtomicU64::new(0)}
    }
    pub(super) fn record_at(&self, now: Instant) {
        self.changes.accesses.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.record_local_at(now);
    }
    pub(super) fn record_local_at(&self, now: Instant) {
        let ns = now.saturating_duration_since(Self::base_instant()).as_nanos().min(u64::MAX as u128) as u64;
        self.record_local_at_ns(ns);
    }
    pub(super) fn now_ns(now: Instant) -> u64 {
        now.saturating_duration_since(Self::base_instant()).as_nanos().min(u64::MAX as u128) as u64
    }
    pub(super) fn record_local_at_ns(&self, ns: u64) {
        if self.pending_accesses.load(std::sync::atomic::Ordering::Relaxed) < u8::MAX as u32 {
            self.pending_accesses.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if self.touched_ns.load(std::sync::atomic::Ordering::Relaxed) < ns {
            self.touched_ns.fetch_max(ns, std::sync::atomic::Ordering::Relaxed);
        }
    }
    pub(super) fn advance_clock(&self, count: u64) {
        if count != 0 {
            self.changes.accesses.fetch_add(count, std::sync::atomic::Ordering::Relaxed);
        }
    }
    pub(super) fn flush_into(&self, touched: &mut Instant, frequency: &mut Frequency) {
        let accesses = self.pending_accesses.swap(0, std::sync::atomic::Ordering::AcqRel);
        let ns = self.touched_ns.swap(0, std::sync::atomic::Ordering::AcqRel);
        if accesses != 0 {
            frequency.merge_recorded_accesses(self.changes.epoch(), accesses);
        }
        if ns != 0 {
            let candidate = Self::base_instant() + std::time::Duration::from_nanos(ns);
            if candidate > *touched {
                *touched = candidate;
            }
        }
    }
    pub(super) fn effective(&self, touched: Instant, mut frequency: Frequency) -> (Instant, Frequency) {
        let accesses = self.pending_accesses.load(std::sync::atomic::Ordering::Acquire);
        let ns = self.touched_ns.load(std::sync::atomic::Ordering::Acquire);
        let effective_touched = if ns != 0 {
            let candidate = Self::base_instant() + std::time::Duration::from_nanos(ns);
            touched.max(candidate)
        } else {
            touched
        };
        if accesses != 0 {
            frequency.merge_recorded_accesses(self.changes.epoch(), accesses);
        }
        (effective_touched, frequency)
    }
}
/// Ordering key for reclaimable physical slots:
/// `(session_protected, frequency_tier, !backed, touched, identity, slot_key)`.
/// Non-protected slots are ALWAYS evicted before any session-protected slot.
/// Session-protected slots are only inserted when `backed == true`, and may
/// ONLY be retired when a complete local backup lease is retained.
type CandidateOrder=(bool,u8,bool,Instant,PageIdentity,crate::core::memory::SlotKey);
type SlotMember=(PageIdentity,ReplicaKey);
#[derive(Default)]
pub(super) struct ReclaimIndex {
    pending:Arc<Mutex<PendingSlots>>,
    initialized:bool,
    refreshing:bool,
    layouts:usize,
    frequency_epochs:IndexMap<Location,u64>,
    #[cfg(test)] refreshed_pages:usize,
    order:BTreeSet<CandidateOrder>,
    slot_order:IndexMap<u32,CandidateOrder>}
pub(super) type ReclaimIndexes=Mutex<HashMap<(ReplicaKey,Vec<Location>),Arc<tokio::sync::Mutex<ReclaimIndex>>>>;

pub(super) struct ReclaimInflight {
    progress:tokio::sync::watch::Sender<u64>,
    target:std::sync::atomic::AtomicUsize}
pub(crate) struct ReclaimInflightGuard<'a> {
    store:&'a ReplicaStore,
    location:Location,
    entry:Arc<ReclaimInflight>}
impl ReclaimInflightGuard<'_> {
    pub(crate) fn target(&self,capacity:usize)->usize {
        self.entry.target.load(std::sync::atomic::Ordering::Acquire).min(capacity)
    }
    pub(crate) fn notify_progress(&self) {
        self.entry.progress.send_modify(|tick| {
            if *tick<u64::MAX-1 {*tick+=1;}
        });
    }
}
impl Drop for ReclaimInflightGuard<'_> {
    fn drop(&mut self) {
        let mut inflight=self.store.reclaim_inflight.lock();
        if inflight.get(&self.location).is_some_and(|current|Arc::ptr_eq(current,&self.entry)) {
            inflight.remove(&self.location);
        }
        drop(inflight);
        let _=self.entry.progress.send(u64::MAX);
    }
}

// Selection holds the derived inventory lock only while collecting a bounded
// batch. IO never owns this lock; exact generation capabilities are rechecked
// by retirement, so concurrent cursors cannot free a replacement incarnation.
pub(crate) struct ReclaimCandidate {
    pub(super) identity:PageIdentity,
    // slot_records already returns the complete capability inventory. Keep it
    // directly; this per-candidate collection is only traversed, never keyed.
    pub(super) allocations:Vec<(PageIdentity,Arc<ReplicaKey>,Arc<Allocation>,PageHandle)>}
// Own the original Removing claim until submission or rollback. Snapshots are
// retained only for the existing per-slot fallback after a failed transaction.
pub(crate) struct ReclaimBatch {
    candidates:Vec<ReclaimCandidate>,
    claim:Result<retirement::RetirementClaim>,
    timing:Option<Instant>}
impl ReclaimBatch {
    pub(crate) fn is_empty(&self)->bool {self.candidates.is_empty()}
    pub(crate) fn len(&self)->usize {self.candidates.len()}
    pub(crate) async fn retire(self)->(Vec<ReclaimCandidate>,Result<()>) {self.submit().await}
    /// Submit immediately to the same owned retirement driver. Dropping the
    /// observing future cannot drop an accepted metadata/physical operation.
    pub(crate) fn submit(self)->impl std::future::Future<Output=(Vec<ReclaimCandidate>,Result<()>)> {
        let done=ReplicaStore::submit_reclaim_claim(self.claim,self.candidates.len(),self.timing);
        async move {(self.candidates,done.await)}
    }
}
pub(crate) struct ReclaimCursor<'a> {
    store:&'a ReplicaStore,
    state:Arc<tokio::sync::Mutex<ReclaimIndex>>,
    locations:Vec<Location>,
    member_inventories:Option<Vec<(Location,PhysicalSlotIndex)>>,
    protected:&'a HashSet<LogicalPageKey>,backed_only:bool,
    key:ReplicaKey,after:Option<CandidateOrder>,finished:bool,examined:usize,max_tier:Option<u8>,preserve_colder:bool,refreshed:bool,saw_topology_blocked:bool,allow_backed_under_unbacked_child:bool}
impl ReclaimCursor<'_> {
    // Pressure may offload a colder unbacked slot instead of immediately
    // discarding a hot backed one. This is policy only; backup pins still gate IO.
    pub(crate) fn preserve_colder(&mut self) {
        self.preserve_colder=true;
    }
    pub(crate) fn finished(&self)->bool {self.finished}
    pub(crate) fn examined(&self)->usize {self.examined}
    pub(crate) fn allow_backed_under_unbacked_child(&mut self) {
        self.allow_backed_under_unbacked_child = true;
    }
    pub(crate) fn saw_topology_blocked(&self)->bool {self.saw_topology_blocked}
    pub(crate) fn rewind_after_topology_progress(&mut self) {
        self.after=None;
        self.finished=false;
        self.saw_topology_blocked=false;
    }
    /// Peek `(session_protected, frequency_tier, touched)` of the next eligible
    /// unmounted fine-page candidate so `reclaim_wave` can compare sub-macro
    /// fine pages against mounted macro blocks on one unified `(tier, touched)` order.
    pub(crate) async fn peek_next_order_hint(&mut self) -> Option<(bool, u8, Instant)> {
        use std::ops::Bound::{Excluded, Unbounded};
        if self.finished {
            return None;
        }
        let mut state = self.state.clone().lock_owned().await;
        if !self.refreshed {
            let trace = std::env::var_os("OMNI_FLOW_V2_TRACE_RECLAIM").is_some();
            let started = trace.then(Instant::now);
            if self
                .store
                .refresh_reclaim_index(&self.key, &self.locations, &mut state, trace, started, 0.0, None)
                .await
                .is_err()
            {
                return None;
            }
            self.refreshed = true;
        }
        if state.refreshing {
            return None;
        }
        let macro_enabled = self.store.macro_page_policy().enabled();
        let anchor_loc = self
            .locations
            .iter()
            .min()
            .cloned()
            .unwrap_or_else(|| self.key.location.clone());
        let macro_dir = macro_enabled.then(|| self.store.macro_directory());
        for candidate in state
            .order
            .range((self.after.as_ref().map_or(Unbounded, Excluded), Unbounded))
            .take(RECLAIM_CURSOR_MIN_BATCH)
        {
            if self.max_tier.is_some_and(|tier| !candidate.0 && candidate.1 > tier) {
                return None;
            }
            if self.protected.contains(&candidate.4.logical_key()) {
                continue;
            }
            if self.backed_only && candidate.2 {
                continue;
            }
            if candidate.0 && candidate.2 {
                continue;
            }
            if let Some(macro_dir) = macro_dir {
                let mscope = super::macro_page::MacroScope {
                    parameter: candidate.4.parameter.clone(),
                    revision: candidate.4.revision.clone(),
                    schema: candidate.4.schema.clone(),
                    anchor_location: anchor_loc.clone(),
                };
                if macro_dir.is_fine_or_checkpoint_protected(&mscope, &candidate.4, &self.key) {
                    continue;
                }
            }
            return Some((candidate.0, candidate.1, candidate.3));
        }
        None
    }
    pub(crate) fn rewind_and_refresh(&mut self) {
        self.after=None;
        self.finished=false;
        self.saw_topology_blocked=false;
        self.refreshed=false;
    }
    #[cfg(test)]
    pub(crate) async fn next_batch(&mut self,limit:usize)->Vec<ReclaimCandidate> {
        let index=self.state.clone();let state=index.lock().await;
        self.select_batch(&state,limit,None)
    }
    pub(crate) async fn claim_next_batch(&mut self,limit:usize,members:&[Location])->ReclaimBatch {
        self.claim_next_batch_before(limit, members, None).await
    }
    /// Claim up to `limit` unmounted fine-page candidates whose `(frequency_tier, touched)`
    /// does not exceed `before` (if provided), leaving fresher/hotter unmounted fine pages
    /// untouched in the cursor so macro-block eviction can interleave fairly in unified LRU order.
    pub(crate) async fn claim_next_batch_before(
        &mut self,
        limit: usize,
        members: &[Location],
        before: Option<(u8, Instant)>,
    ) -> ReclaimBatch {
        let index=self.state.clone();let mut state=index.lock().await;
        if !self.refreshed {
            let trace=std::env::var_os("OMNI_FLOW_V2_TRACE_RECLAIM").is_some();
            let started=trace.then(Instant::now);
            if let Err(error)=self.store.refresh_reclaim_index(&self.key,&self.locations,&mut state,trace,started,0.0,None).await {
                return ReclaimBatch {candidates:Vec::new(),claim:Err(error),timing:None};
            }
            self.refreshed=true;
        }
        let candidates=self.select_batch(&state,limit,before);
        let timing=crate::util::ttft_diagnostics_enabled().then(Instant::now);
        // No await between selection and canonical Ready -> Removing. Other
        // cursors on this view cannot select the same unclaimed incarnation.
        let claim=if candidates.is_empty() {Err(DataFlowError::NotFound("no reclaim candidates".into()))}
            else {self.store.claim_reclaim_candidates(&candidates,&self.key,members,self.backed_only)};
        drop(state);
        ReclaimBatch {candidates,claim,timing}
    }
    fn select_batch(&mut self,state:&ReclaimIndex,limit:usize,before:Option<(u8,Instant)>)->Vec<ReclaimCandidate> {
        use std::ops::Bound::{Excluded,Unbounded};
        if self.finished || limit==0 {return Vec::new();}
        if state.refreshing {
            // A cancelled rebuild leaves only a derived partial view. Do not
            // inspect it; wake capacity waiters so their next cursor rebuilds.
            self.finished=true;
            if let Some(events)=self.store.capacity_events() {events.notify();}
            return Vec::new();
        }
        let member_inventories=match &self.member_inventories {
            Some(invs)=>Some(invs.as_slice()),
            None=>match self.store.resolve_slot_member_inventories(&self.key.location) {
                Ok(invs)=>{self.member_inventories=Some(invs);self.member_inventories.as_deref()},
                Err(_)=>None}};
        let macro_enabled = self.store.macro_page_policy().enabled();
        let anchor_loc = self.locations.iter().min().cloned().unwrap_or_else(|| self.key.location.clone());
        let macro_dir = macro_enabled.then(|| self.store.macro_directory());
        let mut output=Vec::new();let mut selected_ids:HashSet<PageIdentity,ahash::RandomState>=HashSet::with_hasher(Default::default());
        let mut visited=0;let mut last_seen:Option<&CandidateOrder>=None;let mut stopped_at_cutoff=false;
        let scan_limit = limit.clamp(RECLAIM_CURSOR_MIN_BATCH, crate::global_param::replicas::MAX_EVICTION_ROWS);
        if let Some(invs) = member_inventories {
            struct PlannedAnchor {
                identity: PageIdentity,
                allow_protected: bool,
                expected_slot: Option<crate::core::memory::SlotKey>,
                ancestors: Vec<PageIdentity>,
            }
            let mut planned: Vec<PlannedAnchor> = Vec::new();
            let mut seen_planned: HashSet<PageIdentity, ahash::RandomState> = HashSet::with_hasher(Default::default());
            let mut iter = state
                .order
                .range((self.after.as_ref().map_or(Unbounded, Excluded), Unbounded))
                .take(scan_limit)
                .peekable();
            while output.len() < limit && iter.peek().is_some() {
                planned.clear();
                let mut planned_total = 0usize;
                let remaining_needed = limit - output.len();
                while planned_total < remaining_needed {
                    let Some(&peeked) = iter.peek() else { break; };
                    if let Some((cut_tier, cut_touched)) = before {
                        if peeked.0 || (peeked.1, peeked.3) > (cut_tier, cut_touched) {
                            stopped_at_cutoff = true;
                            break;
                        }
                    }
                    let Some(candidate) = iter.next() else { break; };
                    visited += 1;
                    self.examined += 1;
                    last_seen = Some(candidate);
                    if self.max_tier.is_some_and(|tier| !candidate.0 && candidate.1 > tier) {
                        self.finished = true;
                        break;
                    }
                    if self.protected.contains(&candidate.4.logical_key()) { continue; }
                    if selected_ids.contains(&candidate.4) || seen_planned.contains(&candidate.4) { continue; }
                    if let Some(macro_dir) = macro_dir {
                        let mscope = super::macro_page::MacroScope {
                            parameter: candidate.4.parameter.clone(),
                            revision: candidate.4.revision.clone(),
                            schema: candidate.4.schema.clone(),
                            anchor_location: anchor_loc.clone(),
                        };
                        if macro_dir.is_fine_or_checkpoint_protected(&mscope, &candidate.4, &self.key) {
                            continue;
                        }
                    }
                    if self.preserve_colder && self.max_tier.is_none() && !candidate.0 {
                        self.max_tier = Some(candidate.1);
                    }
                    if self.backed_only && candidate.2 { continue; }
                    if candidate.0 && candidate.2 { continue; }
                    let is_backed = !candidate.2;
                    let ns = crate::global_param::replicas::prefix_topology::PrefixNamespace::new(
                        candidate.4.parameter.clone(),
                        candidate.4.revision.clone(),
                        candidate.4.schema.clone(),
                    );
                    let policy = self.store.match_policy_for(&candidate.4.parameter).eviction_policy;
                    let topology_ok = if self.allow_backed_under_unbacked_child && is_backed {
                        self.store.prefix_topology().can_evict_backed_under_unbacked_children(
                            &ns,
                            candidate.4.page_id,
                            &anchor_loc,
                        )
                    } else {
                        self.store.prefix_topology().can_evict_fine_page(
                            &ns,
                            candidate.4.page_id,
                            &anchor_loc,
                            is_backed,
                            policy,
                        )
                    };
                    if !topology_ok {
                        self.saw_topology_blocked = true;
                        continue;
                    }
                    if state.slot_order.get(&candidate.5.slot()) != Some(candidate) { continue; }
                    seen_planned.insert(candidate.4.clone());
                    planned_total += 1;
                    let mut ancestors = Vec::new();
                    if planned_total < remaining_needed {
                        let chain = if self.allow_backed_under_unbacked_child && is_backed {
                            self.store.prefix_topology().peel_backed_tail_chain_under_unbacked_children(
                                &ns,
                                candidate.4.page_id,
                                &anchor_loc,
                                (remaining_needed - planned_total) + 1,
                            )
                        } else {
                            self.store.prefix_topology().peel_tail_chain(
                                &ns,
                                candidate.4.page_id,
                                &anchor_loc,
                                is_backed,
                                policy,
                                (remaining_needed - planned_total) + 1,
                            )
                        };
                        for &ancestor_pid in chain.iter().skip(1) {
                            if planned_total >= remaining_needed { break; }
                            let ancestor_id = PageIdentity {
                                parameter: candidate.4.parameter.clone(),
                                revision: candidate.4.revision.clone(),
                                schema: candidate.4.schema.clone(),
                                component: candidate.4.component.clone(),
                                page_id: ancestor_pid,
                            };
                            if selected_ids.contains(&ancestor_id)
                                || seen_planned.contains(&ancestor_id)
                                || self.protected.contains(&ancestor_id.logical_key())
                            {
                                break;
                            }
                            if let Some(macro_dir) = macro_dir {
                                let mscope = super::macro_page::MacroScope {
                                    parameter: ancestor_id.parameter.clone(),
                                    revision: ancestor_id.revision.clone(),
                                    schema: ancestor_id.schema.clone(),
                                    anchor_location: anchor_loc.clone(),
                                };
                                if macro_dir.is_fine_or_checkpoint_protected(&mscope, &ancestor_id, &self.key) {
                                    break;
                                }
                            }
                            seen_planned.insert(ancestor_id.clone());
                            ancestors.push(ancestor_id);
                            planned_total += 1;
                        }
                    }
                    planned.push(PlannedAnchor {
                        identity: candidate.4.clone(),
                        allow_protected: is_backed,
                        expected_slot: Some(candidate.5),
                        ancestors,
                    });
                }
                if planned.is_empty() {
                    break;
                }
                let mut queries: Vec<(&PageIdentity, bool)> = Vec::with_capacity(planned_total);
                for item in &planned {
                    queries.push((&item.identity, item.allow_protected));
                    for ancestor in &item.ancestors {
                        queries.push((ancestor, item.allow_protected));
                    }
                }
                let mut resolved = self
                    .store
                    .idle_slot_records_batch_with_inventories(&queries, &self.key, invs)
                    .into_iter();
                for item in &planned {
                    let primary_rows = resolved.next().flatten();
                    let ancestor_results: Vec<Option<Vec<(PageIdentity, Arc<ReplicaKey>, Arc<Allocation>, PageHandle)>>> =
                        (0..item.ancestors.len()).map(|_| resolved.next().flatten()).collect();
                    let Some(rows) = primary_rows else { continue; };
                    if let Some(expected_slot) = item.expected_slot {
                        if !rows.iter().any(|(id, key, allocation, _)| {
                            id == &item.identity
                                && key.as_ref() == &self.key
                                && allocation.slot_key().is_ok_and(|slot_key| slot_key == expected_slot)
                        }) {
                            continue;
                        }
                    }
                    if output.len() >= limit { break; }
                    selected_ids.insert(item.identity.clone());
                    output.push(ReclaimCandidate { identity: item.identity.clone(), allocations: rows });
                    for (ancestor_id, maybe_rows) in item.ancestors.iter().zip(ancestor_results) {
                        if output.len() >= limit { break; }
                        let Some(ancestor_rows) = maybe_rows else { break; };
                        if self.backed_only {
                            let Some(anchor_handle) = ancestor_rows
                                .iter()
                                .find(|(id, rk, _, _)| id == ancestor_id && rk.as_ref() == &self.key)
                                .map(|(_, _, _, handle)| handle)
                            else {
                                break;
                            };
                            let mut proofs = BackupProofs::default();
                            if !self.store.complete_backup_from_handle(
                                ancestor_id,
                                &self.key,
                                &self.locations,
                                anchor_handle,
                                &mut proofs,
                            ) {
                                break;
                            }
                        }
                        selected_ids.insert(ancestor_id.clone());
                        output.push(ReclaimCandidate { identity: ancestor_id.clone(), allocations: ancestor_rows });
                    }
                }
                if self.finished || stopped_at_cutoff {
                    break;
                }
            }
            if let Some(last) = last_seen { self.after = Some(last.clone()); }
            if visited == 0 && !stopped_at_cutoff { self.finished = true; }
            return output;
        }
        for candidate in state.order.range((self.after.as_ref().map_or(Unbounded,Excluded),Unbounded)).take(scan_limit) {
            if let Some((cut_tier, cut_touched)) = before {
                if candidate.0 || (candidate.1, candidate.3) > (cut_tier, cut_touched) {
                    stopped_at_cutoff = true;
                    break;
                }
            }
            visited+=1;self.examined+=1;last_seen=Some(candidate);
            if self.max_tier.is_some_and(|tier|!candidate.0 && candidate.1>tier) {self.finished=true;break;}
            if self.protected.contains(&candidate.4.logical_key()) {continue;}
            if selected_ids.contains(&candidate.4) {continue;}
            // Fine pages mounted inside a live logical macro block (`macro_refcount > 0`)
            // must NOT be partially evicted one-by-one (which would punch holes in
            // published macro blocks). Macro-atomic eviction (`evict_macro_block` /
            // `evict_oldest_macro_blocks_for_location`) withdraws the macro key first
            // and releases strictly private fine pages (`macro_refcount == 0`).
            if let Some(macro_dir) = macro_dir {
                let mscope = super::macro_page::MacroScope {
                    parameter: candidate.4.parameter.clone(),
                    revision: candidate.4.revision.clone(),
                    schema: candidate.4.schema.clone(),
                    anchor_location: anchor_loc.clone(),
                };
                if macro_dir.is_fine_or_checkpoint_protected(&mscope, &candidate.4, &self.key) {
                    continue;
                }
            }
            if self.preserve_colder && self.max_tier.is_none() && !candidate.0 {self.max_tier=Some(candidate.1);}
            if self.backed_only && candidate.2 {continue;}
            // Session/handoff-protected slots (ordered strictly AFTER all
            // non-protected slots via `candidate.0`) may ONLY be retired when
            // backed by a complete local cold replica (`!candidate.2`), never
            // deleted as the last local copy.
            if candidate.0 && candidate.2 {continue;}
            let is_backed = !candidate.2;
            let ns = crate::global_param::replicas::prefix_topology::PrefixNamespace::new(
                candidate.4.parameter.clone(),
                candidate.4.revision.clone(),
                candidate.4.schema.clone(),
            );
            let policy = self.store.match_policy_for(&candidate.4.parameter).eviction_policy;
            let topology_ok = if self.allow_backed_under_unbacked_child && is_backed {
                self.store.prefix_topology().can_evict_backed_under_unbacked_children(
                    &ns,
                    candidate.4.page_id,
                    &anchor_loc,
                )
            } else {
                self.store.prefix_topology().can_evict_fine_page(
                    &ns,
                    candidate.4.page_id,
                    &anchor_loc,
                    is_backed,
                    policy,
                )
            };
            if !topology_ok {
                self.saw_topology_blocked = true;
                continue;
            }
            {
                // Derived locators can be invalidated by an interrupted
                // refresh; never index them as a lifecycle authority.
                if state.slot_order.get(&candidate.5.slot())!=Some(candidate) {continue;}
                let allow_protected = !candidate.2;
                let Ok(rows)=(match member_inventories {
                    Some(invs)=>self.store.idle_slot_records_with_inventories(&candidate.4,&self.key,invs,allow_protected),
                    None=>self.store.idle_slot_records_with_handles(&candidate.4,&self.key,allow_protected)}) else {continue;};
                if !rows.iter().any(|(id,key,allocation,_)|id==&candidate.4 && key.as_ref()==&self.key
                    && allocation.slot_key().is_ok_and(|key|key==candidate.5)) {continue;}
                selected_ids.insert(candidate.4.clone());
                output.push(ReclaimCandidate {identity:candidate.4.clone(),allocations:rows});
                if output.len() < limit {
                    let chain = if self.allow_backed_under_unbacked_child && is_backed {
                        self.store.prefix_topology().peel_backed_tail_chain_under_unbacked_children(
                            &ns,
                            candidate.4.page_id,
                            &anchor_loc,
                            (limit - output.len()) + 1,
                        )
                    } else {
                        self.store.prefix_topology().peel_tail_chain(
                            &ns,
                            candidate.4.page_id,
                            &anchor_loc,
                            is_backed,
                            policy,
                            (limit - output.len()) + 1,
                        )
                    };
                    for &ancestor_pid in chain.iter().skip(1) {
                        if output.len() >= limit {break;}
                        let ancestor_id = PageIdentity {
                            parameter: candidate.4.parameter.clone(),
                            revision: candidate.4.revision.clone(),
                            schema: candidate.4.schema.clone(),
                            component: candidate.4.component.clone(),
                            page_id: ancestor_pid,
                        };
                        if selected_ids.contains(&ancestor_id) || self.protected.contains(&ancestor_id.logical_key()) {
                            break;
                        }
                        if let Some(macro_dir) = macro_dir {
                            let mscope = super::macro_page::MacroScope {
                                parameter: ancestor_id.parameter.clone(),
                                revision: ancestor_id.revision.clone(),
                                schema: ancestor_id.schema.clone(),
                                anchor_location: anchor_loc.clone(),
                            };
                            if macro_dir.is_fine_or_checkpoint_protected(&mscope, &ancestor_id, &self.key) {
                                break;
                            }
                        }
                        let Ok(ancestor_rows) = (match member_inventories {
                            Some(invs)=>self.store.idle_slot_records_with_inventories(&ancestor_id,&self.key,invs,allow_protected),
                            None=>self.store.idle_slot_records_with_handles(&ancestor_id,&self.key,allow_protected)
                        }) else {break;};
                        if self.backed_only {
                            let Some(anchor_handle) = ancestor_rows
                                .iter()
                                .find(|(id, rk, _, _)| id == &ancestor_id && rk.as_ref() == &self.key)
                                .map(|(_, _, _, h)| h)
                            else {
                                break;
                            };
                            let mut proofs = BackupProofs::default();
                            if !self.store.complete_backup_from_handle(&ancestor_id, &self.key, &self.locations, anchor_handle, &mut proofs) {
                                break;
                            }
                        }
                        selected_ids.insert(ancestor_id.clone());
                        output.push(ReclaimCandidate {identity:ancestor_id,allocations:ancestor_rows});
                    }
                }
            }
            if output.len()==limit {break;}
        }
        if let Some(last)=last_seen {self.after=Some(last.clone());}
        if visited==0 && !stopped_at_cutoff {self.finished=true;}
        output
    }
}

// A phase wall window includes cooperative suspension. Keep that wait
// separate before attributing index refresh latency to native CPU work.
async fn reclaim_yield(trace:bool,elapsed:&mut f64) {
    let started=trace.then(Instant::now);
    omni_native_runtime::task::yield_once().await;
    if let Some(started)=started {*elapsed+=started.elapsed().as_secs_f64()*1000.0;}
}

// Per-inventory positive layout proofs, never page readiness or ownership.
// Replica/byte sets are rebuilt from each locked page. Registry growth also
// invalidates proofs because an exact component can shadow a fallback layout.
#[derive(Eq,PartialEq,Hash)]
struct BackupProofKey {
    layouts:usize,
    target:ReplicaKey,
    component:Arc<str>,
    bytes:usize,
    sources:Vec<(ReplicaKey,usize)>}
type BackupProofs=IndexSet<BackupProofKey>;

// Exact allocation pins, not an independent residency/backup authority.
// Dropped only after withdrawal/free returns (or before it starts on error).
pub(super) struct ReclaimBackups {
    allocations:HashMap<(PageIdentity,ReplicaKey),(Allocation,Option<PageHandle>),ahash::RandomState>,
    _leases:Vec<Arc<ReplicaLease>>,
        backed_verified:bool}
impl ReclaimBackups {
    pub(super) fn allocation(&self,identity:&PageIdentity,key:&ReplicaKey)->Option<&Allocation> {
        self.allocations.get(&(identity.clone(),key.clone())).map(|(a,_)|a)
    }
    pub(super) fn retained_leases(&self)->Vec<Arc<ReplicaLease>> {self._leases.clone()}
        pub(super) fn has_verified_backups(&self)->bool {self.backed_verified}
    pub(super) fn rows(&self)->impl Iterator<Item=(&(PageIdentity,ReplicaKey),&Allocation)> {self.allocations.iter().map(|(k,(a,_))|(k,a))}
    pub(super) fn rows_with_handles(&self)->impl Iterator<Item=(&(PageIdentity,ReplicaKey),&(Allocation,Option<PageHandle>))> {self.allocations.iter()}
}

impl ReplicaStore {
    /// Select one stable representative from the supplied targets of each
    /// registered physical owner. Callers may supply a subset or different
    /// layouts: never invent an absent target or infer another layout's key.
    /// Independent pools retain their original traversal order.
    pub(crate) fn reclaim_target_groups<'a>(&self,targets:impl Iterator<Item=&'a ReplicaKey>)
        ->Vec<(&'a ReplicaKey,Vec<Location>)> {
        let targets=targets.collect::<Vec<_>>();
        let mut seen=HashSet::new();let mut groups=Vec::new();
        for key in &targets {
            if seen.contains(&key.location) {continue;}
            let Ok(locations)=self.aligned_locations(&key.location) else {continue;};
            let representative=if locations.is_empty() {*key} else {
                targets.iter().copied().filter(|candidate|locations.contains(&candidate.location))
                    .min_by(|left,right|left.location.cmp(&right.location).then_with(||left.layout.cmp(&right.layout)))
                    .expect("registered owner contains its supplied target")
            };
            seen.extend(locations.iter().cloned());seen.insert(key.location.clone());
            groups.push((representative,locations));
        }
        groups
    }

    fn retain_candidate_backups(&self,allocations:IndexMap<SlotMember,(Allocation,Option<PageHandle>)>,excluded:&[Location])->Result<ReclaimBackups> {
        let mut retained=ReclaimBackups {allocations,_leases:Vec::new(),backed_verified:true};
        let mut proofs=BackupProofs::default();
        // Multiple physical target shards of the same page share one backup
        // lease set for this retirement. Keep the original allocation inventory;
        // this sorted borrowed view creates no additional ownership authority.
        let mut targets=retained.allocations.iter().collect::<Vec<_>>();
        targets.sort_unstable_by(|left,right|left.0.0.cmp(&right.0.0));
        for group in targets.chunk_by(|left,right|left.0.0==right.0.0) {
            let id=&group[0].0.0;
            let handle=match &group[0].1.1 {
                Some(handle)=>handle.clone(),
                None=>self.page(id,false)?};
            let backups={
                let mut page=handle.lock();
                for ((_,target),(allocation,_)) in group.iter().copied() {
                    if page.replicas.get(target).and_then(|entry|entry.allocation.as_deref())!=Some(allocation) {
                        return Err(DataFlowError::Busy("candidate slot incarnation changed before backup retention".into()));
                    }
                }
                page.changed=true;
                // When a single target member is covered by an exact-layout Ready
                // backup outside `excluded`, pin only that one backup replica (preferring
                // the coldest tier so intermediate Host replicas stay unpinned for
                // concurrent Host->SSD retirement) instead of locking every tier copy.
                let exact_single = if group.len()==1 {
                    let ((_,target),(allocation,_))=group[0];
                    let tier_rank = |storage: &crate::memory::StorageMedium| match storage {
                        crate::memory::StorageMedium::Device { .. } => 0u8,
                        crate::memory::StorageMedium::Host { .. } => 1,
                        crate::memory::StorageMedium::File { .. } => 2,
                    };
                    page.replicas.iter().filter(|(key,entry)|!excluded.contains(&key.location)
                        && entry.phase()==ReplicaPhase::Ready && entry.publication_owner.is_none()
                        && key.layout==target.layout
                        && entry.allocation.as_deref().is_some_and(|a|a.bytes==allocation.bytes))
                        .max_by_key(|(key,_)|tier_rank(&key.location.storage))
                        .map(|(key,_)|key.clone())
                } else {None};
                let mut backups=Vec::new();
                if let Some(backup)=exact_single {
                    let entry=&page.replicas[&backup];
                    entry.references().acquire()?;
                    let lease=ReplicaLease {page:handle.clone(),key:entry._scan_membership.key.clone(),
                        allocation:entry.allocation.clone().unwrap(),heat:entry._scan_membership.heat.clone(),session:std::sync::OnceLock::new(),column_gate:None,transport:self.transport.clone()};
                    backups.push((backup.as_ref().clone(),lease.allocation.clone()));retained._leases.push(Arc::new(lease));
                } else {
                    let keys=page.replicas.iter().filter(|(key,entry)|!excluded.contains(&key.location)
                        && entry.phase()==ReplicaPhase::Ready && entry.publication_owner.is_none() && entry.allocation.is_some())
                        .map(|(key,_)|key.clone()).collect::<Vec<_>>();
                    for backup in keys {
                        let entry=&page.replicas[&backup];
                        entry.references().acquire()?;
                        let lease=ReplicaLease {page:handle.clone(),key:entry._scan_membership.key.clone(),
                            allocation:entry.allocation.clone().unwrap(),heat:entry._scan_membership.heat.clone(),session:std::sync::OnceLock::new(),column_gate:None,transport:self.transport.clone()};
                        backups.push((backup.as_ref().clone(),lease.allocation.clone()));retained._leases.push(Arc::new(lease));
                    }
                }
                backups
            };
            for ((_,target),(allocation,_)) in group.iter().copied() {
                if !self.backup_coverage(id,target,allocation.bytes,&backups,&mut proofs) {
                    return Err(DataFlowError::Busy("complete reclaim backup unavailable".into()));
                }
            }
        }
        Ok(retained)
    }

    pub(super) fn retain_reclaim_backups(&self,identities:&[PageIdentity],key:&ReplicaKey,members:&[Location])->Result<ReclaimBackups> {
        let excluded=if members.is_empty() {vec![key.location.clone()]} else {members.to_vec()};
        let mut allocations=IndexMap::default();
        for identity in identities {
            let rows=self.slot_records(identity,key)?;
            if rows.len()!=excluded.len() || rows.iter().any(|(_,key,_)|!excluded.contains(&key.location)) {
                return Err(DataFlowError::Busy("incomplete reclaim slot".into()));
            }
            allocations.extend(rows.into_iter().map(|(id,key,allocation)|((id,key),(allocation,None))));
        }
        self.retain_candidate_backups(allocations,&excluded)
    }

    fn validate_reclaim_candidates(&self,candidates:&[ReclaimCandidate],key:&ReplicaKey,members:&[Location],backed_only:bool)->Result<ReclaimBackups> {
        let allocations=candidates.iter().flat_map(|candidate|candidate.allocations.iter().map(|(id,key,allocation,handle)|((id.clone(),key.as_ref().clone()),(allocation.as_ref().clone(),Some(handle.clone())))))
            .collect::<IndexMap<_,_>>();
        let any_session_protected = !backed_only && allocations.values().any(|(_, handle)| {
            handle.as_ref().is_some_and(|h| h.protection_count.load(std::sync::atomic::Ordering::Acquire) != 0)
        });
        if backed_only || any_session_protected {
            let single=[key.location.clone()];
            self.retain_candidate_backups(allocations,if members.is_empty() {&single} else {members})
        } else {Ok(ReclaimBackups {allocations,_leases:Vec::new(),backed_verified:false})}
    }

    pub(crate) async fn evict_reclaim(&self,candidate:&ReclaimCandidate,key:&ReplicaKey,backed_only:bool)->Result<()> {
        let members=self.aligned_locations(&key.location)?;
        self.evict_reclaim_batch(std::slice::from_ref(candidate),key,&members,backed_only).await
    }

    pub(crate) async fn evict_reclaim_batch(&self,candidates:&[ReclaimCandidate],key:&ReplicaKey,members:&[Location],backed_only:bool)->Result<()> {
        let timing=(std::env::var_os("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS").as_deref()==Some(std::ffi::OsStr::new("1"))).then(Instant::now);
        Self::finish_reclaim_claim(self.claim_reclaim_candidates(candidates,key,members,backed_only),candidates.len(),timing).await
    }
    fn claim_reclaim_candidates(&self,candidates:&[ReclaimCandidate],key:&ReplicaKey,members:&[Location],backed_only:bool)->Result<retirement::RetirementClaim> {
        let single=[key.location.clone()];
        let members=if members.is_empty() {&single[..]} else {members};
        let any_session_protected = !backed_only && candidates.iter().any(|candidate| {
            candidate.allocations.iter().any(|(_, _, _, handle)| {
                handle.protection_count.load(std::sync::atomic::Ordering::Acquire) != 0
            })
        });
        if !backed_only && !any_session_protected {
            return self.claim_retirement_slots_from_candidates(candidates, key, members);
        }
        let backups=self.validate_reclaim_candidates(candidates,key,members,backed_only)?;
        let identities=candidates.iter().map(|candidate|candidate.identity.clone()).collect::<Vec<_>>();
        self.claim_retirement_slots(&identities,key,members,Some(&backups))
    }
    async fn finish_reclaim_claim(claim:Result<retirement::RetirementClaim>,pages:usize,timing:Option<Instant>)->Result<()> {
        Self::submit_reclaim_claim(claim,pages,timing).await
    }
    fn submit_reclaim_claim(claim:Result<retirement::RetirementClaim>,pages:usize,timing:Option<Instant>)
        ->impl std::future::Future<Output=Result<()>> {
        let prepared_ms=timing.map_or(0.0,|s|s.elapsed().as_secs_f64()*1000.0);
        let submitted=match claim {Ok(claim)=>claim.submit(),Err(error)=>Err(error)};
        async move {
            let result=match submitted {Ok(done)=>done.await.unwrap_or_else(||Err(DataFlowError::Quarantined("retirement completion lost".into()))),Err(error)=>Err(error)};
            if let Some(timing)=timing {eprintln!("[detail.mm.reclaim_transaction] pages={pages} prepare_ms={prepared_ms:.3} retired_ms={:.3} ok={}",timing.elapsed().as_secs_f64()*1000.0-prepared_ms,result.is_ok());}
            result
        }
    }

    #[cfg(test)]
    async fn evict_current_reclaim(&self,identity:&PageIdentity,key:&ReplicaKey,backed_only:bool)->Result<()> {
        let members=self.aligned_locations(&key.location)?;
        let backups=backed_only.then(||self.retain_reclaim_backups(std::slice::from_ref(identity),key,&members)).transpose()?;
        if members.is_empty() {self.retire_replica_checked(identity,key,backups.as_ref()).await}
        else {self.retire_slots_checked(std::slice::from_ref(identity),key,&members,backups.as_ref()).await}
    }

    #[cfg(test)]
    async fn evict_current_reclaim_batch(&self,identities:&[PageIdentity],key:&ReplicaKey,members:&[Location],backed_only:bool)->Result<()> {
        let backups=backed_only.then(||self.retain_reclaim_backups(identities,key,members)).transpose()?;
        self.retire_slots_checked(identities,key,members,backups.as_ref()).await
    }

    #[cfg(test)]
    fn complete_backup(&self,identity:&PageIdentity,key:&ReplicaKey,excluded:&[Location])->bool {
        let Ok(handle)=self.page(identity,false) else {return false;};
        self.complete_backup_from_handle(identity,key,excluded,&handle,&mut BackupProofs::default())
    }

    fn complete_backup_from_handle(&self,identity:&PageIdentity,key:&ReplicaKey,excluded:&[Location],handle:&PageHandle,proofs:&mut BackupProofs)->bool {
        let page=handle.lock();
        let Some(source)=page.replicas.get(key).and_then(|entry|entry.allocation.as_deref()) else {return false;};
        let candidates=page.replicas.iter().filter(|(other,entry)|
            !excluded.contains(&other.location) && entry.phase()==ReplicaPhase::Ready
                && entry.publication_owner.is_none() && entry.allocation.is_some()).collect::<Vec<_>>();
        let bytes=source.bytes;
        let candidates=candidates.into_iter().map(|(key,entry)|(key.as_ref().clone(),entry.allocation.clone().unwrap())).collect::<Vec<_>>();
        drop(page);
        self.backup_coverage(identity,key,bytes,&candidates,proofs)
    }

    fn backup_coverage(&self,identity:&PageIdentity,key:&ReplicaKey,bytes:usize,candidates:&[(ReplicaKey,Arc<Allocation>)],proofs:&mut BackupProofs)->bool {
        if candidates.iter().any(|(other,allocation)|other.layout==key.layout && allocation.bytes==bytes) {return true;}
        use crate::global_param::metadata::redis::PublishedReplica;
        // Every page still validates its current physical allocations. The
        // bounded memo proves layout coverage only; a hit needs no wire ID,
        // generation string or serialized descriptor for those same layouts.
        let valid=candidates.iter().filter(|(other,allocation)|
            PublishedReplica::validate_allocation(other,allocation).is_ok()).collect::<Vec<_>>();
        if valid.is_empty() {return false;}
        let sources=valid.iter().map(|(other,allocation)|(other.clone(),allocation.bytes)).collect();
        let proof=BackupProofKey {layouts:self.layout_count.load(std::sync::atomic::Ordering::Acquire),target:key.clone(),component:identity.component.clone(),bytes,sources};
        if proofs.contains(&proof) {return true;}
        let Ok(descriptors)=valid.into_iter().map(|(other,allocation)|
            PublishedReplica::from_allocation(other,allocation)).collect::<Result<Vec<_>>>() else {return false;};
        // Another TP shard is not a backup. Reuse the existing typed coverage
        // proof, which also accepts a complete canonical/replicated layout.
        let complete=self.select_reshard_sources(identity,key,&descriptors).is_ok_and(|selected|selected.is_some());
        // Bounded scratch memoization; misses always use the original proof.
        if complete && proofs.len()<RECLAIM_BACKUP_PROOF_CACHE {proofs.insert(proof);}
        complete
    }

    #[cfg(test)]
    pub(crate) async fn reclaim_candidates(&self,key:&ReplicaKey,members:&[Location],protected:&HashSet<LogicalPageKey>)->Vec<PageIdentity> {
        self.reclaim_candidates_with_policy(key,members,protected,false).await
    }

    #[cfg(test)]
    pub(crate) async fn reclaim_candidates_with_policy(&self,key:&ReplicaKey,members:&[Location],protected:&HashSet<LogicalPageKey>,backed_only:bool)->Vec<PageIdentity> {
        let mut cursor=self.reclaim_cursor(key,members,protected,backed_only).await.unwrap();
        let mut output=Vec::new();
        while !cursor.finished() {output.extend(cursor.next_batch(128).await.into_iter().map(|candidate|candidate.identity));}
        output
    }

    // Allocation registers only the anchor of each physical group. Views remain
    // derived, bounded by live registered keys and retired with their pools.
    pub(crate) fn track_reclaim_targets<'a>(&self,targets:impl Iterator<Item=&'a ReplicaKey>) {
        for (key,locations) in self.reclaim_target_groups(targets) {
            let _=self.reclaim_index(key,&locations,true);
        }
    }

    // Reuse the MM maintenance ledger. No independent worker or residency state;
    // a busy demand cursor wins, and canonical retirement still validates pins.
    pub(crate) async fn maintain_reclaim_indexes(&self) {
        self.maintain_reclaim_indexes_bounded(None).await;
    }
    pub(crate) async fn maintain_reclaim_indexes_bounded(&self, max_waves: Option<usize>) {
        let indexes=self.reclaim_indexes.lock().iter().map(|((key,locations),index)|
            (key.clone(),locations.clone(),index.clone())).collect::<Vec<_>>();
        for (key,locations,index) in indexes {
            let mut remaining=None;
            let mut waves=0usize;
            loop {
                // Never wait behind a foreground cursor. Bound the entire
                // visit by its initial dirty footprint, not ongoing arrivals.
                let Ok(mut state)=index.try_lock() else {break;};
                let trace=std::env::var_os("OMNI_FLOW_V2_TRACE_RECLAIM").is_some();
                let started=trace.then(Instant::now);
                let budget=remaining.unwrap_or(RECLAIM_MAINTENANCE_SLICE)
                    .min(RECLAIM_MAINTENANCE_SLICE);
                let result=self.refresh_reclaim_index(&key,&locations,&mut state,trace,started,0.0,Some(budget)).await;
                if let Some(started)=started {eprintln!("[detail.mm.reclaim_maintenance] elapsed_ms={:.3} ok={}",started.elapsed().as_secs_f64()*1000.0,result.is_ok());}
                drop(state);
                let Ok((dirty,processed))=result else {break;};
                let left=remaining.unwrap_or(dirty).saturating_sub(processed);
                waves+=1;
                if left==0 || processed==0 {break;}
                if max_waves.is_some_and(|limit|waves>=limit) {break;}
                remaining=Some(left);
                // This cooperative suspension owns no index or Page mutex.
                omni_native_runtime::task::yield_once().await;
            }
        }
    }

    fn reclaim_index(&self,key:&ReplicaKey,members:&[Location],allocated:bool)->Result<(Arc<tokio::sync::Mutex<ReclaimIndex>>,Vec<Location>)> {
        let mut locations=if members.is_empty() {vec![key.location.clone()]} else {members.to_vec()};
        locations.sort();locations.dedup();
        let cache_key=(key.clone(),locations.clone());
        let existing=self.reclaim_indexes.lock().get(&cache_key).cloned();
        let index=match existing {
            Some(index)=>index,
            None=>{
                let mut registered=self.aligned_locations(&key.location)?;
                if registered.is_empty() {registered.push(key.location.clone());}
                registered.sort();registered.dedup();
                if locations!=registered {return Err(DataFlowError::Invalid("reclaim members differ from registered physical group".into()));}
                // Only an actual successful allocation or an existing canonical
                // key can establish an index. Arbitrary queries stay ephemeral.
                let known=allocated || self.replica_index.lock().get(&key.location).is_some_and(|pool|pool.inventory.lock().scans.contains_key(key));
                if known {
                    let mut indexes=self.reclaim_indexes.lock();
                    if let Some(index)=indexes.get(&cache_key) {index.clone()} else {
                        // Speculative private targets may never be published.
                        // Bound derived indexes by this registered pool's slot
                        // footprint, even across changing layout names. A full
                        // cache changes only reuse, never allocation authority.
                        let bound=self.pool_usage(&key.location)?.capacity;
                        if indexes.keys().filter(|(cached,_)|cached.location==key.location).count()>=bound {
                            return Ok((Arc::default(),locations));
                        }
                        let mut state=ReclaimIndex::default();
                        state.pending.lock().bound=locations.iter().try_fold(0usize,|bound,location|
                            bound.checked_add(self.pool_usage(location)?.capacity)
                                .ok_or_else(||DataFlowError::Exhausted("reclaim inventory capacity overflow".into())))?;
                        // Subscribe before sampling existing physical slots.
                        // A concurrent insertion is in this snapshot or dirty.
                        let inventories={
                            let mut pools=self.replica_index.lock();
                            let before = pools.len();
                            let out = locations.iter().map(|location| {
                                let pool=pools.entry(location.clone()).or_default();pool.changes.subscribe(&state.pending);
                                pool.inventory.clone()
                            }).collect::<Vec<_>>();
                            if pools.len() != before {
                                self.replica_index_epoch.fetch_add(1, std::sync::atomic::Ordering::Release);
                            }
                            out
                        };
                        for inventory in inventories {
                            let slots=inventory.lock().rows.keys().copied().collect::<Vec<_>>();
                            let mut pending=state.pending.lock();for slot in slots {pending.record(slot);}
                        }
                        state.initialized=true;state.layouts=self.layout_count.load(std::sync::atomic::Ordering::Acquire);
                        let index=Arc::new(tokio::sync::Mutex::new(state));indexes.insert(cache_key,index.clone());index
                    }
                } else {Arc::default()}
            }};
        Ok((index,locations))
    }

    pub(crate) async fn reclaim_cursor<'a>(&'a self,key:&ReplicaKey,members:&[Location],protected:&'a HashSet<LogicalPageKey>,backed_only:bool)->Result<ReclaimCursor<'a>> {
        let (index,locations)=self.reclaim_index(key,members,false)?;
        let trace=std::env::var_os("OMNI_FLOW_V2_TRACE_RECLAIM").is_some();
        let started=trace.then(Instant::now);
        let mut state=index.clone().lock_owned().await;
        let lock_ms=started.map_or(0.0,|s|s.elapsed().as_secs_f64()*1000.0);
        self.refresh_reclaim_index(key,&locations,&mut state,trace,started,lock_ms,None).await?;
        drop(state);
        Ok(ReclaimCursor {store:self,state:index,locations,member_inventories:None,protected,key:key.clone(),backed_only,after:None,finished:false,examined:0,max_tier:None,preserve_colder:false,refreshed:true,saw_topology_blocked:false,allow_backed_under_unbacked_child:false})
    }
    pub(crate) fn reclaim_cursor_lazy<'a>(&'a self,key:&ReplicaKey,members:&[Location],protected:&'a HashSet<LogicalPageKey>,backed_only:bool)->Result<ReclaimCursor<'a>> {
        let (index,locations)=self.reclaim_index(key,members,false)?;
        Ok(ReclaimCursor {store:self,state:index,locations,member_inventories:None,protected,key:key.clone(),backed_only,after:None,finished:false,examined:0,max_tier:None,preserve_colder:false,refreshed:false,saw_topology_blocked:false,allow_backed_under_unbacked_child:false})
    }

    /// Unified DP Master striped CP/DCP lockstep tail eviction: when an unbacked
    /// striped pool (`stride > 1`, e.g. Node A `dcp0`) cannot evict its local
    /// tail pages solely because sibling stripe descendants live on peer striped
    /// pools (e.g. Node B `dcp1` via `MasterRemote`), pre-verify all sibling
    /// descendants are idle/unprotected, retire them deepest-leaf-first through
    /// canonical `evict_reclaim`, and then retire the local tail page.
    pub(crate) async fn evict_striped_sibling_tails_for_capacity(
        &self,
        key: &ReplicaKey,
        protected: &HashSet<LogicalPageKey>,
        target_pages: usize,
    ) -> usize {
        if target_pages == 0 {
            return 0;
        }
        let siblings = self.macro_directory().sibling_striped_targets(key);
        if siblings.is_empty() {
            return 0;
        }
        let anchor_loc = self.anchor_location_for(&key.location);
        let mut anchor_cache: HashMap<Location, Location, ahash::RandomState> =
            HashMap::with_hasher(ahash::RandomState::default());
        let mut sibling_anchor_set: HashSet<Location, ahash::RandomState> =
            HashSet::with_hasher(ahash::RandomState::default());
        for sib in siblings {
            let sib_anchor = anchor_cache
                .entry(sib.location.clone())
                .or_insert_with(|| self.anchor_location_for(&sib.location))
                .clone();
            if sib_anchor != anchor_loc {
                sibling_anchor_set.insert(sib_anchor);
            }
        }
        if sibling_anchor_set.is_empty() {
            return 0;
        }
        let sibling_anchors: Vec<Location> = sibling_anchor_set.into_iter().collect();
        let macro_enabled = self.macro_page_policy().enabled();
        let mut freed = 0usize;
        let mut skipped: HashSet<PageIdentity, ahash::RandomState> =
            HashSet::with_hasher(ahash::RandomState::default());
        while freed < target_pages {
            let mut candidates: Vec<(Instant, std::cmp::Reverse<u32>, PageIdentity)> = Vec::new();
            let mut scan_cursor = ReplicaScanCursor::default();
            loop {
                let inventory = self
                    .replica_index
                    .lock()
                    .get(&key.location)
                    .map(|pool| pool.inventory.clone());
                let Some(inventory) = inventory else { break; };
                let rows = {
                    let inv = inventory.lock();
                    let Some(scan) = inv.scans.get(key) else { break; };
                    let mut out = Vec::new();
                    for ((slot, id), locator) in scan
                        .range((
                            scan_cursor
                                .after
                                .as_ref()
                                .map_or(std::ops::Bound::Unbounded, std::ops::Bound::Excluded),
                            std::ops::Bound::Unbounded,
                        ))
                        .take(512)
                    {
                        scan_cursor.after = Some((*slot, id.clone()));
                        out.push((id.0.clone(), locator.clone()));
                    }
                    scan_cursor.wrapped = out.len() < 512;
                    out
                };
                for (page_id, locator) in rows {
                    if skipped.contains(&page_id) || protected.contains(&page_id.logical_key()) {
                        continue;
                    }
                    let Some(handle) = locator.page.upgrade() else { continue; };
                    let touched = {
                        let guard = handle.lock();
                        let Some(entry) = guard
                            .unleased_replica(key)
                            .filter(|e| e._scan_membership.owns(&locator))
                        else {
                            continue;
                        };
                        entry._scan_membership.heat.effective(entry.touched, entry._scan_membership.frequency).0
                    };
                    let ns = crate::global_param::replicas::prefix_topology::PrefixNamespace::new(
                        page_id.parameter.clone(),
                        page_id.revision.clone(),
                        page_id.schema.clone(),
                    );
                    let (eff_touched, depth) = self
                        .prefix_topology()
                        .node_touched_and_depth(&ns, page_id.page_id)
                        .map(|(t, d)| (t.max(touched), d))
                        .unwrap_or((touched, 0));
                    candidates.push((eff_touched, std::cmp::Reverse(depth), page_id));
                }
                if scan_cursor.wrapped {
                    break;
                }
            }
            candidates.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));
            let mut made_progress = false;
            for (_, _, page_id) in candidates {
                if freed >= target_pages {
                    break;
                }
                if macro_enabled {
                    let mscope = super::macro_page::MacroScope {
                        parameter: page_id.parameter.clone(),
                        revision: page_id.revision.clone(),
                        schema: page_id.schema.clone(),
                        anchor_location: anchor_loc.clone(),
                    };
                    if self
                        .macro_directory()
                        .is_fine_or_checkpoint_protected(&mscope, &page_id, key)
                    {
                        skipped.insert(page_id);
                        continue;
                    }
                }
                let ns = crate::global_param::replicas::prefix_topology::PrefixNamespace::new(
                    page_id.parameter.clone(),
                    page_id.revision.clone(),
                    page_id.schema.clone(),
                );
                let Some(victims) = self.prefix_topology().collect_sibling_tail_victims(
                    &ns,
                    page_id.page_id,
                    &anchor_loc,
                    &sibling_anchors,
                    64,
                ) else {
                    continue;
                };
                let Ok(self_rows) = self.idle_slot_records_with_handles(&page_id, key, false) else {
                    skipped.insert(page_id);
                    continue;
                };
                let mut staged_siblings: Vec<(ReclaimCandidate, ReplicaKey)> =
                    Vec::with_capacity(victims.len());
                let mut all_idle = true;
                for (vpid, vanchor) in victims {
                    let vpage = PageIdentity {
                        parameter: page_id.parameter.clone(),
                        revision: page_id.revision.clone(),
                        schema: page_id.schema.clone(),
                        component: page_id.component.clone(),
                        page_id: vpid,
                    };
                    if protected.contains(&vpage.logical_key()) {
                        all_idle = false;
                        break;
                    }
                    let sib_key = {
                        let Ok(handle) = self.page(&vpage, false) else {
                            all_idle = false;
                            break;
                        };
                        let guard = handle.lock();
                        let mut matched: Option<ReplicaKey> = None;
                        for (rk, entry) in guard.replicas.iter() {
                            if entry.phase() != ReplicaPhase::Ready || entry.publication_owner.is_some() {
                                continue;
                            }
                            let rk_anchor = anchor_cache
                                .entry(rk.location.clone())
                                .or_insert_with(|| self.anchor_location_for(&rk.location));
                            if *rk_anchor == vanchor {
                                matched = Some(rk.as_ref().clone());
                                break;
                            }
                        }
                        matched
                    };
                    let Some(sib_key) = sib_key else {
                        all_idle = false;
                        break;
                    };
                    let Ok(vrows) = self.idle_slot_records_with_handles(&vpage, &sib_key, false) else {
                        all_idle = false;
                        break;
                    };
                    staged_siblings.push((
                        ReclaimCandidate {
                            identity: vpage,
                            allocations: vrows,
                        },
                        sib_key,
                    ));
                }
                if !all_idle {
                    skipped.insert(page_id);
                    continue;
                }
                let mut siblings_ok = true;
                for (cand, sib_key) in &staged_siblings {
                    if self.evict_reclaim(cand, sib_key, false).await.is_err() {
                        siblings_ok = false;
                        break;
                    }
                }
                if !siblings_ok {
                    skipped.insert(page_id);
                    continue;
                }
                let self_cand = ReclaimCandidate {
                    identity: page_id.clone(),
                    allocations: self_rows,
                };
                if self.evict_reclaim(&self_cand, key, false).await.is_ok() {
                    freed += 1;
                    made_progress = true;
                    if freed >= target_pages {
                        break;
                    }
                    continue;
                }
                skipped.insert(page_id);
            }
            if !made_progress {
                break;
            }
        }
        freed
    }

    fn resolve_replica_on_anchor(
        &self,
        template: &PageIdentity,
        page_id: u64,
        target_anchor: &Location,
        anchor_cache: &mut HashMap<Location, Location, ahash::RandomState>,
    ) -> Option<(PageIdentity, ReplicaKey)> {
        let probe = PageIdentity {
            parameter: template.parameter.clone(),
            revision: template.revision.clone(),
            schema: template.schema.clone(),
            component: template.component.clone(),
            page_id,
        };
        if let Ok(handle) = self.page(&probe, false) {
            let guard = handle.lock();
            for (rk, entry) in guard.replicas.iter() {
                if entry.phase() != ReplicaPhase::Ready || entry.publication_owner.is_some() {
                    continue;
                }
                let rk_anchor = anchor_cache
                    .entry(rk.location.clone())
                    .or_insert_with(|| self.anchor_location_for(&rk.location));
                if rk_anchor == target_anchor {
                    return Some((probe, rk.as_ref().clone()));
                }
            }
        }
        let inventory = self
            .replica_index
            .lock()
            .get(target_anchor)
            .map(|pool| pool.inventory.clone())?;
        // Never hold `inventory` lock while acquiring `PageHandle::lock()`;
        // canonical lock order across `ReplicaStore` is `handle -> inventory`.
        let candidates = {
            let inv = inventory.lock();
            let mut out = Vec::new();
            for (rk, scan) in &inv.scans {
                for ((_, id), locator) in scan.iter() {
                    if id.0.page_id == page_id
                        && id.0.parameter == template.parameter
                        && id.0.revision == template.revision
                        && id.0.schema == template.schema
                    {
                        out.push((id.0.clone(), rk.clone(), locator.clone()));
                    }
                }
            }
            out
        };
        for (cand_id, rk, locator) in candidates {
            if let Some(handle) = locator.page.upgrade() {
                let guard = handle.lock();
                if guard
                    .unleased_replica(&rk)
                    .is_some_and(|e| e._scan_membership.owns(&locator))
                {
                    return Some((cand_id, rk));
                }
            }
        }
        None
    }

    /// Pre-verify and retire external union-tree descendants (`victims` in strict
    /// deepest-leaf-first post-order) before unblocking unbacked last-copy eviction
    /// of their ancestor on `tier`. Preserves macro-block atomicity (never punches
    /// holes in mounted macro blocks) and `L1 U CPU U SSD` prefix closure at every step.
    pub(super) async fn retire_union_descendants(
        &self,
        template: &PageIdentity,
        victims: &[(u64, Location)],
        protected: &HashSet<LogicalPageKey>,
        anchor_cache: &mut HashMap<Location, Location, ahash::RandomState>,
    ) -> bool {
        enum UnionVictim {
            Fine(ReclaimCandidate, ReplicaKey),
            Macro(super::macro_page::MacroScope, u64),
        }
        let macro_enabled = self.macro_page_policy().enabled();
        let mut plan: Vec<UnionVictim> = Vec::with_capacity(victims.len());
        let mut verified_macros: HashSet<(super::macro_page::MacroScope, u64), ahash::RandomState> =
            HashSet::with_hasher(ahash::RandomState::default());
        let mut seen_fines: HashSet<(PageIdentity, ReplicaKey), ahash::RandomState> =
            HashSet::with_hasher(ahash::RandomState::default());

        for (vpid, vanchor) in victims {
            let logical: LogicalPageKey = (
                template.parameter.clone(),
                template.revision.clone(),
                template.schema.clone(),
                *vpid,
            );
            if protected.contains(&logical) {
                return false;
            }
            if macro_enabled {
                let vscope = super::macro_page::MacroScope {
                    parameter: template.parameter.clone(),
                    revision: template.revision.clone(),
                    schema: template.schema.clone(),
                    anchor_location: vanchor.clone(),
                };
                let parent_macros = self
                    .macro_directory()
                    .parent_macro_blocks_for_fine_page(&vscope, *vpid);
                if !parent_macros.is_empty() {
                    for mid in parent_macros {
                        let mkey = (vscope.clone(), mid);
                        if verified_macros.insert(mkey.clone()) {
                            let Some(block) = self.macro_directory().get_block(&vscope, mid) else {
                                return false;
                            };
                            for &bfid in &block.fine_page_ids {
                                let bpage = PageIdentity {
                                    parameter: vscope.parameter.clone(),
                                    revision: vscope.revision.clone(),
                                    schema: vscope.schema.clone(),
                                    component: block.anchor_component.clone(),
                                    page_id: bfid,
                                };
                                if protected.contains(&bpage.logical_key()) {
                                    return false;
                                }
                                match self.idle_slot_records_with_handles(&bpage, &block.anchor_key, false) {
                                    Ok(_) | Err(DataFlowError::NotFound(_)) => {}
                                    Err(_) => return false,
                                }
                            }
                            let mut seen_ckpts: HashSet<(LogicalPageKey, Location), ahash::RandomState> =
                                HashSet::with_hasher(ahash::RandomState::default());
                            for (ckpt_page, ckpt_key) in &block.attached_checkpoints {
                                let ckpt_anchor = anchor_cache
                                    .entry(ckpt_key.location.clone())
                                    .or_insert_with(|| self.anchor_location_for(&ckpt_key.location))
                                    .clone();
                                if !seen_ckpts.insert((ckpt_page.logical_key(), ckpt_anchor)) {
                                    continue;
                                }
                                if protected.contains(&ckpt_page.logical_key()) {
                                    return false;
                                }
                                match self.idle_slot_records_with_handles(ckpt_page, ckpt_key, false) {
                                    Ok(_) | Err(DataFlowError::NotFound(_)) => {}
                                    Err(_) => return false,
                                }
                            }
                        } else {
                            // Place macro block at its LAST encounter in post-order so
                            // every external descendant of every member of the block is
                            // retired strictly before the macro block itself.
                            plan.retain(|item| !matches!(item, UnionVictim::Macro(sc, id) if sc == &vscope && *id == mid));
                        }
                        plan.push(UnionVictim::Macro(vscope.clone(), mid));
                    }
                    continue;
                }
            }
            let Some((vpage, vkey)) =
                self.resolve_replica_on_anchor(template, *vpid, vanchor, anchor_cache)
            else {
                return false;
            };
            if !seen_fines.insert((vpage.clone(), vkey.clone())) {
                continue;
            }
            let Ok(vrows) = self.idle_slot_records_with_handles(&vpage, &vkey, false) else {
                return false;
            };
            plan.push(UnionVictim::Fine(
                ReclaimCandidate {
                    identity: vpage,
                    allocations: vrows,
                },
                vkey,
            ));
        }
        let mut pending_fines: Vec<ReclaimCandidate> = Vec::new();
        let mut pending_key: Option<ReplicaKey> = None;
        async fn flush_fines(store: &ReplicaStore, batch: Vec<ReclaimCandidate>, key: ReplicaKey) -> bool {
            if batch.is_empty() {
                return true;
            }
            let Ok(members) = store.aligned_locations(&key.location) else {
                return false;
            };
            let max_pages = (crate::global_param::replicas::MAX_EVICTION_ROWS / members.len().max(1)).max(1);
            for chunk in batch.chunks(max_pages) {
                if store.evict_reclaim_batch(chunk, &key, &members, false).await.is_err() {
                    return false;
                }
            }
            true
        }
        for step in plan {
            match step {
                UnionVictim::Fine(cand, vkey) => {
                    if pending_key.as_ref().is_some_and(|k| k != &vkey) {
                        let batch = std::mem::take(&mut pending_fines);
                        let prev_key = pending_key.take().expect("checked");
                        if !flush_fines(self, batch, prev_key).await {
                            return false;
                        }
                    }
                    if pending_key.is_none() {
                        pending_key = Some(vkey);
                    }
                    pending_fines.push(cand);
                }
                UnionVictim::Macro(vscope, mid) => {
                    if let Some(prev_key) = pending_key.take() {
                        let batch = std::mem::take(&mut pending_fines);
                        if !flush_fines(self, batch, prev_key).await {
                            return false;
                        }
                    }
                    match self
                        .evict_macro_block_detailed(&vscope, mid, protected, false)
                        .await
                    {
                        Ok(_) | Err(DataFlowError::NotFound(_)) => {}
                        Err(_) => return false,
                    }
                }
            }
        }
        if let Some(prev_key) = pending_key.take() {
            if !flush_fines(self, pending_fines, prev_key).await {
                return false;
            }
        }
        true
    }

    /// Capacity-emergency union-tail cascade for unbacked eviction (`!backed_only`):
    /// when normal leaf eviction (both fine pages and mounted macro blocks) on
    /// `key` / `anchor_loc` is exhausted solely because an ancestor's descendants
    /// live on another local pool (e.g. cold tail offloaded+retired to CPU L2
    /// while parent macro block remains only on GPU L1, or an idle tail on a
    /// co-located role's pool), retire those idle descendants in strict post-order
    /// first and then retire the unblocked local victim. Preserves `L1 U CPU U SSD`
    /// prefix closure with zero orphan fragments at every step.
    pub(crate) async fn evict_union_blocked_victims_for_capacity(
        &self,
        key: &ReplicaKey,
        anchor_loc: &Location,
        target_pages: usize,
        protected: &HashSet<LogicalPageKey>,
        include_fine: bool,
        include_macro: bool,
    ) -> usize {
        if target_pages == 0 {
            return 0;
        }
        const MAX_UNION_VICTIMS: usize = 1024;
        let mut freed = 0usize;
        let mut anchor_cache: HashMap<Location, Location, ahash::RandomState> =
            HashMap::with_hasher(ahash::RandomState::default());

        if include_macro && self.macro_page_policy().enabled() {
            let mut attempted: HashSet<(super::macro_page::MacroScope, u64), ahash::RandomState> =
                HashSet::with_hasher(ahash::RandomState::default());
            let mut scan_window: usize = 64;
            while freed < target_pages {
                let candidates = self
                    .macro_directory()
                    .eviction_candidates_for_location_bounded(anchor_loc, scan_window);
                if candidates.is_empty() {
                    freed += self
                        .evict_macro_blocks_for_checkpoint_capacity(
                            anchor_loc,
                            target_pages - freed,
                            protected,
                        )
                        .await;
                    break;
                }
                let fetched_candidates = candidates.len();
                let freq_epoch = self.macro_directory().current_epoch();
                let mut blocked: Vec<(u8, Instant, u32, super::macro_page::MacroBlockEntry, Vec<u64>, Vec<(u64, Location)>)> =
                    Vec::new();
                for entry in candidates {
                    if attempted.contains(&(entry.key.scope.clone(), entry.key.macro_page_id)) {
                        continue;
                    }
                    let ns = crate::global_param::replicas::prefix_topology::PrefixNamespace::new(
                        entry.key.scope.parameter.clone(),
                        entry.key.scope.revision.clone(),
                        entry.key.scope.schema.clone(),
                    );
                    let (releasable_mounted, releasable_full) = self
                        .macro_directory()
                        .releasable_fines_for_block(
                            &entry.key.scope,
                            entry.key.macro_page_id,
                            &entry.fine_page_ids,
                        );
                    let Some(victims) = self.prefix_topology().collect_union_tail_victims_for_set(
                        &ns,
                        &releasable_mounted,
                        &releasable_full,
                        &entry.key.scope.anchor_location,
                        MAX_UNION_VICTIMS,
                    ) else {
                        continue;
                    };
                    let (eff_touched, depth) = self
                        .prefix_topology()
                        .node_touched_and_depth(&ns, entry.key.macro_page_id)
                        .map(|(t, d)| (t.max(entry.touched), d))
                        .unwrap_or((entry.touched, entry.macro_index));
                    let freq_tier = entry.frequency_tier(freq_epoch);
                    blocked.push((freq_tier, eff_touched, depth, entry, releasable_mounted, victims));
                }
                if blocked.is_empty() {
                    if fetched_candidates >= scan_window && scan_window < usize::MAX {
                        scan_window = scan_window.saturating_mul(4);
                        continue;
                    }
                    break;
                }
                blocked.sort_by(|a, b| {
                    a.0.cmp(&b.0)
                        .then_with(|| a.1.cmp(&b.1))
                        .then_with(|| b.2.cmp(&a.2))
                        .then_with(|| b.3.macro_index.cmp(&a.3.macro_index))
                        .then_with(|| a.3.key.macro_page_id.cmp(&b.3.key.macro_page_id))
                });
                let mut made_progress = false;
                for (_, _, _, entry, releasable_mounted, victims) in blocked {
                    if freed >= target_pages {
                        break;
                    }
                    let mk_id = |pid: u64| PageIdentity {
                        parameter: entry.key.scope.parameter.clone(),
                        revision: entry.key.scope.revision.clone(),
                        schema: entry.key.scope.schema.clone(),
                        component: entry.anchor_component.clone(),
                        page_id: pid,
                    };
                    // Pre-verify strictly the private releasable fine pages
                    // (`macro_refcount <= 1`) of the local root macro block are
                    // idle and unprotected; shared prefix pages (`macro_refcount > 1`)
                    // stay resident and must never deadlock tail eviction.
                    let root_eligible = releasable_mounted.iter().all(|&pid| {
                        let id = mk_id(pid);
                        !protected.contains(&id.logical_key())
                            && matches!(
                                self.idle_slot_records_with_handles(&id, &entry.anchor_key, false),
                                Ok(_) | Err(DataFlowError::NotFound(_))
                            )
                    }) && entry.attached_checkpoints.iter().all(|(ckpt_page, ckpt_key)| {
                        !protected.contains(&ckpt_page.logical_key())
                            && matches!(
                                self.idle_slot_records_with_handles(ckpt_page, ckpt_key, false),
                                Ok(_) | Err(DataFlowError::NotFound(_))
                            )
                    });
                    if !root_eligible {
                        attempted.insert((entry.key.scope.clone(), entry.key.macro_page_id));
                        continue;
                    }
                    let template = mk_id(entry.key.macro_page_id);
                    if !self
                        .retire_union_descendants(&template, &victims, protected, &mut anchor_cache)
                        .await
                    {
                        attempted.insert((entry.key.scope.clone(), entry.key.macro_page_id));
                        continue;
                    }
                    match self
                        .evict_macro_block_detailed(
                            &entry.key.scope,
                            entry.key.macro_page_id,
                            protected,
                            false,
                        )
                        .await
                    {
                        Ok((kv_freed, _)) => {
                            freed += kv_freed;
                            if kv_freed > 0 {
                                made_progress = true;
                                break;
                            }
                            attempted.insert((entry.key.scope.clone(), entry.key.macro_page_id));
                        }
                        Err(_) => {
                            attempted.insert((entry.key.scope.clone(), entry.key.macro_page_id));
                        }
                    }
                }
                if !made_progress {
                    if fetched_candidates >= scan_window && scan_window < usize::MAX {
                        scan_window = scan_window.saturating_mul(4);
                        continue;
                    }
                    break;
                }
            }
        }

        if include_fine && freed < target_pages {
            let macro_enabled = self.macro_page_policy().enabled();
            let mut skipped: HashSet<PageIdentity, ahash::RandomState> =
                HashSet::with_hasher(ahash::RandomState::default());
            while freed < target_pages {
                let mut candidates: Vec<(Instant, std::cmp::Reverse<u32>, PageIdentity)> = Vec::new();
                let mut scan_cursor = ReplicaScanCursor::default();
                loop {
                    let inventory = self
                        .replica_index
                        .lock()
                        .get(&key.location)
                        .map(|pool| pool.inventory.clone());
                    let Some(inventory) = inventory else { break; };
                    let rows = {
                        let inv = inventory.lock();
                        let Some(scan) = inv.scans.get(key) else { break; };
                        let mut out = Vec::new();
                        for ((slot, id), locator) in scan
                            .range((
                                scan_cursor
                                    .after
                                    .as_ref()
                                    .map_or(std::ops::Bound::Unbounded, std::ops::Bound::Excluded),
                                std::ops::Bound::Unbounded,
                            ))
                            .take(512)
                        {
                            scan_cursor.after = Some((*slot, id.clone()));
                            out.push((id.0.clone(), locator.clone()));
                        }
                        scan_cursor.wrapped = out.len() < 512;
                        out
                    };
                    for (page_id, locator) in rows {
                        if skipped.contains(&page_id) || protected.contains(&page_id.logical_key()) {
                            continue;
                        }
                        let Some(handle) = locator.page.upgrade() else { continue; };
                        let touched = {
                            let guard = handle.lock();
                            let Some(entry) = guard
                                .unleased_replica(key)
                                .filter(|e| e._scan_membership.owns(&locator))
                            else {
                                continue;
                            };
                            entry
                                ._scan_membership
                                .heat
                                .effective(entry.touched, entry._scan_membership.frequency)
                                .0
                        };
                        let ns = crate::global_param::replicas::prefix_topology::PrefixNamespace::new(
                            page_id.parameter.clone(),
                            page_id.revision.clone(),
                            page_id.schema.clone(),
                        );
                        let (eff_touched, depth) = self
                            .prefix_topology()
                            .node_touched_and_depth(&ns, page_id.page_id)
                            .map(|(t, d)| (t.max(touched), d))
                            .unwrap_or((touched, 0));
                        candidates.push((eff_touched, std::cmp::Reverse(depth), page_id));
                    }
                    if scan_cursor.wrapped {
                        break;
                    }
                }
                candidates.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));
                let mut made_progress = false;
                for (_, _, page_id) in candidates {
                    if freed >= target_pages {
                        break;
                    }
                    if macro_enabled {
                        let mscope = super::macro_page::MacroScope {
                            parameter: page_id.parameter.clone(),
                            revision: page_id.revision.clone(),
                            schema: page_id.schema.clone(),
                            anchor_location: anchor_loc.clone(),
                        };
                        if self
                            .macro_directory()
                            .is_fine_or_checkpoint_protected(&mscope, &page_id, key)
                        {
                            skipped.insert(page_id);
                            continue;
                        }
                    }
                    let ns = crate::global_param::replicas::prefix_topology::PrefixNamespace::new(
                        page_id.parameter.clone(),
                        page_id.revision.clone(),
                        page_id.schema.clone(),
                    );
                    let Some(victims) = self.prefix_topology().collect_union_tail_victims_for_set(
                        &ns,
                        &[page_id.page_id],
                        &[page_id.page_id],
                        anchor_loc,
                        MAX_UNION_VICTIMS,
                    ) else {
                        continue;
                    };
                    let Ok(self_rows) = self.idle_slot_records_with_handles(&page_id, key, false) else {
                        skipped.insert(page_id);
                        continue;
                    };
                    if !self
                        .retire_union_descendants(&page_id, &victims, protected, &mut anchor_cache)
                        .await
                    {
                        skipped.insert(page_id);
                        continue;
                    }
                    let self_cand = ReclaimCandidate {
                        identity: page_id.clone(),
                        allocations: self_rows,
                    };
                    if self.evict_reclaim(&self_cand, key, false).await.is_ok() {
                        freed += 1;
                        made_progress = true;
                        break;
                    }
                    skipped.insert(page_id);
                }
                if !made_progress {
                    break;
                }
            }
        }
        freed
    }
    pub(crate) async fn acquire_reclaim_group<'a>(&'a self,location:&Location,self_needed:usize,wave_needed:usize)->Option<ReclaimInflightGuard<'a>> {
        let wave_target=wave_needed.max(self_needed);
        loop {
            let Ok(usage)=self.pool_usage(location) else {return None;};
            if usage.available>=self_needed {return None;}
            let wait_or_guard={
                let mut inflight=self.reclaim_inflight.lock();
                if let Some(entry)=inflight.get(location) {
                    // Raise the leader's target to the high-water mark of
                    // already-coalesced wave targets instead of summing
                    // overlapping wave estimates across concurrent followers.
                    let desired=wave_target.min(usage.capacity);
                    entry.target.fetch_max(desired,std::sync::atomic::Ordering::AcqRel);
                    // watch::Sender::subscribe is synchronous and observes
                    // both incremental progress ticks and terminal u64::MAX
                    // even if the leader advances before the follower polls.
                    Err(entry.progress.subscribe())
                } else {
                    let (progress,_)=tokio::sync::watch::channel(0u64);
                    let entry=Arc::new(ReclaimInflight {
                        progress,
                        target:std::sync::atomic::AtomicUsize::new(wave_target.min(usage.capacity))});
                    inflight.insert(location.clone(),entry.clone());
                    Ok(ReclaimInflightGuard {store:self,location:location.clone(),entry})
                }
            };
            match wait_or_guard {
                Ok(guard)=>return Some(guard),
                Err(mut rx)=>{
                    if *rx.borrow()==u64::MAX {continue;}
                    let _=rx.changed().await;
                }
            }
        }
    }

    async fn refresh_reclaim_index(&self,key:&ReplicaKey,locations:&[Location],state:&mut ReclaimIndex,trace:bool,started:Option<Instant>,lock_ms:f64,budget:Option<usize>)->Result<(usize,usize)> {
        let mut yield_ms=0.0;
        let interrupted=state.refreshing;state.refreshing=true;
        let layouts=self.layout_count.load(std::sync::atomic::Ordering::Acquire);
        let (overflow,mut dirty)={let mut pending=state.pending.lock();let reset=pending.reset;pending.reset=false;
            (reset,std::mem::take(&mut pending.slots))};
        let rebuild=!state.initialized || state.layouts!=layouts || overflow || interrupted;
        let inventories={
            let mut pools=self.replica_index.lock();
            let before = pools.len();
            let out = locations.iter().map(|location| {
                let pool=pools.entry(location.clone()).or_default();
                if !state.initialized {pool.changes.subscribe(&state.pending);}
                (pool.inventory.clone(),pool.changes.epoch())
            }).collect::<Vec<_>>();
            if pools.len() != before {
                self.replica_index_epoch.fetch_add(1, std::sync::atomic::Ordering::Release);
            }
            out
        };
        let frequency_epochs=locations.iter().cloned().zip(inventories.iter().map(|(_,epoch)|*epoch)).collect::<IndexMap<_,_>>();
        if rebuild {
            state.pending.lock().bound=locations.iter().try_fold(0usize,|bound,location|
                bound.checked_add(self.pool_usage(location)?.capacity)
                    .ok_or_else(||DataFlowError::Exhausted("reclaim inventory capacity overflow".into())))?;
            for (inventory,_) in &inventories {dirty.extend(inventory.lock().rows.keys().copied());}
            // Includes deleted slots and interrupted partially updated orders.
            dirty.extend(state.slot_order.keys().copied());
        }
        if frequency_epochs!=state.frequency_epochs {dirty.extend(state.slot_order.keys().copied());}
        let inventory_ms=started.map_or(0.0,|s|s.elapsed().as_secs_f64()*1000.0)-lock_ms;
        let dirty_count=dirty.len();let mut proofs=BackupProofs::default();
        // Background maintenance must not hold this index across a full dirty
        // inventory. Keep unprocessed IDs in the same notification set; a
        // foreground cursor drains it before using the derived ordering.
        let selected=if let Some(budget)=budget {
            // Dense set pop is O(1); restarting a sparse HashSet iterator
            // per slice would repeatedly walk the already-removed prefix.
            (0..budget.min(dirty.len())).map(|_|dirty.pop().unwrap()).collect::<Vec<_>>()
        } else {dirty.drain(..).collect::<Vec<_>>()};
        let processed=selected.len();
        // Batch-read slot locators per pool inventory (one lock per pool layer
        // instead of `selected.len() * layers` individual mutex acquisitions).
        let mut locators_by_layer:Vec<Vec<Option<(Arc<ReplicaKey>,IndexedPage)>>>=Vec::with_capacity(inventories.len());
        for (inventory,_) in &inventories {
            let guard=inventory.lock();
            let rows=selected.iter().map(|&slot|guard.single_locator(slot)).collect();
            locators_by_layer.push(rows);
        }
        let macro_enabled = self.macro_page_policy().enabled();
        let anchor_loc = locations
            .iter()
            .min()
            .cloned()
            .unwrap_or_else(|| key.location.clone());
        let macro_dir = macro_enabled.then(|| self.macro_directory());
        for (position,slot) in selected.into_iter().enumerate() {
            #[cfg(test)] {state.refreshed_pages+=1;}
            if let Some(previous)=state.slot_order.remove(&slot) {state.order.remove(&previous);}
            let mut anchor=None;let mut touched=None;let mut backed=true;let mut tier=0;let mut valid=true;let mut session_protected=false;
            let mut identity:Option<PageIdentity>=None;let mut generation=None;
            for (layer_idx,((_,epoch),location)) in inventories.iter().zip(locations).enumerate() {
                let Some((replica,locator))=locators_by_layer[layer_idx][position].take() else {valid=false;break;};
                let Some(handle)=locator.page.upgrade() else {valid=false;break;};
                let id=&handle.identity;
                let snapshot={
                    let page=handle.lock();
                    let protected=page.protection_count()!=0;
                    let has_other_replica=page.replicas.len()>1;
                    page.unleased_replica(&replica).filter(|entry|entry._scan_membership.owns(&locator))
                        .and_then(|entry|entry.allocation.as_deref().map(|allocation| {
                            let (touched, frequency) = entry._scan_membership.heat.effective(entry.touched, entry._scan_membership.frequency);
                            (allocation.slot_key(), touched, frequency, protected, has_other_replica)
                        }))
                };
                let Some((allocation,last_access,frequency,protected,has_other_replica))=snapshot else {valid=false;break;};
                session_protected |= protected;
                let allocation=allocation?;
                if allocation.slot()!=slot || &replica.location!=location
                    || generation.is_some_and(|g|g!=allocation.generation())
                    || identity.as_ref().is_some_and(|first|first.parameter!=id.parameter || first.revision!=id.revision
                        || first.schema!=id.schema || first.page_id!=id.page_id) {valid=false;break;}
                generation=Some(allocation.generation());identity.get_or_insert_with(||id.clone());
                touched=Some(touched.map_or(last_access,|t:Instant|t.max(last_access)));
                tier=tier.max(frequency.tier(*epoch));
                // One unbacked component makes the whole slot unbacked. Keep
                // validating every member, but stop redundant backup proofs.
                backed = backed && has_other_replica && self.complete_backup_from_handle(id,&replica,locations,&handle,&mut proofs);
                if replica.as_ref()==key {anchor=Some((id.clone(),allocation));}
            }
            // Non-protected slots are ordered strictly ahead of protected slots
            // (`session_protected == false < true`). Protected slots enter the
            // reclaim index ONLY when `backed == true`, and retirement still
            // pins complete local cold backup leases before retiring GPU slots.
            if valid && (!session_protected || backed) {
                if let Some((identity,allocation))=anchor {
                    let macro_protected = macro_dir.is_some_and(|dir| {
                        let mscope = super::macro_page::MacroScope {
                            parameter: identity.parameter.clone(),
                            revision: identity.revision.clone(),
                            schema: identity.schema.clone(),
                            anchor_location: anchor_loc.clone(),
                        };
                        dir.is_fine_or_checkpoint_protected(&mscope, &identity, key)
                    });
                    if !macro_protected {
                        let order=(session_protected,tier,!backed,touched.expect("complete slot"),identity,allocation);
                        state.order.insert(order.clone());state.slot_order.insert(slot,order);
                    }
                }
                }
            if budget.is_none() && position%RECLAIM_YIELD_STRIDE==RECLAIM_YIELD_STRIDE-1 {reclaim_yield(trace,&mut yield_ms).await;}
        }
        if !dirty.is_empty() {
            let mut pending=state.pending.lock();
            if !pending.reset {
                // Merge only notifications arriving during this slice into the
                // retained remainder, rather than reinserting the whole tail.
                dirty.extend(pending.slots.drain(..));
                if dirty.len()>pending.bound {pending.reset=true;}
                else {pending.slots=dirty;}
            }
        }
        state.frequency_epochs=frequency_epochs;state.layouts=layouts;state.initialized=true;state.refreshing=false;
        if let Some(started)=started {eprintln!("[detail.mm.reclaim_index] rebuild={rebuild} dirty={dirty_count} slots={processed} lock_ms={lock_ms:.3} inventory_ms={inventory_ms:.3} refresh_ms={:.3} yield_ms={yield_ms:.3}",started.elapsed().as_secs_f64()*1000.0-lock_ms-inventory_ms);}
        Ok((dirty_count,processed))
    }

    // Original backup-first full scan retained ONLY as the RC6 algorithm baseline.
    #[cfg(test)]
    async fn full_scan_candidates(&self,key:&ReplicaKey,members:&[Location],protected:&HashSet<LogicalPageKey>,backed_only:bool)->Vec<PageIdentity> {
        self.scan_candidates(key,members,protected,backed_only,false).await
    }
    #[cfg(test)]
    pub(super) async fn frequency_scan_candidates(&self,key:&ReplicaKey,members:&[Location],protected:&HashSet<LogicalPageKey>,backed_only:bool)->Vec<PageIdentity> {
        self.scan_candidates(key,members,protected,backed_only,true).await
    }
    #[cfg(test)]
    async fn scan_candidates(&self,key:&ReplicaKey,members:&[Location],protected:&HashSet<LogicalPageKey>,backed_only:bool,frequency_aware:bool)->Vec<PageIdentity> {
        let locations=if members.is_empty() {vec![key.location.clone()]} else {members.to_vec()};
        let mut slots=HashMap::<u32,Slot>::new();
        let mut proofs=BackupProofs::default();
        for shard in &self.pages {
            let handles=shard.lock().after(None,usize::MAX).into_iter().map(|(id,page)|(id.0,page)).collect::<Vec<_>>();
            for (identity,handle) in handles {
                if protected.contains(&identity.logical_key()) {continue;}
                let rows={
                    let page=handle.lock();
                    page.replicas.iter().filter(|(replica,_)|locations.contains(&replica.location))
                        .filter_map(|(replica,entry)|entry.allocation.as_deref().map(|allocation|
                            {
                                let (touched, frequency) = entry._scan_membership.heat.effective(entry.touched, entry._scan_membership.frequency);
                                (replica.clone(),allocation.slot,touched,if frequency_aware {frequency.tier(entry._scan_membership.changes.epoch())} else {0},
                                entry.phase()==ReplicaPhase::Ready && entry.readers()==0 && entry.publication_owner.is_none(), page.protection_count()!=0)
                            }))
                        .collect::<Vec<_>>()
                };
                for (replica,index,touched,tier,unleased,session_protected) in rows {
                    // The inventory already owns this canonical page handle.
                    // Recheck its locked state directly instead of repeating a
                    // shard lookup for every component. Eviction still performs
                    // its authoritative reader/generation/coverage checks.
                    let backed=self.complete_backup_from_handle(&identity,&replica,&locations,&handle,&mut proofs);
                    let idle = unleased && (!session_protected || backed);
                    let slot=slots.entry(index).or_insert_with(||Slot {identity:identity.clone(),anchor:None,
                        locations:HashSet::new(),touched,idle:true,backed:true,tier:0});
                    slot.idle &= idle && slot.locations.insert(replica.location.clone())
                        && slot.identity.parameter==identity.parameter && slot.identity.revision==identity.revision
                        && slot.identity.schema==identity.schema && slot.identity.page_id==identity.page_id;
                    slot.tier=slot.tier.max(tier);slot.backed &= backed;
                    slot.touched=slot.touched.max(touched);
                    if replica.as_ref()==key {slot.anchor=Some(identity.clone());}
                }
            }
            // No page/index locks survive the yield. Large inventories must not
            // monopolize a native executor while another task completes IO.
            omni_native_runtime::task::yield_once().await;
        }
        let mut candidates=slots.into_values().filter(|slot|slot.idle && slot.locations.len()==locations.len() && (!backed_only || slot.backed))
            .filter_map(|slot|slot.anchor.map(|identity|(slot.tier,!slot.backed,slot.touched,identity))).collect::<Vec<_>>();
        candidates.sort();
        candidates.into_iter().map(|(_,_,_,identity)|identity).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{global_param::local_transport::LocalTransport,Transport};
    fn key(pool:&str,layout:&str)->ReplicaKey {ReplicaKey {layout:layout.into(),location:Location {
        endpoint:"local".into(),epoch:1,pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}}}
    fn page(id:u64)->PageIdentity {PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:id}}

    #[test]
    fn notifications_skip_only_the_never_subscribed_registry() {
        let changes=Arc::new(ReclaimChanges::default());
        // Keeping the empty registry locked verifies that this path performs
        // no registry acquisition, including on another execution thread.
        let registry=changes.listeners.lock();let other=changes.clone();
        let (done,completed)=std::sync::mpsc::channel();
        let task=std::thread::spawn(move ||{other.notify(7);done.send(()).unwrap();});
        let progressed=completed.recv_timeout(std::time::Duration::from_secs(2));
        drop(registry);task.join().unwrap();progressed.unwrap();
        let pending=Arc::new(Mutex::new(PendingSlots {bound:8,..Default::default()}));
        changes.subscribe(&pending);changes.notify(7);
        assert_eq!(pending.lock().slots.iter().copied().collect::<Vec<_>>(),vec![7]);
        drop(pending);changes.notify(8);
        assert!(changes.listeners.lock().is_empty());
        assert!(changes.ever_subscribed.load(std::sync::atomic::Ordering::Acquire));
        let replacement=Arc::new(Mutex::new(PendingSlots {bound:8,..Default::default()}));
        changes.subscribe(&replacement);changes.notify(9);
        assert!(replacement.lock().slots.contains(&9));
    }

    #[test]
    fn reclaim_protection_is_parameter_scoped_and_covers_all_components() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());let store=ReplicaStore::new(transport.clone());
        let target=key("shared","full");transport.register_location(target.location.clone(),5,8).unwrap();
        let original=page(7);let mut component=original.clone();component.component="other-field".into();
        let mut parameter=original.clone();parameter.parameter="other-parameter".into();
        let mut revision=original.clone();revision.revision="other-revision".into();
        let mut schema=original.clone();schema.schema="other-schema".into();
        for id in [&original,&component,&parameter,&revision,&schema] {drop(store.initialize(id,&target,&[7;8]).await.unwrap());
        }
        let protected=HashSet::from([original.logical_key()]);
        let candidates=store.reclaim_candidates(&target,&[],&protected).await;
        assert_eq!(candidates.iter().cloned().collect::<HashSet<_>>(),HashSet::from([parameter,revision,schema]));
        for id in candidates {store.evict(&id,&target).await.unwrap();}
        assert_eq!(transport.pool_usage(&target.location).unwrap().available,3);
        assert!(store.acquire(&original,&target).is_ok());assert!(store.acquire(&component,&target).is_ok());
    });}

    #[test]
    fn aligned_reclaim_shares_backup_pin_and_failed_validation_releases_it() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());let store=ReplicaStore::new(transport.clone());let hot=(0..4).map(|rank|key(&format!("rank-{rank}"),"full")).collect::<Vec<_>>();
        let cold=key("cpu","full");let locations=hot.iter().map(|key|key.location.clone()).collect::<Vec<_>>();
        for key in hot.iter().chain(std::iter::once(&cold)) {transport.register_location(key.location.clone(),4,8).unwrap();}
        transport.bind_aligned_group(&locations).unwrap();
        let allocations=transport.allocate_aligned_group(&locations.iter().map(|location|(location.clone(),8,2)).collect::<Vec<_>>()).unwrap();
        let rows=hot.iter().zip(allocations).flat_map(|(key,allocations)|allocations.into_iter().enumerate()
            .map(move |(index,allocation)|(page(index as u64),key.clone(),allocation))).collect::<Vec<_>>();
        for (_,_,allocation) in &rows {assert!(matches!(transport.write_replica(allocation,&[7;8]),Completion::Complete));}
        drop(store.adopt_completed(&rows,||{}).await.unwrap());
        for index in 0..2 {drop(store.copy(&page(index),&hot[0],&cold).await.unwrap());}
        let identities=[page(0),page(1)];
        let retained=store.retain_reclaim_backups(&identities,&hot[0],&locations).unwrap();
        let counts=identities.iter().map(|id|store.snapshot(id).unwrap().into_iter().find(|entry|entry.key==cold).unwrap().readers).collect::<Vec<_>>();
        eprintln!("backup_pin_counts={counts:?} source_shards=4 pages=2");
        for id in &identities {assert!(matches!(store.evict(id,&cold).await,Err(DataFlowError::Busy(_))));}
        drop(retained);
        let mut stale=rows.iter().map(|(id,key,allocation)|((id.clone(),key.clone()),allocation.clone())).collect::<HashMap<_,_>>();
        stale.get_mut(&(page(1),hot[3].clone())).unwrap().generation+=1;
        assert!(store.retain_candidate_backups(stale.into_iter().map(|(k,a)|(k,(a,None))).collect(),&locations).is_err());
        for id in &identities {
            assert_eq!(store.snapshot(id).unwrap().into_iter().find(|entry|entry.key==cold).unwrap().readers,0);
            assert_eq!(store.acquire(id,&cold).unwrap().read().unwrap(),vec![7;8]);
        }
        assert_eq!(counts,vec![1,1],"each backup is retained once per logical page, not once per TP source");
    })}

    #[test]
    fn shared_backup_pins_still_require_coverage_of_every_target_shard() {omni_native_runtime::task::block_on(async {
        use crate::core::layout::{LayoutSpec,TensorSchema,DType,Codec};
        let transport=Arc::new(LocalTransport::default());let store=ReplicaStore::new(transport.clone());let spec=|heads:Vec<String>|LayoutSpec {version:2,sub_axes:vec![vec!["kv".into()]],slice_axes:vec![heads],
            tensor:TensorSchema {page_size:1,mid_shape:vec![],post_shape:vec![1],dtype:DType::U8,dummy_prefix_rows:0,sliding_window:None},codec:Codec::L1Block {}};
        let hot=(0..4).map(|rank|key(&format!("rank-{rank}"),&format!("head-{rank}"))).collect::<Vec<_>>();
        let locations=hot.iter().map(|key|key.location.clone()).collect::<Vec<_>>();
        for (rank,key) in hot.iter().enumerate() {
            store.register_component_layout(key.layout.clone(),"kv".into(),spec(vec![format!("h{rank}")])).unwrap();
            transport.register_location(key.location.clone(),1,1).unwrap();
        }
        transport.bind_aligned_group(&locations).unwrap();
        let allocations=transport.allocate_aligned_group(&locations.iter().map(|location|(location.clone(),1,1)).collect::<Vec<_>>()).unwrap();
        let rows=hot.iter().zip(allocations).map(|(key,mut allocations)|(page(0),key.clone(),allocations.remove(0))).collect::<Vec<_>>();
        for (_,_,allocation) in &rows {assert!(matches!(transport.write_replica(allocation,&[7]),Completion::Complete));}
        drop(store.adopt_completed(&rows,||{}).await.unwrap());
        let mut backups=Vec::new();
        for count in [3,4] {
            let cold=key(&format!("cold-{count}"),&format!("cover-{count}"));
            store.register_component_layout(cold.layout.clone(),"kv".into(),spec((0..count).map(|rank|format!("h{rank}")).collect())).unwrap();
            transport.register_location(cold.location.clone(),1,count).unwrap();
            let allocation=transport.allocate_replicas(&cold.location,count,1).unwrap().remove(0);
            assert!(matches!(transport.write_replica(&allocation,&vec![7;count]),Completion::Complete));
            drop(store.adopt_completed(&[(page(0),cold.clone(),allocation)],||{}).await.unwrap());
            backups.push(cold);
            let retained=store.retain_reclaim_backups(&[page(0)],&hot[0],&locations);
            if count==3 {assert!(matches!(retained,Err(DataFlowError::Busy(_))),"h3 has no backup");}
            else {
                let retained=retained.unwrap();
                for cold in &backups {assert_eq!(store.snapshot(&page(0)).unwrap().iter().find(|entry|&entry.key==cold).unwrap().readers,1);}
                drop(retained);
            }
            for cold in &backups {assert_eq!(store.snapshot(&page(0)).unwrap().iter().find(|entry|&entry.key==cold).unwrap().readers,0);}
        }
    })}

    #[test]
    fn busy_inventory_omits_derived_rows_and_release_reintroduces_candidates() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());let store=ReplicaStore::new(transport.clone());let hot=key("hot","full");
        transport.register_location(hot.location.clone(),4,8).unwrap();
        let mut readers=Vec::new();for id in 0..4 {readers.push(store.initialize(&page(id),&hot,&[1;8]).await.unwrap());}
        let protected=HashSet::new();
        let mut cursor=store.reclaim_cursor(&hot,&[],&protected,false).await.unwrap();
        assert!(cursor.next_batch(4).await.is_empty());
        {let state=cursor.state.lock().await;assert!(state.slot_order.is_empty());assert!(state.order.is_empty());}
        drop(cursor);drop(readers);
        let mut cursor=store.reclaim_cursor(&hot,&[],&protected,false).await.unwrap();
        assert_eq!(cursor.next_batch(4).await.len(),4);drop(cursor);
        let holder=store.protect_session_page("owner",&page(0)).unwrap();
        assert_eq!(store.reclaim_candidates(&hot,&[],&protected).await.len(),3);
        drop(holder);assert_eq!(store.reclaim_candidates(&hot,&[],&protected).await.len(),4);
    })}

    #[test]
    fn allocated_target_subscribes_before_content_exists_and_observes_final_reader() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());let store=ReplicaStore::new(transport.clone());
        let hot=key("hot","full");transport.register_location(hot.location.clone(),4,8).unwrap();
        let allocation=transport.allocate_replicas(&hot.location,8,1).unwrap().remove(0);
        store.track_reclaim_targets(std::iter::once(&hot));
        let index=store.reclaim_indexes.lock().values().next().unwrap().clone();
        {let state=index.lock().await;assert!(state.initialized);assert!(state.pending.lock().slots.is_empty());}
        assert!(matches!(transport.write_replica(&allocation,&[9;8]),crate::memory::Completion::Complete));
        let leases=store.adopt_completed(&[(page(0),hot.clone(),allocation)],||{}).await.unwrap();
        store.maintain_reclaim_indexes().await;
        assert!(index.lock().await.order.is_empty(),"producer's live reader forbids eviction");
        drop(leases);
        assert_eq!(index.lock().await.pending.lock().slots.len(),1,"late borrower changes the original slot");
        let protected=HashSet::new();
        assert_eq!(store.reclaim_candidates(&hot,&[],&protected).await,vec![page(0)]);
        assert_eq!(store.acquire(&page(0),&hot).unwrap().read().unwrap(),vec![9;8]);
    })}

    #[test]
    fn unpublished_target_churn_cannot_grow_indexes_beyond_physical_capacity() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());let store=ReplicaStore::new(transport.clone());
        let mut target=key("hot","initial");transport.register_location(target.location.clone(),2,8).unwrap();
        for i in 0..20 {
            target.layout=format!("layout-{i}");
            let allocations=transport.allocate_replicas(&target.location,8,1).unwrap();
            store.track_reclaim_targets(std::iter::once(&target));
            transport.free_group(&allocations).unwrap();
        }
        assert_eq!(store.reclaim_indexes.lock().len(),2);
        drop(store.initialize(&page(0),&target,&[3;8]).await.unwrap());
        assert_eq!(store.reclaim_candidates(&target,&[],&HashSet::new()).await,vec![page(0)],"uncached targets must retain full canonical behavior");
        store.evict(&page(0),&target).await.unwrap();
        assert_eq!(transport.pool_usage(&target.location).unwrap().available,2);
    })}

    #[test]
    fn claims_are_disjoint_and_unsubmitted_drop_restores_original_slots() {omni_native_runtime::task::block_on(async {
        for backed in [false,true] {
            let transport=Arc::new(LocalTransport::default());let store=ReplicaStore::new(transport.clone());
            let hot=key("hot","full");let cold=key("cold","full");
            for target in [&hot,&cold] {transport.register_location(target.location.clone(),4,8).unwrap();}
            for id in 0..4 {
                drop(store.initialize(&page(id),&hot,&[7;8]).await.unwrap());
                if backed {drop(store.copy(&page(id),&hot,&cold).await.unwrap());}
            }
            let protected=HashSet::new();
            let mut left=store.reclaim_cursor(&hot,&[],&protected,backed).await.unwrap();
            let mut right=store.reclaim_cursor(&hot,&[],&protected,backed).await.unwrap();
            let first=left.claim_next_batch(2,&[]).await;
            let second=right.claim_next_batch(2,&[]).await;
            assert!(first.claim.is_ok() && second.claim.is_ok());
            assert_eq!((first.candidates.len(),second.candidates.len()),(2,2));
            let identities=first.candidates.iter().chain(&second.candidates).map(|c|c.identity.clone()).collect::<HashSet<_>>();
            assert_eq!(identities.len(),4,"successful claims cannot share a physical incarnation");
            for identity in &identities {assert!(store.acquire(identity,&hot).is_err());}
            assert_eq!(store.pool_usage(&hot.location).unwrap().available,0);
            let restored=first.candidates.iter().map(|c|c.identity.clone()).collect::<Vec<_>>();
            // Merely creating the observer cannot launch native IO. Dropping
            // it before first poll must undo Removing and release backup pins.
            let unpolled=first.retire();drop(unpolled);
            for identity in &restored {
                assert_eq!(store.acquire(identity,&hot).unwrap().read().unwrap(),vec![7;8]);
                if backed {assert_eq!(store.snapshot(identity).unwrap().iter().find(|r|r.key==cold).unwrap().readers,0);}
            }
            let (retired,result)=second.retire().await;result.unwrap();assert_eq!(retired.len(),2);
            assert_eq!(store.pool_usage(&hot.location).unwrap().available,2);
            assert_eq!(store.reclaim_candidates(&hot,&[],&protected).await.len(),2);
        }
    })}

    #[test]
    fn old_cursor_cannot_select_a_reused_slot_incarnation() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());let store=ReplicaStore::new(transport.clone());
        let hot=key("hot","full");transport.register_location(hot.location.clone(),1,8).unwrap();
        drop(store.initialize(&page(0),&hot,&[1;8]).await.unwrap());
        let protected=HashSet::new();let mut old=store.reclaim_cursor(&hot,&[],&protected,false).await.unwrap();
        store.evict(&page(0),&hot).await.unwrap();
        drop(store.initialize(&page(0),&hot,&[2;8]).await.unwrap());
        assert!(old.next_batch(1).await.is_empty(),"stale ordering must not select a replacement generation");
        assert_eq!(store.reclaim_candidates(&hot,&[],&protected).await,vec![page(0)]);
        assert_eq!(store.acquire(&page(0),&hot).unwrap().read().unwrap(),vec![2;8]);
    })}

    #[test]
    fn maintenance_slices_preserve_dirty_tail_and_new_reader_changes() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());let store=ReplicaStore::new(transport.clone());
        let hot=key("hot","full");let count=600;
        transport.register_location(hot.location.clone(),count,8).unwrap();
        for id in 0..count {drop(store.initialize(&page(id as u64),&hot,&[1;8]).await.unwrap());}
        store.track_reclaim_targets(std::iter::once(&hot));
        let index=store.reclaim_indexes.lock().values().next().unwrap().clone();
        use std::{future::Future,task::{Context,Poll,Waker}};
        let mut maintenance=std::pin::pin!(store.maintain_reclaim_indexes());
        let mut context=Context::from_waker(Waker::noop());
        assert!(matches!(maintenance.as_mut().poll(&mut context),Poll::Pending));
        // The first slice yields with the mutex released, so a foreground
        // reader can enter before this background visit has finished.
        let selected={let state=index.try_lock().expect("no index lock across yield");
            assert_eq!(state.refreshed_pages,RECLAIM_MAINTENANCE_SLICE);
            assert_eq!(state.pending.lock().slots.len(),count-state.refreshed_pages);
            state.order.first().unwrap().4.clone()
        };
        let held=store.acquire(&selected,&hot).unwrap();
        maintenance.await;
        assert_eq!(index.lock().await.refreshed_pages,count,"one visit remains bounded by its original dirty footprint");
        let candidates=store.reclaim_candidates(&hot,&[],&HashSet::new()).await;
        assert_eq!(candidates.len(),count-1);assert!(!candidates.contains(&selected));
        assert!(index.lock().await.pending.lock().slots.is_empty());
        assert_eq!(held.read().unwrap(),vec![1;8]);drop(held);
        assert_eq!(store.reclaim_candidates(&hot,&[],&HashSet::new()).await.len(),count);
        assert_eq!(store.pool_usage(&hot.location).unwrap().available,0,"maintenance only updates derived ordering");
    })}

    #[test]
    fn maintenance_tracks_idle_candidates_without_freeing_or_overriding_readers() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());let store=ReplicaStore::new(transport.clone());
        let hot=key("hot","full");transport.register_location(hot.location.clone(),4,8).unwrap();
        let readers=(0..4).map(|id|page(id)).collect::<Vec<_>>();
        let mut leases=Vec::new();
        for id in &readers {leases.push(store.initialize(id,&hot,&[1;8]).await.unwrap());}
        store.track_reclaim_targets(std::iter::once(&hot));
        assert_eq!(store.reclaim_indexes.lock().len(),1);
        store.maintain_reclaim_indexes().await;
        let index=store.reclaim_indexes.lock().values().next().unwrap().clone();
        assert!(index.lock().await.order.is_empty());drop(leases);
        store.maintain_reclaim_indexes().await;
        assert_eq!(index.lock().await.order.len(),4);
        assert_eq!(store.pool_usage(&hot.location).unwrap().available,0);
        // Maintenance never waits behind an active cursor, nor makes its
        // previously selected exact incarnation safe to evict after a new pin.
        let guard=index.lock().await;store.maintain_reclaim_indexes().await;drop(guard);
        let protected=HashSet::new();let mut cursor=store.reclaim_cursor(&hot,&[],&protected,false).await.unwrap();
        let candidate=cursor.next_batch(1).await.remove(0);
        let reader=store.acquire(&candidate.identity,&hot).unwrap();
        assert!(store.evict_reclaim(&candidate,&hot,false).await.is_err());
        store.maintain_reclaim_indexes().await;assert_eq!(index.lock().await.order.len(),3);
        drop(reader);store.maintain_reclaim_indexes().await;assert_eq!(index.lock().await.order.len(),4);
        assert_eq!(store.pool_usage(&hot.location).unwrap().available,0);
    })}

    #[test]
    fn warm_inventory_tracks_backup_only_changes_references_and_protection() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());let store=ReplicaStore::new(transport.clone());
        let hot=key("hot","full");let cold=key("cold","full");
        for k in [&hot,&cold] {transport.register_location(k.location.clone(),4,8).unwrap();}
        for id in 0..4 {drop(store.initialize(&page(id),&hot,&[1;8]).await.unwrap());}
        let protected=HashSet::new();
        let compare=||async {
            let actual=store.reclaim_candidates(&hot,&[],&protected).await;
            assert_eq!(actual,store.frequency_scan_candidates(&hot,&[],&protected,false).await);
            actual
        };
        assert_eq!(compare().await,vec![page(0),page(1),page(2),page(3)]);
        let initial=store.reclaim_cursor(&hot,&[],&protected,false).await.unwrap().state.lock().await.refreshed_pages;
        // Repeated snapshots and unrelated record growth do not rescan rows.
        for id in 1000..2000 {drop(store.page(&page(id),true).unwrap());}
        compare().await;
        assert_eq!(store.reclaim_cursor(&hot,&[],&protected,false).await.unwrap().state.lock().await.refreshed_pages,initial);
        drop(store.copy(&page(3),&hot,&cold).await.unwrap());
        assert_eq!(compare().await[0],page(3),"new backup must invalidate existing hot index");
        store.evict(&page(3),&cold).await.unwrap();
        assert_eq!(compare().await[0],page(0),"backup-only removal must invalidate hot index");
        let reader=store.acquire(&page(0),&hot).unwrap();assert!(!compare().await.contains(&page(0)));
        drop(reader);assert_eq!(compare().await.last(),Some(&page(0)));
        let hold=store.protect_session_page("holder",&page(1)).unwrap();assert!(!compare().await.contains(&page(1)));
        drop(hold);assert!(compare().await.contains(&page(1)));
        let handle=store.page(&page(2),false).unwrap();
        handle.lock().replicas.get_mut(&hot).unwrap().set_phase(ReplicaPhase::Quarantined);
        assert!(!compare().await.contains(&page(2)));
        handle.lock().replicas.get_mut(&hot).unwrap().set_phase(ReplicaPhase::Ready);
        assert!(compare().await.contains(&page(2)));
        store.evict(&page(2),&hot).await.unwrap();assert!(!compare().await.contains(&page(2)));
        drop(store.initialize(&page(2),&hot,&[2;8]).await.unwrap());assert!(compare().await.contains(&page(2)));
        let before=store.reclaim_cursor(&hot,&[],&protected,false).await.unwrap().state.lock().await.refreshed_pages;
        let reader=store.acquire(&page(2),&hot).unwrap();drop(reader);compare().await;
        assert_eq!(store.reclaim_cursor(&hot,&[],&protected,false).await.unwrap().state.lock().await.refreshed_pages,before+1);
    })}

    #[test]
    fn ordered_cursor_bounds_skips_and_rebuilds_after_cancelled_attempt() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());let store=ReplicaStore::new(transport.clone());let hot=key("hot","full");
        transport.register_location(hot.location.clone(),300,8).unwrap();
        for id in 0..300 {drop(store.initialize(&page(id),&hot,&[1;8]).await.unwrap());}
        let protected=(0..200).map(|id|page(id).logical_key()).collect::<HashSet<_>>();
        let mut cursor=store.reclaim_cursor(&hot,&[],&protected,false).await.unwrap();
        assert!(cursor.next_batch(1).await.is_empty());assert_eq!(cursor.examined(),128);assert!(!cursor.finished());
        assert_eq!(cursor.next_batch(1).await.into_iter().map(|candidate|candidate.identity).collect::<Vec<_>>(),vec![page(200)]);assert_eq!(cursor.examined(),201);
        let late_reader=store.acquire(&page(201),&hot).unwrap();
        let candidates=cursor.next_batch(1).await;assert_eq!(candidates[0].identity,page(202));
        let raced_reader=store.acquire(&page(202),&hot).unwrap();
        assert!(store.evict_reclaim(&candidates[0],&hot,false).await.is_err());
        drop(raced_reader);
        drop(cursor); // A cancelled observer releases only the derived-view lock.
        assert!(!store.reclaim_candidates(&hot,&[],&protected).await.contains(&page(201)));
        drop(late_reader);
        assert!(store.reclaim_candidates(&hot,&[],&protected).await.contains(&page(201)));
    })}

    #[test]
    fn retirement_width_uses_physical_row_bound_and_rechecks_live_readers() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());let store=ReplicaStore::new(transport.clone());
        let bound=crate::global_param::replicas::MAX_EVICTION_ROWS;
        let total=bound+44;
        let hot=key("hot","full");transport.register_location(hot.location.clone(),total,8).unwrap();
        for id in 0..total as u64 {drop(store.initialize(&page(id),&hot,&[1;8]).await.unwrap());}
        let protected=HashSet::new();let mut cursor=store.reclaim_cursor(&hot,&[],&protected,false).await.unwrap();
        let batch=cursor.next_batch(usize::MAX).await;assert_eq!(batch.len(),bound);
        let reader=store.acquire(&page((bound-1) as u64),&hot).unwrap();
        assert!(store.evict_reclaim_batch(&batch,&hot,&[],false).await.is_err());
        assert_eq!(store.pool_usage(&hot.location).unwrap().available,0);
        drop(reader);store.evict_reclaim_batch(&batch,&hot,&[],false).await.unwrap();
        assert_eq!(store.pool_usage(&hot.location).unwrap().available,bound);
        assert_eq!(cursor.next_batch(bound).await.len(),44);
    })}

    #[test]
    fn registered_group_order_and_pool_retirement_bound_cache_lifetime() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());let store=ReplicaStore::new(transport.clone());
        let hot=[key("a","full"),key("b","full")];
        for k in &hot {transport.register_location(k.location.clone(),1,8).unwrap();}
        let members=hot.iter().map(|k|k.location.clone()).collect::<Vec<_>>();transport.bind_aligned_group(&members).unwrap();
        let allocations=transport.allocate_aligned_group(&members.iter().map(|location|(location.clone(),8,1)).collect::<Vec<_>>()).unwrap();
        let rows=(0..2).map(|i|(PageIdentity {component:format!("field{i}").into(),..page(0)},hot[i].clone(),allocations[i][0].clone())).collect::<Vec<_>>();
        for (_,_,allocation) in &rows {assert!(matches!(transport.write_replica(allocation,&[1;8]),crate::memory::Completion::Complete));}
        drop(store.adopt_completed(&rows,||{}).await.unwrap());
        let protected=HashSet::new();
        let expected=store.reclaim_candidates(&hot[0],&members,&protected).await;
        let mut reversed=members.clone();reversed.reverse();
        assert_eq!(expected,store.reclaim_candidates(&hot[0],&reversed,&protected).await);
        assert_eq!(store.reclaim_indexes.lock().len(),1);
        assert!(store.reclaim_cursor(&hot[0],&members[..1],&protected,false).await.is_err());
        let mut absent=hot[0].clone();absent.layout="not-registered".into();
        assert!(store.reclaim_candidates(&absent,&members,&protected).await.is_empty());
        assert_eq!(store.reclaim_indexes.lock().len(),1);
        store.retire_pool_replicas(&members).await.unwrap();
        assert!(store.reclaim_indexes.lock().is_empty());
        assert!(members.iter().all(|location|!store.replica_index.lock().contains_key(location)));
    })}

    #[test]
    #[ignore = "manual candidate notification fanout benchmark; no timing gate"]
    fn candidate_mutation_fanout_benchmark() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());let store=ReplicaStore::new(transport.clone());
        let keys=(0..4).map(|i|key("hot",&format!("layout{i}"))).collect::<Vec<_>>();
        transport.register_location(keys[0].location.clone(),4,8).unwrap();
        drop(store.initialize(&page(0),&keys[0],&[1;8]).await.unwrap());
        for key in &keys[1..] {
            let allocation=transport.allocate_replicas(&key.location,8,1).unwrap().remove(0);
            assert!(matches!(transport.write_replica(&allocation,&[1;8]),crate::memory::Completion::Complete));
            drop(store.adopt_completed(&[(page(0),key.clone(),allocation)],||{}).await.unwrap());
        }
        let mut samples=Vec::new();
        for subscribers in 0..=4 {
            if subscribers>0 {store.reclaim_candidates(&keys[subscribers-1],&[],&HashSet::new()).await;}
            let mut times=Vec::new();
            for _ in 0..5 {
                let started=Instant::now();
                for _ in 0..10_000 {drop(store.acquire(&page(0),&keys[0]).unwrap());}
                times.push(started.elapsed().as_secs_f64()*1000.0);
            }
            samples.push((subscribers,times));
        }
        eprintln!("RECLAIM_MUTATION_FANOUT pairs=10000 replicas_per_page=4 samples_ms={samples:?}");
    })}

    #[derive(Default)]
    struct GatedWithdrawal {
        gate:Mutex<Option<tokio::sync::oneshot::Receiver<Result<()>>>>,
        entered:tokio::sync::Notify,
        restore:Mutex<Option<tokio::sync::oneshot::Receiver<Result<()>>>>,
        restoring:tokio::sync::Notify}
    #[async_trait::async_trait]
    impl ReplicaMetadata for GatedWithdrawal {
        async fn publish(&self,_:&PageIdentity,_:&ReplicaKey,_:&Allocation)->Result<()> {Ok(())}
        async fn publish_batch(&self,_:&[(PageIdentity,ReplicaKey,Allocation)])->Result<()> {Ok(())}
        async fn publish_requests(&self,requests:&[crate::global_param::metadata::Publication])->Result<Vec<Result<()>>> {
            let gate=self.restore.lock().take();
            if let Some(gate)=gate {
                self.restoring.notify_one();
                return Ok(vec![gate.await.unwrap()]);
            }
            Ok(requests.iter().map(|_|Ok(())).collect())
        }
        async fn withdraw(&self,_:&PageIdentity,_:&ReplicaKey,_:&Allocation)->Result<()> {
            let gate=self.gate.lock().take();
            match gate {Some(gate)=>{self.entered.notify_one();gate.await.unwrap()},None=>Ok(())}
        }
    }

    #[test]
    fn backed_reclaim_pins_backup_across_withdrawal_and_releases_on_failure() {omni_native_runtime::task::block_on(async {
        use std::future::Future;
        for fail in [false,true] {
            let transport=Arc::new(LocalTransport::default());let metadata=Arc::new(GatedWithdrawal::default());
            let store=ReplicaStore::with_metadata(transport.clone(),Some(metadata.clone()));
            let hot=key("hot","full");let cold=key("cold","full");
            for k in [&hot,&cold] {transport.register_location(k.location.clone(),1,8).unwrap();}
            drop(store.initialize(&page(0),&hot,&[1;8]).await.unwrap());
            drop(store.copy(&page(0),&hot,&cold).await.unwrap());
            let (done,wait)=tokio::sync::oneshot::channel();*metadata.gate.lock()=Some(wait);
            let protected=HashSet::new();
            let mut cursor=store.reclaim_cursor(&hot,&[],&protected,true).await.unwrap();
            let selected=cursor.next_batch(1).await;
            let identity=page(0);let mut eviction=Box::pin(store.evict_reclaim(&selected[0],&hot,true));
            assert!(eviction.as_mut().poll(&mut std::task::Context::from_waker(std::task::Waker::noop())).is_pending());
            metadata.entered.notified().await;
            let mut concurrent=store.reclaim_cursor(&hot,&[],&protected,true).await.unwrap();
            assert!(concurrent.next_batch(1).await.is_empty(),"IO does not hold inventory lock; Removing source cannot be selected again");
            assert!(store.evict(&identity,&cold).await.is_err(),"backup cannot be concurrently retired");
            assert!(store.acquire(&identity,&hot).is_err(),"late reader cannot enter Removing source");
            assert_eq!(transport.pool_usage(&hot.location).unwrap().available,0);
            done.send(if fail {Err(DataFlowError::Metadata("injected withdrawal failure".into()))} else {Ok(())}).unwrap();
            assert_eq!(eviction.await.is_err(),fail);
            assert_eq!(store.snapshot(&identity).unwrap().iter().find(|r|r.key==cold).unwrap().readers,0);
            assert_eq!(transport.pool_usage(&hot.location).unwrap().available,usize::from(!fail));
            assert_eq!(store.acquire(&identity,&cold).unwrap().read().unwrap(),vec![1;8]);
        }
    })}

    #[test]
    fn dropped_retirement_observer_drains_withdrawal_and_restore_with_backup_pins() {omni_native_runtime::task::block_on(async {
        use std::future::Future;
        // Success, refused withdrawal, safe physical Busy + restoration, and
        // safe physical Busy + failed restoration all have terminal owners.
        for mode in 0..4 {
            let transport=Arc::new(LocalTransport::default());let metadata=Arc::new(GatedWithdrawal::default());
            let store=ReplicaStore::with_metadata(transport.clone(),Some(metadata.clone()));
            let hot=key("hot","full");let cold=key("cold","full");let identity=page(0);
            for k in [&hot,&cold] {transport.register_location(k.location.clone(),1,8).unwrap();}
            drop(store.initialize(&identity,&hot,&[1;8]).await.unwrap());
            drop(store.copy(&identity,&hot,&cold).await.unwrap());
            let allocation=store.acquire(&identity,&hot).unwrap().allocation().clone();
            let retained=if mode>=2 {Some(transport.retain_allocations(&[allocation.clone()],&[0]).unwrap())} else {None};
            let (done,wait)=tokio::sync::oneshot::channel();*metadata.gate.lock()=Some(wait);
            let protected=HashSet::new();
            let selected=store.reclaim_cursor(&hot,&[],&protected,true).await.unwrap().next_batch(1).await;
            let mut eviction=Box::pin(store.evict_reclaim(&selected[0],&hot,true));
            assert!(eviction.as_mut().poll(&mut std::task::Context::from_waker(std::task::Waker::noop())).is_pending());
            metadata.entered.notified().await;
            if mode>=2 {
                let (restored,wait)=tokio::sync::oneshot::channel();*metadata.restore.lock()=Some(wait);
                done.send(Ok(())).unwrap();metadata.restoring.notified().await;
                drop(eviction);
                assert!(store.evict(&identity,&cold).await.is_err(),"owned restoration must retain the backup pin");
                assert!(store.acquire(&identity,&hot).is_err());
                restored.send(if mode==3 {Err(DataFlowError::Metadata("injected restore failure".into()))} else {Ok(())}).unwrap();
            } else {
                drop(eviction);
                assert!(store.evict(&identity,&cold).await.is_err(),"owned withdrawal must retain the backup pin");
                assert!(store.acquire(&identity,&hot).is_err());
                done.send(if mode==1 {Err(DataFlowError::Metadata("injected withdrawal failure".into()))} else {Ok(())}).unwrap();
            }
            let events=transport.capacity_events().unwrap();
            loop {
                let observed=events.observe();let rows=store.snapshot(&identity).unwrap();
                if rows.iter().find(|r|r.key==cold).unwrap().readers==0
                    && rows.iter().all(|r|r.phase!=ReplicaPhase::Removing) {break;}
                events.wait_changed_async(observed).await;
            }
            assert_eq!(transport.pool_usage(&hot.location).unwrap().available,usize::from(mode==0));
            if mode==1 || mode==2 {assert_eq!(store.acquire(&identity,&hot).unwrap().allocation(),&allocation);}
            if mode==3 {assert_eq!(store.snapshot(&identity).unwrap().into_iter().find(|r|r.key==hot).unwrap().phase,ReplicaPhase::Quarantined);}
            assert_eq!(store.acquire(&identity,&cold).unwrap().read().unwrap(),vec![1;8]);
            drop(retained);
        }
    })}

    #[test]
    fn cursor_generation_cannot_evict_replacement_under_either_policy() {omni_native_runtime::task::block_on(async {
        for backed_only in [false,true] {
            let transport=Arc::new(LocalTransport::default());let store=ReplicaStore::new(transport.clone());
            let hot=key("hot","full");let cold=key("cold","full");
            for k in [&hot,&cold] {transport.register_location(k.location.clone(),2,8).unwrap();}
            drop(store.initialize(&page(0),&hot,&[1;8]).await.unwrap());drop(store.copy(&page(0),&hot,&cold).await.unwrap());
            let protected=HashSet::new();
            let candidates=store.reclaim_cursor(&hot,&[],&protected,backed_only).await.unwrap().next_batch(1).await;
            store.evict(&page(0),&hot).await.unwrap();drop(store.copy(&page(0),&cold,&hot).await.unwrap());
            assert!(store.evict_reclaim_batch(&candidates,&hot,&[],backed_only).await.is_err());
            assert!(store.evict_reclaim(&candidates[0],&hot,backed_only).await.is_err());
            assert_eq!(store.acquire(&page(0),&hot).unwrap().read().unwrap(),vec![1;8]);
        }
    })}

    #[test]
    fn repeated_cold_refresh_cancellation_keeps_one_subscription() {omni_native_runtime::task::block_on(async {
        use std::future::Future;
        let transport=Arc::new(LocalTransport::default());let store=ReplicaStore::new(transport.clone());let hot=key("hot","full");
        transport.register_location(hot.location.clone(),300,8).unwrap();
        for id in 0..300 {drop(store.initialize(&page(id),&hot,&[1;8]).await.unwrap());}
        let protected=HashSet::new();
        for _ in 0..8 {
            let mut refresh=Box::pin(store.reclaim_cursor(&hot,&[],&protected,false));
            assert!(refresh.as_mut().poll(&mut std::task::Context::from_waker(std::task::Waker::noop())).is_pending());
            drop(refresh);
            assert_eq!(store.replica_index.lock()[&hot.location].changes.listeners.lock().len(),1);
        }
        assert_eq!(store.reclaim_candidates(&hot,&[],&protected).await,store.frequency_scan_candidates(&hot,&[],&protected,false).await);
        assert_eq!(store.replica_index.lock()[&hot.location].changes.listeners.lock().len(),1);
    })}

    #[test]
    fn cancelled_incremental_refresh_cannot_publish_a_partial_order() {omni_native_runtime::task::block_on(async {
        use std::future::Future;
        let transport=Arc::new(LocalTransport::default());let store=ReplicaStore::new(transport.clone());let hot=key("hot","full");
        transport.register_location(hot.location.clone(),300,8).unwrap();
        for id in 0..300 {drop(store.initialize(&page(id),&hot,&[1;8]).await.unwrap());}
        let protected=HashSet::new();store.reclaim_candidates(&hot,&[],&protected).await;
        let mut previous=store.reclaim_cursor(&hot,&[],&protected,false).await.unwrap();
        for id in (0..300).rev() {drop(store.acquire(&page(id),&hot).unwrap());}
        let mut refresh=Box::pin(store.reclaim_cursor(&hot,&[],&protected,false));
        assert!(refresh.as_mut().poll(&mut std::task::Context::from_waker(std::task::Waker::noop())).is_pending());
        drop(refresh);
        assert!(previous.next_batch(128).await.is_empty(),"old cursor must not read an interrupted rebuild");
        assert!(previous.finished());
        assert_eq!(store.reclaim_candidates(&hot,&[],&protected).await,
            store.frequency_scan_candidates(&hot,&[],&protected,false).await);
    })}

    #[test]
    fn cancelled_refresh_after_last_rows_removed_clears_ghost_order() {omni_native_runtime::task::block_on(async {
        use std::future::Future;
        let transport=Arc::new(LocalTransport::default());
        let store=ReplicaStore::new(transport.clone());let hot=key("hot","full");
        transport.register_location(hot.location.clone(),128,8).unwrap();
        for id in 0..128 {drop(store.initialize(&page(id),&hot,&[1;8]).await.unwrap());}
        let protected=HashSet::new();
        let previous=store.reclaim_cursor(&hot,&[],&protected,false).await.unwrap();
        let index=previous.state.clone();drop(previous);
        for id in 0..128 {store.evict(&page(id),&hot).await.unwrap();}
        // Exactly 128 dirty slots: the first cooperative yield follows
        // their removal. An interrupted refresh still forbids cursor use.
        let mut refresh=Box::pin(store.reclaim_cursor(&hot,&[],&protected,false));
        assert!(refresh.as_mut().poll(&mut std::task::Context::from_waker(std::task::Waker::noop())).is_pending());
        drop(refresh);
        {
            let state=index.lock().await;
            assert!(state.refreshing);
            assert!(state.order.is_empty(),"each removed slot clears its ordering in the same update");
        }
        let mut recovered=store.reclaim_cursor(&hot,&[],&protected,false).await.unwrap();
        assert!(recovered.next_batch(128).await.is_empty());assert!(recovered.finished());
        let state=index.lock().await;
        assert!(state.slot_order.is_empty());assert!(state.order.is_empty());
        assert!(state.order.is_empty());assert!(state.slot_order.is_empty());
    })}

    #[test]
    fn pending_slots_do_not_retain_empty_content_or_physical_allocations() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());let store=ReplicaStore::new(transport.clone());let hot=key("hot","full");
        transport.register_location(hot.location.clone(),1,8).unwrap();
        drop(store.initialize(&page(0),&hot,&[1;8]).await.unwrap());
        let protected=HashSet::new();store.reclaim_candidates(&hot,&[],&protected).await;
        store.evict(&page(0),&hot).await.unwrap();
        assert_eq!(transport.pool_usage(&hot.location).unwrap().available,1,"notification must not retain a physical allocation");
        assert_eq!(store.collect_empty(),1,"slot notifications do not retain empty content records");
        assert!(store.reclaim_candidates(&hot,&[],&protected).await.is_empty());
        assert_eq!(store.collect_empty(),0,"refresh uses the physical slot inventory, not old content handles");
        drop(store.initialize(&page(0),&hot,&[2;8]).await.unwrap());
        assert_eq!(store.reclaim_candidates(&hot,&[],&protected).await,vec![page(0)]);
        assert_eq!(store.acquire(&page(0),&hot).unwrap().read().unwrap(),vec![2;8]);
    })}

    #[test]
    fn dirty_slot_notifications_remain_bounded_across_content_churn() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());let store=ReplicaStore::new(transport.clone());let hot=key("hot","full");
        transport.register_location(hot.location.clone(),2,8).unwrap();
        drop(store.initialize(&page(0),&hot,&[1;8]).await.unwrap());
        store.reclaim_candidates(&hot,&[],&HashSet::new()).await;
        for id in 1..20 {
            store.evict(&page(id-1),&hot).await.unwrap();
            drop(store.initialize(&page(id),&hot,&[1;8]).await.unwrap());
        }
        let index=store.reclaim_indexes.lock().values().next().unwrap().clone();
        {let state=index.lock().await;let pending=state.pending.lock();assert!(!pending.reset);assert!(pending.slots.len()<=2);}
        assert_eq!(store.reclaim_candidates(&hot,&[],&HashSet::new()).await,vec![page(19)]);
        {let state=index.lock().await;assert_eq!(state.slot_order.len(),1);assert_eq!(state.order.len(),1);assert!(!state.pending.lock().reset);}
    })}

    #[test]
    fn backed_reclaim_rejects_replaced_target_allocation() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());let store=ReplicaStore::new(transport.clone());
        let hot=key("hot","full");let cold=key("cold","full");
        for k in [&hot,&cold] {transport.register_location(k.location.clone(),2,8).unwrap();}
        drop(store.initialize(&page(0),&hot,&[1;8]).await.unwrap());drop(store.copy(&page(0),&hot,&cold).await.unwrap());
        let held=store.retain_reclaim_backups(&[page(0)],&hot,&[]).unwrap();
        store.evict(&page(0),&hot).await.unwrap();
        drop(store.copy(&page(0),&cold,&hot).await.unwrap());
        assert!(store.retire_replica_checked(&page(0),&hot,Some(&held)).await.is_err());
        assert_eq!(store.acquire(&page(0),&hot).unwrap().read().unwrap(),vec![1;8]);
        drop(held);assert_eq!(store.snapshot(&page(0)).unwrap().iter().find(|r|r.key==cold).unwrap().readers,0);
    })}

    #[test]
    fn backed_reclaim_rejects_lost_backup_after_inventory() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());let store=ReplicaStore::new(transport.clone());
        let hot=key("hot","full");let cold=key("cold","full");
        for k in [&hot,&cold] {transport.register_location(k.location.clone(),1,8).unwrap();}
        drop(store.initialize(&page(0),&hot,&[1;8]).await.unwrap());drop(store.copy(&page(0),&hot,&cold).await.unwrap());
        assert_eq!(store.reclaim_candidates_with_policy(&hot,&[],&HashSet::new(),true).await,vec![page(0)]);
        store.evict(&page(0),&cold).await.unwrap();
        assert!(store.evict_current_reclaim(&page(0),&hot,true).await.is_err());
        assert_eq!(store.acquire(&page(0),&hot).unwrap().read().unwrap(),vec![1;8]);
    })}

    #[test]
    fn pool_locator_covers_all_layouts_and_ignores_retired_membership_drop() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());let store=ReplicaStore::new(transport.clone());
        let hot=key("shared","full");let alternate=key("shared","alternate");let cold=key("cold","full");
        for k in [&hot,&cold] {transport.register_location(k.location.clone(),4,8).unwrap();}
        drop(store.initialize(&page(0),&hot,&[1;8]).await.unwrap());
        drop(store.initialize(&page(1),&alternate,&[2;8]).await.unwrap());
        drop(store.copy(&page(0),&hot,&cold).await.unwrap());
        for target in [&hot,&alternate] {for backed_only in [false,true] {
            assert_eq!(store.reclaim_candidates_with_policy(target,&[],&HashSet::new(),backed_only).await,
                store.frequency_scan_candidates(target,&[],&HashSet::new(),backed_only).await);
        }}
        let handle=store.page(&page(0),false).unwrap();
        let retired=handle.lock().replicas.remove(&hot).unwrap();
        drop(store.copy(&page(0),&cold,&hot).await.unwrap());
        let allocation=retired.allocation.clone().unwrap();drop(retired);
        transport.free_replica(&allocation).unwrap();
        assert_eq!(store.reclaim_candidates(&hot,&[],&HashSet::new()).await,vec![page(0)]);
        assert_eq!(store.acquire(&page(0),&hot).unwrap().read().unwrap(),vec![1;8]);
    })}

    #[test]
    #[ignore = "manual sharded/canonical inventory benchmark; CPU only"]
    fn sharded_backup_inventory_scan_benchmark() {omni_native_runtime::task::block_on(async {
        use crate::core::layout::{LayoutSpec,TensorSchema,DType,Codec};
        let transport=Arc::new(LocalTransport::default());
        let store=Arc::new(ReplicaStore::new(transport.clone()));
        let components=8usize;let capacity=256usize;
        let hot=(0..components).map(|i|key(&format!("hot-{i}"),"sharded")).collect::<Vec<_>>();
        let cold=(0..components).map(|i|key(&format!("cold-{i}"),"canonical")).collect::<Vec<_>>();
        let identity=|id,index|PageIdentity {component:format!("field{index}").into(),..page(id)};
        for index in 0..components {
            for (name,heads) in [("sharded",vec!["h0".into()]),("canonical",vec!["h0".into(),"h1".into()])] {
                let spec=LayoutSpec {version:2,sub_axes:vec![vec!["kv".into()]],slice_axes:vec![heads],
                    tensor:TensorSchema {page_size:32,mid_shape:vec![],post_shape:vec![1],dtype:DType::U8,dummy_prefix_rows:0,sliding_window:None},codec:Codec::L1Block {}};
                store.register_component_layout(name.into(),format!("field{index}"),spec).unwrap();
            }
            transport.register_location(hot[index].location.clone(),capacity,32).unwrap();
            transport.register_location(cold[index].location.clone(),capacity,64).unwrap();
        }
        let members=hot.iter().map(|key|key.location.clone()).collect::<Vec<_>>();
        transport.bind_aligned_group(&members).unwrap();
        let allocations=transport.allocate_aligned_group(&members.iter().map(|loc|(loc.clone(),32,capacity)).collect::<Vec<_>>()).unwrap();
        let mut rows=Vec::new();
        for index in 0..components {for id in 0..capacity {
            let allocation=allocations[index][id].clone();
            assert!(matches!(transport.write_replica(&allocation,&[7;32]),crate::memory::Completion::Complete));
            rows.push((identity(id as u64,index),hot[index].clone(),allocation));
        }}
        drop(store.adopt_completed(&rows,||{}).await.unwrap());
        for index in 0..components {for id in 0..capacity {
            let allocation=transport.allocate_replicas(&cold[index].location,64,1).unwrap().remove(0);
            assert!(matches!(transport.write_replica(&allocation,&[7;64]),crate::memory::Completion::Complete));
            drop(store.adopt_completed(&[(identity(id as u64,index),cold[index].clone(),allocation)],||{}).await.unwrap());
        }}
        // Retired logical records outlive their replica memberships. Reproduce
        // long-running cache churn without changing the live physical footprint.
        let historical=std::env::var("RECLAIM_BENCH_HISTORY_PAGES")
            .ok().map(|value|value.parse::<usize>().unwrap()).unwrap_or(0);
        for id in 0..historical {drop(store.page(&identity(1_000_000+id as u64,0),true).unwrap());}
        let unrelated=std::env::var("RECLAIM_BENCH_OTHER_PAGES")
            .ok().map(|value|value.parse::<usize>().unwrap()).unwrap_or(0);
        if unrelated>0 {
            let other=key("unrelated","full");
            transport.register_location(other.location.clone(),unrelated,8).unwrap();
            for id in 0..unrelated {drop(store.initialize(&page(2_000_000+id as u64),&other,&[1;8]).await.unwrap());}
        }
        let reader=store.acquire(&identity(1,components-1),&hot[components-1]).unwrap();
        let touched_pages=std::env::var("RECLAIM_BENCH_TOUCH_PAGES")
            .ok().map(|value|value.parse::<usize>().unwrap()).unwrap_or(0).min(capacity-2);
        let protected=HashSet::from([page(0).logical_key()]);let mut times=Vec::new();let mut scan_times=Vec::new();let mut update_times=Vec::new();
        for round in 0..7 {
            let started=Instant::now();
            for offset in 0..touched_pages {for component in 0..components {
                let id=2+(round*touched_pages+offset)%(capacity-2);
                drop(store.acquire(&identity(id as u64,component),&hot[component]).unwrap());
            }}
            update_times.push(started.elapsed().as_secs_f64()*1000.0);
            let started=Instant::now();
            let candidates=store.reclaim_candidates_with_policy(&hot[0],&members,&protected,true).await;
            times.push(started.elapsed().as_secs_f64()*1000.0);
            assert_eq!(candidates.len(),capacity-2);
            assert!(candidates.iter().all(|p|p.page_id>1));
            let started=Instant::now();
            let scanned=store.full_scan_candidates(&hot[0],&members,&protected,true).await;
            scan_times.push(started.elapsed().as_secs_f64()*1000.0);
            // Different policy: compare membership, never pretend these orders
            // implement the same replacement semantics or measure cache hit benefit.
            assert_eq!(candidates.iter().collect::<BTreeSet<_>>(),scanned.iter().collect::<BTreeSet<_>>());
        }
        let started=Instant::now();
        let mut cursor=store.reclaim_cursor(&hot[0],&members,&protected,true).await.unwrap();
        let victims=cursor.next_batch(1).await;
        let prefix_ms=started.elapsed().as_secs_f64()*1000.0;
        let footprint={let state=cursor.state.lock().await;let bound=state.pending.lock().bound;(state.slot_order.len(),state.order.len(),bound)};
        assert_eq!(cursor.examined(),2,"protected oldest page plus first eligible slot");drop(cursor);
        let before=transport.pool_usage(&hot[0].location).unwrap().available;
        let started=Instant::now();store.evict_reclaim(&victims[0],&hot[0],true).await.unwrap();
        let eviction_ms=started.elapsed().as_secs_f64()*1000.0;
        let freed=transport.pool_usage(&hot[0].location).unwrap().available-before;assert_eq!(freed,1);
        eprintln!("CYCLIC_RECLAIM_SCAN_BENCH indexed_policy=frequency_tiers baseline_policy=backup_first components={components} capacity={capacity} historical={historical} unrelated={unrelated} touched_pages={touched_pages} indexed_ms={times:?} full_scan_ms={scan_times:?} update_ms={update_times:?} prefix_ms={prefix_ms:.6} eviction_ms={eviction_ms:.6} freed_slots={freed} index_pages_slots_candidates_dirty_bound={footprint:?}");
        drop(reader);
    })}

    #[test]
    #[ignore = "manual production-path inventory benchmark; no GPU required"]
    fn aligned_inventory_scan_benchmark() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());
        let store=Arc::new(ReplicaStore::new(transport.clone()));
        let components=27usize;let capacity=1024usize;
        let hot=(0..components).map(|i|key(&format!("hot-{i}"),"full")).collect::<Vec<_>>();
        let cold=(0..components).map(|i|key(&format!("cold-{i}"),"full")).collect::<Vec<_>>();
        for k in hot.iter().chain(&cold) {transport.register_location(k.location.clone(),capacity,8).unwrap();}
        let members=hot.iter().map(|k|k.location.clone()).collect::<Vec<_>>();
        transport.bind_aligned_group(&members).unwrap();
        let allocations=transport.allocate_aligned_group(&members.iter().map(|loc|(loc.clone(),8,capacity)).collect::<Vec<_>>()).unwrap();
        let component=|id,index:usize|PageIdentity {component:format!("field{index}").into(),..page(id)};
        let mut rows=Vec::new();
        for index in 0..components {for id in 0..capacity {
            let allocation=allocations[index][id].clone();
            assert!(matches!(transport.write_replica(&allocation,&[7;8]),crate::memory::Completion::Complete));
            rows.push((component(id as u64,index),hot[index].clone(),allocation));
        }}
        drop(store.adopt_completed(&rows,||{}).await.unwrap());
        // Half have a complete backup; the rest remain recomputable victims.
        for index in 0..components {for id in capacity/2..capacity {
            drop(store.copy(&component(id as u64,index),&hot[index],&cold[index]).await.unwrap());
        }}
        let protected=HashSet::from([page(0).logical_key()]);
        let reader=store.acquire(&component(1,components-1),&hot[components-1]).unwrap();
        let expected=store.reclaim_candidates(&hot[0],&members,&protected).await;
        assert_eq!(expected.len(),capacity-2);
        assert!(expected[..capacity/2].iter().all(|p|p.page_id>=capacity as u64/2));
        let mut times=Vec::new();
        for _ in 0..12 {
            let started=Instant::now();
            let actual=store.reclaim_candidates(&hot[0],&members,&protected).await;
            times.push(started.elapsed().as_secs_f64()*1000.0);
            assert_eq!(actual,expected);
        }
        eprintln!("RECLAIM_SCAN_BENCH components={components} capacity={capacity} samples_ms={times:?}");
        drop(reader);
    })}

    #[test]
    #[ignore = "manual cold aligned cursor benchmark; Host metadata, no model latency claim"]
    fn cold_aligned_cursor_benchmark() {omni_native_runtime::task::block_on(async {
        for (components,capacity) in [(27usize,1024usize),(96,4980)] {
            for backed in [false,true] {
                for trial in 0..3 {
                    let transport=Arc::new(LocalTransport::default());
                    let store=Arc::new(ReplicaStore::new(transport.clone()));let hot=(0..components).map(|i|key(&format!("hot-{i}"),"full")).collect::<Vec<_>>();
                    let cold=(0..components).map(|i|key(&format!("cold-{i}"),"full")).collect::<Vec<_>>();
                    for k in hot.iter().chain(&cold) {transport.register_location(k.location.clone(),capacity,8).unwrap();}
                    let members=hot.iter().map(|k|k.location.clone()).collect::<Vec<_>>();
                    transport.bind_aligned_group(&members).unwrap();
                    let allocations=transport.allocate_aligned_group(&members.iter().map(|loc|(loc.clone(),8,capacity)).collect::<Vec<_>>()).unwrap();
                    let identity=|id,index:usize|PageIdentity {component:format!("field{index}").into(),..page(id)};
                    let mut rows=Vec::new();
                    // Each publication batch contains every aligned component
                    // of each slot, while respecting the real adoption bound.
                    for id in 0..capacity {for index in 0..components {
                        let allocation=allocations[index][id].clone();
                        assert!(matches!(transport.write_replica(&allocation,&[7;8]),crate::memory::Completion::Complete));
                        rows.push((identity(id as u64,index),hot[index].clone(),allocation));
                    }}
                    for batch in rows.chunks(components*128) {
                        drop(store.adopt_completed(batch,||{}).await.unwrap());
                    }
                    if backed {for index in 0..components {for id in capacity/2..capacity {
                        drop(store.copy(&identity(id as u64,index),&hot[index],&cold[index]).await.unwrap());
                    }}}
                    let protected=HashSet::from([page(0).logical_key()]);
                    let reader=store.acquire(&identity(1,components-1),&hot[components-1]).unwrap();
                    let began=Instant::now();
                    let mut cursor=store.reclaim_cursor(&hot[0],&members,&protected,false).await.unwrap();
                    let cursor_ms=began.elapsed().as_secs_f64()*1000.0;
                    let selected=Instant::now();
                    let victims=cursor.next_batch(16).await;
                    let selection_ms=selected.elapsed().as_secs_f64()*1000.0;
                    assert_eq!(victims.len(),16);
                    assert!(victims.iter().all(|v|v.identity.page_id>1));
                    if backed {assert!(victims.iter().all(|v|v.identity.page_id>=capacity as u64/2));}
                    eprintln!("COLD_ALIGNED_CURSOR {}",serde_json::json!({"components":components,"capacity":capacity,
                        "backups_half":backed,"trial":trial,"cursor_ms":cursor_ms,"selection_ms":selection_ms,
                        "examined":cursor.examined(),"victims":victims.len()}));
                    drop(cursor);drop(reader);
                }
            }
        }
    })}

    #[test]
    fn whole_pool_prefers_young_backups_and_rechecks_readers_before_release() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());let store=Arc::new(ReplicaStore::new(transport.clone()));
        let hot=key("hot","full");let cold=key("cold","full");
        transport.register_location(hot.location.clone(),1300,8).unwrap();
        transport.register_location(cold.location.clone(),4,8).unwrap();
        for id in 0..1300 {drop(store.initialize(&page(id),&hot,&[7;8]).await.unwrap());}
        for id in [1297,1298,1299] {drop(store.copy(&page(id),&hot,&cold).await.unwrap());}
        // An unfinished/unknown backup must never win the priority classification.
        store.page(&page(1297),false).unwrap().lock().replicas.get_mut(&cold).unwrap().set_phase(ReplicaPhase::Quarantined);
        let protected=HashSet::from([page(1298).logical_key()]);
        let candidates=store.reclaim_candidates(&hot,&[],&protected).await;
        assert_eq!(candidates,store.frequency_scan_candidates(&hot,&[],&protected,false).await);
        assert_eq!(candidates[0],page(1299));assert_eq!(candidates[1],page(0));
        assert_eq!(candidates.len(),1299);
        let reader=store.acquire(&page(1299),&hot).unwrap();
        assert!(store.evict(&candidates[0],&hot).await.is_err());
        assert_eq!(reader.read().unwrap(),vec![7;8]);drop(reader);
        store.evict(&candidates[0],&hot).await.unwrap();
        assert_eq!(store.acquire(&page(1299),&cold).unwrap().read().unwrap(),vec![7;8]);
        assert!(store.acquire(&page(0),&hot).is_ok());
    })}

    #[test]
    fn aligned_priority_requires_every_component_and_reader_blocks_whole_slot() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());let store=Arc::new(ReplicaStore::new(transport.clone()));
        let hot=[key("hot-a","full"),key("hot-b","full")];
        let cold=[key("cold-a","full"),key("cold-b","full")];
        for k in hot.iter().chain(&cold) {transport.register_location(k.location.clone(),3,8).unwrap();}
        let members=hot.iter().map(|key|key.location.clone()).collect::<Vec<_>>();
        transport.bind_aligned_group(&members).unwrap();
        let allocations=transport.allocate_aligned_group(&members.iter().map(|location|(location.clone(),8,3)).collect::<Vec<_>>()).unwrap();
        let component=|id,index:usize|PageIdentity {component:format!("layer{index}").into(),..page(id)};
        let mut rows=Vec::new();
        for index in 0..2 {for id in 0..3 {
            let allocation=allocations[index][id].clone();
            assert!(matches!(transport.write_replica(&allocation,&[id as u8;8]),crate::memory::Completion::Complete));
            rows.push((component(id as u64,index),hot[index].clone(),allocation));
        }}
        drop(store.adopt_completed(&rows,||{}).await.unwrap());
        for (id,index) in [(1,0),(2,0),(2,1)] {drop(store.copy(&component(id,index),&hot[index],&cold[index]).await.unwrap());}
        assert_eq!(store.reclaim_candidates(&hot[0],&members,&HashSet::new()).await,
            vec![component(2,0),component(0,0),component(1,0)]);
        assert!(store.evict_current_reclaim_batch(&[component(1,0)],&hot[0],&members,true).await.is_err());
        assert_eq!(store.snapshot(&component(1,0)).unwrap().iter().find(|r|r.key==cold[0]).unwrap().readers,0);
        let reader=store.acquire(&component(2,1),&hot[1]).unwrap();
        assert_eq!(store.reclaim_candidates(&hot[0],&members,&HashSet::new()).await,
            vec![component(0,0),component(1,0)]);
        assert!(store.evict(&component(2,0),&hot[0]).await.is_err());drop(reader);
        store.evict_current_reclaim_batch(&[component(2,0)],&hot[0],&members,true).await.unwrap();
        for index in 0..2 {
            assert_eq!(transport.pool_usage(&hot[index].location).unwrap().available,1);
            assert_eq!(store.acquire(&component(2,index),&cold[index]).unwrap().read().unwrap(),vec![2;8]);
        }
    })}

    #[test]
    fn backup_coverage_distinguishes_tp_fragments_canonical_and_replicated_layouts() {omni_native_runtime::task::block_on(async {
        use crate::core::layout::{LayoutSpec,TensorSchema,DType,Codec};
        let transport=Arc::new(LocalTransport::default());let store=Arc::new(ReplicaStore::new(transport.clone()));
        let spec=|heads:Vec<&str>|LayoutSpec {version:2,sub_axes:vec![vec!["kv".into()]],slice_axes:vec![heads.into_iter().map(String::from).collect()],
            tensor:TensorSchema {page_size:1,mid_shape:vec![],post_shape:vec![1],dtype:DType::U8,dummy_prefix_rows:0,sliding_window:None},codec:Codec::L1Block {}};
        for (layout,heads) in [("left",vec!["h0"]),("right",vec!["h1"]),("replicated",vec!["h0"]),("full",vec!["h0","h1"])] {
            store.register_component_layout(layout.into(),"kv".into(),spec(heads)).unwrap();
        }
        let hot=key("hot","left");let other=key("other","right");let replica=key("replica","replicated");let full=key("full","full");
        for k in [&hot,&other,&replica] {transport.register_location(k.location.clone(),4,1).unwrap();}
        transport.register_location(full.location.clone(),4,2).unwrap();
        for id in 0..3 {drop(store.initialize(&page(id),&hot,&[1]).await.unwrap());}
        for (id,key,bytes) in [(0,&other,vec![2]),(1,&full,vec![1,2]),(2,&replica,vec![1])] {
            let allocation=transport.allocate_replicas(&key.location,bytes.len(),1).unwrap().remove(0);
            assert!(matches!(transport.write_replica(&allocation,&bytes),crate::memory::Completion::Complete));
            drop(store.adopt_completed(&[(page(id),key.clone(),allocation)],||{}).await.unwrap());
        }
        assert!(!store.complete_backup(&page(0),&hot,&[hot.location.clone()]));
        assert!(store.complete_backup(&page(1),&hot,&[hot.location.clone()]));
        assert!(store.complete_backup(&page(2),&hot,&[hot.location.clone()]));
        assert!(!store.complete_backup(&page(2),&hot,&[hot.location.clone(),replica.location.clone()]));
        assert_eq!(store.reclaim_candidates(&hot,&[],&HashSet::new()).await,vec![page(1),page(2),page(0)]);
    })}

    #[test]
    fn inventory_proof_rechecks_readiness_bytes_and_component_registration() {omni_native_runtime::task::block_on(async {
        use crate::core::layout::{LayoutSpec,TensorSchema,DType,Codec};
        let transport=Arc::new(LocalTransport::default());let store=ReplicaStore::new(transport.clone());
        let spec=|head:&str|LayoutSpec {version:2,sub_axes:vec![vec!["kv".into()]],slice_axes:vec![vec![head.into()]],
            tensor:TensorSchema {page_size:1,mid_shape:vec![],post_shape:vec![1],dtype:DType::U8,dummy_prefix_rows:0,sliding_window:None},codec:Codec::L1Block {}};
        store.register_layout("hot-layout".into(),spec("h0")).unwrap();
        store.register_layout("cold-layout".into(),spec("h0")).unwrap();
        let hot=key("hot","hot-layout");let cold=key("cold","cold-layout");
        for key in [&hot,&cold] {transport.register_location(key.location.clone(),1,1).unwrap();}
        drop(store.initialize(&page(1),&hot,&[7]).await.unwrap());
        let allocation=transport.allocate_replicas(&cold.location,1,1).unwrap().remove(0);
        assert!(matches!(transport.write_replica(&allocation,&[7]),crate::memory::Completion::Complete));
        drop(store.adopt_completed(&[(page(1),cold.clone(),allocation)],||{}).await.unwrap());
        let handle=store.page(&page(1),false).unwrap();let mut proofs=BackupProofs::default();
        let excluded=[hot.location.clone()];
        assert!(store.complete_backup_from_handle(&page(1),&hot,&excluded,&handle,&mut proofs));
        assert_eq!(proofs.len(),1);
        // A geometry memo cannot bless a malformed current allocation.
        let original=handle.lock().replicas[&cold].allocation.clone().unwrap();
        let mut zero_generation=original.clone();Arc::make_mut(&mut zero_generation).generation=0;
        let mut wrong_location=original.clone();Arc::make_mut(&mut wrong_location).location=hot.location.clone();
        for invalid in [zero_generation,wrong_location] {
            handle.lock().replicas.get_mut(&cold).unwrap().allocation=Some(invalid);
            assert!(!store.complete_backup_from_handle(&page(1),&hot,&excluded,&handle,&mut proofs));
        }
        handle.lock().replicas.get_mut(&cold).unwrap().allocation=Some(original);
        handle.lock().replicas.get_mut(&cold).unwrap().set_phase(ReplicaPhase::Quarantined);
        assert!(!store.complete_backup_from_handle(&page(1),&hot,&excluded,&handle,&mut proofs));
        handle.lock().replicas.get_mut(&cold).unwrap().set_phase(ReplicaPhase::Ready);
        Arc::make_mut(handle.lock().replicas.get_mut(&cold).unwrap().allocation.as_mut().unwrap()).bytes=2;
        assert!(!store.complete_backup_from_handle(&page(1),&hot,&excluded,&handle,&mut proofs));
        Arc::make_mut(handle.lock().replicas.get_mut(&cold).unwrap().allocation.as_mut().unwrap()).bytes=1;
        assert!(store.complete_backup_from_handle(&page(1),&hot,&excluded,&handle,&mut proofs));
        assert!(!store.complete_backup_from_handle(&page(1),&hot,&[hot.location.clone(),cold.location.clone()],&handle,&mut proofs));
        assert_eq!(store.reclaim_candidates_with_policy(&hot,&[],&HashSet::new(),true).await,vec![page(1)]);
        // Exact component registration may legitimately shadow the fallback.
        store.register_component_layout("cold-layout".into(),"kv".into(),spec("h1")).unwrap();
        assert!(!store.complete_backup_from_handle(&page(1),&hot,&excluded,&handle,&mut proofs));
        assert!(store.reclaim_candidates_with_policy(&hot,&[],&HashSet::new(),true).await.is_empty());
    })}
}

#[cfg(test)]
mod frequency_tests {
    use super::*;
    use crate::{global_param::local_transport::LocalTransport,Transport};
    fn key(pool:&str)->ReplicaKey {ReplicaKey {layout:"whole".into(),location:Location {
        endpoint:"local".into(),epoch:1,pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}}}
    fn page(id:u64)->PageIdentity {PageIdentity {parameter:"frequency".into(),revision:"r".into(),schema:"s".into(),component:"field".into(),page_id:id}}
    #[test]
    fn frequency_resists_single_scan_and_ages_untouched_hot_pages() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());let store=ReplicaStore::new(transport.clone());let hot=key("hot");
        transport.register_location(hot.location.clone(),16,8).unwrap();
        drop(store.initialize(&page(0),&hot,&[0;8]).await.unwrap());
        for _ in 0..24 {drop(store.acquire(&page(0),&hot).unwrap());}
        for id in 1..16 {drop(store.initialize(&page(id),&hot,&[1;8]).await.unwrap());drop(store.acquire(&page(id),&hot).unwrap());}
        let protected=HashSet::new();let candidates=store.reclaim_candidates(&hot,&[],&protected).await;
        assert_eq!(candidates.last(),Some(&page(0)),"a one-pass scan must not evict the reused old hot page first");
        assert_eq!(candidates,store.frequency_scan_candidates(&hot,&[],&protected,false).await);
        // Demand on another resident ages even the untouched historical hot page.
        for _ in 0..8000 {drop(store.acquire(&page(15),&hot).unwrap());}
        let candidates=store.reclaim_candidates(&hot,&[],&protected).await;
        assert_eq!(candidates[0],page(0));assert_eq!(candidates.last(),Some(&page(15)));
        assert_eq!(candidates,store.frequency_scan_candidates(&hot,&[],&protected,false).await);
    })}
    #[test]
    fn frequency_backup_cost_is_within_tier_and_maintenance_never_heats_pages() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());let store=ReplicaStore::new(transport.clone());let hot=key("hot");let cold=key("cold");
        for k in [&hot,&cold] {transport.register_location(k.location.clone(),3,8).unwrap();}
        for id in 0..3 {drop(store.initialize(&page(id),&hot,&[1;8]).await.unwrap());}
        for _ in 0..24 {drop(store.acquire(&page(0),&hot).unwrap());}
        drop(store.copy(&page(0),&hot,&cold).await.unwrap());
        let before={let handle=store.page(&page(0),false).unwrap();let p=handle.lock();let e=&p.replicas[&hot];(e._scan_membership.frequency.count,e.touched)};
        for _ in 0..32 {drop(store.pin_replica(&page(0),&hot).unwrap());drop(store.retain_reclaim_backups(&[page(0)],&hot,&[]).unwrap());}
        let after={let handle=store.page(&page(0),false).unwrap();let p=handle.lock();let e=&p.replicas[&hot];(e._scan_membership.frequency.count,e.touched)};
        assert_eq!(before,after);
        let protected=HashSet::new();let candidates=store.reclaim_candidates(&hot,&[],&protected).await;
        assert_eq!(candidates,vec![page(1),page(2),page(0)],"hot backed content does not outrank colder unbacked content");
        let mut cursor=store.reclaim_cursor(&hot,&[],&protected,true).await.unwrap();cursor.preserve_colder();
        assert!(cursor.next_batch(8).await.is_empty());assert!(cursor.finished());drop(cursor);
        // Explicit backup-only transfer capacity can still find a safe hotter victim.
        assert_eq!(store.reclaim_candidates_with_policy(&hot,&[],&protected,true).await,vec![page(0)]);
        drop(store.copy(&page(2),&hot,&cold).await.unwrap());
        assert_eq!(store.reclaim_candidates(&hot,&[],&protected).await,vec![page(2),page(1),page(0)],"within one cold tier avoid unnecessary offload IO");
    })}
    #[test]
    fn frequency_aging_refresh_cancel_restores_complete_order() {omni_native_runtime::task::block_on(async {
        use std::future::Future;
        let transport=Arc::new(LocalTransport::default());let store=ReplicaStore::new(transport.clone());let hot=key("hot");
        transport.register_location(hot.location.clone(),260,8).unwrap();
        for id in 0..260 {drop(store.initialize(&page(id),&hot,&[1;8]).await.unwrap());}
        for _ in 0..24 {drop(store.acquire(&page(0),&hot).unwrap());}
        let protected=HashSet::new();store.reclaim_candidates(&hot,&[],&protected).await;
        let clock=store.replica_index.lock()[&hot.location].changes.clone();
        clock.accesses.fetch_add(clock.interval()*8,std::sync::atomic::Ordering::Relaxed);
        let mut refresh=Box::pin(store.reclaim_cursor(&hot,&[],&protected,false));
        assert!(refresh.as_mut().poll(&mut std::task::Context::from_waker(std::task::Waker::noop())).is_pending());drop(refresh);
        assert_eq!(store.reclaim_candidates(&hot,&[],&protected).await,store.frequency_scan_candidates(&hot,&[],&protected,false).await);
    })}
}


#[cfg(test)]
mod page_change_bench {
    use super::*;
    use crate::{global_param::local_transport::LocalTransport,memory::StorageMedium};
    #[test]
    #[ignore="real canonical batch unlock CPU benchmark; no model latency claim"]
    fn benchmark_page_batch_unlock() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());let store=ReplicaStore::new(transport.clone());
        let key=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"batch".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        transport.register_location(key.location.clone(),2048,8).unwrap();
        let mut handles=Vec::new();
        for i in 0..2048 {
            let page=PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:i};
            drop(store.initialize(&page,&key,&[1;8]).await.unwrap());handles.push(store.page(&page,false).unwrap());
        }
        let changes=store.index_pool(&key).changes;
        let pending=Arc::new(Mutex::new(PendingSlots {bound:2048,..Default::default()}));changes.subscribe(&pending);
        for threads in [1,8] {
            for trial in 0..8 {
                let barrier=Arc::new(std::sync::Barrier::new(threads));let start=Instant::now();
                let elapsed=std::thread::scope(|scope| {
                    let jobs=handles.chunks(256).take(threads).map(|pages| {
                        let barrier=barrier.clone();let key=&key;
                        scope.spawn(move || {
                            barrier.wait();let mut measured=0u128;
                            for _ in 0..64 {
                                let mut guards=pages.iter().map(|p|p.lock()).collect::<Vec<_>>();
                                for page in &mut guards {page.replicas.get_mut(key).unwrap().touched=Instant::now();}
                                let start=Instant::now();release_pages(guards);measured+=start.elapsed().as_nanos();
                            }
                            measured
                        })
                    }).collect::<Vec<_>>();
                    jobs.into_iter().map(|j|j.join().unwrap()).sum::<u128>()
                });
                assert_eq!(pending.lock().slots.len(),threads*256);
                pending.lock().slots.clear();
                eprintln!("PAGE_UNLOCK_BENCH {}",serde_json::json!({"threads":threads,"trial":trial,"batch":256,"batches":threads*64,"wall_ns_per_batch":start.elapsed().as_nanos()/(threads*64) as u128,"cpu_span_ns_per_batch":elapsed/(threads*64) as u128}));
            }
        }
    });}
}

#[cfg(test)]
mod batched_change_tests {
    use super::*;
    #[test]
    fn batch_drop_preserves_subscribers_overflow_and_unwind_notifications() {
        let a=Arc::new(ReclaimChanges::default());let b=Arc::new(ReclaimChanges::default());
        let small=Arc::new(Mutex::new(PendingSlots {bound:3,..Default::default()}));
        let large=Arc::new(Mutex::new(PendingSlots {bound:8,..Default::default()}));
        let other=Arc::new(Mutex::new(PendingSlots {bound:8,..Default::default()}));
        a.subscribe(&small);a.subscribe(&large);b.subscribe(&other);
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut batch=ChangeBatch::default();
            for slot in [0,1,2,3,1] {batch.record(&a,slot);batch.record(&b,slot+4);}
            panic!("abort after canonical changes");
        }));
        assert!(result.is_err());assert!(small.lock().reset);assert!(small.lock().slots.is_empty());
        assert_eq!(large.lock().slots.iter().copied().collect::<BTreeSet<_>>(),BTreeSet::from([0,1,2,3]));
        assert_eq!(other.lock().slots.iter().copied().collect::<BTreeSet<_>>(),BTreeSet::from([4,5,6,7]));
    }
    #[test]
    fn batch_unlock_releases_every_page_before_waiting_for_subscriber_registry() {omni_native_runtime::task::block_on(async {
        use crate::{global_param::local_transport::LocalTransport,memory::StorageMedium};
        let transport=Arc::new(LocalTransport::default());let store=ReplicaStore::new(transport.clone());
        let key=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"batch".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        transport.register_location(key.location.clone(),2,8).unwrap();let mut handles=Vec::new();
        for i in 0..2 {
            let page=PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:i};
            drop(store.initialize(&page,&key,&[1;8]).await.unwrap());handles.push(store.page(&page,false).unwrap());
        }
        let changes=store.index_pool(&key).changes;let pending=Arc::new(Mutex::new(PendingSlots {bound:8,..Default::default()}));changes.subscribe(&pending);
        let registry=changes.listeners.lock();let (started,ready)=std::sync::mpsc::channel();
        let copied=handles.clone();let task=std::thread::spawn(move || {
            let mut guards=copied.iter().map(|p|p.lock()).collect::<Vec<_>>();
            for page in &mut guards {page.replicas.get_mut(&key).unwrap().touched=Instant::now();}
            started.send(()).unwrap();release_pages(guards);
        });
        ready.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
        let deadline=Instant::now()+std::time::Duration::from_secs(2);
        let unlocked=loop {
            if handles.iter().all(|p|p.state.try_lock().is_some()) {break true;}
            if Instant::now()>=deadline {break false;}
            std::thread::yield_now();
        };
        drop(registry);task.join().unwrap();assert!(unlocked,"subscriber contention retained a canonical page lock");
        assert_eq!(pending.lock().slots.len(),2);
    });}

    #[test]
    fn retain_reclaim_backups_pins_single_coldest_exact_backup_leaving_warm_unpinned() {
        omni_native_runtime::task::block_on(async {
            use crate::{global_param::local_transport::LocalTransport, memory::{FileDurability, StorageMedium}};
            let transport = Arc::new(LocalTransport::default());
            let dir = tempfile::tempdir().unwrap();
            let hot = ReplicaKey {
                layout: "full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "hbm-sim".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            let warm = ReplicaKey {
                layout: "full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "host-warm".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            let cold = ReplicaKey {
                layout: "full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "ssd-cold".into(),
                    storage: StorageMedium::File { volume: "ssd".into() },
                },
            };
            transport.register_location(hot.location.clone(), 2, 8).unwrap();
            transport.register_location(warm.location.clone(), 2, 8).unwrap();
            transport
                .register_temporary_file_location(cold.location.clone(), dir.path(), 2, 8, FileDurability::SyncData)
                .unwrap();
            let store = ReplicaStore::new(transport.clone());
            let p = PageIdentity {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                component: "kv".into(),
                page_id: 7,
            };
            drop(store.initialize(&p, &hot, &[7; 8]).await.unwrap());
            drop(store.copy(&p, &hot, &warm).await.unwrap());
            drop(store.copy(&p, &warm, &cold).await.unwrap());

            let handle = store.page(&p, false).unwrap();
            let hot_alloc = handle.lock().replicas[&hot].allocation.as_deref().unwrap().clone();
            let mut allocations = IndexMap::default();
            allocations.insert((p.clone(), hot.clone()), (hot_alloc, Some(handle)));

            let backups = store.retain_candidate_backups(allocations, std::slice::from_ref(&hot.location)).unwrap();
            assert_eq!(backups._leases.len(), 1, "must pin exactly one exact-layout backup");
            assert!(!store.is_idle_replica(&p, &cold), "coldest File backup must be pinned");
            assert!(
                store.is_idle_replica(&p, &warm),
                "intermediate Host replica must remain unpinned for concurrent Host->SSD retirement"
            );
            // Concurrent eviction of `warm` must succeed while `hot`'s reclaim holds `backups` on `cold`.
            let outcomes = store
                .evict_if_backed_batch_partial(std::slice::from_ref(&p), &warm)
                .await;
            assert_eq!(outcomes, vec![None], "unpinned warm replica must retire concurrently");
            assert!(!store.has_ready_replica(&p, &warm));
            drop(backups);
            assert!(store.is_idle_replica(&p, &cold), "cold backup must become idle once reclaim completes");
        });
    }
}
