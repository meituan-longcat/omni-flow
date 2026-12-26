//! Watermark policy only. Real bytes, queue priority, single-flight targets,
//! capacity waits and terminal state remain in the original physical scheduler.
use super::*;
#[cfg(all(test,feature="native-device-tests"))]
#[path="tiers_device_tests.rs"]mod device_tests;

const TIER_MAX_MERGE_SOURCES: usize = 64;
const TIER_MAX_MERGE_TARGETS: usize = 128;
const TIER_MAX_MERGE_ROUTES: usize = 256;
const TIER_MAX_COMPONENT_GROUP_ROUTES: usize = 128;
const TIER_TICK_SCAN_BUDGET: usize = 1024;
const TIER_MERGE_SCAN_BUDGET: usize = 256;
const TIER_TOKEN_CHUNK_SIZE: usize = 256;

#[derive(Clone,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TierPolicy {#[serde(default="watermark_enabled")]pub watermark_enabled:bool,pub source:ReplicaKey,pub target:ReplicaKey,pub high_percent:u8,pub low_percent:u8,pub batch_pages:usize}
#[derive(Clone,PartialEq,Eq)]
pub struct LayoutMergePolicy {pub watermark_enabled:bool,pub template:PageIdentity,pub sources:Vec<Vec<(String,ReplicaKey)>>,pub targets:Vec<(String,ReplicaKey)>,pub high_percent:u8,pub low_percent:u8,pub batch_pages:usize}
fn local_host_file_backup(source:&ReplicaKey,target:&ReplicaKey)->bool {
    matches!(&source.location.storage,crate::memory::StorageMedium::Host {..})
        && matches!(&target.location.storage,crate::memory::StorageMedium::File {..})
        && source.location.endpoint==target.location.endpoint
}

// The pending queue includes capacity-blocked and native-parked work.
// Completed owner-retained jobs have no pending resource demand.
#[cfg(test)]
fn capacity_needs<'a>(jobs:impl Iterator<Item=&'a Job>)->HashMap<crate::memory::Location,Option<usize>> {
    let mut needs=HashMap::<_,Option<usize>>::new();
    for job in jobs.filter(|job|!job.cancelled() && !job.progress().terminal()) {
        let Some(pending)=job.pending.as_ref().filter(|p|p.waiting_for.is_some()) else {continue;};
        let mut allocation_needs=HashMap::<_,usize>::new();
        if let WorkPlan::Allocation(work)=&pending.plan {
            for branch in &work.plan.branches {
                let reused=work.plan.reuse.as_ref().and_then(|r|r.branches.iter().find(|b|b.branch==branch.branch)).map_or(0,|b|b.indices.len());
                *allocation_needs.entry(branch.plan.target.location.clone()).or_default()+=branch.plan.cow_sources.len()+branch.plan.scratch_pages-reused;
            }
        }
        for location in &job.capacity_pressure {
            let count = match &pending.plan {
                WorkPlan::Copy(_) => Some(1),
                WorkPlan::Prefix(work) => work.blocked_need(location),
                _ => allocation_needs.get(location).copied()};
            // Materialization can reserve several pages at once. Without
            // an exact footprint, a still-current failed capacity ticket
            // is the evidence; one free slot does not imply it can fit.
            if count.is_none() && !pending.waiting_for.as_ref().unwrap().iter().any(|ticket|
                ticket.location()==Some(location) && ticket.unchanged()) {continue;}
            record_capacity_need(&mut needs,location,count);
        }
    }
    needs
}

// Retain the original owned map output. Borrowed-key aggregation added a
// second owned-vector allocation and regressed unique/small-pool workloads.
// The pending index optimization is independent of this unchanged reduction.
#[cfg(test)]
fn record_capacity_need(needs:&mut HashMap<crate::memory::Location,Option<usize>>,
    location:&crate::memory::Location,count:Option<usize>) {
    needs.entry(location.clone()).and_modify(|needed|*needed=match (*needed,count) {
        (Some(a),Some(b))=>Some(a.max(b)),_=>None}).or_insert(count);
}

// Demand aggregation is unordered. The original runnable/native partitions
// are disjoint, so concatenation needs neither sorting nor deduplication.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CapacityWaveNeed {
    single: Option<usize>,
    total: usize,
}
fn record_capacity_wave_need(
    needs: &mut HashMap<crate::memory::Location, CapacityWaveNeed>,
    location: &crate::memory::Location,
    count: Option<usize>,
) {
    let added = count.unwrap_or(1);
    needs
        .entry(location.clone())
        .and_modify(|existing| {
            existing.single = match (existing.single, count) {
                (Some(a), Some(b)) => Some(a.max(b)),
                _ => None,
            };
            existing.total = existing.total.saturating_add(added);
        })
        .or_insert(CapacityWaveNeed { single: count, total: added });
}
fn capacity_wave_needs<'a>(
    jobs: impl Iterator<Item = &'a Job>,
) -> HashMap<crate::memory::Location, CapacityWaveNeed> {
    let mut needs = HashMap::<_, CapacityWaveNeed>::new();
    for job in jobs.filter(|job| !job.cancelled() && !job.progress().terminal()) {
        let Some(pending) = job.pending.as_ref() else { continue; };
        let has_tickets = pending.waiting_for.is_some();
        let has_prefix_block = matches!(&pending.plan, WorkPlan::Prefix(work) if work.has_blocked_needs());
        if !has_tickets && !has_prefix_block { continue; }
        let mut allocation_needs = HashMap::<_, usize>::new();
        if let WorkPlan::Allocation(work) = &pending.plan {
            for branch in &work.plan.branches {
                let reused = work.plan.reuse.as_ref().and_then(|r| r.branches.iter().find(|b| b.branch == branch.branch)).map_or(0, |b| b.indices.len());
                *allocation_needs.entry(branch.plan.target.location.clone()).or_default() += branch.plan.cow_sources.len() + branch.plan.scratch_pages - reused;
            }
        }
        for location in &job.capacity_pressure {
            let count = match &pending.plan {
                WorkPlan::Copy(_) => Some(1),
                WorkPlan::Prefix(work) => work.blocked_need(location),
                _ => allocation_needs.get(location).copied(),
            };
            if count.is_none() && !pending.waiting_for.as_ref().is_some_and(|tickets| tickets.iter().any(|ticket|
                ticket.location() == Some(location) && ticket.unchanged())) { continue; }
            record_capacity_wave_need(&mut needs, location, count);
        }
    }
    needs
}
fn state_capacity_wave_needs(state: &State) -> HashMap<crate::memory::Location, CapacityWaveNeed> {
    let pending = state.queue.len();
    let retained = state.jobs.len().saturating_sub(pending);
    if pending >= retained {
        capacity_wave_needs(state.jobs.values())
    } else {
        capacity_wave_needs(
            state.queue.runnable.iter().chain(state.queue.native.iter())
                .map(|id| state.jobs.get(id).expect("pending original job missing")),
        )
    }
}
#[cfg(test)]
fn state_capacity_needs(state:&State)->HashMap<crate::memory::Location,Option<usize>> {
    let pending=state.queue.len();
    let retained=state.jobs.len().saturating_sub(pending);
    if pending>=retained {
        // Dense original queue: scanning visits no more retained records than
        // pending records and avoids a second job hash lookup per pending ID.
        // Sparse queues still skip the larger retained ledger below.
        capacity_needs(state.jobs.values())
    } else {
        capacity_needs(state.queue.runnable.iter().chain(state.queue.native.iter())
            .map(|id|state.jobs.get(id).expect("pending original job missing")))
    }
}

// Probe only this bounded scan against the original scheduler target map.
// Enqueue still owns capacity admission; page execution remains single-flight.
fn select_unclaimed(state:&State,limits:&TransferLimits,candidates:Vec<PageIdentity>,count:usize,
    target:impl Fn(&PageIdentity)->(PageIdentity,ReplicaKey))->Vec<PageIdentity> {
    let available=limits.capacity.saturating_sub(limits.reserved_demand).saturating_sub(state.background)
        .min(limits.capacity.saturating_sub(state.admission_load()))
        .min(limits.max_records.saturating_sub(state.jobs.len()));
    candidates.into_iter().filter(|page|!state.targets.contains_key(&target(page))).take(count.min(available)).collect()
}

impl LayoutMergePolicy {
    fn anchor(&self)->&ReplicaKey {&self.sources[0][0].1}
    fn target(&self)->&ReplicaKey {&self.targets[0].1}
    fn page(&self,component:&str,id:u64)->PageIdentity {let mut page=self.template.clone();page.component=component.into();page.page_id=id;page}
    fn request(&self,id:u64)->super::super::replicas::ReshardRequest {
        super::super::replicas::ReshardRequest {
            sources:self.sources.iter().flat_map(|group|group.iter().map(|(component,key)|(self.page(component,id),key.clone()))).collect(),
            targets:self.targets.iter().map(|(component,key)|(self.page(component,id),key.clone())).collect()}
    }
    fn validate(&self)->Result<()> {
        self.template.validate()?;
        if self.sources.is_empty() || self.sources.len()>TIER_MAX_MERGE_SOURCES || self.targets.is_empty() || self.targets.len()>TIER_MAX_MERGE_TARGETS
            || self.sources.iter().any(Vec::is_empty) || self.low_percent>=self.high_percent
            || self.high_percent>100 || !(1..=crate::global_param::limits::DEFAULT_PAGE_WAVE).contains(&self.batch_pages) {
            return Err(DataFlowError::Invalid("layout merge route bounds".into()));
        }
        let components=self.targets.iter().map(|(component,_)|component).collect::<HashSet<_>>();
        if components.len()!=self.targets.len() {return Err(DataFlowError::Invalid("layout merge duplicate target component".into()));}
        // TP/CP may contribute slices of the same component; PP contributes
        // disjoint component subsets. Require their union, not rank symmetry.
        let mut coverage=HashSet::new();
        let mut physical=HashSet::new();
        for group in &self.sources {
            let mut members=HashSet::new();
            for (component,key) in group {
                key.validate()?;
                if !components.contains(component) || !members.insert(component) || !physical.insert(key) {
                    return Err(DataFlowError::Invalid("layout merge source coverage/alias".into()));
                }
                coverage.insert(component);
            }
        }
        if coverage!=components {return Err(DataFlowError::Invalid("layout merge incomplete component coverage".into()));}
        for (_,key) in &self.targets {key.validate()?;}
        Ok(())
    }
}
// Derived registration maps; the policy vectors remain the authority. Rebuild
// these under the monitor lock whenever routes are added or pools removed.
fn routes_by_location(policies:&[TierPolicy])->HashMap<crate::memory::Location,usize> {
    let mut routes=HashMap::new();
    // Preserve the registered policy order when several layouts share a pool.
    for (index,policy) in policies.iter().enumerate() {routes.entry(policy.source.location.clone()).or_insert(index);}
    routes
}
fn merge_routes(policy:&LayoutMergePolicy)->Vec<(ReplicaKey,ReplicaKey)> {
    let targets:HashMap<_,_>=policy.targets.iter().map(|(component,key)|(component,key)).collect();
    policy.sources.iter().flatten().map(|(component,source)|(source.clone(),targets[component].clone())).collect()
}
struct Monitor {route_locations:HashMap<crate::memory::Location,usize>,merge_descriptors:Vec<Vec<(ReplicaKey,ReplicaKey)>>,pending:Vec<(TransferToken,crate::memory::Location,bool)>,cursors:Vec<super::super::replicas::ReplicaScanCursor>,merge_cursors:Vec<super::super::replicas::ReplicaScanCursor>,route_cursor:usize,merge_route_cursor:usize,draining:HashSet<ReplicaKey>,retry:HashMap<crate::memory::Location,Retry>,foreground_quiet_until:Instant}
struct Retry {until:Instant,delay:u64,tickets:Vec<crate::memory::CapacityTicket>,for_demand:bool}
fn defer(retry:&mut HashMap<crate::memory::Location,Retry>,source:&crate::memory::Location,target:&crate::memory::Location,scheduler:&PhysicalTransfers,for_demand:bool) {
    let max_delay = if for_demand {
        crate::global_param::limits::TIER_DEMAND_RETRY_MAX_MS
    } else {
        crate::global_param::limits::RETRY_BACKOFF_MAX_MS
    };
    let delay = retry
        .get(source)
        .filter(|r| r.for_demand == for_demand)
        .map_or(crate::global_param::limits::RETRY_BACKOFF_INITIAL_MS, |r| (r.delay * 2).min(max_delay));
    let mut tickets: Vec<_> = [source, target]
        .into_iter()
        .flat_map(|l| [scheduler.shared.events.ticket(l), scheduler.shared.events.reclaim_ticket(l)])
        .flatten()
        .collect();
    crate::memory::CapacityTicket::coalesce(&mut tickets);
    retry.insert(source.clone(),Retry {until:Instant::now()+Duration::from_millis(delay),delay,tickets,for_demand});
}
pub struct TierMaintenance {
    policies:parking_lot::RwLock<Vec<TierPolicy>>,
    merges:parking_lot::RwLock<Vec<LayoutMergePolicy>>,
    /// Intermediate pools proven full with zero offloadable pages, keyed by
    /// `[ticket(loc), reclaim_ticket(loc)]`. Remains valid across transient
    /// `Executing` gaps of woken upstream waiters and auto-invalidates as soon
    /// as any slot frees or any reader/protection drops on the stalled pool.
    demand_stalled:parking_lot::RwLock<HashMap<crate::memory::Location,Vec<crate::memory::CapacityTicket>>>,
    /// Demand-offload eviction timeout in milliseconds (`0` disables timeout fallback).
    offload_timeout_ms:std::sync::atomic::AtomicU64,
    /// `(first_seen, last_seen)` timestamps while a canonical source anchor has
    /// unsatisfied demand pressure waiting on downstream tier offloads.
    demand_pressure_since:parking_lot::RwLock<HashMap<crate::memory::Location,(Instant,Instant)>>,
    /// Canonical source anchors whose demand offload timed out; bypasses
    /// `backup_accepting_offload` so foreground reclaim executes direct
    /// tail-first / prefix-closure eviction (cascading idle CPU/SSD suffix
    /// descendants via `PrefixTopology` only when deleting an unbacked parent).
    offload_timed_out:parking_lot::RwLock<HashSet<crate::memory::Location>>,
    monitor:Mutex<Monitor>,
}
#[derive(Default,Serialize)]
pub struct TierTick {pub queued:usize,pub retired:usize,pub pending:usize,pub quarantined:usize,pub deferred_foreground:usize}
impl TierMaintenance {
    pub fn set_offload_timeout_ms(&self, ms: u64) -> Result<()> {
        if ms > crate::global_param::limits::MAX_OFFLOAD_EVICTION_TIMEOUT_MS {
            return Err(DataFlowError::Invalid("tier offload_timeout_ms exceeds bound".into()));
        }
        self.offload_timeout_ms.store(ms, std::sync::atomic::Ordering::Release);
        if ms == 0 {
            self.demand_pressure_since.write().clear();
            self.offload_timed_out.write().clear();
        }
        Ok(())
    }
    pub fn offload_timeout(&self) -> Option<Duration> {
        let ms = self.offload_timeout_ms.load(std::sync::atomic::Ordering::Acquire);
        (ms > 0).then(|| Duration::from_millis(ms))
    }
    fn canonical_anchor(store: &ReplicaStore, location: &crate::memory::Location) -> crate::memory::Location {
        store
            .aligned_locations(location)
            .ok()
            .and_then(|members| members.into_iter().min())
            .unwrap_or_else(|| location.clone())
    }
    fn location_has_downstream_route(
        location: &crate::memory::Location,
        store: &ReplicaStore,
        policies: &[TierPolicy],
        merges: &[LayoutMergePolicy],
    ) -> bool {
        let members = store.aligned_locations(location).unwrap_or_default();
        let matches = |loc: &crate::memory::Location| loc == location || members.iter().any(|m| m == loc);
        policies.iter().any(|p| p.watermark_enabled && matches(&p.source.location))
            || merges.iter().any(|p| {
                p.watermark_enabled && p.sources.iter().flatten().any(|(_, key)| matches(&key.location))
            })
    }
    /// Returns `true` when every immediate downstream target of `anchor` is
    /// saturated (`available == 0`) AND at least one non-stalled target itself
    /// has a downstream route (e.g. GPU waiting on a full CPU that is waiting
    /// on SSD). Staggering upstream to `2 * timeout` lets the deepest
    /// bottleneck tier relieve capacity first so upstream offloads can succeed.
    fn downstream_is_nonterminal_bottleneck(
        &self,
        anchor: &crate::memory::Location,
        store: &ReplicaStore,
        policies: &[TierPolicy],
        merges: &[LayoutMergePolicy],
    ) -> bool {
        let members = store.aligned_locations(anchor).unwrap_or_default();
        let matches = |loc: &crate::memory::Location| loc == anchor || members.iter().any(|m| m == loc);
        let mut downstream_anchors: Vec<crate::memory::Location> = Vec::new();
        for policy in policies.iter().filter(|p| p.watermark_enabled) {
            if matches(&policy.source.location) {
                downstream_anchors.push(Self::canonical_anchor(store, &policy.target.location));
            }
        }
        for merge in merges.iter().filter(|p| p.watermark_enabled) {
            if merge.sources.iter().flatten().any(|(_, key)| matches(&key.location)) {
                for (_, target) in &merge.targets {
                    downstream_anchors.push(Self::canonical_anchor(store, &target.location));
                }
            }
        }
        if downstream_anchors.is_empty() {
            return false;
        }
        downstream_anchors.sort();
        downstream_anchors.dedup();
        if downstream_anchors
            .iter()
            .any(|tgt| store.pool_usage(tgt).is_ok_and(|u| u.available > 0))
        {
            return false;
        }
        let stalled = self.demand_stalled.read();
        downstream_anchors.iter().any(|tgt| {
            !Self::loc_is_stalled(&stalled, tgt)
                && Self::location_has_downstream_route(tgt, store, policies, merges)
        })
    }
    fn effective_timeout_for_anchor(
        &self,
        anchor: &crate::memory::Location,
        base_timeout: Duration,
        store: &ReplicaStore,
        policies: &[TierPolicy],
        merges: &[LayoutMergePolicy],
    ) -> Duration {
        if self.downstream_is_nonterminal_bottleneck(anchor, store, policies, merges) {
            base_timeout.saturating_mul(2)
        } else {
            base_timeout
        }
    }
    /// Read-only check of whether `source` is already in demand-offload timeout
    /// fallback without advancing or starting its pressure clock.
    pub(super) fn is_offload_timed_out(&self, source: &ReplicaKey, store: &ReplicaStore) -> bool {
        if self.offload_timeout().is_none() {
            return false;
        }
        let anchor = Self::canonical_anchor(store, &source.location);
        self.offload_timed_out.read().contains(&anchor)
    }
    /// Record demand pressure on `source` during capacity reclaim and report
    /// whether its demand-offload wait has exceeded `offload_timeout_ms`.
    pub(super) fn observe_demand_pressure(&self, source: &ReplicaKey, store: &ReplicaStore, now: Instant) -> bool {
        let Some(timeout) = self.offload_timeout() else {
            return false;
        };
        let anchor = Self::canonical_anchor(store, &source.location);
        let effective_timeout = {
            let policies = self.policies.read();
            let merges = self.merges.read();
            self.effective_timeout_for_anchor(&anchor, timeout, store, &policies, &merges)
        };
        let mut pressure = self.demand_pressure_since.write();
        let (first_seen, last_seen) = pressure.entry(anchor.clone()).or_insert((now, now));
        *last_seen = now;
        let since = *first_seen;
        drop(pressure);
        if self.offload_timed_out.read().contains(&anchor) {
            return true;
        }
        if now.saturating_duration_since(since) >= effective_timeout {
            self.offload_timed_out.write().insert(anchor);
            true
        } else {
            false
        }
    }
    /// Clear demand-offload timeout state once foreground reclaim has restored
    /// sufficient capacity on `source`, resuming normal tier offloading.
    pub(super) fn clear_demand_pressure(&self, source: &ReplicaKey, store: &ReplicaStore) {
        let anchor = Self::canonical_anchor(store, &source.location);
        self.demand_pressure_since.write().remove(&anchor);
        self.offload_timed_out.write().remove(&anchor);
    }
    fn loc_is_stalled(
        stalled:&HashMap<crate::memory::Location,Vec<crate::memory::CapacityTicket>>,
        location:&crate::memory::Location,
    )->bool {
        stalled.get(location).is_some_and(|tickets|!tickets.is_empty() && tickets.iter().all(crate::memory::CapacityTicket::unchanged))
    }
    fn stall_tickets(scheduler:&PhysicalTransfers, location:&crate::memory::Location)->Vec<crate::memory::CapacityTicket> {
        let mut tickets:Vec<_>=[scheduler.shared.events.ticket(location), scheduler.shared.events.reclaim_ticket(location)]
            .into_iter().flatten().collect();
        crate::memory::CapacityTicket::coalesce(&mut tickets);
        tickets
    }
    /// Prefer moving optional cache content over dropping it while a registered
    /// enabled cold route has capacity. Terminal/full tiers retain normal eviction.
    pub(super) fn backup_has_capacity(&self, source:&ReplicaKey, store:&ReplicaStore)->bool {
        let mut visited=HashSet::new();
        let policies=self.policies.read();
        let merges=self.merges.read();
        Self::downstream_has_capacity(source,store,&policies,&merges,None,&mut visited)
    }
    /// Like `backup_has_capacity`, but refuses to block upstream L1 demand
    /// eviction when every immediate downstream backup tier is currently full
    /// AND proven demand-stalled (0 offloadable pages left to spill further
    /// downstream because all slots are pinned/protected).
    pub(super) fn backup_accepting_offload(&self, source:&ReplicaKey, store:&ReplicaStore)->bool {
        let anchor = Self::canonical_anchor(store, &source.location);
        if self.offload_timed_out.read().contains(&anchor) {
            return false;
        }
        let mut visited=HashSet::new();
        let policies=self.policies.read();
        let merges=self.merges.read();
        let stalled=self.demand_stalled.read();
        Self::downstream_has_capacity(source,store,&policies,&merges,Some(&stalled),&mut visited)
    }
    fn downstream_has_capacity(source:&ReplicaKey, store:&ReplicaStore, policies:&[TierPolicy], merges:&[LayoutMergePolicy], stalled:Option<&HashMap<crate::memory::Location,Vec<crate::memory::CapacityTicket>>>, visited:&mut HashSet<crate::memory::Location>)->bool {
        if !visited.insert(source.location.clone()) {return false;}
        let Ok(members)=store.aligned_locations(&source.location) else {return false;};
        let check=|target:&ReplicaKey, visited:&HashSet<crate::memory::Location>|->bool {
            store.pool_usage(&target.location).is_ok_and(|usage|usage.available>0)
                || (stalled.is_none_or(|set| {
                    let target_members = store.aligned_locations(&target.location).unwrap_or_default();
                    if target_members.is_empty() {
                        !Self::loc_is_stalled(set, &target.location)
                    } else {
                        target_members.iter().all(|loc| !Self::loc_is_stalled(set, loc))
                    }
                }) && {
                    let mut branch=visited.clone();
                    Self::downstream_has_capacity(target,store,policies,merges,stalled,&mut branch)
                })
        };
        let ordinary=policies.iter().any(|policy|policy.watermark_enabled && policy.source==*source
            && check(&policy.target,visited));
        if ordinary && members.iter().all(|location|policies.iter().any(|policy|policy.watermark_enabled
            && policy.source.location==*location
            && check(&policy.target,visited))) {return true;}
        merges.iter().any(|policy|policy.watermark_enabled
            && policy.sources.iter().flatten().any(|(_,key)|key==source)
            && policy.targets.iter().all(|(_,key)|check(key,visited)))
    }
    /// Returns true if `source` (and its aligned group, if any) has a registered
    /// enabled downstream tier route. Terminal tiers have no downstream route.
    pub(super) fn has_downstream_route(&self, source:&ReplicaKey, store:&ReplicaStore)->bool {
        let Ok(members)=store.aligned_locations(&source.location) else {return false;};
        let policies=self.policies.read();
        let ordinary=policies.iter().any(|policy|policy.watermark_enabled && policy.source==*source);
        if ordinary && members.iter().all(|location|policies.iter().any(|policy|policy.watermark_enabled
            && policy.source.location==*location)) {
            return true;
        }
        drop(policies);
        self.merges.read().iter().any(|policy|policy.watermark_enabled
            && policy.sources.iter().flatten().any(|(_,key)|key==source))
    }
    pub(super) fn is_tier_target(&self, target: &ReplicaKey, store: &ReplicaStore) -> bool {
        let members = store
            .aligned_locations(&target.location)
            .unwrap_or_else(|_| vec![target.location.clone()]);
        let matches_loc = |location: &crate::memory::Location| {
            location == &target.location || members.iter().any(|member| member == location)
        };
        self.policies
            .read()
            .iter()
            .any(|policy| matches_loc(&policy.target.location))
            || self
                .merges
                .read()
                .iter()
                .any(|merge| merge.targets.iter().any(|(_, dst)| matches_loc(&dst.location)))
    }
    /// Read the registered first cold destination, including canonical TP
    /// layout conversion. The monitor remains the sole tier-route authority.
    pub(crate) fn preload_fallback(&self,source:&ReplicaKey,component:&str)->Option<ReplicaKey> {
        if !matches!(source.location.storage,crate::memory::StorageMedium::Device {..}) {return None;}
        self.registered_next(source,component)
            .filter(|key|matches!(key.location.storage,crate::memory::StorageMedium::Host {..}))
    }
    /// Like `preload_fallback`, but distinguishes logical L1 primary pools
    /// (`PoolTierRole::PrimaryL1`) from cold Host tiers so Hi-Sparse CPU-L1
    /// layers also resolve their registered cold Host fallback cleanly.
    pub(crate) fn preload_fallback_with_store(&self,source:&ReplicaKey,component:&str,store:&ReplicaStore)->Option<ReplicaKey> {
        if !store.is_primary_l1_location(&source.location) {return None;}
        self.registered_next(source,component)
            .filter(|key|matches!(key.location.storage,crate::memory::StorageMedium::Host {..})
                && !store.is_primary_l1_location(&key.location))
    }
    fn registered_next(&self,source:&ReplicaKey,component:&str)->Option<ReplicaKey> {
        self.policies.read().iter().find(|p|p.source==*source).map(|p|p.target.clone())
            .or_else(||self.merges.read().iter().find(|p|p.sources.iter().flatten().any(|(c,k)|c==component && k==source))
                .and_then(|p|p.targets.iter().find(|(c,_)|c==component).map(|(_,k)|k.clone())))
    }
    /// Select an explicitly requested cold medium along registered routes.
    /// This is placement at admission, not capacity-based cascading.
    pub(crate) fn preload_feedback(&self,source:&ReplicaKey,component:&str,file:bool)->Option<ReplicaKey> {
        let mut current=source.clone();let mut seen=HashSet::new();
        while seen.insert(current.clone()) {
            if matches!((&current.location.storage,file),
                (crate::memory::StorageMedium::Host {..},false)|(crate::memory::StorageMedium::File {..},true)) {return Some(current);}
            current=self.registered_next(&current,component)?;
        }
        None
    }
    /// Like `preload_feedback`, skipping any `PrimaryL1` pool (including CPU-L1
    /// layers in Hi-Sparse heterogeneous models) so `BelowL1` feedback always
    /// lands on a registered cold L2/L3 tier.
    pub(crate) fn preload_feedback_with_store(&self,source:&ReplicaKey,component:&str,file:bool,store:&ReplicaStore)->Option<ReplicaKey> {
        let mut current=source.clone();let mut seen=HashSet::new();
        while seen.insert(current.clone()) {
            if !store.is_primary_l1_location(&current.location)
                && matches!((&current.location.storage,file),
                    (crate::memory::StorageMedium::Host {..},false)|(crate::memory::StorageMedium::File {..},true))
            {
                return Some(current);
            }
            current=self.registered_next(&current,component)?;
        }
        None
    }

    pub(crate) fn remove_pools(&self,locations:&[crate::memory::Location]) {
        let mut monitor=self.monitor.lock();let mut policies=self.policies.write();
        let cursors=std::mem::take(&mut monitor.cursors);
        let old=std::mem::take(&mut *policies);
        for (policy,cursor) in old.into_iter().zip(cursors) {
            if !locations.contains(&policy.source.location) && !locations.contains(&policy.target.location) {policies.push(policy);monitor.cursors.push(cursor);}
        }
        let old_merges=std::mem::take(&mut *self.merges.write());let old_cursors=std::mem::take(&mut monitor.merge_cursors);
        for (merge,cursor) in old_merges.into_iter().zip(old_cursors) {
            if !merge.sources.iter().flatten().any(|(_,key)|locations.contains(&key.location))
                && !merge.targets.iter().any(|(_,key)|locations.contains(&key.location)) {self.merges.write().push(merge);monitor.merge_cursors.push(cursor);}
        }
        monitor.route_locations=routes_by_location(&policies);
        monitor.merge_descriptors=self.merges.read().iter().map(merge_routes).collect();
        monitor.route_cursor=0;monitor.merge_route_cursor=0;monitor.draining.retain(|k|!locations.contains(&k.location));monitor.retry.retain(|l,_|!locations.contains(l));
        self.demand_stalled.write().retain(|l,_|!locations.contains(l));
        self.demand_pressure_since.write().retain(|l,_|!locations.contains(l));
        self.offload_timed_out.write().retain(|l|!locations.contains(l));
    }
    pub fn new(mut policies:Vec<TierPolicy>)->Result<Self> {
        if policies.len()>4096 {return Err(DataFlowError::Invalid("tier route bound".into()));}
        let mut sources=HashSet::new();
        for policy in &policies {
            policy.source.validate()?;policy.target.validate()?;
            if policy.source==policy.target || policy.source.layout!=policy.target.layout || policy.low_percent>=policy.high_percent
                || policy.high_percent>100 || policy.batch_pages==0 || policy.batch_pages>crate::global_param::limits::DEFAULT_PAGE_WAVE || !sources.insert(policy.source.clone()) {
                return Err(DataFlowError::Invalid("tier watermark route or bounds".into()));
            }
        }
        // Visit the deepest tier first to prepare backups before upstream work.
        // Under real demand it can also release backed intermediate capacity.
        let mut depths=HashMap::new();
        for policy in &policies {
            let mut current=&policy.target;let mut seen=HashSet::new();let mut depth=0;
            seen.insert(&policy.source);
            while let Some(next)=policies.iter().find(|p|&p.source==current) {
                if !seen.insert(current) {return Err(DataFlowError::Invalid("tier route cycle".into()));}
                depth+=1;current=&next.target;
            }
            depths.insert(policy.source.clone(),depth);
        }
        policies.sort_by_key(|p|depths[&p.source]);
        let cursors=(0..policies.len()).map(|_|Default::default()).collect();
        let route_locations=routes_by_location(&policies);
        let default_timeout_ms = std::env::var("OMNI_FLOW_DATA_FLOW_OFFLOAD_TIMEOUT_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|&v| v <= crate::global_param::limits::MAX_OFFLOAD_EVICTION_TIMEOUT_MS)
            .unwrap_or(crate::global_param::limits::DEFAULT_OFFLOAD_EVICTION_TIMEOUT_MS);
        Ok(Self {
            policies:parking_lot::RwLock::new(policies),
            merges:parking_lot::RwLock::new(Vec::new()),
            demand_stalled:parking_lot::RwLock::new(HashMap::new()),
            offload_timeout_ms:std::sync::atomic::AtomicU64::new(default_timeout_ms),
            demand_pressure_since:parking_lot::RwLock::new(HashMap::new()),
            offload_timed_out:parking_lot::RwLock::new(HashSet::new()),
            monitor:Mutex::new(Monitor {route_locations,merge_descriptors:Vec::new(),pending:Vec::new(),cursors,merge_cursors:Vec::new(),route_cursor:0,merge_route_cursor:0,draining:HashSet::new(),retry:HashMap::new(),foreground_quiet_until:Instant::now()})
        })
    }
    /// Dynamic model registration extends this same monitor. Existing jobs and
    /// scan cursors survive insertion/reordering; no replacement queue/worker.
    pub fn add_policies(&self,additional:Vec<TierPolicy>)->Result<()> {
        self.add_policy_batch(additional,vec![])
    }
    pub fn add_merge_policies(&self,additional:Vec<LayoutMergePolicy>)->Result<()> {
        self.add_policy_batch(vec![],additional)
    }
    /// A model's merge and downstream routes become visible together. Failed
    /// validation must leave both route sets and their scan cursors unchanged.
    pub fn add_policy_batch(&self,additional:Vec<TierPolicy>,additional_merges:Vec<LayoutMergePolicy>)->Result<()> {
        let mut monitor=self.monitor.lock();let mut policies=self.policies.write();let mut merges=self.merges.write();
        let mut combined=policies.clone();
        for policy in additional {
            if let Some(existing)=combined.iter().find(|p|p.source==policy.source) {
                if existing!=&policy {return Err(DataFlowError::Invalid("registered tier route differs".into()));}
            } else {combined.push(policy);}
        }
        let validated=Self::new(combined)?;let new=validated.policies.into_inner();
        // Validate the whole transaction before publishing routes or cursors.
        // This is startup registration, not the maintenance hot path.
        let mut pending = Vec::<LayoutMergePolicy>::new();
        for policy in additional_merges {
            policy.validate()?;
            if let Some(existing)=merges.iter().chain(pending.iter()).find(|p|p.anchor()==policy.anchor()) {
                if existing!=&policy {return Err(DataFlowError::Invalid("registered layout merge route differs".into()));}
            } else {
                if merges.len()+pending.len()>=TIER_MAX_MERGE_ROUTES {return Err(DataFlowError::Exhausted("layout merge route bound".into()));}
                pending.push(policy);
            }
        }
        let mut cursors:HashMap<_,_>=policies.iter().map(|p|p.source.clone()).zip(std::mem::take(&mut monitor.cursors)).collect();
        monitor.cursors=new.iter().map(|p|cursors.remove(&p.source).unwrap_or_default()).collect();monitor.route_cursor=0;*policies=new;
        monitor.merge_cursors.extend((0..pending.len()).map(|_|Default::default()));
        merges.extend(pending);
        monitor.route_locations=routes_by_location(&policies);
        monitor.merge_descriptors=merges.iter().map(merge_routes).collect();
        Ok(())
    }
    /// Called from the service's existing maintenance tick. Only schedules;
    /// never copies bytes, waits for capacity or polls a hardware fence here.
    pub fn tick(&self,scheduler:&PhysicalTransfers)->Result<TierTick> {
        self.tick_with_foreground(scheduler,false)
    }
    pub fn tick_with_foreground(&self,scheduler:&PhysicalTransfers,foreground_active:bool)->Result<TierTick> {
        let Some(mut monitor)=self.monitor.try_lock() else {return Ok(TierTick::default());};
        let Monitor {route_locations,merge_descriptors,pending:tracked,cursors,merge_cursors,route_cursor,merge_route_cursor,draining,retry,foreground_quiet_until}=&mut *monitor;
        // A momentary gap between request phases is not idle time. Let the
        // foreground stay quiet for 500 ms before starting soft-pressure DMA.
        if foreground_active {*foreground_quiet_until=Instant::now()+crate::global_param::limits::TIER_FOREGROUND_QUIET_WINDOW;}
        let foreground_busy=foreground_active || Instant::now()<*foreground_quiet_until;
        let policies=self.policies.read();let merges=self.merges.read();
        // Reuse the original foreground job ledger. A watermark is only a
        // backup trigger; only an actual capacity waiter authorizes retirement.
        let needs={let state=scheduler.shared.state.lock();state_capacity_wave_needs(&state)};
        // Completion may have freed capacity before the waiting job retries.
        // Recheck availability outside the scheduler lock before retiring more.
        let mut demand=HashMap::<crate::memory::Location,usize>::new();
        for (location,need) in needs {
            if let Ok(usage)=scheduler.shared.store.pool_usage(&location) {
                match need.single {
                    Some(single_needed) if usage.available<single_needed=>{
                        let deficit=need.total.saturating_sub(usage.available).max(single_needed-usage.available);
                        demand.entry(location).and_modify(|current|*current=(*current).max(deficit)).or_insert(deficit);
                    },
                    Some(_) if usage.available<need.total=>{
                        let deficit=need.total-usage.available;
                        demand.entry(location).and_modify(|current|*current=(*current).max(deficit)).or_insert(deficit);
                    },
                    None=>{
                        let deficit=need.total.max(1);
                        demand.entry(location).and_modify(|current|*current=(*current).max(deficit)).or_insert(deficit);
                    },
                    _=>{}}
            }
        }
        // A full intermediate tier must make room before a demand offload can
        // reach it. Propagate pressure along registered routes, not watermarks.
        loop {
            let mut changed=false;
            for policy in policies.iter().filter(|p|p.watermark_enabled) {
                if let Some(&src_deficit)=demand.get(&policy.source.location) {
                    let target_avail=scheduler.shared.store.pool_usage(&policy.target.location)?.available;
                    let needed=src_deficit.min(policy.batch_pages).max(1);
                    if target_avail<needed {
                        let deficit=needed-target_avail;
                        let entry=demand.entry(policy.target.location.clone()).or_insert(0);
                        if *entry<deficit {*entry=deficit;changed=true;}
                    }
                }
            }
            for policy in merges.iter().filter(|p|p.watermark_enabled) {
                let src_deficit=policy.sources.iter().flatten()
                    .filter_map(|(_,source)|demand.get(&source.location).copied()).max().unwrap_or(0);
                if src_deficit>0 {
                    let mut target_avail = usize::MAX;
                    for (_, target) in &policy.targets {
                        target_avail = target_avail.min(scheduler.shared.store.pool_usage(&target.location)?.available);
                    }
                    let needed=src_deficit.min(policy.batch_pages).max(1);
                    if target_avail<needed {
                        let deficit=needed-target_avail;
                        // Propagate intermediate-tier demand to EVERY target member
                        // of the merge policy (not only `targets[0]`), because
                        // aligned downstream tier routes (e.g. Host -> SSD) schedule
                        // on the lexicographically smallest member location, which
                        // need not equal `targets[0]`.
                        for (_, target) in &policy.targets {
                            let entry=demand.entry(target.location.clone()).or_insert(0);
                            if *entry<deficit {*entry=deficit;changed=true;}
                        }
                    }
                }
            }
            if !changed {break;}
        }
        let mut report=TierTick::default();
        let now = Instant::now();
        let active_demand_anchors: HashSet<crate::memory::Location> = demand
            .keys()
            .map(|loc| Self::canonical_anchor(&scheduler.shared.store, loc))
            .collect();
        let recent_reclaim_grace = Duration::from_millis(500);
        let keep_anchors: HashSet<crate::memory::Location> = {
            let mut pressure = self.demand_pressure_since.write();
            pressure.retain(|anchor, (_, last_seen)| {
                active_demand_anchors.contains(anchor)
                    || (scheduler
                        .shared
                        .store
                        .pool_usage(anchor)
                        .is_ok_and(|u| u.available == 0)
                        && now.saturating_duration_since(*last_seen) < recent_reclaim_grace)
            });
            pressure.keys().cloned().collect()
        };
        self.offload_timed_out
            .write()
            .retain(|anchor| active_demand_anchors.contains(anchor) || keep_anchors.contains(anchor));
        let offload_timeout = self.offload_timeout();
        if let Some(timeout) = offload_timeout {
            let mut newly_timed_out = Vec::new();
            for anchor in &active_demand_anchors {
                let effective_timeout = self.effective_timeout_for_anchor(
                    anchor,
                    timeout,
                    &scheduler.shared.store,
                    &policies,
                    &merges,
                );
                let since = {
                    let mut pressure = self.demand_pressure_since.write();
                    let (first_seen, last_seen) = pressure.entry(anchor.clone()).or_insert((now, now));
                    *last_seen = now;
                    *first_seen
                };
                if now.saturating_duration_since(since) >= effective_timeout
                    && self.offload_timed_out.write().insert(anchor.clone())
                {
                    newly_timed_out.push(anchor.clone());
                }
            }
            if !newly_timed_out.is_empty() {
                let mut wake_locs = Vec::new();
                for anchor in &newly_timed_out {
                    // Cooperatively cancel tracked offload jobs on the timed-out
                    // source so queued/waiting offloads release source pins while
                    // in-flight physical DMA fences still drain safely.
                    for (token, src, _) in tracked.iter() {
                        if &Self::canonical_anchor(&scheduler.shared.store, src) == anchor {
                            let _ = scheduler.cancel(*token);
                        }
                    }
                    let members = scheduler.shared.store.aligned_locations(anchor).unwrap_or_default();
                    if members.is_empty() {
                        wake_locs.push(anchor.clone());
                    } else {
                        wake_locs.extend(members);
                    }
                }
                let upstream = collect_upstream_sources(&wake_locs, &policies, &merges);
                wake_locs.extend(upstream);
                scheduler.shared.events.reclaimable(&wake_locs);
            }
        }
        let mut running_soft: HashSet<(u64, u64)> = HashSet::new();
        if !tracked.is_empty() {
            let mut keep=Vec::with_capacity(tracked.len());
            let mut to_forget=Vec::new();
            // Aggregate per-source completion outcomes across the wave so a multi-page
            // failure advances backoff at most once per tick and any real progress clears retry.
            let mut completed_outcomes: HashMap<crate::memory::Location, (bool, Option<bool>)> = HashMap::new();
            let tokens:Vec<_>=tracked.iter().map(|(token,_,_)|*token).collect();
            let mut statuses=Vec::with_capacity(tokens.len());
            for chunk in tokens.chunks(TIER_TOKEN_CHUNK_SIZE) {
                statuses.extend(scheduler.status_batch(chunk)?);
            }
            for ((token,source,retire_source),status) in tracked.drain(..).zip(statuses) {
                match status {
                    TransferStatus::Failed {quarantined:true,..}=>{report.quarantined+=1;keep.push((token,source,retire_source));}
                    status if status.has_result()=>{
                        let is_failure = matches!(status, TransferStatus::Failed {..})
                            || (retire_source && matches!(status, TransferStatus::Complete {source_retired:false, retirement_error:Some(_), ..}));
                        let entry = completed_outcomes.entry(source).or_insert((false, None));
                        if is_failure {
                            entry.1 = Some(entry.1.map_or(retire_source, |prev| prev || retire_source));
                        } else if !matches!(status, TransferStatus::Cancelled | TransferStatus::Expired) {
                            entry.0 = true;
                        }
                        to_forget.push(token);report.retired+=1;
                    }
                    TransferStatus::WaitingCapacity if retire_source => {
                        let members = scheduler.shared.store.aligned_locations(&source).unwrap_or_default();
                        let still_needed = if members.is_empty() {
                            demand.contains_key(&source)
                        } else {
                            members.iter().any(|loc| demand.contains_key(loc))
                        };
                        if !still_needed {
                            let _ = scheduler.cancel(token);
                        }
                        keep.push((token, source, retire_source));
                    }
                    TransferStatus::Running | TransferStatus::CancelRequested if !retire_source => {
                        running_soft.insert((token.epoch, token.id));
                        keep.push((token, source, retire_source));
                    }
                    _=>keep.push((token,source,retire_source))}
            }
            for (source, (had_success, failed_for_demand)) in completed_outcomes {
                if had_success || failed_for_demand.is_none() {
                    retry.remove(&source);
                } else if let Some(for_demand) = failed_for_demand {
                    if let Some(policy)=policies.iter().find(|p|p.source.location==source) {defer(retry,&source,&policy.target.location,scheduler,for_demand);}
                    else if let Some(merge)=merges.iter().find(|p|p.sources.iter().any(|g|g[0].1.location==source)) {defer(retry,&source,&merge.target().location,scheduler,for_demand);}
                }
            }
            for chunk in to_forget.chunks(TIER_TOKEN_CHUNK_SIZE) {
                scheduler.forget_batch(chunk)?;
            }
            *tracked=keep;
        }
        // Schedule by canonical aligned physical group rather than raw per-component
        // policy entries so multi-layer models (e.g. 66-256 component policies across
        // 2 GPUs) never skip an entire GPU or starve `TIER_TICK_SCAN_BUDGET` across
        // non-canonical siblings. Always visit demand-blocked routes first.
        let mut canonical_indices: Vec<(usize, bool)> = Vec::new();
        for (idx, policy) in policies.iter().enumerate() {
            if !policy.watermark_enabled { continue; }
            let members = scheduler.shared.store.aligned_locations(&policy.source.location)?;
            if !members.is_empty() && members.iter().min() != Some(&policy.source.location) {
                continue;
            }
            let has_demand = if members.is_empty() {
                demand.contains_key(&policy.source.location)
            } else {
                members.iter().any(|loc| demand.contains_key(loc))
            };
            canonical_indices.push((idx, has_demand));
        }
        let mut visited_indices: Vec<usize> = canonical_indices
            .iter()
            .filter_map(|&(idx, has_demand)| has_demand.then_some(idx))
            .collect();
        let non_demand_total = canonical_indices.len().saturating_sub(visited_indices.len());
        let non_demand_budget = 64usize.saturating_sub(visited_indices.len()).min(non_demand_total);
        if !canonical_indices.is_empty() && non_demand_budget > 0 {
            let start = *route_cursor % canonical_indices.len();
            let mut added = 0usize;
            for step in 0..canonical_indices.len() {
                let (idx, has_demand) = canonical_indices[(start + step) % canonical_indices.len()];
                if !has_demand {
                    visited_indices.push(idx);
                    added += 1;
                    if added >= non_demand_budget { break; }
                }
            }
        }
        let canonical_routes = visited_indices.len().max(1);
        for &index in &visited_indices {
            let policy=&policies[index];let cursor=&mut cursors[index];
            let usage=scheduler.shared.store.pool_usage(&policy.source.location)?;
            let destination=scheduler.shared.store.pool_usage(&policy.target.location)?;
            if usage.page_bytes!=destination.page_bytes {return Err(DataFlowError::Invalid("tier pool page geometry differs".into()));}
            let used=usage.capacity-usage.available;
            // High/low hysteresis enables backups; it is not a request to
            // reduce occupancy. Only genuine allocation pressure frees sources.
            let members=scheduler.shared.store.aligned_locations(&policy.source.location)?;
            let demand_deficit=if members.is_empty() {
                demand.get(&policy.source.location).copied().unwrap_or(0)
            } else {
                members.iter().filter_map(|loc|demand.get(loc).copied()).max().unwrap_or(0)
            };
            let retire_source=demand_deficit>0;
            if usage.available > 0 {
                self.demand_stalled.write().remove(&policy.source.location);
            } else {
                let mut stalled = self.demand_stalled.write();
                if !Self::loc_is_stalled(&stalled, &policy.source.location) {
                    stalled.remove(&policy.source.location);
                }
            }
            if retire_source && destination.available == 0
                && Self::loc_is_stalled(&self.demand_stalled.read(), &policy.target.location)
            {
                // Downstream backup tier is full and proven demand-stalled; do
                // not submit futile offloads that pin pages on this source and
                // compete with direct L1 demand eviction.
                continue;
            }
            if retire_source
                && self.offload_timed_out.read().contains(&Self::canonical_anchor(&scheduler.shared.store, &policy.source.location))
            {
                // Demand offload timed out on this source: pause submitting new
                // offloads so foreground direct prefix-closure eviction is not
                // blocked by freshly pinned offload victims.
                continue;
            }
            if retry.get(&policy.source.location).is_some_and(|r|(!retire_source || r.for_demand) && Instant::now()<r.until && r.tickets.iter().all(|t|t.unchanged())) {continue;}
            if !retire_source && used<=usage.capacity*policy.low_percent as usize/100 {
                draining.remove(&policy.source);retry.remove(&policy.source.location);continue;
            }
            if used*100>=usage.capacity*policy.high_percent as usize {draining.insert(policy.source.clone());}
            if !retire_source && !draining.contains(&policy.source) {continue;}
            let group_routes=if members.is_empty() {None} else {
                // Only the canonical component schedules this physical group.
                if members.iter().min()!=Some(&policy.source.location) {continue;}
                let routes:Vec<_>=members.iter().filter_map(|location|route_locations.get(location).map(|index|&policies[*index])).map(|p|(p.source.clone(),p.target.clone())).collect();
                if routes.len()!=members.len() {continue;}
                Some(routes)
            };
            // Local Host -> File backups never read GPU memory/DMA. Check
            // every aligned member, not only the canonical scheduling anchor.
            // The existing bounded background lane still owns IO/backpressure.
            let local_host_file=group_routes.as_ref().map_or_else(
                ||local_host_file_backup(&policy.source,&policy.target),
                |routes|routes.iter().all(|(source,target)|local_host_file_backup(source,target)));
            if !retire_source && foreground_busy && usage.available>usage.capacity/10 && !local_host_file {
                report.deferred_foreground+=1;continue;
            }
            // Under active foreground saturation on Device pools (non-demand soft
            // watermark), avoid competing with foreground DMA/reclaim by capping
            // concurrent background Device offload concurrency when foreground is
            // active and no explicit capacity waiter demands retirement (`!retire_source`).
            let is_device_source = scheduler.shared.store.aligned_group_has_device(&policy.source.location);
            let has_handoff_protections = scheduler.shared.store.has_active_handoff_protections();
            if !retire_source && foreground_busy && is_device_source {
                let local_demand = demand.contains_key(&policy.source.location)
                    || members.iter().any(|loc| demand.contains_key(loc));
                if (local_demand || has_handoff_protections) && usage.available > 0 && usage.capacity > 8 {
                    report.deferred_foreground += 1;
                    continue;
                }
            }
            if retire_source {
                // Preempt unstarted/parked speculative soft-watermark backups on this
                // source so they cannot occupy `batch_pages` or park on a full target,
                // while letting already-`Running` DMA/NVMe backups finish and publish
                // cleanly instead of wasting in-flight writes.
                for (token, source, job_retire) in tracked.iter() {
                    if source == &policy.source.location && !*job_retire && !running_soft.contains(&(token.epoch, token.id)) {
                        let _ = scheduler.cancel(*token);
                    }
                }
            }
            let macro_enabled = scheduler.shared.store.macro_page_policy().enabled();
            let underway=tracked.iter().filter(|(_,source,job_retire)|source==&policy.source.location && (!retire_source || *job_retire)).count();
            let count=if retire_source {
                let floor = if !is_device_source {
                    policy.batch_pages.min(16).max(1)
                } else if usage.capacity >= 32 {
                    policy.batch_pages.min(8).max(1)
                } else if retry.contains_key(&policy.source.location) {
                    policy.batch_pages.min(4).max(1)
                } else {
                    1
                };
                let mut target_count=demand_deficit.max(floor).min(policy.batch_pages).max(1);
                if macro_enabled
                    && destination.available == 0
                    && policies.iter().any(|p| p.watermark_enabled && p.source == policy.target)
                    && tracked.iter().any(|(_, src, _)| src == &policy.target.location)
                {
                    // Target tier (e.g. Host) is full and actively draining to a
                    // deeper tier (e.g. SSD). Throttle upstream demand offload
                    // waves to 1 in macro mode so sibling GPUs (e.g. DCP=2) do not
                    // cannibalize each other's partially-offloaded macro blocks in Host.
                    target_count = 1;
                }
                target_count.saturating_sub(underway)
            } else {
                let effective_batch = if foreground_busy && is_device_source && has_handoff_protections {
                    policy.batch_pages.min(4)
                } else {
                    policy.batch_pages
                };
                let target_available = if let Some(routes) = &group_routes {
                    let mut min_avail = destination.available;
                    for (_, tgt) in routes {
                        min_avail = min_avail.min(scheduler.shared.store.pool_usage(&tgt.location)?.available);
                    }
                    min_avail
                } else {
                    destination.available
                };
                effective_batch.saturating_sub(underway).min(target_available)
            };
            if count==0 {continue;}
            // Across all routes, at most 1024 page records per maintenance tick.
            // LRU chooses the oldest eligible pages in this bounded scan window.
            let mut selected = if macro_enabled {
                let macro_candidates = scheduler.shared.store.macro_coherent_offload_candidates(
                    &policy.source,
                    &policy.target,
                    None,
                    None,
                    retire_source,
                    count + underway,
                );
                let state = scheduler.shared.state.lock();
                select_unclaimed(&state, &scheduler.shared.limits, macro_candidates, count, |page| (page.clone(), policy.target.clone()))
            } else {
                Vec::new()
            };
            let mut completed_cycle = cursor.finished();
            if selected.len() < count {
                let remaining = count - selected.len();
                let scan_budget = if retire_source {
                    TIER_TICK_SCAN_BUDGET.min(usage.capacity.max(1))
                } else {
                    (TIER_TICK_SCAN_BUDGET / canonical_routes).max(16)
                };
                let in_flight: Option<HashSet<u64, ahash::RandomState>> = if underway > 0 {
                    let state = scheduler.shared.state.lock();
                    Some(
                        state
                            .targets
                            .keys()
                            .filter(|(_, target_key)| target_key == &policy.target)
                            .map(|(page, _)| page.page_id)
                            .collect(),
                    )
                } else {
                    None
                };
                let had_cursor_offset = cursor.is_mid_scan();
                let mut fallback = scheduler.shared.store.idle_pages_missing_filtered(
                    &policy.source,
                    (!retire_source).then_some(&policy.target),
                    macro_enabled,
                    in_flight.as_ref(),
                    remaining + underway,
                    scan_budget,
                    cursor,
                );
                completed_cycle |= cursor.finished();
                if retire_source && fallback.len() < remaining && had_cursor_offset && cursor.finished() {
                    let wrapped_more = scheduler.shared.store.idle_pages_missing_filtered(
                        &policy.source,
                        None,
                        macro_enabled,
                        in_flight.as_ref(),
                        (remaining + underway).saturating_sub(fallback.len()),
                        scan_budget,
                        cursor,
                    );
                    completed_cycle |= cursor.finished();
                    for page in wrapped_more {
                        if !fallback.contains(&page) {
                            fallback.push(page);
                        }
                    }
                }
                if !selected.is_empty() {
                    fallback.retain(|page| !selected.contains(page));
                }
                let extra = {let state=scheduler.shared.state.lock();select_unclaimed(&state,&scheduler.shared.limits,fallback,remaining,|page|(page.clone(),policy.target.clone()))};
                selected.extend(extra);
            }
            let plans:Vec<_>=selected.into_iter()
                .map(|page|TransferPlan {page,source:policy.source.clone(),target:policy.target.clone(),kind:TransferKind::Offload,retire_source,queue_timeout:if retire_source {offload_timeout} else {None}}).collect();
            if plans.is_empty(){
                // A bounded partial scan has not proved this route idle, and active
                // in-flight offloads (`underway > 0`) may temporarily hide tail ancestors
                // via `PrefixTailOnly` + `in_flight_pages`. Exponential backoff belongs
                // only to a full miss with zero underway offloads.
                if completed_cycle && underway == 0 {
                    defer(retry,&policy.source.location,&policy.target.location,scheduler,retire_source);
                    if retire_source && usage.available == 0 {
                        let tickets = Self::stall_tickets(scheduler, &policy.source.location);
                        let newly_stalled = {
                            let mut stalled = self.demand_stalled.write();
                            let was_stalled = Self::loc_is_stalled(&stalled, &policy.source.location);
                            stalled.insert(policy.source.location.clone(), tickets);
                            !was_stalled
                        };
                        if newly_stalled {
                            let stalled_locs = if members.is_empty() {
                                vec![policy.source.location.clone()]
                            } else {
                                members.clone()
                            };
                            let upstream = collect_upstream_sources(&stalled_locs, &policies, &merges);
                            if upstream.is_empty() {
                                scheduler.shared.events.notify();
                            } else {
                                scheduler.shared.events.reclaimable(&upstream);
                            }
                        }
                    }
                }
                continue;
            }
            self.demand_stalled.write().remove(&policy.source.location);
            let submitted=if let Some(routes)=group_routes {scheduler.submit_tier_groups(plans,routes)} else {scheduler.submit_batch(plans)};
            match submitted {
                Ok(tokens)=>{retry.remove(&policy.source.location);report.queued+=tokens.len();tracked.extend(tokens.into_iter().map(|t|(t,policy.source.location.clone(),retire_source)));}
                Err(DataFlowError::Busy(_)|DataFlowError::Exhausted(_))=>defer(retry,&policy.source.location,&policy.target.location,scheduler,retire_source),
                Err(error)=>return Err(error)}
        }
        if !canonical_indices.is_empty() {
            *route_cursor = (*route_cursor + non_demand_budget.max(1)) % canonical_indices.len();
        }
        let merge_routes=merges.len().min(16);
        for step in 0..merge_routes {
            let index=(*merge_route_cursor+step)%merges.len();
            let policy=&merges[index];let cursor=&mut merge_cursors[index];
            if !policy.watermark_enabled {continue;}
            let (source_index, usage) = policy
                .sources
                .iter()
                .enumerate()
                .map(|(i, group)| {
                    let usage = scheduler.shared.store.pool_usage(&group[0].1.location)?;
                    let group_demand = group
                        .iter()
                        .filter_map(|(_, src)| demand.get(&src.location).copied())
                        .max()
                        .unwrap_or(0);
                    Ok((i, usage, group_demand))
                })
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .max_by_key(|(_, usage, group_demand)| {
                    (*group_demand > 0, *group_demand, usage.capacity - usage.available)
                })
                .map(|(i, usage, _)| (i, usage))
                .unwrap();
            let anchor=&policy.sources[source_index][0].1;let target=policy.target();
            let used=usage.capacity-usage.available;
            let demand_deficit=policy.sources.iter().flatten()
                .filter_map(|(_,source)|demand.get(&source.location).copied()).max().unwrap_or(0);
            let retire_source=demand_deficit>0;
            if usage.available > 0 {
                self.demand_stalled.write().remove(&anchor.location);
            } else {
                let mut stalled = self.demand_stalled.write();
                if !Self::loc_is_stalled(&stalled, &anchor.location) {
                    stalled.remove(&anchor.location);
                }
            }
            if retry.get(&anchor.location).is_some_and(|r|(!retire_source || r.for_demand) && Instant::now()<r.until && r.tickets.iter().all(|t|t.unchanged())) {continue;}
            if !retire_source && used<=usage.capacity*policy.low_percent as usize/100 {draining.remove(anchor);retry.remove(&anchor.location);continue;}
            if used*100>=usage.capacity*policy.high_percent as usize {draining.insert(anchor.clone());}
            if !retire_source && !draining.contains(anchor) {continue;}
            if !retire_source && foreground_busy && usage.available>usage.capacity/10 {report.deferred_foreground+=1;continue;}
            let is_device_merge = scheduler.shared.store.aligned_group_has_device(&anchor.location);
            let has_handoff_protections = scheduler.shared.store.has_active_handoff_protections();
            if !retire_source && foreground_busy && is_device_merge {
                let local_demand = policy.sources.iter().flatten().any(|(_, src)| demand.contains_key(&src.location));
                if (local_demand || has_handoff_protections) && usage.available > 0 && usage.capacity > 8 {
                    report.deferred_foreground += 1;
                    continue;
                }
            }
            if retire_source {
                if self.offload_timed_out.read().contains(&Self::canonical_anchor(&scheduler.shared.store, &anchor.location)) {
                    continue;
                }
                for (token, source, job_retire) in tracked.iter() {
                    if source == &anchor.location && !*job_retire && !running_soft.contains(&(token.epoch, token.id)) {
                        let _ = scheduler.cancel(*token);
                    }
                }
            }
            let underway=tracked.iter().filter(|(_,source,job_retire)|source==&anchor.location && (!retire_source || *job_retire)).count();
            let count=if retire_source {
                let floor = if usage.capacity >= 32 {
                    policy.batch_pages.min(8).max(1)
                } else {
                    1
                };
                let target_count=demand_deficit.max(floor).min(policy.batch_pages).max(1);
                target_count.saturating_sub(underway)
            } else {
                let effective_batch = if foreground_busy && is_device_merge && has_handoff_protections {
                    policy.batch_pages.min(4)
                } else {
                    policy.batch_pages
                };
                let mut min_avail = usize::MAX;
                for (_, tgt) in &policy.targets {
                    min_avail = min_avail.min(scheduler.shared.store.pool_usage(&tgt.location)?.available);
                }
                effective_batch.saturating_sub(underway).min(min_avail)
            };
            if count==0 {continue;}
            let macro_enabled = scheduler.shared.store.macro_page_policy().enabled();
            let mut candidates = if macro_enabled {
                let mut macro_candidates = scheduler.shared.store.macro_coherent_offload_candidates(
                    anchor,
                    target,
                    Some(policy.targets[0].0.as_str()),
                    Some((
                        policy.template.parameter.as_ref(),
                        policy.template.revision.as_ref(),
                        policy.template.schema.as_ref(),
                        policy.sources[source_index][0].0.as_str(),
                    )),
                    retire_source,
                    count + underway,
                );
                for group in policy.sources.iter().enumerate().filter(|(i,_)|*i!=source_index).map(|(_,group)|group) {
                    macro_candidates.retain(|p|scheduler.shared.store.is_idle_replica(&policy.page(&group[0].0,p.page_id),&group[0].1)
                        || scheduler.shared.store.ready_bytes(&policy.page(&policy.targets[0].0,p.page_id),target).is_ok());
                }
                let state = scheduler.shared.state.lock();
                select_unclaimed(&state, &scheduler.shared.limits, macro_candidates, count, |page| (policy.page(&policy.targets[0].0, page.page_id), target.clone()))
            } else {
                Vec::new()
            };
            let mut completed_cycle = cursor.finished();
            if candidates.len() < count {
                let remaining = count - candidates.len();
                let in_flight: Option<HashSet<u64, ahash::RandomState>> = if underway > 0 {
                    let state = scheduler.shared.state.lock();
                    Some(
                        state
                            .targets
                            .keys()
                            .filter(|(_, target_key)| target_key == target)
                            .map(|(page, _)| page.page_id)
                            .collect(),
                    )
                } else {
                    None
                };
                let merge_budget = if retire_source {
                    TIER_TICK_SCAN_BUDGET.min(usage.capacity.max(1))
                } else {
                    TIER_MERGE_SCAN_BUDGET
                };
                let had_cursor_offset = cursor.is_mid_scan();
                let sibling_groups: Vec<&[(String, ReplicaKey)]> = policy
                    .sources
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != source_index)
                    .map(|(_, group)| group.as_slice())
                    .collect();
                let anchor_component = policy.sources[source_index][0].0.as_str();
                let target_component = policy.targets[0].0.as_str();
                let merge_accept = |page: &PageIdentity| -> bool {
                    page.parameter == policy.template.parameter
                        && page.revision == policy.template.revision
                        && page.schema == policy.template.schema
                        && page.component.as_ref() == anchor_component
                        && !candidates.contains(page)
                        && sibling_groups.iter().all(|group| {
                            scheduler
                                .shared
                                .store
                                .is_idle_replica(&policy.page(&group[0].0, page.page_id), &group[0].1)
                                || scheduler
                                    .shared
                                    .store
                                    .ready_bytes(&policy.page(target_component, page.page_id), target)
                                    .is_ok()
                        })
                };
                let mut fallback = scheduler.shared.store.idle_pages_missing_matching(
                    anchor,
                    (!retire_source).then_some(target),
                    macro_enabled,
                    in_flight.as_ref(),
                    remaining + underway,
                    merge_budget,
                    cursor,
                    &merge_accept,
                );
                completed_cycle |= cursor.finished();
                if retire_source && fallback.len() < remaining && had_cursor_offset && cursor.finished() {
                    let wrapped_more = scheduler.shared.store.idle_pages_missing_matching(
                        anchor,
                        None,
                        macro_enabled,
                        in_flight.as_ref(),
                        (remaining + underway).saturating_sub(fallback.len()),
                        merge_budget,
                        cursor,
                        &merge_accept,
                    );
                    completed_cycle |= cursor.finished();
                    for page in wrapped_more {
                        if !fallback.contains(&page) {
                            fallback.push(page);
                        }
                    }
                }
                let extra = {let state=scheduler.shared.state.lock();select_unclaimed(&state,&scheduler.shared.limits,fallback,remaining,
                    |page|(policy.page(&policy.targets[0].0,page.page_id),target.clone()))};
                candidates.extend(extra);
                // If a demanding rank has zero mergeable pages left, check for
                // permanently unmergeable single-rank orphans (absent on at least
                // one sibling TP rank and unbacked on target) so demand never
                // deadlocks waiting for a merge that can never complete.
                if retire_source && candidates.is_empty() && !sibling_groups.is_empty() {
                    let mut orphan_cursor = Default::default();
                    let orphan_accept = |page: &PageIdentity| -> bool {
                        page.parameter == policy.template.parameter
                            && page.revision == policy.template.revision
                            && page.schema == policy.template.schema
                            && page.component.as_ref() == anchor_component
                            && !scheduler
                                .shared
                                .store
                                .has_ready_replica(&policy.page(target_component, page.page_id), target)
                            && sibling_groups.iter().any(|group| {
                                !scheduler
                                    .shared
                                    .store
                                    .has_replica_entry(&policy.page(&group[0].0, page.page_id), &group[0].1)
                            })
                    };
                    let orphans = scheduler.shared.store.idle_pages_missing_matching(
                        anchor,
                        None,
                        macro_enabled,
                        in_flight.as_ref(),
                        remaining + underway,
                        usage.capacity.max(1),
                        &mut orphan_cursor,
                        orphan_accept,
                    );
                    let extra_orphans = {
                        let state = scheduler.shared.state.lock();
                        select_unclaimed(&state, &scheduler.shared.limits, orphans, remaining, |page| {
                            (policy.page(target_component, page.page_id), target.clone())
                        })
                    };
                    candidates.extend(extra_orphans);
                }
            }
            if candidates.is_empty(){
                if completed_cycle && underway == 0 {
                    defer(retry,&anchor.location,&target.location,scheduler,retire_source);
                    if retire_source && usage.available == 0 {
                        let tickets = Self::stall_tickets(scheduler, &anchor.location);
                        let newly_stalled = {
                            let mut stalled = self.demand_stalled.write();
                            let was_stalled = Self::loc_is_stalled(&stalled, &anchor.location);
                            stalled.insert(anchor.location.clone(), tickets);
                            !was_stalled
                        };
                        if newly_stalled {
                            let mut stalled_locs = scheduler.shared.store.aligned_locations(&anchor.location).unwrap_or_default();
                            if stalled_locs.is_empty() {
                                stalled_locs.push(anchor.location.clone());
                            }
                            let upstream = collect_upstream_sources(&stalled_locs, &policies, &merges);
                            if upstream.is_empty() {
                                scheduler.shared.events.notify();
                            } else {
                                scheduler.shared.events.reclaimable(&upstream);
                            }
                        }
                    }
                }
                continue;
            }
            self.demand_stalled.write().remove(&anchor.location);
            match scheduler.submit_layout_merges(candidates,policy,anchor,&merge_descriptors[index],retire_source,if retire_source {offload_timeout} else {None}) {
                Ok(tokens)=>{retry.remove(&anchor.location);report.queued+=tokens.len();tracked.extend(tokens.into_iter().map(|t|(t,anchor.location.clone(),retire_source)));}
                Err(DataFlowError::Busy(_)|DataFlowError::Exhausted(_))=>defer(retry,&anchor.location,&target.location,scheduler,retire_source),
                Err(error)=>return Err(error)}
        }
        if !merges.is_empty() {*merge_route_cursor=(*merge_route_cursor+merge_routes)%merges.len();}
        report.pending=tracked.len();Ok(report)
    }
}

impl PhysicalTransfers {
    fn submit_tier_groups(&self,plans:Vec<TransferPlan>,routes:Vec<(ReplicaKey,ReplicaKey)>)->Result<Vec<TransferToken>> {
        if routes.is_empty() || routes.len()>TIER_MAX_COMPONENT_GROUP_ROUTES {return Err(DataFlowError::Invalid("tier component group bound".into()));}
        let mut bytes=0usize;
        for (source,target) in &routes {
            let source_bytes=self.shared.store.pool_usage(&source.location)?.page_bytes;
            if source.layout!=target.layout || source_bytes!=self.shared.store.pool_usage(&target.location)?.page_bytes {return Err(DataFlowError::Invalid("tier group geometry".into()));}
            bytes=bytes.checked_add(source_bytes).ok_or_else(||DataFlowError::Exhausted("tier group bytes".into()))?;
        }
        if bytes>self.shared.limits.max_active_bytes {return Err(DataFlowError::Exhausted("tier group active bytes".into()));}
        let mut pending=self.prepare_batch(plans)?;
        for item in &mut pending {
            let old=std::mem::replace(&mut item.plan,WorkPlan::Reshard(super::super::replicas::ReshardRequest {sources:vec![],targets:vec![]}));
            let WorkPlan::Copy(anchor)=old else {unreachable!()};
            item.plan=WorkPlan::TierGroup(work::TierGroup {anchor,routes:routes.clone(),merge:None,source_anchors:Vec::new(),capacity_retry:Mutex::new(None)});item.bytes=bytes;
        }
        let tokens=self.enqueue(&mut self.shared.state.lock(),&mut pending,false)?;
        self.shared.events.notify();Ok(tokens)
    }
    fn submit_layout_merges(&self,pages:Vec<PageIdentity>,policy:&LayoutMergePolicy,anchor_source:&ReplicaKey,routes:&[(ReplicaKey,ReplicaKey)],retire_source:bool,queue_timeout:Option<Duration>)->Result<Vec<TransferToken>> {
        let bytes=policy.sources.iter().flatten().chain(policy.targets.iter()).try_fold(0usize,|total,(_,key)|
            total.checked_add(self.shared.store.pool_usage(&key.location)?.page_bytes).ok_or_else(||DataFlowError::Exhausted("layout merge byte budget".into())))?;
        if bytes>self.shared.limits.max_active_bytes {return Err(DataFlowError::Exhausted("layout merge exceeds active byte budget".into()));}
        let mut pending=pages.into_iter().map(|page| {
            let request=policy.request(page.page_id);
            let anchor=TransferPlan {page,source:anchor_source.clone(),target:policy.target().clone(),kind:TransferKind::Offload,retire_source,queue_timeout};
            Pending {plan:WorkPlan::TierGroup(work::TierGroup {anchor,routes:routes.to_vec(),merge:Some(request),
                source_anchors:policy.sources.iter().map(|g|g[0].1.clone()).collect(),capacity_retry:Mutex::new(None)}),bytes,waiting_for:None,after:Vec::new(),frontier:Vec::new()}
        }).collect::<Vec<_>>();
        let tokens=self.enqueue(&mut self.shared.state.lock(),&mut pending,false)?;self.shared.events.notify();Ok(tokens)
    }
}
fn set_tier_group_capacity_retry(shared: &Shared, work: &work::TierGroup, targets: &[ReplicaKey]) {
    let now = Instant::now();
    let mut wake_at = shared.store.earliest_handoff_protection_deadline().map(|deadline| {
        deadline
            .max(now + Duration::from_millis(20))
            .min(now + Duration::from_millis(250))
    });
    if wake_at.is_none() {
        let tiers = shared
            .tier_routes
            .lock()
            .as_ref()
            .and_then(std::sync::Weak::upgrade);
        let any_terminal = targets.iter().any(|target| {
            !tiers
                .as_ref()
                .is_some_and(|tiers| tiers.has_downstream_route(target, &shared.store))
        });
        if any_terminal {
            wake_at = Some(now + Duration::from_millis(200));
        }
    }
    if let Some(at) = wake_at {
        let mut retry = work.capacity_retry.lock();
        *retry = Some(retry.map_or(at, |existing| existing.min(at)));
    }
}
fn tier_group_is_unmergeable_orphan(store: &ReplicaStore, work: &work::TierGroup) -> bool {
    if !work.anchor.retire_source || work.source_anchors.len() < 2 {
        return false;
    }
    let Some(request) = &work.merge else {
        return false;
    };
    if store.has_ready_replica(&work.anchor.page, &work.anchor.target) {
        return false;
    }
    work.source_anchors.iter().any(|src| {
        request
            .sources
            .iter()
            .find(|(_, key)| key == src)
            .is_some_and(|(page, key)| !store.has_replica_entry(page, key))
    })
}
fn tier_group_has_cold_backup(store: &ReplicaStore, work: &work::TierGroup) -> bool {
    if !work.anchor.retire_source || store.has_ready_replica(&work.anchor.page, &work.anchor.target) {
        return false;
    }
    let mut source_members: Vec<crate::memory::Location> = Vec::new();
    if work.merge.is_some() && !work.source_anchors.is_empty() {
        for src in &work.source_anchors {
            if let Ok(members) = store.aligned_locations(&src.location) {
                source_members.extend(members);
            } else {
                source_members.push(src.location.clone());
            }
        }
    } else if let Ok(members) = store.aligned_locations(&work.anchor.source.location) {
        source_members.extend(members);
    }
    if let Some(request) = &work.merge {
        !request.targets.is_empty()
            && request.targets.iter().all(|(page, target_key)| {
                let aligned_target_members = store
                    .aligned_locations(&target_key.location)
                    .map(|members| members.len())
                    .unwrap_or(0);
                store.has_cold_backup_at_or_below(
                    page,
                    &work.anchor.source,
                    target_key,
                    &source_members,
                    aligned_target_members,
                )
            })
    } else {
        let aligned_target_members = store
            .aligned_locations(&work.anchor.target.location)
            .map(|members| members.len())
            .unwrap_or(0);
        store.has_cold_backup_at_or_below(
            &work.anchor.page,
            &work.anchor.source,
            &work.anchor.target,
            &source_members,
            aligned_target_members,
        )
    }
}

async fn run_single_group(shared:&Shared,id:u64,mut pending:Pending)->(u64,Pending,Event,Option<Outcome>) {
    let WorkPlan::TierGroup(work)=&pending.plan else {unreachable!()};
    *work.capacity_retry.lock() = None;
    if shared.state.lock().jobs[&id].cancelled() {
        return (id, pending, Event::AbortConfirmed, Some(Outcome::Cancelled));
    }
    let started=Instant::now();
    let already_on_target = shared.store.has_ready_replica(&work.anchor.page, &work.anchor.target);
    // If this is a retirement-only trigger whose page is already backed on a
    // strictly colder local tier (e.g. SSD/File after Host spilled it), retire
    // the source directly without allocating a Host slot or copying it back up.
    let is_orphan_retire = !tier_group_has_cold_backup(&shared.store, work)
        && tier_group_is_unmergeable_orphan(&shared.store, work);
    if is_orphan_retire || tier_group_has_cold_backup(&shared.store, work) {
        if !shared.state.lock().jobs.get_mut(&id).unwrap().admit_publication() {
            return (id, pending, Event::AbortConfirmed, Some(Outcome::Cancelled));
        }
        let src_alloc = if let Some(request) = &work.merge {
            work.source_anchors
                .iter()
                .find_map(|source| {
                    let page = &request.sources.iter().find(|(_, key)| key == source)?.0;
                    shared.store.acquire(page, source).ok().map(|lease| lease.allocation().clone())
                })
                .ok_or_else(|| DataFlowError::NotFound("tier source replica absent".into()))
        } else {
            shared
                .store
                .acquire(&work.anchor.page, &work.anchor.source)
                .map(|lease| lease.allocation().clone())
        };
        let retire = !shared.state.lock().jobs[&id].cancelled();
        let mut source_retired = retire;
        let mut error = None;
        if retire {
            if let Some(request) = &work.merge {
                for source in &work.source_anchors {
                    let page = request.sources.iter().find(|(_, key)| key == source).unwrap().0.clone();
                    if is_orphan_retire {
                        match shared.store.evict(&page, source).await {
                            Ok(()) | Err(DataFlowError::NotFound(_)) => {}
                            Err(err) => {
                                source_retired = false;
                                error = Some(err.to_string());
                                break;
                            }
                        }
                    } else {
                        match shared
                            .store
                            .retire_offloaded_source_pages(std::slice::from_ref(&page), source)
                            .await
                            .pop()
                        {
                            Some(crate::global_param::replicas::OffloadRetirement::Retired) => {}
                            Some(crate::global_param::replicas::OffloadRetirement::DeferredPartialMacro) => {
                                source_retired = false;
                                error = Some("deferred partial macro without new backup progress".into());
                            }
                            Some(crate::global_param::replicas::OffloadRetirement::Failed(msg)) => {
                                if !msg.contains("not found") {
                                    source_retired = false;
                                    error = Some(msg);
                                    break;
                                }
                            }
                            None => {}
                        }
                    }
                }
            } else {
                match shared
                    .store
                    .retire_offloaded_source_pages(
                        std::slice::from_ref(&work.anchor.page),
                        &work.anchor.source,
                    )
                    .await
                    .pop()
                {
                    Some(crate::global_param::replicas::OffloadRetirement::Retired) => {}
                    Some(crate::global_param::replicas::OffloadRetirement::DeferredPartialMacro) => {
                        source_retired = false;
                        error = Some("deferred partial macro without new backup progress".into());
                    }
                    Some(crate::global_param::replicas::OffloadRetirement::Failed(msg)) => {
                        source_retired = false;
                        error = Some(msg);
                    }
                    None => {}
                }
            }
        }
        let allocation = match src_alloc {
            Ok(alloc) => alloc,
            Err(err) => {
                return (id, pending, Event::AbortConfirmed, Some(Outcome::from_error(err)));
            }
        };
        return (
            id,
            pending,
            Event::CommitConfirmed,
            Some(Outcome::Complete {
                allocation,
                source_retired: retire && source_retired && error.is_none(),
                retirement_error: error,
            }),
        );
    }
    let copied_new = !already_on_target;
    let result=omni_native_runtime::task::catch_unwind(async {if let Some(request)=&work.merge {
        shared.store.reshard_with_gate(request,||shared.state.lock().jobs.get_mut(&id).unwrap().admit_publication()).await
    } else {shared.store.copy_aligned_with_gate(&work.anchor.page,&work.anchor.source,&work.routes,
        ||shared.state.lock().jobs.get_mut(&id).unwrap().admit_publication()).await}}).await
        .unwrap_or_else(|_|Err(DataFlowError::Quarantined("tier copy execution unwound".into())));
    let copy_ms=started.elapsed().as_secs_f64()*1000.0;
    let (event,outcome)=match result {
        Ok(leases)=>{
            let allocation=leases.iter().find(|l|l.allocation().location==work.anchor.target.location).unwrap().allocation().clone();
            drop(leases);
            let retire=work.anchor.retire_source && !shared.state.lock().jobs[&id].cancelled();
            let mut source_retired = retire;
            let mut error=None;
            if retire {
                if let Some(request)=&work.merge {
                    for source in &work.source_anchors {
                        let page=request.sources.iter().find(|(_,key)|key==source).unwrap().0.clone();
                        match shared.store.retire_offloaded_source_pages(std::slice::from_ref(&page), source).await.pop() {
                            Some(crate::global_param::replicas::OffloadRetirement::Retired) => {}
                            Some(crate::global_param::replicas::OffloadRetirement::DeferredPartialMacro) => {
                                source_retired = false;
                                if copied_new {
                                    shared.events.allocated();
                                } else {
                                    error = Some("deferred partial macro without new backup progress".into());
                                }
                            }
                            Some(crate::global_param::replicas::OffloadRetirement::Failed(msg)) => {
                                if !msg.contains("not found") {
                                    source_retired = false;
                                    error = Some(msg);
                                    break;
                                }
                            }
                            None => {}
                        }
                    }
                } else {
                    match shared.store.retire_offloaded_source_pages(std::slice::from_ref(&work.anchor.page), &work.anchor.source).await.pop() {
                        Some(crate::global_param::replicas::OffloadRetirement::Retired) => {}
                        Some(crate::global_param::replicas::OffloadRetirement::DeferredPartialMacro) => {
                            source_retired = false;
                            if copied_new {
                                shared.events.allocated();
                            } else {
                                // Zero new backup bytes were produced and retirement still
                                // deferred; surface a retirement error so `TierMaintenance`
                                // applies exponential backoff instead of spin-looping.
                                error = Some("deferred partial macro without new backup progress".into());
                            }
                        }
                        Some(crate::global_param::replicas::OffloadRetirement::Failed(msg)) => {
                            source_retired = false;
                            error = Some(msg);
                        }
                        None => {}
                    }
                }
            }
            (Event::CommitConfirmed,Some(Outcome::Complete {allocation,source_retired:retire&&source_retired&&error.is_none(),retirement_error:error}))
        }
        Err(DataFlowError::Capacity(reason))=>{
            if work.anchor.retire_source && !shared.state.lock().jobs[&id].cancelled() {
                let targets=work.routes.iter().map(|(_,target)|target.clone()).collect::<HashSet<_>>().into_iter().collect::<Vec<_>>();
                worker::reclaim_transfer_capacity(shared,&targets,std::slice::from_ref(&work.anchor.page)).await;
                let avail = targets
                    .iter()
                    .map(|target| shared.store.pool_usage(&target.location).map_or(0, |u| u.available))
                    .min()
                    .unwrap_or(0);
                if avail == 0 {
                    set_tier_group_capacity_retry(shared, work, &targets);
                }
                (Event::CapacityUnavailable,None)
            } else {
                // Speculative soft-watermark offload never evicts a full target
                // tier and must abort instead of parking on `capacity_event`
                // and occupying `batch_pages` ahead of future demand retirement.
                (Event::AbortConfirmed,Some(Outcome::from_error(DataFlowError::Capacity(reason))))
            }
        },
        Err(DataFlowError::DeviceCapacity(ticket))=>{pending.waiting_for=Some(vec![ticket]);(Event::CapacityUnavailable,None)},
        Err(error @ (DataFlowError::NotFound(_) | DataFlowError::Busy(_)))=>{
            (Event::AbortConfirmed,Some(Outcome::from_error(error)))
        },
        Err(error)=>{
            if crate::util::ttft_diagnostics_enabled() {
                eprintln!("[ttft.v2.watermark.error] page={} error={error}",work.anchor.page.page_id);
            }
            (if matches!(error,DataFlowError::Quarantined(_)) {Event::CompletionUnknown} else {Event::AbortConfirmed},Some(Outcome::from_error(error)))
        }};
    if crate::util::ttft_diagnostics_enabled() {
        eprintln!("[ttft.v2.watermark.job] copy_ms={copy_ms:.3} total_ms={:.3} result={event:?} components={}",started.elapsed().as_secs_f64()*1000.0,work.routes.len());
    }
    (id,pending,event,outcome)
}

pub(super) async fn run_group(shared:&Shared,mut wave:Vec<(u64,Pending)>)->worker::Finished {
    if wave.len()<=1 {
        let (id,pending)=wave.pop().unwrap();
        return vec![run_single_group(shared,id,pending).await];
    }
    let (cancelled_jobs, active_wave): (Vec<_>, Vec<_>) = {
        let state = shared.state.lock();
        wave.into_iter().partition(|(id, _)| state.jobs[id].cancelled())
    };
    if !cancelled_jobs.is_empty() {
        let mut finished: worker::Finished = cancelled_jobs
            .into_iter()
            .map(|(id, pending)| (id, pending, Event::AbortConfirmed, Some(Outcome::Cancelled)))
            .collect();
        if !active_wave.is_empty() {
            finished.extend(Box::pin(run_group(shared, active_wave)).await);
        }
        return finished;
    }
    let wave = active_wave;
    // Split out any retire-only jobs already backed on a strictly colder tier
    // (e.g. SSD/File after Host spilled them) so they retire directly without
    // allocating Host slots or copying data back up from GPU to Host.
    let (direct_retire_jobs, batch_wave): (Vec<_>, Vec<_>) = wave.into_iter().partition(|(_, pending)| {
        let WorkPlan::TierGroup(work) = &pending.plan else { return false; };
        tier_group_has_cold_backup(&shared.store, work)
    });
    if !direct_retire_jobs.is_empty() {
        let mut finished = Vec::with_capacity(direct_retire_jobs.len() + batch_wave.len());
        let (non_merge_direct, merge_direct): (Vec<_>, Vec<_>) =
            direct_retire_jobs.into_iter().partition(|(_, pending)| {
                matches!(&pending.plan, WorkPlan::TierGroup(work) if work.merge.is_none())
            });
        for (id, pending) in merge_direct {
            finished.push(run_single_group(shared, id, pending).await);
        }
        if non_merge_direct.len() <= 1 {
            for (id, pending) in non_merge_direct {
                finished.push(run_single_group(shared, id, pending).await);
            }
        } else {
            // Group already-backed direct retirements by source anchor so all pages
            // retire in ONE atomic `retire_offloaded_source_pages` transaction instead
            // of N serial single-page metadata withdrawals + frees.
            let mut by_source: Vec<(ReplicaKey, Vec<(u64, Pending)>)> = Vec::new();
            for (id, pending) in non_merge_direct {
                let source = {
                    let WorkPlan::TierGroup(work) = &pending.plan else { unreachable!() };
                    work.anchor.source.clone()
                };
                if let Some((_, group)) = by_source.iter_mut().find(|(src, _)| src == &source) {
                    group.push((id, pending));
                } else {
                    by_source.push((source, vec![(id, pending)]));
                }
            }
            for (source, group) in by_source {
                let mut admitted_jobs: Vec<(u64, Pending, Result<Allocation>, bool)> =
                    Vec::with_capacity(group.len());
                let mut retire_indices = Vec::with_capacity(group.len());
                let mut retire_pages = Vec::with_capacity(group.len());
                for (id, pending) in group {
                    let WorkPlan::TierGroup(work) = &pending.plan else { unreachable!() };
                    *work.capacity_retry.lock() = None;
                    let admitted = {
                        let mut state = shared.state.lock();
                        let job = state.jobs.get_mut(&id).unwrap();
                        !job.cancelled() && job.admit_publication()
                    };
                    if !admitted {
                        finished.push((id, pending, Event::AbortConfirmed, Some(Outcome::Cancelled)));
                        continue;
                    }
                    let src_alloc = shared
                        .store
                        .acquire(&work.anchor.page, &source)
                        .map(|lease| lease.allocation().clone());
                    let retire = !shared.state.lock().jobs[&id].cancelled();
                    let idx = admitted_jobs.len();
                    if retire {
                        retire_indices.push(idx);
                        retire_pages.push(work.anchor.page.clone());
                    }
                    admitted_jobs.push((id, pending, src_alloc, retire));
                }
                let mut retired_flags: Vec<bool> = admitted_jobs.iter().map(|(_, _, _, r)| *r).collect();
                let mut retire_errors: Vec<Option<String>> = vec![None; admitted_jobs.len()];
                if !retire_pages.is_empty() {
                    let outcomes = shared
                        .store
                        .retire_offloaded_source_pages(&retire_pages, &source)
                        .await;
                    for (idx, outcome) in retire_indices.into_iter().zip(outcomes) {
                        match outcome {
                            crate::global_param::replicas::OffloadRetirement::Retired => {}
                            crate::global_param::replicas::OffloadRetirement::DeferredPartialMacro => {
                                retired_flags[idx] = false;
                                retire_errors[idx] = Some(
                                    "deferred partial macro without new backup progress".into(),
                                );
                            }
                            crate::global_param::replicas::OffloadRetirement::Failed(msg) => {
                                if !msg.contains("not found") {
                                    retired_flags[idx] = false;
                                    retire_errors[idx] = Some(msg);
                                }
                            }
                        }
                    }
                }
                for ((id, pending, src_alloc, retire), (source_retired, error)) in
                    admitted_jobs.into_iter().zip(retired_flags.into_iter().zip(retire_errors))
                {
                    match src_alloc {
                        Ok(allocation) => finished.push((
                            id,
                            pending,
                            Event::CommitConfirmed,
                            Some(Outcome::Complete {
                                allocation,
                                source_retired: retire && source_retired && error.is_none(),
                                retirement_error: error,
                            }),
                        )),
                        Err(err) => finished.push((
                            id,
                            pending,
                            Event::AbortConfirmed,
                            Some(Outcome::from_error(err)),
                        )),
                    }
                }
            }
        }
        if !batch_wave.is_empty() {
            finished.extend(Box::pin(run_group(shared, batch_wave)).await);
        }
        return finished;
    }
    let mut wave = batch_wave;
    if wave.len() <= 1 {
        let (id, pending) = wave.pop().unwrap();
        return vec![run_single_group(shared, id, pending).await];
    }
    for (_, pending) in &wave {
        if let WorkPlan::TierGroup(work) = &pending.plan {
            *work.capacity_retry.lock() = None;
        }
    }
    let started=Instant::now();
    let (routes, is_merge) = {
        let WorkPlan::TierGroup(first)=&wave[0].1.plan else {unreachable!()};
        (first.routes.clone(), first.merge.is_some())
    };
    let anchors:Vec<_>=wave.iter().map(|(_,pending)| {
        let WorkPlan::TierGroup(work)=&pending.plan else {unreachable!()};
        (work.anchor.page.clone(),work.anchor.source.clone())
    }).collect();
    let copied_new = {
        let WorkPlan::TierGroup(first) = &wave[0].1.plan else { unreachable!() };
        anchors
            .iter()
            .any(|(page, _)| !shared.store.has_ready_replica(page, &first.anchor.target))
    };
    let wave_ids:Vec<u64>=wave.iter().map(|(id,_)|*id).collect();
    let batch_result = if is_merge {
        let requests: Vec<&crate::global_param::replicas::ReshardRequest> = wave
            .iter()
            .map(|(_, pending)| {
                let WorkPlan::TierGroup(work) = &pending.plan else { unreachable!() };
                work.merge.as_ref().unwrap()
            })
            .collect();
        omni_native_runtime::task::catch_unwind(
            shared.store.reshard_batch_with_gate(&requests, || {
                let mut state = shared.state.lock();
                if wave_ids.iter().any(|id| state.jobs[id].cancelled()) {
                    return false;
                }
                for id in &wave_ids {
                    let admitted = state.jobs.get_mut(id).unwrap().admit_publication();
                    debug_assert!(admitted);
                }
                true
            }),
        )
        .await
        .unwrap_or_else(|_| Err(DataFlowError::Quarantined("tier batch reshard execution unwound".into())))
    } else {
        omni_native_runtime::task::catch_unwind(
            shared.store.copy_aligned_batch_with_gate(&anchors, &routes, || {
                let mut state = shared.state.lock();
                if wave_ids.iter().any(|id| state.jobs[id].cancelled()) {
                    return false;
                }
                for id in &wave_ids {
                    let admitted = state.jobs.get_mut(id).unwrap().admit_publication();
                    debug_assert!(admitted);
                }
                true
            }),
        )
        .await
        .unwrap_or_else(|_| Err(DataFlowError::Quarantined("tier batch copy execution unwound".into())))
    };
    let copy_ms=started.elapsed().as_secs_f64()*1000.0;
    match batch_result {
        Ok(lease_groups)=>{
            let allocations:Vec<_>=wave.iter().zip(lease_groups.into_iter()).map(|((_,pending),leases)| {
                let WorkPlan::TierGroup(work)=&pending.plan else {unreachable!()};
                let allocation=leases.iter().find(|l|l.allocation().location==work.anchor.target.location).unwrap().allocation().clone();
                drop(leases);
                allocation
            }).collect();
            let retire_flags:Vec<bool>={
                let state=shared.state.lock();
                wave.iter().map(|(id,pending)| {
                    let WorkPlan::TierGroup(work)=&pending.plan else {unreachable!()};
                    work.anchor.retire_source && !state.jobs[id].cancelled()
                }).collect()
            };
            let mut retire_errors:Vec<Option<String>>=vec![None;wave.len()];
            let mut retired_flags:Vec<bool>=retire_flags.clone();
            let retire_indices:Vec<usize>=retire_flags.iter().enumerate()
                .filter_map(|(idx,&flag)|flag.then_some(idx)).collect();
            if !retire_indices.is_empty() {
                let mut any_deferred_partial_macro = false;
                if is_merge {
                    let source_anchors = {
                        let WorkPlan::TierGroup(work) = &wave[retire_indices[0]].1.plan else { unreachable!() };
                        work.source_anchors.clone()
                    };
                    for source_anchor in &source_anchors {
                        let retire_pages: Vec<_> = retire_indices
                            .iter()
                            .map(|&idx| {
                                let WorkPlan::TierGroup(work) = &wave[idx].1.plan else { unreachable!() };
                                let request = work.merge.as_ref().unwrap();
                                request.sources.iter().find(|(_, key)| key == source_anchor).unwrap().0.clone()
                            })
                            .collect();
                        let outcomes = shared.store.retire_offloaded_source_pages(&retire_pages, source_anchor).await;
                        for (&idx, outcome) in retire_indices.iter().zip(outcomes) {
                            match outcome {
                                crate::global_param::replicas::OffloadRetirement::Retired => {}
                                crate::global_param::replicas::OffloadRetirement::DeferredPartialMacro => {
                                    retired_flags[idx] = false;
                                    any_deferred_partial_macro = true;
                                    if !copied_new {
                                        retire_errors[idx] = Some(
                                            "deferred partial macro without new backup progress".into(),
                                        );
                                    }
                                }
                                crate::global_param::replicas::OffloadRetirement::Failed(msg) => {
                                    if !msg.contains("not found") {
                                        retired_flags[idx] = false;
                                        retire_errors[idx].get_or_insert(msg);
                                    }
                                }
                            }
                        }
                    }
                } else {
                    let retire_pages: Vec<_> = retire_indices
                        .iter()
                        .map(|&idx| {
                            let WorkPlan::TierGroup(work) = &wave[idx].1.plan else { unreachable!() };
                            work.anchor.page.clone()
                        })
                        .collect();
                    let source_key = {
                        let WorkPlan::TierGroup(work) = &wave[retire_indices[0]].1.plan else { unreachable!() };
                        work.anchor.source.clone()
                    };
                    let outcomes = shared.store.retire_offloaded_source_pages(&retire_pages, &source_key).await;
                    for (&idx, outcome) in retire_indices.iter().zip(outcomes) {
                        match outcome {
                            crate::global_param::replicas::OffloadRetirement::Retired => {}
                            crate::global_param::replicas::OffloadRetirement::DeferredPartialMacro => {
                                retired_flags[idx] = false;
                                any_deferred_partial_macro = true;
                                if !copied_new {
                                    retire_errors[idx] = Some(
                                        "deferred partial macro without new backup progress".into(),
                                    );
                                }
                            }
                            crate::global_param::replicas::OffloadRetirement::Failed(msg) => {
                                retired_flags[idx] = false;
                                retire_errors[idx] = Some(msg);
                            }
                        }
                    }
                }
                if any_deferred_partial_macro && copied_new {
                    shared.events.allocated();
                }
            }
            if crate::util::ttft_diagnostics_enabled() {
                eprintln!("[ttft.v2.watermark.job] pages={} copy_ms={copy_ms:.3} total_ms={:.3} result=CommitConfirmed components={}",
                    wave.len(),started.elapsed().as_secs_f64()*1000.0,routes.len());
            }
            wave.into_iter().zip(allocations).zip(retired_flags).zip(retire_errors)
                .map(|((((id,pending),allocation),retired),error)| {
                    (id,pending,Event::CommitConfirmed,Some(Outcome::Complete {
                        allocation,
                        source_retired:retired && error.is_none(),
                        retirement_error:error}))
                }).collect()
        }
        Err(DataFlowError::Quarantined(reason))=>{
            wave.into_iter().map(|(id,pending)| {
                (id,pending,Event::CompletionUnknown,Some(Outcome::from_error(DataFlowError::Quarantined(reason.clone()))))
            }).collect()
        }
        Err(DataFlowError::Capacity(reason))=>{
            // Reclaim wave-sized target headroom once (instead of N single-page
            // reclaims). If at least 1 slot is now available in every target
            // pool (partial free or already-cached subset), fall back per-job
            // so ready pages commit instead of looping on a whole-wave shortage.
            let any_retire={
                let state=shared.state.lock();
                wave.iter().any(|(id,pending)| {
                    let WorkPlan::TierGroup(work)=&pending.plan else {unreachable!()};
                    work.anchor.retire_source && !state.jobs[id].cancelled()
                })
            };
            let unique_targets:Vec<ReplicaKey>=routes.iter().map(|(_,target)|target.clone())
                .collect::<HashSet<_>>().into_iter().collect();
            if any_retire {
                let mut target_needs=Vec::with_capacity(unique_targets.len()*wave.len());
                for _ in 0..wave.len() {
                    target_needs.extend(unique_targets.iter().cloned());
                }
                let pages:Vec<PageIdentity>=wave.iter().map(|(_,pending)| {
                    let WorkPlan::TierGroup(work)=&pending.plan else {unreachable!()};
                    work.anchor.page.clone()
                }).collect();
                worker::reclaim_transfer_capacity(shared,&target_needs,&pages).await;
            }
            let avail=unique_targets.iter()
                .map(|target|shared.store.pool_usage(&target.location).map_or(0,|u|u.available))
                .min().unwrap_or(0);
            if avail>=wave.len() {
                // Enough headroom for the full wave now: re-park so next pick
                // executes the whole wave in one batch.
                return wave.into_iter().map(|(id,pending)|(id,pending,Event::CapacityUnavailable,None)).collect();
            }
            if avail>0 {
                // Partial capacity available: retry the `avail`-sized prefix in
                // a single coalesced wave (if avail >= 2) or single job, and
                // re-park the remainder.
                let remainder=wave.split_off(avail);
                let mut finished=Box::pin(run_group(shared,wave)).await;
                for (id,pending) in remainder {
                    let is_retire = matches!(&pending.plan, WorkPlan::TierGroup(work) if work.anchor.retire_source);
                    if is_retire {
                        finished.push((id,pending,Event::CapacityUnavailable,None));
                    } else {
                        finished.push((id,pending,Event::AbortConfirmed,Some(Outcome::from_error(DataFlowError::Capacity(reason.clone())))));
                    }
                }
                return finished;
            }
            // Zero free target slots, but some jobs in the wave may already
            // have all their target components cached (requiring 0 new slots to
            // retire their source). If any job's anchor target is already Ready,
            // fall back per-job so those already-backed pages can still retire.
            let any_already_backed=wave.iter().any(|(_,pending)| {
                let WorkPlan::TierGroup(work)=&pending.plan else {return false;};
                shared.store.ready_bytes(&work.anchor.page,&work.anchor.target).is_ok()
                    || tier_group_has_cold_backup(&shared.store, work)
            });
            if any_already_backed {
                let mut finished=Vec::with_capacity(wave.len());
                for (id,pending) in wave {
                    finished.push(run_single_group(shared,id,pending).await);
                }
                return finished;
            }
            wave.into_iter().map(|(id,pending)| {
                let is_retire = matches!(&pending.plan, WorkPlan::TierGroup(work) if work.anchor.retire_source);
                if is_retire {
                    if let WorkPlan::TierGroup(work) = &pending.plan {
                        set_tier_group_capacity_retry(shared, work, &unique_targets);
                    }
                    (id,pending,Event::CapacityUnavailable,None)
                } else {
                    (id,pending,Event::AbortConfirmed,Some(Outcome::from_error(DataFlowError::Capacity(reason.clone()))))
                }
            }).collect()
        }
        Err(error)=>{
            // Safe failure (busy, partial cancellation, DeviceCapacity, or Redis OOM):
            // run each job independently so unaffected pages still succeed and
            // capacity/cancellation semantics stay exact per job.
            if crate::util::ttft_diagnostics_enabled() {
                eprintln!("[ttft.v2.watermark.batch_fallback] pages={} components={} error={error}",
                    wave.len(), routes.len());
            }
            let mut finished=Vec::with_capacity(wave.len());
            for (id,pending) in wave {
                if shared.state.lock().jobs[&id].cancelled() {
                    finished.push((id,pending,Event::AbortConfirmed,Some(Outcome::Cancelled)));
                    continue;
                }
                finished.push(run_single_group(shared,id,pending).await);
            }
            finished
        }
    }
}

#[cfg(test)]
#[path="tiers_demand_tests.rs"]mod demand_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{global_param::{local_transport::LocalTransport,metadata::{Publication,ReplicaMetadata}},Transport,memory::{Allocation,Location,StorageMedium,FileDurability}};
    #[test]
    fn merge_registration_is_atomic_and_idempotent() {
        let key=|pool:&str|ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let policy=|name:&str|LayoutMergePolicy {watermark_enabled:true,
            template:PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:0},
            sources:vec![vec![("kv".into(),key(name))],vec![("kv".into(),key("peer"))]],
            targets:vec![("kv".into(),key("target"))],high_percent:80,low_percent:40,batch_pages:8};
        let tiers=TierMaintenance::new(vec![]).unwrap();
        let good=policy("first");let mut invalid=policy("second");invalid.batch_pages=0;
        let downstream=TierPolicy {watermark_enabled:true,source:key("target"),target:key("disk"),high_percent:80,low_percent:40,batch_pages:8};
        assert!(tiers.add_policy_batch(vec![downstream.clone()],vec![invalid.clone()]).is_err());
        assert!(tiers.policies.read().is_empty());assert!(tiers.monitor.lock().cursors.is_empty());
        assert!(tiers.merges.read().is_empty());assert!(tiers.monitor.lock().merge_cursors.is_empty());
        assert!(tiers.add_merge_policies(vec![good.clone(),invalid]).is_err());
        assert!(tiers.merges.read().is_empty());assert!(tiers.monitor.lock().merge_cursors.is_empty());
        let mut conflict=good.clone();conflict.batch_pages=4;
        assert!(tiers.add_merge_policies(vec![good.clone(),conflict.clone()]).is_err());
        assert!(tiers.merges.read().is_empty());
        tiers.add_merge_policies(vec![good.clone(),good.clone()]).unwrap();
        assert_eq!(tiers.merges.read().len(),1);assert_eq!(tiers.monitor.lock().merge_cursors.len(),1);
        assert!(tiers.add_merge_policies(vec![policy("new"),conflict]).is_err());
        assert_eq!(tiers.merges.read().len(),1);assert_eq!(tiers.monitor.lock().merge_cursors.len(),1);
        // A batch that crosses the route cap must not install its prefix.
        let batch=(0..256).map(|n|policy(&format!("pool-{n}"))).collect();
        assert!(tiers.add_policy_batch(vec![downstream.clone()],batch).is_err());
        assert!(tiers.policies.read().is_empty());assert!(tiers.monitor.lock().cursors.is_empty());
        assert_eq!(tiers.merges.read().len(),1);
        assert_eq!(tiers.monitor.lock().merge_cursors.len(),1);
        let mut bad=downstream.clone();bad.low_percent=bad.high_percent;
        assert!(tiers.add_policy_batch(vec![bad],vec![policy("new")]).is_err());
        assert!(tiers.policies.read().is_empty());assert_eq!(tiers.merges.read().len(),1);
        tiers.add_policy_batch(vec![downstream.clone()],vec![good.clone()]).unwrap();
        tiers.add_policy_batch(vec![downstream],vec![good]).unwrap();
        assert_eq!(tiers.policies.read().len(),1);assert_eq!(tiers.monitor.lock().cursors.len(),1);
        assert_eq!(tiers.merges.read().len(),1);assert_eq!(tiers.monitor.lock().merge_cursors.len(),1);
    }
    #[test]
    fn disabled_watermark_keeps_topology_without_automatic_transfers() { omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());
        let key=|pool:&str|ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let hot=key("hot");let cold=key("cold");
        for pool in [&hot,&cold] {transport.register_location(pool.location.clone(),2,8).unwrap();}
        let store=Arc::new(ReplicaStore::new(transport));for id in 0..2 {let page=PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:id};
            drop(store.initialize(&page,&hot,&[id as u8;8]).await.unwrap());}
        let scheduler=PhysicalTransfers::new(1,store.clone(),TransferLimits {workers:1,capacity:8,reserved_demand:2,max_records:32,max_active_bytes:64,aging_ms:100}).unwrap();
        let tiers=TierMaintenance::new(vec![TierPolicy {watermark_enabled:false,source:hot,target:cold.clone(),high_percent:10,low_percent:5,batch_pages:2}]).unwrap();
        assert_eq!(tiers.tick_with_foreground(&scheduler,false).unwrap().queued,0);
        assert_eq!(store.pool_usage(&cold.location).unwrap().available,2);
    }) }
    #[test]
    fn aligned_backup_preference_requires_capacity_for_every_member() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());
        let key=|pool:&str|ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,
            pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let hot=[key("a"),key("b")];let cold=[key("c"),key("d")];
        for k in hot.iter().chain(&cold) {transport.register_location(k.location.clone(),1,8).unwrap();}
        transport.bind_aligned_group(&hot.iter().map(|key|key.location.clone()).collect::<Vec<_>>()).unwrap();
        let store=ReplicaStore::new(transport.clone());
        let policies=(0..2).map(|i|TierPolicy {watermark_enabled:true,source:hot[i].clone(),target:cold[i].clone(),
            high_percent:75,low_percent:25,batch_pages:1}).collect::<Vec<_>>();
        let incomplete=TierMaintenance::new(vec![policies[0].clone()]).unwrap();
        assert!(!incomplete.backup_has_capacity(&hot[0],&store));
        let tiers=TierMaintenance::new(policies).unwrap();
        assert!(tiers.backup_has_capacity(&hot[0],&store));
        let full=transport.allocate_replicas(&cold[1].location,8,1).unwrap();
        assert!(!tiers.backup_has_capacity(&hot[0],&store));
        transport.free_group(&full).unwrap();
        assert!(tiers.backup_has_capacity(&hot[0],&store));
    })}

    #[test]
    fn backup_has_capacity_recurses_across_three_tier_chain_when_warm_tier_is_full() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());
        let key=|pool:&str|ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,
            pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let hot=[key("hot-a"),key("hot-b")];
        let warm=[key("warm-a"),key("warm-b")];
        let cold=[key("cold-a"),key("cold-b")];
        for k in hot.iter().chain(&warm).chain(&cold) {transport.register_location(k.location.clone(),1,8).unwrap();}
        for group in [&hot,&warm,&cold] {transport.bind_aligned_group(&group.iter().map(|k|k.location.clone()).collect::<Vec<_>>()).unwrap();}
        let store=ReplicaStore::new(transport.clone());
        let mut policies=Vec::new();
        for i in 0..2 {
            policies.push(TierPolicy {watermark_enabled:true,source:hot[i].clone(),target:warm[i].clone(),high_percent:75,low_percent:25,batch_pages:1});
            policies.push(TierPolicy {watermark_enabled:true,source:warm[i].clone(),target:cold[i].clone(),high_percent:75,low_percent:25,batch_pages:1});
        }
        let tiers=TierMaintenance::new(policies).unwrap();
        // Fill intermediate warm tier completely while terminal cold tier still has capacity.
        let w=transport.allocate_aligned_group(&warm.iter().map(|k|(k.location.clone(),8,1)).collect::<Vec<_>>()).unwrap();
        assert!(tiers.backup_has_capacity(&hot[0],&store),"full warm tier must still preserve hot when cold tier has space");
        // Fill terminal cold tier completely -> now neither warm nor cold has capacity.
        let c=transport.allocate_aligned_group(&cold.iter().map(|k|(k.location.clone(),8,1)).collect::<Vec<_>>()).unwrap();
        assert!(!tiers.backup_has_capacity(&hot[0],&store),"full terminal cold tier must allow eviction");
        transport.free_group(&c.into_iter().flatten().collect::<Vec<_>>()).unwrap();
        assert!(tiers.backup_has_capacity(&hot[0],&store));
        transport.free_group(&w.into_iter().flatten().collect::<Vec<_>>()).unwrap();
    })}

    #[test]
    fn foreground_backup_exemption_rejects_gpu_and_remote_routes() {
        let key=|storage|ReplicaKey {layout:"full".into(),location:Location {
            endpoint:"local".into(),epoch:1,pool:"pool".into(),storage}};
        let host=key(StorageMedium::Host {numa:None,pinned:false});
        let file=key(StorageMedium::File {volume:"disk".into()});
        let device=key(StorageMedium::Device {device:0});
        assert!(local_host_file_backup(&host,&file));
        assert!(!local_host_file_backup(&device,&file));
        assert!(!local_host_file_backup(&host,&device));
        assert!(!local_host_file_backup(&host,&host));
        let mut remote=file.clone();remote.location.endpoint="peer".into();
        assert!(!local_host_file_backup(&host,&remote));
    }
    #[test]
    fn local_host_file_backup_progresses_during_foreground_without_retiring_source() { omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());let dir=tempfile::tempdir().unwrap();
        let hot=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,
            pool:"hot".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let cold=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,
            pool:"cold".into(),storage:StorageMedium::File {volume:"cold".into()}}};
        transport.register_location(hot.location.clone(),16,8).unwrap();
        transport.register_temporary_file_location(cold.location.clone(),dir.path(),16,8,FileDurability::SyncData).unwrap();
        let store=Arc::new(ReplicaStore::new(transport.clone()));let page=|id|PageIdentity {parameter:"parameter".into(),revision:"r".into(),schema:"s".into(),component:"field".into(),page_id:id};
        for id in 0..2 {drop(store.initialize(&page(id),&hot,&[id as u8;8]).await.unwrap());}
        let scheduler=PhysicalTransfers::new(1,store.clone(),TransferLimits {workers:1,capacity:8,reserved_demand:2,max_records:32,max_active_bytes:64,aging_ms:100}).unwrap();
        let tiers=TierMaintenance::new(vec![TierPolicy {watermark_enabled:true,source:hot.clone(),target:cold.clone(),
            high_percent:10,low_percent:5,batch_pages:2}]).unwrap();
        let first=tiers.tick_with_foreground(&scheduler,true).unwrap();
        assert_eq!(first.queued,2);assert_eq!(first.deferred_foreground,0);
        let deadline=Instant::now()+Duration::from_secs(5);
        loop {
            tiers.tick_with_foreground(&scheduler,true).unwrap();
            if transport.pool_usage(&cold.location).unwrap().available==14 && !scheduler.active() {break;}
            assert!(Instant::now()<deadline,"foreground starved host/file backup");
            omni_native_runtime::io::sleep(Duration::from_millis(2)).await.unwrap();
        }
        assert_eq!(transport.pool_usage(&hot.location).unwrap().available,14);
        for id in 0..2 {assert_eq!(store.acquire(&page(id),&cold).unwrap().read().unwrap(),vec![id as u8;8]);}
    }) }
    #[test]
    fn partial_pinned_scan_resumes_without_capacity_backoff() { omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());let dir=tempfile::tempdir().unwrap();
        let key=|pool:&str|ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let hot=key("hot");let mut cold=key("cold");cold.location.storage=StorageMedium::File {volume:"cold".into()};
        transport.register_location(hot.location.clone(),1028,8).unwrap();
        transport.register_temporary_file_location(cold.location.clone(),dir.path(),4,8,FileDurability::SyncData).unwrap();
        let store=Arc::new(ReplicaStore::new(transport));let page=|id|PageIdentity {parameter:"pages".into(),revision:"r".into(),schema:"s".into(),component:"field".into(),page_id:id};
        let mut readers=Vec::new();
        for id in 0..1025 {readers.push(store.initialize(&page(id),&hot,&[1;8]).await.unwrap());}
        let target=page(1025);
        drop(store.initialize(&target,&hot,&[2;8]).await.unwrap());
        let scheduler=PhysicalTransfers::new(1,store,TransferLimits {workers:1,capacity:8,reserved_demand:2,max_records:32,max_active_bytes:64,aging_ms:100}).unwrap();
        let tiers=TierMaintenance::new(vec![TierPolicy {watermark_enabled:true,source:hot.clone(),target:cold,high_percent:20,low_percent:10,batch_pages:1}]).unwrap();
        assert_eq!(tiers.tick_with_foreground(&scheduler,true).unwrap().queued,0);
        assert!(tiers.monitor.lock().retry.is_empty(),"partial scan is not a completed miss");
        assert_eq!(tiers.tick_with_foreground(&scheduler,true).unwrap().queued,1);
    }) }
    struct ProtectOldest;
    #[test]
    fn foreground_defers_soft_watermark_but_not_capacity_emergency() { omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());
        let key=|pool:&str|ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let hot=key("hot");let cold=key("cold");
        for pool in [&hot,&cold] {transport.register_location(pool.location.clone(),16,8).unwrap();}
        let store=Arc::new(ReplicaStore::new(transport));let page=|id|PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:id};
        for id in 0..2 {drop(store.initialize(&page(id),&hot,&[id as u8;8]).await.unwrap());}
        let scheduler=PhysicalTransfers::new(1,store.clone(),TransferLimits {workers:1,capacity:8,reserved_demand:2,max_records:32,max_active_bytes:64,aging_ms:100}).unwrap();
        let tiers=TierMaintenance::new(vec![TierPolicy {watermark_enabled:true,source:hot.clone(),target:cold,high_percent:10,low_percent:5,batch_pages:2}]).unwrap();
        let soft=tiers.tick_with_foreground(&scheduler,true).unwrap();
        assert_eq!(soft.queued,0);assert_eq!(soft.deferred_foreground,1);
        for id in 2..15 {drop(store.initialize(&page(id),&hot,&[id as u8;8]).await.unwrap());}
        let emergency=tiers.tick_with_foreground(&scheduler,true).unwrap();
        assert!(emergency.queued>0);assert_eq!(emergency.deferred_foreground,0);
    }) }
    #[async_trait::async_trait]
impl ReplicaMetadata for ProtectOldest {
        async fn publish(&self,_:&PageIdentity,_:&ReplicaKey,_:&Allocation)->Result<()> {Ok(())}
        async fn withdraw(&self,page:&PageIdentity,_:&ReplicaKey,_:&Allocation)->Result<()> {
            if page.page_id==0 {Err(DataFlowError::Busy("metadata protects oldest page".into()))} else {Ok(())}
        }
        async fn publish_batch(&self,_:&[(PageIdentity,ReplicaKey,Allocation)])->Result<()> {Ok(())}
        async fn publish_requests(&self,requests:&[Publication])->Result<Vec<Result<()>>> {Ok(requests.iter().map(|_|Ok(())).collect())}
    }
    #[test]
    fn metadata_rejection_does_not_keep_oldest_page_at_front_of_tier_scan() { omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());
        let location=Location {endpoint:"local".into(),epoch:1,pool:"hot".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        transport.register_location(location.clone(),4,8).unwrap();
        let key=ReplicaKey {layout:"full".into(),location};
        let store=ReplicaStore::with_metadata(transport.clone(),Some(Arc::new(ProtectOldest)));let page=|id|PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:id};
        for id in 0..2 {drop(store.initialize(&page(id),&key,&[id as u8;8]).await.unwrap());}
        let mut cursor=Default::default();
        assert_eq!(store.idle_pages(&key,1,1024,&mut cursor),vec![page(0)]);
        assert!(store.evict(&page(0),&key).await.is_err());
        assert_eq!(store.idle_pages(&key,1,1024,&mut cursor),vec![page(1)]);
        store.evict(&page(1),&key).await.unwrap();
        assert_eq!(transport.pool_usage(&key.location).unwrap().available,3);
    }) }
    #[test]
    fn real_occupancy_cascades_through_full_middle_tier_and_preserves_live_readers() { omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());let dir=tempfile::tempdir().unwrap();
        let key=|pool:&str|ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let hot=key("hot");let warm=key("warm");let mut cold=key("cold");cold.location.storage=StorageMedium::File {volume:"cold".into()};
        transport.register_location(hot.location.clone(),4,8).unwrap();transport.register_location(warm.location.clone(),4,8).unwrap();
        transport.register_temporary_file_location(cold.location.clone(),dir.path(),8,8,FileDurability::SyncData).unwrap();
        let store=Arc::new(ReplicaStore::new(transport.clone()));let page=|id|PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:id};
        for id in 0..4 {drop(store.initialize(&page(id),&hot,&[id as u8;8]).await.unwrap());}
        for id in 4..8 {drop(store.initialize(&page(id),&warm,&[id as u8;8]).await.unwrap());}
        let held=store.acquire(&page(0),&hot).unwrap();
        let scheduler=PhysicalTransfers::new(1,store.clone(),TransferLimits {workers:1,capacity:8,reserved_demand:2,max_records:16,max_active_bytes:64,aging_ms:100}).unwrap();
        let policy=|source:ReplicaKey,target:ReplicaKey|TierPolicy {watermark_enabled:true,source,target,high_percent:75,low_percent:25,batch_pages:3};
        let tiers=TierMaintenance::new(vec![policy(hot.clone(),warm.clone()),policy(warm.clone(),cold.clone())]).unwrap();
        let deadline=Instant::now()+Duration::from_secs(5);
        loop {
            tiers.tick(&scheduler).unwrap();
            if transport.pool_usage(&cold.location).unwrap().available==4 && !scheduler.active() {break;}
            assert!(Instant::now()<deadline,"backup stalled");std::thread::sleep(Duration::from_millis(2));
        }
        // A full downstream tier must not turn speculative backups into eviction.
        assert_eq!(transport.pool_usage(&hot.location).unwrap().available,0);
        assert_eq!(transport.pool_usage(&warm.location).unwrap().available,0);
        for id in 4..8 {assert_eq!(store.acquire(&page(id),&cold).unwrap().read().unwrap(),vec![id as u8;8]);}
        drop(store.initialize(&page(8),&cold,&[8;8]).await.unwrap());
        let cancelled=scheduler.submit(TransferPlan {page:page(8),source:cold.clone(),target:hot.clone(),kind:TransferKind::Demand,retire_source:false,queue_timeout:None}).unwrap();
        let deadline=Instant::now()+Duration::from_secs(5);
        while !matches!(scheduler.status(cancelled).unwrap(),TransferStatus::WaitingCapacity) {assert!(Instant::now()<deadline);std::thread::sleep(Duration::from_millis(2));}
        scheduler.cancel(cancelled).unwrap();
        while !scheduler.status(cancelled).unwrap().has_result() {assert!(Instant::now()<deadline);std::thread::sleep(Duration::from_millis(2));}
        // A cancelled capacity waiter no longer authorizes any retirement.
        assert_eq!(tiers.tick(&scheduler).unwrap().queued,0);
        assert_eq!(transport.pool_usage(&hot.location).unwrap().available,0);
        assert_eq!(transport.pool_usage(&warm.location).unwrap().available,0);
        let token=scheduler.submit(TransferPlan {page:page(8),source:cold.clone(),target:hot.clone(),kind:TransferKind::Demand,retire_source:false,queue_timeout:None}).unwrap();
        let deadline=Instant::now()+Duration::from_secs(5);
        loop {
            tiers.tick(&scheduler).unwrap();
            if scheduler.status(token).unwrap().has_result() {break;}
            assert!(Instant::now()<deadline,"demand cascade stalled");std::thread::sleep(Duration::from_millis(2));
        }
        assert!(matches!(scheduler.status(token).unwrap(),TransferStatus::Complete {..}));
        assert_eq!(store.acquire(&page(8),&hot).unwrap().read().unwrap(),vec![8;8]);
        assert_eq!(held.read().unwrap(),vec![0;8]);
        for id in 1..8 {
            let lease=store.acquire(&page(id),&hot).or_else(|_|store.acquire(&page(id),&warm)).or_else(|_|store.acquire(&page(id),&cold)).unwrap();
            assert_eq!(lease.read().unwrap(),vec![id as u8;8]);
        }
        drop(held);

    }) }
    #[test]
    fn multi_page_materialization_reclaims_when_some_capacity_is_still_free() {omni_native_runtime::task::block_on(async {
        use crate::core::layout::{LayoutSpec,TensorSchema,DType,Codec};
        let transport=Arc::new(LocalTransport::default());let store=Arc::new(ReplicaStore::new(transport.clone()));
        let key=|pool:&str|ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let hot=key("hot");let cold=ReplicaKey {layout:"wide".into(),..key("cold")};let warm=key("warm");
        for key in [&hot,&warm] {transport.register_location(key.location.clone(),4,8).unwrap();}
        transport.register_location(cold.location.clone(),4,16).unwrap();
        let spec=LayoutSpec {version:2,sub_axes:vec![vec!["kv".into()]],slice_axes:vec![vec!["h0".into()]],
            tensor:TensorSchema {page_size:8,mid_shape:vec![],post_shape:vec![1],dtype:DType::U8,dummy_prefix_rows:0,sliding_window:None},codec:Codec::L1Block {}};
        store.register_component_layout("full".into(),"kv".into(),spec.clone()).unwrap();
        let mut right=spec.clone();right.slice_axes=vec![vec!["h1".into()]];
        store.register_component_layout("alias".into(),"kv".into(),right).unwrap();
        let mut wide=spec;wide.slice_axes=vec![vec!["h0".into(),"h1".into()]];
        store.register_component_layout("wide".into(),"kv".into(),wide).unwrap();
        let page=|id|PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:id};
        for id in 0..3 {drop(store.initialize(&page(id),&hot,&[id as u8;8]).await.unwrap());}
        drop(store.initialize(&page(9),&cold,&[9;16]).await.unwrap());
        let scheduler=PhysicalTransfers::new(1,store.clone(),TransferLimits {workers:1,capacity:8,reserved_demand:2,max_records:32,max_active_bytes:128,aging_ms:100}).unwrap();
        let tiers=TierMaintenance::new(vec![TierPolicy {watermark_enabled:true,source:hot.clone(),target:warm.clone(),high_percent:100,low_percent:50,batch_pages:1}]).unwrap();
        let owner=scheduler.open_owner().unwrap();
        scheduler.submit_reshard(owner,1,1,crate::global_param::replicas::ReshardRequest {sources:vec![(page(9),cold.clone())],
            targets:vec![(page(9),hot.clone()),(page(9),ReplicaKey {layout:"alias".into(),..hot.clone()})]}).unwrap();
        let deadline=Instant::now()+Duration::from_secs(5);
        loop {
            let reports=scheduler.poll_request(owner,1).unwrap();
            if reports.iter().any(|report|matches!(report.status,TransferStatus::WaitingCapacity)) {break;}
            assert!(Instant::now()<deadline,"materialization did not wait: {reports:?}");std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(transport.pool_usage(&hot.location).unwrap().available,1);
        loop {
            tiers.tick(&scheduler).unwrap();let reports=scheduler.poll_request(owner,1).unwrap();
            if reports.iter().any(|report|matches!(report.status,TransferStatus::Resharded {..})) {break;}
            assert!(Instant::now()<deadline,"partial-capacity materialization stalled: {reports:?}");std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(store.acquire(&page(9),&hot).unwrap().read().unwrap(),vec![9;8]);
        scheduler.close_owner(owner).unwrap();
    })}

    #[test]
    fn unmovable_pressure_backs_off_but_real_capacity_change_rechecks_immediately() {
        let transport=Arc::new(LocalTransport::default());
        let key=|pool:&str|ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let hot=key("hot");let cold=key("cold");
        for k in [&hot,&cold] {transport.register_location(k.location.clone(),4,8).unwrap();}
        let private=transport.allocate_replicas(&hot.location,8,4).unwrap();
        let store=Arc::new(ReplicaStore::new(transport.clone()));
        let scheduler=PhysicalTransfers::new(1,store,TransferLimits {workers:1,capacity:8,reserved_demand:2,max_records:16,max_active_bytes:64,aging_ms:100}).unwrap();
        let tiers=TierMaintenance::new(vec![TierPolicy {watermark_enabled:true,source:hot.clone(),target:cold,high_percent:75,low_percent:25,batch_pages:1}]).unwrap();
        for expected in [10,20,40,80,160,320,640,1000,1000] {
            if let Some(r)=tiers.monitor.lock().retry.get_mut(&hot.location) {r.until=Instant::now();}
            assert_eq!(tiers.tick(&scheduler).unwrap().queued,0);
            assert_eq!(tiers.monitor.lock().retry[&hot.location].delay,expected);
        }
        // Suppress elapsed-time races while proving a timer-only tick skips.
        tiers.monitor.lock().retry.get_mut(&hot.location).unwrap().until=Instant::now()+Duration::from_secs(60);
        tiers.tick(&scheduler).unwrap();assert_eq!(tiers.monitor.lock().retry[&hot.location].delay,1000);
        transport.free_replicas(&private).unwrap();
        tiers.tick(&scheduler).unwrap();
        assert!(!tiers.monitor.lock().retry.contains_key(&hot.location));
        assert!(!tiers.monitor.lock().draining.contains(&hot));
    }
    #[test]
    fn small_backup_batches_skip_completed_pages_and_rearm_after_real_eviction() { omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());
        let key=|pool:&str|ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let hot=key("hot");let cold=key("cold");
        transport.register_location(hot.location.clone(),8,8).unwrap();
        transport.register_location(cold.location.clone(),16,8).unwrap();
        let store=Arc::new(ReplicaStore::new(transport.clone()));let page=|id|PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:id};
        for id in 0..6 {drop(store.initialize(&page(id),&hot,&[id as u8;8]).await.unwrap());}
        let scheduler=PhysicalTransfers::new(1,store.clone(),TransferLimits {workers:1,capacity:8,reserved_demand:2,max_records:32,max_active_bytes:64,aging_ms:100}).unwrap();
        let tiers=TierMaintenance::new(vec![TierPolicy {watermark_enabled:true,source:hot.clone(),target:cold.clone(),high_percent:75,low_percent:25,batch_pages:1}]).unwrap();
        let backup=|expected:usize| {
            let deadline=Instant::now()+Duration::from_secs(5);
            loop {
                tiers.tick(&scheduler).unwrap();
                if transport.pool_usage(&cold.location).unwrap().available==16-expected && !scheduler.active() {tiers.tick(&scheduler).unwrap();break;}
                assert!(Instant::now()<deadline,"small backup batches stalled");std::thread::sleep(Duration::from_millis(2));
            }
        };
        backup(6);
        assert_eq!(transport.pool_usage(&hot.location).unwrap().available,2);
        assert_eq!(tiers.tick(&scheduler).unwrap().queued,0);
        // Real eviction lowers occupancy and resets the backup hysteresis.
        for id in 0..4 {store.evict(&page(id),&hot).await.unwrap();}
        tiers.tick(&scheduler).unwrap();
        drop(store.initialize(&page(6),&hot,&[6;8]).await.unwrap());
        assert_eq!(tiers.tick(&scheduler).unwrap().queued,0);
        for id in 7..10 {drop(store.initialize(&page(id),&hot,&[id as u8;8]).await.unwrap());}
        backup(10);
        assert_eq!(transport.pool_usage(&hot.location).unwrap().available,2);
        for id in 0..10 {assert_eq!(store.acquire(&page(id),&cold).unwrap().read().unwrap(),vec![id as u8;8]);}

    }) }
    #[test]
    fn tier_cycles_and_bad_watermarks_are_rejected() {
        let key=|pool:&str|ReplicaKey {layout:"x".into(),location:Location {endpoint:"local".into(),epoch:1,pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let policy=|a,b|TierPolicy {watermark_enabled:true,source:key(a),target:key(b),high_percent:80,low_percent:40,batch_pages:32};
        assert!(TierMaintenance::new(vec![policy("a","b"),policy("b","a")]).is_err());
        let mut bad=policy("a","b");bad.low_percent=80;assert!(TierMaintenance::new(vec![bad]).is_err());
    }
    #[test]
    fn dynamically_added_aligned_routes_copy_and_retire_whole_component_groups() { omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());
        let key=|pool:&str|ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let hot=[key("hot-a"),key("hot-b")];let warm=[key("warm-a"),key("warm-b")];
        for k in hot.iter().chain(&warm) {transport.register_location(k.location.clone(),5,8).unwrap();transport.reserve_pool_prefix(&k.location,1).unwrap();}
        for group in [&hot,&warm] {transport.bind_aligned_group(&group.iter().map(|k|k.location.clone()).collect::<Vec<_>>()).unwrap();}
        let store=Arc::new(ReplicaStore::new(transport.clone()));let page=|id,component:usize|PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:format!("layer{component}").into(),page_id:id};
        let allocations=transport.allocate_aligned_group(&hot.iter().map(|k|(k.location.clone(),8,4)).collect::<Vec<_>>()).unwrap();
        let mut rows=Vec::new();
        for component in 0..2 {for id in 0..4 {let a=allocations[component][id].clone();assert!(matches!(transport.write_replica(&a,&[(component*40+id) as u8;8]),crate::memory::Completion::Complete));rows.push((page(id as u64,component),hot[component].clone(),a));}}
        drop(store.adopt_completed(&rows,||{}).await.unwrap());
        let scheduler=PhysicalTransfers::new(1,store.clone(),TransferLimits {workers:1,capacity:8,reserved_demand:2,max_records:32,max_active_bytes:64,aging_ms:100}).unwrap();
        let tiers=TierMaintenance::new(vec![]).unwrap();
        let policies:Vec<_>=(0..2).map(|i|TierPolicy {watermark_enabled:true,source:hot[i].clone(),target:warm[i].clone(),high_percent:75,low_percent:25,batch_pages:3}).collect();
        tiers.add_policies(policies.clone()).unwrap();tiers.add_policies(policies).unwrap();
        let deadline=Instant::now()+Duration::from_secs(5);
        loop {tiers.tick(&scheduler).unwrap();if transport.pool_usage(&warm[0].location).unwrap().available==0 && !scheduler.active() {break;}
            assert!(Instant::now()<deadline,"aligned watermark stalled");std::thread::sleep(Duration::from_millis(2));}
        assert_eq!(transport.pool_usage(&hot[0].location).unwrap().available,0);
        assert_eq!(transport.pool_usage(&hot[1].location).unwrap().available,0);
        for id in 0..4 {let a=store.acquire(&page(id,0),&warm[0]);let b=store.acquire(&page(id,1),&warm[1]);
            match (a,b) {(Ok(a),Ok(b))=>{assert_eq!(a.allocation().slot,b.allocation().slot);assert_ne!(a.allocation().slot,0);assert_eq!(a.read().unwrap(),vec![id as u8;8]);assert_eq!(b.read().unwrap(),vec![40+id as u8;8]);},(Err(_),Err(_))=>(),_=>panic!("partial aligned tier publication")}}
        // The same offload path can retire an already backed group, but a live
        // reader on either component prevents freeing the entire source slot.
        let held=store.acquire(&page(0,1),&hot[1]).unwrap();
        assert!(store.evict(&page(0,0),&hot[0]).await.is_err());
        assert!(store.acquire(&page(0,0),&hot[0]).is_ok());drop(held);
        let token=scheduler.submit_tier_groups(vec![TransferPlan {page:page(0,0),source:hot[0].clone(),target:warm[0].clone(),kind:TransferKind::Offload,retire_source:true,queue_timeout:None}],hot.iter().cloned().zip(warm.iter().cloned()).collect()).unwrap()[0];
        let deadline=Instant::now()+Duration::from_secs(5);
        while !scheduler.status(token).unwrap().has_result() {assert!(Instant::now()<deadline);std::thread::sleep(Duration::from_millis(2));}
        assert!(matches!(scheduler.status(token).unwrap(),TransferStatus::Complete {source_retired:true,..}));
        for key in &hot {assert_eq!(transport.pool_usage(&key.location).unwrap().available,1);}

    }) }
    #[test]
    fn full_terminal_tier_evicts_unbacked_slots_during_demand_cascade_while_intermediate_stays_backed_only() { omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());let dir=tempfile::tempdir().unwrap();
        let key=|pool:&str,storage:StorageMedium|ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:pool.into(),storage}};
        let hot=[key("hot-a",StorageMedium::Host {numa:None,pinned:false}),key("hot-b",StorageMedium::Host {numa:None,pinned:false})];
        let warm=[key("warm-a",StorageMedium::Host {numa:None,pinned:false}),key("warm-b",StorageMedium::Host {numa:None,pinned:false})];
        let cold=[key("cold-a",StorageMedium::File {volume:"ssd".into()}),key("cold-b",StorageMedium::File {volume:"ssd".into()})];
        for k in hot.iter().chain(&warm) {transport.register_location(k.location.clone(),3,8).unwrap();transport.reserve_pool_prefix(&k.location,1).unwrap();}
        for k in &cold {transport.register_temporary_file_location(k.location.clone(),dir.path(),3,8,FileDurability::SyncData).unwrap();transport.reserve_pool_prefix(&k.location,1).unwrap();}
        for group in [&hot,&warm,&cold] {transport.bind_aligned_group(&group.iter().map(|k|k.location.clone()).collect::<Vec<_>>()).unwrap();}
        let store=Arc::new(ReplicaStore::new(transport.clone()));let page=|id:u64,component:usize|PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:format!("layer{component}").into(),page_id:id};
        for (base,group) in [(0u64,&hot),(10u64,&warm),(20u64,&cold)] {
            let allocations=transport.allocate_aligned_group(&group.iter().map(|k|(k.location.clone(),8,2)).collect::<Vec<_>>()).unwrap();
            let mut rows=Vec::new();
            for component in 0..2 {
                for offset in 0..2 {
                    let allocation=allocations[component][offset].clone();
                    assert!(matches!(transport.write_replica(&allocation,&[(base as usize + component*40 + offset) as u8;8]),crate::memory::Completion::Complete));
                    rows.push((page(base+offset as u64,component),group[component].clone(),allocation));
                }
            }
            drop(store.adopt_completed(&rows,||{}).await.unwrap());
        }
        let scheduler=PhysicalTransfers::new(1,store.clone(),TransferLimits {workers:2,capacity:16,reserved_demand:2,max_records:64,max_active_bytes:1024,aging_ms:100}).unwrap();
        let mut policies=Vec::new();
        for component in 0..2 {
            policies.push(TierPolicy {watermark_enabled:true,source:hot[component].clone(),target:warm[component].clone(),high_percent:75,low_percent:25,batch_pages:2});
            policies.push(TierPolicy {watermark_enabled:true,source:warm[component].clone(),target:cold[component].clone(),high_percent:75,low_percent:25,batch_pages:2});
        }
        let tiers=Arc::new(TierMaintenance::new(policies).unwrap());
        scheduler.bind_tier_maintenance(&tiers);
        assert!(tiers.has_downstream_route(&hot[0],&store));
        assert!(tiers.has_downstream_route(&warm[0],&store));
        assert!(!tiers.has_downstream_route(&cold[0],&store));
        // Intermediate warm tier has an enabled downstream route to cold, so
        // reclaim_transfer_capacity must NOT drop unbacked warm pages directly.
        worker::reclaim_transfer_capacity(&scheduler.shared,&warm,&[]).await;
        assert_eq!(transport.pool_usage(&warm[0].location).unwrap().available,0);
        // Terminal cold tier has no downstream route: a demand copy-and-retire
        // from warm -> cold when cold is full of unbacked pages must reclaim
        // terminal cold slots, complete the transfer, and free warm slots.
        let token=scheduler.submit_tier_groups(
            vec![TransferPlan {page:page(10,0),source:warm[0].clone(),target:cold[0].clone(),kind:TransferKind::Offload,retire_source:true,queue_timeout:None}],
            warm.iter().cloned().zip(cold.iter().cloned()).collect(),
        ).unwrap()[0];
        let deadline=Instant::now()+Duration::from_secs(5);
        while !scheduler.status(token).unwrap().has_result() {
            assert!(Instant::now()<deadline,"terminal-tier demand offload stalled");
            omni_native_runtime::io::sleep(Duration::from_millis(2)).await.unwrap();
        }
        assert!(matches!(scheduler.status(token).unwrap(),TransferStatus::Complete {source_retired:true,..}));
        for key in &warm {assert_eq!(transport.pool_usage(&key.location).unwrap().available,1);}
        for component in 0..2 {
            assert_eq!(store.acquire(&page(10,component),&cold[component]).unwrap().read().unwrap(),vec![(10 + component*40) as u8;8]);
        }
    }) }
    #[test]
    fn session_protected_pages_can_offload_to_cold_and_retire_hot_but_never_delete_last_copy() { omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());let dir=tempfile::tempdir().unwrap();
        let key=|pool:&str,storage:StorageMedium|ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:pool.into(),storage}};
        let hot=key("gpu",StorageMedium::Host {numa:None,pinned:false});
        let warm=key("cpu",StorageMedium::Host {numa:None,pinned:false});
        let cold=key("ssd",StorageMedium::File {volume:"ssd".into()});
        transport.register_location(hot.location.clone(),2,8).unwrap();
        transport.register_location(warm.location.clone(),2,8).unwrap();
        transport.register_temporary_file_location(cold.location.clone(),dir.path(),2,8,FileDurability::SyncData).unwrap();
        let store=Arc::new(ReplicaStore::new(transport.clone()));let page=|id:u64|PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:id};
        for id in 0..2 {drop(store.initialize(&page(id),&hot,&[(id+1) as u8;8]).await.unwrap());}
        let _guard0=store.protect_session_page("sess-prefill",&page(0)).unwrap();
        let _guard1=store.protect_session_page("sess-prefill",&page(1)).unwrap();
        // Direct unbacked eviction of the last copy is strictly forbidden.
        assert!(store.evict(&page(0),&hot).await.is_err());
        assert!(store.evict_if_backed(&page(0),&hot).await.is_err());
        // Offload GPU -> CPU -> SSD while still session-protected.
        let scheduler=PhysicalTransfers::new(1,store.clone(),TransferLimits {workers:2,capacity:16,reserved_demand:2,max_records:64,max_active_bytes:1024,aging_ms:100}).unwrap();
        let tiers=Arc::new(TierMaintenance::new(vec![
            TierPolicy {watermark_enabled:true,source:hot.clone(),target:warm.clone(),high_percent:50,low_percent:0,batch_pages:2},
            TierPolicy {watermark_enabled:true,source:warm.clone(),target:cold.clone(),high_percent:50,low_percent:0,batch_pages:2},
        ]).unwrap());
        scheduler.bind_tier_maintenance(&tiers);
        // Copy-and-retire hot -> warm frees hot slots while keeping protected pages live on warm.
        let tokens=scheduler.submit_batch(vec![
            TransferPlan {page:page(0),source:hot.clone(),target:warm.clone(),kind:TransferKind::Offload,retire_source:true,queue_timeout:None},
            TransferPlan {page:page(1),source:hot.clone(),target:warm.clone(),kind:TransferKind::Offload,retire_source:true,queue_timeout:None},
        ]).unwrap();
        let deadline=Instant::now()+Duration::from_secs(5);
        while tokens.iter().any(|t|!scheduler.status(*t).unwrap().has_result()) {
            assert!(Instant::now()<deadline,"protected offload stalled");
            omni_native_runtime::io::sleep(Duration::from_millis(2)).await.unwrap();
        }
        for t in tokens {assert!(matches!(scheduler.status(t).unwrap(),TransferStatus::Complete {source_retired:true,..}));}
        assert_eq!(transport.pool_usage(&hot.location).unwrap().available,2,"hot tier freed after offloading protected pages");
        // Protected pages remain readable on warm, and unbacked eviction on warm still fails!
        assert_eq!(store.acquire(&page(0),&warm).unwrap().read().unwrap(),vec![1;8]);
        assert!(store.evict(&page(0),&warm).await.is_err());
        // Even terminal reclaim cannot delete protected pages with no cold backup.
        worker::reclaim_capacity(&scheduler.shared,&[(warm.clone(),1,1)],&HashSet::new(),false).await.unwrap();
        assert_eq!(transport.pool_usage(&warm.location).unwrap().available,0,"protected pages without cold backup must never be deleted");
        // Offload warm -> cold and retire warm via backed reclaim.
        drop(store.copy(&page(0),&warm,&cold).await.unwrap());
        worker::reclaim_capacity(&scheduler.shared,&[(warm.clone(),1,1)],&HashSet::new(),false).await.unwrap();
        assert_eq!(transport.pool_usage(&warm.location).unwrap().available,1,"backed protected page retires cleanly from warm");
        assert_eq!(store.acquire(&page(0),&cold).unwrap().read().unwrap(),vec![1;8]);
        // On terminal cold tier with no further backup, protected page STILL cannot be evicted.
        worker::reclaim_capacity(&scheduler.shared,&[(cold.clone(),1,1)],&HashSet::new(),false).await.unwrap();
        assert_eq!(transport.pool_usage(&cold.location).unwrap().available,1,"last copy on terminal tier stays protected");
    }) }
    #[test]
    fn prefix_match_capacity_wait_preserves_tickets_and_triggers_tier_demand_offload() { omni_native_runtime::task::block_on(async {
        use crate::global_param::{metadata::redis::RedisMetadata,request_refs::GlobalRequestRefs};
        use crate::service::remote::RemoteMaterializer;
        let transport=Arc::new(LocalTransport::default());
        let key=|pool:&str|ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let source=key("source");
        let hot=key("hot");
        let warm=key("warm");
        transport.register_location(source.location.clone(),4,8).unwrap();
        transport.register_location(hot.location.clone(),2,8).unwrap();
        transport.register_location(warm.location.clone(),4,8).unwrap();
        let metadata=Arc::new(RedisMetadata::new_local("prefix-tier-demand").unwrap());
        let store=Arc::new(ReplicaStore::with_metadata(transport.clone(),Some(metadata.clone())));
        use crate::core::layout::{LayoutSpec,TensorSchema,DType,Codec};
        store.register_component_layout("full".into(),"kv".into(),LayoutSpec {version:2,
            sub_axes:vec![vec!["kv".into()]],slice_axes:vec![vec!["0".into()]],
            tensor:TensorSchema {page_size:8,mid_shape:vec![],post_shape:vec![],dtype:DType::U8,dummy_prefix_rows:0,sliding_window:None},
            codec:Codec::L1Block {}}).unwrap();let page=|id:u64|PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:id};
        metadata.configure(&page(0),vec!["full".into()],vec![vec!["full".into()]]).await.unwrap();
        metadata.heartbeat(&page(0),"local",1,60_000).await.unwrap();
        // Fill hot tier with 2 unbacked pages, and put 2 target pages on source.
        for id in 0..2 {drop(store.initialize(&page(id),&hot,&[(id+1) as u8;8]).await.unwrap());}
        for id in 10..12 {drop(store.initialize(&page(id),&source,&[(id+1) as u8;8]).await.unwrap());}
        let scheduler=PhysicalTransfers::new(1,store.clone(),TransferLimits {workers:2,capacity:16,reserved_demand:2,max_records:64,max_active_bytes:1024,aging_ms:100}).unwrap();
        let tiers=Arc::new(TierMaintenance::new(vec![
            TierPolicy {watermark_enabled:true,source:hot.clone(),target:warm.clone(),high_percent:90,low_percent:10,batch_pages:4},
        ]).unwrap());
        scheduler.bind_tier_maintenance(&tiers);
        let refs=Arc::new(GlobalRequestRefs::new(1,64,store.clone()).unwrap());
        let materializer=Arc::new(RemoteMaterializer::local(store.clone(),1024).unwrap());
        let owner=scheduler.open_owner().unwrap();
        scheduler.bind_global_references(owner,refs.clone()).unwrap();
        scheduler.submit_prefix_match(owner,1,1,vec![vec![(page(10),hot.clone()),(page(11),hot.clone())]],refs.clone(),metadata.clone(),Some(materializer)).unwrap();
        // Wait until PrefixWork parks on WaitingCapacity with explicit tickets & exact demand!
        let deadline=Instant::now()+Duration::from_secs(5);
        loop {
            let reports=scheduler.poll_request(owner,1).unwrap();
            let demand={let state=scheduler.shared.state.lock();state_capacity_needs(&state)};
            if reports.iter().any(|r|matches!(r.status,TransferStatus::WaitingCapacity))
                && demand.get(&hot.location)==Some(&Some(2))
            {
                break;
            }
            assert!(Instant::now()<deadline,"PrefixWork did not report exact tier demand: reports={reports:?} demand={demand:?}");
            omni_native_runtime::io::sleep(Duration::from_millis(2)).await.unwrap();
        }
        // TierMaintenance tick sees exact demand=2, offloads+retires both hot pages to warm, and PrefixWork completes!
        loop {
            tiers.tick_with_foreground(&scheduler,true).unwrap();
            let reports=scheduler.poll_request(owner,1).unwrap();
            if reports.iter().any(|r|matches!(r.status,TransferStatus::PrefixMatched {pages:2,..})) {break;}
            assert!(Instant::now()<deadline,"PrefixWork stalled despite tier demand offload: {reports:?}");
            omni_native_runtime::io::sleep(Duration::from_millis(2)).await.unwrap();
        }
        assert_eq!(store.acquire(&page(0),&warm).unwrap().read().unwrap(),vec![1;8]);
        assert_eq!(store.acquire(&page(1),&warm).unwrap().read().unwrap(),vec![2;8]);
        assert_eq!(store.acquire(&page(10),&hot).unwrap().read().unwrap(),vec![11;8]);
        assert_eq!(store.acquire(&page(11),&hot).unwrap().read().unwrap(),vec![12;8]);
        scheduler.close_owner(owner).unwrap();
    }) }
    #[test]
    fn demand_defer_caps_at_50ms_resets_on_submit_and_ignores_in_flight_tail_blocking() {
        omni_native_runtime::task::block_on(async {
            use std::sync::atomic::{AtomicBool, Ordering};
            struct GatedCopy {
                local: Arc<LocalTransport>,
                gate_copies: AtomicBool,
                entered: AtomicBool,
            }
            impl Transport for GatedCopy {
                fn capacity_events(&self) -> Option<Arc<crate::memory::CapacityEvents>> { self.local.capacity_events() }
                fn aligned_group_locations(&self, l: &Location) -> Result<Vec<Location>> { self.local.aligned_group_locations(l) }
                fn pool_usage(&self, l: &Location) -> Result<crate::memory::PoolUsage> { self.local.pool_usage(l) }
                fn allocate_replica(&self, l: &Location, b: usize) -> Result<Allocation> { self.local.allocate_replica(l, b) }
                fn allocate_replicas(&self, l: &Location, b: usize, c: usize) -> Result<Vec<Allocation>> { self.local.allocate_replicas(l, b, c) }
                fn allocate_group(&self, r: &[(Location, usize, usize)]) -> Result<Vec<Vec<Allocation>>> { self.local.allocate_group(r) }
                fn allocate_aligned_group(&self, r: &[(Location, usize, usize)]) -> Result<Vec<Vec<Allocation>>> { self.local.allocate_aligned_group(r) }
                fn allocate_requests(&self, l: &Location, b: usize, c: &[usize]) -> Result<Vec<Result<Vec<Allocation>>>> { self.local.allocate_requests(l, b, c) }
                fn write_replica(&self, a: &Allocation, d: &[u8]) -> crate::memory::Completion { self.local.write_replica(a, d) }
                fn read_replica(&self, a: &Allocation) -> Result<Vec<u8>> { self.local.read_replica(a) }
                fn try_read_replica(&self, a: &Allocation) -> Result<Option<Vec<u8>>> { self.local.try_read_replica(a) }
                fn free_replica(&self, a: &Allocation) -> Result<()> { self.local.free_replica(a) }
                fn free_replicas(&self, a: &[Allocation]) -> Result<()> { self.local.free_replicas(a) }
                fn free_group(&self, a: &[Allocation]) -> Result<()> { self.local.free_group(a) }
                fn copy_replicas_async(self: Arc<Self>, copies: Vec<(Allocation, Allocation)>) -> std::pin::Pin<Box<dyn std::future::Future<Output = crate::memory::Completion> + Send>> {
                    Box::pin(async move {
                        if self.gate_copies.load(Ordering::Acquire) {
                            self.entered.store(true, Ordering::Release);
                            while self.gate_copies.load(Ordering::Acquire) {
                                let _ = omni_native_runtime::io::sleep(Duration::from_millis(1)).await;
                            }
                        }
                        self.local.clone().copy_replicas_async(copies).await
                    })
                }
            }

            let transport = Arc::new(GatedCopy {
                local: Arc::new(LocalTransport::default()),
                gate_copies: AtomicBool::new(false),
                entered: AtomicBool::new(false),
            });
            let key = |pool: &str| ReplicaKey {
                layout: "full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: pool.into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            let hot = key("hot");
            let cold = key("cold");
            transport.local.register_location(hot.location.clone(), 4, 8).unwrap();
            transport.local.register_location(cold.location.clone(), 8, 8).unwrap();
            let store = Arc::new(ReplicaStore::new(transport.clone()));
            let page = |id| PageIdentity { parameter: "kv".into(), revision: "r".into(), schema: "s".into(), component: "kv".into(), page_id: id };
            let ns = crate::global_param::replicas::prefix_topology::PrefixNamespace::new("kv".into(), "r".into(), "s".into());
            store.prefix_topology().register_sequence(&ns, &[0, 1, 2, 3]);
            for id in 0..4u64 {
                drop(store.initialize(&page(id), &hot, &[(id + 1) as u8; 8]).await.unwrap());
            }
            let scheduler = PhysicalTransfers::new(
                1,
                store.clone(),
                TransferLimits { workers: 1, capacity: 32, reserved_demand: 2, max_records: 64, max_active_bytes: 1024, aging_ms: 100 },
            ).unwrap();

            // 1) Demand backoff caps at TIER_DEMAND_RETRY_MAX_MS (50ms) and resets across soft -> demand transitions.
            let mut retry_map = HashMap::new();
            for _ in 0..10 {
                defer(&mut retry_map, &hot.location, &cold.location, &scheduler, false);
            }
            assert_eq!(retry_map[&hot.location].delay, crate::global_param::limits::RETRY_BACKOFF_MAX_MS);
            defer(&mut retry_map, &hot.location, &cold.location, &scheduler, true);
            assert_eq!(retry_map[&hot.location].delay, crate::global_param::limits::RETRY_BACKOFF_INITIAL_MS);
            assert!(retry_map[&hot.location].for_demand);
            for _ in 0..10 {
                defer(&mut retry_map, &hot.location, &cold.location, &scheduler, true);
            }
            assert_eq!(retry_map[&hot.location].delay, crate::global_param::limits::TIER_DEMAND_RETRY_MAX_MS);

            // 2) Successful submit (`Ok(tokens)`) clears stale retry state, and an in-flight tail
            //    (`underway > 0`) hiding PrefixTailOnly ancestors does NOT arm retry backoff.
            let tiers = Arc::new(TierMaintenance::new(vec![TierPolicy {
                watermark_enabled: true,
                source: hot.clone(),
                target: cold.clone(),
                high_percent: 90,
                low_percent: 50,
                batch_pages: 4,
            }]).unwrap());
            scheduler.bind_tier_maintenance(&tiers);
            let owner = scheduler.open_owner().unwrap();
            let refs = Arc::new(crate::global_param::request_refs::GlobalRequestRefs::new(1, 32, store.clone()).unwrap());
            let insert_parked_waiter = |job_id: u64, op: u64| {
                let scope = scheduler.request_scopes(&[(owner, op)]).unwrap().remove(0);
                let ticket = scheduler.shared.events.ticket(&hot.location).unwrap();
                let mut state = scheduler.shared.state.lock();
                let plan = crate::global_param::allocation_group::AllocationGroup::from(
                    crate::global_param::allocation_plan::AllocationPlan {
                        target: hot.clone(),
                        page_bytes: 8,
                        read_pages: vec![].into(),
                        cow_sources: vec![],
                        scratch_pages: 4,
                        cow_copy_bytes: vec![],
                    },
                ).into();
                let mut parked = Job::new(
                    Pending {
                        plan: WorkPlan::Allocation(work::AllocationWork {
                            plan,
                            refs: refs.clone(),
                            scope,
                            operation: op,
                            preload_retry: Mutex::new(None),
                            wait_override: None,
                        }),
                        bytes: 8,
                        waiting_for: Some(vec![ticket]),
                        after: vec![],
                        frontier: vec![],
                    },
                    Instant::now(),
                    None,
                    false,
                );
                parked.capacity_pressure = vec![hot.location.clone()];
                state.jobs.insert(job_id, parked);
                state.queue.insert(job_id);
            };
            insert_parked_waiter(9101, 1);

            // Hold the tail page `3` actively in-flight (`underway = 1`) so PrefixTailOnly + in_flight_pages
            // hides ancestors `[0, 1, 2]` while demand still wants `count = 3`.
            transport.entered.store(false, Ordering::Release);
            transport.gate_copies.store(true, Ordering::Release);
            let tail_tok = scheduler.submit(TransferPlan {
                page: page(3),
                source: hot.clone(),
                target: cold.clone(),
                kind: TransferKind::Offload,
                retire_source: true,
                queue_timeout: None,
            }).unwrap();
            let enter_deadline = Instant::now() + Duration::from_secs(5);
            while !transport.entered.load(Ordering::Acquire) {
                assert!(Instant::now() < enter_deadline, "timed out waiting for gated tail copy");
                omni_native_runtime::io::sleep(Duration::from_millis(1)).await.unwrap();
            }
            {
                let mut monitor = tiers.monitor.lock();
                monitor.pending.push((tail_tok, hot.location.clone(), true));
                monitor.retry.clear();
            }
            let tick = tiers.tick_with_foreground(&scheduler, true).unwrap();
            assert_eq!(tick.queued, 0, "in-flight tail blocks PrefixTailOnly ancestors");
            assert!(
                !tiers.monitor.lock().retry.contains_key(&hot.location),
                "empty scan while underway > 0 must NOT arm backoff"
            );

            // Remove waiter 9101 cleanly before releasing the tail copy, let page 3 retire,
            // then park a fresh waiter 9102 and verify `Ok(tokens)` clears a stale retry entry.
            {
                let mut state = scheduler.shared.state.lock();
                state.queue.remove(&9101);
                state.jobs.remove(&9101);
            }
            transport.gate_copies.store(false, Ordering::Release);
            let deadline = Instant::now() + Duration::from_secs(5);
            while !scheduler.status(tail_tok).unwrap().has_result() {
                assert!(Instant::now() < deadline);
                omni_native_runtime::io::sleep(Duration::from_millis(2)).await.unwrap();
            }
            tiers.monitor.lock().pending.clear();
            let _ = scheduler.forget(tail_tok);
            insert_parked_waiter(9102, 2);
            {
                let mut monitor = tiers.monitor.lock();
                monitor.retry.insert(
                    hot.location.clone(),
                    Retry {
                        until: Instant::now() - Duration::from_millis(1),
                        delay: 50,
                        tickets: vec![],
                        for_demand: true,
                    },
                );
            }
            let submitted = tiers.tick_with_foreground(&scheduler, true).unwrap();
            assert!(submitted.queued > 0);
            assert!(
                !tiers.monitor.lock().retry.contains_key(&hot.location),
                "Ok(tokens) submit must immediately clear stale retry entry"
            );
            {
                let mut state = scheduler.shared.state.lock();
                state.queue.remove(&9102);
                state.jobs.remove(&9102);
            }
            let _ = scheduler.close_owner(owner);
        });
    }

    #[test]
    fn multi_job_wave_failure_defers_once_per_tick_and_partial_success_clears_retry() {
        omni_native_runtime::task::block_on(async {
            use std::sync::atomic::{AtomicUsize, Ordering};
            struct FailCopyTransport {
                local: Arc<LocalTransport>,
                fail_remaining: AtomicUsize,
            }
            impl Transport for FailCopyTransport {
                fn capacity_events(&self) -> Option<Arc<crate::memory::CapacityEvents>> { self.local.capacity_events() }
                fn pool_usage(&self, l: &Location) -> Result<crate::memory::PoolUsage> { self.local.pool_usage(l) }
                fn allocate_replica(&self, l: &Location, b: usize) -> Result<Allocation> { self.local.allocate_replica(l, b) }
                fn allocate_replicas(&self, l: &Location, b: usize, c: usize) -> Result<Vec<Allocation>> { self.local.allocate_replicas(l, b, c) }
                fn aligned_group_locations(&self, l: &Location) -> Result<Vec<Location>> { self.local.aligned_group_locations(l) }
                fn allocate_group(&self, r: &[(Location, usize, usize)]) -> Result<Vec<Vec<Allocation>>> { self.local.allocate_group(r) }
                fn allocate_aligned_group(&self, r: &[(Location, usize, usize)]) -> Result<Vec<Vec<Allocation>>> { self.local.allocate_aligned_group(r) }
                fn allocate_requests(&self, l: &Location, b: usize, c: &[usize]) -> Result<Vec<Result<Vec<Allocation>>>> { self.local.allocate_requests(l, b, c) }
                fn write_replica(&self, a: &Allocation, d: &[u8]) -> crate::memory::Completion { self.local.write_replica(a, d) }
                fn read_replica(&self, a: &Allocation) -> Result<Vec<u8>> { self.local.read_replica(a) }
                fn try_read_replica(&self, a: &Allocation) -> Result<Option<Vec<u8>>> { self.local.try_read_replica(a) }
                fn free_replica(&self, a: &Allocation) -> Result<()> { self.local.free_replica(a) }
                fn free_replicas(&self, a: &[Allocation]) -> Result<()> { self.local.free_replicas(a) }
                fn free_group(&self, a: &[Allocation]) -> Result<()> { self.local.free_group(a) }
                fn copy_replicas_async(self: Arc<Self>, copies: Vec<(Allocation, Allocation)>) -> std::pin::Pin<Box<dyn std::future::Future<Output = crate::memory::Completion> + Send>> {
                    Box::pin(async move {
                        let prev = self.fail_remaining.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1));
                        if prev.is_ok() {
                            return crate::memory::Completion::FailedSafe("injected transient io failure".into());
                        }
                        self.local.clone().copy_replicas_async(copies).await
                    })
                }
            }

            let transport = Arc::new(FailCopyTransport {
                local: Arc::new(LocalTransport::default()),
                fail_remaining: AtomicUsize::new(100),
            });
            let key = |pool: &str| ReplicaKey {
                layout: "full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: pool.into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            let hot = key("hot");
            let cold = key("cold");
            // Keep usage = 8/10 (80%): between low=50% and high=90%, so non-demand tick only reconciles tracked jobs.
            transport.local.register_location(hot.location.clone(), 10, 8).unwrap();
            transport.local.register_location(cold.location.clone(), 16, 8).unwrap();
            let store = Arc::new(ReplicaStore::new(transport.clone()));
            let page = |id| PageIdentity { parameter: "kv".into(), revision: "r".into(), schema: "s".into(), component: "kv".into(), page_id: id };
            for id in 0..8u64 {
                drop(store.initialize(&page(id), &hot, &[(id + 1) as u8; 8]).await.unwrap());
            }
            let scheduler = PhysicalTransfers::new(
                1,
                store.clone(),
                TransferLimits { workers: 1, capacity: 32, reserved_demand: 2, max_records: 64, max_active_bytes: 1024, aging_ms: 100 },
            ).unwrap();
            let tiers = TierMaintenance::new(vec![TierPolicy {
                watermark_enabled: true,
                source: hot.clone(),
                target: cold.clone(),
                high_percent: 90,
                low_percent: 50,
                batch_pages: 8,
            }]).unwrap();

            // Wave 1: 8 failed demand jobs reconciled in one tick -> delay must be INITIAL (10ms), not 10*2^7.
            let mut tokens = Vec::new();
            for id in 0..8u64 {
                tokens.push(scheduler.submit(TransferPlan {
                    page: page(id),
                    source: hot.clone(),
                    target: cold.clone(),
                    kind: TransferKind::Offload,
                    retire_source: true,
                    queue_timeout: None,
                }).unwrap());
            }
            let deadline = Instant::now() + Duration::from_secs(5);
            while tokens.iter().any(|t| !scheduler.status(*t).unwrap().has_result()) {
                assert!(Instant::now() < deadline);
                omni_native_runtime::io::sleep(Duration::from_millis(2)).await.unwrap();
            }
            tiers.monitor.lock().pending.extend(tokens.into_iter().map(|t| (t, hot.location.clone(), true)));
            tiers.tick_with_foreground(&scheduler, false).unwrap();
            assert_eq!(
                tiers.monitor.lock().retry.get(&hot.location).map(|r| r.delay),
                Some(crate::global_param::limits::RETRY_BACKOFF_INITIAL_MS),
                "reconciling 8 failed jobs in one tick must advance backoff only once (10ms)"
            );

            // Wave 2: 8 more failures in a second tick -> delay advances one step (20ms), never exploding in one tick.
            let mut tokens2 = Vec::new();
            for id in 0..8u64 {
                tokens2.push(scheduler.submit(TransferPlan {
                    page: page(id),
                    source: hot.clone(),
                    target: cold.clone(),
                    kind: TransferKind::Offload,
                    retire_source: true,
                    queue_timeout: None,
                }).unwrap());
            }
            while tokens2.iter().any(|t| !scheduler.status(*t).unwrap().has_result()) {
                assert!(Instant::now() < deadline);
                omni_native_runtime::io::sleep(Duration::from_millis(2)).await.unwrap();
            }
            tiers.monitor.lock().pending.extend(tokens2.into_iter().map(|t| (t, hot.location.clone(), true)));
            tiers.tick_with_foreground(&scheduler, false).unwrap();
            assert_eq!(
                tiers.monitor.lock().retry.get(&hot.location).map(|r| r.delay),
                Some(crate::global_param::limits::RETRY_BACKOFF_INITIAL_MS * 2),
            );

            // Wave 3: partial success (1 failure + 3 successes) reconciled together -> clears retry!
            transport.fail_remaining.store(1, Ordering::Release);
            let mut tokens3 = Vec::new();
            for id in 0..4u64 {
                let tok = scheduler.submit(TransferPlan {
                    page: page(id),
                    source: hot.clone(),
                    target: cold.clone(),
                    kind: TransferKind::Offload,
                    retire_source: false,
                    queue_timeout: None,
                }).unwrap();
                while !scheduler.status(tok).unwrap().has_result() {
                    assert!(Instant::now() < deadline);
                    omni_native_runtime::io::sleep(Duration::from_millis(2)).await.unwrap();
                }
                tokens3.push(tok);
            }
            let w3_statuses: Vec<_> = tokens3.iter().map(|t| scheduler.status(*t).unwrap()).collect();
            tiers.monitor.lock().pending.extend(tokens3.into_iter().map(|t| (t, hot.location.clone(), false)));
            tiers.tick_with_foreground(&scheduler, false).unwrap();
            let retry_after = tiers.monitor.lock().retry.get(&hot.location).map(|r| (r.delay, r.for_demand));
            assert!(
                retry_after.is_none(),
                "partial wave success must clear retry instead of letting one trailing failure re-arm backoff; retry={retry_after:?}, w3_statuses={w3_statuses:?}"
            );
        });
    }

    #[test]
    fn demand_preemption_never_cancels_running_soft_backup_and_cancelled_single_group_skips_io() {
        omni_native_runtime::task::block_on(async {
            use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
            struct CountingGatedTransport {
                local: Arc<LocalTransport>,
                copy_calls: AtomicUsize,
                gate_first: AtomicBool,
                entered: AtomicBool,
                released: AtomicBool,
            }
            impl Transport for CountingGatedTransport {
                fn capacity_events(&self) -> Option<Arc<crate::memory::CapacityEvents>> { self.local.capacity_events() }
                fn aligned_group_locations(&self, l: &Location) -> Result<Vec<Location>> { self.local.aligned_group_locations(l) }
                fn pool_usage(&self, l: &Location) -> Result<crate::memory::PoolUsage> { self.local.pool_usage(l) }
                fn allocate_replica(&self, l: &Location, b: usize) -> Result<Allocation> { self.local.allocate_replica(l, b) }
                fn allocate_replicas(&self, l: &Location, b: usize, c: usize) -> Result<Vec<Allocation>> { self.local.allocate_replicas(l, b, c) }
                fn allocate_group(&self, r: &[(Location, usize, usize)]) -> Result<Vec<Vec<Allocation>>> { self.local.allocate_group(r) }
                fn allocate_aligned_group(&self, r: &[(Location, usize, usize)]) -> Result<Vec<Vec<Allocation>>> { self.local.allocate_aligned_group(r) }
                fn allocate_requests(&self, l: &Location, b: usize, c: &[usize]) -> Result<Vec<Result<Vec<Allocation>>>> { self.local.allocate_requests(l, b, c) }
                fn write_replica(&self, a: &Allocation, d: &[u8]) -> crate::memory::Completion { self.local.write_replica(a, d) }
                fn read_replica(&self, a: &Allocation) -> Result<Vec<u8>> { self.local.read_replica(a) }
                fn try_read_replica(&self, a: &Allocation) -> Result<Option<Vec<u8>>> { self.local.try_read_replica(a) }
                fn free_replica(&self, a: &Allocation) -> Result<()> { self.local.free_replica(a) }
                fn free_replicas(&self, a: &[Allocation]) -> Result<()> { self.local.free_replicas(a) }
                fn free_group(&self, a: &[Allocation]) -> Result<()> { self.local.free_group(a) }
                fn copy_replicas_async(self: Arc<Self>, copies: Vec<(Allocation, Allocation)>) -> std::pin::Pin<Box<dyn std::future::Future<Output = crate::memory::Completion> + Send>> {
                    Box::pin(async move {
                        self.copy_calls.fetch_add(1, Ordering::AcqRel);
                        if self.gate_first.swap(false, Ordering::AcqRel) {
                            self.entered.store(true, Ordering::Release);
                            while !self.released.load(Ordering::Acquire) {
                                let _ = omni_native_runtime::io::sleep(Duration::from_millis(1)).await;
                            }
                        }
                        self.local.clone().copy_replicas_async(copies).await
                    })
                }
            }

            let transport = Arc::new(CountingGatedTransport {
                local: Arc::new(LocalTransport::default()),
                copy_calls: AtomicUsize::new(0),
                gate_first: AtomicBool::new(true),
                entered: AtomicBool::new(false),
                released: AtomicBool::new(false),
            });
            let dir = tempfile::tempdir().unwrap();
            let hot = ReplicaKey {
                layout: "full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "host".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            let cold = ReplicaKey {
                layout: "full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "ssd".into(),
                    storage: StorageMedium::File { volume: "ssd".into() },
                },
            };
            transport.local.register_location(hot.location.clone(), 4, 8).unwrap();
            transport.local.register_temporary_file_location(cold.location.clone(), dir.path(), 8, 8, FileDurability::SyncData).unwrap();
            transport.local.bind_aligned_group(std::slice::from_ref(&hot.location)).unwrap();
            transport.local.bind_aligned_group(std::slice::from_ref(&cold.location)).unwrap();
            let store = Arc::new(ReplicaStore::new(transport.clone()));
            let page = |id| PageIdentity { parameter: "kv".into(), revision: "r".into(), schema: "s".into(), component: "kv".into(), page_id: id };
            for id in 0..4u64 {
                let alloc = transport.local.allocate_aligned_group(&[(hot.location.clone(), 8, 1)]).unwrap().remove(0).remove(0);
                assert!(matches!(transport.local.write_replica(&alloc, &[(id + 1) as u8; 8]), crate::memory::Completion::Complete));
                drop(store.adopt_completed(&[(page(id), hot.clone(), alloc)], || {}).await.unwrap());
            }
            let scheduler = PhysicalTransfers::new(
                1,
                store.clone(),
                TransferLimits { workers: 1, capacity: 32, reserved_demand: 2, max_records: 64, max_active_bytes: 1024, aging_ms: 100 },
            ).unwrap();
            let tiers = TierMaintenance::new(vec![TierPolicy {
                watermark_enabled: true,
                source: hot.clone(),
                target: cold.clone(),
                high_percent: 50,
                low_percent: 25,
                batch_pages: 2,
            }]).unwrap();

            // (a) Soft-watermark Host -> File submits 2-page wave and enters physical IO (`Running`).
            let soft = tiers.tick_with_foreground(&scheduler, true).unwrap();
            assert_eq!(soft.queued, 2);
            let enter_deadline = Instant::now() + Duration::from_secs(5);
            while !transport.entered.load(Ordering::Acquire) {
                assert!(Instant::now() < enter_deadline, "timed out waiting for gated soft backup");
                omni_native_runtime::io::sleep(Duration::from_millis(1)).await.unwrap();
            }
            let soft_tokens: Vec<_> = tiers.monitor.lock().pending.iter().map(|(t, _, _)| *t).collect();
            assert_eq!(soft_tokens.len(), 2);
            for &tok in &soft_tokens {
                assert!(matches!(scheduler.status(tok).unwrap(), TransferStatus::Running));
            }
            assert_eq!(transport.copy_calls.load(Ordering::Acquire), 1);

            // Inject demand waiter on `hot` so `retire_source` flips to true while soft wave is `Running`.
            let owner = scheduler.open_owner().unwrap();
            let scope = scheduler.request_scopes(&[(owner, 1)]).unwrap().remove(0);
            let refs = Arc::new(crate::global_param::request_refs::GlobalRequestRefs::new(1, 32, store.clone()).unwrap());
            let ticket = scheduler.shared.events.ticket(&hot.location).unwrap();
            {
                let mut state = scheduler.shared.state.lock();
                let plan = crate::global_param::allocation_group::AllocationGroup::from(
                    crate::global_param::allocation_plan::AllocationPlan {
                        target: hot.clone(),
                        page_bytes: 8,
                        read_pages: vec![].into(),
                        cow_sources: vec![],
                        scratch_pages: 2,
                        cow_copy_bytes: vec![],
                    },
                ).into();
                let mut parked = Job::new(
                    Pending {
                        plan: WorkPlan::Allocation(work::AllocationWork {
                            plan,
                            refs,
                            scope,
                            operation: 1,
                            preload_retry: Mutex::new(None),
                            wait_override: None,
                        }),
                        bytes: 8,
                        waiting_for: Some(vec![ticket]),
                        after: vec![],
                        frontier: vec![],
                    },
                    Instant::now(),
                    None,
                    false,
                );
                parked.capacity_pressure = vec![hot.location.clone()];
                state.jobs.insert(9201, parked);
                state.queue.insert(9201);
            }
            let _ = tiers.tick_with_foreground(&scheduler, true).unwrap();
            for &tok in &soft_tokens {
                assert!(
                    matches!(scheduler.status(tok).unwrap(), TransferStatus::Running),
                    "Running soft-watermark backup must NOT be cancelled on demand preemption"
                );
            }
            transport.released.store(true, Ordering::Release);
            let deadline = Instant::now() + Duration::from_secs(5);
            while soft_tokens.iter().any(|t| !scheduler.status(*t).unwrap().has_result()) {
                assert!(Instant::now() < deadline);
                omni_native_runtime::io::sleep(Duration::from_millis(2)).await.unwrap();
            }
            for &tok in &soft_tokens {
                assert!(
                    matches!(scheduler.status(tok).unwrap(), TransferStatus::Complete { .. }),
                    "in-flight soft backup must publish cleanly instead of discarding physical writes"
                );
            }
            {
                let mut state = scheduler.shared.state.lock();
                state.queue.remove(&9201);
                state.jobs.remove(&9201);
            }
            // Wait for any queued demand jobs to drain before testing pre-cancelled direct execution.
            let remaining: Vec<_> = tiers.monitor.lock().pending.iter().map(|(t, _, _)| *t).collect();
            while remaining.iter().any(|t| !scheduler.status(*t).unwrap().has_result()) {
                assert!(Instant::now() < deadline);
                omni_native_runtime::io::sleep(Duration::from_millis(2)).await.unwrap();
            }

            // (b) Pre-cancelled `run_single_group` & `run_group` must skip all copy IO (0 extra copy calls).
            let calls_before = transport.copy_calls.load(Ordering::Acquire);
            let mk_cancelled_pending = |pid: u64, job_id: u64| -> (u64, Pending) {
                let pending = Pending {
                    plan: WorkPlan::TierGroup(work::TierGroup {
                        anchor: TransferPlan {
                            page: page(pid),
                            source: hot.clone(),
                            target: cold.clone(),
                            kind: TransferKind::Offload,
                            retire_source: false,
                            queue_timeout: None,
                        },
                        routes: vec![(hot.clone(), cold.clone())],
                        merge: None,
                        source_anchors: Vec::new(),
                        capacity_retry: Mutex::new(None),
                    }),
                    bytes: 8,
                    waiting_for: None,
                    after: Vec::new(),
                    frontier: Vec::new(),
                };
                let mut job = Job::new(
                    Pending {
                        plan: WorkPlan::Copy(TransferPlan {
                            page: page(pid),
                            source: hot.clone(),
                            target: cold.clone(),
                            kind: TransferKind::Offload,
                            retire_source: false,
                            queue_timeout: None,
                        }),
                        bytes: 8,
                        waiting_for: None,
                        after: Vec::new(),
                        frontier: Vec::new(),
                    },
                    Instant::now(),
                    None,
                    false,
                );
                job.cancel();
                scheduler.shared.state.lock().jobs.insert(job_id, job);
                (job_id, pending)
            };
            let (id1, p1) = mk_cancelled_pending(0, 9301);
            let (_, _, ev1, out1) = run_single_group(&scheduler.shared, id1, p1).await;
            assert_eq!(ev1, Event::AbortConfirmed);
            assert!(matches!(out1, Some(Outcome::Cancelled)));
            let wave = vec![mk_cancelled_pending(0, 9302), mk_cancelled_pending(1, 9303)];
            let res = run_group(&scheduler.shared, wave).await;
            assert_eq!(res.len(), 2);
            for (_, _, ev, out) in res {
                assert_eq!(ev, Event::AbortConfirmed);
                assert!(matches!(out, Some(Outcome::Cancelled)));
            }
            assert_eq!(
                transport.copy_calls.load(Ordering::Acquire),
                calls_before,
                "cancelled TierGroup jobs must perform zero copy_replicas_async IO"
            );
            {
                let mut state = scheduler.shared.state.lock();
                for id in [9301, 9302, 9303] {
                    state.jobs.remove(&id);
                }
            }
            let _ = scheduler.close_owner(owner);
        });
    }

    #[test]
    fn deferred_tier_offload_wakes_immediately_on_last_reader_drop() {
        omni_native_runtime::task::block_on(async {
            let transport = Arc::new(LocalTransport::default());
            let key = |pool: &str| ReplicaKey {
                layout: "full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: pool.into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            let hot = key("hot");
            let cold = key("cold");
            for k in [&hot, &cold] {
                transport.register_location(k.location.clone(), 4, 8).unwrap();
            }
            let store = Arc::new(ReplicaStore::new(transport.clone()));
            let page = |id| PageIdentity { parameter: "kv".into(), revision: "r".into(), schema: "s".into(), component: "kv".into(), page_id: id };
            let mut readers = Vec::new();
            for id in 0..4u64 {
                readers.push(store.initialize(&page(id), &hot, &[id as u8; 8]).await.unwrap());
            }
            let scheduler = PhysicalTransfers::new(
                1,
                store,
                TransferLimits { workers: 1, capacity: 8, reserved_demand: 2, max_records: 16, max_active_bytes: 64, aging_ms: 100 },
            ).unwrap();
            let tiers = TierMaintenance::new(vec![TierPolicy {
                watermark_enabled: true,
                source: hot.clone(),
                target: cold,
                high_percent: 75,
                low_percent: 25,
                batch_pages: 2,
            }]).unwrap();
            // All 4 pages are leased -> full miss defers with backoff.
            assert_eq!(tiers.tick(&scheduler).unwrap().queued, 0);
            assert!(tiers.monitor.lock().retry.contains_key(&hot.location));
            // Push deadline far in the future so timer expiry cannot fire.
            tiers.monitor.lock().retry.get_mut(&hot.location).unwrap().until = Instant::now() + Duration::from_secs(60);
            assert_eq!(tiers.tick(&scheduler).unwrap().queued, 0);
            // Dropping a reader lease emits reclaimable(hot) without freeing any physical slot.
            readers.pop();
            let woke = tiers.tick(&scheduler).unwrap();
            assert_eq!(woke.queued, 1, "last-reader drop must immediately bypass deferred tier backoff");
        });
    }

    #[test]
    fn prefix_match_three_tier_full_hot_and_warm_with_partial_hot_page_cascades_without_livelock() {
        omni_native_runtime::task::block_on(async {
            use crate::global_param::{metadata::redis::RedisMetadata, request_refs::GlobalRequestRefs};
            use crate::service::remote::RemoteMaterializer;
            let transport = Arc::new(LocalTransport::default());
            let dir = tempfile::tempdir().unwrap();
            let key = |pool: &str, storage: StorageMedium| ReplicaKey {
                layout: "full".into(),
                location: Location { endpoint: "local".into(), epoch: 1, pool: pool.into(), storage },
            };
            let hot = key("hbm", StorageMedium::Host { numa: None, pinned: false });
            let warm = key("cpu", StorageMedium::Host { numa: None, pinned: false });
            let cold = key("ssd", StorageMedium::File { volume: "ssd".into() });
            transport.register_location(hot.location.clone(), 3, 8).unwrap();
            transport.register_location(warm.location.clone(), 3, 8).unwrap();
            transport.register_temporary_file_location(cold.location.clone(), dir.path(), 12, 8, FileDurability::SyncData).unwrap();
            let metadata = Arc::new(RedisMetadata::new_local("prefix-3tier-cascade").unwrap());
            let store = Arc::new(ReplicaStore::with_metadata(transport.clone(), Some(metadata.clone())));
            use crate::core::layout::{Codec, DType, LayoutSpec, TensorSchema};
            store.register_component_layout(
                "full".into(),
                "kv".into(),
                LayoutSpec {
                    version: 2,
                    sub_axes: vec![vec!["kv".into()]],
                    slice_axes: vec![vec!["0".into()]],
                    tensor: TensorSchema { page_size: 8, mid_shape: vec![], post_shape: vec![], dtype: DType::U8, dummy_prefix_rows: 0, sliding_window: None },
                    codec: Codec::L1Block {},
                },
            ).unwrap();
            let page = |id: u64| PageIdentity { parameter: "kv".into(), revision: "r".into(), schema: "s".into(), component: "kv".into(), page_id: id };
            metadata.configure(&page(0), vec!["full".into()], vec![vec!["full".into()]]).await.unwrap();
            metadata.heartbeat(&page(0), "local", 1, 60_000).await.unwrap();
            // Fill hot with unbacked pages 0, 1 plus partial hot target page 21; fill warm with 10, 11, 12; cold has 20, 22.
            for id in [0u64, 1, 21] {
                drop(store.initialize(&page(id), &hot, &[(id + 1) as u8; 8]).await.unwrap());
            }
            for id in [10u64, 11, 12] {
                drop(store.initialize(&page(id), &warm, &[(id + 1) as u8; 8]).await.unwrap());
            }
            for id in [20u64, 22] {
                drop(store.initialize(&page(id), &cold, &[(id + 1) as u8; 8]).await.unwrap());
            }
            let scheduler = PhysicalTransfers::new(
                1,
                store.clone(),
                TransferLimits { workers: 2, capacity: 32, reserved_demand: 4, max_records: 128, max_active_bytes: 1024, aging_ms: 100 },
            ).unwrap();
            let tiers = Arc::new(TierMaintenance::new(vec![
                TierPolicy { watermark_enabled: true, source: hot.clone(), target: warm.clone(), high_percent: 90, low_percent: 10, batch_pages: 4 },
                TierPolicy { watermark_enabled: true, source: warm.clone(), target: cold.clone(), high_percent: 90, low_percent: 10, batch_pages: 4 },
            ]).unwrap());
            scheduler.bind_tier_maintenance(&tiers);
            assert!(tiers.backup_has_capacity(&hot, &store), "recursive chain must see cold capacity");
            let refs = Arc::new(GlobalRequestRefs::new(1, 64, store.clone()).unwrap());
            let materializer = Arc::new(RemoteMaterializer::local(store.clone(), 1024).unwrap());
            let owner = scheduler.open_owner().unwrap();
            scheduler.bind_global_references(owner, refs.clone()).unwrap();
            scheduler.submit_prefix_match(
                owner,
                1,
                1,
                vec![vec![(page(20), hot.clone()), (page(21), hot.clone()), (page(22), hot.clone())]],
                refs.clone(),
                metadata.clone(),
                Some(materializer),
            ).unwrap();
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                tiers.tick_with_foreground(&scheduler, true).unwrap();
                let reports = scheduler.poll_request(owner, 1).unwrap();
                if reports.iter().any(|r| matches!(r.status, TransferStatus::PrefixMatched { pages: 3, .. })) {
                    break;
                }
                assert!(Instant::now() < deadline, "three-tier prefix match cascade livelocked: {reports:?}");
                omni_native_runtime::io::sleep(Duration::from_millis(5)).await.unwrap();
            }
            for id in [20u64, 21, 22] {
                assert_eq!(store.acquire(&page(id), &hot).unwrap().read().unwrap(), vec![(id + 1) as u8; 8]);
            }
            scheduler.close_owner(owner).unwrap();
        });
    }

    #[test]
    fn direct_retire_tier_group_wave_retires_already_backed_pages_in_single_batch() {
        omni_native_runtime::task::block_on(async {
            use std::sync::atomic::{AtomicUsize, Ordering};
            struct CountingFreeTransport {
                local: Arc<LocalTransport>,
                free_group_calls: AtomicUsize,
                copy_calls: AtomicUsize,
            }
            impl Transport for CountingFreeTransport {
                fn capacity_events(&self) -> Option<Arc<crate::memory::CapacityEvents>> { self.local.capacity_events() }
                fn aligned_group_locations(&self, l: &Location) -> Result<Vec<Location>> { self.local.aligned_group_locations(l) }
                fn pool_usage(&self, l: &Location) -> Result<crate::memory::PoolUsage> { self.local.pool_usage(l) }
                fn allocate_replica(&self, l: &Location, b: usize) -> Result<Allocation> { self.local.allocate_replica(l, b) }
                fn allocate_replicas(&self, l: &Location, b: usize, c: usize) -> Result<Vec<Allocation>> { self.local.allocate_replicas(l, b, c) }
                fn allocate_group(&self, r: &[(Location, usize, usize)]) -> Result<Vec<Vec<Allocation>>> { self.local.allocate_group(r) }
                fn allocate_aligned_group(&self, r: &[(Location, usize, usize)]) -> Result<Vec<Vec<Allocation>>> { self.local.allocate_aligned_group(r) }
                fn allocate_requests(&self, l: &Location, b: usize, c: &[usize]) -> Result<Vec<Result<Vec<Allocation>>>> { self.local.allocate_requests(l, b, c) }
                fn write_replica(&self, a: &Allocation, d: &[u8]) -> crate::memory::Completion { self.local.write_replica(a, d) }
                fn read_replica(&self, a: &Allocation) -> Result<Vec<u8>> { self.local.read_replica(a) }
                fn try_read_replica(&self, a: &Allocation) -> Result<Option<Vec<u8>>> { self.local.try_read_replica(a) }
                fn free_replica(&self, a: &Allocation) -> Result<()> { self.local.free_replica(a) }
                fn free_replicas(&self, a: &[Allocation]) -> Result<()> { self.local.free_replicas(a) }
                fn free_group(&self, a: &[Allocation]) -> Result<()> {
                    self.free_group_calls.fetch_add(1, Ordering::AcqRel);
                    self.local.free_group(a)
                }
                fn copy_replicas_async(self: Arc<Self>, copies: Vec<(Allocation, Allocation)>) -> std::pin::Pin<Box<dyn std::future::Future<Output = crate::memory::Completion> + Send>> {
                    self.copy_calls.fetch_add(1, Ordering::AcqRel);
                    self.local.clone().copy_replicas_async(copies)
                }
            }

            let transport = Arc::new(CountingFreeTransport {
                local: Arc::new(LocalTransport::default()),
                free_group_calls: AtomicUsize::new(0),
                copy_calls: AtomicUsize::new(0),
            });
            let dir = tempfile::tempdir().unwrap();
            let hot = ReplicaKey {
                layout: "full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "hbm-dr".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            let warm = ReplicaKey {
                layout: "full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "host-dr".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            let cold = ReplicaKey {
                layout: "full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "ssd-dr".into(),
                    storage: StorageMedium::File { volume: "ssd-dr".into() },
                },
            };
            transport.local.register_location(hot.location.clone(), 8, 8).unwrap();
            transport.local.register_location(warm.location.clone(), 8, 8).unwrap();
            transport
                .local
                .register_temporary_file_location(cold.location.clone(), dir.path(), 8, 8, FileDurability::SyncData)
                .unwrap();
            transport.local.bind_aligned_group(std::slice::from_ref(&hot.location)).unwrap();
            transport.local.bind_aligned_group(std::slice::from_ref(&warm.location)).unwrap();
            transport.local.bind_aligned_group(std::slice::from_ref(&cold.location)).unwrap();
            let store = Arc::new(ReplicaStore::new(transport.clone()));
            let page = |id| PageIdentity { parameter: "kv".into(), revision: "r".into(), schema: "s".into(), component: "kv".into(), page_id: id };
            // Pre-populate 6 pages on `hot` and `cold` (SSD), NOT on intermediate `warm` (Host),
            // so `tier_group_has_cold_backup` routes all 6 jobs into `direct_retire_jobs`.
            for id in 0..6u64 {
                let alloc = transport.local.allocate_aligned_group(&[(hot.location.clone(), 8, 1)]).unwrap().remove(0).remove(0);
                assert!(matches!(transport.local.write_replica(&alloc, &[(id + 1) as u8; 8]), crate::memory::Completion::Complete));
                drop(store.adopt_completed(&[(page(id), hot.clone(), alloc)], || {}).await.unwrap());
                let cold_alloc = transport.local.allocate_aligned_group(&[(cold.location.clone(), 8, 1)]).unwrap().remove(0).remove(0);
                assert!(matches!(transport.local.write_replica(&cold_alloc, &[(id + 1) as u8; 8]), crate::memory::Completion::Complete));
                drop(store.adopt_completed(&[(page(id), cold.clone(), cold_alloc)], || {}).await.unwrap());
            }
            let scheduler = PhysicalTransfers::new(
                1,
                store.clone(),
                TransferLimits { workers: 1, capacity: 32, reserved_demand: 2, max_records: 64, max_active_bytes: 1024, aging_ms: 100 },
            ).unwrap();
            let mut wave = Vec::new();
            for id in 0..6u64 {
                let job_id = 9600 + id;
                let mk_plan = || TransferPlan {
                    page: page(id),
                    source: hot.clone(),
                    target: warm.clone(),
                    kind: TransferKind::Offload,
                    retire_source: true,
                    queue_timeout: None,
                };
                let group_work = work::TierGroup {
                    anchor: mk_plan(),
                    routes: vec![(hot.clone(), warm.clone())],
                    merge: None,
                    source_anchors: Vec::new(),
                    capacity_retry: Mutex::new(None),
                };
                assert!(
                    tier_group_has_cold_backup(&store, &group_work),
                    "3-tier SSD-backed page must enter direct_retire_jobs"
                );
                let pending = Pending {
                    plan: WorkPlan::TierGroup(group_work),
                    bytes: 8,
                    waiting_for: None,
                    after: Vec::new(),
                    frontier: Vec::new(),
                };
                let mut job = Job::new(
                    Pending {
                        plan: WorkPlan::Copy(mk_plan()),
                        bytes: 8,
                        waiting_for: None,
                        after: Vec::new(),
                        frontier: Vec::new(),
                    },
                    Instant::now(),
                    None,
                    false,
                );
                job.launch();
                scheduler.shared.state.lock().jobs.insert(job_id, job);
                wave.push((job_id, pending));
            }
            let frees_before = transport.free_group_calls.load(Ordering::Acquire);
            let res = run_group(&scheduler.shared, wave).await;
            let frees_delta = transport.free_group_calls.load(Ordering::Acquire) - frees_before;
            assert_eq!(res.len(), 6);
            for (_, _, ev, out) in res {
                assert_eq!(ev, Event::CommitConfirmed);
                assert!(matches!(out, Some(Outcome::Complete { source_retired: true, retirement_error: None, .. })));
            }
            assert_eq!(
                transport.copy_calls.load(Ordering::Acquire),
                0,
                "direct_retire_jobs must perform zero Host copy IO"
            );
            assert_eq!(
                frees_delta, 1,
                "6 already-backed direct_retire_jobs must retire in ONE atomic free_group batch, not 6 serial retirements"
            );
            assert_eq!(transport.pool_usage(&hot.location).unwrap().available, 8);
            assert_eq!(transport.pool_usage(&warm.location).unwrap().available, 8);
            for id in 0..6u64 {
                assert!(!store.has_ready_replica(&page(id), &hot));
                assert!(!store.has_ready_replica(&page(id), &warm));
                assert_eq!(store.acquire(&page(id), &cold).unwrap().read().unwrap(), vec![(id + 1) as u8; 8]);
                scheduler.shared.state.lock().jobs.remove(&(9600 + id));
            }
        });
    }
}

#[cfg(test)]
mod preload_placement_tests {
    use super::*;
    use crate::memory::{Location,StorageMedium};
    fn key(pool:&str,storage:StorageMedium)->ReplicaKey {ReplicaKey {layout:"whole".into(),location:Location {endpoint:"local".into(),epoch:1,pool:pool.into(),storage}}}
    #[test]
    fn only_l1_gets_one_registered_fallback() {
        let l1=key("gpu",StorageMedium::Device {device:0});
        let l2=key("host",StorageMedium::Host {numa:None,pinned:false});
        let l3=key("file",StorageMedium::File {volume:"v".into()});
        let policy=|source,target|TierPolicy {watermark_enabled:false,source,target,high_percent:90,low_percent:80,batch_pages:8};
        let tiers=TierMaintenance::new(vec![policy(l1.clone(),l2.clone()),policy(l2.clone(),l3.clone())]).unwrap();
        assert_eq!(tiers.preload_fallback(&l1,"k"),Some(l2.clone()));
        assert_eq!(tiers.preload_fallback(&l2,"k"),None);
        assert_eq!(tiers.preload_feedback(&l1,"k",false),Some(l2.clone()));
        assert_eq!(tiers.preload_feedback(&l1,"k",true),Some(l3.clone()));
        assert_eq!(tiers.preload_feedback(&l2,"k",true),Some(l3.clone()));
        assert_eq!(tiers.preload_feedback(&l3,"k",true),Some(l3.clone()));
        assert_eq!(tiers.preload_feedback(&l3,"k",false),None);
        let direct_file=TierMaintenance::new(vec![policy(l1.clone(),l3)]).unwrap();
        assert_eq!(direct_file.preload_fallback(&l1,"k"),None,"never skip directly to L3");
        let mut missing=l1;missing.location.pool="unregistered".into();
        assert_eq!(tiers.preload_fallback(&missing,"k"),None);
    }
}

fn watermark_enabled()->bool {true}

#[cfg(test)]
mod registration_mapping_tests {
    use super::*;
    use crate::memory::{Location,StorageMedium};
    fn key(pool:&str)->ReplicaKey {ReplicaKey {layout:"whole".into(),location:Location {
        endpoint:"local".into(),epoch:1,pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}}}
    fn policy(source:ReplicaKey,target:ReplicaKey)->TierPolicy {TierPolicy {
        watermark_enabled:true,source,target,high_percent:80,low_percent:40,batch_pages:8}}
    #[test]
    fn registered_maps_follow_atomic_addition_reordering_and_removal() {
        let a=key("a");let b=key("b");let c=key("c");
        let tiers=TierMaintenance::new(vec![policy(a.clone(),b.clone())]).unwrap();
        let merge=LayoutMergePolicy {
            watermark_enabled:true,
            template:PageIdentity {parameter:"resource".into(),revision:"r".into(),schema:"s".into(),component:"left".into(),page_id:0},
            sources:vec![vec![("right".into(),key("right")),("left".into(),key("left"))]],
            targets:vec![("left".into(),key("out-left")),("right".into(),key("out-right"))],
            high_percent:80,low_percent:40,batch_pages:8};
        tiers.add_policy_batch(vec![policy(b.clone(),c.clone())],vec![merge.clone()]).unwrap();
        {
            let monitor=tiers.monitor.lock();let policies=tiers.policies.read();
            assert_eq!(policies[monitor.route_locations[&a.location]].source,a);
            assert_eq!(policies[monitor.route_locations[&b.location]].source,b);
            assert_eq!(monitor.merge_descriptors,vec![vec![(key("right"),key("out-right")),(key("left"),key("out-left"))]]);
        }
        let mut invalid=merge;invalid.targets.pop();
        assert!(tiers.add_policy_batch(vec![policy(c.clone(),key("d"))],vec![invalid]).is_err());
        assert!(!tiers.monitor.lock().route_locations.contains_key(&c.location));
        assert_eq!(tiers.monitor.lock().merge_descriptors.len(),1);
        tiers.remove_pools(&[a.location.clone(),key("out-right").location]);
        let monitor=tiers.monitor.lock();let policies=tiers.policies.read();
        assert!(!monitor.route_locations.contains_key(&a.location));
        assert_eq!(policies[monitor.route_locations[&b.location]].source,b);
        assert!(monitor.merge_descriptors.is_empty());
    }

    struct CountingMetadata {
        publish_calls:std::sync::atomic::AtomicUsize,
        publish_rows:std::sync::atomic::AtomicUsize,
        withdraw_calls:std::sync::atomic::AtomicUsize,
        withdraw_rows:std::sync::atomic::AtomicUsize}
    #[async_trait::async_trait]
    impl crate::global_param::metadata::ReplicaMetadata for CountingMetadata {
        async fn publish(&self,_:&PageIdentity,_:&ReplicaKey,_:&crate::memory::Allocation)->Result<()> {
            self.publish_calls.fetch_add(1,std::sync::atomic::Ordering::Relaxed);
            self.publish_rows.fetch_add(1,std::sync::atomic::Ordering::Relaxed);
            Ok(())
        }
        async fn publish_batch(&self,rows:&[(PageIdentity,ReplicaKey,crate::memory::Allocation)])->Result<()> {
            self.publish_calls.fetch_add(1,std::sync::atomic::Ordering::Relaxed);
            self.publish_rows.fetch_add(rows.len(),std::sync::atomic::Ordering::Relaxed);
            Ok(())
        }
        async fn publish_requests(&self,requests:&[crate::global_param::metadata::Publication])->Result<Vec<Result<()>>> {
            self.publish_calls.fetch_add(requests.len(),std::sync::atomic::Ordering::Relaxed);
            self.publish_rows.fetch_add(requests.iter().map(|r|r.pages.len()).sum(),std::sync::atomic::Ordering::Relaxed);
            Ok(requests.iter().map(|_|Ok(())).collect())
        }
        async fn withdraw(&self,_:&PageIdentity,_:&ReplicaKey,_:&crate::memory::Allocation)->Result<()> {
            self.withdraw_calls.fetch_add(1,std::sync::atomic::Ordering::Relaxed);
            self.withdraw_rows.fetch_add(1,std::sync::atomic::Ordering::Relaxed);
            Ok(())
        }
        async fn withdraw_batch(&self,rows:&[(PageIdentity,ReplicaKey,crate::memory::Allocation)])->Result<()> {
            self.withdraw_calls.fetch_add(1,std::sync::atomic::Ordering::Relaxed);
            self.withdraw_rows.fetch_add(rows.len(),std::sync::atomic::Ordering::Relaxed);
            Ok(())
        }
    }

    #[test]
    fn aligned_tier_group_wave_coalesces_copy_publish_and_retire() { omni_native_runtime::task::block_on(async {
        use crate::global_param::{local_transport::LocalTransport};
        use crate::Transport;
        let transport=Arc::new(LocalTransport::default());
        let hot:Vec<_>=(0..4).map(|c|key(&format!("hot-{c}"))).collect();
        let warm:Vec<_>=(0..4).map(|c|key(&format!("warm-{c}"))).collect();
        for k in hot.iter().chain(&warm) {transport.register_location(k.location.clone(),8,8).unwrap();}
        transport.bind_aligned_group(&hot.iter().map(|k|k.location.clone()).collect::<Vec<_>>()).unwrap();
        transport.bind_aligned_group(&warm.iter().map(|k|k.location.clone()).collect::<Vec<_>>()).unwrap();
        let metadata=Arc::new(CountingMetadata {
            publish_calls:Default::default(),publish_rows:Default::default(),
            withdraw_calls:Default::default(),withdraw_rows:Default::default()});
        let store=Arc::new(ReplicaStore::with_metadata(transport.clone(),Some(metadata.clone())));let page=|id:u64,c:usize|PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:format!("c{c}").into(),page_id:id};
        // Initialize 6 aligned KV pages (24 component rows total).
        for id in 0..6u64 {
            let allocs=transport.allocate_aligned_group(&hot.iter().map(|k|(k.location.clone(),8,1)).collect::<Vec<_>>()).unwrap();
            let rows=(0..4).map(|c| {
                let a=allocs[c][0].clone();
                assert!(matches!(transport.write_replica(&a,&[(id*10+c as u64) as u8;8]),crate::memory::Completion::Complete));
                (page(id,c),hot[c].clone(),a)
            }).collect::<Vec<_>>();
            drop(store.adopt_completed(&rows,||{}).await.unwrap());
        }
        let pub_before=metadata.publish_calls.load(std::sync::atomic::Ordering::Relaxed);
        let wd_before=metadata.withdraw_calls.load(std::sync::atomic::Ordering::Relaxed);
        // Submit all 6 aligned tier-group copy-and-retire plans in one batch with 1 worker.
        let scheduler=PhysicalTransfers::new(1,store.clone(),TransferLimits {
            workers:1,capacity:16,reserved_demand:2,max_records:64,max_active_bytes:1024*1024,aging_ms:100}).unwrap();
        let plans:Vec<_>=(0..6u64).map(|id|TransferPlan {
            page:page(id,0),source:hot[0].clone(),target:warm[0].clone(),
            kind:TransferKind::Offload,retire_source:true,queue_timeout:None}).collect();
        let routes:Vec<_>=hot.iter().cloned().zip(warm.iter().cloned()).collect();
        let tokens=scheduler.submit_tier_groups(plans,routes).unwrap();
        let deadline=Instant::now()+Duration::from_secs(5);
        while tokens.iter().any(|&t|!scheduler.status(t).unwrap().has_result()) {
            assert!(Instant::now()<deadline);
            std::thread::sleep(Duration::from_millis(2));
        }
        for &t in &tokens {
            assert!(matches!(scheduler.status(t).unwrap(),TransferStatus::Complete {source_retired:true,retirement_error:None,..}));
        }
        // All 6 pages must have moved from hot -> warm with exact bytes.
        for k in &hot {assert_eq!(transport.pool_usage(&k.location).unwrap().available,8);}
        for k in &warm {assert_eq!(transport.pool_usage(&k.location).unwrap().available,2);}
        for id in 0..6u64 {
            for c in 0..4 {
                assert!(store.acquire(&page(id,c),&hot[c]).is_err());
                assert_eq!(store.acquire(&page(id,c),&warm[c]).unwrap().read().unwrap(),vec![(id*10+c as u64) as u8;8]);
            }
        }
        // Coalescing must execute far fewer metadata publish/withdraw calls than 6 separate calls.
        let pub_delta=metadata.publish_calls.load(std::sync::atomic::Ordering::Relaxed)-pub_before;
        let wd_delta=metadata.withdraw_calls.load(std::sync::atomic::Ordering::Relaxed)-wd_before;
        assert!(pub_delta<6,"expected coalesced publish calls (<6), got {pub_delta}");
        assert!(wd_delta<6,"expected coalesced withdraw calls (<6), got {wd_delta}");
        assert_eq!(metadata.withdraw_rows.load(std::sync::atomic::Ordering::Relaxed),24);
    })}

    #[test]
    fn soft_device_watermark_defers_under_active_handoff_protection_until_emergency() {
        omni_native_runtime::task::block_on(async {
            use crate::global_param::local_transport::LocalTransport;
            let transport = Arc::new(LocalTransport::default());
            let dev = ReplicaKey {
                layout: "full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "gpu".into(),
                    storage: StorageMedium::Device { device: 0 }}};
            let host = ReplicaKey {
                layout: "full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "host".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false }}};
            if transport.register_device_location(dev.location.clone(), 16, 8).is_err() {
                // Fallback when running on a CPU-only host without CUDA runtime:
                // skip device-pool allocation check cleanly rather than simulating CUDA.
                return;
            }
            transport.register_location(host.location.clone(), 16, 8).unwrap();
            let store = Arc::new(ReplicaStore::new(transport));let page = |id| PageIdentity {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                component: "kv".into(),
                page_id: id};
            // Occupy 15/16 slots (> 90%, leaving 1 slot available so ordinary >10% check does NOT defer).
            for id in 0..15 {
                drop(store.initialize(&page(id), &dev, &[id as u8; 8]).await.unwrap());
            }
            let scheduler = PhysicalTransfers::new(
                1,
                store.clone(),
                TransferLimits { workers: 1, capacity: 8, reserved_demand: 2, max_records: 32, max_active_bytes: 64, aging_ms: 100 },
            ).unwrap();
            let tiers = TierMaintenance::new(vec![TierPolicy {
                watermark_enabled: true,
                source: dev.clone(),
                target: host.clone(),
                high_percent: 50,
                low_percent: 25,
                batch_pages: 8}]).unwrap();
            // Arm handoff protection on page 0 -> soft GPU watermark must defer while available > 0.
            store.protect_handoff_pages(None, &[page(0)], 1).unwrap();
            assert!(store.has_active_handoff_protections());
            let deferred = tiers.tick_with_foreground(&scheduler, true).unwrap();
            assert_eq!(deferred.queued, 0, "soft GPU watermark must defer under foreground + handoff protection");
            assert_eq!(deferred.deferred_foreground, 1);
            // Fill the last slot (available == 0 -> capacity emergency): soft GPU watermark must still proceed!
            drop(store.initialize(&page(15), &dev, &[15u8; 8]).await.unwrap());
            let emergency = tiers.tick_with_foreground(&scheduler, true).unwrap();
            assert!(emergency.queued > 0, "capacity emergency (available == 0) must still run");
            assert_eq!(emergency.deferred_foreground, 0);
        });
    }

    #[test]
    fn layout_merge_demand_propagates_to_all_aligned_intermediate_targets_not_only_first() {
        omni_native_runtime::task::block_on(async {
            use crate::{global_param::local_transport::LocalTransport, memory::FileDurability, Transport};
            let transport = Arc::new(LocalTransport::default());
            let dir = tempfile::tempdir().unwrap();
            let key = |pool: &str, storage: StorageMedium| ReplicaKey {
                layout: "full".into(),
                location: Location { endpoint: "local".into(), epoch: 1, pool: pool.into(), storage },
            };
            // Deliberately order merge targets so targets[0] ("warm-z") is NOT the
            // lexicographically smallest member ("warm-a") that schedules Host->SSD.
            let gpu0 = [
                ("l0".to_string(), key("gpu0-z", StorageMedium::Host { numa: None, pinned: false })),
                ("l1".to_string(), key("gpu0-a", StorageMedium::Host { numa: None, pinned: false })),
            ];
            let gpu1 = [
                ("l0".to_string(), key("gpu1-z", StorageMedium::Host { numa: None, pinned: false })),
                ("l1".to_string(), key("gpu1-a", StorageMedium::Host { numa: None, pinned: false })),
            ];
            let warm = [
                ("l0".to_string(), key("warm-z", StorageMedium::Host { numa: None, pinned: false })),
                ("l1".to_string(), key("warm-a", StorageMedium::Host { numa: None, pinned: false })),
            ];
            let cold = [
                ("l0".to_string(), key("cold-z", StorageMedium::File { volume: "ssd".into() })),
                ("l1".to_string(), key("cold-a", StorageMedium::File { volume: "ssd".into() })),
            ];
            for (_, k) in gpu0.iter().chain(&gpu1).chain(&warm) {
                transport.register_location(k.location.clone(), 2, 8).unwrap();
            }
            for (_, k) in &cold {
                transport
                    .register_temporary_file_location(k.location.clone(), dir.path(), 4, 8, FileDurability::SyncData)
                    .unwrap();
            }
            for group in [&warm[..], &cold[..]] {
                transport
                    .bind_aligned_group(&group.iter().map(|(_, k)| k.location.clone()).collect::<Vec<_>>())
                    .unwrap();
            }
            let store = Arc::new(ReplicaStore::new(transport.clone()));
            let page = |id: u64, comp: &str| PageIdentity {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                component: comp.into(),
                page_id: id,
            };
            // Fill warm (Host) completely so GPU -> Host cannot land until Host -> SSD retires a page.
            let warm_allocs = transport
                .allocate_aligned_group(&warm.iter().map(|(_, k)| (k.location.clone(), 8, 2)).collect::<Vec<_>>())
                .unwrap();
            let mut rows = Vec::new();
            for idx in 0..2 {
                for slot in 0..2 {
                    let alloc = warm_allocs[idx][slot].clone();
                    assert!(matches!(
                        transport.write_replica(&alloc, &[(10 + idx * 20 + slot) as u8; 8]),
                        crate::memory::Completion::Complete
                    ));
                    rows.push((page(100 + slot as u64, &warm[idx].0), warm[idx].1.clone(), alloc));
                }
            }
            drop(store.adopt_completed(&rows, || {}).await.unwrap());
            // Fill gpu0 (unaligned for simple Copy waiter) so there is zero free capacity and demand deficit > 0.
            for idx in 0..2 {
                for slot in 0..2 {
                    drop(store.initialize(&page(slot as u64, &gpu0[idx].0), &gpu0[idx].1, &[slot as u8; 8]).await.unwrap());
                }
            }
            // Keep page(100) pinned in warm via page(100) while leaving page(101) idle and eligible for Host->SSD retirement.
            let scheduler = PhysicalTransfers::new(
                1,
                store.clone(),
                TransferLimits { workers: 2, capacity: 16, reserved_demand: 2, max_records: 64, max_active_bytes: 1024, aging_ms: 100 },
            )
            .unwrap();
            let merge = LayoutMergePolicy {
                watermark_enabled: true,
                template: page(0, "l0"),
                sources: vec![gpu0.to_vec(), gpu1.to_vec()],
                targets: warm.to_vec(),
                high_percent: 90,
                low_percent: 50,
                batch_pages: 2,
            };
            let downstream = vec![
                TierPolicy { watermark_enabled: true, source: warm[0].1.clone(), target: cold[0].1.clone(), high_percent: 90, low_percent: 50, batch_pages: 2 },
                TierPolicy { watermark_enabled: true, source: warm[1].1.clone(), target: cold[1].1.clone(), high_percent: 90, low_percent: 50, batch_pages: 2 },
            ];
            let tiers = Arc::new(TierMaintenance::new(vec![]).unwrap());
            tiers.add_policy_batch(downstream, vec![merge]).unwrap();
            scheduler.bind_tier_maintenance(&tiers);
            // Submit a foreground demand copy targeting gpu0-z that parks on gpu0-z full capacity.
            let _waiter = scheduler
                .submit(TransferPlan {
                    page: page(100, "l0"),
                    source: warm[0].1.clone(),
                    target: gpu0[0].1.clone(),
                    kind: TransferKind::Demand,
                    retire_source: false,
                    queue_timeout: None,
                })
                .unwrap();
            let deadline = Instant::now() + Duration::from_secs(5);
            while transport.pool_usage(&warm[0].1.location).unwrap().available == 0 {
                tiers.tick_with_foreground(&scheduler, true).unwrap();
                assert!(Instant::now() < deadline, "Host->SSD demand retirement stalled when merge targets[0] != canonical min Host member");
                omni_native_runtime::io::sleep(Duration::from_millis(5)).await.unwrap();
            }
            assert!(transport.pool_usage(&warm[0].1.location).unwrap().available >= 1);
            assert!(transport.pool_usage(&warm[1].1.location).unwrap().available >= 1);
        });
    }

    #[test]
    fn macro_coherent_tier_offload_and_atomic_retirement_with_small_batch_pages() {
        use crate::transport::Transport;
        omni_native_runtime::task::block_on(async {
            let transport = Arc::new(crate::global_param::local_transport::LocalTransport::default());
            let gpu = ReplicaKey {
                layout: "kv_full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "gpu".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            let host = ReplicaKey {
                layout: "kv_full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "host".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            transport.register_location(gpu.location.clone(), 4, 8).unwrap();
            transport.register_location(host.location.clone(), 8, 8).unwrap();
            let store = Arc::new(ReplicaStore::new(transport.clone()));
            store.set_macro_page_policy(crate::global_param::replicas::macro_page::MacroPagePolicy::with_macro_pages(4).unwrap());
            let mk = |pid: u64| PageIdentity {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                component: "k".into(),
                page_id: pid,
            };
            let allocs = transport.allocate_replicas(&gpu.location, 8, 4).unwrap();
            let rows: Vec<_> = (1u64..=4)
                .zip(allocs.into_iter())
                .map(|(pid, alloc)| {
                    assert!(matches!(transport.write_replica(&alloc, &[pid as u8; 8]), crate::memory::Completion::Complete));
                    (mk(pid), gpu.clone(), alloc)
                })
                .collect();
            drop(
                store
                    .adopt_completed_macro_gated_with_diagnostics(&rows, &[1, 2, 3, 4], None, Some(64), true, || Ok(()), |_| {}, None)
                    .await
                    .unwrap(),
            );
            assert_eq!(transport.pool_usage(&gpu.location).unwrap().available, 0);

            let scheduler = PhysicalTransfers::new(
                1,
                store.clone(),
                TransferLimits { workers: 2, capacity: 16, reserved_demand: 2, max_records: 64, max_active_bytes: 1024, aging_ms: 100 },
            )
            .unwrap();
            let policy = TierPolicy {
                watermark_enabled: true,
                source: gpu.clone(),
                target: host.clone(),
                high_percent: 80,
                low_percent: 50,
                batch_pages: 2,
            };
            let tiers = Arc::new(TierMaintenance::new(vec![policy]).unwrap());
            scheduler.bind_tier_maintenance(&tiers);

            // Seed an extra page on host and submit a Demand copy into the full GPU so demand_deficit > 0 (`retire_source = true`).
            drop(store.initialize(&mk(99), &host, &[99u8; 8]).await.unwrap());
            let _waiter = scheduler
                .submit(TransferPlan {
                    page: mk(99),
                    source: host.clone(),
                    target: gpu.clone(),
                    kind: TransferKind::Demand,
                    retire_source: false,
                    queue_timeout: None,
                })
                .unwrap();

            let gpu_scope = crate::global_param::replicas::macro_page::MacroScope {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                anchor_location: gpu.location.clone(),
            };
            let host_scope = crate::global_param::replicas::macro_page::MacroScope {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                anchor_location: host.location.clone(),
            };
            let deadline = Instant::now() + Duration::from_secs(5);
            while store.macro_directory().get_block(&gpu_scope, 4).is_some() {
                tiers.tick_with_foreground(&scheduler, false).unwrap();
                // While still mounted on GPU, zero holes may be punched into the 4-page macro block!
                if store.macro_directory().get_block(&gpu_scope, 4).is_some() {
                    for pid in 1u64..=4 {
                        assert!(store.has_ready_replica(&mk(pid), &gpu), "partial tier retire punched hole at page {pid}");
                    }
                }
                assert!(Instant::now() < deadline, "macro-coherent tier offload failed to retire full block");
                omni_native_runtime::io::sleep(Duration::from_millis(5)).await.unwrap();
            }
            assert!(store.macro_directory().get_block(&host_scope, 4).is_some(), "host must mirror-mount full macro block");
            for pid in 1u64..=4 {
                assert!(store.has_ready_replica(&mk(pid), &host), "host missing backed page {pid}");
            }
            // GPU macro block was atomically retired (at least 3 free slots even after waiter lands page 99).
            assert!(transport.pool_usage(&gpu.location).unwrap().available >= 3);
        });
    }

    #[test]
    fn full_host_tier_macro_offload_never_cannibalizes_in_progress_partial_block() {
        use crate::transport::Transport;
        omni_native_runtime::task::block_on(async {
            let transport = Arc::new(crate::global_param::local_transport::LocalTransport::default());
            let gpu = ReplicaKey {
                layout: "kv_full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "gpu".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            let host = ReplicaKey {
                layout: "kv_full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "host".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            // GPU holds 1 macro block M1=[1..=4] (cap=4, full).
            // Host (cap=6) holds older macro block M0=[101..=104] PLUS first 2 pages of M1 ([1, 2], unmounted!),
            // so Host is 100% full (`available == 0`).
            transport.register_location(gpu.location.clone(), 4, 8).unwrap();
            transport.register_location(host.location.clone(), 6, 8).unwrap();
            let store = Arc::new(ReplicaStore::new(transport.clone()));
            store.set_macro_page_policy(
                crate::global_param::replicas::macro_page::MacroPagePolicy::with_macro_pages(4).unwrap(),
            );
            let mk = |pid: u64| PageIdentity {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                component: "k".into(),
                page_id: pid,
            };
            let gpu_allocs = transport.allocate_replicas(&gpu.location, 8, 4).unwrap();
            let gpu_rows: Vec<_> = (1u64..=4)
                .zip(gpu_allocs.into_iter())
                .map(|(pid, alloc)| {
                    assert!(matches!(transport.write_replica(&alloc, &[pid as u8; 8]), crate::memory::Completion::Complete));
                    (mk(pid), gpu.clone(), alloc)
                })
                .collect();
            drop(
                store
                    .adopt_completed_macro_gated_with_diagnostics(&gpu_rows, &[1, 2, 3, 4], None, Some(64), true, || Ok(()), |_| {}, None)
                    .await
                    .unwrap(),
            );
            let host_m0_allocs = transport.allocate_replicas(&host.location, 8, 4).unwrap();
            let host_m0_rows: Vec<_> = (101u64..=104)
                .zip(host_m0_allocs.into_iter())
                .map(|(pid, alloc)| {
                    assert!(matches!(transport.write_replica(&alloc, &[pid as u8; 8]), crate::memory::Completion::Complete));
                    (mk(pid), host.clone(), alloc)
                })
                .collect();
            drop(
                store
                    .adopt_completed_macro_gated_with_diagnostics(&host_m0_rows, &[101, 102, 103, 104], None, Some(64), true, || Ok(()), |_| {}, None)
                    .await
                    .unwrap(),
            );
            // Seed partial M1 pages [1, 2] onto Host (unmounted, backed on GPU) so Host has 0 free slots.
            for pid in [1u64, 2u64] {
                drop(store.copy(&mk(pid), &gpu, &host).await.unwrap());
            }
            assert_eq!(transport.pool_usage(&gpu.location).unwrap().available, 0);
            assert_eq!(transport.pool_usage(&host.location).unwrap().available, 0);

            let scheduler = PhysicalTransfers::new(
                1,
                store.clone(),
                TransferLimits { workers: 2, capacity: 16, reserved_demand: 2, max_records: 64, max_active_bytes: 1024, aging_ms: 100 },
            )
            .unwrap();
            let policy = TierPolicy {
                watermark_enabled: true,
                source: gpu.clone(),
                target: host.clone(),
                high_percent: 80,
                low_percent: 50,
                batch_pages: 2,
            };
            let tiers = Arc::new(TierMaintenance::new(vec![policy]).unwrap());
            scheduler.bind_tier_maintenance(&tiers);

            // Submit a Demand copy into the full GPU so TierMaintenance runs `retire_source = true`.
            // Offloading M1's remaining pages [3, 4] hits Capacity on Host; Host reclaim MUST protect
            // M1's already-landed [1, 2], evict older M0=[101..=104], mirror-mount M1 on Host,
            // and atomically retire M1 from GPU without ping-pong livelock.
            let source = ReplicaKey {
                layout: "kv_full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "src".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            transport.register_location(source.location.clone(), 2, 8).unwrap();
            drop(store.initialize(&mk(200), &source, &[200u8; 8]).await.unwrap());
            let token = scheduler
                .submit(TransferPlan {
                    page: mk(200),
                    source,
                    target: gpu.clone(),
                    kind: TransferKind::Demand,
                    retire_source: false,
                    queue_timeout: None,
                })
                .unwrap();

            let host_scope = crate::global_param::replicas::macro_page::MacroScope {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                anchor_location: host.location.clone(),
            };
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                tiers.tick_with_foreground(&scheduler, false).unwrap();
                if scheduler.status(token).unwrap().has_result() {
                    break;
                }
                assert!(Instant::now() < deadline, "full-host macro offload livelocked");
                omni_native_runtime::io::sleep(Duration::from_millis(5)).await.unwrap();
            }
            assert!(matches!(scheduler.status(token).unwrap(), TransferStatus::Complete { .. }));
            assert!(store.macro_directory().get_block(&host_scope, 4).is_some(), "M1 must mirror-mount on Host");
            for pid in 1u64..=4 {
                assert!(store.has_ready_replica(&mk(pid), &host), "Host missing M1 page {pid}");
            }
            for pid in 101u64..=104 {
                assert!(!store.has_ready_replica(&mk(pid), &host), "older M0 page {pid} should have been evicted");
            }
        });
    }

    #[test]
    fn zero_progress_deferred_partial_macro_backs_off_instead_of_spinning() {
        use crate::transport::Transport;
        omni_native_runtime::task::block_on(async {
            use crate::global_param::replicas::macro_page::MacroPagePolicy;
            let transport = Arc::new(crate::global_param::local_transport::LocalTransport::default());
            let mk_key = |pool: &str| ReplicaKey {
                layout: "kv_full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: pool.into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            let gpu_k = mk_key("gpu_k");
            let gpu_v = mk_key("gpu_v");
            let host_k = mk_key("host_k");
            let host_v = mk_key("host_v");
            for key in [&gpu_k, &gpu_v, &host_k, &host_v] {
                transport.register_location(key.location.clone(), 4, 8).unwrap();
            }
            transport.bind_aligned_group(&[gpu_k.location.clone(), gpu_v.location.clone()]).unwrap();
            transport.bind_aligned_group(&[host_k.location.clone(), host_v.location.clone()]).unwrap();
            let store = Arc::new(ReplicaStore::new(transport.clone()));
            store.set_macro_page_policy(MacroPagePolicy::with_macro_pages(4).unwrap());
            let mk = |comp: &str, pid: u64| PageIdentity {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                component: comp.into(),
                page_id: pid,
            };
            // Mount a 4-page aligned macro block [1..=4] on GPU, back ONLY page 1 on Host,
            // and pin pages [2, 3, 4] on GPU so no further progress is possible.
            let allocs = transport
                .allocate_aligned_group(&[
                    (gpu_k.location.clone(), 8, 4),
                    (gpu_v.location.clone(), 8, 4),
                ])
                .unwrap();
            let mut rows = Vec::with_capacity(8);
            for (idx, pid) in (1u64..=4).enumerate() {
                for (comp, key, alloc) in [
                    ("k", &gpu_k, allocs[0][idx].clone()),
                    ("v", &gpu_v, allocs[1][idx].clone()),
                ] {
                    assert!(matches!(
                        transport.write_replica(&alloc, &[pid as u8; 8]),
                        crate::memory::Completion::Complete
                    ));
                    rows.push((mk(comp, pid), key.clone(), alloc));
                }
            }
            drop(
                store
                    .adopt_completed_macro_gated_with_diagnostics(
                        &rows,
                        &[1, 2, 3, 4],
                        None,
                        Some(64),
                        true,
                        || Ok(()),
                        |_| {},
                        None,
                    )
                    .await
                    .unwrap(),
            );
            let routes = vec![(gpu_k.clone(), host_k.clone()), (gpu_v.clone(), host_v.clone())];
            drop(
                store
                    .copy_aligned_with_gate(&mk("k", 1), &gpu_k, &routes, || true)
                    .await
                    .unwrap(),
            );
            let scheduler = PhysicalTransfers::new(
                1,
                store.clone(),
                TransferLimits {
                    workers: 2,
                    capacity: 16,
                    reserved_demand: 2,
                    max_records: 64,
                    max_active_bytes: 1024,
                    aging_ms: 100,
                },
            )
            .unwrap();
            let tiers = Arc::new(
                TierMaintenance::new(vec![
                    TierPolicy {
                        watermark_enabled: true,
                        source: gpu_k.clone(),
                        target: host_k.clone(),
                        high_percent: 80,
                        low_percent: 50,
                        batch_pages: 2,
                    },
                    TierPolicy {
                        watermark_enabled: true,
                        source: gpu_v.clone(),
                        target: host_v.clone(),
                        high_percent: 80,
                        low_percent: 50,
                        batch_pages: 2,
                    },
                ])
                .unwrap(),
            );
            scheduler.bind_tier_maintenance(&tiers);
            let tokens = scheduler
                .submit_tier_groups(
                    vec![TransferPlan {
                        page: mk("k", 1),
                        source: gpu_k.clone(),
                        target: host_k.clone(),
                        kind: TransferKind::Offload,
                        retire_source: true,
                        queue_timeout: None,
                    }],
                    routes,
                )
                .unwrap();
            tiers
                .monitor
                .lock()
                .pending
                .push((tokens[0], gpu_k.location.clone(), true));
            let deadline = Instant::now() + Duration::from_secs(5);
            let status = loop {
                let st = scheduler.status(tokens[0]).unwrap();
                if st.has_result() {
                    break st;
                }
                assert!(Instant::now() < deadline);
                omni_native_runtime::io::sleep(Duration::from_millis(5)).await.unwrap();
            };
            match status {
                TransferStatus::Complete {
                    source_retired: false,
                    retirement_error: Some(ref msg),
                    ..
                } => assert!(
                    msg.contains("without new backup progress"),
                    "unexpected retirement_error: {msg}"
                ),
                other => panic!("expected zero-progress DeferredPartialMacro retirement_error, got {other:?}"),
            }
            tiers.tick_with_foreground(&scheduler, false).unwrap();
            assert!(
                tiers.monitor.lock().retry.contains_key(&gpu_k.location),
                "zero-progress DeferredPartialMacro must install retry backoff"
            );
        });
    }

    #[test]
    fn three_tier_small_host_spills_macro_block_to_file_without_ping_pong_livelock() {
        use crate::transport::Transport;
        omni_native_runtime::task::block_on(async {
            use crate::global_param::replicas::macro_page::MacroPagePolicy;
            let dir = tempfile::tempdir().unwrap();
            let transport = Arc::new(crate::global_param::local_transport::LocalTransport::default());
            // Simulate a 3-tier chain where L1 (capacity=4, holds one 4-page macro block)
            // offloads through an intermediate Host tier SMALLER than the macro block
            // (capacity=2!) into a File/SSD terminal tier (capacity=8).
            let l1 = ReplicaKey {
                layout: "kv_full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "l1_hot".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            let l2_host = ReplicaKey {
                layout: "kv_full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "l2_small_host".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            let l3_ssd = ReplicaKey {
                layout: "kv_full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "l3_ssd".into(),
                    storage: StorageMedium::File { volume: "ssd".into() },
                },
            };
            let src = ReplicaKey {
                layout: "kv_full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "demand_src".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            transport.register_location(l1.location.clone(), 4, 8).unwrap();
            transport.register_location(l2_host.location.clone(), 2, 8).unwrap();
            transport
                .register_temporary_file_location(
                    l3_ssd.location.clone(),
                    dir.path(),
                    8,
                    8,
                    crate::memory::FileDurability::SyncData,
                )
                .unwrap();
            transport.register_location(src.location.clone(), 2, 8).unwrap();
            let store = Arc::new(ReplicaStore::new(transport.clone()));
            store.set_macro_page_policy(MacroPagePolicy::with_macro_pages(4).unwrap());
            store.register_primary_l1_location(&l1.location);
            let mk = |pid: u64| PageIdentity {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                component: "k".into(),
                page_id: pid,
            };
            // Mount 4-page macro block [1..=4] on L1 (100% full).
            let allocs = transport.allocate_replicas(&l1.location, 8, 4).unwrap();
            let rows: Vec<_> = (1u64..=4)
                .zip(allocs.into_iter())
                .map(|(pid, alloc)| {
                    assert!(matches!(
                        transport.write_replica(&alloc, &[pid as u8; 8]),
                        crate::memory::Completion::Complete
                    ));
                    (mk(pid), l1.clone(), alloc)
                })
                .collect();
            drop(
                store
                    .adopt_completed_macro_gated_with_diagnostics(
                        &rows,
                        &[1, 2, 3, 4],
                        None,
                        Some(64),
                        true,
                        || Ok(()),
                        |_| {},
                        None,
                    )
                    .await
                    .unwrap(),
            );
            assert_eq!(transport.pool_usage(&l1.location).unwrap().available, 0);

            let scheduler = PhysicalTransfers::new(
                1,
                store.clone(),
                TransferLimits {
                    workers: 2,
                    capacity: 32,
                    reserved_demand: 2,
                    max_records: 64,
                    max_active_bytes: 1024,
                    aging_ms: 100,
                },
            )
            .unwrap();
            let tiers = Arc::new(
                TierMaintenance::new(vec![
                    TierPolicy {
                        watermark_enabled: true,
                        source: l1.clone(),
                        target: l2_host.clone(),
                        high_percent: 80,
                        low_percent: 50,
                        batch_pages: 2,
                    },
                    TierPolicy {
                        watermark_enabled: true,
                        source: l2_host.clone(),
                        target: l3_ssd.clone(),
                        high_percent: 80,
                        low_percent: 50,
                        batch_pages: 2,
                    },
                ])
                .unwrap(),
            );
            scheduler.bind_tier_maintenance(&tiers);

            // Demand a slot on full L1: L1 must stream [1,2] -> small Host(2) -> SSD(8),
            // recognize [1,2] are backed on SSD (never re-copy them back to Host!),
            // stream [3,4] -> Host(2), and atomically retire the entire 4-page macro block from L1.
            drop(store.initialize(&mk(99), &src, &[99u8; 8]).await.unwrap());
            let token = scheduler
                .submit(TransferPlan {
                    page: mk(99),
                    source: src,
                    target: l1.clone(),
                    kind: TransferKind::Demand,
                    retire_source: false,
                    queue_timeout: None,
                })
                .unwrap();

            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                tiers.tick_with_foreground(&scheduler, false).unwrap();
                if scheduler.status(token).unwrap().has_result() {
                    break;
                }
                assert!(
                    Instant::now() < deadline,
                    "3-tier small-Host macro offload ping-ponged/livelocked"
                );
                omni_native_runtime::io::sleep(Duration::from_millis(5)).await.unwrap();
            }
            assert!(matches!(scheduler.status(token).unwrap(), TransferStatus::Complete { .. }));
            assert!(store.has_ready_replica(&mk(99), &l1));
            for pid in 1u64..=4 {
                assert!(
                    !store.has_ready_replica(&mk(pid), &l1),
                    "L1 macro page {pid} must be retired"
                );
                assert!(
                    store.has_ready_replica(&mk(pid), &l2_host)
                        || store.has_ready_replica(&mk(pid), &l3_ssd),
                    "page {pid} must remain safely backed on Host or SSD"
                );
            }
        });
    }

    #[test]
    fn overlapping_shared_prefix_macro_blocks_on_full_host_retire_without_deadlock() {
        use crate::Transport;
        omni_native_runtime::task::block_on(async {
            let transport = Arc::new(crate::global_param::local_transport::LocalTransport::default());
            let dir = tempfile::tempdir().unwrap();
            let l1_loc = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "l1-overlap".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            };
            let host_loc = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "host-overlap".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            };
            let ssd_loc = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "ssd-overlap".into(),
                storage: StorageMedium::File { volume: "ssd".into() },
            };
            transport.register_location(l1_loc.clone(), 6, 8).unwrap();
            transport.register_location(host_loc.clone(), 6, 8).unwrap();
            transport
                .register_temporary_file_location(
                    ssd_loc.clone(),
                    dir.path(),
                    16,
                    8,
                    crate::memory::FileDurability::SyncData,
                )
                .unwrap();

            let store = Arc::new(ReplicaStore::new(transport.clone()));
            store.set_macro_page_policy(
                crate::global_param::replicas::macro_page::MacroPagePolicy::with_macro_pages(4).unwrap(),
            );
            store.register_primary_l1_location(&l1_loc);
            let l1 = ReplicaKey { layout: "full".into(), location: l1_loc.clone() };
            let host = ReplicaKey { layout: "full".into(), location: host_loc.clone() };
            let ssd = ReplicaKey { layout: "full".into(), location: ssd_loc.clone() };
            let mk = |pid: u64| PageIdentity {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                component: "k".into(),
                page_id: pid,
            };
            // Two branching 4-page macro blocks sharing sub-macro prefix [1, 2]:
            //   MA = [1, 2, 3, 4], MB = [1, 2, 5, 6]
            // Together they occupy all 6/6 slots of L1 AND all 6/6 slots of Host.
            for pid in 1u64..=6 {
                let a_l1 = transport.allocate_replicas(&l1_loc, 8, 1).unwrap().pop().unwrap();
                assert!(matches!(transport.write_replica(&a_l1, &[pid as u8; 8]), crate::memory::Completion::Complete));
                drop(store.adopt_completed(&[(mk(pid), l1.clone(), a_l1)], || {}).await.unwrap());

                let a_host = transport.allocate_replicas(&host_loc, 8, 1).unwrap().pop().unwrap();
                assert!(matches!(transport.write_replica(&a_host, &[pid as u8; 8]), crate::memory::Completion::Complete));
                drop(store.adopt_completed(&[(mk(pid), host.clone(), a_host)], || {}).await.unwrap());
            }
            let ns = crate::global_param::replicas::prefix_topology::PrefixNamespace::new(
                "kv".into(),
                "r".into(),
                "s".into(),
            );
            store.prefix_topology().register_sequence(&ns, &[1, 2, 3, 4]);
            store.prefix_topology().register_sequence(&ns, &[1, 2, 5, 6]);
            for (loc, rk) in [(&l1_loc, &l1), (&host_loc, &host)] {
                store.prefix_topology().mark_resident_batch(&ns, &[1, 2, 3, 4, 5, 6], loc);
                let scope = crate::global_param::replicas::macro_page::MacroScope {
                    parameter: "kv".into(),
                    revision: "r".into(),
                    schema: "s".into(),
                    anchor_location: loc.clone(),
                };
                store.macro_directory().mount_block(scope.clone(), 4, vec![1, 2, 3, 4], "k".into(), rk.clone(), 0, true).unwrap();
                store.macro_directory().mount_block(scope, 6, vec![1, 2, 5, 6], "k".into(), rk.clone(), 0, true).unwrap();
            }
            // New page 99 on SSD waiting for demand upload into full L1 (6/6) while Host is also full (6/6).
            let a_new = transport.allocate_replicas(&ssd_loc, 8, 1).unwrap().pop().unwrap();
            assert!(matches!(transport.write_replica(&a_new, &[99u8; 8]), crate::memory::Completion::Complete));
            drop(store.adopt_completed(&[(mk(99), ssd.clone(), a_new)], || {}).await.unwrap());

            let scheduler = PhysicalTransfers::new(
                2,
                store.clone(),
                TransferLimits {
                    workers: 2,
                    capacity: 64,
                    reserved_demand: 4,
                    max_records: 256,
                    max_active_bytes: 1 << 20,
                    aging_ms: 50,
                },
            )
            .unwrap();
            let tiers = Arc::new(
                TierMaintenance::new(vec![
                    TierPolicy {
                        watermark_enabled: true,
                        source: l1.clone(),
                        target: host.clone(),
                        high_percent: 60,
                        low_percent: 30,
                        batch_pages: 4,
                    },
                    TierPolicy {
                        watermark_enabled: true,
                        source: host.clone(),
                        target: ssd.clone(),
                        high_percent: 60,
                        low_percent: 30,
                        batch_pages: 4,
                    },
                ])
                .unwrap(),
            );
            scheduler.bind_tier_maintenance(&tiers);

            // Host -> SSD must select candidates even with retire_source=true (no mutual deadlock between MA & MB).
            let cands = store.macro_coherent_offload_candidates(&host, &ssd, None, None, true, 4);
            assert!(
                !cands.is_empty(),
                "overlapping shared-prefix macro blocks must still produce retire candidates"
            );

            // Demand upload into full L1 must unblock via Host->SSD spill + retiring one branch's private tail.
            let token = scheduler
                .submit(TransferPlan {
                    page: mk(99),
                    source: ssd.clone(),
                    target: l1.clone(),
                    kind: TransferKind::Demand,
                    retire_source: false,
                    queue_timeout: None,
                })
                .unwrap();

            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                tiers.tick_with_foreground(&scheduler, false).unwrap();
                if scheduler.status(token).unwrap().has_result() {
                    break;
                }
                assert!(
                    Instant::now() < deadline,
                    "overlapping shared-prefix macro blocks deadlocked 3-tier retirement"
                );
                omni_native_runtime::io::sleep(Duration::from_millis(5)).await.unwrap();
            }
            assert!(matches!(scheduler.status(token).unwrap(), TransferStatus::Complete { .. }));
            assert!(store.has_ready_replica(&mk(99), &l1));
            // Shared prefix [1, 2] MUST remain resident on L1 because the surviving branch still references it.
            assert!(store.has_ready_replica(&mk(1), &l1));
            assert!(store.has_ready_replica(&mk(2), &l1));
        });
    }

    #[test]
    fn tier_group_waiting_on_full_terminal_target_wakes_immediately_when_target_reader_drops() {
        use crate::Transport;
        omni_native_runtime::task::block_on(async {
            let dir = tempfile::tempdir().unwrap();
            let backend = Arc::new(crate::global_param::local_transport::LocalTransport::default());
            let key = |pool: &str, storage: StorageMedium| ReplicaKey {
                layout: "full".into(),
                location: Location { endpoint: "local".into(), epoch: 1, pool: pool.into(), storage },
            };
            let host_k = key("host_k", StorageMedium::Host { numa: None, pinned: false });
            let host_v = key("host_v", StorageMedium::Host { numa: None, pinned: false });
            let ssd_k = key("ssd_k", StorageMedium::File { volume: "ssd_k".into() });
            let ssd_v = key("ssd_v", StorageMedium::File { volume: "ssd_v".into() });
            for loc in [&host_k.location, &host_v.location] {
                backend.register_location(loc.clone(), 2, 16).unwrap();
            }
            for loc in [&ssd_k.location, &ssd_v.location] {
                backend
                    .register_temporary_file_location(
                        loc.clone(),
                        dir.path(),
                        1,
                        16,
                        crate::memory::FileDurability::Buffered,
                    )
                    .unwrap();
            }
            backend.bind_aligned_group(&[host_k.location.clone(), host_v.location.clone()]).unwrap();
            backend.bind_aligned_group(&[ssd_k.location.clone(), ssd_v.location.clone()]).unwrap();
            let store = Arc::new(ReplicaStore::new(backend.clone()));
            let scheduler = PhysicalTransfers::new(
                1,
                store.clone(),
                TransferLimits {
                    workers: 2,
                    capacity: 16,
                    reserved_demand: 2,
                    max_records: 64,
                    max_active_bytes: 1024,
                    aging_ms: 100,
                },
            )
            .unwrap();
            let tiers = Arc::new(
                TierMaintenance::new(vec![
                    TierPolicy {
                        source: host_k.clone(),
                        target: ssd_k.clone(),
                        high_percent: 50,
                        low_percent: 25,
                        batch_pages: 2,
                        watermark_enabled: true,
                    },
                    TierPolicy {
                        source: host_v.clone(),
                        target: ssd_v.clone(),
                        high_percent: 50,
                        low_percent: 25,
                        batch_pages: 2,
                        watermark_enabled: true,
                    },
                ])
                .unwrap(),
            );
            scheduler.bind_tier_maintenance(&tiers);
            let make_page = |comp: &str, id: u64| PageIdentity {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                component: comp.into(),
                page_id: id,
            };
            // Fill aligned terminal SSD group (cap=1) and pin its sole resident page with reader leases.
            let ssd_allocs = backend
                .allocate_aligned_group(&[(ssd_k.location.clone(), 16, 1), (ssd_v.location.clone(), 16, 1)])
                .unwrap();
            assert!(matches!(backend.write_replica(&ssd_allocs[0][0], &[7u8; 16]), crate::memory::Completion::Complete));
            assert!(matches!(backend.write_replica(&ssd_allocs[1][0], &[7u8; 16]), crate::memory::Completion::Complete));
            let ssd_lease = store
                .adopt_completed(
                    &[
                        (make_page("k", 1), ssd_k.clone(), ssd_allocs[0][0].clone()),
                        (make_page("v", 1), ssd_v.clone(), ssd_allocs[1][0].clone()),
                    ],
                    || {},
                )
                .await
                .unwrap();
            // Install an aligned source page on Host.
            let host_allocs = backend
                .allocate_aligned_group(&[(host_k.location.clone(), 16, 1), (host_v.location.clone(), 16, 1)])
                .unwrap();
            assert!(matches!(backend.write_replica(&host_allocs[0][0], &[9u8; 16]), crate::memory::Completion::Complete));
            assert!(matches!(backend.write_replica(&host_allocs[1][0], &[9u8; 16]), crate::memory::Completion::Complete));
            let host_lease = store
                .adopt_completed(
                    &[
                        (make_page("k", 2), host_k.clone(), host_allocs[0][0].clone()),
                        (make_page("v", 2), host_v.clone(), host_allocs[1][0].clone()),
                    ],
                    || {},
                )
                .await
                .unwrap();
            drop(host_lease);

            let plan = TransferPlan {
                page: make_page("k", 2),
                source: host_k.clone(),
                target: ssd_k.clone(),
                kind: TransferKind::Offload,
                retire_source: true,
                queue_timeout: None,
            };
            let token = scheduler
                .submit_tier_groups(
                    vec![plan],
                    vec![(host_k.clone(), ssd_k.clone()), (host_v.clone(), ssd_v.clone())],
                )
                .unwrap()
                .pop()
                .unwrap();

            // Wait until the TierGroup job hits CapacityUnavailable and parks while SSD is pinned.
            let park_deadline = Instant::now() + Duration::from_secs(2);
            loop {
                let status = scheduler.status(token).unwrap();
                if matches!(status, TransferStatus::WaitingCapacity) {
                    break;
                }
                assert!(Instant::now() < park_deadline, "tier group did not park on full pinned SSD: status={status:?}");
                omni_native_runtime::io::sleep(Duration::from_millis(5)).await.unwrap();
            }

            // Drop the reader lease on SSD (no physical free occurs — only `reclaimable` fires!).
            let drop_started = Instant::now();
            drop(ssd_lease);

            // The parked TierGroup must wake immediately via `reclaim_ticket`, evict page 1 from SSD,
            // copy page 2 Host->SSD, and retire page 2 from Host.
            let wake_deadline = Instant::now() + Duration::from_secs(2);
            loop {
                if scheduler.status(token).unwrap().has_result() {
                    break;
                }
                assert!(
                    Instant::now() < wake_deadline,
                    "parked TierGroup deadlocked after target reader dropped"
                );
                omni_native_runtime::io::sleep(Duration::from_millis(5)).await.unwrap();
            }
            assert!(
                drop_started.elapsed() < Duration::from_millis(150),
                "expected immediate reclaim_ticket wakeup (<150ms), got {:?}",
                drop_started.elapsed()
            );
            assert!(matches!(
                scheduler.status(token).unwrap(),
                TransferStatus::Complete { source_retired: true, .. }
            ));
            assert!(store.has_ready_replica(&make_page("k", 2), &ssd_k));
            assert!(store.has_ready_replica(&make_page("v", 2), &ssd_v));
            assert!(!store.has_ready_replica(&make_page("k", 2), &host_k));
            assert!(!store.has_ready_replica(&make_page("v", 2), &host_v));
        });
    }

    #[test]
    fn offload_timeout_falls_back_to_direct_eviction_and_resumes_normal_policy() {
        omni_native_runtime::task::block_on(async {
            use crate::{global_param::local_transport::LocalTransport, transport::Transport};
            let page = |id: u64| PageIdentity {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                component: "kv".into(),
                page_id: id,
            };
            let backend = Arc::new(LocalTransport::default());
            let hot = key("hot_timeout");
            let warm = key("warm_timeout");
            backend.register_location(hot.location.clone(), 2, 8).unwrap();
            backend.register_location(warm.location.clone(), 2, 8).unwrap();
            let store = Arc::new(ReplicaStore::new(backend.clone()));
            let scheduler = PhysicalTransfers::new(
                1,
                store.clone(),
                TransferLimits { workers: 1, capacity: 16, reserved_demand: 2, max_records: 64, max_active_bytes: 1024, aging_ms: 100 },
            )
            .unwrap();
            let tiers = Arc::new(
                TierMaintenance::new(vec![TierPolicy {
                    watermark_enabled: true,
                    source: hot.clone(),
                    target: warm.clone(),
                    high_percent: 80,
                    low_percent: 40,
                    batch_pages: 1,
                }])
                .unwrap(),
            );
            assert!(tiers.set_offload_timeout_ms(crate::global_param::limits::MAX_OFFLOAD_EVICTION_TIMEOUT_MS + 1).is_err());
            tiers.set_offload_timeout_ms(0).unwrap();
            assert!(tiers.offload_timeout().is_none());
            tiers.set_offload_timeout_ms(40).unwrap();
            assert_eq!(tiers.offload_timeout(), Some(Duration::from_millis(40)));
            scheduler.bind_tier_maintenance(&tiers);

            for id in 0..2u64 {
                let alloc = backend.allocate_group(&[(hot.location.clone(), 8, 1)]).unwrap().remove(0).remove(0);
                assert!(matches!(backend.write_replica(&alloc, &[id as u8; 8]), crate::memory::Completion::Complete));
                let _ = store.adopt_completed(&[(page(id), hot.clone(), alloc)], || {}).await.unwrap();
            }
            assert_eq!(store.pool_usage(&hot.location).unwrap().available, 0);

            // Before timeout expires: `backup_accepting_offload` preserves unbacked pages.
            worker::reclaim_capacity(&scheduler.shared, &[(hot.clone(), 1, 1)], &HashSet::new(), false)
                .await
                .unwrap();
            assert_eq!(store.pool_usage(&hot.location).unwrap().available, 0);
            assert!(tiers.backup_accepting_offload(&hot, &store));

            // After `offload_timeout_ms` elapses: fallback directly evicts idle hot pages
            // and resets demand pressure once capacity is restored.
            omni_native_runtime::io::sleep(Duration::from_millis(55)).await.unwrap();
            worker::reclaim_capacity(&scheduler.shared, &[(hot.clone(), 1, 1)], &HashSet::new(), false)
                .await
                .unwrap();
            assert!(
                store.pool_usage(&hot.location).unwrap().available >= 1,
                "direct eviction must free capacity once offload_timeout_ms expires"
            );
            assert!(
                tiers.backup_accepting_offload(&hot, &store),
                "normal offload preference must resume once capacity deficit is cleared"
            );
        });
    }

    #[test]
    fn offload_timeout_direct_eviction_cascades_idle_cold_prefix_descendants_without_orphans() {
        omni_native_runtime::task::block_on(async {
            use crate::{global_param::local_transport::LocalTransport, transport::Transport};
            let page = |id: u64| PageIdentity {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                component: "kv".into(),
                page_id: id,
            };
            let backend = Arc::new(LocalTransport::default());
            let hot = key("gpu_pfx_timeout");
            let warm = key("cpu_pfx_timeout");
            let cold = key("ssd_pfx_timeout");
            backend.register_location(hot.location.clone(), 2, 8).unwrap();
            backend.register_location(warm.location.clone(), 4, 8).unwrap();
            backend.register_location(cold.location.clone(), 4, 8).unwrap();
            let store = Arc::new(ReplicaStore::new(backend.clone()));
            let scheduler = PhysicalTransfers::new(
                1,
                store.clone(),
                TransferLimits { workers: 1, capacity: 16, reserved_demand: 2, max_records: 64, max_active_bytes: 1024, aging_ms: 100 },
            )
            .unwrap();
            let tiers = Arc::new(
                TierMaintenance::new(vec![
                    TierPolicy { watermark_enabled: true, source: hot.clone(), target: warm.clone(), high_percent: 80, low_percent: 40, batch_pages: 1 },
                    TierPolicy { watermark_enabled: true, source: warm.clone(), target: cold.clone(), high_percent: 80, low_percent: 40, batch_pages: 1 },
                ])
                .unwrap(),
            );
            tiers.set_offload_timeout_ms(40).unwrap();
            scheduler.bind_tier_maintenance(&tiers);

            // Prefix chain P0 -> P1 -> P2:
            // P0, P1 reside ONLY on GPU (hot, unbacked); descendant P2 was already
            // offloaded+retired to CPU (warm) and SSD (cold).
            let ns = crate::global_param::replicas::prefix_topology::PrefixNamespace::new(
                "kv".into(),
                "r".into(),
                "s".into(),
            );
            store.prefix_topology().register_sequence(&ns, &[10, 11, 12]);
            for pid in [10u64, 11] {
                let alloc = backend.allocate_group(&[(hot.location.clone(), 8, 1)]).unwrap().remove(0).remove(0);
                assert!(matches!(backend.write_replica(&alloc, &[pid as u8; 8]), crate::memory::Completion::Complete));
                let _ = store.adopt_completed(&[(page(pid), hot.clone(), alloc)], || {}).await.unwrap();
            }
            for cold_key in [&warm, &cold] {
                let alloc = backend.allocate_group(&[(cold_key.location.clone(), 8, 1)]).unwrap().remove(0).remove(0);
                assert!(matches!(backend.write_replica(&alloc, &[12u8; 8]), crate::memory::Completion::Complete));
                let _ = store.adopt_completed(&[(page(12), cold_key.clone(), alloc)], || {}).await.unwrap();
            }
            assert_eq!(store.pool_usage(&hot.location).unwrap().available, 0);

            // Before timeout: GPU offload wait preserves P0, P1 and cold descendant P2.
            worker::reclaim_capacity(&scheduler.shared, &[(hot.clone(), 1, 1)], &HashSet::new(), false)
                .await
                .unwrap();
            assert_eq!(store.pool_usage(&hot.location).unwrap().available, 0);
            assert!(store.has_ready_replica(&page(12), &warm));
            assert!(store.has_ready_replica(&page(12), &cold));

            // After timeout: direct eviction drops P1 on GPU AND post-order cascades
            // idle suffix descendant P2 from both CPU and SSD (zero orphans!),
            // while keeping prefix ancestor P0 intact on GPU.
            omni_native_runtime::io::sleep(Duration::from_millis(55)).await.unwrap();
            worker::reclaim_capacity(&scheduler.shared, &[(hot.clone(), 1, 1)], &HashSet::new(), false)
                .await
                .unwrap();
            assert!(store.pool_usage(&hot.location).unwrap().available >= 1);
            assert!(store.has_ready_replica(&page(10), &hot), "prefix ancestor P0 must remain intact");
            assert!(!store.has_ready_replica(&page(11), &hot), "evicted tail parent P1 must be freed on GPU");
            assert!(!store.has_ready_replica(&page(12), &warm), "orphan descendant P2 must be cascaded from CPU");
            assert!(!store.has_ready_replica(&page(12), &cold), "orphan descendant P2 must be cascaded from SSD");
        });
    }

    #[test]
    fn offload_timeout_staggers_3tier_so_deepest_bottleneck_recovers_before_upstream_evicts() {
        omni_native_runtime::task::block_on(async {
            use crate::{global_param::local_transport::LocalTransport, transport::Transport};
            let page = |id: u64| PageIdentity {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                component: "kv".into(),
                page_id: id,
            };
            let backend = Arc::new(LocalTransport::default());
            let hot = key("gpu_stagger");
            let warm = key("cpu_stagger");
            let cold = key("ssd_stagger");
            backend.register_location(hot.location.clone(), 2, 8).unwrap();
            backend.register_location(warm.location.clone(), 2, 8).unwrap();
            backend.register_location(cold.location.clone(), 2, 8).unwrap();
            let store = Arc::new(ReplicaStore::new(backend.clone()));
            let scheduler = PhysicalTransfers::new(
                1,
                store.clone(),
                TransferLimits { workers: 1, capacity: 16, reserved_demand: 2, max_records: 64, max_active_bytes: 1024, aging_ms: 100 },
            )
            .unwrap();
            let tiers = Arc::new(
                TierMaintenance::new(vec![
                    TierPolicy { watermark_enabled: true, source: hot.clone(), target: warm.clone(), high_percent: 80, low_percent: 40, batch_pages: 1 },
                    TierPolicy { watermark_enabled: true, source: warm.clone(), target: cold.clone(), high_percent: 80, low_percent: 40, batch_pages: 1 },
                ])
                .unwrap(),
            );
            tiers.set_offload_timeout_ms(50).unwrap();
            scheduler.bind_tier_maintenance(&tiers);

            for pid in [1u64, 2] {
                let alloc = backend.allocate_group(&[(hot.location.clone(), 8, 1)]).unwrap().remove(0).remove(0);
                assert!(matches!(backend.write_replica(&alloc, &[pid as u8; 8]), crate::memory::Completion::Complete));
                let _ = store.adopt_completed(&[(page(pid), hot.clone(), alloc)], || {}).await.unwrap();
            }
            for pid in [3u64, 4] {
                let alloc = backend.allocate_group(&[(warm.location.clone(), 8, 1)]).unwrap().remove(0).remove(0);
                assert!(matches!(backend.write_replica(&alloc, &[pid as u8; 8]), crate::memory::Completion::Complete));
                let _ = store.adopt_completed(&[(page(pid), warm.clone(), alloc)], || {}).await.unwrap();
            }
            assert_eq!(store.pool_usage(&hot.location).unwrap().available, 0);
            assert_eq!(store.pool_usage(&warm.location).unwrap().available, 0);

            worker::reclaim_capacity(&scheduler.shared, &[(hot.clone(), 1, 1)], &HashSet::new(), false).await.unwrap();
            worker::reclaim_capacity(&scheduler.shared, &[(warm.clone(), 1, 1)], &HashSet::new(), false).await.unwrap();
            assert_eq!(store.pool_usage(&hot.location).unwrap().available, 0);
            assert_eq!(store.pool_usage(&warm.location).unwrap().available, 0);

            omni_native_runtime::io::sleep(Duration::from_millis(65)).await.unwrap();
            worker::reclaim_capacity(&scheduler.shared, &[(hot.clone(), 1, 1)], &HashSet::new(), false).await.unwrap();
            assert_eq!(
                store.pool_usage(&hot.location).unwrap().available,
                0,
                "upstream GPU must wait 2x timeout while non-terminal CPU bottleneck recovers first"
            );
            worker::reclaim_capacity(&scheduler.shared, &[(warm.clone(), 1, 1)], &HashSet::new(), false).await.unwrap();
            assert!(
                store.pool_usage(&warm.location).unwrap().available >= 1,
                "deepest non-terminal bottleneck (CPU) must fall back to direct eviction at 1x timeout"
            );
        });
    }

    #[test]
    fn backed_reclaim_progress_clears_demand_pressure_and_prevents_false_timeout() {
        omni_native_runtime::task::block_on(async {
            use crate::{global_param::local_transport::LocalTransport, transport::Transport};
            let page = |id: u64| PageIdentity {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                component: "kv".into(),
                page_id: id,
            };
            let backend = Arc::new(LocalTransport::default());
            let hot = key("gpu_backed_progress");
            let warm = key("cpu_backed_progress");
            backend.register_location(hot.location.clone(), 2, 8).unwrap();
            backend.register_location(warm.location.clone(), 4, 8).unwrap();
            let store = Arc::new(ReplicaStore::new(backend.clone()));
            let scheduler = PhysicalTransfers::new(
                1,
                store.clone(),
                TransferLimits { workers: 1, capacity: 16, reserved_demand: 2, max_records: 64, max_active_bytes: 1024, aging_ms: 100 },
            )
            .unwrap();
            let tiers = Arc::new(
                TierMaintenance::new(vec![TierPolicy {
                    watermark_enabled: true,
                    source: hot.clone(),
                    target: warm.clone(),
                    high_percent: 80,
                    low_percent: 40,
                    batch_pages: 1,
                }])
                .unwrap(),
            );
            tiers.set_offload_timeout_ms(40).unwrap();
            scheduler.bind_tier_maintenance(&tiers);

            for (pid, loc) in [(1u64, &hot), (1u64, &warm), (2u64, &hot)] {
                let alloc = backend.allocate_group(&[(loc.location.clone(), 8, 1)]).unwrap().remove(0).remove(0);
                assert!(matches!(backend.write_replica(&alloc, &[pid as u8; 8]), crate::memory::Completion::Complete));
                let _ = store.adopt_completed(&[(page(pid), loc.clone(), alloc)], || {}).await.unwrap();
            }
            worker::reclaim_capacity(&scheduler.shared, &[(hot.clone(), 1, 1)], &HashSet::new(), false).await.unwrap();
            assert_eq!(store.pool_usage(&hot.location).unwrap().available, 1);
            assert!(store.has_ready_replica(&page(2), &hot));
            let alloc = backend.allocate_group(&[(hot.location.clone(), 8, 1)]).unwrap().remove(0).remove(0);
            assert!(matches!(backend.write_replica(&alloc, &[3u8; 8]), crate::memory::Completion::Complete));
            let _ = store.adopt_completed(&[(page(3), hot.clone(), alloc)], || {}).await.unwrap();
            omni_native_runtime::io::sleep(Duration::from_millis(55)).await.unwrap();
            worker::reclaim_capacity(&scheduler.shared, &[(hot.clone(), 1, 1)], &HashSet::new(), false).await.unwrap();
            assert_eq!(
                store.pool_usage(&hot.location).unwrap().available,
                0,
                "fresh demand pressure after backed progress must start a new timeout window instead of firing immediately"
            );
        });
    }
}
fn collect_upstream_sources(
    stalled_locations: &[crate::memory::Location],
    policies: &[TierPolicy],
    merges: &[LayoutMergePolicy],
) -> Vec<crate::memory::Location> {
    let mut upstream = Vec::new();
    for policy in policies.iter().filter(|p| p.watermark_enabled) {
        if stalled_locations.contains(&policy.target.location) {
            upstream.push(policy.source.location.clone());
        }
    }
    for policy in merges.iter().filter(|p| p.watermark_enabled) {
        if policy.targets.iter().any(|(_, target)| stalled_locations.contains(&target.location)) {
            for (_, src) in policy.sources.iter().flatten() {
                upstream.push(src.location.clone());
            }
        }
    }
    upstream
}
