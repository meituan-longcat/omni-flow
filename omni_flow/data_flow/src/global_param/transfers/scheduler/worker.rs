//! Opportunistic bounded waves, not timer-based batching. All physical and
//! Redis work runs outside the scheduler lock. Priority bands never mix.
use super::*;
use crate::diagnostics::Timer as HistoryTimer;
use crate::global_param::limits::DEFAULT_PAGE_WAVE as MAX_WAVE;
// Temporary priority bookkeeping over bounded, internally assigned job IDs.
// These hashes never become identities or resource/lifecycle authorities.
type PriorityTable=HashMap<u64,(u8,bool),ahash::RandomState>;

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub(super) enum WorkerClass {
    All,
    FastForeground}
impl WorkerClass {
    fn accepts(self, plan: &WorkPlan) -> bool {
        match self {
            Self::All => true,
            Self::FastForeground => plan.is_fast_foreground()}
    }
}

pub(super) use super::capacity_hint::{
    unfinished_allocation, AllocationCapacityHint, AllocationDemandSnapshot};

#[cfg(test)]
pub(super) fn candidates_with_capacity(state:&State,hint:&AllocationCapacityHint)->Vec<u64> {
    let maintenance=state.maintenance_queue();
    let hint=hint.valid(state).then_some(hint);
    candidates_with_maintenance(state,Instant::now(),1000,&maintenance,hint).into_iter().map(|item|item.0).collect()
}

fn sample_allocation_capacity(shared:&Shared,observed:u64)->Option<AllocationCapacityHint> {
    // Even an empty prefix depends on the queued/executing partition: moving
    // an unsatisfied multi-pool queued head can expose a fitting single-pool
    // successor. Keep its observation until strong validation under the lock.
    capture_allocation_capacity(shared,observed)
}

#[derive(Clone,Copy)]
enum CapacityPolicy { None, Prefix, #[cfg(test)] Whole }
fn capture_allocation_capacity(shared:&Shared,observed:u64)->Option<AllocationCapacityHint> {
    capture_allocation_capacity_policy(shared,observed,CapacityPolicy::Prefix)
}
fn capture_allocation_capacity_policy(shared:&Shared,observed:u64,policy:CapacityPolicy)->Option<AllocationCapacityHint> {
    let demand={let state=shared.state.lock();
        // Preserve the original shared negative-scan shortcut before any
        // job inventory traversal or pool query, including peer worker wakes.
        if state.idle_scan.is_some_and(|(revision,deadline)|revision==observed
            && deadline.is_none_or(|at|at>Instant::now())) {return None;}
        // Launch moves one queued allocation into active without a capacity
        // revision. Use an upper bound invariant under that move, so an early
        // skipped sample cannot install a stale two-running negative scan.
        // Unchanged capacity/dependency/native waits need no pool budget hint.
        // Actual heads remain in the full snapshot whenever one job can try.
        let now=Instant::now();
        let queued=state.queue.runnable.iter().filter(|id| {
            let job=&state.jobs[id];
            !job.allocation_pools.is_empty() && !readiness_denied(&state,job,now)
        }).take(3).count();
        if queued==0 || state.active+queued<3 {
            return None;
        }
        match policy {
            #[cfg(test)] CapacityPolicy::Whole=>AllocationDemandSnapshot::capture_whole_for_test(&state)?,
            _=>AllocationDemandSnapshot::capture(&state)?}};
    // Pool/arena locks must never nest under the scheduler state mutex.
    Some(match policy {
        CapacityPolicy::Prefix=>demand.sample(&shared.store),
        #[cfg(test)] CapacityPolicy::Whole=>demand.sample_whole_for_test(&shared.store),
        CapacityPolicy::None=>return None})
}

#[cfg(test)]
pub(super) fn allocation_capacity_validation_for_test(shared:&Shared,original:bool)->(bool,bool,u64,u64,u64) {
    let began=Instant::now();let cpu=crate::util::thread_cpu_ns();
    let observed=shared.events.observe();
    let hint=if original {capture_allocation_capacity(shared,observed)}
        else {sample_allocation_capacity(shared,observed)};
    let sampled=hint.is_some();
    let sampled_cpu=crate::util::thread_cpu_ns();
    let state=shared.state.lock();
    let valid=std::hint::black_box(hint.as_ref().filter(|hint|hint.valid(&state))).is_some();
    let validated_cpu=crate::util::thread_cpu_ns();
    (sampled,valid,sampled_cpu-cpu,validated_cpu-sampled_cpu,began.elapsed().as_nanos() as u64)
}

#[cfg(test)]
pub(super) fn assert_execution_inventory_for_test(shared:&Shared) {
    let state=shared.state.lock();state.assert_execution_partition();
    let old=AllocationDemandSnapshot::capture_retained_for_test(&state);
    let new=AllocationDemandSnapshot::capture(&state);
    match (old,new) {
        (Some(old),Some(new))=>{assert_eq!(old.jobs,new.jobs);assert_eq!(old.needs,new.needs);
            assert_eq!(old.valid_retained_for_test(&state),new.valid(&state));},
        (None,None)=>{},_=>panic!("canonical full-ledger and execution inventory differ")}
}
#[cfg(test)]
pub(super) fn allocation_inventory_cost_for_test(shared:&Shared,original:bool)->(u64,u64) {
    let state=shared.state.lock();let cpu=crate::util::thread_cpu_ns();
    let sample=if original {AllocationDemandSnapshot::capture_retained_for_test(&state)}
        else {AllocationDemandSnapshot::capture(&state)}.unwrap();
    let captured=crate::util::thread_cpu_ns();
    let valid=if original {sample.valid_retained_for_test(&state)} else {sample.valid(&state)};
    assert!(std::hint::black_box(valid));let validated=crate::util::thread_cpu_ns();
    (captured-cpu,validated-captured)
}
#[cfg(test)]
pub(super) async fn complete_copy_wave_for_test(shared:&Shared)->usize {
    let wave=take(shared).expect("seed Copy wave is eligible").expect("seed scheduler remains running");
    assert!(wave.iter().all(|(_,pending)|matches!(pending.plan,WorkPlan::Copy(_))));
    let count=wave.len();let revision=wave[0].1.plan.capacity_tickets(&shared.events).filter(|tickets|!tickets.is_empty());
    assert_execution_inventory_for_test(shared);
    let finished=run_copies(shared,wave,revision.is_some()).await;
    assert!(finished.iter().all(|(_,_,event,_)|*event==Event::CommitConfirmed));
    complete(shared,finished,revision);assert_execution_inventory_for_test(shared);count
}

#[cfg(test)]
pub(super) fn samples_allocation_capacity(shared:&Shared)->bool {
    sample_allocation_capacity(shared,shared.events.observe()).is_some()
}

// Derived from the original queue on every selection. No persistent donor
// registry: cancelling a waiter immediately removes its donation.
#[cfg(test)]
pub(super) fn priorities(state:&State,now:Instant,aging_ms:u64)->PriorityTable {
    // Aged background control must not outrank a fresh demand/allocation.
    // Age breaks ties within a rank; dependencies still donate their rank.
    // Without active dependency edges, no graph construction is necessary.
    let maintenance=state.maintenance_queue();
    priority_donations(state,now,aging_ms,&maintenance).unwrap_or_else(|| {
        state.queue.runnable.iter().filter(|id|!state.jobs[id].cancelled()).map(|id| {
            let job=&state.jobs[id];(*id,base_priority(job,now,aging_ms))
        }).collect()
    })
}
fn base_priority(job:&Job,now:Instant,aging_ms:u64)->(u8,bool) {
    let plan=&job.pending.as_ref().unwrap().plan;
    let rank=if job.preload_demand_boost {
        5
    } else if let WorkPlan::Preload(work)=plan {
        if work.has_active_staged_streams() {
            5
        } else {
            match work.active_phase_elapsed() {
            Some(elapsed) if elapsed>=Duration::from_secs(2) => 5,
            Some(elapsed) if elapsed>=Duration::from_millis(500) => 3,
            _ => plan.rank()}
        }
    } else {
        plan.rank()
    };
    (rank,now.duration_since(job.created)>=Duration::from_millis(aging_ms))
}
// Independent work needs no graph or per-job priority table. When dependency
// edges exist, retain all queued donors and the original fixed-point donation.
impl Shared {
    /// True when any live foreground job is currently parked under capacity
    /// pressure on any of `locations`. Used by speculative background preload
    /// to yield hot pools immediately instead of starving foreground waiters.
    pub(crate) fn has_foreground_capacity_pressure(&self, locations: &HashSet<crate::memory::Location>) -> bool {
        if locations.is_empty() {
            return false;
        }
        if let Some(peer_sessions) = self.peer_sessions.get().and_then(std::sync::Weak::upgrade) {
            if peer_sessions.has_active_capacity_pressure(locations) {
                return true;
            }
        }
        let state = self.state.lock();
        for &id in &state.queue.runnable {
            let Some(job) = state.jobs.get(&id) else { continue; };
            if job.cancelled() || job.progress().terminal() {
                continue;
            }
            if job.pending.as_ref().is_some_and(|p| p.plan.background()) {
                continue;
            }
            if job.capacity_pressure.iter().any(|loc| locations.contains(loc)) {
                return true;
            }
        }
        false
    }
}

fn priority_donations(state:&State,now:Instant,aging_ms:u64,maintenance:&[u64])->Option<PriorityTable> {
    // Direct/frontier dependencies and every non-allocation waiter keep the
    // original complete graph. An allocation capacity waiter can donate only
    // to retiring Copy/TierGroup jobs in this same maintenance snapshot.
    // Their absence proves no edge, regardless of pools, ranks or queue order.
    let mut allocation_waiter=false;let mut retiring_transfer=false;
    for id in maintenance {
        let job=&state.jobs[id];if job.cancelled() {continue;}
        let Some(pending)=job.pending.as_ref() else {return Some(priority_graph(state,now,aging_ms,maintenance));};
        if !pending.after.is_empty() || !pending.frontier.is_empty() {
            return Some(priority_graph(state,now,aging_ms,maintenance));
        }
        if pending.waiting_for.is_some() {
            if !matches!(&pending.plan,WorkPlan::Allocation(_)) {
                return Some(priority_graph(state,now,aging_ms,maintenance));
            }
            allocation_waiter=true;
        }
        retiring_transfer|=match &pending.plan {
            WorkPlan::Copy(plan)=>plan.retire_source,
            WorkPlan::TierGroup(work)=>work.anchor.retire_source,
            _=>false};
    }
    if allocation_waiter && retiring_transfer {Some(priority_graph(state,now,aging_ms,maintenance))}else{None}
}
// Preserve complete transitive donation for every dependent snapshot.
pub(super) fn priority_graph(state:&State,now:Instant,aging_ms:u64,maintenance:&[u64])->PriorityTable {
    // Borrow canonical jobs once, without repeating their hash lookups.
    // Recheck cancellation in each pass: native close flags remain atomic
    // and can change while the scheduler state lock is held.
    let jobs=maintenance.iter().filter_map(|id| {
        let job=&state.jobs[id];(!job.cancelled()).then_some((*id,job))
    }).collect::<Vec<_>>();
    let mut priorities=PriorityTable::with_capacity_and_hasher(jobs.len(),Default::default());
    let mut edges:HashMap<u64,Vec<u64>,ahash::RandomState>=HashMap::with_capacity_and_hasher(jobs.len(),Default::default());
    let mut reclaim:HashMap<&crate::memory::Location,Vec<u64>,ahash::RandomState>=HashMap::default();
    // Dependency-only wakes need no pool-to-preload projection. Building it
    // eagerly expands every binding under the scheduler lock even when no
    // demand is waiting on a pool. Preserve the same donors when it is used.
    let preloads=std::cell::LazyCell::new(|| {
        let mut preloads:HashMap<crate::memory::Location,Vec<u64>,ahash::RandomState>=HashMap::default();
        for (id,job) in &jobs {
            if job.cancelled() {continue;}
            if let WorkPlan::Preload(work)=&job.pending.as_ref().unwrap().plan {
                for location in work.target_locations() {preloads.entry(location).or_default().push(*id);}
            }
        }
        preloads
    });
    for (id,job) in &jobs {
        if job.cancelled() {continue;}
        let pending=job.pending.as_ref().unwrap();
        priorities.insert(*id,base_priority(job,now,aging_ms));
        let mut dependencies=pending.after.clone();
        dependencies.extend(requests::frontiers::dependency_jobs(state,&pending.frontier));
        edges.insert(*id,dependencies);
        match &pending.plan {
            WorkPlan::Copy(plan) if plan.retire_source=>{reclaim.entry(&plan.source.location).or_default().push(*id);},
            WorkPlan::TierGroup(work) if work.anchor.retire_source=>{
                reclaim.entry(&work.anchor.source.location).or_default().push(*id);
                for (source,_) in &work.routes {reclaim.entry(&source.location).or_default().push(*id);}
                for source in &work.source_anchors {reclaim.entry(&source.location).or_default().push(*id);}
                if let Some(merge)=&work.merge {
                    for (_,source) in &merge.sources {reclaim.entry(&source.location).or_default().push(*id);}
                }
            },
            _=>()}
    }
    let has_preloads = jobs.iter().any(|(_, job)| matches!(job.pending.as_ref().map(|p| &p.plan), Some(WorkPlan::Preload(_))));
    let has_reclaim = !reclaim.is_empty();
    if has_preloads || has_reclaim {
        for (id,job) in &jobs {
            if job.cancelled() {continue;}
            let pending=job.pending.as_ref().unwrap();
            if pending.waiting_for.is_none() {continue;}
            // A demand waiter can be waiting on this preload's canonical claim or
            // on capacity it is currently using. Derive donation from bounded pool
            // geometry, not a second canonical job/reader ownership registry.
            if has_preloads {
                match &pending.plan {
                    WorkPlan::Prefix(_) if !job.prepare_prefix_pools.is_empty() => {
                        for location in job.prepare_prefix_pools.iter() {
                            if let Some(jobs)=preloads.get(location) {edges.get_mut(id).unwrap().extend(jobs);}
                        }
                    }
                    WorkPlan::Prefix(work) => {
                        for location in work.target_locations() {
                            if let Some(jobs)=preloads.get(&location) {edges.get_mut(id).unwrap().extend(jobs);}
                        }
                    }
                    _ => {}
                }
            }
            if has_reclaim {
                match &pending.plan {
                    WorkPlan::Allocation(work)=>{
                        for location in work.plan.write_locations() {
                            if let Some(jobs)=reclaim.get(location) {edges.get_mut(id).unwrap().extend(jobs);}
                        }
                    }
                    WorkPlan::Prefix(_) if !job.prepare_prefix_pools.is_empty()=>{
                        for location in job.prepare_prefix_pools.iter() {
                            if let Some(jobs)=reclaim.get(location) {edges.get_mut(id).unwrap().extend(jobs);}
                        }
                    }
                    WorkPlan::Prefix(work)=>{
                        for location in work.target_locations() {
                            if let Some(jobs)=reclaim.get(&location) {edges.get_mut(id).unwrap().extend(jobs);}
                        }
                    }
                    _=>{}
                }
            }
        }
    }
    let mut changed:VecDeque<_>=edges.iter().filter_map(|(&id,deps)|(!deps.is_empty()).then_some(id)).collect();
    while let Some(id)=changed.pop_front() {
        let donor=priorities[&id];
        for prior in edges.get(&id).into_iter().flatten() {
            if let Some(priority)=priorities.get_mut(prior) {
                if *priority<donor {*priority=donor;changed.push_back(*prior);}
            }
        }
    }
    priorities
}

// Queue-head selection and eligibility must use the same pool set. Otherwise
// a holder blocked on A can yield its free B claim to an older newcomer, then
// wait on that newcomer in B while the newcomer waits on the holder in A.
pub(super) fn allocation_fifo_indices(job:&Job)->impl Iterator<Item=usize> + '_ {
    allocation_fifo_indices_factored::<true>(job)
}
pub(super) fn allocation_fifo_indices_factored<const FACTORED:bool>(job:&Job)->impl Iterator<Item=usize> + '_ {
    let blocked=job.pending.is_some() && !job.allocation_blocked.is_empty()
        && job.allocation_blocked.iter().all(|(_,ticket)|ticket.unchanged());
    // Allocation pools are unique write_locations; blocked pools come from a
    // unique target-demand map and are its subset. Equal cardinality therefore
    // proves the complete set, without comparing every Location pair on a wake.
    // Tensor jobs have no allocation_pools and retain their ordinary empty FIFO.
    let full=FACTORED && job.allocation_blocked.len()==job.allocation_pools.len();
    job.allocation_pools.iter().enumerate().filter(move |(_,pool)|!blocked || full
        || job.allocation_blocked.iter().any(|(location,_)|location==*pool)).map(|(index,_)|index)
}
fn allocation_fifo_pools(job:&Job)->impl Iterator<Item=&crate::memory::Location> {
    allocation_fifo_indices(job).map(|index|&job.allocation_pools[index])
}

#[cfg(test)]
pub(super) fn candidates(state:&State,now:Instant,aging_ms:u64)->Vec<(u64,(u8,bool),Option<Instant>)> {
    let maintenance=state.maintenance_queue();
    candidates_with_maintenance(state,now,aging_ms,&maintenance,None).into_iter()
        .map(|(id,priority,last_selected,_)|(id,priority,last_selected)).collect()
}
fn capacity_wait_unchanged(pending:&Pending)->bool {
    pending.plan.retry_at().is_none() && pending.waiting_for.as_ref().is_some_and(|tickets|tickets.iter().all(CapacityTicket::unchanged))
}
// Read-only necessary conditions, shared by sampling and candidate filtering.
// Heads/donation still include every original blocked job; no reservation or
// ownership is inferred from readiness. Admission rechecks actual cancellation.
fn readiness_denied(state:&State,job:&Job,now:Instant)->bool {
    let pending=job.pending.as_ref().expect("queued original job");
    if job.cancelled() && !pending.plan.owns_producer() { return true; }
    // A producer may have completed its real fence before receiving
    // content IDs. Cancelling that operation must bypass only the seal
    // gate, never the actual native completion gate.
    if !pending.plan.native_ready() && !(job.cancelled() && pending.plan.native_events().is_some_and(|events|events.ready())) { return true; }
    if (!pending.after.is_empty() || !pending.frontier.is_empty()) && !job.cancelled() {return true;}
    if !job.cancelled() {
        let ticket_changed = pending.waiting_for.as_ref().is_some_and(|tickets| tickets.iter().any(|t| !t.unchanged()));
        let retry_due = pending.plan.retry_at().is_some_and(|at| at <= now);
        if !ticket_changed && !retry_due {
            if pending.plan.retry_at().is_some() || capacity_wait_unchanged(pending) { return true; }
        }
    }
    if pending.plan.page().is_some_and(|page|state.pages.contains(page)) { return true; }
    if !job.cancelled() {
        if let WorkPlan::PreloadSource(work) = &pending.plan {
            if work.mailbox.is_reverse_or_cold()
                && job
                    .binding
                    .is_some_and(|binding| requests::has_pending_downstream_preload(state, binding))
            {
                return true;
            }
        }
    }
    false
}
// Disposable exact FIFO-head projection. Full Location equality remains the
// key; the randomized hash builder changes neither the minimum nor ordering.
fn allocation_heads_with<S:std::hash::BuildHasher+Default>(state:&State)->HashMap<&crate::memory::Location,(u8,u64),S> {
    let timer=HistoryTimer::sync(0,0,"mm.selector.heads");let mut matched=0;
    let mut allocation_heads:HashMap<&crate::memory::Location,(u8,u64),S>=HashMap::default();
    for (id,job) in state.execution_jobs() {
        if job.allocation_pools.is_empty() {continue;}
        if job.progress().terminal() || job.progress()==Progress::Quarantined || (job.cancelled() && job.pending.is_some()) {continue;}
        matched+=1;
        let order=(if job.pending.is_none() {0}else if job.allocation_growth {1}else {2},*id);
        for pool in allocation_fifo_pools(job) {
            // A whole-group admission waiting solely on SSD must not reserve
            // an imaginary FIFO claim over currently unrelated free Host
            // capacity. Restore full oldest-first coverage on any real free.
            allocation_heads.entry(pool).and_modify(|head|*head=(*head).min(order)).or_insert(order);
        }
    }
    timer.with_counts(state.queue.len()+state.executing_ids.len(),matched,allocation_heads.len()).finish(true);
    allocation_heads

}
fn candidates_with_maintenance(state:&State,now:Instant,aging_ms:u64,maintenance:&[u64],capacity:Option<&AllocationCapacityHint>)->Vec<(u64,(u8,bool),Option<Instant>,bool)> {
    candidates_with_readiness::<true>(state,now,aging_ms,maintenance,capacity)
}
fn candidates_with_readiness<const READY_FIRST:bool>(state:&State,now:Instant,aging_ms:u64,maintenance:&[u64],capacity:Option<&AllocationCapacityHint>)->Vec<(u64,(u8,bool),Option<Instant>,bool)> {
    candidates_with_resolver::<READY_FIRST>(state,now,aging_ms,maintenance,capacity,WorkerClass::All,priority_donations)
}
fn candidates_with_resolver<const READY_FIRST:bool>(state:&State,now:Instant,aging_ms:u64,maintenance:&[u64],capacity:Option<&AllocationCapacityHint>,
    class:WorkerClass,resolver:impl Fn(&State,Instant,u64,&[u64])->Option<PriorityTable>)->Vec<(u64,(u8,bool),Option<Instant>,bool)> {
    // Eligibility does not depend on priority. Do not rebuild the donation
    // graph on wakes where every job is still blocked. On the first eligible
    // job, retain all queued donors (including blocked ones) in the graph.
    let priorities=std::cell::LazyCell::new(||resolver(state,now,aging_ms,maintenance));
    // Same-pool FIFO is an eligibility rule, not another queue. A holder's
    // delta continuation may precede new owners so that waiting newcomers
    // cannot prevent that holder from finishing and returning capacity.
    // Derived execution occupancy, never a reservation or slot ownership map.
    // One successor may progress beside a running head; further newcomers
    // retain FIFO eligibility until an original worker completes or parks.
    let selector=HistoryTimer::sync(0,0,"mm.selector");
    let mut head_denied=0usize;let mut running_head_denied=0usize;let mut queued_head_denied=0usize;let mut hint_permitted=0usize;
    let active_allocations=std::cell::LazyCell::new(|| {
        let timer=HistoryTimer::sync(0,0,"mm.selector.active");let mut matched=0;
        let mut counts:HashMap<&crate::memory::Location,usize,ahash::RandomState>=HashMap::default();
        for id in &state.executing_ids {
            let job=state.jobs.get(id).expect("executing original job missing");
            if job.pending.is_none() && !job.progress().terminal() && job.progress()!=Progress::Quarantined {
                if !job.allocation_pools.is_empty() {matched+=1;}
                for pool in job.allocation_pools.iter() {*counts.entry(pool).or_default()+=1;}
            }
        }
        timer.with_counts(state.executing_ids.len(),matched,counts.len()).finish(true);
        counts
    });
    let allocation_heads=std::cell::LazyCell::new(||allocation_heads_with::<ahash::RandomState>(state));
    let queued_allocation_heads=std::cell::LazyCell::new(|| {
        let timer=HistoryTimer::sync(0,0,"mm.selector.queued_heads");let mut matched=0;
        let mut heads:HashMap<&crate::memory::Location,(u8,u64),ahash::RandomState>=HashMap::default();
        for (id,job) in state.pending_jobs() {
            if !unfinished_allocation(job) || job.pending.is_none() || job.cancelled() {continue;}
            matched+=1;
            let order=(if job.allocation_growth {1}else{2},*id);
            for pool in allocation_fifo_pools(job) {
                heads.entry(pool).and_modify(|head|*head=(*head).min(order)).or_insert(order);
            }
        }
        timer.with_counts(state.queue.len(),matched,heads.len()).finish(true);
        heads
    });
    // Derived per-pool admission gate for unstarted Prefix jobs so concurrent
    // newcomers cannot over-commit GPU read leases ahead of in-flight or blocked
    // Allocations on the same pool (preventing Prefix -> Allocation hold-and-wait
    // deadlocks when max_running_requests exceeds physical KV pool capacity).
    // Distinct requests sharing the same leading prefix pages share immutable
    // read-only physical slots instead of duplicating slot footprint, so group
    // active demand by `(prefix_signature)` (or distinct binding when none)
    // while still blocking on any pool with a blocked/growth Allocation.
    #[derive(Clone,Copy,Eq,PartialEq,Hash)]
    enum PrepareFootprintKey { Shared([u64;4]), Exclusive(Option<requests::Binding>) }
    let footprint_key_for=|sig:Option<[u64;4]>,binding:Option<requests::Binding>| {
        match sig {
            Some(sig)=>PrepareFootprintKey::Shared(sig),
            None=>PrepareFootprintKey::Exclusive(binding)}
    };
    let prefix_admission_gate=std::cell::LazyCell::new(|| {
        let mut blocked_pools:HashSet<&crate::memory::Location,ahash::RandomState>=HashSet::default();
        let mut unstarted_prefix_bindings:HashSet<requests::Binding,ahash::RandomState>=HashSet::default();
        let is_multistage_continuation = |binding: Option<requests::Binding>| {
            binding.is_some_and(|b| {
                state.multistage_prepares.get(&b).is_some_and(|held| held.stage1_committed)
            })
        };
        let mut oldest_unstarted_prefix:HashMap<&crate::memory::Location,(Instant,u64,Option<requests::Binding>,Option<[u64;4]>,usize),ahash::RandomState>=HashMap::default();
        let mut oldest_blocked_prefix:HashMap<&crate::memory::Location,(Instant,u64),ahash::RandomState>=HashMap::default();
        for (&id,job) in state.pending_jobs() {
            if job.cancelled() || job.progress().terminal() || job.progress()==Progress::Quarantined {continue;}
            if let Some(pending)=job.pending.as_ref() {
                if let WorkPlan::Prefix(work)=&pending.plan {
                    // Only pool-slot-starved Prefix jobs (`has_blocked_needs`)
                    // gate younger newcomers on the same pool; a transient
                    // per-page `DeviceCapacity(handle.revision)` wait must not
                    // block unrelated requests across the entire pool.
                    if pending.waiting_for.is_some() && !work.has_sequence() && work.has_blocked_needs() {
                        let order = (job.created, id);
                        let pools = if !job.prepare_prefix_pools.is_empty() {
                            &job.prepare_prefix_pools[..]
                        } else {
                            &job.capacity_pressure[..]
                        };
                        for pool in pools {
                            oldest_blocked_prefix.entry(pool)
                                .and_modify(|current| { if order < *current { *current = order; } })
                                .or_insert(order);
                        }
                    }
                    if work.is_unstarted() && !is_multistage_continuation(job.binding) {
                        if let Some(binding)=job.binding {unstarted_prefix_bindings.insert(binding);}
                        let candidate=(job.created,id,job.binding,job.prepare_prefix_signature,job.prepare_prefix_pages);
                        for pool in job.prepare_prefix_pools.iter() {
                            oldest_unstarted_prefix.entry(pool)
                                .and_modify(|current| { if (candidate.0,candidate.1)<(current.0,current.1) {*current=candidate;} })
                                .or_insert(candidate);
                        }
                    }
                }
            }
        }
        let mut active_prepare:HashMap<&crate::memory::Location,HashMap<PrepareFootprintKey,usize,ahash::RandomState>,ahash::RandomState>=HashMap::default();
        let mut active_prepare_bindings:HashSet<requests::Binding,ahash::RandomState>=HashSet::default();
        for (_,job) in state.execution_jobs() {
            if job.progress().terminal() || job.progress()==Progress::Quarantined || (job.cancelled() && job.pending.is_some()) {continue;}
            if !job.allocation_blocked.is_empty() {
                for (pool,_) in &job.allocation_blocked {blocked_pools.insert(pool);}
            }
            if job.allocation_growth {
                for pool in job.allocation_pools.iter() {blocked_pools.insert(pool);}
            }
            if job.prepare_prefix_pools.is_empty() {continue;}
            let active_in_prepare=match job.pending.as_ref().map(|p|&p.plan) {
                None=>true, // executing Prefix, PrepareAllocation, or initial Allocation
                Some(WorkPlan::Prefix(work))=>!work.is_unstarted(),
                Some(WorkPlan::PrepareAllocation(_))=>job.binding.is_none_or(|b|!unstarted_prefix_bindings.contains(&b)),
                Some(WorkPlan::Allocation(work))=>!work.scope.allocation_admitted(),
                _=>false};
            if active_in_prepare {
                if let Some(binding) = job.binding {
                    active_prepare_bindings.insert(binding);
                }
                let pages=job.prepare_prefix_pages;
                let footprint_key=footprint_key_for(job.prepare_prefix_signature,job.binding);
                for pool in job.prepare_prefix_pools.iter() {
                    active_prepare.entry(pool).or_default()
                        .entry(footprint_key)
                        .and_modify(|current|*current=(*current).max(pages))
                        .or_insert(pages);
                }
            }
        }
        // Keep committed Stage-1 Prefix footprints (e.g. `prepare_checkpoint_resources`
        // holding read pins across checkpoint materialization before Stage-2 Allocation)
        // accounted in `active_prepare` until Allocation admits or the guard drops.
        for (&binding, held) in &state.multistage_prepares {
            if active_prepare_bindings.contains(&binding) || held.pools.is_empty() || held.pages == 0 {
                continue;
            }
            if held
                .scope
                .as_ref()
                .is_some_and(|scope| scope.allocation_admitted() || scope.check().is_err())
            {
                continue;
            }
            let footprint_key = footprint_key_for(held.signature, Some(binding));
            for pool in held.pools.iter() {
                active_prepare
                    .entry(pool)
                    .or_default()
                    .entry(footprint_key)
                    .and_modify(|current| *current = (*current).max(held.pages))
                    .or_insert(held.pages);
            }
        }
        // Pre-aggregate total active footprint per pool once instead of summing
        // over every active holder inside the per-job x per-pool loop.
        let active_totals:HashMap<&crate::memory::Location,(usize,usize),ahash::RandomState>=active_prepare.iter()
            .map(|(&pool,holders)| {
                let total_pages=holders.values().fold(0usize,|acc,&p|acc.saturating_add(p));
                (pool,(holders.len(),total_pages))
            }).collect();
        (blocked_pools,active_prepare,active_totals,oldest_unstarted_prefix,oldest_blocked_prefix)
    });
    // The native watcher removes a parked job and notifies only after its
    // actual IO fence is ready. Avoid touching every parked job's payload on
    // each unrelated dispatch. Dependency donation below still sees donors.
    let mut candidates: Vec<_> = state.queue.runnable.iter().filter_map(|id| {
        let job = &state.jobs[id];
        let pending = job.pending.as_ref().unwrap();
        if !class.accepts(&pending.plan) {return None;}
        if job.cleanup && !requests::cleanup_ready(state,*id) {return None;}
        // Parked capacity/dependency/native-IO waits cannot become eligible
        // through FIFO. Avoid deriving all pool heads just to reject them later.
        if READY_FIRST && readiness_denied(state,job,now) {return None;}
        if !job.cancelled() {
            if let WorkPlan::Prefix(work)=&pending.plan {
                let multistage_continuation = job.binding.is_some_and(|binding| {
                    state.multistage_prepares.get(&binding).is_some_and(|held| held.stage1_committed)
                });
                if work.is_unstarted() && !job.prepare_prefix_pools.is_empty() && !multistage_continuation {
                    let (blocked_pools,active_prepare,active_totals,oldest_unstarted_prefix,oldest_blocked_prefix)=&*prefix_admission_gate;
                    let cap=job.prepare_prefix_capacity;
                    let budget=(cap/2).max(1);
                    let job_key=footprint_key_for(job.prepare_prefix_signature,job.binding);
                    for pool in job.prepare_prefix_pools.iter() {
                        if blocked_pools.contains(pool) {return None;}
                        // Strictly enforce FIFO fairness when an older Prefix
                        // is already parked on capacity pressure for this pool
                        // so younger/smaller newcomers cannot starve it.
                        if let Some(&head_order) = oldest_blocked_prefix.get(pool) {
                            if (job.created, *id) > head_order {
                                return None;
                            }
                        }
                        if cap<usize::MAX {
                            if let Some(holders)=active_prepare.get(pool) {
                                let &(total_groups,total_pages)=active_totals.get(pool).unwrap();
                                // Enforce FIFO head fairness so smaller younger
                                // Prefixes cannot continuously jump ahead of
                                // and starve an older waiting large Prefix.
                                if let Some(&(_,head_id,head_binding,head_sig,head_pages))=oldest_unstarted_prefix.get(pool) {
                                    if head_id!=*id {
                                        let head_key=footprint_key_for(head_sig,head_binding);
                                        let head_same=holders.get(&head_key).copied();
                                        let head_other_groups=total_groups-usize::from(head_same.is_some());
                                        let head_projected=match head_same {
                                            Some(existing)=>total_pages.saturating_sub(existing).saturating_add(existing.max(head_pages)),
                                            None=>total_pages.saturating_add(head_pages)};
                                        if head_other_groups>0 && head_projected>budget {
                                            return None;
                                        }
                                    }
                                }
                                let job_same=holders.get(&job_key).copied();
                                let other_groups=total_groups-usize::from(job_same.is_some());
                                let projected=match job_same {
                                    Some(existing)=>total_pages.saturating_sub(existing).saturating_add(existing.max(job.prepare_prefix_pages)),
                                    None=>total_pages.saturating_add(job.prepare_prefix_pages)};
                                if other_groups>0 && projected>budget {
                                    return None;
                                }
                            }
                        }
                    }
                }
            }
        }
        if !job.cancelled() && !job.binding.is_some_and(|binding|requests::capacity_waits_closed(state,binding))
            && allocation_fifo_pools(job).any(|pool|allocation_heads.get(pool).is_some_and(|(_,head)| {
            if head==id {return false;}
            let prior=&state.jobs[head];
            if prior.pending.is_none() && active_allocations.get(pool)==Some(&1) {return false;}
            // This original queued group is in the sampled capacity prefix.
            // Permit CPU/read preparation beside a running head, still checking
            // fresh queued heads below; the hint grants no physical slots.
            if prior.pending.is_none() && capacity.is_some_and(|hint|hint.permits(*id,job))
                && allocation_fifo_pools(job).all(|pool|queued_allocation_heads.get(pool).is_none_or(|(_,head)|head==id)) {
                hint_permitted+=1;return false;
            }
            // An existing private/session reader may fit behind a parked
            // newcomer. Let it probe atomically so FIFO cannot stop the
            // holder from finishing and returning the missing capacity.
            let denied=!((job.allocation_growth || job.allocation_read_pools.contains(pool)) && prior.pending.is_some()
                && !prior.allocation_blocked.is_empty() && prior.allocation_blocked.iter().all(|(_,t)|t.unchanged()));
            if denied {if prior.pending.is_none() {running_head_denied+=1;} else {queued_head_denied+=1;}}
            denied
        })) {head_denied+=1;return None;}
        if !READY_FIRST && readiness_denied(state,job,now) {return None;}
        // Cancellation is physical retirement of already admitted ownership,
        // not fresh background work. It no longer donates demand priority, but
        // must not lose scheduling to an endless stream of aged subscriptions.
        // Eligibility above still requires the actual IO fence; the worker
        // performs the original close/join before the request can be reaped.
        let priority=if job.cancelled() {(u8::MAX,false)} else {
            match &*priorities {
                Some(priorities)=>priorities.get(id).copied().unwrap_or_else(||base_priority(job,now,aging_ms)),
                None=>base_priority(job,now,aging_ms)}
        };
        let prefer_continuation=!state.continuation_deferred[priority.0 as usize]
            && job.last_selected.is_none() && job.dependency_continuation;
        Some((*id,priority,job.last_selected,prefer_continuation))
    }).collect();
    selector.with_counts(state.queue.runnable.len(),candidates.len(),head_denied).finish(true);
    // Cardinalities only: observed=running-head denials, matched=queued-head
    // denials, rejected=capacity-hint bypasses. These do not grant capacity.
    HistoryTimer::sync(0,0,"mm.selector.fifo").with_counts(running_head_denied,queued_head_denied,hint_permitted).finish(true);
    // A capacity continuation keeps its original job ID. Sorting equal
    // priority only by ID lets a repeatedly requeued older preload run
    // forever ahead of a ready Tmp/demand job. Never-run jobs go first;
    // continuations rotate by their last actual selection time.
    // Complete a ready dependent before filling every worker with unrelated
    // upstream work. Preference alternates with FIFO at this same rank, so a
    // stream of new dependent jobs cannot starve independent admissions.
    // Rank, ageing, never-run precedence and retry rotation remain unchanged.
    candidates.sort_unstable_by_key(|(id, priority, last_selected, prefer_continuation)| (
        std::cmp::Reverse(*priority), *last_selected, std::cmp::Reverse(*prefer_continuation), *id));
    candidates
}

pub(super) fn take(shared: &Shared) -> std::result::Result<Option<Vec<(u64, Pending)>>,TakeWait> {
    take_with_capacity(shared,CapacityPolicy::Prefix,WorkerClass::All)
}
fn idle_mono_base()->Instant {
    static BASE:std::sync::OnceLock<Instant>=std::sync::OnceLock::new();
    *BASE.get_or_init(Instant::now)
}
fn encode_idle_deadline(deadline:Option<Instant>)->Option<u64> {
    let Some(at)=deadline else {return Some(0);};
    let ns=at.checked_duration_since(idle_mono_base())?.as_nanos();
    u64::try_from(ns.max(1)).ok()
}
fn store_idle_mirror(rev_slot:&AtomicU64,deadline_slot:&AtomicU64,observed:u64,deadline:Option<Instant>) {
    if let Some(encoded)=encode_idle_deadline(deadline) {
        rev_slot.store(u64::MAX,Ordering::Release);
        deadline_slot.store(encoded,Ordering::Release);
        rev_slot.store(observed,Ordering::Release);
    } else {
        rev_slot.store(u64::MAX,Ordering::Release);
    }
}
fn probe_idle_mirror(rev_slot:&AtomicU64,deadline_slot:&AtomicU64,observed:u64)->Option<Option<Instant>> {
    if rev_slot.load(Ordering::Acquire)!=observed {return None;}
    let encoded=deadline_slot.load(Ordering::Acquire);
    if rev_slot.load(Ordering::Acquire)!=observed {return None;}
    if encoded==0 {return Some(None);}
    let deadline=idle_mono_base().checked_add(Duration::from_nanos(encoded))?;
    (deadline>Instant::now()).then_some(Some(deadline))
}
fn take_with_capacity(shared:&Shared,policy:CapacityPolicy,class:WorkerClass)->std::result::Result<Option<Vec<(u64, Pending)>>,TakeWait> {
    let observed=shared.events.observe();
    if let Some(deadline)=probe_idle_mirror(&shared.idle_rev_all,&shared.idle_deadline_all_ns,observed) {
        return Err(TakeWait::Capacity {observed,deadline});
    }
    if class==WorkerClass::FastForeground {
        if let Some(deadline)=probe_idle_mirror(&shared.idle_rev_fast,&shared.idle_deadline_fast_ns,observed) {
            return Err(TakeWait::Capacity {observed,deadline});
        }
    }
    if !shared.stopping_hint.load(Ordering::Acquire)
        && shared.runnable_hint.load(Ordering::Acquire) == 0
        && shared.native_obligations_hint.load(Ordering::Acquire) == 0
    {
        return Err(TakeWait::Capacity {observed,deadline:None});
    }
    let scan_flag = match class {
        WorkerClass::All => &shared.scanning_all,
        WorkerClass::FastForeground => &shared.scanning_fast};
    let bounced_flag = match class {
        WorkerClass::All => &shared.scan_bounced_all,
        WorkerClass::FastForeground => &shared.scan_bounced_fast};
    let Some(scan_gate) = ScanGate::try_acquire(scan_flag) else {
        // Another worker of this class is already scanning `shared.state`.
        // Record that a peer bounced so the active scanner relays once it
        // releases `scan_gate`, avoiding both a mutex convoy AND a lost wakeup.
        bounced_flag.store(true, Ordering::SeqCst);
        if !scan_flag.load(Ordering::SeqCst) {
            return Err(TakeWait::Recheck);
        }
        return Err(TakeWait::Capacity {observed,deadline:None});
    };
    let (result, relay_peer) = take_with_capacity_gated(shared, policy, class, observed);
    drop(scan_gate);
    // Release `scan_gate` BEFORE reading `bounced_flag` / relaying so either
    // the peer sees `scan_flag == false` and retries, OR we see
    // `peer_bounced == true` and relay a wakeup (classic Dekker store-load).
    let peer_bounced = bounced_flag.swap(false, Ordering::SeqCst);
    if matches!(&result, Ok(None)) {
        // Wake all remaining peers AFTER releasing `scan_gate` so a peer that
        // bounced on `scan_gate` during shutdown is never stranded asleep.
        shared.events.notify_workers_all();
        return result;
    }
    let cur_rev = shared.events.observe();
    let should_relay = relay_peer || (
        (cur_rev != observed || peer_bounced)
        && (shared.stopping_hint.load(Ordering::Acquire)
            || shared.runnable_hint.load(Ordering::Acquire) > 0
            || shared.native_obligations_hint.load(Ordering::Acquire) > 0)
        && {
            let idle_slot = match class {
                WorkerClass::All => &shared.idle_rev_all,
                WorkerClass::FastForeground => &shared.idle_rev_fast};
            cur_rev != observed
                || idle_slot.load(Ordering::Acquire) != cur_rev
                || shared.stopping_hint.load(Ordering::Acquire)
        }
    );
    if should_relay {
        shared.events.notify_worker_one(class == WorkerClass::FastForeground);
    }
    result
}
fn take_with_capacity_gated(shared:&Shared,policy:CapacityPolicy,class:WorkerClass,observed:u64)->(std::result::Result<Option<Vec<(u64, Pending)>>,TakeWait>, bool) {
    if matches!(policy,CapacityPolicy::Prefix) {
        let capacity_timer=HistoryTimer::sync(0,0,"mm.take.capacity_sample");
        let state=shared.state.lock();
        let now=Instant::now();
        if let Some(deadline)=idle_scan_hit(&state,class,observed,now) {
            drop(state);
            capacity_timer.finish(true);
            return (Err(TakeWait::Capacity {observed,deadline}), false);
        }
        let queued=if class==WorkerClass::FastForeground {
            0
        } else {
            state.queue.runnable.iter().filter(|id| {
                let job=&state.jobs[id];
                !job.allocation_pools.is_empty() && !readiness_denied(&state,job,now)
            }).take(3).count()
        };
        let demand=if queued>0 && state.active+queued>=3 {
            // Fast path: reuse the previously sampled burst prefix hint when
            // the capacity revision is unchanged and the partition still matches
            // (including in-place `note_launched` updates from peer launches).
            let cached=shared.cached_capacity_hint.lock().take();
            if let Some((rev,hint))=cached {
                if rev==observed && hint.usable() && hint.valid(&state) {
                    capacity_timer.finish(true);
                    let selection_timer=HistoryTimer::sync(0,0,"mm.take.selection");
                    let (selected, relay)=take_sampled_locked(shared,state,observed,Some(hint),policy,class,priority_donations);
                    selection_timer.finish(selected.is_ok());
                    return (selected, relay);
                }
            }
            AllocationDemandSnapshot::capture(&state)
        } else {None};
        if let Some(demand)=demand {
            // Pool/arena locks must never nest under the scheduler state mutex.
            drop(state);
            let capacity=Some(demand.sample(&shared.store));
            capacity_timer.finish(true);
            let selection_timer=HistoryTimer::sync(0,0,"mm.take.selection");
            let (selected, relay)=take_sampled_with_class(shared,observed,capacity,policy,class);
            selection_timer.finish(selected.is_ok());
            return (selected, relay);
        }
        capacity_timer.finish(true);
        let selection_timer=HistoryTimer::sync(0,0,"mm.take.selection");
        let (selected, relay)=take_sampled_locked(shared,state,observed,None,policy,class,priority_donations);
        selection_timer.finish(selected.is_ok());
        return (selected, relay);
    }
    let capacity_timer=HistoryTimer::sync(0,0,"mm.take.capacity_sample");
    let capacity=match policy {
        CapacityPolicy::None=>None,
        CapacityPolicy::Prefix=>unreachable!(),
        #[cfg(test)] CapacityPolicy::Whole=>capture_allocation_capacity_policy(shared,observed,policy)
            .filter(|hint|hint.usable())};
    capacity_timer.finish(true);
    let selection_timer=HistoryTimer::sync(0,0,"mm.take.selection");
    let (selected, relay)=take_sampled_with_class(shared,observed,capacity,policy,class);
    selection_timer.finish(selected.is_ok());
    (selected, relay)
}
fn idle_scan_hit(state:&State,class:WorkerClass,observed:u64,now:Instant)->Option<Option<Instant>> {
    if let Some((revision,deadline))=state.idle_scan {
        if revision==observed && deadline.is_none_or(|at|at>now) {
            return Some(deadline);
        }
    }
    if class==WorkerClass::FastForeground {
        if let Some((revision,deadline))=state.idle_scan_fast {
            if revision==observed && deadline.is_none_or(|at|at>now) {
                return Some(deadline);
            }
        }
    }
    None
}
// One bounded selection pass. Explicit arguments also let tests reproduce a
// real queued->executing race between pool sampling and the original lock.
#[cfg(test)]
fn take_sampled(shared:&Shared,observed:u64,capacity:Option<AllocationCapacityHint>,policy:CapacityPolicy)
    ->std::result::Result<Option<Vec<(u64, Pending)>>,TakeWait> {
    take_sampled_with_class(shared,observed,capacity,policy,WorkerClass::All).0
}
fn take_sampled_with_class(shared:&Shared,observed:u64,capacity:Option<AllocationCapacityHint>,policy:CapacityPolicy,class:WorkerClass)
    ->(std::result::Result<Option<Vec<(u64, Pending)>>,TakeWait>, bool) {
    take_sampled_with_resolver(shared,observed,capacity,policy,class,priority_donations)
}
fn take_sampled_with_resolver(shared:&Shared,observed:u64,capacity:Option<AllocationCapacityHint>,policy:CapacityPolicy,
    class:WorkerClass,
    resolver:impl Fn(&State,Instant,u64,&[u64])->Option<PriorityTable>)
    ->(std::result::Result<Option<Vec<(u64, Pending)>>,TakeWait>, bool) {
        let state = shared.state.lock();
        take_sampled_locked(shared,state,observed,capacity,policy,class,resolver)
}
fn take_sampled_locked(shared:&Shared,mut state:parking_lot::MutexGuard<'_,State>,observed:u64,mut capacity:Option<AllocationCapacityHint>,policy:CapacityPolicy,
    class:WorkerClass,
    resolver:impl Fn(&State,Instant,u64,&[u64])->Option<PriorityTable>)
    ->(std::result::Result<Option<Vec<(u64, Pending)>>,TakeWait>, bool) {
        let now = Instant::now();
        // notify_all wakes every execution worker. Once one has established
        // that this revision has no eligible work, peers can share its wait
        // instead of serially rescanning every live native IO under this lock.
        // This is the same predicate/deadline as the ordinary wait below;
        // admission, completion, cancellation and capacity changes still wake
        // it through the canonical CapacityEvents revision.
        if let Some(deadline)=idle_scan_hit(&state,class,observed,now) {
            drop(state);return (Err(TakeWait::Capacity {observed,deadline}), false);
        }
        let mut diagnostic_ready=Vec::new();
        let mut maintenance=state.maintenance_queue();
        let mut retired = requests::Disposals::default(); let mut expired_pending = requests::Disposals::default();
        let mut timed_native = Vec::new();
        let mut expired: Option<HashSet<u64, ahash::RandomState>> = None;
        let mut has_dep_work = false;
        for &id in &maintenance {
            let job=&state.jobs[&id];
            if !job.cancelled() {
                if let Some(pending) = job.pending.as_ref() {
                    if job.deadline.is_some_and(|deadline| deadline <= now) {
                        if pending.plan.owns_producer() {
                            timed_native.push(id);
                        } else {
                            expired.get_or_insert_with(HashSet::default).insert(id);
                        }
                    } else if !pending.after.is_empty() || !pending.frontier.is_empty()
                        || matches!(&pending.plan, WorkPlan::Allocation(_) | WorkPlan::PrepareAllocation(_))
                    {
                        has_dep_work = true;
                    }
                }
            }
        }
        let mut notify_needed = false;
        for id in timed_native {
            state.jobs.get_mut(&id).unwrap().cancel();
            notify_needed = true;
        }
        if let Some(expired) = expired {
            for &id in &expired {
                let job = state.jobs.get_mut(&id).unwrap(); job.expire();
                let binding = job.binding;
                let pending = job.pending.take().unwrap(); release_target(&mut state, &pending.plan);
                expired_pending.pending(&mut state,binding,pending);
                if let Some(binding) = binding { retired.extend(requests::reap_request(&mut state, binding)); }
            }
            state.queue.retain(|id| !expired.contains(id));
            maintenance.retain(|id| !expired.contains(id));
            notify_needed = true;
        }
        // Frontiers may reference later-admitted jobs. Every rejection notifies
        // the existing event so another pass propagates reverse-order chains.
        // No descendant IO was launched; only the unknown source is quarantined.
        if has_dep_work {
          for idx in 0..maintenance.len() {
            let id = maintenance[idx];
            if !state.queue.contains(&id) { continue; }
            requests::preparation_batch::retain_borrows(&mut state,id);
            let job=&state.jobs[&id];
            if job.cancelled() {continue;}
            let pending=job.pending.as_ref().unwrap();let after=&pending.after;
            // Empty dependency sets have no failure/ready transition to apply.
            // Keep inspecting actual dependencies even while their IO is parked.
            if after.is_empty() && pending.frontier.is_empty() {continue;}
            let (frontier_ready,frontier_failed)=requests::frontiers::resolve(&state,&pending.frontier);
            let failed=after.iter().find(|prior|matches!(state.jobs[prior].progress(),
                Progress::Failed|Progress::Cancelled|Progress::Quarantined)).copied().or(frontier_failed);
            if let Some(prior)=failed {
                if let Some(events)=pending.plan.native_events() {
                    // This producer can already be touching memory. Record the
                    // failed dependency but leave its real fence to the watcher.
                    events.reject();
                    let pending=state.jobs.get_mut(&id).unwrap().pending.as_mut().unwrap();
                    pending.after.clear();pending.frontier.clear();
                    notify_needed = true;continue;
                }
                let cause=state.jobs[&prior].status();
                let job=state.jobs.get_mut(&id).unwrap();
                job.reject_dependency(prior,&cause);
                let binding=job.binding;
                let pending=job.pending.take().unwrap();
                requests::note_publication_failure(&mut state,id);
                state.queue.remove(&id);release_target(&mut state,&pending.plan);
                expired_pending.pending(&mut state,binding,pending);
                if let Some(binding)=binding {retired.extend(requests::reap_request(&mut state,binding));}
                notify_needed = true;
            } else {
                let after_ready=after.iter().all(|prior|state.jobs[prior].progress()==Progress::Committed);
                let pending=state.jobs.get_mut(&id).unwrap().pending.as_mut().unwrap();
                let became_ready=after_ready && frontier_ready && (!pending.after.is_empty() || !pending.frontier.is_empty());
                if after_ready {pending.after.clear();}
                if frontier_ready {pending.frontier.clear();}
                if became_ready {if let Some(point)=requests::diagnostic_point(&state,id) {diagnostic_ready.push((point,"mm.dependency.ready"));}}
            }
          }
          // Dependency propagation above can retire jobs from the queue. Retain
          // only still-queued obligations before reusing this bounded snapshot.
          if !expired_pending.is_empty() {maintenance.retain(|id|state.queue.contains(id));}
        }
        let valid=capacity.as_ref().is_none_or(|hint|hint.valid(&state));
        if !valid && matches!(policy,CapacityPolicy::Prefix) {
            // A peer may have launched the queued head without changing the
            // physical capacity revision. The fallback cannot prove a shared
            // negative scan for this stale partition. Retry only after the
            // original run loop yields; never poll or notify capacity here.
            drop(state);
            if notify_needed { shared.events.notify(); }
            for (point,label) in diagnostic_ready {point.record(label,true);} retired.dispose(shared);expired_pending.dispose(shared);return (Err(TakeWait::Recheck), false);
        }
        // Test-only Whole keeps the exact old fallback for controlled A/B.
        let usable_capacity=capacity.as_ref().filter(|hint|valid && hint.usable());
        let candidates=candidates_with_resolver::<true>(&state,now,shared.limits.aging_ms,&maintenance,usable_capacity,class,resolver);
        let total_candidates = candidates.len();
        let mut selected: Vec<(u64, Pending)> = Vec::new(); let mut selected_ids = Vec::new(); let mut band = None;
        let mut route = None;let mut preferred_continuation=false;
        for (id, priority, _, prefer_continuation) in candidates {
            let wave_limit = match &route {
                Some(work::Route::TierGroup(Some(tg))) => MAX_WAVE.min(tg.max_wave()),
                _ => MAX_WAVE};
            if selected.len() >= wave_limit || band.is_some_and(|band| band != priority) { break; }
            let pending = state.jobs[&id].pending.as_ref().unwrap();
            // A slow file/peer route must not be inserted into a Host/different
            // peer wave solely because both jobs have the same priority.
            let candidate_route = pending.plan.route();
            if route.as_ref().is_some_and(|route| route != &candidate_route) { continue; }
            // Batch aligned TierGroups (both direct-copy and LayoutMergePolicy)
            // only when their component route sets and merge topology match
            // identically; different policies never mix in one wave.
            if let (Some((_, first)), WorkPlan::TierGroup(cand_tg)) = (selected.first(), &pending.plan) {
                if let WorkPlan::TierGroup(first_tg) = &first.plan {
                    if first_tg.routes != cand_tg.routes
                        || first_tg.source_anchors != cand_tg.source_anchors
                        || first_tg.merge.is_some() != cand_tg.merge.is_some()
                    {
                        continue;
                    }
                    if let (Some(req_a), Some(req_b)) = (&first_tg.merge, &cand_tg.merge) {
                        let same_merge_shape = req_a.sources.len() == req_b.sources.len()
                            && req_a.targets.len() == req_b.targets.len()
                            && req_a.sources.iter().zip(&req_b.sources).all(|((pa, ka), (pb, kb))| pa.component == pb.component && ka == kb)
                            && req_a.targets.iter().zip(&req_b.targets).all(|((pa, ka), (pb, kb))| pa.component == pb.component && ka == kb);
                        if !same_merge_shape { continue; }
                    }
                }
            }
            if pending.plan.page().is_some_and(|page|state.pages.contains(page)) {continue;}
            if pending.bytes.saturating_sub(state.jobs[&id].reserved_bytes()) > state.bytes.available(shared.limits.max_active_bytes) {
                if state.jobs[&id].binding.is_some_and(|binding|requests::capacity_waits_closed(&state,binding)) {
                    expired_pending.extend(requests::cancel_jobs(&mut state,&[id]));
                    notify_needed = true;
                }
                continue;
            }
            let bytes=pending.bytes;let budget=state.bytes.clone();
            let job=state.jobs.get_mut(&id).unwrap();
            match &mut job.admission {
                Some(charge)=>if !charge.resize(bytes,shared.limits.max_active_bytes) {continue;},
                None=>{let Some(charge)=budget.reserve(bytes,shared.limits.max_active_bytes) else {continue;};job.admission=Some(charge);}}
            if selected.is_empty() {preferred_continuation=prefer_continuation;}
            if let Some(point)=requests::diagnostic_point(&state,id) {diagnostic_ready.push((point,"mm.dispatch"));}
            let job=state.jobs.get_mut(&id).unwrap();
            job.launch();let mut pending=job.pending.take().unwrap();pending.waiting_for=None;
            state.begin_execution(id);
            if let Some(page)=pending.plan.page() {state.pages.insert(page.clone());}
            band = Some(priority); route = Some(candidate_route); selected_ids.push(id); selected.push((id, pending));
            // Copy and homogeneous non-merge TierGroup runners consume
            // multi-job waves. Every other route pops one item; selecting more
            // would silently strand running jobs.
            if !matches!(route, Some(work::Route::Copy(_, _) | work::Route::TierGroup(Some(_)))) {break;}
        }
        if !selected.is_empty() {
            let deferred=&mut state.continuation_deferred[band.unwrap().0 as usize];
            *deferred=!*deferred && preferred_continuation;
            // Remove exactly the selected IDs; an execution wave must not
            // walk every unrelated queued/native job under the scheduler lock.
            // Selected native phases have confirmed readiness. Once running,
            // they consume execution admission again; a later native phase is
            // re-registered by complete() before it re-enters the queue.
            for &id in &selected_ids {state.queue.remove(&id);state.clear_native(id);}
            // Relay to a peer worker only when additional eligible candidates
            // actually existed in this scan (not when every other runnable job
            // is parked on capacity/FIFO/dependencies).
            let more_eligible = total_candidates > selected.len()
                || (selected.iter().any(|(_, p)| matches!(p.plan, WorkPlan::Allocation(_)))
                    && !state.queue.runnable.is_empty());
            // Preserve the validated burst prefix hint for the next worker in
            // the same burst when we launched an already-permitted allocation
            // and additional permitted successors remain.
            if matches!(policy, CapacityPolicy::Prefix) && valid {
                if let Some(mut hint) = capacity.take() {
                    if selected.len() == 1
                        && matches!(selected[0].1.plan, WorkPlan::Allocation(_))
                        && hint.note_launched(selected[0].0)
                        && hint.usable()
                    {
                        *shared.cached_capacity_hint.lock() = Some((observed, hint));
                    }
                }
            }
            drop(state); for (point,label) in diagnostic_ready {point.record(label,true);} retired.dispose(shared); expired_pending.dispose(shared);
            if notify_needed {
                shared.events.notify();
            }
            return (Ok(Some(selected)), !notify_needed && more_eligible);
        }
        if state.stopping && state.queue.is_empty() {
            drop(state);
            shared.events.notify_workers_all();
            for (point,label) in diagnostic_ready {point.record(label,true);} retired.dispose(shared); expired_pending.dispose(shared); return (Ok(None), false);
        }
        // Completion, cancellation and new admission signal the condition.
        // Only an explicitly supplied queue deadline needs a timer; idle or
        // resource-blocked workers do not wake every 10 ms to poll unchanged state.
        let deadline = maintenance.iter().filter(|id| state.queue.contains(id) && !state.jobs[id].cancelled()).flat_map(|id| {
            let job=&state.jobs[id];let pending=job.pending.as_ref().unwrap();
            [job.deadline,pending.plan.retry_at().filter(|&at|at>now)].into_iter().flatten()
        }).min();
        if !notify_needed && shared.events.observe() == observed {
            if class==WorkerClass::All {
                state.idle_scan=Some((observed,deadline));
                store_idle_mirror(&shared.idle_rev_all,&shared.idle_deadline_all_ns,observed,deadline);
            } else {
                state.idle_scan_fast=Some((observed,deadline));
                store_idle_mirror(&shared.idle_rev_fast,&shared.idle_deadline_fast_ns,observed,deadline);
            }
        }
        drop(state); for (point,label) in diagnostic_ready {point.record(label,true);} retired.dispose(shared); expired_pending.dispose(shared);
        if notify_needed { shared.events.notify(); }
        (Err(TakeWait::Capacity {observed,deadline}), false)
}

pub(super) async fn run(shared: Arc<Shared>) {
    run_with_capacity(shared,CapacityPolicy::Prefix,WorkerClass::All).await
}
pub(super) async fn run_fast_foreground(shared: Arc<Shared>) {
    run_with_capacity(shared,CapacityPolicy::Prefix,WorkerClass::FastForeground).await
}
// Frozen old eligibility is available only to the isolated local experiment.
// No production capability/configuration selects a different implementation.
#[cfg(test)]
pub(super) async fn run_without_capacity_hint(shared:Arc<Shared>) {
    run_with_capacity(shared,CapacityPolicy::None,WorkerClass::All).await
}
async fn run_with_capacity(shared:Arc<Shared>,policy:CapacityPolicy,class:WorkerClass) {
    const MAX_INLINE_HANDOFFS: usize = 3;
    let mut yielded=false;
    let mut pending_handoff:Option<Vec<(u64,Pending)>>=None;
    let mut handoff_depth=0usize;
    loop {
        let wave=if let Some(wave)=pending_handoff.take() {
            handoff_depth+=1;
            wave
        } else {
            handoff_depth=0;
            if !yielded {
                // A wave (or a raced capacity notification) can complete without
                // suspending. Bound each poll so workers cannot occupy every native
                // executor thread and starve the RPC/IO watcher that unlocks progress.
                // Yield outside all scheduler locks, retaining the original jobs.
                let resume_timer=HistoryTimer::wall(0,0,"mm.worker.resume");
                omni_native_runtime::task::yield_once().await;
                resume_timer.finish(true);
            }
            yielded=false;
            let selection_timer=HistoryTimer::sync(0,0,"mm.take");
            let fast = class == WorkerClass::FastForeground;
            let wake_observed = shared.events.observe_worker_wake(fast);
            let selected=take_with_capacity(&shared,policy,class);
            selection_timer.finish(selected.is_ok());
            match selected {
                Ok(Some(wave))=>wave,Ok(None)=>break,
                Err(TakeWait::Recheck)=>continue,
                Err(TakeWait::Capacity {observed,deadline})=>{
                    let wait_timer=HistoryTimer::wall(0,0,"mm.worker.capacity_wait");
                    shared.events.wait_worker_until_async(observed,wake_observed,deadline,fast).await;
                    wait_timer.finish(true);
                    yielded=true;
                    continue;
                }
            }
        };
        // Capture BEFORE reservation. A free between a failed allocation and
        // recording WaitingCapacity must still make that request eligible.
        // Copy waves have one target; a related allocation operation watches
        // every writable target, so freeing any involved pool permits retry.
        // Discovery may yield no targets. An empty list cannot supply a wake.
        let revision = wave[0].1.plan.capacity_tickets(&shared.events)
            .filter(|tickets| !tickets.is_empty());
        let runner_timer=if crate::diagnostics::enabled() {
            let label=match &wave[0].1.plan {
                WorkPlan::Prefix(_)|WorkPlan::Allocation(_)=>None,
                WorkPlan::Producer(_)|WorkPlan::ProducerGroup(_)=>Some("mm.worker.producer"),
                WorkPlan::NativeOperation(_)|WorkPlan::Computation(_)=>Some("mm.worker.native"),
                WorkPlan::Cleanup(_)=>Some("mm.worker.cleanup"),
                _=>Some("mm.worker.other")};
            label.map(|label| {
                // Multi-job waves have no single request/operation identity.
                let point=if wave.len()==1 {
                    let state=shared.state.lock();requests::diagnostic_point(&state,wave[0].0)
                } else {None};
                let identity=point.as_ref().map(crate::diagnostics::Point::identity).unwrap_or_default();
                HistoryTimer::wall(identity.request,identity.operation,label)
            })
        } else {None};
        let finished=match &wave[0].1.plan {
            WorkPlan::MetadataSync(_) => metadata_sync::run(&shared,wave).await,
            WorkPlan::NativeOperation(_) => native_operation::run(&shared,wave).await,
            WorkPlan::Computation(_) => requests::serving_computation::run(&shared,wave).await,
            WorkPlan::Cleanup(_) => request_cleanup::run(&shared,wave).await,
            WorkPlan::Allocation(_) => run_allocation(&shared,wave).await,
            WorkPlan::PrepareAllocation(_) => deferred_allocation::run(&shared,wave).await,
            WorkPlan::DeferredProducer(_) => wave.into_iter().map(|(id,pending)|
                (id,pending,Event::AbortConfirmed,Some(Outcome::Failed("preparation receipt did not realize producer".into())))).collect(),
            WorkPlan::Copy(_) => run_copies(&shared,wave,revision.is_some()).await,
            WorkPlan::Reshard(_) => reshard::run(&shared,wave).await,
            WorkPlan::TierGroup(_) => tiers::run_group(&shared,wave).await,
            WorkPlan::Producer(_) => producer::run(&shared,wave).await,
            WorkPlan::ProducerGroup(_) => producer_group::run(&shared,wave),
            WorkPlan::Reader(_) => reader::run(&shared,wave),
            WorkPlan::RemoteSource(_) => reader_remote::run(&shared,wave).await,
            WorkPlan::Landing(_) => landing::run(&shared,wave).await,
            WorkPlan::Prefix(_) => prefix::run(&shared,wave).await,
            WorkPlan::Preload(_) => preload::run(&shared,wave).await,
            WorkPlan::PreloadSource(_) => preload_source::run(&shared,wave).await,
            WorkPlan::Tensor(_) => tensor_resources::run(&shared,wave).await};
        if let Some(timer)=runner_timer {
            if finished.iter().any(|(_,_,event,_)|matches!(event,Event::AbortConfirmed|Event::CompletionUnknown)) {
                timer.finish(false);
            } else if !finished.is_empty() && finished.iter().all(|(_,_,event,_)|*event==Event::CommitConfirmed) {
                timer.finish(true);
            } else {
                // A parked/retry activation has not established completion.
                drop(timer);
            }
        }
        pending_handoff=complete_with_handoff(&shared,finished,revision,class,handoff_depth<MAX_INLINE_HANDOFFS);
    }
}

pub(super) type Finished = Vec<(u64,Pending,Event,Option<Outcome>)>;
async fn run_copies(shared:&Shared,wave:Vec<(u64,Pending)>,can_wait:bool)->Finished {
        let copies: Vec<_> = wave.iter().map(|(_, pending)| {
            let WorkPlan::Copy(plan)=&pending.plan else {unreachable!("homogeneous copy wave")};
            (plan.page.clone(), plan.source.clone(), plan.target.clone())
        }).collect();
        let results = omni_native_runtime::task::catch_unwind(shared.store.copy_batch_with_gate(&copies, |indices| {
            let mut state = shared.state.lock();
            indices.iter().map(|index| {
                let job = state.jobs.get_mut(&wave[*index].0).unwrap();
                job.admit_publication()
            }).collect()
        })).await.unwrap_or_else(|_|Err(DataFlowError::Quarantined("copy execution unwound".into())))
            .unwrap_or_else(|error| {
                let unknown=matches!(error,DataFlowError::Quarantined(_));let reason=error.to_string();
                (0..wave.len()).map(|_|Err(if unknown {DataFlowError::Quarantined(reason.clone())}
                    else {DataFlowError::Transfer(reason.clone())})).collect()
            });
        let mut finished = Vec::with_capacity(wave.len());
        for ((id, mut pending), result) in wave.into_iter().zip(results) {
            let WorkPlan::Copy(plan)=&pending.plan else {unreachable!("homogeneous copy wave")};
            let (event, outcome) = match result {
                Ok(lease) => {
                    // Cancellation observed before retirement suppresses it.
                    // Once withdrawal starts, a later cancel cannot roll it back.
                    let cancelled = shared.state.lock().jobs[&id].cancelled();
                    let retire = plan.retire_source && !cancelled;
                    let (source_retired, retirement) = if retire {
                        match shared.store.retire_offloaded_source_pages(std::slice::from_ref(&plan.page), &plan.source).await.pop() {
                            Some(crate::global_param::replicas::OffloadRetirement::Retired) => (true, None),
                            Some(crate::global_param::replicas::OffloadRetirement::DeferredPartialMacro) => (false, None),
                            Some(crate::global_param::replicas::OffloadRetirement::Failed(msg)) => (false, Some(msg)),
                            None => (false, None),
                        }
                    } else {
                        (false, None)
                    };
                    (Event::CommitConfirmed, Some(Outcome::Complete { allocation: lease.allocation().clone(),
                        source_retired, retirement_error: retirement }))
                }
                Err(DataFlowError::Capacity(_)) if can_wait && (plan.kind != TransferKind::Offload || plan.retire_source) => {
                    let tiers_bound = shared.tier_routes.lock().as_ref().and_then(std::sync::Weak::upgrade).is_some();
                    if (plan.retire_source || (plan.kind == TransferKind::Demand && tiers_bound)) && !shared.state.lock().jobs[&id].cancelled() {
                        reclaim_transfer_capacity(shared,&[plan.target.clone()],std::slice::from_ref(&plan.page)).await;
                    }
                    (Event::CapacityUnavailable, None)
                },
                Err(DataFlowError::DeviceCapacity(ticket)) => {
                    pending.waiting_for = Some(vec![ticket]); (Event::CapacityUnavailable, None)
                }
                Err(error) => {
                    let quarantined = matches!(error, DataFlowError::Quarantined(_));
                    let outcome = if !quarantined && shared.state.lock().jobs[&id].cancelled() {
                        Outcome::Cancelled
                    } else {
                        Outcome::from_error(error)
                    };
                    (if quarantined { Event::CompletionUnknown } else { Event::AbortConfirmed }, Some(outcome))
                }};
            finished.push((id, pending, event, outcome));
        }
        finished
}

pub(super) async fn run_allocation(shared:&Shared,mut wave:Vec<(u64,Pending)>)->Finished {
    let (id,mut pending)=wave.pop().unwrap();
    let WorkPlan::Allocation(work)=&pending.plan else {unreachable!("private execution")};
    match preload::demand_targets_ready(shared,&work.scope,
        work.plan.branches.iter().map(|branch|&branch.plan.target)) {
        Ok(true)=>{*work.preload_retry.lock()=None;},
        // No allocation or IO has been admitted by this demand. Yield the
        // existing worker so the original preload cancellation can drain.
        Ok(false)=>{
            // Collection-only cancellation may free no physical slot, so a
            // pool revision is not a completion wake. Use the same bounded
            // native scheduling retry as prefix takeover while retaining the
            // original preload job as the sole physical-drain authority.
            *work.preload_retry.lock()=Some(Instant::now()+Duration::from_millis(10));
            return vec![(id,pending,Event::CapacityUnavailable,None)];
        },
        Err(error)=>return vec![(id,pending,Event::AbortConfirmed,Some(Outcome::from_error(error)))]}
    let trace=crate::util::ttft_diagnostics_enabled();
    let started=trace.then(Instant::now);
    if trace {
        let (age,selected)={let state=shared.state.lock();let job=&state.jobs[&id];
            (job.created.elapsed().as_secs_f64()*1000.0,job.last_selected.map_or(0.0,|at|at.elapsed().as_secs_f64()*1000.0))};
        eprintln!("[detail.mm.allocation.start] request={} job={} operation={} begin_mono={:.9} age_at_start_ms={age:.3} selected_ago_ms={selected:.3}",
            work.scope.request(),id,work.operation,crate::util::monotonic_ns() as f64/1e9);
    }

    let attempt_timer=HistoryTimer::wall(work.scope.request(),work.operation,"mm.allocation.attempt");
    let prepare_timer=HistoryTimer::wall(work.scope.request(),work.operation,"mm.allocation.prepare");
    // The reservation guard quarantines uncertain backing on unwind. Keep the
    // scheduler worker alive and retain its byte budget too; panic is no fence.
    let mut result=omni_native_runtime::task::catch_unwind(
        work.refs.prepare_allocation_group_from_resources(&work.scope,work.operation,work.plan.clone())
    ).await.unwrap_or_else(|_|Err(DataFlowError::Quarantined("private preparation unwound".into())));
    prepare_timer.finish(result.is_ok());
    if let Some(started)=started {
        eprintln!("[ttft.v2.kv.allocation.worker] operation={} branches={} prepare_ms={:.3} outcome={}",
            work.operation,work.plan.branches.len(),started.elapsed().as_secs_f64()*1000.0,
            if result.is_ok() {"prepared"} else if matches!(&result,Err(DataFlowError::Capacity(_)|DataFlowError::DeviceCapacity(_))) {"capacity"} else {"error"});
    }
    let mut reclaim_tickets=Vec::new();
    if matches!(&result,Err(DataFlowError::Capacity(_))) {
        let reclaim_started=trace.then(Instant::now);
        let mut needs:HashMap<crate::memory::Location,usize>=HashMap::new();
        for branch in &work.plan.branches {
            let reused=work.plan.reuse.as_ref().and_then(|r|r.branches.iter().find(|b|b.branch==branch.branch)).map_or(0,|b|b.indices.len());
            *needs.entry(branch.plan.target.location.clone()).or_default()+=branch.plan.cow_sources.len()+branch.plan.scratch_pages-reused;
        }
        if trace {
            for (location,needed) in &needs {
                if let Ok(usage)=shared.store.pool_usage(location) {
                    eprintln!("[ttft.v2.kv.allocation.capacity] request={} pool={} needed={} available={} capacity={}",
                        work.scope.request(),location.pool,needed,usage.available,usage.capacity);
                }
            }
        }
        // Read actual arena availability outside the scheduler lock. Tickets
        // invalidate this eligibility hint; they never authorize a reservation.
        let blocked:Vec<_>=needs.iter().filter_map(|(location,count)| {
            let ticket=shared.events.ticket(&location)?;
            let usage=shared.store.pool_usage(&location).ok()?;
            (usage.available<*count).then_some((location.clone(),ticket))
        }).collect();
        // Published, recomputable KV pages remain in the model pool after the
        // request drops its leases. With no tier route, background maintenance
        // never retires them. Reclaim only on actual admission failure, before
        // parking the demand request on a capacity ticket.
        // Capture after failed preparation has dropped temporary readers but
        // before scanning. A real holder released during/after the scan must
        // wake us; our own failed attempt must not create a retry spin.
        reclaim_tickets=blocked.iter().filter_map(|(location,_)|shared.events.reclaim_ticket(location)).collect();
        reclaim_tickets.extend(blocked.iter().map(|(_,ticket)|ticket.clone()));
        let reclaim_timer=HistoryTimer::wall(work.scope.request(),work.operation,"mm.allocation.reclaim");
        let reclaimed=reclaim_allocation_capacity_wave_observed(shared,id,&work.plan,&needs,&blocked,(work.scope.request(),work.operation)).await;
        reclaim_timer.with_counts(needs.len(),blocked.len(),usize::from(reclaimed.is_err())).finish(reclaimed.is_ok());
        if let Err(error)=reclaimed {result=Err(error);}
        if let Some(started)=reclaim_started {
            eprintln!("[ttft.v2.kv.allocation.reclaim] request={} blocked={} reclaim_ms={:.3}",
                work.scope.request(),blocked.len(),started.elapsed().as_secs_f64()*1000.0);
        }
        // One bounded in-worker retry avoids another scheduling round when
        // synchronous eviction has already made every target pool sufficient.
        // The atomic preparation still arbitrates any concurrent reservation.
        if matches!(&result,Err(DataFlowError::Capacity(_)|DataFlowError::DeviceCapacity(_)))
            && !blocked.is_empty() && needs.iter().all(|(location,count)|
            shared.store.pool_usage(location).is_ok_and(|usage|usage.available>=*count)) {
            let retry_started=trace.then(Instant::now);
            let retry_timer=HistoryTimer::wall(work.scope.request(),work.operation,"mm.allocation.retry");
            result=omni_native_runtime::task::catch_unwind(
                work.refs.prepare_allocation_group_from_resources(&work.scope,work.operation,work.plan.clone())
            ).await.unwrap_or_else(|_|Err(DataFlowError::Quarantined("private preparation retry unwound".into())));
            retry_timer.finish(result.is_ok());
            if let Some(started)=retry_started {eprintln!("[ttft.v2.kv.allocation.retry] request={} retry_ms={:.3} outcome={}",work.scope.request(),started.elapsed().as_secs_f64()*1000.0,
                if result.is_ok() {"prepared"} else if matches!(&result,Err(DataFlowError::Capacity(_)|DataFlowError::DeviceCapacity(_))) {"capacity"} else {"error"});}
        }
        if matches!(&result,Err(DataFlowError::Capacity(_)|DataFlowError::DeviceCapacity(_))) {
            let blocked_locations:Vec<_>=blocked.iter().map(|(location,_)|location.clone()).collect();
            let holds_blocked=work.refs.holds_allocation_capacity(&work.scope,&blocked_locations)
                || work.refs.holds_allocation_read_capacity(&work.scope,&blocked_locations)
                || work.plan.resources().is_some_and(|resources|resources.holds_capacity(&blocked_locations));
            let mut state=shared.state.lock();let current=state.jobs.get_mut(&id).unwrap();
            current.allocation_blocked=blocked;
            // Only an actual failed atomic admission turns immutable read pins into
            // a holder dependency. Fully satisfiable shared-prefix users stay FIFO.
            current.allocation_growth=holds_blocked;
            // Two blocked holders do not prove a deadlock: another owner or
            // publication may still release pages. Keep the original capacity
            // wait and cancellation fence instead of failing either request.
        }
    }
    // A zero wait still attempts atomic admission, but never parks on capacity.
    // Positive waits use the scheduler deadline; ordinary owners stay unchanged.
    if work.effective_wait().is_some_and(|wait|wait.is_zero())
        && matches!(&result,Err(DataFlowError::Capacity(_)|DataFlowError::DeviceCapacity(_))) {
        let phase=if work.scope.allocation_admitted() {"growth"} else {"initial admission"};
        result=Err(DataFlowError::Busy(format!("retained allocation {phase} has insufficient capacity; release this owner before retrying")));
    }
    let (event,outcome)=match result {
        Ok(batch)=>{
            shared.store.track_reclaim_targets(work.plan.branches.iter().map(|branch|&branch.plan.target));
            work.scope.mark_allocation_admitted();
            // This reducer commit is the installed prefix + write reservation, not
            // publication of model content. The wire receipt exposes no address.
            let allowed=shared.state.lock().jobs.get_mut(&id).unwrap().admit_publication();
            let mut branches=work.plan.summaries();
            if let Ok(actual)=batch.branches() {
                let aligned = batch.is_aligned();
                let mut first_assignment: Option<crate::global_param::allocation_plan::PageSlotAssignment> = None;
                let same_order = actual.len() == branches.len()
                    && actual.iter().zip(&branches).all(|((b, _), s)| *b == s.branch);
                for (idx, summary) in branches.iter_mut().enumerate() {
                    let allocation = if same_order {
                        Some(&actual[idx].1)
                    } else {
                        actual.iter().find(|(branch, _)| *branch == summary.branch).map(|(_, a)| a)
                    };
                    summary.assignment = allocation.and_then(|allocation| {
                        if aligned {
                            if let Some(ref reference) = first_assignment {
                                if allocation.matches_aligned_assignment(reference) {
                                    return Some(reference.clone());
                                }
                            }
                        }
                        let computed = allocation.assignment().ok();
                        if aligned && first_assignment.is_none() {
                            first_assignment = computed.clone();
                        }
                        computed
                    });
                }
            }
            let outcome=allowed.then(||Outcome::Prepared {branches:branches.into()});
            drop(batch); // inventory/real consumers retain their own references
            if allowed {(Event::CommitConfirmed,outcome)} else {(Event::AbortConfirmed,None)}
        }
        Err(DataFlowError::Capacity(_))=>(Event::CapacityUnavailable,None),
        Err(DataFlowError::DeviceCapacity(ticket))=>{
            pending.waiting_for=Some(vec![ticket]);(Event::CapacityUnavailable,None)
        }
        Err(error)=>(if matches!(error,DataFlowError::Quarantined(_)) {Event::CompletionUnknown}
            else {Event::AbortConfirmed},Some(Outcome::from_error(error)))};
    if event==Event::CapacityUnavailable && !reclaim_tickets.is_empty() {
        let tickets=pending.waiting_for.get_or_insert_with(Vec::new);tickets.extend(reclaim_tickets);
        CapacityTicket::coalesce(tickets);
        if let Some(deadline) = shared.store.earliest_handoff_protection_deadline() {
            let now = Instant::now();
            let wake_at = deadline
                .max(now + Duration::from_millis(20))
                .min(now + Duration::from_millis(500));
            let mut retry = work.preload_retry.lock();
            *retry = Some(retry.map_or(wake_at, |existing| existing.min(wake_at)));
        }
    }
    if let Some(started)=started {
        eprintln!("[detail.mm.allocation.finish] request={} job={} operation={} end_mono={:.9} work_ms={:.3} event={event:?}",
            work.scope.request(),id,work.operation,crate::util::monotonic_ns() as f64/1e9,started.elapsed().as_secs_f64()*1000.0);
    }
    attempt_timer.finish(event==Event::CommitConfirmed);
    if crate::diagnostics::enabled() {
        let label=match event {
            Event::CommitConfirmed=>"mm.allocation.outcome.commit",
            Event::CapacityUnavailable=>"mm.allocation.outcome.capacity",
            Event::AbortConfirmed=>"mm.allocation.outcome.abort",
            Event::CompletionUnknown=>"mm.allocation.outcome.unknown",
            _=>"mm.allocation.outcome.other"};
        // Cardinality/identity only, never a latency or completion authority.
        crate::diagnostics::observe(label,work.scope.request(),work.operation,Duration::ZERO,event==Event::CommitConfirmed);
    }
    vec![(id,pending,event,outcome)]
}

pub(super) use super::reclaim_wave::{
    reclaim_allocation_capacity_wave_observed, reclaim_capacity, reclaim_preload_capacity,
    reclaim_transfer_capacity};
#[cfg(test)]
use super::reclaim_wave::{
    allocation_reclaim_targets, allocation_reclaim_wave, reclaim_allocation_capacity,
    reclaim_allocation_capacity_wave, reclaim_capacity_group};



#[cfg(test)]
fn complete(shared:&Shared,finished:Finished,revision:Option<Vec<CapacityTicket>>) {
    let _=complete_with_handoff(shared,finished,revision,WorkerClass::All,false);
}
fn complete_with_handoff(shared:&Shared,finished:Finished,revision:Option<Vec<CapacityTicket>>,class:WorkerClass,allow_handoff:bool)->Option<Vec<(u64,Pending)>> {
    let timer=HistoryTimer::sync(0,0,"mm.complete");
    let handoff=shared.events.batch_notifications(|| complete_wave(shared,finished,revision,class,allow_handoff));
    timer.finish(true);
    handoff
}
fn complete_wave(shared:&Shared,finished:Finished,revision:Option<Vec<CapacityTicket>>,class:WorkerClass,allow_handoff:bool)->Option<Vec<(u64,Pending)>> {
        let diagnostic_producers=if crate::util::ttft_diagnostics_enabled() {
            finished.iter().filter_map(|(id,pending,event,_)| {
                if *event!=Event::CommitConfirmed {return None;}
                match &pending.plan {WorkPlan::Producer(work)=>Some((*id,work.scope.request())),_=>None}
            }).collect::<Vec<_>>()
        } else {Vec::new()};
        let mut notifications=Vec::new();
        let mut diagnostic_commits=Vec::new();
        let mut groups=Vec::new();
        let mut handoff_protections: Vec<(Option<(OwnerToken, u64)>, Option<crate::memory::Location>, Vec<PageIdentity>, usize)> = Vec::new();
        let mut wake_tier_maintenance = false;
        // Arm baseline PD handoff protection BEFORE acquiring `shared.state` and
        // calling `job.finish()` (which wakes client receipt waiters immediately),
        // eliminating the race window where a newly published Prefill replica drops
        // its producer lease before `protect_handoff_pages` runs.
        let rows_source_location = |rows: &crate::global_param::request_refs::StagedRankPages| -> Option<crate::memory::Location> {
            rows.rows
                .first()
                .map(|(_, key, _)| &key.location)
                .or_else(|| rows.allocated_members.first().map(|(_, key)| &key.location))
                .cloned()
        };
        let rows_has_peer_handoff = |rows: &crate::global_param::request_refs::StagedRankPages| -> bool {
            rows_source_location(rows)
                .as_ref()
                .is_some_and(|location| shared.store.has_peer_handoff_pool(location))
        };
        let peer_sessions = shared
            .peer_sessions
            .get()
            .and_then(std::sync::Weak::upgrade);
        let explicit_routing = peer_sessions
            .as_ref()
            .is_some_and(|registry| registry.has_explicit_subscriber_routing());
        fn rows_param_rev(rows: &crate::global_param::request_refs::StagedRankPages) -> Option<(&str, &str)> {
            rows.rows
                .first()
                .map(|(page, _, _)| (page.parameter.as_ref(), page.revision.as_ref()))
                .or_else(|| {
                    rows.read_prefix_pages
                        .first()
                        .map(|page| (page.parameter.as_ref(), page.revision.as_ref()))
                })
        }
        let declared_peer_handoff_roles = |owner_req: Option<(OwnerToken, u64)>, session_id: Option<&str>, param_rev: Option<(&str, &str)>| -> Vec<String> {
            match (peer_sessions.as_ref(), owner_req, session_id, param_rev) {
                (Some(registry), Some((owner, request)), Some(session), Some((param, rev))) => {
                    registry.foreground_handoff_roles_for_request(owner, request, session, param, rev)
                }
                (Some(registry), None, Some(session), Some((param, rev))) => {
                    registry.foreground_handoff_roles(session, param, rev)
                }
                _ => Vec::new(),
            }
        };
        let rows_needs_eager_handoff = |rows: &crate::global_param::request_refs::StagedRankPages| -> bool {
            if explicit_routing {
                !declared_peer_handoff_roles(
                    Some((rows.scope.owner(), rows.scope.request())),
                    rows.scope.session_id(),
                    rows_param_rev(rows),
                ).is_empty()
            } else {
                rows_has_peer_handoff(rows)
                    || (rows.scope.session_id().is_some() && shared.store.has_shared_metadata())
            }
        };
        let collect_handoff_pages = |rows: &crate::global_param::request_refs::StagedRankPages, out: &mut Vec<PageIdentity>| {
            out.extend(rows.rows.iter().map(|r| r.0.clone()));
            out.extend(rows.read_prefix_pages.iter().cloned());
        };
        let mut pre_protected_jobs: HashSet<u64> = HashSet::new();
        for (job_id, _, event, outcome) in &finished {
            if *event != Event::CommitConfirmed {
                continue;
            }
            match outcome {
                Some(Outcome::NativeProduced(rows))
                    if rows.staging.is_none()
                        && rows_needs_eager_handoff(rows) =>
                {
                    let mut pages = Vec::with_capacity(rows.rows.len() + rows.read_prefix_pages.len());
                    collect_handoff_pages(rows, &mut pages);
                    pages.sort_unstable();
                    pages.dedup();
                    if !pages.is_empty() {
                        let source_loc = rows_source_location(rows);
                        let _ = shared.store.protect_handoff_pages_from_location(
                            Some((rows.scope.owner(), rows.scope.request())),
                            source_loc.as_ref(),
                            &pages,
                            1,
                        );
                        pre_protected_jobs.insert(*job_id);
                    }
                }
                Some(Outcome::NativeProducerGroup(group))
                    if group.producers.iter().all(|(_, rows)| rows.staging.is_none())
                        && group
                            .producers
                            .iter()
                            .any(|(_, rows)| rows_needs_eager_handoff(rows)) =>
                {
                    let mut pages = Vec::new();
                    for (_, rows) in &group.producers {
                        collect_handoff_pages(rows, &mut pages);
                    }
                    pages.sort_unstable();
                    pages.dedup();
                    if !pages.is_empty() {
                        let producer_owner = group
                            .producers
                            .first()
                            .map(|(_, rows)| (rows.scope.owner(), rows.scope.request()));
                        let source_loc = group.producers.iter().find_map(|(_, rows)| rows_source_location(rows));
                        let _ = shared.store.protect_handoff_pages_from_location(
                            producer_owner,
                            source_loc.as_ref(),
                            &pages,
                            1,
                        );
                        pre_protected_jobs.insert(*job_id);
                    }
                }
                _ => {}
            }
        }
        // One completion lock/notification per wave, with independent outcomes.
        let lock_started=crate::diagnostics::enabled().then(std::time::Instant::now);
        let mut state = shared.state.lock();
        let lock_acquired=crate::diagnostics::enabled().then(std::time::Instant::now);
        let mut retired = requests::Disposals::default(); let mut completed_pending = requests::Disposals::default();
        let mut committed_bindings:Vec<requests::Binding>=Vec::new();
        let mut notify_needed = false;
        let mut invalidate_idle = false;
        for (id, mut pending, event, outcome) in finished {
            if event == Event::CommitConfirmed {
                if let WorkPlan::Prefix(work) = &pending.plan {
                    let job = &state.jobs[&id];
                    if let Some(binding) = job.binding {
                        let pools = job.prepare_prefix_pools.clone();
                        let pages = job.prepare_prefix_pages;
                        let signature = job.prepare_prefix_signature;
                        let scope = Some(work.scope().clone());
                        if let Some(held) = state.multistage_prepares.get_mut(&binding) {
                            held.stage1_committed = true;
                            if !pools.is_empty() && pages > 0 {
                                held.scope = scope;
                                held.pools = pools;
                                held.pages = held.pages.max(pages);
                                held.signature = signature;
                            }
                        }
                    }
                }
                if let Some(batch) = &state.jobs[&id].publication_batch {
                    if let Some(group) = batch.job.get() { groups.push(*group); }
                } else if let Some(binding) = state.jobs[&id].binding {
                    let mailboxes = requests::preload_mailboxes(&state, binding);
                    let mut foreground_roles: Vec<String> = foreground_mailbox_roles(&mailboxes)
                        .into_iter()
                        .map(str::to_owned)
                        .collect();
                    let outcome_session_and_param: Option<(Option<(OwnerToken, u64)>, Option<&str>, Option<(&str, &str)>, bool)> = match &outcome {
                        Some(Outcome::NativeProduced(rows)) if rows.staging.is_none() => Some((
                            Some((rows.scope.owner(), rows.scope.request())),
                            rows.scope.session_id(),
                            rows_param_rev(rows),
                            rows_has_peer_handoff(rows),
                        )),
                        Some(Outcome::NativeProducerGroup(group))
                            if group.producers.iter().all(|(_, rows)| rows.staging.is_none()) =>
                        {
                            let first_rows = group.producers.first().map(|(_, rows)| rows);
                            let owner_req = first_rows.map(|rows| (rows.scope.owner(), rows.scope.request()));
                            let session = first_rows.and_then(|rows| rows.scope.session_id());
                            let param_rev = group.producers.iter().find_map(|(_, rows)| rows_param_rev(rows));
                            let peer_handoff = group.producers.iter().any(|(_, rows)| rows_has_peer_handoff(rows));
                            Some((owner_req, session, param_rev, peer_handoff))
                        }
                        _ => None,
                    };
                    if let Some((owner_req, session, param_rev, _)) = outcome_session_and_param {
                        for role in declared_peer_handoff_roles(owner_req, session, param_rev) {
                            if !foreground_roles.contains(&role) {
                                foreground_roles.push(role);
                            }
                        }
                    }
                    let had_fg_preload = requests::had_foreground_preload_subscription(&state, binding);
                    let legacy_fallback = !explicit_routing
                        && ((requests::request_has_session(&state, binding) && shared.store.has_shared_metadata())
                            || outcome_session_and_param.is_some_and(|(_, _, _, peer_handoff)| peer_handoff));
                    let reader_count = if !foreground_roles.is_empty() {
                        foreground_roles.len()
                    } else if had_fg_preload || legacy_fallback {
                        1
                    } else {
                        0
                    };
                    let needs_handoff_protection = reader_count > 0;
                    if needs_handoff_protection || !mailboxes.is_empty() {
                        let extra_readers = if pre_protected_jobs.contains(&id) {
                            reader_count.saturating_sub(1)
                        } else {
                            reader_count
                        };
                        let notice = match &outcome {
                            Some(Outcome::NativeProduced(rows))
                                if rows.staging.is_none()
                                    && (!rows.rows.is_empty() || !rows.read_prefix_pages.is_empty()) =>
                            {
                                if extra_readers > 0 {
                                    let mut pages = Vec::with_capacity(rows.rows.len() + rows.read_prefix_pages.len());
                                    collect_handoff_pages(rows, &mut pages);
                                    pages.sort_unstable();
                                    pages.dedup();
                                    handoff_protections.push((
                                        Some((rows.scope.owner(), rows.scope.request())),
                                        rows_source_location(rows),
                                        pages,
                                        extra_readers,
                                    ));
                                }
                                Some(preload_source::Notice::Produced(rows.clone()))
                            }
                            Some(Outcome::NativeProducerGroup(group)) if group.producers.iter().all(|(_, rows)| rows.staging.is_none()) => {
                                if extra_readers > 0 {
                                    let mut pages = Vec::new();
                                    for (_, rows) in &group.producers {
                                        collect_handoff_pages(rows, &mut pages);
                                    }
                                    pages.sort_unstable();
                                    pages.dedup();
                                    if !pages.is_empty() {
                                        let producer_owner = group.producers.first().map(|(_, rows)| (rows.scope.owner(), rows.scope.request()));
                                        let source_loc = group.producers.iter().find_map(|(_, rows)| rows_source_location(rows));
                                        handoff_protections.push((producer_owner, source_loc, pages, extra_readers));
                                    }
                                }
                                Some(preload_source::Notice::Batch(group.clone()))
                            }
                            Some(Outcome::PrefixMatched(count)) if *count > 0 => match &pending.plan {
                                WorkPlan::Prefix(work) if *count > work.early_preload_notified_count() => Some(preload_source::Notice::CompactPrefix(work.declaration(), *count)),
                                _ => None,
                            },
                            _ => None};
                        if !mailboxes.is_empty() {
                            if let Some(notice) = notice { notifications.push((mailboxes, notice)); }
                        }
                    }
                }
            }
            let job=state.jobs.get_mut(&id).unwrap();
            job.capacity_pressure.clear();
            job.capacity_busy_at=None;
            let waiting_capacity = matches!(event, Event::CapacityUnavailable)
                && !pending.plan.background()
                && !(pending.plan.owns_producer() && !pending.plan.native_ready());
            if waiting_capacity {
                job.capacity_busy_at=Some(std::time::Instant::now());
                job.capacity_pressure.extend(pending.waiting_for.as_ref().or(revision.as_ref()).into_iter().flatten().filter_map(|t|t.location().cloned()));
                if matches!(&pending.plan,WorkPlan::Allocation(_)) {
                    job.capacity_pressure.extend(job.allocation_blocked.iter().map(|(location,_)|location.clone()));
                }
                if matches!(&pending.plan,WorkPlan::Prefix(_)) {
                    job.capacity_pressure.extend(job.prepare_prefix_pools.iter().cloned());
                }
                job.capacity_pressure.sort();job.capacity_pressure.dedup();
                if !job.capacity_pressure.is_empty() {
                    wake_tier_maintenance = true;
                }
            }
            state.end_execution(id);
            let admission=state.jobs.get_mut(&id).unwrap().admission.take();
            if event == Event::CapacityUnavailable {
                let changed_cost=if let WorkPlan::NativeOperation(_)=&pending.plan {
                    // Resolved placeholders clear tickets; physical allocation
                    // release retries retain their original borrow-change ticket.
                    pending.waiting_for.is_none()
                } else if let WorkPlan::Prefix(work)=&pending.plan {
                    let next=work.admitted_bytes.load(Ordering::Acquire);
                    let changed=next!=pending.bytes;pending.bytes=next;changed
                } else if let WorkPlan::Preload(work)=&pending.plan {
                    let next=work.admitted_bytes.load(Ordering::Acquire);
                    let changed=next!=pending.bytes;pending.bytes=next;changed
                } else {false};
                if let Some(page)=pending.plan.page() {state.pages.remove(page);}
                let interrupted=state.jobs[&id].binding.is_some_and(|binding|
                    requests::capacity_waits_closed(&state,binding));
                let stopping = state.stopping;
                let job = state.jobs.get_mut(&id).unwrap();
                if stopping || interrupted { job.cancel(); }
                job.defer();
                if !job.cancelled() || pending.plan.owns_producer() {
                    let native=pending.plan.owns_producer() && !pending.plan.native_ready();
                    let had_retry = pending.plan.retry_at().is_some();
                    // Preserve explicit capacity tickets when a work item released
                    // its active byte admission (`pending.bytes == 0`) while parking
                    // on pool-slot exhaustion, so TierMaintenance sees exact demand.
                    let preserve_explicit_tickets = pending.waiting_for.is_some()
                        && pending.bytes == 0;
                    if native || (changed_cost && !preserve_explicit_tickets) {
                        pending.waiting_for = None;
                    } else if pending.waiting_for.is_none() {
                        pending.waiting_for = revision.clone();
                    }
                    let still_gated = pending.waiting_for.as_ref().is_some_and(|t| t.iter().all(CapacityTicket::unchanged));
                    let cleared_running_head = !job.allocation_pools.is_empty() || pending.plan.page().is_some();
                    if native {job.admission=admission;} else {drop(admission);}
                    job.pending = Some(pending);
                    if native {
                        state.park_native(id);
                        if let Some(fence)=state.jobs[&id].pending.as_ref().and_then(|p|p.plan.native_events()) {shared.native_ready.register(id,&fence);}
                    } else if changed_cost || job.cancelled() || cleared_running_head || !still_gated || had_retry {
                        notify_needed = true;
                    } else {
                        invalidate_idle = true;
                    }
                    state.queue.insert(id);
                    continue; // retain admission/target ownership, not slots or IO pins
                }
            } else {
                state.jobs.get_mut(&id).unwrap().finish(event, outcome);
                if event==Event::CommitConfirmed {
                    if let Some(binding)=state.jobs[&id].binding {
                        if !committed_bindings.iter().any(|b|b.owner==binding.owner && b.request==binding.request) {
                            committed_bindings.push(binding);
                        }
                    }
                }
                if event==Event::CommitConfirmed && crate::diagnostics::enabled() {
                    if let Some(point)=requests::diagnostic_point(&state,id) {diagnostic_commits.push(point);}
                }
                state.clear_native(id);
                requests::note_publication_failure(&mut state,id);
            }
            if matches!(&pending.plan,WorkPlan::Preload(_)) {
                // A cancelled or completed preload receiver frees the takeover
                // barrier immediately; clear bounded preload_retry timers on
                // waiting demands so they do not sleep for the full 10ms window.
                let state=&mut *state;
                for queued in &state.queue.runnable {
                    if let Some(p)=state.jobs.get_mut(queued).and_then(|j|j.pending.as_mut()) {
                        match &p.plan {
                            WorkPlan::Allocation(work)=>{if work.preload_retry.lock().take().is_some() {p.waiting_for=None;}},
                            WorkPlan::Prefix(work)=>{if work.clear_preload_retry() {p.waiting_for=None;}},
                            _=>{}}
                    }
                }
            }
            let binding=state.jobs[&id].binding;
            completed_pending.hold(&mut state,binding);
            if event == Event::CompletionUnknown {
                if let Some(admission)=admission {admission.quarantine();}
                if let Some(page)=pending.plan.page() {
                    let waiters:Vec<_>=state.queue.iter().copied().filter(|waiter|state.jobs[waiter].pending.as_ref().is_some_and(|p|p.plan.page()==Some(page))).collect();
                    for waiter in waiters {
                        let cause=state.jobs[&id].status();
                        let job=state.jobs.get_mut(&waiter).unwrap();job.reject_dependency(id,&cause);let binding=job.binding;
                        let waiting=job.pending.take().unwrap();state.queue.remove(&waiter);release_target(&mut state,&waiting.plan);
                        completed_pending.pending(&mut state,binding,waiting);
                        if let Some(binding)=binding {retired.extend(requests::reap_request(&mut state,binding));}
                    }
                }
            }
            else {
                // The IO outcome is fenced. Return its active-byte charge
                // before publishing retirement; completion-wave notifications
                // remain deferred until original objects drop outside the lock.
                drop(admission);
                if let Some(page)=pending.plan.page() {state.pages.remove(page);}
            }
            release_target(&mut state, &pending.plan);
            let binding=state.jobs[&id].binding;
            retired.extend(requests::reap_consumer(&mut state,id));
            if let Some(binding)=binding {retired.extend(requests::reap_request(&mut state,binding));}
if event==Event::CompletionUnknown && (pending.plan.page().is_some() || matches!(pending.plan,WorkPlan::NativeOperation(_)|WorkPlan::Computation(_)|WorkPlan::Cleanup(_)|WorkPlan::RemoteSource(_)|WorkPlan::Producer(_)|WorkPlan::Prefix(_)|WorkPlan::Preload(_)|WorkPlan::Tensor(_)|WorkPlan::Landing(_))) {
                state.jobs.get_mut(&id).unwrap().quarantined=Some(pending);
            } else {completed_pending.held_pending(pending);}
            notify_needed = true;
        }
        let wake_owner=state.stopping && state.active==0 && state.queue.is_empty();
        if invalidate_idle && !notify_needed {
            state.idle_scan = None;
            state.idle_scan_fast = None;
            shared.idle_rev_all.store(u64::MAX, Ordering::Release);
            shared.idle_rev_fast.store(u64::MAX, Ordering::Release);
        }
        let handoff=if allow_handoff && !state.stopping && groups.is_empty() && !committed_bindings.is_empty() {
            let now=Instant::now();
            let mut selected=None;
            'outer: for binding in &committed_bindings {
                if requests::capacity_waits_closed(&state,*binding) {continue;}
                let candidate_ids=requests::request_queued_jobs(&state,*binding);
                for next_id in candidate_ids {
                    let Some(job)=state.jobs.get(&next_id) else {continue;};
                    if job.cancelled() || !job.allocation_pools.is_empty() || job.deadline.is_some_and(|d|d<=now) {continue;}
                    let Some(pending)=job.pending.as_ref() else {continue;};
                    if pending.bytes!=0 || !pending.frontier.is_empty() || pending.waiting_for.is_some()
                        || pending.plan.page().is_some()
                        || !pending.plan.native_ready() || pending.plan.retry_at().is_some()
                        || !class.accepts(&pending.plan) {continue;}
                    let eligible_plan=matches!(&pending.plan,WorkPlan::PrepareAllocation(_))
                        || matches!(&pending.plan,WorkPlan::NativeOperation(work) if work.operation.priority()==native_operation::NativeOperationPriority::ResourceAdmission && !pending.plan.owns_producer());
                    if !eligible_plan || pending.after.is_empty() {continue;}
                    if !pending.after.iter().all(|prior|state.jobs.get(prior).is_some_and(|j|j.progress()==Progress::Committed)) {continue;}
                    requests::preparation_batch::retain_borrows(&mut state,next_id);
                    let budget=state.bytes.clone();
                    let Some(charge)=budget.reserve(0,shared.limits.max_active_bytes) else {continue;};
                    let job=state.jobs.get_mut(&next_id).unwrap();
                    job.admission=Some(charge);
                    job.launch();
                    let mut pending=job.pending.take().unwrap();
                    pending.after.clear();
                    pending.waiting_for=None;
                    state.begin_execution(next_id);
                    state.queue.remove(&next_id);
                    state.clear_native(next_id);
                    selected=Some(vec![(next_id,pending)]);
                    break 'outer;
                }
            }
            selected
        } else {None};
        drop(state);
        if let (Some(start),Some(acquired))=(lock_started,lock_acquired) {
            crate::diagnostics::observe("mm.complete.lock",0,0,acquired.duration_since(start),true);
        }
        for (producer_owner, source_loc, pages, reader_count) in handoff_protections {
            let _ = shared.store.protect_handoff_pages_from_location(
                producer_owner,
                source_loc.as_ref(),
                &pages,
                reader_count,
            );
        }
        for point in diagnostic_commits {point.record("mm.operation.committed",true);}
        for (mailboxes, notice) in notifications {
            for mailbox in mailboxes.iter().filter(|mailbox| mailbox.is_downstream()) {
                mailbox.push(notice.clone());
            }
            for mailbox in mailboxes.iter().filter(|mailbox| !mailbox.is_downstream()) {
                mailbox.push(notice.clone());
            }
        }
        retired.dispose(shared);completed_pending.dispose(shared);
        for (id,request) in diagnostic_producers {
            eprintln!("[ttft.v2.producer.completed] request={request} job={id} end_mono={}",crate::util::monotonic_ns());
        }
        // Groups cannot contain groups, so this continuation has depth one.
        // Take under the original scheduler lock, then validate/collect proofs
        // outside it and use the same completion/notice/owner-fence path.
        if !groups.is_empty() {
            let ready=producer_group::take_ready(shared,&groups);
            if !ready.is_empty() {let _=complete_wave(shared,producer_group::run(shared,ready),None,WorkerClass::All,false);}
        }
        // When every finished job simply re-parked on unchanged capacity tickets
        // (still waiting on a pool free or retry timer), avoid advancing the
        // global revision and waking idle workers into a useless lock convoy.
        if notify_needed || wake_owner || invalidate_idle {
            shared.events.notify();
        }
        if wake_tier_maintenance {
            shared.events.allocated();
        }
        if wake_owner {
            #[cfg(test)] shared.owner_drain_stats.completion_signals.fetch_add(1,Ordering::Relaxed);
            shared.owner_ready.notify_one();
        }
        handoff
}

#[cfg(test)]
mod reclaim_tests {
    use super::*;
    use crate::{global_param::{allocation_plan::AllocationPlan,local_transport::LocalTransport,
        metadata::{ReplicaMetadata,Publication}},
        memory::{Location,StorageMedium},transport::Transport};
    use std::sync::atomic::{AtomicBool,AtomicUsize,Ordering};

    struct GatedCow {
        local:Arc<LocalTransport>,started:AtomicUsize,open:AtomicBool,
        gate:omni_native_runtime::io::Notify}
    impl Transport for GatedCow {
        fn capacity_events(&self)->Option<Arc<crate::memory::CapacityEvents>> {self.local.capacity_events()}
        fn pool_usage(&self,location:&Location)->Result<crate::memory::PoolUsage> {self.local.pool_usage(location)}
        fn allocate_replica(&self,location:&Location,bytes:usize)->Result<Allocation> {self.local.allocate_replica(location,bytes)}
        fn allocate_replicas(&self,location:&Location,bytes:usize,count:usize)->Result<Vec<Allocation>> {self.local.allocate_replicas(location,bytes,count)}
        fn allocate_group(&self,requests:&[(Location,usize,usize)])->Result<Vec<Vec<Allocation>>> {self.local.allocate_group(requests)}
        fn allocate_requests(&self,location:&Location,bytes:usize,counts:&[usize])->Result<Vec<Result<Vec<Allocation>>>> {
            self.local.allocate_requests(location,bytes,counts)
        }
        fn free_group(&self,allocations:&[Allocation])->Result<()> {self.local.free_group(allocations)}
        fn free_replica(&self,allocation:&Allocation)->Result<()> {self.local.free_replica(allocation)}
        fn free_replicas(&self,allocations:&[Allocation])->Result<()> {self.local.free_replicas(allocations)}
        fn read_replica(&self,allocation:&Allocation)->Result<Vec<u8>> {self.local.read_replica(allocation)}
        fn try_read_replica(&self,allocation:&Allocation)->Result<Option<Vec<u8>>> {self.local.try_read_replica(allocation)}
        fn write_replica(&self,allocation:&Allocation,bytes:&[u8])->crate::memory::Completion {self.local.write_replica(allocation,bytes)}
        fn write_replicas_async(self:Arc<Self>,writes:Vec<(Allocation,Vec<u8>)>)->std::pin::Pin<Box<dyn std::future::Future<Output=crate::memory::Completion>+Send>> {
            self.local.clone().write_replicas_async(writes)
        }
        fn copy_replicas_async(self:Arc<Self>,copies:Vec<(Allocation,Allocation)>)->std::pin::Pin<Box<dyn std::future::Future<Output=crate::memory::Completion>+Send>> {
            Box::pin(async move {
                let mut ready=std::pin::pin!(self.gate.notified());ready.as_mut().enable();
                self.started.fetch_add(1,Ordering::AcqRel);
                if !self.open.load(Ordering::Acquire) {ready.await;}
                self.local.clone().copy_replicas_async(copies).await
            })
        }
    }

    #[test]
    fn ample_capacity_allows_eight_original_allocations_with_real_cow_fences() {omni_native_runtime::task::block_on(async {
        use crate::global_param::request_refs::GlobalRequestRefs;
        let backend=Arc::new(GatedCow {local:Arc::new(LocalTransport::default()),started:AtomicUsize::new(0),
            open:AtomicBool::new(false),gate:omni_native_runtime::io::Notify::new()});
        let key=|pool:&str|ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,
            pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        for pool in ["source","target"] {backend.local.register_location(key(pool).location,32,8).unwrap();}
        let store=Arc::new(ReplicaStore::new(backend.clone()));
        let page=PageIdentity {parameter:"resource".into(),revision:"r".into(),schema:"s".into(),component:"field".into(),page_id:1};
        drop(store.initialize(&page,&key("source"),&[7;8]).await.unwrap());
        let scheduler=PhysicalTransfers::new(1,store.clone(),TransferLimits {workers:8,capacity:32,
            reserved_demand:8,max_records:128,max_active_bytes:8192,aging_ms:100}).unwrap();
        let refs=Arc::new(GlobalRequestRefs::new(1,128,store).unwrap());let owner=scheduler.open_owner().unwrap();
        scheduler.bind_global_references(owner,refs.clone()).unwrap();
        for request in 1..=8 {
            scheduler.submit_allocation_groups(owner,request,vec![(1,AllocationPlan {target:key("target"),page_bytes:8,
                read_pages:vec![].into(),cow_sources:vec![(page.clone(),key("source"))],scratch_pages:0, cow_copy_bytes: Vec::new()}.into())],refs.clone()).unwrap();
        }
        let observing=backend.clone();
        let overlap=omni_native_runtime::io::observe(async move {
            while observing.started.load(Ordering::Acquire)<8 {
                omni_native_runtime::io::sleep(Duration::from_millis(1)).await.unwrap();
            }
        },Some(Duration::from_secs(3))).await.unwrap();
        let started=backend.started.load(Ordering::Acquire);
        // Always release real IO, even when the overlap assertion will fail.
        backend.open.store(true,Ordering::Release);backend.gate.notify_waiters();
        let mut statuses=Vec::new();let mut physical_valid=true;
        for request in 1..=8 {
            let reports=scheduler.wait_request_selected(owner,request,&[1]).await.unwrap();
            if matches!(reports[0].status,TransferStatus::Prepared {..}|TransferStatus::PreparedGroup {..}) {
                let scope=scheduler.request_scopes(&[(owner,request)]).unwrap().remove(0);
                let prepared=refs.borrow_allocation_group(&scope,1).unwrap();
                for (_,part) in prepared.branches().unwrap() {
                    for allocation in part.allocations().unwrap() {
                        physical_valid &= backend.local.read_replica(allocation).unwrap()==[7;8];
                    }
                }
                drop(prepared);scheduler.release_prepared_allocation(owner,request,1,&refs).unwrap();
            }
            statuses.push(reports[0].status.clone());
            scheduler.release_request(owner,request).unwrap();
        }
        scheduler.close_owner(owner).unwrap();scheduler.shutdown().await.unwrap();
        assert!(overlap.is_some(),"only {started} original allocations reached their physical COW fence; statuses={statuses:?}");
        assert!(statuses.iter().all(|status|matches!(status,TransferStatus::Prepared {..}|TransferStatus::PreparedGroup {..})),
            "started={started}; statuses={statuses:?}");
        assert!(physical_valid,"real COW bytes differed after physical completion; statuses={statuses:?}");
        assert_eq!(backend.local.pool_usage(&key("target").location).unwrap().available,32);
        assert_eq!(refs.private_reserved_pages(),0);
    })}

    struct Metadata {withdrawals:AtomicUsize,protect:AtomicBool}
    #[async_trait::async_trait]
impl ReplicaMetadata for Metadata {
        async fn publish(&self,_:&PageIdentity,_:&ReplicaKey,_:&Allocation)->Result<()> {Ok(())}
        async fn publish_batch(&self,_:&[(PageIdentity,ReplicaKey,Allocation)])->Result<()> {Ok(())}
        async fn publish_requests(&self,requests:&[Publication])->Result<Vec<Result<()>>> {Ok(requests.iter().map(|_|Ok(())).collect())}
        async fn withdraw(&self,page:&PageIdentity,_:&ReplicaKey,_:&Allocation)->Result<()> {
            self.withdrawals.fetch_add(1,Ordering::Relaxed);
            if page.page_id==1 && self.protect.load(Ordering::Relaxed) {Err(DataFlowError::Busy("active remote reader".into()))} else {Ok(())}
        }
    }
    #[test]
    fn reduced_ceiling_before_capacity_snapshot_rejects_without_eviction() {omni_native_runtime::task::block_on(async {
        use crate::global_param::allocation_group::{AllocationGroup,AllocationBranch};
        let backend=Arc::new(LocalTransport::default());
        let key=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,
            pool:"host".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        backend.register_location(key.location.clone(),4,8).unwrap();
        let metadata=Arc::new(Metadata {withdrawals:AtomicUsize::new(0),protect:AtomicBool::new(false)});
        let store=Arc::new(ReplicaStore::with_metadata(backend.clone(),Some(metadata.clone())));
        let scheduler=PhysicalTransfers::new(1,store.clone(),TransferLimits {workers:1,capacity:8,
            reserved_demand:1,max_records:64,max_active_bytes:1024,aging_ms:100}).unwrap();
        let plan=AllocationGroup {persistent_workspace:false,reuse:None,aligned:false,
            branches:vec![AllocationBranch {branch:0,plan:AllocationPlan {target:key.clone(),page_bytes:8,
                read_pages:vec![].into(),cow_sources:vec![],scratch_pages:3, cow_copy_bytes: Vec::new()}}]};let cached=PageIdentity {parameter:"parameter".into(),revision:"r".into(),schema:"s".into(),component:"data".into(),page_id:1};
        drop(store.initialize(&cached,&key,&[7;8]).await.unwrap());
        let events=store.capacity_events().unwrap();
        plan.check_footprint(&events).unwrap();
        let occupied=backend.allocate_replicas(&key.location,8,2).unwrap();
        assert!(backend.allocate_replicas(&key.location,8,3).is_err());
        // The ceiling changes after the initial check but BEFORE capturing
        // the parking ticket. No later free/notification is required to occur.
        let charge=events.charge_persistent(&[(key.location.clone(),8,2)]).unwrap();
        let blocked=vec![(key.location.clone(),events.ticket(&key.location).unwrap())];
        let result=reclaim_allocation_capacity(&scheduler.shared,&plan,
            &HashMap::from([(key.location.clone(),3)]),&blocked).await;
        let unchanged=blocked[0].1.unchanged();
        drop(charge);backend.free_replicas(&occupied).unwrap();scheduler.shutdown().await.unwrap();
        assert!(unchanged,"there was no later capacity change to wake this ticket");
        assert!(matches!(result,Err(DataFlowError::Exhausted(_))),"{result:?}");
        assert_eq!(metadata.withdrawals.load(Ordering::Relaxed),0);
        assert_eq!(store.acquire(&cached,&key).unwrap().read().unwrap(),vec![7;8]);
    })}

    #[test]
    fn allocation_pressure_preserves_active_reader_and_independent_withdrawal_results() { omni_native_runtime::task::block_on(async {
        let backend=Arc::new(LocalTransport::default());
        let key=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,
            pool:"host".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        backend.register_location(key.location.clone(),4,8).unwrap();
        let metadata=Arc::new(Metadata {withdrawals:AtomicUsize::new(0),protect:AtomicBool::new(true)});
        let store=Arc::new(ReplicaStore::with_metadata(backend.clone(),Some(metadata.clone())));let page=|id|PageIdentity {parameter:"parameter".into(),revision:"r".into(),schema:"s".into(),component:"data".into(),page_id:id};
        for id in 1..=4 {drop(store.initialize(&page(id),&key,&[1;8]).await.unwrap());}
        let scheduler=PhysicalTransfers::new(1,store.clone(),TransferLimits {workers:1,capacity:8,reserved_demand:1,
            max_records:64,max_active_bytes:1024,aging_ms:100}).unwrap();
        let group=AllocationPlan {target:key.clone(),page_bytes:8,read_pages:vec![].into(),cow_sources:vec![],scratch_pages:4, cow_copy_bytes: Vec::new()}.into();
        let blocked=vec![(key.location.clone(),scheduler.shared.events.ticket(&key.location).unwrap())];
        let needs=HashMap::from([(key.location.clone(),4)]);
        reclaim_allocation_capacity(&scheduler.shared,&group,&needs,&blocked).await.unwrap();
        assert_eq!(metadata.withdrawals.load(Ordering::Relaxed),4);
        assert_eq!(backend.pool_usage(&key.location).unwrap().available,3);
        assert_eq!(backend.read_replica(store.acquire(&page(1),&key).unwrap().allocation()).unwrap(),vec![1;8]);
        metadata.protect.store(false,Ordering::Relaxed);
        reclaim_allocation_capacity(&scheduler.shared,&group,&needs,&blocked).await.unwrap();
        assert_eq!(backend.pool_usage(&key.location).unwrap().available,4);
    }) }
    #[test]
    fn allocation_preserves_unbacked_content_until_cold_tier_is_full() {omni_native_runtime::task::block_on(async {
        use crate::global_param::transfers::{TierMaintenance,TierPolicy};
        let backend=Arc::new(LocalTransport::default());let directory=tempfile::tempdir().unwrap();
        let hot=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,
            pool:"hot".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let cold=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,
            pool:"cold".into(),storage:StorageMedium::File {volume:"disk".into()}}};
        backend.register_location(hot.location.clone(),1,8).unwrap();
        backend.register_temporary_file_location(cold.location.clone(),directory.path(),1,8,crate::memory::FileDurability::SyncData).unwrap();
        let store=Arc::new(ReplicaStore::new(backend.clone()));
        let page=|id|PageIdentity {parameter:"parameter".into(),revision:"r".into(),schema:"s".into(),component:"data".into(),page_id:id};
        drop(store.initialize(&page(1),&hot,&[7;8]).await.unwrap());
        let scheduler=PhysicalTransfers::new(1,store.clone(),TransferLimits {workers:1,capacity:8,reserved_demand:1,
            max_records:64,max_active_bytes:1024,aging_ms:100}).unwrap();
        let tiers=Arc::new(TierMaintenance::new(vec![TierPolicy {watermark_enabled:true,source:hot.clone(),target:cold.clone(),
            high_percent:75,low_percent:25,batch_pages:1}]).unwrap());
        scheduler.bind_tier_maintenance(&tiers);
        let targets=vec![(hot.clone(),1,1)];
        reclaim_capacity(&scheduler.shared,&targets,&HashSet::new(),false).await.unwrap();
        assert_eq!(store.pool_usage(&hot.location).unwrap().available,0,"unbacked content must wait for offload");
        assert_eq!(store.acquire(&page(1),&hot).unwrap().read().unwrap(),vec![7;8]);
        drop(store.copy(&page(1),&hot,&cold).await.unwrap());
        reclaim_capacity(&scheduler.shared,&targets,&HashSet::new(),false).await.unwrap();
        assert_eq!(store.pool_usage(&hot.location).unwrap().available,1);
        assert_eq!(store.acquire(&page(1),&cold).unwrap().read().unwrap(),vec![7;8]);
        drop(store.initialize(&page(2),&hot,&[9;8]).await.unwrap());
        reclaim_capacity(&scheduler.shared,&targets,&HashSet::new(),false).await.unwrap();
        assert_eq!(store.pool_usage(&hot.location).unwrap().available,1,"full terminal tier allows ordinary optional-cache eviction");
        drop(store.initialize(&page(3),&hot,&[3;8]).await.unwrap());
        store.evict(&page(1),&cold).await.unwrap();
        let disabled=Arc::new(TierMaintenance::new(vec![TierPolicy {watermark_enabled:false,source:hot.clone(),target:cold,
            high_percent:75,low_percent:25,batch_pages:1}]).unwrap());
        scheduler.bind_tier_maintenance(&disabled);
        reclaim_capacity(&scheduler.shared,&targets,&HashSet::new(),false).await.unwrap();
        assert_eq!(store.pool_usage(&hot.location).unwrap().available,1,"disabled route does not park allocations");
    })}

    struct GatedMetadata {entered:std::sync::mpsc::Sender<(String,omni_native_runtime::promise::Resolver<()>)>}
    #[async_trait::async_trait]
    impl ReplicaMetadata for GatedMetadata {
        async fn publish(&self,_:&PageIdentity,_:&ReplicaKey,_:&Allocation)->Result<()> {Ok(())}
        async fn publish_batch(&self,_:&[(PageIdentity,ReplicaKey,Allocation)])->Result<()> {Ok(())}
        async fn publish_requests(&self,r:&[Publication])->Result<Vec<Result<()>>> {Ok(r.iter().map(|_|Ok(())).collect())}
        async fn withdraw(&self,_:&PageIdentity,key:&ReplicaKey,_:&Allocation)->Result<()> {
            let (ready,done)=omni_native_runtime::promise::promise();
            self.entered.send((key.location.pool.clone(),ready)).unwrap();
            done.await.ok_or_else(||DataFlowError::Busy("test gate closed".into()))
        }
    }
    #[test]
    fn independent_reclaim_groups_progress_concurrently_and_join_all_withdrawals() {
        let (entered,events)=std::sync::mpsc::channel();let (finished,done)=std::sync::mpsc::channel();
        omni_native_runtime::task::Task::spawn_background(async move {
            let backend=Arc::new(LocalTransport::default());
            let keys:Vec<_>=(0..2).map(|i|ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,
                pool:format!("host{i}"),storage:StorageMedium::Host {numa:None,pinned:false}}}).collect();
            for key in &keys {backend.register_location(key.location.clone(),1,8).unwrap();}
            let store=Arc::new(ReplicaStore::with_metadata(backend.clone(),Some(Arc::new(GatedMetadata {entered}))));for (i,key) in keys.iter().enumerate() {
                let page=PageIdentity {parameter:"parameter".into(),revision:"r".into(),schema:"s".into(),component:"data".into(),page_id:i as u64};
                drop(store.initialize(&page,key,&[1;8]).await.unwrap());
            }
            let scheduler=PhysicalTransfers::new(1,store,TransferLimits {workers:2,capacity:8,reserved_demand:1,
                max_records:64,max_active_bytes:1024,aging_ms:100}).unwrap();
            let group=crate::global_param::allocation_group::AllocationGroup {persistent_workspace:false,aligned:false,reuse:None,branches:keys.iter().enumerate().map(|(i,key)|
                crate::global_param::allocation_group::AllocationBranch {branch:i as u64,plan:AllocationPlan {target:key.clone(),page_bytes:8,read_pages:vec![].into(),cow_sources:vec![],scratch_pages:1, cow_copy_bytes: Vec::new()}}).collect()};
            let blocked=keys.iter().map(|k|(k.location.clone(),scheduler.shared.events.ticket(&k.location).unwrap())).collect::<Vec<_>>();
            let needs=keys.iter().map(|k|(k.location.clone(),1)).collect();
            reclaim_allocation_capacity(&scheduler.shared,&group,&needs,&blocked).await.unwrap();
            finished.send(keys.iter().map(|k|backend.pool_usage(&k.location).unwrap().available).collect::<Vec<_>>()).unwrap();
        });
        let timeout=Duration::from_secs(5);
        let first=events.recv_timeout(timeout).unwrap();let second=events.recv_timeout(timeout).unwrap();
        assert_ne!(first.0,second.0);assert!(done.try_recv().is_err());
        first.1.resolve(());assert!(done.recv_timeout(Duration::from_millis(20)).is_err(),"must retain the other physical owner");
        second.1.resolve(());assert_eq!(done.recv_timeout(timeout).unwrap(),vec![1,1]);
    }

    struct ReturningMetadata {backend:Arc<LocalTransport>,returned:Mutex<Option<Allocation>>,withdrawals:AtomicUsize}
    #[async_trait::async_trait]
    impl ReplicaMetadata for ReturningMetadata {
        async fn publish(&self,_:&PageIdentity,_:&ReplicaKey,_:&Allocation)->Result<()> {Ok(())}
        async fn publish_batch(&self,_:&[(PageIdentity,ReplicaKey,Allocation)])->Result<()> {Ok(())}
        async fn publish_requests(&self,r:&[Publication])->Result<Vec<Result<()>>> {Ok(r.iter().map(|_|Ok(())).collect())}
        async fn withdraw(&self,_:&PageIdentity,_:&ReplicaKey,_:&Allocation)->Result<()> {
            self.withdrawals.fetch_add(1,Ordering::Relaxed);
            // A different request physically returns its private reservation
            // during the first withdrawal. This is real pool capacity, not a
            // mocked usage count or permission to skip the current withdrawal.
            if let Some(allocation)=self.returned.lock().take() {self.backend.free_group(&[allocation])?;}
            Ok(())
        }
    }
    #[test]
    fn returned_capacity_during_reclaim_preserves_unneeded_cached_pages() {omni_native_runtime::task::block_on(async {
        let backend=Arc::new(LocalTransport::default());
        let key=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"host".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        backend.register_location(key.location.clone(),4,8).unwrap();
        let mut private=backend.allocate_replicas(&key.location,8,2).unwrap();
        let metadata=Arc::new(ReturningMetadata {backend:backend.clone(),returned:Mutex::new(private.pop()),withdrawals:AtomicUsize::new(0)});
        let store=Arc::new(ReplicaStore::with_metadata(backend.clone(),Some(metadata.clone())));let page=|id|PageIdentity {parameter:"parameter".into(),revision:"r".into(),schema:"s".into(),component:"data".into(),page_id:id};
        for id in 1..=2 {drop(store.initialize(&page(id),&key,&[1;8]).await.unwrap());}
        let scheduler=PhysicalTransfers::new(1,store.clone(),TransferLimits {workers:1,capacity:8,reserved_demand:1,max_records:64,max_active_bytes:1024,aging_ms:100}).unwrap();
        let group=AllocationPlan {target:key.clone(),page_bytes:8,read_pages:vec![].into(),cow_sources:vec![],scratch_pages:2, cow_copy_bytes: Vec::new()}.into();
        let blocked=vec![(key.location.clone(),scheduler.shared.events.ticket(&key.location).unwrap())];
        reclaim_allocation_capacity(&scheduler.shared,&group,&HashMap::from([(key.location.clone(),2)]),&blocked).await.unwrap();
        assert_eq!(metadata.withdrawals.load(Ordering::Relaxed),1,"do not evict a second cache page after another owner returned enough capacity");
        assert_eq!(backend.pool_usage(&key.location).unwrap().available,2);
        assert_eq!((1..=2).filter(|id|store.acquire(&page(*id),&key).is_ok()).count(),1);
        backend.free_group(&private).unwrap();
    })}

}

#[cfg(test)]
#[path="ready_selection_bench.rs"]
mod ready_selection_bench;

#[cfg(test)]
#[path="reclaim_wave_tests.rs"]
mod reclaim_wave_tests;

#[cfg(test)]
#[path="capacity_prefix_tests.rs"]
mod capacity_prefix_tests;

#[cfg(test)]
#[path="reclaim_pipeline_tests.rs"]
mod reclaim_pipeline_tests;

#[cfg(test)]
pub(super) fn donation_snapshot_for_test(state:&State,now:Instant,aging_ms:u64,maintenance:&[u64])->Option<PriorityTable> {
    priority_donations(state,now,aging_ms,maintenance)
}
#[cfg(test)]
pub(super) fn candidates_with_resolver_for_test(state:&State,now:Instant,aging_ms:u64,
    resolver:impl Fn(&State,Instant,u64,&[u64])->Option<PriorityTable>)->Vec<(u64,(u8,bool),Option<Instant>,bool)> {
    candidates_with_resolver::<true>(state,now,aging_ms,&state.maintenance_queue(),None,WorkerClass::All,resolver)
}
#[cfg(test)]
pub(super) fn take_with_resolver_for_test(shared:&Shared,
    resolver:impl Fn(&State,Instant,u64,&[u64])->Option<PriorityTable>)->std::result::Result<Vec<u64>,&'static str> {
    let observed=shared.events.observe();let capacity=sample_allocation_capacity(shared,observed);
    match take_sampled_with_resolver(shared,observed,capacity,CapacityPolicy::Prefix,WorkerClass::All,resolver).0 {
        Ok(Some(wave))=>Ok(wave.into_iter().map(|(id,_)|id).collect()),Ok(None)=>Ok(Vec::new()),
        Err(TakeWait::Recheck)=>Err("recheck"),Err(TakeWait::Capacity {..})=>Err("capacity")}
}
#[cfg(test)]
pub(super) fn take_with_capacity_for_bench(shared:&Shared,class:WorkerClass)->bool {
    take_with_capacity(shared,CapacityPolicy::Prefix,class).is_ok()
}
#[cfg(test)]
pub(super) fn take_ungated_for_bench(shared:&Shared,class:WorkerClass)->bool {
    let observed=shared.events.observe();
    if probe_idle_mirror(&shared.idle_rev_all,&shared.idle_deadline_all_ns,observed).is_some() {return false;}
    if class==WorkerClass::FastForeground && probe_idle_mirror(&shared.idle_rev_fast,&shared.idle_deadline_fast_ns,observed).is_some() {return false;}
    take_with_capacity_gated(shared,CapacityPolicy::Prefix,class,observed).0.is_ok()
}

#[cfg(test)]
mod prefix_admission_gate_tests {
    use super::*;
    use crate::{global_param::{local_transport::LocalTransport,metadata::redis::RedisMetadata,request_refs::GlobalRequestRefs},
        memory::{Location,StorageMedium}};
    fn scheduler_without_workers(store: Arc<ReplicaStore>, limits: TransferLimits) -> PhysicalTransfers {
        let events = store.capacity_events().unwrap();
        let bytes = ByteBudget::new(events.clone());
        let runnable_hint = Arc::new(AtomicUsize::new(0));
        let native_obligations_hint = Arc::new(AtomicUsize::new(0));
        let shared = Arc::new(Shared {
            tier_routes: Mutex::new(None),
            preload_receiver_capacity: std::sync::OnceLock::new(),
            peer_sessions: std::sync::OnceLock::new(),
            peer_page_lookup: std::sync::OnceLock::new(),
            owner_drain_stats: requests::OwnerDrainStats::default(),
            native_ready: native_ready::NativeReady::new(events.clone(), limits.max_records),
            events,
            store,
            limits,
            state: Mutex::new(State {
                next_owner: 1,
                owners: HashMap::new(),
                requests: 0,
                closing: VecDeque::new(),
                next: 1,
                jobs: HashMap::new(),
                queue: PendingQueue::with_hint(runnable_hint.clone()),
                active: 0,
                progress: None,
                executing_ids: BTreeSet::new(),
                bytes,
                background: 0,
                pages: HashSet::new(),
                targets: HashMap::new(),
                stopping: false,
                preload_sessions: HashMap::new(),
                preload_receivers: BTreeSet::new(),
                native_obligations: BTreeSet::new(),
                native_obligations_hint: Some(native_obligations_hint.clone()),
                idle_scan: None,
                idle_scan_fast: None,
                continuation_deferred: [false; 256],
                multistage_prepares: HashMap::with_hasher(ahash::RandomState::new()),
            }),
            idle_rev_all: AtomicU64::new(u64::MAX),
            idle_deadline_all_ns: AtomicU64::new(0),
            cached_capacity_hint: Mutex::new(None),
            idle_rev_fast: AtomicU64::new(u64::MAX),
            idle_deadline_fast_ns: AtomicU64::new(0),
            runnable_hint,
            native_obligations_hint,
            stopping_hint: AtomicBool::new(false),
            progress: Arc::new(TransferProgressMirror::default()),
            scanning_all: AtomicBool::new(false),
            scanning_fast: AtomicBool::new(false),
            scan_bounced_all: AtomicBool::new(false),
            scan_bounced_fast: AtomicBool::new(false),
            owner_ready: omni_native_runtime::io::Notify::new(),
        });
        PhysicalTransfers {
            epoch: 1,
            shared,
            tasks: omni_native_runtime::io::AsyncMutex::new(shutdown::TaskDrains::default()),
        }
    }
    #[test]
    fn prefix_admission_gate_defers_newcomers_when_prepare_budget_exceeded_or_allocation_blocked() {
        let backend=Arc::new(LocalTransport::default());
        let location=Location {endpoint:"local".into(),epoch:1,pool:"gpu0".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        backend.register_location(location.clone(),16,8).unwrap();
        let store=Arc::new(ReplicaStore::new(backend));
        let scheduler = scheduler_without_workers(
            store.clone(),
            TransferLimits {
                workers: 4,
                capacity: 64,
                reserved_demand: 4,
                max_records: 128,
                max_active_bytes: 1 << 20,
                aging_ms: 100,
            },
        );
        let refs=Arc::new(GlobalRequestRefs::new(1,1024,store.clone()).unwrap());
        let metadata=Arc::new(RedisMetadata::new_local("prefix-gate").unwrap());
        let owner=scheduler.open_owner().unwrap();
        let template=(PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"c0".into(),page_id:0},
            ReplicaKey {layout:"full".into(),location:location.clone()});
        // Submit two requests each requesting 6 pages on a 16-page pool (budget = cap/2 = 8):
        // First launches (6 <= 8), second (6 pages) must defer (6 + 6 = 12 > 8), and a
        // younger smaller third request (2 pages, 6 + 2 = 8) must NOT jump ahead of the
        // older waiting second request (FIFO head fairness prevents large-request starvation).
        scheduler.submit_prefix_match_compact(owner,1,1,vec![template.clone()],(1..=6).collect(),refs.clone(),metadata.clone(),None).unwrap();
        scheduler.submit_prefix_match_compact(owner,2,1,vec![template.clone()],(11..=16).collect(),refs.clone(),metadata.clone(),None).unwrap();
        scheduler.submit_prefix_match_compact(owner,3,1,vec![template],(21..=22).collect(),refs,metadata,None).unwrap();
        let first=take(&scheduler.shared).unwrap().unwrap();
        assert_eq!(first.len(),1);
        assert!(matches!(take(&scheduler.shared),Err(TakeWait::Capacity {..})),"waiting large prefix must block smaller younger prefix from jumping ahead");
        // Complete first -> older second launches first (FIFO), then third fits alongside (6 + 2 <= 8).
        let (id,pending)=first.into_iter().next().unwrap();
        assert!(scheduler.shared.state.lock().jobs.get_mut(&id).unwrap().admit_publication());
        complete(&scheduler.shared,vec![(id,pending,Event::CommitConfirmed,Some(Outcome::PrefixMatched(6)))],None);
        let second=take(&scheduler.shared).unwrap().unwrap();
        assert_eq!(second.len(),1);
        let (id2,pending2)=second.into_iter().next().unwrap();
        assert_eq!(scheduler.shared.state.lock().jobs[&id2].binding.map(|b|b.request),Some(2));
        let third=take(&scheduler.shared).unwrap().unwrap();
        assert_eq!(third.len(),1);
        let (id3,pending3)=third.into_iter().next().unwrap();
        assert_eq!(scheduler.shared.state.lock().jobs[&id3].binding.map(|b|b.request),Some(3));
        assert!(scheduler.shared.state.lock().jobs.get_mut(&id2).unwrap().admit_publication());
        complete(&scheduler.shared,vec![(id2,pending2,Event::CommitConfirmed,Some(Outcome::PrefixMatched(6)))],None);
        assert!(scheduler.shared.state.lock().jobs.get_mut(&id3).unwrap().admit_publication());
        complete(&scheduler.shared,vec![(id3,pending3,Event::CommitConfirmed,Some(Outcome::PrefixMatched(2)))],None);
        scheduler.close_owner(owner).unwrap();
    }

    #[test]
    fn prefix_admission_gate_allows_multistage_stage2_continuation_past_blocked_pool() {
        let backend = Arc::new(LocalTransport::default());
        let location = Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "gpu0".into(),
            storage: StorageMedium::Host { numa: None, pinned: false },
        };
        backend.register_location(location.clone(), 16, 8).unwrap();
        let store = Arc::new(ReplicaStore::new(backend));
        let scheduler = scheduler_without_workers(
            store.clone(),
            TransferLimits {
                workers: 4,
                capacity: 64,
                reserved_demand: 4,
                max_records: 128,
                max_active_bytes: 1 << 20,
                aging_ms: 100,
            },
        );
        let refs = Arc::new(GlobalRequestRefs::new(1, 1024, store.clone()).unwrap());
        let metadata = Arc::new(RedisMetadata::new_local("prefix-gate-ms").unwrap());
        let owner = scheduler.open_owner().unwrap();
        let template = (
            PageIdentity { parameter: "kv".into(), revision: "r".into(), schema: "s".into(), component: "c0".into(), page_id: 0 },
            ReplicaKey { layout: "full".into(), location: location.clone() },
        );
        let _ms_guard = scheduler.begin_multistage_prepare(owner, 1);
        scheduler.submit_prefix_match_compact(owner, 1, 1, vec![template.clone()], (1..=6).collect(), refs.clone(), metadata.clone(), None).unwrap();
        let stage1 = take(&scheduler.shared).unwrap().unwrap();
        let (id1, pending1) = stage1.into_iter().next().unwrap();
        assert!(scheduler.shared.state.lock().jobs.get_mut(&id1).unwrap().admit_publication());
        complete(&scheduler.shared, vec![(id1, pending1, Event::CommitConfirmed, Some(Outcome::PrefixMatched(6)))], None);
        scheduler.submit_prefix_match_compact(owner, 2, 1, vec![template.clone()], (11..=12).collect(), refs.clone(), metadata.clone(), None).unwrap();
        {
            let mut state = scheduler.shared.state.lock();
            let ticket = scheduler.shared.events.ticket(&location).unwrap();
            for job in state.jobs.values_mut() {
                if job.binding.map(|b| b.request) == Some(2) {
                    job.allocation_blocked = vec![(location.clone(), ticket.clone())];
                }
            }
        }
        scheduler.submit_prefix_match_compact(owner, 1, 2, vec![template.clone()], (1..=6).collect(), refs.clone(), metadata.clone(), None).unwrap();
        scheduler.submit_prefix_match_compact(owner, 3, 1, vec![template], (21..=22).collect(), refs, metadata, None).unwrap();
        let stage2 = take(&scheduler.shared).unwrap().unwrap();
        assert_eq!(stage2.len(), 1);
        let (id_s2, pending_s2) = stage2.into_iter().next().unwrap();
        assert_eq!(scheduler.shared.state.lock().jobs[&id_s2].binding.map(|b| b.request), Some(1));
        assert!(matches!(take(&scheduler.shared), Err(TakeWait::Capacity { .. })));
        assert!(scheduler.shared.state.lock().jobs.get_mut(&id_s2).unwrap().admit_publication());
        complete(&scheduler.shared, vec![(id_s2, pending_s2, Event::CommitConfirmed, Some(Outcome::PrefixMatched(6)))], None);
        drop(_ms_guard);
        scheduler.close_owner(owner).unwrap();
    }

    #[test]
    fn expected_handoff_readers_counts_distinct_non_reverse_roles() {
        use crate::global_param::transfers::preload_protocol::{
            PreloadDirection, PreloadPlacement, PreloadTarget,
        };
        let make_mailbox = |role: &str, endpoint: &str, direction: PreloadDirection| {
            Arc::new(preload_source::Mailbox::test_with_target(PreloadTarget {
                placement: PreloadPlacement::Highest,
                direction,
                role: role.into(),
                endpoint: endpoint.into(),
                parameters: vec!["kv".into()],
                revision: "v1".into(),
            }))
        };
        assert_eq!(expected_handoff_readers(&[]), 1);
        let multi_replica_same_role = vec![
            make_mailbox("llm", "10.0.0.1:41000", PreloadDirection::Forward),
            make_mailbox("llm", "10.0.0.2:41000", PreloadDirection::Forward),
            make_mailbox("llm", "10.0.0.3:41000", PreloadDirection::Forward),
        ];
        assert_eq!(expected_handoff_readers(&multi_replica_same_role), 1);
        let fanout_plus_reverse = vec![
            make_mailbox("llm_a", "10.0.0.1:41000", PreloadDirection::Forward),
            make_mailbox("llm_a", "10.0.0.2:41000", PreloadDirection::Forward),
            make_mailbox("llm_b", "10.0.0.3:41000", PreloadDirection::Peer),
            make_mailbox("prefill", "10.0.0.4:41000", PreloadDirection::Reverse),
            Arc::new(preload_source::Mailbox::test_with_target(PreloadTarget {
                placement: PreloadPlacement::BelowL1,
                direction: PreloadDirection::Peer,
                role: "sibling_cold".into(),
                endpoint: "10.0.0.5:41000".into(),
                parameters: vec!["kv".into()],
                revision: "v1".into(),
            })),
        ];
        assert_eq!(expected_handoff_readers(&fanout_plus_reverse), 2);
    }

    #[test]
    fn reverse_preload_yields_to_forward_highest_preload_on_same_request() {
        use crate::global_param::metadata::redis::RedisMetadata;
        use crate::global_param::transfers::preload_protocol::{
            PreloadDirection, PreloadPlacement, PreloadTarget,
        };
        use crate::service::remote::RemoteConfig;

        let forward_target = PreloadTarget {
            role: "llm".into(),
            endpoint: "10.0.0.2:41000".into(),
            parameters: vec!["kv".into()],
            revision: "v1".into(),
            placement: PreloadPlacement::Highest,
            direction: PreloadDirection::Forward,
        };
        let reverse_target = PreloadTarget {
            role: "llm_prefill".into(),
            endpoint: "10.0.0.1:41000".into(),
            parameters: vec!["kv".into()],
            revision: "v1".into(),
            placement: PreloadPlacement::BelowL1,
            direction: PreloadDirection::Reverse,
        };
        assert!(forward_target.scheduler_rank() > reverse_target.scheduler_rank());
        assert_eq!(forward_target.scheduler_rank(), crate::types::TransferKind::Preload.rank());
        assert_eq!(reverse_target.scheduler_rank(), 1);

        let transport = Arc::new(LocalTransport::default());
        let store = Arc::new(crate::global_param::replicas::ReplicaStore::new(transport));
        // Keep scheduler workers detached so background worker loops cannot
        // dequeue `forward_job_id` before direct `readiness_denied` assertions.
        let scheduler = scheduler_without_workers(store, TransferLimits::default());
        let owner = scheduler.open_owner().unwrap();
        let metadata = Arc::new(RedisMetadata::new_local("preload-prio-meta").unwrap());
        let config = RemoteConfig {
            bind: "127.0.0.1:1".parse().unwrap(),
            namespace: "preload-prio".into(),
            token_env: "unused".into(),
            allowed_peers: vec!["127.0.0.1".parse().unwrap()],
            max_connections: 8,
            handshake_ms: 1000,
            staging_pool: None,
            preload_max_metadata_bytes: 65536,
            preload_collection_timeout_ms: 300000,
        };
        scheduler
            .submit_preload_source(owner, 1, 1, "sess-1".into(), forward_target, metadata.clone(), config.clone())
            .unwrap();
        scheduler
            .submit_preload_source(owner, 1, 2, "sess-1".into(), reverse_target, metadata, config)
            .unwrap();

        let (forward_job_id, reverse_job_id, forward_mailbox) = {
            let state = scheduler.shared.state.lock();
            let mut fwd_id = 0u64;
            let mut rev_id = 0u64;
            let mut fwd_mb = None;
            for (&id, job) in &state.jobs {
                if let Some(mb) = &job.preload {
                    if mb.is_downstream() {
                        fwd_id = id;
                        fwd_mb = Some(mb.clone());
                    } else if mb.is_reverse_or_cold() {
                        rev_id = id;
                    }
                }
            }
            (fwd_id, rev_id, fwd_mb.unwrap())
        };
        let page = PageIdentity {
            parameter: "kv".into(),
            revision: "v1".into(),
            schema: "native-paged-v2".into(),
            component: "k.0".into(),
            page_id: 0,
        };
        let now = Instant::now() + Duration::from_secs(1);
        {
            let state = scheduler.shared.state.lock();
            forward_mailbox.push(preload_source::Notice::Prefix(Arc::new(vec![page])));
            assert!(
                !readiness_denied(&state, &state.jobs[&forward_job_id], now),
                "forward decode preload must be immediately runnable"
            );
            assert!(
                readiness_denied(&state, &state.jobs[&reverse_job_id], now),
                "reverse cold-tier feedback must wait while sibling forward preload is undelivered"
            );
            assert!(
                state.jobs[&forward_job_id].pending.as_ref().unwrap().plan.rank()
                    > state.jobs[&reverse_job_id].pending.as_ref().unwrap().plan.rank()
            );
        }
        // Once forward preload finishes (or is cancelled), reverse feedback unblocks immediately.
        {
            let mut state = scheduler.shared.state.lock();
            let _ = requests::cancel_jobs(&mut state, &[forward_job_id]);
            assert!(
                !readiness_denied(&state, &state.jobs[&reverse_job_id], now),
                "reverse feedback must unblock once forward preload finishes or terminates"
            );
        }
    }
}

/// Compute the expected downstream consumer count for newly published handoff
/// pages. Multiple replicas of the same downstream role (e.g. 1P3D where 3
/// replicas share one `role`) are load-balanced alternatives where only one
/// replica consumes a given request's KV, while distinct non-reverse
/// downstream roles represent independent fan-out consumers.
fn foreground_mailbox_roles(mailboxes: &[Arc<preload_source::Mailbox>]) -> Vec<&str> {
    let mut roles: Vec<&str> = Vec::new();
    for mailbox in mailboxes {
        let target = mailbox.target();
        if target.direction == crate::global_param::transfers::PreloadDirection::Reverse
            || target.placement == crate::global_param::transfers::PreloadPlacement::BelowL1
        {
            continue;
        }
        let role = target.role.as_str();
        if !roles.contains(&role) {
            roles.push(role);
        }
    }
    roles
}

pub(super) fn expected_handoff_readers(mailboxes: &[Arc<preload_source::Mailbox>]) -> usize {
    foreground_mailbox_roles(mailboxes).len().max(1)
}
/// A stale scheduling sample needs another native poll, not a physical
/// capacity event. Only Capacity may install/share the negative scan cache.
#[derive(Debug)]
pub(super) enum TakeWait { Recheck, Capacity { observed:u64,deadline:Option<Instant> } }
struct ScanGate<'a>(&'a AtomicBool);
impl<'a> ScanGate<'a> {
    fn try_acquire(flag: &'a AtomicBool) -> Option<Self> {
        flag.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).ok().map(|_| Self(flag))
    }
}
impl Drop for ScanGate<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}
