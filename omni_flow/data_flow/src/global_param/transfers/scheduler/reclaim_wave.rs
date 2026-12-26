//! Demand-driven capacity reclaim waves for allocation, transfer, and cold
//! preload admission. Separated from `worker.rs` scheduling dispatch so slot
//! reclamation policies stay isolated and auditable.
use super::*;
use super::worker::unfinished_allocation;
use crate::global_param::limits::{
    DEFAULT_PAGE_WAVE as MAX_WAVE, RECLAIM_HEADROOM_MAX_PAGES, RECLAIM_MAX_PARALLEL_GROUPS,
    RECLAIM_MAX_RETIREMENT_WIDTH};
use crate::diagnostics::Timer as HistoryTimer;

// A disposable, bounded demand wave over original queued jobs. It owns no
// reservation and changes neither selection/FIFO nor the atomic retry. Pool
// observations happen outside State's lock; canonical eviction still rechecks
// each victim's pins, scope, incarnation and last-copy policy before withdrawal.
pub(super) struct AllocationReclaimWave {
    pub(super) needs: HashMap<crate::memory::Location, usize>,
    pub(super) plans: Vec<Arc<crate::global_param::allocation_group::AllocationGroup>>}

#[cfg(test)]
pub(super) fn allocation_reclaim_wave(
    shared: &Shared,
    current: u64,
    needs: &HashMap<crate::memory::Location, usize>,
    blocked: &[(crate::memory::Location, CapacityTicket)],
) -> AllocationReclaimWave {
    let plan = {
        let state = shared.state.lock();
        state
            .jobs
            .get(&current)
            .and_then(|job| job.pending.as_ref())
            .and_then(|pending| match &pending.plan {
                WorkPlan::Allocation(work) => Some(work.plan.parts().0),
                _ => None})
    };
    let mut protected = HashSet::new();
    if let Some(plan) = plan {
        plan.extend_logical_protection(&mut protected);
    }
    allocation_reclaim_wave_observed(shared, current, needs, blocked, &mut protected, (0, 0))
}

pub(super) fn allocation_reclaim_wave_observed(
    shared: &Shared,
    current: u64,
    needs: &HashMap<crate::memory::Location, usize>,
    blocked: &[(crate::memory::Location, CapacityTicket)],
    protected: &mut HashSet<crate::global_param::replicas::LogicalPageKey>,
    identity: (u64, u64),
) -> AllocationReclaimWave {
    let pools = blocked
        .iter()
        .filter_map(|(location, _)| {
            shared
                .store
                .pool_usage(location)
                .ok()
                .map(|usage| (location.clone(), (usage.page_bytes, usage.capacity)))
        })
        .collect::<HashMap<_, _>>();
    let mut wave = AllocationReclaimWave {
        needs: needs.clone(),
        plans: Vec::new()};
    if pools.is_empty() {
        return wave;
    }
    // Reclaim only one execution horizon ahead. Retiring capacity for the
    // entire queued backlog can occupy a worker across many transactions and
    // delay the first allocation, producers and decode-side IO. The existing
    // worker limit bounds immediately executable demand; this hint grants no
    // slots and changes neither FIFO nor atomic allocation authorization.
    let horizon = shared.limits.workers.min(MAX_WAVE).max(1);
    if horizon == 1 {
        return wave;
    }
    let state = shared.state.lock();
    let timer = HistoryTimer::sync(identity.0, identity.1, "mm.reclaim.wave_projection");
    if state
        .jobs
        .get(&current)
        .is_none_or(|job| job.cancelled() || !unfinished_allocation(job))
    {
        return wave;
    }
    let now = Instant::now();
    let mut candidates = Vec::new();
    let mut ready_prepared = 0usize;
    for id in &state.queue.runnable {
        if *id == current {
            continue;
        }
        let job = &state.jobs[id];
        if job.cancelled() || job.deadline.is_some_and(|at| at <= now) {
            continue;
        }
        let Some(pending) = &job.pending else {
            continue;
        };
        if matches!(&pending.plan, WorkPlan::PrepareAllocation(_)) {
            if pending.after.iter().all(|prior| {
                state
                    .jobs
                    .get(prior)
                    .is_some_and(|j| j.progress() == Progress::Committed)
            }) {
                ready_prepared = ready_prepared.saturating_add(1);
            }
            continue;
        }
        if !unfinished_allocation(job) {
            continue;
        }
        let WorkPlan::Allocation(work) = &pending.plan else {
            continue;
        };
        let Some(demand) = &job.allocation_write_needs else {
            continue;
        };
        if !demand.iter().any(|(pool, bytes, count)| {
            *count > 0 && pools.get(pool).is_some_and(|(page_bytes, _)| page_bytes == bytes)
        }) {
            continue;
        }
        // Retain only immutable, already bounded job descriptors under State.
        // Logical source projection runs after unlocking, in FIFO order.
        candidates.push((work.plan.parts().0, demand.clone()));
        if candidates.len() + 1 == horizon {
            break;
        }
    }
    let queued = state.queue.runnable.len();
    drop(state);
    let considered = candidates.len();
    let mut protected_rows = 0usize;
    for (plan, demand) in candidates {
        let Some(delta) = plan.logical_protection_delta(
            protected,
            256usize.saturating_sub(protected_rows),
        ) else {
            break;
        };
        protected_rows += delta.len();
        protected.extend(delta);
        for (pool, _, count) in demand.iter().filter(|(pool, bytes, count)| {
            *count > 0 && pools.get(pool).is_some_and(|(page_bytes, _)| page_bytes == bytes)
        }) {
            let (_, capacity) = pools[pool];
            let entry = wave.needs.entry(pool.clone()).or_default();
            *entry = entry.saturating_add(*count).min(capacity);
        }
        wave.plans.push(plan);
    }
    if ready_prepared > 0 && wave.plans.len() + 1 < horizon {
        let extra = ready_prepared.min(horizon.saturating_sub(wave.plans.len() + 1));
        for (pool, (_, capacity)) in &pools {
            if let Some(current_need) = needs.get(pool).copied().filter(|n| *n > 0) {
                let entry = wave.needs.entry(pool.clone()).or_default();
                *entry = entry
                    .saturating_add(current_need.saturating_mul(extra))
                    .min(*capacity);
            }
        }
    }
    let selected = wave.plans.len();
    // These are job counts. Source cardinality must not masquerade as a
    // rejected-job count in the shared diagnostic schema.
    timer
        .with_counts(queued, selected, considered - selected)
        .finish(true);
    if crate::diagnostics::enabled() {
        for (location, needed) in &wave.needs {
            let timer = HistoryTimer::sync(identity.0, identity.1, "mm.reclaim.wave_pool");
            let usage = shared.store.pool_usage(location).ok();
            let bytes = pools.get(location).map_or(0, |(bytes, _)| *bytes);
            timer.finish_capacity(
                location,
                bytes,
                *needed,
                usage.as_ref(),
                usage.as_ref().is_some_and(|usage| usage.available >= *needed),
            );
        }
    }
    wave
}

#[cfg(test)]
pub(super) async fn reclaim_allocation_capacity_wave(
    shared: &Shared,
    current: u64,
    plan: &crate::global_param::allocation_group::AllocationGroup,
    needs: &HashMap<crate::memory::Location, usize>,
    blocked: &[(crate::memory::Location, CapacityTicket)],
) -> Result<()> {
    let submission = plan.clone().into();
    reclaim_allocation_capacity_wave_observed(shared, current, &submission, needs, blocked, (0, 0))
        .await
}

pub(super) async fn reclaim_allocation_capacity_wave_observed(
    shared: &Shared,
    current: u64,
    plan: &crate::global_param::session_allocation::AllocationSubmission,
    needs: &HashMap<crate::memory::Location, usize>,
    blocked: &[(crate::memory::Location, CapacityTicket)],
    identity: (u64, u64),
) -> Result<()> {
    // The current immutable plan alone determines whether an allocation is
    // physically possible. Additional queued demand is only an eviction batch
    // hint, never part of this owner's footprint or admission authorization.
    // Recheck after failed preparation has dropped temporary readers. Retain
    // the original submission's immutable plan+pinned-resource footprint;
    // availability, capacity ceilings and allocation authority stay live.
    // Erasing this into AllocationGroup rebuilt every source set on each retry.
    plan.check_footprint(&shared.events)?;
    let mut protected = HashSet::new();
    plan.extend_logical_protection(&mut protected);
    let wave = allocation_reclaim_wave_observed(shared, current, needs, blocked, &mut protected, identity);
    if !wave.plans.is_empty() && crate::util::ttft_diagnostics_enabled() {
        let rows = wave
            .plans
            .iter()
            .flat_map(|plan| &plan.branches)
            .map(|branch| branch.plan.read_pages.len() + branch.plan.cow_sources.len())
            .sum::<usize>();
        eprintln!(
            "[detail.mm.reclaim_wave] job={current} queued_jobs={} protected_rows={rows} logical_protected={} targets={:?}",
            wave.plans.len(),
            protected.len(),
            wave.needs
        );
    }
    let targets = allocation_reclaim_targets(&shared.store, plan, needs, &wave.needs, blocked);
    // Cancellation can invalidate the sampled queued demand but never cancels
    // an already-started metadata withdrawal or physical free. Every batch is
    // joined through the same canonical reclaim path before this call returns.
    reclaim_capacity(shared, &targets, &protected, false).await
}

#[cfg(test)]
pub(super) async fn reclaim_allocation_capacity(
    shared: &Shared,
    plan: &crate::global_param::allocation_group::AllocationGroup,
    needs: &HashMap<crate::memory::Location, usize>,
    blocked: &[(crate::memory::Location, CapacityTicket)],
) -> Result<()> {
    plan.check_footprint(&shared.events)?;
    let mut protected = HashSet::new();
    plan.extend_logical_protection(&mut protected);
    let targets = allocation_reclaim_targets(&shared.store, plan, needs, needs, blocked);
    reclaim_capacity(shared, &targets, &protected, false).await
}

// A blocked observation can be a racing subset of one aligned owner's views.
// Resolve its representative from the complete submitted target declaration;
// do not create another full index merely because availability changed between
// per-pool samples. Absent members/layouts are never fabricated.
pub(super) fn allocation_reclaim_targets(
    store: &ReplicaStore,
    plan: &crate::global_param::allocation_group::AllocationGroup,
    self_needs: &HashMap<crate::memory::Location, usize>,
    wave_needs: &HashMap<crate::memory::Location, usize>,
    blocked: &[(crate::memory::Location, CapacityTicket)],
) -> Vec<(ReplicaKey, usize, usize)> {
    let mut locations = HashSet::new();
    for (location, _) in blocked {
        locations.insert(location.clone());
        if let Ok(members) = store.aligned_locations(location) {
            locations.extend(members);
        }
    }
    let mut seen = HashSet::new();
    plan.branches
        .iter()
        .filter_map(|branch| {
            let key = &branch.plan.target;
            let wave_count = *wave_needs.get(&key.location)?;
            let self_count = self_needs.get(&key.location).copied().unwrap_or(wave_count);
            (wave_count > 0 && locations.contains(&key.location) && seen.insert(key.location.clone()))
                .then(|| (key.clone(), self_count, wave_count))
        })
        .collect()
}

/// Copy-and-retire transfers share allocation's exact withdrawal
/// path. Speculative backups never call this helper. Source content IDs remain
/// protected even after the failed reservation has released its temporary pins.
/// Intermediate tiers with an enabled downstream tier route only reclaim
/// complete backups here so tier maintenance offloads their contents first;
/// terminal tiers (with no downstream route) may evict unbacked idle slots to
/// break full-tier saturation deadlocks.
pub(super) async fn reclaim_transfer_capacity(
    shared: &Shared,
    targets: &[ReplicaKey],
    pages: &[PageIdentity],
) {
    let mut needs = HashMap::<_, (ReplicaKey, usize, usize)>::new();
    for key in targets {
        needs
            .entry(key.location.clone())
            .and_modify(|(_, self_c, wave_c)| {
                *self_c += 1;
                *wave_c += 1;
            })
            .or_insert((key.clone(), 1, 1));
    }
    let protected = shared.store.expand_macro_protected_keys(pages);
    let tiers = shared
        .tier_routes
        .lock()
        .as_ref()
        .and_then(std::sync::Weak::upgrade);
    let (intermediate, terminal): (Vec<_>, Vec<_>) = needs
        .into_values()
        .partition(|(key, _, _)| {
            tiers
                .as_ref()
                .is_some_and(|tiers| tiers.has_downstream_route(key, &shared.store))
        });
    if !intermediate.is_empty() {
        let _ = reclaim_capacity(shared, &intermediate, &protected, true).await;
    }
    if !terminal.is_empty() {
        let _ = reclaim_capacity(shared, &terminal, &protected, false).await;
    }
}

/// Cold preload admission uses the same backed-first victim selection and
/// authoritative withdrawal as demand allocation. Never evict Device/L1 for
/// speculative traffic, or any content still needed by this preload version.
pub(super) async fn reclaim_preload_capacity(
    shared: &Shared,
    targets: &[ReplicaKey],
    protected: &HashSet<crate::global_param::replicas::LogicalPageKey>,
) -> Result<bool> {
    let mut needs = HashMap::<_, (ReplicaKey, usize, usize)>::new();
    for key in targets {
        needs
            .entry(key.location.clone())
            .and_modify(|(_, self_c, wave_c)| {
                *self_c += 1;
                *wave_c += 1;
            })
            .or_insert((key.clone(), 1, 1));
    }
    let needs = needs.into_values().collect::<Vec<_>>();
    let cold = needs
        .iter()
        .filter(|(key, count, _)| {
            !shared.store.is_primary_l1_location(&key.location)
                && shared
                    .store
                    .pool_usage(&key.location)
                    .is_ok_and(|u| u.available < *count)
        })
        .cloned()
        .collect::<Vec<_>>();
    if cold.is_empty() {
        return Ok(false);
    }
    reclaim_capacity(shared, &cold, protected, false).await?;
    // No safe victim means capacity is still unavailable (e.g. active readers
    // or explicitly retained last complete copies). It does not authorize another tier.
    Ok(needs.iter().all(|(key, count, _)| {
        shared
            .store
            .pool_usage(&key.location)
            .is_ok_and(|u| u.available >= *count)
    }))
}

pub(super) async fn reclaim_capacity(
    shared: &Shared,
    targets: &[(ReplicaKey, usize, usize)],
    protected: &HashSet<crate::global_param::replicas::LogicalPageKey>,
    backed_only: bool,
) -> Result<()> {
    shared.store.expire_handoff_protections(std::time::Instant::now());
    shared.store.expire_staged_reservations(crate::global_param::replicas::staged_stream_ttl());
    shared.store.expire_staged_sources(crate::global_param::replicas::staged_stream_ttl());
    let mut groups = Vec::new();
    // Allocation registration and pressure reclaim must choose the same view
    // for the same target set. Hash-map iteration previously created one full
    // aligned index/subscriber per possible component anchor.
    for (key, members) in shared
        .store
        .reclaim_target_groups(targets.iter().map(|(key, _, _)| key))
    {
        let self_needed = targets
            .iter()
            .filter(|(target, _, _)| target == key || members.contains(&target.location))
            .map(|(_, self_c, _)| *self_c)
            .max()
            .unwrap();
        let wave_needed = targets
            .iter()
            .filter(|(target, _, _)| target == key || members.contains(&target.location))
            .map(|(_, _, wave_c)| *wave_c)
            .max()
            .unwrap();
        let tiers = shared
            .tier_routes
            .lock()
            .as_ref()
            .and_then(std::sync::Weak::upgrade);
        let has_downstream = tiers
            .as_ref()
            .is_some_and(|tiers| tiers.has_downstream_route(key, &shared.store));
        let already_timed_out = !backed_only
            && has_downstream
            && tiers
                .as_ref()
                .is_some_and(|tiers| tiers.is_offload_timed_out(key, &shared.store));
        let preserve = backed_only
            || (!already_timed_out
                && tiers
                    .as_ref()
                    .is_some_and(|tiers| tiers.backup_accepting_offload(key, &shared.store)));
        groups.push((
            key.clone(),
            members,
            self_needed,
            wave_needed,
            preserve,
            preserve && !backed_only,
            has_downstream,
        ));
    }
    let sequential = backed_only || groups.len() <= 1 || shared.limits.workers == 1;
    let group_width = if sequential {
        1
    } else {
        groups
            .len()
            .min(shared.limits.workers)
            .min(RECLAIM_MAX_PARALLEL_GROUPS)
    };
    // Share the original worker budget across independent pool groups and
    // disjoint physical transactions; never multiply the two fanout bounds.
    let retirement_width = (shared.limits.workers / group_width).clamp(1, RECLAIM_MAX_RETIREMENT_WIDTH);
    if sequential {
        let tiers = shared
            .tier_routes
            .lock()
            .as_ref()
            .and_then(std::sync::Weak::upgrade);
        for (key, members, self_needed, wave_needed, preserve, preserve_colder, has_downstream) in groups {
            reclaim_single_group_with_timeout_fallback(
                &shared.store,
                tiers.as_ref(),
                &key,
                &members,
                self_needed,
                wave_needed,
                protected,
                backed_only,
                preserve,
                preserve_colder,
                retirement_width,
                has_downstream,
            )
            .await;
        }
        return Ok(());
    }
    // All admitted native owners drain before allocation can retry or fail.
    let store = shared.store.clone();
    let protected = Arc::new(protected.clone());
    let tiers = shared
        .tier_routes
        .lock()
        .as_ref()
        .and_then(std::sync::Weak::upgrade);
    omni_native_runtime::task::map_bounded(
        groups,
        group_width,
        move |(key, members, self_needed, wave_needed, preserve, preserve_colder, has_downstream)| {
            let store = store.clone();
            let protected = protected.clone();
            let tiers = tiers.clone();
            async move {
                reclaim_single_group_with_timeout_fallback(
                    &store,
                    tiers.as_ref(),
                    &key,
                    &members,
                    self_needed,
                    wave_needed,
                    &protected,
                    backed_only,
                    preserve,
                    preserve_colder,
                    retirement_width,
                    has_downstream,
                )
                .await;
            }
        },
    )
    .await
    .map_err(|error| DataFlowError::Quarantined(error.into()))?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn reclaim_single_group_with_timeout_fallback(
    store: &ReplicaStore,
    tiers: Option<&Arc<crate::global_param::transfers::TierMaintenance>>,
    key: &ReplicaKey,
    members: &[crate::memory::Location],
    self_needed: usize,
    wave_needed: usize,
    protected: &HashSet<crate::global_param::replicas::LogicalPageKey>,
    backed_only: bool,
    preserve: bool,
    preserve_colder: bool,
    retirement_width: usize,
    has_downstream: bool,
) {
    let is_cold_tier_target = tiers.is_some_and(|tier| tier.is_tier_target(key, store));
    reclaim_capacity_group_with_route(
        store,
        key,
        members,
        self_needed,
        wave_needed,
        protected,
        preserve,
        preserve_colder,
        retirement_width,
        has_downstream,
        is_cold_tier_target,
    )
    .await;
    let mut avail = store.pool_usage(&key.location).map_or(0, |u| u.available);
    if avail >= self_needed {
        if let Some(tiers) = tiers {
            tiers.clear_demand_pressure(key, store);
        }
        return;
    }
    if !backed_only && has_downstream && preserve {
        if let Some(tiers) = tiers {
            if tiers.observe_demand_pressure(key, store, Instant::now()) {
                reclaim_capacity_group_with_route(
                    store,
                    key,
                    members,
                    self_needed,
                    wave_needed,
                    protected,
                    false,
                    false,
                    retirement_width,
                    has_downstream,
                    is_cold_tier_target,
                )
                .await;
                avail = store.pool_usage(&key.location).map_or(0, |u| u.available);
                if avail >= self_needed {
                    tiers.clear_demand_pressure(key, store);
                    return;
                }
            }
        }
    }
    if !backed_only && avail < self_needed {
        let mut locs = HashSet::new();
        locs.insert(key.location.clone());
        for m in members {
            locs.insert(m.clone());
        }
        store.reclaim_idle_staged_reservations_for_locations(
            &locs,
            protected,
            self_needed - avail,
        );
    }
}

pub(super) async fn reclaim_capacity_group(
    store: &ReplicaStore,
    key: &ReplicaKey,
    members: &[crate::memory::Location],
    self_needed: usize,
    needed: usize,
    protected: &HashSet<crate::global_param::replicas::LogicalPageKey>,
    backed_only: bool,
    preserve_colder: bool,
    retirement_width: usize,
) {
    reclaim_capacity_group_with_route(
        store,
        key,
        members,
        self_needed,
        needed,
        protected,
        backed_only,
        preserve_colder,
        retirement_width,
        false,
        false,
    )
    .await;
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn reclaim_capacity_group_with_route(
    store: &ReplicaStore,
    key: &ReplicaKey,
    members: &[crate::memory::Location],
    self_needed: usize,
    needed: usize,
    protected: &HashSet<crate::global_param::replicas::LogicalPageKey>,
    backed_only: bool,
    preserve_colder: bool,
    retirement_width: usize,
    has_downstream_route: bool,
    is_cold_tier_target: bool,
) {
    let trace = crate::util::ttft_diagnostics_enabled();
    let timing = trace.then(Instant::now);
    let mut select_ms = 0.0;
    let mut retire_ms = 0.0;
    let location = &key.location;
    let Some(inflight_guard) = store.acquire_reclaim_group(location, self_needed, needed).await else {
        return;
    };
    let Ok(usage) = store.pool_usage(location) else {
        return;
    };
    let capacity = usage.capacity;
    let initial_available = usage.available;
    let initial_target = inflight_guard.target(capacity).max(needed);
    let deficit = initial_target.saturating_sub(initial_available);
    if deficit == 0 {
        return;
    }
    let headroom = if !backed_only && capacity >= 8 {
        (capacity / 4).min(RECLAIM_HEADROOM_MAX_PAGES)
    } else {
        0
    };
    let target_with_headroom = |base: usize| base.max(headroom).min(capacity);
    // Preserve the target branch's complete, backed-first inventory and the
    // transfer path's backed-only policy before freeing any physical slot.
    let Ok(mut candidates) = store.reclaim_cursor_lazy(key, members, protected, backed_only) else {
        return;
    };
    let mut using_preserve_colder = preserve_colder;
    let mut using_backed_under_unbacked = false;
    if using_preserve_colder {
        candidates.preserve_colder();
    }
    let cursor_ms = timing.map_or(0.0, |s| s.elapsed().as_secs_f64() * 1000.0);
    let mut freed = 0;
    let mut rejected = 0;
    let mut first_error = None;
    let mut batches = 0usize;
    let mut max_batch = 0usize;
    let anchor_loc = members
        .iter()
        .min()
        .cloned()
        .unwrap_or_else(|| location.clone());
    let macro_enabled = store.macro_page_policy().enabled();
    let mut macro_interleave_exhausted = false;
    let mut handoff_rewound_backed_only = false;
    // Bound by actual physical replica rows, independent of whether the
    // pool has an aligned registration. Independent field pools must not
    // degrade into one metadata round trip per page.
    let batch_bound = (crate::global_param::replicas::MAX_EVICTION_ROWS / members.len().max(1)).max(1);
    'reclaim: loop {
        let current_target = target_with_headroom(inflight_guard.target(capacity).max(needed));
        let current_avail = store.pool_usage(location).map_or(0, |u| u.available);
        let max_to_free = current_target.saturating_sub(initial_available);
        if freed >= max_to_free || current_avail >= current_target {
            break;
        }
        // Unified sub-macro vs macro LRU fairness: when macro-page mode is
        // active, compare the coldest evictable macro block against the coldest
        // unmounted sub-macro fine page on the same `(frequency_tier, touched)`
        // order so fresh short sub-macro sessions are never wiped ahead of
        // older cold macro blocks AND hot macro blocks are never wiped ahead of
        // colder unmounted fine pages.
        let macro_hint = (macro_enabled && !macro_interleave_exhausted)
            .then(|| store.oldest_evictable_macro_order_hint(&anchor_loc, protected))
            .flatten();
        if macro_enabled && !macro_interleave_exhausted {
            if let Some((macro_protected, macro_tier, macro_touched)) = macro_hint {
                let fine_hint = candidates.peek_next_order_hint().await;
                let (prefer_macro, macro_before_cutoff) = match fine_hint {
                    None => (true, None),
                    Some((true, _, _)) => (!macro_protected, None),
                    Some((false, fine_tier, fine_touched)) => (
                        !macro_protected && (macro_tier, macro_touched) < (fine_tier, fine_touched),
                        Some((fine_tier, fine_touched)),
                    ),
                };
                if prefer_macro {
                    let still_needed = current_target.saturating_sub(current_avail);
                    let step_target = still_needed.min(max_to_free.saturating_sub(freed));
                    if step_target > 0 {
                        let macro_freed = store
                            .evict_macro_blocks_for_capacity_before(
                                &anchor_loc,
                                step_target,
                                protected,
                                backed_only,
                                macro_before_cutoff,
                            )
                            .await;
                        if macro_freed > 0 {
                            freed += macro_freed;
                            inflight_guard.notify_progress();
                            continue;
                        }
                    }
                    if macro_before_cutoff.is_none() {
                        macro_interleave_exhausted = true;
                    }
                }
            }
        }
        let mut window = Vec::with_capacity(retirement_width);
        let mut claimed = 0usize;
        let macro_cutoff = (macro_enabled && !macro_interleave_exhausted)
            .then(|| {
                store
                    .oldest_evictable_macro_order_hint(&anchor_loc, protected)
                    .filter(|(prot, _, _)| !prot)
                    .map(|(_, tier, touched)| (tier, touched))
            })
            .flatten();
        while window.len() < retirement_width {
            // Pending original claims count against this call's exact deficit.
            // Other owners may free/reserve concurrently; availability remains
            // an observation and every claim still validates real ownership.
            let live_target = target_with_headroom(inflight_guard.target(capacity).max(needed));
            let live_budget = live_target.saturating_sub(initial_available).saturating_sub(freed);
            let live_deficit = store
                .pool_usage(location)
                .map_or(live_budget, |usage| live_target.saturating_sub(usage.available));
            let remaining = live_budget.min(live_deficit).saturating_sub(claimed);
            if remaining == 0 {
                break;
            }
            let selected = trace.then(Instant::now);
            let batch = candidates
                .claim_next_batch_before(batch_bound.min(remaining), members, macro_cutoff)
                .await;
            select_ms += selected.map_or(0.0, |s| s.elapsed().as_secs_f64() * 1000.0);
            if batch.is_empty() {
                break;
            }
            batches += 1;
            claimed += batch.len();
            max_batch = max_batch.max(batch.len());
            // Eager submission uses the existing owned retirement Future.
            // Each accepted claim survives a dropped observing caller.
            window.push(batch.submit());
        }
        if window.is_empty() {
            let live_target = target_with_headroom(inflight_guard.target(capacity).max(needed));
            if macro_cutoff.is_some()
                && !candidates.finished()
                && store
                    .pool_usage(location)
                    .is_ok_and(|usage| usage.available < live_target)
            {
                let still_needed = store
                    .pool_usage(location)
                    .map_or(0, |u| live_target.saturating_sub(u.available));
                let fine_cutoff = candidates
                    .peek_next_order_hint()
                    .await
                    .and_then(|(prot, tier, touched)| (!prot).then_some((tier, touched)));
                let macro_freed = store
                    .evict_macro_blocks_for_capacity_before(
                        &anchor_loc,
                        still_needed,
                        protected,
                        backed_only,
                        fine_cutoff,
                    )
                    .await;
                if macro_freed > 0 {
                    freed += macro_freed;
                    inflight_guard.notify_progress();
                    continue;
                }
                macro_interleave_exhausted = true;
                continue;
            }
            // In macro-page mode, fine pages mounted under live macro blocks are
            // excluded from fine-grained per-page eviction to avoid punching holes.
            // Once unmounted sub-macro pages are exhausted, evict complete oldest
            // macro blocks atomically (1 Redis withdraw per block, preserving shared
            // prefix fine pages with macro_refcount > 0).
            if candidates.finished()
                && store.macro_page_policy().enabled()
                && store
                    .pool_usage(location)
                    .is_ok_and(|usage| usage.available < live_target)
            {
                let anchor_loc = members
                    .iter()
                    .min()
                    .cloned()
                    .unwrap_or_else(|| location.clone());
                let still_needed = store
                    .pool_usage(location)
                    .map_or(0, |u| live_target.saturating_sub(u.available));
                let macro_freed = store
                    .evict_macro_blocks_for_capacity(&anchor_loc, still_needed, protected, backed_only)
                    .await;
                if macro_freed > 0 {
                    freed += macro_freed;
                    inflight_guard.notify_progress();
                    continue;
                }
            }
            if candidates.finished()
                && !backed_only
                && candidates.saw_topology_blocked()
                && store
                    .pool_usage(location)
                    .is_ok_and(|usage| usage.available < live_target)
            {
                let still_needed = store
                    .pool_usage(location)
                    .map_or(0, |u| live_target.saturating_sub(u.available));
                let sibling_freed = store
                    .evict_striped_sibling_tails_for_capacity(key, protected, still_needed)
                    .await;
                if sibling_freed > 0 {
                    freed += sibling_freed;
                    candidates.rewind_after_topology_progress();
                    inflight_guard.notify_progress();
                    continue;
                }
            }
            if candidates.finished()
                && !backed_only
                && (candidates.saw_topology_blocked() || store.macro_page_policy().enabled())
                && store
                    .pool_usage(location)
                    .is_ok_and(|usage| usage.available < live_target)
            {
                let anchor_loc = members
                    .iter()
                    .min()
                    .cloned()
                    .unwrap_or_else(|| location.clone());
                let still_needed = store
                    .pool_usage(location)
                    .map_or(0, |u| live_target.saturating_sub(u.available));
                let union_freed = store
                    .evict_union_blocked_victims_for_capacity(
                        key,
                        &anchor_loc,
                        still_needed,
                        protected,
                        candidates.saw_topology_blocked(),
                        store.macro_page_policy().enabled(),
                    )
                    .await;
                if union_freed > 0 {
                    freed += union_freed;
                    candidates.rewind_after_topology_progress();
                    inflight_guard.notify_progress();
                    continue;
                }
            }
            if candidates.finished()
                && using_preserve_colder
                && backed_only
                && store
                    .pool_usage(location)
                    .is_ok_and(|usage| usage.available < live_target)
            {
                // If Pass 1 (`preserve_colder`) stopped early at colder unbacked pages
                // while an active deficit remains, do a strictly `backed_only` Pass 2
                // over remaining already-backed idle pages so foreground waiters do not
                // stall on background offload cycles. Unbacked pages stay untouched.
                using_preserve_colder = false;
                if let Ok(pass2) = store.reclaim_cursor_lazy(key, members, protected, true) {
                    macro_interleave_exhausted = false;
                    candidates = pass2;
                    continue 'reclaim;
                }
            }
            if candidates.finished()
                && backed_only
                && !using_backed_under_unbacked
                && candidates.saw_topology_blocked()
                && store
                    .pool_usage(location)
                    .is_ok_and(|usage| usage.available < live_target)
            {
                // Pass 3 (strictly `backed_only`): when idle backed prefix pages are
                // blocked under `PrefixTailOnly` solely by unbacked suffix/decode tail
                // pages on the same tier, allow backed demotion beneath those unbacked
                // tails (strictly tail-to-head across backed pages while preserving
                // global `L1 U Host U SSD` prefix closure) so foreground cold-tier
                // hydrates reclaim immediately instead of stalling for background
                // tail offload cycles.
                using_backed_under_unbacked = true;
                using_preserve_colder = false;
                if let Ok(mut pass3) = store.reclaim_cursor_lazy(key, members, protected, true) {
                    pass3.allow_backed_under_unbacked_child();
                    macro_interleave_exhausted = false;
                    candidates = pass3;
                    continue 'reclaim;
                }
            }
            let allow_early_handoff_release = store.is_primary_l1_location(location)
                || (matches!(location.storage, crate::memory::StorageMedium::Host { .. })
                    && !is_cold_tier_target);
            if candidates.finished()
                && (!backed_only || preserve_colder)
                && allow_early_handoff_release
                && store
                    .pool_usage(location)
                    .is_ok_and(|usage| usage.available < self_needed)
            {
                // Preserve fresh in-flight PD handoffs so Prefill publications are
                // never destroyed before Decode fetches them (or before TierMaintenance
                // offloads them to CPU/SSD L2 when a downstream tier route exists).
                // Only primary L1 pools (Device or Hi-Sparse L1) may release idle
                // handoff grace early; cold backup tiers (Host/File) wait for full
                // handoff expiry so watermark offloads never strip in-flight PD pins.
                let ttl = crate::global_param::replicas::handoff_protection_ttl();
                let min_age = if has_downstream_route {
                    (ttl * 3) / 4
                } else {
                    ttl / 2
                };
                let mut loc_set = HashSet::with_capacity(members.len() + 1);
                loc_set.insert(location.clone());
                for member in members {
                    loc_set.insert(member.clone());
                }
                let released = store.release_oldest_idle_handoff_protection_for_locations(
                    &loc_set,
                    protected,
                    min_age,
                );
                if released > 0 {
                    inflight_guard.notify_progress();
                    if !backed_only || !handoff_rewound_backed_only {
                        if backed_only {
                            handoff_rewound_backed_only = true;
                        }
                        macro_interleave_exhausted = false;
                        if using_backed_under_unbacked {
                            using_backed_under_unbacked = false;
                            if let Ok(strict_cursor) =
                                store.reclaim_cursor_lazy(key, members, protected, backed_only)
                            {
                                candidates = strict_cursor;
                            } else {
                                candidates.rewind_and_refresh();
                            }
                        } else {
                            candidates.rewind_and_refresh();
                        }
                        continue;
                    }
                }
            }
            if candidates.finished()
                || store
                    .pool_usage(location)
                    .is_ok_and(|usage| usage.available >= live_target)
            {
                break;
            }
            omni_native_runtime::task::yield_once().await;
            continue;
        }
        let retirement = trace.then(Instant::now);
        let mut outcomes = Vec::with_capacity(window.len());
        // Join ALL physical operations before fallback or admission retry,
        // including when an earlier metadata transaction failed.
        for done in window {
            outcomes.push(done.await);
        }
        retire_ms += retirement.map_or(0.0, |s| s.elapsed().as_secs_f64() * 1000.0);
        let mut wave_freed = 0usize;
        for (batch, result) in outcomes {
            if result.is_ok() {
                freed += batch.len();
                wave_freed += batch.len();
                continue;
            }
            for page in &batch {
                let live_target = inflight_guard.target(capacity).max(needed);
                if store
                    .pool_usage(location)
                    .is_ok_and(|usage| usage.available >= live_target)
                {
                    break 'reclaim;
                }
                match store.evict_reclaim(page, key, backed_only).await {
                    Ok(()) => {
                        freed += 1;
                        wave_freed += 1;
                    }
                    Err(error) => {
                        rejected += 1;
                        if first_error.is_none() {
                            first_error = Some(error.to_string());
                        }
                    }
                }
            }
        }
        if wave_freed > 0 && candidates.saw_topology_blocked() {
            candidates.rewind_after_topology_progress();
        }
        inflight_guard.notify_progress();
    }
    if let Some(timing) = timing {
        eprintln!(
            "[detail.mm.reclaim_group] pool={} deficit={deficit} freed={freed} rejected={rejected} batches={batches} max_batch={max_batch} cursor_ms={cursor_ms:.3} select_ms={select_ms:.3} batch_retire_ms={retire_ms:.3} total_ms={:.3}",
            location.pool,
            timing.elapsed().as_secs_f64() * 1000.0
        );
    }
    if crate::util::trace_reclaim_enabled() {
        eprintln!(
            "data flow v2 allocation reclaim: pool={} need={} available={} candidate_entries_examined={} evicted={} rejected={} first_error={:?}",
            location.pool,
            needed,
            usage.available,
            candidates.examined(),
            freed,
            rejected,
            first_error
        );
    }
}

#[cfg(test)]
mod unified_macro_fine_lru_tests {
    use super::*;
    use crate::global_param::{
        local_transport::LocalTransport,
        replicas::{
            macro_page::{MacroPagePolicy, MacroScope},
            ReplicaKey,
        },
    };
    use crate::memory::{Location, StorageMedium};

    #[test]
    fn unified_lru_evicts_older_cold_macro_block_before_fresh_sub_macro_session() {
        omni_native_runtime::task::block_on(async {
            let transport = Arc::new(LocalTransport::default());
            let loc = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "gpu0".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            };
            let key = ReplicaKey { layout: "tp1".into(), location: loc.clone() };
            transport.register_location(loc.clone(), 8, 8).unwrap();
            let store = Arc::new(ReplicaStore::with_metadata(transport.clone(), None));
            store.set_macro_page_policy(MacroPagePolicy::with_macro_pages(4).unwrap());
            let mk = |pid: u64| PageIdentity {
                parameter: "kv".into(),
                revision: "r1".into(),
                schema: "s1".into(),
                component: "k".into(),
                page_id: pid,
            };

            // 1. Adopt and mount an older cold macro block [1, 2, 3, 4].
            for pid in 1..=4u64 {
                drop(store.initialize(&mk(pid), &key, &[pid as u8; 8]).await.unwrap());
            }
            let scope = MacroScope {
                parameter: "kv".into(),
                revision: "r1".into(),
                schema: "s1".into(),
                anchor_location: loc.clone(),
            };
            store
                .macro_directory()
                .mount_block(scope.clone(), 4, vec![1, 2, 3, 4], "k".into(), key.clone(), 0, false)
                .unwrap();
            store.mark_macro_block_slots_dirty(&scope, &Arc::from("k"), &key, &[1, 2, 3, 4]);

            // 2. Sleep briefly and adopt 2 fresh sub-macro fine pages [101, 102] (unmounted short session).
            std::thread::sleep(std::time::Duration::from_millis(5));
            for pid in [101u64, 102u64] {
                drop(store.initialize(&mk(pid), &key, &[pid as u8; 8]).await.unwrap());
            }
            // Pool capacity=8, used=6, available=2. Request 4 available slots (deficit=2).
            assert_eq!(store.pool_usage(&loc).unwrap().available, 2);

            reclaim_capacity_group(
                &store,
                &key,
                std::slice::from_ref(&loc),
                4,
                4,
                &HashSet::new(),
                false,
                false,
                1,
            )
            .await;

            // Unified LRU must evict the older cold macro block [1..=4] and KEEP
            // the fresh sub-macro short session [101, 102] intact!
            assert!(
                store.macro_directory().get_block(&scope, 4).is_none(),
                "older cold macro block must be evicted before fresher sub-macro fine pages"
            );
            assert!(
                store.acquire(&mk(101), &key).is_ok() && store.acquire(&mk(102), &key).is_ok(),
                "fresh sub-macro session pages must survive eviction when an older macro block is colder"
            );
        });
    }

    #[test]
    fn unified_lru_cutoff_preserves_hot_macro_and_defers_old_session_hold_macro() {
        omni_native_runtime::task::block_on(async {
            let transport = Arc::new(LocalTransport::default());
            let loc = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "gpu0".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            };
            let key = ReplicaKey { layout: "tp1".into(), location: loc.clone() };
            transport.register_location(loc.clone(), 16, 8).unwrap();
            let store = Arc::new(ReplicaStore::with_metadata(transport.clone(), None));
            store.set_macro_page_policy(MacroPagePolicy::with_macro_pages(4).unwrap());
            let mk = |pid: u64| PageIdentity {
                parameter: "kv".into(),
                revision: "r1".into(),
                schema: "s1".into(),
                component: "k".into(),
                page_id: pid,
            };
            let scope = MacroScope {
                parameter: "kv".into(),
                revision: "r1".into(),
                schema: "s1".into(),
                anchor_location: loc.clone(),
            };

            // 1. Oldest macro M_sess [1..=4] is Session-Hold protected (t0).
            for pid in 1..=4u64 {
                drop(store.initialize(&mk(pid), &key, &[pid as u8; 8]).await.unwrap());
            }
            let _hold: Vec<_> = (1..=4u64)
                .map(|pid| store.protect_session_page("sess-hold", &mk(pid)).unwrap())
                .collect();
            store.macro_directory().mount_block(scope.clone(), 4, vec![1, 2, 3, 4], "k".into(), key.clone(), 0, false).unwrap();
            store.mark_macro_block_slots_dirty(&scope, &Arc::from("k"), &key, &[1, 2, 3, 4]);

            // 2. Old cold unprotected macro M_cold [11..=14] (t1).
            std::thread::sleep(std::time::Duration::from_millis(5));
            for pid in 11..=14u64 {
                drop(store.initialize(&mk(pid), &key, &[pid as u8; 8]).await.unwrap());
            }
            store.macro_directory().mount_block(scope.clone(), 14, vec![11, 12, 13, 14], "k".into(), key.clone(), 0, false).unwrap();
            store.mark_macro_block_slots_dirty(&scope, &Arc::from("k"), &key, &[11, 12, 13, 14]);

            // 3. Middle-aged cold unmounted fine pages F [201, 202, 203, 204] (t2).
            std::thread::sleep(std::time::Duration::from_millis(5));
            for pid in 201..=204u64 {
                drop(store.initialize(&mk(pid), &key, &[pid as u8; 8]).await.unwrap());
            }

            // 4. Hot recent macro M_hot [21..=24] (t3, touched twice -> tier 1).
            std::thread::sleep(std::time::Duration::from_millis(5));
            for pid in 21..=24u64 {
                drop(store.initialize(&mk(pid), &key, &[pid as u8; 8]).await.unwrap());
            }
            store.macro_directory().mount_block(scope.clone(), 24, vec![21, 22, 23, 24], "k".into(), key.clone(), 0, false).unwrap();
            store.macro_directory().touch_fine_pages_batch(&scope, &[24], Instant::now() + std::time::Duration::from_secs(1));
            store.mark_macro_block_slots_dirty(&scope, &Arc::from("k"), &key, &[21, 22, 23, 24]);

            // Pool 16/16 full. Reclaim 8 slots: must evict M_cold (4) + F (4), preserving M_hot AND M_sess!
            assert_eq!(store.pool_usage(&loc).unwrap().available, 0);
            reclaim_capacity_group(
                &store,
                &key,
                std::slice::from_ref(&loc),
                8,
                8,
                &HashSet::new(),
                false,
                false,
                1,
            )
            .await;
            assert!(store.macro_directory().get_block(&scope, 14).is_none(), "coldest unprotected macro M_cold must evict first");
            assert!(store.acquire(&mk(201), &key).is_err(), "older cold fine pages F must evict before hot macro M_hot");
            assert!(store.macro_directory().get_block(&scope, 24).is_some(), "hot recent macro M_hot must NOT be wiped ahead of older cold fine pages");
            assert!(store.macro_directory().get_block(&scope, 4).is_some(), "unbacked Session-Hold macro M_sess must survive");
        });
    }
}
