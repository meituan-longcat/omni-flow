//! Request reaping, owner draining, and native ACK / ancestry retirement
//! extracted from `scheduler/requests.rs` so request admission stays isolated
//! from teardown and physical-completion disposal mechanics.

use super::*;
use crate::global_param::limits::{
    MAINTENANCE_POLL_INTERVAL as SWEEP_INTERVAL, REQUEST_OPERATION_LIMIT};

pub(in crate::global_param::transfers) fn cancel_jobs(state: &mut State, ids: &[u64]) -> Disposals {
    let mut retired = Disposals::default();
    for id in ids {
        let job = state.jobs.get_mut(id).unwrap();
        job.cancel();
        let binding = job.binding;
        if let Some(pending) = job.take_cancelled_pending() {
            release_target(state, &pending.plan);
            state.queue.remove(id);
            retired.pending(state, binding, pending);
        }
    }
    retired
}

/// Called under the scheduler lock after each physical completion, or release.
/// No cache eviction: job receipts are not physical residency/read leases.
pub(in crate::global_param::transfers) fn reap_request(state: &mut State, binding: Binding) -> Disposals {
    let Some(scope) = state.owners.get(&binding.owner) else {
        return Disposals::default();
    };
    let Some(record) = scope.requests.get(&binding.request) else {
        return Disposals::default();
    };
    if scope.inflight_disposals != 0 || record.inflight_disposals != 0 || record.reclaim_failed {
        return Disposals::default();
    }
    if record
        .children
        .iter()
        .any(|child| scope.requests.contains_key(child))
    {
        return Disposals::default();
    }
    if !(record.releasing || scope.closed())
        || record
            .operations
            .values()
            .any(|e| !state.jobs[&e.job].releasable())
    {
        return Disposals::default();
    }
    if !record.reclaiming {
        // Keep the original ledger identity until every detached owner is gone.
        let shell = Request {
            cancelled: true,
            releasing: true,
            reclaiming: true,
            scope: record.scope.clone(),
            parent: record.parent,
            ephemeral_batch: record.ephemeral_batch,
            ..Default::default()
        };
        let original = std::mem::replace(
            state
                .owners
                .get_mut(&binding.owner)
                .unwrap()
                .requests
                .get_mut(&binding.request)
                .unwrap(),
            shell,
        );
        let mut retired = Disposals::default();
        for entry in original.operations.values() {
            let job = state.remove_job(entry.job).unwrap();
            retired.job(state, job);
        }
        retired.request(state, binding, original);
        return retired;
    }
    let record = state
        .owners
        .get_mut(&binding.owner)
        .unwrap()
        .requests
        .get_mut(&binding.request)
        .unwrap();
    let parent = record.parent;
    let ephemeral_batch = record.ephemeral_batch;
    let newly_released = !record.released;
    record.released = true;
    if let Some(scope) = &record.scope {
        scope.release();
    }
    let mut retired = Disposals::default();
    let scope = state.owners.get_mut(&binding.owner).unwrap();
    scope.unreleased -= usize::from(newly_released);
    if scope.closed() {
        // Closed identities never reopen: remove just this request, without
        // compacting/dropping the owner's entire tombstone map under one lock.
        scope.requests.remove(&binding.request);
        request_children::forget_ephemeral_child(scope, binding.request, parent, ephemeral_batch);
        state.requests -= 1;
        if !scope.draining
            && scope.inflight_disposals == 0
            && scope.requests.is_empty()
            && scope.retired_ranges.is_empty()
        {
            state.owners.remove(&binding.owner);
        }
        if let Some(parent) = parent {
            retired.extend(reap_request(
                state,
                Binding {
                    owner: binding.owner,
                    request: parent},
            ));
        }
        return retired;
    }
    scope.requests.remove(&binding.request);
    request_children::forget_ephemeral_child(scope, binding.request, parent, ephemeral_batch);
    state.requests -= 1;
    let prior = scope.retired_ranges.len();
    scope.retire(binding.request);
    // The existing request-record budget charges live entries plus compressed
    // retired intervals. A long-lived model grant costs one live entry, not a
    // tombstone per later business request. Sparse adversarial gaps stay bounded.
    state.requests = state.requests - prior + scope.retired_ranges.len();
    if let Some(parent) = parent {
        retired.extend(reap_request(
            state,
            Binding {
                owner: binding.owner,
                request: parent},
        ));
    }
    retired
}

/// One request (at most 16384 operations) per lock acquisition, rotating owners.
/// Keeping a draining owner until its queue entry is consumed bounds the drain
/// queue by the existing owner limit, even if IO completion wins the race.
type Reclaimed = Disposals;
pub(super) fn drain_one(state: &mut State) -> Option<Reclaimed> {
    use std::ops::Bound::{Excluded, Unbounded};
    let owner = state.closing.pop_front()?;
    let resources = state.owners.get_mut(&owner).unwrap().resources.take();
    let scope = &state.owners[&owner];
    let request = scope
        .requests
        .range((Excluded(scope.drain_after), Unbounded))
        .next()
        .map(|(&id, _)| id);
    let mut pending = Disposals::default();
    let mut retired = Disposals::default();
    if let Some(resources) = resources {
        retired.resources(state, owner, resources);
    }
    if let Some(request) = request {
        // Revisit this drain turn after the aggregate owner payload is gone.
        if state.owners[&owner].inflight_disposals != 0 {
            retired.hold(state, Some(Binding { owner, request }));
        }
        let scope = state.owners.get_mut(&owner).unwrap();
        scope.drain_after = request;
        let record = scope.requests.get_mut(&request).unwrap();
        record.cancelled = true;
        record.releasing = true;
        if let Some(scope) = &record.scope {
            scope.cancel();
        }
        let ids = record
            .operations
            .values()
            .map(|entry| entry.job)
            .collect::<Vec<_>>();
        pending = cancel_jobs(state, &ids);
        retired.extend(reap_request(state, Binding { owner, request }));
    } else if state
        .owners
        .get_mut(&owner)
        .unwrap()
        .retired_ranges
        .pop_first()
        .is_some()
    {
        state.requests -= 1;
    }
    let scope = state.owners.get_mut(&owner).unwrap();
    if scope
        .requests
        .range((Excluded(scope.drain_after), Unbounded))
        .next()
        .is_some()
        || !scope.retired_ranges.is_empty()
    {
        state.closing.push_back(owner);
    } else {
        scope.draining = false;
        if scope.inflight_disposals == 0
            && scope.requests.is_empty()
            && scope.retired_ranges.is_empty()
        {
            state.owners.remove(&owner);
        }
    }
    retired.extend(pending);
    Some(retired)
}

/// Idempotent nonblocking shutdown submission. Native grants must stay queued:
/// cancel is a request to their physical fence, never permission to drop it.
pub(in crate::global_param::transfers) fn stop(shared: &Shared) {
    let retired = {
        let mut state = shared.state.lock();
        if state.stopping {
            return;
        }
        state.stopping = true;
        shared.stopping_hint.store(true, Ordering::Release);
        let owners: Vec<_> = state.owners.keys().copied().collect();
        for id in owners {
            let owner = state.owners.get_mut(&id).unwrap();
            owner.closed.store(true, Ordering::Release);
            if !owner.draining {
                owner.draining = true;
                state.closing.push_back(id);
            }
        }
        let ids = state.jobs.keys().copied().collect::<Vec<_>>();
        cancel_jobs(&mut state, &ids)
    };
    retired.dispose(shared);
    shared.events.notify();
    shared.events.notify_workers_all();
    shared.owner_ready.notify_one();
}

// Readiness permits reporting a drained failure, never publishing retirement.
// A failed shell remains in the original ledger after its payloads are gone.
pub(super) fn shutdown_disposals_ready(state: &State) -> bool {
    state.stopping
        && state.closing.is_empty()
        && state.active == 0
        && state.queue.is_empty()
        && state.owners.values().all(|owner| {
            owner.inflight_disposals == 0
                && owner.requests.values().all(|request| {
                    request.inflight_disposals == 0
                        && (!request.reclaiming || request.reclaim_failed)
                })
        })
}

pub(in crate::global_param::transfers) async fn drain(shared: Arc<Shared>) -> Result<()> {
    let mut next_sweep = Instant::now() + SWEEP_INTERVAL;
    loop {
        let (idle, disposal_wait) = {
            let state = shared.state.lock();
            (
                state.closing.is_empty() && !shutdown_disposals_ready(&state),
                state.stopping
                    && state.closing.is_empty()
                    && state.active == 0
                    && state.queue.is_empty()
                    && !shutdown_disposals_ready(&state),
            )
        };
        if idle && (disposal_wait || Instant::now() < next_sweep) {
            let wait = shared.clone();
            omni_native_runtime::io::observe(
                async move {
                    let notified = wait.owner_ready.notified();
                    let mut notified = std::pin::pin!(notified);
                    notified.as_mut().enable();
                    let idle = {
                        let state = wait.state.lock();
                        state.closing.is_empty() && !shutdown_disposals_ready(&state)
                    };
                    if idle {
                        notified.await;
                    }
                },
                if disposal_wait {
                    None
                } else {
                    Some(next_sweep.saturating_duration_since(Instant::now()))
                },
            )
            .await?;
            #[cfg(test)]
            shared
                .owner_drain_stats
                .wakes
                .fetch_add(1, Ordering::Relaxed);
        }
        // A notification is a readiness hint, not owner work or a sweep tick.
        // Recheck the canonical ledger and retain the same sweep deadline when
        // an unrelated completion or stale Notify permit wakes this observer.
        let retired = {
            let mut state = shared.state.lock();
            drain_one(&mut state)
        };
        let changed = retired.is_some();
        if changed {
            #[cfg(test)]
            shared
                .owner_drain_stats
                .owner_turns
                .fetch_add(1, Ordering::Relaxed);
        }
        if let Some(retired) = retired {
            retired.dispose(&shared);
            shared.events.notify();
        }
        let drained = shutdown_disposals_ready(&shared.state.lock());
        let now = Instant::now();
        let due = now >= next_sweep;
        if due {
            next_sweep = now + SWEEP_INTERVAL;
        }
        if changed || due || drained {
            // Closing an owner still reaps immediately. Ordinary completions
            // neither advance nor postpone the original 50 ms staged sweep.
            #[cfg(test)]
            shared
                .owner_drain_stats
                .sweeps
                .fetch_add(1, Ordering::Relaxed);
            if drained {
                if shared.state.lock().owners.values().any(|owner| {
                    owner
                        .requests
                        .values()
                        .any(|request| request.reclaim_failed)
                }) {
                    return Err(DataFlowError::Quarantined(
                        "original request resource release failed".into(),
                    ));
                }
                shared.store.drain_publications().await?;
                return Ok(());
            }
            let _ = shared.store.reap_publications().await;
        }
        if changed {
            omni_native_runtime::task::yield_once().await;
        }
    }
}

pub(super) fn retire_native_ready(
    state: &mut State,
    binding: Binding,
    operations: Vec<u64>,
) -> Result<(Disposals, bool)> {
    let request = binding.request;
    let record = state.owners[&binding.owner]
        .requests
        .get(&request)
        .ok_or_else(|| DataFlowError::NotFound("native ACK request".into()))?;
    let mut selected = operations.into_iter().collect::<HashSet<_>>();
    // Expand inside the original ledger. Failed/unknown auxiliary work is
    // never acknowledged merely because its resource owner is retired.
    for (&operation, entry) in &record.operations {
        let job = &state.jobs[&entry.job];
        if job
            .receipt_owner
            .is_some_and(|parent| selected.contains(&parent))
        {
            if job.progress() == Progress::Committed && !job.cancelled() && job.releasable() {
                selected.insert(operation);
            } else if !job.releasable() {
                return Err(DataFlowError::Busy(
                    "attached receipt is still physically active".into(),
                ));
            }
        }
    }
    let mut retired = record.retired_native.clone();
    let mut jobs = HashSet::new();
    let mut acknowledged = HashSet::new();
    let mut published_batch = false;
    for &operation in &selected {
        if retired
            .range(..=operation)
            .next_back()
            .is_some_and(|(_, (end, _))| operation <= *end)
        {
            continue;
        }
        let entry = record
            .operations
            .get(&operation)
            .ok_or_else(|| DataFlowError::NotFound("native ACK operation".into()))?;
        let job = &state.jobs[&entry.job];
        if let Some(parent) = job.receipt_owner {
            if record.operations.values().any(|entry| {
                let sibling = &state.jobs[&entry.job];
                sibling.receipt_owner == Some(parent) && !sibling.releasable()
            }) {
                return Err(DataFlowError::Busy(
                    "receipt attachment siblings still physically active".into(),
                ));
            }
            let parent_released = record
                .operations
                .get(&parent)
                .is_some_and(|entry| state.jobs[&entry.job].allocation_released)
                || record
                    .retired_native
                    .range(..=parent)
                    .next_back()
                    .is_some_and(|(_, (end, _))| parent <= *end);
            if job.progress() != Progress::Committed
                || job.cancelled()
                || (!selected.contains(&parent) && !parent_released)
            {
                return Err(DataFlowError::Busy(
                    "attached receipt requires successful completion and original owner retirement"
                        .into(),
                ));
            }
        }
        // Unknown physical completion is terminal for this observer. Keep
        // the original job/pins quarantined; a wait cannot turn it into ACK.
        if job.progress() == Progress::Quarantined {
            return Err(DataFlowError::Quarantined(
                "native ACK completion unknown".into(),
            ));
        }
        if !job.releasable() || (!job.receipt_retirable && job.progress() != Progress::Committed) {
            return Err(DataFlowError::Busy(
                "native ACK requires real successful completion".into(),
            ));
        }
        // This ACK does not stand in for allocations, snapshots, tensor
        // publications or failed/unknown native work.
        // Landing and remote-source reads retain their original IO fence.
        // Only their committed NativeRead outcome is a successful ACK;
        // allocating jobs and failed/cancelled work remain in the ledger.
        if !job.receipt_retirable
            && !job.native_read_committed()
            && job.frozen_ranges().is_err()
            && job.producer_group().is_err()
        {
            job.produced()?;
        }
        if let Ok(group) = job.producer_group() {
            // Preserve only the immutable receipt for producer-owned replay;
            // ACK still drops this job and its physical proof holders.
            let _ = group.binding.terminal.set(job.status());
            if group.producers.iter().any(|(_, rows)| !rows.rows.is_empty()) {
                published_batch = true;
            }
        }
        jobs.insert(entry.job);
        acknowledged.insert(operation);
        let private = job
            .produced()
            .is_ok_and(|pages| pages.rows.is_empty() && pages.selection.is_empty());
        let (mut start, mut end) = (operation, operation);
        if let Some((&a, &(b, kind))) = retired.range(..operation).next_back() {
            if kind == private && b.checked_add(1) == Some(operation) {
                start = a;
                retired.remove(&a);
            }
        }
        if let Some((&a, &(b, kind))) = retired.range(operation..).next() {
            if kind == private && end.checked_add(1) == Some(a) {
                end = b;
                retired.remove(&a);
            }
        }
        retired.insert(start, (end, private));
    }
    let folded = publication_context::prepare_retired_evidence(state, &jobs)?;
    // Each retired range replaces at least one acknowledged live entry.
    // The admission invariant therefore bounds this index without refusing
    // physical reclamation or merging any unacknowledged operation holes.
    debug_assert!(record.operations.len() - acknowledged.len() + retired.len() <= REQUEST_OPERATION_LIMIT);
    let request_jobs: Vec<_> = record.operations.values().map(|entry| entry.job).collect();
    publication_context::commit_retired_evidence(state, folded);
    for id in request_jobs {
        if let Some(pending) = state.jobs.get_mut(&id).unwrap().pending.as_mut() {
            pending.after.retain(|dependency| !jobs.contains(dependency));
        }
    }
    let mut garbage = Disposals::default();
    let record = state
        .owners
        .get_mut(&binding.owner)
        .unwrap()
        .requests
        .get_mut(&request)
        .unwrap();
    record.retired_native = retired;
    for operation in acknowledged {
        if let Some(entry) = record.operations.remove(&operation) {
            garbage.entry(entry);
        }
        record.serving_borrows.remove(&operation);
    }
    for id in jobs {
        let job = state.remove_job(id).unwrap();
        garbage.job(state, job);
    }
    Ok((garbage, published_batch))
}

/// A dead local handoff consumer retires only its own completed operation.
/// Called at owner exit or actual worker completion, never by a periodic scan.
pub(in crate::global_param::transfers) fn reap_consumer(state: &mut State, id: u64) -> Disposals {
    let Some(job) = state.jobs.get_mut(&id) else {
        return Disposals::default();
    };
    if !job.consumer_closed() || !job.releasable() {
        return Disposals::default();
    }
    let Some(binding) = job.binding else {
        return Disposals::default();
    };
    job.receipt_retirable = true;
    let operation = state.owners[&binding.owner].requests[&binding.request]
        .operations
        .iter()
        .find(|(_, entry)| entry.job == id)
        .map(|(&operation, _)| operation);
    operation
        .and_then(|operation| retire_native_ready(state, binding, vec![operation]).ok().map(|(disposals, _)| disposals))
        .unwrap_or_default()
}
