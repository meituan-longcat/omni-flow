//! Disposable demand-snapshot & prefix capacity hints used by scheduler
//! selection (`worker.rs`). Never owns slots, admission, or IO fences.
use super::*;
use super::worker::{allocation_fifo_indices, allocation_fifo_indices_factored};
use crate::global_param::limits::DEFAULT_PAGE_WAVE as MAX_WAVE;
use crate::diagnostics::Timer as HistoryTimer;

// This is a disposable scheduling hint over the original jobs. No slots,
// admission or IO ownership are acquired here. Real reservation remains atomic.
pub(super) struct AllocationDemandSnapshot {
    pub(super) jobs: Vec<u64>,
    pub(super) needs: HashMap<crate::memory::Location, (usize, usize)>,
    pub(super) partition: Option<Vec<AllocationDemandJob>>,
}

#[derive(Clone)]
pub(super) struct AllocationDemandJob {
    pub(super) id: u64,
    executing: bool,
    growth: bool,
    plan: Option<usize>,
    pub(super) needs: Arc<[(crate::memory::Location, usize, usize)]>,
    pub(super) pools: Arc<[crate::memory::Location]>,
    fifo_indices: Vec<usize>,
}

impl AllocationDemandJob {
    fn capture(id: u64, job: &Job, state: &State) -> Option<Self> {
        Self::capture_with_fifo::<true>(id, job, state)
    }
    fn capture_with_fifo<const FACTORED: bool>(id: u64, job: &Job, state: &State) -> Option<Self> {
        let plan = match job.pending.as_ref().map(|pending| &pending.plan) {
            Some(WorkPlan::Allocation(work)) => Some(
                (&*work.plan as *const crate::global_param::allocation_group::AllocationGroup)
                    as usize,
            ),
            None => None,
            _ => return None,
        };
        Some(Self {
            id,
            executing: state.executing_ids.contains(&id),
            growth: job.allocation_growth,
            plan,
            needs: job.allocation_write_needs.clone()?,
            pools: job.allocation_pools.clone(),
            fifo_indices: allocation_fifo_indices_factored::<FACTORED>(job).collect(),
        })
    }
    fn matches(&self, job: &Job, state: &State) -> bool {
        self.executing == state.executing_ids.contains(&self.id)
            && self.growth == job.allocation_growth
            && self.plan
                == match job.pending.as_ref().map(|pending| &pending.plan) {
                    Some(WorkPlan::Allocation(work)) => Some(
                        (&*work.plan
                            as *const crate::global_param::allocation_group::AllocationGroup)
                            as usize,
                    ),
                    None => None,
                    _ => return false,
                }
            && job
                .allocation_write_needs
                .as_ref()
                .is_some_and(|needs| Arc::ptr_eq(needs, &self.needs))
            && Arc::ptr_eq(&job.allocation_pools, &self.pools)
            && allocation_fifo_indices(job).eq(self.fifo_indices.iter().copied())
    }
}

pub(super) struct AllocationCapacityHint {
    demand: AllocationDemandSnapshot,
    pub(super) permitted: HashSet<u64>,
    #[cfg(test)]
    pub(super) whole: Option<HashSet<crate::memory::Location>>,
}

pub(super) fn unfinished_allocation(job: &Job) -> bool {
    !job.allocation_pools.is_empty()
        && !job.progress().terminal()
        && job.progress() != Progress::Quarantined
}

impl AllocationDemandSnapshot {
    pub(super) fn capture(state: &State) -> Option<Self> {
        let timer = HistoryTimer::sync(0, 0, "mm.hint.capture");
        let mut jobs = Vec::new();
        let mut needs: HashMap<_, _, ahash::RandomState> = HashMap::default();
        let mut partition = Vec::new();
        for (id, job) in state.execution_jobs() {
            if !unfinished_allocation(job) {
                continue;
            }
            jobs.push(*id);
            partition.push(AllocationDemandJob::capture(*id, job, state)?);
            for (pool, bytes, count) in job.allocation_write_needs.as_ref()?.iter() {
                let entry = needs.entry(pool).or_insert((*bytes, 0usize));
                if entry.0 != *bytes {
                    return None;
                }
                entry.1 = entry.1.checked_add(*count)?;
            }
        }
        jobs.sort_unstable();
        timer
            .with_counts(
                state.queue.len() + state.executing_ids.len(),
                jobs.len(),
                state.queue.len() + state.executing_ids.len() - jobs.len(),
            )
            .finish(true);
        partition.sort_unstable_by_key(|job| job.id);
        Some(Self {
            jobs,
            needs: needs
                .into_iter()
                .map(|(pool, need)| (pool.clone(), need))
                .collect(),
            partition: Some(partition),
        })
    }

    #[cfg(test)]
    pub(super) fn capture_owned_keys_reference(state: &State) -> Option<Self> {
        let timer = HistoryTimer::sync(0, 0, "mm.hint.capture");
        let mut jobs = Vec::new();
        let mut needs = HashMap::new();
        let mut partition = Vec::new();
        for (id, job) in state.execution_jobs() {
            if !unfinished_allocation(job) {
                continue;
            }
            jobs.push(*id);
            partition.push(AllocationDemandJob::capture_with_fifo::<false>(
                *id, job, state,
            )?);
            for (pool, bytes, count) in job.allocation_write_needs.as_ref()?.iter() {
                let entry = needs.entry(pool.clone()).or_insert((*bytes, 0usize));
                if entry.0 != *bytes {
                    return None;
                }
                entry.1 = entry.1.checked_add(*count)?;
            }
        }
        jobs.sort_unstable();
        timer
            .with_counts(
                state.queue.len() + state.executing_ids.len(),
                jobs.len(),
                state.queue.len() + state.executing_ids.len() - jobs.len(),
            )
            .finish(true);
        partition.sort_unstable_by_key(|job| job.id);
        Some(Self {
            jobs,
            needs,
            partition: Some(partition),
        })
    }

    // Unique monotonic job IDs cannot be reused. Each cached demand is an
    // immutable projection of that original plan, even while it is running.
    // Prefix budgets additionally require the exact queued/executing
    // partition, original plan and growth/FIFO ordering. A launch or parked
    // ticket change invalidates the sample even when total demand is unchanged.
    // Cancellation conservatively retains the original unfinished demand.
    pub(super) fn valid(&self, state: &State) -> bool {
        let timer = HistoryTimer::sync(0, 0, "mm.hint.valid");
        let mut count = 0;
        let mut scanned = 0;
        for (id, job) in state.execution_jobs() {
            scanned += 1;
            if !unfinished_allocation(job) {
                continue;
            }
            let valid = self.jobs.binary_search(id).ok().is_some_and(|index| {
                self.partition
                    .as_ref()
                    .is_none_or(|partition| partition[index].matches(job, state))
            });
            if !valid {
                timer.with_counts(scanned, count, 1).finish(false);
                return false;
            }
            count += 1;
        }
        let valid = count == self.jobs.len();
        timer
            .with_counts(scanned, count, usize::from(!valid))
            .finish(valid);
        valid
    }

    #[cfg(test)]
    pub(super) fn capture_whole_for_test(state: &State) -> Option<Self> {
        let timer = HistoryTimer::sync(0, 0, "mm.hint.capture");
        let mut jobs = Vec::new();
        let mut needs = HashMap::new();
        for (id, job) in state.execution_jobs() {
            if !unfinished_allocation(job) {
                continue;
            }
            jobs.push(*id);
            for (pool, bytes, count) in job.allocation_write_needs.as_ref()?.iter() {
                let entry = needs.entry(pool.clone()).or_insert((*bytes, 0usize));
                if entry.0 != *bytes {
                    return None;
                }
                entry.1 = entry.1.checked_add(*count)?;
            }
        }
        jobs.sort_unstable();
        timer
            .with_counts(
                state.queue.len() + state.executing_ids.len(),
                jobs.len(),
                state.queue.len() + state.executing_ids.len() - jobs.len(),
            )
            .finish(true);
        Some(Self {
            jobs,
            needs,
            partition: None,
        })
    }

    #[cfg(test)]
    pub(super) fn capture_retained_for_test(state: &State) -> Option<Self> {
        let timer = HistoryTimer::sync(0, 0, "mm.hint.capture");
        let mut jobs = Vec::new();
        let mut needs = HashMap::new();
        for (id, job) in &state.jobs {
            if !unfinished_allocation(job) {
                continue;
            }
            jobs.push(*id);
            for (pool, bytes, count) in job.allocation_write_needs.as_ref()?.iter() {
                let entry = needs.entry(pool.clone()).or_insert((*bytes, 0usize));
                if entry.0 != *bytes {
                    return None;
                }
                entry.1 = entry.1.checked_add(*count)?;
            }
        }
        jobs.sort_unstable();
        timer
            .with_counts(state.jobs.len(), jobs.len(), state.jobs.len() - jobs.len())
            .finish(true);
        Some(Self {
            jobs,
            needs,
            partition: None,
        })
    }

    #[cfg(test)]
    pub(super) fn valid_whole_for_test(&self, state: &State) -> bool {
        let timer = HistoryTimer::sync(0, 0, "mm.hint.valid");
        let mut count = 0;
        let mut scanned = 0;
        for (id, job) in state.execution_jobs() {
            scanned += 1;
            if !unfinished_allocation(job) {
                continue;
            }
            if self.jobs.binary_search(id).is_err() {
                timer.with_counts(scanned, count, 1).finish(false);
                return false;
            }
            count += 1;
        }
        let valid = count == self.jobs.len();
        timer
            .with_counts(scanned, count, usize::from(!valid))
            .finish(valid);
        valid
    }

    #[cfg(test)]
    pub(super) fn valid_retained_for_test(&self, state: &State) -> bool {
        let timer = HistoryTimer::sync(0, 0, "mm.hint.valid");
        let mut count = 0;
        let mut scanned = 0;
        for (id, job) in &state.jobs {
            scanned += 1;
            if !unfinished_allocation(job) {
                continue;
            }
            if self.jobs.binary_search(id).is_err() {
                timer.with_counts(scanned, count, 1).finish(false);
                return false;
            }
            count += 1;
        }
        let valid = count == self.jobs.len();
        timer
            .with_counts(scanned, count, usize::from(!valid))
            .finish(valid);
        valid
    }

    fn sample_budgets(&self, store: &ReplicaStore) -> HashMap<crate::memory::Location, Option<usize>, ahash::RandomState> {
        let mut budgets: HashMap<crate::memory::Location, Option<usize>, ahash::RandomState> =
            HashMap::with_capacity_and_hasher(self.needs.len(), ahash::RandomState::new());
        let mut aligned_available: HashMap<crate::memory::Location, Option<usize>, ahash::RandomState> =
            HashMap::default();
        for (pool, (bytes, needed)) in &self.needs {
            if budgets.contains_key(pool) {
                continue;
            }
            let timer = HistoryTimer::sync(0, 0, "mm.hint.pool");
            let usage = store.pool_usage(pool).ok();
            let sufficient = usage
                .as_ref()
                .is_some_and(|usage| usage.page_bytes == *bytes && usage.available >= *needed);
            timer
                .with_counts(self.jobs.len(), *needed, usize::from(!sufficient))
                .finish_capacity(pool, *bytes, *needed, usage.as_ref(), sufficient);
            let available = usage
                .as_ref()
                .filter(|usage| usage.page_bytes == *bytes)
                .map(|usage| usage.available);
            budgets.insert(pool.clone(), available);
            // Aligned group members share one SlotOwner and identical available
            // slot counts. Populate sibling pools in the same sample without
            // re-acquiring the same SlotOwner lock 60 times when page_bytes matches.
            if let Some(avail) = available {
                if let Ok(members) = store.aligned_locations(pool) {
                    if members.len() > 1 {
                        for member in members {
                            if member != *pool {
                                if let Some((m_bytes, _)) = self.needs.get(&member) {
                                    if *m_bytes == *bytes {
                                        aligned_available.entry(member).or_insert(Some(avail));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        for (member, avail) in aligned_available {
            budgets.entry(member).or_insert(avail);
        }
        budgets
    }

    pub(super) fn sample(self, store: &ReplicaStore) -> AllocationCapacityHint {
        let mut budgets = self.sample_budgets(store);
        let mut permitted = HashSet::with_capacity(self.jobs.len().min(MAX_WAVE));
        if let Some(partition) = &self.partition {
            // Executing jobs can already own part of their demand. Deduct the
            // full original amount again: this deliberately underestimates
            // capacity instead of predicting when their real reservation ends.
            for job in partition.iter().filter(|job| job.executing) {
                for (pool, _, needed) in job.needs.iter() {
                    if let Some(available) = budgets.get_mut(pool) {
                        *available = available.and_then(|n| n.checked_sub(*needed));
                    }
                }
            }
            let mut queued = partition
                .iter()
                .filter(|job| !job.executing)
                .collect::<Vec<_>>();
            queued.sort_unstable_by_key(|job| (if job.growth { 1u8 } else { 2u8 }, job.id));
            let mut blocked: HashSet<&crate::memory::Location, ahash::RandomState> = HashSet::default();
            for job in queued.into_iter().take(MAX_WAVE) {
                // Every target pool must fit together. A failed older group
                // blocks only its original FIFO pools, preserving independent
                // pool progress and the parked-SSD/free-Host holder contract.
                let fits = !job
                    .fifo_indices
                    .iter()
                    .any(|index| blocked.contains(&job.pools[*index]))
                    && job.needs.iter().all(|(pool, _, needed)| {
                        budgets
                            .get(pool)
                            .and_then(|n| *n)
                            .is_some_and(|available| available >= *needed)
                    });
                if fits {
                    for (pool, _, needed) in job.needs.iter() {
                        let available = budgets
                            .get_mut(pool)
                            .expect("validated budget pool")
                            .as_mut()
                            .expect("validated budget geometry");
                        *available -= *needed;
                    }
                    permitted.insert(job.id);
                } else {
                    blocked.extend(job.fifo_indices.iter().map(|index| &job.pools[*index]));
                }
            }
        }
        AllocationCapacityHint {
            demand: self,
            permitted,
            #[cfg(test)]
            whole: None,
        }
    }

    // Exact previous whole-set predicate for controlled test-only A/B. This
    // observation never substitutes for the production reservation authority.
    #[cfg(test)]
    pub(super) fn sample_whole_for_test(self, store: &ReplicaStore) -> AllocationCapacityHint {
        let sufficient = self
            .needs
            .iter()
            .filter_map(|(pool, (bytes, needed))| {
                let timer = HistoryTimer::sync(0, 0, "mm.hint.pool");
                let usage = store.pool_usage(pool).ok();
                let sufficient = usage
                    .as_ref()
                    .is_some_and(|usage| usage.page_bytes == *bytes && usage.available >= *needed);
                timer
                    .with_counts(self.jobs.len(), *needed, usize::from(!sufficient))
                    .finish_capacity(pool, *bytes, *needed, usage.as_ref(), sufficient);
                sufficient.then(|| pool.clone())
            })
            .collect();
        AllocationCapacityHint {
            demand: self,
            permitted: HashSet::new(),
            whole: Some(sufficient),
        }
    }

}

impl AllocationCapacityHint {
    pub(super) fn valid(&self, state: &State) -> bool {
        #[cfg(test)]
        if self.whole.is_some() {
            return self.demand.valid_whole_for_test(state);
        }
        self.demand.valid(state)
    }

    pub(super) fn permits(&self, id: u64, _job: &Job) -> bool {
        #[cfg(test)]
        if let Some(sufficient) = &self.whole {
            return !_job.allocation_pools.is_empty()
                && _job
                    .allocation_pools
                    .iter()
                    .all(|pool| sufficient.contains(pool));
        }
        self.permitted.contains(&id)
    }

    pub(super) fn usable(&self) -> bool {
        #[cfg(test)]
        if let Some(sufficient) = &self.whole {
            return !sufficient.is_empty();
        }
        !self.permitted.is_empty()
    }

    /// Advance a validated prefix hint in-place when one of its already-permitted
    /// queued jobs transitions to `executing`. The launched job's full demand was
    /// already deducted during `sample()`, so remaining permitted successors remain
    /// conservatively bounded without re-acquiring pool locks.
    pub(super) fn note_launched(&mut self, id: u64) -> bool {
        if !self.permitted.remove(&id) {
            return false;
        }
        if let Some(partition) = self.demand.partition.as_mut() {
            if let Ok(index) = self.demand.jobs.binary_search(&id) {
                partition[index].executing = true;
                partition[index].plan = None;
                return true;
            }
        }
        false
    }
}
