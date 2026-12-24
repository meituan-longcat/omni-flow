//! Slot-range geometry normalization, domain projection, and preparation
//! binding/rebinding helpers extracted from `publication_context.rs`.
//! Keeps geometric indexing isolated from context lifecycle and completion logic.

use super::*;
use crate::global_param::limits::{
    DEFAULT_TABLE_LIMIT as MAX_PUBLICATION_EXTENTS,
    MAX_PUBLICATION_GEOMETRY_ROWS,
};

/// Original allocation capability geometry. This is never completion evidence;
/// publication supplies a separately validated actual content interval.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicationSlotRange {
    pub allocation: PublicationAllocation,
    pub participant: crate::global_param::request_refs::RankComponent,
    pub branch: u64,
    pub index: usize,
    pub range: PublicationRange,
}

pub(super) fn same_slot_domain(a: &PublicationSlotRange, b: &PublicationSlotRange) -> bool {
    a.allocation == b.allocation
        && a.participant == b.participant
        && a.branch == b.branch
        && a.index == b.index
        && a.range.domain.kind == b.range.domain.kind
        && a.range.domain.resource == b.range.domain.resource
        && a.range.domain.component == b.range.domain.component
        && a.range.domain.rank == b.range.domain.rank
}

// Transient borrowed keys only; the original Job vector remains authoritative.
// Identity and interval intentionally do not participate in replacement.
pub(super) fn slot_domain_key(
    row: &PublicationSlotRange,
) -> (
    PublicationAllocation,
    crate::global_param::request_refs::RankComponent,
    u64,
    usize,
    PublicationKind,
    &str,
    &str,
    u32,
) {
    (
        row.allocation,
        row.participant,
        row.branch,
        row.index,
        row.range.domain.kind,
        &row.range.domain.resource,
        &row.range.domain.component,
        row.range.domain.rank,
    )
}

pub(super) fn merge_preparation_geometry(
    old: &[PublicationSlotRange],
    incoming: &[&PublicationSlotRange],
    normalize_old: bool,
) -> Result<Vec<PublicationSlotRange>> {
    let mut rows = Vec::with_capacity(
        old.len()
            .saturating_add(incoming.len())
            .min(MAX_PUBLICATION_GEOMETRY_ROWS),
    );
    let mut retain = |row: &PublicationSlotRange| {
        let mut retained = row.clone();
        if normalize_old {
            retained.range.domain.identity = None;
        }
        rows.push(retained);
    };
    match incoming {
        [] => {
            for row in old {
                retain(row);
            }
            return Ok(rows);
        }
        [only] => {
            // Every retained old row differs in the replacement key, so it
            // cannot equal this normalized row. No dedup index is necessary.
            for row in old.iter().filter(|row| !same_slot_domain(row, only)) {
                retain(row);
            }
            let mut added = (*only).clone();
            added.range.domain.identity = None;
            rows.push(added);
            if rows.len() > MAX_PUBLICATION_GEOMETRY_ROWS {
                return Err(DataFlowError::Exhausted("allocation geometry bound".into()));
            }
            return Ok(rows);
        }
        _ => {}
    }
    if !old.is_empty() {
        let mut replacing = ahash::AHashSet::with_capacity(incoming.len());
        for row in incoming {
            replacing.insert(slot_domain_key(row));
        }
        for row in old
            .iter()
            .filter(|row| !replacing.contains(&slot_domain_key(row)))
        {
            retain(row);
        }
    }
    // Replacement removed every old row sharing an incoming key. Thus no
    // retained old row can equal an incoming row, regardless of identity or
    // extent; only incoming duplicates need indexing. Old duplicates survive.
    let mut seen = ahash::AHashSet::with_capacity(incoming.len());
    for row in incoming {
        if seen.insert((slot_domain_key(row), row.range.start, row.range.end)) {
            let mut added = (*row).clone();
            added.range.domain.identity = None;
            rows.push(added);
        }
        if rows.len() > MAX_PUBLICATION_GEOMETRY_ROWS {
            return Err(DataFlowError::Exhausted("allocation geometry bound".into()));
        }
    }
    Ok(rows)
}

pub(super) fn merge_preparation_geometry_owned(
    old: &[PublicationSlotRange],
    incoming: Vec<PublicationSlotRange>,
    normalize_old: bool,
) -> Result<Vec<PublicationSlotRange>> {
    if old.is_empty() && incoming.len() <= MAX_PUBLICATION_GEOMETRY_ROWS {
        let mut keep = Vec::with_capacity(incoming.len());
        let mut seen = ahash::AHashSet::with_capacity(incoming.len());
        for row in &incoming {
            keep.push(seen.insert((slot_domain_key(row), row.range.start, row.range.end)));
        }
        drop(seen);
        let mut rows = Vec::with_capacity(incoming.len());
        for (mut row, retained) in incoming.into_iter().zip(keep) {
            if retained {
                row.range.domain.identity = None;
                rows.push(row);
            }
        }
        return Ok(rows);
    }
    let refs: Vec<&PublicationSlotRange> = incoming.iter().collect();
    merge_preparation_geometry(old, &refs, normalize_old)
}

pub(super) fn project_slot_domains(
    rows: &[PublicationSlotRange],
    canonical: &PublicationContextDeclaration,
) -> Result<Vec<PublicationSlotRange>> {
    project_borrowed_slot_domains(rows.iter(), canonical)
}

pub(super) fn project_borrowed_slot_domains<'a>(
    rows: impl IntoIterator<Item = &'a PublicationSlotRange>,
    canonical: &PublicationContextDeclaration,
) -> Result<Vec<PublicationSlotRange>> {
    // A borrowed per-call index projects the immutable declaration; it owns no
    // resource state. Preserve the first matching domain in lane order, exactly
    // as the linear lookup, including its original publication identity.
    let mut domains = ahash::AHashMap::with_capacity(
        canonical.lanes.iter().map(|lane| lane.domains.len()).sum(),
    );
    for domain in canonical.lanes.iter().flat_map(|lane| &lane.domains) {
        domains
            .entry((
                domain.kind,
                domain.resource.as_str(),
                domain.component.as_str(),
                domain.rank,
            ))
            .or_insert(domain);
    }
    rows.into_iter()
        .map(|row| {
            let source = &row.range.domain;
            let domain = domains
                .get(&(
                    source.kind,
                    source.resource.as_str(),
                    source.component.as_str(),
                    source.rank,
                ))
                .ok_or_else(|| invalid("allocation geometry domain absent from current context"))?;
            // Copy the scalar geometry and clone only the selected domain. Cloning
            // the old domain first would allocate strings that are immediately lost.
            Ok(PublicationSlotRange {
                allocation: row.allocation,
                participant: row.participant,
                branch: row.branch,
                index: row.index,
                range: PublicationRange {
                    domain: (**domain).clone(),
                    start: row.range.start,
                    end: row.range.end,
                },
            })
        })
        .collect()
}

impl PhysicalTransfers {
    pub(crate) fn rebind_existing_slot_ranges(
        &self,
        owner: OwnerToken,
        request: u64,
        reference: PublicationContextRef,
        allocations: &[PublicationAllocation],
    ) -> Result<()> {
        let mut state = self.shared.state.lock();
        self.check_owner(&state, owner)?;
        if reference.owner != owner || reference.request != request {
            return Err(invalid("existing geometry scope"));
        }
        let value = context(&state, reference)?;
        let canonical = value
            .canonical
            .as_ref()
            .ok_or_else(|| DataFlowError::Busy("publication source binding incomplete".into()))?;
        let mut rows = Vec::new();
        let mut registered_layout = true;
        for allocation in allocations {
            if allocation.request != request || !value.allocations.contains(allocation) {
                return Err(invalid("existing geometry allocation not admitted"));
            }
            let id = operation_job(&state, owner, request, allocation.operation)?;
            let original = &state.jobs[&id];
            let slots = &original.publication_slots;
            if slots.is_empty() {
                return Err(DataFlowError::Stale(
                    "existing allocation has no registered logical geometry".into(),
                ));
            }
            // Allocation layout writes go through merge_preparation_geometry:
            // normalized identities, unique rows and one original allocation.
            // Other producer snapshots retain the full ordinary merge contract.
            registered_layout &= original.allocation_scope.is_some()
                && slots
                    .iter()
                    .all(|row| row.allocation == *allocation && row.range.domain.identity.is_none());
            rows.extend(project_slot_domains(slots, canonical)?);
        }
        // Projection and all live mutation checks share this lock, so the
        // registered source cannot change between observation and attachment.
        // Rebinding that exact layout needs no merge or rewrite of its owner.
        let result = self.bind_preparation_slot_ranges_locked(
            &mut state,
            owner,
            request,
            reference,
            &rows,
            true,
            registered_layout,
        );
        drop(state); // projected strings are freed outside the scheduler lock
        result
    }

    /// Original allocation layout, independent of an invocation's publication
    /// identity. Only preparation code with a validated registered schema calls
    /// this; these rows are capabilities, never committed coverage.
    #[cfg(test)]
    pub(super) fn bind_preparation_geometry_runlength(
        &self,
        owner: OwnerToken,
        request: u64,
        ranges: Vec<PublicationSlotRange>,
    ) -> Result<()> {
        if ranges.len() > MAX_PUBLICATION_GEOMETRY_ROWS {
            return Err(invalid("allocation geometry bound"));
        }
        let mut state = self.shared.state.lock();
        self.check_owner(&state, owner)?;
        let mut previous: Option<(u64, u64, &Job)> = None;
        let mut incoming = BTreeMap::<u64, Vec<&PublicationSlotRange>>::new();
        for range in &ranges {
            if range.allocation.request != request
                || range.range.start >= range.range.end
                || range.participant.rank != range.range.domain.rank
            {
                return Err(invalid("allocation geometry scope/extent"));
            }
            let operation = range.allocation.operation;
            let id = if let Some((_, id, job)) = previous.filter(|(old, _, _)| *old == operation) {
                job.allocation_scope.as_ref().unwrap().check()?;
                if job.cancelled() {
                    return Err(DataFlowError::Stale("geometry allocation scope closed".into()));
                }
                id
            } else {
                let id = operation_job(&state, owner, request, operation)?;
                let job = &state.jobs[&id];
                let scope = job
                    .allocation_scope
                    .as_ref()
                    .ok_or_else(|| invalid("geometry requires original allocation"))?;
                scope.check()?;
                if scope.owner() != owner
                    || scope.request() != request
                    || job.cancelled()
                    || job.allocation_released
                {
                    return Err(DataFlowError::Stale("geometry allocation scope closed".into()));
                }
                previous = Some((operation, id, job));
                id
            };
            incoming.entry(id).or_default().push(range);
        }
        let updates = incoming
            .into_iter()
            .map(|(id, rows)| {
                merge_preparation_geometry(&state.jobs[&id].publication_slots, &rows, false)
                    .map(|merged| (id, merged))
            })
            .collect::<Result<Vec<_>>>()?;
        for (id, rows) in updates {
            state.jobs.get_mut(&id).unwrap().publication_slots = rows;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn bind_preparation_geometry_map(
        &self,
        owner: OwnerToken,
        request: u64,
        ranges: Vec<PublicationSlotRange>,
    ) -> Result<()> {
        if ranges.len() > MAX_PUBLICATION_GEOMETRY_ROWS {
            return Err(invalid("allocation geometry bound"));
        }
        let mut state = self.shared.state.lock();
        self.check_owner(&state, owner)?;
        let mut validated = BTreeMap::new();
        let mut incoming = BTreeMap::<u64, Vec<&PublicationSlotRange>>::new();
        for range in &ranges {
            if range.allocation.request != request
                || range.range.start >= range.range.end
                || range.participant.rank != range.range.domain.rank
            {
                return Err(invalid("allocation geometry scope/extent"));
            }
            let id = match validated.entry(range.allocation.operation) {
                std::collections::btree_map::Entry::Occupied(entry) => {
                    let (id, job): &(u64, &Job) = entry.get();
                    job.allocation_scope.as_ref().unwrap().check()?;
                    if job.cancelled() {
                        return Err(DataFlowError::Stale("geometry allocation scope closed".into()));
                    }
                    *id
                }
                std::collections::btree_map::Entry::Vacant(entry) => {
                    let id = operation_job(&state, owner, request, range.allocation.operation)?;
                    let job = &state.jobs[&id];
                    let scope = job
                        .allocation_scope
                        .as_ref()
                        .ok_or_else(|| invalid("geometry requires original allocation"))?;
                    scope.check()?;
                    if scope.owner() != owner
                        || scope.request() != request
                        || job.cancelled()
                        || job.allocation_released
                    {
                        return Err(DataFlowError::Stale("geometry allocation scope closed".into()));
                    }
                    entry.insert((id, job));
                    id
                }
            };
            incoming.entry(id).or_default().push(range);
        }
        let updates = incoming
            .into_iter()
            .map(|(id, rows)| {
                merge_preparation_geometry(&state.jobs[&id].publication_slots, &rows, false)
                    .map(|merged| (id, merged))
            })
            .collect::<Result<Vec<_>>>()?;
        for (id, rows) in updates {
            state.jobs.get_mut(&id).unwrap().publication_slots = rows;
        }
        Ok(())
    }

    pub(crate) fn preparation_extension_origin(
        &self,
        owner: OwnerToken,
        request: u64,
        predecessor: PublicationAllocation,
        expected_domains: &[PublicationDomain],
        page_size: usize,
    ) -> Result<usize> {
        if predecessor.request != request || expected_domains.is_empty() || page_size == 0 {
            return Err(invalid("extension predecessor/domain/page size"));
        }
        let state = self.shared.state.lock();
        self.check_owner(&state, owner)?;
        let id = operation_job(&state, owner, request, predecessor.operation)?;
        let job = &state.jobs[&id];
        let scope = job
            .allocation_scope
            .as_ref()
            .ok_or_else(|| invalid("extension requires original allocation"))?;
        scope.check()?;
        if scope.owner() != owner
            || scope.request() != request
            || job.cancelled()
            || job.allocation_released
        {
            return Err(DataFlowError::Stale("extension predecessor closed".into()));
        }
        let mut common = None;
        for domain in expected_domains {
            if domain.kind != PublicationKind::Kv {
                return Err(invalid("extension requires token KV domains"));
            }
            let mut intervals = job
                .publication_extents
                .iter()
                .filter(|row| {
                    row.domain.kind == domain.kind
                        && row.domain.resource == domain.resource
                        && row.domain.component == domain.component
                        && row.domain.rank == domain.rank
                })
                .map(|row| (row.start, row.end))
                .collect::<Vec<_>>();
            if intervals.is_empty() {
                intervals = job
                    .publication_slots
                    .iter()
                    .filter(|row| {
                        row.range.domain.kind == domain.kind
                            && row.range.domain.resource == domain.resource
                            && row.range.domain.component == domain.component
                            && row.range.domain.rank == domain.rank
                    })
                    .map(|row| (row.range.start, row.range.end))
                    .collect();
            }
            intervals.sort_unstable();
            let Some(&(start, mut end)) = intervals.first() else {
                return Err(DataFlowError::Stale(
                    "extension predecessor lacks registered logical geometry".into(),
                ));
            };
            for &(next, last) in &intervals[1..] {
                if next > end {
                    return Err(invalid("extension predecessor logical gap"));
                }
                end = end.max(last);
            }
            if end % page_size as u64 != 0 {
                return Err(invalid("extension predecessor end is not page aligned"));
            }
            if common.is_some_and(|prior| prior != (start, end)) {
                return Err(invalid("extension predecessor domains disagree"));
            }
            common = Some((start, end));
        }
        usize::try_from(common.unwrap().1).map_err(|_| invalid("extension origin overflow"))
    }

    /// Immutable full token extent from the original allocation plan. Unlike
    /// writable-slot geometry it also represents all-read allocations. It is
    /// never used as successful publication coverage.
    pub(crate) fn bind_preparation_extents(
        &self,
        owner: OwnerToken,
        request: u64,
        allocation: PublicationAllocation,
        mut ranges: Vec<PublicationRange>,
    ) -> Result<()> {
        if allocation.request != request
            || ranges.is_empty()
            || ranges.len() > MAX_PUBLICATION_EXTENTS
        {
            return Err(invalid("allocation extent scope/bound"));
        }
        for range in &mut ranges {
            if range.domain.kind != PublicationKind::Kv || range.start > range.end {
                return Err(invalid("allocation token extent"));
            }
            range.domain.identity = None;
        }
        ranges.sort_by(|a, b| (&a.domain, a.start, a.end).cmp(&(&b.domain, b.start, b.end)));
        ranges.dedup();
        let mut state = self.shared.state.lock();
        self.check_owner(&state, owner)?;
        let id = operation_job(&state, owner, request, allocation.operation)?;
        let job = state.jobs.get_mut(&id).unwrap();
        let scope = job
            .allocation_scope
            .as_ref()
            .ok_or_else(|| invalid("extent requires original allocation"))?;
        scope.check()?;
        if scope.owner() != owner
            || scope.request() != request
            || job.cancelled()
            || job.allocation_released
        {
            return Err(DataFlowError::Stale("allocation extent scope closed".into()));
        }
        if !job.publication_extents.is_empty() && job.publication_extents != ranges {
            return Err(invalid("original allocation extent changed"));
        }
        job.publication_extents = ranges;
        Ok(())
    }

    pub(crate) fn bind_preparation_slot_ranges(
        &self,
        owner: OwnerToken,
        request: u64,
        reference: PublicationContextRef,
        ranges: Vec<PublicationSlotRange>,
    ) -> Result<()> {
        if reference.owner != owner
            || reference.request != request
            || ranges.len() > MAX_PUBLICATION_GEOMETRY_ROWS
        {
            return Err(invalid("publication allocation geometry scope/bounds"));
        }
        if ranges.is_empty() {
            return self.bind_preparation_slot_ranges_impl(owner, request, reference, ranges, false);
        }
        let mut scalar_valid = true;
        let mut single_operation: Option<u64> = Some(ranges[0].allocation.operation);
        for range in &ranges {
            if range.allocation.request != request
                || range.range.start >= range.range.end
                || range.participant.rank != range.range.domain.rank
            {
                scalar_valid = false;
                break;
            }
            if single_operation.is_some_and(|op| op != range.allocation.operation) {
                single_operation = None;
            }
        }
        if !scalar_valid || single_operation.is_none() {
            return self.bind_preparation_slot_ranges_impl(owner, request, reference, ranges, false);
        }
        let operation = single_operation.unwrap();
        let allocation = PublicationAllocation { request, operation };
        let mut distinct_domains: Vec<PublicationDomain> = Vec::new();
        let mut domain_set: ahash::AHashSet<PublicationDomain> = ahash::AHashSet::new();
        for range in &ranges {
            if domain_set.insert(range.range.domain.clone()) {
                distinct_domains.push(range.range.domain.clone());
            }
        }
        let deduped = merge_preparation_geometry_owned(&[], ranges, false)?;
        let mut state = self.shared.state.lock();
        self.check_owner(&state, owner)?;
        let value = context(&state, reference)?;
        value.identity.scope.check()?;
        if value.completion.is_some() {
            return Err(DataFlowError::Stale(
                "publication geometry after context completion".into(),
            ));
        }
        let canonical = value
            .canonical
            .as_ref()
            .ok_or_else(|| DataFlowError::Busy("publication canonical source absent".into()))?;
        if !value.sealed.is_empty()
            && canonical.lanes.iter().any(|lane| {
                value.sealed.contains_key(&lane.lane)
                    && distinct_domains
                        .iter()
                        .any(|domain| lane.domains.contains(domain))
            })
        {
            return Err(DataFlowError::Stale(
                "publication geometry after submission closure".into(),
            ));
        }
        let canonical_domains: ahash::AHashSet<&PublicationDomain> = canonical
            .lanes
            .iter()
            .flat_map(|lane| &lane.domains)
            .collect();
        if !value.allocations.contains(&allocation)
            || distinct_domains
                .iter()
                .any(|domain| !canonical_domains.contains(domain))
        {
            return Err(invalid(
                "publication slot differs from original source geometry",
            ));
        }
        let job_id = operation_job(&state, owner, request, operation)?;
        let job = &state.jobs[&job_id];
        if job.cancelled() || job.allocation_released {
            return Err(DataFlowError::Stale(
                "publication allocation no longer retained".into(),
            ));
        }
        let final_rows = if job.publication_slots.is_empty() {
            deduped
        } else {
            let refs: Vec<&PublicationSlotRange> = deduped.iter().collect();
            merge_preparation_geometry(&job.publication_slots, &refs, true)?
        };
        let mut capture_ids: Vec<u64> = Vec::new();
        for (_, ctx_job_id) in context_operation_jobs(&state, reference)? {
            let ctx_job = &state.jobs[&ctx_job_id];
            if let Some(attachment) = &ctx_job.publication_context {
                if attachment.belongs_to(reference)
                    && attachment.slots.is_empty()
                    && attachment.allocation.map(|bound| bound.operation) == Some(operation)
                {
                    capture_ids.push(ctx_job_id);
                }
            }
        }
        let mut captures = BTreeMap::<u64, Vec<PublicationSlotRange>>::new();
        if !capture_ids.is_empty() {
            let projected = project_borrowed_slot_domains(final_rows.iter(), canonical)?;
            for ctx_job_id in capture_ids {
                let attachment = state.jobs[&ctx_job_id].publication_context.as_ref().unwrap();
                captures.insert(
                    ctx_job_id,
                    projected
                        .iter()
                        .filter(|slot| {
                            attachment.selections.is_empty()
                                || attachment.selections.iter().any(|rank| {
                                    rank.participant == slot.participant
                                        && rank.branch == slot.branch
                                        && rank.indices.contains(&slot.index)
                                })
                        })
                        .cloned()
                        .collect(),
                );
            }
        }
        state.jobs.get_mut(&job_id).unwrap().publication_slots = final_rows;
        for (ctx_job_id, slots) in captures {
            state
                .jobs
                .get_mut(&ctx_job_id)
                .unwrap()
                .publication_context
                .as_mut()
                .unwrap()
                .slots = slots;
        }
        Ok(())
    }

    // `canonical_rows` is private provenance from rebind's own projection,
    // never a caller option. Canonical declarations cannot change once bound.
    fn bind_preparation_slot_ranges_impl(
        &self,
        owner: OwnerToken,
        request: u64,
        reference: PublicationContextRef,
        ranges: Vec<PublicationSlotRange>,
        canonical_rows: bool,
    ) -> Result<()> {
        if reference.owner != owner
            || reference.request != request
            || ranges.len() > MAX_PUBLICATION_GEOMETRY_ROWS
        {
            return Err(invalid("publication allocation geometry scope/bounds"));
        }
        let mut state = self.shared.state.lock();
        let result = self.bind_preparation_slot_ranges_locked(
            &mut state,
            owner,
            request,
            reference,
            &ranges,
            canonical_rows,
            false,
        );
        drop(state);
        result
    }

    fn bind_preparation_slot_ranges_locked(
        &self,
        state: &mut State,
        owner: OwnerToken,
        request: u64,
        reference: PublicationContextRef,
        ranges: &[PublicationSlotRange],
        canonical_rows: bool,
        registered_layout: bool,
    ) -> Result<()> {
        if reference.owner != owner
            || reference.request != request
            || ranges.len() > MAX_PUBLICATION_GEOMETRY_ROWS
        {
            return Err(invalid("publication allocation geometry scope/bounds"));
        }
        self.check_owner(state, owner)?;
        let value = context(state, reference)?;
        value.identity.scope.check()?;
        if value.completion.is_some() {
            return Err(DataFlowError::Stale(
                "publication geometry after context completion".into(),
            ));
        }
        let canonical = value
            .canonical
            .as_ref()
            .ok_or_else(|| DataFlowError::Busy("publication canonical source absent".into()))?;
        // A worker sealing its KV lane does not close the controller's history
        // lane. Only domains owned by a sealed lane are immutable; unrelated
        // open lanes must still realize their accepted input/output copies.
        if !value.sealed.is_empty()
            && canonical.lanes.iter().any(|lane| {
                value.sealed.contains_key(&lane.lane)
                    && ranges
                        .iter()
                        .any(|range| lane.domains.contains(&range.range.domain))
            })
        {
            return Err(DataFlowError::Stale(
                "publication geometry after submission closure".into(),
            ));
        }
        let domains: ahash::AHashSet<&PublicationDomain> = canonical
            .lanes
            .iter()
            .flat_map(|lane| &lane.domains)
            .collect();
        let mut incoming = BTreeMap::<u64, Vec<&PublicationSlotRange>>::new();
        let mut last_job: Option<(u64, u64)> = None;
        for range in ranges {
            if range.allocation.request != request
                || !value.allocations.contains(&range.allocation)
                || range.range.start >= range.range.end
                || range.participant.rank != range.range.domain.rank
                || !domains.contains(&range.range.domain)
            {
                return Err(invalid(
                    "publication slot differs from original source geometry",
                ));
            }
            let id = if let Some((prev_op, prev_id)) = last_job {
                if prev_op == range.allocation.operation {
                    prev_id
                } else {
                    let resolved = operation_job(state, owner, request, range.allocation.operation)?;
                    let job = &state.jobs[&resolved];
                    if job.cancelled() || job.allocation_released {
                        return Err(DataFlowError::Stale(
                            "publication allocation no longer retained".into(),
                        ));
                    }
                    last_job = Some((range.allocation.operation, resolved));
                    resolved
                }
            } else {
                let resolved = operation_job(state, owner, request, range.allocation.operation)?;
                let job = &state.jobs[&resolved];
                if job.cancelled() || job.allocation_released {
                    return Err(DataFlowError::Stale(
                        "publication allocation no longer retained".into(),
                    ));
                }
                last_job = Some((range.allocation.operation, resolved));
                resolved
            };
            incoming.entry(id).or_default().push(range);
        }
        let updates = incoming
            .into_iter()
            .map(|(id, rows)| {
                let merged = if registered_layout {
                    None
                } else {
                    Some(merge_preparation_geometry(
                        &state.jobs[&id].publication_slots,
                        &rows,
                        true,
                    )?)
                };
                Ok((id, merged))
            })
            .collect::<Result<Vec<_>>>()?;
        // Admission requires every attachment to belong to this original
        // request. Reuse its operation ledger, as completion/retirement do;
        // unrelated requests cannot contribute a placeholder or sequence input.
        let mut captures = BTreeMap::<u64, Vec<PublicationSlotRange>>::new();
        let ctx_jobs: Vec<(u64, u64)> = context_operation_jobs(state, reference)?.collect();
        for (id, rows) in &updates {
            let base = rows
                .as_deref()
                .unwrap_or(&state.jobs[id].publication_slots);
            let allocation = base.first().map(|first| first.allocation);
            let allocation_operation = allocation.map(|allocation| allocation.operation);
            let mut matching_jobs = Vec::new();
            for &(_, ctx_id) in &ctx_jobs {
                let job = &state.jobs[&ctx_id];
                if let Some(attachment) = &job.publication_context {
                    if attachment.belongs_to(reference)
                        && attachment.slots.is_empty()
                        && attachment.allocation.map(|bound| bound.operation)
                            == allocation_operation
                    {
                        matching_jobs.push(ctx_id);
                    }
                }
            }
            if matching_jobs.is_empty() {
                continue;
            }
            let projected = if canonical_rows {
                Vec::new()
            } else {
                let filtered = ranges
                    .iter()
                    .filter(|row| Some(row.allocation) == allocation);
                project_borrowed_slot_domains(filtered, canonical)?
            };
            let canonical_input = if canonical_rows { ranges } else { &[] };
            for ctx_id in matching_jobs {
                let attachment = state.jobs[&ctx_id].publication_context.as_ref().unwrap();
                captures.insert(
                    ctx_id,
                    canonical_input
                        .iter()
                        .filter(|slot| Some(slot.allocation) == allocation)
                        .chain(projected.iter())
                        .filter(|slot| {
                            attachment.selections.is_empty()
                                || attachment.selections.iter().any(|rank| {
                                    rank.participant == slot.participant
                                        && rank.branch == slot.branch
                                        && rank.indices.contains(&slot.index)
                                })
                        })
                        .cloned()
                        .collect(),
                );
            }
        }
        // All original dependency and geometry checks precede any mutation.
        for (id, rows) in updates {
            if let Some(rows) = rows {
                state.jobs.get_mut(&id).unwrap().publication_slots = rows;
            }
        }
        for (id, slots) in captures {
            state
                .jobs
                .get_mut(&id)
                .unwrap()
                .publication_context
                .as_mut()
                .unwrap()
                .slots = slots;
        }
        Ok(())
    }

    pub(crate) fn bind_preparation_geometry(
        &self,
        owner: OwnerToken,
        request: u64,
        ranges: Vec<PublicationSlotRange>,
    ) -> Result<()> {
        if ranges.len() > MAX_PUBLICATION_GEOMETRY_ROWS {
            return Err(invalid("allocation geometry bound"));
        }
        if ranges.is_empty() {
            let state = self.shared.state.lock();
            self.check_owner(&state, owner)?;
            return Ok(());
        }
        // Validate scalar bounds and normalize/deduplicate incoming rows
        // outside the scheduler lock so high-width allocations never perform
        // thousands of string hashes while holding shared.state. If any row
        // fails scalar validation, fall through to row-order validation under
        // the lock so earlier operation/scope errors keep exact precedence.
        let mut scalar_valid = true;
        let mut distinct_ops: Vec<u64> = Vec::new();
        for range in &ranges {
            if range.allocation.request != request
                || range.range.start >= range.range.end
                || range.participant.rank != range.range.domain.rank
            {
                scalar_valid = false;
                break;
            }
            let op = range.allocation.operation;
            if distinct_ops.last().copied() != Some(op) && !distinct_ops.contains(&op) {
                distinct_ops.push(op);
            }
        }
        if !scalar_valid {
            let state = self.shared.state.lock();
            self.check_owner(&state, owner)?;
            let mut previous: Option<(u64, u64, &Job)> = None;
            for range in &ranges {
                if range.allocation.request != request
                    || range.range.start >= range.range.end
                    || range.participant.rank != range.range.domain.rank
                {
                    return Err(invalid("allocation geometry scope/extent"));
                }
                let operation = range.allocation.operation;
                if let Some((_, _, job)) = previous.filter(|(old, _, _)| *old == operation) {
                    job.allocation_scope.as_ref().unwrap().check()?;
                    if job.cancelled() {
                        return Err(DataFlowError::Stale("geometry allocation scope closed".into()));
                    }
                } else {
                    let id = operation_job(&state, owner, request, operation)?;
                    let job = &state.jobs[&id];
                    let scope = job
                        .allocation_scope
                        .as_ref()
                        .ok_or_else(|| invalid("geometry requires original allocation"))?;
                    scope.check()?;
                    if scope.owner() != owner
                        || scope.request() != request
                        || job.cancelled()
                        || job.allocation_released
                    {
                        return Err(DataFlowError::Stale("geometry allocation scope closed".into()));
                    }
                    previous = Some((operation, id, job));
                }
            }
            unreachable!("scalar_valid was false");
        }
        let mut deduped_groups: Vec<(u64, Vec<PublicationSlotRange>)> =
            Vec::with_capacity(distinct_ops.len());
        if distinct_ops.len() == 1 {
            let op = distinct_ops[0];
            let deduped = merge_preparation_geometry_owned(&[], ranges, false)?;
            deduped_groups.push((op, deduped));
        } else {
            let mut grouped: BTreeMap<u64, Vec<PublicationSlotRange>> = BTreeMap::new();
            for range in ranges {
                grouped
                    .entry(range.allocation.operation)
                    .or_default()
                    .push(range);
            }
            for op in distinct_ops {
                if let Some(rows) = grouped.remove(&op) {
                    let deduped = merge_preparation_geometry_owned(&[], rows, false)?;
                    deduped_groups.push((op, deduped));
                }
            }
        }
        let mut state = self.shared.state.lock();
        self.check_owner(&state, owner)?;
        let mut op_jobs: Vec<(u64, u64)> = Vec::with_capacity(deduped_groups.len());
        for &(operation, _) in &deduped_groups {
            let id = operation_job(&state, owner, request, operation)?;
            let job = &state.jobs[&id];
            let scope = job
                .allocation_scope
                .as_ref()
                .ok_or_else(|| invalid("geometry requires original allocation"))?;
            scope.check()?;
            if scope.owner() != owner
                || scope.request() != request
                || job.cancelled()
                || job.allocation_released
            {
                return Err(DataFlowError::Stale("geometry allocation scope closed".into()));
            }
            op_jobs.push((operation, id));
        }
        // Preserve actual write geometry on each original producer before an
        // allocation can gain later reservations. Unaffiliated input copies
        // may precede context creation; allocation capacity alone is no proof.
        let mut captures = Vec::new();
        let record = state
            .owners
            .get(&owner.id)
            .and_then(|owner| owner.requests.get(&request))
            .ok_or_else(|| DataFlowError::NotFound("publication request".into()))?;
        for entry in record.operations.values() {
            let id = entry.job;
            let job = &state.jobs[&id];
            if job.publication_context.is_some()
                || !job.publication_slots.is_empty()
                || job.producer_selections.is_empty()
            {
                continue;
            }
            let Some(alloc_op) = job.allocation_parent else {
                continue;
            };
            let Some((_, group_rows)) = deduped_groups.iter().find(|(op, _)| *op == alloc_op)
            else {
                continue;
            };
            let mut selected_index: ahash::AHashMap<
                (&crate::global_param::request_refs::RankComponent, u64),
                ahash::AHashSet<usize>,
            > = ahash::AHashMap::with_capacity(job.producer_selections.len());
            for selected in &job.producer_selections {
                selected_index
                    .entry((&selected.participant, selected.branch))
                    .or_default()
                    .extend(selected.indices.iter().copied());
            }
            let rows = group_rows
                .iter()
                .filter(|row| {
                    selected_index
                        .get(&(&row.participant, row.branch))
                        .is_some_and(|indices| indices.contains(&row.index))
                })
                .cloned()
                .collect::<Vec<_>>();
            if !rows.is_empty() {
                captures.push((id, rows));
            }
        }
        let mut updates: Vec<(u64, Vec<PublicationSlotRange>)> =
            Vec::with_capacity(deduped_groups.len());
        for ((_, rows), (_, id)) in deduped_groups.into_iter().zip(op_jobs) {
            if state.jobs[&id].publication_slots.is_empty() {
                updates.push((id, rows));
            } else {
                let merged = merge_preparation_geometry_owned(
                    &state.jobs[&id].publication_slots,
                    rows,
                    false,
                )?;
                updates.push((id, merged));
            }
        }
        for (id, rows) in updates {
            state.jobs.get_mut(&id).unwrap().publication_slots = rows;
        }
        for (id, rows) in captures {
            state.jobs.get_mut(&id).unwrap().publication_slots = rows;
        }
        Ok(())
    }
}
