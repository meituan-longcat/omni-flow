// Frozen pre-candidate production implementation, test-only equality/performance oracle.
use super::*;
impl PhysicalTransfers {
    pub(crate) fn reference_rebind_existing_slot_ranges(&self,owner:OwnerToken,request:u64,reference:PublicationContextRef,
        allocations:&[PublicationAllocation])->Result<()> {
        let rows={let state=self.shared.state.lock();self.check_owner(&state,owner)?;
            if reference.owner!=owner || reference.request!=request {return Err(invalid("existing geometry scope"));}
            let value=context(&state,reference)?;
            let canonical=value.canonical.as_ref().ok_or_else(||DataFlowError::Busy("publication source binding incomplete".into()))?;
            let mut rows=Vec::new();
            for allocation in allocations {
                if allocation.request!=request || !value.allocations.contains(allocation) {return Err(invalid("existing geometry allocation not admitted"));}
                let id=operation_job(&state,owner,request,allocation.operation)?;
                let slots=&state.jobs[&id].publication_slots;
                if slots.is_empty() {return Err(DataFlowError::Stale("existing allocation has no registered logical geometry".into()));}
                rows.extend(project_slot_domains(slots,canonical)?);
            }
            rows};
        // Rows were projected by this method from the immutable canonical
        // declaration. The common binder still rechecks scope, liveness,
        // closure and exact domain membership after reacquiring its lock.
        self.reference_bind_preparation_slot_ranges_impl(owner,request,reference,rows,true)
    }
    fn reference_bind_preparation_slot_ranges_impl(&self,owner:OwnerToken,request:u64,reference:PublicationContextRef,
        ranges:Vec<PublicationSlotRange>,canonical_rows:bool)->Result<()> {
        if reference.owner!=owner || reference.request!=request || ranges.len()>crate::global_param::limits::MAX_PUBLICATION_GEOMETRY_ROWS {
            return Err(invalid("publication allocation geometry scope/bounds"));
        }
        let mut state=self.shared.state.lock();self.check_owner(&state,owner)?;
        let value=context(&state,reference)?;value.identity.scope.check()?;
        if value.completion.is_some() {return Err(DataFlowError::Stale("publication geometry after context completion".into()));}
        let canonical=value.canonical.as_ref().ok_or_else(||DataFlowError::Busy("publication canonical source absent".into()))?;
        // A worker sealing its KV lane does not close the controller's history
        // lane. Only domains owned by a sealed lane are immutable; unrelated
        // open lanes must still realize their accepted input/output copies.
        if canonical.lanes.iter().any(|lane|value.sealed.contains_key(&lane.lane)
            && ranges.iter().any(|range|lane.domains.contains(&range.range.domain))) {
            return Err(DataFlowError::Stale("publication geometry after submission closure".into()));
        }
        let domains=canonical.lanes.iter().flat_map(|lane|&lane.domains).collect::<std::collections::BTreeSet<_>>();
        let mut incoming=BTreeMap::<u64,Vec<&PublicationSlotRange>>::new();
        for range in &ranges {
            if range.allocation.request!=request || !value.allocations.contains(&range.allocation)
                || range.range.start>=range.range.end || range.participant.rank!=range.range.domain.rank
                || !domains.contains(&range.range.domain) {
                return Err(invalid("publication slot differs from original source geometry"));
            }
            let id=operation_job(&state,owner,request,range.allocation.operation)?;
            let job=&state.jobs[&id];
            if job.cancelled() || job.allocation_released {return Err(DataFlowError::Stale("publication allocation no longer retained".into()));}
            incoming.entry(id).or_default().push(range);
        }
        let updates=incoming.into_iter().map(|(id,rows)|merge_preparation_geometry(&state.jobs[&id].publication_slots,&rows,true).map(|merged|(id,merged))).collect::<Result<Vec<_>>>()?;
        let updates=updates.into_iter().map(|(id,rows)| {
            // New preparation placeholders inherit this preparation's actual
            // copy geometry, not older writes retained by the same allocation.
            let incoming=ranges.iter().filter(|row|rows.first().is_some_and(|first|first.allocation==row.allocation));
            let projected=if canonical_rows {incoming.cloned().collect()}else{project_borrowed_slot_domains(incoming,canonical)?};
            Ok((id,rows,projected))
        }).collect::<Result<Vec<_>>>()?;
        // Admission requires every attachment to belong to this original
        // request. Reuse its operation ledger, as completion/retirement do;
        // unrelated requests cannot contribute a placeholder or sequence input.
        let mut captures=BTreeMap::<u64,Vec<PublicationSlotRange>>::new();
        for (_,rows,projected) in &updates {
            let allocation_operation=rows.first().map(|row|row.allocation.operation);
            for (_,id) in context_operation_jobs(&state,reference)? {
                let job=&state.jobs[&id];
                if let Some(attachment)=&job.publication_context {
                    if attachment.belongs_to(reference) && attachment.slots.is_empty() && attachment.allocation.map(|bound|bound.operation)==allocation_operation {
                        captures.insert(id,projected.iter().filter(|slot|attachment.selections.is_empty() || attachment.selections.iter().any(|rank|rank.participant==slot.participant && rank.branch==slot.branch && rank.indices.contains(&slot.index))).cloned().collect());
                    }
                }
            }
        }
        // All original dependency and geometry checks precede any mutation.
        for (id,rows,_) in updates {state.jobs.get_mut(&id).unwrap().publication_slots=rows;}
        for (id,slots) in captures {state.jobs.get_mut(&id).unwrap().publication_context.as_mut().unwrap().slots=slots;}
        Ok(())
    }
}
