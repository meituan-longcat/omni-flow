//! Layout materialization is one original request job and one physical commit.
use super::*;
use super::super::replicas::ReshardRequest;
impl PhysicalTransfers {
    pub fn submit_reshard(&self,owner:OwnerToken,request:u64,operation:u64,plan:ReshardRequest)->Result<Vec<OperationReport>> {
        self.submit_request_work(owner,request,"reshard",vec![(operation,plan)],|items| {
            items.into_iter().map(|(_,plan)| {
                if plan.sources.is_empty() || plan.targets.is_empty() || plan.sources.len()+plan.targets.len()>256 {
                    return Err(DataFlowError::Invalid("reshard descriptor bound".into()));
                }
                let mut bytes=0usize;
                for (page,key) in plan.sources.iter().chain(&plan.targets) {
                    let size=self.shared.store.component_layout_bytes(&key.layout,&page.component)?;
                    bytes=bytes.checked_add(size)
                        .ok_or_else(||DataFlowError::Exhausted("reshard byte budget".into()))?;
                }
                if bytes>self.shared.limits.max_active_bytes {return Err(DataFlowError::Exhausted("reshard active byte budget".into()));}
                Ok(Pending {plan:WorkPlan::Reshard(plan),bytes,waiting_for:None,after:vec![],frontier:vec![]})
            }).collect()
        })
    }
}
pub(super) async fn run(shared:&Shared,mut wave:Vec<(u64,Pending)>)->worker::Finished {
    let (id,mut pending)=wave.pop().unwrap();
    let WorkPlan::Reshard(plan)=&pending.plan else {unreachable!("reshard route")};
    let result=omni_native_runtime::task::catch_unwind(shared.store.reshard_with_gate(plan,|| {
        shared.state.lock().jobs.get_mut(&id).unwrap().admit_publication()
    })).await.unwrap_or_else(|_|Err(DataFlowError::Quarantined("reshard execution unwound".into())));
    let (event,outcome)=match result {
        Ok(leases)=>(Event::CommitConfirmed,Some(Outcome::Resharded(leases.iter().map(|lease|lease.allocation().clone()).collect()))),
        Err(DataFlowError::Capacity(_))=>{
            let tiers_bound = shared.tier_routes.lock().as_ref().and_then(std::sync::Weak::upgrade).is_some();
            if tiers_bound && !shared.state.lock().jobs[&id].cancelled() {
                let targets: Vec<_> = plan.targets.iter().map(|(_, key)| key.clone()).collect();
                let pages: Vec<_> = plan.sources.iter().chain(&plan.targets).map(|(page, _)| page.clone()).collect();
                worker::reclaim_transfer_capacity(shared, &targets, &pages).await;
            }
            (Event::CapacityUnavailable,None)
        },
        Err(DataFlowError::DeviceCapacity(ticket))=>{pending.waiting_for=Some(vec![ticket]);(Event::CapacityUnavailable,None)},
        Err(error)=>(if matches!(error,DataFlowError::Quarantined(_)) {Event::CompletionUnknown} else {Event::AbortConfirmed},Some(Outcome::from_error(error))),
    };
    vec![(id,pending,event,outcome)]
}
