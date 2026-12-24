//! Thin native adapter for the original MM publication context.
//! No local completion ledger: MM validates the independent expected ranges
//! against original admitted jobs after every declared submission lane closes.
use super::RpcClient;
use crate::{DataFlowError, Result};
use crate::global_param::transfers::{PublicationContextLane, PublicationContextRef,
    PublicationContextDeclaration, PublicationRange, PublicationCompletion, PublicationAllocationExpectation};
use serde_json::json;
use std::sync::Arc;

pub async fn seal_publication_lane_async(client:&RpcClient,lane:PublicationContextLane,failed:bool)->Result<()> {
    client.call_async(json!({"method":"transfer","request":{
        "operation":"seal_publication_lane","owner":lane.owner,"request":lane.request,
        "context":lane.context,"lane":lane.lane,"failed":failed}})).await?;
    Ok(())
}

#[derive(Clone)]
pub struct NativePublicationContext {
    client:Arc<RpcClient>,
    reference:PublicationContextRef,
    declaration:Arc<PublicationContextDeclaration>,
}
impl NativePublicationContext {
    /// Adopt the canonical context returned by the original preparation RPC.
    /// Local validation checks transport consistency, never mints MM authority.
    pub(super) fn adopt(client:Arc<RpcClient>,reference:PublicationContextRef,
        declaration:PublicationContextDeclaration)->Result<Self> {
        if reference.request==0 || reference.context==0 || declaration.lanes.is_empty() {
            return Err(DataFlowError::Invalid("MM preparation omitted publication context identity/lanes".into()));
        }
        Ok(Self {client,reference,declaration:Arc::new(declaration)})
    }
    pub fn reference(&self)->PublicationContextRef {self.reference}
    pub fn declaration(&self)->&PublicationContextDeclaration {&self.declaration}
    pub fn lane(&self,lane:u32)->Result<PublicationContextLane> {
        if !self.declaration.lanes.iter().any(|item|item.lane==lane) {
            return Err(DataFlowError::Invalid("publication lane is not declared by original MM preparation".into()));
        }
        Ok(PublicationContextLane {owner:self.reference.owner,request:self.reference.request,
            context:self.reference.context,lane})
    }
    /// Project the original declared worker lanes into the existing handoff.
    /// Lane zero is the engine; a worker lane belongs to one physical rank.
    pub fn worker_handoff(&self)->Result<serde_json::Value> {
        let mut ranks=std::collections::BTreeMap::new();
        for lane in &self.declaration.lanes {
            if lane.lane==0 {continue;}
            let rank=lane.domains.first().ok_or_else(||DataFlowError::Invalid("empty MM worker domain".into()))?.rank;
            if lane.domains.iter().any(|domain|domain.rank!=rank)
                || ranks.insert(rank,lane.lane).is_some() {
                return Err(DataFlowError::Invalid("ambiguous MM worker lane/rank declaration".into()));
            }
        }
        Ok(json!({"owner":self.reference.owner,"request":self.reference.request,"context":self.reference.context,
            "lanes":ranks.into_iter().map(|(rank,lane)|json!({"rank":rank,"lane":lane})).collect::<Vec<_>>()}))
    }
    pub async fn seal_async(&self,lane:u32,failed:bool)->Result<()> {
        seal_publication_lane_async(&self.client,self.lane(lane)?,failed).await
    }
    /// One native async MM barrier. Expected geometry comes from the compute
    /// contract, never from the subset of receipts observed by the caller.
    pub async fn finish_async(&self,expected:Vec<PublicationRange>,failed:bool)->Result<PublicationCompletion> {
        self.finish_with_cancellation_async(expected,failed,false).await
    }
    pub async fn finish_with_cancellation_async(&self,expected:Vec<PublicationRange>,failed:bool,cancelled:bool)->Result<PublicationCompletion> {
        self.finish_with_allocation_expectations_async(expected,Vec::new(),failed,cancelled).await
    }
    pub async fn finish_with_allocation_expectations_async(&self,mut expected:Vec<PublicationRange>,
        mut expected_allocations:Vec<PublicationAllocationExpectation>,failed:bool,cancelled:bool)->Result<PublicationCompletion> {
        expected_allocations.sort_by_key(|entry|entry.allocation);
        for entry in &mut expected_allocations {
            entry.ranges.sort_by(|a,b|(&a.domain,a.start,a.end).cmp(&(&b.domain,b.start,b.end)));
        }
        expected.sort_by(|a,b|(&a.domain,a.start,a.end).cmp(&(&b.domain,b.start,b.end)));
        let reply=self.client.call_async(json!({"method":"transfer","request":{
            "operation":"finish_publications","owner":self.reference.owner,
            "request":self.reference.request,"context":self.reference.context,"expected":expected,"expected_allocations":expected_allocations,"failed":failed,"cancelled":cancelled}})).await?;
        let completion:PublicationCompletion=serde_json::from_value(reply)?;
        if completion.context!=self.reference || completion.ranges!=expected || completion.expected_allocations!=expected_allocations || !completion.drained {
            return Err(DataFlowError::Quarantined("MM publication barrier returned no original physical drain".into()));
        }
        publication_status(completion.published,completion.cancelled,&completion.failed_lanes,&completion.failed_operations)?;
        Ok(completion)
    }
}

// The MM separates original failed jobs from cancelled jobs. Cancellation is
// only an outcome after physical drain; it cannot supersede real IO failure.
fn publication_status(published:bool,cancelled:bool,failed_lanes:&[u32],failed_operations:&[(u64,u64)])->Result<()> {
    if !failed_operations.is_empty() || !failed_lanes.is_empty() {
        return Err(DataFlowError::Invalid(format!("MM publication failed: lanes {failed_lanes:?}, operations {failed_operations:?}")));
    }
    if cancelled {return Err(DataFlowError::Cancelled);}
    if !published {return Err(DataFlowError::Invalid("MM publication did not commit".into()));}
    Ok(())
}
#[cfg(test)]
mod publication_status_tests {
    use super::*;
    #[test]
    fn concurrent_cancel_does_not_erase_real_failure() {
        assert!(matches!(publication_status(false,true,&[],&[(3,7)]),Err(DataFlowError::Invalid(_))));
        assert!(matches!(publication_status(false,true,&[1],&[]),Err(DataFlowError::Invalid(_))));
    }
    #[test]
    fn drained_cancel_is_distinct_from_unpublished_failure() {
        assert!(matches!(publication_status(false,true,&[],&[]),Err(DataFlowError::Cancelled)));
        assert!(matches!(publication_status(false,false,&[],&[]),Err(DataFlowError::Invalid(_))));
        assert!(publication_status(true,false,&[],&[]).is_ok());
    }
}
