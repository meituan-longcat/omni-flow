//! PD target descriptions borrow an existing allocation/writer, never allocate.
use super::{RpcClient,sequence::NativeKvComponent};
use crate::{global_param::{allocation_plan::PageSlotAssignment,
    metadata::redis::PublishedReplica,replicas::PageIdentity},lifecycle::OwnerToken,
    types::{DataFlowError,Result}};
use serde::{Serialize,Deserialize};
use serde_json::{Value,json};

#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LandingInput {
    pub component_index:usize,
    pub canonical_position:usize,
    pub position_space:String,
    pub byte_offset:usize,
    pub byte_length:usize,
    pub page:PageIdentity,
    pub sources:Vec<PublishedReplica>,
}

pub(crate) fn project(inputs:Vec<LandingInput>,components:&[NativeKvComponent],resource:&str,receipt:&Value,
    allowed_components:&[usize])->Result<Vec<Value>> {
    if inputs.is_empty() || inputs.len()>65536 {return Err(DataFlowError::Invalid("landing copy bounds".into()));}
    let branches=receipt["branches"].as_array().ok_or_else(||DataFlowError::Invalid("landing allocation branches absent".into()))?;
    let mut branch_assignments=std::collections::HashMap::<usize,PageSlotAssignment,ahash::RandomState>::with_capacity_and_hasher(branches.len(),Default::default());
    for row in branches {
        if let Some(branch)=row["branch"].as_u64() {
            branch_assignments.insert(branch as usize,PageSlotAssignment::from_assignment(super::kv_sequence::branch_assignment(receipt,row))?);
        }
    }
    let mut seen=std::collections::BTreeSet::new();
    inputs.into_iter().map(|input| {
        if !allowed_components.contains(&input.component_index) {return Err(DataFlowError::Invalid("landing component outside original producer".into()));}
        let component=components.get(input.component_index).ok_or_else(||DataFlowError::Invalid("landing component absent".into()))?;
        if input.page.component.as_ref()!=component.component.as_str() {return Err(DataFlowError::Invalid("landing source component differs from target registration".into()));}
        let assignment=branch_assignments.get(&input.component_index)
            .ok_or_else(||DataFlowError::Invalid("landing allocation branch absent".into()))?;
        let index=match input.position_space.as_str() {
            "writable"=>input.canonical_position,
            "logical"=>input.canonical_position.checked_sub(assignment.read_slots.len())
                .ok_or_else(||DataFlowError::Invalid("landing cannot write a readonly prefix".into()))?,
            _=>return Err(DataFlowError::Invalid("landing position space".into())),
        };
        if index>=assignment.private_slots.len()+usize::from(assignment.cow_slot.is_some())
            || !seen.insert((input.component_index,index)) || input.byte_offset!=0 || input.byte_length==0 || input.sources.is_empty() {
            return Err(DataFlowError::Invalid("landing requires unique complete writable page extents".into()));
        }
        Ok(json!({"resource":component.resource.as_deref().unwrap_or(resource),"page":input.page,"sources":input.sources,"participant":component.rank,
            "branch":input.component_index,"index":index,"byte_offset":input.byte_offset,"byte_length":input.byte_length}))
    }).collect()
}

pub(crate) async fn submit(client:&RpcClient,owner:OwnerToken,request:u64,operation:u64,
    allocation:u64,writer:u64,copies:Vec<Value>,serving_request:u64,epoch:u64)->Result<Value> {
    client.admit_owned_serving_operation_async(owner,request,operation,serving_request,epoch).await?;
    let submitted=client.call_async(json!({"method":"copy_into_request",
        "owner":owner,"request":request,"operation_id":operation,
        "copy":{"source":"published","plan":{"allocation_operation":allocation,"writer_operation":writer,"copies":copies}}})).await;
    if let Err(failure)=submitted {
        if let Err(cleanup)=client.abort_owned_unsubmitted_serving_operation_async(owner,request,operation,serving_request,epoch).await {
            return Err(DataFlowError::Busy(format!("{failure}; landing activation fence remains uncertain: {cleanup}")));
        }
        return Err(failure);
    }
    // Only successful native receipts can be ACKed. Cancelled/failed work
    // remains in the original request ledger until request retirement.
    let result=super::operations::wait_async(client,owner,request,operation).await?;
    if result["state"]!="native_read" {return Err(DataFlowError::Invalid("landing terminal state".into()));}
    let cancelled=result["cancel_requested"].as_bool()
        .ok_or_else(||DataFlowError::Invalid("landing cancellation receipt absent".into()))?;
    client.call_async(json!({"method":"transfer","request":{"operation":"retire_native_operations",
        "owner":owner,"request":request,"operations":[operation]}})).await?;
    if cancelled {return Err(DataFlowError::Cancelled);}
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::global_param::request_refs::RankComponent;
    fn input(position:usize,space:&str)->LandingInput {
        LandingInput {component_index:0,canonical_position:position,position_space:space.into(),byte_offset:0,byte_length:64,
            page:PageIdentity {parameter:"parameter".into(),revision:"r1".into(),schema:"schema".into(),component:"kv".into(),page_id:7},
            sources:vec![PublishedReplica {id:"source".into(),provider:"provider".into(),epoch:"1".into(),layout:"layout".into(),
                generation:"1".into(),slot:"4".into(),bytes:"64".into(),state:"ready".into()}]}
    }
    fn components()->Vec<NativeKvComponent> {vec![NativeKvComponent {component:"kv".into(),pool:"pool".into(),
        rank:RankComponent {rank:2,component:3},resource:None,page_stripe:None}]}
    fn receipt()->Value {json!({"branches":[{"branch":0,"assignment":{"read_slots":[9,4],"cow_slot":7,"private_slots":[2,6]}}]})}
    #[test] fn original_allocation_positions_are_not_physical_slot_ids() {
        let values=project(vec![input(2,"logical"),input(4,"logical")],&components(),"resource",&receipt(),&[0]).unwrap();
        assert_eq!(values[0]["resource"],"resource");
        let mut override_components=components();override_components[0].resource=Some("registered-other".into());
        assert_eq!(project(vec![input(2,"logical")],&override_components,"resource",&receipt(),&[0]).unwrap()[0]["resource"],"registered-other");
        assert_eq!(values[0]["index"],0);assert_eq!(values[1]["index"],2);
        assert_eq!(values[0]["participant"],json!({"rank":2,"component":3}));
        assert_eq!(project(vec![input(1,"writable")],&components(),"resource",&receipt(),&[0]).unwrap()[0]["index"],1);
    }
    #[test] fn readonly_duplicate_unknown_component_and_partial_offsets_are_rejected() {
        for entries in [vec![input(1,"logical")],vec![input(3,"writable")],vec![input(0,"wrong")],vec![input(2,"logical"),input(2,"logical")]] {
            assert!(project(entries,&components(),"resource",&receipt(),&[0]).is_err());
        }
        assert!(project(vec![input(2,"logical")],&components(),"resource",&receipt(),&[]).is_err());
        let mut partial=input(2,"logical");partial.byte_offset=1;
        assert!(project(vec![partial],&components(),"resource",&receipt(),&[0]).is_err());
        let mut other=input(2,"logical");other.page.component="another".into();
        assert!(project(vec![other],&components(),"resource",&receipt(),&[0]).is_err());
    }
}

#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenLandingPosition {
    pub component_index:usize,pub canonical_position:usize,pub position_space:String,
    pub sources:Vec<crate::global_param::transfers::FrozenSourceIndex>,
}
#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenLandingInput {
    pub sources:Vec<crate::service::remote::FrozenRemoteSelector>,
    pub targets:Vec<FrozenLandingPosition>,
}
pub(crate) struct FrozenLandingProjection {
    sources:Vec<crate::service::remote::FrozenRemoteSelector>,
    targets:Vec<crate::service::transfers::FrozenRequestLandingTarget>,
}
pub(crate) fn project_frozen(input:FrozenLandingInput,components:&[NativeKvComponent],resource:&str,
    receipt:&Value,allowed:&[usize])->Result<FrozenLandingProjection> {
    if input.sources.is_empty() || input.sources.len()>256 || input.targets.is_empty() || input.targets.len()>65536 {
        return Err(DataFlowError::Invalid("frozen landing graph bounds".into()));
    }
    for source in &input.sources {
        if source.ranges.is_empty() || source.ranges.len()>256 || source.components.as_ref().is_none_or(|rows|rows.len()!=source.ranges.len()) {
            return Err(DataFlowError::Invalid("frozen source registered coverage absent".into()));
        }
    }
    let branches=receipt["branches"].as_array().ok_or_else(||DataFlowError::Invalid("landing allocation branches absent".into()))?;
    let mut branch_assignments=std::collections::HashMap::<usize,PageSlotAssignment,ahash::RandomState>::with_capacity_and_hasher(branches.len(),Default::default());
    for row in branches {
        if let Some(branch)=row["branch"].as_u64() {
            branch_assignments.insert(branch as usize,PageSlotAssignment::from_assignment(super::kv_sequence::branch_assignment(receipt,row))?);
        }
    }
    let mut seen=std::collections::BTreeSet::new();let mut targets=Vec::new();let mut edges=0usize;
    for target in input.targets {
        let component=components.get(target.component_index).filter(|_|allowed.contains(&target.component_index))
            .ok_or_else(||DataFlowError::Invalid("frozen target outside original writer".into()))?;
        let assignment=branch_assignments.get(&target.component_index)
            .ok_or_else(||DataFlowError::Invalid("frozen target branch absent".into()))?;
        let (index,readonly)=match target.position_space.as_str() {
            "writable"=>(target.canonical_position,false),
            "logical" if target.canonical_position<assignment.read_slots.len()=>(target.canonical_position,true),
            "logical"=>(target.canonical_position-assignment.read_slots.len(),false),
            _=>return Err(DataFlowError::Invalid("frozen landing position space".into())),
        };
        let bound=if readonly {assignment.read_slots.len()} else {assignment.private_slots.len()+usize::from(assignment.cow_slot.is_some())};
        if index>=bound || !seen.insert((target.component_index,index,readonly)) {return Err(DataFlowError::Invalid("frozen landing target extent/duplicate".into()));}
        let mut references=std::collections::BTreeSet::new();
        if target.sources.is_empty() || target.sources.len()>256 {return Err(DataFlowError::Invalid("frozen target source bound".into()));}
        for reference in &target.sources {
            edges+=1;
            if edges>65536 || !references.insert(reference) || input.sources.get(reference.source).and_then(|source|source.ranges.get(reference.range)).is_none() {
                return Err(DataFlowError::Invalid("frozen target source index/duplicate".into()));
            }
        }
        targets.push(crate::service::transfers::FrozenRequestLandingTarget {
            slot:crate::global_param::transfers::LandingSlot {participant:component.rank,branch:target.component_index as u64,index,readonly},
            binding:crate::service::transfers::FrozenComponentBinding {resource:component.resource.as_deref().unwrap_or(resource).into(),component:component.component.clone()},
            sources:target.sources,
        });
    }
    Ok(FrozenLandingProjection {sources:input.sources,targets})
}
pub(crate) async fn submit_frozen(client:&RpcClient,owner:OwnerToken,request:u64,operation:u64,
    allocation:u64,writer:u64,projection:FrozenLandingProjection,serving_request:u64,epoch:u64)->Result<Value> {
    client.admit_owned_serving_operation_async(owner,request,operation,serving_request,epoch).await?;
    let submitted=client.call_async(json!({"method":"copy_into_request",
        "owner":owner,"request":request,"operation_id":operation,
        "copy":{"source":"frozen","plan":{"allocation_operation":allocation,"writer_operation":writer,"sources":projection.sources,"targets":projection.targets}}})).await;
    if let Err(failure)=submitted {
        if let Err(cleanup)=client.abort_owned_unsubmitted_serving_operation_async(owner,request,operation,serving_request,epoch).await {
            return Err(DataFlowError::Busy(format!("{failure}; frozen landing admission remains uncertain: {cleanup}")));
        }
        return Err(failure);
    }
    // Only successful native receipts can be ACKed. Cancelled/failed work
    // remains in the original request ledger until request retirement.
    let result=super::operations::wait_async(client,owner,request,operation).await?;
    if result["state"]!="native_read" {return Err(DataFlowError::Invalid("frozen landing terminal state".into()));}
    let cancelled=result["cancel_requested"].as_bool().ok_or_else(||DataFlowError::Invalid("frozen landing cancellation receipt absent".into()))?;
    client.call_async(json!({"method":"transfer","request":{"operation":"retire_native_operations",
        "owner":owner,"request":request,"operations":[operation]}})).await?;
    if cancelled {return Err(DataFlowError::Cancelled);}
    Ok(result)
}

/// Issue the original writer's copy-only capability through a native Future.
/// Startup topology chooses the delegate; this method cannot create a writer.
pub async fn authorize_copy(client:&RpcClient,owner:OwnerToken,request:u64,
    allocation:u64,writer:u64,master_endpoint:String,master_epoch:u64)
    ->Result<crate::global_param::transfers::RequestCopyGrant> {
    let value=client.call_async(json!({"method":"authorize_request_copy","owner":owner,"request":request,
        "allocation_operation":allocation,"writer_operation":writer,
        "master_endpoint":master_endpoint,"master_epoch":master_epoch})).await?;
    serde_json::from_value(value).map_err(DataFlowError::from)
}

/// Derive the delegate from registered backing; callers cannot replace the
/// management master with a peer chosen from a request's input payload.
pub async fn authorize_management_copy(client:&RpcClient,owner:OwnerToken,request:u64,
    allocation:u64,writer:u64)->Result<crate::global_param::transfers::RequestCopyGrant> {
    let value=client.call_async(json!({"method":"authorize_management_copy","owner":owner,"request":request,
        "allocation_operation":allocation,"writer_operation":writer})).await?;
    serde_json::from_value(value).map_err(DataFlowError::from)
}

/// Dispatch through the original grant's master MM. Local destinations use the
/// same handler directly; remote destinations keep the original operation ID.
/// Submission/cancellation replies are not physical completion receipts.
pub async fn dispatch_copy(client:&RpcClient,provider:String,
    request:crate::service::remote::AuthorizedRequestCopy)->Result<Value> {
    client.call_async(json!({"method":"dispatch_request_copy","provider":provider,"request":request})).await
}
