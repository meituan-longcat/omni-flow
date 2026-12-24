//! Original publication-child identity shared across compute participants.
use super::RpcClient;
use crate::{lifecycle::OwnerToken,global_param::request_refs::RankComponent,types::{DataFlowError,Result}};
use serde::{Serialize,Deserialize};
use serde_json::{Value,json};

/// Immutable projection of one original request writer. This is not a new
/// capability: submission and attachment still validate the original writer
/// and child relationship in the native request ledger.
#[derive(Clone,Serialize,Deserialize,PartialEq,Eq)]
#[serde(deny_unknown_fields)]
pub struct PublicationGroupDescriptor {
    pub owner:OwnerToken,pub request:u64,pub parent_operation:u64,
    pub participants:Vec<RankComponent>,pub publication_delegate:u32,
}
impl PublicationGroupDescriptor {
    /// Translate immutable routing coordinates through sealed replica placement.
    /// Keep the original descriptor for MM authentication and child validation;
    /// this projection never replaces native rank/component capabilities.
    pub fn project_participants(&self,membership:&[u32])->Result<Self> {
        use std::collections::BTreeSet;
        if membership.is_empty() || membership.len()>crate::types::MAX_MODEL_COMPONENTS
            || membership.iter().collect::<BTreeSet<_>>().len()!=membership.len()
            || self.request==0 || self.parent_operation==0
            || self.participants.is_empty() || self.participants.len()>crate::types::MAX_MODEL_COMPONENTS
            || self.participants.iter().collect::<BTreeSet<_>>().len()!=self.participants.len()
            || !self.participants.iter().any(|member|member.rank==self.publication_delegate) {
            return Err(DataFlowError::Invalid("publication group replica placement or original identity".into()));
        }
        let project=|rank:u32|membership.get(rank as usize).copied()
            .ok_or_else(||DataFlowError::Invalid("publication rank outside sealed replica placement".into()));
        let mut projected=self.clone();
        projected.participants=self.participants.iter().map(|member|
            Ok(RankComponent {rank:project(member.rank)?,component:member.component})).collect::<Result<_>>()?;
        projected.publication_delegate=project(self.publication_delegate)?;
        Ok(projected)
    }
    /// Validate routing projections of original writers. This proves agreement
    /// across the declared collective, not allocation ownership or page coverage;
    /// MM attachment still authenticates each original writer and child.
    pub fn validate_collective(fragments:&[(u32,Vec<Self>)],participants:&[u32])->Result<Vec<Self>> {
        use std::collections::{BTreeMap,BTreeSet};
        let expected=participants.iter().copied().collect::<BTreeSet<_>>();
        if participants.is_empty() || participants.len()>crate::types::MAX_MODEL_COMPONENTS
            || expected.len()!=participants.len() || fragments.len()!=participants.len()
            || fragments.iter().map(|(rank,_)|*rank).ne(participants.iter().copied()) {
            return Err(DataFlowError::Invalid("publication group worker coverage/order".into()));
        }
        let mut indices:BTreeMap<(u64,u64,u64,u64),usize>=BTreeMap::new();let mut groups:Vec<Self>=Vec::new();
        let mut reporters:Vec<BTreeSet<u32>>=Vec::new();
        for (rank,declared) in fragments {
            if declared.len()>crate::types::MAX_MODEL_COMPONENTS {
                return Err(DataFlowError::Invalid("publication group declaration bound".into()));
            }
            let mut seen=BTreeSet::new();
            for group in declared {
                let physical=group.participants.iter().copied().collect::<BTreeSet<_>>();
                let ranks=physical.iter().map(|member|member.rank).collect::<BTreeSet<_>>();
                if group.request==0 || group.parent_operation==0
                    || physical.is_empty() || physical.len()!=group.participants.len()
                    || physical.len()>crate::types::MAX_MODEL_COMPONENTS
                    || !ranks.is_subset(&expected) || !ranks.contains(rank)
                    || !ranks.contains(&group.publication_delegate) {
                    return Err(DataFlowError::Invalid("publication group physical coverage/delegate or identity".into()));
                }
                let key=(group.owner.epoch,group.owner.id,group.request,group.parent_operation);
                if !seen.insert(key) {return Err(DataFlowError::Invalid("worker repeated original publication group".into()));}
                let index=if let Some(&index)=indices.get(&key) {
                    if groups[index]!=*group {return Err(DataFlowError::Invalid("original publication group declarations disagree".into()));}
                    index
                } else {
                    if groups.len()>=crate::types::MAX_MODEL_COMPONENTS {
                        return Err(DataFlowError::Invalid("publication group aggregate bound".into()));
                    }
                    let index=groups.len();indices.insert(key,index);groups.push(group.clone());reporters.push(BTreeSet::new());index
                };
                reporters[index].insert(*rank);
            }
        }
        if groups.is_empty() {return Err(DataFlowError::Invalid("publication requires original writer coverage".into()));}
        // An entire missing writer would otherwise escape the per-group
        // reporter check: no remaining group mentions its omitted workers.
        // Completion-only workers still carry their original writer projection.
        let covered=groups.iter().flat_map(|group|group.participants.iter().map(|member|member.rank)).collect::<BTreeSet<_>>();
        if covered!=expected {return Err(DataFlowError::Invalid("publication groups omit declared workers".into()));}
        for (group,reported) in groups.iter().zip(reporters) {
            if reported!=group.participants.iter().map(|member|member.rank).collect() {
                return Err(DataFlowError::Invalid("original publication group missing a physical participant".into()));
            }
        }
        Ok(groups)
    }
    pub fn from_capabilities(capabilities:&[Value],publication_delegate:u32)->Result<Self> {
        let first=capabilities.first().ok_or_else(||DataFlowError::Invalid("publication group is empty".into()))?;
        let value=Self {
            owner:serde_json::from_value(first["owner"].clone()).map_err(|error|DataFlowError::Invalid(error.to_string()))?,
            request:first["request"].as_u64().ok_or_else(||DataFlowError::Invalid("publication group request".into()))?,
            parent_operation:first["operation"].as_u64().ok_or_else(||DataFlowError::Invalid("publication group operation".into()))?,
            participants:capabilities.iter().map(|cap|serde_json::from_value(cap["participant"].clone())
                .map_err(|error|DataFlowError::Invalid(error.to_string()))).collect::<Result<_>>()?,
            publication_delegate};
        if value.request==0 || value.parent_operation==0
            || capabilities.iter().any(|cap|cap["owner"]!=first["owner"] || cap["request"]!=first["request"] || cap["operation"]!=first["operation"])
            || value.participants.iter().collect::<std::collections::BTreeSet<_>>().len()!=value.participants.len()
            || value.participants.len()>crate::types::MAX_MODEL_COMPONENTS
            || !value.participants.iter().any(|participant|participant.rank==publication_delegate) {
            return Err(DataFlowError::Invalid("publication group scope/participants/delegate".into()));
        }
        Ok(value)
    }
}

#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenChildDescriptor {
    pub owner:OwnerToken,pub request:u64,pub allocation_operation:u64,
    pub parent_operation:u64,pub child_operation:u64,pub participants:Vec<RankComponent>,
}
impl FrozenChildDescriptor {
    pub fn from_capabilities(allocation_operation:u64,parent_operation:u64,capabilities:&[Value])->Result<Self> {
        let first=capabilities.first().ok_or_else(||DataFlowError::Invalid("frozen child has no physical participants".into()))?;
        let descriptor=Self {owner:serde_json::from_value(first["owner"].clone()).map_err(|error|DataFlowError::Invalid(error.to_string()))?,
            request:first["request"].as_u64().ok_or_else(||DataFlowError::Invalid("child request".into()))?,
            child_operation:first["operation"].as_u64().ok_or_else(||DataFlowError::Invalid("child operation".into()))?,
            allocation_operation,parent_operation,participants:capabilities.iter().map(|cap|
                serde_json::from_value(cap["participant"].clone()).map_err(|error|DataFlowError::Invalid(error.to_string()))).collect::<Result<_>>()?};
        if capabilities.iter().any(|cap|cap["owner"]!=first["owner"] || cap["request"]!=first["request"] || cap["operation"]!=first["operation"]) {
            return Err(DataFlowError::Invalid("frozen child capability scope mismatch".into()));
        }
        descriptor.check()?;Ok(descriptor)
    }
    fn check(&self)->Result<()> {
        let unique=self.participants.iter().collect::<std::collections::BTreeSet<_>>();
        if self.request==0 || self.allocation_operation==0 || self.parent_operation==0
            || self.child_operation==0 || self.child_operation==self.parent_operation || unique.is_empty()
            || unique.len()!=self.participants.len() || unique.len()>crate::types::MAX_MODEL_COMPONENTS {
            return Err(DataFlowError::Invalid("frozen child descriptor scope/participants".into()));
        }
        Ok(())
    }
    pub async fn validate_for_parent(&self,client:&RpcClient,parent_capabilities:&[Value])->Result<()> {
        self.check()?;
        let owner=serde_json::to_value(self.owner).map_err(|error|DataFlowError::Invalid(error.to_string()))?;
        // Parent request events may coalesce several components on one rank.
        // Child publication events have their own physical component coverage.
        // Authenticate the original scope here; the daemon below verifies the
        // actual parent Arc and the child's exact registered physical events.
        let mut parent_ranks=std::collections::BTreeSet::new();
        for cap in parent_capabilities {
            if cap["owner"]!=owner || cap["request"]!=self.request || cap["operation"]!=self.parent_operation {
                return Err(DataFlowError::Invalid("frozen child outside original worker parent".into()));
            }
            let participant:RankComponent=serde_json::from_value(cap["participant"].clone())?;
            parent_ranks.insert(participant.rank);
        }
        let child_ranks=self.participants.iter().map(|participant|participant.rank).collect();
        if parent_ranks.is_empty() || parent_ranks!=child_ranks {
            return Err(DataFlowError::Invalid("frozen child outside original worker parent ranks".into()));
        }
        client.call_async(json!({"method":"transfer","request":{"operation":"validate_publication_fence_v1",
            "owner":self.owner,"request":self.request,"allocation_operation":self.allocation_operation,
            "parent_operation":self.parent_operation,"child_operation":self.child_operation,"participants":self.participants}})).await?;
        Ok(())
    }
    /// Join only this child. The caller signals original-request cancellation
    /// before using this on an unattached child; no parent completion is implied.
    pub async fn drain_unexported(&self,client:&RpcClient)->Result<()> {
        loop {
            let reply=client.observe_operations_projection_async(self.owner,self.request,&[self.child_operation],false).await;
            match unexported_child_observation(reply,self.child_operation)? {
                ChildDrain::Pending=>continue,
                ChildDrain::RetainTerminal=>return Ok(()),
                ChildDrain::RetireSuccessful=>break,
            }
        }
        client.call_async(json!({"method":"transfer","request":{"operation":"retire_native_operations",
            "owner":self.owner,"request":self.request,"operations":[self.child_operation]}})).await?;
        Ok(())
    }
    /// Close original request admission before inspecting absence. A successful
    /// cancellation ACK and a subsequent authoritative empty selection together
    /// prove that this child cannot own IO or be admitted later. An observation
    /// error, retired request, or missing cancellation ACK proves nothing.
    pub async fn cancel_and_drain_unexported(&self,client:&RpcClient)->Result<()> {
        let cancelled=client.call_async(json!({"method":"transfer","request":{"operation":"cancel_request",
            "owner":self.owner,"request":self.request}})).await?;
        if cancelled["cancelled"]!=true {return Err(DataFlowError::Invalid("original request cancellation acknowledgement".into()));}
        let reply=client.call_async(json!({"method":"transfer","request":{"operation":"poll_request",
            "owner":self.owner,"request":self.request,"operation_id":self.child_operation}})).await?;
        let operations=reply["operations"].as_array()
            .ok_or_else(||DataFlowError::Invalid("cancelled child observation schema".into()))?;
        if operations.is_empty() {return Ok(());}
        if operations.len()!=1 || operations[0]["operation"].as_u64()!=Some(self.child_operation) {
            return Err(DataFlowError::Invalid("cancelled child observation identity".into()));
        }
        self.drain_unexported(client).await
    }
    pub fn capabilities(&self)->Vec<Value> {
        self.participants.iter().map(|participant|json!({"owner":self.owner,"request":self.request,
            "operation":self.child_operation,"participant":participant})).collect()
    }
}

#[derive(Debug,PartialEq,Eq)]
enum ChildDrain {Pending,RetainTerminal,RetireSuccessful}

fn unexported_child_observation(reply:Result<Value>,operation:u64)->Result<ChildDrain> {
    // Observation errors are not operation receipts, even when their wire
    // error code says Cancelled or OperationFailed. Only the correlated
    // original ledger status can establish physical completion.
    let mut reply=reply?;
    match super::operations::operation_status(&mut reply,operation) {
        Ok(std::task::Poll::Pending)=>Ok(ChildDrain::Pending),
        Ok(std::task::Poll::Ready(value))=> {
            if (value["state"]!="native_ranges_frozen" && value["state"]!="native_produced")
                || !value["cancel_requested"].is_boolean() {
                return Err(DataFlowError::Invalid("original child terminal receipt".into()));
            }
            Ok(ChildDrain::RetireSuccessful)
        },
        // Failed jobs remain in the original request ledger after draining.
        Err(DataFlowError::Cancelled|DataFlowError::OperationFailed(_))=>Ok(ChildDrain::RetainTerminal),
        Err(failure)=>Err(failure),
    }
}

#[cfg(test)]
mod publication_group_tests {
    use super::*;
    #[test]
    fn child_drain_requires_a_correlated_terminal_receipt() {
        for failure in [DataFlowError::Cancelled,DataFlowError::OperationFailed("injected observation failure".into())] {
            assert!(unexported_child_observation(Err(failure),7).is_err());
        }
        let observe=|operation,status| unexported_child_observation(Ok(json!({"operations":[{"operation":operation,"status":status}]})),7);
        for status in [json!({"state":"cancelled"}),json!({"state":"failed","quarantined":false})] {
            assert_eq!(observe(7,status.clone()).unwrap(),ChildDrain::RetainTerminal);
            assert!(observe(8,status).is_err());
        }
        assert_eq!(observe(7,json!({"state":"cancel_requested"})).unwrap(),ChildDrain::Pending);
        for status in [json!({"state":"failed","quarantined":true}),json!({"state":"failed"}),
            json!({"state":"expired"}),json!({"state":"unknown"}),json!({"state":"native_produced"})] {
            assert!(observe(7,status).is_err());
        }
        for state in ["native_ranges_frozen","native_produced"] {
            assert_eq!(observe(7,json!({"state":state,"cancel_requested":true})).unwrap(),ChildDrain::RetireSuccessful);
        }
    }
    #[test]
    fn routing_projection_preserves_native_writer_coordinates() {
        let original=PublicationGroupDescriptor {owner:OwnerToken {epoch:1,id:2},request:3,
            parent_operation:4,participants:vec![RankComponent {rank:0,component:2},RankComponent {rank:1,component:5}],
            publication_delegate:1};
        let route=original.project_participants(&[7,3]).unwrap();
        assert_eq!(route.participants,vec![RankComponent {rank:7,component:2},RankComponent {rank:3,component:5}]);
        assert_eq!(route.publication_delegate,3);
        assert_eq!(original.participants[0].rank,0);
        assert_eq!(original.publication_delegate,1);
        assert_eq!(route.owner,original.owner);
        assert_eq!(route.request,original.request);
        assert_eq!(route.parent_operation,original.parent_operation);
        assert!(PublicationGroupDescriptor::validate_collective(&[(7,vec![route.clone()]),(3,vec![route])],&[7,3]).is_ok());
        for members in [vec![],vec![7],vec![7,7]] {
            assert!(original.project_participants(&members).is_err());
        }
    }
    #[test]
    fn collective_rejects_an_entire_missing_writer_not_only_missing_reporters() {
        let group=|operation,ranks:&[u32]|PublicationGroupDescriptor {owner:OwnerToken {epoch:1,id:2},
            request:3,parent_operation:operation,participants:ranks.iter().map(|rank|RankComponent {rank:*rank,component:0}).collect(),
            publication_delegate:ranks[0]};
        let first=group(11,&[7,3]);let second=group(12,&[9]);
        let mut fragments=vec![(7,vec![first.clone()]),(3,vec![first]),(9,vec![second])];
        assert_eq!(PublicationGroupDescriptor::validate_collective(&fragments,&[7,3,9]).unwrap().len(),2);
        fragments[2].1.clear();
        assert!(PublicationGroupDescriptor::validate_collective(&fragments,&[7,3,9]).is_err(),
            "remaining groups are internally complete but an allocated worker is missing");
    }
    #[test]
    fn projects_original_groups_without_electing_delegate() {
        let cap=|rank,component,operation|json!({"owner":{"epoch":1,"id":2},"request":3,
            "operation":operation,"participant":{"rank":rank,"component":component}});
        let capabilities=vec![cap(7,0,11),cap(3,1,11)];
        let group=PublicationGroupDescriptor::from_capabilities(&capabilities,3).unwrap();
        assert_eq!(group.publication_delegate,3);
        assert_eq!(group.parent_operation,11);
        assert_eq!(group.participants.iter().map(|value|value.rank).collect::<Vec<_>>(),vec![7,3]);
        assert!(PublicationGroupDescriptor::from_capabilities(&capabilities,9).is_err());
        assert!(PublicationGroupDescriptor::from_capabilities(&[],3).is_err());
        assert!(PublicationGroupDescriptor::from_capabilities(&[cap(7,0,11),cap(7,0,11)],7).is_err());
        assert!(PublicationGroupDescriptor::from_capabilities(&[cap(7,0,11),cap(3,1,12)],7).is_err());
        let mut foreign=cap(3,1,11);foreign["request"]=json!(4);
        assert!(PublicationGroupDescriptor::from_capabilities(&[cap(7,0,11),foreign],7).is_err());
    }
}

/// Bounded transport projection only; every child is authenticated against the
/// original parent by the receiving worker before attaching its native grant.
#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenChildrenDescriptor {pub children:Vec<FrozenChildDescriptor>}
impl FrozenChildrenDescriptor {
    /// Validate the immutable routing projection before attaching children.
    /// Parent events may coalesce components, so only rank coverage must agree
    /// here; the MM verifies each child's exact event set and original parent.
    pub fn validate_publication_group(&self,group:&PublicationGroupDescriptor)->Result<()> {
        self.check()?;
        let ranks=group.participants.iter().map(|member|member.rank).collect::<std::collections::BTreeSet<_>>();
        if group.request==0 || group.parent_operation==0 || ranks.is_empty()
            || !ranks.contains(&group.publication_delegate)
            || group.participants.len()>crate::types::MAX_MODEL_COMPONENTS
            || group.participants.iter().collect::<std::collections::BTreeSet<_>>().len()!=group.participants.len() {
            return Err(DataFlowError::Invalid("original publication group identity/participants".into()));
        }
        for child in &self.children {
            if child.owner!=group.owner || child.request!=group.request || child.parent_operation!=group.parent_operation
                || child.participants.iter().map(|member|member.rank).collect::<std::collections::BTreeSet<_>>()!=ranks {
                return Err(DataFlowError::Invalid("native child differs from original publication group/ranks".into()));
            }
        }
        Ok(())
    }
    pub fn check(&self)->Result<()> {
        if self.children.is_empty() || self.children.len()>256 {
            return Err(DataFlowError::Invalid("frozen children bound".into()));
        }
        let first=&self.children[0];let mut operations=std::collections::BTreeSet::new();
        for child in &self.children {
            child.check()?;
            if child.owner!=first.owner || child.request!=first.request
                || child.allocation_operation!=first.allocation_operation || child.parent_operation!=first.parent_operation
                || child.participants!=first.participants || !operations.insert(child.child_operation) {
                return Err(DataFlowError::Invalid("frozen children mixed scope/participants or duplicate operation".into()));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod collection_tests {
    use super::*;
    fn child(operation:u64)->FrozenChildDescriptor {
        FrozenChildDescriptor::from_capabilities(2,3,&[json!({"owner":{"epoch":1,"id":2},"request":4,
            "operation":operation,"participant":{"rank":7,"component":0}})]).unwrap()
    }
    #[test]
    fn original_operation_descriptors_have_no_redundant_format_version() {
        let child=child(5);
        let group=PublicationGroupDescriptor {owner:child.owner,request:child.request,parent_operation:child.parent_operation,
            participants:child.participants.clone(),publication_delegate:7};
        let set=FrozenChildrenDescriptor {children:vec![child.clone()]};
        for (kind,mut value) in [(0,serde_json::to_value(group).unwrap()),(1,serde_json::to_value(child).unwrap()),(2,serde_json::to_value(set).unwrap())] {
            assert!(value.get("version").is_none());
            value["version"]=json!(1);
            assert!(match kind {0=>serde_json::from_value::<PublicationGroupDescriptor>(value).is_err(),
                1=>serde_json::from_value::<FrozenChildDescriptor>(value).is_err(),_=>serde_json::from_value::<FrozenChildrenDescriptor>(value).is_err()});
        }
    }
    #[test]
    fn collection_cannot_mix_original_scopes_or_repeat_children() {
        let mut set=FrozenChildrenDescriptor {children:vec![child(5),child(6)]};
        set.check().unwrap();
        set.children[1].child_operation=5;assert!(set.check().is_err());
        set.children[1]=child(6);set.children[1].parent_operation=8;assert!(set.check().is_err());
        set.children[1]=child(6);set.children[1].participants[0].rank=8;assert!(set.check().is_err());
        set.children.clear();assert!(set.check().is_err());
        set.children=(5..262).map(child).collect();assert!(set.check().is_err());
        set.children.pop();set.check().unwrap();
    }
}
