//! Immutable consumer geometry and pure execution-demand arithmetic.
//!
//! This module neither admits resources nor restores checkpoints. Callers supply
//! the FINAL selected prefix after policy and snapshot validation. The existing
//! `restored` argument controls geometry checks only; it is not a capability or
//! a wire declaration and cannot authorize warm window/state reuse. MM callers
//! must validate their original snapshot/resource authority separately before
//! using a nonzero restored prefix. Capacity reservation alone is never proof.
use serde::{Deserialize,Serialize};
use std::io;
fn invalid(message:&str)->io::Error {io::Error::new(io::ErrorKind::InvalidInput,message)}

/// Registered resource geometry and resolved engine workspace bounds. These
/// declarations are frozen at startup; request-dependent arithmetic stays native.
#[derive(Clone, Debug, Deserialize, Serialize, Default)]
#[serde(deny_unknown_fields)]
pub struct ResourcePolicy {
    #[serde(default)] pub groups: Vec<ResourceGeometry>,
    #[serde(default)] pub chunk_tokens: usize,
    #[serde(default)] pub draft_tokens: usize,
    #[serde(default)] pub linear_tracking_slots: usize,
    #[serde(default)] pub linear_auxiliary_mapped: bool,
    #[serde(default)] pub state_workspace_slots: std::collections::BTreeMap<String,usize>,
    /// Physical workspace bounds declared by the consumer, never token counts.
    #[serde(default)] pub arena_workspace_slots: std::collections::BTreeMap<String,usize>,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ResourceGeometry {
    pub group_id: String,
    pub kind: String,
    pub page_size: usize,
    #[serde(default)] pub sliding_window: Option<usize>,
}
impl ResourcePolicy {
    /// Retained executions grow token pages only. Their other groups must
    /// cover every later activation, including one larger than the first prompt.
    /// Use engine limits rather than input-dependent scratch capacity; MM still
    /// owns admission, storage and reclamation of the original allocation.
    pub fn execution_demands(&self,total:usize,prefix:usize,output:usize,restored:bool,
        retained_context:Option<usize>)
        ->io::Result<Vec<crate::global_param::resource_prepare::ResourceDemand>> {
        let mut demands=self.demands(total,prefix,output,restored)?;
        if let Some(context)=retained_context {
            if context==0 || total>context {return Err(invalid("retained input exceeds engine context"));}
            let bounds=self.demands(context,0,0,false)?;
            for ((demand,bound),group) in demands.iter_mut().zip(bounds).zip(&self.groups) {
                if group.kind!="token_pages" {
                    demand.resident_slots=demand.resident_slots.max(bound.resident_slots);
                    demand.workspace_slots=demand.workspace_slots.max(bound.workspace_slots);
                }
            }
        }
        Ok(demands)
    }
    pub fn demands(&self,total:usize,prefix:usize,output:usize,restored:bool)
        ->io::Result<Vec<crate::global_param::resource_prepare::ResourceDemand>> {
        use crate::global_param::resource_prepare::ResourceDemand;
        if prefix>total {return Err(invalid("resource prefix exceeds input"));}
        let add=|a:usize,b:usize|a.checked_add(b).ok_or_else(||invalid("resource demand overflow"));
        let end=add(total,output)?;
        let extend=total-prefix;
        let chunk=if self.chunk_tokens==0 {extend}else{extend.min(self.chunk_tokens)};
        let mut names=std::collections::BTreeSet::new();
        let mut result=Vec::with_capacity(self.groups.len());
        for group in &self.groups {
            if group.group_id.is_empty() || !names.insert(group.group_id.as_str()) || group.page_size==0 {
                return Err(invalid("invalid registered resource geometry"));
            }
            let size=group.page_size;
            let boundary=|tokens:usize|->io::Result<usize> {
                if tokens==0 {Ok(0)}else{Ok(add(tokens,size-1)?.div_ceil(size))}
            };
            let (resident_slots,workspace_slots)=match group.kind.as_str() {
                "token_pages"=>(end.div_ceil(size),boundary(self.draft_tokens)?),
                "window_pages"=>{
                    if prefix>0 && !restored {return Err(invalid("window prefix requires its restored checkpoint"));}
                    let window=group.sliding_window.filter(|size|*size>0).ok_or_else(||invalid("window resource requires its registered window"))?;
                    (boundary(end.min(window))?,boundary(add(chunk,self.draft_tokens)?)?)
                },
                "arena_slots"=>{
                    if prefix != 0 || restored {
                        return Err(invalid("opaque workspace cannot restore a token prefix"));
                    }
                    let slots=self.arena_workspace_slots.get(&group.group_id).copied()
                        .filter(|slots| *slots>0 && *slots<=65536)
                        .ok_or_else(||invalid("arena requires a bounded consumer workspace declaration"))?;
                    (0,slots)
                },
                "state_slots"=>{
                    if size!=1 {return Err(invalid("state slots must have unit geometry"));}
                    if prefix>0 && !restored {return Err(invalid("state prefix requires its restored checkpoint"));}
                    if self.draft_tokens>0 && !self.linear_auxiliary_mapped {return Err(invalid("speculative state requires mapped auxiliary storage"));}
                    (1,add(self.linear_tracking_slots,self.state_workspace_slots.get(&group.group_id).copied().unwrap_or(0))?)
                },
                _=>return Err(invalid("resource kind requires an explicit engine layout")),
            };
            result.push(ResourceDemand {group_id:group.group_id.clone(),resident_slots,workspace_slots});
        }
        if self.state_workspace_slots.keys().any(|name|!self.groups.iter().any(|group|&group.group_id==name && group.kind=="state_slots")) {
            return Err(invalid("workspace declaration names an unregistered state group"));
        }
        if self.arena_workspace_slots.keys().any(|name|!self.groups.iter().any(|group|
            &group.group_id==name && group.kind=="arena_slots")) {
            return Err(invalid("workspace declaration names an unregistered arena group"));
        }
        let arenas=self.groups.iter().filter(|group|group.kind=="arena_slots").count();
        if arenas!=0 && arenas!=self.groups.len() {
            return Err(invalid("opaque arenas cannot be mixed with token checkpoint groups"));
        }
        // Preserve the original uniform token allocator's prefix/COW calculation.
        if self.state_workspace_slots.is_empty() && (self.groups.is_empty() ||
            (self.groups.len()==1 && self.groups[0].kind=="token_pages" && self.draft_tokens==0)) {
            result.clear();
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn mixed_policy()->ResourcePolicy {
        ResourcePolicy {groups:vec![
            ResourceGeometry {group_id:"full".into(),kind:"token_pages".into(),page_size:16,sliding_window:None},
            ResourceGeometry {group_id:"window".into(),kind:"window_pages".into(),page_size:16,sliding_window:Some(64)},
            ResourceGeometry {group_id:"state".into(),kind:"state_slots".into(),page_size:1,sliding_window:None}],
            chunk_tokens:128,linear_tracking_slots:2,..Default::default()}
    }
    #[test]
    fn opaque_capacity_uses_consumer_units_not_token_pages() {
        let mut policy=ResourcePolicy {groups:vec![ResourceGeometry {
            group_id:"workspace".into(),kind:"arena_slots".into(),page_size:1,sliding_window:None}],
            arena_workspace_slots:std::collections::BTreeMap::from([("workspace".into(),3)]),
            ..Default::default()};
        for tokens in [0,1,4096] {
            let demand=policy.execution_demands(tokens,0,32,false,Some(8192)).unwrap();
            assert_eq!((demand[0].resident_slots,demand[0].workspace_slots),(0,3));
        }
        assert!(policy.demands(12,1,0,false).is_err());
        assert!(policy.demands(12,0,0,true).is_err());
        policy.arena_workspace_slots.insert("unknown".into(),1);
        assert!(policy.demands(0,0,0,false).is_err());
        policy.arena_workspace_slots.clear();
        assert!(policy.demands(0,0,0,false).is_err());
    }
    #[test]
    fn mixed_resource_units_match_original_engine_bounds() {
        let policy=mixed_policy();
        let demands=policy.demands(1025,100,31,true).unwrap();
        assert_eq!(demands.iter().map(|d|(d.resident_slots,d.workspace_slots)).collect::<Vec<_>>(),
            vec![(66,0),(5,9),(1,2)]);
        assert!(policy.demands(1025,100,31,false).is_err());
        assert!(policy.demands(usize::MAX,0,1,false).is_err());
    }
    #[test]
    fn demand_rejects_missing_auxiliary_mapping_and_foreign_workspace() {
        let mut policy=mixed_policy();policy.draft_tokens=8;
        assert!(policy.demands(30,0,2,false).is_err());
        policy.linear_auxiliary_mapped=true;
        assert_eq!(policy.demands(30,0,2,false).unwrap()[0].workspace_slots,2);
        policy.state_workspace_slots.insert("unknown".into(),1);
        assert!(policy.demands(30,0,2,false).is_err());
    }

    #[test]
    fn retained_non_token_groups_cover_later_activations_without_overallocating_token_pages() {
        let mut policy=mixed_policy();policy.draft_tokens=8;policy.linear_auxiliary_mapped=true;
        let held=policy.execution_demands(3,0,1,false,Some(4096)).unwrap();
        let short=policy.demands(3,0,1,false).unwrap();
        assert_eq!((held[0].resident_slots,held[0].workspace_slots),
            (short[0].resident_slots,short[0].workspace_slots));
        for total in [3,63,129,1024,4096] {
            let later=policy.demands(total,total.saturating_sub(129),0,true).unwrap();
            for index in 1..held.len() {
                assert!(held[index].resident_slots>=later[index].resident_slots);
                assert!(held[index].workspace_slots>=later[index].workspace_slots);
            }
        }
        // Reserving capacity never supplies a missing restore proof.
        assert!(policy.execution_demands(3,1,1,false,Some(4096)).is_err());
        assert!(policy.execution_demands(3,0,1,false,Some(2)).is_err());
        policy.chunk_tokens=0;
        let held=policy.execution_demands(3,0,1,false,Some(4096)).unwrap();
        assert_eq!(held[1].workspace_slots,policy.demands(4096,0,0,false).unwrap()[1].workspace_slots);
        let uniform=ResourcePolicy {groups:vec![mixed_policy().groups.remove(0)],..Default::default()};
        assert!(uniform.execution_demands(3,0,1,false,Some(4096)).unwrap().is_empty());
    }

    #[test]
    fn final_prefix_controls_window_workspace_without_changing_resident_geometry() {
        let policy=mixed_policy();
        let cold=policy.demands(200,0,0,false).unwrap();
        let final_prefix=policy.demands(200,199,0,true).unwrap();
        assert_eq!(cold.iter().map(|d|d.resident_slots).collect::<Vec<_>>(),vec![13,5,1]);
        assert_eq!(final_prefix.iter().map(|d|d.resident_slots).collect::<Vec<_>>(),vec![13,5,1]);
        assert_eq!(cold[1].workspace_slots,9);
        assert_eq!(final_prefix[1].workspace_slots,1);
        assert!(policy.demands(200,199,0,false).is_err());
        assert!(policy.demands(200,201,0,true).is_err());
    }
    #[test]
    fn shared_policy_preserves_all_checked_arithmetic_edges() {
        let mut policy=mixed_policy();
        assert!(policy.demands(usize::MAX,0,1,false).is_err());
        policy.draft_tokens=usize::MAX;policy.linear_auxiliary_mapped=true;
        assert!(policy.demands(1,0,0,false).is_err());
        policy.draft_tokens=0;policy.linear_tracking_slots=usize::MAX;
        policy.state_workspace_slots.insert("state".into(),1);
        assert!(policy.demands(1,0,0,false).is_err());
        policy.state_workspace_slots.clear();policy.linear_tracking_slots=0;
        policy.groups[0].page_size=0;
        assert!(policy.demands(1,0,0,false).is_err());
        policy.groups[0].page_size=16;policy.groups[1].sliding_window=Some(0);
        assert!(policy.demands(1,0,0,false).is_err());
    }
    #[test]
    fn immutable_policy_roundtrip_does_not_add_restored_authority_field() {
        let policy=mixed_policy();let mut wire=serde_json::to_value(&policy).unwrap();
        let roundtrip:ResourcePolicy=serde_json::from_value(wire.clone()).unwrap();
        assert_eq!(policy.demands(1025,100,31,true).unwrap(),roundtrip.demands(1025,100,31,true).unwrap());
        wire.as_object_mut().unwrap().insert("restored".into(),serde_json::json!(true));
        assert!(serde_json::from_value::<ResourcePolicy>(wire).is_err());
    }
}
