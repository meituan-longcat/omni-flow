//! Shared immutable resource demand planning. No IO, slot ownership or executor lives here.
use crate::{service::models::NativeKvConfig,global_param::allocation_plan::PageAllocationIntent,
    types::{DataFlowError,Result}};
use serde::{Serialize,Deserialize};

/// One component's independent working-set demand; immutable in the native operation.
#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComponentIntent {pub component_index:usize,pub intent:PageAllocationIntent}
/// Counts supplied by the engine, never physical slot IDs or resource owners.
#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResourceDemand {pub group_id:String,pub resident_slots:usize,#[serde(default)]pub workspace_slots:usize}
/// Plan cold independent groups under the original request's atomic allocation.
/// Warm state restore needs an explicit checkpoint; token hashes alone cannot
/// prove that a window/linear state represents the selected prefix.
/// Extra private capacity for an explicitly declared aligned token domain.
/// Resident geometry remains the canonical prefix/COW/tail plan.
pub(crate) fn aligned_workspace_slots(config:&NativeKvConfig,resident:usize,demands:&[ResourceDemand])->Result<usize> {
    if demands.is_empty() {return Ok(0);}
    let [group]=config.resource_groups.as_slice() else {
        return Err(DataFlowError::Invalid("aligned workspace requires one token group".into()));
    };
    let [demand]=demands else {return Err(DataFlowError::Invalid("aligned workspace demand coverage".into()));};
    if config.independent_groups || group.kind!=crate::service::models::ResourceGroupKind::TokenPages
        || group.group_id!=demand.group_id || demand.resident_slots!=resident
        || resident.checked_add(demand.workspace_slots).filter(|n|*n<=65536).is_none() {
        return Err(DataFlowError::Invalid("aligned workspace geometry".into()));
    }
    Ok(demand.workspace_slots)
}
pub fn cold_component_intents(config:&NativeKvConfig,token_intent:&PageAllocationIntent,demands:&[ResourceDemand])->Result<Vec<ComponentIntent>> {
    component_intents(config,token_intent,demands,false)
}
pub(crate) fn component_intents(config:&NativeKvConfig,token_intent:&PageAllocationIntent,demands:&[ResourceDemand],restored:bool)->Result<Vec<ComponentIntent>> {
    use crate::service::models::ResourceGroupKind;
    config.writer_groups()?;
    if !config.independent_groups || demands.len()!=config.resource_groups.len()
        || (!restored && (!token_intent.read_page_ids.is_empty() || token_intent.cow_source_page_id.is_some())) {
        return Err(DataFlowError::Invalid("cold resource demands require all independent groups and no cached state".into()));
    }
    let mut by_name=std::collections::HashMap::new();
    for demand in demands {
        if demand.group_id.is_empty() || demand.group_id.len()>128 || by_name.insert(demand.group_id.as_str(),demand).is_some() {
            return Err(DataFlowError::Invalid("resource demand identity".into()));
        }
    }
    let mut intents=Vec::new();let mut token_groups=0;
    for group in &config.resource_groups {
        let demand=by_name.get(group.group_id.as_str()).ok_or_else(||DataFlowError::Invalid("resource demand omits registered group".into()))?;
        let count=demand.resident_slots.checked_add(demand.workspace_slots).filter(|n|*n<=65536)
            .ok_or_else(||DataFlowError::Invalid("resource demand capacity overflow".into()))?;
        if group.kind==ResourceGroupKind::TokenPages {
            token_groups+=1;
            if demand.resident_slots!=token_intent.private_pages+token_intent.read_page_ids.len()+usize::from(token_intent.cow_source_page_id.is_some()) {
                return Err(DataFlowError::Invalid("full token demand must preserve page allocation geometry".into()));
            }
        }
        for index in &group.components {
            intents.push(ComponentIntent {component_index:*index as usize,intent:PageAllocationIntent {
                read_page_ids:if group.kind==ResourceGroupKind::TokenPages {token_intent.read_page_ids.clone()} else {vec![]},
                cow_source_page_id:if group.kind==ResourceGroupKind::TokenPages {token_intent.cow_source_page_id} else {None},
                private_pages:if group.kind==ResourceGroupKind::TokenPages {token_intent.private_pages.checked_add(demand.workspace_slots).ok_or_else(||DataFlowError::Invalid("token workspace overflow".into()))?} else {count},
                cow_valid_bytes:if group.kind==ResourceGroupKind::TokenPages {token_intent.cow_valid_bytes} else {None}}});
        }
    }
    if config.is_opaque() {
        if token_groups!=0 || demands.iter().any(|demand|demand.resident_slots!=0) {
            return Err(DataFlowError::Invalid("opaque cold arenas require private workspace-only demands".into()));
        }
    } else if token_groups!=1 {return Err(DataFlowError::Invalid("page sequence requires one canonical token group".into()));}
    intents.sort_by_key(|intent|intent.component_index);
    Ok(intents)
}

pub fn constrain_atomic_prefix(
    hit: usize,
    ranges: impl IntoIterator<Item = (usize, usize)>,
) -> Result<usize> {
    let mut previous = 0;
    let mut selected = hit;
    for (start, end) in ranges {
        if start < previous || start >= end {
            return Err(DataFlowError::Invalid(
                "atomic groups must be ordered, disjoint token ranges".into(),
            ));
        }
        if start < selected && selected < end {
            selected = start;
        }
        previous = end;
    }
    Ok(selected)
}

/// Resource reuse constraints declared by any Compute consumer. Available
/// rows prove a pinned source; selected rows describe what will be reused.
/// Recomputing rows never weakens the required-source check.
#[derive(Clone,Debug,Default,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrefixConstraints {
    #[serde(default)] pub required_available_rows:usize,
    #[serde(default)] pub limit:Option<usize>,
    #[serde(default)] pub min_forward_rows:usize,
    #[serde(default)] pub forward_all:bool,
    #[serde(default)] pub atomic_ranges:Vec<[usize;2]>,
    /// Zero means the consumer imposes no chunk capacity limit.
    #[serde(default)] pub chunk_rows:usize}
impl PrefixConstraints {
    pub fn select(&self,total:usize,available:usize)->Result<usize> {
        if available>total {return Err(DataFlowError::Invalid("matched KV exceeds leased input".into()));}
        if available<self.required_available_rows {
            return Err(DataFlowError::Invalid(format!("required KV prefix is unavailable: matched={available}, required={}",self.required_available_rows)));
        }
        let selected=available.min(self.limit.unwrap_or(total)).min(total.saturating_sub(self.min_forward_rows));
        let selected=self.constrain_endpoint(total,selected)?;
        Ok(if self.forward_all {0}else{selected})
    }
    /// Check every range even after an earlier range reduced the endpoint.
    /// Checkpoint selection may use this before loading a candidate endpoint.
    pub fn constrain_endpoint(&self,total:usize,selected:usize)->Result<usize> {
        constrain_atomic_endpoint(&self.atomic_ranges,total,selected,self.chunk_rows)
    }
}
/// Borrowed range validation shared by MM and native Compute adapters.
pub fn constrain_atomic_endpoint(ranges:&[[usize;2]],total:usize,selected:usize,chunk_rows:usize)->Result<usize> {
    if selected>total {return Err(DataFlowError::Invalid("atomic prefix exceeds sequence".into()));}
    let selected=constrain_atomic_prefix(selected,ranges.iter().map(|&[start,end]|(start,end)))?;
    for &[start,end] in ranges {
        if end>total {return Err(DataFlowError::Invalid("atomic prefill range exceeds sequence".into()));}
        if chunk_rows>0 && end-start>chunk_rows {
            return Err(DataFlowError::Invalid("atomic prefill block exceeds scheduler chunk capacity".into()));
        }
    }
    Ok(selected)
}
#[cfg(test)]
mod prefix_constraints_tests {
    use super::*;
    #[test]
    fn source_requirement_survives_recompute_and_partial_hits() {
        let mut c=PrefixConstraints {required_available_rows:8,forward_all:true,..Default::default()};
        assert!(c.select(10,7).is_err());assert_eq!(c.select(10,8).unwrap(),0);
        c.forward_all=false;c.min_forward_rows=1;c.required_available_rows=0;
        assert_eq!(c.select(10,10).unwrap(),9);assert_eq!(c.select(10,8).unwrap(),8);
        c.required_available_rows=8;
        assert_eq!(c.select(10,8).unwrap(),8);
        c.required_available_rows=0;
        c.limit=Some(3);assert_eq!(c.select(10,8).unwrap(),3);
        assert!(c.select(10,11).is_err());
    }
    #[test]
    fn all_atomic_ranges_are_validated_even_for_zero_reuse() {
        let mut c=PrefixConstraints {atomic_ranges:vec![[2,5],[7,10]],chunk_rows:3,..Default::default()};
        assert_eq!(c.select(10,4).unwrap(),2);assert_eq!(c.select(10,5).unwrap(),5);
        assert_eq!(c.select(10,8).unwrap(),7);
        c.forward_all=true;c.atomic_ranges.push([9,10]);assert!(c.select(10,0).is_err());
        c.atomic_ranges=vec![[11,12]];assert!(c.select(10,0).is_err());
        c.atomic_ranges=vec![[2,6]];assert!(c.select(10,0).is_err());
    }
}

pub use crate::global_param::sequence::sequence_prepare::kv_input_pages;
pub(crate) use crate::global_param::sequence::sequence_prepare::checkpoint_input_prefix;

/// Select from an original static read/COW/private declaration. Dropped read
/// pages become private capacity; an explicit COW remains only when all reads
/// are retained. Availability must come from the original request match.
pub fn select_static_intent(intent:&PageAllocationIntent,page_size:usize,
    available_rows:usize,prefix_rows:usize)->Result<PageAllocationIntent> {
    if page_size==0 || prefix_rows>available_rows {
        return Err(DataFlowError::Invalid("static prefix exceeds original match".into()));
    }
    let read_rows=intent.read_page_ids.len().checked_mul(page_size)
        .ok_or_else(||DataFlowError::Invalid("static prefix overflow".into()))?;
    if available_rows>read_rows {
        return Err(DataFlowError::Invalid("static match exceeds original read declaration".into()));
    }
    let total=intent.read_page_ids.len().checked_add(usize::from(intent.cow_source_page_id.is_some()))
        .and_then(|count|count.checked_add(intent.private_pages))
        .ok_or_else(||DataFlowError::Invalid("static allocation overflow".into()))?;
    let full=prefix_rows/page_size;
    let cow=if prefix_rows%page_size!=0 {Some(*intent.read_page_ids.get(full)
        .ok_or_else(||DataFlowError::Invalid("static residual source absent".into()))?)}
        else if full==intent.read_page_ids.len() {intent.cow_source_page_id}else{None};
    Ok(PageAllocationIntent {read_page_ids:intent.read_page_ids[..full].to_vec(),cow_source_page_id:cow,
        private_pages:total-full-usize::from(cow.is_some()),
        cow_valid_bytes:if cow==intent.cow_source_page_id {intent.cow_valid_bytes} else {None}})
}

#[cfg(test)]
mod static_intent_tests {
    use super::*;
    #[test]
    fn selected_static_intent_preserves_capacity_and_explicit_cow() {
        let original=PageAllocationIntent {read_page_ids:vec![11,13],cow_source_page_id:Some(17),private_pages:3, cow_valid_bytes: None};
        for (prefix,reads,cow,private) in [(0,vec![],None,6),(3,vec![],Some(11),5),
            (4,vec![11],None,5),(7,vec![11],Some(13),4),(8,vec![11,13],Some(17),3)] {
            let selected=select_static_intent(&original,4,8,prefix).unwrap();
            assert_eq!(selected.read_page_ids,reads);assert_eq!(selected.cow_source_page_id,cow);
            assert_eq!(selected.private_pages,private);
        }
        assert!(select_static_intent(&original,4,4,5).is_err());
        assert!(select_static_intent(&original,4,9,4).is_err());
        assert!(select_static_intent(&original,0,0,0).is_err());
    }
    #[test]
    fn static_all_private_and_overflow_are_explicit() {
        let mut original=PageAllocationIntent {read_page_ids:vec![],cow_source_page_id:None,private_pages:5, cow_valid_bytes: None};
        assert_eq!(select_static_intent(&original,4,0,0).unwrap().private_pages,5);
        original.private_pages=usize::MAX;original.cow_source_page_id=Some(1);
        assert!(select_static_intent(&original,4,0,0).is_err());
    }
}

#[derive(Clone,Debug,serde::Serialize,serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointEndpointConstraints {
    pub total_rows:usize,
    #[serde(default)] pub atomic_ranges:Vec<[usize;2]>,
    #[serde(default)] pub chunk_rows:usize}
impl CheckpointEndpointConstraints {
    pub(crate) fn accepts(&self,end:u64)->Result<bool> {
        let end=usize::try_from(end).map_err(|_|DataFlowError::Invalid("checkpoint endpoint overflow".into()))?;
        Ok(crate::global_param::resource_prepare::constrain_atomic_endpoint(
            &self.atomic_ranges,self.total_rows,end,self.chunk_rows)?==end)
    }
}
