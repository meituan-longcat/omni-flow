//! Owned physical allocation projections returned with the allocation ACK.
use crate::global_param::allocation_plan::{AllocationSlotViews, PageSlotAssignment};
use std::collections::BTreeMap;
pub type SlotViews = (BTreeMap<String, Vec<u32>>, BTreeMap<String, Vec<u32>>);
pub type AllocationResult = (
    Option<(Vec<u32>, Option<u32>, Vec<u32>)>,
    BTreeMap<String, Vec<u32>>,
    BTreeMap<String, Vec<u32>>,
);
pub fn slot_views(views: AllocationSlotViews) -> SlotViews {
    (
        views
            .ranks
            .into_iter()
            .map(|(rank, slots)| (rank.to_string(), slots))
            .collect(),
        views.pools,
    )
}
pub fn allocation_result(
    slots: PageSlotAssignment,
    views: AllocationSlotViews,
) -> AllocationResult {
    let (ranks, pools) = slot_views(views);
    (
        Some((slots.read_slots, slots.cow_slot, slots.private_slots)),
        ranks,
        pools,
    )
}

pub fn opaque_allocation_result(pools: BTreeMap<String, Vec<u32>>) -> AllocationResult {
    (None, BTreeMap::new(), pools)
}

use crate::types::{DataFlowError, Result};
use serde_json::Value;
pub fn project_kv_allocation(
    kv: &super::sequence::NativeKvConfig,
    receipt: &Value,
) -> Result<AllocationResult> {
    if kv.is_opaque() {
        let branches = receipt["branches"]
            .as_array()
            .ok_or_else(|| DataFlowError::Invalid("opaque allocation branches absent".into()))?;
        let mut pools = std::collections::BTreeMap::new();
        for (index, component) in kv.components.iter().enumerate() {
            let branch = branches
                .iter()
                .find(|branch| branch["branch"].as_u64() == Some(index as u64))
                .ok_or_else(|| {
                    DataFlowError::Invalid("opaque allocation component absent".into())
                })?;
            let assignment = PageSlotAssignment::from_assignment(super::kv_sequence::branch_assignment(receipt, branch))?;
            if !assignment.read_slots.is_empty() || assignment.cow_slot.is_some() {
                return Err(DataFlowError::Invalid(
                    "opaque arena restore requires checkpoint protocol".into(),
                ));
            }
            pools.insert(component.pool.clone(), assignment.private_slots);
        }
        return Ok(opaque_allocation_result(pools));
    }
    if kv.independent_groups || kv.has_striped_token_components() {
        let (slots, views) = kv.allocation_projection(receipt)?;
        return Ok(allocation_result(slots, views));
    }
    let slots = PageSlotAssignment::from_ranked_receipt(receipt)?;
    let views = if kv.components.is_empty() {
        let pool = kv
            .pool
            .as_deref()
            .ok_or_else(|| DataFlowError::Invalid("KV pool absent".into()))?;
        AllocationSlotViews::from_receipt(receipt, [(kv.rank.map_or(0, |rank| rank.rank), pool)])?
    } else {
        AllocationSlotViews::from_receipt(
            receipt,
            kv.components
                .iter()
                .map(|component| (component.rank.rank, component.pool.as_str())),
        )?
    };
    Ok(allocation_result(slots, views))
}

/// Intern repeated immutable page-ID vectors before creating the JSON wire
/// tree. This shares representation only; request pins and per-component plans
/// continue to be resolved by the original MM allocation owner.
pub fn intern_read_page_sets<'a>(pages:impl IntoIterator<Item=&'a [u64]>)->(Vec<&'a [u64]>,Vec<usize>) {
    let mut sets=Vec::new();let mut indices=Vec::new();let mut interned=std::collections::HashMap::new();
    let mut previous:Option<(&'a [u64],usize)>=None;
    for ids in pages {
        // Immutable slice identity includes length and guarantees equal contents.
        // Different addresses still use content interning, including equal vectors.
        let index=if let Some((_,index))=previous.filter(|(last,_)|std::ptr::eq(*last,ids)) {index} else {
            let next=sets.len();
            *interned.entry(ids).or_insert_with(||{sets.push(ids);next})
        };
        previous=Some((ids,index));
        indices.push(index);
    }
    (sets,indices)
}

#[cfg(test)]
mod read_page_set_tests {
    use super::intern_read_page_sets;

    #[test]
    fn repeated_slice_and_equal_contents_preserve_first_set() {
        let pages=vec![11,22,33];
        let equal=vec![11,22,33];
        let reversed=vec![33,22,11];
        assert!(!std::ptr::eq(pages.as_slice(),equal.as_slice()));
        let (sets,indices)=intern_read_page_sets([
            pages.as_slice(),pages.as_slice(),equal.as_slice(),equal.as_slice(),
            reversed.as_slice(),reversed.as_slice(),pages.as_slice(),
        ]);
        assert_eq!(sets,vec![pages.as_slice(),reversed.as_slice()]);
        assert_eq!(indices,vec![0,0,0,0,1,1,0]);
        assert!(std::ptr::eq(sets[0],pages.as_slice()));
    }

    #[test]
    fn same_pointer_different_lengths_and_empty_sets_remain_distinct() {
        let pages=vec![11,22,33];
        let empty:Vec<u64>=Vec::new();
        assert_eq!(pages.as_ptr(),pages[..2].as_ptr());
        assert!(!std::ptr::eq(pages.as_slice(),&pages[..2]));
        let (sets,indices)=intern_read_page_sets([
            pages.as_slice(),&pages[..2],&pages[..2],&pages[..1],
            &pages[..0],&pages[..0],empty.as_slice(),pages.as_slice(),
        ]);
        assert_eq!(sets,vec![pages.as_slice(),&pages[..2],&pages[..1],&pages[..0]]);
        assert_eq!(indices,vec![0,1,1,2,3,3,3,0]);
        let (sets,indices)=intern_read_page_sets(std::iter::empty::<&[u64]>());
        assert!(sets.is_empty());
        assert!(indices.is_empty());
    }
}
