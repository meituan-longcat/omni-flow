//! Projections of original MM allocation receipts and writer tickets.
//! Shared by native engine owners and Python bindings. These functions never
//! allocate resources or introduce another authority for slots or publication.
use crate::types::{DataFlowError, Result};
use serde_json::Value;


/// Local, owned projection of an original allocation receipt. It owns no MM
/// resource, grant, lease state or publication authority. Access is derived from
/// logical read/COW/private positions, never inferred from physical slot values.
#[derive(Clone,Debug)]
pub struct ComponentBindingProjection {
    pub component_index:usize,
    pub pool:String,
    pub rank:u32,
    pub registered_component:String,
    pub assignment:crate::global_param::allocation_plan::PageSlotAssignment,
    pub resource_group:Option<crate::sdk::sequence::NativeResourceGroup>,
    pub resident_slots:Option<usize>,
}
impl ComponentBindingProjection {
    pub fn len(&self)->usize {self.assignment.read_slots.len()+usize::from(self.assignment.cow_slot.is_some())+self.assignment.private_slots.len()}
    pub fn is_empty(&self)->bool {self.len()==0}
    pub fn slots(&self)->impl Iterator<Item=u32>+'_ {
        self.assignment.read_slots.iter().chain(self.assignment.cow_slot.iter()).chain(self.assignment.private_slots.iter()).copied()
    }
    pub fn access(&self,position:usize)->&'static str {
        if position<self.assignment.read_slots.len() {"read"}else{"write"}
    }
    pub fn role(&self,position:usize)->Option<&'static str> {
        self.resident_slots.map(|resident|if position<resident {"resident"}else{"workspace"})
    }
}
// Serialize directly to the caller's serializer: JSON writers do not construct
// Value::Number/String per position, even with arbitrary_precision enabled.
impl serde::Serialize for ComponentBindingProjection {
    fn serialize<S:serde::Serializer>(&self,serializer:S)->std::result::Result<S::Ok,S::Error> {
        use serde::ser::{SerializeMap,SerializeSeq};
        struct Sequence<'a>(&'a ComponentBindingProjection,u8);
        impl serde::Serialize for Sequence<'_> {
            fn serialize<S:serde::Serializer>(&self,serializer:S)->std::result::Result<S::Ok,S::Error> {
                let row=self.0;let mut sequence=serializer.serialize_seq(Some(row.len()))?;
                match self.1 {
                    0=>for slot in row.slots() {sequence.serialize_element(&slot)?;},
                    1=>for position in 0..row.len() {sequence.serialize_element(&position)?;},
                    2=>for position in 0..row.len() {sequence.serialize_element(row.access(position))?;},
                    _=>for position in 0..row.len() {sequence.serialize_element(row.role(position).expect("validated role boundary"))?;},
                }
                sequence.end()
            }
        }
        struct Group<'a>(&'a crate::sdk::sequence::NativeResourceGroup);
        impl serde::Serialize for Group<'_> {
            fn serialize<S:serde::Serializer>(&self,serializer:S)->std::result::Result<S::Ok,S::Error> {
                let mut map=serializer.serialize_map(Some(2))?;
                map.serialize_entry("group_id",&self.0.group_id)?;map.serialize_entry("kind",&self.0.kind)?;map.end()
            }
        }
        // Preserve the existing Value adapter's insertion order and omission of
        // absent optional fields, independently of Rust struct field ordering.
        let mut row=serializer.serialize_map(Some(8+usize::from(self.resource_group.is_some())+usize::from(self.resident_slots.is_some())))?;
        row.serialize_entry("component_index",&self.component_index)?;
        row.serialize_entry("pool",&self.pool)?;
        row.serialize_entry("registered_component",&self.registered_component)?;
        row.serialize_entry("rank",&self.rank)?;
        row.serialize_entry("canonical_positions",&Sequence(self,1))?;
        row.serialize_entry("position_space","logical")?;
        row.serialize_entry("slots",&Sequence(self,0))?;
        row.serialize_entry("slot_access",&Sequence(self,2))?;
        if let Some(group)=&self.resource_group {row.serialize_entry("resource_group",&Group(group))?;}
        if self.resident_slots.is_some() {row.serialize_entry("slot_roles",&Sequence(self,3))?;}
        row.end()
    }
}

// Validate the local projection against the original allocation and writer.
// Rank alone is not authority: one rank may own multiple independent pools.
pub fn check_worker_publication(
    authority: &str,
    ticket: &str,
    pools: &[String],
    history: bool,
    plan: &crate::sdk::publication::PublicationPlan,
    rank: u32,
) -> Result<()> {
    use crate::{global_param::allocation_plan::PageSlotAssignment, sdk::sequence::NativeKvConfig};
    let invalid = |message: &str| DataFlowError::Invalid(message.to_owned());
    if history {
        return Err(invalid(
            "history_info has been removed; use kv_cache with direct inputs or session_hold",
        ));
    }
    let authority: Value = serde_json::from_str(authority).map_err(|e| invalid(&e.to_string()))?;
    let parent: Value = serde_json::from_str(ticket).map_err(|e| invalid(&e.to_string()))?;
    let (config, allocation, allocation_id) = (
        &authority["config"],
        &authority["receipt"],
        &authority["operation"],
    );
    if allocation_id.as_u64() != Some(plan.allocation_operation)
        || parent["operation"].as_u64() != Some(plan.parent_operation)
        || plan.request_staging
    {
        return Err(invalid(
            "publication differs from original allocation or parent",
        ));
    }
    let config: NativeKvConfig =
        serde_json::from_value(config.clone()).map_err(|e| invalid(&e.to_string()))?;
    let components = crate::sdk::kv_sequence::components(&config)?;
    let parent_components: Vec<usize> = serde_json::from_value(parent["components"].clone())
        .map_err(|e| invalid(&e.to_string()))?;
    let slots: Vec<u32> = serde_json::from_value(parent["slots"].clone())
        .map_err(|e| invalid(&e.to_string()))?;
    let first = *parent_components
        .first()
        .ok_or_else(|| invalid("original writer components absent"))?;
    let anchor = first;
    let branches = allocation["branches"]
        .as_array()
        .ok_or_else(|| invalid("original allocation branches absent"))?;
    let striped = config.has_striped_token_components()
        && parent_components.iter().any(|&idx| {
            components.get(idx).is_some_and(|c| !c.effective_page_stripe().is_full())
        });
    if striped {
        let expected = components
            .iter()
            .enumerate()
            .filter(|(index, component)| {
                parent_components.contains(index)
                    && component.rank.rank == rank
                    && pools.contains(&component.pool)
                    && branches.iter().any(|item| item["branch"].as_u64() == Some(*index as u64))
            })
            .map(|(index, _)| index)
            .collect::<Vec<_>>();
        let local = plan
            .ranks
            .iter()
            .filter(|selection| selection.participant.rank == rank)
            .collect::<Vec<_>>();
        if local.len() != expected.len() {
            return Err(invalid(
                "publication local pool coverage differs from original striped worker",
            ));
        }
        for selection in &plan.ranks {
            let index = selection.branch as usize;
            let component = components
                .get(index)
                .ok_or_else(|| invalid("publication component absent"))?;
            let branch_item = branches
                .iter()
                .find(|item| item["branch"].as_u64() == Some(index as u64))
                .ok_or_else(|| invalid("striped publication branch absent"))?;
            let branch_assign = super::kv_sequence::branch_assignment(allocation, branch_item);
            let stripe = component.effective_page_stripe();
            let local_slots: Vec<u32> = slots
                .iter()
                .filter_map(|&c| stripe.decode_local_slot(c))
                .collect();
            let branch_parent_indices = PageSlotAssignment::writable_indices(branch_assign, &local_slots)?;
            if !parent_components.contains(&index)
                || selection.participant != component.rank
                || selection.indices.iter().any(|idx| !branch_parent_indices.contains(idx))
                || (selection.participant.rank == rank && !expected.contains(&index))
            {
                return Err(invalid(
                    "publication selection exceeds original striped worker authority",
                ));
            }
        }
        return Ok(());
    }
    let assignment = branches
        .iter()
        .find(|item| item["branch"].as_u64() == Some(anchor as u64))
        .map(|item| super::kv_sequence::branch_assignment(allocation, item))
        .ok_or_else(|| invalid("original allocation anchor absent"))?;
    let parent_indices = PageSlotAssignment::writable_indices(assignment, &slots)?;
    let expected = components
        .iter()
        .enumerate()
        .filter(|(index, component)| {
            parent_components.contains(index)
                && component.rank.rank == rank
                && pools.contains(&component.pool)
        })
        .map(|(index, _)| index)
        .collect::<Vec<_>>();
    let local = plan
        .ranks
        .iter()
        .filter(|selection| selection.participant.rank == rank)
        .collect::<Vec<_>>();
    if expected.len() != pools.len() || local.len() != expected.len() {
        return Err(invalid(
            "publication local pool coverage differs from original worker",
        ));
    }
    for selection in &plan.ranks {
        let index = selection.branch as usize;
        let component = components
            .get(index)
            .ok_or_else(|| invalid("publication component absent"))?;
        if !parent_components.contains(&index)
            || selection.participant != component.rank
            || selection
                .indices
                .iter()
                .any(|index| !parent_indices.contains(index))
            || (selection.participant.rank == rank && !expected.contains(&index))
        {
            return Err(invalid(
                "publication selection exceeds original worker authority",
            ));
        }
    }
    Ok(())
}
