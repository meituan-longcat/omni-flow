//! Shared page-producer geometry, capability formatting, and bounded seal-frame
//! helpers reused by both standalone KV (`kv_sequence`) and joint History+KV
//! (`sequence`) SDK paths.

use serde_json::{json, Value};

use crate::global_param::limits::{
    MAX_SEAL_FRAME_ITEMS, MAX_SEAL_FRAME_PAGES,
};
use crate::global_param::allocation_plan::PageSlotAssignment;
use crate::lifecycle::OwnerToken;
use crate::service::models::{NativeKvComponent, NativeKvConfig};
use crate::service::transfers::{ProducerComponentRef, ProducerPageGroup, ProducerPageSet};
use crate::{DataFlowError, Result};

/// Build the per-rank JSON descriptors for a producer covering `selected`
/// component indices and `indices` writable slot positions, validating that
/// every selected branch owns all requested positions.
pub(crate) fn build_producer_ranks(
    components: &[NativeKvComponent],
    selected: &[usize],
    assignments: &[Option<&Value>],
    anchor_assignment: &Value,
    anchor_writable_len: usize,
    indices: &[usize],
) -> Result<Vec<crate::global_param::request_refs::RankSelection>> {
    let max_index = indices.iter().copied().max().unwrap_or(0);
    let mut ranks = Vec::with_capacity(selected.len());
    for &index in selected {
        let component = &components[index];
        let assignment = assignments
            .get(index)
            .and_then(|entry| *entry)
            .ok_or_else(|| DataFlowError::Invalid("allocation branch absent".into()))?;
        let writable_len = if std::ptr::eq(assignment, anchor_assignment) {
            anchor_writable_len
        } else {
            PageSlotAssignment::writable_from_assignment(assignment)?.len()
        };
        if !indices.is_empty() && max_index >= writable_len {
            return Err(DataFlowError::Invalid(
                "KV producer slot position absent from rank".into(),
            ));
        }
        ranks.push(crate::global_param::request_refs::RankSelection {
            participant: component.rank,
            branch: index as u64,
            indices: indices.to_vec(),
        });
    }
    Ok(ranks)
}

/// Build per-rank JSON descriptors for striped (`PageStripe`) token components.
/// `canonical_slots` are global widened slots (`s * D + r`); each component
/// selects only the slots where `stripe.decode_local_slot(c)` is `Some(s)`,
/// mapping `s` to its local writable index in that component's branch.
/// Branches with 0 allocated slots (absent from `receipt["branches"]`) are
/// omitted from `ranks`.
pub(crate) fn build_striped_producer_ranks(
    components: &[NativeKvComponent],
    selected: &[usize],
    assignments: &[Option<&Value>],
    canonical_slots: &[u32],
) -> Result<(Vec<usize>, Vec<crate::global_param::request_refs::RankSelection>)> {
    let mut active = Vec::with_capacity(selected.len());
    let mut ranks = Vec::with_capacity(selected.len());
    let mut total_selected = 0usize;
    for &index in selected {
        let component = &components[index];
        let Some(assignment) = assignments.get(index).and_then(|entry| *entry) else {
            continue;
        };
        let writable = PageSlotAssignment::writable_from_assignment(assignment)?;
        let stripe = component.effective_page_stripe();
        let mut local_indices = Vec::new();
        for &canonical in canonical_slots {
            if let Some(phys) = stripe.decode_local_slot(canonical) {
                let pos = writable
                    .iter()
                    .position(|&slot| slot == phys)
                    .ok_or_else(|| {
                        DataFlowError::Invalid("striped KV producer slot not writable".into())
                    })?;
                local_indices.push(pos);
            }
        }
        total_selected += local_indices.len();
        active.push(index);
        ranks.push(crate::global_param::request_refs::RankSelection {
            participant: component.rank,
            branch: index as u64,
            indices: local_indices,
        });
    }
    if total_selected == 0 {
        return Err(DataFlowError::Invalid(
            "striped KV producer selected zero writable slots".into(),
        ));
    }
    Ok((active, ranks))
}

/// Format the per-component capability descriptors shared by `KvProducer` and
/// `NativeKvProducer`.
pub(crate) fn producer_capabilities(
    owner: OwnerToken,
    request: u64,
    operation: u64,
    components: &[NativeKvComponent],
    selected: &[usize],
) -> Vec<Value> {
    selected
        .iter()
        .map(|&index| {
            let component = &components[index];
            json!({
                "owner": owner,
                "request": request,
                "operation": operation,
                "participant": component.rank,
                "pool": component.pool,
            })
        })
        .collect()
}

/// Project writer groups from an allocation receipt and `NativeKvConfig`.
/// When `filter_empty` is true, writer groups whose components have empty
/// demands or zero writable slots are omitted (matching history+KV semantics).
pub(crate) fn project_forward_groups(
    config: &NativeKvConfig,
    components: &[NativeKvComponent],
    receipt: &Value,
    assignments: &[Option<&Value>],
    filter_empty: bool,
) -> Result<Value> {
    let mut groups = config.writer_groups()?;
    if groups.is_empty() {
        groups.push((0..components.len().max(1) as u64).collect());
    }
    let mut rows = Vec::with_capacity(groups.len());
    for indices in groups {
        if filter_empty
            && indices
                .iter()
                .all(|index| config.empty_component_demand(receipt, *index as usize))
        {
            continue;
        }
        let anchor = *indices
            .first()
            .ok_or_else(|| DataFlowError::Invalid("empty writer group".into()))?
            as usize;
        let resource = config
            .resource_groups
            .iter()
            .find(|group| group.components.contains(&(anchor as u64)));
        let is_striped_token_group = config.has_striped_token_components()
            && resource.is_none_or(|g| g.kind == crate::service::models::ResourceGroupKind::TokenPages)
            && indices
                .iter()
                .any(|&idx| !components[idx as usize].effective_page_stripe().is_full());
        let slots = if is_striped_token_group {
            config.striped_token_assignment(receipt)?.writable_slots()
        } else {
            let anchor_assignment = assignments
                .get(anchor)
                .and_then(|entry| *entry)
                .ok_or_else(|| DataFlowError::Invalid("writer anchor branch absent".into()))?;
            PageSlotAssignment::writable_from_assignment(anchor_assignment)?
        };
        if filter_empty && slots.is_empty() {
            continue;
        }
        let group_components = indices
            .iter()
            .map(|&index| {
                let component = &components[index as usize];
                json!({"pool": component.pool, "rank": component.rank.rank})
            })
            .collect::<Vec<_>>();
        let mut row = json!({"components": group_components, "slots": slots});
        if let Some(group) = resource {
            row["resource_group"] = json!({"group_id": group.group_id, "kind": group.kind});
        }
        rows.push(row);
    }
    Ok(json!(rows))
}

/// Partition a sequence of `(producer_operation, page_groups, indices)` into
/// bounded `seal_native_producer_batch` frames respecting `MAX_SEAL_FRAME_ITEMS`
/// and `MAX_SEAL_FRAME_PAGES`. Any single producer exceeding `MAX_SEAL_FRAME_PAGES`
/// is returned separately so the caller can preserve the single-producer seal
/// contract.
pub(crate) enum SealFrameItem {
    Batch(Vec<Value>),
    Oversized {
        operation: u64,
        pages: Vec<ProducerPageGroup>,
        indices: Vec<usize>,
    },
}

pub(crate) fn seal_fits_single_frame_counts(plan_count: usize, total_pages: usize) -> bool {
    plan_count <= MAX_SEAL_FRAME_ITEMS && total_pages <= MAX_SEAL_FRAME_PAGES
}

pub(crate) fn partition_seal_frames(
    plans: Vec<(u64, Vec<ProducerPageGroup>, Vec<usize>)>,
    split_oversized: bool,
) -> Vec<SealFrameItem> {
    let mut frames = Vec::new();
    let mut items = Vec::new();
    let mut rows = 0usize;
    for (operation, pages, indices) in plans {
        let count = pages.iter().map(|group| group.page_ids.len()).sum::<usize>();
        if !items.is_empty() && (items.len() == MAX_SEAL_FRAME_ITEMS || rows + count > MAX_SEAL_FRAME_PAGES) {
            frames.push(SealFrameItem::Batch(std::mem::take(&mut items)));
            rows = 0;
        }
        if split_oversized && count > MAX_SEAL_FRAME_PAGES {
            frames.push(SealFrameItem::Oversized {
                operation,
                pages,
                indices,
            });
        } else {
            rows += count;
            let uniform_set = pages.len() > 1
                && pages
                    .first()
                    .is_some_and(|first| !first.page_ids.is_empty() && pages[1..].iter().all(|g| g.page_ids == first.page_ids));
            if uniform_set {
                let page_ids = pages[0].page_ids.clone();
                let components = pages
                    .into_iter()
                    .map(|g| ProducerComponentRef {
                        resource: g.resource,
                        component: g.component,
                    })
                    .collect();
                items.push(json!({
                    "producer_operation": operation,
                    "page_set": ProducerPageSet { components, page_ids },
                    "indices": indices,
                }));
            } else {
                items.push(json!({
                    "producer_operation": operation,
                    "page_groups": pages,
                    "indices": indices,
                }));
            }
        }
    }
    if !items.is_empty() {
        frames.push(SealFrameItem::Batch(items));
    }
    frames
}

#[cfg(test)]
mod tests {
    use super::*;

    fn group(n: usize) -> ProducerPageGroup {
        ProducerPageGroup {
            resource: "kv".into(),
            component: "c0".into(),
            page_ids: (0..n as u64).collect(),
        }
    }

    #[test]
    fn partition_seal_frames_respects_item_and_page_bounds() {
        let half_plus_one = MAX_SEAL_FRAME_PAGES / 2 + 1;
        let plans = vec![
            (1, vec![group(half_plus_one)], vec![0]),
            (2, vec![group(half_plus_one)], vec![1]),
            (3, vec![group(MAX_SEAL_FRAME_PAGES + 1)], vec![2]),
        ];
        assert!(!seal_fits_single_frame_counts(
            plans.len(),
            plans.iter().map(|(_, g, _)| g.iter().map(|x| x.page_ids.len()).sum::<usize>()).sum()
        ));
        let frames = partition_seal_frames(plans, true);
        assert_eq!(frames.len(), 3);
        assert!(matches!(frames[0], SealFrameItem::Batch(ref b) if b.len() == 1));
        assert!(matches!(frames[1], SealFrameItem::Batch(ref b) if b.len() == 1));
        assert!(matches!(frames[2], SealFrameItem::Oversized { operation: 3, .. }));
    }

    fn hybrid_config() -> (NativeKvConfig, Vec<NativeKvComponent>) {
        let config: NativeKvConfig = serde_json::from_value(json!({
            "resource": "kv",
            "component": "k",
            "pool": null,
            "rank": null,
            "components": [
                {"component": "full_r0", "pool": "p_full_0", "rank": {"rank": 0, "component": 0}},
                {"component": "state_r0", "pool": "p_state_0", "rank": {"rank": 0, "component": 1}},
                {"component": "full_r1", "pool": "p_full_1", "rank": {"rank": 1, "component": 0}},
                {"component": "state_r1", "pool": "p_state_1", "rank": {"rank": 1, "component": 1}}
            ],
            "independent_groups": true,
            "resource_groups": [
                {"group_id": "full", "kind": "token_pages", "components": [0, 2]},
                {"group_id": "linear_state", "kind": "state_slots", "components": [1, 3]}
            ]
        }))
        .unwrap();
        let components = config.components.clone();
        (config, components)
    }

    #[test]
    fn sparse_independent_group_receipt_omitting_empty_branches_projects_and_builds_ranks() {
        use crate::global_param::request_refs::RankComponent;
        let (config, components) = hybrid_config();
        let receipt = json!({
            "resource_demands": [
                {"group_id": "full", "resident_slots": 0, "workspace_slots": 2},
                {"group_id": "linear_state", "resident_slots": 0, "workspace_slots": 0}
            ],
            "branches": [
                {"branch": 0, "assignment": {"read_slots": [], "cow_slot": null, "private_slots": [10, 11]}},
                {"branch": 2, "assignment": {"read_slots": [], "cow_slot": null, "private_slots": [20, 21]}}
            ]
        });
        let assignments = index_branch_assignments(&receipt, components.len()).unwrap();
        assert!(assignments[0].is_some());
        assert!(assignments[1].is_none());
        assert!(assignments[2].is_some());
        assert!(assignments[3].is_none());

        let groups = project_forward_groups(&config, &components, &receipt, &assignments, true).unwrap();
        let rows = groups.as_array().unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["resource_group"]["group_id"], "full");
        assert_eq!(rows[0]["slots"], json!([10, 11]));

        let anchor = assignments[0].unwrap();
        let ranks = build_producer_ranks(&components, &[0, 2], &assignments, anchor, 2, &[0, 1]).unwrap();
        assert_eq!(ranks.len(), 2);
        assert_eq!(ranks[0].participant, RankComponent { rank: 0, component: 0 });
        assert_eq!(ranks[1].participant, RankComponent { rank: 1, component: 0 });

        let missing_err = build_producer_ranks(&components, &[1, 3], &assignments, anchor, 2, &[0]).err().unwrap();
        assert!(missing_err.to_string().contains("allocation branch absent"));
    }
}
use ahash::AHashSet;

/// Validate a subset of canonical producer slots for `publication_view`,
/// shared by `KvProducer` and `NativeKvProducer`.
pub(crate) fn validate_publication_view_slots(canonical: &[u32], selected: &[u32]) -> Result<Vec<u32>> {
    if selected.is_empty() || !all_unique_u32(selected) {
        return Err(DataFlowError::Invalid("publication view slot bounds".into()));
    }
    if selected.iter().any(|slot| !canonical.contains(slot)) {
        return Err(DataFlowError::Invalid(
            "publication view exceeds original producer".into(),
        ));
    }
    Ok(selected.to_vec())
}

/// Fast uniqueness check for slot/index slices without SipHash overhead.
pub(crate) fn all_unique_u32(values: &[u32]) -> bool {
    if values.len() <= 1 {
        return true;
    }
    if values.len() <= 16 {
        for index in 0..values.len() {
            if values[index + 1..].contains(&values[index]) {
                return false;
            }
        }
        return true;
    }
    let mut seen = AHashSet::with_capacity(values.len());
    values.iter().all(|&value| seen.insert(value))
}

/// Format a `PublicationPlan` into an inline `PublicationAdmission` JSON entry
/// for atomic single-frame `seal_native_producer_batch` submission.
pub(crate) fn publication_admission_json(plan: &super::publication::PublicationPlan) -> Value {
    json!({
        "producer_operation": plan.producer_operation,
        "allocation_operation": plan.allocation_operation,
        "parent_operation": plan.parent_operation,
        "ranks": plan.ranks,
        "request_staging": plan.request_staging,
    })
}
use crate::service::transfers::ProducerPage;

/// Expand grouped seal pages into flat `ProducerPage` entries for the legacy
/// single-producer `seal_native_producer` RPC when one producer exceeds
/// `MAX_SEAL_FRAME_PAGES`.
pub(crate) fn expand_legacy_seal_pages(groups: Vec<ProducerPageGroup>) -> Vec<ProducerPage> {
    let total = groups.iter().map(|group| group.page_ids.len()).sum();
    let mut pages = Vec::with_capacity(total);
    for group in groups {
        for page_id in group.page_ids {
            pages.push(ProducerPage {
                resource: group.resource.clone(),
                component: group.component.clone(),
                page_id,
            });
        }
    }
    pages
}

/// Build an O(1) lookup table from `branch` id to branch assignment `&Value`,
/// preserving sparse/omitted branches (e.g. empty-demand independent resource
/// groups) while avoiding repeated O(N) linear scans over `receipt["branches"]`.
pub(crate) fn index_branch_assignments<'a>(
    receipt: &'a Value,
    count: usize,
) -> Result<Vec<Option<&'a Value>>> {
    let branches = receipt["branches"]
        .as_array()
        .ok_or_else(|| DataFlowError::Invalid("allocation branches absent".into()))?;
    let mut indexed: Vec<Option<&'a Value>> = vec![None; count];
    for branch in branches {
        let id = branch["branch"].as_u64().and_then(|value| usize::try_from(value).ok());
        if let Some(entry) = id.and_then(|index| indexed.get_mut(index)) {
            entry.get_or_insert(PageSlotAssignment::branch_assignment(receipt, branch));
        }
    }
    Ok(indexed)
}
/// Maximum operation IDs per `retire_native_operations` / `poll_request` RPC wave.
pub(crate) const MAX_OPERATION_BATCH_IDS: usize = MAX_SEAL_FRAME_ITEMS;

/// Retire native operations in bounded `MAX_OPERATION_BATCH_IDS` chunks,
/// shared by both standalone KV (`kv_sequence`) and joint History+KV (`sequence`).
pub(crate) async fn retire_operations_async(
    client: &super::RpcClient,
    owner: OwnerToken,
    request: u64,
    operations: &[u64],
) -> Result<()> {
    for batch in operations.chunks(MAX_OPERATION_BATCH_IDS) {
        client
            .call_async(json!({
                "method": "transfer",
                "request": {
                    "operation": "retire_native_operations",
                    "owner": owner,
                    "request": request,
                    "operations": batch,
                }
            }))
            .await?;
    }
    Ok(())
}

/// Project expected publication ranges for a given `PublicationKind` (KV or
/// History) across prepared allocation domains, shared by standalone KV and
/// joint History+KV expectation declarations.
pub fn expected_publication_ranges(
    domains: &[crate::global_param::transfers::PublicationDomain],
    kind: crate::global_param::transfers::PublicationKind,
    start: usize,
    end: usize,
) -> Vec<crate::global_param::transfers::PublicationRange> {
    domains
        .iter()
        .filter(|domain| domain.kind == kind)
        .cloned()
        .map(|domain| crate::global_param::transfers::PublicationRange {
            domain,
            start: start as u64,
            end: end as u64,
        })
        .collect()
}

#[cfg(test)]
mod striped_producer_tests {
    use super::*;
    use crate::{
        global_param::request_refs::RankComponent,
        service::models::{NativeKvComponent, PageStripe},
    };

    #[test]
    fn build_striped_producer_ranks_keeps_readonly_stripe_with_empty_indices() {
        let components = vec![
            NativeKvComponent {
                component: "layer.0.k".into(),
                pool: "pool-r0".into(),
                rank: RankComponent { rank: 0, component: 0 },
                resource: None,
                page_stripe: Some(PageStripe { stride: 2, first: 0 }),
            },
            NativeKvComponent {
                component: "layer.0.k".into(),
                pool: "pool-r1".into(),
                rank: RankComponent { rank: 1, component: 0 },
                resource: None,
                page_stripe: Some(PageStripe { stride: 2, first: 1 }),
            },
        ];
        // Rank 0 has 1 read + 1 writable slot (phys=11 -> canonical=22).
        // Rank 1 has 1 read + 0 writable slots (still a live branch in receipt).
        let assign_r0 = json!({"read_slots": [10], "cow_slot": null, "private_slots": [11]});
        let assign_r1 = json!({"read_slots": [20], "cow_slot": null, "private_slots": []});
        let assignments = vec![Some(&assign_r0), Some(&assign_r1)];
        let (active, ranks) = build_striped_producer_ranks(
            &components,
            &[0, 1],
            &assignments,
            &[22],
        )
        .unwrap();
        assert_eq!(active, vec![0, 1]);
        assert_eq!(ranks.len(), 2);
        assert_eq!(ranks[0].indices, vec![0]);
        assert!(ranks[1].indices.is_empty());
    }
}
