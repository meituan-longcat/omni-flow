//! Shared field-storage registration helpers and KV schema re-exports.
use super::RpcClient;
use crate::types::{DataFlowError, Result};
use serde::{Deserialize, Serialize};
use serde_json::json;
#[cfg(test)]
use serde_json::Value;

pub use crate::service::models::{
    NativeKvComponent, NativeKvConfig, NativeResourceGroup, ResourceGroupKind,
};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeHistoryField {
    pub stream: String,
    pub component: String,
    pub pool: String,
    pub dtype: crate::core::layout::DType,
    pub post_shape: Vec<usize>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeHistoryColumn {
    pub name: String,
    pub dtype: crate::core::layout::DType,
    pub post_shape: Vec<usize>,
    #[serde(default, skip_serializing_if = "column_lookahead_is_zero")]
    pub content_lookahead: u64,
}
fn column_lookahead_is_zero(value: &u64) -> bool {
    *value == 0
}

/// Fixed physical blocks shared by independent logical fields. Capacity is in
/// blocks, not semantic rows; callers supply actual backend geometry.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FieldArena {
    pub block_bytes: usize,
    pub alignment: usize,
    pub blocks: usize,
}
impl FieldArena {
    pub fn validate(&self) -> Result<()> {
        let mapping_alignment = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if self.block_bytes == 0
            || self.blocks == 0
            || !self.alignment.is_power_of_two()
            || self.block_bytes % self.alignment != 0
            || mapping_alignment <= 0
            || self.alignment > mapping_alignment as usize
        {
            return Err(DataFlowError::Invalid(
                "fixed-block arena geometry/alignment".into(),
            ));
        }
        self.block_bytes
            .checked_mul(self.blocks)
            .ok_or_else(|| DataFlowError::Invalid("arena capacity overflow".into()))?;
        Ok(())
    }
}

/// Shared immutable field storage registration used by checkpoint storage.
/// Schemas choose logical row geometry; global_param owns every pool, watermark
/// and offload route.
pub(crate) fn register_field_storage(
    client: &RpcClient,
    request: u64,
    namespace: &str,
    parameter: &str,
    revision: &str,
    page_size: usize,
    pages: usize,
    columns: Vec<NativeHistoryColumn>,
    tiers: Vec<crate::service::tiering::CacheTier>,
    watermark_enabled: bool,
    watermark_batch_pages: usize,
    arena: Option<&FieldArena>,
) -> Result<(String, Vec<NativeHistoryField>)> {
    if columns.is_empty()
        || columns.len() > 4096
        || pages == 0
        || page_size == 0
        || tiers.len() > 8
        || !(1..=128).contains(&watermark_batch_pages)
    {
        return Err(DataFlowError::Invalid(
            "field storage registration geometry".into(),
        ));
    }
    let mut names = std::collections::HashSet::new();
    if columns
        .iter()
        .any(|column| column.name.is_empty() || !names.insert(column.name.as_str()))
    {
        return Err(DataFlowError::Invalid(
            "field storage duplicate or empty name".into(),
        ));
    }
    if let Some(arena) = arena {
        arena.validate()?;
    }
    let pages = arena.map_or(pages, |arena| arena.blocks);
    let column_page_bytes: Vec<usize> = columns
        .iter()
        .map(|column| {
            let bytes = column
                .post_shape
                .iter()
                .try_fold(column.dtype.bytes() as usize, |n, d| n.checked_mul(*d))
                .and_then(|n| n.checked_mul(page_size))
                .filter(|n| *n > 0)
                .ok_or_else(|| DataFlowError::Invalid("field storage bytes".into()))?;
            Ok(arena.map_or(bytes, |arena| arena.block_bytes))
        })
        .collect::<Result<Vec<_>>>()?;
    let total_page_bytes: u64 = if let Some(arena) = arena {
        u64::try_from(arena.block_bytes)
            .map_err(|_| DataFlowError::Invalid("field storage bytes".into()))?
    } else {
        column_page_bytes.iter().try_fold(0u64, |acc, &bytes| {
            acc.checked_add(u64::try_from(bytes).ok()?)
        })
        .ok_or_else(|| DataFlowError::Invalid("field storage bytes".into()))?
    };
    for tier in &tiers {
        tier.slots_for_capacity(pages, total_page_bytes)?;
    }
    let signature = blake3::hash(&if arena.is_some() {
        serde_json::to_vec(&(page_size, &columns, arena))?
    } else {
        serde_json::to_vec(&(page_size, &columns))?
    })
    .to_hex()
    .to_string();
    let identity = blake3::hash(&serde_json::to_vec(&(&parameter, &revision))?)
        .to_hex()
        .to_string();
    let resource = format!("{namespace}:{}", &identity[..32]);
    let mut fields = Vec::new();
    let mut pools = Vec::new();
    let mut routes = Vec::new();
    let align_groups = arena.is_none() && columns.len() > 1;
    let l0_group_name = format!("{resource}:l0");
    let mut aligned_group_pools: std::collections::BTreeMap<String, Vec<String>> =
        std::collections::BTreeMap::new();
    for (index, column) in columns.into_iter().enumerate() {
        let page_bytes = column_page_bytes[index];
        let pool = if arena.is_some() {
            format!("sequence-arena:{}", &identity[..32])
        } else {
            format!("{namespace}:{}:{index}", &identity[..32])
        };
        if arena.is_none() || index == 0 {
            if align_groups {
                pools.push(json!({"config":{"name":pool,"slots":pages,"page_bytes":page_bytes,"storage":{"medium":"host"}},"domain":"global","load_scope":{"kind":"shared"},"aligned_group":l0_group_name}));
                aligned_group_pools.entry(l0_group_name.clone()).or_default().push(pool.clone());
            } else {
                pools.push(json!({"config":{"name":pool,"slots":pages,"page_bytes":page_bytes,"storage":{"medium":"host"}},"domain":"global","load_scope":{"kind":"shared"}}));
            }
            let mut source = pool.clone();
            for (tier_index, tier) in tiers.iter().enumerate() {
                if matches!(tier.storage, crate::service::config::PoolStorage::Host) {
                    continue;
                }
                let slots = tier.slots_for_capacity(pages, total_page_bytes)?;
                let suffix = blake3::hash(&serde_json::to_vec(&(tier_index, &tier.storage, slots))?)
                    .to_hex()
                    .to_string();
                let target = format!("{pool}:tier:{}", &suffix[..16]);
                if align_groups {
                    let tier_group_name = format!("{resource}:t{tier_index}:{}", &suffix[..16]);
                    pools.push(json!({"config":{"name":target,"slots":slots,"page_bytes":page_bytes,"storage":tier.storage},"domain":"global","load_scope":{"kind":"shared"},"aligned_group":tier_group_name}));
                    aligned_group_pools.entry(tier_group_name).or_default().push(target.clone());
                } else {
                    pools.push(json!({"config":{"name":target,"slots":slots,"page_bytes":page_bytes,"storage":tier.storage},"domain":"global","load_scope":{"kind":"shared"}}));
                }
                routes.push(json!({"resource":resource,"source":source,"target":target,"high_percent":tier.high_percent,"low_percent":tier.low_percent,"watermark_enabled":watermark_enabled,"batch_pages":watermark_batch_pages}));
                source = target;
            }
        }
        fields.push(NativeHistoryField {
            stream: column.name.clone(),
            component: column.name,
            pool,
            dtype: column.dtype,
            post_shape: column.post_shape,
        });
    }
    let component_layouts = fields
        .iter()
        .map(|field| {
            let spec = crate::core::layout::LayoutSpec {
                version: 2,
                sub_axes: vec![vec![field.component.clone()]],
                slice_axes: vec![],
                tensor: crate::core::layout::TensorSchema {
                    page_size: if arena.is_some() { 1 } else { page_size as u64 },
                    mid_shape: vec![],
                    post_shape: arena.map_or_else(
                        || field.post_shape.iter().map(|size| *size as u64).collect(),
                        |arena| vec![arena.block_bytes as u64],
                    ),
                    dtype: if arena.is_some() {
                        crate::core::layout::DType::U8
                    } else {
                        field.dtype
                    },
                    dummy_prefix_rows: 0,
                    sliding_window: None,
                },
                codec: crate::core::layout::Codec::L1Block {},
            };
            (field.component.clone(), spec)
        })
        .collect::<std::collections::BTreeMap<_, _>>();
    let family = "sequence-fields-v1";
    let layout = crate::service::models::layout_id(family, &component_layouts)?;
    let coverage = crate::service::models::ModelCoverage {
        declarations: vec![crate::service::models::ModelDeclaration {
            rank: 0,
            tp_size: 1,
            parameter: parameter.into(),
            revision: revision.into(),
            schema: signature.clone(),
            family: family.into(),
            layout: layout.clone(),
            component_layouts: component_layouts.clone(),
            canonical_component_layouts: component_layouts.clone(),
        }],
    };
    let resource_config = json!({"name":resource,"parameter":parameter,"revision":revision,"schema":signature,"layout":layout,"component_layouts":component_layouts,"layout_coverage":coverage,"components":fields.iter().map(|f|&f.component).collect::<Vec<_>>()});
    for (index, batch) in pools.chunks(64).enumerate() {
        let resources = if index == 0 {
            vec![resource_config.clone()]
        } else {
            vec![]
        };
        let payload = json!({"method":"register","request":{"owner":client.owner()?,"request":request,"pools":batch,"resources":resources}});
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        loop {
            match client.call(payload.clone()) {
                Ok(_) => break,
                Err(DataFlowError::Busy(_)) if std::time::Instant::now() < deadline => {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(error) => return Err(error),
            }
        }
    }
    for (group_name, group_pools) in aligned_group_pools {
        let payload = json!({"method":"register_aligned_group","request":{"owner":client.owner()?,"request":request,"name":group_name,"pools":group_pools}});
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        loop {
            match client.call(payload.clone()) {
                Ok(_) => break,
                Err(DataFlowError::Busy(_)) if std::time::Instant::now() < deadline => {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(error) => return Err(error),
            }
        }
    }
    if !routes.is_empty() {
        client.call(json!({"method":"register_tier_routes","owner":client.owner()?,"request":request,"routes":routes}))?;
    }
    Ok((resource, fields))
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeAllocationBranch {
    pub branch: u64,
    pub resource: String,
    pub component: String,
    pub source: String,
    pub target: String,
    pub read_page_ids: Vec<u64>,
    pub cow_page_ids: Vec<u64>,
    pub scratch_pages: usize,
}

#[cfg(test)]
fn allocation_group_wire(
    operation: u64,
    branches: &[NativeAllocationBranch],
    aligned: bool,
) -> Value {
    use crate::service::transfers::MAX_ALLOCATION_READ_PAGE_SET_IDS;
    let inline = || json!({"operation":operation,"branches":branches,"aligned":aligned});
    if branches.len() < 2 {
        return inline();
    }
    let eligible = |branch: &&NativeAllocationBranch| {
        !branch.read_page_ids.is_empty()
            && branch.read_page_ids.len() <= MAX_ALLOCATION_READ_PAGE_SET_IDS
    };
    let (sets, indices) = super::allocation_result::intern_read_page_sets(
        branches
            .iter()
            .filter(eligible)
            .map(|branch| branch.read_page_ids.as_slice()),
    );
    let mut uses = vec![0usize; sets.len()];
    for &index in &indices {
        uses[index] += 1;
    }
    let mut read_page_sets = Vec::new();
    let shared = sets
        .into_iter()
        .zip(uses)
        .map(|(ids, count)| {
            (count > 1).then(|| {
                let index = read_page_sets.len();
                read_page_sets.push(ids);
                index
            })
        })
        .collect::<Vec<_>>();
    if read_page_sets.is_empty() {
        return inline();
    }
    let mut indices = indices.into_iter();
    let branches = branches
        .iter()
        .map(|branch| {
            let set = if eligible(&branch) {
                shared[indices.next().expect("interned branch cardinality")]
            } else {
                None
            };
            let mut wire = json!({"branch":branch.branch,"resource":branch.resource,"component":branch.component,
                "source":branch.source,"target":branch.target,"cow_page_ids":branch.cow_page_ids,
                "scratch_pages":branch.scratch_pages});
            match set {
                Some(index) => wire["read_page_set"] = json!(index),
                None => wire["read_page_ids"] = json!(branch.read_page_ids),
            }
            wire
        })
        .collect::<Vec<_>>();
    debug_assert!(indices.next().is_none());
    json!({"operation":operation,"branches":branches,"aligned":aligned,"read_page_sets":read_page_sets})
}

#[cfg(test)]
#[path = "sequence_allocation_wire_tests.rs"]
mod allocation_wire_tests;

#[cfg(test)]
mod resource_group_tests {
    use super::*;
    fn config(independent: bool, groups: Value) -> NativeKvConfig {
        serde_json::from_value(json!({"resource":"kv","component":"k","pool":null,"rank":null,
            "components":(0..4).map(|index|json!({"component":format!("c{index}"),"pool":format!("p{index}"),
                "rank":{"rank":index/2,"component":index%2}})).collect::<Vec<_>>(),
            "independent_groups":independent,"resource_groups":groups}))
        .unwrap()
    }
    #[test]
    fn request_cannot_override_registered_slot_owner() {
        for (key, value) in [
            ("same_slots", json!(true)),
            ("same_slot_groups", json!([[0, 1]])),
            ("publication_groups", json!([[0, 1], [2, 3]])),
        ] {
            let mut wire = serde_json::to_value(config(false, json!([]))).unwrap();
            wire[key] = value;
            assert!(serde_json::from_value::<NativeKvConfig>(wire).is_err());
        }
    }
    #[test]
    fn storage_groups_preserve_all_physical_participants() {
        let cfg = config(
            true,
            json!([
                {"group_id":"full","kind":"token_pages","components":[0,2]},
                {"group_id":"state","kind":"state_slots","components":[1,3]}]),
        );
        assert_eq!(cfg.writer_groups().unwrap(), vec![vec![0, 2], vec![1, 3]]);
    }
    #[test]
    fn one_full_group_uses_complete_page_protocol() {
        let cfg = config(
            false,
            json!([{"group_id":"full","kind":"token_pages","components":[0,1,2,3]}]),
        );
        assert!(cfg.writer_groups().unwrap().is_empty());
    }
    #[test]
    fn page_protocol_rejects_state_and_incomplete_or_duplicate_groups() {
        for group in [
            json!({"group_id":"state","kind":"state_slots","components":[0,1,2,3]}),
            json!({"group_id":"full","kind":"token_pages","components":[0,1,2]}),
            json!({"group_id":"full","kind":"token_pages","components":[0,1,2,2]}),
        ] {
            assert!(config(false, json!([group])).writer_groups().is_err());
        }
    }
    #[test]
    fn independent_partitions_reject_omissions_overlap_and_duplicate_names() {
        for groups in [
            json!([{"group_id":"full","kind":"token_pages","components":[0,1,2]}]),
            json!([{"group_id":"a","kind":"token_pages","components":[0,1]},
                   {"group_id":"b","kind":"state_slots","components":[1,2,3]}]),
            json!([{"group_id":"a","kind":"token_pages","components":[0,1]},
                   {"group_id":"a","kind":"state_slots","components":[2,3]}]),
        ] {
            assert!(config(true, groups).writer_groups().is_err());
        }
    }
    #[test]
    fn independent_projection_keeps_state_out_of_token_rank_views() {
        let cfg = config(
            true,
            json!([
                {"group_id":"state","kind":"state_slots","components":[0,2]},
                {"group_id":"full","kind":"token_pages","components":[1,3]}]),
        );
        let receipt = json!({"branches":[
            {"branch":3,"assignment":{"read_slots":[],"cow_slot":null,"private_slots":[30,31,32]}},
            {"branch":0,"assignment":{"read_slots":[],"cow_slot":null,"private_slots":[8]}},
            {"branch":2,"assignment":{"read_slots":[],"cow_slot":null,"private_slots":[18]}},
            {"branch":1,"assignment":{"read_slots":[],"cow_slot":null,"private_slots":[20,21,22]}}]});
        let (slots, views) = cfg.allocation_projection(&receipt).unwrap();
        assert_eq!(slots.private_slots, vec![20, 21, 22]);
        assert_eq!(views.ranks[&0], vec![20, 21, 22]);
        assert_eq!(views.ranks[&1], vec![30, 31, 32]);
        assert_eq!(views.pools["p0"], vec![8]);
        assert_eq!(views.pools["p2"], vec![18]);
        assert_eq!(cfg.token_component_indices().unwrap(), vec![1, 3]);
    }
    #[test]
    fn independent_groups_reject_ambiguous_token_groups() {
        let cfg = config(
            true,
            json!([
                {"group_id":"full-a","kind":"token_pages","components":[0,1]},
                {"group_id":"full-b","kind":"token_pages","components":[2,3]}]),
        );
        assert!(cfg.token_component_indices().is_err());
    }
}
