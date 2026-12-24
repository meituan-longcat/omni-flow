//! One preparation declaration. Counts/content describe demand; only the
//! original scheduler operations grant snapshot, allocation and writer authority.
use serde::{Deserialize,Serialize};
use crate::{service::models::NativeKvConfig,
    global_param::resource_prepare::ResourceDemand};

#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(tag="kind",rename_all="snake_case",deny_unknown_fields)]
pub enum ResourcePrepareSource {
    NewInput {page_ids:Vec<u64>,total_len:usize,kv_end:usize},
    /// Original completed match in this owner/request; identities and layout must match exactly.
    ExistingPrefix {match_operation:u64,page_ids:Vec<u64>,total_len:usize,kv_end:usize},
    StaticIntent {match_operation:Option<u64>,intent:crate::global_param::allocation_plan::PageAllocationIntent},
}

/// Generic compute boundary constraints, not a model/role selector.
#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(tag="kind",rename_all="snake_case",deny_unknown_fields)]
pub enum ResourcePrefixPolicy {
    Declared {constraints:crate::global_param::resource_prepare::PrefixConstraints},
    MaxAvailable {#[serde(default)] limit:Option<usize>,#[serde(default)] min_forward_rows:usize},
    Exact {rows:usize},
}

#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResourceSessionActivation {
    pub operation:u64,pub session:String,pub service_id:String,
}
#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResourceDemandPolicy {
    /// Output growth used for demand geometry, separate from extra input capacity.
    /// None preserves the allocation_budget contract.
    #[serde(default)] pub allocation_samples:Option<usize>,
    pub policy:crate::global_param::resource_policy::ResourcePolicy,
    pub retained_context:Option<usize>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResourcePrepareRequest {
    #[serde(default)] pub kv_options:Option<ResourceKvPreparation>,
    #[serde(default)] pub existing_allocations:Vec<crate::global_param::transfers::PublicationAllocation>,
    #[serde(default)] pub publication_context:Option<ResourcePublicationContext>,
    #[serde(default)] pub session_activation:Option<ResourceSessionActivation>,
    #[serde(default)] pub demand_policy:Option<ResourceDemandPolicy>,
    /// References original future producer admissions; never creates a new loan.
    #[serde(default)] pub existing_serving:Vec<ResourceServingAdmission>,
    #[serde(default)] pub serving:Vec<ResourceServingAdmission>,
    pub source_operation:u64,pub receipt_operation:u64,
    /// Omitted for read-only preparation.
    #[serde(default)] pub allocation_operation:Option<u64>,
    pub source:ResourcePrepareSource,
    #[serde(default)] pub kv:Option<NativeKvConfig>,
    pub page_size:usize,
    pub allocation_budget:usize,pub prefix:ResourcePrefixPolicy,
    #[serde(default)] pub demands:Vec<ResourceDemand>,
    /// Generic wire capability: when true and all branches of a prepared_group
    /// share an identical slot assignment, serialize the assignment once on
    /// branch 0 with `"shared_assignment": true` and null on subsequent branches.
    #[serde(default)] pub compact_aligned_assignments:bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")] pub compact_publication_context:bool,
    #[serde(default, skip_serializing_if = "Option::is_none")] pub allocation_wait_ms:Option<u64>,
}

#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(tag="kind",rename_all="snake_case",deny_unknown_fields)]
pub enum CompactIndexSet {
    Range { start: u32, len: u32 },
    Indices { indices: Vec<u32> },
}
impl CompactIndexSet {
    pub fn from_indices(indices: Vec<u32>) -> Self {
        if let Some(&first) = indices.first() {
            let contiguous = indices
                .iter()
                .enumerate()
                .all(|(offset, &value)| first.checked_add(offset as u32) == Some(value));
            if contiguous {
                return Self::Range {
                    start: first,
                    len: indices.len() as u32,
                };
            }
        } else {
            return Self::Range { start: 0, len: 0 };
        }
        Self::Indices { indices }
    }
    pub fn resolve_domains(
        &self,
        domains: &[crate::global_param::transfers::PublicationDomain],
    ) -> crate::types::Result<Vec<crate::global_param::transfers::PublicationDomain>> {
        match self {
            Self::Range { start, len } => {
                let start_idx = *start as usize;
                let end_idx = start_idx
                    .checked_add(*len as usize)
                    .ok_or_else(|| crate::types::DataFlowError::Invalid("compact publication range overflow".into()))?;
                let slice = domains.get(start_idx..end_idx).ok_or_else(|| {
                    crate::types::DataFlowError::Invalid("compact publication domain range out of bounds".into())
                })?;
                Ok(slice.to_vec())
            }
            Self::Indices { indices } => {
                let mut out = Vec::with_capacity(indices.len());
                for &idx in indices {
                    let domain = domains.get(idx as usize).ok_or_else(|| {
                        crate::types::DataFlowError::Invalid("compact publication domain index out of bounds".into())
                    })?;
                    out.push(domain.clone());
                }
                Ok(out)
            }
        }
    }
}

#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompactPublicationDomain {
    pub kind: crate::global_param::transfers::PublicationKind,
    pub resource: u32,
    pub component: String,
    pub rank: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identity: Option<crate::global_param::transfers::PublicationIdentity>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub omit_shared_identity: bool,
}

#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompactPublicationLane {
    pub lane: u32,
    pub domains: CompactIndexSet,
}

#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompactPublicationContext {
    pub compact: bool,
    pub reference: crate::global_param::transfers::PublicationContextRef,
    pub resources: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared_identity: Option<crate::global_param::transfers::PublicationIdentity>,
    pub domains: Vec<CompactPublicationDomain>,
    pub lanes: Vec<CompactPublicationLane>,
    pub allocations: Vec<crate::global_param::transfers::PublicationAllocation>,
    pub allocation_domains: CompactIndexSet,
    pub engine_lane: crate::global_param::transfers::PublicationContextLane,
    pub worker_lanes: std::collections::BTreeMap<u32, u32>,
}
impl CompactPublicationContext {
    pub fn from_parts(
        reference: crate::global_param::transfers::PublicationContextRef,
        declaration: &crate::global_param::transfers::PublicationContextDeclaration,
        allocation_domains: &[crate::global_param::transfers::PublicationDomain],
        engine_lane: crate::global_param::transfers::PublicationContextLane,
        worker_lanes: std::collections::BTreeMap<u32, u32>,
    ) -> Self {
        let mut resource_map: ahash::AHashMap<&str, u32> = ahash::AHashMap::new();
        let mut resources: Vec<String> = Vec::new();
        let mut domain_map: ahash::AHashMap<&crate::global_param::transfers::PublicationDomain, u32> =
            ahash::AHashMap::new();
        let mut unique_domains: Vec<&crate::global_param::transfers::PublicationDomain> = Vec::new();
        let shared_identity = declaration
            .lanes
            .iter()
            .flat_map(|lane| &lane.domains)
            .find_map(|domain| domain.identity.clone());
        let mut lanes = Vec::with_capacity(declaration.lanes.len());
        for lane in &declaration.lanes {
            let mut lane_indices = Vec::with_capacity(lane.domains.len());
            for domain in &lane.domains {
                let idx = if let Some(&existing) = domain_map.get(domain) {
                    existing
                } else {
                    let next = unique_domains.len() as u32;
                    domain_map.insert(domain, next);
                    unique_domains.push(domain);
                    next
                };
                lane_indices.push(idx);
            }
            lanes.push(CompactPublicationLane {
                lane: lane.lane,
                domains: CompactIndexSet::from_indices(lane_indices),
            });
        }
        let mut alloc_indices = Vec::with_capacity(allocation_domains.len());
        for domain in allocation_domains {
            let idx = if let Some(&existing) = domain_map.get(domain) {
                existing
            } else {
                let next = unique_domains.len() as u32;
                domain_map.insert(domain, next);
                unique_domains.push(domain);
                next
            };
            alloc_indices.push(idx);
        }
        let mut domains = Vec::with_capacity(unique_domains.len());
        for domain in unique_domains {
            let res_idx = if let Some(&existing) = resource_map.get(domain.resource.as_str()) {
                existing
            } else {
                let next = resources.len() as u32;
                resource_map.insert(domain.resource.as_str(), next);
                resources.push(domain.resource.clone());
                next
            };
            let (identity, omit_shared_identity) = match (&shared_identity, &domain.identity) {
                (Some(shared), Some(actual)) if shared == actual => (None, false),
                (Some(_), None) => (None, true),
                (_, other) => (other.clone(), false),
            };
            domains.push(CompactPublicationDomain {
                kind: domain.kind,
                resource: res_idx,
                component: domain.component.clone(),
                rank: domain.rank,
                identity,
                omit_shared_identity,
            });
        }
        Self {
            compact: true,
            reference,
            resources,
            shared_identity,
            domains,
            lanes,
            allocations: declaration.allocations.clone(),
            allocation_domains: CompactIndexSet::from_indices(alloc_indices),
            engine_lane,
            worker_lanes,
        }
    }
    pub fn into_parts(
        self,
    ) -> crate::types::Result<(
        crate::global_param::transfers::PublicationContextRef,
        crate::global_param::transfers::PublicationContextDeclaration,
        Vec<crate::global_param::transfers::PublicationDomain>,
    )> {
        if !self.compact {
            return Err(crate::types::DataFlowError::Invalid("compact publication context marker absent".into()));
        }
        let mut expanded = Vec::with_capacity(self.domains.len());
        for entry in self.domains {
            let resource = self.resources.get(entry.resource as usize).ok_or_else(|| {
                crate::types::DataFlowError::Invalid("compact publication resource index out of bounds".into())
            })?;
            let identity = if entry.omit_shared_identity {
                None
            } else if entry.identity.is_some() {
                entry.identity
            } else {
                self.shared_identity.clone()
            };
            expanded.push(crate::global_param::transfers::PublicationDomain {
                kind: entry.kind,
                resource: resource.clone(),
                component: entry.component,
                rank: entry.rank,
                identity,
            });
        }
        let mut lanes = Vec::with_capacity(self.lanes.len());
        for lane in self.lanes {
            lanes.push(crate::global_param::transfers::PublicationLane {
                lane: lane.lane,
                domains: lane.domains.resolve_domains(&expanded)?,
            });
        }
        let allocation_domains = self.allocation_domains.resolve_domains(&expanded)?;
        let declaration = crate::global_param::transfers::PublicationContextDeclaration {
            lanes,
            allocations: self.allocations,
        };
        Ok((self.reference, declaration, allocation_domains))
    }
}

#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResourceServingAdmission {pub operation:u64,pub binding:crate::global_param::transfers::ServingBorrow}

/// The original preparation either creates one invocation context or borrows
/// an admitted lane. Roster geometry is derived from registered resources.
#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(tag="kind",rename_all="snake_case",deny_unknown_fields)]
pub enum ResourcePublicationContext {
    Create {operation:u64},
    /// Fixed invocation roster resolved against registered resources; no allocation.
    CreateDeclared {
        operation:u64,
        #[serde(default)] kv:Vec<crate::service::models::NativeKvConfig>,
        #[serde(default)] worker_ranks:Vec<u32>,
        #[serde(default,skip_serializing_if="std::ops::Not::not")] use_prepare_kv:bool,
    },
    Join {lane:crate::global_param::transfers::PublicationContextLane},
}

/// Allocation policy and references to original held capabilities. No ready
/// flag or serialized checkpoint payload can authorize a warm allocation.
#[derive(Clone,Debug,Default,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResourceKvPreparation {
    #[serde(default)] pub extension:Option<ResourceKvExtension>,
    #[serde(default)] pub rewrite_last_full:bool,
    #[serde(default)] pub clip_source_page_id:Option<u64>,
    #[serde(default)] pub reuse:Option<crate::global_param::allocation_group::AllocationReuse>,
    #[serde(default)] pub checkpoint_operation:Option<u64>,
    /// Content declaration only; checked against canonical input pages and the original read.
    #[serde(default)] pub checkpoint_hash_ids:Option<crate::global_param::sequence::identity::IdentityRows>,
}

/// Capacity-only extension. Logical origin comes from the predecessor's
/// original MM allocation geometry, never a caller supplied token offset.
#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResourceKvExtension {
    pub predecessor:crate::global_param::transfers::PublicationAllocation,
    pub rows:usize,
}

#[cfg(test)]
mod existing_prefix_wire_tests {
    use super::*;
    #[test]
    fn existing_prefix_preserves_original_match_and_partial_input_extent() {
        let source=ResourcePrepareSource::ExistingPrefix {
            match_operation:17,page_ids:vec![11,13],total_len:7,kv_end:5};
        let encoded=serde_json::to_value(&source).unwrap();
        assert_eq!(encoded["kind"],"existing_prefix");
        let decoded:ResourcePrepareSource=serde_json::from_value(encoded.clone()).unwrap();
        assert!(matches!(decoded,ResourcePrepareSource::ExistingPrefix {
            match_operation:17,page_ids,total_len:7,kv_end:5} if page_ids==vec![11,13]));
        let mut forged=encoded;
        forged["ready"]=serde_json::json!(true);
        assert!(serde_json::from_value::<ResourcePrepareSource>(forged).is_err());
    }
}

/// Immutable inputs to one native preparation coordinator. Operation IDs name
/// original ledger entries; unused bounded materialization IDs grant nothing.
#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResourceCheckpointPreparation {
    pub source_receipt_operation:u64,pub read_operation:u64,pub cleanup_operation:u64,
    pub materialization_receipt_operation:u64,pub materialization_operations:Vec<u64>,
    pub parameter:String,pub name:String,pub chain:String,pub max_end:u64,
    pub members:Vec<crate::global_param::checkpoint::restore::RestoreMember>,
    pub other:Vec<crate::global_param::checkpoint::restore::RestoreEvidence>,
    pub hash_ids:Vec<String>,pub endpoint:crate::global_param::resource_prepare::CheckpointEndpointConstraints,
    pub fields:Vec<crate::global_param::checkpoint::geometry::CheckpointWriteField>,
}
