//! Immutable model wiring, not resource ownership. Cross-process compute
//! discovers the exact registered component pools; grants remain request-owned.
use super::config::ResourceConfig;
use crate::core::layout::LayoutSpec;
use serde::{Deserialize,Serialize};
use std::collections::{BTreeMap,BTreeSet};
use crate::{Result,DataFlowError,core::layout::{LayoutLimits,ShardSpec,ReshardPlan}};
/// Original registration users which jointly reserve one private workspace.
/// This identifies allocation participants, never model content or algorithms.
#[derive(Clone,Debug,PartialEq,Eq,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct WorkspaceRegistration {
    pub owner:crate::lifecycle::OwnerToken,pub request:u64,pub pools:Vec<String>}
pub fn canonical_workspace_cohort(mut rows:Vec<WorkspaceRegistration>)->Result<Vec<WorkspaceRegistration>> {
    if rows.is_empty() || rows.len()>256 {return Err(DataFlowError::Invalid("workspace cohort bound".into()));}
    let mut scopes=std::collections::HashSet::new();
    for row in &mut rows {
        row.pools.sort();
        if row.owner.id==0 || row.owner.epoch==0 || row.request==0
            || row.pools.is_empty() || row.pools.len()>crate::types::MAX_MODEL_COMPONENTS
            || row.pools.iter().any(String::is_empty) || row.pools.windows(2).any(|p|p[0]==p[1])
            || !scopes.insert((row.owner,row.request)) {
            return Err(DataFlowError::Invalid("invalid workspace cohort registration".into()));
        }
    }
    rows.sort_by(|a,b|a.pools.cmp(&b.pools));
    if rows.windows(2).any(|r|r[0].pools==r[1].pools) {
        return Err(DataFlowError::Invalid("duplicate workspace cohort member".into()));
    }
    Ok(rows)
}
#[derive(Clone,Debug,PartialEq,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelDeclaration {
    pub rank:u32,pub tp_size:u32,pub parameter:String,pub revision:String,pub schema:String,
    pub family:String,pub layout:String,pub component_layouts:BTreeMap<String,LayoutSpec>,
    pub canonical_component_layouts:BTreeMap<String,LayoutSpec>}
/// Ordered TP/CP members, followed by PP stages, in one physical slot domain.
/// This affects backing/group ownership only; ModelDeclaration content identity
/// and canonical cold inventory are independent of physical placement.
#[derive(Clone,Debug,PartialEq,Eq,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelSlotMember {pub rank:u32,pub mm_endpoint:String,pub mm_epoch:u64,pub device:Option<u32>}
#[derive(Clone,Debug,PartialEq,Eq,Deserialize,Serialize)]
#[serde(transparent)]
pub struct ModelSlotDomain(pub Vec<ModelSlotMember>);
impl ModelSlotDomain {
    pub fn validate(&self,width:u32,stages:usize)->Result<()> {
        if width==0 || stages==0 || stages.checked_mul(width as usize)!=Some(self.0.len()) || self.0.len()>64
            || self.0.iter().enumerate().any(|(rank,member)|member.rank as usize!=rank || member.mm_endpoint.is_empty() || member.mm_endpoint.len()>512 || member.mm_epoch==0) {
            return Err(DataFlowError::Invalid("physical slot domain requires complete TP/CP x PP placement".into()));
        }
        Ok(())
    }
    pub fn validate_member(&self,index:usize,endpoint:&str,epoch:u64,devices:impl Iterator<Item=Option<u32>>)->Result<()> {
        let member=self.0.get(index).ok_or_else(||DataFlowError::Invalid("physical slot domain rank is absent".into()))?;
        if member.mm_endpoint!=endpoint || member.mm_epoch!=epoch
            || devices.into_iter().any(|device|device.is_some() && device!=member.device) {
            return Err(DataFlowError::Invalid("physical slot domain differs from registered member backing".into()));
        }
        Ok(())
    }
}
/// Preserve historical keys for declarations without physical placement. New
/// startup adapters always freeze placement before any component is registered.
pub fn model_pool_scope_key(logical:&str,dp:Option<u32>,domain:Option<&ModelSlotDomain>)->Result<String> {
    let bytes=match domain {
        Some(domain)=>serde_json::to_vec(&(logical,dp,domain)),
        None=>return match dp {
            Some(dp)=>serde_json::to_vec(&(logical,dp)).map(|bytes|blake3::hash(&bytes).to_hex().as_str()[..24].to_string()).map_err(|e|DataFlowError::Invalid(e.to_string())),
            None=>Ok(logical.to_owned())}}.map_err(|e|DataFlowError::Invalid(e.to_string()))?;
    Ok(blake3::hash(&bytes).to_hex().as_str()[..24].to_string())
}
/// Generic periodic page-ownership partition for a component or binding.
/// Logical page index `k` (0-based in a sequence) belongs to this stripe iff
/// `k % stride == first`. When omitted (or `stride == 1, first == 0`), the
/// component owns every page in the sequence.
#[derive(Clone,Copy,Debug,PartialEq,Eq,PartialOrd,Ord,Hash,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct PageStripe {
    pub stride: u32,
    pub first: u32,
}
impl PageStripe {
    pub const FULL: Self = Self { stride: 1, first: 0 };
    pub fn validate(&self) -> Result<()> {
        if self.stride == 0 || self.stride > 64 || self.first >= self.stride {
            return Err(DataFlowError::Invalid(format!(
                "invalid page stripe: first={} stride={}", self.first, self.stride
            )));
        }
        Ok(())
    }
    pub fn is_full(&self) -> bool { self.stride <= 1 }
    pub fn owns(&self, page_index: usize) -> bool {
        self.stride <= 1 || (page_index % (self.stride as usize)) == (self.first as usize)
    }
    /// Number of logical pages in `0..total_pages` owned by this stripe.
    pub fn owned_count(&self, total_pages: usize) -> usize {
        if self.stride <= 1 { return total_pages; }
        let first = self.first as usize;
        let stride = self.stride as usize;
        if total_pages <= first { 0 } else { (total_pages - 1 - first) / stride + 1 }
    }
    /// Global logical page index `k` corresponding to local owned slot index `local_idx`.
    pub fn global_page_index(&self, local_idx: usize) -> Option<usize> {
        local_idx.checked_mul(self.stride as usize)?.checked_add(self.first as usize)
    }
    /// Inverse of `global_page_index`: returns `Some(local_idx)` iff `self.owns(page_index)`.
    pub fn local_page_index(&self, page_index: usize) -> Option<usize> {
        if !self.owns(page_index) { return None; }
        Some(page_index / (self.stride.max(1) as usize))
    }
    /// Filter `ids` keeping only entries whose 0-based position `k` satisfies `self.owns(k)`.
    pub fn filter_pages(&self, ids: &[u64]) -> Vec<u64> {
        if self.is_full() { return ids.to_vec(); }
        ids.iter().enumerate().filter(|&(idx, _)| self.owns(idx)).map(|(_, &id)| id).collect()
    }
    /// Encode a rank-local physical slot `local_slot` into the global widened
    /// canonical slot coordinate `local_slot * stride + first`.
    pub fn encode_canonical_slot(&self, local_slot: u32) -> Result<u32> {
        if self.is_full() {
            return Ok(local_slot);
        }
        local_slot
            .checked_mul(self.stride)
            .and_then(|v| v.checked_add(self.first))
            .ok_or_else(|| DataFlowError::Invalid("striped canonical slot overflow".into()))
    }
    /// Decode a global widened canonical slot if owned by this stripe.
    pub fn decode_local_slot(&self, canonical_slot: u32) -> Option<u32> {
        if self.is_full() {
            return Some(canonical_slot);
        }
        if canonical_slot % self.stride == self.first {
            Some(canonical_slot / self.stride)
        } else {
            None
        }
    }
    /// Expand this stripe's `expected` `[start, end)` token interval into
    /// per-owned-page disjoint `PublicationRange`s aligned to `page_size`.
    pub fn expected_publication_ranges(
        &self,
        domain: &crate::global_param::transfers::PublicationDomain,
        start: usize,
        end: usize,
        page_size: usize,
    ) -> Vec<crate::global_param::transfers::PublicationRange> {
        use crate::global_param::transfers::PublicationRange;
        if self.is_full() || page_size == 0 || start >= end {
            return vec![PublicationRange {
                domain: domain.clone(),
                start: start as u64,
                end: end as u64,
            }];
        }
        let first_page = start / page_size;
        let stop_page = end.div_ceil(page_size);
        let mut ranges = Vec::new();
        for page in first_page..stop_page {
            if !self.owns(page) {
                continue;
            }
            let p_start = page.saturating_mul(page_size).max(start);
            let p_end = (page + 1).saturating_mul(page_size).min(end);
            if p_start < p_end {
                ranges.push(PublicationRange {
                    domain: domain.clone(),
                    start: p_start as u64,
                    end: p_end as u64,
                });
            }
        }
        if ranges.is_empty() {
            ranges.push(PublicationRange {
                domain: domain.clone(),
                start: start as u64,
                end: start as u64,
            });
        }
        ranges
    }
}
impl Default for PageStripe {
    fn default() -> Self { Self::FULL }
}

/// Startup-only physical membership. It is deliberately separate from content
/// coverage: local pool identities must never change canonical cache identity.
/// Per-component token sharding semantics within `ModelParallelStrategy`.
/// `Full` means every rank holds the complete logical token sequence (e.g.
/// non-DCP Full attention, or Linear/SWA states). `Cyclic` means tokens are
/// interleaved across `stride` DCP ranks starting at `first`.
#[derive(Clone,Debug,Default,PartialEq,Eq,Hash,Deserialize,Serialize)]
#[serde(tag="kind",rename_all="snake_case",deny_unknown_fields)]
pub enum ComponentTokenShard {
    #[default]
    Full,
    Cyclic {
        stride:u32,
        first:u32,
        #[serde(default="default_token_shard_interleave",skip_serializing_if="is_unit_token_shard_interleave")]
        interleave_size:u32}}
fn default_token_shard_interleave()->u32 {1}
fn is_unit_token_shard_interleave(value:&u32)->bool {*value==1}
impl ComponentTokenShard {
    pub fn is_full(&self)->bool {matches!(self,Self::Full)}
    pub fn validate(&self)->Result<()> {
        match *self {
            Self::Full => Ok(()),
            Self::Cyclic { stride, first, interleave_size } => {
                if stride<=1 || stride>64 || first>=stride || interleave_size==0 || interleave_size>65536 {
                    return Err(DataFlowError::Invalid(format!(
                        "invalid cyclic token shard: first={first} stride={stride} interleave_size={interleave_size}"
                    )));
                }
                Ok(())
            }
        }
    }
}

/// Explicit per-component parallel domain (`full_attention`, `linear_state`,
/// `sliding_window`) carried inside `ModelParallelStrategy`.
#[derive(Clone,Debug,PartialEq,Eq,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct ComponentParallelDomain {
    #[serde(default)] pub pp_stage:u32,
    #[serde(default="parallel_one")] pub pp_size:u32,
    #[serde(default)] pub head_tp_rank:u32,
    #[serde(default="parallel_one")] pub head_tp_size:u32,
    #[serde(default="default_token_shard")] pub token_shard:ComponentTokenShard,
    #[serde(default="default_publish_owner")] pub publish_owner:bool}
fn default_token_shard()->ComponentTokenShard {ComponentTokenShard::Full}
fn default_publish_owner()->bool {true}
impl ComponentParallelDomain {
    pub fn validate(&self,kind:&str,strategy:&ModelParallelStrategy)->Result<()> {
        if self.pp_size==0 || self.pp_size>64 || self.pp_stage>=self.pp_size {
            return Err(DataFlowError::Invalid(format!("invalid {kind} pp domain: stage={} size={}",self.pp_stage,self.pp_size)));
        }
        if self.head_tp_size==0 || self.head_tp_size>64 || self.head_tp_rank>=self.head_tp_size {
            return Err(DataFlowError::Invalid(format!("invalid {kind} head_tp domain: rank={} size={}",self.head_tp_rank,self.head_tp_size)));
        }
        self.token_shard.validate()?;
        if self.pp_size!=strategy.pp_size || self.pp_stage!=strategy.pp_rank {
            return Err(DataFlowError::Invalid(format!(
                "{kind} domain pp=({}/{}) disagrees with strategy pp=({}/{})",
                self.pp_stage,self.pp_size,strategy.pp_rank,strategy.pp_size
            )));
        }
        if kind=="linear_state" && !matches!(self.token_shard,ComponentTokenShard::Full) {
            return Err(DataFlowError::Invalid("linear_state component domain cannot use cyclic token sharding".into()));
        }
        if let ComponentTokenShard::Cyclic { stride, first, .. } = self.token_shard {
            if stride!=strategy.attn_dcp_size || first!=strategy.attn_dcp_rank {
                return Err(DataFlowError::Invalid(format!(
                    "{kind} cyclic token shard ({first}/{stride}) disagrees with strategy attn_dcp=({}/{})",
                    strategy.attn_dcp_rank,strategy.attn_dcp_size
                )));
            }
        }
        Ok(())
    }
}

/// Explicit distributed strategy and local worker slice coordinates declared
/// by Compute Flow at startup. This records which local shard `(dp, pp, tp, cp, dcp)`
/// of the model's full distributed strategy this registration owns, without
/// altering canonical content identity.
#[derive(Clone,Debug,PartialEq,Eq,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelParallelStrategy {
    #[serde(default="parallel_one")] pub tp_size:u32,
    #[serde(default)] pub tp_rank:u32,
    #[serde(default="parallel_one")] pub attn_tp_size:u32,
    #[serde(default)] pub attn_tp_rank:u32,
    #[serde(default="parallel_one")] pub attn_cp_size:u32,
    #[serde(default)] pub attn_cp_rank:u32,
    #[serde(default="parallel_one")] pub attn_dcp_size:u32,
    #[serde(default)] pub attn_dcp_rank:u32,
    #[serde(default="parallel_one")] pub pp_size:u32,
    #[serde(default)] pub pp_rank:u32,
    #[serde(default="parallel_one")] pub dp_size:u32,
    #[serde(default)] pub dp_rank:u32,
    /// Optional per-component parallel domains (`full_attention`, `linear_state`,
    /// `sliding_window`) describing hybrid attention/state sharding & replication.
    #[serde(default,skip_serializing_if="BTreeMap::is_empty")]
    pub component_domains:BTreeMap<String,ComponentParallelDomain>}
fn parallel_one()->u32 {1}
impl ModelParallelStrategy {
    pub fn validate(&self)->Result<()> {
        for (name,size,rank) in [
            ("tp",self.tp_size,self.tp_rank),
            ("attn_tp",self.attn_tp_size,self.attn_tp_rank),
            ("attn_cp",self.attn_cp_size,self.attn_cp_rank),
            ("attn_dcp",self.attn_dcp_size,self.attn_dcp_rank),
            ("pp",self.pp_size,self.pp_rank),
            ("dp",self.dp_size,self.dp_rank),
        ] {
            if size==0 || size>64 || rank>=size {
                return Err(DataFlowError::Invalid(format!("invalid parallel strategy {name}: rank={rank} size={size}")));
            }
        }
        if self.component_domains.len()>16 {
            return Err(DataFlowError::Invalid("parallel strategy component_domains bound".into()));
        }
        for (kind,domain) in &self.component_domains {
            if kind.is_empty() || kind.len()>64 {
                return Err(DataFlowError::Invalid("invalid component domain key".into()));
            }
            domain.validate(kind,self)?;
        }
        Ok(())
    }
    pub fn validate_against(&self,tp_size:u32,dp_rank:Option<u32>,pipeline:Option<&ModelPipelineMembership>)->Result<()> {
        self.validate()?;
        if self.tp_size!=tp_size && self.attn_tp_size!=tp_size {
            return Err(DataFlowError::Invalid(format!(
                "parallel strategy tp_size={} / attn_tp_size={} disagrees with model tp_size={}",
                self.tp_size,self.attn_tp_size,tp_size
            )));
        }
        if let Some(dp)=dp_rank {
            if self.dp_rank!=dp {
                return Err(DataFlowError::Invalid(format!(
                    "parallel strategy dp_rank={} disagrees with data_parallel_rank={}",
                    self.dp_rank,dp
                )));
            }
        }
        if let Some(pipe)=pipeline {
            if self.pp_size as usize!=pipe.stages.len() || self.pp_rank!=pipe.stage {
                return Err(DataFlowError::Invalid(format!(
                    "parallel strategy pp=({}/{}) disagrees with pipeline=({}/{})",
                    self.pp_rank,self.pp_size,pipe.stage,pipe.stages.len()
                )));
            }
        } else if self.pp_size>1 {
            return Err(DataFlowError::Invalid("parallel strategy pp_size>1 requires pipeline membership".into()));
        }
        Ok(())
    }
    pub fn participant_rank(&self)->u32 {
        self.dp_rank.saturating_mul(self.pp_size.saturating_mul(self.tp_size))
            .saturating_add(self.pp_rank.saturating_mul(self.tp_size))
            .saturating_add(self.tp_rank)
    }
}

#[derive(Clone,Debug,PartialEq,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelRegistrationDeclaration {
    pub coverage:ModelDeclaration,
    #[serde(default,skip_serializing_if="Option::is_none")] pub slot_domain:Option<ModelSlotDomain>,
    #[serde(default,skip_serializing_if="Option::is_none")] pub parallel_strategy:Option<ModelParallelStrategy>,
    pub mm_socket:String,
    pub mm_endpoint:String,
    pub mm_epoch:u64,
    pub data_parallel_rank:Option<u32>,
    pub replica:Option<ModelReplicaMembership>,
    pub pipeline:Option<ModelPipelineMembership>,
    pub components:Vec<ModelComponent>,
    pub cold_tiers:Vec<ModelColdTierDeclaration>}
/// Physical cold backing is declared before registration and checked against
/// the sealed local manifest. It is geometry, not a remote allocation right.
#[derive(Clone,Debug,PartialEq,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelColdTierDeclaration {
    pub storage:super::config::PoolStorage,
    pub high_percent:u8,pub low_percent:u8,pub watermark_enabled:bool,pub batch_pages:usize,
    pub components:Vec<ModelComponent>}
impl ModelColdTierDeclaration {
    pub fn policy(&self)->ColdTier {
        ColdTier {targets:self.components.iter().map(|c|(c.component.clone(),c.pool.clone())).collect(),
            high_percent:self.high_percent,low_percent:self.low_percent,
            watermark_enabled:self.watermark_enabled,batch_pages:self.batch_pages}
    }
}
#[path="models/management.rs"]
mod management;
#[path="models/registered_layout.rs"]
pub(crate) mod registered_layout;
pub(crate) use management::{CompiledManagementDeployment,CompiledManagementGroup,ManagementLayoutDescriptor,SharedLayoutRegistration};
pub use management::{ModelDeploymentDeclaration,ModelDomainDeclaration,ModelManagementGroup,ModelManagementNode,compile_management_groups};
impl ModelRegistrationDeclaration {
    fn validate_cold_backing(&self)->Result<()> {
        let invalid=|s:&str|DataFlowError::Invalid(format!("cold backing {s}"));
        if self.cold_tiers.len()>8 || self.coverage.rank!=0 && !self.cold_tiers.is_empty() {
            return Err(invalid("rank or tier count"));
        }
        let expected=self.components.iter().filter(|c|is_token_page_group(&c.resource_group))
            .map(|c|(c.component.as_str(),c)).collect::<BTreeMap<_,_>>();
        let mut pools=BTreeSet::new();
        for (index,tier) in self.cold_tiers.iter().enumerate() {
            if matches!(tier.storage,super::config::PoolStorage::Device {..})
                || index==0 && !matches!(tier.storage,super::config::PoolStorage::Host)
                || tier.high_percent>100 || tier.low_percent>=tier.high_percent || !(1..=128).contains(&tier.batch_pages)
                || tier.components.is_empty() || tier.components.len()!=expected.len() {
                return Err(invalid("storage, policy or component coverage"));
            }
            let mut seen=BTreeSet::new();let mut geometry=None;
            for c in &tier.components {
                let original=expected.get(c.component.as_str()).ok_or_else(||invalid("unexpected component"))?;
                let group=c.slot_group.as_ref().filter(|s|!s.is_empty()).ok_or_else(||invalid("slot group"))?;
                if c.device.is_some() || !(1..=1_048_576).contains(&c.slots) || c.pool.is_empty() || c.pool.len()>512
                    || !pools.insert(&c.pool) || !seen.insert(&c.component)
                    || c.resource_group!=original.resource_group
                    || self.coverage.canonical_component_layouts.get(&c.component)!=Some(&c.layout) {
                    return Err(invalid("physical component declaration"));
                }
                let current=(group,c.slots);
                if geometry.replace(current).is_some_and(|old|old!=current) {return Err(invalid("aligned capacity differs"));}
            }
        }
        Ok(())
    }
    /// Compute collects the full DP domain before activation. MM/native
    /// validation never invents absent ranks or derives coverage from devices.
    pub fn validate_domain(&self,members:&[Self])->Result<ModelCoverage> {
        // Runtime admission stays local until child-copy authorization exists.
        // Topology compilation below may describe remote backing, never admit it.
        if members.iter().any(|member|member.mm_socket!=self.mm_socket
            || member.mm_endpoint!=self.mm_endpoint || member.mm_epoch!=self.mm_epoch) {
            return Err(DataFlowError::Invalid("DP registration requires one local MM incarnation; cross-machine DP is unsupported".into()));
        }
        self.validate_coverage(members)
    }
    fn validate_coverage(&self,members:&[Self])->Result<ModelCoverage> {
        let invalid=|reason:&str|DataFlowError::Invalid(format!("DP registration {reason}"));
        let width=self.coverage.tp_size;
        let stages=self.pipeline.as_ref().map_or(1,|pipeline|pipeline.stages.len());
        if width==0 || width>64 || stages.checked_mul(width as usize)!=Some(members.len())
            || members.len()>64 || self.mm_socket.is_empty() || self.mm_endpoint.is_empty() || self.mm_endpoint.len()>512 || self.mm_epoch==0 {
            return Err(invalid("requires complete all-rank declarations"));
        }
        if let Some(domain)=&self.slot_domain {domain.validate(width,stages)?;}
        let mut seen=BTreeSet::new();let mut pools=BTreeSet::new();
        let mut groups=BTreeMap::<u32,Vec<ModelDeclaration>>::new();
        let mut geometries=BTreeMap::new();
        let mut logical_groups=BTreeMap::new();
        let mut seen_strategy_coords=BTreeSet::new();
        let mut domain_publish_owners=BTreeMap::<(u32,String),usize>::new();
        let expected_domain_keys:Option<BTreeSet<String>>=self.parallel_strategy.as_ref().map(|s|s.component_domains.keys().cloned().collect());
        for member in members {
            if member.mm_endpoint.is_empty() || member.mm_endpoint.len()>512 || member.mm_epoch==0
                || member.mm_socket.is_empty() {return Err(invalid("physical MM identity is incomplete"));}
            if member.slot_domain!=self.slot_domain || member.data_parallel_rank!=self.data_parallel_rank || member.replica!=self.replica
                || member.coverage.tp_size!=width {
                return Err(invalid("members disagree on DP or parallel topology"));
            }
            let stage=match (&self.pipeline,&member.pipeline) {
                (None,None)=>{
                    if let Some(replica)=&member.replica {replica.validate(width,member.coverage.rank)?;}
                    0
                },
                (Some(expected),Some(pipeline)) if expected.stages==pipeline.stages=>{
                    pipeline.validate(member.replica.as_ref().ok_or_else(||invalid("pipeline lacks replica membership"))?,width)?;
                    pipeline.stage
                },
                _=>return Err(invalid("pipeline topology differs"))};
            match (&self.parallel_strategy,&member.parallel_strategy) {
                (None,None)=>{},
                (Some(expected),Some(actual))=>{
                    actual.validate_against(width,member.data_parallel_rank,member.pipeline.as_ref())?;
                    if actual.tp_size!=expected.tp_size
                        || actual.attn_tp_size!=expected.attn_tp_size
                        || actual.attn_cp_size!=expected.attn_cp_size
                        || actual.attn_dcp_size!=expected.attn_dcp_size
                        || actual.pp_size!=expected.pp_size
                        || actual.dp_size!=expected.dp_size
                        || actual.dp_rank!=expected.dp_rank
                    {
                        return Err(invalid("members disagree on ModelParallelStrategy global dimensions"));
                    }
                    if actual.pp_rank!=stage || actual.tp_rank!=member.coverage.rank {
                        return Err(invalid("member ModelParallelStrategy local coordinates disagree with (stage, rank)"));
                    }
                    let exact_cartesian = actual.tp_size
                        == actual
                            .attn_tp_size
                            .saturating_mul(actual.attn_cp_size)
                            .saturating_mul(actual.attn_dcp_size);
                    if !seen_strategy_coords.insert((
                        actual.pp_rank,
                        if exact_cartesian { 0 } else { actual.tp_rank },
                        actual.attn_tp_rank,
                        actual.attn_cp_rank,
                        actual.attn_dcp_rank,
                    )) {
                        return Err(invalid("duplicate ModelParallelStrategy (pp, attn_tp, cp, dcp) coordinates"));
                    }
                    let actual_keys:BTreeSet<String>=actual.component_domains.keys().cloned().collect();
                    if Some(&actual_keys)!=expected_domain_keys.as_ref() {
                        return Err(invalid("members disagree on ModelParallelStrategy component_domains keys"));
                    }
                    for (kind,domain) in &actual.component_domains {
                        let entry=domain_publish_owners.entry((stage,kind.clone())).or_insert(0);
                        if domain.publish_owner {*entry+=1;}
                    }
                },
                _=>return Err(invalid("members inconsistently declare ModelParallelStrategy"))}
            if let Some(domain)=&self.slot_domain {
                domain.validate_member(stage as usize*width as usize+member.coverage.rank as usize,
                    &member.mm_endpoint,member.mm_epoch,member.components.iter().map(|component|component.device))?;
            }
            member.validate_cold_backing()?;
            let declaration=&member.coverage;
            if declaration.rank>=width || !seen.insert((stage,declaration.rank))
                || declaration.parameter!=self.coverage.parameter || declaration.revision!=self.coverage.revision
                || declaration.schema!=self.coverage.schema || declaration.family!=self.coverage.family {
                return Err(invalid("duplicate rank or inconsistent content schema"));
            }
            if member.components.is_empty() || member.components.len()!=declaration.component_layouts.len()
                || member.components.len()>MAX_MODEL_COMPONENTS {return Err(invalid("physical component coverage is incomplete"));}
            let mut names=BTreeSet::new();
            for component in &member.components {
                if component.slots==0 || !names.insert(&component.component) || component.pool.is_empty()
                    || component.slot_group.as_ref().is_none_or(String::is_empty)
                    || declaration.component_layouts.get(&component.component)!=Some(&component.layout)
                    || !pools.insert((&member.mm_endpoint,&component.pool)) {
                    return Err(invalid("physical component coverage is incomplete or aliases a member"));
                }
                if let Some(stripe) = &component.page_stripe {
                    stripe.validate()?;
                }
                // Corresponding TP/CP slices have one logical slot geometry,
                // even when their actual tensor extents/devices differ.
                let geometry=(component.slots,component.resource_group.clone());
                if geometries.insert((stage,component.component.clone()),geometry.clone())
                    .is_some_and(|previous|previous!=geometry) {
                    return Err(invalid("member capacity/resource-group geometry differs"));
                }
                // A shared slot table spans PP components as well as TP/CP
                // slices. Equal per-component capacities inside each stage do
                // not prove that a DP-wide slot is addressable by every stage.
                {
                    let group=&component.resource_group;
                    let tensor=&component.layout.tensor;
                    if group.group_id.is_empty() || group.group_id.len()>128 || tensor.page_size==0
                        || tensor.dummy_prefix_rows%tensor.page_size!=0 {
                        return Err(invalid("invalid logical resource-group geometry"));
                    }
                    let geometry=(group.kind.clone(),group.same_slots,component.slots,tensor.page_size,
                        tensor.dummy_prefix_rows/tensor.page_size);
                    if let Some(previous)=logical_groups.insert(group.group_id.clone(),geometry.clone()) {
                        if previous.0!=geometry.0 || previous.1!=geometry.1
                            || group.same_slots && previous!=geometry {
                            return Err(invalid("logical resource-group geometry differs across members"));
                        }
                    }
                }
            }
            groups.entry(stage).or_default().push(declaration.clone());
        }
        for ((stage,kind),owner_count) in &domain_publish_owners {
            if *owner_count==0 {
                return Err(DataFlowError::Invalid(format!(
                    "DP registration stage {stage} component domain {kind:?} has no publish_owner"
                )));
            }
        }
        let local_stage=self.pipeline.as_ref().map_or(0,|pipeline|pipeline.stage);
        if members.iter().find(|member|member.coverage.rank==self.coverage.rank
            && member.pipeline.as_ref().map_or(0,|pipeline|pipeline.stage)==local_stage)!=Some(self) {
            return Err(invalid("omits or alters this rank's physical members"));
        }
        let mut canonical_components=BTreeSet::new();let mut local=None;
        for (stage,mut declarations) in groups {
            declarations.sort_by_key(|declaration|declaration.rank);
            let first=&declarations[0];
            if first.canonical_component_layouts.keys().any(|component|!canonical_components.insert(component.clone())) {
                return Err(invalid("pipeline stages overlap canonical components"));
            }
            let resource=ResourceConfig {name:first.parameter.clone(),parameter:first.parameter.clone(),revision:first.revision.clone(),
                schema:first.schema.clone(),layout:first.layout.clone(),components:first.component_layouts.keys().cloned().collect(),
                component_layouts:first.component_layouts.clone(),layout_coverage:None};
            let coverage=ModelCoverage {declarations};coverage.validate(&resource)?;
            if stage==local_stage {local=Some(coverage);}
        }
        local.ok_or_else(||invalid("local stage is absent"))
    }
}
#[derive(Clone,Debug,PartialEq,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelCoverage {pub declarations:Vec<ModelDeclaration>}
pub use crate::types::MAX_MODEL_COMPONENTS;
fn layout_interpreter_prefix(components:&BTreeMap<String,LayoutSpec>)->&'static str {
    use crate::core::layout::Codec;
    let mut saw_universal = false;
    for spec in components.values() {
        match spec.codec {
            Codec::L1Block {} | Codec::OpaqueBlock {} => {}
            Codec::Universal { .. } => { saw_universal = true; }
        }
    }
    if saw_universal { "ml-u" }
    else { "ml-d" }
}
pub fn layout_id(family:&str,components:&BTreeMap<String,LayoutSpec>)->Result<String> {
    let digest = blake3::hash(&serde_json::to_vec(&(family,components))?).to_hex();
    Ok(format!("{}-{}", layout_interpreter_prefix(components), &digest.as_str()[..24]))
}
pub fn layout_limits()->LayoutLimits {LayoutLimits {max_atoms:65536,max_shards:256,max_page_bytes:1<<30,max_copy_steps:1<<30,max_batch_pages:65536,max_batch_bytes:1<<34}}
impl ModelCoverage {
    pub fn canonical_layout_id(&self)->Result<String> {
        let first=self.declarations.first().ok_or_else(||DataFlowError::Invalid("empty model coverage".into()))?;
        layout_id(&first.family,&first.canonical_component_layouts)
    }
    pub fn canonical_digest(&self)->Result<String> {
        let declaration=self.declarations.first().ok_or_else(||DataFlowError::Invalid("empty model coverage".into()))?;
        Ok(blake3::hash(&serde_json::to_vec(&declaration.canonical_component_layouts)?).to_hex().to_string())
    }
    pub fn canonical_component_digests(&self)->Result<BTreeMap<String,String>> {
        let declaration=self.declarations.first().ok_or_else(||DataFlowError::Invalid("empty model coverage".into()))?;
        declaration.canonical_component_layouts.iter().map(|(name,layout)|
            Ok((name.clone(),blake3::hash(&serde_json::to_vec(layout)?).to_hex().to_string()))).collect()
    }
    /// Completeness is against the explicit model canonical schema, never the
    /// union of observed providers. Partial ranks cannot manufacture a full copy.
    pub fn validate(&self,resource:&ResourceConfig)->Result<Vec<String>> {
        let invalid=||DataFlowError::Invalid("incomplete or inconsistent model TP coverage".into());
        let first=self.declarations.first().ok_or_else(invalid)?;
        if first.tp_size==0 || first.tp_size>64 || self.declarations.len()!=first.tp_size as usize
            || first.canonical_component_layouts.is_empty() || first.canonical_component_layouts.len()>MAX_MODEL_COMPONENTS {return Err(invalid());}
        let expected=first.canonical_component_layouts.keys().cloned().collect::<BTreeSet<_>>();
        if resource.components.iter().cloned().collect::<BTreeSet<_>>()!=expected || resource.components.len()!=expected.len() {return Err(invalid());}
        let mut ranks=BTreeSet::new();let mut layouts=BTreeSet::new();let mut local=false;
        for declaration in &self.declarations {
            if declaration.tp_size!=first.tp_size || declaration.rank>=first.tp_size || !ranks.insert(declaration.rank)
                || declaration.parameter!=resource.parameter || declaration.revision!=resource.revision || declaration.schema!=resource.schema
                || declaration.family!=first.family || declaration.family.is_empty()
                || declaration.canonical_component_layouts!=first.canonical_component_layouts
                || declaration.component_layouts.keys().cloned().collect::<BTreeSet<_>>()!=expected
                || declaration.layout!=layout_id(&declaration.family,&declaration.component_layouts)? {return Err(invalid());}
            if declaration.layout==resource.layout && declaration.component_layouts==resource.component_layouts {local=true;}
            layouts.insert(declaration.layout.clone());
        }
        if !local {return Err(invalid());}
        for (component,canonical) in &first.canonical_component_layouts {
            let sources=self.declarations.iter().map(|d| {
                let spec=d.component_layouts[component].clone();let layout=spec.compile(layout_limits()).map_err(|e|DataFlowError::Invalid(e.to_string()))?;
                Ok(ShardSpec {id:format!("rank{}",d.rank),layout:spec,peer:None,replica_group:Some(format!("{:x?}",layout.semantic_digest()))})
            }).collect::<Result<Vec<_>>>()?;
            ReshardPlan::build(sources,vec![ShardSpec {id:"canonical".into(),layout:canonical.clone(),peer:None,replica_group:None}],layout_limits())
                .map_err(|e|DataFlowError::Invalid(format!("model component {component} coverage: {e}")))?;
        }
        Ok(layouts.into_iter().collect())
    }
}
#[derive(Clone,Debug,PartialEq,Eq,Deserialize,Serialize)]
#[serde(rename_all="snake_case")]
pub enum ResourceGroupKind {TokenPages,WindowPages,StateSlots,WorkspaceSlots,ArenaSlots}
/// Resource grouping is independent of pipeline publication stages.
#[derive(Clone,Debug,PartialEq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeResourceGroup {pub group_id:String,pub kind:ResourceGroupKind,pub components:Vec<u64>}

/// One KV wire declaration shared by SDK preparation and daemon history plans.
/// Allocation constraints are enforced by global_param, not by history matching.
#[derive(Clone,Debug,PartialEq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeKvConfig {
    #[serde(default)]
    pub content_lookahead:usize,
    pub resource:String,
    pub component:String,
    pub pool:Option<String>,
    pub rank:Option<crate::global_param::request_refs::RankComponent>,
    #[serde(default)]
    pub components:Vec<NativeKvComponent>,
    #[serde(default,skip_serializing_if="is_false")]
    pub independent_groups:bool,
    #[serde(default,skip_serializing_if="Vec::is_empty")]
    pub resource_groups:Vec<NativeResourceGroup>}
fn is_false(value:&bool)->bool {!*value}

#[derive(Clone,Debug,PartialEq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeKvComponent {
    pub component:String,
    pub pool:String,
    pub rank:crate::global_param::request_refs::RankComponent,
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub resource:Option<String>,
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub page_stripe:Option<PageStripe>}
impl NativeKvComponent {
    pub fn effective_page_stripe(&self) -> PageStripe {
        self.page_stripe.unwrap_or(PageStripe::FULL)
    }
}
/// The page protocol remains valid for one explicitly declared full-token group.
/// State/window/arena groups require their own intents and publication scopes.
pub fn validate_uniform_token_groups(groups:&[NativeResourceGroup],count:usize)->Result<()> {
    if groups.is_empty() {return Ok(());}
    let group=&groups[0];
    let indices=group.components.iter().copied().collect::<std::collections::HashSet<_>>();
    if groups.len()!=1 || group.kind!=ResourceGroupKind::TokenPages
        || group.group_id.is_empty() || group.group_id.len()>128 || count==0
        || group.components.len()!=count || indices.len()!=count
        || indices.iter().any(|index|*index>=count as u64) {
        return Err(DataFlowError::Invalid("page sequence requires one complete token_pages resource group".into()));
    }
    Ok(())
}
/// Validate independent storage coverage and select the sole token-page group.
/// Window/state/workspace slots never enter the history content-page protocol.
pub fn resource_group_token_components(groups:&[NativeResourceGroup],count:usize)->Result<Vec<usize>> {
    let mut names=std::collections::HashSet::new();let mut seen=std::collections::HashSet::new();let mut token=None;
    for group in groups {
        if group.group_id.is_empty() || group.group_id.len()>128 || !names.insert(&group.group_id)
            || group.components.is_empty() || group.components.iter().any(|i|*i>=count as u64 || !seen.insert(*i)) {
            return Err(DataFlowError::Invalid("independent resource group coverage/identity".into()));
        }
        if group.kind==ResourceGroupKind::TokenPages {
            if token.is_some() {return Err(DataFlowError::Invalid("history requires one canonical token group".into()));}
            token=Some(group.components.iter().map(|i|*i as usize).collect());
        }
    }
    if seen.len()!=count {return Err(DataFlowError::Invalid("independent resource group partition incomplete".into()));}
    token.ok_or_else(||DataFlowError::Invalid("history requires a canonical token group".into()))
}
#[derive(Clone,Debug,PartialEq,Eq,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelResourceGroup {pub group_id:String,pub kind:ResourceGroupKind,
    pub same_slots:bool}
/// Only full token pages participate in content-page tiering. Private rolling
/// state/window/workspace storage is persisted by its checkpoint protocol.
pub fn is_token_page_group(group:&ModelResourceGroup)->bool {
    group.kind==ResourceGroupKind::TokenPages
}
#[derive(Clone,Debug,PartialEq,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelComponent {pub component:String,pub pool:String,pub device:Option<u32>,pub layout:LayoutSpec,pub slots:usize,#[serde(default,skip_serializing_if="Option::is_none")]pub slot_group:Option<String>,pub resource_group:ModelResourceGroup,#[serde(default,skip_serializing_if="Option::is_none")]pub page_stripe:Option<PageStripe>}
impl ModelComponent {
    pub fn effective_page_stripe(&self) -> PageStripe {
        self.page_stripe.unwrap_or(PageStripe::FULL)
    }
}
#[derive(Clone,Debug,PartialEq,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct ColdTier {#[serde(default="watermark_enabled")]pub watermark_enabled:bool,pub targets:BTreeMap<String,String>,pub high_percent:u8,pub low_percent:u8,pub batch_pages:usize}
/// Explicit deployment membership indexed by replica-local TP rank. This is
/// immutable placement metadata, not a resource or participant authorization.
#[derive(Clone,Debug,PartialEq,Eq,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelReplicaMembership {pub participants:Vec<u32>}
impl ModelReplicaMembership {
    pub fn validate(&self,tp_size:u32,rank:u32)->Result<()> {
        if tp_size==0 || tp_size>64 || rank>=tp_size || self.participants.len()!=tp_size as usize
            || self.participants.iter().collect::<BTreeSet<_>>().len()!=self.participants.len() {
            return Err(DataFlowError::Invalid("model replica membership must cover each local TP rank exactly once".into()));
        }
        Ok(())
    }
    pub fn overlaps(&self,other:&Self)->bool {
        self.participants.iter().any(|id|other.participants.contains(id))
    }
}
/// A complete pipeline placement declaration. Each stage retains its own
/// canonical TP coverage; this topology never manufactures missing components.
#[derive(Clone,Debug,PartialEq,Eq,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelPipelineMembership {pub stage:u32,pub stages:Vec<Vec<u32>>}
impl ModelPipelineMembership {
    pub fn validate(&self,replica:&ModelReplicaMembership,tp_size:u32)->Result<()> {
        let invalid=||DataFlowError::Invalid("pipeline placement requires complete unique stage/TP membership".into());
        if self.stages.len()<2 || self.stages.len()>64 || self.stage as usize>=self.stages.len()
            || tp_size==0 || self.stages.iter().any(|stage|stage.len()!=tp_size as usize) {return Err(invalid());}
        let members=self.stages.iter().flatten().copied().collect::<Vec<_>>();
        if members.len()>64 || members.iter().collect::<BTreeSet<_>>().len()!=members.len()
            || members!=replica.participants {return Err(invalid());}
        Ok(())
    }
    pub fn rank(&self,local_rank:u32)->u32 {self.stages[..self.stage as usize].iter().map(|stage|stage.len() as u32).sum::<u32>()+local_rank}
}
#[derive(Clone,Debug,PartialEq,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelManifest {#[serde(default,skip_serializing_if="Option::is_none")]pub slot_domain:Option<ModelSlotDomain>,#[serde(default,skip_serializing_if="Option::is_none")]pub parallel_strategy:Option<ModelParallelStrategy>,#[serde(default,skip_serializing_if="Option::is_none")]pub data_parallel_rank:Option<u32>,#[serde(default,skip_serializing_if="Option::is_none")]pub pipeline:Option<ModelPipelineMembership>,#[serde(default,skip_serializing_if="Option::is_none")]pub replica:Option<ModelReplicaMembership>,pub resource:ResourceConfig,pub components:Vec<ModelComponent>,pub rank:u32,
    /// Complete canonical CPU/SSD chain, independent of source DP topology.
    #[serde(default)]pub cold_tiers:Vec<ColdTier>}

/// Strict startup compatibility query for reconciling existing sealed model
/// registrations on overlapping physical devices. Identical distributed layout
/// and per-component parallel domains (full attention / linear state / SWA)
/// are retained for zero-allocation KV reuse; incompatible orphaned domains
/// are retired cleanly without restarting the MM daemon.
#[derive(Clone,Debug,PartialEq,Eq,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelReconcileSpec {
    pub parameter:String,
    pub revision:String,
    #[serde(default)] pub devices:Vec<u32>,
    #[serde(default)] pub include_host:bool,
    #[serde(default)] pub slot_domain:Option<ModelSlotDomain>,
    #[serde(default)] pub data_parallel_rank:Option<u32>,
    #[serde(default)] pub pipeline:Option<ModelPipelineMembership>,
    #[serde(default)] pub replica:Option<ModelReplicaMembership>,
    #[serde(default)] pub parallel_strategy:Option<ModelParallelStrategy>,
    pub tp_size:u32,
    pub page_size:u64,
    #[serde(default)] pub rank:u32,
    #[serde(default)] pub retire_other_parameters:bool,
    #[serde(default)] pub max_token_slots:Option<usize>,
    #[serde(default)] pub expected_token_slots:Option<usize>,
    #[serde(default)] pub has_state_slots:Option<bool>,
    #[serde(default)] pub expected_state_slots:Option<usize>,
}

impl ModelManifest {
    /// Resolve the manifest's replica-wide worker index to its stage-local TP
    /// declaration. A single-stage manifest uses its TP-local rank directly.
    pub fn local_rank(&self)->Result<u32> {
        let size=self.resource.layout_coverage.as_ref().ok_or_else(||DataFlowError::Invalid("model coverage missing".into()))?.declarations.len() as u32;
        if let Some(pipeline)=&self.pipeline {
            let replica=self.replica.as_ref().ok_or_else(||DataFlowError::Invalid("pipeline requires replica membership".into()))?;
            pipeline.validate(replica,size)?;
            let start=pipeline.rank(0);
            if self.rank<start || self.rank>=start+size {return Err(DataFlowError::Invalid("pipeline manifest worker belongs to a different stage".into()));}
            Ok(self.rank-start)
        } else {
            if let Some(replica)=&self.replica {replica.validate(size,self.rank)?;}
            Ok(self.rank)
        }
    }
}

#[cfg(test)]mod tests {
    use super::*;
    use crate::core::layout::{TensorSchema,DType,Codec};
    #[test]
    fn explicit_replica_membership_uses_local_tp_order_and_rejects_ambiguity() {
        let first=ModelReplicaMembership {participants:vec![2,0]};
        let second=ModelReplicaMembership {participants:vec![3,1]};
        assert!(first.validate(2,0).is_ok());assert!(first.validate(2,1).is_ok());
        assert!(!first.overlaps(&second));
        assert!(first.overlaps(&ModelReplicaMembership {participants:vec![2,1]}));
        assert!(first.validate(1,0).is_err());assert!(first.validate(2,2).is_err());
        assert!(ModelReplicaMembership {participants:vec![1,1]}.validate(2,0).is_err());
        assert!(ModelReplicaMembership {participants:vec![]}.validate(0,0).is_err());
    }
    #[test]
    fn pipeline_membership_requires_complete_distinct_stage_partition() {
        let replica=ModelReplicaMembership {participants:vec![8,2,9,3]};
        let pipeline=ModelPipelineMembership {stage:1,stages:vec![vec![8,2],vec![9,3]]};
        assert!(pipeline.validate(&replica,2).is_ok());
        assert_eq!(pipeline.rank(0),2);assert_eq!(pipeline.rank(1),3);
        assert!(pipeline.validate(&replica,1).is_err());
        let mut bad=pipeline.clone();bad.stage=2;assert!(bad.validate(&replica,2).is_err());
        let mut bad=pipeline.clone();bad.stages[1][1]=8;assert!(bad.validate(&replica,2).is_err());
        let mut bad=pipeline.clone();bad.stages[1].pop();assert!(bad.validate(&replica,2).is_err());
        assert!(pipeline.validate(&ModelReplicaMembership {participants:vec![8,2]},2).is_err());
    }
    fn spec(heads:&[&str])->LayoutSpec {LayoutSpec {version:2,sub_axes:vec![vec!["kv".into()]],slice_axes:vec![heads.iter().map(|h|h.to_string()).collect()],tensor:TensorSchema {page_size:4,mid_shape:vec![1],post_shape:vec![2],dtype:DType::F16,dummy_prefix_rows:4,sliding_window:None},codec:Codec::L1Block {}}}
    fn declaration(rank:u32,heads:&[&str])->ModelDeclaration {
        let component_layouts=BTreeMap::from([("kv".into(),spec(heads))]);
        ModelDeclaration {rank,tp_size:2,parameter:"model".into(),revision:"r".into(),schema:"s".into(),family:"kv-v2".into(),layout:layout_id("kv-v2",&component_layouts).unwrap(),component_layouts,canonical_component_layouts:BTreeMap::from([("kv".into(),spec(&["h0","h1","h2","h3"]))])}
    }
    fn resource(d:&ModelDeclaration)->ResourceConfig {ResourceConfig {name:"model".into(),parameter:d.parameter.clone(),revision:d.revision.clone(),schema:d.schema.clone(),layout:d.layout.clone(),components:vec!["kv".into()],component_layouts:d.component_layouts.clone(),layout_coverage:None}}
    fn domain_member(stage:u32,rank:u32)->ModelRegistrationDeclaration {
        let mut coverage=declaration(rank,if rank==0 {&["h0","h2"]}else{&["h1","h3"]});
        let name=format!("layer-{stage}");
        for layouts in [&mut coverage.component_layouts,&mut coverage.canonical_component_layouts] {
            let mut layout=layouts.remove("kv").unwrap();layout.sub_axes=vec![vec![name.clone()]];
            layouts.insert(name.clone(),layout);
        }
        coverage.layout=layout_id(&coverage.family,&coverage.component_layouts).unwrap();
        let component=ModelComponent {component:name.clone(),pool:format!("stage-{stage}-rank-{rank}"),device:Some(stage*2+rank),
            layout:coverage.component_layouts[&name].clone(),slots:5,slot_group:Some(format!("physical-{stage}-{rank}")),
            resource_group:ModelResourceGroup {group_id:"full".into(),kind:ResourceGroupKind::TokenPages,same_slots:true},
            page_stripe:None};
        ModelRegistrationDeclaration {slot_domain:None,parallel_strategy:None,cold_tiers:Vec::new(),coverage,mm_socket:"/mm.sock".into(),mm_endpoint:"local-mm".into(),mm_epoch:1,data_parallel_rank:Some(0),
            replica:Some(ModelReplicaMembership {participants:vec![8,2,9,3]}),
            pipeline:Some(ModelPipelineMembership {stage,stages:vec![vec![8,2],vec![9,3]]}),components:vec![component]}
    }

    #[test]
    fn parallel_strategy_validates_coordinates_and_matches_model_placement() {
        let mut component_domains = BTreeMap::new();
        component_domains.insert("full_attention".into(), ComponentParallelDomain {
            pp_stage: 1, pp_size: 2, head_tp_rank: 1, head_tp_size: 2,
            token_shard: ComponentTokenShard::Cyclic { stride: 2, first: 1, interleave_size: 1 },
            publish_owner: true});
        component_domains.insert("linear_state".into(), ComponentParallelDomain {
            pp_stage: 1, pp_size: 2, head_tp_rank: 1, head_tp_size: 2,
            token_shard: ComponentTokenShard::Full,
            publish_owner: false});
        component_domains.insert("sliding_window".into(), ComponentParallelDomain {
            pp_stage: 1, pp_size: 2, head_tp_rank: 1, head_tp_size: 2,
            token_shard: ComponentTokenShard::Full,
            publish_owner: false});
        let strategy = ModelParallelStrategy {
            tp_size: 2, tp_rank: 1,
            attn_tp_size: 2, attn_tp_rank: 1,
            attn_cp_size: 1, attn_cp_rank: 0,
            attn_dcp_size: 2, attn_dcp_rank: 1,
            pp_size: 2, pp_rank: 1,
            dp_size: 2, dp_rank: 0,
            component_domains};
        let pipe = ModelPipelineMembership { stage: 1, stages: vec![vec![0, 1], vec![2, 3]] };
        assert!(strategy.validate_against(2, Some(0), Some(&pipe)).is_ok());
        assert_eq!(strategy.participant_rank(), 3);
        let dp_only = ModelParallelStrategy { pp_size: 1, pp_rank: 0, dp_size: 2, dp_rank: 1, tp_size: 4, tp_rank: 2, ..strategy.clone() };
        assert_eq!(dp_only.participant_rank(), 6);
        assert!(strategy.validate_against(2, Some(1), Some(&pipe)).is_err());
        let wrong_pipe = ModelPipelineMembership { stage: 0, stages: vec![vec![0, 1], vec![2, 3]] };
        assert!(strategy.validate_against(2, Some(0), Some(&wrong_pipe)).is_err());
        assert!(strategy.validate_against(2, Some(0), None).is_err());
        let bad = ModelParallelStrategy { tp_rank: 2, ..strategy.clone() };
        assert!(bad.validate().is_err());
        // linear_state must reject cyclic token sharding
        let mut bad_linear = strategy.clone();
        bad_linear.component_domains.get_mut("linear_state").unwrap().token_shard =
            ComponentTokenShard::Cyclic { stride: 2, first: 1, interleave_size: 1 };
        assert!(bad_linear.validate().is_err());
        // cyclic token shard must agree with strategy attn_dcp
        let mut bad_dcp = strategy;
        bad_dcp.component_domains.get_mut("full_attention").unwrap().token_shard =
            ComponentTokenShard::Cyclic { stride: 2, first: 0, interleave_size: 1 };
        assert!(bad_dcp.validate().is_err());
    }

    #[test]
    fn domain_coverage_validates_cross_rank_parallel_strategy_and_publish_owners() {
        let make_strategy = |stage: u32, rank: u32, linear_owner: bool| {
            let mut component_domains = BTreeMap::new();
            component_domains.insert("full_attention".into(), ComponentParallelDomain {
                pp_stage: stage, pp_size: 2, head_tp_rank: rank, head_tp_size: 2,
                token_shard: ComponentTokenShard::Full, publish_owner: true});
            component_domains.insert("linear_state".into(), ComponentParallelDomain {
                pp_stage: stage, pp_size: 2, head_tp_rank: rank, head_tp_size: 2,
                token_shard: ComponentTokenShard::Full, publish_owner: linear_owner});
            ModelParallelStrategy {
                tp_size: 2, tp_rank: rank,
                attn_tp_size: 2, attn_tp_rank: rank,
                attn_cp_size: 1, attn_cp_rank: 0,
                attn_dcp_size: 1, attn_dcp_rank: 0,
                pp_size: 2, pp_rank: stage,
                dp_size: 1, dp_rank: 0,
                component_domains}
        };
        let mut members = (0..2).flat_map(|stage| (0..2).map(move |rank| {
            let mut m = domain_member(stage, rank);
            m.parallel_strategy = Some(make_strategy(stage, rank, rank == 0));
            m
        })).collect::<Vec<_>>();
        assert!(members[0].validate_domain(&members).is_ok());

        // Stage 1 with zero publish_owner for linear_state must fail.
        let mut no_owner = members.clone();
        for m in &mut no_owner {
            if m.pipeline.as_ref().unwrap().stage == 1 {
                m.parallel_strategy.as_mut().unwrap().component_domains.get_mut("linear_state").unwrap().publish_owner = false;
            }
        }
        assert!(no_owner[0].validate_domain(&no_owner).is_err());

        // Mismatched global dp_size across ranks must fail.
        let mut bad_dim = members.clone();
        bad_dim[3].parallel_strategy.as_mut().unwrap().dp_size = 2;
        assert!(bad_dim[0].validate_domain(&bad_dim).is_err());

        // Partial omission of parallel_strategy on one rank must fail.
        members[2].parallel_strategy = None;
        assert!(members[0].validate_domain(&members).is_err());
    }
    #[test]
    fn physical_slot_domain_validates_complete_tp_pp_and_backing_without_changing_content() {
        let mut members=(0..2).flat_map(|stage|(0..2).map(move|rank|domain_member(stage,rank))).collect::<Vec<_>>();
        let original=members[0].coverage.clone();
        let domain=ModelSlotDomain(members.iter().map(|member|ModelSlotMember {rank:member.pipeline.as_ref().map_or(0,|p|p.stage)*member.coverage.tp_size+member.coverage.rank,mm_endpoint:member.mm_endpoint.clone(),
            mm_epoch:member.mm_epoch,device:member.components[0].device}).collect());
        for member in &mut members {member.slot_domain=Some(domain.clone());}
        let coverage=members[0].validate_domain(&members).unwrap();
        assert_eq!(members[0].coverage,original,"physical ownership cannot alter canonical content");
        assert_eq!(coverage.declarations.len(),2);
        for fault in 0..6 {
            let mut bad=members.clone();
            match fault {
                0=>bad[1].slot_domain=None,
                1=>{for member in &mut bad {member.slot_domain.as_mut().unwrap().0.pop();}},
                2=>bad[0].components[0].device=Some(9),
                3=>{for member in &mut bad {member.slot_domain.as_mut().unwrap().0[0].mm_epoch=2;}},
                4=>{for member in &mut bad {member.slot_domain.as_mut().unwrap().0.swap(0,1);}},
                5=>{for member in &mut bad {let duplicate=member.slot_domain.as_ref().unwrap().0[0].clone();member.slot_domain.as_mut().unwrap().0[1]=duplicate;}},
                _=>unreachable!()}
            assert!(bad[0].validate_domain(&bad).is_err(),"accepted invalid physical roster {fault}");
        }
        assert!(ModelSlotDomain(vec![]).validate(1,1).is_err());
        let cpu=ModelSlotDomain((0..4).map(|rank|ModelSlotMember {rank,mm_endpoint:"one-host".into(),mm_epoch:1,device:None}).collect());
        cpu.validate(2,2).unwrap();
        let gpu=ModelSlotDomain((0..2).map(|rank|ModelSlotMember {rank,mm_endpoint:"one-host".into(),mm_epoch:1,device:Some(0)}).collect());
        gpu.validate(2,1).unwrap();
        let mut restarted=domain.clone();for member in &mut restarted.0 {member.mm_epoch+=1;}
        assert_ne!(model_pool_scope_key("content",Some(0),Some(&domain)).unwrap(),
            model_pool_scope_key("content",Some(0),Some(&restarted)).unwrap(),"MM restart cannot reuse old physical backing keys");
        assert_ne!(model_pool_scope_key("content",Some(0),Some(&domain)).unwrap(),
            model_pool_scope_key("content",Some(1),Some(&domain)).unwrap(),"DP remains a separate allocation domain");
    }
    fn placed_domain(dp:u32,hosts:[&str;2])->ModelDomainDeclaration {
        let members=(0..2).flat_map(|stage|(0..2).map(move |rank| {
            let mut member=domain_member(stage,rank);member.data_parallel_rank=Some(dp);
            member.mm_endpoint=hosts[stage as usize].into();
            member.components[0].pool=format!("dp{dp}-{}",member.components[0].pool);
            member
        })).collect();
        ModelDomainDeclaration {master_endpoint:hosts[0].into(),members}
    }
    #[test]
    fn cold_backing_is_part_of_startup_identity_and_validates_physical_geometry() {
        let mut member=domain_member(0,0);
        let mut cold=member.components[0].clone();
        cold.pool="cold".into();cold.device=None;
        cold.layout=member.coverage.canonical_component_layouts[&cold.component].clone();
        member.cold_tiers=vec![ModelColdTierDeclaration {storage:crate::service::config::PoolStorage::Host,
            high_percent:90,low_percent:80,watermark_enabled:true,batch_pages:32,components:vec![cold]}];
        member.validate_cold_backing().unwrap();
        let wire=serde_json::to_value(&member).unwrap();
        let decoded:ModelRegistrationDeclaration=serde_json::from_value(wire.clone()).unwrap();
        assert_eq!(member,decoded);
        let mut missing=wire;missing.as_object_mut().unwrap().remove("cold_tiers");
        assert!(serde_json::from_value::<ModelRegistrationDeclaration>(missing).is_err());
        for mutation in 0..7 {
            let mut bad=member.clone();let tier=&mut bad.cold_tiers[0];
            match mutation {
                0=>tier.components[0].slots=0,
                1=>tier.components[0].layout=member.components[0].layout.clone(),
                2=>tier.components[0].device=Some(0),
                3=>tier.components.push(tier.components[0].clone()),
                4=>tier.low_percent=tier.high_percent,
                5=>tier.storage=crate::service::config::PoolStorage::device(0,crate::memory::DeviceKind::Cuda),
                _=>bad.coverage.rank=1}
            assert!(bad.validate_cold_backing().is_err(),"mutation {mutation}");
        }
    }
    fn cold_placement()->ModelDeploymentDeclaration {
        let mut domains=vec![placed_domain(0,["a","b"]),placed_domain(1,["a","b"])];
        for domain in &mut domains {for member in &mut domain.members {
            if member.coverage.rank!=0 {continue;}
            let mut component=member.components[0].clone();
            component.pool=format!("cold-{}",component.component);component.device=None;
            component.layout=member.coverage.canonical_component_layouts[&component.component].clone();
            member.cold_tiers=vec![ModelColdTierDeclaration {storage:crate::service::config::PoolStorage::Host,
                high_percent:90,low_percent:80,watermark_enabled:true,batch_pages:32,components:vec![component]}];
        }}
        ModelDeploymentDeclaration {expected_machines:2,master_endpoint:"a".into(),domains}
    }
    #[test]
    fn complete_startup_groups_share_dp_slots_and_cold_capacity_without_gpu_dummy_prefix() {
        use crate::service::registry::PoolOwnership;
        let compiled=cold_placement().compile().unwrap();
        let pools=compiled.registration_pools("a",1).unwrap();
        assert_eq!(pools.len(),10);
        assert_eq!(pools.iter().filter(|pool|matches!(pool.ownership,PoolOwnership::MasterLocal {..})).count(),5);
        assert_eq!(pools.iter().filter(|pool|matches!(pool.ownership,PoolOwnership::MasterRemote {..})).count(),5);
        let mut groups=BTreeMap::new();
        for pool in &pools {groups.entry(pool.aligned_group.clone().unwrap()).or_insert_with(Vec::new).push(pool);}
        let mut sizes=groups.values().map(Vec::len).collect::<Vec<_>>();sizes.sort();assert_eq!(sizes,vec![2,4,4]);
        for pool in &pools {
            assert_eq!(pool.config.reserved_prefix_slots,if pool.config.name.starts_with("cold-"){0}else{1});
        }
        let members=compiled.registration_pools("b",1).unwrap();assert_eq!(members.len(),5);
        assert!(members.iter().all(|pool|matches!(pool.ownership,PoolOwnership::Member {..}) && pool.aligned_group.is_none()));
        assert!(members.iter().filter(|pool|pool.config.name.starts_with("cold-")).all(|pool|pool.config.reserved_prefix_slots==0));
    }
    #[test]
    fn independent_declared_slot_planes_do_not_merge_by_equal_capacity() {
        let mut declaration=cold_placement();
        for domain in &mut declaration.domains {for member in &mut domain.members {
            for component in &mut member.components {component.resource_group.same_slots=false;}
            for tier in &mut member.cold_tiers {for component in &mut tier.components {component.resource_group.same_slots=false;}}
        }}
        let compiled=declaration.compile().unwrap();let pools=compiled.registration_pools("a",1).unwrap();
        // Eight distinct GPU coordinate planes; each PP stage's cold plane is
        // shared across DP, while distinct stage planes stay independent.
        let groups=pools.iter().map(|pool|pool.aligned_group.as_ref().unwrap()).collect::<BTreeSet<_>>();
        assert_eq!(groups.len(),10);
    }
    #[test]
    fn member_backings_derive_complete_bindings_and_deduplicate_shared_cold_pools() {
        let compiled=cold_placement().compile().unwrap();
        let pools=compiled.member_backings("b",1).unwrap();
        // Two DP domains x two ranks, plus one shared cold pool for this stage.
        assert_eq!(pools.len(),5);
        for pool in &pools {
            let binding=pool.ownership.binding().unwrap();
            assert_eq!(binding.deployment_id,compiled.id);
            assert_eq!(binding.master_endpoint,"a");assert_eq!(binding.master_epoch,1);
            assert!(compiled.layouts.contains_key(&binding.layout_id));
            assert!(pool.aligned_group.is_none());assert!(pool.load_scope.is_none());
            assert!(pool.config.page_bytes>0);
        }
        assert_eq!(pools.iter().filter(|pool|pool.config.name.starts_with("cold-")).count(),1);
        assert!(compiled.member_backings("a",1).is_err());
        assert!(compiled.member_backings("b",2).is_err());
        assert!(compiled.member_backings("unknown",1).is_err());
    }
    #[test]
    fn startup_catalog_contains_complete_primary_and_shared_layouts_before_registration() {
        let declaration=cold_placement();let compiled=declaration.compile().unwrap();
        assert_eq!(compiled.layouts.len(),3);assert_eq!(compiled.shared_layouts.len(),1);
        let shared=&compiled.shared_layouts[0];
        let descriptor:ManagementLayoutDescriptor=serde_json::from_str(&compiled.layouts[&shared.id]).unwrap();
        assert_eq!(descriptor.machines.len(),2);assert_eq!(descriptor.canonical_components.len(),2);
        assert!(descriptor.data_parallel_rank.is_none());assert_eq!(descriptor.tier_index,Some(0));
        let mut reversed=declaration;reversed.domains.reverse();
        for domain in &mut reversed.domains {domain.members.reverse();}
        let reordered=reversed.compile().unwrap();
        assert_eq!(compiled.id,reordered.id);assert_eq!(compiled.layouts,reordered.layouts);
    }
    #[test]
    fn startup_rejects_conflicting_or_incomplete_shared_backing_before_any_catalog_exists() {
        for fault in 0..4 {
            let mut declaration=cold_placement();
            let gpu=declaration.domains[0].members[1].components[0].pool.clone();
            let member=&mut declaration.domains[1].members[0];
            match fault {
                0=>member.cold_tiers[0].components[0].pool=gpu,
                1=>member.cold_tiers[0].components[0].slots+=1,
                2=>member.cold_tiers[0].high_percent-=1,
                _=>member.cold_tiers.clear()}
            assert!(declaration.compile().is_err(),"accepted shared backing fault {fault}");
        }
    }
    #[test]
    fn management_plan_combines_equal_machine_sets_and_isolates_disjoint_domains() {
        let first=placed_domain(0,["a","b"]);let second=placed_domain(1,["a","b"]);
        let third=placed_domain(2,["c","c"]);
        let groups=compile_management_groups(&[first.clone(),second.clone(),third.clone()]).unwrap();
        assert_eq!(groups.len(),2);assert_eq!(groups[0].data_parallel_ranks,vec![Some(0),Some(1)]);
        assert_eq!(groups[0].machines.len(),2);assert_eq!(groups[0].machines[0].members.len(),4);
        assert_eq!(groups[1].data_parallel_ranks,vec![Some(2)]);
        let mut permuted=vec![third,second,first];for domain in &mut permuted {domain.members.reverse();}
        assert_eq!(compile_management_groups(&permuted).unwrap(),groups);
        // Compiling placement does not authorize cross-MM runtime allocation.
        let first=&permuted[2];assert!(first.members[0].validate_domain(&first.members).is_err());
    }
    #[test]
    fn domain_local_assembly_supports_independent_dp_mms_and_rejects_split_domains() {
        let members=placed_domain(0,["z","z"]).members.into_iter()
            .chain(placed_domain(1,["z","z"]).members).collect::<Vec<_>>();
        let declaration=ModelDeploymentDeclaration::from_local_members(members.clone()).unwrap();
        assert_eq!(declaration.expected_machines,1);
        assert_eq!(declaration.master_endpoint,"z");
        assert_eq!(declaration.domains.iter().map(|domain|domain.master_endpoint.as_str()).collect::<Vec<_>>(),vec!["z","z"]);
        for domain in &declaration.domains {domain.members[0].validate_domain(&domain.members).unwrap();}
        let mut reverse=members;reverse.reverse();
        let reordered=ModelDeploymentDeclaration::from_local_members(reverse).unwrap();
        assert_eq!(compile_management_groups(&reordered.domains).unwrap(),compile_management_groups(&declaration.domains).unwrap());
        assert!(ModelDeploymentDeclaration::from_local_members(placed_domain(0,["a","b"]).members).is_err());
        let remote=placed_domain(0,["z","z"]).members.into_iter()
            .chain(placed_domain(1,["a","a"]).members).collect();
        let remote=ModelDeploymentDeclaration::from_local_members(remote).unwrap();
        assert_eq!(remote.expected_machines,2);
        assert_eq!(remote.master_endpoint,"z");
        assert_eq!(remote.domains.iter().map(|domain|domain.master_endpoint.as_str()).collect::<Vec<_>>(),vec!["z","a"]);
        assert!(ModelDeploymentDeclaration::from_local_members(vec![]).is_err());
    }
    #[test]
    fn management_assembly_requires_complete_explicit_dp_masters_and_roster() {
        let members=placed_domain(0,["a","a"]).members.into_iter()
            .chain(placed_domain(1,["a","a"]).members).collect::<Vec<_>>();
        let masters=vec![(Some(0),"a".into()),(Some(1),"a".into())];
        let declaration=ModelDeploymentDeclaration::from_members(members.clone(),masters.clone(),1,"a".into()).unwrap();
        assert_eq!(compile_management_groups(&declaration.domains).unwrap().len(),1);
        for choices in [vec![],vec![(Some(0),"a".into())],
            vec![(Some(0),"a".into()),(Some(0),"a".into())],
            vec![(Some(0),"a".into()),(Some(2),"a".into())]] {
            assert!(ModelDeploymentDeclaration::from_members(members.clone(),choices,1,"a".into()).is_err());
        }
        for (count,root) in [(2,"a"),(3,"a"),(1,"absent")] {
            assert!(ModelDeploymentDeclaration::from_members(members.clone(),masters.clone(),count,root.into()).is_err());
        }
        let mut incomplete=members.clone();incomplete.pop();
        assert!(ModelDeploymentDeclaration::from_members(incomplete,masters.clone(),1,"a".into()).is_err());
        let mut duplicate=members.clone();duplicate.push(members[0].clone());
        assert!(ModelDeploymentDeclaration::from_members(duplicate,masters,1,"a".into()).is_err());
    }

    #[test]
    fn complete_layout_registration_keeps_dp_replicas_separate_and_covers_all_pipeline_hosts() {
        let declaration=ModelDeploymentDeclaration {expected_machines:2,master_endpoint:"a".into(),
            domains:vec![placed_domain(0,["a","b"]),placed_domain(1,["a","b"])]};
        let compiled=declaration.compile().unwrap();let group=&compiled.groups[0];
        assert_eq!(group.layouts.len(),2);assert_ne!(group.layouts[0].id,group.layouts[1].id);
        for layout in &group.layouts {
            let descriptor=serde_json::to_value(group.layout_descriptor(&layout.id).unwrap()).unwrap();
            let dp=layout.data_parallel_rank.unwrap();
            assert_eq!(descriptor["data_parallel_rank"],dp);
            assert_eq!(descriptor["canonical_components"].as_object().unwrap().len(),2);
            let machines=descriptor["machines"].as_array().unwrap();assert_eq!(machines.len(),2);
            for (stage,machine) in machines.iter().enumerate() {
                let members=machine["members"].as_array().unwrap();assert_eq!(members.len(),2);
                for (rank,member) in members.iter().enumerate() {
                    assert_eq!(member["rank"],rank);assert_eq!(member["pipeline_stage"],stage);
                    let pool=member["components"][0]["pool"].as_str().unwrap();
                    assert!(pool.starts_with(&format!("dp{dp}-")));
                    assert!(member.get("coverage").is_none(),"do not duplicate full geometry per device");
                }
            }
            assert!(group.layout_descriptor(&(layout.id.clone()+"-alias")).is_err());
        }
        let mut single=placed_domain(0,["a","a"]);
        for member in &mut single.members {member.data_parallel_rank=None;}
        let implicit=ModelDeploymentDeclaration {expected_machines:1,master_endpoint:"a".into(),domains:vec![single]}.compile().unwrap();
        let layout=&implicit.groups[0].layouts[0];assert!(layout.id.ends_with(":single"));
        assert!(implicit.groups[0].layout_descriptor(&layout.id).unwrap().data_parallel_rank.is_none());
    }

    #[test]
    fn compiled_registration_is_order_independent_and_validates_wire_roster() {
        let declaration=ModelDeploymentDeclaration {expected_machines:3,master_endpoint:"a".into(),
            domains:vec![placed_domain(0,["a","b"]),placed_domain(1,["a","b"]),placed_domain(2,["c","c"])]};
        let compiled=declaration.compile().unwrap();
        let mut wire=serde_json::to_value(&declaration).unwrap();
        wire["expected_machines"]=serde_json::json!(2);
        assert!(serde_json::from_value::<ModelDeploymentDeclaration>(wire).unwrap().compile().is_err());
        let mut reversed=declaration.clone();reversed.domains.reverse();
        for domain in &mut reversed.domains {domain.members.reverse();}
        let reordered=reversed.compile().unwrap();
        assert_eq!(compiled.id,reordered.id);
        assert_eq!(compiled.groups.len(),2);
        for (a,b) in compiled.groups.iter().zip(&reordered.groups) {
            assert_eq!(a.id,b.id);assert_eq!(a.placement,b.placement);
            let shared=a.clone();assert!(std::sync::Arc::ptr_eq(&shared.placement,&a.placement));
        }
        assert_ne!(compiled.groups[0].id,compiled.groups[1].id);
        let mut reincarnated=declaration.clone();
        for domain in &mut reincarnated.domains {for member in &mut domain.members {
            if member.mm_endpoint=="b" {member.mm_epoch+=1;}
        }}
        let next=reincarnated.compile().unwrap();
        assert_ne!(compiled.id,next.id);
        assert_ne!(compiled.groups[0].id,next.groups[0].id);
        assert_eq!(compiled.groups[1].id,next.groups[1].id);
        let mut incomplete=declaration;incomplete.domains[0].members.pop();
        assert!(incomplete.compile().is_err());
    }

    #[test]
    fn explicit_deployment_assembles_cross_machine_pipeline_and_disjoint_dp_groups() {
        let domains=vec![placed_domain(0,["a","b"]),placed_domain(1,["a","b"]),placed_domain(2,["c","c"])];
        let members=domains.iter().flat_map(|domain|domain.members.clone()).collect::<Vec<_>>();
        let masters=vec![(Some(0),"a".into()),(Some(1),"a".into()),(Some(2),"c".into())];
        let deployment=ModelDeploymentDeclaration::from_members(members.clone(),masters.clone(),3,"a".into()).unwrap();
        let groups=compile_management_groups(&deployment.domains).unwrap();
        assert_eq!(groups.len(),2);
        assert_eq!(groups[0].data_parallel_ranks,vec![Some(0),Some(1)]);
        assert_eq!(groups[0].machines.iter().map(|node|node.endpoint.as_str()).collect::<Vec<_>>(),vec!["a","b"]);
        assert_eq!(groups[1].data_parallel_ranks,vec![Some(2)]);
        assert_eq!(groups[1].machines[0].endpoint,"c");
        for count in [0,1,2,4] {
            assert!(ModelDeploymentDeclaration::from_members(members.clone(),masters.clone(),count,"a".into()).is_err());
        }
        assert!(ModelDeploymentDeclaration::from_members(members.clone(),masters.clone(),3,"absent".into()).is_err());
        let mut permuted=members;permuted.reverse();
        let reversed=ModelDeploymentDeclaration::from_members(permuted,masters,3,"a".into()).unwrap();
        assert_eq!(compile_management_groups(&reversed.domains).unwrap(),groups);
    }

    #[test]
    fn management_plan_rejects_partial_overlap_stale_identity_and_multiple_authorities() {
        let first=placed_domain(0,["a","b"]);
        let partial=placed_domain(1,["b","c"]);
        assert!(compile_management_groups(&[first.clone(),partial]).is_err());
        let second=placed_domain(1,["a","b"]);
        for fault in 0..7 {
            let mut bad=second.clone();
            match fault {
                0=>bad.master_endpoint="b".into(),
                1=>bad.master_endpoint="absent".into(),
                2=>bad.members[0].mm_epoch+=1,
                3=>{bad.members.pop();},
                4=>{for member in &mut bad.members {member.data_parallel_rank=Some(0);}},
                5=>bad.members[0].components[0].pool=first.members[0].components[0].pool.clone(),
                _=>{for member in &mut bad.members {member.coverage.revision="other-checkpoint".into();}}}
            assert!(compile_management_groups(&[first.clone(),bad]).is_err(),"accepted fault {fault}");
        }
    }

    #[test]
    fn dp_registration_requires_all_stage_members_and_exact_physical_geometry() {
        let members:Vec<_>=(0..2).flat_map(|stage|(0..2).map(move |rank|domain_member(stage,rank))).collect();
        for local in &members {assert_eq!(local.validate_domain(&members).unwrap().declarations.len(),2);}
        let mut reversed=members.clone();reversed.reverse();assert!(members[0].validate_domain(&reversed).is_ok());
        assert!(members[0].validate_domain(&members[..2]).is_err());
        for fault in 0..9 {
            let mut bad=members.clone();
            match fault {
                0=>bad[1].data_parallel_rank=Some(1),
                1=>bad[1].mm_epoch+=1,
                2=>bad[1].mm_socket="/other-mm.sock".into(),
                3=>bad[1].components[0].slots+=1,
                4=>bad[1].coverage.rank=0,
                5=>bad[1].components[0].pool=bad[0].components[0].pool.clone(),
                6=>bad[1].components.clear(),
                7=>bad[1].coverage.schema="other-schema".into(),
                _=>bad[1].mm_endpoint="other-machine".into()}
            assert!(members[0].validate_domain(&bad).is_err(),"accepted invalid domain {fault}");
        }
        let mut overlap=members.clone();
        for rank in 0..2 {
            let mut row=domain_member(0,rank);row.pipeline.as_mut().unwrap().stage=1;
            row.components[0].pool=format!("overlap-{rank}");overlap[2+rank as usize]=row;
        }
        assert!(members[0].validate_domain(&overlap).is_err());
        let mut other_dp=members.clone();for row in &mut other_dp {row.data_parallel_rank=Some(1);}
        assert!(other_dp[0].validate_domain(&other_dp).is_ok());
    }
    #[test]
    fn dp_slot_geometry_spans_pipeline_stages_but_not_independent_resource_groups() {
        let members:Vec<_>=(0..2).flat_map(|stage|(0..2).map(move |rank|domain_member(stage,rank))).collect();
        // Each stage is internally consistent, yet the common DP slot table
        // would index past the smaller stage if these declarations were sealed.
        let mut bad=members.clone();
        for member in &mut bad[2..] {member.components[0].slots+=1;}
        assert!(matches!(bad[0].validate_domain(&bad),Err(DataFlowError::Invalid(reason))
            if reason.contains("logical resource-group geometry")));
        // Different explicitly declared groups do not share capacity or slot
        // numbers merely because they belong to the same DP domain.
        for member in &mut bad[2..] {
            member.components[0].resource_group.group_id="separate".into();
        }
        assert!(bad[0].validate_domain(&bad).is_ok());
        let mut bad=members.clone();
        for member in &mut bad[2..] {member.components[0].resource_group.same_slots=false;}
        assert!(bad[0].validate_domain(&bad).is_err());
        let mut independent=members.clone();
        for member in &mut independent {member.components[0].resource_group.same_slots=false;}
        for member in &mut independent[2..] {member.components[0].slots+=1;}
        assert!(independent[0].validate_domain(&independent).is_ok());
    }
    #[test]fn explicit_tp_declarations_reject_missing_ranks_missing_heads_and_forged_aliases() {
        let a=declaration(0,&["h0","h2"]);let b=declaration(1,&["h1","h3"]);let r=resource(&a);
        assert_eq!(ModelCoverage {declarations:vec![a.clone(),b.clone()]}.validate(&r).unwrap().len(),2);
        assert_ne!(ModelCoverage {declarations:vec![a.clone(),b.clone()]}.canonical_layout_id().unwrap(),a.layout);
        assert!(ModelCoverage {declarations:vec![a.clone()]}.validate(&r).is_err());
        assert!(ModelCoverage {declarations:vec![a.clone(),declaration(1,&["h1"])]}.validate(&r).is_err());
        assert!(ModelCoverage {declarations:vec![a.clone(),declaration(1,&["h2","h3"])]}.validate(&r).is_err());
        let mut forged=b.clone();forged.layout=a.layout.clone();assert!(ModelCoverage {declarations:vec![a.clone(),forged]}.validate(&r).is_err());
        let mut wrong=b;wrong.canonical_component_layouts.get_mut("kv").unwrap().tensor.dtype=DType::U16;
        assert!(ModelCoverage {declarations:vec![a,wrong]}.validate(&r).is_err());
    }
    #[test]fn mla_replicated_rank_declarations_require_explicit_full_canonical_but_one_layout_group() {
        let mut a=declaration(0,&["mla"]);a.canonical_component_layouts=a.component_layouts.clone();let mut b=a.clone();b.rank=1;
        assert_eq!(ModelCoverage {declarations:vec![a.clone(),b]}.validate(&resource(&a)).unwrap(),vec![a.layout]);
    }
    #[test]fn qwen_sized_kv_model_has_complete_coverage() {
        let mut model=declaration(0,&["h0"]);model.tp_size=1;
        model.component_layouts=(0..48).flat_map(|layer| ["k","v"].map(move |kind| (format!("{kind}-{layer}"),spec(&["h0"])))) .collect();
        model.canonical_component_layouts=model.component_layouts.clone();
        model.layout=layout_id(&model.family,&model.component_layouts).unwrap();
        let mut config=resource(&model);config.components=model.component_layouts.keys().cloned().collect();
        assert_eq!(config.components.len(),96);
        assert_eq!(ModelCoverage {declarations:vec![model]}.validate(&config).unwrap().len(),1);
    }
    #[test]
    fn layout_id_tags_canonical_page_interpreter_kind() {
        let mut dense = BTreeMap::new();
        dense.insert("kv".into(), spec(&["h0"]));
        assert!(layout_id("m", &dense).unwrap().starts_with("ml-d-"));
        let stripe = PageStripe { stride: 2, first: 1 };
        assert_eq!(stripe.owned_count(5), 2);
        assert_eq!(stripe.filter_pages(&[10, 11, 12, 13, 14]), vec![11, 13]);
        assert_eq!(stripe.global_page_index(0), Some(1));
        assert_eq!(stripe.global_page_index(1), Some(3));
        assert_eq!(stripe.local_page_index(3), Some(1));
        assert_eq!(stripe.local_page_index(2), None);
        assert_eq!(stripe.encode_canonical_slot(5).unwrap(), 11);
        assert_eq!(stripe.decode_local_slot(11), Some(5));
        assert_eq!(stripe.decode_local_slot(10), None);
        // Striped allocation projection with odd page count (N=5, D=2, prefix=2, cow at 2, private=2)
        let cfg: NativeKvConfig = serde_json::from_value(serde_json::json!({
            "resource": "kv", "component": "k", "pool": null, "rank": null,
            "components": [
                {"component": "k", "pool": "p0", "rank": {"rank": 0, "component": 0}, "page_stripe": {"stride": 2, "first": 0}},
                {"component": "k", "pool": "p1", "rank": {"rank": 1, "component": 0}, "page_stripe": {"stride": 2, "first": 1}}
            ],
            "independent_groups": false,
            "resource_groups": [{"group_id": "full", "kind": "token_pages", "components": [0, 1]}]
        })).unwrap();
        let receipt = serde_json::json!({
            "branches": [
                {"branch": 0, "assignment": {"read_slots": [1], "cow_slot": 2, "private_slots": [3]}},
                {"branch": 1, "assignment": {"read_slots": [4], "cow_slot": null, "private_slots": [5]}}
            ]
        });
        let (assign, views) = cfg.allocation_projection(&receipt).unwrap();
        // read: k=0 (r0 s=1 -> c=2), k=1 (r1 s=4 -> c=9)
        // cow:  k=2 (r0 s=2 -> c=4)
        // priv: k=3 (r1 s=5 -> c=11), k=4 (r0 s=3 -> c=6)
        assert_eq!(assign.read_slots, vec![2, 9]);
        assert_eq!(assign.cow_slot, Some(4));
        assert_eq!(assign.private_slots, vec![11, 6]);
        assert_eq!(views.ranks[&0], vec![2, 9, 4, 11, 6]);
        assert_eq!(views.ranks[&1], vec![2, 9, 4, 11, 6]);
        assert_eq!(views.pools["p0"], vec![2, 9, 4, 11, 6]);
        // Single-page sequence (N=1, D=2) where rank 1 has 0 owned pages and is omitted from receipt
        let receipt_one = serde_json::json!({
            "branches": [
                {"branch": 0, "assignment": {"read_slots": [], "cow_slot": null, "private_slots": [7]}}
            ]
        });
        let (assign_one, views_one) = cfg.allocation_projection(&receipt_one).unwrap();
        assert_eq!(assign_one.private_slots, vec![14]);
        assert_eq!(views_one.ranks[&1], vec![14]);
    }

    #[test]
    fn validate_coverage_allows_kv_head_replicated_tp_gt_attn_tp_and_rejects_cartesian_duplicates() {
        let make_member = |tp_rank: u32, tp_size: u32, attn_tp_size: u32, attn_tp_rank: u32, attn_dcp_size: u32, attn_dcp_rank: u32| {
            let heads: &[&str] = if attn_tp_rank == 0 { &["h0", "h2"] } else { &["h1", "h3"] };
            let mut cov = declaration(tp_rank, heads);
            cov.tp_size = tp_size;
            let component = ModelComponent {
                component: "kv".into(),
                pool: format!("pool-r{tp_rank}"),
                device: Some(tp_rank),
                layout: cov.component_layouts["kv"].clone(),
                slots: 4,
                slot_group: Some(format!("sg-{tp_rank}")),
                resource_group: ModelResourceGroup {
                    group_id: "full".into(),
                    kind: ResourceGroupKind::TokenPages,
                    same_slots: true,
                },
                page_stripe: None,
            };
            let mut domains = BTreeMap::new();
            domains.insert(
                "full_attention".into(),
                ComponentParallelDomain {
                    pp_stage: 0,
                    pp_size: 1,
                    head_tp_rank: attn_tp_rank,
                    head_tp_size: attn_tp_size,
                    token_shard: if attn_dcp_size > 1 {
                        ComponentTokenShard::Cyclic {
                            stride: attn_dcp_size,
                            first: attn_dcp_rank,
                            interleave_size: 1,
                        }
                    } else {
                        ComponentTokenShard::Full
                    },
                    publish_owner: tp_rank == 0,
                },
            );
            ModelRegistrationDeclaration {
                slot_domain: None,
                parallel_strategy: Some(ModelParallelStrategy {
                    tp_size,
                    tp_rank,
                    attn_tp_size,
                    attn_tp_rank,
                    attn_cp_size: 1,
                    attn_cp_rank: 0,
                    attn_dcp_size,
                    attn_dcp_rank,
                    pp_size: 1,
                    pp_rank: 0,
                    dp_size: 1,
                    dp_rank: 0,
                    component_domains: domains,
                }),
                cold_tiers: Vec::new(),
                coverage: cov,
                mm_socket: "/mm.sock".into(),
                mm_endpoint: "local-mm".into(),
                mm_epoch: 1,
                data_parallel_rank: Some(0),
                replica: None,
                pipeline: None,
                components: vec![component],
            }
        };
        // KV-head replicated across TP: tp_size=4, attn_tp_size=2, cp=1, dcp=1 (ranks 0,1 share attn_tp=0; 2,3 share attn_tp=1).
        let replicated = vec![
            make_member(0, 4, 2, 0, 1, 0),
            make_member(1, 4, 2, 0, 1, 0),
            make_member(2, 4, 2, 1, 1, 0),
            make_member(3, 4, 2, 1, 1, 0),
        ];
        assert!(replicated[0].validate_domain(&replicated).is_ok());

        // Exact Cartesian product tp=4 == attn_tp(2) * dcp(2): duplicate (attn_tp=0, dcp=0) must still fail!
        let dup_cartesian = vec![
            make_member(0, 4, 2, 0, 2, 0),
            make_member(1, 4, 2, 0, 2, 0),
            make_member(2, 4, 2, 1, 2, 0),
            make_member(3, 4, 2, 1, 2, 1),
        ];
        assert!(dup_cartesian[0].validate_domain(&dup_cartesian).is_err());
    }

}

fn watermark_enabled()->bool {true}

// Shared immutable KV layout and receipt projection, also used by MM planners.
impl NativeKvConfig {
    /// Packed engine arenas expose physical resource slots, not token pages.
    pub fn is_opaque(&self)->bool {
        self.independent_groups && !self.resource_groups.is_empty()
            && self.resource_groups.iter().all(|group|group.kind==ResourceGroupKind::ArenaSlots)
    }
    pub fn token_component_indices(&self)->Result<Vec<usize>> {
        if self.independent_groups {
            self.writer_groups()?;
            if self.is_opaque() {return Ok(vec![]);}
            crate::service::models::resource_group_token_components(&self.resource_groups,self.components.len())
        } else {
            crate::service::models::validate_uniform_token_groups(&self.resource_groups,self.components.len())?;
            Ok((0..self.components.len().max(1)).collect())
        }
    }
    pub(crate) fn empty_component_demand(&self,receipt:&serde_json::Value,index:usize)->bool {
        self.resource_groups.iter().find(|group|group.components.contains(&(index as u64)))
            .is_some_and(|group|group.kind!=ResourceGroupKind::TokenPages && receipt["resource_demands"].as_array().is_some_and(|demands|
                demands.iter().any(|demand|demand["group_id"].as_str()==Some(group.group_id.as_str())
                    && demand["resident_slots"].as_u64()==Some(0) && demand["workspace_slots"].as_u64()==Some(0))))
    }
    pub fn token_workspace_slots(&self,receipt:&serde_json::Value)->usize {
        let Some(demands)=receipt.get("resource_demands").and_then(serde_json::Value::as_array) else {return 0;};
        self.resource_groups.iter()
            .find(|group|group.kind==ResourceGroupKind::TokenPages)
            .and_then(|group|demands.iter().find(|demand|demand["group_id"].as_str()==Some(group.group_id.as_str())))
            .and_then(|demand|demand["workspace_slots"].as_u64())
            .and_then(|slots|usize::try_from(slots).ok())
            .unwrap_or(0)
    }
    pub fn token_workspace_slots_from_demands(&self,demands:&[crate::global_param::resource_prepare::ResourceDemand])->usize {
        self.resource_groups.iter()
            .find(|group|group.kind==ResourceGroupKind::TokenPages)
            .and_then(|group|demands.iter().find(|demand|demand.group_id==group.group_id))
            .map(|demand|demand.workspace_slots)
            .unwrap_or(0)
    }
    pub fn has_striped_token_components(&self) -> bool {
        self.components.iter().any(|c| c.page_stripe.is_some_and(|s| !s.is_full()))
    }
    /// Resolve the common `PageStripe` stride across striped token components,
    /// verifying that all stripes in `0..stride` are covered by token components
    /// and that no two token components mix incompatible strides.
    pub fn token_page_stripe_width(&self) -> Result<u32> {
        if !self.has_striped_token_components() {
            return Ok(1);
        }
        let tokens = self.token_component_indices()?;
        let mut stride: Option<u32> = None;
        let mut seen = BTreeSet::new();
        for &idx in &tokens {
            let s = self.components.get(idx)
                .map(NativeKvComponent::effective_page_stripe)
                .unwrap_or(PageStripe::FULL);
            s.validate()?;
            if let Some(prev) = stride {
                if prev != s.stride {
                    return Err(DataFlowError::Invalid(format!(
                        "inconsistent token page_stripe strides: {prev} vs {}", s.stride
                    )));
                }
            } else {
                stride = Some(s.stride);
            }
            seen.insert(s.first);
        }
        let stride = stride.unwrap_or(1);
        if stride > 1 && seen.len() != stride as usize {
            return Err(DataFlowError::Invalid(format!(
                "incomplete token page_stripe coverage: expected {stride} stripes, got {}", seen.len()
            )));
        }
        Ok(stride)
    }
    /// Synthesize the global interleaved canonical `PageSlotAssignment` from
    /// per-stripe local physical assignments (`c_k = s_{k%D, k/D} * D + (k % D)`).
    /// Also validates that all components sharing the same stripe have equal
    /// read/cow/private lengths (and equal slot positions per stripe).
    pub fn striped_token_assignment(
        &self,
        receipt: &serde_json::Value,
    ) -> Result<crate::global_param::allocation_plan::PageSlotAssignment> {
        use crate::global_param::allocation_plan::PageSlotAssignment;
        let stride = self.token_page_stripe_width()?;
        let tokens = self.token_component_indices()?;
        let branches = receipt["branches"]
            .as_array()
            .ok_or_else(|| DataFlowError::Invalid("allocation branches absent".into()))?;
        let mut by_stripe: Vec<Option<PageSlotAssignment>> = vec![None; stride as usize];
        for &idx in &tokens {
            let stripe = self.components[idx].effective_page_stripe();
            let assignment = match branches.iter().find(|b| b["branch"].as_u64() == Some(idx as u64)) {
                Some(branch) => PageSlotAssignment::from_assignment(PageSlotAssignment::branch_assignment(receipt, branch))?,
                None => PageSlotAssignment { read_slots: vec![], cow_slot: None, private_slots: vec![] },
            };
            let slot_entry = &mut by_stripe[stripe.first as usize];
            if let Some(prev) = slot_entry {
                if prev.read_slots.len() != assignment.read_slots.len()
                    || prev.cow_slot.is_some() != assignment.cow_slot.is_some()
                    || prev.private_slots.len() != assignment.private_slots.len()
                {
                    return Err(DataFlowError::Invalid("striped token components disagree on slot coverage".into()));
                }
            } else {
                *slot_entry = Some(assignment);
            }
        }
        let stripes: Vec<PageSlotAssignment> = by_stripe
            .into_iter()
            .map(|item| item.ok_or_else(|| DataFlowError::Invalid("missing striped token branch".into())))
            .collect::<Result<Vec<_>>>()?;
        let origin_pages = receipt
            .get("striped_origin_pages")
            .and_then(serde_json::Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(0);
        let stride_usize = stride as usize;
        let total_reads: usize = stripes.iter().map(|a| a.read_slots.len()).sum();
        let mut read_slots = Vec::with_capacity(total_reads);
        let mut read_cursors = vec![0usize; stride_usize];
        for k in 0..total_reads {
            let r = (origin_pages + k) % stride_usize;
            let cursor = &mut read_cursors[r];
            let phys = *stripes[r].read_slots.get(*cursor)
                .ok_or_else(|| DataFlowError::Invalid("striped read slot coverage gap".into()))?;
            *cursor += 1;
            read_slots.push(PageStripe { stride, first: r as u32 }.encode_canonical_slot(phys)?);
        }
        let cow_owner = (origin_pages + total_reads) % stride_usize;
        let mut cow_slot = None;
        for (r, a) in stripes.iter().enumerate() {
            if let Some(phys) = a.cow_slot {
                if r != cow_owner || cow_slot.is_some() {
                    return Err(DataFlowError::Invalid("striped COW slot does not align with prefix boundary".into()));
                }
                cow_slot = Some(PageStripe { stride, first: r as u32 }.encode_canonical_slot(phys)?);
            }
        }
        let total_private: usize = stripes.iter().map(|a| a.private_slots.len()).sum();
        let private_start = total_reads + usize::from(cow_slot.is_some());
        let mut private_cursors = vec![0usize; stride_usize];
        let mut private_slots = Vec::with_capacity(total_private);
        for k in private_start..(private_start + total_private) {
            let r = (origin_pages + k) % stride_usize;
            let cursor = &mut private_cursors[r];
            let phys = *stripes[r].private_slots.get(*cursor)
                .ok_or_else(|| DataFlowError::Invalid("striped private slot coverage gap".into()))?;
            *cursor += 1;
            private_slots.push(PageStripe { stride, first: r as u32 }.encode_canonical_slot(phys)?);
        }
        Ok(PageSlotAssignment { read_slots, cow_slot, private_slots })
    }
    pub fn allocation_projection(&self,receipt:&serde_json::Value)->Result<(crate::global_param::allocation_plan::PageSlotAssignment,crate::global_param::allocation_plan::AllocationSlotViews)> {
        use crate::global_param::allocation_plan::{PageSlotAssignment,AllocationSlotViews};
        let striped = self.has_striped_token_components();
        if !self.independent_groups && !striped {
            return Err(DataFlowError::Invalid("independent projection requires resource groups".into()));
        }
        let tokens=self.token_component_indices()?;
        let branches=receipt["branches"].as_array().ok_or_else(||DataFlowError::Invalid("allocation branches absent".into()))?;
        let assignment=|index:usize|->Result<PageSlotAssignment> {
            if self.empty_component_demand(receipt,index) {
                if branches.iter().any(|branch|branch["branch"].as_u64()==Some(index as u64)) {return Err(DataFlowError::Invalid("empty demand has physical branch".into()));}
                return Ok(PageSlotAssignment {read_slots:vec![],cow_slot:None,private_slots:vec![]});
            }
            match branches.iter().find(|b|b["branch"].as_u64()==Some(index as u64)) {
                Some(branch) => PageSlotAssignment::from_assignment(PageSlotAssignment::branch_assignment(receipt, branch)),
                None if striped && tokens.contains(&index) => {
                    Ok(PageSlotAssignment {read_slots:vec![],cow_slot:None,private_slots:vec![]})
                }
                None => Err(DataFlowError::Invalid("allocation component branch absent".into())),
            }
        };
        let canonical = if striped {
            self.striped_token_assignment(receipt)?
        } else {
            let first=*tokens.first().ok_or_else(||DataFlowError::Invalid("opaque arenas have no token assignment".into()))?;
            assignment(first)?
        };
        let canonical_positions = striped.then(|| canonical.position_slots());
        let mut ranks=std::collections::BTreeMap::new();let mut pools=std::collections::BTreeMap::new();
        for (i,component) in self.components.iter().enumerate() {
            let slots=assignment(i)?.position_slots();
            let pool_slots = if tokens.contains(&i) && !component.effective_page_stripe().is_full() {
                canonical_positions.as_ref().unwrap_or(&slots)
            } else {
                &slots
            };
            if let Some(old)=pools.insert(component.pool.clone(),pool_slots.clone()) {
                if old!=*pool_slots {return Err(DataFlowError::Invalid("resource pool slot projections differ".into()));}
            }
            if tokens.contains(&i) {
                let rank_slots = canonical_positions.as_ref().unwrap_or(&slots);
                if let Some(old)=ranks.insert(component.rank.rank,rank_slots.clone()) {
                    if old!=*rank_slots {return Err(DataFlowError::Invalid("token rank slot projections differ".into()));}
                }
            }
        }
        Ok((canonical,AllocationSlotViews {ranks,pools}))
    }
    /// Publish each complete semantic resource group. Physical PP/TP/CP
    /// shards are participants, never independently publishable subgroups.
    pub fn writer_groups(&self)->Result<Vec<Vec<u64>>> {
        if !self.independent_groups {
            crate::service::models::validate_uniform_token_groups(&self.resource_groups,self.components.len())?;
            return Ok(Vec::new());
        }
        let count=self.components.len();
        if count==0 || self.resource_groups.is_empty() {return Err(DataFlowError::Invalid("independent KV requires resource groups".into()));}
        let check_partition=|groups:&[Vec<u64>]|->Result<()> {
            let mut seen=std::collections::HashSet::new();
            for group in groups {
                if group.is_empty() || group.iter().any(|index|*index>=count as u64 || !seen.insert(*index)) {
                    return Err(DataFlowError::Invalid("component group must be a disjoint partition".into()));
                }
            }
            if seen.len()!=count {return Err(DataFlowError::Invalid("component group partition is incomplete".into()));}Ok(())
        };
        let mut names=std::collections::HashSet::new();
        for group in &self.resource_groups {
            if group.group_id.is_empty() || group.group_id.len()>128 || !names.insert(&group.group_id) {
                return Err(DataFlowError::Invalid("resource group identity must be unique and bounded".into()));
            }
        }
        let storage=self.resource_groups.iter().map(|g|g.components.clone()).collect::<Vec<_>>();
        check_partition(&storage)?;
        Ok(storage)
    }
}
