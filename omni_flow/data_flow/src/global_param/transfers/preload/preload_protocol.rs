//! Bounded control messages for one authenticated, request-owned preload job.
//! A committed update is desired work, never a physical completion proof.
use crate::{global_param::replicas::PageIdentity,types::{DataFlowError,Result}};
use serde::{Deserialize,Serialize};
use crate::global_param::metadata::redis::PublishedReplica;
use std::{collections::{BTreeMap,VecDeque},time::{Duration,Instant}};
pub(super) fn replica_bytes(row:&PublishedReplica)->usize {
    row.retained_bytes()
}
pub(super) fn page_bytes(page:&PageIdentity)->usize {
    std::mem::size_of::<PageIdentity>()+(page.parameter.len()+2*std::mem::size_of::<usize>())+(page.revision.len()+2*std::mem::size_of::<usize>())+(page.schema.len()+2*std::mem::size_of::<usize>())+(page.component.len()+2*std::mem::size_of::<usize>())
}

/// Placement is relative to the receiver's registered primary pool. Only
/// device (L1) ingress may fall back to L2. Cold placement uses the receiver's
/// configured feedback tier and shared safe eviction; it never cascades on fullness.
#[derive(Clone,Copy,Debug,Default,PartialEq,Eq,Serialize,Deserialize)]
#[serde(rename_all="snake_case")]
pub enum PreloadPlacement { #[default] Highest, BelowL1 }

/// Graph-derived subscription direction relative to the producing interface.
/// Only `Forward` (downstream handoff) is eligible for incremental stage-wise /
/// layer-wise preload transfer; `Reverse` (upstream feedback) and `Peer`
/// (cyclic / sibling / unspecified) always retain whole-batch post-publish preload.
#[derive(Clone,Copy,Debug,Default,PartialEq,Eq,Serialize,Deserialize)]
#[serde(rename_all="snake_case")]
pub enum PreloadDirection { Forward, Reverse, #[default] Peer }

#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreloadTarget {
    pub role:String,pub endpoint:String,pub parameters:Vec<String>,pub revision:String,
    #[serde(default)]pub placement:PreloadPlacement,
    #[serde(default)]pub direction:PreloadDirection,
}
impl PreloadTarget {
    /// True iff this subscription target represents a forward highest-tier
    /// handoff eligible for staged (layer-wise) transfer.
    pub fn supports_staged_transfer(&self)->bool {
        self.direction==PreloadDirection::Forward && self.placement==PreloadPlacement::Highest
    }

    pub fn is_reverse_or_cold(&self) -> bool {
        self.direction == PreloadDirection::Reverse || self.placement == PreloadPlacement::BelowL1
    }

    pub fn scheduler_rank(&self) -> u8 {
        if self.is_reverse_or_cold() {
            1
        } else {
            crate::types::TransferKind::Preload.rank()
        }
    }

    pub fn validate(&self)->Result<()> {
        if self.role.is_empty() || self.role.len()>128 || self.endpoint.parse::<std::net::SocketAddr>().is_err()
            || self.revision.is_empty() || self.revision.len()>128 || self.parameters.is_empty() || self.parameters.len()>64
            || self.parameters.iter().any(|p|p.is_empty() || p.len()>256)
            || self.parameters.iter().collect::<std::collections::HashSet<_>>().len()!=self.parameters.len() {
            return Err(DataFlowError::Invalid("preload target identity/coverage".into()));
        }
        Ok(())
    }
}

#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Update {
    pub version:u64,pub offset:usize,pub pages:Vec<PageIdentity>,pub sources:Vec<Vec<PublishedReplica>>,pub complete:bool,
    /// Optional 0-based logical sequence page index `k` parallel to `pages`.
    /// Used by receivers with `PageStripe` bindings (`k % stride == first`) to
    /// filter incoming preload pages strictly to the stripe owned by each pool.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub page_indices: Vec<u32>,
    /// Optional staged-transfer envelope carried only by `Forward` + `Highest`
    /// subscriptions. When present, the receiver transfers each stage into
    /// uncommitted incoming slots and promotes all stages atomically once
    /// `stage_commit` arrives (`stage_abort` discards all uncommitted slots).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub staged: Option<StagedUpdateMeta>,
    /// Optional complete macro-block templates covered by this preload update.
    /// Keeps physical transfer fine-grained (sub-macro, partial tail, Decode
    /// increments, layer-wise waves) while giving receivers zero-RTT template
    /// knowledge to mount and publish `:gb:` boundaries upon arrival.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub macro_blocks: Vec<MacroBlockHint>,
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MacroBlockHint {
    pub parameter: String,
    pub revision: String,
    pub schema: String,
    pub macro_page_id: u64,
    pub macro_index: u32,
    pub fine_page_ids: Vec<u64>,
    /// True for a complete `K`-page macro block eligible for `:gb:` publication;
    /// false for unified local sub-macro / partial-page tail blocks (`published = false`).
    #[serde(default = "default_true")]
    pub is_complete: bool,
    /// Optional exact valid token count in this block (`0` = unspecified).
    #[serde(default)]
    pub valid_tokens: u32,
}

impl MacroBlockHint {
    pub fn validate(&self) -> Result<()> {
        if self.parameter.is_empty()
            || self.parameter.len() > 256
            || self.revision.is_empty()
            || self.revision.len() > 256
            || self.schema.is_empty()
            || self.schema.len() > 256
            || self.fine_page_ids.is_empty()
            || self.fine_page_ids.len() > crate::global_param::limits::PRELOAD_MAX_FINE_PAGES_PER_MACRO_BLOCK
            || !self.fine_page_ids.contains(&self.macro_page_id)
        {
            return Err(DataFlowError::Invalid("preload macro_blocks wire metadata bounds".into()));
        }
        Ok(())
    }

    pub fn retained_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            .saturating_add(self.parameter.len())
            .saturating_add(self.revision.len())
            .saturating_add(self.schema.len())
            .saturating_add(self.fine_page_ids.len().saturating_mul(std::mem::size_of::<u64>()))
            .saturating_add(64)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StagedUpdateMeta {
    pub stream_id: u64,
    pub stage_id: u32,
    pub total_stages: u32,
    #[serde(default)]
    pub commit: bool,
    #[serde(default)]
    pub abort: bool,
    /// Optional per-page valid-prefix token bounds `(page_id, valid_tokens, page_size)`
    /// for partial pages (`0 < valid_tokens < page_size`) so staged preload
    /// transfers only `[0, valid_bytes)` on token-major prefix-contiguous layouts.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub page_valid_tokens: Vec<(u64, u32, u32)>,
}

impl StagedUpdateMeta {
    pub fn validate(&self) -> Result<()> {
        if self.stream_id == 0 || self.total_stages == 0 || self.total_stages as usize > super::staged_preload::MAX_PRODUCTION_STAGES {
            return Err(DataFlowError::Invalid("staged preload wire metadata bounds".into()));
        }
        if self.commit && self.abort {
            return Err(DataFlowError::Invalid("staged preload frame cannot both commit and abort".into()));
        }
        if !self.abort && self.stage_id >= self.total_stages {
            return Err(DataFlowError::Invalid("staged preload stage_id exceeds total_stages".into()));
        }
        if self.page_valid_tokens.len() > 256 {
            return Err(DataFlowError::Invalid("staged preload page_valid_tokens bound".into()));
        }
        for &(_, valid_tokens, page_size) in &self.page_valid_tokens {
            if page_size == 0 || valid_tokens == 0 || valid_tokens >= page_size {
                return Err(DataFlowError::Invalid("staged preload page_valid_tokens geometry".into()));
            }
        }
        Ok(())
    }
    pub fn valid_tokens_for_page(&self, page_id: u64) -> Option<(usize, usize)> {
        self.page_valid_tokens
            .iter()
            .find(|&&(pid, _, _)| pid == page_id)
            .map(|&(_, vt, ps)| (ps as usize, vt as usize))
    }
}

pub(super) struct Desired {
    pub version:u64,
    pub pages:Vec<PageIdentity>,
    pub sources:BTreeMap<PageIdentity,Vec<PublishedReplica>>,
    pub page_indices:BTreeMap<PageIdentity,u32>,
    pub staged: Option<StagedUpdateMeta>,
    pub macro_blocks: Vec<MacroBlockHint>,
}
pub(super) struct Updates {
    max_pages:usize,max_bytes:usize,accepted:u64,
    collection_timeout:Duration,deadline:Option<Instant>,expired:bool,
    staging:Option<(Desired,usize)>,
    staged_ready:VecDeque<(Desired,usize)>,
    staged_ready_bytes:usize,
    ready:Option<Desired>,
}
impl Updates {
    pub fn new(max_pages:usize,max_bytes:usize)->Result<Self> {
        Self::with_timeout(max_pages,max_bytes,Duration::from_secs(300))
    }
    pub fn with_timeout(max_pages:usize,max_bytes:usize,collection_timeout:Duration)->Result<Self> {
        if collection_timeout.is_zero() || collection_timeout>Duration::from_secs(86_400) {return Err(DataFlowError::Invalid("preload collection timeout must be positive and at most one day".into()));}
        if max_pages==0 || max_bytes==0 {return Err(DataFlowError::Invalid("preload metadata budget".into()));}
        Ok(Self {max_pages,max_bytes,accepted:0,staging:None,staged_ready:VecDeque::new(),staged_ready_bytes:0,ready:None,collection_timeout,deadline:Some(Instant::now()+collection_timeout),expired:false})
    }
    pub fn check_deadline(&mut self,now:Instant)->Result<()> {
        if self.expired || self.deadline.is_some_and(|deadline|now>=deadline) {
            self.expired=true;self.staging.take();self.staged_ready.clear();self.staged_ready_bytes=0;self.ready.take();self.deadline=None;
            return Err(DataFlowError::Transfer("preload command collection timed out".into()));
        }
        Ok(())
    }
    pub fn observe_input(&mut self,now:Instant)->Result<()> {
        self.check_deadline(now)?;
        // A partial wire frame is already an unfinished command. Waiting for
        // JSON decoding would let a peer retain a collector indefinitely.
        self.deadline.get_or_insert(now+self.collection_timeout);
        Ok(())
    }
    pub fn accept(&mut self,update:Update)->Result<()> {self.accept_at(update,Instant::now())}
    fn accept_at(&mut self,update:Update,now:Instant)->Result<()> {
        self.check_deadline(now)?;
        if update.version==0 || update.version<=self.accepted || update.pages.len()>256 {
            return Err(DataFlowError::Stale("preload version or chunk bound".into()));
        }
        if update.sources.len()!=update.pages.len() || update.sources.iter().any(|rows|rows.len()>4096) {
            return Err(DataFlowError::Invalid("preload source coverage/bound".into()));
        }
        if !update.page_indices.is_empty() && update.page_indices.len() != update.pages.len() {
            return Err(DataFlowError::Invalid("preload page_indices length mismatch".into()));
        }
        if update.macro_blocks.len() > crate::global_param::limits::PRELOAD_MAX_MACRO_BLOCKS_PER_UPDATE {
            return Err(DataFlowError::Invalid("preload macro_blocks chunk bound".into()));
        }
        let macro_bytes = update.macro_blocks.iter().try_fold(0usize, |total, hint| {
            hint.validate()?;
            total
                .checked_add(hint.retained_bytes())
                .ok_or_else(|| DataFlowError::Exhausted("preload macro_blocks metadata size".into()))
        })?;
        let source_bytes=update.sources.iter().flatten().try_fold(macro_bytes,|total,row| {
            if row.state!="ready" {return Err(DataFlowError::Invalid("preload source readiness".into()));}
            total.checked_add(replica_bytes(row)).ok_or_else(||DataFlowError::Exhausted("preload source metadata size".into()))
        })?;
        let bytes=update.pages.iter().try_fold(source_bytes,|total,page| {
            page.validate()?;
            let size=page_bytes(page).saturating_mul(2).saturating_add(128);
            total.checked_add(size).ok_or_else(||DataFlowError::Exhausted("preload metadata size".into()))
        })?;
        if update.offset==0 {
            if self.staging.as_ref().is_some_and(|(old,_)|old.version>=update.version) {
                return Err(DataFlowError::Stale("preload partial version rewind".into()));
            }
            if let Some(staged) = &update.staged {
                staged.validate()?;
            }
            // Replacement chunks cannot extend an unfinished collection deadline.
            self.deadline.get_or_insert(now+self.collection_timeout);
            self.staging=Some((Desired {version:update.version,pages:vec![],sources:BTreeMap::new(),page_indices:BTreeMap::new(),staged:update.staged.clone(),macro_blocks:vec![]},0));
        }
        let (staging,used)=self.staging.as_mut().ok_or_else(||DataFlowError::Invalid("preload update lacks start".into()))?;
        if staging.version!=update.version || staging.pages.len()!=update.offset {
            return Err(DataFlowError::Stale("preload chunk order".into()));
        }
        if update.offset > 0 && staging.staged != update.staged {
            return Err(DataFlowError::Invalid("staged preload metadata changed mid-version".into()));
        }
        let count=staging.pages.len().checked_add(update.pages.len()).ok_or_else(||DataFlowError::Exhausted("preload page count".into()))?;
        let next=used.checked_add(bytes).ok_or_else(||DataFlowError::Exhausted("preload metadata size".into()))?;
        // Each of staging and ready is independently bounded; the caller
        // budgets two buffers, plus the currently executing original phase.
        if count>self.max_pages || next>self.max_bytes {return Err(DataFlowError::Capacity("preload metadata budget".into()));}
        for (page,rows) in update.pages.iter().zip(update.sources) {
            if staging.sources.insert(page.clone(),rows).is_some() {return Err(DataFlowError::Invalid("duplicate preload page".into()));}
        }
        if !update.page_indices.is_empty() {
            for (page, &idx) in update.pages.iter().zip(&update.page_indices) {
                staging.page_indices.insert(page.clone(), idx);
            }
        }
        for hint in update.macro_blocks {
            if let Some(existing) = staging.macro_blocks.iter_mut().find(|existing| {
                existing.macro_page_id == hint.macro_page_id
                    && existing.parameter == hint.parameter
                    && existing.revision == hint.revision
                    && existing.schema == hint.schema
            }) {
                if (hint.is_complete && !existing.is_complete)
                    || hint.fine_page_ids.len() > existing.fine_page_ids.len()
                    || (hint.fine_page_ids.len() == existing.fine_page_ids.len()
                        && hint.valid_tokens > existing.valid_tokens)
                {
                    *existing = hint;
                }
            } else {
                if staging.macro_blocks.len() >= crate::global_param::limits::PRELOAD_MAX_MACRO_BLOCKS_PER_UPDATE {
                    return Err(DataFlowError::Capacity("preload macro_blocks budget".into()));
                }
                staging.macro_blocks.push(hint);
            }
        }
        staging.pages.reserve_exact(update.pages.len());staging.pages.extend(update.pages);*used=next;
        if update.complete {
            let (ready,used)=self.staging.take().unwrap();
            if ready.staged.is_some() {
                let next_staged_bytes = self.staged_ready_bytes.saturating_add(used);
                if self.staged_ready.len() >= crate::global_param::limits::PRELOAD_MAX_QUEUED_BATCHES
                    || next_staged_bytes > self.max_bytes.saturating_mul(2)
                {
                    return Err(DataFlowError::Capacity("staged preload queue metadata budget".into()));
                }
                self.accepted=ready.version;
                self.staged_ready_bytes = next_staged_bytes;
                self.staged_ready.push_back((ready,used));
            } else {
                self.accepted=ready.version;self.ready=Some(ready);
            }
            self.deadline=None;
        }
        Ok(())
    }
    pub fn take(&mut self)->Option<Desired> {
        if let Some((desired,used)) = self.staged_ready.pop_front() {
            self.staged_ready_bytes = self.staged_ready_bytes.saturating_sub(used);
            return Some(desired);
        }
        self.ready.take()
    }
    pub fn pending(&self)->bool {self.staging.is_some() || !self.staged_ready.is_empty() || self.ready.is_some()}
    pub fn discard(&mut self) {
        self.staging.take();self.staged_ready.clear();self.staged_ready_bytes=0;self.ready.take();self.deadline=None;self.expired=true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn page(id:u64)->PageIdentity {PageIdentity {parameter:"kv".into(),revision:"v1".into(),schema:"schema".into(),component:"k".into(),page_id:id}}
    fn source()->PublishedReplica {PublishedReplica {id:"source".into(),provider:"local".into(),epoch:"1".into(),layout:"whole".into(),generation:"1".into(),slot:"0".into(),bytes:"8".into(),state:"ready".into()}}
    #[test]
    fn descriptors_follow_pages_across_chunks_and_count_against_budget() {
        let row=source();
        let mut updates=Updates::new(8,16384).unwrap();
        updates.accept(Update {version:1,offset:0,pages:vec![page(7)],sources:vec![vec![row.clone()]],complete:false,page_indices:vec![],staged:None,macro_blocks:vec![]}).unwrap();
        assert!(updates.take().is_none());
        updates.accept(Update {version:1,offset:1,pages:vec![page(3)],sources:vec![vec![row.clone()]],complete:true,page_indices:vec![],staged:None,macro_blocks:vec![]}).unwrap();
        let ready=updates.take().unwrap();assert_eq!(ready.pages,vec![page(7),page(3)]);
        assert_eq!(ready.sources[&page(7)],vec![row.clone()]);
        let mut huge=row;huge.id="x".repeat(16384).into();
        assert!(updates.accept(Update {version:2,offset:0,pages:vec![page(9)],sources:vec![vec![huge]],complete:true,page_indices:vec![],staged:None,macro_blocks:vec![]}).is_err());
        assert!(updates.take().is_none());
    }
    #[test]
    fn incomplete_descriptor_coverage_and_duplicate_pages_cannot_become_ready() {
        let mut updates=Updates::new(8,16384).unwrap();
        assert!(updates.accept(Update {version:1,offset:0,pages:vec![page(1)],sources:vec![],complete:true,page_indices:vec![],staged:None,macro_blocks:vec![]}).is_err());
        updates.accept(Update {version:2,offset:0,pages:vec![page(1)],sources:vec![vec![source()]],complete:false,page_indices:vec![],staged:None,macro_blocks:vec![]}).unwrap();
        assert!(updates.accept(Update {version:2,offset:1,pages:vec![page(1)],sources:vec![vec![source()]],complete:true,page_indices:vec![],staged:None,macro_blocks:vec![]}).is_err());
        assert!(updates.take().is_none());
    }
    #[test]
    fn chunks_are_atomic_and_new_complete_version_coalesces() {
        let mut updates=Updates::new(1024,1<<20).unwrap();
        updates.accept(Update {version:1,offset:0,pages:(0..256).map(page).collect(),sources:vec![vec![]; 256],complete:false,page_indices:vec![],staged:None,macro_blocks:vec![]}).unwrap();
        assert!(updates.take().is_none());
        updates.accept(Update {version:1,offset:256,pages:(256..300).map(page).collect(),sources:vec![vec![]; 44],complete:true,page_indices:vec![],staged:None,macro_blocks:vec![]}).unwrap();
        updates.accept(Update {version:2,offset:0,pages:vec![page(500)],sources:vec![vec![]; 1],complete:true,page_indices:vec![],staged:None,macro_blocks:vec![]}).unwrap();
        let latest=updates.take().unwrap();assert_eq!(latest.version,2);assert_eq!(latest.pages.len(),1);
        assert!(updates.accept(Update {version:1,offset:0,pages:vec![],sources:vec![vec![]; 0],complete:true,page_indices:vec![],staged:None,macro_blocks:vec![]}).is_err());
    }
    #[test]
    fn partial_new_version_never_hides_last_complete_and_limits_do_not_publish() {
        let mut updates=Updates::new(2,4096).unwrap();
        updates.accept(Update {version:1,offset:0,pages:vec![page(1)],sources:vec![vec![]; 1],complete:true,page_indices:vec![],staged:None,macro_blocks:vec![]}).unwrap();
        updates.accept(Update {version:2,offset:0,pages:vec![page(2),page(3)],sources:vec![vec![]; 2],complete:false,page_indices:vec![],staged:None,macro_blocks:vec![]}).unwrap();
        assert!(updates.accept(Update {version:2,offset:2,pages:vec![page(4)],sources:vec![vec![]; 1],complete:true,page_indices:vec![],staged:None,macro_blocks:vec![]}).is_err());
        assert_eq!(updates.take().unwrap().version,1);assert!(updates.take().is_none());
    }
    #[test]
    fn collection_deadline_is_fixed_and_late_completion_cannot_revive_it() {
        let mut updates=Updates::with_timeout(8,16384,Duration::from_secs(300)).unwrap();
        let start=Instant::now();let deadline=start+Duration::from_secs(300);updates.deadline=Some(deadline);
        let chunk=|version,complete|Update {version,offset:0,pages:vec![page(version)],sources:vec![vec![source()]],complete,page_indices:vec![],staged:None,macro_blocks:vec![]};
        updates.accept_at(chunk(1,false),start).unwrap();
        updates.accept_at(chunk(2,false),deadline-Duration::from_secs(1)).unwrap();
        assert_eq!(updates.deadline,Some(deadline));
        assert!(updates.check_deadline(deadline).is_err());
        assert!(updates.staging.is_none());assert!(updates.take().is_none());
        assert!(updates.accept_at(chunk(3,true),deadline+Duration::from_secs(1)).is_err());
        assert!(updates.take().is_none());
    }
    #[test]
    fn complete_idle_stream_has_no_collection_deadline_but_new_partial_does() {
        let mut updates=Updates::new(8,16384).unwrap();let now=Instant::now();
        updates.accept_at(Update {version:1,offset:0,pages:vec![],sources:vec![],complete:true,page_indices:vec![],staged:None,macro_blocks:vec![]},now).unwrap();
        assert!(updates.check_deadline(now+Duration::from_secs(600)).is_ok());
        assert_eq!(updates.take().unwrap().version,1);
        let next=now+Duration::from_secs(601);
        updates.accept_at(Update {version:2,offset:0,pages:vec![],sources:vec![],complete:false,page_indices:vec![],staged:None,macro_blocks:vec![]},next).unwrap();
        assert_eq!(updates.deadline,Some(next+Duration::from_secs(300)));
        assert!(updates.take().is_none());
    }
    #[test]
    fn silent_collection_expires_without_a_first_frame() {
        let mut updates=Updates::new(8,16384).unwrap();
        assert!(updates.check_deadline(updates.deadline.unwrap()).is_err());
        assert!(updates.take().is_none());
        assert!(Updates::with_timeout(8,16384,Duration::ZERO).is_err());
    }

    #[test]
    fn raw_next_frame_arms_deadline_without_decoding_or_renewing_it() {
        let mut updates=Updates::new(8,16384).unwrap();let now=Instant::now();
        updates.accept_at(Update {version:1,offset:0,pages:vec![],sources:vec![],complete:true,page_indices:vec![],staged:None,macro_blocks:vec![]},now).unwrap();
        let next=now+Duration::from_secs(600);
        updates.observe_input(next).unwrap();
        let deadline=next+Duration::from_secs(300);
        updates.observe_input(deadline-Duration::from_secs(1)).unwrap();
        assert_eq!(updates.deadline,Some(deadline));
        assert!(updates.observe_input(deadline).is_err());
        assert!(updates.take().is_none());
    }

    #[test]
    fn staged_update_metadata_roundtrips_and_validates_invariants() {
        let mut updates = Updates::new(16, 65536).unwrap();
        let meta = StagedUpdateMeta {
            stream_id: 9,
            stage_id: 0,
            total_stages: 3,
            commit: false,
            abort: false,
            page_valid_tokens: Vec::new(),
        };
        updates
            .accept(Update {
                version: 1,
                offset: 0,
                pages: vec![page(1)],
                sources: vec![vec![source()]],
                complete: true,
                page_indices: vec![],
                staged: Some(meta.clone()),
                macro_blocks: vec![],
            })
            .unwrap();
        let desired = updates.take().unwrap();
        assert_eq!(desired.staged, Some(meta));
        let invalid = StagedUpdateMeta {
            stream_id: 9,
            stage_id: 0,
            total_stages: 3,
            commit: true,
            abort: true,
            page_valid_tokens: Vec::new(),
        };
        assert!(updates
            .accept(Update {
                version: 2,
                offset: 0,
                pages: vec![],
                sources: vec![],
                complete: true,
                page_indices: vec![],
                staged: Some(invalid),
                macro_blocks: vec![],
            })
            .is_err());
    }

    #[test]
    fn consecutive_staged_waves_queue_fifo_without_coalescing_loss() {
        let mut updates = Updates::new(16, 65536).unwrap();
        for stage_id in 0..3u32 {
            updates
                .accept(Update {
                    version: u64::from(stage_id) + 1,
                    offset: 0,
                    pages: vec![page(u64::from(stage_id) + 10)],
                    sources: vec![vec![source()]],
                    complete: true,
                    page_indices: vec![],
                    staged: Some(StagedUpdateMeta {
                        stream_id: 42,
                        stage_id,
                        total_stages: 3,
                        commit: false,
                        abort: false,
                        page_valid_tokens: Vec::new(),
                    }),
                    macro_blocks: vec![],
                })
                .unwrap();
        }
        updates
            .accept(Update {
                version: 4,
                offset: 0,
                pages: vec![],
                sources: vec![],
                complete: true,
                page_indices: vec![],
                staged: Some(StagedUpdateMeta {
                    stream_id: 42,
                    stage_id: 2,
                    total_stages: 3,
                    commit: true,
                    abort: false,
                    page_valid_tokens: Vec::new(),
                }),
                macro_blocks: vec![],
            })
            .unwrap();
        let mut seen_stages = Vec::new();
        while let Some(desired) = updates.take() {
            let meta = desired.staged.unwrap();
            seen_stages.push((meta.stage_id, meta.commit));
        }
        assert_eq!(seen_stages, vec![(0, false), (1, false), (2, false), (2, true)]);
    }

    #[test]
    fn macro_block_hints_validate_dedup_across_chunks_and_compat_deserialize() {
        // Legacy JSON without `macro_blocks` must deserialize cleanly.
        let legacy_json = r#"{"version":1,"offset":0,"pages":[],"sources":[],"complete":true}"#;
        let parsed: Update = serde_json::from_str(legacy_json).unwrap();
        assert!(parsed.macro_blocks.is_empty());

        let hint = MacroBlockHint {
            parameter: "kv".into(),
            revision: "v1".into(),
            schema: "schema".into(),
            macro_page_id: 4,
            macro_index: 0,
            fine_page_ids: vec![1, 2, 3, 4],
            is_complete: true,
            valid_tokens: 256,
        };
        let mut updates = Updates::new(16, 65536).unwrap();
        updates
            .accept(Update {
                version: 1,
                offset: 0,
                pages: vec![page(1), page(2)],
                sources: vec![vec![source()], vec![source()]],
                complete: false,
                page_indices: vec![0, 1],
                staged: None,
                macro_blocks: vec![hint.clone()],
            })
            .unwrap();
        updates
            .accept(Update {
                version: 1,
                offset: 2,
                pages: vec![page(3), page(4)],
                sources: vec![vec![source()], vec![source()]],
                complete: true,
                page_indices: vec![2, 3],
                staged: None,
                macro_blocks: vec![hint.clone()],
            })
            .unwrap();
        let ready = updates.take().unwrap();
        assert_eq!(ready.macro_blocks, vec![hint]);

        // Invalid hint whose boundary is missing from `fine_page_ids` must be rejected.
        let bad_hint = MacroBlockHint {
            parameter: "kv".into(),
            revision: "v1".into(),
            schema: "schema".into(),
            macro_page_id: 99,
            macro_index: 0,
            fine_page_ids: vec![1, 2, 3, 4],
            is_complete: true,
            valid_tokens: 256,
        };
        assert!(updates
            .accept(Update {
                version: 2,
                offset: 0,
                pages: vec![page(1)],
                sources: vec![vec![source()]],
                complete: true,
                page_indices: vec![],
                staged: None,
                macro_blocks: vec![bad_hint],
            })
            .is_err());
    }
}
