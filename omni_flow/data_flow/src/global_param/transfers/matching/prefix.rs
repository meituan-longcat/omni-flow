//! History-free matching over one exact source set and the original request job.
use super::*;
use crate::global_param::{request_refs::{GlobalRequestRefs,PageRef},metadata::redis::{RedisMetadata,RedisReadLease},replicas::ReplicaLease};
use crate::lifecycle::RequestScope;
use crate::diagnostics::Timer as HistoryTimer;
use super::sequence_materializer::{SequenceMaterializer,SequencePageTarget};
use crate::global_param::read_pages::UniquePageIds;
use crate::global_param::discovery_rows::DiscoveryRows;

enum CompactPageIds {
    Unique(UniquePageIds),
    #[cfg(test)]
    Ordered(Vec<u64>)}
impl std::ops::Deref for CompactPageIds {
    type Target=[u64];
    fn deref(&self)->&Self::Target {match self {
        Self::Unique(ids)=>ids.as_slice(),
        #[cfg(test)]
        Self::Ordered(ids)=>ids}}
}

/// Immutable selection descriptors only. Physical read ownership remains in
/// GroupPrefix/GlobalRequestRefs; fallback expansion grants no authority.
pub(super) struct PrefixGroups {
    expanded:std::sync::OnceLock<Vec<Vec<PageRef>>>,
    compact:Option<(Vec<PageRef>,CompactPageIds)>,
    stripes:Option<Vec<crate::service::models::PageStripe>>}
impl PrefixGroups {
    fn stripe_for(&self, template_idx: usize) -> crate::service::models::PageStripe {
        self.stripes.as_ref().and_then(|s| s.get(template_idx).copied()).unwrap_or(crate::service::models::PageStripe::FULL)
    }
    pub(super) fn is_striped(&self) -> bool {
        self.stripes.as_ref().is_some_and(|s| s.iter().any(|st| !st.is_full()))
    }
    /// Exact original declaration, including every target layout and ordered ID.
    /// Template page_id is ignored: the explicit IDs are the content axis.
    pub(super) fn matches_declaration(&self,templates:&[PageRef],ids:&[u64])->bool {
        self.matches_declaration_striped(templates,None,ids)
    }
    pub(super) fn matches_declaration_striped(&self,templates:&[PageRef],stripes:Option<&[crate::service::models::PageStripe]>,ids:&[u64])->bool {
        let same=|(a,ak):&PageRef,(b,bk):&PageRef|
            ak==bk && (&a.parameter,&a.revision,&a.schema,&a.component)==(&b.parameter,&b.revision,&b.schema,&b.component);
        if templates.is_empty() || ids.is_empty() || self.width()!=templates.len() || self.count()!=ids.len() {return false;}
        let expected_striped = stripes.is_some_and(|s| s.iter().any(|st| !st.is_full()));
        if self.is_striped() != expected_striped {return false;}
        if expected_striped {
            let actual = self.stripes.as_deref();
            if actual != stripes {return false;}
        }
        if let Some((original,original_ids))=&self.compact {
            &original_ids[..]==ids && original.iter().zip(templates).all(|(a,b)|same(a,b))
        } else {
            self.rows().iter().zip(templates).all(|(row,template)|row.len()==ids.len()
                && row.iter().zip(ids).all(|(page,id)|page.0.page_id==*id && same(page,template)))
        }
    }

    fn expanded(groups:Vec<Vec<PageRef>>)->Self {Self {expanded:groups.into(),compact:None,stripes:None}}
    fn compact_unique(templates:Vec<PageRef>,stripes:Option<Vec<crate::service::models::PageStripe>>,ids:UniquePageIds)->Self {
        let stripes = stripes.filter(|s| s.iter().any(|st| !st.is_full()));
        Self {expanded:std::sync::OnceLock::new(),compact:Some((templates,CompactPageIds::Unique(ids))),stripes}
    }
    #[cfg(test)]
    fn compact(templates:Vec<PageRef>,ids:Vec<u64>)->Self {Self {expanded:std::sync::OnceLock::new(),compact:Some((templates,CompactPageIds::Ordered(ids))),stripes:None}}
    fn rows(&self)->&Vec<Vec<PageRef>> {self.expanded.get_or_init(|| {
        let (templates,ids)=self.compact.as_ref().expect("compact prefix descriptors");
        templates.iter().map(|(template,key)|ids.iter().map(|id|{
            let mut page=template.clone();page.page_id=*id;(page,key.clone())
        }).collect()).collect()
    })}
    fn page_id_at(&self, column: usize) -> u64 {
        if let Some((_, ids)) = &self.compact {
            ids[column]
        } else {
            self.rows()[0][column].0.page_id
        }
    }
    /// Owned `(PageIdentity, ReplicaKey)` pairs for a single logical column `column`.
    fn column_items(&self, column: usize) -> Vec<PageRef> {
        if let Some((templates, ids)) = &self.compact {
            let id = ids[column];
            templates.iter().enumerate().filter(|&(idx, _)| self.stripe_for(idx).owns(column))
                .map(|(_, (template, key))| {
                    let mut page = template.clone(); page.page_id = id; (page, key.clone())
                }).collect()
        } else {
            self.rows().iter().map(|group| group[column].clone()).collect()
        }
    }
    /// Any template `PageIdentity` in this group regardless of cyclic `PageStripe`
    /// ownership (so a standalone `first > 0` DCP/KVP node still resolves `macro_pages`).
    fn first_template_page(&self) -> Option<PageIdentity> {
        if let Some((templates, _)) = &self.compact {
            templates.first().map(|(page, _)| page.clone())
        } else {
            self.rows().first().and_then(|row| row.first()).map(|(page, _)| page.clone())
        }
    }
    /// All template target `ReplicaKey`s across this group regardless of cyclic
    /// `PageStripe` ownership (so `first > 0` DCP/KVP nodes also refresh their
    /// own local anchor's prefix-topology & macro-directory timestamps).
    fn all_template_targets(&self) -> Vec<ReplicaKey> {
        if let Some((templates, _)) = &self.compact {
            templates.iter().map(|(_, key)| key.clone()).collect()
        } else {
            self.rows()
                .iter()
                .filter_map(|row| row.first().map(|(_, key)| key.clone()))
                .collect()
        }
    }
    /// Distinct logical `PageIdentity` entries for column `column` across ALL
    /// templates, ignoring cyclic `PageStripe` filters, so every DCP/KVP rank can
    /// query the unified global macro-block boundary `(m + 1) * K - 1` in Redis.
    fn column_templates_unstriped(&self, column: usize) -> Vec<PageIdentity> {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        if let Some((templates, ids)) = &self.compact {
            let id = ids[column];
            for (template, _) in templates {
                let mut page = template.clone();
                page.page_id = id;
                if seen.insert(page.clone()) {
                    out.push(page);
                }
            }
        } else {
            for group in self.rows() {
                let page = group[column].0.clone();
                if seen.insert(page.clone()) {
                    out.push(page);
                }
            }
        }
        out
    }
    // Column-major descriptors for one existing bounded discovery wave.
    // Constructing descriptors carries no Ready, publication or IO authority.
    fn column_wave_with_lengths(&self,first:usize,end:usize)->(Vec<PageRef>,Vec<usize>) {
        let mut out = Vec::new();
        let mut lengths = Vec::with_capacity(end.saturating_sub(first));
        if let Some((templates,ids))=&self.compact {
            for column in first..end {
                let start_len = out.len();
                let id = ids[column];
                for (idx, (template, key)) in templates.iter().enumerate() {
                    if self.stripe_for(idx).owns(column) {
                        let mut page=template.clone();page.page_id=id;out.push((page,key.clone()));
                    }
                }
                lengths.push(out.len() - start_len);
            }
        } else {
            for column in first..end {
                for group in self.rows() {out.push(group[column].clone());}
                lengths.push(self.rows().len());
            }
        }
        (out, lengths)
    }
    fn width(&self)->usize {self.compact.as_ref().map_or_else(||self.rows().len(),|(templates,_)|templates.len())}
    fn count(&self)->usize {self.compact.as_ref().map_or_else(||self.rows()[0].len(),|(_,ids)|ids.len())}
    fn parameter(&self)->&Arc<str> {self.compact.as_ref().map_or_else(||&self.rows()[0][0].0.parameter,|(templates,_)|&templates[0].0.parameter)}
    fn leading_page_signature(&self)->[u64;4] {
        let mut sig=[0u64;4];
        let count = self.count();
        if count == 0 {
            return sig;
        }
        // Sample across the prefix body (excluding the final tail page when
        // `count > 4`) so requests sharing an identical multi-thousand-token
        // document prefix deduplicate read-slot footprint, while distinct
        // long prompts sharing only a short system prompt (`<= 4` pages) get
        // distinct signatures and cannot bypass the admission gate.
        let sample_indices: [Option<usize>; 4] = if count <= 4 {
            [
                Some(0),
                (count > 1).then_some(1),
                (count > 2).then_some(2),
                (count > 3).then_some(3),
            ]
        } else {
            let body = count - 1;
            [
                Some(0),
                Some(body / 3),
                Some((body * 2) / 3),
                Some(body - 1),
            ]
        };
        if let Some((_,ids))=&self.compact {
            for (slot, idx) in sig.iter_mut().zip(sample_indices.iter()) {
                if let Some(i) = *idx {
                    *slot = ids[i];
                }
            }
        } else if let Some(first)=self.rows().first() {
            for (slot, idx) in sig.iter_mut().zip(sample_indices.iter()) {
                if let Some(i) = *idx {
                    *slot = first[i].0.page_id;
                }
            }
        }
        sig
    }
    fn aligned(&self,refs:&GlobalRequestRefs,scope:&Arc<RequestScope>,limit:usize)->Result<Option<crate::global_param::request_refs::GroupPrefix>> {
        if self.is_striped() {return Ok(None);}
        if let Some((templates,ids))=&self.compact {match ids {
            CompactPageIds::Unique(ids)=>refs.prepare_aligned_prefix_unique(scope,templates,ids,limit),
            #[cfg(test)]
            CompactPageIds::Ordered(ids)=>refs.prepare_aligned_prefix_compact(scope,templates,ids,limit)}}
        else {refs.prepare_aligned_prefix_len(scope,self.rows(),limit)}
    }
    fn pages(&self,count:usize)->Vec<PageIdentity> {
        if let Some((templates,ids))=&self.compact {
            let limit = count.min(ids.len());
            templates.iter().enumerate().flat_map(|(idx,(template,_))| {
                let stripe = self.stripe_for(idx);
                ids.iter().take(limit).enumerate().filter(move |&(col, _)| stripe.owns(col))
                    .map(move |(_, id)|{let mut page=template.clone();page.page_id=*id;page})
            }).collect()
        } else {self.rows().iter().flat_map(|group|group.iter().take(count).map(|(page,_)|page.clone())).collect()}
    }
    // A compact matrix is a Cartesian product of immutable identity templates
    // and the selected leading IDs. Notice identity excludes the replica key.
    // Sort each axis once to reproduce the original BTreeSet order exactly.
    pub(in crate::global_param::transfers) fn preload_pages(&self,count:usize)->Vec<PageIdentity> {
        if count==0 {return Vec::new();}
        if let Some((templates,ids))=&self.compact {
            let mut identities=templates.iter().map(|(template,_)| {
                let mut page=template.clone();page.page_id=0;page
            }).collect::<Vec<_>>();
            identities.sort_unstable();identities.dedup();
            let mut selected=ids.iter().take(count).copied().collect::<Vec<_>>();
            selected.sort_unstable();selected.dedup();
            identities.iter().flat_map(|template|selected.iter().map(move |id| {
                let mut page=template.clone();page.page_id=*id;page
            })).collect()
        } else {self.pages(count).into_iter().collect::<std::collections::BTreeSet<_>>().into_iter().collect()}
    }
    /// Exact post-filter `(page_count, sum_page_bytes)` for compact prefix
    /// groups without materializing the full `templates x ids` Cartesian product.
    pub(in crate::global_param::transfers) fn compact_preload_budget(
        &self,
        count: usize,
        revision: &str,
        parameters: &[String],
        page_bytes: fn(&PageIdentity) -> usize,
    ) -> Option<(usize, usize)> {
        let (templates, ids) = self.compact.as_ref()?;
        if count == 0 {
            return Some((0, 0));
        }
        let mut identities = templates
            .iter()
            .filter(|(template, _)| {
                template.revision.as_ref() == revision
                    && parameters.iter().any(|name| name.as_str() == template.parameter.as_ref())
            })
            .map(|(template, _)| {
                let mut page = template.clone();
                page.page_id = 0;
                page
            })
            .collect::<Vec<_>>();
        if identities.is_empty() {
            return Some((0, 0));
        }
        identities.sort_unstable();
        identities.dedup();
        let mut selected = ids.iter().take(count).copied().collect::<Vec<_>>();
        selected.sort_unstable();
        selected.dedup();
        let unique_ids = selected.len();
        let per_id_bytes: usize = identities.iter().map(page_bytes).fold(0usize, usize::saturating_add);
        Some((
            identities.len().saturating_mul(unique_ids),
            per_id_bytes.saturating_mul(unique_ids),
        ))
    }
    /// Compute `(templates_hash, sorted_deduped_page_ids)` for the subset of
    /// compact prefix pages matching `(revision, parameters)` so `Mailbox::push`
    /// can skip duplicate or already-covered `CompactPrefix` notices across
    /// distinct request owners in the same session without materializing full
    /// `PageIdentity` clones.
    pub(in crate::global_param::transfers) fn compact_preload_dedup_key(
        &self,
        count: usize,
        revision: &str,
        parameters: &[String],
    ) -> Option<([u8; 32], Vec<u64>)> {
        let (templates, ids) = self.compact.as_ref()?;
        if count == 0 {
            return None;
        }
        let mut identities = templates
            .iter()
            .filter(|(template, _)| {
                template.revision.as_ref() == revision
                    && parameters.iter().any(|name| name.as_str() == template.parameter.as_ref())
            })
            .map(|(template, _)| {
                let mut page = template.clone();
                page.page_id = 0;
                page
            })
            .collect::<Vec<_>>();
        if identities.is_empty() {
            return None;
        }
        identities.sort_unstable();
        identities.dedup();
        let mut hasher = blake3::Hasher::new();
        for page in &identities {
            hasher.update(&(page.parameter.len() as u32).to_le_bytes());
            hasher.update(page.parameter.as_bytes());
            hasher.update(&(page.revision.len() as u32).to_le_bytes());
            hasher.update(page.revision.as_bytes());
            hasher.update(&(page.schema.len() as u32).to_le_bytes());
            hasher.update(page.schema.as_bytes());
            hasher.update(&(page.component.len() as u32).to_le_bytes());
            hasher.update(page.component.as_bytes());
        }
        let mut selected = ids.iter().take(count).copied().collect::<Vec<_>>();
        selected.sort_unstable();
        selected.dedup();
        Some((*hasher.finalize().as_bytes(), selected))
    }
    fn demand_ready(&self,shared:&Shared,scope:&RequestScope)->Result<bool> {
        if let Some((templates,ids))=&self.compact {
            preload::demand_ready(shared,scope,templates.iter().enumerate().flat_map(|(idx,(template,key))| {
                let stripe = self.stripe_for(idx);
                ids.iter().enumerate().filter(move |&(col,_)| stripe.owns(col))
                    .map(move |(_,id)|{let mut page=template.clone();page.page_id=*id;(page,key)})
            }))
        } else {preload::demand_ready(shared,scope,self.rows().iter().flatten().map(|(page,key)|(page,key)))}
    }
}
struct PrefixPlan {groups:PrefixGroups}
impl Serialize for PrefixPlan {
    fn serialize<S:serde::Serializer>(&self,serializer:S)->std::result::Result<S::Ok,S::Error> {
        use serde::ser::SerializeSeq;
        let mut rows=serializer.serialize_seq(Some(self.groups.width()))?;
        if let Some((templates,ids))=&self.groups.compact {
            for (idx,(page,key)) in templates.iter().enumerate() {
                let stripe = self.groups.stripe_for(idx);
                if stripe.is_full() {
                    rows.serialize_element(&(Some((&page.parameter,&page.revision,&page.schema,&page.component,key)),&ids[..]))?;
                } else {
                    let owned = stripe.filter_pages(&ids[..]);
                    rows.serialize_element(&(Some((&page.parameter,&page.revision,&page.schema,&page.component,key)),owned))?;
                }
            }
        } else {
            for group in self.groups.rows() {rows.serialize_element(&(group.first().map(|(page,key)|(&page.parameter,&page.revision,&page.schema,&page.component,key)),
                group.iter().map(|(page,_)|page.page_id).collect::<Vec<_>>()))?;}
        }
        rows.end()
    }
}
struct MatchState {
    initialized:bool,count:usize,matched_columns:Option<Vec<usize>>,grouped:Option<crate::global_param::request_refs::GroupPrefix>,local:HashMap<PageRef,Arc<ReplicaLease>>,pages:Vec<SequencePageTarget>,
    queried_macro_boundaries:Vec<PageIdentity>,
    readers:Vec<RedisReadLease>,io_started:Option<Instant>,prepared:Option<PreparedMaterialization>,
    rediscover_attempts:u8,
    /// Remote `(provider, epoch, id)` replicas that already failed with
    /// `NotFound`/`Stale`/`Transfer` on an earlier attempt of this prefix job.
    /// Excluded on subsequent rediscover attempts whenever alternate sources
    /// exist, avoiding repeated selection of a stale/evicted remote copy.
    excluded_sources:HashSet<(String,String,Arc<str>),ahash::RandomState>,
    /// Exact non-dynamic `(provider, epoch, id, generation, slot)` remote
    /// descriptors that already failed with `NotFound`/`Stale` on an earlier
    /// attempt, so rediscovery never loops blindly on an evicted directory row.
    excluded_exact:HashSet<(String,String,Arc<str>,String,String),ahash::RandomState>,
    /// Last remote rediscoverable error observed by this prefix job so
    /// `require_complete_request` fails closed instead of silently degrading
    /// to a shorter local prefix when rediscovery finds no surviving replica.
    last_rediscover_error:Option<DataFlowError>,
    /// True when a prior `CapacityUnavailable` parked this job after releasing
    /// local pins and Redis reader leases while preserving `pages` and `count`
    /// (avoids repeating Redis discovery and `select_reshard_sources` on wakeup).
    capacity_parked:bool}
pub(super) struct PrefixWork {
    groups:Arc<PrefixGroups>,scope:Arc<RequestScope>,refs:Arc<GlobalRequestRefs>,metadata:Arc<RedisMetadata>,
    materializer:Option<Arc<dyn SequenceMaterializer>>,state:omni_native_runtime::io::AsyncMutex<MatchState>,
    pub events:std::sync::OnceLock<Arc<native_fence::NativeFence>>,
    pub admitted_bytes:std::sync::atomic::AtomicUsize,retry:Mutex<(Option<Instant>,u32)>,
    blocked_needs:Mutex<HashMap<crate::memory::Location,(usize,Option<CapacityTicket>)>>,
    in_flight:std::sync::atomic::AtomicBool,
    pool_capacity:usize,
    prefix_signature:[u64;4],
    /// Optional `(page_size, tail_valid_tokens)` when the final logical page of
    /// `groups` is a partial page (`0 < tail_valid_tokens < page_size`). Used to
    /// compute exact `valid_bytes` for token-major prefix-contiguous layouts so
    /// remote RDMA/local materialization transfers zero redundant tail bytes.
    tail_partial_tokens:Option<(usize,usize)>,
    /// Request-scoped strict completeness requirement (e.g. PD Decode handoff
    /// with `required_available_rows > 0`). When true, remote transfer/discovery
    /// failures propagate after bounded retries instead of silently degrading
    /// to `local_prefix()`.
    require_complete_request:bool,
    /// Opportunistic early prefetch (e.g. inbound diamond arrival before
    /// activation): never parks on capacity or remote-busy waits, releasing
    /// partial pins/leases and aborting cleanly so active foreground work is
    /// never stalled or deadlocked.
    opportunistic_no_wait:bool,
    /// Bypass session-primary host filtering during remote directory discovery
    /// (used by checkpoint materialization whose immutable page identities were
    /// already lease-acquired from the checkpoint manifest and may reside on an
    /// upstream host after the downstream request activates session ownership).
    ignore_session_routing:bool,
    /// Largest contiguous prefix column count already pushed to session preload
    /// mailboxes immediately after discovery so commit-time notification does
    /// not re-push the same prefix.
    early_preload_notified_count:std::sync::atomic::AtomicUsize,
}
/// Short-lived admission proof of the original immutable source. It owns no IO
/// or resource pins and is discarded after the original batch lock commits.
pub(crate) struct PreparationPrefixValidation {
    owner:OwnerToken,request:u64,operation:u64,job:u64,pages:usize,
    declaration:Arc<PrefixGroups>}
impl PhysicalTransfers {
    pub(crate) fn prepare_prefix_source_validation(&self,owner:OwnerToken,request:u64,operation:u64,templates:&[PageRef],ids:&[u64])->Result<PreparationPrefixValidation> {
        self.prepare_prefix_source_validation_striped(owner,request,operation,templates,None,ids)
    }
    pub(crate) fn prepare_prefix_source_validation_striped(&self,owner:OwnerToken,request:u64,operation:u64,templates:&[PageRef],stripes:Option<&[crate::service::models::PageStripe]>,ids:&[u64])->Result<PreparationPrefixValidation> {
        let state=self.shared.state.lock();
        let pages=self.validate_preparation_prefix_striped_locked(&state,owner,request,operation,templates,stripes,ids)?;
        let job=requests::operation_job(&state,owner,request,operation)?;
        Ok(PreparationPrefixValidation {owner,request,operation,job,pages,declaration:state.jobs[&job].prefix_declaration.as_ref().unwrap().clone()})
    }
    /// Recheck the original authority at the atomic admission lock. Descriptor
    /// pointer identity proves the previously compared full matrix unchanged.
    pub(super) fn validate_prefix_source_admission_locked(&self,state:&State,owner:OwnerToken,request:u64,proof:&PreparationPrefixValidation)->Result<()> {
        self.check_owner(state,owner)?;
        if proof.owner!=owner || proof.request!=request {return Err(DataFlowError::Invalid("prefix admission request authority".into()));}
        let id=requests::operation_job(state,owner,request,proof.operation)?;
        if id!=proof.job {return Err(DataFlowError::Stale("prefix source job changed".into()));}
        let job=&state.jobs[&id];
        if job.cancelled() {return Err(DataFlowError::Cancelled);}
        if !job.binding.is_some_and(|binding|binding.owner==owner.id && binding.request==request)
            || !job.prefix_declaration.as_ref().is_some_and(|declaration|Arc::ptr_eq(declaration,&proof.declaration)) {
            return Err(DataFlowError::Stale("prefix source authority changed".into()));
        }
        match job.status() {
            TransferStatus::PrefixMatched {pages,cancel_requested:false} if pages==proof.pages=>Ok(()),
            _=>Err(DataFlowError::Busy("prefix source is not successfully matched at admission".into()))}
    }

    /// Reuse only a live original match receipt in this exact owner/request.
    /// Descriptors are immutable Job data, not another matching/pin registry.
    pub(crate) fn validate_preparation_prefix(&self,owner:OwnerToken,request:u64,operation:u64,templates:&[PageRef],ids:&[u64])->Result<usize> {
        let state=self.shared.state.lock();
        self.validate_preparation_prefix_striped_locked(&state,owner,request,operation,templates,None,ids)
    }
    pub(super) fn validate_preparation_prefix_locked(&self,state:&State,owner:OwnerToken,request:u64,operation:u64,templates:&[PageRef],ids:&[u64])->Result<usize> {
        self.validate_preparation_prefix_striped_locked(state,owner,request,operation,templates,None,ids)
    }
    pub(super) fn validate_preparation_prefix_striped_locked(&self,state:&State,owner:OwnerToken,request:u64,operation:u64,templates:&[PageRef],stripes:Option<&[crate::service::models::PageStripe]>,ids:&[u64])->Result<usize> {
        self.check_owner(state,owner)?;
        let id=requests::operation_job(state,owner,request,operation)?;
        let job=&state.jobs[&id];
        if !job.binding.is_some_and(|binding|binding.owner==owner.id && binding.request==request) {
            return Err(DataFlowError::Invalid("prefix source request ownership".into()));
        }
        if job.cancelled() {return Err(DataFlowError::Cancelled);}
        if !job.prefix_declaration.as_ref().is_some_and(|groups|groups.matches_declaration_striped(templates,stripes,ids)) {
            return Err(DataFlowError::Invalid("prefix source declaration changed".into()));
        }
        match job.status() {
            TransferStatus::PrefixMatched {pages,cancel_requested:false}=>Ok(pages),
            _=>Err(DataFlowError::Busy("prefix source is not successfully matched".into()))}
    }

    /// Bind a standalone Rust client's reference inventory to the scheduler's
    /// original owner lifetime. The daemon uses its aggregate owner guard.
    pub fn bind_global_references(&self,owner:OwnerToken,refs:Arc<GlobalRequestRefs>)->Result<()> {
        if !refs.uses_store(&self.shared.store) {return Err(DataFlowError::Invalid("global reference store".into()));}
        struct Guard(Arc<GlobalRequestRefs>,OwnerToken);
        impl OwnerResources for Guard {fn release_request(&self,request:u64)->Result<()> {self.0.release_request(self.1,request)}}
        impl Drop for Guard {fn drop(&mut self) {let _=self.0.close_owner(self.1);}}
        self.bind_owner_resources(owner,|closed| {refs.bind_owner(owner,closed)?;Ok(Arc::new(Guard(refs,owner)))})
    }
    pub fn submit_prefix_match(&self,owner:OwnerToken,request:u64,operation:u64,groups:Vec<Vec<PageRef>>,
        refs:Arc<GlobalRequestRefs>,metadata:Arc<RedisMetadata>,materializer:Option<Arc<dyn SequenceMaterializer>>)->Result<Vec<OperationReport>> {
        if !refs.uses_store(&self.shared.store) || groups.is_empty() || groups.len()>crate::types::MAX_MODEL_COMPONENTS {return Err(DataFlowError::Invalid("prefix store/component coverage".into()));}
        let count=groups[0].len();
        let mut components=HashSet::new();
        if groups.len().checked_mul(count).is_none_or(|n|n>1_048_576) {return Err(DataFlowError::Invalid("prefix descriptor bound".into()));}
        for group in &groups {
            if group.len()!=count {return Err(DataFlowError::Invalid("prefix component lengths differ".into()));}
            if let Some((page,key))=group.first() {
                let base=&groups[0][0].0;
                if (&page.parameter,&page.revision,&page.schema)!=(&base.parameter,&base.revision,&base.schema)
                    || !components.insert((&page.component,key)) {return Err(DataFlowError::Invalid("prefix resource or component coverage".into()));}
                let mut ids=HashSet::new();
                if group.iter().any(|(page,_)|!ids.insert(page.page_id)) {return Err(DataFlowError::Invalid("duplicate prefix page identity".into()));}
            }
            for (page,key) in group {page.validate()?;key.validate()?;
                let (first,target)=&group[0];
                if (&page.parameter,&page.revision,&page.schema,&page.component,key)!=(&first.parameter,&first.revision,&first.schema,&first.component,target) {
                    return Err(DataFlowError::Invalid("prefix component identity differs within group".into()));
                }
            }
        }
        self.submit_prefix_plan(owner,request,operation,PrefixGroups::expanded(groups),None,false,refs,metadata,materializer)
    }
    /// Uniform page IDs are explicit in the public prefix RPC. Preserve that
    /// representation until a nonaligned/remote fallback actually needs rows.
    pub fn submit_prefix_match_compact(&self,owner:OwnerToken,request:u64,operation:u64,templates:Vec<PageRef>,ids:Vec<u64>,
        refs:Arc<GlobalRequestRefs>,metadata:Arc<RedisMetadata>,materializer:Option<Arc<dyn SequenceMaterializer>>)->Result<Vec<OperationReport>> {
        self.submit_prefix_match_compact_bounded(owner,request,operation,templates,ids,None,refs,metadata,materializer)
    }
    pub fn submit_prefix_match_compact_bounded(&self,owner:OwnerToken,request:u64,operation:u64,templates:Vec<PageRef>,ids:Vec<u64>,
        tail_partial_tokens:Option<(usize,usize)>,
        refs:Arc<GlobalRequestRefs>,metadata:Arc<RedisMetadata>,materializer:Option<Arc<dyn SequenceMaterializer>>)->Result<Vec<OperationReport>> {
        self.submit_prefix_match_compact_striped(owner,request,operation,templates,None,ids,tail_partial_tokens,false,refs,metadata,materializer)
    }
    pub fn submit_prefix_match_compact_striped(&self,owner:OwnerToken,request:u64,operation:u64,templates:Vec<PageRef>,
        stripes:Option<Vec<crate::service::models::PageStripe>>,ids:Vec<u64>,
        tail_partial_tokens:Option<(usize,usize)>,
        require_complete:bool,
        refs:Arc<GlobalRequestRefs>,metadata:Arc<RedisMetadata>,materializer:Option<Arc<dyn SequenceMaterializer>>)->Result<Vec<OperationReport>> {
        self.submit_prefix_match_compact_striped_with_policy(
            owner,request,operation,templates,stripes,ids,tail_partial_tokens,require_complete,false,refs,metadata,materializer
        )
    }
    pub fn submit_prefix_match_compact_striped_with_policy(&self,owner:OwnerToken,request:u64,operation:u64,templates:Vec<PageRef>,
        stripes:Option<Vec<crate::service::models::PageStripe>>,ids:Vec<u64>,
        tail_partial_tokens:Option<(usize,usize)>,
        require_complete:bool,
        opportunistic_no_wait:bool,
        refs:Arc<GlobalRequestRefs>,metadata:Arc<RedisMetadata>,materializer:Option<Arc<dyn SequenceMaterializer>>)->Result<Vec<OperationReport>> {
        if !refs.uses_store(&self.shared.store) {return Err(DataFlowError::Invalid("prefix store".into()));}
        let groups=Self::compact_prefix_groups(templates,stripes,ids)?;
        self.submit_prefix_plan_with_policy(owner,request,operation,groups,tail_partial_tokens,require_complete,opportunistic_no_wait,refs,metadata,materializer)
    }
    pub(in crate::global_param::transfers) fn compact_prefix_groups(templates:Vec<PageRef>,stripes:Option<Vec<crate::service::models::PageStripe>>,ids:Vec<u64>)->Result<PrefixGroups> {
        if templates.is_empty() || templates.len()>crate::types::MAX_MODEL_COMPONENTS
            || ids.is_empty() || templates.len().checked_mul(ids.len()).is_none_or(|n|n>1_048_576) {
            return Err(DataFlowError::Invalid("prefix store/component coverage or descriptor bound".into()));
        }
        if let Some(ref s) = stripes {
            if s.len() != templates.len() {return Err(DataFlowError::Invalid("prefix page_stripe length mismatch".into()));}
            for st in s {st.validate()?;}
        }
        let mut components=HashSet::new();let base=&templates[0].0;
        for (page,key) in &templates {
            page.validate()?;key.validate()?;
            if (&page.parameter,&page.revision,&page.schema)!=(&base.parameter,&base.revision,&base.schema)
                || !components.insert((&page.component,key)) {return Err(DataFlowError::Invalid("prefix resource or component coverage".into()));}
        }
        let ids=UniquePageIds::checked(ids)?;
        Ok(PrefixGroups::compact_unique(templates,stripes,ids))
    }
    pub(super) fn prepare_compact_prefix_work(&self,scope:Arc<RequestScope>,templates:Vec<PageRef>,ids:Vec<u64>,refs:Arc<GlobalRequestRefs>,metadata:Arc<RedisMetadata>,materializer:Option<Arc<dyn SequenceMaterializer>>)->Result<Pending> {
        self.prepare_compact_prefix_work_with_routing(scope,templates,None,ids,None,false,false,refs,metadata,materializer)
    }
    pub(super) fn prepare_checkpoint_prefix_work(&self,scope:Arc<RequestScope>,templates:Vec<PageRef>,ids:Vec<u64>,refs:Arc<GlobalRequestRefs>,metadata:Arc<RedisMetadata>,materializer:Option<Arc<dyn SequenceMaterializer>>)->Result<Pending> {
        self.prepare_compact_prefix_work_with_routing(scope,templates,None,ids,None,true,true,refs,metadata,materializer)
    }
    pub(super) fn prepare_compact_prefix_work_bounded(&self,scope:Arc<RequestScope>,templates:Vec<PageRef>,ids:Vec<u64>,tail_partial_tokens:Option<(usize,usize)>,refs:Arc<GlobalRequestRefs>,metadata:Arc<RedisMetadata>,materializer:Option<Arc<dyn SequenceMaterializer>>)->Result<Pending> {
        self.prepare_compact_prefix_work_with_routing(scope,templates,None,ids,tail_partial_tokens,false,false,refs,metadata,materializer)
    }
    pub(super) fn prepare_compact_prefix_work_striped(&self,scope:Arc<RequestScope>,templates:Vec<PageRef>,stripes:Option<Vec<crate::service::models::PageStripe>>,ids:Vec<u64>,tail_partial_tokens:Option<(usize,usize)>,require_complete:bool,refs:Arc<GlobalRequestRefs>,metadata:Arc<RedisMetadata>,materializer:Option<Arc<dyn SequenceMaterializer>>)->Result<Pending> {
        self.prepare_compact_prefix_work_with_routing(scope,templates,stripes,ids,tail_partial_tokens,require_complete,false,refs,metadata,materializer)
    }
    fn prepare_compact_prefix_work_with_routing(&self,scope:Arc<RequestScope>,templates:Vec<PageRef>,stripes:Option<Vec<crate::service::models::PageStripe>>,ids:Vec<u64>,tail_partial_tokens:Option<(usize,usize)>,require_complete:bool,ignore_session_routing:bool,refs:Arc<GlobalRequestRefs>,metadata:Arc<RedisMetadata>,materializer:Option<Arc<dyn SequenceMaterializer>>)->Result<Pending> {
        if !refs.uses_store(&self.shared.store) {return Err(DataFlowError::Invalid("prefix store".into()));}
        let groups=Self::compact_prefix_groups(templates,stripes,ids)?;
        Ok(self.prepare_prefix_work(scope,groups,tail_partial_tokens,require_complete,ignore_session_routing,refs,metadata,materializer))
    }
    fn prepare_prefix_work(&self,scope:Arc<RequestScope>,groups:PrefixGroups,tail_partial_tokens:Option<(usize,usize)>,require_complete_request:bool,ignore_session_routing:bool,refs:Arc<GlobalRequestRefs>,metadata:Arc<RedisMetadata>,materializer:Option<Arc<dyn SequenceMaterializer>>)->Pending {
        self.prepare_prefix_work_with_policy(scope,groups,tail_partial_tokens,require_complete_request,false,ignore_session_routing,refs,metadata,materializer)
    }
    fn prepare_prefix_work_with_policy(&self,scope:Arc<RequestScope>,groups:PrefixGroups,tail_partial_tokens:Option<(usize,usize)>,require_complete_request:bool,opportunistic_no_wait:bool,ignore_session_routing:bool,refs:Arc<GlobalRequestRefs>,metadata:Arc<RedisMetadata>,materializer:Option<Arc<dyn SequenceMaterializer>>)->Pending {
        let pool_capacity=if let Some((templates,_))=&groups.compact {
            templates.iter().filter_map(|(_,key)|self.shared.store.pool_usage(&key.location).ok().map(|u|u.capacity)).min().unwrap_or(usize::MAX)
        } else {
            groups.rows().iter().filter_map(|g|g.first().and_then(|(_,key)|self.shared.store.pool_usage(&key.location).ok().map(|u|u.capacity))).min().unwrap_or(usize::MAX)
        };
        let prefix_signature=groups.leading_page_signature();
        let tail_partial_tokens = tail_partial_tokens.filter(|&(page_size, valid)| page_size > 0 && valid > 0 && valid < page_size);
        Pending {plan:WorkPlan::Prefix(PrefixWork {groups:Arc::new(groups),scope,refs,metadata,materializer,
            state:omni_native_runtime::io::AsyncMutex::new(MatchState {initialized:false,count:0,matched_columns:None,grouped:None,local:HashMap::new(),pages:vec![],queried_macro_boundaries:vec![],readers:vec![],io_started:None,prepared:None,rediscover_attempts:0,excluded_sources:HashSet::with_hasher(ahash::RandomState::new()),excluded_exact:HashSet::with_hasher(ahash::RandomState::new()),last_rediscover_error:None,capacity_parked:false}),
            events:std::sync::OnceLock::new(),admitted_bytes:std::sync::atomic::AtomicUsize::new(0),retry:Mutex::new((None,0)),
            blocked_needs:Mutex::new(HashMap::new()),
            in_flight:std::sync::atomic::AtomicBool::new(false),pool_capacity,prefix_signature,tail_partial_tokens,require_complete_request,opportunistic_no_wait,ignore_session_routing,
            early_preload_notified_count:std::sync::atomic::AtomicUsize::new(0)}),
            bytes:0,waiting_for:None,after:vec![],frontier:vec![]}
    }
    fn submit_prefix_plan(&self,owner:OwnerToken,request:u64,operation:u64,groups:PrefixGroups,tail_partial_tokens:Option<(usize,usize)>,require_complete:bool,
        refs:Arc<GlobalRequestRefs>,metadata:Arc<RedisMetadata>,materializer:Option<Arc<dyn SequenceMaterializer>>)->Result<Vec<OperationReport>> {
        self.submit_prefix_plan_with_policy(owner,request,operation,groups,tail_partial_tokens,require_complete,false,refs,metadata,materializer)
    }
    fn submit_prefix_plan_with_policy(&self,owner:OwnerToken,request:u64,operation:u64,groups:PrefixGroups,tail_partial_tokens:Option<(usize,usize)>,require_complete:bool,
        opportunistic_no_wait:bool,
        refs:Arc<GlobalRequestRefs>,metadata:Arc<RedisMetadata>,materializer:Option<Arc<dyn SequenceMaterializer>>)->Result<Vec<OperationReport>> {
        let timer=HistoryTimer::sync(request,operation,"mm.prefix.submit_plan");
        let result=self.submit_request_work(owner,request,"prefix_match",vec![(operation,PrefixPlan {groups})],|mut plans| {
            let scope=self.request_scopes(&[(owner,request)])?.remove(0);let plan=plans.pop().unwrap().1;
            Ok(vec![self.prepare_prefix_work_with_policy(scope,plan.groups,tail_partial_tokens,require_complete,opportunistic_no_wait,false,refs,metadata,materializer)])
        });
        timer.finish(result.is_ok());result
    }
}
impl PrefixWork {
    fn is_require_complete(&self) -> bool {
        self.require_complete_request
            || (!self.metadata.is_local() && self.groups.count() > 0 && self.metadata.match_policy(self.groups.parameter()).require_complete)
    }
    fn optional_failure(&self, parameter: &str, error: &DataFlowError) -> bool {
        !self.require_complete_request && self.metadata.optional_match_failure(parameter, error)
    }
    pub(super) fn declaration(&self)->Arc<PrefixGroups> {self.groups.clone()}
    pub(super) fn early_preload_notified_count(&self) -> usize {
        self.early_preload_notified_count.load(Ordering::Acquire)
    }
    fn notify_early_preload(&self, shared: &Shared, id: u64, count: usize) {
        if count == 0 || count <= self.early_preload_notified_count.load(Ordering::Acquire) {
            return;
        }
        let mailboxes = {
            let state = shared.state.lock();
            match state.jobs.get(&id) {
                Some(job) if !job.cancelled() && job.publication_batch.is_none() => job
                    .binding
                    .map(|binding| requests::preload_mailboxes(&state, binding))
                    .unwrap_or_default(),
                _ => Vec::new(),
            }
        };
        if mailboxes.is_empty() {
            return;
        }
        let notice = preload_source::Notice::CompactPrefix(self.declaration(), count);
        for mailbox in mailboxes.iter().filter(|mailbox| mailbox.is_downstream()) {
            mailbox.push(notice.clone());
        }
        for mailbox in mailboxes.iter().filter(|mailbox| !mailbox.is_downstream()) {
            mailbox.push(notice.clone());
        }
        self.early_preload_notified_count.fetch_max(count, Ordering::AcqRel);
        shared.events.notify();
    }
    pub(super) fn is_unstarted(&self)->bool {
        !self.in_flight.load(Ordering::Acquire) && self.events.get().is_none()
    }
    pub(super) fn target_page_count(&self)->usize {self.groups.count()}
    pub(super) fn target_pool_capacity(&self)->usize {self.pool_capacity}
    pub(super) fn prefix_signature(&self)->[u64;4] {self.prefix_signature}
    pub(super) fn scope(&self)->&Arc<RequestScope> {&self.scope}
    pub fn preload_pages(&self,count:usize)->Vec<PageIdentity> {
        self.groups.preload_pages(count)
    }
    pub fn target_locations(&self)->Vec<crate::memory::Location> {
        if let Some((templates,_))=&self.groups.compact {templates.iter().map(|(_,key)|key.location.clone()).collect::<std::collections::BTreeSet<_>>().into_iter().collect()}
        else {self.groups.rows().iter().filter_map(|group|group.first().map(|(_,key)|key.location.clone())).collect::<std::collections::BTreeSet<_>>().into_iter().collect()}
    }
    pub fn retry_at(&self)->Option<Instant> {self.retry.lock().0}
    pub(super) fn blocked_need(&self, location: &crate::memory::Location) -> Option<usize> {
        self.blocked_needs.lock().get(location).map(|(need, _)| *need)
    }
    pub(super) fn has_blocked_needs(&self) -> bool {
        !self.blocked_needs.lock().is_empty()
    }
    pub(super) fn has_sequence(&self) -> bool {
        self.events.get().is_some_and(|events| events.has_sequence())
    }
    /// When a prior capacity wait recorded exact per-pool slot requirements,
    /// avoid waking up to repeat Redis discovery and zero-spin reclaim until
    /// either all required pools reach `available >= need` or the bounded
    /// fallback retry timer expires.
    fn blocked_wait_tickets(&self, shared: &Shared) -> Option<Vec<CapacityTicket>> {
        if self.has_sequence() {
            return None;
        }
        if self.in_flight.load(Ordering::Acquire) {
            return None;
        }
        let retry_due = self.retry.lock().0.is_some_and(|at| Instant::now() >= at);
        if retry_due {
            return None;
        }
        let blocked = self.blocked_needs.lock();
        if blocked.is_empty() {
            return None;
        }
        // If any blocked pool observed a reclaimability event (e.g., reader pin
        // or session protection released) since the last failed reclaim attempt,
        // wake up so `reclaim_capacity` can evict newly idle pages even while
        // `available` is still below `need`.
        let any_reclaim_progress = blocked.values().any(|(_, reclaim_ticket)| {
            reclaim_ticket.as_ref().is_some_and(|ticket| !ticket.unchanged())
        });
        if any_reclaim_progress {
            return None;
        }
        let still_short = blocked.iter().any(|(loc, (need, _))| {
            shared.store.pool_usage(loc).is_ok_and(|u| u.available < *need)
        });
        if !still_short {
            return None;
        }
        let tickets: Vec<CapacityTicket> = blocked
            .keys()
            .flat_map(|loc| [shared.events.ticket(loc), shared.events.reclaim_ticket(loc)])
            .flatten()
            .collect();
        (!tickets.is_empty()).then_some(tickets)
    }
    pub(crate) fn clear_preload_retry(&self)->bool {
        let mut retry=self.retry.lock();
        retry.1==0 && retry.0.take().is_some()
    }
    pub fn capacity_tickets(&self,events:&CapacityEvents)->Option<Vec<CapacityTicket>> {
        // The installed IO owns whole-group targets across all waves. Its
        // stable native fence controls continuation (including bounded retry),
        // so rescanning every page for arena tickets on each wave is redundant.
        if self.events.get().is_some() || self.state.try_lock().ok()?.prepared.is_some() {return None;}
        self.materializer.as_ref()?.capacity_tickets(events,&self.state.try_lock().ok()?.pages)
    }
    fn effective_match_policy(&self, shared: &Shared) -> crate::global_param::policy::MatchPolicy {
        if self.groups.count() == 0 {
            return crate::global_param::policy::MatchPolicy::default();
        }
        let meta_policy = self.metadata.match_policy(self.groups.parameter());
        let store_policy = shared.store.match_policy_for(self.groups.parameter());
        if self.metadata.is_local()
            || (!meta_policy.prefix_cost.enabled
                && meta_policy.continuity == crate::global_param::tier_cost::MatchContinuity::ContiguousPrefix
                && meta_policy.placement == crate::global_param::tier_cost::ResidencyPlacement::PromoteToTarget)
        {
            let mut merged = store_policy;
            merged.require_complete |= meta_policy.require_complete;
            merged.remote_min_blocks = merged.remote_min_blocks.max(meta_policy.remote_min_blocks);
            merged
        } else {
            meta_policy
        }
    }
    fn register_prefix_topology_if_contiguous(&self, shared: &Shared, sparse_mode: bool) {
        if sparse_mode || self.groups.width() == 0 || self.groups.count() == 0 {
            return;
        }
        if let Some(sample) = self.groups.first_template_page() {
            let ns = crate::global_param::replicas::prefix_topology::PrefixNamespace::new(
                sample.parameter,
                sample.revision,
                sample.schema,
            );
            let seq_ids: Vec<u64> = (0..self.groups.count())
                .map(|col| self.groups.page_id_at(col))
                .collect();
            shared.store.prefix_topology().register_sequence(&ns, &seq_ids);
        }
    }
    fn record_matched_hit(&self, shared: &Shared, hit_ids: &[u64]) {
        if hit_ids.is_empty() || self.groups.width() == 0 {
            return;
        }
        if let Some(sample) = self.groups.first_template_page() {
            let ns = crate::global_param::replicas::prefix_topology::PrefixNamespace::new(
                sample.parameter,
                sample.revision,
                sample.schema,
            );
            let mut touched_anchors: HashSet<crate::memory::Location> = HashSet::new();
            for target in self.groups.all_template_targets() {
                let anchor = shared.store.anchor_location_for(&target.location);
                if touched_anchors.insert(anchor.clone()) {
                    shared.store.record_prefix_hit(&ns, &anchor, hit_ids);
                }
            }
        }
    }
    fn release_local_consumed_handoff(&self, shared: &Shared, local_count: usize) {
        if local_count == 0 {
            return;
        }
        let has_local_handoffs = shared.store.has_active_handoff_protections();
        let has_preloaded_remote = shared.store.has_preloaded_remote_handoffs();
        if !has_local_handoffs && !has_preloaded_remote {
            return;
        }
        let mut by_loc: HashMap<crate::memory::Location, Vec<PageIdentity>, ahash::RandomState> =
            HashMap::with_hasher(ahash::RandomState::new());
        let mut all_pages: Vec<PageIdentity> = Vec::new();
        for col in 0..local_count {
            for (page, target) in self.groups.column_items(col) {
                if has_preloaded_remote {
                    all_pages.push(page.clone());
                }
                if has_local_handoffs {
                    by_loc.entry(target.location).or_default().push(page);
                }
            }
        }
        for (loc, mut pages) in by_loc {
            pages.sort_unstable();
            pages.dedup();
            shared.store.note_handoff_pages_consumed_by_location(&pages, &loc);
        }
        if has_preloaded_remote && !all_pages.is_empty() {
            all_pages.sort_unstable();
            all_pages.dedup();
            let remote_provenance = shared.store.take_preloaded_remote_handoffs(&all_pages);
            if !remote_provenance.is_empty() {
                if let Some(peer_lookup) = shared.peer_page_lookup.get().cloned() {
                    // Group exact (component -> sorted page_ids), then invert by
                    // identical page_id sets so cross-component acks never
                    // produce false Cartesian over-acks.
                    let mut by_comp: BTreeMap<
                        (String, u64, String, String, String, String),
                        BTreeSet<u64>,
                    > = BTreeMap::new();
                    for (page, provider, epoch) in remote_provenance {
                        by_comp
                            .entry((
                                provider,
                                epoch,
                                page.parameter.to_string(),
                                page.revision.to_string(),
                                page.schema.to_string(),
                                page.component.to_string(),
                            ))
                            .or_default()
                            .insert(page.page_id);
                    }
                    let mut grouped: BTreeMap<
                        (String, u64, String, String, String, Vec<u64>),
                        Vec<String>,
                    > = BTreeMap::new();
                    for ((provider, epoch, param, rev, schema, comp), pids) in by_comp {
                        grouped
                            .entry((provider, epoch, param, rev, schema, pids.into_iter().collect()))
                            .or_default()
                            .push(comp);
                    }
                    static PRELOADED_ACK_SEMAPHORE: std::sync::OnceLock<Arc<tokio::sync::Semaphore>> =
                        std::sync::OnceLock::new();
                    let sem = PRELOADED_ACK_SEMAPHORE.get_or_init(|| {
                        Arc::new(tokio::sync::Semaphore::new(
                            crate::global_param::limits::HANDOFF_ACK_MAX_INFLIGHT,
                        ))
                    });
                    if let Ok(permit) = sem.clone().try_acquire_owned() {
                        let _ = omni_native_runtime::io::submit(async move {
                            let _permit = permit;
                            for ((provider, epoch, param, rev, schema, pids), comps) in grouped {
                                let max_pages = (262_144 / comps.len().max(1)).clamp(1, 4096);
                                for page_chunk in pids.chunks(max_pages) {
                                    let _ = peer_lookup
                                        .ack_handoff_exported(
                                            provider.clone(),
                                            epoch,
                                            param.clone(),
                                            rev.clone(),
                                            schema.clone(),
                                            comps.clone(),
                                            page_chunk.to_vec(),
                                        )
                                        .await;
                                }
                            }
                        });
                    }
                }
            }
        }
    }
    fn local_prefix(&self,shared:&Shared,state:&mut MatchState)->Result<()> {
        if let Some(events)=self.events.get() {events.retire_materialization()?;}
        state.prepared.take();self.admitted_bytes.store(0,Ordering::Release);state.pages.clear();state.queried_macro_boundaries.clear();state.local.clear();state.grouped=None;state.matched_columns=None;state.count=0;
        state.capacity_parked=false;
        let effective_policy = self.effective_match_policy(shared);
        let allow_in_place_host = effective_policy.placement
            == crate::global_param::tier_cost::ResidencyPlacement::InPlaceLocalHostOrDevice;
        let local_timer=HistoryTimer::sync(self.scope.request(),0,"mm.prefix.local");
        let aligned=if allow_in_place_host {
            Ok(None)
        } else {
            self.groups.aligned(&self.refs,&self.scope,self.groups.count())
        };
        local_timer.finish(aligned.is_ok());
        if let Some(grouped)=aligned? {
            state.count=grouped.len();state.grouped=Some(grouped);state.initialized=true;return Ok(());
        }
        let width=self.groups.width();let columns=(crate::global_param::limits::DEFAULT_WIRE_BATCH_ROWS/width).max(1);
        for first in (0..self.groups.count()).step_by(columns) {
            self.scope.check()?;
            let end=(first+columns).min(self.groups.count());
            if self.groups.is_striped() {
                let (wave_rows, col_lens) = self.groups.column_wave_with_lengths(first, end);
                let mut available = shared.store.acquire_available_or_in_place_batch(&wave_rows, allow_in_place_host)?;
                let mut offset = 0usize;
                for len in col_lens {
                    if available[offset..offset+len].iter().any(Option::is_none) {state.initialized=true;return Ok(());}
                    state.count += 1;
                    for i in offset..offset+len {
                        state.local.insert(wave_rows[i].clone(), Arc::new(available[i].take().unwrap()));
                    }
                    offset += len;
                }
            } else {
                let available = if allow_in_place_host {
                    let wave_rows: Vec<PageRef> = (first..end)
                        .flat_map(|i|self.groups.rows().iter().map(move |group|group[i].clone()))
                        .collect();
                    shared.store.acquire_available_or_in_place_batch(&wave_rows, true)?
                } else {
                    shared.store.acquire_available_batch((first..end)
                        .flat_map(|i|self.groups.rows().iter().map(move |group|&group[i])))?
                };
                let mut leases=available.into_iter();
                for column in first..end {
                    if leases.as_slice()[..width].iter().any(Option::is_none) {state.initialized=true;return Ok(());}
                    state.count+=1;
                    for (group,lease) in self.groups.rows().iter().zip(leases.by_ref().take(width)) {state.local.insert(group[column].clone(),Arc::new(lease.unwrap()));}
                }
            }
        }state.initialized=true;Ok(())
    }
    async fn wait_removing_settled(&self, shared: &Shared, missing: &[PageIdentity]) -> Result<bool> {
        if missing.is_empty() || !shared.store.has_removing_any(missing)? {
            return Ok(false);
        }
        loop {
            self.scope.check()?;
            let observed = shared.events.observe();
            if !shared.store.has_removing_any(missing)? {
                return Ok(true);
            }
            shared.events.wait_until_async(observed, Some(Instant::now() + crate::global_param::limits::MAINTENANCE_POLL_INTERVAL)).await;
        }
    }
    /// Reclaim headroom on near-full device pools and materialize a column's
    /// missing pages from external KV (e.g. 3FS), returning acquired local
    /// leases only if every requested page materialized and was acquired.
    async fn restore_external_kv_column(
        &self,
        shared: &Shared,
        missing: &[(PageIdentity, ReplicaKey, usize)],
    ) -> Result<Option<Vec<(PageRef, Arc<crate::global_param::replicas::ReplicaLease>)>>> {
        let mut reclaim_targets = Vec::new();
        let mut seen_pools = HashSet::new();
        for (_, target, _) in missing {
            if shared.store.is_primary_l1_location(&target.location)
                && seen_pools.insert(target.location.clone())
            {
                if let Ok(usage) = shared.store.pool_usage(&target.location) {
                    let reserve = (usage.capacity / 4).max(1);
                    if usage.available <= reserve + 1 {
                        let pages = crate::global_param::limits::EXTERNAL_KV_RECLAIM_PAGES;
                        reclaim_targets.push((target.clone(), pages, pages));
                    }
                }
            }
        }
        if !reclaim_targets.is_empty() {
            let protected: HashSet<_> = missing.iter().map(|(p, _, _)| p.logical_key()).collect();
            let _ = worker::reclaim_capacity(shared, &reclaim_targets, &protected, false).await;
        }
        let restored = match shared.store.materialize_from_external_kv(missing).await {
            Ok(true) => true,
            Ok(false) => false,
            Err(error) if self.optional_failure(self.groups.parameter(), &error) => false,
            Err(error) => return Err(error)};
        if !restored {
            return Ok(None);
        }
        let restored_rows: Vec<PageRef> = missing.iter().map(|(p, t, _)| (p.clone(), t.clone())).collect();
        let acquired = shared.store.acquire_available_batch(&restored_rows)?;
        let mut leases = Vec::with_capacity(restored_rows.len());
        for (row, lease) in restored_rows.into_iter().zip(acquired) {
            let Some(lease) = lease else {
                return Ok(None);
            };
            leases.push((row, Arc::new(lease)));
        }
        Ok(Some(leases))
    }
    async fn discover_relaxed(&self,shared:&Shared,state:&mut MatchState)->Result<()> {
        let trace=std::env::var("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS").is_ok_and(|v|v=="1");
        let started=Instant::now();let mut query_elapsed=Duration::ZERO;let mut queried_pages=0;
        // Synchronous phases only: no thread-CPU window crosses metadata IO.
        let mut phase_wall=[Duration::ZERO;4];let mut phase_cpu=[0u64;4];let mut wave_rows=0usize;
        let cpu=trace.then(crate::util::thread_cpu_ns);
        self.local_prefix(shared,state)?;
        if trace {eprintln!("[ttft.v2.prefix.local] request={} columns={} components={} matched={} total_ms={:.3} cpu_ms={:.3} expanded_rows={} template_rows={}",
            self.scope.request(),self.groups.count(),self.groups.width(),state.count,started.elapsed().as_secs_f64()*1000.0,
            (crate::util::thread_cpu_ns()-cpu.unwrap()) as f64/1e6,
            self.groups.expanded.get().map_or(0,|groups|groups.iter().map(Vec::len).sum::<usize>()),self.groups.compact.as_ref().map_or(0,|(templates,_)|templates.len()));}
        let local_count=state.count;
        let effective_policy = self.effective_match_policy(shared);
        let require_complete_eff = self.is_require_complete() || effective_policy.require_complete;
        let wave_explore_tier = shared
            .store
            .tier_cost_tracker()
            .claim_wave_explore_tier(&effective_policy.prefix_cost);
        let sparse_mode = effective_policy.continuity
            == crate::global_param::tier_cost::MatchContinuity::SelectiveSparse;
        let allow_in_place_host = effective_policy.placement
            == crate::global_param::tier_cost::ResidencyPlacement::InPlaceLocalHostOrDevice;
        self.register_prefix_topology_if_contiguous(shared, sparse_mode);
        self.release_local_consumed_handoff(shared, local_count);
        if local_count==self.groups.count() {
            if local_count > 0 {
                let hit_ids: Vec<u64> = (0..local_count).map(|col| self.groups.page_id_at(col)).collect();
                self.record_matched_hit(shared, &hit_ids);
            }
            return Ok(());
        }
        // When metadata is local and the complete aligned prefix already stopped
        // at `local_count`, check the boundary column directly before expanding
        // a full multi-column discovery wave for non-existent pages.
        // A reusable prefix ends at its first incomplete column. Discover in
        // bounded, complete-column waves rather than querying its unusable tail.
        // Keep source pins across waves. Demand matching must attempt discovered
        // sources; only speculative preload applies the remote-size threshold.
        let width=self.groups.width();
        // Keep the first probe wave bounded to avoid scanning an unusable tail
        // on local misses, then scale up across wider multi-layer prefixes so
        // 60-layer remote discovery does not pay 16+ serial Redis round trips.
        let base_columns=(crate::global_param::limits::DEFAULT_WIRE_BATCH_ROWS/width).max(1);
        let max_columns=((crate::global_param::limits::DEFAULT_WIRE_BATCH_ROWS * 16)/width).max(base_columns);
        let mut columns=if self.metadata.is_local() && state.grouped.is_some() {1} else {base_columns};
        let mut selected=Vec::new();let mut count=local_count;
        let mut matched_cols: Vec<usize> = if sparse_mode { (0..local_count).collect() } else { Vec::new() };
        let mut first=local_count;
        let resolved_page_tokens = self
            .tail_partial_tokens
            .map(|(ps, _)| ps)
            .or_else(|| {
                self.groups
                    .first_template_page()
                    .and_then(|page| shared.store.registered_component_page_tokens(&page))
                    .filter(|&ps| ps > 0)
            })
            .unwrap_or(effective_policy.prefix_cost.default_page_tokens)
            .max(1);
        let tail_valid_opt = self.tail_partial_tokens.map(|(_, valid)| valid);
        let mut column_transfers: Vec<Vec<(crate::global_param::tier_cost::SourceTier, u64)>> = Vec::new();
        let mut selected_col_lens: Vec<usize> = Vec::new();
        // When logical macro-page publication is enabled (`macro_pages > 1`),
        // Redis only stores complete macro-block boundary pages (`(m+1)*K - 1`).
        // Resolve all macro boundaries once up front (O(L / K) keys, e.g. <= 16
        // keys for 128K context!) and project each hit macro block's providers
        // onto its constituent fine pages with dynamic source-side slot lookup
        // (`generation == "0"`). Fine-page fallback still handles legacy/direct
        // publications seamlessly.
        let macro_pages = if self.groups.count() > 0 {
            self.groups
                .first_template_page()
                .map_or(1, |page| shared.store.effective_macro_pages_for(&page))
        } else {
            1
        };
        if macro_pages > 1 && self.groups.width() > 0 && self.groups.count() >= macro_pages {
            if let Some(sample_page) = self.groups.first_template_page() {
                let macro_ns = crate::global_param::replicas::macro_page::MacroNamespace::from_page(&sample_page);
                let complete_macros = self.groups.count() / macro_pages;
                for m in 0..complete_macros {
                    let start_col = m * macro_pages;
                    let end_col = start_col + macro_pages;
                    let full_fine_ids: Vec<u64> = (start_col..end_col)
                        .map(|col| self.groups.page_id_at(col))
                        .collect();
                    let macro_page_id = full_fine_ids[macro_pages - 1];
                    shared.store.macro_directory().register_full_block_template(
                        &macro_ns,
                        macro_page_id,
                        full_fine_ids,
                        m as u32,
                    );
                }
            }
        }
        let mut macro_projected_sources: HashMap<PageIdentity, Vec<crate::global_param::metadata::redis::PublishedReplica>> = HashMap::new();
        let parameter_name = self.groups.parameter();
        let allow_remote_macro_probe = effective_policy.prefix_cost.should_probe_remote_wave_with_runtime(
            parameter_name,
            shared.store.tier_cost_tracker(),
            local_count,
            self.groups.count(),
            resolved_page_tokens,
            tail_valid_opt,
            require_complete_eff,
        );
        if macro_pages > 1 && !self.metadata.is_local() && allow_remote_macro_probe && self.groups.count() >= macro_pages {
            let total_cols = self.groups.count();
            let complete_macros = total_cols / macro_pages;
            let mut boundary_queries: Vec<PageIdentity> = Vec::new();
            let mut boundary_block_index: Vec<(usize, usize)> = Vec::new();
            for m in 0..complete_macros {
                let boundary_col = (m + 1) * macro_pages - 1;
                if boundary_col < local_count {
                    continue;
                }
                let col_pages = self.groups.column_templates_unstriped(boundary_col);
                for (comp_idx, page) in col_pages.into_iter().enumerate() {
                    boundary_queries.push(page);
                    boundary_block_index.push((m, comp_idx));
                }
            }
            if !boundary_queries.is_empty() {
                state.queried_macro_boundaries = boundary_queries.clone();
                let macro_res = if self.ignore_session_routing {
                    self.metadata.query_ready_batch_authoritative(&boundary_queries).await
                } else {
                    self.metadata.query_request_ready_with_completeness(&self.scope, &boundary_queries, self.is_require_complete()).await
                };
                if let Ok(macro_rows) = macro_res {
                    // Group hits by `(macro_block_idx, component)` and project onto all
                    // fine pages `[m*K .. (m+1)*K)` using `generation="0", slot="0"` so
                    // the source MM resolves each fine page's exact local `(slot, gen)`.
                    let mut block_hits: HashMap<(usize, Arc<str>), Vec<crate::global_param::metadata::redis::PublishedReplica>> = HashMap::new();
                    for ((page, (m, _)), rows) in boundary_queries.into_iter().zip(boundary_block_index).zip(macro_rows) {
                        if !rows.is_empty() {
                            block_hits.entry((m, page.component)).or_default().extend(rows);
                        }
                    }
                    for m in 0..complete_macros {
                        let start_col = m * macro_pages;
                        let end_col = start_col + macro_pages;
                        for col in start_col..end_col {
                            if col < local_count { continue; }
                            for (fine_page, _) in self.groups.column_items(col) {
                                if let Some(boundary_replicas) = block_hits.get(&(m, fine_page.component.clone())) {
                                    let entry = macro_projected_sources.entry(fine_page).or_default();
                                    for rep in boundary_replicas {
                                        let mut dynamic = rep.clone();
                                        // Dynamic source-side fine-page resolution: caller
                                        // sends fine `PageIdentity` + `ReplicaKey`; source MM
                                        // looks up exact local `(slot, gen)` and pins it.
                                        dynamic.generation = "0".into();
                                        dynamic.slot = "0".into();
                                        if !entry.iter().any(|r| r.id == dynamic.id) {
                                            entry.push(dynamic);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        // Phase 6B: Local cold/peer-tier complete macro-block resolution.
        // For aligned, non-striped, non-in-place targets when `macro_pages > 1`,
        // resolve complete local Device_peer / Host L2 / SSD L3 macro blocks
        // once up front (`O(L/K)`) via `MacroDirectory::complete_scopes_for_block`
        // so each covered column acquires all `L` layers with 1 anchor lock + 1
        // `AlignedSlotGate` CAS instead of `L` per-layer locks, while still
        // merging `macro_projected_sources` for online `TierCostTracker` remote
        // competition (e.g. Remote GPU RDMA over Local SSD L3).
        let aligned_target_templates: Option<Vec<(PageIdentity, ReplicaKey)>> =
            if macro_pages > 1
                && !sparse_mode
                && !self.groups.is_striped()
                && !allow_in_place_host
                && self.groups.count() >= macro_pages
            {
                let raw_templates: Vec<(PageIdentity, ReplicaKey)> =
                    if let Some((templates, _)) = &self.groups.compact {
                        templates.clone()
                    } else {
                        self.groups.rows().iter().map(|group| group[0].clone()).collect()
                    };
                if !raw_templates.is_empty() {
                    let targets: std::collections::BTreeSet<crate::memory::Location> =
                        raw_templates.iter().map(|(_, k)| k.location.clone()).collect();
                    let members: std::collections::BTreeSet<crate::memory::Location> = shared
                        .store
                        .aligned_locations(&raw_templates[0].1.location)?
                        .into_iter()
                        .collect();
                    let ordinary_singleton = raw_templates.len() == 1 && members.is_empty();
                    let complete_local_stripes = shared
                        .store
                        .macro_directory()
                        .has_complete_local_stripes_for(&raw_templates[0].1);
                    if complete_local_stripes
                        && (ordinary_singleton || (targets == members && targets.len() == raw_templates.len()))
                    {
                        Some(
                            raw_templates
                                .into_iter()
                                .map(|(mut p, k)| {
                                    p.page_id = 0;
                                    (p, k)
                                })
                                .collect(),
                        )
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
        let mut cold_macro_plan: HashMap<usize, Vec<Vec<(PageIdentity, ReplicaKey)>>> = HashMap::new();
        if let Some(ref target_tpls) = aligned_target_templates {
            let macro_ns = crate::global_param::replicas::macro_page::MacroNamespace::from_page(&target_tpls[0].0);
            let target_anchor = shared.store.anchor_location_for(&target_tpls[0].1.location);
            let complete_macros = self.groups.count() / macro_pages;
            for m in 0..complete_macros {
                let start_col = m * macro_pages;
                let end_col = start_col + macro_pages;
                if end_col <= local_count {
                    continue;
                }
                let fine_ids: Vec<u64> = (start_col..end_col).map(|c| self.groups.page_id_at(c)).collect();
                let boundary_pid = fine_ids[macro_pages - 1];
                let scopes = shared.store.macro_directory().complete_scopes_for_block(
                    &macro_ns,
                    boundary_pid,
                    &fine_ids,
                    Some(&target_anchor),
                );
                if scopes.is_empty() {
                    continue;
                }
                let mut resolved_tiers = Vec::new();
                for scope in &scopes {
                    match shared.store.resolve_aligned_cold_templates(
                        target_tpls,
                        &scope.anchor_location,
                        boundary_pid,
                    )? {
                        crate::global_param::replicas::ColdTemplateResolution::Resolved(cold_tpls) => {
                            resolved_tiers.push(cold_tpls);
                        }
                        crate::global_param::replicas::ColdTemplateResolution::FasterLocalExists => {
                            if resolved_tiers.is_empty() {
                                break;
                            }
                        }
                        crate::global_param::replicas::ColdTemplateResolution::Incompatible => {
                            continue;
                        }
                    }
                }
                if !resolved_tiers.is_empty() {
                    cold_macro_plan.insert(m, resolved_tiers);
                }
            }
        }
        while first < self.groups.count() {
            self.scope.check()?;
            let end=(first+columns).min(self.groups.count());
            let phase=trace.then(||(Instant::now(),crate::util::thread_cpu_ns()));
            let (rows, col_lens)=self.groups.column_wave_with_lengths(first,end);
            if let Some((at,cpu))=phase {phase_wall[0]+=at.elapsed();phase_cpu[0]+=crate::util::thread_cpu_ns().saturating_sub(cpu);}
            if trace {wave_rows+=rows.len();}
            let phase=trace.then(||(Instant::now(),crate::util::thread_cpu_ns()));
            let mut local=HashMap::new();let mut candidates=DiscoveryRows::<Vec<&ReplicaKey>>::new();
            let wave_now = Instant::now();
            if let Some(ref target_tpls) = aligned_target_templates {
                let mut offset = 0usize;
                for (col_offset, &col_len) in col_lens.iter().enumerate() {
                    let col = first + col_offset;
                    let col_slice = &rows[offset..offset + col_len];
                    offset += col_len;
                    let pid = self.groups.page_id_at(col);
                    if let Some(leases) = shared.store.acquire_column_validated_no_hit(target_tpls, pid, wave_now)? {
                        for (row, lease) in col_slice.iter().zip(leases) {
                            local.insert(row.clone(), Arc::new(lease));
                        }
                    } else if cold_macro_plan.contains_key(&(col / macro_pages)) {
                        for row in col_slice {
                            candidates.entry(row.0.clone()).or_default().targets.push(&row.1);
                        }
                    } else {
                        for batch in col_slice.chunks(256) {
                            for (row, lease) in batch.iter().zip(shared.store.acquire_available_or_in_place_batch(batch, allow_in_place_host)?) {
                                if let Some(lease) = lease {
                                    local.insert(row.clone(), Arc::new(lease));
                                } else {
                                    candidates.entry(row.0.clone()).or_default().targets.push(&row.1);
                                }
                            }
                        }
                    }
                }
            } else {
                for batch in rows.chunks(256) {
                    for (row,lease) in batch.iter().zip(shared.store.acquire_available_or_in_place_batch(batch, allow_in_place_host)?) {
                        if let Some(lease)=lease {local.insert(row.clone(),Arc::new(lease));}else {
                            candidates.entry(row.0.clone()).or_default().targets.push(&row.1);
                        }
                    }
                }
            }
            if !candidates.is_empty() {
                let missing_ids: Vec<PageIdentity> = candidates.iter().map(|(page, _)| page.clone()).collect();
                if self.wait_removing_settled(shared, &missing_ids).await? {
                    let mut retry_rows = Vec::new();
                    for (page, row) in &candidates {
                        for target in &row.targets {
                            retry_rows.push((page.clone(), (*target).clone()));
                        }
                    }
                    let mut remaining = DiscoveryRows::<Vec<&ReplicaKey>>::new();
                    for batch in retry_rows.chunks(crate::global_param::limits::DEFAULT_WIRE_BATCH_ROWS) {
                        for (row, lease) in batch.iter().zip(shared.store.acquire_available_or_in_place_batch(batch, allow_in_place_host)?) {
                            if let Some(lease) = lease {
                                local.insert(row.clone(), Arc::new(lease));
                            } else if let Some((_, target_ref)) = rows.iter().find(|r| *r == row) {
                                remaining.entry(row.0.clone()).or_default().targets.push(target_ref);
                            }
                        }
                    }
                    candidates = remaining;
                }
            }
            if let Some((at,cpu))=phase {phase_wall[1]+=at.elapsed();phase_cpu[1]+=crate::util::thread_cpu_ns().saturating_sub(cpu);}
            let phase=trace.then(||(Instant::now(),crate::util::thread_cpu_ns()));
            let mut source_proofs=HashMap::new();
            let mut query=Vec::new();
            // Index only missing targets once. Preserve first-seen page order and
            // all layout targets without rescanning the entire descriptor matrix.
            let held_batches = if !cold_macro_plan.is_empty() && aligned_target_templates.is_some() {
                let mut fast_held: HashMap<
                    PageIdentity,
                    Vec<(
                        ReplicaKey,
                        crate::global_param::metadata::redis::PublishedReplica,
                        crate::global_param::replicas::ReplicaLease,
                    )>,
                    ahash::RandomState,
                > = HashMap::with_hasher(ahash::RandomState::default());
                let mut descriptors = crate::global_param::metadata::redis::PublicationDescriptors::default();
                let mut offset = 0usize;
                for (col_offset, &col_len) in col_lens.iter().enumerate() {
                    let col = first + col_offset;
                    let col_slice = &rows[offset..offset + col_len];
                    offset += col_len;
                    let m = col / macro_pages;
                    let Some(tiers) = cold_macro_plan.get(&m) else {
                        continue;
                    };
                    if col_len != width || !col_slice.iter().all(|r| candidates.contains_key(&r.0)) {
                        continue;
                    }
                    let pid = self.groups.page_id_at(col);
                    for cold_tpls in tiers {
                        if let Some(leases) = shared.store.acquire_column_validated_no_hit(cold_tpls, pid, wave_now)? {
                            if leases.len() == width {
                                let described = shared.store.describe_acquired_column(leases, &mut descriptors)?;
                                for (page, key, row, lease) in described {
                                    fast_held.entry(page).or_default().push((key, row, lease));
                                }
                                break;
                            }
                        }
                    }
                }
                if fast_held.is_empty() {
                    shared.store.acquire_ready_candidates_batch(candidates.keys())?
                } else {
                    let fallback_pages: Vec<&PageIdentity> = candidates
                        .keys()
                        .filter(|p| !fast_held.contains_key(*p))
                        .collect();
                    let mut fallback_batches = if fallback_pages.is_empty() {
                        Vec::new()
                    } else {
                        shared.store.acquire_ready_candidates_batch(fallback_pages.into_iter())?
                    }
                    .into_iter();
                    candidates
                        .keys()
                        .map(|page| {
                            if let Some(rows) = fast_held.remove(page) {
                                rows
                            } else {
                                fallback_batches.next().unwrap_or_default()
                            }
                        })
                        .collect()
                }
            } else {
                shared.store.acquire_ready_candidates_batch(candidates.keys())?
            };
            // Pre-fetch unknown source layout metadata BEFORE the first
            // `select_reshard_sources` check so cold heterogeneous topologies
            // (e.g. Prefill TP=8 -> Decode TP=4) resolve macro/local sources
            // on the first pass instead of triggering redundant Redis/Peer queries.
            {
                let mut pre_layout_pairs: Vec<(&PageIdentity, &[crate::global_param::metadata::redis::PublishedReplica])> = Vec::new();
                let mut held_source_vecs: Vec<(&PageIdentity, Vec<crate::global_param::metadata::redis::PublishedReplica>)> = Vec::new();
                for ((page, _), held) in candidates.iter().zip(&held_batches) {
                    if let Some(projected) = macro_projected_sources.get(page) {
                        if !projected.is_empty() {
                            pre_layout_pairs.push((page, projected.as_slice()));
                        }
                    }
                    if !held.is_empty() {
                        let srcs: Vec<_> = held.iter().map(|(_, replica, _)| replica.clone()).collect();
                        held_source_vecs.push((page, srcs));
                    }
                }
                for (page, srcs) in &held_source_vecs {
                    pre_layout_pairs.push((page, srcs.as_slice()));
                }
                if !pre_layout_pairs.is_empty() {
                    shared.store.ensure_source_layouts(&pre_layout_pairs).await?;
                }
            }
            for ((page,row),held) in candidates.iter_mut().zip(held_batches) {
                let page_macro_pages = if macro_pages > 1 {
                    shared.store.effective_macro_pages_for(page)
                } else {
                    1
                };
                if held.is_empty() {
                    if let Some(projected) = macro_projected_sources.get(page) {
                        let local_identity = row.targets.first().map(|target| (&target.location.endpoint, target.location.epoch.to_string()));
                        let mut remote_only = Vec::new();
                        for r in projected {
                            let is_self = local_identity.as_ref().is_some_and(|(ep, epoch)| r.provider == **ep && r.epoch == *epoch);
                            let is_excluded = state.excluded_sources.contains(&(r.provider.clone(), r.epoch.clone(), r.id.clone()));
                            if !is_self && !is_excluded {
                                remote_only.push(r.clone());
                            }
                        }
                        let complete = !remote_only.is_empty() && row.targets.iter()
                            .try_fold(true, |complete, target| Ok::<_, DataFlowError>(complete && shared.store.select_reshard_sources_with_explore(page, target, &remote_only, wave_explore_tier)?.is_some()))?;
                        row.sources = remote_only;
                        if !complete {
                            query.push(page.clone());
                        }
                    } else if page_macro_pages <= 1 || require_complete_eff {
                        query.push(page.clone());
                    }
                } else {
                    let sources=held.iter().map(|(_,r,_)|r.clone()).collect::<Vec<_>>();
                    let complete=row.targets.iter()
                        .try_fold(true,|complete,target|Ok::<_,DataFlowError>(complete && shared.store.select_reshard_sources_with_explore(page,target,&sources,wave_explore_tier)?.is_some()))?;
                    // Even when a page exists locally on a slow cold tier (e.g. LocalFile
                    // or congested LocalHost), allow faster remote tiers (RemoteDevice /
                    // RemoteHost) to compete when runtime cost calibration predicts
                    // remote fetch + metadata lookup beats the best local cold copy.
                    let best_local_tier = row
                        .targets
                        .first()
                        .map(|target| {
                            sources
                                .iter()
                                .map(|src| shared.store.source_tier_cache().classify(src, target))
                                .min()
                                .unwrap_or(crate::global_param::tier_cost::SourceTier::LocalFile)
                        })
                        .unwrap_or(crate::global_param::tier_cost::SourceTier::LocalFile);
                    let consider_remote_over_local = complete
                        && !self.metadata.is_local()
                        && row.targets.first().is_some_and(|target| {
                            let sample_bytes = shared
                                .store
                                .component_layout_bytes(&target.layout, &page.component)
                                .ok()
                                .or_else(|| {
                                    shared
                                        .store
                                        .pool_usage(&target.location)
                                        .ok()
                                        .map(|u| u.page_bytes)
                                })
                                .map(|b| b as u64)
                                .unwrap_or_else(|| {
                                    sources
                                        .first()
                                        .and_then(|src| src.bytes.parse::<u64>().ok())
                                        .unwrap_or(0)
                                });
                            shared.store.tier_cost_tracker().should_consider_remote_over_local(
                                &effective_policy.prefix_cost,
                                best_local_tier,
                                sample_bytes,
                            )
                        });
                    // When a remote macro-boundary probe already returned candidates
                    // in memory (0 extra Redis RTT) and local residency is on slow
                    // LocalFile (SSD L3), merge those already-fetched candidates so
                    // single-authority 6-tier ranking (RemoteDevice/RemoteHost vs
                    // LocalFile) applies even before dynamic calibration is enabled.
                    let merge_free_projected = !complete
                        || consider_remote_over_local
                        || (best_local_tier >= crate::global_param::tier_cost::SourceTier::LocalFile
                            && !self.metadata.is_local());
                    if merge_free_projected {
                        if let Some(projected) = macro_projected_sources.get(page) {
                            let local_identity = row.targets.first().map(|target| (&target.location.endpoint, target.location.epoch.to_string()));
                            for r in projected {
                                let is_self = local_identity.as_ref().is_some_and(|(ep, epoch)| r.provider == **ep && r.epoch == *epoch);
                                let is_excluded = state.excluded_sources.contains(&(r.provider.clone(), r.epoch.clone(), r.id.clone()));
                                if !is_self && !is_excluded && !row.sources.iter().any(|s| s.id == r.id) {
                                    row.sources.push(r.clone());
                                }
                            }
                            if !complete {
                                let mut combined = row.sources.clone();
                                for src in &sources {
                                    if !combined.iter().any(|s| s.id == src.id) {
                                        combined.push(src.clone());
                                    }
                                }
                                let merged_complete = row.targets.iter()
                                    .try_fold(true, |ok, target| Ok::<_, DataFlowError>(ok && shared.store.select_reshard_sources_with_explore(page, target, &combined, wave_explore_tier)?.is_some()))?;
                                if !merged_complete {
                                    query.push(page.clone());
                                }
                            } else if consider_remote_over_local
                                && row.sources.is_empty()
                                && (page_macro_pages <= 1 || require_complete_eff)
                            {
                                query.push(page.clone());
                            }
                        } else if (!complete || consider_remote_over_local)
                            && (page_macro_pages <= 1 || require_complete_eff)
                        {
                            query.push(page.clone());
                        }
                    }
                    for (key,_,lease) in held {source_proofs.insert((page.clone(),key),Arc::new(lease));}
                    for src in sources {
                        if !row.sources.iter().any(|s| s.id == src.id) {
                            row.sources.push(src);
                        }
                    }
                }
            }
            if let Some((at,cpu))=phase {phase_wall[2]+=at.elapsed();phase_cpu[2]+=crate::util::thread_cpu_ns().saturating_sub(cpu);}
            let allow_remote_wave = effective_policy.prefix_cost.should_probe_remote_wave_with_runtime(
                parameter_name,
                shared.store.tier_cost_tracker(),
                first,
                self.groups.count(),
                resolved_page_tokens,
                tail_valid_opt,
                require_complete_eff,
            );
            if !query.is_empty() && !self.metadata.is_local() && allow_remote_wave {
                let query_started=Instant::now();queried_pages+=query.len();
                let require_complete = self.is_require_complete();
                let first_res = if self.ignore_session_routing {
                    self.metadata.query_ready_batch_authoritative(&query).await
                } else {
                    self.metadata.query_request_ready_with_completeness(&self.scope, &query, require_complete).await
                };
                let queried=match first_res {
                    Ok(rows)=>rows,
                    Err(first_err)=>{
                        if trace {eprintln!("[ttft.v2.prefix.query_retry] request={} pages={} error={first_err}",self.scope.request(),query.len());}
                        let _=omni_native_runtime::io::sleep(Duration::from_millis(5)).await;
                        let retry_res = if self.ignore_session_routing {
                            self.metadata.query_ready_batch_authoritative(&query).await
                        } else {
                            self.metadata.query_request_ready_with_completeness(&self.scope, &query, require_complete).await
                        };
                        match retry_res {
                            Ok(rows)=>rows,
                            Err(error) if self.optional_failure(&rows[0].0.parameter,&error)=>{
                                if trace {eprintln!("[ttft.v2.prefix.query_fallback] request={} pages={} error={error}",self.scope.request(),query.len());}
                                vec![vec![];query.len()]
                            }
                            Err(error)=>return Err(error)}
                    }
                };
                let wave_query_dt = query_started.elapsed();
                query_elapsed += wave_query_dt;
                shared
                    .store
                    .tier_cost_tracker()
                    .record_metadata_query_us(wave_query_dt.as_secs_f64() * 1_000_000.0);
                let mut self_filtered_empty=Vec::new();
                for (page,remote) in query.into_iter().zip(queried) {
                    let entry=candidates.get_mut(&page).unwrap();
                    let local_identity=entry.targets.first().map(|target|(&target.location.endpoint,target.location.epoch.to_string()));
                    let sources=&mut entry.sources;
                    let had_sources=!sources.is_empty();
                    let mut saw_self=false;
                    for row in remote {
                        // `acquire_ready_candidates_batch` already exhaustively pinned every live
                        // local replica on this MM. Any self-MM descriptor returned from Redis
                        // that is absent from `sources` is an asynchronously withdrawing stale
                        // copy and must never shadow live remote peers.
                        if local_identity.as_ref().is_some_and(|(ep,epoch)|row.provider==**ep && row.epoch==*epoch) {
                            saw_self=true;
                            continue;
                        }
                        if !sources.iter().any(|r|r.id==row.id) {sources.push(row);}
                    }
                    if !had_sources && sources.is_empty() && saw_self {
                        self_filtered_empty.push(page);
                    }
                }
                if !self_filtered_empty.is_empty() {
                    let mut recheck_rows=Vec::new();
                    for page in &self_filtered_empty {
                        if let Some(entry)=candidates.get(page) {
                            for target in &entry.targets {
                                recheck_rows.push((page.clone(),(*target).clone()));
                            }
                        }
                    }
                    for batch in recheck_rows.chunks(256) {
                        for (row,lease) in batch.iter().zip(shared.store.acquire_available_batch(batch)?) {
                            if let Some(lease)=lease {
                                local.insert(row.clone(),Arc::new(lease));
                            }
                        }
                    }
                    let still_missing:Vec<PageIdentity>=self_filtered_empty.into_iter().filter(|page| {
                        candidates.get(page).is_some_and(|entry| {
                            entry.targets.iter().any(|target|!local.contains_key(&(page.clone(),(*target).clone())))
                        })
                    }).collect();
                    if !still_missing.is_empty() {
                        let held_again=shared.store.acquire_ready_candidates_batch(still_missing.iter())?;
                        let mut need_auth=Vec::new();
                        for (page,held) in still_missing.into_iter().zip(held_again) {
                            if let Some(entry)=candidates.get_mut(&page) {
                                let sources=held.iter().map(|(_,r,_)|r.clone()).collect::<Vec<_>>();
                                let complete=!sources.is_empty() && entry.targets.iter()
                                    .try_fold(true,|complete,target|Ok::<_,DataFlowError>(complete && shared.store.select_reshard_sources(&page,target,&sources)?.is_some()))?;
                                for (key,_,lease) in held {source_proofs.insert((page.clone(),key),Arc::new(lease));}
                                for source in sources {if !entry.sources.iter().any(|r|r.id==source.id) {entry.sources.push(source);}}
                                if !complete {need_auth.push(page);}
                            }
                        }
                        if !need_auth.is_empty() {
                            let fresh_res = if self.ignore_session_routing {
                                self.metadata.query_ready_batch_authoritative(&need_auth).await
                            } else {
                                let session_name = self.metadata.request_session_name(&self.scope);
                                self.metadata.query_current_ready(session_name.as_deref(), &need_auth).await
                            };
                            if let Ok(fresh) = fresh_res {
                                for (page,remote) in need_auth.into_iter().zip(fresh) {
                                    if let Some(entry)=candidates.get_mut(&page) {
                                        let local_identity=entry.targets.first().map(|target|(&target.location.endpoint,target.location.epoch.to_string()));
                                        for row in remote {
                                            if local_identity.as_ref().is_some_and(|(ep,epoch)|row.provider==**ep && row.epoch==*epoch) {continue;}
                                            if !entry.sources.iter().any(|r|r.id==row.id) {entry.sources.push(row);}
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                // If a request-scoped complete prefix still has missing pages
                // after session-host filtering (e.g. a shared prefix cached on
                // another peer/tier that was not yet reflected in the primary's
                // local announcement), fall back to an authoritative global
                // directory lookup before truncating the prefix.
                if require_complete && !self.ignore_session_routing {
                    let global_missing: Vec<PageIdentity> = candidates
                        .iter()
                        .filter(|(_, entry)| entry.sources.is_empty())
                        .map(|(page, _)| page.clone())
                        .collect();
                    if !global_missing.is_empty() {
                        if let Ok(fresh) = self.metadata.query_ready_batch_authoritative(&global_missing).await {
                            for (page, remote) in global_missing.into_iter().zip(fresh) {
                                if let Some(entry) = candidates.get_mut(&page) {
                                    let local_identity = entry.targets.first().map(|target| (&target.location.endpoint, target.location.epoch.to_string()));
                                    for row in remote {
                                        if local_identity.as_ref().is_some_and(|(ep, epoch)| row.provider == **ep && row.epoch == *epoch) {
                                            continue;
                                        }
                                        if !entry.sources.iter().any(|r| r.id == row.id) {
                                            entry.sources.push(row);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            type LiveVerifiedKey = (PageIdentity, String, String, Arc<str>, String, String);
            let mut live_verified: HashSet<LiveVerifiedKey, ahash::RandomState> = HashSet::default();
            if macro_pages > 1 || !state.excluded_sources.is_empty() || !state.excluded_exact.is_empty() {
                let mut peer_components: Vec<String> = Vec::new();
                let mut peer_component_set: HashSet<Arc<str>, ahash::RandomState> = HashSet::default();
                let mut peer_page_ids: Vec<u64> = Vec::new();
                let mut peer_page_id_set: HashSet<u64, ahash::RandomState> = HashSet::default();
                let mut sample_meta: Option<(String, String, String, Option<String>)> = None;
                let require_complete = self.is_require_complete();
                let has_usable_sources = |live_set: &HashSet<LiveVerifiedKey, ahash::RandomState>,
                                          page: &PageIdentity,
                                          targets: &[&ReplicaKey],
                                          sources: &[crate::global_param::metadata::redis::PublishedReplica]|
                 -> bool {
                    if sources.is_empty() {
                        return false;
                    }
                    targets.iter().all(|target| {
                        if state.excluded_sources.is_empty() && state.excluded_exact.is_empty() {
                            shared
                                .store
                                .select_reshard_sources(page, target, sources)
                                .ok()
                                .flatten()
                                .is_some()
                        } else {
                            let filtered: Vec<_> = sources
                                .iter()
                                .filter(|row| {
                                    let is_local = row.provider == target.location.endpoint
                                        && row.epoch == target.location.epoch.to_string();
                                    let is_live = !live_set.is_empty()
                                        && live_set.contains(&(
                                            page.clone(),
                                            row.provider.clone(),
                                            row.epoch.clone(),
                                            row.id.clone(),
                                            row.generation.clone(),
                                            row.slot.clone(),
                                        ));
                                    is_local
                                        || is_live
                                        || (!state.excluded_sources.contains(&(
                                            row.provider.clone(),
                                            row.epoch.clone(),
                                            row.id.clone(),
                                        )) && !state.excluded_exact.contains(&(
                                            row.provider.clone(),
                                            row.epoch.clone(),
                                            row.id.clone(),
                                            row.generation.clone(),
                                            row.slot.clone(),
                                        )))
                                })
                                .cloned()
                                .collect();
                            !filtered.is_empty()
                                && shared
                                    .store
                                    .select_reshard_sources(page, target, &filtered)
                                    .ok()
                                    .flatten()
                                    .is_some()
                        }
                    })
                };
                for (page, entry) in candidates.iter() {
                    if entry.sources.is_empty()
                        || ((require_complete || !state.excluded_sources.is_empty() || !state.excluded_exact.is_empty())
                            && !has_usable_sources(&live_verified, page, &entry.targets, &entry.sources))
                    {
                        if sample_meta.is_none() {
                            let local_ep = entry
                                .targets
                                .first()
                                .map(|target| target.location.endpoint.clone());
                            sample_meta = Some((
                                page.parameter.to_string(),
                                page.revision.to_string(),
                                page.schema.to_string(),
                                local_ep,
                            ));
                        }
                        if peer_component_set.insert(page.component.clone()) {
                            peer_components.push(page.component.to_string());
                        }
                        if peer_page_id_set.insert(page.page_id) {
                            peer_page_ids.push(page.page_id);
                        }
                    }
                }
                if let (Some((param, rev, schema, local_ep)), Some(peer_lookup)) =
                    (sample_meta, shared.peer_page_lookup.get())
                {
                    let mut remote_peers: Vec<String> = Vec::new();
                    if let Some(session_id) = self.scope.session_id() {
                        if let Some(registry) = shared.peer_sessions.get().and_then(std::sync::Weak::upgrade) {
                            for sub in registry.subscribers(session_id, &param, &rev) {
                                if local_ep.as_deref() != Some(sub.endpoint.as_str())
                                    && !remote_peers.contains(&sub.endpoint)
                                {
                                    remote_peers.push(sub.endpoint);
                                }
                            }
                        }
                        if remote_peers.is_empty() && !self.ignore_session_routing && !self.metadata.is_local() {
                            if let Ok(routing) = self.metadata.session_routing(session_id).await {
                                for host in routing.hosts {
                                    if local_ep.as_deref() != Some(host.endpoint.as_str())
                                        && !remote_peers.contains(&host.endpoint)
                                    {
                                        remote_peers.push(host.endpoint);
                                    }
                                }
                            }
                        }
                    }
                    // Reuse remote provider endpoints already discovered via
                    // macro boundary hits so long-context sub-macro tails probe
                    // their exact producer MM directly without scanning peers.
                    for reps in macro_projected_sources.values() {
                        for rep in reps {
                            if !rep.provider.is_empty()
                                && local_ep.as_deref() != Some(rep.provider.as_str())
                                && !remote_peers.contains(&rep.provider)
                            {
                                remote_peers.push(rep.provider.clone());
                            }
                        }
                    }
                    for (provider, _, _) in &state.excluded_sources {
                        if !provider.is_empty()
                            && local_ep.as_deref() != Some(provider.as_str())
                            && !remote_peers.contains(provider)
                        {
                            remote_peers.push(provider.clone());
                        }
                    }
                    for (_, entry) in candidates.iter() {
                        for rep in &entry.sources {
                            if !rep.provider.is_empty()
                                && local_ep.as_deref() != Some(rep.provider.as_str())
                                && !remote_peers.contains(&rep.provider)
                            {
                                remote_peers.push(rep.provider.clone());
                            }
                        }
                    }
                    if !remote_peers.is_empty() {
                        let max_pages_per_call = (65_536 / peer_components.len().max(1)).clamp(1, 4096);
                        for page_chunk in peer_page_ids.chunks(max_pages_per_call) {
                            if let Ok(found) = peer_lookup
                                .lookup_peer_pages(
                                    remote_peers.clone(),
                                    param.clone(),
                                    rev.clone(),
                                    schema.clone(),
                                    peer_components.clone(),
                                    page_chunk.to_vec(),
                                )
                                .await
                            {
                                for (page, entry) in candidates.iter_mut() {
                                    if let Some(remote_rows) = found.get(&(page.component.clone(), page.page_id)) {
                                        let local_identity = entry
                                            .targets
                                            .first()
                                            .map(|target| (&target.location.endpoint, target.location.epoch.to_string()));
                                        for row in remote_rows {
                                            if local_identity.as_ref().is_some_and(|(ep, epoch)| {
                                                row.provider == **ep && row.epoch == *epoch
                                            }) {
                                                continue;
                                            }
                                            live_verified.insert((
                                                page.clone(),
                                                row.provider.clone(),
                                                row.epoch.clone(),
                                                row.id.clone(),
                                                row.generation.clone(),
                                                row.slot.clone(),
                                            ));
                                            if let Some(existing) = entry.sources.iter_mut().find(|existing| {
                                                existing.provider == row.provider
                                                    && existing.epoch == row.epoch
                                                    && existing.id == row.id
                                            }) {
                                                *existing = row.clone();
                                            } else {
                                                entry.sources.push(row.clone());
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // Strictly gate live-MM fallback discovery on `require_complete`
                    // (PD Decode handoff recovering sub-macro pages after a fast
                    // Prefill already unsubscribed its session). Ordinary non-complete
                    // requests (including cold Prefills) must NEVER broadcast across
                    // cluster-wide live MM endpoints.
                    let need_live_fallback = !self.metadata.is_local()
                        && require_complete
                        && candidates.iter().any(|(page, entry)| {
                            !has_usable_sources(&live_verified, page, &entry.targets, &entry.sources)
                        });
                    if need_live_fallback {
                        let mut fallback_peers: Vec<String> = Vec::new();
                        if let Ok(live) = self.metadata.live_mm_endpoints().await {
                            for ep in live {
                                if local_ep.as_deref() != Some(ep.as_str())
                                    && !remote_peers.contains(&ep)
                                    && !fallback_peers.contains(&ep)
                                {
                                    fallback_peers.push(ep);
                                    if fallback_peers.len() >= crate::global_param::limits::PEER_FALLBACK_LOOKUP_MAX_PEERS {
                                        break;
                                    }
                                }
                            }
                        }
                        if !fallback_peers.is_empty() {
                            for peer_wave in fallback_peers.chunks(crate::global_param::limits::PEER_FALLBACK_LOOKUP_WAVE_PEERS) {
                                let mut missing_comp_set: HashSet<Arc<str>, ahash::RandomState> = HashSet::default();
                                let mut missing_comps: Vec<String> = Vec::new();
                                let mut missing_page_set: HashSet<u64, ahash::RandomState> = HashSet::default();
                                let mut missing_pages: Vec<u64> = Vec::new();
                                for (page, entry) in candidates.iter() {
                                    if !has_usable_sources(&live_verified, page, &entry.targets, &entry.sources) {
                                        if missing_comp_set.insert(page.component.clone()) {
                                            missing_comps.push(page.component.to_string());
                                        }
                                        if missing_page_set.insert(page.page_id) {
                                            missing_pages.push(page.page_id);
                                        }
                                    }
                                }
                                if missing_comps.is_empty() || missing_pages.is_empty() {
                                    break;
                                }
                                let mut wave_added = false;
                                let max_pages_per_call = (65_536 / missing_comps.len().max(1)).clamp(1, 4096);
                                for page_chunk in missing_pages.chunks(max_pages_per_call) {
                                    if let Ok(found) = peer_lookup
                                        .lookup_peer_pages(
                                            peer_wave.to_vec(),
                                            param.clone(),
                                            rev.clone(),
                                            schema.clone(),
                                            missing_comps.clone(),
                                            page_chunk.to_vec(),
                                        )
                                        .await
                                    {
                                        for (page, entry) in candidates.iter_mut() {
                                            if let Some(remote_rows) = found.get(&(page.component.clone(), page.page_id)) {
                                                let local_identity = entry
                                                    .targets
                                                    .first()
                                                    .map(|target| (&target.location.endpoint, target.location.epoch.to_string()));
                                                for row in remote_rows {
                                                    if local_identity.as_ref().is_some_and(|(ep, epoch)| {
                                                        row.provider == **ep && row.epoch == *epoch
                                                    }) {
                                                        continue;
                                                    }
                                                    live_verified.insert((
                                                        page.clone(),
                                                        row.provider.clone(),
                                                        row.epoch.clone(),
                                                        row.id.clone(),
                                                        row.generation.clone(),
                                                        row.slot.clone(),
                                                    ));
                                                    if let Some(existing) = entry.sources.iter_mut().find(|existing| {
                                                        existing.provider == row.provider
                                                            && existing.epoch == row.epoch
                                                            && existing.id == row.id
                                                    }) {
                                                        if *existing != *row {
                                                            *existing = row.clone();
                                                            wave_added = true;
                                                        }
                                                    } else {
                                                        entry.sources.push(row.clone());
                                                        wave_added = true;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                if wave_added {
                                    let pairs: Vec<_> = candidates
                                        .iter()
                                        .map(|(page, row)| (page, row.sources.as_slice()))
                                        .collect();
                                    let _ = shared.store.ensure_source_layouts(&pairs).await;
                                }
                            }
                        }
                    }
                }
            }
            shared.store.ensure_source_layouts(&candidates.iter().map(|(p,row)|(p,row.sources.as_slice())).collect::<Vec<_>>()).await?;
            let phase=trace.then(||(Instant::now(),crate::util::thread_cpu_ns()));
            let total_columns = self.groups.count();
            let mut row_cursor = 0usize;
            for (col_offset, col_len) in col_lens.iter().copied().enumerate() {
                let column = &rows[row_cursor..row_cursor+col_len];
                row_cursor += col_len;
                let is_partial_tail_col = self.tail_partial_tokens.is_some() && first + col_offset + 1 == total_columns;
                let mut pages=Vec::new();let mut complete=true;
                let mut col_xfrs: Vec<(crate::global_param::tier_cost::SourceTier, u64)> = Vec::new();
                let mut external_missing=Vec::new();
                for (page,target) in column {
                    if local.contains_key(&(page.clone(),target.clone())) {continue;}
                    let all_sources=&candidates[page].sources;
                    let sources=if !state.excluded_sources.is_empty() || !state.excluded_exact.is_empty() {
                        let filtered:Vec<_>=all_sources.iter().filter(|row| {
                            let is_local=row.provider==target.location.endpoint && row.epoch==target.location.epoch.to_string();
                            is_local
                                || (!state.excluded_sources.contains(&(row.provider.clone(),row.epoch.clone(),row.id.clone()))
                                    && !state.excluded_exact.contains(&(
                                        row.provider.clone(),
                                        row.epoch.clone(),
                                        row.id.clone(),
                                        row.generation.clone(),
                                        row.slot.clone(),
                                    )))
                        }).cloned().collect();
                        match shared.store.select_reshard_sources_with_explore(page,target,&filtered,wave_explore_tier)? {
                            Some(selected)=>Some(selected),
                            None=>{
                                // Never re-select an unverified dynamic macro-projected
                                // source (`generation == "0"`) or an unverified exact
                                // `(gen, slot)` from stale Redis metadata; allow rows
                                // freshly confirmed Ready by live `lookup_peer_pages`
                                // (e.g. still-resident sub-macro tail pages on an excluded
                                // pool whose earlier macro block migrated to Host/SSD) or
                                // fresh non-dynamic exact-slot candidates.
                                let fallback_candidates: Vec<_> = all_sources
                                    .iter()
                                    .filter(|row| {
                                        let is_local = row.provider == target.location.endpoint
                                            && row.epoch == target.location.epoch.to_string();
                                        let is_live = !live_verified.is_empty()
                                            && live_verified.contains(&(
                                                page.clone(),
                                                row.provider.clone(),
                                                row.epoch.clone(),
                                                row.id.clone(),
                                                row.generation.clone(),
                                                row.slot.clone(),
                                            ));
                                        is_local
                                            || is_live
                                            || (!row.is_dynamic_slot_lookup()
                                                && !state.excluded_exact.contains(&(
                                                    row.provider.clone(),
                                                    row.epoch.clone(),
                                                    row.id.clone(),
                                                    row.generation.clone(),
                                                    row.slot.clone(),
                                                )))
                                    })
                                    .cloned()
                                    .collect();
                                if fallback_candidates.is_empty() {
                                    None
                                } else {
                                    shared.store.select_reshard_sources_with_explore(page,target,&fallback_candidates,wave_explore_tier)?
                                }
                            }
                        }
                    } else {
                        shared.store.select_reshard_sources_with_explore(page,target,all_sources,wave_explore_tier)?
                    };
                    if let Some(sources)=sources {
                        for src in &sources {
                            let tier = shared.store.source_tier_cache().classify(src, target);
                            let src_bytes = src.bytes.parse::<u64>().unwrap_or(0);
                            col_xfrs.push((tier, src_bytes));
                        }
                        let valid_bytes = if is_partial_tail_col {
                            self.tail_partial_tokens.and_then(|(page_size, valid_tokens)| {
                                let compiled = shared.store.compiled_component_layout(&target.layout, &page.component).ok()?;
                                if !compiled.is_token_major_prefix_contiguous() {
                                    return None;
                                }
                                let full_bytes = compiled.bytes() as usize;
                                if full_bytes % page_size != 0 {
                                    return None;
                                }
                                let bytes = (full_bytes / page_size).checked_mul(valid_tokens)?;
                                (bytes > 0 && bytes < full_bytes).then_some(bytes)
                            })
                        } else {
                            None
                        };
                        pages.push(SequencePageTarget {page:page.clone(),sources,target:target.clone(),valid_bytes});
                    } else if shared.store.external_kv().is_some() {
                        let bytes=shared.store.component_layout_bytes(&target.layout,&page.component)
                            .or_else(|_|shared.store.pool_usage(&target.location).map(|u|u.page_bytes))?;
                        external_missing.push((page.clone(),target.clone(),bytes));
                    } else {
                        complete=false;break;
                    }
                }
                if complete && !external_missing.is_empty() {
                    if let Some(leases) = self.restore_external_kv_column(shared, &external_missing).await? {
                        local.extend(leases);
                    } else {
                        complete=false;
                    }
                }
                if !complete {
                    if sparse_mode {continue;}
                    break;
                }
                if sparse_mode {
                    matched_cols.push(first + col_offset);
                }
                column_transfers.push(col_xfrs);
                selected_col_lens.push(pages.len());
                count+=1;selected.extend(pages);
            }
            if let Some((at,cpu))=phase {phase_wall[3]+=at.elapsed();phase_cpu[3]+=crate::util::thread_cpu_ns().saturating_sub(cpu);}
            state.local.extend(local);state.local.extend(source_proofs);
            if !sparse_mode && count!=end {break;}
            first = end;
            columns = (columns.saturating_mul(4)).min(max_columns);
        }
        if !sparse_mode && effective_policy.prefix_cost.enabled && !require_complete_eff && count > 0 {
            let mut full_transfers = vec![Vec::new(); local_count];
            full_transfers.extend(column_transfers);
            let mut cut_align = effective_policy.prefix_cost.cut_alignment_pages.max(1);
            if macro_pages > 1 {
                if let Some(sample_page) = self.groups.first_template_page() {
                    let macro_ns = crate::global_param::replicas::macro_page::MacroNamespace::from_page(&sample_page);
                    if shared
                        .store
                        .macro_directory()
                        .has_boundary_checkpoints_for_namespace(&macro_ns)
                    {
                        let mut lhs = cut_align;
                        let mut rhs = macro_pages;
                        while rhs != 0 {
                            let rem = lhs % rhs;
                            lhs = rhs;
                            rhs = rem;
                        }
                        let gcd = lhs.max(1);
                        cut_align = (cut_align / gcd).saturating_mul(macro_pages).max(1);
                    }
                }
            }
            let optimal_count = crate::global_param::tier_cost::compute_profitable_prefix_cutoff_with_runtime(
                &effective_policy.prefix_cost,
                parameter_name,
                shared.store.tier_cost_tracker(),
                &full_transfers,
                self.groups.count(),
                resolved_page_tokens,
                tail_valid_opt,
                require_complete_eff,
                |prefix_len| cut_align <= 1 || prefix_len == local_count || prefix_len % cut_align == 0,
            );
            if optimal_count < count {
                let keep_selected: usize = selected_col_lens
                    .iter()
                    .take(optimal_count.saturating_sub(local_count))
                    .sum();
                selected.truncate(keep_selected);
                let mut keep_pages: HashSet<PageIdentity, ahash::RandomState> =
                    HashSet::with_hasher(ahash::RandomState::new());
                for col in 0..optimal_count {
                    for (page, _) in self.groups.column_items(col) {
                        keep_pages.insert(page);
                    }
                }
                shared.events.batch_notifications(|| {
                    state.local.retain(|(page, _), _| keep_pages.contains(page));
                });
                count = optimal_count;
            }
        }
        if count > 0 {
            let hit_ids: Vec<u64> = if sparse_mode {
                matched_cols.iter().map(|&col| self.groups.page_id_at(col)).collect()
            } else {
                (0..count).map(|col| self.groups.page_id_at(col)).collect()
            };
            self.record_matched_hit(shared, &hit_ids);
            // Refresh cold-tier (Host L2 / SSD L3) `MacroDirectory` heat when
            // local cold-tier replicas were read to materialize the matched prefix.
            if let Some(sample) = self.groups.first_template_page() {
                let ns = crate::global_param::replicas::prefix_topology::PrefixNamespace::new(
                    sample.parameter,
                    sample.revision,
                    sample.schema,
                );
                let target_anchors: HashSet<crate::memory::Location> = self
                    .groups
                    .all_template_targets()
                    .into_iter()
                    .map(|t| shared.store.anchor_location_for(&t.location))
                    .collect();
                let mut cold_hits: HashMap<crate::memory::Location, Vec<u64>, ahash::RandomState> =
                    HashMap::with_hasher(ahash::RandomState::new());
                for ((page, key), _) in &state.local {
                    if matches!(
                        key.location.storage,
                        crate::memory::StorageMedium::Host { .. } | crate::memory::StorageMedium::File { .. }
                    ) {
                        let anchor = shared.store.anchor_location_for(&key.location);
                        if !target_anchors.contains(&anchor) {
                            cold_hits.entry(anchor).or_default().push(page.page_id);
                        }
                    }
                }
                for (anchor, mut pids) in cold_hits {
                    pids.sort_unstable();
                    pids.dedup();
                    shared.store.record_prefix_hit(&ns, &anchor, &pids);
                }
            }
        }
        state.pages=selected;state.count=count;state.matched_columns=sparse_mode.then_some(matched_cols);
        if !state.pages.is_empty() {
            let result=self.materializer.as_ref().ok_or_else(||DataFlowError::NotFound("remote prefix materializer is not configured".into()))
                .and_then(|m|m.clone().prepare(self.scope.clone(),state.pages.clone()));
            let prepared=match result {Ok(prepared)=>prepared,Err(e) if self.optional_failure(self.groups.parameter(),&e)=>{self.local_prefix(shared,state)?;return Ok(());},Err(e)=>return Err(e)};
            let bytes=prepared.bytes();
            if bytes>shared.limits.max_active_bytes {
                if self.is_require_complete() {return Err(DataFlowError::Exhausted("prefix materialization byte budget".into()));}
                self.local_prefix(shared,state)?;return Ok(());
            }
            self.admitted_bytes.store(prepared.initial_bytes(),Ordering::Release);state.prepared=Some(prepared);
        }
        if trace {eprintln!("[ttft.v2.prefix.discover_relaxed] request={} columns={} matched={} queried_pages={} query_ms={:.3} total_ms={:.3} wave_rows={} expanded_rows={} rows_ms={:.3} rows_cpu_ms={:.3} available_ms={:.3} available_cpu_ms={:.3} candidates_ms={:.3} candidates_cpu_ms={:.3} selection_ms={:.3} selection_cpu_ms={:.3}",
            self.scope.request(),self.groups.count(),count,queried_pages,query_elapsed.as_secs_f64()*1000.0,started.elapsed().as_secs_f64()*1000.0,
            wave_rows,self.groups.expanded.get().map_or(0,|groups|groups.iter().map(Vec::len).sum::<usize>()),
            phase_wall[0].as_secs_f64()*1000.,phase_cpu[0] as f64/1e6,phase_wall[1].as_secs_f64()*1000.,phase_cpu[1] as f64/1e6,
            phase_wall[2].as_secs_f64()*1000.,phase_cpu[2] as f64/1e6,phase_wall[3].as_secs_f64()*1000.,phase_cpu[3] as f64/1e6);}
        Ok(())
    }
    async fn discover(&self,shared:&Shared,state:&mut MatchState)->Result<()> {
        self.in_flight.store(true,Ordering::Release);
        self.discover_relaxed(shared,state).await
    }
    async fn step(&self,shared:&Shared,id:u64)->Result<Option<usize>> {
        let trace=std::env::var("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS").is_ok_and(|v|v=="1");
        let mut state=self.state.lock().await;
        if let Some(events)=self.events.get().filter(|events|events.has_sequence()) {
            let waited=state.io_started.map(|at|at.elapsed()).unwrap_or_default();
            let phase=Instant::now();
            let done=match events.advance_sequence().await {
                Ok(done)=>done,
                Err(error) if self.optional_failure(self.groups.parameter(),&error)=>{
                    if matches!(error, DataFlowError::NotFound(_) | DataFlowError::Stale(_) | DataFlowError::Transfer(_))
                        && state.rediscover_attempts < 3
                    {
                        events.retire_materialization()?;
                        if self.try_schedule_rediscover(&mut state, &error, "io", trace).await? {
                            return Ok(None);
                        }
                    }
                    if trace {eprintln!("[ttft.v2.prefix.io_fallback] request={} error={error}",self.scope.request());}
                    self.local_prefix(shared,&mut state)?;true},
                Err(error) if self.require_complete_request
                    && matches!(error, DataFlowError::NotFound(_) | DataFlowError::Stale(_) | DataFlowError::Transfer(_))
                    && state.rediscover_attempts < 3 => {
                    events.retire_materialization()?;
                    if self.try_schedule_rediscover(&mut state, &error, "io", trace).await? {
                        return Ok(None);
                    }
                    return Err(error);
                },
                Err(error)=>return Err(if matches!(error,DataFlowError::Metadata(_)) {DataFlowError::Quarantined(format!("prefix target publication unconfirmed: {error}"))}else{error})};
            if trace {eprintln!("[ttft.v2.prefix.io] request={} pages={} wait_ms={:.3} advance_ms={:.3} done={}",
                self.scope.request(),state.pages.len(),waited.as_secs_f64()*1000.0,phase.elapsed().as_secs_f64()*1000.0,done);}
            if !done {return Ok(None);}
        }
        if shared.state.lock().jobs[&id].cancelled() {return Err(DataFlowError::Cancelled);}
        self.scope.check()?;
        if !state.initialized && !self.groups.demand_ready(shared,&self.scope)? {
            self.retry.lock().0=Some(Instant::now()+Duration::from_millis(crate::global_param::limits::RETRY_BACKOFF_INITIAL_MS));return Ok(None);
        }
        if !state.initialized {
            self.discover(shared,&mut state).await?;
            if self.require_complete_request && state.count < self.groups.count() {
                if let Some(error) = state.last_rediscover_error.take() {
                    return Err(error);
                }
            }
            if !state.pages.is_empty() {
                if state.count > 0 && state.matched_columns.is_none() {
                    self.notify_early_preload(shared, id, state.count);
                }
                return Ok(None);
            }
        } else if state.capacity_parked {
            // Re-acquire any locally resident targets (and drop pages that became
            // locally resident while parked, e.g. via preload) without re-running
            // Redis directory discovery or `select_reshard_sources`.
            let mut still_remote = Vec::with_capacity(state.pages.len());
            let remote_keys: Vec<PageRef> = state.pages.iter().map(|p| (p.page.clone(), p.target.clone())).collect();
            let mut local_recheck = Vec::with_capacity(remote_keys.len());
            for batch in remote_keys.chunks(256) {
                local_recheck.extend(shared.store.acquire_available_batch(batch)?);
            }
            for (target_page, maybe_lease) in std::mem::take(&mut state.pages).into_iter().zip(local_recheck) {
                if let Some(lease) = maybe_lease {
                    state.local.insert((target_page.page, target_page.target), Arc::new(lease));
                } else {
                    still_remote.push(target_page);
                }
            }
            if !still_remote.is_empty() {
                let mut needs = HashMap::<_, usize>::new();
                for page in &still_remote {
                    *needs.entry(&page.target.location).or_default() += 1;
                }
                let short_recoverable = needs.iter().any(|(loc, count)| {
                    shared
                        .store
                        .pool_usage(loc)
                        .is_ok_and(|usage| *count <= usage.capacity && usage.available < *count)
                });
                if short_recoverable {
                    // Keep `capacity_parked = true` so even if `reclaim_capacity`
                    // sees concurrent frees and returns `sufficient == true`
                    // (skipping `release_for_capacity_retry`), the next `step()`
                    // still re-pins `0..state.count` local columns safely.
                    state.pages = still_remote;
                    self.in_flight.store(true, Ordering::Release);
                    return Err(DataFlowError::Capacity(
                        "target pool short before prefix materialization".into(),
                    ));
                }
            }
            // Also re-pin any previously local columns in `0..state.count` that
            // are not in `still_remote`. If any was evicted while parked, fall
            // back cleanly to a full discover pass.
            let remote_set: HashSet<(PageIdentity, ReplicaKey), ahash::RandomState> = still_remote
                .iter()
                .map(|p| (p.page.clone(), p.target.clone()))
                .collect();
            let mut need_local_repin = Vec::new();
            for col in 0..state.count {
                for item in self.groups.column_items(col) {
                    if !remote_set.contains(&item) && !state.local.contains_key(&item) {
                        need_local_repin.push(item);
                    }
                }
            }
            let mut missing_local = false;
            for batch in need_local_repin.chunks(256) {
                for (row, lease) in batch.iter().zip(shared.store.acquire_available_batch(batch)?) {
                    if let Some(lease) = lease {
                        state.local.insert(row.clone(), Arc::new(lease));
                    } else {
                        missing_local = true;
                    }
                }
            }
            if missing_local {
                state.capacity_parked = false;
                state.local.clear();
                state.count = 0;
                state.initialized = false;
                self.discover(shared, &mut state).await?;
                if self.require_complete_request && state.count < self.groups.count() {
                    if let Some(error) = state.last_rediscover_error.take() {
                        return Err(error);
                    }
                }
                if !state.pages.is_empty() {
                    if state.count > 0 && state.matched_columns.is_none() {
                        self.notify_early_preload(shared, id, state.count);
                    }
                    return Ok(None);
                }
            } else {
                state.capacity_parked = false;
                state.pages = still_remote;
                self.in_flight.store(true, Ordering::Release);
                if !state.pages.is_empty() {
                    let mut needs = HashMap::<_, usize>::new();
                    for page in &state.pages {
                        *needs.entry(&page.target.location).or_default() += 1;
                    }
                    let short_recoverable = needs.iter().any(|(loc, count)| {
                        shared
                            .store
                            .pool_usage(loc)
                            .is_ok_and(|u| *count <= u.capacity && u.available < *count)
                    });
                    if short_recoverable {
                        return Err(DataFlowError::Capacity(
                            "target pool short before prefix materialization".into(),
                        ));
                    }
                }
            }
        }
        if !state.pages.is_empty() {
            if !self.events.get().is_some_and(|events|events.has_sequence()) {
                let materializer=self.materializer.as_ref().unwrap();
                if state.prepared.is_none() {
                    let prepared=materializer.clone().prepare(self.scope.clone(),state.pages.clone())?;
                    if prepared.bytes() > shared.limits.max_active_bytes {
                        if self.is_require_complete() {
                            return Err(DataFlowError::Exhausted("prefix materialization byte budget".into()));
                        }
                        self.local_prefix(shared, &mut state)?;
                        drop(state);
                        return Box::pin(self.step(shared, id)).await;
                    }
                    let bytes=prepared.initial_bytes();self.admitted_bytes.store(bytes,Ordering::Release);state.prepared=Some(prepared);
                    if shared.state.lock().jobs[&id].reserved_bytes()!=bytes {return Ok(None);}
                }
                let prepared=state.prepared.as_mut().unwrap();
                match prepared.ready_or_watch(self.scope.clone(),&self.events,None).await {
                    Ok(false)=>{self.retry.lock().0=None;return Ok(None);},
                    Ok(true)=>{},
                    Err(error) if self.optional_failure(self.groups.parameter(),&error)=>{
                        if matches!(error, DataFlowError::RemoteBusy(_)) {
                            let mut retry=self.retry.lock();
                            retry.0=Some(Instant::now()+Duration::from_millis((crate::global_param::limits::RETRY_BACKOFF_INITIAL_MS<<retry.1.min(7)).min(crate::global_param::limits::RETRY_BACKOFF_MAX_MS)));
                            retry.1=retry.1.saturating_add(1);
                            return Ok(None);
                        }
                        if self.try_schedule_rediscover(&mut state, &error, "ready", trace).await? {
                            return Ok(None);
                        }
                        if trace {
                            eprintln!("[ttft.v2.prefix.ready_fallback] request={} error={error}", self.scope.request());
                        }
                        self.local_prefix(shared,&mut state)?;drop(state);return Box::pin(self.step(shared,id)).await;
                    },
                    Err(error) if self.require_complete_request => {
                        if matches!(error, DataFlowError::RemoteBusy(_)) {
                            let mut retry=self.retry.lock();
                            retry.0=Some(Instant::now()+Duration::from_millis((crate::global_param::limits::RETRY_BACKOFF_INITIAL_MS<<retry.1.min(7)).min(crate::global_param::limits::RETRY_BACKOFF_MAX_MS)));
                            retry.1=retry.1.saturating_add(1);
                            return Ok(None);
                        }
                        if self.try_schedule_rediscover(&mut state, &error, "ready", trace).await? {
                            return Ok(None);
                        }
                        return Err(error);
                    },
                    Err(error)=>return Err(error)}
                if shared.state.lock().jobs[&id].reserved_bytes()!=prepared.bytes() {
                    self.admitted_bytes.store(prepared.bytes(),Ordering::Release);return Ok(None);
                }
                let phase=Instant::now();
                // Keep byte demand on admission failure so the original capacity
                // ticket can park this job; only successful IO takes the charge.
                let prepared=state.prepared.take().unwrap();
                let io=match prepared.start_admitted(shared,id).await {
                    Ok(io)=>{self.admitted_bytes.store(0,Ordering::Release);Some(io)},
                    Err(DataFlowError::DeviceCapacity(ticket))=>{
                        self.admitted_bytes.store(0,Ordering::Release);
                        return Err(DataFlowError::DeviceCapacity(ticket));
                    },
                    Err(DataFlowError::Capacity(reason)) => {
                        self.admitted_bytes.store(0, Ordering::Release);
                        let mut needs = HashMap::<_, usize>::new();
                        for page in &state.pages {
                            *needs.entry(&page.target.location).or_default() += 1;
                        }
                        let impossible = needs.iter().any(|(loc, count)| {
                            shared.store.pool_usage(loc).is_ok_and(|u| *count > u.capacity)
                        });
                        if impossible {
                            let err = DataFlowError::Capacity(reason);
                            if self.optional_failure(self.groups.parameter(), &err) {
                                self.local_prefix(shared, &mut state)?; None
                            } else {
                                return Err(err);
                            }
                        } else {
                            return Err(DataFlowError::Capacity(reason));
                        }
                    },
                    Err(DataFlowError::RemoteBusy(reason)) => {
                        self.admitted_bytes.store(0, Ordering::Release);
                        let mut retry = self.retry.lock();
                        retry.0 = Some(Instant::now() + Duration::from_millis((crate::global_param::limits::RETRY_BACKOFF_INITIAL_MS << retry.1.min(7)).min(crate::global_param::limits::RETRY_BACKOFF_MAX_MS)));
                        retry.1 = retry.1.saturating_add(1);
                        return Err(DataFlowError::RemoteBusy(reason));
                    },
                    Err(error) if self.optional_failure(self.groups.parameter(),&error)=>{
                        if self.try_schedule_rediscover(&mut state, &error, "start", trace).await? {
                            return Ok(None);
                        }
                        if trace {
                            eprintln!("[ttft.v2.prefix.start_fallback] request={} error={error}", self.scope.request());
                        }
                        self.local_prefix(shared,&mut state)?;None
                    },
                    Err(error) if self.require_complete_request
                        && matches!(error, DataFlowError::NotFound(_) | DataFlowError::Stale(_) | DataFlowError::Transfer(_)) => {
                        if self.try_schedule_rediscover(&mut state, &error, "start", trace).await? {
                            return Ok(None);
                        }
                        return Err(error);
                    },
                    Err(error)=>{if matches!(error,DataFlowError::RemoteBusy(_)) {let mut retry=self.retry.lock();retry.0=Some(Instant::now()+Duration::from_millis((crate::global_param::limits::RETRY_BACKOFF_INITIAL_MS<<retry.1.min(7)).min(crate::global_param::limits::RETRY_BACKOFF_MAX_MS)));retry.1=retry.1.saturating_add(1);}return Err(error);}};
                if let Some(io)=io {
                *self.retry.lock()=(None,0);
                self.blocked_needs.lock().clear();
                if trace {eprintln!("[ttft.v2.prefix.begin] request={} pages={} begin_ms={:.3}",
                    self.scope.request(),state.pages.len(),phase.elapsed().as_secs_f64()*1000.0);}
                let mut next=Some(io);
                let events=self.events.get_or_init(||native_fence::NativeFence::sequence(self.scope.clone(),next.take().unwrap()));
                if let Some(io)=next {events.reset_sequence(io)?;}
                state.io_started=Some(Instant::now());return Ok(None);
                }
            }
        }
        // The original job owns these descriptors through reference installation.
        let phase=Instant::now();
        let install_timer=HistoryTimer::sync(self.scope.request(),0,"mm.prefix.install");
        let installed=(||->Result<usize> {if let Some(cols)=state.matched_columns.as_ref() {
            let columns:Vec<Vec<PageRef>>=cols.iter().map(|&c|self.groups.column_items(c)).collect();
            self.refs.acquire_striped_prefix_with_sources(&self.scope,&columns,&state.local)
        } else if let Some(mut grouped)=state.grouped.take() {
            if grouped.len()!=state.count {
                grouped=self.groups.aligned(&self.refs,&self.scope,state.count)?
                    .ok_or_else(||DataFlowError::Stale("aligned prefix layout changed".into()))?;
            }
            let result=self.refs.install_aligned_prefix(&self.scope,&grouped);
            state.grouped=Some(grouped);result
        } else if self.groups.is_striped() {
            let cols:Vec<Vec<PageRef>>=(0..state.count).map(|c|self.groups.column_items(c)).collect();
            self.refs.acquire_striped_prefix_with_sources(&self.scope,&cols,&state.local)
        } else {let groups=self.groups.rows().iter().map(|group|&group[..state.count]).collect::<Vec<_>>();
            self.refs.acquire_common_prefix_with_sources(&self.scope,&groups,&state.local)}})();
        install_timer.finish(installed.as_ref().is_ok_and(|matched|*matched==state.count));
        let matched=installed?;
        if trace {eprintln!("[ttft.v2.prefix.refs] request={} matched={} acquire_ms={:.3}",
            self.scope.request(),matched,phase.elapsed().as_secs_f64()*1000.0);}
        if matched!=state.count {
            let err = DataFlowError::Stale("held prefix lost canonical target before reference install".into());
            if (self.optional_failure(self.groups.parameter(), &err) || self.require_complete_request)
                && self.try_schedule_rediscover(&mut state, &err, "install", trace).await?
            {
                return Ok(None);
            }
            return Err(err);
        }
        if let Some((templates,ids))=self.groups.compact.as_ref().filter(|_| !self.groups.is_striped()) {
            let page_templates:Vec<PageIdentity>=templates.iter().map(|(template,_)|template.clone()).collect();
            let ids_unique=matches!(ids,CompactPageIds::Unique(_));
            let grouped=state.grouped.as_ref();
            crate::global_param::replicas::SessionPageProtection::retry_on_removing(&self.scope,Some(&shared.events),|| {
                shared.store.retain_request_pages_compact(
                    &self.scope,
                    &page_templates,
                    &ids[..],
                    ids_unique,
                    |t_idx,col_idx| grouped.and_then(|g| g.resolved_page(col_idx,t_idx)),
                )
            }).await?;
        } else {
            crate::global_param::replicas::SessionPageProtection::retry_on_removing(&self.scope,Some(&shared.events),|| {
                shared.store.retain_request_pages_lazy(&self.scope,self.groups.width()*self.groups.count(),||self.groups.pages(usize::MAX))
            }).await?;
        }
        // Reference capacity can suspend without a publication side effect.
        // Enter commit only after all resource acquisition has succeeded.
        if !shared.state.lock().jobs.get_mut(&id).unwrap().admit_publication() {return Err(DataFlowError::Cancelled);}
        Ok(Some(matched))
    }
    async fn reclaim_capacity(&self,shared:&Shared)->Result<(Vec<CapacityTicket>,bool,bool)> {
        let state=self.state.lock().await;
        let mut needs=HashMap::<_,(ReplicaKey,usize)>::new();
        for page in &state.pages {
            needs.entry(page.target.location.clone()).and_modify(|(_,count)|*count+=1)
                .or_insert((page.target.clone(),1));
        }
        let before_sufficient=!needs.is_empty() && needs.iter().all(|(location,(_,count))|
            shared.store.pool_usage(location).is_ok_and(|u|u.available>=*count));
        // Observe both physical frees and last-reader drops before scanning.
        // Published targets may fill a pool even when no tier route exists.
        let pre_reclaim_tickets: HashMap<crate::memory::Location, Option<CapacityTicket>> = needs
            .keys()
            .map(|location| (location.clone(), shared.events.reclaim_ticket(location)))
            .collect();
        let mut tickets:Vec<CapacityTicket>=needs.keys().flat_map(|location|
            [shared.events.ticket(location),shared.events.reclaim_ticket(location)]).flatten().collect();
        if let Some(materializer)=self.materializer.as_ref() {
            if let Some(extra)=materializer.capacity_tickets(&shared.events,&state.pages) {
                for ticket in extra {
                    if ticket.location().is_none_or(|loc|!needs.contains_key(loc)) {
                        tickets.push(ticket);
                    }
                }
            }
        }
        let protected=self.groups.pages(usize::MAX).iter().map(|page|page.logical_key()).collect();
        let targets:Vec<_>=needs.values().map(|(k,c)|(k.clone(),*c,*c)).collect();
        worker::reclaim_capacity(shared,&targets,&protected,false).await?;
        let after_sufficient=!needs.is_empty() && needs.iter().all(|(location,(_,count))|
            shared.store.pool_usage(location).is_ok_and(|u|u.available>=*count));
        let sufficient=!before_sufficient && after_sufficient;
        {
            let mut blocked = self.blocked_needs.lock();
            blocked.clear();
            if !sufficient {
                for (location, (_, count)) in &needs {
                    if !shared.store.pool_usage(location).is_ok_and(|u|u.available>=*count) {
                        let reclaim_ticket = pre_reclaim_tickets.get(location).cloned().flatten();
                        blocked.insert(location.clone(), (*count, reclaim_ticket));
                    }
                }
            }
        }
        Ok((tickets,sufficient,!before_sufficient))
    }
    async fn release_readers(&self, shared: &Shared)->Result<()> {
        let mut state=self.state.lock().await;
        if let Some(events)=self.events.get() {events.retire_materialization()?;}
        while let Some(lease)=state.readers.last() {self.metadata.release(lease).await?;state.readers.pop();}
        shared.events.batch_notifications(|| {
            state.local.clear();
            state.grouped = None;
        });
        self.blocked_needs.lock().clear();
        self.in_flight.store(false,Ordering::Release);
        Ok(())
    }
    async fn refresh_capacity_wait_tickets(
        &self,
        shared: &Shared,
        was_target_short: bool,
    ) -> (Vec<CapacityTicket>, bool) {
        let state = self.state.lock().await;
        let mut needs = HashMap::<_, usize>::new();
        for page in &state.pages {
            *needs.entry(page.target.location.clone()).or_default() += 1;
        }
        let target_sufficient = !needs.is_empty()
            && needs.iter().all(|(location, count)| {
                shared
                    .store
                    .pool_usage(location)
                    .is_ok_and(|usage| usage.available >= *count)
            });
        // Only treat refreshed target availability as immediately runnable when
        // target pools were actually the bottleneck. If target pools were
        // already sufficient before releasing local leases (e.g. Host staging was
        // exhausted), park on the materializer/staging capacity tickets instead
        // of spinning without a wait ticket.
        let sufficient = was_target_short && target_sufficient;
        if sufficient {
            self.blocked_needs.lock().clear();
            return (Vec::new(), true);
        }
        let mut tickets: Vec<CapacityTicket> = needs
            .keys()
            .flat_map(|location| {
                [
                    shared.events.ticket(location),
                    shared.events.reclaim_ticket(location),
                ]
            })
            .flatten()
            .collect();
        if let Some(materializer) = self.materializer.as_ref() {
            if let Some(extra) = materializer.capacity_tickets(&shared.events, &state.pages) {
                for ticket in extra {
                    if ticket.location().is_none_or(|loc| !needs.contains_key(loc)) {
                        tickets.push(ticket);
                    }
                }
            }
        }
        let mut blocked = self.blocked_needs.lock();
        blocked.clear();
        for (location, count) in &needs {
            if !shared
                .store
                .pool_usage(location)
                .is_ok_and(|usage| usage.available >= *count)
            {
                let reclaim_ticket = shared.events.reclaim_ticket(location);
                blocked.insert(location.clone(), (*count, reclaim_ticket));
            }
        }
        (tickets, false)
    }
    /// Reset transient discovery state and release any held Redis read leases
    /// before scheduling a bounded rediscover retry on transient stale/not-found
    /// remote source transitions (e.g. concurrent eviction or prefill publish race).
    async fn try_schedule_rediscover(&self, state: &mut MatchState, error: &DataFlowError, phase: &str, trace: bool) -> Result<bool> {
        let cloned_error = match error {
            DataFlowError::NotFound(msg) => DataFlowError::NotFound(msg.clone()),
            DataFlowError::Stale(msg) => DataFlowError::Stale(msg.clone()),
            DataFlowError::Transfer(msg) => DataFlowError::Transfer(msg.clone()),
            _ => return Ok(false),
        };
        if state.rediscover_attempts >= 3 {
            return Ok(false);
        }
        let replica_invalidated = matches!(error, DataFlowError::NotFound(_) | DataFlowError::Stale(_));
        state.last_rediscover_error = Some(cloned_error);
        state.rediscover_attempts += 1;
        if trace {
            eprintln!("[ttft.v2.prefix.{phase}_rediscover] request={} attempt={} error={error}",
                self.scope.request(), state.rediscover_attempts);
        }
        while let Some(lease) = state.readers.last() {
            self.metadata.release(lease).await?;
            state.readers.pop();
        }
        if !state.pages.is_empty() {
            let mut stale_pages: Vec<PageIdentity> = state.pages.iter().map(|p| p.page.clone()).collect();
            for boundary in &state.queried_macro_boundaries {
                if !stale_pages.contains(boundary) {
                    stale_pages.push(boundary.clone());
                }
            }
            self.metadata.invalidate_directory_pages(&stale_pages);
            for page_target in &state.pages {
                let local_ep = &page_target.target.location.endpoint;
                let local_epoch = page_target.target.location.epoch.to_string();
                for src in &page_target.sources {
                    if src.provider != *local_ep || src.epoch != local_epoch {
                        state.excluded_sources.insert((
                            src.provider.clone(),
                            src.epoch.clone(),
                            src.id.clone(),
                        ));
                        if replica_invalidated && !src.is_dynamic_slot_lookup() {
                            state.excluded_exact.insert((
                                src.provider.clone(),
                                src.epoch.clone(),
                                src.id.clone(),
                                src.generation.clone(),
                                src.slot.clone(),
                            ));
                        }
                    }
                }
            }
        }
        self.admitted_bytes.store(0, Ordering::Release);
        self.in_flight.store(false, Ordering::Release);
        state.initialized = false;
        state.capacity_parked = false;
        state.count = 0;
        state.matched_columns = None;
        state.grouped = None;
        state.local.clear();
        state.pages.clear();
        state.queried_macro_boundaries.clear();
        state.prepared = None;
        self.retry.lock().0 = Some(Instant::now() + Duration::from_millis(5));
        Ok(true)
    }
    /// Drop remote Redis reader leases and local page pins before parking on
    /// unsatisfied capacity so a waiting prefix job cannot hold-and-wait
    /// against remote producers or local growth allocations.
    async fn release_for_capacity_retry(&self, shared: &Shared)->Result<bool> {
        let mut state=self.state.lock().await;
        if let Some(events)=self.events.get() {events.retire_materialization()?;}
        while let Some(lease)=state.readers.last() {self.metadata.release(lease).await?;state.readers.pop();}
        let dropped_local = !state.local.is_empty() || state.grouped.is_some();
        shared.events.batch_notifications(|| {
            state.local.clear();
            state.grouped = None;
        });
        state.prepared=None;
        if state.initialized && !state.pages.is_empty() {
            // Keep `state.pages` and `state.count` across capacity retries so
            // waking up on a `CapacityTicket` skips redundant Redis discovery
            // and `select_reshard_sources` (only re-checking local residency).
            state.capacity_parked = true;
        } else {
            state.pages.clear();
            state.count = 0;
            state.matched_columns = None;
            state.initialized = false;
            state.capacity_parked = false;
        }
        self.admitted_bytes.store(0,Ordering::Release);
        self.in_flight.store(false,Ordering::Release);
        Ok(dropped_local)
    }
}
pub(super) async fn run(shared:&Shared,mut wave:Vec<(u64,Pending)>)->worker::Finished {
    let (id,mut pending)=wave.pop().unwrap();let WorkPlan::Prefix(work)=&pending.plan else {unreachable!()};
    if !shared.state.lock().jobs[&id].cancelled() && work.scope.check().is_ok() {
        if let Some(tickets) = work.blocked_wait_tickets(shared) {
            if work.opportunistic_no_wait {
                return vec![(
                    id,
                    pending,
                    Event::AbortConfirmed,
                    Some(Outcome::from_error(DataFlowError::OperationFailed(
                        "opportunistic early prefix prefetch skipped under capacity pressure".into(),
                    ))),
                )];
            }
            pending.waiting_for = Some(tickets);
            return vec![(id, pending, Event::CapacityUnavailable, None)];
        }
    }
    let diagnostic_point=if crate::diagnostics::enabled() {
        let state=shared.state.lock();requests::diagnostic_point(&state,id)
    } else {None};
    let identity=diagnostic_point.as_ref().map(crate::diagnostics::Point::identity).unwrap_or_default();
    if let Some(point)=diagnostic_point {point.record("mm.prefix.run_begin",true);}
    // One worker activation, including native IO/cleanup waits; never thread CPU.
    // Pending activations remain unclassified rather than claiming completion.
    let run_timer=HistoryTimer::wall(identity.request,identity.operation,"mm.prefix.run");
    let mut reclaim_tickets=None;
    let result=omni_native_runtime::task::catch_unwind(async {
        let mut result=work.step(shared,id).await;
        let io_active = work.events.get().is_some_and(|e| e.has_sequence());
        // Only pool-slot exhaustion (`Capacity`) triggers capacity reclaim.
        // `DeviceCapacity(ticket)` carries the exact canonical `handle.revision`
        // ticket of an in-flight writer/removing placeholder and MUST NOT be
        // swallowed or replaced by a pool-capacity ticket (otherwise the job
        // can park forever after the writer finishes and only bumps
        // `handle.revision` without changing pool-slot counts).
        if matches!(result, Err(DataFlowError::Capacity(_))) {
            match work.reclaim_capacity(shared).await {
                Ok((mut tickets, mut sufficient, was_target_short)) => {
                    if !sufficient {
                        if !io_active {
                            let dropped_local = work.release_for_capacity_retry(shared).await.map_err(|error| {
                                DataFlowError::Quarantined(format!("prefix capacity retry reader release unconfirmed: {error}"))
                            })?;
                            if dropped_local {
                                let (refreshed_tickets, refreshed_sufficient) =
                                    work.refresh_capacity_wait_tickets(shared, was_target_short).await;
                                tickets = refreshed_tickets;
                                sufficient = refreshed_sufficient;
                            }
                        }
                    }
                    if !sufficient {
                        if !io_active {
                            // When `tickets` are available, let `CapacityTicket`
                            // changes wake this job immediately (with a bounded
                            // safety timer) instead of adding 20-200ms artificial
                            // sleep latency on top of real pool availability.
                            let mut retry = work.retry.lock();
                            let wait_ms = crate::global_param::limits::MAINTENANCE_POLL_INTERVAL.as_millis() as u64;
                            let poll_ms = crate::global_param::limits::RECOVERY_POLL_INTERVAL.as_millis() as u64;
                            let delay_ms = if tickets.is_empty() {
                                (crate::global_param::limits::RETRY_BACKOFF_INITIAL_MS << retry.1.min(2)).min(wait_ms)
                            } else {
                                (wait_ms << retry.1.min(2)).min(poll_ms)
                            };
                            retry.0 = Some(Instant::now() + Duration::from_millis(delay_ms));
                            retry.1 = retry.1.saturating_add(1);
                        }
                        reclaim_tickets = (!tickets.is_empty()).then_some(tickets);
                    } else {
                        work.retry.lock().0 = None;
                        reclaim_tickets = None;
                    }
                }
                Err(error) => result = Err(error)}
        }
        // Whenever no physical transfer sequence has started yet, release any
        // acquired Redis reader leases before parking on RemoteBusy or exiting
        // on an error so leases can never leak and pin remote GPU/CPU pages.
        let io_started = work.events.get().is_some_and(|e| e.has_sequence());
        if !io_started && matches!(result, Err(DataFlowError::RemoteBusy(_))) {
            {
                let mut state = work.state.lock().await;
                state.pages.clear();
                state.count = 0;
                state.initialized = false;
                state.capacity_parked = false;
            }
            work.release_for_capacity_retry(shared).await.map_err(|error|DataFlowError::Quarantined(format!("prefix remote-busy retry reader release unconfirmed: {error}")))?;
            if work.opportunistic_no_wait {
                return Err(DataFlowError::OperationFailed(
                    "opportunistic early prefix prefetch skipped under remote busy pressure".into(),
                ));
            }
            return result;
        }
        if work.opportunistic_no_wait
            && !io_started
            && matches!(
                result,
                Ok(None) | Err(DataFlowError::Capacity(_) | DataFlowError::DeviceCapacity(_))
            )
        {
            // Distinguish genuine wait/parking states (capacity still short after
            // LRU reclaim, device-capacity wait, or retry backoff) from the normal
            // non-blocking `discover -> byte-admission -> start_admitted` handoff
            // where `state.prepared` is ready and `retry` is clear.
            let should_abort = match &result {
                Err(DataFlowError::DeviceCapacity(_)) => true,
                Err(DataFlowError::Capacity(_)) => {
                    reclaim_tickets.is_some() || work.retry.lock().0.is_some()
                }
                Ok(None) => work.retry.lock().0.is_some(),
                _ => false,
            };
            if should_abort {
                {
                    let mut state = work.state.lock().await;
                    state.pages.clear();
                    state.count = 0;
                    state.initialized = false;
                    state.capacity_parked = false;
                }
                work.release_for_capacity_retry(shared).await.map_err(|error|DataFlowError::Quarantined(format!("opportunistic prefix capacity release unconfirmed: {error}")))?;
                return Err(DataFlowError::OperationFailed(
                    "opportunistic early prefix prefetch skipped under capacity pressure".into(),
                ));
            }
        }
        if matches!(result,Ok(None)|Err(DataFlowError::Capacity(_)|DataFlowError::DeviceCapacity(_)|DataFlowError::RemoteBusy(_))) {return result;}
        if matches!(result,Err(DataFlowError::Quarantined(_))) {
            if !io_started {
                let _ = work.release_readers(shared).await;
            }
            return result;
        }
        work.release_readers(shared).await.map_err(|error|DataFlowError::Quarantined(format!("prefix reader release unconfirmed: {error}")))?;result
    }).await.unwrap_or_else(|_|Err(DataFlowError::Quarantined("prefix match unwound".into())));
    match &result {
        Ok(Some(_))=>run_timer.finish(true),
        Err(_)=>run_timer.finish(false),
        Ok(None)=>drop(run_timer)}
    if !work.opportunistic_no_wait {
        if let Some(tickets)=reclaim_tickets {pending.waiting_for=Some(tickets);}
    }
    let (event,outcome)=match result {
        Ok(Some(pages))=>(Event::CommitConfirmed,Some(Outcome::PrefixMatched(pages))),
        Ok(None)|Err(DataFlowError::Capacity(_)|DataFlowError::RemoteBusy(_))=>(Event::CapacityUnavailable,None),
        Err(DataFlowError::DeviceCapacity(ticket))=>{
            if pending.waiting_for.is_none() {pending.waiting_for=Some(vec![ticket]);}
            // Keep the exact `handle.revision` ticket for immediate wake on
            // writer completion, PLUS a bounded fallback timer so an expired
            // speculative staged reservation can never strand a foreground
            // waiter if no other request triggers `expire_staged_reservations`.
            let mut retry = work.retry.lock();
            retry.0 = Some(Instant::now() + Duration::from_millis(50));
            (Event::CapacityUnavailable,None)
        },
        Err(error)=>{
            if crate::util::ttft_diagnostics_enabled() {
                eprintln!("[ttft.v2.prefix.abort] request={} error={error}", work.scope.request());
            }
            (if matches!(error,DataFlowError::Quarantined(_)) {Event::CompletionUnknown}else {Event::AbortConfirmed},Some(Outcome::from_error(error)))
        }};vec![(id,pending,event,outcome)]
}

#[cfg(test)]
mod compact_descriptor_tests {
    use super::*;
    fn templates(width:usize)->Vec<PageRef> {
        (0..width).map(|index|(PageIdentity {parameter:"shared-resource".into(),revision:"revision".into(),schema:"fields".into(),
            component:format!("field-{index}").into(),page_id:0},ReplicaKey {layout:format!("layout-{index}"),
            location:crate::memory::Location {endpoint:"local".into(),epoch:7,pool:format!("pool-{index}"),
                storage:crate::memory::StorageMedium::Host {numa:None,pinned:false}}})).collect()
    }
    #[test]
    fn compact_wave_candidate_has_identical_order_fields_duplicates_and_expanded_fallback() {
        for width in [1,2,27,259] {
            let ids=vec![u64::MAX,7,7,0];
            let compact=PrefixGroups::compact(templates(width),ids.clone());
            let expanded=PrefixGroups::expanded(PrefixGroups::compact(templates(width),ids).rows().clone());
            for first in 0..=4 {for end in first..=4 {
                let old=(first..end).flat_map(|column|expanded.rows().iter().map(move |group|group[column].clone())).collect::<Vec<_>>();
                assert_eq!(compact.column_wave_with_lengths(first,end).0,old);
                assert_eq!(expanded.column_wave_with_lengths(first,end).0,old);
                assert!(compact.expanded.get().is_none());
            }}
        }
    }
    #[test]
    #[ignore="exact old full expansion vs production bounded descriptor wave; no Ready or IO"]
    fn compact_wave_descriptor_local_cost() {
        let concurrency=std::env::var("PREFIX_WAVE_BENCH_CONCURRENCY").ok().map(|s|s.parse::<usize>().unwrap()).unwrap_or(1);
        assert!([1,8].contains(&concurrency));
        for round in 0..7 {
            let measure=|bounded:bool| {
                let barrier=Arc::new(std::sync::Barrier::new(concurrency));let began=Instant::now();
                let mut threads=Vec::new();
                for _ in 0..concurrency {let barrier=barrier.clone();
                    threads.push(std::thread::spawn(move|| {
                        // RPC requests deserialize independent descriptor Arcs.
                        // Build each worker's namespace before its timed window.
                        let source=(templates(27),(0..1024u64).collect::<Vec<_>>());
                        barrier.wait();let cpu=crate::util::thread_cpu_ns();
                        for _ in 0..8 {
                            let groups=PrefixGroups::compact(source.0.clone(),source.1.clone());
                            let rows=if bounded {groups.column_wave_with_lengths(960,969).0} else {
                                (960..969).flat_map(|column|groups.rows().iter().map(move |group|group[column].clone())).collect()
                            };
                            assert_eq!(rows.len(),243);std::hint::black_box(rows);
                            assert_eq!(groups.expanded.get().is_none(),bounded);
                        }
                        crate::util::thread_cpu_ns()-cpu
                    }));
                }
                let cpu: u64=threads.into_iter().map(|thread|thread.join().unwrap()).sum();
                (began.elapsed().as_secs_f64()*1000./8.,cpu as f64/1e6/(8*concurrency) as f64)
            };
            let (old,new)=if round%2==0 {(measure(false),measure(true))}else{let new=measure(true);(measure(false),new)};
            eprintln!("prefix_wave_descriptor concurrency={concurrency} round={round} iterations=8 full_rows=27648 wave_rows=243 original_wall_ms={:.6} candidate_wall_ms={:.6} original_cpu_ms={:.6} candidate_cpu_ms={:.6}",old.0,new.0,old.1,new.1);
        }
    }
    fn original_notice_pages(groups:&PrefixGroups,count:usize)->Vec<PageIdentity> {
        groups.pages(count).into_iter().collect::<std::collections::BTreeSet<_>>().into_iter().collect()
    }
    #[test]
    fn preload_notice_pages_preserve_sorted_identity_dedup_selection_and_expanded_fallback() {
        for seed in 0..96usize {
            let mut source=templates(1+seed%27);
            for (i,(page,key)) in source.iter_mut().enumerate() {
                // Keep every identity axis observable and exercise keys that
                // differ while the Notice's full PageIdentity is identical.
                page.parameter=format!("resource-{}",seed%3).into();
                page.revision=format!("revision-{}",seed%5).into();
                page.schema=format!("schema-{}",seed%7).into();
                page.component=format!("field-{}",i%4).into();page.page_id=(i+17) as u64;
                if i%2==1 {key.location.storage=crate::memory::StorageMedium::File {volume:"volume".into()};}
            }
            if source.len()>4 {source[4].0.parameter="resource-a".into();}
            if source.len()>5 {source[5].0.revision="revision-a".into();}
            if source.len()>6 {source[6].0.schema="schema-a".into();}
            let ids=vec![u64::MAX,7,0,7,19,1,u64::MAX,seed as u64];
            let groups=PrefixGroups::compact(source,ids);
            let expanded=PrefixGroups::expanded(groups.rows().clone());
            for count in [0,1,2,3,4,7,8,9,usize::MAX] {
                let expected=original_notice_pages(&groups,count);
                assert_eq!(groups.preload_pages(count),expected,"seed={seed} count={count}");
                assert_eq!(expanded.preload_pages(count),expected);
                assert!(expected.windows(2).all(|pair|pair[0]<pair[1]));
            }
        }
        // Heterogeneous expanded rows keep their original per-row IDs and
        // namespaces; they are never interpreted as a compact product.
        let mut rows=PrefixGroups::compact(templates(3),vec![9,1,5]).rows().clone();
        rows[1][0].0.parameter="other".into();rows[2][1].0.page_id=u64::MAX;
        let groups=PrefixGroups::expanded(rows);
        for count in [0,1,2,3,usize::MAX] {assert_eq!(groups.preload_pages(count),original_notice_pages(&groups,count));}
        let groups=PrefixGroups::compact(templates(3),vec![9,1,5]);
        assert_eq!(groups.preload_pages(1).iter().map(|p|p.page_id).collect::<Vec<_>>(),vec![9;3]);
        assert!(groups.expanded.get().is_none(),"notice construction must not expand rows");
    }
    #[test]
    fn checked_compact_selection_keeps_wire_and_descriptor_order() {
        let ids=vec![u64::MAX,7,0];
        let unique=PrefixGroups::compact_unique(templates(2),None,UniquePageIds::checked(ids.clone()).unwrap());
        let ordered=PrefixGroups::compact(templates(2),ids);
        assert_eq!(unique.column_wave_with_lengths(0,3).0,ordered.column_wave_with_lengths(0,3).0);
        assert_eq!(unique.pages(2),ordered.pages(2));
        assert_eq!(serde_json::to_value(PrefixPlan {groups:unique}).unwrap(),serde_json::to_value(PrefixPlan {groups:ordered}).unwrap());
        assert!(UniquePageIds::checked(vec![1,2,1]).is_err());
    }
    #[test]
    #[ignore="actual ordered Notice descriptor construction, exact old BTreeSet vs compact product; no IO"]
    fn preload_notice_pages_local_cost() {
        let concurrency=std::env::var("PRELOAD_NOTICE_CONCURRENCY").ok().map(|s|s.parse::<usize>().unwrap()).unwrap_or(1);
        assert!([1,8].contains(&concurrency));
        for (width,count) in [(2,128),(8,256),(27,960)] {
            for round in 0..7 {
                let measure=|candidate:bool| {
                    let ready=Arc::new(std::sync::Barrier::new(concurrency+1));
                    let start=Arc::new(std::sync::Barrier::new(concurrency+1));let mut threads=Vec::new();
                    for _ in 0..concurrency {let ready=ready.clone();let start=start.clone();
                        threads.push(std::thread::spawn(move|| {
                            // Each RPC request has independent namespace Arcs.
                            let ids=(0..count as u64).map(|id|id.wrapping_mul(0x9e3779b97f4a7c15)).rev().collect();
                            let groups=PrefixGroups::compact(templates(width),ids);
                            assert_eq!(groups.preload_pages(count),original_notice_pages(&groups,count));
                            ready.wait();start.wait();let cpu=crate::util::thread_cpu_ns();
                            for _ in 0..8 {let pages=if candidate {groups.preload_pages(count)}else{original_notice_pages(&groups,count)};
                                assert_eq!(pages.len(),width*count);std::hint::black_box(pages);}
                            assert!(groups.expanded.get().is_none());crate::util::thread_cpu_ns()-cpu
                        }));
                    }
                    ready.wait();let began=Instant::now();start.wait();
                    let cpu:u64=threads.into_iter().map(|thread|thread.join().unwrap()).sum();
                    (began.elapsed().as_secs_f64()*1000./8.,cpu as f64/1e6/(8*concurrency) as f64)
                };
                let (old,new)=if round%2==0 {(measure(false),measure(true))}else{let new=measure(true);(measure(false),new)};
                eprintln!("preload_notice_pages concurrency={concurrency} round={round} width={width} count={count} iterations=8 original_wall_ms={:.6} candidate_wall_ms={:.6} original_cpu_ms={:.6} candidate_cpu_ms={:.6}",old.0,new.0,old.1,new.1);
            }
        }
    }
    #[test]
    fn compact_prefix_has_identical_replay_bytes_and_fallback_rows() {
        for width in [1,2,8] {
            let compact=PrefixPlan {groups:PrefixGroups::compact(templates(width),vec![u64::MAX,7,0])};
            let bytes=serde_json::to_vec(&compact).unwrap();
            assert!(compact.groups.expanded.get().is_none(),"replay must preserve compact ownership");
            let expanded=PrefixPlan {groups:PrefixGroups::expanded(compact.groups.rows().clone())};
            assert_eq!(serde_json::to_vec(&expanded).unwrap(),bytes);
            assert_eq!(compact.groups.pages(2),expanded.groups.pages(2));
            assert_eq!(compact.groups.rows()[width-1][0].0.page_id,u64::MAX);
        }
    }
    #[test]
    #[ignore="explicit compact versus expanded prefix descriptor local cost"]
    fn compact_prefix_descriptor_local_cost() {
        let ids=(0..960u64).collect::<Vec<_>>();let templates=templates(27);
        for round in 0..7 {
            let measure=|compact:bool| {
                let began=Instant::now();let mut bytes=0;
                for _ in 0..32 {
                    let groups=if compact {PrefixGroups::compact(templates.clone(),ids.clone())} else {
                        PrefixGroups::expanded(templates.iter().map(|(template,key)|ids.iter().map(|id|{
                            let mut page=template.clone();page.page_id=*id;(page,key.clone())
                        }).collect()).collect())
                    };
                    let plan=PrefixPlan {groups};let encoded=serde_json::to_vec(&plan).unwrap();bytes=encoded.len();
                    std::hint::black_box(encoded);
                }
                (began.elapsed().as_secs_f64()*1000./32.,bytes)
            };
            let (expanded,compact)=if round%2==0 {(measure(false),measure(true))} else {let b=measure(true);(measure(false),b)};
            assert_eq!(expanded.1,compact.1);
            eprintln!("prefix_descriptor round={round} expanded_ms={:.6} compact_ms={:.6} bytes={}",expanded.0,compact.0,compact.1);
        }
    }
    #[test]
    #[ignore = "local production descriptor materialization cost, no IO"]
    fn prefix_retention_materialization_local_cost() {
        let ids=(0..1024u64).collect::<Vec<_>>();
        let groups=PrefixGroups::compact(templates(27),ids);
        for round in 0..7 {
            let began=Instant::now();
            for _ in 0..64 {
                let pages=groups.pages(usize::MAX);
                assert_eq!(pages.len(),27*1024);
                std::hint::black_box(pages);
            }
            eprintln!("prefix_retention_materialization round={round} pages={} materialize_ms={:.6}",
                27*1024,began.elapsed().as_secs_f64()*1000./64.);
        }
        assert!(groups.expanded.get().is_none());
    }

    #[test]
    #[ignore = "local production empty-consumer retention cost; no IO"]
    fn prefix_lazy_retention_local_cost() {
        use crate::global_param::metadata::ReplicaMetadata;
        let groups=PrefixGroups::compact(templates(27),(0..1024u64).collect());
        let store=Arc::new(crate::global_param::replicas::ReplicaStore::new(Arc::new(crate::global_param::local_transport::LocalTransport::default())));
        let scope=Arc::new(RequestScope::new(crate::lifecycle::OwnerToken {epoch:1,id:1},1,Arc::new(std::sync::atomic::AtomicBool::new(false))));
        let metadata=RedisMetadata::new_local("retention-local-cost").unwrap();
        for round in 0..7 {
            let measure=|lazy:bool| {
                let began=Instant::now();let mut calls=0;
                for _ in 0..64 {
                    if lazy {metadata.retain_request_pages_lazy(&scope,&store,27*1024,&mut ||{calls+=1;groups.pages(usize::MAX)}).unwrap();}
                    else {metadata.retain_request_pages(&scope,&store,&groups.pages(usize::MAX)).unwrap();}
                }
                assert_eq!(calls,0);began.elapsed().as_secs_f64()*1000./64.
            };
            let (eager,lazy)=if round%2==0 {(measure(false),measure(true))} else {let lazy=measure(true);(measure(false),lazy)};
            eprintln!("prefix_lazy_retention round={round} pages={} eager_ms={eager:.6} lazy_ms={lazy:.6}",27*1024);
        }
        assert!(groups.expanded.get().is_none());
    }
#[test]
fn existing_prefix_declaration_is_exact_and_compact() {
    let original=templates(2);let ids=vec![11,12,13];
    let compact=PrefixGroups::compact(original.clone(),ids.clone());
    assert!(compact.matches_declaration(&original,&ids));
    assert!(!compact.matches_declaration(&original,&ids[..2]));
    assert!(!compact.matches_declaration(&original[..1],&ids));
    assert!(!compact.matches_declaration(&original,&[12,11,13]));
    let mut changed=original.clone();changed[0].1.layout="other-layout".into();
    assert!(!compact.matches_declaration(&changed,&ids));
    let mut changed=original.clone();changed[0].0.revision="other-revision".into();
    assert!(!compact.matches_declaration(&changed,&ids));
    assert!(compact.expanded.get().is_none());
    let dense=PrefixGroups::expanded(compact.rows().clone());
    assert!(dense.matches_declaration(&original,&ids));
    assert!(!dense.matches_declaration(&original,&[11,12,14]));
}
#[test]
fn striped_dcp_prefix_groups_expose_unstriped_macro_boundary_for_both_ranks() {
    use crate::service::models::PageStripe;
    let tmpl = templates(2);
    // Standalone DCP rank 0 (even pages only): does not own boundary col 3, yet must
    // still resolve template page and query unstriped boundary page_id=103 in Redis.
    let rank0 = PrefixGroups::compact_unique(
        tmpl.clone(),
        Some(vec![PageStripe { stride: 2, first: 0 }; 2]),
        UniquePageIds::checked(vec![100, 101, 102, 103]).unwrap(),
    );
    assert!(rank0.first_template_page().is_some());
    assert!(rank0.column_items(3).is_empty());
    assert_eq!(
        rank0.column_templates_unstriped(3).iter().map(|p| p.page_id).collect::<Vec<_>>(),
        vec![103, 103]
    );
    // Standalone DCP rank 1 (odd pages only): does not own col 0, yet must still
    // resolve template page (for effective_macro_pages_for) and boundary col 3.
    let rank1 = PrefixGroups::compact_unique(
        tmpl,
        Some(vec![PageStripe { stride: 2, first: 1 }; 2]),
        UniquePageIds::checked(vec![100, 101, 102, 103]).unwrap(),
    );
    assert!(rank1.column_items(0).is_empty());
    assert!(rank1.first_template_page().is_some());
    assert_eq!(
        rank1.column_templates_unstriped(3).iter().map(|p| p.page_id).collect::<Vec<_>>(),
        vec![103, 103]
    );
}

#[test]
fn reclaim_capacity_never_reports_sufficient_when_targets_already_had_slots() {
    use crate::global_param::{
        local_transport::LocalTransport,
        replicas::ReplicaStore,
        request_refs::GlobalRequestRefs,
        transfers::{PhysicalTransfers, TransferLimits},
    };
    use crate::memory::Location;
    let backend = Arc::new(LocalTransport::default());
    let target_loc = Location {
        endpoint: "local".into(),
        epoch: 1,
        pool: "target".into(),
        storage: crate::memory::StorageMedium::Host { numa: None, pinned: false },
    };
    let staging_loc = Location {
        endpoint: "local".into(),
        epoch: 1,
        pool: "staging".into(),
        storage: crate::memory::StorageMedium::Host { numa: None, pinned: false },
    };
    backend.register_location(target_loc.clone(), 4, 64).unwrap();
    backend.register_location(staging_loc.clone(), 1, 64).unwrap();
    let store = Arc::new(ReplicaStore::new(backend.clone()));
    let metadata = Arc::new(RedisMetadata::new_local("prefix-reclaim-test").unwrap());
    let refs = Arc::new(GlobalRequestRefs::new(1, 1024, store.clone()).unwrap());
    let scheduler = PhysicalTransfers::new(
        1,
        store.clone(),
        TransferLimits {
            workers: 1,
            capacity: 8,
            reserved_demand: 2,
            max_records: 32,
            max_active_bytes: 4096,
            aging_ms: 100,
        },
    )
    .unwrap();
    let scope = Arc::new(RequestScope::new(
        crate::lifecycle::OwnerToken { epoch: 1, id: 1 },
        1,
        Arc::new(std::sync::atomic::AtomicBool::new(false)),
    ));
    let target_key = ReplicaKey { layout: "dst".into(), location: target_loc.clone() };
    let page = PageIdentity {
        parameter: "kv".into(),
        revision: "r".into(),
        schema: "s".into(),
        component: "k".into(),
        page_id: 1,
    };
    struct StagingMaterializer(Location);
    impl SequenceMaterializer for StagingMaterializer {
        fn capacity_tickets(
            &self,
            events: &crate::memory::CapacityEvents,
            _pages: &[SequencePageTarget],
        ) -> Option<Vec<CapacityTicket>> {
            Some(vec![events.ticket(&self.0)?])
        }
        fn begin(
            &self,
            _scope: Arc<RequestScope>,
            _pages: Vec<SequencePageTarget>,
        ) -> MaterializerFuture<'_, Box<dyn SequenceMaterialization>> {
            Box::pin(async { Err(DataFlowError::Capacity("staging full".into())) })
        }
    }
    let pending = scheduler.prepare_prefix_work(
        scope,
        PrefixGroups::expanded(vec![vec![(page.clone(), target_key.clone())]]),
        None,
        false,
        false,
        refs,
        metadata,
        Some(Arc::new(StagingMaterializer(staging_loc.clone()))),
    );
    let WorkPlan::Prefix(work) = pending.plan else { unreachable!() };
    omni_native_runtime::task::block_on(async {
        {
            let mut state = work.state.lock().await;
            state.initialized = true;
            state.pages.push(SequencePageTarget {
                page,
                sources: vec![],
                target: target_key,
                valid_bytes: None,
            });
        }
        let (tickets, sufficient, was_target_short) = work.reclaim_capacity(&scheduler.shared).await.unwrap();
        assert!(
            !sufficient,
            "reclaim_capacity must not return sufficient=true when target pools already had slots before reclaim"
        );
        assert!(!was_target_short, "target pool was already sufficient; staging was the bottleneck");
        assert!(
            tickets.iter().any(|t| t.location() == Some(&staging_loc)),
            "reclaim_capacity must include materializer staging capacity ticket"
        );
        let (refreshed_tickets, refreshed_sufficient) =
            work.refresh_capacity_wait_tickets(&scheduler.shared, was_target_short).await;
        assert!(
            !refreshed_sufficient,
            "refresh_capacity_wait_tickets must not spin with sufficient=true when staging was the bottleneck"
        );
        assert!(
            refreshed_tickets.iter().any(|t| t.location() == Some(&staging_loc)),
            "refresh_capacity_wait_tickets must preserve materializer staging capacity ticket"
        );
    });
}

#[test]
fn hisparse_selective_sparse_and_in_place_host_match_and_install_noncontiguous_columns() {
    use crate::transport::Transport;
    use crate::global_param::{
        local_transport::LocalTransport,
        policy::MatchPolicy,
        replicas::ReplicaStore,
        request_refs::GlobalRequestRefs,
        tier_cost::{MatchContinuity, ResidencyPlacement},
        transfers::{PhysicalTransfers, TransferLimits},
    };
    use crate::memory::{Location, StorageMedium};
    let backend = Arc::new(LocalTransport::for_endpoint("master:4000", 1).unwrap());
    let binding = crate::memory::CopyBackingBinding {
        deployment_id: "dep".into(),
        group_id: "grp".into(),
        layout_id: "full".into(),
        master_endpoint: "master:4000".into(),
        master_epoch: 1,
    };
    let gpu_key = ReplicaKey {
        layout: "full".into(),
        location: Location {
            endpoint: "node-a:4000".into(),
            epoch: 2,
            pool: "gpu0".into(),
            storage: StorageMedium::Device { device: 0 },
        },
    };
    let host_key = ReplicaKey {
        layout: "full".into(),
        location: Location {
            endpoint: "node-a:4000".into(),
            epoch: 2,
            pool: "host0".into(),
            storage: StorageMedium::Host { numa: None, pinned: true },
        },
    };
    backend.register_remote_slots(gpu_key.location.clone(), 8, 64, binding.clone()).unwrap();
    backend.register_remote_slots(host_key.location.clone(), 8, 64, binding).unwrap();
    let store = Arc::new(ReplicaStore::new(backend.clone()));
    store.set_parameter_match_policy(
        "kv",
        MatchPolicy {
            continuity: MatchContinuity::SelectiveSparse,
            placement: ResidencyPlacement::InPlaceLocalHostOrDevice,
            ..Default::default()
        },
    );
    let mk = |pid: u64| PageIdentity {
        parameter: "kv".into(),
        revision: "r1".into(),
        schema: "s1".into(),
        component: "k".into(),
        page_id: pid,
    };
    omni_native_runtime::task::block_on(async {
        // GPU holds P10, P12; Host holds P13; P11 is absent everywhere.
        let a10 = backend.allocate_replicas(&gpu_key.location, 64, 1).unwrap().remove(0);
        let a12 = backend.allocate_replicas(&gpu_key.location, 64, 1).unwrap().remove(0);
        let a13 = backend.allocate_replicas(&host_key.location, 64, 1).unwrap().remove(0);
        drop(store.adopt_completed_local(&[(mk(10), gpu_key.clone(), a10)], |_| {}).await.unwrap());
        drop(store.adopt_completed_local(&[(mk(12), gpu_key.clone(), a12)], |_| {}).await.unwrap());
        drop(store.adopt_completed_local(&[(mk(13), host_key.clone(), a13)], |_| {}).await.unwrap());

        let metadata = Arc::new(RedisMetadata::new_local("hisparse-prefix-test").unwrap());
        let refs = Arc::new(GlobalRequestRefs::new(1, 1024, store.clone()).unwrap());
        let scheduler = PhysicalTransfers::new(
            1,
            store.clone(),
            TransferLimits {
                workers: 1,
                capacity: 8,
                reserved_demand: 2,
                max_records: 32,
                max_active_bytes: 1 << 20,
                aging_ms: 100,
            },
        )
        .unwrap();
        let owner = scheduler.open_owner().unwrap();
        let closed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        refs.bind_owner(owner, closed.clone()).unwrap();
        let scope = Arc::new(RequestScope::new(owner, 1, closed));
        let pending = scheduler
            .prepare_compact_prefix_work_striped(
                scope.clone(),
                vec![(mk(0), gpu_key.clone())],
                None,
                vec![10, 11, 12, 13],
                None,
                false,
                refs.clone(),
                metadata,
                None,
            )
            .unwrap();
        let WorkPlan::Prefix(work) = pending.plan else { unreachable!() };
        let mut state = work.state.lock().await;
        work.discover_relaxed(&scheduler.shared, &mut state).await.unwrap();
        assert_eq!(state.count, 3, "SelectiveSparse must match P10, P12 (GPU) + P13 (in-place Host)");
        assert_eq!(state.matched_columns.as_deref(), Some(&[0usize, 2, 3][..]));
        assert!(state.pages.is_empty(), "InPlaceLocalHostOrDevice must not schedule GPU copy for P13");
        // Verify sparse install into GlobalRequestRefs accepts both GPU and in-place Host leases!
        let cols: Vec<Vec<PageRef>> = state
            .matched_columns
            .as_ref()
            .unwrap()
            .iter()
            .map(|&c| work.groups.column_items(c))
            .collect();
        let installed = refs
            .acquire_striped_prefix_with_sources(&scope, &cols, &state.local)
            .unwrap();
        assert_eq!(installed, 3);
        // Verify SelectiveSparse did NOT invent a false P10 -> P12 parent edge in PrefixTopology!
        let ns = crate::global_param::replicas::prefix_topology::PrefixNamespace::new(
            "kv".into(),
            "r1".into(),
            "s1".into(),
        );
        assert!(
            store.prefix_topology().can_evict_fine_page(
                &ns,
                10,
                &gpu_key.location,
                false,
                crate::global_param::tier_cost::TierEvictionPolicy::PrefixTailOnly,
            ),
            "SelectiveSparse must not create synthetic parent edge P10 -> P12"
        );
    });
}

#[test]
fn prefix_cost_cutoff_trims_slow_local_file_tail_and_100pct_local_hit_refreshes_topology() {
    use crate::core::layout::{Codec, DType, LayoutSpec, TensorSchema};
    use crate::global_param::{
        local_transport::LocalTransport,
        policy::MatchPolicy,
        replicas::ReplicaStore,
        request_refs::GlobalRequestRefs,
        tier_cost::{PrefixCostConfig, RecomputeCostModel, TierTransferCost},
        transfers::{PhysicalTransfers, TransferLimits},
    };
    use crate::memory::{Location, StorageMedium};
    let backend = Arc::new(LocalTransport::default());
    let ssd_dir = tempfile::tempdir().unwrap();
    let gpu_key = ReplicaKey {
        layout: "full".into(),
        location: Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "gpu0".into(),
            storage: StorageMedium::Host { numa: None, pinned: false },
        },
    };
    let ssd_key = ReplicaKey {
        layout: "full".into(),
        location: Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "ssd0".into(),
            storage: StorageMedium::File { volume: "nvme0".into() },
        },
    };
    backend.register_location(gpu_key.location.clone(), 8, 64).unwrap();
    backend
        .register_temporary_file_location(
            ssd_key.location.clone(),
            ssd_dir.path(),
            8,
            64,
            crate::memory::FileDurability::Buffered,
        )
        .unwrap();
    let metadata = Arc::new(RedisMetadata::new_local("prefix-cost-cutoff-test").unwrap());
    let store = Arc::new(ReplicaStore::new(backend.clone()));
    let spec = LayoutSpec {
        version: 2,
        sub_axes: vec![vec!["k".into()]],
        slice_axes: vec![vec!["h0".into()]],
        tensor: TensorSchema {
            page_size: 16,
            mid_shape: vec![],
            post_shape: vec![2],
            dtype: DType::Bf16,
            dummy_prefix_rows: 0,
            sliding_window: None,
        },
        codec: Codec::L1Block {},
    };
    store.register_component_layout("full".into(), "k".into(), spec).unwrap();
    let mut cost_cfg = PrefixCostConfig::default();
    cost_cfg.enabled = true;
    cost_cfg.default_page_tokens = 16;
    cost_cfg.local_file = TierTransferCost {
        enabled: true,
        fixed_overhead_us: 5_000.0,
        per_mb_us: 5_000.0,
        min_gain_pages: 0,
    };
    cost_cfg.recompute = RecomputeCostModel {
        fixed_overhead_us: 0.0,
        us_per_token: 2.0,
        us_per_ktoken_sq: 0.0,
    };
    store.set_parameter_match_policy(
        "kv",
        MatchPolicy {
            prefix_cost: cost_cfg,
            ..Default::default()
        },
    );
    let mk = |pid: u64| PageIdentity {
        parameter: "kv".into(),
        revision: "r1".into(),
        schema: "s1".into(),
        component: "k".into(),
        page_id: pid,
    };
    omni_native_runtime::task::block_on(async {
        for pid in [20u64, 21] {
            drop(store.initialize(&mk(pid), &gpu_key, &[pid as u8; 64]).await.unwrap());
        }
        for pid in [22u64, 23] {
            drop(store.initialize(&mk(pid), &ssd_key, &[pid as u8; 64]).await.unwrap());
        }
        let refs = Arc::new(GlobalRequestRefs::new(1, 1024, store.clone()).unwrap());
        let scheduler = PhysicalTransfers::new(
            1,
            store.clone(),
            TransferLimits {
                workers: 1,
                capacity: 8,
                reserved_demand: 2,
                max_records: 32,
                max_active_bytes: 1 << 20,
                aging_ms: 100,
            },
        )
        .unwrap();
        let owner = scheduler.open_owner().unwrap();
        let closed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        refs.bind_owner(owner, closed.clone()).unwrap();
        let scope = Arc::new(RequestScope::new(owner, 1, closed));

        // 1. require_complete = false: slow LocalFile tail [22, 23] is trimmed!
        let pending_trim = scheduler
            .prepare_compact_prefix_work_striped(
                scope.clone(),
                vec![(mk(0), gpu_key.clone())],
                None,
                vec![20, 21, 22, 23],
                None,
                false,
                refs.clone(),
                metadata.clone(),
                None,
            )
            .unwrap();
        let WorkPlan::Prefix(work_trim) = pending_trim.plan else { unreachable!() };
        let mut state_trim = work_trim.state.lock().await;
        work_trim.discover_relaxed(&scheduler.shared, &mut state_trim).await.unwrap();
        assert_eq!(state_trim.count, 2, "unprofitable slow LocalFile tail must be trimmed");
        assert!(state_trim.pages.is_empty());

        // 2. require_complete = true: MUST keep full 4 columns without trimming!
        let pending_req = scheduler
            .prepare_compact_prefix_work_striped(
                scope.clone(),
                vec![(mk(0), gpu_key.clone())],
                None,
                vec![20, 21, 22, 23],
                None,
                true,
                refs.clone(),
                metadata.clone(),
                None,
            )
            .unwrap();
        let WorkPlan::Prefix(work_req) = pending_req.plan else { unreachable!() };
        let mut state_req = work_req.state.lock().await;
        // Materializer is None so discover_relaxed returns NotFound AFTER selecting all 4 columns,
        // or we verify selection succeeded up to materializer prepare.
        let req_res = work_req.discover_relaxed(&scheduler.shared, &mut state_req).await;
        assert!(matches!(req_res, Err(DataFlowError::NotFound(_))));
        assert_eq!(state_req.count, 4, "require_complete=true must preserve all 4 columns");
        assert_eq!(state_req.pages.len(), 2);

        // 3. 100% local hit on [20, 21] must still refresh PrefixTopology touched timestamp!
        let ns = crate::global_param::replicas::prefix_topology::PrefixNamespace::new(
            "kv".into(),
            "r1".into(),
            "s1".into(),
        );
        let before = store.prefix_topology().node_touched_and_depth(&ns, 20).unwrap().0;
        std::thread::sleep(std::time::Duration::from_millis(2));
        let pending_full = scheduler
            .prepare_compact_prefix_work_striped(
                scope,
                vec![(mk(0), gpu_key.clone())],
                None,
                vec![20, 21],
                None,
                false,
                refs,
                metadata,
                None,
            )
            .unwrap();
        let WorkPlan::Prefix(work_full) = pending_full.plan else { unreachable!() };
        let mut state_full = work_full.state.lock().await;
        work_full.discover_relaxed(&scheduler.shared, &mut state_full).await.unwrap();
        assert_eq!(state_full.count, 2);
        let after = store.prefix_topology().node_touched_and_depth(&ns, 20).unwrap().0;
        assert!(after > before, "100% local prefix hit must refresh PrefixTopology touched timestamp");
    });
}

#[test]
fn local_fine_to_remote_macro_handoff_excludes_dead_dynamic_source_and_clears_queried_boundaries() {
    use crate::core::layout::{Codec, DType, LayoutSpec, TensorSchema};
    use crate::global_param::{
        local_transport::LocalTransport,
        metadata::redis::PublishedReplica,
        replicas::{macro_page::MacroPagePolicy, ReplicaStore},
        request_refs::GlobalRequestRefs,
        transfers::{PhysicalTransfers, TransferLimits},
    };
    use crate::memory::{Location, StorageMedium};
    let backend = Arc::new(LocalTransport::default());
    let local_key = ReplicaKey {
        layout: "full".into(),
        location: Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "l1_0".into(),
            storage: StorageMedium::Host { numa: None, pinned: false },
        },
    };
    let remote_dead_key = ReplicaKey {
        layout: "full".into(),
        location: Location {
            endpoint: "remote-dead:4000".into(),
            epoch: 9,
            pool: "gpu0".into(),
            storage: StorageMedium::Device { device: 0 },
        },
    };
    backend.register_location(local_key.location.clone(), 8, 64).unwrap();
    let store = Arc::new(ReplicaStore::new(backend.clone()));
    store.set_macro_page_policy(MacroPagePolicy::with_macro_pages(4).unwrap());
    let spec = LayoutSpec {
        version: 2,
        sub_axes: vec![vec!["k".into()]],
        slice_axes: vec![vec!["h0".into()]],
        tensor: TensorSchema {
            page_size: 16,
            mid_shape: vec![],
            post_shape: vec![2],
            dtype: DType::Bf16,
            dummy_prefix_rows: 0,
            sliding_window: None,
        },
        codec: Codec::L1Block {},
    };
    store.register_component_layout("full".into(), "k".into(), spec).unwrap();
    let mk = |pid: u64| PageIdentity {
        parameter: "kv".into(),
        revision: "r1".into(),
        schema: "s1".into(),
        component: "k".into(),
        page_id: pid,
    };
    omni_native_runtime::task::block_on(async {
        // Local holds only fine prefix [30, 31] (< K=4); boundary 33 would come from remote macro.
        drop(store.initialize(&mk(30), &local_key, &[30u8; 64]).await.unwrap());
        drop(store.initialize(&mk(31), &local_key, &[31u8; 64]).await.unwrap());
        let metadata = Arc::new(RedisMetadata::new_local("macro-handoff-test").unwrap());
        let refs = Arc::new(GlobalRequestRefs::new(1, 1024, store.clone()).unwrap());
        let scheduler = PhysicalTransfers::new(
            1,
            store.clone(),
            TransferLimits {
                workers: 1,
                capacity: 8,
                reserved_demand: 2,
                max_records: 32,
                max_active_bytes: 1 << 20,
                aging_ms: 100,
            },
        )
        .unwrap();
        let owner = scheduler.open_owner().unwrap();
        let closed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        refs.bind_owner(owner, closed.clone()).unwrap();
        let scope = Arc::new(RequestScope::new(owner, 1, closed));
        let pending = scheduler
            .prepare_compact_prefix_work_striped(
                scope,
                vec![(mk(0), local_key.clone())],
                None,
                vec![30, 31, 32, 33],
                None,
                false,
                refs,
                metadata,
                None,
            )
            .unwrap();
        let WorkPlan::Prefix(work) = pending.plan else { unreachable!() };
        let mut state = work.state.lock().await;
        // Simulate a failed dynamic macro pull on interior page 32 with queried boundary 33.
        let dead_dynamic = PublishedReplica {
            id: PublishedReplica::id_for(&remote_dead_key).unwrap(),
            provider: "remote-dead:4000".into(),
            epoch: "9".into(),
            layout: "full".into(),
            generation: "0".into(),
            slot: "0".into(),
            bytes: "64".into(),
            state: "ready".into(),
        };
        state.queried_macro_boundaries.push(mk(33));
        state.pages.push(SequencePageTarget {
            page: mk(32),
            sources: vec![dead_dynamic.clone()],
            target: local_key.clone(),
            valid_bytes: None,
        });
        let rescheduled = work
            .try_schedule_rediscover(
                &mut state,
                &DataFlowError::Stale("remote dynamic macro-derived fine page absent".into()),
                "io",
                false,
            )
            .await
            .unwrap();
        assert!(rescheduled);
        assert!(state.queried_macro_boundaries.is_empty(), "rediscover must clear queried macro boundaries after invalidation");
        assert!(
            state.excluded_sources.contains(&(
                dead_dynamic.provider.clone(),
                dead_dynamic.epoch.clone(),
                dead_dynamic.id.clone(),
            )),
            "failed dynamic remote macro source must be excluded on rediscover"
        );
        // Rediscover now stops cleanly at local fine prefix [30, 31] and registers full macro template [30..=33].
        work.discover_relaxed(&scheduler.shared, &mut state).await.unwrap();
        assert_eq!(state.count, 2);
        assert_eq!(
            store
                .macro_directory()
                .full_block_template_for_boundary(
                    &crate::global_param::replicas::macro_page::MacroNamespace::new(
                        "kv".into(),
                        "r1".into(),
                        "s1".into(),
                    ),
                    33,
                )
                .map(|(f, _)| f),
            Some(vec![30, 31, 32, 33]),
            "local->remote handoff must register complete macro template for subsequent mirror-mount"
        );
    });
}

#[test]
fn prefix_signature_distinguishes_divergent_long_prompts_sharing_short_system_prefix() {
    use crate::memory::{Location, StorageMedium};
    let key = ReplicaKey {
        layout: "full".into(),
        location: Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "gpu0".into(),
            storage: StorageMedium::Host { numa: None, pinned: false },
        },
    };
    let template = PageIdentity {
        parameter: "kv".into(),
        revision: "r1".into(),
        schema: "s1".into(),
        component: "k".into(),
        page_id: 0,
    };
    let mk_groups = |ids: Vec<u64>| {
        PhysicalTransfers::compact_prefix_groups(vec![(template.clone(), key.clone())], None, ids).unwrap()
    };
    let mut doc_a: Vec<u64> = (1..=4).collect();
    doc_a.extend(100..150);
    let mut doc_a_q2 = doc_a.clone();
    *doc_a_q2.last_mut().unwrap() = 9999;
    let mut doc_b: Vec<u64> = (1..=4).collect();
    doc_b.extend(200..250);
    assert_eq!(
        mk_groups(doc_a.clone()).leading_page_signature(),
        mk_groups(doc_a_q2).leading_page_signature(),
        "same long document with different final tail page should share footprint signature"
    );
    assert_ne!(
        mk_groups(doc_a).leading_page_signature(),
        mk_groups(doc_b).leading_page_signature(),
        "distinct long documents sharing only a 4-page system prompt must not collide"
    );
}

#[test]
fn blocked_wait_tickets_wakes_on_reclaim_progress_even_when_available_is_zero() {
    use crate::global_param::local_transport::LocalTransport;
    use crate::global_param::request_refs::GlobalRequestRefs;
    use crate::memory::{Location, StorageMedium};
    use crate::Transport;

    let backend = Arc::new(LocalTransport::default());
    let loc = Location {
        endpoint: "local".into(),
        epoch: 1,
        pool: "sat-pool".into(),
        storage: StorageMedium::Host { numa: None, pinned: false },
    };
    backend.register_location(loc.clone(), 2, 64).unwrap();
    // Occupy all 2 slots so available == 0.
    let _a = backend.allocate_replica(&loc, 64).unwrap();
    let _b = backend.allocate_replica(&loc, 64).unwrap();
    assert_eq!(backend.pool_usage(&loc).unwrap().available, 0);

    let store = Arc::new(ReplicaStore::new(backend.clone()));
    let refs = Arc::new(GlobalRequestRefs::new(1, 16, store.clone()).unwrap());
    let metadata = Arc::new(RedisMetadata::new_local("reclaim-wake-test").unwrap());
    let scheduler = PhysicalTransfers::new(
        1,
        store.clone(),
        TransferLimits {
            workers: 1,
            capacity: 32,
            reserved_demand: 1,
            max_records: 64,
            max_active_bytes: 4096,
            aging_ms: 100,
        },
    )
    .unwrap();
    let owner = scheduler.open_owner().unwrap();
    let scope = scheduler.request_scopes(&[(owner, 1)]).unwrap().remove(0);
    let key = ReplicaKey { layout: "full".into(), location: loc.clone() };
    let template = PageIdentity {
        parameter: "kv".into(),
        revision: "r1".into(),
        schema: "s1".into(),
        component: "k".into(),
        page_id: 0,
    };
    let groups = PhysicalTransfers::compact_prefix_groups(vec![(template, key)], None, vec![1]).unwrap();
    let pending = scheduler.prepare_prefix_work(scope, groups, None, false, false, refs, metadata, None);
    let WorkPlan::Prefix(work) = &pending.plan else { unreachable!() };

    // Snapshot reclaim_ticket before any reader drop: work stays parked while unchanged.
    let ticket = scheduler.shared.events.reclaim_ticket(&loc);
    assert!(ticket.is_some());
    work.blocked_needs.lock().insert(loc.clone(), (1, ticket));
    assert!(
        work.blocked_wait_tickets(&scheduler.shared).is_some(),
        "must stay parked while available == 0 and no reclaimability progress occurred"
    );

    // Simulate a reader releasing its pin on this saturated pool (available STILL 0!).
    scheduler.shared.events.reclaimable(std::slice::from_ref(&loc));
    assert_eq!(backend.pool_usage(&loc).unwrap().available, 0);
    assert!(
        work.blocked_wait_tickets(&scheduler.shared).is_none(),
        "must wake up as soon as reclaimability advances so reclaim_capacity can evict idle pages"
    );
}

#[test]
fn cold_non_complete_prefix_discovery_never_broadcasts_live_mm_endpoints_while_require_complete_is_bounded() {
    use crate::global_param::local_transport::LocalTransport;
    use crate::global_param::replicas::macro_page::MacroPagePolicy;
    use crate::global_param::request_refs::GlobalRequestRefs;
    use crate::memory::{Location, StorageMedium};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingPeerLookup {
        calls: AtomicUsize,
        probed_peers: parking_lot::Mutex<Vec<Vec<String>>>,
        answer_peer: String,
        answer_row: crate::global_param::metadata::redis::PublishedReplica,
    }
    impl crate::global_param::transfers::PeerPageLookup for CountingPeerLookup {
        fn lookup_peer_pages<'a>(
            &'a self,
            peers: Vec<String>,
            _parameter: String,
            _revision: String,
            _schema: String,
            components: Vec<String>,
            page_ids: Vec<u64>,
        ) -> std::pin::Pin<
            Box<
                dyn std::future::Future<
                        Output = Result<
                            HashMap<(Arc<str>, u64), Vec<crate::global_param::metadata::redis::PublishedReplica>>,
                        >,
                    > + Send
                    + 'a,
            >,
        > {
            self.calls.fetch_add(1, Ordering::AcqRel);
            self.probed_peers.lock().push(peers.clone());
            let hit = peers.iter().any(|p| p == &self.answer_peer);
            let row = self.answer_row.clone();
            Box::pin(async move {
                let mut out = HashMap::new();
                if hit {
                    for comp in components {
                        let c: Arc<str> = comp.into();
                        for &pid in &page_ids {
                            out.insert((c.clone(), pid), vec![row.clone()]);
                        }
                    }
                }
                Ok(out)
            })
        }
    }

    omni_native_runtime::task::block_on(async {
        let server = super::prefix_redis_fixture::Server::new();
        let meta = Arc::new(
            RedisMetadata::new(&server.url, "prefix-bounded-fallback", 1, Duration::from_secs(2)).unwrap(),
        );
        for idx in 0..40u32 {
            meta.heartbeat_mm(&format!("10.9.0.{}:41001", idx + 1), 1, 60_000)
                .await
                .unwrap();
        }
        let backend = Arc::new(LocalTransport::default());
        let loc = Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "gpu0".into(),
            storage: StorageMedium::Host { numa: None, pinned: false },
        };
        backend.register_location(loc.clone(), 16, 64).unwrap();
        let store = Arc::new(ReplicaStore::with_metadata(backend, Some(meta.clone())));
        store.set_macro_page_policy(MacroPagePolicy::with_macro_pages(4).unwrap());
        let target_key = ReplicaKey { location: loc, layout: "kv_full".into() };
        let template = PageIdentity {
            parameter: "kv".into(),
            revision: "r".into(),
            schema: "s".into(),
            component: "k".into(),
            page_id: 0,
        };
        meta.configure(&template, vec!["kv_full".into()], vec![vec!["kv_full".into()]])
            .await
            .unwrap();
        let layout_spec = crate::core::layout::LayoutSpec {
            version: 2,
            sub_axes: vec![vec!["k".into()]],
            slice_axes: vec![vec!["h0".into()]],
            tensor: crate::core::layout::TensorSchema {
                page_size: 16,
                mid_shape: vec![],
                post_shape: vec![2],
                dtype: crate::core::layout::DType::Bf16,
                dummy_prefix_rows: 0,
                sliding_window: None,
            },
            codec: crate::core::layout::Codec::L1Block {},
        };
        store
            .register_component_layout("kv_full".into(), "k".into(), layout_spec)
            .unwrap();
        let answer_row = crate::global_param::metadata::redis::PublishedReplica {
            id: "peer_hit_rep".into(),
            provider: "10.9.0.1:41001".into(),
            epoch: "1".into(),
            layout: "kv_full".into(),
            generation: "1".into(),
            slot: "0".into(),
            bytes: "64".into(),
            state: "ready".into(),
        };
        let lookup = Arc::new(CountingPeerLookup {
            calls: AtomicUsize::new(0),
            probed_peers: parking_lot::Mutex::new(Vec::new()),
            answer_peer: "10.9.0.1:41001".into(),
            answer_row,
        });
        let scheduler = PhysicalTransfers::new(
            1,
            store.clone(),
            TransferLimits {
                workers: 1,
                capacity: 32,
                reserved_demand: 1,
                max_records: 64,
                max_active_bytes: 16 * 1024,
                aging_ms: 100,
            },
        )
        .unwrap();
        scheduler.bind_peer_page_lookup(lookup.clone());
        let refs = Arc::new(GlobalRequestRefs::new(1, 16, store.clone()).unwrap());
        let owner = scheduler.open_owner().unwrap();

        // 1. Ordinary cold sub-macro request (`require_complete = false`): ZERO broadcasts.
        let scope_cold = scheduler.request_scopes(&[(owner, 1)]).unwrap().remove(0);
        let groups_cold =
            PhysicalTransfers::compact_prefix_groups(vec![(template.clone(), target_key.clone())], None, vec![101, 102])
                .unwrap();
        let pending_cold = scheduler.prepare_prefix_work(scope_cold, groups_cold, None, false, false, refs.clone(), meta.clone(), None);
        let WorkPlan::Prefix(work_cold) = &pending_cold.plan else { unreachable!() };
        let mut state_cold = work_cold.state.lock().await;
        work_cold
            .discover_relaxed(&scheduler.shared, &mut state_cold)
            .await
            .unwrap();
        assert_eq!(state_cold.count, 0);
        assert_eq!(
            lookup.calls.load(Ordering::Acquire),
            0,
            "ordinary cold sub-macro request must never broadcast LookupPages to live_mm_endpoints"
        );

        // 2. PD Decode handoff (`require_complete = true`): bounded wave + early-stop on wave 1.
        let scope_pd = scheduler.request_scopes(&[(owner, 2)]).unwrap().remove(0);
        let groups_pd =
            PhysicalTransfers::compact_prefix_groups(vec![(template, target_key)], None, vec![201, 202]).unwrap();
        let pending_pd = scheduler.prepare_prefix_work(scope_pd, groups_pd, None, true, false, refs, meta, None);
        let WorkPlan::Prefix(work_pd) = &pending_pd.plan else { unreachable!() };
        let mut state_pd = work_pd.state.lock().await;
        let pd_res = work_pd.discover_relaxed(&scheduler.shared, &mut state_pd).await;
        assert!(
            matches!(pd_res, Err(DataFlowError::NotFound(_))),
            "expected materializer-absent NotFound after wave-1 selection, got {pd_res:?}"
        );
        assert_eq!(state_pd.count, 2, "require_complete PD handoff must recover sub-macro pages from wave 1");
        assert_eq!(
            lookup.calls.load(Ordering::Acquire),
            1,
            "fallback lookup must early-stop after wave 1 covers all missing pages"
        );
        let batches = lookup.probed_peers.lock();
        assert!(
            batches[0].len() <= crate::global_param::limits::PEER_FALLBACK_LOOKUP_WAVE_PEERS,
            "each fallback wave must be bounded to PEER_FALLBACK_LOOKUP_WAVE_PEERS"
        );
    });
}

#[test]
fn prefix_capacity_park_refreshes_reclaim_ticket_after_dropping_local_pins() {
    use crate::global_param::local_transport::LocalTransport;
    use crate::global_param::request_refs::GlobalRequestRefs;
    use crate::global_param::transfers::{TierMaintenance, TierPolicy};
    use crate::memory::{Location, StorageMedium};
    use crate::Transport as _;

    omni_native_runtime::task::block_on(async {
        let backend = Arc::new(LocalTransport::default());
        let hot_loc = Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "gpu-full".into(),
            storage: StorageMedium::Host { numa: None, pinned: false },
        };
        let cold_loc = Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "cold-tier".into(),
            storage: StorageMedium::Host { numa: None, pinned: false },
        };
        backend.register_location(hot_loc.clone(), 4, 64).unwrap();
        backend.register_location(cold_loc.clone(), 8, 64).unwrap();
        let hot_key = ReplicaKey { layout: "full".into(), location: hot_loc.clone() };
        let cold_key = ReplicaKey { layout: "full".into(), location: cold_loc.clone() };
        let store = Arc::new(ReplicaStore::new(backend.clone()));
        let mk_page = |pid: u64| PageIdentity {
            parameter: "kv".into(),
            revision: "r1".into(),
            schema: "s1".into(),
            component: "k".into(),
            page_id: pid,
        };
        for pid in 1..=4 {
            drop(store.initialize(&mk_page(pid), &hot_key, &[pid as u8; 64]).await.unwrap());
        }
        assert_eq!(backend.pool_usage(&hot_loc).unwrap().available, 0);

        let refs = Arc::new(GlobalRequestRefs::new(1, 16, store.clone()).unwrap());
        let metadata = Arc::new(RedisMetadata::new_local("prefix-self-wake-test").unwrap());
        let scheduler = PhysicalTransfers::new(
            1,
            store.clone(),
            TransferLimits {
                workers: 1,
                capacity: 32,
                reserved_demand: 1,
                max_records: 64,
                max_active_bytes: 16 * 1024,
                aging_ms: 100,
            },
        )
        .unwrap();
        let tiers = Arc::new(
            TierMaintenance::new(vec![TierPolicy {
                watermark_enabled: true,
                source: hot_key.clone(),
                target: cold_key.clone(),
                high_percent: 90,
                low_percent: 50,
                batch_pages: 4,
            }])
            .unwrap(),
        );
        scheduler.bind_tier_maintenance(&tiers);

        let owner = scheduler.open_owner().unwrap();
        let scope = scheduler.request_scopes(&[(owner, 7)]).unwrap().remove(0);
        let template = mk_page(0);
        let groups = PhysicalTransfers::compact_prefix_groups(
            vec![(template, hot_key.clone())],
            None,
            vec![1, 2, 10, 11],
        )
        .unwrap();
        let mut pending = scheduler.prepare_prefix_work(
            scope,
            groups,
            None,
            true,
            false,
            refs.clone(),
            metadata.clone(),
            None,
        );
        let WorkPlan::Prefix(work) = &pending.plan else { unreachable!() };
        {
            let mut state = work.state.lock().await;
            state.initialized = true;
            state.capacity_parked = true;
            state.count = 4;
            for pid in [1u64, 2] {
                let page = mk_page(pid);
                let lease = store.acquire(&page, &hot_key).unwrap();
                state.local.insert((page, hot_key.clone()), Arc::new(lease));
            }
            for pid in [10u64, 11] {
                state.pages.push(SequencePageTarget {
                    page: mk_page(pid),
                    target: hot_key.clone(),
                    valid_bytes: None,
                    sources: Vec::new(),
                });
            }
        }
        let job_id = {
            let mut state = scheduler.shared.state.lock();
            let id = state.next;
            state.next += 1;
            let mut job = Job::new(pending, Instant::now(), None, false);
            job.launch();
            pending = job.pending.take().unwrap();
            state.jobs.insert(id, job);
            state.begin_execution(id);
            id
        };
        let finished = run(&scheduler.shared, vec![(job_id, pending)]).await;
        assert_eq!(finished.len(), 1);
        let (_, returned_pending, event, _) = finished.into_iter().next().unwrap();
        assert_eq!(event, Event::CapacityUnavailable);
        let tickets = returned_pending
            .waiting_for
            .as_ref()
            .expect("capacity park must retain waiting_for tickets");
        assert!(
            tickets.iter().all(|ticket| ticket.unchanged()),
            "dropping self local pins must not self-invalidate waiting_for reclaim tickets"
        );
        let WorkPlan::Prefix(work) = &returned_pending.plan else { unreachable!() };
        assert!(
            work.blocked_wait_tickets(&scheduler.shared).is_some(),
            "prefix must stay parked after dropping its own local pins"
        );
        // Opportunistic early prefetch (opportunistic_no_wait=true) under the exact same
        // capacity pressure must abort cleanly without parking or retaining wait tickets.
        let scope_opp = scheduler.request_scopes(&[(owner, 8)]).unwrap().remove(0);
        let groups_opp = PhysicalTransfers::compact_prefix_groups(
            vec![(mk_page(0), hot_key.clone())],
            None,
            vec![1, 2, 10, 11],
        )
        .unwrap();
        let mut pending_opp = scheduler.prepare_prefix_work_with_policy(
            scope_opp,
            groups_opp,
            None,
            false,
            true,
            false,
            refs.clone(),
            metadata.clone(),
            None,
        );
        {
            let WorkPlan::Prefix(work_opp) = &pending_opp.plan else { unreachable!() };
            let mut state_opp = work_opp.state.lock().await;
            state_opp.initialized = true;
            state_opp.capacity_parked = true;
            state_opp.count = 4;
            for pid in [1u64, 2] {
                let page = mk_page(pid);
                let lease = store.acquire(&page, &hot_key).unwrap();
                state_opp.local.insert((page, hot_key.clone()), Arc::new(lease));
            }
            for pid in [10u64, 11] {
                state_opp.pages.push(SequencePageTarget {
                    page: mk_page(pid),
                    target: hot_key.clone(),
                    valid_bytes: None,
                    sources: Vec::new(),
                });
            }
        }
        let opp_job_id = {
            let mut state = scheduler.shared.state.lock();
            let id = state.next;
            state.next += 1;
            let mut job = Job::new(pending_opp, Instant::now(), None, false);
            job.launch();
            pending_opp = job.pending.take().unwrap();
            state.jobs.insert(id, job);
            state.begin_execution(id);
            id
        };
        let opp_finished = run(&scheduler.shared, vec![(opp_job_id, pending_opp)]).await;
        assert_eq!(opp_finished.len(), 1);
        let (_, opp_returned, opp_event, opp_outcome) = opp_finished.into_iter().next().unwrap();
        assert_eq!(
            opp_event,
            Event::AbortConfirmed,
            "opportunistic_no_wait must abort cleanly instead of parking under capacity pressure"
        );
        assert!(opp_returned.waiting_for.is_none());
        assert!(opp_outcome.is_some());
        {
            let mut state = scheduler.shared.state.lock();
            let job = state.jobs.get_mut(&opp_job_id).unwrap();
            job.pending = Some(opp_returned);
        }
        {
            let mut state = scheduler.shared.state.lock();
            let job = state.jobs.get_mut(&job_id).unwrap();
            job.capacity_pressure = vec![hot_loc.clone()];
            job.defer();
            job.pending = Some(returned_pending);
            state.end_execution(job_id);
            state.queue.insert(job_id);
        }
        let tick = tiers.tick_with_foreground(&scheduler, true).unwrap();
        assert!(
            tick.queued >= 2,
            "tier maintenance must immediately observe parked prefix demand and queue retirement offload, got queued={}",
            tick.queued
        );
    });
}

#[test]
fn prefix_capacity_park_keeps_parked_flag_on_short_recoverable_early_return() {
    use crate::global_param::local_transport::LocalTransport;
    use crate::global_param::request_refs::GlobalRequestRefs;
    use crate::memory::{Location, StorageMedium};

    omni_native_runtime::task::block_on(async {
        let backend = Arc::new(LocalTransport::default());
        let hot_loc = Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "gpu-full".into(),
            storage: StorageMedium::Host { numa: None, pinned: false },
        };
        backend.register_location(hot_loc.clone(), 4, 64).unwrap();
        let hot_key = ReplicaKey { layout: "full".into(), location: hot_loc.clone() };
        let store = Arc::new(ReplicaStore::new(backend.clone()));
        let mk_page = |pid: u64| PageIdentity {
            parameter: "kv".into(),
            revision: "r1".into(),
            schema: "s1".into(),
            component: "k".into(),
            page_id: pid,
        };
        for pid in 1..=4 {
            drop(store.initialize(&mk_page(pid), &hot_key, &[pid as u8; 64]).await.unwrap());
        }
        let refs = Arc::new(GlobalRequestRefs::new(1, 16, store.clone()).unwrap());
        let metadata = Arc::new(RedisMetadata::new_local("prefix-park-flag-test").unwrap());
        let scheduler = PhysicalTransfers::new(
            1,
            store.clone(),
            TransferLimits {
                workers: 1,
                capacity: 32,
                reserved_demand: 1,
                max_records: 64,
                max_active_bytes: 16 * 1024,
                aging_ms: 100,
            },
        )
        .unwrap();
        let owner = scheduler.open_owner().unwrap();
        let scope = scheduler.request_scopes(&[(owner, 8)]).unwrap().remove(0);
        let groups = PhysicalTransfers::compact_prefix_groups(
            vec![(mk_page(0), hot_key.clone())],
            None,
            vec![1, 2, 10, 11],
        )
        .unwrap();
        let mut pending = scheduler.prepare_prefix_work(
            scope,
            groups,
            None,
            true,
            false,
            refs,
            metadata,
            None,
        );
        let job_id = {
            let mut state = scheduler.shared.state.lock();
            let id = state.next;
            state.next += 1;
            let mut job = Job::new(pending, Instant::now(), None, false);
            job.launch();
            pending = job.pending.take().unwrap();
            state.jobs.insert(id, job);
            state.begin_execution(id);
            id
        };
        let WorkPlan::Prefix(work) = &pending.plan else { unreachable!() };
        {
            let mut state = work.state.lock().await;
            state.initialized = true;
            state.capacity_parked = true;
            state.count = 4;
            state.pages.push(SequencePageTarget {
                page: mk_page(10),
                target: hot_key.clone(),
                valid_bytes: None,
                sources: Vec::new(),
            });
            state.pages.push(SequencePageTarget {
                page: mk_page(11),
                target: hot_key.clone(),
                valid_bytes: None,
                sources: Vec::new(),
            });
        }
        let err = work.step(&scheduler.shared, job_id).await;
        assert!(matches!(err, Err(DataFlowError::Capacity(_))));
        let state = work.state.lock().await;
        assert!(
            state.capacity_parked,
            "short_recoverable early return must preserve capacity_parked so local columns are re-pinned on next wake"
        );
    });
}

#[test]
fn rediscover_with_stale_excluded_directory_entry_probes_peer_and_skips_failed_exact_slot() {
    use crate::Transport;
    use crate::core::layout::{Codec, DType, LayoutSpec, TensorSchema};
    use crate::global_param::local_transport::LocalTransport;
    use crate::global_param::metadata::ReplicaMetadata;
    use crate::global_param::metadata::redis::{PublishedReplica, RedisMetadata};
    use crate::global_param::replicas::macro_page::MacroPagePolicy;
    use crate::memory::{Location, StorageMedium};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct StaticPeerLookup {
        calls: AtomicUsize,
        rows: std::sync::Mutex<HashMap<(Arc<str>, u64), Vec<PublishedReplica>>>,
    }
    impl crate::global_param::transfers::PeerPageLookup for StaticPeerLookup {
        fn lookup_peer_pages<'a>(
            &'a self,
            _peers: Vec<String>,
            _parameter: String,
            _revision: String,
            _schema: String,
            components: Vec<String>,
            page_ids: Vec<u64>,
        ) -> std::pin::Pin<
            Box<
                dyn std::future::Future<
                        Output = Result<HashMap<(Arc<str>, u64), Vec<PublishedReplica>>>,
                    > + Send
                    + 'a,
            >,
        > {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let guard = self.rows.lock().unwrap();
            let mut out = HashMap::new();
            for comp in components {
                let comp_arc: Arc<str> = comp.into();
                for &pid in &page_ids {
                    if let Some(found) = guard.get(&(comp_arc.clone(), pid)) {
                        out.insert((comp_arc.clone(), pid), found.clone());
                    }
                }
            }
            Box::pin(async move { Ok(out) })
        }
    }

    omni_native_runtime::task::block_on(async {
        let server = prefix_redis_fixture::Server::new();
        let writer = RedisMetadata::new(&server.url, "rediscover-stale-dir", 2, Duration::from_secs(2)).unwrap();
        let reader = Arc::new(
            RedisMetadata::new(&server.url, "rediscover-stale-dir", 2, Duration::from_secs(2)).unwrap(),
        );
        let backend = Arc::new(LocalTransport::default());
        let target_key = ReplicaKey {
            layout: "full".into(),
            location: Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "gpu0".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            },
        };
        let stale_dev_key = ReplicaKey {
            layout: "full".into(),
            location: Location {
                endpoint: "prefill:4000".into(),
                epoch: 5,
                pool: "gpu0".into(),
                storage: StorageMedium::Host { numa: None, pinned: true },
            },
        };
        let live_host_key = ReplicaKey {
            layout: "full".into(),
            location: Location {
                endpoint: "prefill:4000".into(),
                epoch: 5,
                pool: "host0".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            },
        };
        backend.register_location(target_key.location.clone(), 8, 64).unwrap();
        let store = Arc::new(ReplicaStore::new(backend.clone()));
        store.set_macro_page_policy(MacroPagePolicy::with_macro_pages(4).unwrap());
        let spec = LayoutSpec {
            version: 2,
            sub_axes: vec![vec!["k".into()]],
            slice_axes: vec![vec!["h0".into()]],
            tensor: TensorSchema {
                page_size: 16,
                mid_shape: vec![],
                post_shape: vec![2],
                dtype: DType::Bf16,
                dummy_prefix_rows: 0,
                sliding_window: None,
            },
            codec: Codec::L1Block {},
        };
        store.register_component_layout("full".into(), "k".into(), spec).unwrap();
        let mk = |pid: u64| PageIdentity {
            parameter: "kv".into(),
            revision: "r1".into(),
            schema: "s1".into(),
            component: "k".into(),
            page_id: pid,
        };
        // Publish stale device boundary page 4 in Redis.
        let remote_transport = LocalTransport::default();
        let local_stale_loc = Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "tmp_stale".into(),
            storage: StorageMedium::Host { numa: None, pinned: false },
        };
        remote_transport.register_location(local_stale_loc.clone(), 8, 64).unwrap();
        let mut stale_alloc = remote_transport.allocate_replicas(&local_stale_loc, 64, 1).unwrap().pop().unwrap();
        stale_alloc.location = stale_dev_key.location.clone();
        let stale_gen = stale_alloc.generation.to_string();
        let stale_slot = stale_alloc.slot.to_string();
        writer
            .publish(&mk(4), &stale_dev_key, &stale_alloc)
            .await
            .unwrap();
        writer.flush_pending_publications().await.unwrap();

        let mut peer_map = HashMap::new();
        for pid in 1u64..=4 {
            peer_map.insert(
                (Arc::<str>::from("k"), pid),
                vec![PublishedReplica {
                    id: PublishedReplica::id_for(&live_host_key).unwrap(),
                    provider: live_host_key.location.endpoint.clone(),
                    epoch: live_host_key.location.epoch.to_string(),
                    layout: live_host_key.layout.clone(),
                    generation: "9".into(),
                    slot: pid.to_string(),
                    bytes: "64".into(),
                    state: "ready".into(),
                }],
            );
        }
        let lookup = Arc::new(StaticPeerLookup {
            calls: AtomicUsize::new(0),
            rows: std::sync::Mutex::new(peer_map),
        });
        let refs = Arc::new(GlobalRequestRefs::new(1, 1024, store.clone()).unwrap());
        let scheduler = PhysicalTransfers::new(
            1,
            store.clone(),
            TransferLimits {
                workers: 1,
                capacity: 8,
                reserved_demand: 2,
                max_records: 32,
                max_active_bytes: 1 << 20,
                aging_ms: 100,
            },
        )
        .unwrap();
        scheduler.bind_peer_page_lookup(lookup.clone());
        let owner = scheduler.open_owner().unwrap();
        let closed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        refs.bind_owner(owner, closed.clone()).unwrap();
        let scope = Arc::new(RequestScope::new(owner, 1, closed));
        let materializer: Arc<dyn SequenceMaterializer> = Arc::new(
            crate::service::remote::RemoteMaterializer::local(store.clone(), 1 << 20)
                .unwrap()
                .with_staging(target_key.location.clone())
                .unwrap(),
        );
        let pending = scheduler
            .prepare_compact_prefix_work_striped(
                scope,
                vec![(mk(0), target_key.clone())],
                None,
                vec![1, 2, 3, 4],
                None,
                true,
                refs,
                reader.clone(),
                Some(materializer),
            )
            .unwrap();
        let WorkPlan::Prefix(work) = pending.plan else { unreachable!() };
        {
            let mut state = work.state.lock().await;
            // Simulate Attempt 0 failing on stale_dev_key (dynamic macro projection).
            let dead_dynamic = PublishedReplica {
                id: PublishedReplica::id_for(&stale_dev_key).unwrap(),
                provider: stale_dev_key.location.endpoint.clone(),
                epoch: stale_dev_key.location.epoch.to_string(),
                layout: stale_dev_key.layout.clone(),
                generation: "0".into(),
                slot: "0".into(),
                bytes: "64".into(),
                state: "ready".into(),
            };
            state.pages.push(SequencePageTarget {
                page: mk(4),
                target: target_key.clone(),
                valid_bytes: None,
                sources: vec![dead_dynamic],
            });
            state.queried_macro_boundaries.push(mk(4));
            assert!(work
                .try_schedule_rediscover(&mut state, &DataFlowError::NotFound("source replica".into()), "io", false)
                .await
                .unwrap());
            // Attempt 1: Redis still returns stale_dev_key (gen=7, slot=3) for boundary page 4.
            // `discover_relaxed` must recognize it is excluded, probe `lookup_peer_pages`, and select `live_host_key`.
            work.discover_relaxed(&scheduler.shared, &mut state).await.unwrap();
            assert!(lookup.calls.load(Ordering::Relaxed) >= 1, "peer lookup must run for excluded boundary page");
            assert_eq!(state.count, 4);
            let p4 = state.pages.iter().find(|p| p.page.page_id == 4).expect("boundary page 4 selected");
            assert_eq!(
                p4.sources[0].id,
                PublishedReplica::id_for(&live_host_key).unwrap(),
                "rediscovery must switch from stale excluded Device replica to live Host replica"
            );

            // Now clear peer lookup and simulate exact (gen, slot) failing: rediscovery must NOT re-select it.
            lookup.rows.lock().unwrap().clear();
            state.pages.clear();
            state.pages.push(SequencePageTarget {
                page: mk(4),
                target: target_key.clone(),
                valid_bytes: None,
                sources: vec![PublishedReplica {
                    id: PublishedReplica::id_for(&stale_dev_key).unwrap(),
                    provider: stale_dev_key.location.endpoint.clone(),
                    epoch: stale_dev_key.location.epoch.to_string(),
                    layout: stale_dev_key.layout.clone(),
                    generation: stale_gen,
                    slot: stale_slot,
                    bytes: "64".into(),
                    state: "ready".into(),
                }],
            });
            assert!(work
                .try_schedule_rediscover(&mut state, &DataFlowError::NotFound("source replica".into()), "io", false)
                .await
                .unwrap());
            work.discover_relaxed(&scheduler.shared, &mut state).await.unwrap();
            assert_eq!(
                state.count, 0,
                "must not loop blindly re-selecting an exact (gen, slot) that already failed"
            );
        }
    });
}

#[test]
fn rediscover_preserves_live_peer_verified_tail_pages_on_excluded_pool_while_switching_evicted_prefix_to_host() {
    use crate::core::layout::{Codec, DType, LayoutSpec, TensorSchema};
    use crate::global_param::local_transport::LocalTransport;
    use crate::global_param::metadata::redis::{PublishedReplica, RedisMetadata};
    use crate::global_param::replicas::macro_page::MacroPagePolicy;
    use crate::memory::{Location, StorageMedium};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct LivePeerLookup {
        calls: AtomicUsize,
        rows: std::sync::Mutex<HashMap<(Arc<str>, u64), Vec<PublishedReplica>>>,
    }
    impl crate::global_param::transfers::PeerPageLookup for LivePeerLookup {
        fn lookup_peer_pages<'a>(
            &'a self,
            _peers: Vec<String>,
            _parameter: String,
            _revision: String,
            _schema: String,
            components: Vec<String>,
            page_ids: Vec<u64>,
        ) -> std::pin::Pin<
            Box<
                dyn std::future::Future<
                        Output = Result<HashMap<(Arc<str>, u64), Vec<PublishedReplica>>>,
                    > + Send
                    + 'a,
            >,
        > {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let guard = self.rows.lock().unwrap();
            let mut out = HashMap::new();
            for comp in components {
                let comp_arc: Arc<str> = comp.into();
                for &pid in &page_ids {
                    if let Some(found) = guard.get(&(comp_arc.clone(), pid)) {
                        out.insert((comp_arc.clone(), pid), found.clone());
                    }
                }
            }
            Box::pin(async move { Ok(out) })
        }
    }

    omni_native_runtime::task::block_on(async {
        let server = prefix_redis_fixture::Server::new();
        let reader = Arc::new(
            RedisMetadata::new(&server.url, "rediscover-live-tail", 2, Duration::from_secs(2)).unwrap(),
        );
        let backend = Arc::new(LocalTransport::default());
        let target_key = ReplicaKey {
            layout: "full".into(),
            location: Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "gpu0".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            },
        };
        let dev_key = ReplicaKey {
            layout: "full".into(),
            location: Location {
                endpoint: "prefill:4000".into(),
                epoch: 5,
                pool: "gpu0".into(),
                storage: StorageMedium::Host { numa: None, pinned: true },
            },
        };
        let host_key = ReplicaKey {
            layout: "full".into(),
            location: Location {
                endpoint: "prefill:4000".into(),
                epoch: 5,
                pool: "host0".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            },
        };
        backend.register_location(target_key.location.clone(), 8, 64).unwrap();
        let store = Arc::new(ReplicaStore::new(backend.clone()));
        store.set_macro_page_policy(MacroPagePolicy::with_macro_pages(4).unwrap());
        let spec = LayoutSpec {
            version: 2,
            sub_axes: vec![vec!["k".into()]],
            slice_axes: vec![vec!["h0".into()]],
            tensor: TensorSchema {
                page_size: 16,
                mid_shape: vec![],
                post_shape: vec![2],
                dtype: DType::Bf16,
                dummy_prefix_rows: 0,
                sliding_window: None,
            },
            codec: Codec::L1Block {},
        };
        store.register_component_layout("full".into(), "k".into(), spec).unwrap();
        let mk = |pid: u64| PageIdentity {
            parameter: "kv".into(),
            revision: "r1".into(),
            schema: "s1".into(),
            component: "k".into(),
            page_id: pid,
        };
        let dev_id = PublishedReplica::id_for(&dev_key).unwrap();
        let host_id = PublishedReplica::id_for(&host_key).unwrap();
        // Peer live state at Attempt 1: macro block 1..=4 migrated to Host, while sub-macro tail page 5 is still Ready on Device.
        let mut peer_map = HashMap::new();
        for pid in 1u64..=4 {
            peer_map.insert(
                (Arc::<str>::from("k"), pid),
                vec![PublishedReplica {
                    id: host_id.clone(),
                    provider: host_key.location.endpoint.clone(),
                    epoch: host_key.location.epoch.to_string(),
                    layout: host_key.layout.clone(),
                    generation: "9".into(),
                    slot: pid.to_string(),
                    bytes: "64".into(),
                    state: "ready".into(),
                }],
            );
        }
        let live_tail_dev = PublishedReplica {
            id: dev_id.clone(),
            provider: dev_key.location.endpoint.clone(),
            epoch: dev_key.location.epoch.to_string(),
            layout: dev_key.layout.clone(),
            generation: "11".into(),
            slot: "5".into(),
            bytes: "64".into(),
            state: "ready".into(),
        };
        peer_map.insert((Arc::<str>::from("k"), 5), vec![live_tail_dev.clone()]);
        let lookup = Arc::new(LivePeerLookup {
            calls: AtomicUsize::new(0),
            rows: std::sync::Mutex::new(peer_map),
        });
        let refs = Arc::new(GlobalRequestRefs::new(1, 1024, store.clone()).unwrap());
        let scheduler = PhysicalTransfers::new(
            1,
            store.clone(),
            TransferLimits {
                workers: 1,
                capacity: 8,
                reserved_demand: 2,
                max_records: 32,
                max_active_bytes: 1 << 20,
                aging_ms: 100,
            },
        )
        .unwrap();
        scheduler.bind_peer_page_lookup(lookup.clone());
        let owner = scheduler.open_owner().unwrap();
        let closed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        refs.bind_owner(owner, closed.clone()).unwrap();
        let scope = Arc::new(RequestScope::new(owner, 1, closed));
        let materializer: Arc<dyn SequenceMaterializer> = Arc::new(
            crate::service::remote::RemoteMaterializer::local(store.clone(), 1 << 20)
                .unwrap()
                .with_staging(target_key.location.clone())
                .unwrap(),
        );
        let pending = scheduler
            .prepare_compact_prefix_work_striped(
                scope,
                vec![(mk(0), target_key.clone())],
                None,
                vec![1, 2, 3, 4, 5],
                None,
                true,
                refs,
                reader.clone(),
                Some(materializer),
            )
            .unwrap();
        let WorkPlan::Prefix(work) = pending.plan else { unreachable!() };
        {
            let mut state = work.state.lock().await;
            // Simulate Attempt 0 having dynamic Device sources for 1..=4 and exact Device source for tail page 5.
            for pid in 1u64..=4 {
                state.pages.push(SequencePageTarget {
                    page: mk(pid),
                    target: target_key.clone(),
                    valid_bytes: None,
                    sources: vec![PublishedReplica {
                        id: dev_id.clone(),
                        provider: dev_key.location.endpoint.clone(),
                        epoch: dev_key.location.epoch.to_string(),
                        layout: dev_key.layout.clone(),
                        generation: "0".into(),
                        slot: "0".into(),
                        bytes: "64".into(),
                        state: "ready".into(),
                    }],
                });
            }
            state.pages.push(SequencePageTarget {
                page: mk(5),
                target: target_key.clone(),
                valid_bytes: None,
                sources: vec![live_tail_dev.clone()],
            });
            state.queried_macro_boundaries.push(mk(4));
            assert!(work
                .try_schedule_rediscover(&mut state, &DataFlowError::NotFound("source replica".into()), "io", false)
                .await
                .unwrap());
            // Attempt 1 must switch 1..=4 to Host while retaining live-verified tail page 5 on Device.
            work.discover_relaxed(&scheduler.shared, &mut state).await.unwrap();
            assert!(lookup.calls.load(Ordering::Relaxed) >= 1);
            assert_eq!(state.count, 5, "all 5 pages including live Device tail page 5 must match");
            for pid in 1u64..=4 {
                let row = state.pages.iter().find(|p| p.page.page_id == pid).expect("macro page");
                assert_eq!(row.sources[0].id, host_id, "migrated prefix page {pid} must switch to Host");
            }
            let tail = state.pages.iter().find(|p| p.page.page_id == 5).expect("tail page 5");
            assert_eq!(tail.sources[0].id, dev_id, "live peer-verified tail page 5 must remain selectable on Device");
            assert_eq!(tail.sources[0].generation, "11");
            assert_eq!(tail.sources[0].slot, "5");
        }
    });
}

#[test]
fn local_macro_first_l1_partial_tail_l2_l3_cross_medium_and_remote_rdma_competition() {
    use crate::global_param::replicas::macro_page::{MacroPagePolicy, MacroScope};
    use crate::global_param::metadata::ReplicaMetadata;
    use crate::memory::{Location, StorageMedium};
    use crate::transport::Transport;
    omni_native_runtime::task::block_on(async {
        let transport = Arc::new(crate::global_param::local_transport::LocalTransport::default());
        let layers = 4usize;
        let mk_locs = |prefix: &str, storage: StorageMedium| -> Vec<Location> {
            (0..layers)
                .map(|i| Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: format!("{prefix}_l{i}"),
                    storage: storage.clone(),
                })
                .collect()
        };
        let dev_locs = mk_locs("dev", StorageMedium::Device { device: 0 });
        let host_locs = mk_locs("host", StorageMedium::Host { numa: None, pinned: false });
        let file_dir = tempfile::tempdir().unwrap();
        let file_locs = mk_locs("file", StorageMedium::File { volume: "ssd".into() });
        for loc in &dev_locs {
            transport.register_device_location(loc.clone(), 32, 16).unwrap();
        }
        for loc in &host_locs {
            transport.register_location(loc.clone(), 32, 16).unwrap();
        }
        for loc in &file_locs {
            transport
                .register_temporary_file_location(
                    loc.clone(),
                    file_dir.path(),
                    32,
                    16,
                    crate::memory::FileDurability::SyncData,
                )
                .unwrap();
        }
        transport.bind_aligned_group(&dev_locs).unwrap();
        transport.bind_aligned_group(&host_locs).unwrap();
        transport.bind_aligned_group(&file_locs).unwrap();

        let store = Arc::new(ReplicaStore::with_metadata(transport.clone(), None));
        store.set_macro_page_policy(MacroPagePolicy::with_macro_pages(4).unwrap());
        let layout_spec = crate::core::layout::LayoutSpec {
            version: 2,
            sub_axes: vec![vec!["k".into()]],
            slice_axes: vec![vec!["h0".into()]],
            tensor: crate::core::layout::TensorSchema {
                page_size: 4,
                mid_shape: vec![],
                post_shape: vec![2],
                dtype: crate::core::layout::DType::Bf16,
                dummy_prefix_rows: 0,
                sliding_window: None,
            },
            codec: crate::core::layout::Codec::L1Block {},
        };
        for i in 0..layers {
            store
                .register_component_layout("tp1".into(), format!("l{i}").into(), layout_spec.clone())
                .unwrap();
        }
        let mk = |comp: &str, pid: u64| PageIdentity {
            parameter: "kv".into(),
            revision: "r1".into(),
            schema: "s1".into(),
            component: comp.into(),
            page_id: pid,
        };
        let adopt_col = |locs: &[Location], pid: u64| {
            let req: Vec<_> = locs.iter().map(|l| (l.clone(), 16usize, 1usize)).collect();
            let allocs: Vec<_> = transport
                .allocate_aligned_group(&req)
                .unwrap()
                .into_iter()
                .map(|mut v| v.remove(0))
                .collect();
            let rows: Vec<_> = locs
                .iter()
                .enumerate()
                .zip(allocs)
                .map(|((idx, loc), alloc)| {
                    let _ = transport.write_replica(&alloc, &[pid as u8; 16]);
                    (
                        mk(&format!("l{idx}"), pid),
                        ReplicaKey { layout: "tp1".into(), location: loc.clone() },
                        alloc,
                    )
                })
                .collect();
            rows
        };

        // Block 0 (10..=13): complete macro block in L1 Device.
        for pid in 10u64..=13 {
            let rows = adopt_col(&dev_locs, pid);
            drop(store.adopt_completed_local(&rows, |_| {}).await.unwrap());
        }
        let dev_scope = MacroScope {
            parameter: "kv".into(),
            revision: "r1".into(),
            schema: "s1".into(),
            anchor_location: dev_locs[0].clone(),
        };
        let dev_anchor_key = ReplicaKey { layout: "tp1".into(), location: dev_locs[0].clone() };
        store
            .macro_directory()
            .mount_block(dev_scope.clone(), 13, vec![10, 11, 12, 13], "l0".into(), dev_anchor_key.clone(), 0, false)
            .unwrap();

        // Block 1 (14..=17): partial L1 (14, 15 mounted as incomplete tail) + complete Host L2 (14..=17).
        for pid in 14u64..=15 {
            let rows = adopt_col(&dev_locs, pid);
            drop(store.adopt_completed_local(&rows, |_| {}).await.unwrap());
        }
        store
            .macro_directory()
            .mount_block_with_options(
                dev_scope.clone(),
                15,
                vec![14, 15],
                "l0".into(),
                dev_anchor_key.clone(),
                1,
                false,
                false,
                false,
                128,
            )
            .unwrap();
        for pid in 14u64..=17 {
            let rows = adopt_col(&host_locs, pid);
            drop(store.adopt_completed_local(&rows, |_| {}).await.unwrap());
        }
        let host_scope = MacroScope {
            parameter: "kv".into(),
            revision: "r1".into(),
            schema: "s1".into(),
            anchor_location: host_locs[0].clone(),
        };
        let host_anchor_key = ReplicaKey { layout: "tp1".into(), location: host_locs[0].clone() };
        store
            .macro_directory()
            .mount_block(host_scope.clone(), 17, vec![14, 15, 16, 17], "l0".into(), host_anchor_key.clone(), 1, false)
            .unwrap();

        // Block 2 (18..=21): complete File L3 (SSD) macro block.
        for pid in 18u64..=21 {
            let rows = adopt_col(&file_locs, pid);
            drop(store.adopt_completed_local(&rows, |_| {}).await.unwrap());
        }
        let file_scope = MacroScope {
            parameter: "kv".into(),
            revision: "r1".into(),
            schema: "s1".into(),
            anchor_location: file_locs[0].clone(),
        };
        let file_anchor_key = ReplicaKey { layout: "tp1".into(), location: file_locs[0].clone() };
        store
            .macro_directory()
            .mount_block(file_scope.clone(), 21, vec![18, 19, 20, 21], "l0".into(), file_anchor_key.clone(), 2, false)
            .unwrap();

        // Tail (22, 23): incomplete tail with partial fine page (64 + 30 = 94 tokens) in Host L2.
        for pid in 22u64..=23 {
            let rows = adopt_col(&host_locs, pid);
            drop(store.adopt_completed_local(&rows, |_| {}).await.unwrap());
        }
        store
            .macro_directory()
            .mount_block_with_options(
                host_scope.clone(),
                23,
                vec![22, 23],
                "l0".into(),
                host_anchor_key.clone(),
                3,
                false,
                false,
                false,
                94,
            )
            .unwrap();

        let dev_templates: Vec<(PageIdentity, ReplicaKey)> = (0..layers)
            .map(|i| (mk(&format!("l{i}"), 0), ReplicaKey { layout: "tp1".into(), location: dev_locs[i].clone() }))
            .collect();
        let all_ids: Vec<u64> = (10u64..=23).collect();
        let refs = Arc::new(GlobalRequestRefs::new(1, 1024, store.clone()).unwrap());
        let scheduler = PhysicalTransfers::new(
            1,
            store.clone(),
            TransferLimits {
                workers: 1,
                capacity: 8,
                reserved_demand: 2,
                max_records: 32,
                max_active_bytes: 1 << 20,
                aging_ms: 100,
            },
        )
        .unwrap();
        let owner = scheduler.open_owner().unwrap();
        let closed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        refs.bind_owner(owner, closed.clone()).unwrap();
        let scope = Arc::new(RequestScope::new(owner, 1, closed));
        let materializer: Arc<dyn SequenceMaterializer> = Arc::new(
            crate::service::remote::RemoteMaterializer::local(store.clone(), 1 << 20)
                .unwrap()
                .with_staging(host_locs[0].clone())
                .unwrap(),
        );
        let host_ids: std::collections::HashSet<String> = host_locs
            .iter()
            .map(|loc| {
                crate::global_param::metadata::redis::PublishedReplica::id_for(&ReplicaKey {
                    layout: "tp1".into(),
                    location: loc.clone(),
                })
                .unwrap()
                .to_string()
            })
            .collect();
        let file_ids: std::collections::HashSet<String> = file_locs
            .iter()
            .map(|loc| {
                crate::global_param::metadata::redis::PublishedReplica::id_for(&ReplicaKey {
                    layout: "tp1".into(),
                    location: loc.clone(),
                })
                .unwrap()
                .to_string()
            })
            .collect();
        let pending = scheduler
            .prepare_compact_prefix_work_striped(
                scope,
                dev_templates.clone(),
                None,
                all_ids.clone(),
                Some((64, 30)),
                false,
                refs.clone(),
                Arc::new(RedisMetadata::new_local("phase6-macro-first-test").unwrap()),
                Some(materializer),
            )
            .unwrap();
        let WorkPlan::Prefix(work) = pending.plan else { unreachable!() };
        {
            let mut state = work.state.lock().await;
            work.discover_relaxed(&scheduler.shared, &mut state).await.unwrap();
            // L1 matched 6 columns: Block 0 (10..=13) via macro fast-accept + partial Block 1 (14, 15) via fine-page drop-down!
            assert_eq!(state.grouped.as_ref().map(|g| g.len()), Some(6));
            // Total matched = all 14 columns (10..=23) without rolling back 14, 15!
            assert_eq!(state.count, 14);
            // Only columns 16..=23 (8 columns * 4 layers = 32 targets) need transfer!
            assert_eq!(state.pages.len(), 8 * layers);
            for target in &state.pages {
                assert!(target.page.page_id >= 16, "L1 partial pages 14,15 must not be rolled back");
                let src_id = target.sources[0].id.as_ref();
                if target.page.page_id <= 17 || target.page.page_id >= 22 {
                    assert!(host_ids.contains(src_id), "pages 16,17 and tail 22,23 must load from Host L2 (got {src_id})");
                } else {
                    assert!(file_ids.contains(src_id), "pages 18..=21 must load from File L3 (got {src_id})");
                }
            }
        }

        // Verify online cost competition: publish Block 2 boundary (pid=21) on a
        // Remote Device peer in Redis -> `discover_relaxed` must pick Remote Device
        // over Local File L3 for Block 2 (`18..=21`) via `macro_projected_sources`
        // + `TierCostTracker`, while retaining L1 (`10..=15`) and Host L2 (`16,17,22,23`).
        let redis_srv = prefix_redis_fixture::Server::new();
        let writer = RedisMetadata::new(&redis_srv.url, "phase6-rdma-vs-ssd", 2, Duration::from_secs(5)).unwrap();
        let reader = Arc::new(RedisMetadata::new(&redis_srv.url, "phase6-rdma-vs-ssd", 2, Duration::from_secs(5)).unwrap());
        let remote_transport = Arc::new(crate::global_param::local_transport::LocalTransport::default());
        let mut remote_dev_ids: std::collections::HashSet<String> = std::collections::HashSet::new();
        for i in 0..layers {
            let local_rdev = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: format!("rdev_l{i}"),
                storage: StorageMedium::Device { device: 0 },
            };
            remote_transport.register_device_location(local_rdev.clone(), 4, 16).unwrap();
            let mut ralloc = remote_transport.allocate_replicas(&local_rdev, 16, 1).unwrap().pop().unwrap();
            let remote_dev = Location {
                endpoint: "remote-gpu-peer:9100".into(),
                epoch: 9,
                pool: format!("rdev_l{i}"),
                storage: StorageMedium::Device { device: 0 },
            };
            ralloc.location = remote_dev.clone();
            let rkey = ReplicaKey { layout: "tp1".into(), location: remote_dev };
            remote_dev_ids.insert(crate::global_param::metadata::redis::PublishedReplica::id_for(&rkey).unwrap().to_string());
            writer.publish(&mk(&format!("l{i}"), 21), &rkey, &ralloc).await.unwrap();
        }
        writer.flush_pending_publications().await.unwrap();
        let scope_rdma = Arc::new(RequestScope::new(owner, 99, Arc::new(std::sync::atomic::AtomicBool::new(false))));
        let mat_rdma: Arc<dyn SequenceMaterializer> = Arc::new(
            crate::service::remote::RemoteMaterializer::local(store.clone(), 1 << 20)
                .unwrap()
                .with_staging(host_locs[0].clone())
                .unwrap(),
        );
        let pending_rdma = scheduler
            .prepare_compact_prefix_work_striped(
                scope_rdma,
                dev_templates.clone(),
                None,
                all_ids.clone(),
                Some((4, 2)),
                false,
                refs.clone(),
                reader,
                Some(mat_rdma),
            )
            .unwrap();
        let WorkPlan::Prefix(work_rdma) = pending_rdma.plan else { unreachable!() };
        {
            let mut state = work_rdma.state.lock().await;
            work_rdma.discover_relaxed(&scheduler.shared, &mut state).await.unwrap();
            assert_eq!(state.grouped.as_ref().map(|g| g.len()), Some(6));
            assert_eq!(state.count, 14);
            for target in &state.pages {
                let src_id = target.sources[0].id.as_ref();
                if target.page.page_id >= 18 && target.page.page_id <= 21 {
                    assert!(
                        remote_dev_ids.contains(src_id),
                        "Remote Device RDMA must beat Local File L3 on Block 2 (got {src_id})"
                    );
                } else {
                    assert!(
                        host_ids.contains(src_id),
                        "Local Host L2 must remain preferred for pages 16,17,22,23 (got {src_id})"
                    );
                }
            }
        }

        // Concurrent eviction gap inside a complete L1 macro block:
        // evict page 12 out of L1 while leaving stale block metadata ->
        // `prepare_aligned_prefix_compact` must stop cleanly at column 2 (pages 10, 11) without skipping!
        drop(work_rdma);
        drop(work);
        store.evict(&mk("l0", 12), &dev_anchor_key).await.unwrap();
        let scope2 = Arc::new(RequestScope::new(owner, 2, Arc::new(std::sync::atomic::AtomicBool::new(false))));
        let partial_prefix = refs
            .prepare_aligned_prefix_compact(&scope2, &dev_templates, &all_ids, all_ids.len())
            .unwrap()
            .expect("aligned prefix");
        assert_eq!(partial_prefix.len(), 2, "must preserve exact contiguous prefix [10, 11] on mid-block eviction race");
    });
}

#[test]
fn local_macro_first_128k_and_10k_macro_eviction_micro_sanity() {
    use crate::global_param::replicas::macro_page::{MacroPagePolicy, MacroScope};
    use crate::memory::{Location, StorageMedium};
    use crate::transport::Transport;
    omni_native_runtime::task::block_on(async {
        let transport = Arc::new(crate::global_param::local_transport::LocalTransport::default());
        let layers = 60usize;
        let pages = 2048usize; // 128K tokens @ 64 tok/page
        let macro_k = 128usize; // 16 complete macro blocks (8192 tok/macro)
        let dev_locs: Vec<Location> = (0..layers)
            .map(|i| Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: format!("bench_l{i}"),
                storage: StorageMedium::Host { numa: None, pinned: false },
            })
            .collect();
        for loc in &dev_locs {
            transport.register_location(loc.clone(), pages + 8, 8).unwrap();
        }
        transport.bind_aligned_group(&dev_locs).unwrap();
        let store = Arc::new(ReplicaStore::with_metadata(transport.clone(), None));
        store.set_macro_page_policy(MacroPagePolicy::with_macro_pages(macro_k).unwrap());
        let mk = |comp: &str, pid: u64| PageIdentity {
            parameter: "kv".into(),
            revision: "r1".into(),
            schema: "s1".into(),
            component: comp.into(),
            page_id: pid,
        };
        let dev_scope = MacroScope {
            parameter: "kv".into(),
            revision: "r1".into(),
            schema: "s1".into(),
            anchor_location: dev_locs[0].clone(),
        };
        let anchor_key = ReplicaKey { layout: "tp1".into(), location: dev_locs[0].clone() };
        for chunk_start in (0..pages).step_by(32) {
            let chunk_len = (pages - chunk_start).min(32);
            let req: Vec<_> = dev_locs.iter().map(|l| (l.clone(), 8usize, chunk_len)).collect();
            let alloc_cols = transport.allocate_aligned_group(&req).unwrap();
            let mut chunk_rows = Vec::with_capacity(layers * chunk_len);
            for (layer_idx, (loc, allocs)) in dev_locs.iter().zip(alloc_cols).enumerate() {
                let comp = format!("l{layer_idx}");
                let key = ReplicaKey { layout: "tp1".into(), location: loc.clone() };
                for (offset, alloc) in allocs.into_iter().enumerate() {
                    chunk_rows.push((mk(&comp, (chunk_start + offset + 1) as u64), key.clone(), alloc));
                }
            }
            drop(store.adopt_completed_local(&chunk_rows, |_| {}).await.unwrap());
        }
        let ids: Vec<u64> = (1..=pages as u64).collect();
        for m in 0..(pages / macro_k) {
            let slice = ids[m * macro_k..(m + 1) * macro_k].to_vec();
            let boundary = *slice.last().unwrap();
            store
                .macro_directory()
                .mount_block(dev_scope.clone(), boundary, slice, "l0".into(), anchor_key.clone(), m as u32, false)
                .unwrap();
        }
        let templates: Vec<(PageIdentity, ReplicaKey)> = (0..layers)
            .map(|i| (mk(&format!("l{i}"), 0), ReplicaKey { layout: "tp1".into(), location: dev_locs[i].clone() }))
            .collect();
        let refs = Arc::new(GlobalRequestRefs::new(1, 8192, store.clone()).unwrap());
        let closed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let scheduler = PhysicalTransfers::new(
            1,
            store.clone(),
            TransferLimits {
                workers: 1,
                capacity: 8,
                reserved_demand: 2,
                max_records: 32,
                max_active_bytes: 1 << 20,
                aging_ms: 100,
            },
        )
        .unwrap();
        let owner = scheduler.open_owner().unwrap();
        refs.bind_owner(owner, closed.clone()).unwrap();

        // Cold build of AlignedColumnView + 128K match (16 macro blocks x 128 pages x 60 layers)
        let s1 = Arc::new(RequestScope::new(owner, 1, closed.clone()));
        let t_cold = Instant::now();
        let p1 = refs.prepare_aligned_prefix_compact(&s1, &templates, &ids, ids.len()).unwrap().unwrap();
        let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(p1.len(), pages);
        drop(p1); // drop PhysicalReadGroup cache so next pass benchmarks AlignedSlotGate single-gate path!

        let s2 = Arc::new(RequestScope::new(owner, 2, closed.clone()));
        let t_gate = Instant::now();
        let p2 = refs.prepare_aligned_prefix_compact(&s2, &templates, &ids, ids.len()).unwrap().unwrap();
        let gate_ms = t_gate.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(p2.len(), pages);

        // Hot shared-prefix pass (PhysicalReadGroup cache hit)
        let s3 = Arc::new(RequestScope::new(owner, 3, closed));
        let t_hot = Instant::now();
        let p3 = refs.prepare_aligned_prefix_compact(&s3, &templates, &ids, ids.len()).unwrap().unwrap();
        let hot_ms = t_hot.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(p3.len(), pages);
        drop(p3);
        drop(p2);

        // 10,000-block ordered eviction candidate lookup timing
        let evict_dir = crate::global_param::replicas::macro_page::MacroDirectory::default();
        let bench_scope = MacroScope {
            parameter: "kv".into(),
            revision: "r1".into(),
            schema: "s1".into(),
            anchor_location: dev_locs[0].clone(),
        };
        for b in 0u64..10_000 {
            let base = b * 4 + 1;
            evict_dir
                .mount_block(
                    bench_scope.clone(),
                    base + 3,
                    vec![base, base + 1, base + 2, base + 3],
                    "l0".into(),
                    anchor_key.clone(),
                    b as u32,
                    false,
                )
                .unwrap();
        }
        let t_evict = Instant::now();
        let victims = evict_dir.eviction_candidates_for_location_bounded(&dev_locs[0], 8);
        let evict_us = t_evict.elapsed().as_secs_f64() * 1e6;
        assert_eq!(victims.len(), 8);
        eprintln!(
            "[phase6.bench] 128K(60L x 2048p): cold_build={cold_ms:.2}ms single_gate={gate_ms:.2}ms hot_cache={hot_ms:.2}ms | 10K_macro_evict_top8={evict_us:.1}us"
        );
    });
}

#[test]
fn prefix_work_notifies_session_preload_mailbox_on_discovery_before_materialization_completes() {
    use crate::core::layout::{Codec, DType, LayoutSpec, TensorSchema};
    use crate::global_param::{
        local_transport::LocalTransport,
        replicas::ReplicaStore,
        transfers::preload_protocol::{PreloadDirection, PreloadPlacement, PreloadTarget},
    };
    use crate::memory::{Location, ReadOutcome, StorageMedium};
    use crate::Transport;
    use std::sync::atomic::AtomicBool;

    omni_native_runtime::task::block_on(async {
        let transport = Arc::new(LocalTransport::default());
        let src_loc = Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "src_cold".into(),
            storage: StorageMedium::Host { numa: None, pinned: false },
        };
        let dst_loc = Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "dst_gpu".into(),
            storage: StorageMedium::Host { numa: None, pinned: false },
        };
        transport.register_location(src_loc.clone(), 8, 64).unwrap();
        transport.register_location(dst_loc.clone(), 8, 64).unwrap();
        let store = Arc::new(ReplicaStore::new(transport.clone()));
        let spec = LayoutSpec {
            version: 2,
            sub_axes: vec![vec!["k".into()]],
            slice_axes: vec![vec!["h0".into()]],
            tensor: TensorSchema {
                page_size: 16,
                mid_shape: vec![],
                post_shape: vec![2],
                dtype: DType::Bf16,
                dummy_prefix_rows: 0,
                sliding_window: None,
            },
            codec: Codec::L1Block {},
        };
        store
            .register_component_layout("whole".into(), "k".into(), spec)
            .unwrap();
        let metadata = Arc::new(RedisMetadata::new_local("early-preload-discovery-test").unwrap());
        let src_key = ReplicaKey {
            layout: "whole".into(),
            location: src_loc.clone(),
        };
        let dst_key = ReplicaKey {
            layout: "whole".into(),
            location: dst_loc.clone(),
        };
        let template = PageIdentity {
            parameter: "kv".into(),
            revision: "v1".into(),
            schema: "s".into(),
            component: "k".into(),
            page_id: 0,
        };
        let mut seeded_leases = Vec::new();
        for page_id in [101u64, 102] {
            let mut page = template.clone();
            page.page_id = page_id;
            let lease = store
                .initialize(&page, &src_key, &[page_id as u8; 64])
                .await
                .unwrap();
            seeded_leases.push(lease);
        }

        let scheduler = Arc::new(
            PhysicalTransfers::new(
                1,
                store.clone(),
                TransferLimits {
                    workers: 2,
                    capacity: 16,
                    reserved_demand: 2,
                    max_records: 32,
                    max_active_bytes: 1024 * 1024,
                    aging_ms: 100,
                },
            )
            .unwrap(),
        );
        let refs = Arc::new(GlobalRequestRefs::new(1, 1024, store.clone()).unwrap());
        let owner = scheduler.open_owner().unwrap();
        refs.bind_owner(owner, Arc::new(AtomicBool::new(false))).unwrap();
        let session = "sess-early-parallel".to_owned();
        let scopes = scheduler.request_scopes(&[(owner, 1), (owner, 2)]).unwrap();
        scopes[0].bind_session(&session).unwrap();
        scopes[1].bind_session(&session).unwrap();

        // Install a session-scoped forward preload mailbox under request 1 (distinct
        // from request 2 running PrefixWork, mirroring graph-call vs residency).
        let target = PreloadTarget {
            placement: PreloadPlacement::Highest,
            direction: PreloadDirection::Forward,
            role: "decode".into(),
            endpoint: "127.0.0.1:41002".into(),
            parameters: vec!["kv".into()],
            revision: "v1".into(),
        };
        let mailbox = Arc::new(preload_source::Mailbox::test_with_target(target.clone()));
        {
            let mut state = scheduler.shared.state.lock();
            let job_id = 999_001u64;
            let dummy_pending = Pending {
                plan: WorkPlan::Reshard(crate::global_param::replicas::ReshardRequest {
                    sources: vec![],
                    targets: vec![],
                }),
                bytes: 0,
                waiting_for: None,
                after: vec![],
                frontier: vec![],
            };
            let mut job = super::Job::new(
                dummy_pending,
                Instant::now(),
                None,
                false,
            );
            job.preload = Some(mailbox.clone());
            state.jobs.insert(job_id, job);
            state.preload_sessions.entry(session.clone()).or_default().insert(job_id);
        }

        struct GatedMaterialization {
            store: Arc<ReplicaStore>,
            transport: Arc<LocalTransport>,
            dst_loc: Location,
            pages: Vec<SequencePageTarget>,
            release: Arc<AtomicBool>,
            finished: bool,
        }
        impl SequenceMaterialization for GatedMaterialization {
            fn poll(&mut self) -> std::task::Poll<ReadOutcome> {
                if self.release.load(Ordering::Acquire) {
                    std::task::Poll::Ready(ReadOutcome::Complete)
                } else {
                    std::task::Poll::Pending
                }
            }
            fn cancel(&mut self) {}
            fn finish(&mut self) -> MaterializerFuture<'_, ()> {
                Box::pin(async move {
                    if self.finished {
                        return Ok(());
                    }
                    let mut rows = Vec::new();
                    for target in &self.pages {
                        let alloc = self.transport.allocate_replica(&self.dst_loc, 64).unwrap();
                        rows.push((target.page.clone(), target.target.clone(), alloc));
                    }
                    let _leases = self.store.adopt_completed_local(&rows, |_| {}).await.unwrap();
                    self.finished = true;
                    Ok(())
                })
            }
        }
        struct GatedMaterializer {
            store: Arc<ReplicaStore>,
            transport: Arc<LocalTransport>,
            dst_loc: Location,
            started: Arc<AtomicBool>,
            release: Arc<AtomicBool>,
        }
        impl SequenceMaterializer for GatedMaterializer {
            fn begin(
                &self,
                _scope: Arc<RequestScope>,
                pages: Vec<SequencePageTarget>,
            ) -> MaterializerFuture<'_, Box<dyn SequenceMaterialization>> {
                let store = self.store.clone();
                let transport = self.transport.clone();
                let dst_loc = self.dst_loc.clone();
                let started = self.started.clone();
                let release = self.release.clone();
                Box::pin(async move {
                    started.store(true, Ordering::Release);
                    Ok(Box::new(GatedMaterialization {
                        store,
                        transport,
                        dst_loc,
                        pages,
                        release,
                        finished: false,
                    }) as Box<dyn SequenceMaterialization>)
                })
            }
        }
        let started = Arc::new(AtomicBool::new(false));
        let release = Arc::new(AtomicBool::new(false));
        let materializer: Arc<dyn SequenceMaterializer> = Arc::new(GatedMaterializer {
            store: store.clone(),
            transport: transport.clone(),
            dst_loc: dst_loc.clone(),
            started: started.clone(),
            release: release.clone(),
        });
        scheduler
            .submit_prefix_match_compact_striped_with_policy(
                owner,
                2,
                10,
                vec![(template, dst_key)],
                None,
                vec![101, 102, 103],
                None,
                false,
                true,
                refs,
                metadata,
                Some(materializer),
            )
            .unwrap();

        // Wait until materialization has started (still gated & incomplete).
        let deadline = Instant::now() + Duration::from_secs(5);
        while !started.load(Ordering::Acquire) {
            if Instant::now() >= deadline {
                let st = scheduler.poll_request_operation(owner, 2, Some(10));
                panic!("gated materialization did not start; status={st:?}");
            }
            omni_native_runtime::io::sleep(Duration::from_millis(2)).await.unwrap();
        }

        // While Prefill materialization is still blocked, Decode's session preload
        // mailbox MUST ALREADY have received `CompactPrefix` for `[101, 102]`!
        assert!(
            mailbox.has_undelivered_preload(),
            "Decode mailbox must receive CompactPrefix right after discovery before Prefill materialization completes"
        );
        let status_mid = scheduler.poll_request_operation(owner, 2, Some(10)).unwrap().remove(0).status;
        assert!(
            !matches!(status_mid, TransferStatus::PrefixMatched { .. }),
            "PrefixWork must still be in-flight while materialization is gated, got {status_mid:?}"
        );
        let queued = mailbox.take_queued_for_test().unwrap().unwrap();
        assert_eq!(
            queued.iter().map(|p| p.page_id).collect::<Vec<_>>(),
            vec![101, 102]
        );

        // Now release Prefill materialization and wait for PrefixWork to commit.
        release.store(true, Ordering::Release);
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let status = scheduler.poll_request_operation(owner, 2, Some(10)).unwrap().remove(0).status;
            if matches!(status, TransferStatus::PrefixMatched { pages: 2, .. }) {
                break;
            }
            assert!(Instant::now() < deadline, "PrefixWork did not finish: {status:?}");
            omni_native_runtime::io::sleep(Duration::from_millis(2)).await.unwrap();
        }

        // Commit MUST NOT push a duplicate CompactPrefix into the mailbox.
        assert!(
            !mailbox.has_undelivered_preload(),
            "commit-time notification must not duplicate early CompactPrefix"
        );

        scheduler.shared.state.lock().jobs.remove(&999_001);
        scheduler.shared.state.lock().preload_sessions.remove(&session);
        scheduler.cancel_request(owner, 2).unwrap();
        scheduler.cancel_request(owner, 1).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !scheduler.release_request(owner, 2).unwrap() {
            assert!(Instant::now() < deadline);
            omni_native_runtime::io::sleep(Duration::from_millis(2)).await.unwrap();
        }
        while !scheduler.release_request(owner, 1).unwrap() {
            assert!(Instant::now() < deadline);
            omni_native_runtime::io::sleep(Duration::from_millis(2)).await.unwrap();
        }
        scheduler.close_owner(owner).unwrap();
        drop(seeded_leases);
    });
}

}

#[cfg(test)]
#[path = "../../../../tests/support/redis.rs"]
mod prefix_redis_fixture;
