//! Source half of a persistent prefetch: an original request job owns the
//! authenticated connection. Publication notifications contain real receipts;
//! a target admission or socket close is never a data-completion receipt.
use super::*;
use super::preload_protocol::{PreloadTarget,page_bytes};
use crate::{lifecycle::RequestScope,global_param::metadata::redis::RedisMetadata,
    service::remote::{RemoteConfig,PreloadRequest,PreloadSelector,PreloadBatchAttachment,PreloadBatchInstall,connect_preload}};
use crate::global_param::metadata::subscriptions::SequenceNotice;
use std::{io::{Read,Write},net::{TcpStream,Shutdown}};

#[derive(Clone)]
pub(super) enum Notice {
    Produced(Arc<super::super::request_refs::StagedRankPages>),
    Batch(Arc<super::producer_group::NativeProducerGroup>),
    Sequence(SequenceNotice),
    Prefix(Arc<Vec<PageIdentity>>),
    CompactPrefix(Arc<prefix::PrefixGroups>, usize),
    /// One completed production stage (layer group) emitted before terminal
    /// publication. Delivered strictly to forward highest-tier subscribers;
    /// reverse and peer subscriptions ignore incremental stage notices and
    /// receive only whole-batch post-publish updates.
    StagedWave {
        pages: Arc<Vec<PageIdentity>>,
        sources: Arc<std::collections::BTreeMap<PageIdentity, Vec<crate::global_param::metadata::redis::PublishedReplica>>>,
        page_indices: Arc<std::collections::BTreeMap<PageIdentity, u32>>,
        stream_id: u64,
        stage_id: u32,
        total_stages: u32,
        commit: bool,
        abort: bool,
        page_valid_tokens: Vec<(u64, u32, u32)>,
    },
}
impl Notice {
    fn producers(&self)->impl Iterator<Item=&Arc<super::super::request_refs::StagedRankPages>> {
        let single=match self {Self::Produced(proof)=>Some(proof),_=>None};
        let group=match self {Self::Batch(group)=>group.producers.as_slice(),_=>&[]};
        single.into_iter().chain(group.iter().map(|(_,proof)|proof))
    }
    fn pages(&self,cursors:&mut std::collections::BTreeMap<String,(usize,u64)>)->(Vec<PageIdentity>,Vec<(String,usize,PageIdentity)>) {match self {
        Self::Produced(_) | Self::Batch(_)=>(self.producers().flat_map(|rows|rows.rows.iter().map(|(page,_,_)|page.clone())).collect(),vec![]),
        Self::Sequence(SequenceNotice {parameter,data,..})=>{
            let mut pages=Vec::new();
            data.visit(&mut |kind,name,rows| {
                let key=serde_json::to_string(&(parameter,kind,name)).expect("preload stream identity");
                let start=match cursors.get(&key) {
                    Some((count,last)) if *count>0 && *count<=rows.len()=>if rows.page(*count-1).page_id==*last {*count} else {*count-1},
                    _=>0,
                };
                pages.extend((start..rows.len()).map(|index|(key.clone(),index,rows.page(index).clone())));
                if rows.len()>0 {cursors.insert(key,(rows.len(),rows.page(rows.len()-1).page_id));} else {cursors.remove(&key);}
            });(vec![],pages)
        },
        Self::Prefix(pages)=>(pages.as_ref().clone(),vec![]),
        Self::CompactPrefix(groups,count)=>(groups.preload_pages(*count),vec![]),
        Self::StagedWave {pages,..}=>(pages.as_ref().clone(),vec![]),
    }}
}
const COMPACT_PREFIX_DEDUP_MAX_TEMPLATES: usize = 8;
const COMPACT_PREFIX_DEDUP_MAX_IDS: usize = 8192;
enum DeliveredCompactPrefix {
    SortedIds(Vec<u64>),
    Digest([u8; 32]),
}
impl DeliveredCompactPrefix {
    fn digest_ids(sorted_ids: &[u64]) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&(sorted_ids.len() as u64).to_le_bytes());
        for &id in sorted_ids {
            hasher.update(&id.to_le_bytes());
        }
        *hasher.finalize().as_bytes()
    }
    fn from_sorted_ids(sorted_ids: Vec<u64>) -> Self {
        if sorted_ids.len() <= COMPACT_PREFIX_DEDUP_MAX_IDS {
            Self::SortedIds(sorted_ids)
        } else {
            Self::Digest(Self::digest_ids(&sorted_ids))
        }
    }
    fn covers(&self, sorted_ids: &[u64]) -> bool {
        match self {
            Self::SortedIds(existing) => {
                let mut idx = 0usize;
                for &target in sorted_ids {
                    while idx < existing.len() && existing[idx] < target {
                        idx += 1;
                    }
                    if idx >= existing.len() || existing[idx] != target {
                        return false;
                    }
                }
                true
            }
            Self::Digest(digest) => Self::digest_ids(sorted_ids) == *digest,
        }
    }
}
struct Queued {pages:Vec<PageIdentity>,sequence:std::collections::BTreeMap<(String,usize),PageIdentity>,proofs:Vec<Notice>,bytes:usize}
struct MailboxState {
    notified_at:Instant,
    batches:std::collections::VecDeque<Queued>,
    pending:Option<Queued>,
    flight_active:bool,
    error:Option<String>,
    cursors:std::collections::BTreeMap<String,(usize,u64)>,
    versions:std::collections::BTreeMap<String,u64>,
    compact_prefixes:Vec<([u8; 32], DeliveredCompactPrefix)>,
}
impl MailboxState {
    fn new() -> Self {
        Self {
            notified_at: Instant::now(),
            batches: Default::default(),
            pending: None,
            flight_active: false,
            error: None,
            cursors: Default::default(),
            versions: Default::default(),
            compact_prefixes: Vec::new(),
        }
    }
    fn compact_prefix_covered(&self, templates_hash: &[u8; 32], sorted_ids: &[u64]) -> bool {
        self.compact_prefixes
            .iter()
            .find(|(hash, _)| hash == templates_hash)
            .is_some_and(|(_, delivered)| delivered.covers(sorted_ids))
    }
    fn record_compact_prefix(&mut self, templates_hash: [u8; 32], sorted_ids: Vec<u64>) {
        if let Some((_, existing)) = self.compact_prefixes.iter_mut().find(|(hash, _)| *hash == templates_hash) {
            match existing {
                DeliveredCompactPrefix::SortedIds(prev) => {
                    if prev.len().saturating_add(sorted_ids.len()) <= COMPACT_PREFIX_DEDUP_MAX_IDS {
                        prev.extend(sorted_ids);
                        prev.sort_unstable();
                        prev.dedup();
                    } else {
                        *existing = DeliveredCompactPrefix::from_sorted_ids(sorted_ids);
                    }
                }
                DeliveredCompactPrefix::Digest(_) => {
                    *existing = DeliveredCompactPrefix::from_sorted_ids(sorted_ids);
                }
            }
            return;
        }
        if self.compact_prefixes.len() >= COMPACT_PREFIX_DEDUP_MAX_TEMPLATES {
            self.compact_prefixes.remove(0);
        }
        self.compact_prefixes.push((templates_hash, DeliveredCompactPrefix::from_sorted_ids(sorted_ids)));
    }
}
pub(super) struct Mailbox {subscription:bool,target:PreloadTarget,session:String,max_bytes:usize,state:Mutex<MailboxState>}
impl Mailbox {
    pub(super) fn session(&self)->&str {&self.session}
    pub(super) fn target(&self)->&PreloadTarget {&self.target}
    pub(crate) fn is_downstream(&self) -> bool {
        self.target.direction == super::preload_protocol::PreloadDirection::Forward
    }
    pub(crate) fn is_forward_highest(&self) -> bool {
        self.target.supports_staged_transfer()
    }
    pub(crate) fn is_reverse_or_cold(&self) -> bool {
        self.target.is_reverse_or_cold()
    }
    pub(crate) fn has_undelivered_preload(&self) -> bool {
        let state = self.state.lock();
        state.flight_active || state.pending.is_some() || !state.batches.is_empty()
    }
    #[cfg(test)]
    pub(crate) fn test_with_target(target: PreloadTarget) -> Self {
        Self {
            subscription: true,
            target,
            session: "test".into(),
            max_bytes: 1 << 20,
            state: Mutex::new(MailboxState::new()),
        }
    }
    #[cfg(test)]
    pub(crate) fn take_queued_for_test(&self) -> Result<Option<Vec<PageIdentity>>> {
        let item = self.take_queued()?;
        self.state.lock().flight_active = false;
        Ok(item.map(|queued| queued.pages))
    }
    fn take_queued(&self)->Result<Option<Queued>> {
        let mut state=self.state.lock();
        // Discovery awaits allow another publisher to fail this intent. Check
        // and dequeue under the same lock; retain proofs for normal close on error.
        if let Some(error)=&state.error {return Err(DataFlowError::Exhausted(error.clone()));}
        let item=state.batches.pop_front().or_else(||state.pending.take());
        if item.is_some() {state.flight_active=true;}
        Ok(item)
    }
    pub fn push(&self,notice:Notice) {
        if !self.subscription {return;}
        // Subscription direction gate: only forward highest-tier subscribers
        // receive incremental layer-wise/stage-wise preload waves; reverse and
        // peer subscriptions wait for the normal one-shot post-publish notice.
        if matches!(&notice, Notice::StagedWave { .. }) && !self.target.supports_staged_transfer() {
            return;
        }
        // Never echo read-only prefix hits back upstream over a reverse
        // or cold below-L1 sibling feedback subscription.
        if matches!(&notice, Notice::Prefix(_) | Notice::CompactPrefix(_, _))
            && (self.target.direction == super::preload_protocol::PreloadDirection::Reverse
                || self.target.placement == super::preload_protocol::PreloadPlacement::BelowL1)
        {
            return;
        }
        if matches!(&notice,Notice::Sequence(SequenceNotice {session,..}) if session!=&self.session) {return;}
        let mut state=self.state.lock();
        state.notified_at=Instant::now();
        if state.error.is_some() {return;}
        let version=match &notice {Notice::Sequence(SequenceNotice {parameter,version,..})=>Some((parameter.clone(),*version)),_=>None};
        if version.as_ref().is_some_and(|(parameter,version)|state.versions.get(parameter).is_some_and(|old|old>=version)) {return;}
        // Only Sequence mutates stream cursors. Other notices use an empty
        // scratch map for page extraction and retain the original cursor map.
        let mut cursors=if version.is_some() {state.cursors.clone()} else {Default::default()};
        let mut compact_prefix_dedup: Option<([u8; 32], Vec<u64>)> = None;
        // Fast path for compact prefix notices: evaluate exact filter & budget
        // directly from the compact template/id axes before materializing
        // potentially tens of thousands of PageIdentity clones.
        if let Notice::CompactPrefix(groups, count) = &notice {
            let version_bytes=state.versions.keys().map(|key|key.capacity()+128).sum::<usize>();
            let cursor_count=state.cursors.len();
            let cursor_bytes=state.cursors.keys().map(|key|key.len()+128).sum::<usize>();
            if cursor_count>4096 || state.versions.len()>4096 || cursor_bytes+version_bytes>self.max_bytes/8 {
                state.error=Some("preload stream cursor metadata budget".into());return;
            }
            if let Some((matching_pages, matching_bytes)) = groups.compact_preload_budget(
                *count,
                self.target.revision.as_str(),
                &self.target.parameters,
                page_bytes,
            ) {
                if matching_pages == 0 {
                    return;
                }
                if let Some((templates_hash, selected_ids)) = groups.compact_preload_dedup_key(
                    *count,
                    self.target.revision.as_str(),
                    &self.target.parameters,
                ) {
                    if state.compact_prefix_covered(&templates_hash, &selected_ids) {
                        return;
                    }
                    compact_prefix_dedup = Some((templates_hash, selected_ids));
                }
                let batch_bytes = state.batches.iter().map(|queued| queued.bytes).sum::<usize>();
                let estimated = matching_bytes.saturating_mul(16);
                if estimated.saturating_add(batch_bytes) > self.max_bytes && state.pending.is_none() {
                    state.error = Some(format!(
                        "preload source pending metadata budget: estimated={estimated} limit={} pages={matching_pages} sequence=0",
                        self.max_bytes
                    ));
                    return;
                }
            }
        }
        let (mut pages,mut sequence)=notice.pages(&mut cursors);
        let added=version.as_ref().filter(|(parameter,_)|!state.versions.contains_key(parameter));
        let version_bytes=state.versions.keys().map(|key|key.capacity()+128).sum::<usize>()
            +added.map_or(0,|(parameter,_)|parameter.capacity()+128);
        let (cursor_count,cursor_bytes)=if version.is_some() {
            (cursors.len(),cursors.keys().map(|key|key.capacity()+128).sum::<usize>())
        } else {
            // String::clone in the original snapshot retains its length, not
            // spare capacity. Preserve that budget even for overallocated keys.
            (state.cursors.len(),state.cursors.keys().map(|key|key.len()+128).sum::<usize>())
        };
        if cursor_count>4096 || state.versions.len()+usize::from(added.is_some())>4096
            || cursor_bytes+version_bytes>self.max_bytes/8 {
            state.error=Some("preload stream cursor metadata budget".into());return;
        }
        pages.retain(|p|p.revision.as_ref()==self.target.revision.as_str() && self.target.parameters.iter().any(|name|name.as_str()==p.parameter.as_ref()));
        sequence.retain(|(_,_,p)|p.revision.as_ref()==self.target.revision.as_str() && self.target.parameters.iter().any(|name|name.as_str()==p.parameter.as_ref()));
        if matches!(&notice,Notice::Batch(_)) {
            if let Err(error)=check_producer_proofs(std::slice::from_ref(&notice)) {state.error=Some(error.to_string());return;}
            pages.sort_unstable();pages.dedup();
            // Authoritative post-publish `Notice::Batch` supersedes any
            // speculative pre-publish `StagedWave` items still queued behind an
            // in-flight frame. Drop queued staged waves first so they never
            // consume metadata budget or starve full publication delivery.
            state.batches.retain(|queued| !queued.proofs.iter().any(|p| matches!(p, Notice::StagedWave { .. })));
            // A batch is one immutable command, including empty contributions.
            // Charge retained proofs, not just selected/deduplicated pages.
            let bytes=notice.producers().map(|proof|128+proof.rows.iter().map(|(page,_,_)|page_bytes(page).saturating_mul(16)).sum::<usize>()).sum::<usize>();
            let pending_bytes=state.pending.as_ref().map_or(0,|queued|queued.bytes)+state.batches.iter().map(|queued|queued.bytes).sum::<usize>();
            if state.batches.len()>=crate::global_param::limits::PRELOAD_MAX_QUEUED_BATCHES || pending_bytes.saturating_add(bytes)>self.max_bytes {
                state.error=Some("preload publication batch metadata budget".into());return;
            }
            state.batches.push_back(Queued {pages,sequence:Default::default(),proofs:vec![notice],bytes});
            return;
        }
        if matches!(&notice, Notice::StagedWave { .. }) {
            let is_control_frame = matches!(
                &notice,
                Notice::StagedWave { commit: true, .. } | Notice::StagedWave { abort: true, .. }
            );
            if pages.is_empty() && !is_control_frame { return; }
            pages.sort_unstable();
            pages.dedup();
            let bytes = pages.iter().map(page_bytes).sum::<usize>().saturating_mul(16).max(128);
            let pending_bytes = state.pending.as_ref().map_or(0, |queued| queued.bytes)
                + state.batches.iter().map(|queued| queued.bytes).sum::<usize>();
            if state.batches.len() >= crate::global_param::limits::PRELOAD_MAX_QUEUED_BATCHES
                || pending_bytes.saturating_add(bytes) > self.max_bytes
            {
                // Staged waves are strictly best-effort latency hiding; never
                // poison the persistent subscription mailbox on backpressure.
                // Terminal post-publish `Notice::Batch` or Decode takeover will
                // materialize any skipped layers atomically.
                return;
            }
            state.batches.push_back(Queued {
                pages,
                sequence: Default::default(),
                proofs: vec![notice],
                bytes,
            });
            return;
        }
        if pages.is_empty() && sequence.is_empty() && version.is_none() {return;}
        pages.sort_unstable();
        pages.dedup();
        let batch_bytes=state.batches.iter().map(|queued|queued.bytes).sum::<usize>();
        let queued=state.pending.get_or_insert_with(||Queued {pages:vec![],sequence:Default::default(),proofs:vec![],bytes:0});
        if version.is_some() {
            // Replace only not-yet-sent stream positions. A superseded tail
            // must not be dispatched later after its staged source retires.
            queued.sequence.retain(|(stream,index),_|cursors.get(stream).is_some_and(|(count,_)|index<count));
            for (stream,index,page) in sequence {queued.sequence.insert((stream,index),page);}
        }
        queued.pages.extend(pages);
        // Repeated publication/prefix notices may describe the same page.
        // Keep one desired descriptor while retaining every producer proof
        // below until the receiver acknowledges actual readiness.
        queued.pages.sort_unstable();
        queued.pages.dedup();
        let bytes=queued.pages.iter().chain(queued.sequence.values()).map(page_bytes).sum::<usize>().saturating_mul(16);
        // The original job's pending payload, not an unbounded publication
        // queue. Overflow is an explicit failed intent; it cannot lose a page.
        if bytes.saturating_add(batch_bytes)>self.max_bytes {
            state.error=Some(format!("preload source pending metadata budget: estimated={bytes} limit={} pages={} sequence={}",
                self.max_bytes,queued.pages.len(),queued.sequence.len()));return;
        }
        queued.bytes=bytes;
        // Native producers retain the actual canonical source leases. A sequence
        // receipt carries immutable metadata, not a physical lease; retaining
        // its full manifest per increment would defeat bounded continuation.
        // The receiver independently acquires exact published source leases.
        if matches!(notice,Notice::Produced(_)) {queued.proofs.push(notice);}
        if let Some((parameter,version))=version {state.cursors=cursors;state.versions.insert(parameter,version);}
        if let Some((templates_hash, selected_ids)) = compact_prefix_dedup {
            state.record_compact_prefix(templates_hash, selected_ids);
        }
    }
}
/// Subscription and publication may have different request owners. A live
/// subscriber does not authorize sending a cancelled publisher's retained data.
pub(super) fn check_producer_proofs(proofs:&[Notice])->Result<()> {
    for notice in proofs {
        if let Notice::Batch(group)=notice {group.producers()?;}
        for proof in notice.producers() {
            proof.validate_published()?;
        }
    }
    Ok(())
}
/// A production notification already owns exact physical proofs. Preserve
/// their descriptors through send; discovery may only serve pages for which
/// this flight has no producer proof (sequence/prefix notifications).
pub(super) fn retained_produced_sources(proofs:&[Notice],pages:&[PageIdentity])
    ->Result<std::collections::BTreeMap<PageIdentity,Vec<crate::global_param::metadata::redis::PublishedReplica>>> {
    check_producer_proofs(proofs)?;
    let selected=pages.iter().collect::<std::collections::BTreeSet<_>>();
    let mut sources=std::collections::BTreeMap::<_,Vec<_>>::new();
    for proof in proofs.iter().flat_map(Notice::producers) {
        for (page,replica,allocation) in &proof.rows {
            if !selected.contains(page) {continue;}
            let descriptor=crate::global_param::metadata::redis::PublishedReplica::from_allocation(replica,allocation)?;
            let rows=sources.entry(page.clone()).or_default();
            if !rows.contains(&descriptor) {rows.push(descriptor);}
        }
    }
    for notice in proofs {
        if let Notice::StagedWave { sources: wave_sources, .. } = notice {
            for page in pages {
                if let Some(descriptors) = wave_sources.get(page) {
                    let rows = sources.entry(page.clone()).or_default();
                    for descriptor in descriptors {
                        if !rows.contains(descriptor) {
                            rows.push(descriptor.clone());
                        }
                    }
                }
            }
        }
    }
    Ok(sources)
}
fn retained_page_indices(
    store: &crate::global_param::replicas::ReplicaStore,
    proofs: &[Notice],
    pages: &[PageIdentity],
) -> std::collections::BTreeMap<PageIdentity, u32> {
    let selected = pages.iter().collect::<std::collections::BTreeSet<_>>();
    let mut out = std::collections::BTreeMap::new();
    for proof in proofs.iter().flat_map(Notice::producers) {
        if proof.row_logical_positions.len() == proof.rows.len() {
            for ((page, replica_key, _), &pos) in proof.rows.iter().zip(&proof.row_logical_positions) {
                if selected.contains(page) {
                    let stripe = store.registered_target_page_stripe(replica_key);
                    let global_pos = if stripe.is_full() {
                        pos
                    } else {
                        pos.saturating_mul(stripe.stride).saturating_add(stripe.first)
                    };
                    out.entry(page.clone()).or_insert(global_pos);
                }
            }
        }
    }
    for notice in proofs {
        if let Notice::StagedWave { page_indices, .. } = notice {
            for page in pages {
                if let Some(&pos) = page_indices.get(page) {
                    out.entry(page.clone()).or_insert(pos);
                }
            }
        }
    }
    out
}
fn retained_macro_blocks(
    store: &crate::global_param::replicas::ReplicaStore,
    pages: &[PageIdentity],
    page_indices: &std::collections::BTreeMap<PageIdentity, u32>,
) -> Vec<super::preload_protocol::MacroBlockHint> {
    if !store.macro_page_policy().enabled() || pages.is_empty() {
        return Vec::new();
    }
    let max_hints = crate::global_param::limits::PRELOAD_MAX_MACRO_BLOCKS_PER_UPDATE;
    let max_fines = crate::global_param::limits::PRELOAD_MAX_FINE_PAGES_PER_MACRO_BLOCK;
    let mut out: Vec<super::preload_protocol::MacroBlockHint> = Vec::new();
    let mut seen_boundaries: std::collections::HashSet<(
        crate::global_param::replicas::macro_page::MacroNamespace,
        u64,
    )> = std::collections::HashSet::new();
    let mut seen_fine_probes: std::collections::HashSet<(
        crate::global_param::replicas::macro_page::MacroNamespace,
        u64,
    )> = std::collections::HashSet::new();
    let macro_dir = store.macro_directory();
    for page in pages {
        if out.len() >= max_hints {
            break;
        }
        if store.effective_macro_pages_for(page) <= 1 {
            continue;
        }
        let ns = crate::global_param::replicas::macro_page::MacroNamespace::from_page(page);
        if !seen_fine_probes.insert((ns.clone(), page.page_id)) {
            continue;
        }
        for boundary_id in macro_dir.template_boundaries_for_fine_page(&ns, page.page_id) {
            if out.len() >= max_hints {
                break;
            }
            if !seen_boundaries.insert((ns.clone(), boundary_id)) {
                continue;
            }
            let Some((fine_ids, macro_index)) =
                macro_dir.full_block_template_for_boundary(&ns, boundary_id)
            else {
                continue;
            };
            if fine_ids.is_empty() || fine_ids.len() > max_fines || !fine_ids.contains(&boundary_id) {
                continue;
            }
            out.push(super::preload_protocol::MacroBlockHint {
                parameter: ns.parameter.to_string(),
                revision: ns.revision.to_string(),
                schema: ns.schema.to_string(),
                macro_page_id: boundary_id,
                macro_index,
                fine_page_ids: fine_ids,
                is_complete: true,
                valid_tokens: 0,
            });
        }
        // Also piggyback unified local incomplete sub-macro / partial-tail blocks
        // so reverse `Decode -> Prefill` and peer receivers mount them uniformly
        // into `MacroDirectory` without publishing to Redis `:gb:`.
        for (tail_id, macro_index, fine_ids, valid_tokens) in
            macro_dir.mounted_incomplete_blocks_for_fine_page(&ns, page.page_id)
        {
            if out.len() >= max_hints {
                break;
            }
            if !seen_boundaries.insert((ns.clone(), tail_id)) {
                continue;
            }
            if fine_ids.is_empty() || fine_ids.len() > max_fines || !fine_ids.contains(&tail_id) {
                continue;
            }
            out.push(super::preload_protocol::MacroBlockHint {
                parameter: ns.parameter.to_string(),
                revision: ns.revision.to_string(),
                schema: ns.schema.to_string(),
                macro_page_id: tail_id,
                macro_index,
                fine_page_ids: fine_ids,
                is_complete: false,
                valid_tokens,
            });
        }
    }
    // Cold-prompt staged layer-wise waves may arrive before final adoption
    // registers templates in `MacroDirectory`; derive complete `[m*K .. (m+1)*K)`
    // blocks directly from contiguous `page_indices` when available.
    if !page_indices.is_empty() && out.len() < max_hints {
        let mut by_ns: std::collections::HashMap<
            crate::global_param::replicas::macro_page::MacroNamespace,
            (usize, std::collections::BTreeMap<u32, u64>),
        > = std::collections::HashMap::new();
        for (page, &logical_idx) in page_indices {
            let k = store.effective_macro_pages_for(page);
            if k <= 1 || k > max_fines {
                continue;
            }
            let ns = crate::global_param::replicas::macro_page::MacroNamespace::from_page(page);
            by_ns
                .entry(ns)
                .or_insert_with(|| (k, std::collections::BTreeMap::new()))
                .1
                .entry(logical_idx)
                .or_insert(page.page_id);
        }
        for (ns, (k, idx_to_pid)) in by_ns {
            let Some(&max_idx) = idx_to_pid.keys().next_back() else {
                continue;
            };
            let k_u32 = k as u32;
            let num_blocks = (max_idx / k_u32).saturating_add(1);
            for m in 0..num_blocks {
                if out.len() >= max_hints {
                    break;
                }
                let start = m.saturating_mul(k_u32);
                let mut fines = Vec::with_capacity(k);
                let mut complete = true;
                for offset in 0..k_u32 {
                    if let Some(&pid) = idx_to_pid.get(&(start + offset)) {
                        fines.push(pid);
                    } else {
                        complete = false;
                        break;
                    }
                }
                if !complete {
                    continue;
                }
                let boundary_id = *fines.last().unwrap();
                if !seen_boundaries.insert((ns.clone(), boundary_id)) {
                    continue;
                }
                out.push(super::preload_protocol::MacroBlockHint {
                    parameter: ns.parameter.to_string(),
                    revision: ns.revision.to_string(),
                    schema: ns.schema.to_string(),
                    macro_page_id: boundary_id,
                    macro_index: m,
                    fine_page_ids: fines,
                    is_complete: true,
                    valid_tokens: 0,
                });
            }
        }
    }
    out
}
/// One MM's complete original publication group is one source command. The
/// group retains all rank/device/pool proofs, including empty contributions;
/// the target does not infer membership from pages or arriving connections.
fn publication_install(proofs:&[Notice],pages:&[PageIdentity])->Result<Option<PreloadBatchInstall>> {
    let [Notice::Batch(group)]=proofs else {return Ok(None)};
    let producers=group.producers()?;
    let first=producers.first().ok_or_else(||DataFlowError::Invalid("empty publication group".into()))?;
    let (_,replica)=first.1.allocated_members().and_then(|members|members.first()
        .ok_or_else(||DataFlowError::Invalid("publication group has no allocated members".into())))?;
    let provider=&replica.location.endpoint;let epoch=replica.location.epoch;
    for (_,proof) in producers {
        for (_,replica) in proof.allocated_members()? {
            if replica.location.endpoint!=*provider || replica.location.epoch!=epoch {
                return Err(DataFlowError::Invalid("publication group must retain one original MM source".into()));
            }
        }
    }
    let digest=crate::util::hash_json(&(provider,first.1.scope.owner(),first.1.scope.request(),
        group.allocation_operation,producers.iter().map(|(operation,_)|*operation).collect::<Vec<_>>()))?;
    let member=super::preload_batch::PreloadSourceMember {participant:blake3::Hash::from(digest).to_hex().to_string(),
        provider:provider.clone(),epoch};
    let install=PreloadBatchInstall {members:vec![PreloadSourceAssignment {source:member.clone(),pages:pages.to_vec()}],member};
    install.validate()?;Ok(Some(install))
}

struct Flight {
    install:Option<PreloadBatchInstall>,
    staged:Option<super::preload_protocol::StagedUpdateMeta>,
    version:u64,
    pages:Vec<PageIdentity>,
    _proofs:Vec<Notice>,
    assigned_sources:Option<std::collections::BTreeMap<PageIdentity,Vec<crate::global_param::metadata::redis::PublishedReplica>>>,
    page_indices:std::collections::BTreeMap<PageIdentity,u32>,
    macro_blocks:Vec<super::preload_protocol::MacroBlockHint>,
    offset:usize,
    frame_end:usize,
    macro_blocks_sent:usize,
    macro_frame_end:usize,
    output:Vec<u8>,
    written:usize,
    sent:bool,
    last_progress:Instant,
}
struct SourceState {
    channel:Option<TcpStream>,
    epoch:Option<u64>,
    flight:Option<Flight>,
    version:u64,
    input:Vec<u8>,
    retry:Instant,
    backoff:u64,
    staged_stream_pages:std::collections::HashMap<u64, (Vec<PageIdentity>, std::collections::BTreeMap<PageIdentity, u32>)>,
}
impl SourceState {
    fn retry_at(&self,mailbox:&MailboxState)->Instant {
        // An idle polling deadline must not delay a newly committed publication.
        // Keep connection backoff while a flight exists; queued successors must
        // not turn an unavailable destination into a busy retry loop.
        if mailbox.error.is_some() || (self.flight.is_none()
            && (mailbox.pending.is_some() || !mailbox.batches.is_empty())) {
            mailbox.notified_at
        } else {self.retry}
    }
}
pub(crate) type LocalPreloadBindings=Arc<dyn Fn(&PreloadTarget)->Result<Vec<super::preload::PreloadBinding>>+Send+Sync>;

pub(super) struct SourceWork {
    scope:Arc<RequestScope>,batch:Option<PreloadBatchAttachment>,pub mailbox:Arc<Mailbox>,metadata:Arc<RedisMetadata>,config:RemoteConfig,
    state:omni_native_runtime::io::AsyncMutex<SourceState>,meta_poll_at:Mutex<Instant>,
    local_bindings:Option<LocalPreloadBindings>,
}
impl SourceWork {
    pub fn connection_limit(&self)->usize {self.config.max_connections}
    /// Check whether a same-MM subscription notice is already satisfied on this
    /// MM without serializing a loopback TCP preload flight. Validates every
    /// target binding in bounded chunks (never tripping the wire metadata cap
    /// on read-only local checks) and accepts either the primary target or its
    /// registered cold fallback tier when `placement == Highest`.
    fn already_satisfied_locally(&self,shared:&Shared,pages:&[PageIdentity])->bool {
        matches!(self.check_local_target(shared, pages), Ok(true))
    }
    fn check_local_target(&self,shared:&Shared,pages:&[PageIdentity])->Result<bool> {
        let Some(resolve)=&self.local_bindings else {return Ok(false);};
        let bindings=match resolve(&self.mailbox.target) {
            Ok(bindings)=>bindings,
            Err(error @ DataFlowError::NotFound(_))=>return Err(error),
            Err(_)=>return Ok(false),
        };
        if bindings.is_empty() {return Ok(false);}
        let mut by_component:HashMap<(&str,&str,&str,&str),Vec<usize>,ahash::RandomState>=HashMap::default();
        let mut known_schemas:HashSet<(&str,&str,&str),ahash::RandomState>=HashSet::default();
        for (index,binding) in bindings.iter().enumerate() {
            by_component.entry((binding.parameter.as_str(),binding.revision.as_str(),binding.schema.as_str(),binding.component.as_str()))
                .or_default().push(index);
            known_schemas.insert((binding.parameter.as_str(),binding.revision.as_str(),binding.schema.as_str()));
        }
        let mut matched_any=false;
        let mut batch:Vec<(PageIdentity,ReplicaKey)>=Vec::with_capacity(crate::global_param::limits::DEFAULT_WIRE_BATCH_ROWS);
        let mut batch_fallbacks:Vec<Option<ReplicaKey>>=Vec::with_capacity(crate::global_param::limits::DEFAULT_WIRE_BATCH_ROWS);
        let flush_batch=|batch:&mut Vec<(PageIdentity,ReplicaKey)>,fallbacks:&mut Vec<Option<ReplicaKey>>|->bool {
            if batch.is_empty() {return true;}
            let Ok(leases)=shared.store.acquire_available_batch(batch.as_slice()) else {return false;};
            let mut fallback_checks=Vec::new();
            for (((page,_),fallback),lease) in batch.iter().zip(fallbacks.iter()).zip(leases) {
                if lease.is_some() {continue;}
                match fallback {
                    Some(key)=>fallback_checks.push((page.clone(),key.clone())),
                    None=>return false,
                }
            }
            batch.clear();
            fallbacks.clear();
            if fallback_checks.is_empty() {return true;}
            matches!(shared.store.acquire_available_batch(fallback_checks.as_slice()),Ok(leases) if leases.iter().all(Option::is_some))
        };
        for page in pages {
            let key=(page.parameter.as_ref(),page.revision.as_ref(),page.schema.as_ref(),page.component.as_ref());
            if let Some(indices)=by_component.get(&key) {
                for &index in indices {
                    matched_any=true;
                    let binding=&bindings[index];
                    batch.push((page.clone(),binding.target.clone()));
                    batch_fallbacks.push(binding.fallback.clone());
                    if batch.len()==crate::global_param::limits::DEFAULT_WIRE_BATCH_ROWS {
                        if !flush_batch(&mut batch,&mut batch_fallbacks) {return Ok(false);}
                    }
                }
            } else if !known_schemas.contains(&(page.parameter.as_ref(),page.revision.as_ref(),page.schema.as_ref())) {
                return Ok(false);
            }
        }
        if !matched_any && !pages.is_empty() {return Ok(false);}
        Ok(flush_batch(&mut batch,&mut batch_fallbacks))
    }
    /// True only once every queued publication notice has been sent to the
    /// downstream preload target AND acknowledged as `state == "ready"`.
    pub(crate) fn has_undelivered_preload(&self) -> bool {
        let mailbox = self.mailbox.state.lock();
        mailbox.flight_active || mailbox.pending.is_some() || !mailbox.batches.is_empty()
    }
    /// Rich diagnostic snapshot for integrity timeout reporting. Never blocks.
    pub(crate) fn diagnostic_state(&self) -> String {
        let target = self.mailbox.target();
        let (has_pending, pending_pages, batches, has_error) = {
            let mailbox = self.mailbox.state.lock();
            (
                mailbox.pending.is_some(),
                mailbox
                    .pending
                    .as_ref()
                    .map_or(0, |q| q.pages.len() + q.sequence.len()),
                mailbox.batches.len(),
                mailbox.error.as_deref().map(str::to_owned),
            )
        };
        let flight_info = match self.state.try_lock() {
            Ok(state) => match &state.flight {
                Some(flight) => format!(
                    "flight(ver={},pages={},off={}/{},sent={},out={},chan={})",
                    flight.version,
                    flight.pages.len(),
                    flight.offset,
                    flight.pages.len(),
                    flight.sent,
                    flight.output.len(),
                    state.channel.is_some()
                ),
                None => format!("flight=none,chan={}", state.channel.is_some()),
            },
            Err(_) => "state_locked".to_string(),
        };
        match has_error {
            Some(err) => format!(
                "target={},role={},placement={:?},pending={}({}),batches={},{flight_info},err={err}",
                target.endpoint, target.role, target.placement, has_pending, pending_pages, batches
            ),
            None => format!(
                "target={},role={},placement={:?},pending={}({}),batches={},{flight_info}",
                target.endpoint, target.role, target.placement, has_pending, pending_pages, batches
            ),
        }
    }
    pub fn retry_at(&self)->Option<Instant> {
        let state=self.state.try_lock().ok()?;
        let mailbox=self.mailbox.state.lock();
        Some(state.retry_at(&mailbox))
    }
    async fn close(&self) {let mut state=self.state.lock().await;if let Some(channel)=state.channel.take() {let _=channel.shutdown(Shutdown::Both);}state.flight.take();state.staged_stream_pages.clear();let mut mailbox=self.mailbox.state.lock();mailbox.flight_active=false;mailbox.pending.take();mailbox.batches.clear();mailbox.error.get_or_insert_with(||"preload intent closed".into());}
    async fn step(&self,shared:&Shared,cancelled:bool)->Result<()> {
        if cancelled {return Err(DataFlowError::Cancelled);}self.scope.check()?;
        {
            let mailbox=self.mailbox.state.lock();
            if let Some(error)=&mailbox.error {return Err(DataFlowError::Exhausted(error.clone()));}
            // A different publisher may be cancelled while an older flight
            // waits for ACK. Its queued proofs still pin the original resources;
            // validate them before any metadata/connect await, not only on pop.
            // Failure uses run's original close path to drain the whole intent.
            for queued in mailbox.batches.iter().chain(mailbox.pending.iter()) {
                check_producer_proofs(&queued.proofs)?;
            }
        }
        // Publication notices are fast path. Poll registered sequence schemas as
        // a recovery path for a subscriber that joined after a commit or
        // missed an in-process notification. Resources without a sequence schema perform no session metadata IO.
        let poll_now={let mut at=self.meta_poll_at.lock();if Instant::now()<*at {false} else {*at=Instant::now()+crate::global_param::limits::RECOVERY_POLL_INTERVAL;true}};
        if poll_now && self.batch.is_none() {for parameter in &self.mailbox.target.parameters {
            let seen=self.mailbox.state.lock().versions.get(parameter).copied().unwrap_or(0);
            match self.metadata.discover_sequence(parameter,&self.mailbox.session,seen).await {
                Ok(Some(notice))=>self.mailbox.push(Notice::Sequence(notice)),
                Ok(None)|Err(DataFlowError::Stale(_))=>{},
                Err(error)=>return Err(error),
            }
        }}
        let mut state=self.state.lock().await;
        if state.flight.is_none() {
            let queued=self.mailbox.take_queued()?;
            if let Some(mut queued)=queued {
                queued.pages.extend(queued.sequence.into_values());
                let staged_meta = queued.proofs.iter().find_map(|notice| match notice {
                    Notice::StagedWave { stream_id, stage_id, total_stages, commit, abort, page_valid_tokens, .. } => {
                        Some(super::preload_protocol::StagedUpdateMeta {
                            stream_id: *stream_id,
                            stage_id: *stage_id,
                            total_stages: *total_stages,
                            commit: *commit,
                            abort: *abort,
                            page_valid_tokens: page_valid_tokens.clone(),
                        })
                    }
                    _ => None,
                });
                if queued.pages.is_empty()
                    && staged_meta.is_none()
                    && !queued.proofs.iter().any(|notice|matches!(notice,Notice::Batch(_)))
                {
                    self.mailbox.state.lock().flight_active=false;
                    shared.events.notify();
                    state.retry=Instant::now()+crate::global_param::limits::FAST_POLL_INTERVAL;
                    return Ok(());
                }
                queued.pages.sort_unstable();queued.pages.dedup();
                if self.batch.is_none() && staged_meta.is_none() && self.check_local_target(shared,&queued.pages)? {
                    check_producer_proofs(&queued.proofs)?;
                    self.mailbox.state.lock().flight_active=false;
                    shared.events.notify();
                    let more={
                        let mailbox=self.mailbox.state.lock();
                        mailbox.pending.is_some() || !mailbox.batches.is_empty()
                    };
                    state.retry=if more {Instant::now()} else {Instant::now()+crate::global_param::limits::FAST_POLL_INTERVAL};
                    return Ok(());
                }
                let install=publication_install(&queued.proofs,&queued.pages)?;
                if crate::util::ttft_diagnostics_enabled() {
                    eprintln!("[ttft.v2.preload.notice] request={} pages={} proof_rows={} assigned={} target={}",
                        self.scope.request(),queued.pages.len(),queued.proofs.iter().flat_map(Notice::producers)
                            .map(|proof|proof.rows.len()).sum::<usize>(),install.is_some(),self.mailbox.target.endpoint);
                }
                if install.is_some() {
                    // A complete publication gets its own assigned receiver,
                    // never another version on the anonymous stream receiver.
                    if let Some(channel)=state.channel.take() {let _=channel.shutdown(Shutdown::Both);}
                    state.input.clear();state.version=0;
                }
                state.version=state.version.checked_add(1).ok_or_else(||DataFlowError::Exhausted("preload version".into()))?;
                let assigned_sources=retained_produced_sources(&queued.proofs,&queued.pages)?;
                let page_indices=retained_page_indices(&shared.store,&queued.proofs,&queued.pages);
                let macro_blocks = if let Some(meta) = &staged_meta {
                    if meta.abort {
                        state.staged_stream_pages.remove(&meta.stream_id);
                        Vec::new()
                    } else if meta.commit {
                        let mut combined_pages = queued.pages.clone();
                        let mut combined_indices = page_indices.clone();
                        if let Some((prev_pages, prev_indices)) = state.staged_stream_pages.remove(&meta.stream_id) {
                            combined_pages.extend(prev_pages);
                            for (p, idx) in prev_indices {
                                combined_indices.entry(p).or_insert(idx);
                            }
                        }
                        retained_macro_blocks(&shared.store, &combined_pages, &combined_indices)
                    } else {
                        if !queued.pages.is_empty() {
                            if !state.staged_stream_pages.contains_key(&meta.stream_id)
                                && state.staged_stream_pages.len() >= crate::global_param::limits::PRELOAD_MAX_QUEUED_BATCHES
                            {
                                if let Some(&oldest_id) = state.staged_stream_pages.keys().min() {
                                    state.staged_stream_pages.remove(&oldest_id);
                                }
                            }
                            let entry = state.staged_stream_pages.entry(meta.stream_id).or_default();
                            if entry.0.len() < crate::global_param::limits::DEFAULT_TABLE_LIMIT {
                                entry.0.extend(queued.pages.iter().cloned());
                            }
                            for (p, &idx) in &page_indices {
                                entry.1.entry(p.clone()).or_insert(idx);
                            }
                        }
                        retained_macro_blocks(&shared.store, &queued.pages, &page_indices)
                    }
                } else {
                    retained_macro_blocks(&shared.store, &queued.pages, &page_indices)
                };
                state.flight=Some(Flight {
                    install:install.clone(),
                    staged:staged_meta,
                    version:state.version,
                    pages:queued.pages,
                    _proofs:queued.proofs,
                    assigned_sources:(install.is_some() || !assigned_sources.is_empty()).then_some(assigned_sources),
                    page_indices,
                    macro_blocks,
                    offset:0,
                    frame_end:0,
                    macro_blocks_sent:0,
                    macro_frame_end:0,
                    output:vec![],
                    written:0,
                    sent:false,
                    last_progress:Instant::now(),
                });
            }
        }
        if state.flight.is_none() && state.channel.is_none() {
            state.retry=Instant::now()+crate::global_param::limits::FAST_POLL_INTERVAL;return Ok(());
        }
        if state.channel.is_none() {
            let epoch=match state.epoch {
                Some(epoch)=>epoch,
                None=>self.metadata.mm_epochs(&[self.mailbox.target.endpoint.clone()]).await?.remove(0)
                    .ok_or_else(||DataFlowError::RemoteBusy("preload target has no live MM epoch".into()))?,
            };
            // A later batch reuses only the original target epoch. The
            // authenticated handshake rejects a restarted/replaced provider.
            let token=std::env::var(&self.config.token_env).map_err(|_|DataFlowError::Invalid("remote secret absent".into()))?;
            let request=PreloadRequest {namespace:self.config.namespace.clone(),token,provider:self.mailbox.target.endpoint.clone(),epoch,
                preload:PreloadSelector {install:state.flight.as_ref().and_then(|flight|flight.install.clone()),batch:self.batch.clone(),session:self.mailbox.session.clone(),target:self.mailbox.target.clone()}};
            let (_,channel)=connect_preload(self.mailbox.target.endpoint.parse().map_err(|_|DataFlowError::Invalid("preload endpoint".into()))?,
                &request,Duration::from_millis(self.config.handshake_ms)).await?;
            state.channel=Some(channel);state.epoch=Some(epoch);state.backoff=crate::global_param::limits::RETRY_BACKOFF_INITIAL_MS;
        }
        // Connection awaits may overlap cancellation of the separate original
        // publisher. Recheck before consuming ACKs or advancing this flight.
        if let Some(flight)=&state.flight {check_producer_proofs(&flight._proofs)?;}
        let mut input=[0u8;4096];
        for _ in 0..4 {
            match state.channel.as_mut().unwrap().read(&mut input) {
                Ok(0)=>return Err(DataFlowError::Transfer("preload target disconnected before intent close".into())),
                Ok(n)=>{state.input.extend_from_slice(&input[..n]);if state.input.len()>crate::global_param::limits::PRELOAD_ACK_FRAME_BYTES {return Err(DataFlowError::Invalid("preload acknowledgement frame bound".into()));}},
                Err(e) if e.kind()==std::io::ErrorKind::WouldBlock=>break,
                Err(e)=>return Err(DataFlowError::Transfer(e.to_string())),
            }
        }
        if let Some(end)=state.input.iter().position(|b|*b==b'\n') {
            let value:serde_json::Value=serde_json::from_slice(&state.input[..end])?;state.input.drain(..=end);
            let flight=state.flight.as_ref().ok_or_else(||DataFlowError::Stale("unsolicited preload acknowledgement".into()))?;
            if !flight.sent || value.get("state").and_then(|v|v.as_str())!=Some("ready") || value.get("version").and_then(|v|v.as_u64())!=Some(flight.version) {
                return Err(DataFlowError::Stale("preload acknowledgement version".into()));
            }
            let installed=state.flight.take().unwrap().install.is_some();
            self.mailbox.state.lock().flight_active=false;
            shared.events.notify();
            if installed {
                if let Some(channel)=state.channel.take() {let _=channel.shutdown(Shutdown::Both);}
                state.input.clear();
            }
            // Immediately dequeue the next queued staged wave or batch without
            // sleeping for a full idle poll interval.
            state.retry=Instant::now();
            return Ok(());
        }
        // Only a bounded frame at a time. Source receipt holders survive until
        // the target reports actual Ready, not merely successful send().
        let mut write_blocked=false;
        let SourceState {channel,flight,..}=&mut *state;
        if let Some(flight)=flight.as_mut().filter(|f|!f.sent) {
            if flight.output.is_empty() {
                let mut end=(flight.offset+crate::global_param::limits::DEFAULT_WIRE_BATCH_ROWS).min(flight.pages.len());
                let pages=&flight.pages[flight.offset..end];
                let mut sources=Vec::with_capacity(pages.len());
                for page in pages {
                    let rows=if let Some(rows)=flight.assigned_sources.as_ref().and_then(|assigned|assigned.get(page)) {
                        rows.clone()
                    } else if (self.batch.is_some() || flight.install.is_some()) && flight.assigned_sources.is_some() {
                        return Err(DataFlowError::Invalid("preload page absent from original producer projection".into()));
                    } else {
                        let held=shared.store.acquire_ready_candidates(page)?;
                        held.iter().map(|(_,row,_)|row.clone()).collect::<Vec<_>>()
                    };
                    sources.push(rows);
                }
                let missing=sources.iter().enumerate().filter_map(|(i,rows)|
                    (rows.is_empty()
                        && !flight.assigned_sources.as_ref().is_some_and(|assigned|assigned.contains_key(&pages[i]))).then_some(i)).collect::<Vec<_>>();
                if !missing.is_empty() {
                    let identities=missing.iter().map(|i|pages[*i].clone()).collect::<Vec<_>>();
                    match self.metadata.query_request_ready(&self.scope,&identities).await {
                        Ok(discovered)=>for (index,rows) in missing.into_iter().zip(discovered) {sources[index]=rows;},
                        Err(error) if self.batch.is_none() && identities.iter().all(|p|self.metadata.optional_match_failure(&p.parameter,&error))=>{},
                        Err(error)=>return Err(error),
                    }
                }
                if let Some(batch)=&self.batch {
                    for rows in &mut sources {
                        rows.retain(|row|row.provider==batch.member.provider && row.epoch.parse::<u64>().ok()==Some(batch.member.epoch));
                        if rows.is_empty() {return Err(DataFlowError::NotFound("assigned preload source has no Ready descriptors".into()));}
                    }
                }
                fn slice_is_empty<T>(s: &&[T]) -> bool {
                    s.is_empty()
                }
                #[derive(Serialize)]
                struct BorrowedUpdate<'a> {
                    version: u64,
                    offset: usize,
                    pages: &'a [PageIdentity],
                    sources: &'a [Vec<crate::global_param::metadata::redis::PublishedReplica>],
                    complete: bool,
                    #[serde(skip_serializing_if = "Vec::is_empty")]
                    page_indices: Vec<u32>,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    staged: Option<&'a super::preload_protocol::StagedUpdateMeta>,
                    #[serde(skip_serializing_if = "slice_is_empty")]
                    macro_blocks: &'a [super::preload_protocol::MacroBlockHint],
                }
                let chunk_has_indices = !flight.page_indices.is_empty()
                    && pages.iter().all(|p| flight.page_indices.contains_key(p));
                let mut macro_end = (flight.macro_blocks_sent + 64).min(flight.macro_blocks.len());
                loop {
                    flight.output.clear();
                    let frame_indices = if chunk_has_indices {
                        flight.pages[flight.offset..end].iter().map(|p| flight.page_indices[p]).collect()
                    } else {
                        Vec::new()
                    };
                    serde_json::to_writer(&mut flight.output, &BorrowedUpdate {
                        version: flight.version,
                        offset: flight.offset,
                        pages: &flight.pages[flight.offset..end],
                        sources: &sources[..end-flight.offset],
                        complete: end==flight.pages.len() && macro_end==flight.macro_blocks.len(),
                        page_indices: frame_indices,
                        staged: flight.staged.as_ref(),
                        macro_blocks: &flight.macro_blocks[flight.macro_blocks_sent..macro_end],
                    })?;
                    if flight.output.len()<=crate::global_param::limits::PRELOAD_OUTPUT_FRAME_BYTES {break;}
                    if macro_end > flight.macro_blocks_sent {
                        let remaining_macros = macro_end - flight.macro_blocks_sent;
                        if end > flight.offset {
                            macro_end = flight.macro_blocks_sent + remaining_macros / 2;
                            continue;
                        } else if remaining_macros > 1 {
                            macro_end = flight.macro_blocks_sent + remaining_macros / 2;
                            continue;
                        } else {
                            return Err(DataFlowError::Capacity("preload source macro_blocks frame bound".into()));
                        }
                    }
                    if end-flight.offset<=1 {return Err(DataFlowError::Capacity("preload source descriptor frame bound".into()));}
                    end=flight.offset+(end-flight.offset)/2;
                }
                flight.frame_end=end;
                flight.macro_frame_end=macro_end;
                flight.output.push(b'\n');flight.written=0;
            }
            // Metadata discovery above can yield; cancellation must not turn
            // an already-encoded old frame into a newly authorized send.
            check_producer_proofs(&flight._proofs)?;
            match channel.as_mut().unwrap().write(&flight.output[flight.written..]) {
                Ok(0)=>return Err(DataFlowError::Transfer("preload zero-byte write".into())),
                Ok(n)=>{flight.written+=n;flight.last_progress=Instant::now();},
                Err(e) if e.kind()==std::io::ErrorKind::WouldBlock=>{write_blocked=true;},
                Err(e)=>return Err(DataFlowError::Transfer(e.to_string())),
            }
            if flight.written==flight.output.len() {
                flight.offset=flight.frame_end;
                flight.macro_blocks_sent=flight.macro_frame_end;
                flight.output.clear();
                flight.sent=flight.offset==flight.pages.len() && flight.macro_blocks_sent==flight.macro_blocks.len();
            }
        }
        if let Some(flight)=&state.flight {
            let collection_budget=Duration::from_millis(self.config.preload_collection_timeout_ms);
            let flight_timeout=if flight.staged.is_some() {
                collection_budget.min(crate::global_param::limits::PEER_REMOTE_READ_TIMEOUT)
            } else {
                collection_budget
            };
            if flight.last_progress.elapsed()>=flight_timeout {
                return Err(DataFlowError::Transfer(format!(
                    "preload flight stalled waiting for target ACK/write after {:?} (target={} version={} sent={})",
                    flight_timeout, self.mailbox.target.endpoint, flight.version, flight.sent
                )));
            }
        }
        let more_frames=state.flight.as_ref().is_some_and(|flight|!flight.sent && (!write_blocked || flight.output.is_empty()));
        let active_staged = state.flight.as_ref().is_some_and(|flight| flight.staged.is_some());
        state.retry=if more_frames {
            Instant::now()
        } else if active_staged {
            Instant::now()+Duration::from_millis(2)
        } else {
            Instant::now()+crate::global_param::limits::FAST_POLL_INTERVAL
        };
        Ok(())
    }
}
impl PhysicalTransfers {
    pub fn submit_preload_source(&self,owner:OwnerToken,request:u64,operation:u64,session:String,target:PreloadTarget,
        metadata:Arc<RedisMetadata>,config:RemoteConfig)->Result<Vec<OperationReport>> {
        self.submit_preload_source_with_local_bindings(owner,request,operation,session,target,metadata,config,None)
    }
    pub(crate) fn submit_preload_source_with_local_bindings(&self,owner:OwnerToken,request:u64,operation:u64,session:String,target:PreloadTarget,
        metadata:Arc<RedisMetadata>,config:RemoteConfig,local_bindings:Option<LocalPreloadBindings>)->Result<Vec<OperationReport>> {
        target.validate()?;
        if session.is_empty() || session.len()>crate::global_param::limits::PRELOAD_SESSION_NAME_LIMIT || config.preload_max_metadata_bytes==0 {return Err(DataFlowError::Invalid("preload session/metadata budget".into()));}
        self.submit_request_work(owner,request,"preload_source",vec![(operation,(session,target))],|mut plans| {
            let scope=self.request_scopes(&[(owner,request)])?.remove(0);let (session,target)=plans.pop().unwrap().1;
            scope.bind_session(&session)?;
            Ok(vec![Pending {plan:WorkPlan::PreloadSource(SourceWork {scope,batch:None,mailbox:Arc::new(Mailbox {subscription:true,target,session,max_bytes:config.preload_max_metadata_bytes,state:Mutex::new(MailboxState::new())}),
                metadata,config,state:omni_native_runtime::io::AsyncMutex::new(SourceState {channel:None,epoch:None,flight:None,version:0,input:vec![],retry:Instant::now(),backoff:10,staged_stream_pages:Default::default()}),meta_poll_at:Mutex::new(Instant::now()),local_bindings}),bytes:0,waiting_for:None,after:vec![],frontier:vec![]}])
        })
    }
    /// One immutable allocation projection. It never subscribes to later
    /// publication notices and never reconnects as an anonymous receiver.
    pub fn submit_preload_batch_source(&self,owner:OwnerToken,request:u64,operation:u64,session:String,target:PreloadTarget,
        receiver:crate::service::remote::PreloadAdmission,assignment:PreloadSourceAssignment,
        metadata:Arc<RedisMetadata>,config:RemoteConfig)->Result<Vec<OperationReport>> {
        self.submit_preload_batch_source_proven(owner,request,operation,session,target,receiver,assignment,None,metadata,config)
    }
    pub fn submit_preload_batch_source_proven(&self,owner:OwnerToken,request:u64,operation:u64,session:String,target:PreloadTarget,
        receiver:crate::service::remote::PreloadAdmission,mut assignment:PreloadSourceAssignment,
        producer:Option<super::preload_batch::PreloadProducer>,metadata:Arc<RedisMetadata>,config:RemoteConfig)->Result<Vec<OperationReport>> {
        target.validate()?;assignment.validate()?;
        // Page membership is a set, including for the original operation digest.
        assignment.pages.sort_unstable();
        if session.is_empty() || session.len()>crate::global_param::limits::PRELOAD_SESSION_NAME_LIMIT || config.preload_max_metadata_bytes==0
            || receiver.owner.epoch==0 || receiver.owner.id==0 || receiver.request==0 || receiver.operation==0 {
            return Err(DataFlowError::Invalid("assigned preload source admission".into()));
        }
        if assignment.source.epoch!=self.epoch || assignment.pages.iter().any(|page|
            page.revision.as_ref()!=target.revision || !target.parameters.iter().any(|parameter|parameter==page.parameter.as_ref())) {
            return Err(DataFlowError::Invalid("assigned preload source epoch or target projection".into()));
        }
        if assignment.pages.iter().map(page_bytes).sum::<usize>().saturating_mul(16)>config.preload_max_metadata_bytes {
            return Err(DataFlowError::Capacity("assigned preload source manifest bound".into()));
        }
        self.submit_request_work_with_scope(owner,request,"preload_batch_source",Vec::new(),false,vec![(operation,(session,target,receiver,assignment,producer))],|mut plans,existing_scope| {
            let scope=match existing_scope {
                Some(scope)=>scope,
                None=>self.request_scopes(&[(owner,request)])?.remove(0),
            };
            let (session,target,receiver,assignment,producer)=plans.pop().unwrap().1;
            scope.bind_session(&session)?;
            let (proofs,assigned_sources)=if let Some(producer)=producer {
                let rows=self.borrow_preload_producer(owner,request,&session,&producer,&assignment)?;
                let sources=rows.preload_member_sources(producer.participant)?;
                (vec![Notice::Produced(rows)],Some(sources))
            } else {(vec![],None)};
            let page_indices = retained_page_indices(&self.shared.store, &proofs, &assignment.pages);
            let macro_blocks = retained_macro_blocks(&self.shared.store, &assignment.pages, &page_indices);
            let flight=Flight {install:None,staged:None,version:1,pages:assignment.pages,_proofs:proofs,assigned_sources,page_indices,macro_blocks,offset:0,frame_end:0,macro_blocks_sent:0,macro_frame_end:0,output:vec![],written:0,sent:false,last_progress:Instant::now()};
            Ok(vec![Pending {plan:WorkPlan::PreloadSource(SourceWork {scope,
                batch:Some(PreloadBatchAttachment {receiver,member:assignment.source}),
                mailbox:Arc::new(Mailbox {subscription:false,target,session,max_bytes:config.preload_max_metadata_bytes,
                    state:Mutex::new(MailboxState::new())}),
                metadata,config,state:omni_native_runtime::io::AsyncMutex::new(SourceState {channel:None,epoch:None,
                    flight:Some(flight),version:1,input:vec![],retry:Instant::now(),backoff:10,staged_stream_pages:Default::default()}),meta_poll_at:Mutex::new(Instant::now()),local_bindings:None}),
                bytes:0,waiting_for:None,after:vec![],frontier:vec![]}])
        })
    }
    pub(crate) fn borrow_preload_producer(&self,owner:OwnerToken,request:u64,session:&str,
        producer:&super::preload_batch::PreloadProducer,assignment:&PreloadSourceAssignment)
        ->Result<Arc<crate::global_param::request_refs::StagedRankPages>> {
        if producer.request==0 || producer.operation==0 || producer.allocation_operation==0
            || !requests::child_of(&self.shared.state.lock(),owner,producer.request,request) {
            return Err(DataFlowError::Invalid("preload source must be a child of its original producer request".into()));
        }
        let rows=if let Some(group_operation)=producer.group_operation {
            if group_operation==0 {return Err(DataFlowError::Invalid("zero producer group operation".into()));}
            let group=self.borrow_native_producer_group(owner,producer.request,group_operation)?;
            group.producers()?.iter().find(|(operation,_)|*operation==producer.operation)
                .map(|(_,rows)|rows.clone())
                .ok_or_else(||DataFlowError::Invalid("producer is absent from original group".into()))?
        } else {
            self.borrow_native_produced(owner,producer.request,producer.operation)?
        };
        if rows.scope.session_id().is_some_and(|original|original!=session) {
            return Err(DataFlowError::Invalid("preload producer belongs to another session".into()));
        }
        rows.validate_preload_projection(producer,assignment)?;
        let child=self.request_scopes(&[(owner,request)])?.remove(0);
        child.check()?;
        if child.session_id()!=Some(session) {return Err(DataFlowError::Invalid("preload child session differs from producer projection".into()));}
        Ok(rows)
    }
    pub fn cancel_preload(&self,owner:OwnerToken,request:u64,operation:u64)->Result<()> {
        let mut state=self.shared.state.lock();self.check_owner(&state,owner)?;let id=requests::operation_job(&state,owner,request,operation)?;
        let job=state.jobs.get_mut(&id).unwrap();if job.preload.is_none() && job.preload_receiver.is_none() {return Err(DataFlowError::Invalid("operation is not preload intent".into()));}
        let receiver=job.preload_receiver.as_ref().and_then(std::sync::Weak::upgrade);
        job.cancel();drop(state);
        // Receiver steps observe their original RequestScope/control, not the
        // scheduler's logical cancel flag. Signal them outside the state lock:
        // a legacy close callback may itself retire its owner. The native IO
        // watcher still owns completion and any quarantined resources.
        if let Some(receiver)=receiver {receiver.cancel();}
        self.shared.events.notify();Ok(())
    }

    /// Dispatch one completed production stage (layer group) to all active
    /// **forward highest-tier** subscription mailboxes for `(owner, request)`.
    /// Reverse (`BelowL1`) and peer/cyclic subscribers ignore `StagedWave`
    /// notices and continue receiving the normal one-shot post-publish batch.
    ///
    /// Returns the number of forward mailboxes that accepted the staged wave.
    pub fn notify_staged_preload_wave(
        &self,
        owner: OwnerToken,
        request: u64,
        stream_id: u64,
        stage_id: u32,
        total_stages: u32,
        commit: bool,
        abort: bool,
        pages: Vec<PageIdentity>,
        sources: std::collections::BTreeMap<PageIdentity, Vec<crate::global_param::metadata::redis::PublishedReplica>>,
    ) -> Result<usize> {
        self.notify_staged_preload_wave_bounded(
            owner,
            request,
            stream_id,
            stage_id,
            total_stages,
            commit,
            abort,
            pages,
            sources,
            Vec::new(),
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn notify_staged_preload_wave_bounded(
        &self,
        owner: OwnerToken,
        request: u64,
        stream_id: u64,
        stage_id: u32,
        total_stages: u32,
        commit: bool,
        abort: bool,
        pages: Vec<PageIdentity>,
        sources: std::collections::BTreeMap<PageIdentity, Vec<crate::global_param::metadata::redis::PublishedReplica>>,
        page_valid_tokens: Vec<(u64, u32, u32)>,
    ) -> Result<usize> {
        self.notify_staged_preload_wave_indexed(
            owner, request, stream_id, stage_id, total_stages, commit, abort,
            pages, sources, std::collections::BTreeMap::new(), page_valid_tokens,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn notify_staged_preload_wave_indexed(
        &self,
        owner: OwnerToken,
        request: u64,
        stream_id: u64,
        stage_id: u32,
        total_stages: u32,
        commit: bool,
        abort: bool,
        pages: Vec<PageIdentity>,
        sources: std::collections::BTreeMap<PageIdentity, Vec<crate::global_param::metadata::redis::PublishedReplica>>,
        page_indices: std::collections::BTreeMap<PageIdentity, u32>,
        page_valid_tokens: Vec<(u64, u32, u32)>,
    ) -> Result<usize> {
        let meta = super::preload_protocol::StagedUpdateMeta {
            stream_id,
            stage_id,
            total_stages,
            commit,
            abort,
            page_valid_tokens: page_valid_tokens.clone(),
        };
        meta.validate()?;
        for page in &pages {
            page.validate()?;
        }
        let mailboxes = {
            let state = self.shared.state.lock();
            self.check_owner(&state, owner)?;
            let binding = requests::Binding { owner: owner.id, request };
            requests::preload_mailboxes(&state, binding)
        };
        if mailboxes.is_empty() || (pages.is_empty() && !commit && !abort) {
            return Ok(0);
        }
        let notice = Notice::StagedWave {
            pages: Arc::new(pages),
            sources: Arc::new(sources),
            page_indices: Arc::new(page_indices),
            stream_id,
            stage_id,
            total_stages,
            commit,
            abort,
            page_valid_tokens,
        };
        let mut delivered = 0usize;
        for mailbox in mailboxes {
            if mailbox.target().supports_staged_transfer() {
                mailbox.push(notice.clone());
                delivered += 1;
            }
        }
        if delivered > 0 {
            if crate::util::ttft_diagnostics_enabled() {
                eprintln!(
                    "[ttft.v2.preload.staged_wave] request={} stream_id={} stage={}/{} pages={} sources={} commit={} abort={} delivered={}",
                    request,
                    stream_id,
                    stage_id,
                    total_stages,
                    match &notice { Notice::StagedWave { pages, .. } => pages.len(), _ => 0 },
                    match &notice { Notice::StagedWave { sources, .. } => sources.len(), _ => 0 },
                    commit,
                    abort,
                    delivered
                );
            }
            self.shared.events.notify();
        }
        Ok(delivered)
    }
}
pub(super) async fn run(shared:&Shared,mut wave:Vec<(u64,Pending)>)->worker::Finished {
    let (id,pending)=wave.pop().unwrap();let WorkPlan::PreloadSource(work)=&pending.plan else {unreachable!()};
    let cancelled=shared.state.lock().jobs[&id].cancelled();
    let result=work.step(shared,cancelled).await;
    let (event,outcome)=match result {
        Ok(())=>(Event::CapacityUnavailable,None),
        Err(DataFlowError::RemoteBusy(reason)) if work.batch.is_none()=>{
            let mut state=work.state.lock().await;
            if crate::util::ttft_diagnostics_enabled() && state.backoff <= 40 {
                eprintln!(
                    "[ttft.v2.preload.source_busy] request={} target={} backoff_ms={} reason={reason}",
                    work.scope.request(), work.mailbox.target.endpoint, state.backoff
                );
            }
            state.retry=Instant::now()+Duration::from_millis(state.backoff);
            state.backoff=(state.backoff*2).min(crate::global_param::limits::RETRY_BACKOFF_MAX_MS);
            (Event::CapacityUnavailable,None)
        },
        Err(error)=>{
            if crate::util::ttft_diagnostics_enabled() {
                eprintln!("[ttft.v2.preload.source_stop] request={} assigned={} error={error}",work.scope.request(),work.batch.is_some());
            }
            // A cancelled publisher request (separate scope) must record a
            // publisher failure on the live subscriber rather than falsely
            // marking the subscriber itself as cancelled.
            let subscriber_cancelled = cancelled || work.scope.check().is_err();
            let error = if matches!(error, DataFlowError::Cancelled) && !subscriber_cancelled {
                DataFlowError::Stale("preload publisher request cancelled".into())
            } else {
                error
            };
            work.close().await;(Event::AbortConfirmed,Some(Outcome::from_error(error)))
        },
    };vec![(id,pending,event,outcome)]
}

#[cfg(test)]
mod tests {
    use super::*;
    fn notice(version:u64,ids:&[u64])->Notice {
        struct Pages(Vec<PageIdentity>);
        impl crate::global_param::metadata::subscriptions::PageStream for Pages {
            fn len(&self)->usize {self.0.len()}
            fn page(&self,index:usize)->&PageIdentity {&self.0[index]}
        }
        impl crate::global_param::metadata::subscriptions::PageSequence for Pages {
            fn visit(&self,visitor:&mut dyn FnMut(&str,&str,&dyn crate::global_param::metadata::subscriptions::PageStream)) {visitor("data","stream",self);}
        }
        let pages=ids.iter().map(|id|PageIdentity {parameter:"kv".into(),revision:"v1".into(),schema:"s".into(),component:"k".into(),page_id:*id}).collect();
        Notice::Sequence(SequenceNotice {parameter:"sequence".into(),session:"s".into(),version,data:Arc::new(Pages(pages))})
    }
    #[test]
    fn publication_wakes_idle_source_without_bypassing_inflight_backoff() {
        let mailbox=Mailbox {subscription:true,target:PreloadTarget {placement:Default::default(),direction:Default::default(),role:"consumer".into(),endpoint:"127.0.0.1:1".into(),parameters:vec!["kv".into()],revision:"v1".into()},session:"s".into(),max_bytes:1<<20,
            state:Mutex::new(MailboxState::new())};
        let deadline=Instant::now()+Duration::from_secs(1);
        let mut source=SourceState {channel:None,epoch:None,flight:None,version:0,input:vec![],retry:deadline,backoff:10,staged_stream_pages:Default::default()};
        assert_eq!(source.retry_at(&mailbox.state.lock()),deadline);
        mailbox.push(notice(1,&[7]));
        // Dispatch snapshots now before inspecting jobs. A newly computed
        // Instant::now() would always be in its future and starve this source.
        let dispatch_now=Instant::now();
        assert!(source.retry_at(&mailbox.state.lock())<=dispatch_now);
        source.flight=Some(Flight {install:None,staged:None,version:1,pages:vec![],_proofs:vec![],assigned_sources:None,page_indices:std::collections::BTreeMap::new(),macro_blocks:vec![],offset:0,frame_end:0,macro_blocks_sent:0,macro_frame_end:0,output:vec![],written:0,sent:false,last_progress:Instant::now()});
        assert_eq!(source.retry_at(&mailbox.state.lock()),deadline,
            "queued successors must respect the current flight's connection backoff");
    }
    #[test]
    fn committed_stream_cursor_reuses_prefix_and_coalesces_only_new_tail() {
        let mailbox=Mailbox {subscription:true,target:PreloadTarget {placement:Default::default(),direction:Default::default(),role:"d".into(),endpoint:"127.0.0.1:1".into(),parameters:vec!["kv".into()],revision:"v1".into()},session:"s".into(),max_bytes:1<<20,
            state:Mutex::new(MailboxState::new())};
        mailbox.push(notice(1,&(0..300).collect::<Vec<_>>()));
        assert_eq!(mailbox.state.lock().pending.take().unwrap().sequence.len(),300);
        let mut ids=(0..300).collect::<Vec<_>>();ids.push(400);
        mailbox.push(notice(2,&ids));
        ids[300]=401;mailbox.push(notice(3,&ids));
        mailbox.push(notice(2,&[999])); // delayed older worker notification
        let pending=mailbox.state.lock().pending.take().unwrap();
        assert_eq!(pending.sequence.values().map(|page|page.page_id).collect::<Vec<_>>(),vec![401]);
        assert!(pending.proofs.is_empty(),"full manifests must not accumulate per increment");
        mailbox.push(notice(4,&[0,1]));
        assert_eq!(mailbox.state.lock().pending.take().unwrap().sequence.len(),2,"truncate restarts exact shorter coverage");
        assert!(mailbox.state.lock().error.is_none());
    }
    #[test]
    fn independent_parameters_do_not_share_versions_or_stream_cursors() {
        let mailbox=Mailbox {subscription:true,target:PreloadTarget {placement:Default::default(),direction:Default::default(),role:"d".into(),endpoint:"127.0.0.1:1".into(),
            parameters:vec!["kv".into()],revision:"v1".into()},session:"s".into(),max_bytes:1<<20,
            state:Mutex::new(MailboxState::new())};
        mailbox.push(notice(9,&[10,11]));
        let mut other=notice(1,&[20,21]);
        if let Notice::Sequence(SequenceNotice {parameter,..})=&mut other {*parameter="other_sequence".into();}
        mailbox.push(other);
        let pending=mailbox.state.lock().pending.take().unwrap();
        let mut ids=pending.sequence.values().map(|p|p.page_id).collect::<Vec<_>>();ids.sort();
        assert_eq!(ids,[10,11,20,21]);
        // Updating one manifest must not erase the other manifest's pending tail.
        mailbox.push(notice(10,&[10,11,12]));
        let mut other=notice(2,&[20]);
        if let Notice::Sequence(SequenceNotice {parameter,..})=&mut other {*parameter="other_sequence".into();}
        mailbox.push(other);
        let pending=mailbox.state.lock().pending.take().unwrap();
        let mut ids=pending.sequence.values().map(|p|p.page_id).collect::<Vec<_>>();ids.sort();
        assert_eq!(ids,[12,20]);
    }
    #[test]
    fn repeated_notices_do_not_exhaust_pending_metadata_for_one_page() {
        let page=PageIdentity {parameter:"kv".into(),revision:"v1".into(),schema:"s".into(),component:"k".into(),page_id:7};
        let mailbox=Mailbox {subscription:true,target:PreloadTarget {placement:Default::default(),direction:Default::default(),role:"d".into(),endpoint:"127.0.0.1:1".into(),parameters:vec!["kv".into()],revision:"v1".into()},
            session:"s".into(),max_bytes:page_bytes(&page)*16,
            state:Mutex::new(MailboxState::new())};
        for _ in 0..3 {mailbox.push(Notice::Prefix(Arc::new(vec![page.clone()])));}
        let state=mailbox.state.lock();
        assert!(state.error.is_none());
        assert_eq!(state.pending.as_ref().unwrap().pages,vec![page]);
    }
    fn original_page_order(page:&PageIdentity)->(Arc<str>,Arc<str>,Arc<str>,Arc<str>,u64) {
        (page.parameter.clone(),page.revision.clone(),page.schema.clone(),page.component.clone(),page.page_id)
    }
    fn mixed_pages()->Vec<PageIdentity> {
        let mut pages=Vec::new();
        for parameter in ["a","aa","β"] {for revision in ["r","r2"] {for schema in ["s","s2"] {
            for component in ["c","c10","c2","字段"] {for page_id in [0,1,17,u64::MAX] {
                pages.push(PageIdentity {parameter:parameter.into(),revision:revision.into(),schema:schema.into(),component:component.into(),page_id});
            }}
        }}}
        pages
    }
    #[test]
    fn source_identity_order_matches_original_tuple_with_independent_arcs() {
        let pages=mixed_pages();
        for a in &pages {for b in &pages {assert_eq!(a.cmp(b),original_page_order(a).cmp(&original_page_order(b)));}}
        let independent=serde_json::from_slice::<Vec<PageIdentity>>(&serde_json::to_vec(&pages).unwrap()).unwrap();
        assert_eq!(pages,independent);
        for (a,b) in pages.iter().zip(&independent) {assert!(!Arc::ptr_eq(&a.parameter,&b.parameter));}
        let mut input=pages;input.extend(independent);input.reverse();
        input.rotate_left(17);
        let mut original=input.clone();original.sort_unstable_by_key(original_page_order);original.dedup();
        input.sort_unstable();input.dedup();assert_eq!(input,original);
    }
    #[test]
    fn source_mailbox_preserves_full_identity_filter_dedup_and_budget() {
        let mut pages=mixed_pages();
        let mut expected=pages.iter().filter(|p|p.revision.as_ref()=="r" && ["a","β"].contains(&p.parameter.as_ref())).cloned().collect::<Vec<_>>();
        expected.sort_unstable_by_key(original_page_order);expected.dedup();
        let budget=expected.iter().map(page_bytes).sum::<usize>()*16;
        let mailbox=Mailbox {subscription:true,target:PreloadTarget {placement:Default::default(),direction:Default::default(),role:"d".into(),endpoint:"127.0.0.1:1".into(),parameters:vec!["a".into(),"β".into()],revision:"r".into()},session:"s".into(),max_bytes:budget,
            state:Mutex::new(MailboxState::new())};
        pages.reverse();
        mailbox.push(Notice::Prefix(Arc::new(pages)));
        // Each new notice has equal string contents but independent Arc owners.
        let duplicate=serde_json::from_slice(&serde_json::to_vec(&mixed_pages()).unwrap()).unwrap();
        mailbox.push(Notice::Prefix(Arc::new(duplicate)));
        {let state=mailbox.state.lock();assert!(state.error.is_none());let pending=state.pending.as_ref().unwrap();assert_eq!(pending.pages,expected);assert_eq!(pending.bytes,budget);}
        let mut extra=expected[0].clone();extra.page_id=18;
        mailbox.push(Notice::Prefix(Arc::new(vec![extra])));
        assert!(mailbox.state.lock().error.as_ref().unwrap().contains("pending metadata budget"));
    }
    #[test]
    fn error_after_initial_check_cannot_pop_a_new_flight_and_close_releases_proof() {
        let scope=Arc::new(RequestScope::new(OwnerToken {epoch:7,id:1},1,Arc::new(std::sync::atomic::AtomicBool::new(false))));
        let proof=Arc::new(crate::global_param::request_refs::StagedRankPages {scope:scope.clone(),participants:vec![],allocation_operation:1,
            allocated_members:vec![],rows:vec![],read_prefix_pages:vec![],row_participants:vec![],row_logical_positions:vec![],leases:vec![],staging:None,selection:vec![],granted_count:0});
        let retained=Arc::downgrade(&proof);
        let page=PageIdentity {parameter:"kv".into(),revision:"v1".into(),schema:"s".into(),component:"k".into(),page_id:7};
        let mailbox=Arc::new(Mailbox {subscription:true,target:PreloadTarget {placement:Default::default(),direction:Default::default(),role:"reader".into(),endpoint:"127.0.0.1:1".into(),parameters:vec!["kv".into()],revision:"v1".into()},session:"s".into(),max_bytes:page_bytes(&page)*16,
            state:Mutex::new(MailboxState {notified_at:Instant::now(),batches:Default::default(),pending:Some(Queued {pages:vec![page.clone()],sequence:Default::default(),proofs:vec![Notice::Produced(proof)],bytes:page_bytes(&page)*16}),flight_active:false,error:None,cursors:Default::default(),versions:Default::default(),compact_prefixes:Vec::new()})});
        // Stop deterministically at SourceWork's metadata-await boundary: its
        // initial check succeeded, then a publisher fails the original intent.
        assert!(mailbox.state.lock().error.is_none());
        let publisher=mailbox.clone();let mut extra=page;extra.page_id=8;
        std::thread::spawn(move||publisher.push(Notice::Prefix(Arc::new(vec![extra])))).join().unwrap();
        assert!(matches!(mailbox.take_queued(),Err(DataFlowError::Exhausted(_))));
        // The production atomic pop failed before flight construction. It must
        // retain all previously queued proofs until the unchanged close path.
        assert!(retained.upgrade().is_some());assert!(mailbox.state.lock().pending.is_some());
        let config=RemoteConfig {bind:"127.0.0.1:1".parse().unwrap(),namespace:"race".into(),token_env:"unused".into(),allowed_peers:vec!["127.0.0.1".parse().unwrap()],max_connections:8,handshake_ms:1000,staging_pool:None,preload_max_metadata_bytes:65536,preload_collection_timeout_ms:300000};
        let work=SourceWork {scope,batch:None,mailbox:mailbox.clone(),metadata:Arc::new(RedisMetadata::new_local("source-error-race").unwrap()),config,
            state:omni_native_runtime::io::AsyncMutex::new(SourceState {channel:None,epoch:None,flight:None,version:0,input:vec![],retry:Instant::now(),backoff:10,staged_stream_pages:Default::default()}),meta_poll_at:Mutex::new(Instant::now()),local_bindings:None};
        omni_native_runtime::task::block_on(work.close());
        assert!(retained.upgrade().is_none());
        let state=mailbox.state.lock();assert!(state.pending.is_none());assert!(state.batches.is_empty());assert!(state.error.is_some());
    }

    #[test]
    fn same_mm_preload_short_circuits_only_when_all_target_bindings_are_ready() {
        use crate::global_param::{local_transport::LocalTransport,replicas::{ReplicaKey,ReplicaStore}};
        use crate::memory::{Location,StorageMedium};
        use crate::Transport;
        let transport=Arc::new(LocalTransport::default());
        let primary_loc=Location {endpoint:"local".into(),epoch:1,pool:"primary".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        let cold_loc=Location {endpoint:"local".into(),epoch:1,pool:"cold".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        transport.register_location(primary_loc.clone(),4,8).unwrap();
        transport.register_location(cold_loc.clone(),4,8).unwrap();
        let store=Arc::new(ReplicaStore::new(transport.clone()));
        let primary_key=ReplicaKey {location:primary_loc.clone(),layout:"whole".into()};
        let cold_key=ReplicaKey {location:cold_loc.clone(),layout:"whole".into()};
        let page=PageIdentity {parameter:"kv".into(),revision:"v1".into(),schema:"s".into(),component:"k".into(),page_id:1};
        let alloc=transport.allocate_replicas(&primary_loc,8,1).unwrap().pop().unwrap();
        let _lease=omni_native_runtime::task::block_on(store.adopt_completed_dedup_gated(
            &[(page.clone(),primary_key.clone(),alloc)],||Ok(()),|_|{})).unwrap();
        let scheduler=Arc::new(PhysicalTransfers::new(1,store,TransferLimits {
            workers:1,capacity:8,reserved_demand:1,max_records:16,max_active_bytes:64,aging_ms:100,
        }).unwrap());
        let owner=OwnerToken {epoch:1,id:1};
        let scope=Arc::new(RequestScope::new(owner,1,Arc::new(std::sync::atomic::AtomicBool::new(false))));
        let target=PreloadTarget {placement:Default::default(),direction:Default::default(),role:"llm".into(),endpoint:"127.0.0.1:1".into(),parameters:vec!["kv".into()],revision:"v1".into()};
        let config=RemoteConfig {bind:"127.0.0.1:1".parse().unwrap(),namespace:"local-noop".into(),token_env:"unused".into(),allowed_peers:vec!["127.0.0.1".parse().unwrap()],max_connections:8,handshake_ms:1000,staging_pool:None,preload_max_metadata_bytes:65536,preload_collection_timeout_ms:300000};

        // Case 1: Only primary binding exists and page is already Ready there -> short-circuits locally without TCP.
        let primary_binding=super::super::preload::PreloadBinding {
            parameter:"kv".into(),revision:"v1".into(),schema:"s".into(),component:"k".into(),bytes:8,target:primary_key.clone(),fallback:None,page_stripe:None,
        };
        let mailbox=Arc::new(Mailbox {subscription:true,target:target.clone(),session:"s".into(),max_bytes:65536,
            state:Mutex::new(MailboxState::new())});
        mailbox.push(Notice::Prefix(Arc::new(vec![page.clone()])));
        let work=SourceWork {scope:scope.clone(),batch:None,mailbox:mailbox.clone(),metadata:Arc::new(RedisMetadata::new_local("local-noop").unwrap()),config:config.clone(),
            state:omni_native_runtime::io::AsyncMutex::new(SourceState {channel:None,epoch:None,flight:None,version:0,input:vec![],retry:Instant::now(),backoff:10,staged_stream_pages:Default::default()}),
            meta_poll_at:Mutex::new(Instant::now()),local_bindings:Some(Arc::new(move |_|Ok(vec![primary_binding.clone()])))};
        omni_native_runtime::task::block_on(work.step(&scheduler.shared,false)).unwrap();
        assert!(!work.has_undelivered_preload(),"already-ready local target must clear without TCP flight");

        // Case 2: Distinct cold/secondary target binding is NOT Ready locally -> must NOT short-circuit.
        let cold_binding=super::super::preload::PreloadBinding {
            parameter:"kv".into(),revision:"v1".into(),schema:"s".into(),component:"k".into(),bytes:8,target:cold_key,fallback:None,page_stripe:None,
        };
        let mailbox2=Arc::new(Mailbox {subscription:true,target,session:"s".into(),max_bytes:65536,
            state:Mutex::new(MailboxState::new())});
        mailbox2.push(Notice::Prefix(Arc::new(vec![page])));
        let work2=SourceWork {scope,batch:None,mailbox:mailbox2,metadata:Arc::new(RedisMetadata::new_local("local-missing").unwrap()),config,
            state:omni_native_runtime::io::AsyncMutex::new(SourceState {channel:None,epoch:None,flight:None,version:0,input:vec![],retry:Instant::now(),backoff:10,staged_stream_pages:Default::default()}),
            meta_poll_at:Mutex::new(Instant::now()),local_bindings:Some(Arc::new(move |_|Ok(vec![cold_binding.clone()])))};
        let err=omni_native_runtime::task::block_on(work2.step(&scheduler.shared,false)).unwrap_err();
        assert!(err.to_string().contains("epoch") || err.to_string().contains("secret") || err.to_string().contains("local"),
            "missing secondary pool must still proceed to preload transport, got: {err}");
        assert!(work2.has_undelivered_preload(),"unready secondary target must retain active flight");
    }

    #[test]
    fn same_mm_preload_short_circuits_large_batches_and_cold_fallback_tier() {
        use crate::global_param::{local_transport::LocalTransport,replicas::{ReplicaKey,ReplicaStore}};
        use crate::memory::{Location,StorageMedium};
        use crate::Transport;
        let transport=Arc::new(LocalTransport::default());
        let primary_loc=Location {endpoint:"local".into(),epoch:1,pool:"primary".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        let fallback_loc=Location {endpoint:"local".into(),epoch:1,pool:"fallback".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        transport.register_location(primary_loc.clone(),16,8).unwrap();
        transport.register_location(fallback_loc.clone(),16,8).unwrap();
        let store=Arc::new(ReplicaStore::new(transport.clone()));
        let primary_key=ReplicaKey {location:primary_loc.clone(),layout:"whole".into()};
        let fallback_key=ReplicaKey {location:fallback_loc.clone(),layout:"whole".into()};
        let mut pages=Vec::new();
        let mut leases=Vec::new();
        for id in 1..=8u64 {
            let page=PageIdentity {parameter:"kv".into(),revision:"v1".into(),schema:"s".into(),component:"k".into(),page_id:id};
            let (loc,key)=if id<=4 {(&primary_loc,&primary_key)} else {(&fallback_loc,&fallback_key)};
            let alloc=transport.allocate_replicas(loc,8,1).unwrap().pop().unwrap();
            leases.push(omni_native_runtime::task::block_on(store.adopt_completed_dedup_gated(
                &[(page.clone(),key.clone(),alloc)],||Ok(()),|_|{})).unwrap());
            pages.push(page);
        }
        let scheduler=Arc::new(PhysicalTransfers::new(1,store,TransferLimits {
            workers:1,capacity:8,reserved_demand:1,max_records:16,max_active_bytes:64,aging_ms:100,
        }).unwrap());
        let owner=OwnerToken {epoch:1,id:1};
        let scope=Arc::new(RequestScope::new(owner,1,Arc::new(std::sync::atomic::AtomicBool::new(false))));
        let target=PreloadTarget {placement:Default::default(),direction:Default::default(),role:"llm".into(),endpoint:"127.0.0.1:1".into(),parameters:vec!["kv".into()],revision:"v1".into()};
        // Tiny wire metadata cap that would fail project_targets if used for local readiness.
        let config=RemoteConfig {bind:"127.0.0.1:1".parse().unwrap(),namespace:"local-large".into(),token_env:"unused".into(),allowed_peers:vec!["127.0.0.1".parse().unwrap()],max_connections:8,handshake_ms:1000,staging_pool:None,preload_max_metadata_bytes:512,preload_collection_timeout_ms:300000};
        let binding=super::super::preload::PreloadBinding {
            parameter:"kv".into(),revision:"v1".into(),schema:"s".into(),component:"k".into(),bytes:8,target:primary_key,fallback:Some(fallback_key),page_stripe:None,
        };
        let mailbox=Arc::new(Mailbox {subscription:true,target:target.clone(),session:"s".into(),max_bytes:65536,
            state:Mutex::new(MailboxState::new())});
        mailbox.push(Notice::Prefix(Arc::new(pages.clone())));
        let work=SourceWork {scope:scope.clone(),batch:None,mailbox,metadata:Arc::new(RedisMetadata::new_local("local-large").unwrap()),config:config.clone(),
            state:omni_native_runtime::io::AsyncMutex::new(SourceState {channel:None,epoch:None,flight:None,version:0,input:vec![],retry:Instant::now(),backoff:10,staged_stream_pages:Default::default()}),
            meta_poll_at:Mutex::new(Instant::now()),local_bindings:Some(Arc::new(move |_|Ok(vec![binding.clone()])))};
        omni_native_runtime::task::block_on(work.step(&scheduler.shared,false)).unwrap();
        assert!(!work.has_undelivered_preload(),"primary+fallback local pages must short-circuit even when expanded targets exceed wire cap");

        // BelowL1 has fallback=None and target=cold: pages only in primary must NOT short-circuit.
        let below_l1_target=PreloadTarget {placement:super::preload_protocol::PreloadPlacement::BelowL1,..target};
        let below_l1_binding=super::super::preload::PreloadBinding {
            parameter:"kv".into(),revision:"v1".into(),schema:"s".into(),component:"k".into(),bytes:8,target:ReplicaKey {location:fallback_loc,layout:"whole".into()},fallback:None,page_stripe:None,
        };
        let work_cold=SourceWork {scope,batch:None,mailbox:Arc::new(Mailbox {subscription:true,target:below_l1_target,session:"s".into(),max_bytes:65536,
            state:Mutex::new(MailboxState::new())}),metadata:Arc::new(RedisMetadata::new_local("local-below-l1").unwrap()),config,
            state:omni_native_runtime::io::AsyncMutex::new(SourceState {channel:None,epoch:None,flight:None,version:0,input:vec![],retry:Instant::now(),backoff:10,staged_stream_pages:Default::default()}),
            meta_poll_at:Mutex::new(Instant::now()),local_bindings:Some(Arc::new(move |_|Ok(vec![below_l1_binding.clone()])))};
        assert!(!work_cold.already_satisfied_locally(&scheduler.shared,&pages),"BelowL1 target missing pages 1..=4 in cold tier must not short-circuit");
        let missing_tier_work=SourceWork {
            scope:work_cold.scope.clone(),
            batch:None,
            mailbox:Arc::new(Mailbox {
                subscription:true,
                target:work_cold.mailbox.target.clone(),
                session:"s".into(),
                max_bytes:65536,
                state:Mutex::new(MailboxState::new()),
            }),
            metadata:Arc::new(RedisMetadata::new_local("local-missing-feedback").unwrap()),
            config:work_cold.config.clone(),
            state:omni_native_runtime::io::AsyncMutex::new(SourceState {channel:None,epoch:None,flight:None,version:0,input:vec![],retry:Instant::now(),backoff:10,staged_stream_pages:Default::default()}),
            meta_poll_at:Mutex::new(Instant::now()),
            local_bindings:Some(Arc::new(|_|Err(DataFlowError::NotFound("configured feedback preload tier is not registered".into())))),
        };
        assert!(matches!(missing_tier_work.check_local_target(&scheduler.shared,&pages),Err(DataFlowError::NotFound(_))));
        drop(leases);
    }

    #[test]
    fn mailbox_forwards_staged_wave_only_to_forward_highest_subscribers() {
        let page = PageIdentity {
            parameter: "kv".into(),
            revision: "v1".into(),
            schema: "s".into(),
            component: "layer.0.k".into(),
            page_id: 42,
        };
        let source = crate::global_param::metadata::redis::PublishedReplica {
            id: "r0".into(),
            provider: "127.0.0.1:9000".into(),
            epoch: "1".into(),
            layout: "whole".into(),
            generation: "1".into(),
            slot: "0".into(),
            bytes: "4096".into(),
            state: "ready".into(),
        };
        let notice = Notice::StagedWave {
            pages: Arc::new(vec![page.clone()]),
            sources: Arc::new(std::collections::BTreeMap::from([(page.clone(), vec![source])])),
            page_indices: Arc::new(std::collections::BTreeMap::new()),
            stream_id: 1,
            stage_id: 0,
            total_stages: 4,
            commit: false,
            abort: false,
            page_valid_tokens: Vec::new(),
        };
        let make_mailbox = |placement, direction| Mailbox {
            subscription: true,
            target: PreloadTarget {
                placement,
                direction,
                role: "sub".into(),
                endpoint: "127.0.0.1:2".into(),
                parameters: vec!["kv".into()],
                revision: "v1".into(),
            },
            session: "s".into(),
            max_bytes: 1 << 20,
            state: Mutex::new(MailboxState::new()),
        };
        let forward = make_mailbox(
            super::preload_protocol::PreloadPlacement::Highest,
            super::preload_protocol::PreloadDirection::Forward,
        );
        let reverse = make_mailbox(
            super::preload_protocol::PreloadPlacement::BelowL1,
            super::preload_protocol::PreloadDirection::Reverse,
        );
        let peer = make_mailbox(
            super::preload_protocol::PreloadPlacement::Highest,
            super::preload_protocol::PreloadDirection::Peer,
        );
        forward.push(notice.clone());
        reverse.push(notice.clone());
        peer.push(notice);
        assert!(forward.take_queued().unwrap().is_some(), "forward highest subscriber must enqueue staged wave");
        assert!(reverse.take_queued().unwrap().is_none(), "reverse subscriber must ignore staged wave");
        assert!(peer.take_queued().unwrap().is_none(), "peer subscriber must ignore staged wave");
    }

    #[test]
    fn reverse_subscription_ignores_read_only_prefix_echo_notices() {
        let page = PageIdentity {
            parameter: "kv".into(),
            revision: "v1".into(),
            schema: "s".into(),
            component: "layer.0.k".into(),
            page_id: 7,
        };
        let notice = Notice::Prefix(Arc::new(vec![page]));
        let make_mailbox = |placement, direction| Mailbox {
            subscription: true,
            target: PreloadTarget {
                role: "r".into(),
                endpoint: "127.0.0.1:9000".into(),
                parameters: vec!["kv".into()],
                revision: "v1".into(),
                placement,
                direction,
            },
            session: "sess".into(),
            max_bytes: 1 << 20,
            state: Mutex::new(MailboxState::new()),
        };
        let forward = make_mailbox(
            super::preload_protocol::PreloadPlacement::Highest,
            super::preload_protocol::PreloadDirection::Forward,
        );
        let reverse = make_mailbox(
            super::preload_protocol::PreloadPlacement::BelowL1,
            super::preload_protocol::PreloadDirection::Reverse,
        );
        forward.push(notice.clone());
        reverse.push(notice);
        assert!(forward.take_queued().unwrap().is_some(), "forward subscriber retains prefix notice");
        assert!(reverse.take_queued().unwrap().is_none(), "reverse subscriber must drop read-only prefix echo");
    }

    #[test]
    fn retained_produced_sources_extracts_staged_wave_descriptors() {
        let page_a = PageIdentity {
            parameter: "kv".into(),
            revision: "v1".into(),
            schema: "s".into(),
            component: "layer.0.k".into(),
            page_id: 10,
        };
        let page_b = PageIdentity {
            parameter: "kv".into(),
            revision: "v1".into(),
            schema: "s".into(),
            component: "layer.0.v".into(),
            page_id: 10,
        };
        let rep_a = crate::global_param::metadata::redis::PublishedReplica {
            id: "r-a".into(),
            provider: "127.0.0.1:9000".into(),
            epoch: "1".into(),
            layout: "whole".into(),
            generation: "1".into(),
            slot: "3".into(),
            bytes: "4096".into(),
            state: "ready".into(),
        };
        let notice = Notice::StagedWave {
            pages: Arc::new(vec![page_a.clone(), page_b.clone()]),
            sources: Arc::new(std::collections::BTreeMap::from([(
                page_a.clone(),
                vec![rep_a.clone()],
            )])),
            page_indices: Arc::new(std::collections::BTreeMap::new()),
            stream_id: 1,
            stage_id: 0,
            total_stages: 2,
            commit: false,
            abort: false,
            page_valid_tokens: Vec::new(),
        };
        let extracted = retained_produced_sources(&[notice], &[page_a.clone(), page_b.clone()]).unwrap();
        assert_eq!(extracted.get(&page_a), Some(&vec![rep_a]));
        assert!(!extracted.contains_key(&page_b));
    }

    #[test]
    fn retained_page_indices_projects_striped_dcp_positions_to_global_sequence_indices() {
        use crate::global_param::local_transport::LocalTransport;
        use crate::global_param::replicas::{ReplicaKey, ReplicaStore};
        use crate::memory::{Location, StorageMedium};
        use crate::service::models::PageStripe;
        use crate::Transport;

        let backend = Arc::new(LocalTransport::default());
        let mk_key = |pool: &str| ReplicaKey {
            layout: "kv_dcp".into(),
            location: Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: pool.into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            },
        };
        let k0 = mk_key("dcp0");
        let k1 = mk_key("dcp1");
        backend.register_location(k0.location.clone(), 4, 64).unwrap();
        backend.register_location(k1.location.clone(), 4, 64).unwrap();
        let a0 = backend.allocate_replicas(&k0.location, 64, 2).unwrap();
        let a1 = backend.allocate_replicas(&k1.location, 64, 2).unwrap();
        let store = Arc::new(ReplicaStore::new(backend));
        store.register_target_page_stripe(&k0, PageStripe { stride: 2, first: 0 });
        store.register_target_page_stripe(&k1, PageStripe { stride: 2, first: 1 });
        let mk_page = |pid: u64| PageIdentity {
            parameter: "kv".into(),
            revision: "v1".into(),
            schema: "s".into(),
            component: "layer.0.k".into(),
            page_id: pid,
        };
        let scope = Arc::new(RequestScope::new(
            OwnerToken { epoch: 1, id: 1 },
            1,
            Arc::new(std::sync::atomic::AtomicBool::new(false)),
        ));
        // DCP=2 producer: rank 0 wrote local_pos=[0, 1] (global pages 100, 102),
        // rank 1 wrote local_pos=[0, 1] (global pages 101, 103).
        let proof = Arc::new(crate::global_param::request_refs::StagedRankPages {
            scope,
            participants: vec![],
            allocation_operation: 1,
            allocated_members: vec![],
            rows: vec![
                (mk_page(100), k0.clone(), a0[0].clone()),
                (mk_page(102), k0.clone(), a0[1].clone()),
                (mk_page(101), k1.clone(), a1[0].clone()),
                (mk_page(103), k1.clone(), a1[1].clone()),
            ],
            read_prefix_pages: vec![],
            row_participants: vec![],
            row_logical_positions: vec![0, 1, 0, 1],
            leases: vec![],
            staging: None,
            selection: vec![],
            granted_count: 4,
        });
        let pages = vec![mk_page(100), mk_page(101), mk_page(102), mk_page(103)];
        let indices = retained_page_indices(&store, &[Notice::Produced(proof)], &pages);
        assert_eq!(indices.get(&mk_page(100)), Some(&0));
        assert_eq!(indices.get(&mk_page(101)), Some(&1));
        assert_eq!(indices.get(&mk_page(102)), Some(&2));
        assert_eq!(indices.get(&mk_page(103)), Some(&3));
    }

    #[test]
    fn silent_preload_target_without_ack_times_out_and_releases_source_flight() {
        omni_native_runtime::task::block_on(async {
            use std::io::{BufRead, BufReader, Write};
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let (received_tx, received_rx) = std::sync::mpsc::channel::<()>();
            let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
            let peer = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut handshake = String::new();
                let _ = reader.read_line(&mut handshake);
                let reply = serde_json::json!({
                    "status": "preload_accepted",
                    "provider": addr.to_string(),
                    "epoch": 1,
                    "admission": {"owner": {"epoch": 1, "id": 1}, "request": 1, "operation": 1}
                });
                let _ = writeln!(stream, "{reply}");
                let _ = stream.flush();
                let mut update = String::new();
                let _ = reader.read_line(&mut update);
                let _ = received_tx.send(());
                // Stay open without sending the ready ACK.
                let _ = release_rx.recv_timeout(Duration::from_secs(5));
            });

            let secret_env = "OMNI_PRELOAD_SOURCE_STALL_TEST_SECRET";
            std::env::set_var(secret_env, "0123456789abcdef0123456789abcdef");
            let metadata = Arc::new(RedisMetadata::new_local("preload-stall-timeout").unwrap());
            metadata.heartbeat_mm(&addr.to_string(), 1, 60_000).await.unwrap();
            let transport = Arc::new(crate::global_param::local_transport::LocalTransport::default());
            let key = ReplicaKey {
                layout: "whole".into(),
                location: crate::memory::Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "host".into(),
                    storage: crate::memory::StorageMedium::Host { numa: None, pinned: false },
                },
            };
            transport.register_location(key.location.clone(), 4, 8).unwrap();
            let store = Arc::new(crate::global_param::replicas::ReplicaStore::new(transport));
            let page = PageIdentity {
                parameter: "kv".into(),
                revision: "r1".into(),
                schema: "s1".into(),
                component: "k".into(),
                page_id: 7,
            };
            let lease = store.initialize(&page, &key, &[42u8; 8]).await.unwrap();
            drop(lease);
            let scheduler = PhysicalTransfers::new(
                1,
                store,
                TransferLimits { workers: 1, capacity: 8, reserved_demand: 1, max_records: 32, max_active_bytes: 1024, aging_ms: 100 },
            ).unwrap();
            let scope = Arc::new(RequestScope::new(
                crate::lifecycle::OwnerToken { epoch: 1, id: 1 },
                1,
                Arc::new(std::sync::atomic::AtomicBool::new(false)),
            ));
            let target = PreloadTarget {
                endpoint: addr.to_string(),
                role: "decode".into(),
                placement: PreloadPlacement::Highest,
                direction: Default::default(),
                revision: "r1".into(),
                parameters: vec!["kv".into()],
            };
            let mailbox = Arc::new(Mailbox {
                subscription: true,
                target,
                session: "sess-stall".into(),
                max_bytes: 1024 * 1024,
                state: Mutex::new(MailboxState::new()),
            });
            mailbox.push(Notice::Prefix(Arc::new(vec![page])));
            let config = RemoteConfig {
                bind: "127.0.0.1:19999".parse().unwrap(),
                namespace: "preload-stall-timeout".into(),
                token_env: secret_env.into(),
                allowed_peers: vec!["127.0.0.1".parse().unwrap()],
                max_connections: 4,
                handshake_ms: 1000,
                staging_pool: None,
                preload_max_metadata_bytes: 1024 * 1024,
                preload_collection_timeout_ms: 80,
            };
            let source = SourceWork {
                scope,
                batch: None,
                mailbox: mailbox.clone(),
                metadata,
                config,
                state: omni_native_runtime::io::AsyncMutex::new(SourceState {
                    channel: None,
                    epoch: None,
                    flight: None,
                    version: 0,
                    input: Vec::new(),
                    retry: Instant::now(),
                    backoff: 10,
                    staged_stream_pages: Default::default(),
                }),
                meta_poll_at: Mutex::new(Instant::now() + Duration::from_secs(60)),
                local_bindings: None,
            };
            // First step connects and sends update frame.
            source.step(&scheduler.shared, false).await.unwrap();
            received_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            assert!(source.has_undelivered_preload());
            // Wait past the 80ms flight deadline; step must fail instead of polling forever.
            let _ = omni_native_runtime::io::sleep(Duration::from_millis(100)).await;
            let err = source.step(&scheduler.shared, false).await.unwrap_err();
            assert!(matches!(err, DataFlowError::Transfer(_)), "expected timeout transfer error, got {err:?}");
            source.close().await;
            assert!(!source.has_undelivered_preload());
            let _ = release_tx.send(());
            peer.join().unwrap();
        });
    }

    #[test]
    fn retained_macro_blocks_collects_directory_templates_and_contiguous_staged_indices_only() {
        use crate::global_param::{
            local_transport::LocalTransport,
            replicas::macro_page::{MacroNamespace, MacroPagePolicy},
        };
        let backend = Arc::new(LocalTransport::default());
        let store = ReplicaStore::with_metadata(backend, None);
        store.set_macro_page_policy(MacroPagePolicy::with_macro_pages(4).unwrap());
        let mk = |comp: &str, pid: u64| PageIdentity {
            parameter: "kv".into(),
            revision: "r1".into(),
            schema: "s1".into(),
            component: comp.into(),
            page_id: pid,
        };
        let ns = MacroNamespace::from_page(&mk("l0", 1));
        store
            .macro_directory()
            .register_full_block_template(&ns, 104, vec![101, 102, 103, 104], 0);

        // Even a single incremental page (e.g. Decode->Prefill crossing boundary 104)
        // recovers its registered complete macro template from MacroDirectory.
        let inc_hints = retained_macro_blocks(&store, &[mk("l0", 104)], &std::collections::BTreeMap::new());
        assert_eq!(inc_hints.len(), 1);
        assert_eq!(inc_hints[0].macro_page_id, 104);
        assert_eq!(inc_hints[0].fine_page_ids, vec![101, 102, 103, 104]);

        // Cold staged wave with contiguous page_indices [4..8) derives block 1, while
        // incomplete tail [8, 9] and split-DCP strided indices [12, 14] emit nothing.
        let cold_pages = vec![
            mk("l0", 205),
            mk("l0", 206),
            mk("l0", 207),
            mk("l0", 208),
            mk("l0", 209),
            mk("l0", 210),
            mk("l0", 213),
            mk("l0", 215),
        ];
        let mut cold_indices = std::collections::BTreeMap::new();
        for (page, idx) in cold_pages.iter().zip([4u32, 5, 6, 7, 8, 9, 12, 14]) {
            cold_indices.insert(page.clone(), idx);
        }
        let cold_hints = retained_macro_blocks(&store, &cold_pages, &cold_indices);
        assert_eq!(cold_hints.len(), 1);
        assert_eq!(cold_hints[0].macro_page_id, 208);
        assert_eq!(cold_hints[0].macro_index, 1);
        assert_eq!(cold_hints[0].fine_page_ids, vec![205, 206, 207, 208]);
    }

    #[test]
    fn compact_prefix_dedup_skips_identical_and_subset_but_accepts_extended_prefix() {
        let template_page = PageIdentity {
            parameter: "kv".into(),
            revision: "v1".into(),
            schema: "s".into(),
            component: "k".into(),
            page_id: 0,
        };
        let key = crate::global_param::replicas::ReplicaKey {
            layout: "l".into(),
            location: crate::memory::Location {
                endpoint: "127.0.0.1:1".into(),
                epoch: 1,
                pool: "gpu".into(),
                storage: crate::memory::StorageMedium::Host { numa: None, pinned: false },
            },
        };
        let groups_a = Arc::new(
            PhysicalTransfers::compact_prefix_groups(
                vec![(template_page.clone(), key.clone())],
                None,
                vec![11, 12, 13, 14, 15, 16],
            )
            .unwrap(),
        );
        let groups_b = Arc::new(
            PhysicalTransfers::compact_prefix_groups(
                vec![(template_page, key)],
                None,
                vec![11, 12, 13, 14, 15, 16],
            )
            .unwrap(),
        );
        let mailbox = Mailbox::test_with_target(PreloadTarget {
            placement: super::preload_protocol::PreloadPlacement::Highest,
            direction: super::preload_protocol::PreloadDirection::Forward,
            role: "decode".into(),
            endpoint: "127.0.0.1:2".into(),
            parameters: vec!["kv".into()],
            revision: "v1".into(),
        });
        mailbox.push(Notice::CompactPrefix(groups_a.clone(), 4));
        let first = mailbox.take_queued().unwrap().unwrap();
        assert_eq!(first.pages.len(), 4);
        assert_eq!(
            first.pages.iter().map(|p| p.page_id).collect::<Vec<_>>(),
            vec![11, 12, 13, 14]
        );
        mailbox.state.lock().flight_active = false;

        // Identical prefix from a second request owner in the same session (e.g.
        // `session_hold` Turn 1 after `EarlyKvPrefetch`) is skipped cleanly.
        mailbox.push(Notice::CompactPrefix(groups_b.clone(), 4));
        assert!(mailbox.take_queued().unwrap().is_none());

        // Strictly shorter covered prefix is also skipped.
        mailbox.push(Notice::CompactPrefix(groups_b.clone(), 2));
        assert!(mailbox.take_queued().unwrap().is_none());

        // Extended prefix with newly cached pages is accepted.
        mailbox.push(Notice::CompactPrefix(groups_b, 6));
        let extended = mailbox.take_queued().unwrap().unwrap();
        assert_eq!(extended.pages.len(), 6);
        assert_eq!(
            extended.pages.iter().map(|p| p.page_id).collect::<Vec<_>>(),
            vec![11, 12, 13, 14, 15, 16]
        );
    }

    #[test]
    #[ignore="exact preload source tuple Arc sort versus derived identity order; no IO"]
    fn source_page_sort_local_cost() {
        let concurrency=std::env::var("PRELOAD_SOURCE_SORT_CONCURRENCY").ok().map(|s|s.parse::<usize>().unwrap()).unwrap_or(1);
        assert!([1,8].contains(&concurrency));
        for (width,count) in [(8,256),(27,960)] {for shuffled in [false,true] {
            for round in 0..7 {
                let measure=|candidate:bool| {
                    let ready=Arc::new(std::sync::Barrier::new(concurrency+1));
                    let start=Arc::new(std::sync::Barrier::new(concurrency+1));let mut threads=Vec::new();
                    for _ in 0..concurrency {let ready=ready.clone();let start=start.clone();threads.push(std::thread::spawn(move|| {
                        let mut pages=Vec::new();
                        for component in 0..width {
                            let template=PageIdentity {parameter:"global-resource".into(),revision:"content-revision".into(),schema:"page-layout".into(),component:format!("component-{component:02}").into(),page_id:0};
                            for index in 0..count {let mut page=template.clone();page.page_id=if shuffled {(index as u64).wrapping_mul(0x9e3779b97f4a7c15)}else{index as u64};pages.push(page);}
                        }
                        if shuffled {pages.reverse();}
                        let mut expected=pages.clone();expected.sort_unstable_by_key(original_page_order);expected.dedup();
                        let mut actual=pages.clone();actual.sort_unstable();actual.dedup();assert_eq!(actual,expected);drop(actual);
                        ready.wait();start.wait();let mut cpu_ns=0;let mut wall_ns=0;
                        for _ in 0..8 {
                            let mut actual=pages.clone();
                            let cpu=crate::util::thread_cpu_ns();let began=Instant::now();
                            if candidate {actual.sort_unstable();}else{actual.sort_unstable_by_key(original_page_order);}
                            actual.dedup();wall_ns+=began.elapsed().as_nanos();cpu_ns+=crate::util::thread_cpu_ns()-cpu;
                            assert_eq!(actual,expected);std::hint::black_box(actual);
                        }
                        (cpu_ns,wall_ns)
                    }));}
                    ready.wait();let began=Instant::now();start.wait();
                    let mut cpu_ns=0;let mut thread_wall_ns=0;for thread in threads {let (cpu,wall)=thread.join().unwrap();cpu_ns+=cpu;thread_wall_ns+=wall;}
                    (began.elapsed().as_secs_f64()*1000./8.,cpu_ns as f64/1e6/(8*concurrency) as f64,thread_wall_ns as f64/1e6/(8*concurrency) as f64)
                };
                let (old,new)=if round%2==0 {(measure(false),measure(true))}else{let new=measure(true);(measure(false),new)};
                eprintln!("source_page_sort concurrency={concurrency} round={round} width={width} count={count} shuffled={shuffled} iterations=8 original_batch_wall_ms={:.6} candidate_batch_wall_ms={:.6} original_cpu_ms={:.6} candidate_cpu_ms={:.6} original_sort_wall_ms={:.6} candidate_sort_wall_ms={:.6}",old.0,new.0,old.1,new.1,old.2,new.2);
            }
        }}
    }

}

#[cfg(test)]
#[path="source_cursor_tests.rs"]
mod cursor_tests;
