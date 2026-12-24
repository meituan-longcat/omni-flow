//! Zero-copy private -> immutable ownership transfer after the complete native
//! producer set. This is content staging; session visibility is a later CAS.
use super::*;
enum PublicationKind {
    Staged {nonce:String,scope:std::sync::Weak<crate::lifecycle::RequestScope>},
    // Only Installing may create this after the original physical producer
    // completed and transferred ownership. Not an unknown-IO recovery proof.
    Failed,
    // Actual producer IO completed and no publication was ever submitted.
    // Physical Busy still retains the canonical entries until native free.
    Unpublished}
static ACTIVE_PUBLICATION_OWNERS:std::sync::atomic::AtomicUsize=std::sync::atomic::AtomicUsize::new(0);

pub(super) struct PublicationOwner {
    kind:PublicationKind,rows:Mutex<Vec<(PageIdentity,ReplicaKey,Allocation)>>,
    physical_unknown:std::sync::atomic::AtomicBool}
impl Drop for PublicationOwner {
    fn drop(&mut self) {
        ACTIVE_PUBLICATION_OWNERS.fetch_sub(1,std::sync::atomic::Ordering::AcqRel);
    }
}
impl PublicationOwner {
    pub(super) fn failed(rows:Vec<(PageIdentity,ReplicaKey,Allocation)>)->Arc<Self> {
        ACTIVE_PUBLICATION_OWNERS.fetch_add(1,std::sync::atomic::Ordering::AcqRel);
        Arc::new(Self {kind:PublicationKind::Failed,rows:Mutex::new(rows),physical_unknown:std::sync::atomic::AtomicBool::new(false)})
    }
    pub(super) fn unpublished(rows:Vec<(PageIdentity,ReplicaKey,Allocation)>)->Arc<Self> {
        ACTIVE_PUBLICATION_OWNERS.fetch_add(1,std::sync::atomic::Ordering::AcqRel);
        Arc::new(Self {kind:PublicationKind::Unpublished,rows:Mutex::new(rows),physical_unknown:std::sync::atomic::AtomicBool::new(false)})
    }
    fn staged(nonce:String,scope:std::sync::Weak<crate::lifecycle::RequestScope>)->Arc<Self> {
        ACTIVE_PUBLICATION_OWNERS.fetch_add(1,std::sync::atomic::Ordering::AcqRel);
        Arc::new(Self {kind:PublicationKind::Staged {nonce,scope},rows:Mutex::new(Vec::new()),physical_unknown:std::sync::atomic::AtomicBool::new(false)})
    }
    fn unknown(&self)->bool {self.physical_unknown.load(std::sync::atomic::Ordering::Acquire)}
    fn nonce(&self)->Option<&str> {match &self.kind {PublicationKind::Staged {nonce,..}=>Some(nonce),PublicationKind::Failed|PublicationKind::Unpublished=>None}}
    fn ended(&self)->bool {if self.unknown() {return false;}match &self.kind {
        PublicationKind::Staged {scope,..}=>scope.upgrade().is_none_or(|scope|scope.check().is_err()),
        PublicationKind::Failed|PublicationKind::Unpublished=>true}}
}
struct Installing<'a> {
    items:Vec<(PageHandle,Arc<ReplicaKey>)>,rows:&'a [(PageIdentity,ReplicaKey,Allocation)],indices:Vec<usize>,
    independent:bool,transferred:bool,unpublished:bool,complete:bool}

// All rows here belong to one completed producer set. A Redis publication
// already accepts a bounded vector of pages in one atomic script; packaging
// every page as a separate EVAL needlessly serializes thousands of commands
// for aligned KV components. The producer/PublicationOwner already owns unique
// physical rows, and metadata validates descriptor uniqueness at its boundary.
// Batching only preserves row order, schema and bounds; it needs no second index.
fn publication_views<'a>(
    rows:&'a [(PageIdentity,ReplicaKey,Allocation)],indices:&[usize],
)->Vec<crate::global_param::metadata::PublicationView<'a>> {
    use crate::global_param::metadata::PublicationView;
    use crate::global_param::limits::DEFAULT_PAGE_WAVE as PAGES_PER_PUBLICATION;
    let mut batches:Vec<PublicationView>=Vec::new();
    for &index in indices {
        let row=&rows[index];
        let compatible=batches.last().is_some_and(|batch| {
            let first=&batch.pages[0].0;
            batch.pages.len()<PAGES_PER_PUBLICATION
                && first.parameter==row.0.parameter && first.revision==row.0.revision
                && first.schema==row.0.schema
        });
        if !compatible {
            batches.push(PublicationView {pages:Vec::with_capacity(indices.len().min(PAGES_PER_PUBLICATION))});
        }
        batches.last_mut().unwrap().pages.push(row);
    }
    batches
}
fn publication_batches(rows:&[(PageIdentity,ReplicaKey,Allocation)],indices:&[usize])
    ->Vec<crate::global_param::metadata::Publication> {
    publication_views(rows,indices).iter().map(crate::global_param::metadata::PublicationView::to_owned).collect()
}

impl Drop for Installing<'_> {
    fn drop(&mut self) {
        if self.complete {return;}
        let failed=if self.transferred && self.unpublished {
            Some(PublicationOwner::unpublished(self.indices.iter().map(|i|self.rows[*i].clone()).collect()))
        } else if self.transferred && self.independent {
            Some(PublicationOwner::failed(self.indices.iter().map(|i|self.rows[*i].clone()).collect()))
        } else {None};
        for (handle,key) in &self.items {
            let mut page=handle.lock();
            if self.transferred {
                let entry=page.replicas.get_mut(key).unwrap();entry.set_phase(ReplicaPhase::Quarantined);
                if let Some(failed)=&failed {entry.fail_completed_publication(failed.clone());}
            }
            else {page.replicas.remove(key);}
        }
    }
}
impl ReplicaStore {
    /// Called only by the existing owner cleanup worker. Scans at most 256
    /// original page records and retires at most four ended stage groups; no
    /// side registry, timer thread, or deadline-based IO completion inference.
    pub(crate) async fn reap_publications(&self)->Result<usize> {
        let released=self.deferred_releases.reap(4).await?;
        if ACTIVE_PUBLICATION_OWNERS.load(std::sync::atomic::Ordering::Acquire)==0 {return Ok(released);}
        let mut stages=std::collections::HashMap::new();
        {
            let Some(mut cursor)=self.publication_cursor.try_lock() else {return Ok(released);};
            let mut visited=0;let mut shards=0;
            while visited<256 && shards<self.pages.len() && stages.len()<4 {
                let remaining=256-visited;
                let pages:Vec<_>={let shard=self.pages[cursor.shard].lock();
                    shard.after(cursor.after.as_ref(),remaining)};
                let exhausted=pages.len()<remaining;
                if let Some((last,_))=pages.last() {cursor.after=Some(last.clone());}
                visited+=pages.len();
                for (_,handle) in pages {
                    let page=handle.lock();
                    for entry in page.replicas.values() {
                        // A completed producer's staged ownership survives
                        // metadata errors. Keep retrying the same record after
                        // its scope ends; quarantine alone is not a new IO fence.
                        if !matches!(entry.phase(),ReplicaPhase::Ready|ReplicaPhase::Quarantined)
                            || entry.readers()!=0 {continue;}
                        if let Some(stage)=&entry.publication_owner {
                            if stage.ended() {
                                stages.entry(Arc::as_ptr(stage) as usize).or_insert_with(||stage.clone());
                            }
                        }
                    }
                }
                if exhausted {cursor.shard=(cursor.shard+1)%self.pages.len();cursor.after=None;shards+=1;}
            }
        }
        let mut retired=released;
        for stage in stages.into_values().take(4) {
            let rows=stage.rows.lock().clone();if rows.is_empty() {continue;}
            match self.retire_publication(&rows,stage.nonce()).await {
                Ok(())=>retired+=1,
                Err(DataFlowError::Busy(_)|DataFlowError::NotFound(_)|DataFlowError::Stale(_))=>(),
                Err(error)=>return Err(error)}
        }
        Ok(retired)
    }
    /// Terminal pass on the same owner cleanup worker, after request jobs have
    /// physically drained. A bounded periodic sweep is not a shutdown receipt.
    /// Traverse every original record in bounded page batches; do not hold page
    /// or index locks across metadata IO. Pending references fail shutdown rather
    /// than being mistaken for successful release.
    pub(crate) async fn drain_publications(&self)->Result<usize> {
        let mut seen=std::collections::HashSet::new();let mut retired=self.deferred_releases.drain().await?;
        for shard in &self.pages {
            let mut after=None;
            loop {
                let pages=shard.lock().after(after.as_ref(),256);
                if pages.is_empty() {break;}
                after=pages.last().map(|(id,_)|id.clone());
                let mut stages=Vec::new();
                for (_,handle) in pages {
                    let page=handle.lock();
                    for entry in page.replicas.values() {
                        if entry.phase()==ReplicaPhase::Quarantined && entry.allocation.is_some() && entry.publication_owner.is_none() {
                            return Err(DataFlowError::Quarantined("replica allocation lacks a physical completion proof; registered backing requires reconciliation or group restart".into()));
                        }
                        if let Some(stage)=&entry.publication_owner {
                            if seen.insert(Arc::as_ptr(stage) as usize) {stages.push(stage.clone());}
                        }
                    }
                }
                for stage in stages {
                    if stage.unknown() {return Err(DataFlowError::Quarantined("publication physical free has no completion proof".into()));}
                    if !stage.ended() {
                        return Err(DataFlowError::Busy("staged shutdown retains a live request".into()));
                    }
                    let rows=stage.rows.lock().clone();
                    if rows.is_empty() {return Err(DataFlowError::Busy("staged ownership transfer is not settled".into()));}
                    self.retire_publication(&rows,stage.nonce()).await?;retired+=1;
                }
                omni_native_runtime::task::yield_once().await;
            }
        }
        Ok(retired)
    }

    /// Only a confirmed original joint CAS may transfer staging into cache
    /// ownership. The nonce and physical identity are both checked locally.
    pub(crate) fn promote_staged(&self,rows:&[(PageIdentity,ReplicaKey,Allocation)],nonce:&str)->Result<()> {
        let handles=rows.iter().map(|(id,_,_)|self.page(id,false)).collect::<Result<Vec<_>>>()?;
        let _wake=CanonicalWake {pages:handles.clone(),events:self.capacity_events()};
        let unique:std::collections::BTreeMap<_,_>=handles.iter().map(|h|(Arc::as_ptr(h) as usize,h.clone())).collect();
        let mut guards:std::collections::BTreeMap<_,_>=unique.iter().map(|(id,h)|(*id,h.lock())).collect();
        let mut stages=std::collections::HashMap::new();
        for ((_,key,allocation),h) in rows.iter().zip(&handles) {
            let entry=guards[&(Arc::as_ptr(h) as usize)].replicas.get(key).ok_or_else(||DataFlowError::Stale("staged replica".into()))?;
            if entry.phase()!=ReplicaPhase::Ready || entry.allocation.as_deref()!=Some(allocation)
                || entry.publication_owner.as_ref().is_some_and(|s|s.nonce()!=Some(nonce)) {return Err(DataFlowError::Stale("staged promotion proof".into()));}
            if let Some(stage)=&entry.publication_owner {stages.entry(Arc::as_ptr(stage) as usize).or_insert_with(||stage.clone());}
        }
        for ((_,key,_),h) in rows.iter().zip(&handles) {guards.get_mut(&(Arc::as_ptr(h) as usize)).unwrap().replicas.get_mut(key).unwrap().set_publication_owner(None);}
        release_pages(guards.into_values());
        let promoted:std::collections::HashSet<_>=rows.iter().map(|(p,k,a)|(p,k,a.slot,a.generation)).collect();
        for stage in stages.into_values() {stage.rows.lock().retain(|(p,k,a)|!promoted.contains(&(p,k,a.slot,a.generation)));}
        Ok(())
    }

    /// Original owner cleanup worker only. Caller must have dropped its stage
    /// readers and every overlay consumer. A close/cancel is not that proof.
    pub(crate) async fn retire_staged(&self,rows:&[(PageIdentity,ReplicaKey,Allocation)],nonce:&str)->Result<()> {
        self.retire_publication(rows,Some(nonce)).await
    }
    async fn retire_publication(&self,rows:&[(PageIdentity,ReplicaKey,Allocation)],nonce:Option<&str>)->Result<()> {
        use crate::global_param::metadata::StageWithdrawal;
        if rows.is_empty() || rows.len()>1_048_576 {return Err(DataFlowError::Invalid("publication retirement bound".into()));}
        let handles=rows.iter().map(|(id,_,_)|self.page(id,false)).collect::<Result<Vec<_>>>()?;
        let _wake=CanonicalWake {pages:handles.clone(),events:self.capacity_events()};
        let unique:std::collections::BTreeMap<_,_>=handles.iter().map(|h|(Arc::as_ptr(h) as usize,h.clone())).collect();
        let unpublished;
        {
            let mut guards:std::collections::BTreeMap<_,_>=unique.iter().map(|(id,h)|(*id,h.lock())).collect();
            for ((_,key,allocation),h) in rows.iter().zip(&handles) {
                let entry=guards[&(Arc::as_ptr(h) as usize)].replicas.get(key).ok_or_else(||DataFlowError::Stale("staged replica".into()))?;
                if entry.publication_owner.as_ref().is_some_and(|stage|stage.unknown()) {
                    return Err(DataFlowError::Quarantined("publication physical free has no completion proof".into()));
                }
                let retry=entry.phase()==ReplicaPhase::Quarantined
                    && entry.publication_owner.as_ref().is_some_and(|stage|stage.nonce()==nonce);
                if (nonce.is_none() && !retry) || (entry.phase()!=ReplicaPhase::Ready && !retry) || entry.readers()!=0 || entry.allocation.as_deref()!=Some(allocation)
                    || entry.publication_owner.as_ref().is_some_and(|s|s.nonce()!=nonce) {return Err(DataFlowError::Busy("staged replica still held or proof changed".into()));}
            }
            unpublished=rows.iter().zip(&handles).all(|((_,key,_),h)|guards[&(Arc::as_ptr(h) as usize)].replicas[key]
                .publication_owner.as_ref().is_some_and(|stage|matches!(stage.kind,PublicationKind::Unpublished)));
            for ((_,key,_),h) in rows.iter().zip(&handles) {guards.get_mut(&(Arc::as_ptr(h) as usize)).unwrap().replicas.get_mut(key).unwrap().set_phase(ReplicaPhase::Removing);}
        }
        let outcomes=async {
            let mut outcomes=Vec::with_capacity(rows.len());
            if unpublished {outcomes.resize(rows.len(),StageWithdrawal::Withdrawn);}
            else if let Some(metadata)=&self.metadata {
                // Publication and revocation share the same bounded descriptor
                // batches, including multiple ranks in one page ledger. All
                // waves must confirm before freeing any physical member.
                let batches=publication_batches(rows,&(0..rows.len()).collect::<Vec<_>>());
                for batch in &batches {
                    let result=if let Some(nonce)=nonce {metadata.withdraw_staged_batch(&batch.pages,nonce).await?}
                        else {metadata.discard_failed_publication(&batch.pages).await?;vec![StageWithdrawal::Withdrawn;batch.pages.len()]};
                    if result.len()!=batch.pages.len() {return Err(DataFlowError::Quarantined("staged retirement cardinality".into()));}
                    outcomes.extend(result);
                }
            } else {
                for ((_,key,_),h) in rows.iter().zip(&handles) {
                    outcomes.push(if h.lock().replicas[key].publication_owner.is_some() {StageWithdrawal::Withdrawn} else {StageWithdrawal::Promoted});
                }
            }
            Ok(outcomes)
        }.await;
        let outcomes=match outcomes {
            Ok(outcomes)=>outcomes,
            Err(error)=>{for ((_,key,_),h) in rows.iter().zip(&handles) {h.lock().replicas.get_mut(key).unwrap().set_phase(ReplicaPhase::Quarantined);}return Err(error);}};
        let allocations:Vec<_>=rows.iter().zip(&outcomes).filter_map(|((_,_,a),outcome)|matches!(outcome,StageWithdrawal::Withdrawn).then_some(a.clone())).collect();
        let freed=if allocations.is_empty() {Ok(())} else {self.transport.free_group(&allocations)};
        for (((_,key,_),h),outcome) in rows.iter().zip(&handles).zip(outcomes) {
            let mut page=h.lock();
            match outcome {
                StageWithdrawal::Promoted=>{let entry=page.replicas.get_mut(key).unwrap();entry.set_publication_owner(None);entry.mark_ready();},
                StageWithdrawal::Withdrawn if freed.is_ok()=>{Self::release_source(&mut page,key);page.replicas.remove(key);},
                StageWithdrawal::Withdrawn=>{
                    let entry=page.replicas.get_mut(key).unwrap();entry.set_phase(ReplicaPhase::Quarantined);
                    if matches!(&freed,Err(DataFlowError::Quarantined(_))) {
                        if let Some(owner)=&entry.publication_owner {owner.physical_unknown.store(true,std::sync::atomic::Ordering::Release);}
                    }
                }}
        }
        freed
    }
    /// The only caller holds every producer's completed write pin. Ownership
    /// must move before any metadata can become visible, including lost replies.
    pub(crate) async fn adopt_completed(&self, rows:&[(PageIdentity,ReplicaKey,Allocation)],
        transfer_ownership:impl FnOnce())->Result<Vec<ReplicaLease>> {
        self.adopt_inner(rows,None,false,true,None,||Ok(()),|_|transfer_ownership(),None).await
    }
    pub(crate) async fn adopt_completed_local(&self, rows:&[(PageIdentity,ReplicaKey,Allocation)],
        transfer_ownership:impl FnOnce(&[usize]))->Result<Vec<ReplicaLease>> {
        self.adopt_inner(rows,None,true,false,None,||Ok(()),transfer_ownership,None).await
    }
    pub(crate) async fn adopt_completed_with_local_pages_gated_with_diagnostics(&self, rows:&[(PageIdentity,ReplicaKey,Allocation)],
        local_only_pages:&std::collections::HashSet<u64>,
        gate:impl FnOnce()->Result<()>,transfer_ownership:impl FnOnce(&[usize]),diagnostic:Option<crate::diagnostics::Identity>)->Result<Vec<ReplicaLease>> {
        let skip = if local_only_pages.is_empty() { None } else { Some(local_only_pages) };
        self.adopt_inner(rows,None,true,true,skip,gate,transfer_ownership,diagnostic).await
    }
    /// Adopt completed fine pages under logical macro-page publication semantics:
    /// - Every fine page is installed locally into `PageDirectory` (`L1Block(P)`),
    ///   preserving fine-grained engine/PD-preload reuse.
    /// - When `macro_pages > 1` (from `self.macro_page_policy()` or explicit override):
    ///   - Sub-macro sequences (`full_sequence_page_ids.len() < macro_pages`) and
    ///     trailing partial-macro tails are kept purely local (`metadata_published = false`,
    ///     ZERO Redis writes).
    ///   - Every complete macro block (`K` fine pages) is mounted in `self.macro_directory`
    ///     with shared-prefix reference counting, and ONLY its boundary page
    ///     (`macro_page_id = block[K - 1]`) is published to Redis `:gb:`/`:gpage:`
    ///     (cutting Redis metadata entries & write OPS by `K`x).
    ///   - In multi-rank DCP/PP domains, `dp_master_publish == false` mounts the
    ///     local stripe's fine pages into `self.macro_directory` without duplicating
    ///     Redis writes, while DP Master (`dp_master_publish == true`) owns the
    ///     single Redis macro announcement.
    pub(crate) async fn adopt_completed_macro_gated_with_diagnostics(
        &self,
        rows: &[(PageIdentity, ReplicaKey, Allocation)],
        full_sequence_page_ids: &[u64],
        local_only_pages: Option<&std::collections::HashSet<u64>>,
        fine_page_tokens: Option<usize>,
        dp_master_publish: bool,
        gate: impl FnOnce() -> Result<()>,
        transfer_ownership: impl FnOnce(&[usize]),
        diagnostic: Option<crate::diagnostics::Identity>,
    ) -> Result<Vec<ReplicaLease>> {
        self.adopt_completed_macro_striped_gated_with_diagnostics(
            rows,
            full_sequence_page_ids,
            local_only_pages,
            fine_page_tokens,
            None,
            dp_master_publish,
            gate,
            transfer_ownership,
            diagnostic,
        )
        .await
    }
    pub(crate) async fn adopt_completed_macro_striped_gated_with_diagnostics(
        &self,
        rows: &[(PageIdentity, ReplicaKey, Allocation)],
        full_sequence_page_ids: &[u64],
        local_only_pages: Option<&std::collections::HashSet<u64>>,
        fine_page_tokens: Option<usize>,
        macro_pages_override: Option<usize>,
        dp_master_publish: bool,
        gate: impl FnOnce() -> Result<()>,
        transfer_ownership: impl FnOnce(&[usize]),
        diagnostic: Option<crate::diagnostics::Identity>,
    ) -> Result<Vec<ReplicaLease>> {
        self.adopt_completed_macro_striped_with_tokens_gated_with_diagnostics(
            rows,
            full_sequence_page_ids,
            local_only_pages,
            fine_page_tokens,
            None,
            macro_pages_override,
            dp_master_publish,
            gate,
            transfer_ownership,
            diagnostic,
        )
        .await
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn adopt_completed_macro_striped_with_tokens_gated_with_diagnostics(
        &self,
        rows: &[(PageIdentity, ReplicaKey, Allocation)],
        full_sequence_page_ids: &[u64],
        local_only_pages: Option<&std::collections::HashSet<u64>>,
        fine_page_tokens: Option<usize>,
        actual_end_tokens: Option<u64>,
        macro_pages_override: Option<usize>,
        dp_master_publish: bool,
        gate: impl FnOnce() -> Result<()>,
        transfer_ownership: impl FnOnce(&[usize]),
        diagnostic: Option<crate::diagnostics::Identity>,
    ) -> Result<Vec<ReplicaLease>> {
        if !full_sequence_page_ids.is_empty() && !rows.is_empty() {
            let sample = &rows[0].0;
            let ns = crate::global_param::replicas::prefix_topology::PrefixNamespace::new(
                sample.parameter.clone(),
                sample.revision.clone(),
                sample.schema.clone(),
            );
            if macro_pages_override.is_some() {
                self.prefix_topology
                    .register_strided_hint_sequence(&ns, full_sequence_page_ids);
            } else {
                self.prefix_topology
                    .register_sequence(&ns, full_sequence_page_ids);
            }
        }
        let policy = self.macro_page_policy();
        let base_macro_pages = policy.effective_pages(fine_page_tokens);
        let incomplete_local_striped = rows.iter().any(|(_, key, _)| {
            let stripe = self.registered_target_page_stripe(key);
            !stripe.is_full() && !self.has_complete_local_stripes_for(key)
        });
        if base_macro_pages <= 1 || incomplete_local_striped {
            return match local_only_pages {
                Some(set) if !set.is_empty() => {
                    self.adopt_completed_with_local_pages_gated_with_diagnostics(
                        rows, set, gate, transfer_ownership, diagnostic,
                    )
                    .await
                }
                _ => {
                    self.adopt_completed_dedup_gated_with_diagnostics(
                        rows, gate, transfer_ownership, diagnostic,
                    )
                    .await
                }
            };
        }
        let block_span = macro_pages_override.unwrap_or(base_macro_pages).max(1);
        // Unified Scheme A: partition the entire sequence into complete macro
        // blocks (`is_complete == true`) AND trailing sub-macro / partial-page
        // tail blocks (`is_complete == false`, zero padding, strictly local).
        let partitioned_blocks: Vec<(u32, u64, &[u64], bool)> = if block_span > 1 {
            macro_page::partition_macro_blocks(full_sequence_page_ids, block_span, local_only_pages)
        } else {
            full_sequence_page_ids
                .iter()
                .enumerate()
                .map(|(m, &id)| {
                    let is_partial = local_only_pages.is_some_and(|set| set.contains(&id));
                    (m as u32, id, &full_sequence_page_ids[m..=m], !is_partial)
                })
                .collect()
        };
        let complete_count = partitioned_blocks.iter().filter(|b| b.3).count();
        let mut boundary_ids: std::collections::HashSet<u64> =
            std::collections::HashSet::with_capacity(complete_count);
        let mut immediate_boundary_ids: std::collections::HashSet<u64> =
            std::collections::HashSet::with_capacity(complete_count);
        if dp_master_publish {
            let row_page_ids: std::collections::HashSet<u64> =
                rows.iter().map(|(page, _, _)| page.page_id).collect();
            let sample_macro_row = rows.iter().find(|(page, _, _)| {
                let rmp = if fine_page_tokens.is_some() {
                    if self.registered_component_page_tokens(page) == Some(0) { 1 } else { base_macro_pages }
                } else {
                    self.effective_macro_pages_for(page)
                };
                rmp > 1
            });
            for &(_, macro_id, block_ids, is_complete) in &partitioned_blocks {
                if is_complete && !local_only_pages.is_some_and(|set| set.contains(&macro_id)) {
                    boundary_ids.insert(macro_id);
                    // Only publish a macro boundary inside `adopt_inner` when all
                    // constituent fine pages are already in `rows` or locally Ready
                    // on this MM; out-of-order concurrent chunks defer publication
                    // until `mounted_fines.len() == expected_fines` below.
                    let all_ready = block_ids.iter().all(|&fid| {
                        if row_page_ids.contains(&fid) {
                            return true;
                        }
                        let Some((sample_page, sample_key, _)) = sample_macro_row else {
                            return false;
                        };
                        let probe = PageIdentity {
                            parameter: sample_page.parameter.clone(),
                            revision: sample_page.revision.clone(),
                            schema: sample_page.schema.clone(),
                            component: sample_page.component.clone(),
                            page_id: fid,
                        };
                        self.has_ready_replica(&probe, sample_key)
                    });
                    if all_ready {
                        immediate_boundary_ids.insert(macro_id);
                    }
                }
            }
        }
        let mut effective_local_only: std::collections::HashSet<u64> =
            std::collections::HashSet::with_capacity(rows.len());
        for (page, _, _) in rows {
            if let Some(ps) = fine_page_tokens.filter(|&ps| ps > 0) {
                if self.registered_component_page_tokens(page).is_none() {
                    self.register_component_page_tokens(page, ps);
                }
            }
            let row_macro_pages = if fine_page_tokens.is_some() {
                if self.registered_component_page_tokens(page) == Some(0) { 1 } else { base_macro_pages }
            } else {
                self.effective_macro_pages_for(page)
            };
            if row_macro_pages > 1 {
                if !immediate_boundary_ids.contains(&page.page_id) {
                    effective_local_only.insert(page.page_id);
                }
            } else if local_only_pages.is_some_and(|set| set.contains(&page.page_id)) {
                effective_local_only.insert(page.page_id);
            }
        }
        let should_publish_now = rows
            .iter()
            .any(|(page, _, _)| !effective_local_only.contains(&page.page_id));
        let leases = self
            .adopt_inner(
                rows,
                None,
                true,
                should_publish_now,
                Some(&effective_local_only),
                gate,
                transfer_ownership,
                diagnostic,
            )
            .await?;
        if !partitioned_blocks.is_empty() && !rows.is_empty() {
            let mut anchor_by_group: HashMap<Location, (Arc<str>, ReplicaKey)> = HashMap::new();
            let mut components_by_group: HashMap<Location, Vec<(Arc<str>, ReplicaKey)>> = HashMap::new();
            for (page, key, _) in rows {
                let row_macro_pages = if fine_page_tokens.is_some() {
                    if self.registered_component_page_tokens(page) == Some(0) { 1 } else { base_macro_pages }
                } else {
                    self.effective_macro_pages_for(page)
                };
                if row_macro_pages <= 1 {
                    continue;
                }
                let members = self.transport.aligned_group_locations(&key.location).unwrap_or_default();
                let anchor_loc = members.iter().min().cloned().unwrap_or_else(|| key.location.clone());
                if key.location == anchor_loc {
                    anchor_by_group.insert(anchor_loc.clone(), (page.component.clone(), key.clone()));
                } else {
                    anchor_by_group
                        .entry(anchor_loc.clone())
                        .or_insert_with(|| (page.component.clone(), key.clone()));
                }
                let list = components_by_group.entry(anchor_loc).or_default();
                if !list.iter().any(|(comp, rk)| comp == &page.component && rk == key) {
                    list.push((page.component.clone(), key.clone()));
                }
            }
            let sample = &rows[0].0;
            let sample_ns = macro_page::MacroNamespace::from_page(sample);
            let row_key_pages: std::collections::HashSet<(ReplicaKey, u64)> =
                rows.iter().map(|(p, rk, _)| (rk.clone(), p.page_id)).collect();
            let mut deferred_boundary_publish: Vec<(PageIdentity, ReplicaKey, Allocation)> = Vec::new();
            let resolved_page_tokens = fine_page_tokens
                .filter(|&ps| ps > 0)
                .or_else(|| self.registered_component_page_tokens(sample).filter(|&ps| ps > 0));
            let block_valid_tokens = |macro_index: u32, block_ids: &[u64], is_complete: bool| -> u32 {
                let Some(ps) = resolved_page_tokens else {
                    return 0;
                };
                let max_tokens = (block_ids.len() as u64).saturating_mul(ps as u64);
                if is_complete {
                    return max_tokens.min(u32::MAX as u64) as u32;
                }
                if let Some(end_tokens) = actual_end_tokens {
                    let block_start = (macro_index as u64)
                        .saturating_mul(block_span as u64)
                        .saturating_mul(ps as u64);
                    let valid = end_tokens.saturating_sub(block_start).min(max_tokens);
                    if valid > 0 {
                        return valid.min(u32::MAX as u64) as u32;
                    }
                }
                max_tokens.min(u32::MAX as u64) as u32
            };
            if macro_pages_override.is_none() {
                for &(macro_index, macro_page_id, block_ids, is_complete) in &partitioned_blocks {
                    if is_complete {
                        self.macro_directory.register_full_block_template(
                            &sample_ns,
                            macro_page_id,
                            block_ids.to_vec(),
                            macro_index,
                        );
                    } else {
                        let valid_tokens = block_valid_tokens(macro_index, block_ids, false);
                        self.macro_directory.register_incomplete_block_template(
                            &sample_ns,
                            macro_page_id,
                            block_ids.to_vec(),
                            macro_index,
                            valid_tokens,
                        );
                    }
                }
            }
            for (anchor_loc, (anchor_comp, anchor_key)) in anchor_by_group {
                let scope = macro_page::MacroScope {
                    parameter: sample.parameter.clone(),
                    revision: sample.revision.clone(),
                    schema: sample.schema.clone(),
                    anchor_location: anchor_loc.clone(),
                };
                let anchor_stripe = self.registered_target_page_stripe(&anchor_key);
                for &(macro_index, macro_page_id, block_ids, is_complete) in &partitioned_blocks {
                    let boundary_in_rows = row_key_pages.contains(&(anchor_key.clone(), macro_page_id));
                    if !boundary_in_rows
                        && self.macro_directory.get_block(&scope, macro_page_id).is_some()
                    {
                        continue;
                    }
                    let expected_fines = if macro_pages_override.is_some() || anchor_stripe.is_full() {
                        block_ids.len()
                    } else {
                        let stride = anchor_stripe.stride as usize;
                        let first = anchor_stripe.first as usize;
                        block_ids
                            .iter()
                            .enumerate()
                            .filter(|(idx, _)| idx % stride == first)
                            .count()
                    };
                    let mut mounted_fines: Vec<u64> = Vec::with_capacity(block_ids.len());
                    for &fid in block_ids {
                        if row_key_pages.contains(&(anchor_key.clone(), fid)) {
                            mounted_fines.push(fid);
                        } else {
                            let probe = PageIdentity {
                                parameter: sample.parameter.clone(),
                                revision: sample.revision.clone(),
                                schema: sample.schema.clone(),
                                component: anchor_comp.clone(),
                                page_id: fid,
                            };
                            if self.has_ready_replica(&probe, &anchor_key) {
                                mounted_fines.push(fid);
                            }
                        }
                    }
                    if expected_fines > 0 && mounted_fines.len() == expected_fines {
                        let owns_boundary = boundary_in_rows
                            || mounted_fines.contains(&macro_page_id);
                        let want_publish = is_complete
                            && boundary_ids.contains(&macro_page_id)
                            && owns_boundary
                            && self.is_target_publish_owner(&anchor_key);
                        let register_boundary =
                            is_complete && (macro_pages_override.is_none() || dp_master_publish);
                        // Out-of-order chunk completion or deferred publication: if
                        // the boundary page was adopted locally before all constituent
                        // fine pages became Ready, publish its complete aligned group
                        // atomically now before recording `published = true`.
                        let boundary_page = PageIdentity {
                            parameter: sample.parameter.clone(),
                            revision: sample.revision.clone(),
                            schema: sample.schema.clone(),
                            component: anchor_comp.clone(),
                            page_id: macro_page_id,
                        };
                        let mut is_published = is_complete && self
                            .page(&boundary_page, false)
                            .ok()
                            .is_some_and(|cell| {
                                cell.lock()
                                    .replicas
                                    .get(&anchor_key)
                                    .is_some_and(|entry| entry.metadata_published)
                            });
                        if want_publish && !is_published {
                            if let Some(comps) = components_by_group.get(&anchor_loc) {
                                let expected_members = self
                                    .transport
                                    .aligned_group_locations(&anchor_key.location)
                                    .map(|m| m.len())
                                    .unwrap_or(0);
                                let mut group_rows = Vec::with_capacity(comps.len());
                                for (comp, rk) in comps {
                                    let probe = PageIdentity {
                                        parameter: sample.parameter.clone(),
                                        revision: sample.revision.clone(),
                                        schema: sample.schema.clone(),
                                        component: comp.clone(),
                                        page_id: macro_page_id,
                                    };
                                    if let Ok(cell) = self.page(&probe, false) {
                                        let guard = cell.lock();
                                        if let Some(entry) = guard.replicas.get(rk) {
                                            if entry.phase() == ReplicaPhase::Ready
                                                && !entry.metadata_published
                                            {
                                                if let Some(alloc) = entry.allocation.clone() {
                                                    group_rows.push((probe, rk.clone(), (*alloc).clone()));
                                                }
                                            }
                                        }
                                    }
                                }
                                if !group_rows.is_empty()
                                    && (expected_members <= 1 || group_rows.len() == expected_members)
                                {
                                    deferred_boundary_publish.extend(group_rows);
                                    is_published = true;
                                }
                            }
                        }
                        let valid_tokens = block_valid_tokens(macro_index, block_ids, is_complete);
                        let mounted = self.macro_directory.mount_block_with_options(
                            scope.clone(),
                            macro_page_id,
                            mounted_fines.clone(),
                            anchor_comp.clone(),
                            anchor_key.clone(),
                            macro_index,
                            is_published,
                            register_boundary,
                            is_complete,
                            valid_tokens,
                        );
                        self.mark_macro_block_slots_dirty(
                            &scope,
                            &anchor_comp,
                            &anchor_key,
                            &mounted_fines,
                        );
                        if mounted.is_ok() && is_complete {
                            if let Some(entry) = self.macro_directory.get_block(&scope, macro_page_id) {
                                self.mark_checkpoint_slots_dirty(&entry.attached_checkpoints, false);
                            }
                        }
                    }
                }
            }
            if !deferred_boundary_publish.is_empty() {
                if let Some(metadata) = &self.metadata {
                    let all_indices: Vec<usize> = (0..deferred_boundary_publish.len()).collect();
                    let views = publication_views(&deferred_boundary_publish, &all_indices);
                    if metadata
                        .publish_views(&views)
                        .await
                        .is_ok_and(|res| res.len() == views.len() && res.iter().all(Result::is_ok))
                    {
                        for (probe, rk, _) in &deferred_boundary_publish {
                            if let Ok(cell) = self.page(probe, false) {
                                let mut guard = cell.lock();
                                if let Some(entry) = guard.replicas.get_mut(rk) {
                                    entry.metadata_published = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(leases)
    }
    pub(crate) async fn adopt_completed_dedup(&self,rows:&[(PageIdentity,ReplicaKey,Allocation)],transfer_ownership:impl FnOnce(&[usize]))->Result<Vec<ReplicaLease>> {
        self.adopt_completed_dedup_gated(rows,||Ok(()),transfer_ownership).await
    }
    pub(crate) async fn adopt_staged_dedup(&self,rows:&[(PageIdentity,ReplicaKey,Allocation)],nonce:&str,scope:std::sync::Weak<crate::lifecycle::RequestScope>,transfer_ownership:impl FnOnce(&[usize]))->Result<Vec<ReplicaLease>> {
        self.adopt_staged_dedup_gated(rows,nonce,scope,||Ok(()),transfer_ownership).await
    }
    pub(crate) async fn adopt_completed_dedup_gated(&self,rows:&[(PageIdentity,ReplicaKey,Allocation)],
        gate:impl FnOnce()->Result<()>,transfer_ownership:impl FnOnce(&[usize]))->Result<Vec<ReplicaLease>> {
        self.adopt_completed_dedup_gated_with_diagnostics(rows,gate,transfer_ownership,None).await
    }
    pub(crate) async fn adopt_completed_dedup_gated_with_diagnostics(&self,rows:&[(PageIdentity,ReplicaKey,Allocation)],
        gate:impl FnOnce()->Result<()>,transfer_ownership:impl FnOnce(&[usize]),diagnostic:Option<crate::diagnostics::Identity>)->Result<Vec<ReplicaLease>> {
        self.adopt_inner(rows,None,true,true,None,gate,transfer_ownership,diagnostic).await
    }
    pub(crate) async fn adopt_staged_dedup_gated(&self,rows:&[(PageIdentity,ReplicaKey,Allocation)],nonce:&str,
        scope:std::sync::Weak<crate::lifecycle::RequestScope>,gate:impl FnOnce()->Result<()>,
        transfer_ownership:impl FnOnce(&[usize]))->Result<Vec<ReplicaLease>> {
        self.adopt_staged_dedup_gated_with_diagnostics(rows,nonce,scope,gate,transfer_ownership,None).await
    }
    pub(crate) async fn adopt_staged_dedup_gated_with_diagnostics(&self,rows:&[(PageIdentity,ReplicaKey,Allocation)],nonce:&str,
        scope:std::sync::Weak<crate::lifecycle::RequestScope>,gate:impl FnOnce()->Result<()>,
        transfer_ownership:impl FnOnce(&[usize]),diagnostic:Option<crate::diagnostics::Identity>)->Result<Vec<ReplicaLease>> {
        if nonce.len()!=32 || !nonce.bytes().all(|b|b.is_ascii_hexdigit()) {return Err(DataFlowError::Invalid("staging nonce".into()));}
        // The producer has already completed every physical write. With
        // source-local ownership, immutable cache publication is independent
        // of a later sequence-head CAS; a failed CAS leaves reusable content.
        let stage=if self.independent_publication() {None}
            else {Some(PublicationOwner::staged(nonce.into(),scope))};
        self.adopt_inner(rows,stage,true,true,None,gate,transfer_ownership,diagnostic).await
    }
    async fn adopt_inner(&self,rows:&[(PageIdentity,ReplicaKey,Allocation)],stage:Option<Arc<PublicationOwner>>,
        reuse_ready:bool,publish_metadata:bool,local_only_pages:Option<&std::collections::HashSet<u64>>,gate:impl FnOnce()->Result<()>,transfer_ownership:impl FnOnce(&[usize]),diagnostic:Option<crate::diagnostics::Identity>)->Result<Vec<ReplicaLease>> {
        let trace_stage = std::env::var_os("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS").as_deref()==Some(std::ffi::OsStr::new("1"));
        let started = std::time::Instant::now();
        if rows.is_empty() || rows.len()>65536 {return Err(DataFlowError::Invalid("immutable adoption batch".into()));}
        let mut seen_by_key:ahash::AHashMap<(&ReplicaKey,&str,&str,&str,&str),ahash::AHashSet<u64>>=ahash::AHashMap::new();
        let mut physical_by_loc:ahash::AHashMap<&Location,ahash::AHashSet<(u32,u64)>>=ahash::AHashMap::new();
        let mut locations=std::collections::HashSet::with_hasher(ahash::RandomState::new());
        let mut validated_keys:ahash::AHashSet<&ReplicaKey>=ahash::AHashSet::new();
        for (identity,key,allocation) in rows {
            identity.validate()?;
            if validated_keys.insert(key) {
                key.validate()?;
            }
            allocation.slot_key()?;
            if key.location!=allocation.location
                || !seen_by_key.entry((key,identity.parameter.as_ref(),identity.revision.as_ref(),identity.schema.as_ref(),identity.component.as_ref())).or_default().insert(identity.page_id)
                || !physical_by_loc.entry(&allocation.location).or_default().insert((allocation.slot,allocation.generation)) {
                return Err(DataFlowError::Invalid("immutable adoption identity".into()));
            }
            locations.insert(&key.location);
        }
        // Query original immutable pool geometry once per distinct location.
        // Standalone pools have no cross-component slot contract to compare.
        let mut alignments:ahash::AHashMap<Location,Option<Location>>=ahash::AHashMap::with_capacity(locations.len());
        let mut groups=Vec::new();
        for location in locations {
            if alignments.contains_key(location) {continue;}
            let members=self.transport.aligned_group_locations(location)?;
            let anchor=members.iter().min().cloned();
            alignments.insert(location.clone(),anchor.clone());
            for member in &members {alignments.insert(member.clone(),anchor.clone());}
            if !members.is_empty() {groups.push(members);}
        }
        // A signature's keys already are the exact slot set. Keep one bounded
        // representation for aligned locations instead of both a set and map
        // for every standalone page. Physical uniqueness above stays universal.
        let single_uniform_aligned = groups.len() == 1
            && rows.len() % groups[0].len() == 0
            && {
                let members = &groups[0];
                let pages_per_member = rows.len() / members.len();
                let mut seen_members: ahash::AHashSet<&Location> = ahash::AHashSet::with_capacity(members.len());
                let first_slice = &rows[..pages_per_member];
                let all_match = seen_members.insert(&first_slice[0].1.location)
                    && alignments.get(&first_slice[0].1.location).is_some_and(Option::is_some)
                    && first_slice.iter().all(|(_, k, _)| k.location == first_slice[0].1.location)
                    && rows.chunks_exact(pages_per_member).skip(1).all(|chunk| {
                        let loc = &chunk[0].1.location;
                        alignments.get(loc).is_some_and(Option::is_some)
                            && seen_members.insert(loc)
                            && chunk.iter().zip(first_slice).all(|((id, k, alloc), (fid, _, falloc))| {
                                k.location == *loc
                                    && alloc.slot == falloc.slot
                                    && id.page_id == fid.page_id
                                    && id.parameter == fid.parameter
                                    && id.revision == fid.revision
                                    && id.schema == fid.schema
                            })
                    });
                all_match && seen_members.len() == members.len()
            };
        if !single_uniform_aligned {
            let mut signatures:ahash::AHashMap<&Location,ahash::AHashMap<u32,(&Arc<str>,&Arc<str>,&Arc<str>,u64)>>=ahash::AHashMap::with_capacity(groups.iter().map(Vec::len).sum());
            for (identity,key,allocation) in rows {
                if alignments[&key.location].is_some() {
                    signatures.entry(&key.location).or_default().insert(allocation.slot,
                        (&identity.parameter,&identity.revision,&identity.schema,identity.page_id));
                }
            }
            for members in groups {
                let expected=signatures.get(&members[0]).ok_or_else(||DataFlowError::Invalid("aligned adoption must include every component of each slot".into()))?;
                for member in &members {
                    let actual=signatures.get(member).ok_or_else(||DataFlowError::Invalid("aligned adoption must include every component of each slot".into()))?;
                    if actual.len()!=expected.len() || !actual.keys().all(|k|expected.contains_key(k)) {return Err(DataFlowError::Invalid("aligned adoption must include every component of each slot".into()));}
                    if actual!=expected {return Err(DataFlowError::Invalid("aligned slot identifies different logical component pages".into()));}
                }
            }
        }
        let validated=std::time::Instant::now();
        let mut wake=CanonicalWake {pages:Vec::new(),events:self.capacity_events()};
        let mut installing=Installing {items:Vec::new(),rows,indices:Vec::new(),independent:stage.is_none(),transferred:false,unpublished:false,complete:false};
        let mut leases:Vec<Option<ReplicaLease>>=(0..rows.len()).map(|_|None).collect();
        let indexes = self.index_pools_batch(rows, alignments.len());
        // Reuse the existing canonical shard batch API. Handles are the
        // original PageCells and carry the same directory ABA protection.
        let handles=self.create_pages(rows.iter().map(|(identity,_,_)|identity))?;
        let located=std::time::Instant::now();
        let claim_now = std::time::Instant::now();
        // Batch `PoolInventory` updates per distinct pool so multi-component
        // adoption (27-84+ components × 40-50 pages = 1,000-4,300 rows) takes
        // one mutex lock per pool instead of thousands of per-row acquisitions.
        let mut pending_inventory_inserts: ahash::AHashMap<usize, (PhysicalSlotIndex, Vec<PendingSlotIndexInsert>)> =
            ahash::AHashMap::with_capacity(indexes.len());
        for (index,((_,key,allocation),handle)) in rows.iter().zip(handles).enumerate() {
            let mut page=handle.lock();
            if let Some(existing)=page.replicas.get_mut(key) {
                if reuse_ready && existing.phase()==ReplicaPhase::Ready && existing.publication_owner.is_none() {
                    let canonical=existing.allocation.as_ref().ok_or_else(||DataFlowError::Stale("Ready allocation missing".into()))?;
                    if canonical.bytes!=allocation.bytes {return Err(DataFlowError::Invalid("canonical produced page extent differs".into()));}
                    existing.references().acquire()?;
                    leases[index]=Some(ReplicaLease {page:handle.clone(),key:existing._scan_membership.key.clone(),allocation:canonical.clone(),heat:existing._scan_membership.heat.clone(),session:std::sync::OnceLock::new(),column_gate:None,transport:self.transport.clone()});
                    continue;
                }
                return Err(DataFlowError::Busy("immutable replica already exists or is not reusable".into()));
            }
            let (pool,shared_key)=&indexes[key];
            allocation.content().set_publication_owned(stage.is_some());
            let row_local_only = local_only_pages.is_some_and(|set| set.contains(&rows[index].0.page_id));
            let will_publish_metadata = publish_metadata && !row_local_only && self.metadata.is_some();
            let membership = pool.membership(shared_key.clone(), &handle);
            let inv_ptr = Arc::as_ptr(&membership.inventory) as usize;
            let inv_arc = membership.inventory.clone();
            let batched_insert = membership.prepare_batched_insert(allocation.slot);
            page.replicas.insert(shared_key.clone(),Entry {_scan_membership:membership,publication_owner:stage.clone(),touched:claim_now,allocation:Some(Arc::new(allocation.clone())),column_view:None,pending_failed:false,metadata_published:will_publish_metadata,sessions:None,source:None});
            // Defer `PoolInventory` update until after the claim loop so each
            // pool's inventory mutex is locked once instead of per row without
            // ever acquiring a PageCell lock inside PoolInventory's mutex.
            page.changed = false;
            drop(page);wake.pages.push(handle.clone());installing.items.push((handle,shared_key.clone()));installing.indices.push(index);
            pending_inventory_inserts
                .entry(inv_ptr)
                .or_insert_with(|| (inv_arc, Vec::new()))
                .1
                .push(batched_insert);
        }
        let mut claim_changes = reclaim::ChangeBatch::default();
        for (_, (inventory, items)) in pending_inventory_inserts {
            let mut inv_guard = inventory.lock();
            for item in items {
                inv_guard.insert_batched(item, &mut claim_changes);
            }
        }
        drop(claim_changes);
        let claimed=std::time::Instant::now();
        // Reusing only part of an aligned physical slot would leave the other
        // private components unfreeable. Every component must make the same
        // canonical decision and identify the same previously Ready slot.
        let mut decisions:ahash::AHashMap<(&Location,u32),(bool,u32)>=ahash::AHashMap::new();
        for (index,(_,key,allocation)) in rows.iter().enumerate() {
            if let Some(anchor)=alignments[&key.location].as_ref() {
                let decision=leases[index].as_ref().map_or((false,allocation.slot),|lease|(true,lease.allocation().slot));
                if decisions.insert((anchor,allocation.slot),decision).is_some_and(|previous|previous!=decision) {
                    return Err(DataFlowError::Busy("aligned canonical adoption requires complete matching component group".into()));
                }
            }
        }
        // All contention is resolved before entering MetadataPending. Failure
        // here rolls back only our claims; private ownership and native pins
        // remain with the original producer for cancellation or retry.
        gate()?;
        if let Some(stage)=&stage {*stage.rows.lock()=installing.indices.iter().map(|i|rows[*i].clone()).collect();}
        transfer_ownership(&installing.indices);installing.transferred=true;
        let metadata_begin = std::time::Instant::now();
        let diagnostic=diagnostic.unwrap_or_default();
        let metadata_timer=crate::diagnostics::Timer::wall(diagnostic.request,diagnostic.operation,"mm.adoption.metadata");
        if publish_metadata {
        if let Some(metadata)=&self.metadata {
            // Each resource is a staging transaction, NOT a joint session CAS.
            // Multiple ranks of one logical page share a transaction; original
            // descriptor identity, stage owner and physical fences stay intact.
            let metadata_indices: Vec<usize> = installing
                .indices
                .iter()
                .copied()
                .filter(|&i| {
                    local_only_pages.is_none_or(|set| !set.contains(&rows[i].0.page_id))
                        && self.is_target_publish_owner(&rows[i].1)
                })
                .collect();
            let requests=publication_views(rows,&metadata_indices);
            let mut published_batches:Vec<usize>=Vec::new();
            for (wave_index, wave) in requests.chunks(256).enumerate() {
                let wave_base=wave_index*256;
                let publish_timer=crate::diagnostics::Timer::wall(diagnostic.request,diagnostic.operation,"mm.adoption.publish_views");
                let result=match stage.as_ref() {Some(stage)=>metadata.publish_staged_views(wave,stage.nonce().expect("staged adoption nonce")).await,None=>metadata.publish_views(wave).await};
                publish_timer.finish(result.as_ref().is_ok_and(|results|results.len()==wave.len() && results.iter().all(Result::is_ok)));
                let oom_error:Option<DataFlowError>=match result {
                    Ok(results) if results.len()==wave.len() => {
                        if results.iter().all(Result::is_ok) {
                            published_batches.extend(wave_base..wave_base+wave.len());
                            None
                        } else if results.iter().all(|r|r.is_ok() || r.as_ref().is_err_and(is_definite_pre_execution_oom)) {
                            let mut first=None;
                            for (offset, outcome) in results.into_iter().enumerate() {
                                match outcome {
                                    Ok(())=>published_batches.push(wave_base+offset),
                                    Err(err)=>{if first.is_none() {first=Some(err);}}}
                            }
                            first
                        } else {
                            let error=results.into_iter().find_map(Result::err).unwrap();
                            return Err(DataFlowError::Quarantined(format!("immutable staging publication unconfirmed: {error}")));
                        }
                    }
                    Ok(results) => {
                        return Err(DataFlowError::Quarantined(format!("immutable staging publication unconfirmed: {} replies for {} requests",results.len(),wave.len())));
                    }
                    Err(error) if is_definite_pre_execution_oom(&error) => Some(error),
                    Err(error) => {
                        return Err(DataFlowError::Quarantined(format!("immutable staging publication unconfirmed: {error}")));
                    }
                };
                if let Some(oom) = oom_error {
                    let mut rollback_ok = true;
                    if !published_batches.is_empty() {
                        for &batch_idx in &published_batches {
                            let batch = &requests[batch_idx];
                            let owned: Vec<_> = batch.pages.iter().map(|r| (*r).clone()).collect();
                            let withdrew = match stage.as_ref() {
                                Some(stage) => metadata
                                    .withdraw_staged_batch(&owned, stage.nonce().expect("staged adoption nonce"))
                                    .await
                                    .is_ok_and(|out| out.len() == owned.len() && out.iter().all(|w| matches!(w, crate::global_param::metadata::StageWithdrawal::Withdrawn))),
                                None => metadata.withdraw_batch(&owned).await.is_ok()};
                            if !withdrew {
                                rollback_ok = false;
                                break;
                            }
                        }
                    }
                    if !rollback_ok {
                        return Err(DataFlowError::Quarantined(format!("immutable staging publication OOM rollback unconfirmed: {oom}")));
                    }
                    if let Some(stage) = &stage {
                        stage.rows.lock().clear();
                    }
                    let allocations: Vec<_> = installing.indices.iter().map(|&i| rows[i].2.clone()).collect();
                    if !allocations.is_empty() && self.transport.free_group(&allocations).is_ok() {
                        for (handle, key) in installing.items.drain(..) {
                            handle.lock().replicas.remove(&key);
                        }
                        installing.complete = true;
                    } else {
                        installing.unpublished = true;
                    }
                    return Err(DataFlowError::Exhausted(format!("metadata storage full: {oom}")));
                }
            }
        }
        }
        let metadata_end = std::time::Instant::now();
        metadata_timer.finish(true);
        // Install Ready under the complete set of distinct page locks. No
        // reader can observe an early rank while another remains Writing.
        // Metadata IO above is deliberately outside this bounded critical section.
        let mut order:Vec<_>=(0..installing.items.len()).collect();
        let identity=|index:usize|Arc::as_ptr(&installing.items[index].0) as usize;
        order.sort_unstable_by_key(|index|identity(*index));
        // Allocate storage before acquiring the first page lock. Keep exactly
        // the old address lock order and whole-batch Ready visibility, without
        // constructing a tree of lock guards while earlier pages remain locked.
        let mut routes=vec![0;order.len()];
        for (route,group) in order.chunk_by(|a,b|identity(*a)==identity(*b)).enumerate() {
            for position in group {routes[*position]=route;}
        }
        let mut guards=Vec::with_capacity(order.len());
        for group in order.chunk_by(|a,b|identity(*a)==identity(*b)) {
            guards.push(installing.items[group[0]].0.lock());
        }
        // Lock order is independent of publication/LRU order. Preserve the
        // original row order when updating timestamps and acquiring readers.
        let ready_now = std::time::Instant::now();
        for (position,((handle,key),index)) in installing.items.iter().zip(&installing.indices).enumerate() {
            let page=&mut guards[routes[position]];
            let entry=page.replicas.get_mut(key).unwrap();
            entry.mark_ready();entry.references().acquire()?;entry.touched=ready_now;
            leases[*index]=Some(ReplicaLease {page:handle.clone(),key:key.clone(),allocation:entry.allocation.clone().unwrap(),heat:entry._scan_membership.heat.clone(),session:std::sync::OnceLock::new(),column_gate:None,transport:self.transport.clone()});
        }
        release_pages(guards);
        installing.complete=true;
        if !installing.indices.is_empty() {
            let mut single_fast: Option<(&str, &str, &str, &Location, crate::global_param::replicas::prefix_topology::PrefixNamespace, Vec<u64>)> = None;
            let mut grouped: ahash::AHashMap<(&str, &str, &str, &Location), (crate::global_param::replicas::prefix_topology::PrefixNamespace, Vec<u64>)> =
                ahash::AHashMap::new();
            for &index in &installing.indices {
                let (page, key, _) = &rows[index];
                let anchor = alignments
                    .get(&key.location)
                    .and_then(Option::as_ref)
                    .unwrap_or(&key.location);
                if let Some((param, rev, schema, fast_anchor, _, ref mut ids)) = single_fast {
                    if param == page.parameter.as_ref()
                        && rev == page.revision.as_ref()
                        && schema == page.schema.as_ref()
                        && fast_anchor == anchor
                    {
                        ids.push(page.page_id);
                        continue;
                    }
                } else if grouped.is_empty() {
                    let ns = crate::global_param::replicas::prefix_topology::PrefixNamespace::new(
                        page.parameter.clone(),
                        page.revision.clone(),
                        page.schema.clone(),
                    );
                    let mut ids = Vec::with_capacity(installing.indices.len().min(256));
                    ids.push(page.page_id);
                    single_fast = Some((
                        page.parameter.as_ref(),
                        page.revision.as_ref(),
                        page.schema.as_ref(),
                        anchor,
                        ns,
                        ids,
                    ));
                    continue;
                }
                if let Some((param, rev, schema, fast_anchor, fast_ns, fast_ids)) = single_fast.take() {
                    grouped.insert((param, rev, schema, fast_anchor), (fast_ns, fast_ids));
                }
                grouped
                    .entry((page.parameter.as_ref(), page.revision.as_ref(), page.schema.as_ref(), anchor))
                    .or_insert_with(|| {
                        (
                            crate::global_param::replicas::prefix_topology::PrefixNamespace::new(
                                page.parameter.clone(),
                                page.revision.clone(),
                                page.schema.clone(),
                            ),
                            Vec::new(),
                        )
                    })
                    .1
                    .push(page.page_id);
            }
            if let Some((_, _, _, anchor, ns, mut page_ids)) = single_fast {
                page_ids.sort_unstable();
                page_ids.dedup();
                self.prefix_topology.mark_resident_batch(&ns, &page_ids, anchor);
            } else {
                for ((_, _, _, anchor), (ns, mut page_ids)) in grouped {
                    page_ids.sort_unstable();
                    page_ids.dedup();
                    self.prefix_topology.mark_resident_batch(&ns, &page_ids, anchor);
                }
            }
        }
        if self.external_kv().is_some() {
            let newly_published: Vec<&(PageIdentity, ReplicaKey, Allocation)> = installing
                .indices
                .iter()
                .map(|&index| &rows[index])
                .filter(|row| local_only_pages.is_none_or(|set| !set.contains(&row.0.page_id)))
                .collect();
            if !newly_published.is_empty() {
                self.enqueue_external_kv_batch_on_publish(&newly_published);
            }
        }
        if trace_stage {
            eprintln!("[ttft.v2.producer.adopt] rows={} new={} local_before_ms={:.3} metadata_ms={:.3} local_after_ms={:.3} validation_ms={:.3} location_ms={:.3} claim_ms={:.3} ownership_ms={:.3}",
                rows.len(),installing.indices.len(),metadata_begin.duration_since(started).as_secs_f64()*1000.0,
                metadata_end.duration_since(metadata_begin).as_secs_f64()*1000.0,
                std::time::Instant::now().duration_since(metadata_end).as_secs_f64()*1000.0,
                validated.duration_since(started).as_secs_f64()*1000.0,
                located.duration_since(validated).as_secs_f64()*1000.0,
                claimed.duration_since(located).as_secs_f64()*1000.0,
                metadata_begin.duration_since(claimed).as_secs_f64()*1000.0);
        }
        Ok(leases.into_iter().map(|lease|lease.expect("every adopted or reused row has one lease")).collect())
    }
}

#[cfg(test)]mod tests {
    use super::*;
    use crate::{global_param::local_transport::LocalTransport,memory::StorageMedium};
    #[test]
    fn publication_batches_bound_keys_and_keep_resource_identity() {
        let backend=LocalTransport::default();
        let key=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"batch".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        backend.register_location(key.location.clone(),264,8).unwrap();
        let allocations=backend.allocate_replicas(&key.location,8,262).unwrap();
        let mut rows=(0..260).map(|i|(PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"k".into(),page_id:i},
            key.clone(),allocations[i as usize].clone())).collect::<Vec<_>>();
        rows.push((rows[259].0.clone(),ReplicaKey {layout:"other-rank".into(),..key.clone()},allocations[260].clone()));
        rows.push((PageIdentity {schema:"other".into(),page_id:260,..rows[0].0.clone()},key,allocations[261].clone()));
        let batches=publication_batches(&rows,&(0..rows.len()).collect::<Vec<_>>());
        assert_eq!(batches.iter().map(|batch|batch.pages.len()).collect::<Vec<_>>(),vec![128,128,5,1]);
        let indices=[259,4,260,261];
        let views=publication_views(&rows,&indices);
        for (row,index) in views.iter().flat_map(|view|&view.pages).zip(indices) {
            assert!(std::ptr::eq(*row,&rows[index]),"the view borrows the completed original row");
        }
        assert_eq!(views.iter().map(|v|v.pages.len()).sum::<usize>(),indices.len());
    }
    #[test]
    fn same_page_distinct_rank_descriptors_share_publication_and_retirement_batch() {
        let backend=LocalTransport::default();
        let rows=(0..64).map(|rank| {
            let key=ReplicaKey {layout:format!("rank{rank}"),location:Location {endpoint:"local".into(),epoch:1,pool:format!("rank{rank}"),storage:StorageMedium::Host {numa:None,pinned:false}}};
            backend.register_location(key.location.clone(),1,8).unwrap();
            let allocation=backend.allocate_replica(&key.location,8).unwrap();
            (PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:u64::MAX},key,allocation)
        }).collect::<Vec<_>>();
        let batches=publication_batches(&rows,&(0..rows.len()).collect::<Vec<_>>());
        assert_eq!(batches.len(),1);
        assert_eq!(batches[0].pages,rows,"cleanup outcome positions must remain unchanged");
    }
    #[test]
    fn concurrent_claim_defers_before_gate_and_reuses_after_commit() { omni_native_runtime::task::block_on(async {
        let backend=Arc::new(LocalTransport::default());
        let key=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"dedup".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        backend.register_location(key.location.clone(),4,8).unwrap();
        let allocations=backend.allocate_replicas(&key.location,8,2).unwrap();
        let page=PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"k".into(),page_id:1};
        let store=Arc::new(ReplicaStore::new(backend.clone()));
        let first=vec![(page.clone(),key.clone(),allocations[0].clone())];
        let second=vec![(page,key,allocations[1].clone())];
        let (claimed_tx,claimed_rx)=std::sync::mpsc::channel();
        let (commit_tx,commit_rx)=std::sync::mpsc::channel();
        let producer_store=store.clone();
        let producer=std::thread::spawn(move ||omni_native_runtime::task::block_on(producer_store.adopt_completed_dedup_gated(&first,
            ||{claimed_tx.send(()).unwrap();commit_rx.recv().unwrap();Ok(())},|indices|assert_eq!(indices,&[0]))));
        claimed_rx.recv().unwrap();
        assert!(matches!(store.adopt_completed_dedup_gated(&second,||panic!("contending producer entered commit"),|_|panic!("contending producer transferred ownership")).await,Err(DataFlowError::Busy(_))));
        commit_tx.send(()).unwrap();
        let canonical=producer.join().unwrap().unwrap();
        let reused=store.adopt_completed_dedup_gated(&second,||Ok(()),|indices|assert!(indices.is_empty())).await.unwrap();
        assert_eq!(canonical[0].allocation(),reused[0].allocation());
        backend.free_group(&[allocations[1].clone()]).unwrap();
        assert_eq!(backend.pool_usage(&allocations[0].location).unwrap().available,3);
    }) }
    #[test]
    fn rejected_publication_gate_rolls_back_claim_without_handoff() { omni_native_runtime::task::block_on(async {
        let backend=Arc::new(LocalTransport::default());
        let key=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"gate".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        backend.register_location(key.location.clone(),1,8).unwrap();
        let allocation=backend.allocate_replicas(&key.location,8,1).unwrap().remove(0);
        let rows=vec![(PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"k".into(),page_id:1},key,allocation)];
        let store=ReplicaStore::new(backend);
        assert!(matches!(store.adopt_completed_dedup_gated(&rows,||Err(DataFlowError::Cancelled),|_|panic!("cancel transferred ownership")).await,Err(DataFlowError::Cancelled)));
        assert!(store.adopt_completed_dedup_gated(&rows,||Ok(()),|indices|assert_eq!(indices,&[0])).await.is_ok());
    }) }
    #[test]
    fn duplicate_production_preserves_canonical_bytes_and_moves_only_new_aligned_slots() { omni_native_runtime::task::block_on(async {
        for staged in [false,true] {
        let backend=Arc::new(LocalTransport::default());
        let key=|pool:&str|ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let keys=[key("a"),key("b")];for key in &keys {backend.register_location(key.location.clone(),4,8).unwrap();}
        backend.bind_aligned_group(&keys.iter().map(|k|k.location.clone()).collect::<Vec<_>>()).unwrap();
        let store=ReplicaStore::new(backend.clone());let page=|component:&str,id|PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:component.into(),page_id:id};
        let original=backend.allocate_aligned_group(&keys.iter().map(|k|(k.location.clone(),8,1)).collect::<Vec<_>>()).unwrap();
        let rows:Vec<_>=keys.iter().enumerate().map(|(i,k)|(page(&k.location.pool,1),k.clone(),original[i][0].clone())).collect();
        for (_,_,a) in &rows {assert!(matches!(backend.write_replica(a,&[7;8]),Completion::Complete));}
        drop(store.adopt_completed(&rows,||{}).await.unwrap());
        let private=backend.allocate_aligned_group(&keys.iter().map(|k|(k.location.clone(),8,2)).collect::<Vec<_>>()).unwrap();
        let inputs:Vec<_>=keys.iter().enumerate().flat_map(|(i,k)|private[i].iter().enumerate().map(move |(j,a)|(page(&k.location.pool,j as u64+1),k.clone(),a.clone()))).collect();
        for (_,_,a) in &inputs {assert!(matches!(backend.write_replica(a,&[9;8]),Completion::Complete));}
        let scope=Arc::new(crate::lifecycle::RequestScope::new(crate::lifecycle::OwnerToken {epoch:1,id:1},1,Arc::new(std::sync::atomic::AtomicBool::new(false))));
        let nonce="0123456789abcdef0123456789abcdef";
        let adopted=if staged {store.adopt_staged_dedup(&inputs,nonce,Arc::downgrade(&scope),|indices|assert_eq!(indices,&[1,3])).await}
            else {store.adopt_completed_dedup(&inputs,|indices|assert_eq!(indices,&[1,3])).await}.unwrap();
        for index in [0,2] {assert_eq!(adopted[index].allocation().slot,0);assert_eq!(adopted[index].read().unwrap(),vec![7;8]);}
        for index in [1,3] {assert_eq!(adopted[index].allocation().slot,2);assert_eq!(adopted[index].read().unwrap(),vec![9;8]);}
        backend.free_group(&[inputs[0].2.clone(),inputs[2].2.clone()]).unwrap();
        if staged {let canonical:Vec<_>=inputs.iter().zip(&adopted).map(|((p,k,_),lease)|(p.clone(),k.clone(),lease.allocation().clone())).collect();
            store.promote_staged(&canonical,nonce).unwrap();}
        assert_eq!(backend.pool_usage(&keys[0].location).unwrap().available,2);
        }
    }) }
    struct RetryStaging {
        fail_publish:std::sync::atomic::AtomicBool,
        fail_withdraw:std::sync::atomic::AtomicBool}
    #[async_trait::async_trait]
    impl ReplicaMetadata for RetryStaging {
        async fn publish(&self,_:&PageIdentity,_:&ReplicaKey,_:&Allocation)->Result<()> {unreachable!()}
        async fn withdraw(&self,_:&PageIdentity,_:&ReplicaKey,_:&Allocation)->Result<()> {unreachable!()}
        async fn publish_batch(&self,_:&[(PageIdentity,ReplicaKey,Allocation)])->Result<()> {unreachable!()}
        async fn publish_requests(&self,_:&[crate::global_param::metadata::Publication])->Result<Vec<Result<()>>> {unreachable!()}
        async fn publish_staged_requests(&self,requests:&[crate::global_param::metadata::Publication],_:&str)->Result<Vec<Result<()>>> {
            if self.fail_publish.swap(false,std::sync::atomic::Ordering::AcqRel) {
                return Err(DataFlowError::Transfer("lost publication reply".into()));
            }
            Ok(requests.iter().map(|_|Ok(())).collect())
        }
        async fn withdraw_staged_batch(&self,rows:&[(PageIdentity,ReplicaKey,Allocation)],_:&str)->Result<Vec<crate::global_param::metadata::StageWithdrawal>> {
            if self.fail_withdraw.swap(false,std::sync::atomic::Ordering::AcqRel) {
                return Err(DataFlowError::Transfer("lost withdrawal reply".into()));
            }
            Ok(vec![crate::global_param::metadata::StageWithdrawal::Withdrawn;rows.len()])
        }
    }
    #[test]
    fn failed_staged_metadata_retries_original_owner_after_physical_retention_drains() { omni_native_runtime::task::block_on(async {
        for publication_failed in [false,true] {
            let backend=Arc::new(LocalTransport::default());
            let keys:Vec<_>=["a","b"].into_iter().map(|pool|ReplicaKey {layout:"rows".into(),location:Location {
                endpoint:"local".into(),epoch:1,pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}}).collect();
            for key in &keys {backend.register_location(key.location.clone(),1,8).unwrap();}
            backend.bind_aligned_group(&keys.iter().map(|key|key.location.clone()).collect::<Vec<_>>()).unwrap();
            let demands=keys.iter().map(|key|(key.location.clone(),8,1)).collect::<Vec<_>>();
            let allocations=backend.allocate_aligned_group(&demands).unwrap().into_iter().flatten().collect::<Vec<_>>();
            for allocation in &allocations {assert!(matches!(backend.write_replica(allocation,&[7;8]),Completion::Complete));}
            let metadata=Arc::new(RetryStaging {fail_publish:publication_failed.into(),fail_withdraw:true.into()});
            let store=ReplicaStore::with_metadata(backend.clone(),Some(metadata));
            let rows=keys.iter().zip(&allocations).map(|(key,allocation)|(PageIdentity {parameter:"kv".into(),revision:"r".into(),
                schema:"s".into(),component:key.location.pool.clone().into(),page_id:1},key.clone(),allocation.clone())).collect::<Vec<_>>();
            let scope=Arc::new(crate::lifecycle::RequestScope::new(crate::lifecycle::OwnerToken {epoch:1,id:1},1,
                Arc::new(std::sync::atomic::AtomicBool::new(false))));
            let nonce="0123456789abcdef0123456789abcdef";
            let result=store.adopt_staged_dedup(&rows,nonce,Arc::downgrade(&scope),|indices|assert_eq!(indices,&[0,1])).await;
            assert_eq!(result.is_err(),publication_failed);drop(result);
            assert_eq!(store.reap_publications().await.unwrap(),0,"live original scope must retain staging");
            // Even after the scope ends, a real physical retention must block
            // reuse. A metadata retry cannot manufacture a completion fence.
            let held=backend.retain_allocations(&allocations,&[0]).unwrap();
            drop(scope);
            assert!(store.reap_publications().await.is_err(),"withdrawal failure must remain retryable");
            assert_eq!(store.reap_publications().await.unwrap(),0,"physical retention still blocks free");
            assert!(store.acquire(&rows[0].0,&keys[0]).is_err());
            assert!(backend.allocate_aligned_group(&demands).is_err());
            let events=backend.capacity_events().unwrap();let ticket=events.ticket(&keys[0].location).unwrap();
            drop(held);
            assert_eq!(store.reap_publications().await.unwrap(),1,"safe failed content must return to the owner");
            assert!(!ticket.unchanged());
            let next=backend.allocate_aligned_group(&demands).unwrap().into_iter().flatten().collect::<Vec<_>>();
            assert!(next.iter().zip(&allocations).all(|(new,old)|new.slot==old.slot && new.generation>old.generation));
            assert!(store.retire_staged(&rows,nonce).await.is_err(),"late old cleanup cannot release new slots");
            for allocation in &next {
                assert!(matches!(backend.write_replica(allocation,&[9;8]),Completion::Complete));
                assert_eq!(backend.read_replica(allocation).unwrap(),vec![9;8]);
            }
            backend.free_group(&next).unwrap();
        }
    }) }

    #[test]
    fn terminal_staging_drain_covers_more_than_one_sweep_and_preserves_physical_references() { omni_native_runtime::task::block_on(async {
        let backend=Arc::new(LocalTransport::default());
        let key=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"shutdown".into(),
            storage:StorageMedium::Host {numa:None,pinned:false}}};
        backend.register_location(key.location.clone(),270,8).unwrap();
        let allocations=backend.allocate_replicas(&key.location,8,270).unwrap();
        let store=ReplicaStore::new(backend.clone());
        for (index,allocation) in allocations.iter().enumerate() {
            assert!(matches!(backend.write_replica(allocation,&[7;8]),Completion::Complete));
            let page=PageIdentity {parameter:"cache".into(),revision:"r".into(),schema:"s".into(),component:"rows".into(),page_id:index as u64};
            let scope=Arc::new(crate::lifecycle::RequestScope::new(crate::lifecycle::OwnerToken {epoch:1,id:1},index as u64+1,
                Arc::new(std::sync::atomic::AtomicBool::new(false))));
            drop(store.adopt_staged_dedup(&[(page,key.clone(),allocation.clone())],"0123456789abcdef0123456789abcdef",
                Arc::downgrade(&scope),|indices|assert_eq!(indices,&[0])).await.unwrap());
            if index==0 {assert!(matches!(store.drain_publications().await,Err(DataFlowError::Busy(_))),"live request must not be released");}
        }
        let first=store.reap_publications().await.unwrap();assert!(first>0 && first<=4);
        assert!(backend.pool_usage(&key.location).unwrap().available<270);
        assert_eq!(store.drain_publications().await.unwrap(),270-first);
        assert_eq!(backend.pool_usage(&key.location).unwrap().available,270);
        let allocation=backend.allocate_replicas(&key.location,8,1).unwrap().remove(0);
        let page=PageIdentity {parameter:"cache".into(),revision:"r".into(),schema:"s".into(),component:"rows".into(),page_id:300};
        let scope=Arc::new(crate::lifecycle::RequestScope::new(crate::lifecycle::OwnerToken {epoch:1,id:1},301,
            Arc::new(std::sync::atomic::AtomicBool::new(false))));
        drop(store.adopt_staged_dedup(&[(page,key.clone(),allocation.clone())],"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            Arc::downgrade(&scope),|indices|assert_eq!(indices,&[0])).await.unwrap());
        let retained=backend.retain_allocations(&[allocation],&[0]).unwrap();drop(scope);
        assert!(matches!(store.drain_publications().await,Err(DataFlowError::Busy(_))));
        assert_eq!(backend.pool_usage(&key.location).unwrap().available,269);
        drop(retained);assert_eq!(store.drain_publications().await.unwrap(),1);
        assert_eq!(backend.pool_usage(&key.location).unwrap().available,270);
        assert_eq!(store.drain_publications().await.unwrap(),0);
    }) }

    struct FailedIndependent {
        mode:std::sync::atomic::AtomicUsize,
        fail_discard:std::sync::atomic::AtomicBool}
    #[async_trait::async_trait]
    impl ReplicaMetadata for FailedIndependent {
        fn independent_publication(&self)->bool {true}
        async fn publish(&self,page:&PageIdentity,key:&ReplicaKey,allocation:&Allocation)->Result<()> {
            let mut outcomes=self.publish_requests(&[crate::global_param::metadata::Publication {
                pages:vec![(page.clone(),key.clone(),allocation.clone())]}]).await?;
            if outcomes.len()!=1 {return Err(DataFlowError::Metadata("invalid publication reply".into()));}outcomes.remove(0)
        }
        async fn withdraw(&self,_:&PageIdentity,_:&ReplicaKey,_:&Allocation)->Result<()> {Ok(())}
        async fn publish_batch(&self,_:&[(PageIdentity,ReplicaKey,Allocation)])->Result<()> {unreachable!()}
        async fn publish_requests(&self,requests:&[crate::global_param::metadata::Publication])->Result<Vec<Result<()>>> {
            match self.mode.swap(0,std::sync::atomic::Ordering::AcqRel) {
                1=>Err(DataFlowError::Metadata("lost publication reply".into())),
                2=>Ok(Vec::new()),
                3=>Ok(requests.iter().map(|_|Err(DataFlowError::Metadata("publication rejected".into()))).collect()),
                _=>Ok(requests.iter().map(|_|Ok(())).collect())}
        }
        async fn discard_failed_publication(&self,rows:&[(PageIdentity,ReplicaKey,Allocation)])->Result<()> {
            assert!(rows.iter().all(|(page,_,_)|page.page_id==2),"canonical reused rows must survive failed new publication");
            if self.fail_discard.swap(false,std::sync::atomic::Ordering::AcqRel) {
                Err(DataFlowError::Metadata("discard reply lost".into()))
            } else {Ok(())}
        }
    }
    #[test]
    fn failed_independent_publication_reclaims_complete_new_slots_but_preserves_canonical_reuse() { omni_native_runtime::task::block_on(async {
        for mode in [1,2,3] {
            let backend=Arc::new(LocalTransport::default());
            let keys:Vec<_>=["a","b"].into_iter().map(|pool|ReplicaKey {layout:"rows".into(),location:Location {
                endpoint:"local".into(),epoch:1,pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}}).collect();
            for key in &keys {backend.register_location(key.location.clone(),4,8).unwrap();}
            backend.bind_aligned_group(&keys.iter().map(|key|key.location.clone()).collect::<Vec<_>>()).unwrap();
            let metadata=Arc::new(FailedIndependent {mode:0.into(),fail_discard:true.into()});
            let store=ReplicaStore::with_metadata(backend.clone(),Some(metadata.clone()));
            let demands=|count|keys.iter().map(|key|(key.location.clone(),8,count)).collect::<Vec<_>>();
            let page=|key:&ReplicaKey,id|PageIdentity {parameter:"cache".into(),revision:"r".into(),schema:"s".into(),
                component:key.location.pool.clone().into(),page_id:id};
            let canonical=backend.allocate_aligned_group(&demands(1)).unwrap();
            let rows:Vec<_>=keys.iter().enumerate().map(|(i,key)|(page(key,1),key.clone(),canonical[i][0].clone())).collect();
            for (_,_,allocation) in &rows {assert!(matches!(backend.write_replica(allocation,&[7;8]),Completion::Complete));}
            drop(store.adopt_completed(&rows,||{}).await.unwrap());
            let private=backend.allocate_aligned_group(&demands(2)).unwrap();
            let inputs:Vec<_>=keys.iter().enumerate().flat_map(|(i,key)|private[i].iter().enumerate()
                .map(move |(j,a)|(page(key,j as u64+1),key.clone(),a.clone()))).collect();
            for (_,_,allocation) in &inputs {assert!(matches!(backend.write_replica(allocation,&[9;8]),Completion::Complete));}
            let retained=backend.retain_allocations(&[inputs[1].2.clone()],&[0]).unwrap();
            metadata.mode.store(mode,std::sync::atomic::Ordering::Release);
            assert!(store.adopt_completed_dedup(&inputs,|indices|assert_eq!(indices,&[1,3])).await.is_err());
            backend.free_group(&[inputs[0].2.clone(),inputs[2].2.clone()]).unwrap();
            assert!(store.acquire(&page(&keys[0],2),&keys[0]).is_err());
            assert!(store.reap_publications().await.is_err());
            assert_eq!(store.reap_publications().await.unwrap(),0,"native retention must exclude reuse");
            assert_eq!(store.acquire(&page(&keys[0],1),&keys[0]).unwrap().read().unwrap(),vec![7;8]);
            drop(retained);
            assert_eq!(store.reap_publications().await.unwrap(),1);
            for key in &keys {assert_eq!(backend.pool_usage(&key.location).unwrap().available,3);}
            let next=backend.allocate_aligned_group(&demands(3)).unwrap();
            for allocations in &next {for allocation in allocations {assert!(matches!(backend.write_replica(allocation,&[3;8]),Completion::Complete));}}
            let failed=vec![inputs[1].clone(),inputs[3].clone()];
            assert!(store.retire_publication(&failed,None).await.is_err(),"old failed publication must not free new slots");
            for allocations in &next {for allocation in allocations {assert_eq!(backend.read_replica(allocation).unwrap(),vec![3;8]);}}
            backend.free_group(&next.into_iter().flatten().collect::<Vec<_>>()).unwrap();
        }
    }) }

    #[test]
    fn initialization_copy_and_incoming_use_the_same_completed_publication_recovery() { omni_native_runtime::task::block_on(async {
        for path in ["initialize","copy","incoming","unknown_incoming"] {
            let backend=Arc::new(LocalTransport::default());
            let key=|name:&str|ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,pool:name.into(),
                storage:StorageMedium::Host {numa:None,pinned:false}}};
            let source=key("source");let target=key("target");
            for key in [&source,&target] {backend.register_location(key.location.clone(),1,8).unwrap();}
            let metadata=Arc::new(FailedIndependent {mode:0.into(),fail_discard:false.into()});
            let store=Arc::new(ReplicaStore::with_metadata(backend.clone(),Some(metadata.clone())));
            let page=PageIdentity {parameter:"cache".into(),revision:"r".into(),schema:"s".into(),component:"rows".into(),page_id:2};
            if path=="copy" {drop(store.initialize(&page,&source,&[7;8]).await.unwrap());}
            metadata.mode.store(1,std::sync::atomic::Ordering::Release);
            match path {
                "initialize"=>assert!(store.initialize(&page,&target,&[7;8]).await.is_err()),
                "copy"=>{assert!(store.copy(&page,&source,&target).await.is_err());assert!(store.evict(&page,&source).await.is_err(),"source remains protected until failed target revocation");},
                _=>{
                    let mut incoming=store.prepare_incoming(&[(page.clone(),target.clone(),8)]).unwrap();incoming.arm();
                    if path!="unknown_incoming" {
                        for (_,_,allocation) in incoming.targets() {assert!(matches!(backend.write_replica(&allocation,&[7;8]),Completion::Complete));}
                        incoming.fenced();assert!(incoming.publish().await.is_err());
                    }
                    drop(incoming);
                }}
            assert!(store.acquire(&page,&target).is_err());
            assert_eq!(backend.pool_usage(&target.location).unwrap().available,0);
            if path=="unknown_incoming" {
                assert_eq!(store.reap_publications().await.unwrap(),0,"metadata cleanup must not invent an IO completion");
                assert_eq!(backend.pool_usage(&target.location).unwrap().available,0);continue;
            }
            assert_eq!(store.reap_publications().await.unwrap(),1,"{path}");
            if path=="copy" {store.evict(&page,&source).await.unwrap();}
            assert_eq!(backend.pool_usage(&target.location).unwrap().available,1);
            let next=store.initialize(&page,&target,&[9;8]).await.unwrap();assert_eq!(next.read().unwrap(),vec![9;8]);
        }
    }) }

    #[derive(Default)]
    struct RecordingMetadata {
        published: Mutex<Vec<(u64, String)>>,
        withdrawn: Mutex<Vec<(u64, String)>>,
    }
    #[async_trait::async_trait]
    impl ReplicaMetadata for RecordingMetadata {
        async fn publish(&self, page: &PageIdentity, key: &ReplicaKey, _: &Allocation) -> Result<()> {
            self.published.lock().push((page.page_id, key.location.pool.clone()));
            Ok(())
        }
        async fn withdraw(&self, page: &PageIdentity, key: &ReplicaKey, _: &Allocation) -> Result<()> {
            self.withdrawn.lock().push((page.page_id, key.location.pool.clone()));
            Ok(())
        }
        async fn publish_batch(&self, rows: &[(PageIdentity, ReplicaKey, Allocation)]) -> Result<()> {
            let mut g = self.published.lock();
            for (p, k, _) in rows { g.push((p.page_id, k.location.pool.clone())); }
            Ok(())
        }
        async fn publish_requests(&self, requests: &[crate::global_param::metadata::Publication]) -> Result<Vec<Result<()>>> {
            let mut g = self.published.lock();
            for req in requests {
                for (p, k, _) in &req.pages { g.push((p.page_id, k.location.pool.clone())); }
            }
            Ok(requests.iter().map(|_| Ok(())).collect())
        }
        async fn withdraw_batch(&self, rows: &[(PageIdentity, ReplicaKey, Allocation)]) -> Result<()> {
            let mut g = self.withdrawn.lock();
            for (p, k, _) in rows { g.push((p.page_id, k.location.pool.clone())); }
            Ok(())
        }
    }

    #[test]
    fn macro_eviction_preflight_busy_and_partial_tier_copy_preserve_invariants() {
        omni_native_runtime::task::block_on(async {
            let backend = Arc::new(LocalTransport::default());
            let gpu = ReplicaKey {
                layout: "rows".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "gpu".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            let host = ReplicaKey {
                layout: "rows".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "host".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            backend.register_location(gpu.location.clone(), 8, 8).unwrap();
            backend.register_location(host.location.clone(), 8, 8).unwrap();
            let meta = Arc::new(RecordingMetadata::default());
            let store = ReplicaStore::with_metadata(backend.clone(), Some(meta.clone()));
            store.set_macro_page_policy(macro_page::MacroPagePolicy {
                macro_pages: 0,
                macro_page_tokens: 256,
            });
            let mk = |pid: u64| PageIdentity {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                component: "k".into(),
                page_id: pid,
            };
            let allocs = backend.allocate_replicas(&gpu.location, 8, 4).unwrap();
            for (idx, a) in allocs.iter().enumerate() {
                assert!(matches!(backend.write_replica(a, &[idx as u8 + 1; 8]), Completion::Complete));
            }
            let rows: Vec<_> = (1u64..=4)
                .zip(allocs)
                .map(|(pid, a)| (mk(pid), gpu.clone(), a))
                .collect();
            // Adopt 4 fine pages of 64 tokens each (= 256 macro_page_tokens) without pre-registering component.
            let leases = store
                .adopt_completed_macro_gated_with_diagnostics(
                    &rows,
                    &[1, 2, 3, 4],
                    None,
                    Some(64),
                    true,
                    || Ok(()),
                    |_| {},
                    None,
                )
                .await
                .unwrap();
            assert_eq!(*meta.published.lock(), vec![(4, "gpu".into())]);
            let gpu_scope = macro_page::MacroScope {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                anchor_location: gpu.location.clone(),
            };
            let host_scope = macro_page::MacroScope {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                anchor_location: host.location.clone(),
            };
            assert!(store.macro_directory().get_block(&gpu_scope, 4).is_some());

            // Partial tier copy: copying ONLY boundary page 4 to host must NOT publish or mount on host.
            drop(store.copy(&mk(4), &gpu, &host).await.unwrap());
            assert_eq!(meta.published.lock().len(), 1, "incomplete host tier must not publish boundary");
            assert!(store.macro_directory().get_block(&host_scope, 4).is_none());

            // Active reader on interior page 2 must block macro eviction BEFORE withdrawing Redis or freeing any slot!
            let pinned_interior = store.acquire(&mk(2), &gpu).unwrap();
            drop(leases);
            assert!(store.evict_macro_block(&gpu_scope, 4, &Default::default(), false).await.is_err());
            assert!(meta.withdrawn.lock().is_empty(), "Busy preflight must not withdraw Redis boundary");
            assert_eq!(backend.pool_usage(&gpu.location).unwrap().available, 4, "Busy preflight must not free any slot");
            assert!(store.macro_directory().get_block(&gpu_scope, 4).is_some());

            // Once interior reader drops, eviction withdraws boundary 4 once and frees all 4 fine slots cleanly.
            drop(pinned_interior);
            let freed = store.evict_macro_block(&gpu_scope, 4, &Default::default(), false).await.unwrap();
            assert_eq!(freed, 4);
            assert_eq!(*meta.withdrawn.lock(), vec![(4, "gpu".into())]);
            assert_eq!(backend.pool_usage(&gpu.location).unwrap().available, 8);
        })
    }

    #[test]
    fn full_stripe_interleaved_dcp2_macro_mount_and_checkpoint_capacity_accounting() {
        use crate::service::models::PageStripe;
        omni_native_runtime::task::block_on(async {
            let backend = Arc::new(LocalTransport::default());
            let dcp0 = ReplicaKey {
                layout: "kv_full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "gpu_dcp0".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            let dcp1 = ReplicaKey {
                layout: "kv_full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "gpu_dcp1".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            let ckpt_key = ReplicaKey {
                layout: "ckpt".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "ckpt_host".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            backend.register_location(dcp0.location.clone(), 8, 8).unwrap();
            backend.register_location(dcp1.location.clone(), 8, 8).unwrap();
            backend.register_location(ckpt_key.location.clone(), 4, 8).unwrap();
            let meta = Arc::new(RecordingMetadata::default());
            let store = ReplicaStore::with_metadata(backend.clone(), Some(meta.clone()));
            store.set_macro_page_policy(macro_page::MacroPagePolicy::with_macro_pages(4).unwrap());
            store.register_target_page_stripe(&dcp0, PageStripe { stride: 2, first: 0 });
            store.register_target_page_stripe(&dcp1, PageStripe { stride: 2, first: 1 });

            let mk = |pid: u64| PageIdentity {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                component: "k".into(),
                page_id: pid,
            };
            let a0 = backend.allocate_replicas(&dcp0.location, 8, 2).unwrap();
            let a1 = backend.allocate_replicas(&dcp1.location, 8, 2).unwrap();
            for a in a0.iter().chain(a1.iter()) {
                assert!(matches!(backend.write_replica(a, &[7u8; 8]), Completion::Complete));
            }
            let rows = vec![
                (mk(10), dcp0.clone(), a0[0].clone()),
                (mk(12), dcp0.clone(), a0[1].clone()),
                (mk(11), dcp1.clone(), a1[0].clone()),
                (mk(13), dcp1.clone(), a1[1].clone()),
            ];
            let leases = store
                .adopt_completed_macro_striped_gated_with_diagnostics(
                    &rows,
                    &[10, 11, 12, 13],
                    None,
                    Some(64),
                    None,
                    true,
                    || Ok(()),
                    |_| {},
                    None,
                )
                .await
                .unwrap();
            assert_eq!(*meta.published.lock(), vec![(13, "gpu_dcp1".into())]);
            let ns = macro_page::MacroNamespace::from_page(&mk(13));
            let (tmpl_fines, _) = store.macro_directory().block_template_for_boundary(&ns, 13).expect("boundary template");
            assert_eq!(tmpl_fines, vec![11, 13]);
            assert!(!store.should_publish_fine_replica_to_metadata_for_target(&mk(13), &dcp0, None));
            assert!(store.should_publish_fine_replica_to_metadata_for_target(&mk(13), &dcp1, None));

            let ckpt_page = PageIdentity {
                parameter: "kv:ckpt".into(),
                revision: "r".into(),
                schema: "s".into(),
                component: "linear".into(),
                page_id: 9013,
            };
            drop(store.initialize(&ckpt_page, &ckpt_key, &[9u8; 8]).await.unwrap());
            store.macro_directory().attach_boundary_checkpoint(&ns, 13, vec![(ckpt_page.clone(), ckpt_key.clone())]);
            drop(leases);
            let ckpt_freed = store
                .evict_macro_blocks_for_capacity(&ckpt_key.location, 1, &Default::default(), false)
                .await;
            assert_eq!(ckpt_freed, 1, "checkpoint pool eviction must count only freed checkpoint slots");
        })
    }

    #[test]
    fn evict_if_backed_rejects_macro_members_and_out_of_order_tier_copy_mounts_and_publishes() {
        omni_native_runtime::task::block_on(async {
            let backend = Arc::new(LocalTransport::default());
            let gpu = ReplicaKey {
                layout: "kv_full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "gpu".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            let host = ReplicaKey {
                layout: "kv_full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "host".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            let decode_gpu = ReplicaKey {
                layout: "kv_full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "decode_gpu".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            for loc in [&gpu.location, &host.location, &decode_gpu.location] {
                backend.register_location(loc.clone(), 8, 8).unwrap();
            }
            let meta = Arc::new(RecordingMetadata::default());
            let store = ReplicaStore::with_metadata(backend.clone(), Some(meta.clone()));
            store.set_macro_page_policy(macro_page::MacroPagePolicy::with_macro_pages(4).unwrap());
            let mk = |pid: u64| PageIdentity {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                component: "k".into(),
                page_id: pid,
            };
            let allocs = backend.allocate_replicas(&gpu.location, 8, 4).unwrap();
            let rows: Vec<_> = (1u64..=4)
                .zip(allocs.into_iter())
                .map(|(pid, alloc)| {
                    assert!(matches!(backend.write_replica(&alloc, &[pid as u8; 8]), Completion::Complete));
                    (mk(pid), gpu.clone(), alloc)
                })
                .collect();
            let leases = store
                .adopt_completed_macro_gated_with_diagnostics(&rows, &[1, 2, 3, 4], None, Some(64), true, || Ok(()), |_| {}, None)
                .await
                .unwrap();
            drop(leases);
            assert_eq!(*meta.published.lock(), vec![(4, "gpu".into())]);

            // Out-of-order Host copy: boundary page 4 arrives FIRST, then 1, 2, and finally interior page 3.
            let host_scope = macro_page::MacroScope {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                anchor_location: host.location.clone(),
            };
            drop(store.copy(&mk(4), &gpu, &host).await.unwrap());
            assert!(store.macro_directory().get_block(&host_scope, 4).is_none());
            assert_eq!(meta.published.lock().len(), 1);
            // Single-page evict_if_backed must reject macro-mounted fine page 4 even though 4 is backed on host!
            assert!(matches!(store.evict_if_backed(&mk(4), &gpu).await, Err(DataFlowError::Busy(_))));
            assert!(matches!(store.evict_if_backed_batch(&[mk(4), mk(1)], &gpu).await, Err(DataFlowError::Busy(_))));

            drop(store.copy(&mk(1), &gpu, &host).await.unwrap());
            drop(store.copy(&mk(2), &gpu, &host).await.unwrap());
            assert!(store.macro_directory().get_block(&host_scope, 4).is_none());
            // Final interior page 3 completes the Host macro block -> mirror-mounts & publishes boundary 4 to Redis!
            drop(store.copy(&mk(3), &gpu, &host).await.unwrap());
            let host_block = store.macro_directory().get_block(&host_scope, 4).expect("host macro mounted on last interior page");
            assert!(host_block.published, "host boundary must publish once final interior page lands");
            assert!(meta.published.lock().contains(&(4, "host".into())));

            // Remote Decode receive: register template as PrefixWork does, then receive fine pages out-of-order via IncomingReplicas.
            let decode_store = Arc::new(ReplicaStore::with_metadata(backend.clone(), Some(meta.clone())));
            decode_store.set_macro_page_policy(macro_page::MacroPagePolicy::with_macro_pages(4).unwrap());
            let decode_ns = macro_page::MacroNamespace::from_page(&mk(4));
            decode_store.macro_directory().register_full_block_template(&decode_ns, 4, vec![1, 2, 3, 4], 0);
            for pid in [4u64, 2, 1, 3] {
                let mut incoming = decode_store.prepare_incoming(&[(mk(pid), decode_gpu.clone(), 8)]).unwrap();
                let target_alloc = incoming.targets().next().unwrap().2.clone();
                assert!(matches!(backend.write_replica(&target_alloc, &[pid as u8; 8]), Completion::Complete));
                incoming.complete_io(Completion::Complete).unwrap();
                incoming.publish().await.unwrap();
            }
            let decode_scope = macro_page::MacroScope {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                anchor_location: decode_gpu.location.clone(),
            };
            let decode_block = decode_store
                .macro_directory()
                .get_block(&decode_scope, 4)
                .expect("decode GPU must mirror-mount after receiving all K fine pages");
            assert!(decode_block.published);
            assert!(meta.published.lock().contains(&(4, "decode_gpu".into())));
        })
    }

    #[test]
    fn dcp2_non_boundary_eviction_withdraws_published_sibling_and_host_requires_all_k_pages() {
        use crate::service::models::PageStripe;
        omni_native_runtime::task::block_on(async {
            let backend = Arc::new(LocalTransport::default());
            let dcp0 = ReplicaKey {
                layout: "kv_full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "gpu_dcp0".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            let dcp1 = ReplicaKey {
                layout: "kv_full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "gpu_dcp1".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            let host = ReplicaKey {
                layout: "kv_full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "canonical_host".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            for loc in [&dcp0.location, &dcp1.location, &host.location] {
                backend.register_location(loc.clone(), 8, 8).unwrap();
            }
            let meta = Arc::new(RecordingMetadata::default());
            let store = ReplicaStore::with_metadata(backend.clone(), Some(meta.clone()));
            store.set_macro_page_policy(macro_page::MacroPagePolicy::with_macro_pages(4).unwrap());
            store.register_target_page_stripe(&dcp0, PageStripe { stride: 2, first: 0 });
            store.register_target_page_stripe(&dcp1, PageStripe { stride: 2, first: 1 });

            let mk = |pid: u64| PageIdentity {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                component: "k".into(),
                page_id: pid,
            };
            let a0 = backend.allocate_replicas(&dcp0.location, 8, 2).unwrap();
            let a1 = backend.allocate_replicas(&dcp1.location, 8, 2).unwrap();
            for alloc in a0.iter().chain(a1.iter()) {
                assert!(matches!(backend.write_replica(alloc, &[7u8; 8]), Completion::Complete));
            }
            let rows = vec![
                (mk(10), dcp0.clone(), a0[0].clone()),
                (mk(12), dcp0.clone(), a0[1].clone()),
                (mk(11), dcp1.clone(), a1[0].clone()),
                (mk(13), dcp1.clone(), a1[1].clone()),
            ];
            let leases = store
                .adopt_completed_macro_striped_gated_with_diagnostics(
                    &rows,
                    &[10, 11, 12, 13],
                    None,
                    Some(64),
                    None,
                    true,
                    || Ok(()),
                    |_| {},
                    None,
                )
                .await
                .unwrap();
            drop(leases);
            assert_eq!(*meta.published.lock(), vec![(13, "gpu_dcp1".into())]);

            // Non-striped canonical Host tier must NOT publish or mount when only odd stripe [11, 13] is copied!
            let host_scope = macro_page::MacroScope {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                anchor_location: host.location.clone(),
            };
            drop(store.copy(&mk(11), &dcp1, &host).await.unwrap());
            drop(store.copy(&mk(13), &dcp1, &host).await.unwrap());
            assert!(store.macro_directory().get_block(&host_scope, 13).is_none(), "canonical host must require all K=4 pages");
            assert!(!meta.published.lock().contains(&(13, "canonical_host".into())));

            // Copying remaining even pages [10, 12] completes the canonical K=4 Host macro block.
            drop(store.copy(&mk(10), &dcp0, &host).await.unwrap());
            drop(store.copy(&mk(12), &dcp0, &host).await.unwrap());
            let host_block = store.macro_directory().get_block(&host_scope, 13).expect("canonical host mounted after all 4 pages");
            assert_eq!(host_block.fine_page_ids, vec![10, 11, 12, 13]);
            assert!(meta.published.lock().contains(&(13, "canonical_host".into())));

            // Evicting non-boundary DCP0 stripe MUST withdraw DCP1's published Redis boundary first!
            let dcp0_scope = macro_page::MacroScope {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                anchor_location: dcp0.location.clone(),
            };
            let freed = store.evict_macro_block(&dcp0_scope, 13, &Default::default(), false).await.unwrap();
            assert_eq!(freed, 2);
            assert!(
                meta.withdrawn.lock().contains(&(13, "gpu_dcp1".into())),
                "evicting non-boundary DCP0 must withdraw published sibling DCP1 boundary from Redis"
            );
        })
    }

    #[test]
    fn macro_chain_evicts_tail_to_head_and_refreshes_touched_on_prefix_hit() {
        omni_native_runtime::task::block_on(async {
            let backend = Arc::new(LocalTransport::default());
            let gpu = ReplicaKey {
                layout: "kv_full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "gpu".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            backend.register_location(gpu.location.clone(), 16, 8).unwrap();
            let store = ReplicaStore::new(backend.clone());
            store.set_macro_page_policy(macro_page::MacroPagePolicy::with_macro_pages(4).unwrap());
            let mk = |pid: u64| PageIdentity {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                component: "k".into(),
                page_id: pid,
            };
            // Mount M0=[1..=4] first (oldest), then M1=[5..=8], then M2=[9..=12] (newest) as one chain!
            let mut full_seq = Vec::new();
            for blk in 0u64..3 {
                let ids: Vec<u64> = (blk * 4 + 1..=blk * 4 + 4).collect();
                full_seq.extend_from_slice(&ids);
                let allocs = backend.allocate_replicas(&gpu.location, 8, 4).unwrap();
                let rows: Vec<_> = ids
                    .iter()
                    .copied()
                    .zip(allocs)
                    .map(|(pid, alloc)| {
                        assert!(matches!(backend.write_replica(&alloc, &[pid as u8; 8]), Completion::Complete));
                        (mk(pid), gpu.clone(), alloc)
                    })
                    .collect();
                drop(
                    store
                        .adopt_completed_macro_gated_with_diagnostics(
                            &rows,
                            &full_seq,
                            None,
                            Some(64),
                            true,
                            || Ok(()),
                            |_| {},
                            None,
                        )
                        .await
                        .unwrap(),
                );
            }
            let scope = macro_page::MacroScope {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                anchor_location: gpu.location.clone(),
            };
            let before_m0 = store.macro_directory().get_block(&scope, 4).unwrap().touched;
            std::thread::sleep(std::time::Duration::from_millis(2));
            let ns = crate::global_param::replicas::prefix_topology::PrefixNamespace::new(
                "kv".into(),
                "r".into(),
                "s".into(),
            );
            store.record_prefix_hit(&ns, &gpu.location, &[1, 2, 3, 4]);
            let after_m0 = store.macro_directory().get_block(&scope, 4).unwrap().touched;
            assert!(after_m0 > before_m0, "record_prefix_hit must refresh macro block touched timestamp");

            // Evicting 4 pages MUST evict tail M2=[9..=12] first, leaving M0 and M1 intact!
            let freed1 = store
                .evict_macro_blocks_for_capacity(&gpu.location, 4, &Default::default(), false)
                .await;
            assert_eq!(freed1, 4);
            assert!(store.macro_directory().get_block(&scope, 12).is_none());
            assert!(store.macro_directory().get_block(&scope, 8).is_some());
            assert!(store.macro_directory().get_block(&scope, 4).is_some());

            // Evicting 4 more pages MUST evict M1=[5..=8] next, keeping root M0=[1..=4] intact!
            let freed2 = store
                .evict_macro_blocks_for_capacity(&gpu.location, 4, &Default::default(), false)
                .await;
            assert_eq!(freed2, 4);
            assert!(store.macro_directory().get_block(&scope, 8).is_none());
            assert!(store.macro_directory().get_block(&scope, 4).is_some());
        })
    }

    #[test]
    fn macro_eviction_shields_fine_pages_and_recovers_from_absent_member() {
        omni_native_runtime::task::block_on(async {
            let backend = Arc::new(LocalTransport::default());
            let gpu = ReplicaKey {
                layout: "kv_full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "gpu_race".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            let host = ReplicaKey {
                layout: "kv_full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "host_race".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            backend.register_location(gpu.location.clone(), 4, 8).unwrap();
            backend.register_location(host.location.clone(), 4, 8).unwrap();
            let store = Arc::new(ReplicaStore::new(backend.clone()));
            store.set_macro_page_policy(macro_page::MacroPagePolicy::with_macro_pages(4).unwrap());
            let mk = |pid: u64| PageIdentity {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                component: "layer.0".into(),
                page_id: pid,
            };
            let allocs = backend.allocate_replicas(&gpu.location, 8, 4).unwrap();
            let rows: Vec<_> = (1u64..=4)
                .zip(allocs.into_iter())
                .map(|(pid, alloc)| {
                    assert!(matches!(backend.write_replica(&alloc, &[pid as u8; 8]), crate::memory::Completion::Complete));
                    (mk(pid), gpu.clone(), alloc)
                })
                .collect();
            drop(
                store
                    .adopt_completed_macro_gated_with_diagnostics(
                        &rows,
                        &[1, 2, 3, 4],
                        None,
                        Some(64),
                        true,
                        || Ok(()),
                        |_| {},
                        None,
                    )
                    .await
                    .unwrap(),
            );
            for pid in 1u64..=4 {
                drop(store.copy(&mk(pid), &gpu, &host).await.unwrap());
            }
            let scope = macro_page::MacroScope {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                anchor_location: gpu.location.clone(),
            };
            // While a macro eviction reservation is armed, fine pages MUST stay
            // protected from concurrent `evict_if_backed` / `ReclaimCursor` callers.
            let _pending = store.macro_directory().begin_evict_block(&scope, 4).expect("armed");
            assert!(
                store.evict_if_backed(&mk(4), &gpu).await.is_err(),
                "concurrent evict_if_backed must not steal fine pages while macro eviction is armed"
            );
            store.macro_directory().abort_evict_block(&scope, 4);

            // Even if one member is already absent from the pool, both
            // `macro_coherent_offload_candidates` and `evict_macro_block(backed_only=true)`
            // must still retire all remaining resident backed pages cleanly instead of wedging.
            store.evict(&mk(4), &gpu).await.unwrap();
            assert_eq!(backend.pool_usage(&gpu.location).unwrap().available, 1);
            let cands = store.macro_coherent_offload_candidates(&gpu, &host, None, None, true, 4);
            assert_eq!(cands.len(), 1, "ready_to_retire must still trigger when remaining resident pages are backed");
            let freed = store
                .evict_macro_block(&scope, 4, &Default::default(), true)
                .await
                .expect("macro eviction must recover cleanly when one fine member is already absent");
            assert_eq!(freed, 3);
            assert_eq!(backend.pool_usage(&gpu.location).unwrap().available, 4);
            assert!(store.macro_directory().get_block(&scope, 4).is_none());
        })
    }

    #[test]
    fn macro_eviction_retires_protected_pages_only_when_backed() {
        omni_native_runtime::task::block_on(async {
            let backend = Arc::new(LocalTransport::default());
            let gpu_loc = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "gpu".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            };
            let host_loc = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "host".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            };
            backend.register_location(gpu_loc.clone(), 4, 64).unwrap();
            backend.register_location(host_loc.clone(), 4, 64).unwrap();
            let store = Arc::new(ReplicaStore::new(backend.clone()));
            store.set_macro_page_policy(macro_page::MacroPagePolicy::with_macro_pages(4).unwrap());
            let gpu = ReplicaKey { layout: "full".into(), location: gpu_loc.clone() };
            let host = ReplicaKey { layout: "full".into(), location: host_loc.clone() };
            let mk = |id| PageIdentity {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                component: "k".into(),
                page_id: id,
            };
            let ids: Vec<PageIdentity> = (1u64..=4).map(mk).collect();
            let allocs = backend.allocate_replicas(&gpu_loc, 64, 4).unwrap();
            let rows: Vec<_> = (1u64..=4)
                .zip(allocs.into_iter())
                .map(|(pid, alloc)| {
                    assert!(matches!(
                        backend.write_replica(&alloc, &[pid as u8; 64]),
                        crate::memory::Completion::Complete
                    ));
                    (mk(pid), gpu.clone(), alloc)
                })
                .collect();
            drop(
                store
                    .adopt_completed_macro_gated_with_diagnostics(
                        &rows,
                        &[1, 2, 3, 4],
                        None,
                        Some(64),
                        true,
                        || Ok(()),
                        |_| {},
                        None,
                    )
                    .await
                    .unwrap(),
            );
            let scope = macro_page::MacroScope {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                anchor_location: gpu.location.clone(),
            };
            // Protect all 4 fine pages (e.g., PD handoff protection).
            let guards = store.protect_existing_pages("handoff", ids.iter()).unwrap();
            assert_eq!(guards.len(), 4);
            // Without a local cold backup, foreground reclaim (`backed_only=false`)
            // MUST NOT retire protected fine pages.
            assert!(
                store
                    .evict_macro_block(&scope, 4, &Default::default(), false)
                    .await
                    .is_err(),
                "unbacked protected macro block must refuse eviction"
            );
            assert_eq!(backend.pool_usage(&gpu.location).unwrap().available, 0);
            // Once a complete local Host backup exists, foreground reclaim
            // (`backed_only=false`) MUST retire the HBM macro block while keeping
            // the Host backup intact.
            for pid in 1u64..=4 {
                drop(store.copy(&mk(pid), &gpu, &host).await.unwrap());
            }
            let freed = store
                .evict_macro_block(&scope, 4, &Default::default(), false)
                .await
                .expect("backed protected macro block must retire cleanly from HBM");
            assert_eq!(freed, 4);
            assert_eq!(backend.pool_usage(&gpu.location).unwrap().available, 4);
            assert_eq!(backend.pool_usage(&host.location).unwrap().available, 0);
            drop(guards);
        })
    }

    #[test]
    fn checkpoint_capacity_eviction_peels_multi_tier_tails_and_preserves_shared_siblings() {
        omni_native_runtime::task::block_on(async {
            let backend = Arc::new(LocalTransport::default());
            let gpu_loc = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "gpu".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            };
            let host_loc = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "host".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            };
            let ckpt0 = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "checkpoint:0:0".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            };
            let ckpt1 = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "checkpoint:0:1".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            };
            backend.register_location(gpu_loc.clone(), 16, 64).unwrap();
            backend.register_location(host_loc.clone(), 32, 64).unwrap();
            backend.register_location(ckpt0.clone(), 2, 64).unwrap();
            backend.register_location(ckpt1.clone(), 2, 64).unwrap();
            backend.bind_aligned_group(&[ckpt0.clone(), ckpt1.clone()]).unwrap();
            let store = Arc::new(ReplicaStore::new(backend.clone()));
            store.set_macro_page_policy(macro_page::MacroPagePolicy::with_macro_pages(4).unwrap());
            let kv_ns = crate::global_param::replicas::prefix_topology::PrefixNamespace::new(
                "kv".into(),
                "r".into(),
                "s".into(),
            );
            let gpu = ReplicaKey { layout: "full".into(), location: gpu_loc.clone() };
            let host = ReplicaKey { layout: "full".into(), location: host_loc.clone() };
            let ckpt_k0 = ReplicaKey { layout: "full".into(), location: ckpt0.clone() };
            let ckpt_k1 = ReplicaKey { layout: "full".into(), location: ckpt1.clone() };
            let mk_kv = |id| PageIdentity {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                component: "k".into(),
                page_id: id,
            };
            let mk_ckpt = |comp: &str, id| PageIdentity {
                parameter: "ckpt".into(),
                revision: "r".into(),
                schema: "s".into(),
                component: comp.into(),
                page_id: id,
            };
            // Branch A (cold/idle): macro [1, 2, 3, 4] on BOTH GPU and Host + Host tail [5, 6, 7].
            let allocs_a = backend.allocate_replicas(&gpu_loc, 64, 4).unwrap();
            let rows_a: Vec<_> = (1u64..=4)
                .zip(allocs_a.into_iter())
                .map(|(pid, alloc)| (mk_kv(pid), gpu.clone(), alloc))
                .collect();
            drop(
                store
                    .adopt_completed_macro_gated_with_diagnostics(
                        &rows_a,
                        &[1, 2, 3, 4],
                        None,
                        Some(64),
                        true,
                        || Ok(()),
                        |_| {},
                        None,
                    )
                    .await
                    .unwrap(),
            );
            for pid in 1u64..=4 {
                drop(store.copy(&mk_kv(pid), &gpu, &host).await.unwrap());
            }
            let tail_allocs = backend.allocate_replicas(&host_loc, 64, 3).unwrap();
            let tail_rows: Vec<_> = [5u64, 6, 7]
                .into_iter()
                .zip(tail_allocs.into_iter())
                .map(|(pid, alloc)| (mk_kv(pid), host.clone(), alloc))
                .collect();
            drop(store.adopt_completed(&tail_rows, || {}).await.unwrap());
            store.prefix_topology().register_sequence(&kv_ns, &[1, 2, 3, 4, 5, 6, 7]);
            // Aligned 2-field boundary checkpoint C_A attached to macro 4 (refcount = 2: GPU + Host).
            let ca_allocs = backend
                .allocate_aligned_group(&[(ckpt0.clone(), 64, 1), (ckpt1.clone(), 64, 1)])
                .unwrap();
            let ca_rows = vec![
                (mk_ckpt("c0", 100), ckpt_k0.clone(), ca_allocs[0][0].clone()),
                (mk_ckpt("c1", 100), ckpt_k1.clone(), ca_allocs[1][0].clone()),
            ];
            drop(store.adopt_completed(&ca_rows, || {}).await.unwrap());
            let kv_macro_ns = macro_page::MacroNamespace::from_page(&mk_kv(4));
            store.macro_directory().attach_boundary_checkpoint(
                &kv_macro_ns,
                4,
                vec![
                    (mk_ckpt("c0", 100), ckpt_k0.clone()),
                    (mk_ckpt("c1", 100), ckpt_k1.clone()),
                ],
            );

            // Branch B (shared prefix [1, 2], active/leased): macro [1, 2, 20, 21] on Host + checkpoint C_B.
            let allocs_b = backend.allocate_replicas(&host_loc, 64, 2).unwrap();
            let rows_b = vec![
                (mk_kv(20), host.clone(), allocs_b[0].clone()),
                (mk_kv(21), host.clone(), allocs_b[1].clone()),
            ];
            drop(
                store
                    .adopt_completed_macro_gated_with_diagnostics(
                        &rows_b,
                        &[1, 2, 20, 21],
                        None,
                        Some(64),
                        true,
                        || Ok(()),
                        |_| {},
                        None,
                    )
                    .await
                    .unwrap(),
            );
            store.prefix_topology().register_sequence(&kv_ns, &[1, 2, 20, 21]);
            let cb_allocs = backend
                .allocate_aligned_group(&[(ckpt0.clone(), 64, 1), (ckpt1.clone(), 64, 1)])
                .unwrap();
            let cb_rows = vec![
                (mk_ckpt("c0", 200), ckpt_k0.clone(), cb_allocs[0][0].clone()),
                (mk_ckpt("c1", 200), ckpt_k1.clone(), cb_allocs[1][0].clone()),
            ];
            let cb_lease = store.adopt_completed(&cb_rows, || {}).await.unwrap();
            store.macro_directory().attach_boundary_checkpoint(
                &kv_macro_ns,
                21,
                vec![
                    (mk_ckpt("c0", 200), ckpt_k0.clone()),
                    (mk_ckpt("c1", 200), ckpt_k1.clone()),
                ],
            );
            // Keep Branch B actively leased so only Branch A may be reclaimed.
            let b_lease = store.acquire(&mk_kv(21), &host).unwrap();
            assert_eq!(backend.pool_usage(&ckpt0).unwrap().available, 0);
            assert_eq!(backend.pool_usage(&ckpt1).unwrap().available, 0);
            assert_eq!(store.macro_directory().checkpoint_refcount(&mk_ckpt("c0", 100), &ckpt_k0), 2);

            // backed_only=true on a terminal checkpoint pool must not thrash GPU KV.
            let backed_freed = store
                .evict_macro_blocks_for_capacity(&ckpt0, 1, &Default::default(), true)
                .await;
            assert_eq!(backed_freed, 0);
            assert_eq!(backend.pool_usage(&gpu_loc).unwrap().available, 12);

            // Foreground checkpoint reclaim (`backed_only=false`) must peel Host tail
            // [5, 6, 7], unmount BOTH GPU and Host mounts of macro 4, free C_A across
            // both aligned checkpoint pools, and keep shared prefix [1, 2] + Branch B
            // + C_B completely intact.
            let freed = store
                .evict_macro_blocks_for_capacity(&ckpt0, 1, &Default::default(), false)
                .await;
            assert_eq!(freed, 1);
            assert_eq!(backend.pool_usage(&ckpt0).unwrap().available, 1);
            assert_eq!(backend.pool_usage(&ckpt1).unwrap().available, 1);
            assert_eq!(backend.pool_usage(&gpu_loc).unwrap().available, 16);
            // Host retains shared [1, 2] + Branch B private [20, 21] = 4 pages used (28 available).
            assert_eq!(backend.pool_usage(&host_loc).unwrap().available, 28);
            assert!(store.acquire(&mk_kv(1), &host).is_ok());
            assert!(store.acquire(&mk_kv(2), &host).is_ok());
            assert!(store.acquire(&mk_kv(20), &host).is_ok());
            assert!(store.acquire(&mk_kv(3), &host).is_err());
            assert!(store.acquire(&mk_kv(5), &host).is_err());
            assert!(store.acquire(&mk_ckpt("c0", 100), &ckpt_k0).is_err());
            assert!(store.acquire(&mk_ckpt("c0", 200), &ckpt_k0).is_ok());
            drop(b_lease);
            drop(cb_lease);
        })
    }

    #[test]
    fn multinode_split_dcp_falls_back_to_fine_page_publication_instead_of_partial_macro() {
        omni_native_runtime::task::block_on(async {
            use crate::service::models::PageStripe;
            let backend = Arc::new(LocalTransport::default());
            // Simulate Node 1 of a 2-node DCP=4 single-DP instance: locally registers
            // ONLY stripes 2 and 3 (missing stripes 0 and 1 which live on Node 0).
            let mk_key = |pool: &str| ReplicaKey {
                layout: "kv_full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: pool.into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            let dcp2 = mk_key("gpu_dcp2");
            let dcp3 = mk_key("gpu_dcp3");
            backend.register_location(dcp2.location.clone(), 8, 8).unwrap();
            backend.register_location(dcp3.location.clone(), 8, 8).unwrap();
            let meta = Arc::new(RecordingMetadata::default());
            let store = ReplicaStore::with_metadata(backend.clone(), Some(meta.clone()));
            store.set_macro_page_policy(macro_page::MacroPagePolicy::with_macro_pages(4).unwrap());
            store.register_target_page_stripe(&dcp2, PageStripe { stride: 4, first: 2 });
            store.register_target_page_stripe(&dcp3, PageStripe { stride: 4, first: 3 });
            assert!(!store.has_complete_local_stripes_for(&dcp2));
            assert!(!store.has_complete_local_stripes_for(&dcp3));

            let mk = |pid: u64| PageIdentity {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                component: "k".into(),
                page_id: pid,
            };
            let a2 = backend.allocate_replicas(&dcp2.location, 8, 1).unwrap();
            let a3 = backend.allocate_replicas(&dcp3.location, 8, 1).unwrap();
            for a in a2.iter().chain(a3.iter()) {
                assert!(matches!(backend.write_replica(a, &[5u8; 8]), Completion::Complete));
            }
            let rows = vec![
                (mk(12), dcp2.clone(), a2[0].clone()),
                (mk(13), dcp3.clone(), a3[0].clone()),
            ];
            let _leases = store
                .adopt_completed_macro_striped_gated_with_diagnostics(
                    &rows,
                    &[13],
                    None,
                    Some(64),
                    Some(1),
                    true,
                    || Ok(()),
                    |_| {},
                    None,
                )
                .await
                .unwrap();
            let mut published = meta.published.lock().clone();
            published.sort();
            assert_eq!(
                published,
                vec![(12, "gpu_dcp2".into()), (13, "gpu_dcp3".into())],
                "multi-node split-DCP must publish every local fine stripe to Redis instead of advertising a broken single-node macro boundary"
            );
            assert!(store.should_publish_fine_replica_to_metadata_for_target(&mk(12), &dcp2, None));
            assert!(store.should_publish_fine_replica_to_metadata_for_target(&mk(13), &dcp3, None));
            let ns = macro_page::MacroNamespace::from_page(&mk(13));
            assert!(!store.macro_directory().is_macro_boundary_id(&ns, 13));
        })
    }

    #[test]
    fn out_of_order_chunked_macro_adoption_defers_boundary_publish_until_all_fine_pages_ready() {
        omni_native_runtime::task::block_on(async {
            let backend = Arc::new(LocalTransport::default());
            let gpu_k = ReplicaKey {
                layout: "kv_full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "gpu_k".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            let gpu_v = ReplicaKey {
                layout: "kv_full".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "gpu_v".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            backend.register_location(gpu_k.location.clone(), 8, 8).unwrap();
            backend.register_location(gpu_v.location.clone(), 8, 8).unwrap();
            backend
                .bind_aligned_group(&[gpu_k.location.clone(), gpu_v.location.clone()])
                .unwrap();
            let meta = Arc::new(RecordingMetadata::default());
            let store = ReplicaStore::with_metadata(backend.clone(), Some(meta.clone()));
            store.set_macro_page_policy(macro_page::MacroPagePolicy::with_macro_pages(4).unwrap());
            let mk = |comp: &str, pid: u64| PageIdentity {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                component: comp.into(),
                page_id: pid,
            };
            let alloc_chunk = |pids: &[u64]| {
                let reqs = vec![
                    (gpu_k.location.clone(), 8, pids.len()),
                    (gpu_v.location.clone(), 8, pids.len()),
                ];
                let groups = backend.allocate_aligned_group(&reqs).unwrap();
                let mut rows = Vec::with_capacity(pids.len() * 2);
                for (idx, &pid) in pids.iter().enumerate() {
                    assert!(matches!(backend.write_replica(&groups[0][idx], &[pid as u8; 8]), Completion::Complete));
                    assert!(matches!(backend.write_replica(&groups[1][idx], &[pid as u8; 8]), Completion::Complete));
                    rows.push((mk("k", pid), gpu_k.clone(), groups[0][idx].clone()));
                    rows.push((mk("v", pid), gpu_v.clone(), groups[1][idx].clone()));
                }
                rows
            };
            // Adopt second half [3, 4] (containing boundary page 4) BEFORE first half [1, 2].
            let chunk2 = alloc_chunk(&[3, 4]);
            let l2 = store
                .adopt_completed_macro_gated_with_diagnostics(
                    &chunk2,
                    &[1, 2, 3, 4],
                    None,
                    Some(64),
                    true,
                    || Ok(()),
                    |_| {},
                    None,
                )
                .await
                .unwrap();
            assert!(
                meta.published.lock().is_empty(),
                "boundary page 4 must not publish to Redis before prefix chunk [1, 2] is Ready"
            );
            // Now adopt first half [1, 2]: full block [1..=4] mounts and publishes both k & v atomically.
            let chunk1 = alloc_chunk(&[1, 2]);
            let l1 = store
                .adopt_completed_macro_gated_with_diagnostics(
                    &chunk1,
                    &[1, 2, 3, 4],
                    None,
                    Some(64),
                    true,
                    || Ok(()),
                    |_| {},
                    None,
                )
                .await
                .unwrap();
            drop(l1);
            drop(l2);
            let mut published = meta.published.lock().clone();
            published.sort();
            assert_eq!(
                published,
                vec![(4, "gpu_k".into()), (4, "gpu_v".into())],
                "completed out-of-order macro block must publish all aligned components atomically"
            );
            let anchor_loc = gpu_k.location.clone().min(gpu_v.location.clone());
            let scope = macro_page::MacroScope {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                anchor_location: anchor_loc,
            };
            let blk = store.macro_directory().get_block(&scope, 4).expect("macro block mounted");
            assert!(blk.published, "mounted macro block must reflect published boundary");
        })
    }
}
