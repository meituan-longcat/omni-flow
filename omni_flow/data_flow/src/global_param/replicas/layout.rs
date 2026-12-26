//! Typed physical layout registration and execution use the original immutable
//! replica catalog; transformed bytes are real pool-backed replicas.
use super::*;
use crate::core::layout::{LayoutSpec,LayoutLimits};
use std::collections::{BTreeMap,BTreeSet};
pub(super) async fn verify_transfer_copies(transport:&Arc<dyn Transport>,
    copies:&[(crate::memory::Allocation,crate::memory::Allocation)])->Result<()> {
    if !crate::memory::verify_remote_bytes() || copies.is_empty() {return Ok(());}
    let transport=transport.clone();
    let copies=copies.to_vec();
    omni_native_runtime::io::submit_blocking(move || {
        for (source,target) in copies {
            if transport.read_replica(&source)?!=transport.read_replica(&target)? {
                eprintln!("[ERROR] remote staging copy integrity mismatch");
                return Err(DataFlowError::Invalid("remote staging copy integrity mismatch".into()));
            }
        }
        Ok(())
    })?.await.ok_or_else(||DataFlowError::Quarantined("staging copy readback completion lost".into()))?
}
pub(super) async fn verify_transfer_copies_bounded(transport:&Arc<dyn Transport>,
    copies:&[(crate::memory::Allocation,crate::memory::Allocation,usize)])->Result<()> {
    if !crate::memory::verify_remote_bytes() || copies.is_empty() {return Ok(());}
    let transport=transport.clone();
    let copies=copies.to_vec();
    omni_native_runtime::io::submit_blocking(move || {
        for (source,target,bytes) in copies {
            let src = transport.read_replica(&source)?;
            let dst = transport.read_replica(&target)?;
            if src.get(..bytes) != dst.get(..bytes) {
                eprintln!("[ERROR] remote staging bounded copy integrity mismatch");
                return Err(DataFlowError::Invalid("remote staging copy integrity mismatch".into()));
            }
        }
        Ok(())
    })?.await.ok_or_else(||DataFlowError::Quarantined("staging copy readback completion lost".into()))?
}
pub(super) async fn verify_transfer_copies_to_packed(transport:&Arc<dyn Transport>,
    target:&crate::memory::Allocation, copies:&[(crate::memory::Allocation,usize,usize)])->Result<()> {
    if !crate::memory::verify_remote_bytes() || copies.is_empty() {return Ok(());}
    let transport=transport.clone();
    let target=target.clone();
    let copies=copies.to_vec();
    omni_native_runtime::io::submit_blocking(move || {
        let dst = transport.read_replica(&target)?;
        for (source, target_offset, bytes) in copies {
            let src = transport.read_replica(&source)?;
            if src.get(..bytes) != dst.get(target_offset..target_offset + bytes) {
                eprintln!("[ERROR] remote packed staging copy integrity mismatch");
                return Err(DataFlowError::Invalid("remote staging copy integrity mismatch".into()));
            }
        }
        Ok(())
    })?.await.ok_or_else(||DataFlowError::Quarantined("packed staging copy readback completion lost".into()))?
}
pub(super) async fn verify_transfer_copies_sliced(
    transport: &Arc<dyn Transport>,
    copies: &[(crate::memory::Allocation, usize, crate::memory::Allocation, usize, usize)],
) -> Result<()> {
    if !crate::memory::verify_remote_bytes() || copies.is_empty() {
        return Ok(());
    }
    let transport = transport.clone();
    let copies = copies.to_vec();
    omni_native_runtime::io::submit_blocking(move || {
        let mut src_cache: std::collections::HashMap<(crate::memory::Location, u32, u64), Vec<u8>> =
            std::collections::HashMap::new();
        for (source, src_off, target, dst_off, bytes) in copies {
            let key = (source.location.clone(), source.slot, source.generation);
            if !src_cache.contains_key(&key) {
                src_cache.insert(key.clone(), transport.read_replica(&source)?);
            }
            let src = &src_cache[&key];
            let dst = transport.read_replica(&target)?;
            if src.get(src_off..src_off + bytes) != dst.get(dst_off..dst_off + bytes) {
                eprintln!("[ERROR] remote sliced staging copy integrity mismatch");
                return Err(DataFlowError::Invalid("remote staging copy integrity mismatch".into()));
            }
        }
        Ok(())
    })?.await.ok_or_else(|| DataFlowError::Quarantined("sliced staging copy readback completion lost".into()))?
}
fn cover<T:Ord+Clone>(needed:&BTreeSet<T>,sets:&[BTreeSet<T>],used:&mut BTreeSet<T>,selected:&mut Vec<usize>,budget:&mut usize)->bool {
    if *budget==0 {return false;}*budget-=1;
    let Some(atom)=needed.iter().find(|atom|!used.contains(*atom)).cloned() else {return true;};
    for (index,set) in sets.iter().enumerate() {
        if !set.contains(&atom) || !set.is_disjoint(used) {continue;}
        used.extend(set.iter().cloned());selected.push(index);
        if cover(needed,sets,used,selected,budget) {return true;}
        selected.pop();for atom in set {used.remove(atom);}
    }false
}
#[derive(Clone,serde::Serialize,serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReshardRequest {pub sources:Vec<(PageIdentity,ReplicaKey)>,pub targets:Vec<(PageIdentity,ReplicaKey)>}
pub(super) fn limits()->LayoutLimits {LayoutLimits {max_atoms:65536,max_shards:256,max_page_bytes:1024*1024*1024,
    max_copy_steps:64*1024*1024,max_batch_pages:crate::global_param::limits::REMOTE_SOURCE_MAX_PAGES,max_batch_bytes:2*1024*1024*1024}}
impl ReplicaStore {
    /// Fetch unknown physical layouts once per (resource, layout, component),
    /// never once per token page. Reuse the existing bounded immutable registry.
    pub async fn ensure_source_layouts(&self,pages:&[(&PageIdentity,&[crate::global_param::metadata::redis::PublishedReplica])])->Result<()> {
        let Some(metadata)=&self.metadata else {return Ok(());};
        let mut missing=std::collections::BTreeSet::new();
        {
            let layouts=self.layouts.read();
            let mut checked:std::collections::HashSet<(&str,&str),ahash::RandomState>=std::collections::HashSet::default();
            for (page,sources) in pages {
                for source in *sources {
                    let pair=(source.layout.as_str(),page.component.as_ref());
                    if !checked.insert(pair) {continue;}
                    if source.layout.is_empty() || page.component.is_empty() {
                        return Err(DataFlowError::Invalid("layout/component identity".into()));
                    }
                    let present = layouts
                        .get(source.layout.as_str())
                        .is_some_and(|by_comp| by_comp.contains_key(page.component.as_ref()));
                    if !present {
                        let mut identity=(*page).clone();identity.page_id=0;
                        missing.insert((identity,source.layout.clone()));
                        if missing.len()>4096 {return Err(DataFlowError::Exhausted("source layout query count".into()));}
                    }
                }
            }
        }
        if missing.is_empty() {return Ok(());}
        let queries=missing.into_iter().collect::<Vec<_>>();
        let specs=metadata.typed_layouts(&queries).await?;
        for ((page,layout),spec) in queries.into_iter().zip(specs) {
            if let Some(spec)=spec {self.register_component_layout(layout,page.component.to_string(),spec)?;}
        }
        Ok(())
    }

    pub(crate) async fn bind_materialization_layout(&self,sources:Vec<LayoutSpec>,target:LayoutSpec)->Result<crate::core::layout::BoundPlan> {
        use crate::core::layout::ShardSpec;
        let sources=sources.into_iter().enumerate().map(|(i,layout)|ShardSpec {id:format!("s{i}"),layout,peer:None,replica_group:None}).collect();
        let targets=vec![ShardSpec {id:"target".into(),layout:target,peer:None,replica_group:None}];
        self.bind_layout_projection(sources,targets).await
    }
    /// Shared immutable geometry cache for materialization and registered
    /// multi-machine layouts. A bound plan still grants no physical access.
    pub(crate) async fn bind_layout_projection(&self,sources:Vec<crate::core::layout::ShardSpec>,targets:Vec<crate::core::layout::ShardSpec>)->Result<crate::core::layout::BoundPlan> {
        use crate::core::layout::{PlanCache,PlanCacheLimits,PlanLookup};
        let available=sources.iter().map(|source|source.id.clone()).collect();
        let cache=self.layout_plans.get_or_init(||PlanCache::new_projection(limits(),PlanCacheLimits {entries:512,max_builds:64,max_tickets:512,max_key_bytes:1024*1024}).expect("fixed valid layout cache limits"));
        let plan=match cache.request(sources,targets).map_err(|e|DataFlowError::Invalid(e.to_string()))? {
            PlanLookup::Ready(plan)=>plan,PlanLookup::Build(build)=>build.run().map_err(|e|DataFlowError::Invalid(e.to_string()))?,
            PlanLookup::Pending(ticket)=>ticket.wait().await.map_err(|e|DataFlowError::Invalid(e.to_string()))?,
        };
        plan.bind_sources(&available).map_err(|e|DataFlowError::Invalid(e.to_string()))
    }
    pub(crate) fn transform_materialization(&self,plan:&crate::core::layout::BoundPlan,pages:&[crate::memory::LayoutPage])->Completion {
        let mut guards = self.begin_local_copy_guards(
            pages.iter().flat_map(|page| page.sources.values().map(|alloc| (&alloc.location, alloc.bytes)))
        );
        let slots_per_page = pages
            .iter()
            .map(|page| page.sources.len().saturating_add(page.targets.len()))
            .max()
            .unwrap_or(1)
            .max(1);
        let max_pages = (crate::memory::MAX_PIN_SLOTS / slots_per_page)
            .clamp(1, crate::global_param::limits::REMOTE_SOURCE_MAX_PAGES);
        if pages.len() <= max_pages {
            let outcome = self.transport.transform_replicas(plan, pages);
            if matches!(outcome, Completion::Complete) {
                for guard in &mut guards { guard.mark_completed(); }
            }
            return outcome;
        }
        for chunk in pages.chunks(max_pages) {
            let outcome = self.transport.transform_replicas(plan, chunk);
            if !matches!(outcome, Completion::Complete) {
                return outcome;
            }
        }
        for guard in &mut guards { guard.mark_completed(); }
        Completion::Complete
    }
    pub(crate) async fn execute_copy_waves(
        &self,
        copies: &[(Allocation, Allocation)],
    ) -> Result<()> {
        for wave in copies.chunks(128) {
            match self.copy_allocations(wave).await {
                Completion::Complete => {}
                Completion::FailedSafe(reason) => return Err(DataFlowError::Transfer(reason)),
                Completion::Unavailable(ticket) => return Err(DataFlowError::DeviceCapacity(ticket)),
                Completion::Unknown(reason) => return Err(DataFlowError::Quarantined(reason)),
            }
            self.verify_materialization_copies(wave).await?;
        }
        Ok(())
    }
    pub(crate) async fn execute_layout_transform_waves(
        &self,
        plan: &crate::core::layout::BoundPlan,
        pages: &[crate::memory::LayoutPage],
    ) -> Result<()> {
        for wave in pages.chunks(128) {
            match self.transform_materialization(plan, wave) {
                Completion::Complete => {}
                Completion::FailedSafe(reason) => return Err(DataFlowError::Transfer(reason)),
                Completion::Unavailable(ticket) => return Err(DataFlowError::DeviceCapacity(ticket)),
                Completion::Unknown(reason) => return Err(DataFlowError::Quarantined(reason)),
            }
            self.verify_materialization_layout(plan, wave).await?;
        }
        Ok(())
    }
    pub(crate) fn transform_packed_materialization(&self,plan:&crate::core::layout::BoundPlan,pages:&[crate::memory::PackedLayoutPage])->Completion {
        let mut guards = self.begin_local_copy_guards(
            pages.iter().flat_map(|page| page.sources.values().map(|span| (&span.allocation.location, span.bytes)))
        );
        let slots_per_page = pages
            .iter()
            .map(|page| page.sources.len().saturating_add(page.targets.len()))
            .max()
            .unwrap_or(1)
            .max(1);
        let max_pages = (crate::memory::MAX_PIN_SLOTS / slots_per_page)
            .clamp(1, crate::global_param::limits::REMOTE_SOURCE_MAX_PAGES);
        if pages.len() <= max_pages {
            let outcome = self.transport.transform_packed_replicas(plan, pages);
            if matches!(outcome, Completion::Complete) {
                for guard in &mut guards { guard.mark_completed(); }
            }
            return outcome;
        }
        for chunk in pages.chunks(max_pages) {
            let outcome = self.transport.transform_packed_replicas(plan, chunk);
            if !matches!(outcome, Completion::Complete) {
                return outcome;
            }
        }
        for guard in &mut guards { guard.mark_completed(); }
        Completion::Complete
    }
    pub(crate) async fn verify_packed_materialization_layout(&self,plan:&crate::core::layout::BoundPlan,pages:&[crate::memory::PackedLayoutPage])->Result<()> {
        if !crate::memory::verify_remote_bytes() || pages.is_empty() {return Ok(());}
        let transport=self.transport.clone();
        let batch:Vec<(Vec<(String,Allocation,usize,usize)>,Vec<(String,Allocation,usize,usize)>)>=pages.iter().map(|page| (
            page.sources.iter().map(|(id,span)|(id.clone(),span.allocation.clone(),span.offset,span.bytes)).collect(),
            page.targets.iter().map(|(id,span)|(id.clone(),span.allocation.clone(),span.offset,span.bytes)).collect(),
        )).collect();
        let cache=omni_native_runtime::io::submit_blocking(move || {
            let mut cache:std::collections::HashMap<(crate::memory::Location,u32,u64),Vec<u8>>=std::collections::HashMap::new();
            for (src_rows,dst_rows) in &batch {
                for (_,allocation,_,_) in src_rows.iter().chain(dst_rows.iter()) {
                    let key=(allocation.location.clone(),allocation.slot,allocation.generation);
                    if !cache.contains_key(&key) {
                        cache.insert(key,transport.read_replica(allocation)?);
                    }
                }
            }
            Ok::<_,DataFlowError>(cache)
        })?.await.ok_or_else(||DataFlowError::Quarantined("packed layout readback completion lost".into()))??;
        for page in pages {
            let mut sources=BTreeMap::new();
            for (id,span) in &page.sources {
                let full=&cache[&(span.allocation.location.clone(),span.allocation.slot,span.allocation.generation)];
                sources.insert(id.clone(),&full[span.offset..span.offset+span.bytes]);
            }
            let mut expected=BTreeMap::new();
            for (id,span) in &page.targets {
                expected.insert(id.clone(),vec![0u8;span.bytes]);
            }
            {
                let mut targets=expected.iter_mut().map(|(id,bytes)|(id.clone(),bytes.as_mut_slice())).collect();
                plan.execute_host(&sources,&mut targets).map_err(|error|DataFlowError::Invalid(error.to_string()))?;
            }
            for (id,span) in &page.targets {
                let full=&cache[&(span.allocation.location.clone(),span.allocation.slot,span.allocation.generation)];
                if expected[id].as_slice()!=&full[span.offset..span.offset+span.bytes] {
                    return Err(DataFlowError::Invalid("remote packed layout integrity mismatch against Host reference".into()));
                }
            }
        }
        if !pages.is_empty() {
            let record=serde_json::json!({"event":"omni_flow.layout_integrity","status":"success","pages":pages.len(),"packed":true});
            use std::io::Write;
            let _=std::io::stderr().write_all(format!("[TRANSFER-DIAG] {record}\n").as_bytes());
        }
        Ok(())
    }

    pub(crate) async fn verify_materialization_layout(&self,plan:&crate::core::layout::BoundPlan,pages:&[crate::memory::LayoutPage])->Result<()> {
        if !crate::memory::verify_remote_bytes() {return Ok(());}
        for page in pages {
            let transport=self.transport.clone();
            let sources=page.sources.clone();
            let targets=page.targets.clone();
            // The transform has drained and its unpublished allocations stay
            // owned by the caller until the independently pinned readbacks join.
            let (source_bytes,target_bytes)=omni_native_runtime::io::submit_blocking(move || {
                let read=|allocations:BTreeMap<String,crate::memory::Allocation>| allocations.into_iter()
                    .map(|(id,allocation)| Ok((id,transport.read_replica(&allocation)?))).collect::<Result<BTreeMap<_,_>>>();
                Ok::<_,DataFlowError>((read(sources)?,read(targets)?))
            })?.await.ok_or_else(||DataFlowError::Quarantined("layout readback completion lost".into()))??;
            let sources=source_bytes.iter().map(|(id,bytes)|(id.clone(),bytes.as_slice())).collect();
            // Only logical bytes written by the plan have a defined value.
            let mut expected=target_bytes.clone();
            let mut targets=expected.iter_mut().map(|(id,bytes)|(id.clone(),bytes.as_mut_slice())).collect();
            plan.execute_host(&sources,&mut targets).map_err(|error|DataFlowError::Invalid(error.to_string()))?;
            if expected!=target_bytes {
                eprintln!("[ERROR] remote layout integrity mismatch against Host reference");
                return Err(DataFlowError::Invalid("remote layout integrity mismatch against Host reference".into()));
            }
        }
        if !pages.is_empty() {
            let record=serde_json::json!({"event":"omni_flow.layout_integrity","status":"success","pages":pages.len()});
            use std::io::Write;
            let _=std::io::stderr().write_all(format!("[TRANSFER-DIAG] {record}\n").as_bytes());
        }
        Ok(())
    }

    pub(crate) async fn verify_materialization_copies(&self,copies:&[(crate::memory::Allocation,crate::memory::Allocation)])->Result<()> {
        verify_transfer_copies(&self.transport,copies).await
    }
    pub(crate) async fn verify_materialization_copies_bounded(&self,copies:&[(crate::memory::Allocation,crate::memory::Allocation,usize)])->Result<()> {
        verify_transfer_copies_bounded(&self.transport,copies).await
    }
    pub(crate) async fn verify_materialization_copies_sliced(&self,copies:&[(crate::memory::Allocation,usize,crate::memory::Allocation,usize,usize)])->Result<()> {
        verify_transfer_copies_sliced(&self.transport,copies).await
    }
    pub(crate) async fn execute_packed_layout_transform_waves(
        &self,
        plan: &crate::core::layout::BoundPlan,
        pages: &[crate::memory::PackedLayoutPage],
    ) -> Result<()> {
        for wave in pages.chunks(128) {
            match self.transform_packed_materialization(plan, wave) {
                Completion::Complete => {}
                Completion::FailedSafe(reason) => return Err(DataFlowError::Transfer(reason)),
                Completion::Unavailable(ticket) => return Err(DataFlowError::DeviceCapacity(ticket)),
                Completion::Unknown(reason) => return Err(DataFlowError::Quarantined(reason)),
            }
            self.verify_packed_materialization_layout(plan, wave).await?;
        }
        Ok(())
    }
    pub(crate) async fn verify_materialization_copies_to_packed(&self, target:&crate::memory::Allocation, copies:&[(crate::memory::Allocation,usize,usize)])->Result<()> {
        verify_transfer_copies_to_packed(&self.transport, target, copies).await
    }

    /// Choose an explicit complete source set against the target's registered
    /// atoms. Metadata reader acquisition remains the caller's exact-snapshot
    /// responsibility; no descriptor becomes a physical capability here.
    pub fn select_reshard_sources(&self,page:&PageIdentity,target:&ReplicaKey,candidates:&[crate::global_param::metadata::redis::PublishedReplica])->Result<Option<Vec<crate::global_param::metadata::redis::PublishedReplica>>> {
        self.select_reshard_sources_with_explore(page, target, candidates, None)
    }
    pub(crate) fn select_reshard_sources_with_explore(
        &self,
        page:&PageIdentity,
        target:&ReplicaKey,
        candidates:&[crate::global_param::metadata::redis::PublishedReplica],
        explore_tier: Option<crate::global_param::tier_cost::SourceTier>,
    )->Result<Option<Vec<crate::global_param::metadata::redis::PublishedReplica>>> {
        use crate::core::layout::{ReshardPlan,ShardSpec,Peer};
        if candidates.len()>256 {return Err(DataFlowError::Invalid("reshard candidate bound".into()));}
        if candidates.is_empty() {return Ok(None);}
        let target_layout=match self.compiled_component_layout(&target.layout,&page.component) {Ok(layout)=>layout,Err(DataFlowError::NotFound(_))=>return Ok(None),Err(e)=>return Err(e)};
        let target_spec=target_layout.spec();
        let may_match_self = candidates.iter().any(|descriptor| {
            descriptor.provider == target.location.endpoint && descriptor.layout == target.layout
        });
        let self_identity = if may_match_self {
            Some(self.cached_replica_id_and_epoch(target)?)
        } else {
            None
        };
        let is_self_target = |descriptor: &crate::global_param::metadata::redis::PublishedReplica| -> bool {
            let Some((target_id, target_epoch)) = self_identity.as_ref() else {
                return false;
            };
            descriptor.id == *target_id
                && descriptor.provider == target.location.endpoint
                && descriptor.epoch == target_epoch.as_ref()
                && descriptor.layout == target.layout
        };
        let match_policy = self.match_policy_for(&page.parameter);
        let cost_cfg = match_policy.prefix_cost;
        let mut filtered_candidates: Vec<&crate::global_param::metadata::redis::PublishedReplica> = candidates
            .iter()
            .filter(|descriptor| !is_self_target(descriptor))
            .filter(|descriptor| {
                if !cost_cfg.enabled || match_policy.require_complete {
                    return true;
                }
                let tier = self.source_tier_cache.classify(descriptor, target);
                cost_cfg.is_tier_enabled(tier)
            })
            .collect();
        if filtered_candidates.is_empty() {return Ok(None);}
        // Rank equivalent candidates deterministically by 6-tier transfer cost
        // (LocalDevice / LocalHost / RemoteDevice / RemoteHost / LocalFile / RemoteFile)
        // while preserving original order on equal cost.
        if filtered_candidates.len() > 1 {
            let target_bytes = target_layout.bytes();
            filtered_candidates.sort_by_key(|descriptor| {
                self.source_tier_cache.rank_key_with_runtime_and_explore_bytes(
                    descriptor,
                    target,
                    &cost_cfg,
                    &self.tier_cost_tracker,
                    explore_tier,
                    Some(target_bytes),
                )
            });
        }
        for descriptor in &filtered_candidates {
            let Ok(bytes) = descriptor.bytes.parse::<u64>() else { continue; };
            if bytes != target_layout.bytes() { continue; }
            if descriptor.layout == target.layout {
                if descriptor.epoch.parse::<u64>().is_err() {
                    return Err(DataFlowError::Invalid("reshard source epoch".into()));
                }
                return Ok(Some(vec![(*descriptor).clone()]));
            }
            if let Ok(source_layout) = self.compiled_component_layout(&descriptor.layout, &page.component) {
                if source_layout.semantic_digest() == target_layout.semantic_digest()
                    && source_layout.spec().tensor == target_spec.tensor
                    && source_layout.bytes() == target_layout.bytes()
                {
                    if descriptor.epoch.parse::<u64>().is_err() {
                        return Err(DataFlowError::Invalid("reshard source epoch".into()));
                    }
                    return Ok(Some(vec![(*descriptor).clone()]));
                }
            }
        }
        let mut candidates_with_layouts=Vec::new();let mut candidate_atoms=0usize;
        let layout_epoch=self.layout_count.load(std::sync::atomic::Ordering::Acquire);
        let mut cache_key_candidates=Vec::with_capacity(filtered_candidates.len());
        let mut resolved_layouts:Vec<Option<Arc<crate::core::layout::Layout>>>=Vec::with_capacity(filtered_candidates.len());
        let mut valid_epochs=true;
        {
            let layouts_guard = self.layouts.read();
            for descriptor in &filtered_candidates {
                if descriptor.epoch.parse::<u64>().is_err() {valid_epochs=false;}
                let bytes=descriptor.bytes.parse::<u64>().unwrap_or(u64::MAX);
                let compiled = layouts_guard
                    .get(descriptor.layout.as_str())
                    .and_then(|by_comp| {
                        by_comp
                            .get(page.component.as_ref())
                            .or_else(|| by_comp.get(""))
                            .cloned()
                    });
                let compiled_ptr = compiled
                    .as_ref()
                    .map_or(0usize, |layout| Arc::as_ptr(layout) as usize);
                cache_key_candidates.push((compiled_ptr, bytes));
                resolved_layouts.push(compiled);
            }
        }
        let cache_key=(Arc::as_ptr(&target_layout) as usize,cache_key_candidates);
        if valid_epochs {
            let guard=self.reshard_selection_cache.read();
            if guard.0==layout_epoch {
                if let Some(cached)=guard.1.get(&cache_key) {
                    return Ok(cached.as_ref().map(|indices|indices.iter().map(|&idx|filtered_candidates[idx].clone()).collect()));
                }
            }
        }
        for ((i,descriptor),compiled) in filtered_candidates.iter().copied().enumerate().zip(resolved_layouts) {
            let Some(layout)=compiled else {continue;};
            let spec=layout.spec();
            if spec.tensor!=target_spec.tensor {continue;}
            if descriptor.bytes.parse::<u64>().ok()!=Some(layout.bytes()) {continue;}
            candidate_atoms=candidate_atoms.checked_add(layout.atoms().count())
                .filter(|count|*count<=limits().max_atoms)
                .ok_or_else(||DataFlowError::Exhausted("reshard source atom budget".into()))?;
            candidates_with_layouts.push((i,descriptor,layout));
        }
        let needed:BTreeSet<_>=target_layout.atoms().cloned().collect();
        let mut sources=Vec::new();let mut descriptors=HashMap::new();let mut sets=Vec::new();let mut atoms=0usize;
        for (i,descriptor,layout) in candidates_with_layouts {
            let set:BTreeSet<_>=layout.atoms().cloned().collect();
            atoms=atoms.checked_add(set.len()).filter(|n|*n<=limits().max_atoms).ok_or_else(||DataFlowError::Exhausted("reshard source atom budget".into()))?;sets.push(set);
            let epoch=descriptor.epoch.parse::<u64>().map_err(|_|DataFlowError::Invalid("reshard source epoch".into()))?;let id=format!("s{i}");
            sources.push(ShardSpec {id:id.clone(),layout:layout.spec().clone(),peer:Some(Peer {endpoint:descriptor.provider.clone(),boot_epoch:epoch}),replica_group:Some(format!("{:x?}",layout.semantic_digest()))});
            descriptors.insert(id,descriptor.clone());
        }
        if sources.is_empty() {return Ok(None);}
        // Different complete TP alternatives can overlap. Select one disjoint
        // exact cover; do not reject a TP1 replica merely because TP2 is also
        // present, and do not combine partially overlapping fragments.
        let mut selected=Vec::new();let mut budget=4096;
        if !cover(&needed,&sets,&mut BTreeSet::new(),&mut selected,&mut budget) {
            return if budget==0 {Err(DataFlowError::Exhausted("reshard source selection budget".into()))} else {
                if valid_epochs {
                    let mut guard=self.reshard_selection_cache.write();
                    if guard.0!=layout_epoch {guard.0=layout_epoch;guard.1.clear();}
                    if guard.1.len()>=4096 {guard.1.clear();}
                    guard.1.insert(cache_key,None);
                }
                Ok(None)
            };
        }
        let chosen:Vec<_>=selected.into_iter().map(|index|sources[index].clone()).collect();
        let available=chosen.iter().map(|source|source.id.clone()).collect();
        let plan=match ReshardPlan::build_projection(chosen,vec![ShardSpec {id:"target".into(),layout:target_spec.clone(),peer:None,replica_group:None}],limits()) {Ok(plan)=>plan,Err(_)=>return Ok(None)};
        let bound=plan.bind_sources(&available).map_err(|e|DataFlowError::Invalid(e.to_string()))?;
        let chosen_indices:Vec<usize>=bound.source_extents().keys().filter_map(|id|id.strip_prefix('s').and_then(|s|s.parse::<usize>().ok())).collect();
        if valid_epochs && chosen_indices.len()==bound.source_extents().len() {
            let mut guard=self.reshard_selection_cache.write();
            if guard.0!=layout_epoch {guard.0=layout_epoch;guard.1.clear();}
            if guard.1.len()>=4096 {guard.1.clear();}
            guard.1.insert(cache_key,Some(chosen_indices));
        }
        Ok(Some(bound.source_extents().keys().map(|id|descriptors[id].clone()).collect()))
    }
    pub fn component_layout_bytes(&self,id:&str,component:&str)->Result<usize> {
        let bytes=self.compiled_component_layout(id,component)?.bytes();
        usize::try_from(bytes).map_err(|_|DataFlowError::Exhausted("component layout extent".into()))
    }
    pub async fn reshard(self:&Arc<Self>,request:&ReshardRequest)->Result<Vec<ReplicaLease>> {self.reshard_with_gate(request,||true).await}
    pub(crate) async fn reshard_with_gate(self:&Arc<Self>,request:&ReshardRequest,gate:impl FnOnce()->bool)->Result<Vec<ReplicaLease>> {
        use crate::core::layout::{ShardSpec,Peer,PlanCache,PlanCacheLimits,PlanLookup};
        if request.sources.is_empty() || request.targets.is_empty() || request.sources.len()+request.targets.len()>256 {
            return Err(DataFlowError::Invalid("physical reshard descriptor bound".into()));
        }
        let identity=&request.sources[0].0;
        if request.sources.iter().chain(&request.targets).any(|(p,_)|p.parameter!=identity.parameter || p.revision!=identity.revision || p.schema!=identity.schema || p.page_id!=identity.page_id) {
            return Err(DataFlowError::Invalid("resharding cannot change logical content identity".into()));
        }
        let mut rows=Vec::new();
        for (page,key) in &request.targets {
            let spec=self.component_layout(&key.layout,&page.component)?;
            let bytes=spec.compile(limits()).map_err(|e|DataFlowError::Invalid(e.to_string()))?.bytes() as usize;
            rows.push((page.clone(),key.clone(),bytes));
        }
        let mut incoming=self.prepare_incoming(&rows)?;
        if incoming.targets().len()!=0 {
            let mut sources=Vec::new();let mut source_specs=Vec::new();let mut target_specs=Vec::new();
            for (index,(page,key)) in request.sources.iter().enumerate() {
                let lease=match self.pin_replica(page,key) {Ok(lease)=>Some(Arc::new(lease)),Err(DataFlowError::NotFound(_)|DataFlowError::Busy(_))=>None,Err(e)=>return Err(e)};
                let spec=self.component_layout(&key.layout,&page.component)?;let layout=spec.compile(limits()).map_err(|e|DataFlowError::Invalid(e.to_string()))?;
                if lease.as_ref().is_some_and(|lease|layout.bytes() as usize!=lease.allocation().bytes) {
                    return Err(DataFlowError::Invalid("reshard source typed extent differs".into()));
                }
                source_specs.push(ShardSpec {id:format!("s{index}"),peer:Some(Peer {endpoint:key.location.endpoint.clone(),boot_epoch:key.location.epoch}),replica_group:Some(format!("{:x?}",layout.semantic_digest())),layout:spec});sources.push(lease);
            }
            for (index,(page,key,_)) in incoming.targets().enumerate() {target_specs.push(ShardSpec {id:format!("t{index}"),peer:None,replica_group:None,layout:self.component_layout(&key.layout,&page.component)?});}
            let cache=self.layout_plans.get_or_init(||PlanCache::new_projection(limits(),PlanCacheLimits {entries:512,max_builds:64,max_tickets:512,max_key_bytes:1024*1024}).expect("fixed valid layout cache limits"));
            let plan=match cache.request(source_specs,target_specs).map_err(|e|DataFlowError::Invalid(e.to_string()))? {
                PlanLookup::Ready(plan)=>plan,PlanLookup::Build(build)=>build.run().map_err(|e|DataFlowError::Invalid(e.to_string()))?,
                PlanLookup::Pending(ticket)=>ticket.wait().await.map_err(|e|DataFlowError::Invalid(e.to_string()))?,
            };
            let bound=plan.bind_sources(&sources.iter().enumerate().filter_map(|(i,s)|s.is_some().then(||format!("s{i}"))).collect()).map_err(|e| {
                if sources.iter().any(Option::is_none) && e.to_string().contains("no available source replica") {
                    DataFlowError::NotFound(e.to_string())
                } else {
                    DataFlowError::Invalid(e.to_string())
                }
            })?;
            let used=bound.source_extents();
            let page=crate::memory::LayoutPage {sources:sources.iter().enumerate().filter_map(|(i,s)|used.contains_key(&format!("s{i}")).then(||(format!("s{i}"),s.as_ref().unwrap().allocation().clone()))).collect(),
                targets:incoming.targets().enumerate().map(|(i,(_,_,a))|(format!("t{i}"),a.clone())).collect()};
            incoming.arm_with_sources(sources.into_iter().enumerate().filter_map(|(index,source)|
                used.contains_key(&format!("s{index}")).then_some(source).flatten()));
            incoming.complete_io(self.transform_materialization(&bound,&[page]))?;
        }
        if !gate() {return Err(DataFlowError::Cancelled);}
        incoming.publish().await?;
        request.targets.iter().map(|(page,key)|self.pin_replica(page,key)).collect()
    }
    /// Execute a homogeneous wave of `ReshardRequest`s (identical source/target
    /// component & replica-key topology across distinct logical pages) with ONE
    /// `PlanCache` lookup, ONE `prepare_incoming` batch allocation, ONE batched
    /// `transform_replicas` call, and ONE `publish` round-trip.
    pub(crate) async fn reshard_batch_with_gate(
        self: &Arc<Self>,
        requests: &[&ReshardRequest],
        gate: impl FnOnce() -> bool,
    ) -> Result<Vec<Vec<ReplicaLease>>> {
        use crate::core::layout::{Peer, PlanCache, PlanCacheLimits, PlanLookup, ShardSpec};
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        if requests.len() == 1 {
            return Ok(vec![self.reshard_with_gate(requests[0], gate).await?]);
        }
        let first = requests[0];
        if first.sources.is_empty()
            || first.targets.is_empty()
            || first.sources.len() + first.targets.len() > 256
        {
            return Err(DataFlowError::Invalid("physical reshard descriptor bound".into()));
        }
        let mut target_bytes: Vec<usize> = Vec::with_capacity(first.targets.len());
        for (page, key) in &first.targets {
            let compiled = self.compiled_component_layout(&key.layout, &page.component)?;
            target_bytes.push(compiled.bytes() as usize);
        }
        let mut rows: Vec<(PageIdentity, ReplicaKey, usize)> =
            Vec::with_capacity(requests.len() * first.targets.len());
        let mut seen_pages: std::collections::HashSet<u64, ahash::RandomState> =
            std::collections::HashSet::with_capacity_and_hasher(requests.len(), ahash::RandomState::default());
        for request in requests {
            if request.sources.len() != first.sources.len()
                || request.targets.len() != first.targets.len()
            {
                return Err(DataFlowError::Invalid("heterogeneous reshard batch shape".into()));
            }
            let identity = &request.sources[0].0;
            if !seen_pages.insert(identity.page_id)
                || request.sources.iter().chain(&request.targets).any(|(page, _)| {
                    page.parameter != identity.parameter
                        || page.revision != identity.revision
                        || page.schema != identity.schema
                        || page.page_id != identity.page_id
                })
            {
                return Err(DataFlowError::Invalid("resharding cannot change or duplicate logical content identity".into()));
            }
            for ((page, key), (first_page, first_key)) in request.sources.iter().zip(&first.sources) {
                if page.component != first_page.component || key != first_key {
                    return Err(DataFlowError::Invalid("heterogeneous reshard batch sources".into()));
                }
            }
            for (((page, key), (first_page, first_key)), &bytes) in
                request.targets.iter().zip(&first.targets).zip(&target_bytes)
            {
                if page.component != first_page.component || key != first_key {
                    return Err(DataFlowError::Invalid("heterogeneous reshard batch targets".into()));
                }
                rows.push((page.clone(), key.clone(), bytes));
            }
        }
        let mut incoming = self.prepare_incoming(&rows)?;
        if incoming.targets().len() != 0 {
            let mut by_page: HashMap<u64, Vec<(usize, Allocation)>, ahash::RandomState> =
                HashMap::with_hasher(ahash::RandomState::default());
            let target_pos: HashMap<(&Arc<str>, &ReplicaKey), usize, ahash::RandomState> = first
                .targets
                .iter()
                .enumerate()
                .map(|(idx, (page, key))| ((&page.component, key), idx))
                .collect();
            for (page, key, alloc) in incoming.targets() {
                let Some(&pos) = target_pos.get(&(&page.component, key)) else {
                    return Err(DataFlowError::Invalid("unexpected incoming target in reshard batch".into()));
                };
                by_page.entry(page.page_id).or_default().push((pos, alloc.clone()));
            }
            for entries in by_page.values_mut() {
                entries.sort_by_key(|(pos, _)| *pos);
            }
            let mut expected_target_positions: Option<Vec<usize>> = None;
            for entries in by_page.values() {
                let positions: Vec<usize> = entries.iter().map(|(pos, _)| *pos).collect();
                if let Some(ref expected) = expected_target_positions {
                    if expected != &positions {
                        return Err(DataFlowError::Busy("asymmetric partial reshard batch targets".into()));
                    }
                } else {
                    expected_target_positions = Some(positions);
                }
            }
            let target_positions = expected_target_positions.unwrap_or_default();
            let mut source_specs = Vec::with_capacity(first.sources.len());
            let mut source_expected_bytes = Vec::with_capacity(first.sources.len());
            for (index, (page, key)) in first.sources.iter().enumerate() {
                let compiled = self.compiled_component_layout(&key.layout, &page.component)?;
                source_expected_bytes.push(compiled.bytes() as usize);
                source_specs.push(ShardSpec {
                    id: format!("s{index}"),
                    peer: Some(Peer {
                        endpoint: key.location.endpoint.clone(),
                        boot_epoch: key.location.epoch,
                    }),
                    replica_group: Some(format!("{:x?}", compiled.semantic_digest())),
                    layout: compiled.spec().clone(),
                });
            }
            let mut target_specs = Vec::with_capacity(target_positions.len());
            for (out_idx, &pos) in target_positions.iter().enumerate() {
                let (page, key) = &first.targets[pos];
                target_specs.push(ShardSpec {
                    id: format!("t{out_idx}"),
                    peer: None,
                    replica_group: None,
                    layout: self.component_layout(&key.layout, &page.component)?,
                });
            }
            let cache = self.layout_plans.get_or_init(|| {
                PlanCache::new_projection(
                    limits(),
                    PlanCacheLimits {
                        entries: 512,
                        max_builds: 64,
                        max_tickets: 512,
                        max_key_bytes: 1024 * 1024,
                    },
                )
                .expect("fixed valid layout cache limits")
            });
            let plan = match cache
                .request(source_specs, target_specs)
                .map_err(|err| DataFlowError::Invalid(err.to_string()))?
            {
                PlanLookup::Ready(plan) => plan,
                PlanLookup::Build(build) => {
                    build.run().map_err(|err| DataFlowError::Invalid(err.to_string()))?
                }
                PlanLookup::Pending(ticket) => ticket
                    .wait()
                    .await
                    .map_err(|err| DataFlowError::Invalid(err.to_string()))?,
            };
            let mut common_present_mask: Option<Vec<bool>> = None;
            let mut per_page_sources: Vec<(u64, Vec<Option<Arc<ReplicaLease>>>)> =
                Vec::with_capacity(by_page.len());
            for request in requests {
                let page_id = request.sources[0].0.page_id;
                if !by_page.contains_key(&page_id) {
                    continue;
                }
                let mut page_sources = Vec::with_capacity(request.sources.len());
                let mut mask = Vec::with_capacity(request.sources.len());
                for ((page, key), &expected_bytes) in
                    request.sources.iter().zip(&source_expected_bytes)
                {
                    let lease = match self.pin_replica(page, key) {
                        Ok(lease) => {
                            if lease.allocation().bytes != expected_bytes {
                                return Err(DataFlowError::Invalid(
                                    "reshard source typed extent differs".into(),
                                ));
                            }
                            Some(Arc::new(lease))
                        }
                        Err(DataFlowError::NotFound(_) | DataFlowError::Busy(_)) => None,
                        Err(err) => return Err(err),
                    };
                    mask.push(lease.is_some());
                    page_sources.push(lease);
                }
                if let Some(ref expected) = common_present_mask {
                    if expected != &mask {
                        return Err(DataFlowError::Busy(
                            "asymmetric available sources across reshard batch".into(),
                        ));
                    }
                } else {
                    common_present_mask = Some(mask);
                }
                per_page_sources.push((page_id, page_sources));
            }
            let mask = common_present_mask.unwrap_or_default();
            let available_ids: std::collections::BTreeSet<String> = mask
                .iter()
                .enumerate()
                .filter_map(|(idx, &present)| present.then(|| format!("s{idx}")))
                .collect();
            let bound = plan.bind_sources(&available_ids).map_err(|err| {
                if mask.iter().any(|&present| !present)
                    && err.to_string().contains("no available source replica")
                {
                    DataFlowError::NotFound(err.to_string())
                } else {
                    DataFlowError::Invalid(err.to_string())
                }
            })?;
            let used = bound.source_extents();
            let mut layout_pages = Vec::with_capacity(per_page_sources.len());
            let mut retained_sources = Vec::with_capacity(per_page_sources.len() * used.len());
            for (page_id, page_sources) in per_page_sources {
                let target_entries = by_page.remove(&page_id).unwrap_or_default();
                let mut src_map = std::collections::BTreeMap::new();
                for (idx, lease_opt) in page_sources.into_iter().enumerate() {
                    let key_id = format!("s{idx}");
                    if used.contains_key(&key_id) {
                        if let Some(lease) = lease_opt {
                            src_map.insert(key_id, lease.allocation().clone());
                            retained_sources.push(lease);
                        }
                    }
                }
                let dst_map = target_entries
                    .into_iter()
                    .enumerate()
                    .map(|(out_idx, (_, alloc))| (format!("t{out_idx}"), alloc))
                    .collect();
                layout_pages.push(crate::memory::LayoutPage {
                    sources: src_map,
                    targets: dst_map,
                });
            }
            incoming.arm_with_sources(retained_sources);
            incoming.complete_io(self.transform_materialization(&bound, &layout_pages))?;
        }
        if !gate() {
            return Err(DataFlowError::Cancelled);
        }
        incoming.publish().await?;
        requests
            .iter()
            .map(|request| {
                request
                    .targets
                    .iter()
                    .map(|(page, key)| self.pin_replica(page, key))
                    .collect()
            })
            .collect()
    }
    pub fn register_component_layout(&self,id:String,component:String,spec:LayoutSpec)->Result<()> {
        if id.is_empty() || id.len()>512 || component.len()>512 || id.contains('\0') || component.contains('\0') {
            return Err(DataFlowError::Invalid("layout registration identity".into()));
        }
        let spec_key = serde_json::to_vec(&spec).map_err(|err| DataFlowError::Invalid(err.to_string()))?;
        let existing_compiled = self.compiled_layout_intern.read().get(&spec_key).cloned();
        let compiled = if let Some(existing) = existing_compiled {
            existing
        } else {
            let built = Arc::new(spec.compile(limits()).map_err(|err| DataFlowError::Invalid(err.to_string()))?);
            let mut intern = self.compiled_layout_intern.write();
            if intern.len() < crate::global_param::limits::DEFAULT_TABLE_LIMIT {
                intern.entry(spec_key).or_insert_with(|| built.clone()).clone()
            } else {
                built
            }
        };
        let mut layouts=self.layouts.write();
        let by_comp=layouts.entry(id).or_insert_with(||HashMap::with_hasher(ahash::RandomState::new()));
        if let Some(existing)=by_comp.get(&component) {
            return if existing.spec()==&spec {Ok(())} else {Err(DataFlowError::Invalid("registered component layout differs".into()))};
        }
        if self.layout_count.load(std::sync::atomic::Ordering::Acquire) >= crate::global_param::limits::DEFAULT_TABLE_LIMIT {
            return Err(DataFlowError::Exhausted("component layout registry".into()));
        }
        by_comp.insert(component,compiled);
        self.layout_count.fetch_add(1,std::sync::atomic::Ordering::Release);
        Ok(())
    }
    pub fn register_layout(&self,id:String,spec:LayoutSpec)->Result<()> {self.register_component_layout(id,String::new(),spec)}
    pub(crate) fn compiled_component_layout(&self,id:&str,component:&str)->Result<Arc<crate::core::layout::Layout>> {
        let layouts=self.layouts.read();
        let by_comp=layouts.get(id).ok_or_else(||DataFlowError::NotFound("registered typed component layout".into()))?;
        by_comp.get(component).or_else(||by_comp.get("")).cloned()
            .ok_or_else(||DataFlowError::NotFound("registered typed component layout".into()))
    }
    pub(crate) fn compiled_component_token_major_flags(&self, pairs: &[(&str, &str)]) -> Vec<bool> {
        let layouts = self.layouts.read();
        let mut out = Vec::with_capacity(pairs.len());
        let mut last_id = None;
        for &(layout_id, component) in pairs {
            let by_comp = match last_id {
                Some((prev_id, cached)) if prev_id == layout_id => cached,
                _ => {
                    let looked = layouts.get(layout_id);
                    last_id = Some((layout_id, looked));
                    looked
                }
            };
            let contiguous = by_comp
                .and_then(|map| map.get(component).or_else(|| map.get("")))
                .map(|compiled| compiled.is_token_major_prefix_contiguous())
                .unwrap_or(false);
            out.push(contiguous);
        }
        out
    }
    pub fn component_layout(&self,id:&str,component:&str)->Result<LayoutSpec> {
        self.compiled_component_layout(id,component).map(|layout|layout.spec().clone())
    }
}

#[cfg(test)]
mod reshard_batch_chunk_tests {
    use super::*;
    use crate::core::layout::{Codec, DType, LayoutSpec, TensorSchema};
    use crate::global_param::local_transport::LocalTransport;
    use crate::memory::StorageMedium;

    fn host_key(layout: &str, pool: &str) -> ReplicaKey {
        ReplicaKey {
            layout: layout.into(),
            location: Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: pool.into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            },
        }
    }

    #[test]
    fn reshard_batch_chunks_transform_when_total_slots_exceed_pin_limit() {
        omni_native_runtime::task::block_on(async {
            let transport = Arc::new(LocalTransport::default());
            let layers = 27usize;
            let pages = 20usize;
            let store = Arc::new(ReplicaStore::new(transport.clone()));
            let mut src_rank0 = Vec::with_capacity(layers);
            let mut src_rank1 = Vec::with_capacity(layers);
            let mut dst_full = Vec::with_capacity(layers);
            for layer in 0..layers {
                let comp = format!("layer.{layer}");
                let k0 = host_key("tp0", &format!("gpu0-{layer}"));
                let k1 = host_key("tp1", &format!("gpu1-{layer}"));
                let kf = host_key("full", &format!("host-{layer}"));
                transport.register_location(k0.location.clone(), pages + 4, 8).unwrap();
                transport.register_location(k1.location.clone(), pages + 4, 8).unwrap();
                transport.register_location(kf.location.clone(), pages + 4, 16).unwrap();
                let left = LayoutSpec {
                    version: 2,
                    sub_axes: vec![vec![comp.clone()]],
                    slice_axes: vec![vec!["h0".into()]],
                    tensor: TensorSchema {
                        page_size: 8,
                        mid_shape: vec![],
                        post_shape: vec![1],
                        dtype: DType::U8,
                        dummy_prefix_rows: 0,
                        sliding_window: None,
                    },
                    codec: Codec::L1Block {},
                };
                let mut right = left.clone();
                right.slice_axes = vec![vec!["h1".into()]];
                let mut wide = left.clone();
                wide.slice_axes = vec![vec!["h0".into(), "h1".into()]];
                store.register_component_layout("tp0".into(), comp.clone(), left).unwrap();
                store.register_component_layout("tp1".into(), comp.clone(), right).unwrap();
                store.register_component_layout("full".into(), comp, wide).unwrap();
                src_rank0.push(k0);
                src_rank1.push(k1);
                dst_full.push(kf);
            }
            let mk_page = |layer: usize, pid: u64| PageIdentity {
                parameter: "kv_cache".into(),
                revision: "r1".into(),
                schema: "s1".into(),
                component: format!("layer.{layer}").into(),
                page_id: pid,
            };
            let mut requests = Vec::with_capacity(pages);
            let mut adopt_rows = Vec::with_capacity(pages * layers * 2);
            for pid in 1..=(pages as u64) {
                let mut sources = Vec::with_capacity(layers * 2);
                let mut targets = Vec::with_capacity(layers);
                for layer in 0..layers {
                    let page = mk_page(layer, pid);
                    let lo = [(pid as u8).wrapping_add(layer as u8); 8];
                    let hi = [(pid as u8).wrapping_add((layer + 100) as u8); 8];
                    let a0 = transport.allocate_replica(&src_rank0[layer].location, 8).unwrap();
                    let a1 = transport.allocate_replica(&src_rank1[layer].location, 8).unwrap();
                    assert!(matches!(transport.write_replica(&a0, &lo), crate::memory::Completion::Complete));
                    assert!(matches!(transport.write_replica(&a1, &hi), crate::memory::Completion::Complete));
                    adopt_rows.push((page.clone(), src_rank0[layer].clone(), a0));
                    adopt_rows.push((page.clone(), src_rank1[layer].clone(), a1));
                    sources.push((page.clone(), src_rank0[layer].clone()));
                    sources.push((page.clone(), src_rank1[layer].clone()));
                    targets.push((page, dst_full[layer].clone()));
                }
                requests.push(ReshardRequest { sources, targets });
            }
            drop(store.adopt_completed(&adopt_rows, || {}).await.unwrap());
            let req_refs: Vec<&ReshardRequest> = requests.iter().collect();
            let leases = store.reshard_batch_with_gate(&req_refs, || true).await.unwrap();
            assert_eq!(leases.len(), pages);
            for (idx, page_leases) in leases.iter().enumerate() {
                let pid = (idx + 1) as u64;
                assert_eq!(page_leases.len(), layers);
                for (layer, lease) in page_leases.iter().enumerate() {
                    let lo = (pid as u8).wrapping_add(layer as u8);
                    let hi = (pid as u8).wrapping_add((layer + 100) as u8);
                    let mut expected = Vec::with_capacity(16);
                    for _ in 0..8 {
                        expected.push(lo);
                        expected.push(hi);
                    }
                    assert_eq!(lease.read().unwrap(), expected);
                }
            }
        });
    }
}
