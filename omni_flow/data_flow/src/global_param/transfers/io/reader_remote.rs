//! Source-side exact physical and Redis leases live in the original native job.
use super::*;
use crate::{global_param::{metadata::redis::{RedisMetadata,RedisReadLease,PublishedReplica},replicas::SourceLease},
    memory::{RemoteSource,RemoteDescriptor,ProducerOutcome},lifecycle::RequestScope};
use crate::global_param::request_refs::CompletedRangeRead;
use std::{net::TcpStream,task::Poll};

pub(super) struct RemoteFence {
    source:Option<RemoteSource>,metadata:Arc<RedisMetadata>,lease:Option<RedisReadLease>,
    readers:Option<Vec<SourceLease>>,exported:bool,outcome:Option<ProducerOutcome>,
    release:Option<omni_native_runtime::promise::Promise<Result<()>>>,
    staging:Option<crate::global_param::replicas::StagingBuffers>,
    frozen:Option<Arc<Mutex<CompletedRangeRead>>>,
    handoff_release:Option<(Arc<ReplicaStore>,Vec<PageIdentity>)>,
    staged_handoff_release:Option<(Arc<ReplicaStore>,Vec<PageIdentity>)>}
// Default drop is quarantine: submission failure, unwind, and lost completion
// cannot prove that the descriptor authority released this reader.
struct ReleaseReferences {
    readers:Option<Vec<SourceLease>>,staging:Option<crate::global_param::replicas::StagingBuffers>,confirmed:bool}
impl ReleaseReferences {fn confirm(&mut self,confirmed:bool) {self.confirmed=confirmed;}}
impl Drop for ReleaseReferences {fn drop(&mut self) {
    if !self.confirmed {if let Some(readers)=self.readers.take() {std::mem::forget(readers);}if let Some(staging)=self.staging.take() {std::mem::forget(staging);}}
}}
impl RemoteFence {
    pub fn export(&mut self,channel:TcpStream)->Result<RemoteDescriptor> {
        if self.outcome.is_some() {return Err(DataFlowError::Cancelled);}
        if self.exported {return Err(DataFlowError::Stale("remote source already exported".into()));}
        let descriptor=match self.source.as_mut().unwrap().export(channel) {
            Ok(descriptor)=>descriptor,
            Err(error)=>{self.outcome=Some(ProducerOutcome::Cancelled);return Err(error);}};
        self.exported=true;Ok(descriptor)
    }
    pub fn poll(&mut self,cancelled:bool)->Poll<ProducerOutcome> {crate::memory::poll_unobserved(|cx|self.poll_with(cancelled,cx))}
    pub(crate) fn poll_with(&mut self,cancelled:bool,cx:&mut crate::memory::PollContext<'_>)->Poll<ProducerOutcome> {
        use std::future::Future;
        if self.outcome.is_none() {
            let result=if cancelled && !self.exported {Poll::Ready(ProducerOutcome::Cancelled)} else {self.source.as_mut().unwrap().poll_with(cx)};
            match result {Poll::Pending=>return Poll::Pending,Poll::Ready(outcome)=>self.outcome=Some(outcome)}
        }
        if matches!(self.outcome,Some(ProducerOutcome::Unknown(_))) {return Poll::Ready(self.outcome.clone().unwrap());}
        if self.release.is_none() {
            if let Some(lease)=self.lease.take() {
                let metadata=self.metadata.clone();
                // Native IO completion is already proven. The owned release
                // Future retains all physical references even if its observer
                // disappears before the Redis acknowledgement arrives.
                let mut references=ReleaseReferences {readers:self.readers.take(),staging:self.staging.take(),confirmed:false};
                self.release=match omni_native_runtime::io::submit(async move {
                    let result=metadata.release(&lease).await;
                    references.confirm(result.is_ok());
                    result
                }) {
                    Ok(pending)=>Some(pending),
                    Err(error)=>{self.outcome=Some(ProducerOutcome::Unknown(error.to_string()));return Poll::Ready(self.outcome.clone().unwrap());}
                };
            }
        }
        if let Some(pending)=&mut self.release {
            match std::pin::Pin::new(pending).poll(&mut std::task::Context::from_waker(cx.waker)) {
                Poll::Pending=>return Poll::Pending,
                Poll::Ready(Some(Ok(())))=>{self.release.take();},
                Poll::Ready(result)=>{self.release.take();self.outcome=Some(ProducerOutcome::Unknown(format!("source release unconfirmed: {result:?}")));}}
        }
        Poll::Ready(self.outcome.clone().unwrap())
    }
    pub fn finish(&mut self)->Result<()> {
        if !matches!(self.outcome,Some(ProducerOutcome::Complete|ProducerOutcome::Cancelled)) {
            return Err(DataFlowError::Quarantined("remote source lacks completion proof".into()));
        }
        if self.lease.is_some() || self.release.is_some() {return Err(DataFlowError::Busy("remote release incomplete".into()));}
        self.lease.take();self.source.take();self.readers.take();self.staging.take();
        if let Some(read)=self.frozen.take() {read.lock().fenced();}
        if matches!(self.outcome,Some(ProducerOutcome::Complete)) {
            if let Some((store,pages))=self.handoff_release.take() {
                store.note_handoff_pages_exported(&pages);
            }
            if let Some((store,pages))=self.staged_handoff_release.take() {
                store.note_staged_handoff_pages_exported(&pages);
            }
        }
        Ok(())
    }
}
impl Drop for RemoteFence {
    fn drop(&mut self) {
        // Ambiguous IO or metadata release must retain the actual provider refs.
        if self.lease.is_some() || !matches!(self.outcome,Some(ProducerOutcome::Complete|ProducerOutcome::Cancelled)) {if let Some(readers)=self.readers.take() {std::mem::forget(readers);}if let Some(staging)=self.staging.take() {std::mem::forget(staging);}}
    }
}
/// One exported span, prepared from immutable local sources. A transformed
/// span is always backed by the common registered Host staging pool.
#[derive(Clone,Serialize)]
pub struct RemoteSourcePlan {
    pub sources:Vec<(PageIdentity,ReplicaKey,PublishedReplica)>,
    pub target_layout:Option<crate::core::layout::LayoutSpec>,
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub valid_bytes:Option<usize>,
}
pub(super) struct RemoteSourceWork {
    pub allocation_operation:Option<u64>,frozen:Option<Arc<Mutex<CompletedRangeRead>>>,
    pub events:std::sync::OnceLock<Arc<native_fence::NativeFence>>,scope:Arc<RequestScope>,
    plans:Vec<RemoteSourcePlan>,metadata:Arc<RedisMetadata>,pub staging:Option<crate::memory::Location>,
    device_staging:BTreeMap<u32,crate::memory::Location>,allow_device:bool,speculative:bool,
    allowed_media:crate::global_param::tier_cost::AllowedSourceMedia}
impl RemoteSourceWork {
    pub(super) fn diagnostic_pages(&self)->usize {self.frozen.as_ref().map_or(self.plans.len(),|source|source.lock().rows().len())}
    async fn prepare_frozen(&self,store:&Arc<ReplicaStore>,read:&Arc<Mutex<CompletedRangeRead>>)->Result<()> {
        self.scope.check()?;
        // Admission owns this exact source through queueing, retries, staging
        // and export. No second retain and no mutex crosses an IO await.
        let (sizes,needs_staging)={
            let source=read.lock();source.validate_read()?;
            (source.rows().map(|row|row.allocation.bytes).collect::<Vec<_>>(),
                store.remote_needs_staging(source.rows().map(|row|&row.allocation.location),self.allow_device)?)
        };
        let mut staging=if needs_staging {
            let location=self.staging.as_ref().ok_or_else(||DataFlowError::Invalid("frozen source requires registered Host staging".into()))?;
            Some(store.reserve_staging(location,&sizes)?)
        } else {None};
        let mut source=if let Some(stage)=&mut staging {
            let copies=read.lock().rows().map(|row|row.allocation.clone()).zip(stage.allocations().iter().cloned()).collect::<Vec<_>>();
            for wave in copies.chunks(128) {
                read.lock().arm()?;stage.arm();
                match store.copy_allocations(wave).await {
                    crate::memory::Completion::Complete=>{read.lock().fenced();stage.fenced();},
                    crate::memory::Completion::FailedSafe(reason)=>{read.lock().fenced();stage.fenced();return Err(DataFlowError::Transfer(reason));},
                    crate::memory::Completion::Unavailable(ticket)=>{read.lock().fenced();stage.fenced();return Err(DataFlowError::DeviceCapacity(ticket));},
                    crate::memory::Completion::Unknown(reason)=>return Err(DataFlowError::Quarantined(reason))}
                store.verify_materialization_copies(wave).await?;
            }
            stage.source()?
        } else {store.prepare_completed_range_source(&read.lock())?};
        source.verify_before_export().await?;
        self.scope.check()?;
        // This job belongs to the original P request. It retains the original
        // private writer allocation until the actual remote reader fence.
        read.lock().arm()?;
        let fence=RemoteFence {source:Some(source),metadata:self.metadata.clone(),lease:None,readers:None,
            exported:false,outcome:None,release:None,staging,frozen:Some(read.clone()),handoff_release:None,staged_handoff_release:None};
        self.events.set(native_fence::NativeFence::remote(self.scope.clone(),fence))
            .map_err(|_|DataFlowError::Stale("frozen source prepared twice".into()))?;
        Ok(())
    }
    async fn prepare(&self,store:&Arc<ReplicaStore>)->Result<()> {
        if let Some(frozen)=&self.frozen {return self.prepare_frozen(store,frozen).await;}
        self.scope.check()?;
        let mut flat_sources=Vec::with_capacity(self.plans.len());
        for plan in &self.plans {
            for (page,key,descriptor) in &plan.sources {
                flat_sources.push((page.clone(),key.clone(),descriptor.clone()));
            }
        }
        let mut acquired=store.acquire_export_source_batch_with_media(&flat_sources,&self.metadata,self.allowed_media).await?.into_iter();
        let mut readers=Vec::with_capacity(flat_sources.len());
        let mut expected=Vec::with_capacity(flat_sources.len());
        let mut programs=Vec::with_capacity(self.plans.len());let mut sizes=Vec::with_capacity(self.plans.len());
        let mut direct_ranges: Option<Vec<(usize, usize)>> = Some(Vec::with_capacity(self.plans.len()));
        let mut bound_cache: HashMap<Vec<u8>, Arc<crate::core::layout::BoundPlan>> = HashMap::new();
        for plan in &self.plans {
            let mut allocations=BTreeMap::new();let mut specs=Vec::new();
            for (i,(page,key,descriptor)) in plan.sources.iter().enumerate() {
                let reader=acquired.next().expect("acquired source lease");
                allocations.insert(format!("s{i}"),reader.allocation().clone());
                if plan.target_layout.is_some() {specs.push(store.component_layout(&key.layout,&page.component)?);}
                readers.push(reader);expected.push((page.clone(),descriptor.clone()));
            }
            let bound=if let Some(target)=&plan.target_layout {
                let signature=serde_json::to_vec(&(&specs,target))?;
                let plan_arc = match bound_cache.get(&signature) {
                    Some(cached) => cached.clone(),
                    None => {
                        let bound_plan = Arc::new(store.bind_materialization_layout(specs,target.clone()).await?);
                        bound_cache.insert(signature.clone(), bound_plan.clone());
                        bound_plan
                    }
                };
                Some((signature, plan_arc))
            } else {None};
            let (span_bytes, direct_slice) = match &bound {
                Some((_, bound)) => {
                    let target_bytes = bound.target_extents()["target"];
                    // Zero-copy direct-slice fast path: when a single source
                    // transforms into one contiguous byte span of the target
                    // (e.g. sub-axis slice projection), export the
                    // exact sub-range directly via RDMA with zero staging copy.
                    let slice = (allocations.len() == 1).then(|| single_contiguous_source_slice(bound, target_bytes)).flatten();
                    (target_bytes, slice)
                }
                None => {
                    let full = allocations["s0"].bytes;
                    let len = match plan.valid_bytes {
                        Some(valid) if valid > 0 && valid <= full => valid,
                        Some(_) => return Err(DataFlowError::Invalid("remote source valid_bytes out of range".into())),
                        None => full,
                    };
                    (len, Some((0, len)))
                }
            };
            match (&mut direct_ranges, direct_slice) {
                (Some(ranges), Some(slice)) => ranges.push(slice),
                (ranges, None) => *ranges = None,
                (None, _) => {}
            }
            sizes.push(span_bytes);
            programs.push((bound,allocations));
        }
        let all_transforms = !self.plans.is_empty() && self.plans.iter().all(|plan| plan.target_layout.is_some());
        let needs_staging = direct_ranges.is_none()
            || store.remote_needs_staging(readers.iter().map(|reader| &reader.allocation().location), self.allow_device)?;
        let mut staging = if needs_staging {
            let mut chosen = None;
            if all_transforms && self.allow_device && !self.device_staging.is_empty() {
                let first_device = readers.iter().filter_map(|reader| match reader.allocation().location.storage {
                    crate::memory::StorageMedium::Device { device } => Some(device),
                    _ => None}).min();
                let all_on_device = !readers.is_empty() && readers.iter().all(|reader| matches!(reader.allocation().location.storage, crate::memory::StorageMedium::Device { .. }));
                if all_on_device {
                    let mut candidates: Vec<&crate::memory::Location> = Vec::with_capacity(self.device_staging.len());
                    if let Some(ord) = first_device {
                        if let Some(loc) = self.device_staging.get(&ord) {
                            candidates.push(loc);
                        }
                    }
                    for (ord, loc) in &self.device_staging {
                        if Some(*ord) != first_device {
                            candidates.push(loc);
                        }
                    }
                    for dev_loc in candidates {
                        if store.remote_direct(dev_loc).unwrap_or(false) {
                            if let Ok(buf) = store.reserve_packed_staging(dev_loc, &sizes) {
                                chosen = Some(buf);
                                break;
                            }
                        }
                    }
                }
            }
            match chosen {
                Some(buf) => Some(buf),
                None => {
                    let location = self.staging.as_ref().ok_or_else(|| DataFlowError::Invalid("remote source requires configured registered Host staging".into()))?;
                    match store.reserve_packed_staging(location, &sizes) {
                        Ok(buf) => Some(buf),
                        Err(DataFlowError::Invalid(_)) => Some(store.reserve_staging(location, &sizes)?),
                        Err(error) => return Err(error)}
                }
            }
        } else { None };
        let mut source = if let Some(stage) = &mut staging {
            let complete = |stage: &mut crate::global_param::replicas::StagingBuffers, completion: crate::memory::Completion| -> Result<()> {
                match completion {
                    crate::memory::Completion::Complete => stage.fenced(),
                    crate::memory::Completion::FailedSafe(reason) => { stage.fenced(); return Err(DataFlowError::Transfer(reason)); },
                    crate::memory::Completion::Unavailable(ticket) => { stage.fenced(); return Err(DataFlowError::DeviceCapacity(ticket)); },
                    crate::memory::Completion::Unknown(reason) => return Err(DataFlowError::Quarantined(reason))}
                Ok(())
            };
            if let Some((slab_alloc, slices)) = stage.packed_spans().map(|(alloc, spans)| (alloc.clone(), spans.to_vec())) {
                let mut packed_copies: Vec<(Allocation, usize, usize)> = Vec::new();
                let mut packed_transforms = BTreeMap::<Vec<u8>, (Arc<crate::core::layout::BoundPlan>, Vec<crate::memory::PackedLayoutPage>)>::new();
                for ((bound, sources), (offset, bytes)) in programs.into_iter().zip(slices) {
                    let Some((_, bound)) = bound else {
                        packed_copies.push((sources["s0"].clone(), offset, bytes));
                        continue;
                    };
                    let mut key = Vec::new();
                    for (shard_id, extent) in bound.source_extents() {
                        key.extend_from_slice(shard_id.as_bytes());
                        key.push(0);
                        key.extend_from_slice(&extent.to_le_bytes());
                    }
                    key.push(0xff);
                    for (shard_id, extent) in bound.target_extents() {
                        key.extend_from_slice(shard_id.as_bytes());
                        key.push(0);
                        key.extend_from_slice(&extent.to_le_bytes());
                    }
                    key.push(0xfe);
                    for run in bound.strided_copies() {
                        key.extend_from_slice(run.source_id.as_bytes());
                        key.push(0);
                        key.extend_from_slice(run.target_id.as_bytes());
                        key.push(0);
                        key.extend_from_slice(&run.src_offset.to_le_bytes());
                        key.extend_from_slice(&run.dst_offset.to_le_bytes());
                        key.extend_from_slice(&run.src_stride.to_le_bytes());
                        key.extend_from_slice(&run.dst_stride.to_le_bytes());
                        key.extend_from_slice(&run.row_bytes.to_le_bytes());
                        key.extend_from_slice(&run.num_rows.to_le_bytes());
                    }
                    let packed_sources = sources.into_iter().map(|(shard_id, alloc)| (shard_id, crate::memory::LayoutSpan { bytes: alloc.bytes, offset: 0, allocation: alloc })).collect();
                    let packed_targets = BTreeMap::from([("target".into(), crate::memory::LayoutSpan { allocation: slab_alloc.clone(), offset, bytes })]);
                    packed_transforms.entry(key).or_insert_with(|| (bound, Vec::new())).1
                        .push(crate::memory::PackedLayoutPage { sources: packed_sources, targets: packed_targets });
                }
                let result: Result<()> = async {
                    for wave in packed_copies.chunks(128) {
                        stage.arm();
                        complete(stage, store.copy_allocations_to_packed(&slab_alloc, wave).await)?;
                        store.verify_materialization_copies_to_packed(&slab_alloc, wave).await?;
                    }
                    for (_, (bound, pages)) in packed_transforms {
                        let chunk_pages = (255usize / bound.source_extents().len().max(1)).clamp(1, 128);
                        for wave in pages.chunks(chunk_pages) {
                            stage.arm();
                            complete(stage, store.transform_packed_materialization(&bound, wave))?;
                            store.verify_packed_materialization_layout(&bound, wave).await?;
                        }
                    }
                    Ok(())
                }.await;
                if let Err(error) = result { if matches!(error, DataFlowError::Quarantined(_)) { std::mem::forget(readers); } return Err(error); }
            } else {
                let mut copies = Vec::new();
                let mut transforms = BTreeMap::<Vec<u8>, (Arc<crate::core::layout::BoundPlan>, Vec<crate::memory::LayoutPage>)>::new();
                for (((bound, sources), allocation), &span_bytes) in programs.into_iter().zip(stage.allocations().to_vec()).zip(&sizes) {
                    match bound {
                        Some((signature, bound)) => transforms.entry(signature).or_insert_with(|| (bound, vec![])).1
                            .push(crate::memory::LayoutPage { sources, targets: BTreeMap::from([("target".into(), allocation)]) }),
                        None => copies.push((sources["s0"].clone(), allocation, span_bytes)),
                    }
                }
                let result: Result<()> = async {
                    for wave in copies.chunks(128) {
                        stage.arm(); complete(stage, store.copy_allocations_bounded(wave).await)?;
                        store.verify_materialization_copies_bounded(wave).await?;
                    }
                    for (_, (bound, pages)) in transforms {
                        for wave in pages.chunks(128) {
                            stage.arm(); complete(stage, store.transform_materialization(&bound, wave))?;
                            store.verify_materialization_layout(&bound, wave).await?;
                        }
                    }
                    Ok(())
                }.await;
                if let Err(error) = result { if matches!(error, DataFlowError::Quarantined(_)) { std::mem::forget(readers); } return Err(error); }
            }
            for reader in &readers { reader.validate_read()?; }
            stage.source()?
        } else {
            SourceLease::prepare_remote_source_ranges(&readers, direct_ranges.as_deref())?
        };
        source.verify_before_export().await?;
        self.scope.check()?;
        let _=expected;
        let staged_handoff_release = if self.speculative {
            None
        } else {
            let mut staged_exported_pages: Vec<PageIdentity> = flat_sources
                .iter()
                .zip(&readers)
                .filter_map(|((page, _, _), lease)| matches!(lease, SourceLease::Staged(_)).then(|| page.clone()))
                .collect();
            staged_exported_pages.sort_unstable();
            staged_exported_pages.dedup();
            (!staged_exported_pages.is_empty()).then_some((store.clone(), staged_exported_pages))
        };
        let handoff_release = if self.speculative {
            None
        } else {
            let mut exported_pages: Vec<PageIdentity> = flat_sources
                .into_iter()
                .zip(&readers)
                .filter_map(|((page, _, _), lease)| matches!(lease, SourceLease::Replica(_)).then_some(page))
                .collect();
            exported_pages.sort_unstable();
            exported_pages.dedup();
            (!exported_pages.is_empty()).then_some((store.clone(), exported_pages))
        };
        let fence=RemoteFence {source:Some(source),metadata:self.metadata.clone(),lease:None,readers:Some(readers),exported:false,outcome:None,release:None,staging,frozen:None,handoff_release,staged_handoff_release};
        self.events.set(native_fence::NativeFence::remote(self.scope.clone(),fence)).map_err(|_|DataFlowError::Stale("remote source prepared twice".into()))?;Ok(())
    }
}
impl PhysicalTransfers {
    pub fn validate_remote_protocol(&self,protocol:Option<crate::transfer_engine::Protocol>)->Result<()> {
        if protocol.is_some() && protocol!=self.shared.store.remote_protocol() {
            return Err(DataFlowError::Invalid("remote TransferEngine protocol mismatch before source export".into()));
        }
        Ok(())
    }
    pub fn validate_remote_layout(&self,id:&str,component:&str,expected:Option<&crate::core::layout::LayoutSpec>)->Result<()> {
        match self.shared.store.component_layout(id,component) {
            Ok(actual) if expected==Some(&actual)=>Ok(()),
            Err(DataFlowError::NotFound(_)) if expected.is_none()=>Ok(()),
            Ok(_)|Err(DataFlowError::NotFound(_))=>Err(DataFlowError::Invalid("remote physical layout differs from receiver registration".into())),
            Err(error)=>Err(error)}
    }
    pub fn submit_remote_source(&self,owner:OwnerToken,request:u64,operation:u64,
        pages:Vec<(PageIdentity,ReplicaKey,PublishedReplica)>,metadata:Arc<RedisMetadata>)->Result<Vec<OperationReport>> {
        self.submit_remote_source_staged(owner,request,operation,pages,metadata,None)
    }
    pub fn submit_remote_source_staged(&self,owner:OwnerToken,request:u64,operation:u64,
        pages:Vec<(PageIdentity,ReplicaKey,PublishedReplica)>,metadata:Arc<RedisMetadata>,staging:Option<crate::memory::Location>)->Result<Vec<OperationReport>> {
        self.submit_remote_source_route(owner,request,operation,pages,metadata,staging,false)
    }
    pub fn submit_remote_source_route(&self,owner:OwnerToken,request:u64,operation:u64,
        pages:Vec<(PageIdentity,ReplicaKey,PublishedReplica)>,metadata:Arc<RedisMetadata>,staging:Option<crate::memory::Location>,allow_device:bool)->Result<Vec<OperationReport>> {
        self.submit_remote_source_plans(owner,request,operation,pages.into_iter().map(|page|RemoteSourcePlan {sources:vec![page],target_layout:None,valid_bytes:None}).collect(),metadata,staging,allow_device)
    }
    pub fn submit_remote_source_plans(&self,owner:OwnerToken,request:u64,operation:u64,
        plans:Vec<RemoteSourcePlan>,metadata:Arc<RedisMetadata>,staging:Option<crate::memory::Location>,allow_device:bool)->Result<Vec<OperationReport>> {
        self.submit_remote_source_plans_with_device_staging(owner,request,operation,plans,metadata,staging,BTreeMap::new(),allow_device)
    }
    pub fn submit_remote_source_plans_with_device_staging(&self,owner:OwnerToken,request:u64,operation:u64,
        plans:Vec<RemoteSourcePlan>,metadata:Arc<RedisMetadata>,staging:Option<crate::memory::Location>,
        device_staging:BTreeMap<u32,crate::memory::Location>,allow_device:bool)->Result<Vec<OperationReport>> {
        self.submit_remote_source_plans_with_device_staging_and_mode(owner,request,operation,plans,metadata,staging,device_staging,allow_device,false)
    }
    pub fn submit_remote_source_plans_with_device_staging_and_mode(&self,owner:OwnerToken,request:u64,operation:u64,
        plans:Vec<RemoteSourcePlan>,metadata:Arc<RedisMetadata>,staging:Option<crate::memory::Location>,
        device_staging:BTreeMap<u32,crate::memory::Location>,allow_device:bool,speculative:bool)->Result<Vec<OperationReport>> {
        self.submit_remote_source_plans_with_device_staging_and_media(
            owner,request,operation,plans,metadata,staging,device_staging,allow_device,speculative,
            crate::global_param::tier_cost::AllowedSourceMedia::ALL,
        )
    }
    pub fn submit_remote_source_plans_with_device_staging_and_media(&self,owner:OwnerToken,request:u64,operation:u64,
        plans:Vec<RemoteSourcePlan>,metadata:Arc<RedisMetadata>,staging:Option<crate::memory::Location>,
        device_staging:BTreeMap<u32,crate::memory::Location>,allow_device:bool,speculative:bool,
        allowed_media:crate::global_param::tier_cost::AllowedSourceMedia)->Result<Vec<OperationReport>> {
        self.submit_request_work(owner,request,"remote_source",vec![(operation,plans)],|mut items| {
            let plans=items.pop().unwrap().1;
            let max_pages=crate::global_param::limits::REMOTE_SOURCE_MAX_PAGES;
            if plans.is_empty() || plans.len()>max_pages {return Err(DataFlowError::Invalid("remote source batch bound".into()));}
            let scope:Arc<RequestScope>=self.request_scopes(&[(owner,request)])?.remove(0);
            let mut count=0usize;
            let mut flat_refs=Vec::with_capacity(plans.len());
            for plan in &plans {
                count=count.checked_add(plan.sources.len()).filter(|n|*n<=max_pages).ok_or_else(||DataFlowError::Invalid("remote transform source bound".into()))?;
                if plan.sources.is_empty() || (plan.target_layout.is_none() && plan.sources.len()!=1) {return Err(DataFlowError::Invalid("remote transform source coverage".into()));}
                let identity=&plan.sources[0].0;let location=&plan.sources[0].1.location;
                let mut seen=HashSet::new();
                for (page,key,_) in &plan.sources {
                    if page!=identity || key.location.endpoint!=location.endpoint || key.location.epoch!=location.epoch || !seen.insert(key) {
                        return Err(DataFlowError::Invalid("sender transform requires one logical page on one MM".into()));
                    }
                    flat_refs.push((page,key));
                }
            }
            let mut hinted=self.shared.store.ready_bytes_published_hint_batch_with_media(flat_refs.into_iter(),allowed_media)?.into_iter();
            let mut bytes=0usize;let mut sizes=Vec::new();let mut locations=Vec::new();
            for plan in &plans {
                let mut source_bytes=0usize;
                for (page,key,_) in &plan.sources {
                    let (size, resolved_location)=hinted.next().expect("hinted source size");
                    source_bytes=source_bytes.checked_add(size).ok_or_else(||DataFlowError::Exhausted("remote source bytes".into()))?;
                    locations.push(resolved_location);
                    if plan.target_layout.is_some() {self.shared.store.component_layout(&key.layout,&page.component)?;}
                }
                let size=match &plan.target_layout {
                    Some(target)=> {
                        if target.version == 2 && matches!(target.codec, crate::core::layout::Codec::L1Block {} | crate::core::layout::Codec::OpaqueBlock {})
                            && target.tensor.page_size > 0 && target.tensor.sliding_window != Some(0)
                            && target.sub_axes.len() <= 16 && target.slice_axes.len() <= 16
                            && target.sub_axes.iter().all(|axis| !axis.is_empty()) && target.slice_axes.iter().all(|axis| !axis.is_empty())
                        {
                            let subs: u64 = target.sub_axes.iter().try_fold(1u64, |acc, axis| acc.checked_mul(axis.len() as u64)).ok_or_else(|| DataFlowError::Exhausted("remote target extent".into()))?;
                            let slices: u64 = target.slice_axes.iter().try_fold(1u64, |acc, axis| acc.checked_mul(axis.len() as u64)).ok_or_else(|| DataFlowError::Exhausted("remote target extent".into()))?;
                            let mid: u64 = target.tensor.mid_shape.iter().try_fold(1u64, |acc, &dim| acc.checked_mul(dim)).ok_or_else(|| DataFlowError::Exhausted("remote target extent".into()))?;
                            let post: u64 = target.tensor.post_shape.iter().try_fold(1u64, |acc, &dim| acc.checked_mul(dim)).ok_or_else(|| DataFlowError::Exhausted("remote target extent".into()))?;
                            let total = subs.checked_mul(slices).and_then(|count| count.checked_mul(target.tensor.page_size)).and_then(|count| count.checked_mul(mid)).and_then(|count| count.checked_mul(post)).and_then(|count| count.checked_mul(target.tensor.dtype.bytes())).ok_or_else(|| DataFlowError::Exhausted("remote target extent".into()))?;
                            usize::try_from(total).map_err(|_| DataFlowError::Exhausted("remote target extent".into()))?
                        } else {
                            usize::try_from(target.compile(crate::global_param::replicas::layout_limits()).map_err(|e|DataFlowError::Invalid(e.to_string()))?.bytes())
                                .map_err(|_|DataFlowError::Exhausted("remote target extent".into()))?
                        }
                    },
                    None=>source_bytes};
                sizes.push(size);bytes=bytes.checked_add(source_bytes).ok_or_else(||DataFlowError::Exhausted("remote source byte budget".into()))?;
            }
            if plans.iter().any(|p|p.target_layout.is_some()) || self.shared.store.remote_needs_staging(locations.iter(),allow_device)? {
                let location=staging.as_ref().or_else(|| if allow_device { device_staging.values().next() } else { None })
                    .ok_or_else(||DataFlowError::Invalid("remote source requires registered Host staging".into()))?;
                // Packed staging packs all pages into one 256B-aligned contiguous slab.
                let sum:usize=sizes.iter().try_fold(0usize,|total,size|total.checked_add((size+255)&!255)).ok_or_else(||DataFlowError::Exhausted("remote source staging bytes".into()))?;
                let quantum=self.shared.store.transport_page_bytes(location)?;
                let staging_needed=sum.checked_add(quantum-1).and_then(|aligned|(aligned/quantum).checked_mul(quantum)).ok_or_else(||DataFlowError::Exhausted("remote source staging bytes".into()))?;
                bytes=bytes.checked_add(staging_needed).ok_or_else(||DataFlowError::Exhausted("remote source staging bytes".into()))?;
            }
            if bytes>self.shared.limits.max_active_bytes {return Err(DataFlowError::Exhausted("remote source byte budget".into()));}
            Ok(vec![Pending {plan:WorkPlan::RemoteSource(RemoteSourceWork {allocation_operation:None,frozen:None,events:std::sync::OnceLock::new(),scope,plans,metadata,staging,device_staging,allow_device,speculative,allowed_media}),
                bytes,waiting_for:None,after:vec![],frontier:vec![]}])
        })
    }
    /// Export an already frozen original producer selection. No canonical
    /// cache identity or new source request is created for a private tail.
    pub fn submit_frozen_remote_source(&self,owner:OwnerToken,request:u64,operation:u64,
        producer_operation:u64,indices:Vec<usize>,metadata:Arc<RedisMetadata>,
        staging:Option<crate::memory::Location>,allow_device:bool)->Result<Vec<OperationReport>> {
        self.submit_frozen_remote_sources(owner,request,producer_operation,vec![(operation,indices)],metadata,staging,allow_device)
    }
    /// Admit independently consumed exports from one original frozen receipt.
    /// The common request ledger validates the whole bounded batch before
    /// enqueue. Repeated source ranges are immutable readers, not repeated
    /// consumption of one export; every operation keeps its own real IO fence.
    pub fn submit_frozen_remote_sources(&self,owner:OwnerToken,request:u64,producer_operation:u64,
        operations:Vec<(u64,Vec<usize>)>,metadata:Arc<RedisMetadata>,
        staging:Option<crate::memory::Location>,allow_device:bool)->Result<Vec<OperationReport>> {
        let plans=operations.into_iter().map(|(operation,indices)|
            (operation,(producer_operation,indices,staging.clone(),allow_device))).collect();
        self.submit_request_work(owner,request,"frozen_remote_source_v1",plans,|items| {
            let scope=self.request_scopes(&[(owner,request)])?.remove(0);
            let (ranges,allocation_operation)={
                let state=self.shared.state.lock();self.check_owner(&state,owner)?;
                let id=requests::operation_job(&state,owner,request,producer_operation)?;let job=&state.jobs[&id];
                if job.cancelled() {return Err(DataFlowError::Cancelled);}
                (job.frozen_ranges()?,job.allocation_parent.ok_or_else(||DataFlowError::Stale("frozen source allocation parent absent".into()))?)
            };
            items.into_iter().map(|(_,(_,indices,staging,allow_device))|
                self.source_pending(scope.clone(),allocation_operation,ranges.retain(&indices)?,metadata.clone(),staging,allow_device)).collect()
        })
    }
    /// Select from the original completed producer. Service registration checks
    /// and job admission consume this same reference, never a second lookup.
    pub fn prepare_frozen_remote_source(&self,owner:OwnerToken,request:u64,producer_operation:u64,
        indices:&[usize])->Result<(u64,CompletedRangeRead)> {
        let scope=self.request_scopes(&[(owner,request)])?.remove(0);
        let (ranges,allocation_operation)={
            let state=self.shared.state.lock();self.check_owner(&state,owner)?;
            let id=requests::operation_job(&state,owner,request,producer_operation)?;let job=&state.jobs[&id];
            if job.cancelled() {return Err(DataFlowError::Cancelled);}
            (job.frozen_ranges()?,job.allocation_parent.ok_or_else(||DataFlowError::Stale("frozen source allocation parent absent".into()))?)
        };
        ranges.check_scope(&scope)?;
        Ok((allocation_operation,ranges.retain(indices)?))
    }
    /// Select and retain the actual immutable source once. The service validates
    /// registration against these rows, then moves this guard into the original job.
    pub fn prepare_retained_remote_source(&self,owner:OwnerToken,request:u64,allocation_operation:u64,
        selections:&[crate::global_param::request_refs::RankSelection],refs:Arc<crate::global_param::request_refs::GlobalRequestRefs>)
        ->Result<CompletedRangeRead> {
        if !refs.uses_store(&self.shared.store) {return Err(DataFlowError::Invalid("retained source store differs".into()));}
        let scope=self.request_scopes(&[(owner,request)])?.remove(0);
        let ranges=refs.borrow_allocation_group(&scope,allocation_operation)?.retain_read_ranges(selections)?;
        let count=ranges.rows().len();
        ranges.retain(&(0..count).collect::<Vec<_>>())
    }
    /// Reuse the original source job, native readiness, cancellation, and IO
    /// drain for a held immutable prefix. Private suffixes use the same helper.
    pub fn submit_prepared_remote_source(&self,owner:OwnerToken,request:u64,operation:u64,allocation_operation:u64,
        producer_operation:Option<u64>,source:CompletedRangeRead,metadata:Arc<RedisMetadata>,staging:Option<crate::memory::Location>,allow_device:bool)
        ->Result<Vec<OperationReport>> {
        let fingerprint=serde_json::to_value(source.rows().collect::<Vec<_>>())?;
        self.submit_request_work(owner,request,"prepared_remote_source",vec![(operation,(allocation_operation,producer_operation,fingerprint,staging.clone(),allow_device))],|_| {
            let scope=self.request_scopes(&[(owner,request)])?.remove(0);
            Ok(vec![self.source_pending(scope,allocation_operation,source,metadata,staging,allow_device)?])
        })
    }
    fn source_pending(&self,scope:Arc<RequestScope>,allocation_operation:u64,read:CompletedRangeRead,
        metadata:Arc<RedisMetadata>,staging:Option<crate::memory::Location>,allow_device:bool)->Result<Pending> {
        read.check_scope(&scope)?;
        if !read.uses_store(&self.shared.store) {return Err(DataFlowError::Invalid("frozen source store differs".into()));}
        let sizes=read.rows().map(|row|row.allocation.bytes).collect::<Vec<_>>();
        let mut bytes=sizes.iter().try_fold(0usize,|total,size|total.checked_add(*size))
            .ok_or_else(||DataFlowError::Exhausted("frozen source byte budget".into()))?;
        if self.shared.store.remote_needs_staging(read.rows().map(|row|&row.allocation.location),allow_device)? {
            let location=staging.as_ref().ok_or_else(||DataFlowError::Invalid("frozen source requires registered Host staging".into()))?;
            bytes=bytes.checked_add(self.shared.store.staging_bytes(location,&sizes)?)
                .ok_or_else(||DataFlowError::Exhausted("frozen source staging bytes".into()))?;
        }
        if bytes>self.shared.limits.max_active_bytes {return Err(DataFlowError::Exhausted("frozen source byte budget".into()));}
        Ok(Pending {plan:WorkPlan::RemoteSource(RemoteSourceWork {allocation_operation:Some(allocation_operation),
            frozen:Some(Arc::new(Mutex::new(read))),events:std::sync::OnceLock::new(),scope,plans:vec![],metadata,staging,device_staging:BTreeMap::new(),allow_device,speculative:false,
            allowed_media:crate::global_param::tier_cost::AllowedSourceMedia::ALL}),
            bytes,waiting_for:None,after:vec![],frontier:vec![]})
    }
    pub fn validate_frozen_remote_source(&self,owner:OwnerToken,request:u64,operation:u64,
        expected:&[crate::service::remote::FrozenRangeDescriptor],allow_device:bool)->Result<()> {
        let (scope,frozen,device)={
            let state=self.shared.state.lock();self.check_owner(&state,owner)?;
            let id=requests::operation_job(&state,owner,request,operation)?;let job=&state.jobs[&id];
            if job.cancelled() {return Err(DataFlowError::Cancelled);}
            let Some(WorkPlan::RemoteSource(work))=job.pending.as_ref().map(|pending|&pending.plan) else {
                return Err(DataFlowError::Stale("original frozen source job is not live".into()));
            };
            let frozen=work.frozen.as_ref().ok_or_else(||DataFlowError::Invalid("source job is not private frozen ranges".into()))?;
            (work.scope.clone(),frozen.clone(),work.allow_device)
        };
        scope.check()?;
        let source=frozen.lock();
        if (device && !allow_device) || source.rows().len()!=expected.len()
            || !source.rows().zip(expected).all(|(row,descriptor)|descriptor.matches(row)) {
            return Err(DataFlowError::Stale("remote frozen selector differs from original source job".into()));
        }
        scope.check()
    }

    pub async fn wait_remote_source(&self,owner:OwnerToken,request:u64,operation:u64,timeout:Duration)->Result<()> {
        let deadline=Instant::now()+timeout;
        let admission_deadline=Instant::now()+Duration::from_millis(100).min(timeout);
        loop {
            let observed=self.shared.events.observe();
            let (running,retained)={let state=self.shared.state.lock();self.check_owner(&state,owner)?;let id=requests::operation_job(&state,owner,request,operation)?;let job=&state.jobs[&id];
                if job.cancelled() {return Err(DataFlowError::Cancelled);}
                if job.pending.as_ref().and_then(|p|p.plan.native_events()).is_some() {return Ok(());}
                // Frozen exports already own their original request operation.
                // Capacity is native scheduler backpressure, not refusal of a
                // new source. Keep observing that operation; never replay it.
                let retained=matches!(job.pending.as_ref().map(|pending|&pending.plan),
                    Some(WorkPlan::RemoteSource(work)) if work.frozen.is_some());
                match job.status() {
                    TransferStatus::WaitingCapacity if !retained=>return Err(DataFlowError::Capacity("remote source staging capacity".into())),
                    TransferStatus::Failed {error,quarantined:true}=>return Err(DataFlowError::Quarantined(error)),
                    TransferStatus::Failed {error,..}=>return Err(DataFlowError::Transfer(error)),_=>()}
                (matches!(job.status(),TransferStatus::Running),retained)
            };
            let now=Instant::now();
            if !running && !retained && now>=admission_deadline {return Err(DataFlowError::Capacity("remote source preparation not yet admitted".into()));}
            // Already-started staging is not a Busy/non-admission proof. Give
            // it the preparation deadline, and never cause automatic retries
            // to continually cancel a legitimate slow File/Device copy.
            if now>=deadline {return Err(DataFlowError::Transfer("remote source preparation deadline elapsed after admission".into()));}
            let events=self.shared.events.clone();
            let remaining=(if running || retained {deadline} else {admission_deadline}).saturating_duration_since(Instant::now());
            omni_native_runtime::io::observe(async move {events.wait_changed_async(observed).await;},Some(remaining)).await?;
        }
    }
    pub fn export_remote_source(&self,owner:OwnerToken,request:u64,operation:u64,channel:TcpStream)->Result<RemoteDescriptor> {
        let events={let state=self.shared.state.lock();self.check_owner(&state,owner)?;
            let id=requests::operation_job(&state,owner,request,operation)?;let job=&state.jobs[&id];
            if job.cancelled() {return Err(DataFlowError::Cancelled);}
            job.pending.as_ref().and_then(|p|p.plan.native_events())
                .ok_or_else(||if job.native_reader && !job.progress().terminal() {
                    DataFlowError::Busy("remote source physical preparation pending".into())
                }else{DataFlowError::Stale("remote source no longer attachable".into())})?};
        events.export_remote(channel)
    }
}
pub(super) async fn run(shared:&Shared,mut wave:Vec<(u64,Pending)>)->worker::Finished {
    let (id,mut pending)=wave.pop().unwrap();let WorkPlan::RemoteSource(work)=&pending.plan else {unreachable!()};
    let result=omni_native_runtime::task::catch_unwind(async {
        if let Some(events)=work.events.get() {events.take()?;Ok(true)} else {work.prepare(&shared.store).await?;Ok(false)}
    }).await.unwrap_or_else(|_|Err(DataFlowError::Quarantined("remote source preparation unwound".into())));
    let (event,outcome)=match result {
        Ok(false)=>(Event::CapacityUnavailable,None),
        Ok(true)=>if shared.state.lock().jobs.get_mut(&id).unwrap().admit_publication() {(Event::CommitConfirmed,Some(Outcome::NativeRead))} else {(Event::AbortConfirmed,None)},
        Err(DataFlowError::Capacity(_))=>(Event::CapacityUnavailable,None),
        Err(DataFlowError::DeviceCapacity(ticket))=>{pending.waiting_for=Some(vec![ticket]);(Event::CapacityUnavailable,None)},
        Err(error)=>(if matches!(error,DataFlowError::Quarantined(_)) {Event::CompletionUnknown}else {Event::AbortConfirmed},Some(Outcome::from_error(error)))};vec![(id,pending,event,outcome)]
}

#[cfg(test)]
mod source_ownership_tests {
    use super::*;
    use crate::{Transport,global_param::{local_transport::LocalTransport,replicas::AllocationPlan},
        memory::{Location,StorageMedium,ImportedHostWrite},global_param::request_refs::{GlobalRequestRefs,RankComponent,RankSelection}};
    use std::os::unix::net::UnixStream;

    #[test]
    fn queued_source_keeps_one_retention_across_capacity_retry_and_cancel() {
        let backend=Arc::new(LocalTransport::default());
        let location=Location {endpoint:"local".into(),epoch:1,pool:"source-retention".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        backend.register_location(location.clone(),1,8).unwrap();
        let store=Arc::new(ReplicaStore::new(backend.clone()));
        let refs=Arc::new(GlobalRequestRefs::new(1,16,store.clone()).unwrap());
        let scheduler=PhysicalTransfers::new(1,store.clone(),TransferLimits {workers:1,capacity:32,reserved_demand:1,max_records:64,max_active_bytes:4096,aging_ms:100}).unwrap();
        let owner=scheduler.open_owner().unwrap();scheduler.bind_global_references(owner,refs.clone()).unwrap();
        let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
        let target=ReplicaKey {layout:"rows".into(),location:location.clone()};
        let group=refs.prepare_allocation_group(&scope,1,AllocationPlan {target,page_bytes:8,read_pages:vec![].into(),cow_sources:vec![],scratch_pages:1, cow_copy_bytes: Vec::new()}.into()).unwrap();
        let participant=RankComponent {rank:0,component:0};
        let mut writes=group.prepare_rank_writes(vec![RankSelection {participant,branch:0,indices:vec![0]}]).unwrap();
        let (server,client)=UnixStream::pair().unwrap();
        let mut host=unsafe {ImportedHostWrite::open(writes.export_host(participant,server).unwrap(),client)}.unwrap();
        unsafe {host.close().unwrap();}
        let deadline=Instant::now()+Duration::from_secs(5);
        while writes.poll()!=Poll::Ready(ProducerOutcome::Complete) {assert!(Instant::now()<deadline);std::thread::yield_now();}
        let ranges=writes.freeze_for_transfer().unwrap();let allocation=ranges.row(0).unwrap().allocation.clone();
        let foreign_scope=Arc::new(RequestScope::new(owner,1,Arc::new(std::sync::atomic::AtomicBool::new(false))));
        assert!(matches!(scheduler.source_pending(foreign_scope,1,ranges.retain(&[0]).unwrap(),
            Arc::new(RedisMetadata::new_local("foreign-source").unwrap()),Some(location.clone()),false),
            Err(DataFlowError::Stale(_))),"matching numeric IDs cannot substitute the original scope");
        let pending=scheduler.source_pending(scope.clone(),1,ranges.retain(&[0]).unwrap(),
            Arc::new(RedisMetadata::new_local("source-retention").unwrap()),Some(location.clone()),false).unwrap();
        assert!(backend.free_replica(&allocation).is_err(),"queued job must already retain its actual source slot");
        let WorkPlan::RemoteSource(work)=&pending.plan else {unreachable!()};
        let original=Arc::downgrade(work.frozen.as_ref().unwrap());
        for _ in 0..2 {
            assert!(matches!(omni_native_runtime::task::block_on(work.prepare(&store)),Err(DataFlowError::Capacity(_)|DataFlowError::DeviceCapacity(_))));
            assert!(Arc::ptr_eq(&original.upgrade().unwrap(),work.frozen.as_ref().unwrap()));
            assert!(backend.free_replica(&allocation).is_err());
        }
        scope.cancel();refs.release_request(owner,1).unwrap();
        drop(ranges);drop(writes);drop(group);drop(host);
        assert_eq!(backend.pool_usage(&location).unwrap().available,0);
        drop(pending);assert!(original.upgrade().is_none());
        assert_eq!(backend.pool_usage(&location).unwrap().available,1);
    }

    #[test]
    fn block_cyclic_single_page_per_rank_exports_as_zero_copy_source_slice() {
        use super::single_contiguous_source_slice;
        use crate::core::layout::{Codec, DType, LayoutLimits, LayoutSpec, ReshardPlan, ShardSpec, TensorSchema};
        use std::collections::BTreeSet;
        let limits = LayoutLimits {
            max_atoms: 65536,
            max_shards: 64,
            max_page_bytes: 1 << 30,
            max_copy_steps: 1 << 24,
            max_batch_pages: 4096,
            max_batch_bytes: 1 << 34,
        };
        let tensor = TensorSchema {
            page_size: 64,
            mid_shape: vec![1],
            post_shape: vec![576],
            dtype: DType::F16,
            dummy_prefix_rows: 64,
            sliding_window: None,
        };
        let multi_sub = LayoutSpec {
            version: 2,
            sub_axes: vec![vec!["k".into(), "v".into()]],
            slice_axes: vec![vec!["h0".into()]],
            tensor: tensor.clone(),
            codec: Codec::L1Block {},
        };
        let half_bytes = 64 * 576 * 2;
        for (idx, sub) in ["k", "v"].into_iter().enumerate() {
            let target = LayoutSpec {
                sub_axes: vec![vec![sub.into()]],
                ..multi_sub.clone()
            };
            let plan = ReshardPlan::build_projection(
                vec![ShardSpec { id: "s0".into(), layout: multi_sub.clone(), peer: None, replica_group: None }],
                vec![ShardSpec { id: "target".into(), layout: target, peer: None, replica_group: None }],
                limits,
            ).unwrap();
            let bound = plan.bind_sources(&BTreeSet::from(["s0".to_string()])).unwrap();
            assert_eq!(
                single_contiguous_source_slice(&bound, bound.target_extents()["target"]),
                Some((idx * half_bytes, half_bytes)),
            );
        }
        let multi_head = LayoutSpec {
            version: 2,
            sub_axes: vec![vec!["k".into()]],
            slice_axes: vec![vec!["h0".into(), "h1".into()]],
            tensor,
            codec: Codec::L1Block {},
        };
        let head_slice = LayoutSpec {
            slice_axes: vec![vec!["h0".into()]],
            ..multi_head.clone()
        };
        let plan = ReshardPlan::build_projection(
            vec![ShardSpec { id: "s0".into(), layout: multi_head, peer: None, replica_group: None }],
            vec![ShardSpec { id: "target".into(), layout: head_slice, peer: None, replica_group: None }],
            limits,
        ).unwrap();
        let bound = plan.bind_sources(&BTreeSet::from(["s0".to_string()])).unwrap();
        assert_eq!(single_contiguous_source_slice(&bound, bound.target_extents()["target"]), None);
    }
}

fn single_contiguous_source_slice(
    bound: &crate::core::layout::BoundPlan,
    target_bytes: usize,
) -> Option<(usize, usize)> {
    let runs = bound.strided_copies();
    if runs.len() != 1 {
        return None;
    }
    let run = &runs[0];
    let contiguous = run.num_rows == 1
        || (run.src_stride == run.row_bytes && run.dst_stride == run.row_bytes);
    let run_bytes = run.row_bytes.checked_mul(run.num_rows)?;
    if contiguous
        && run.source_id == "s0"
        && run.target_id == "target"
        && run.dst_offset == 0
        && run_bytes == target_bytes
    {
        Some((run.src_offset, target_bytes))
    } else {
        None
    }
}
