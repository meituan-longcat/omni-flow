//! A persistent authenticated connection uses one original background job.
//! Versions coalesce in its control payload; IO remains in the native watcher.
use super::*;
use super::{preload_control::Control,preload_batch::{Commands,Batch},sequence_materializer::{SequenceFence,SequenceMaterialization,SequenceMaterializer,SequencePageTarget}};
use crate::{lifecycle::RequestScope,global_param::metadata::redis::{RedisMetadata,RedisReadLease},memory::ReadOutcome};
use std::{net::TcpStream,task::Poll};

#[derive(Clone,Serialize)]
pub struct PreloadBinding {
    pub parameter:String,
    pub revision:String,
    pub schema:String,
    pub component:String,
    pub bytes:usize,
    pub target:ReplicaKey,
    pub fallback:Option<ReplicaKey>,
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub page_stripe:Option<crate::service::models::PageStripe>,
}
struct StagedStreamBuffer {
    total_stages: u32,
    received_stages: std::collections::BTreeSet<u32>,
    reservation: Option<Arc<Mutex<crate::global_param::replicas::StagedIncomingReservation>>>,
    registry_id: Option<u64>,
    logical_pages: HashSet<crate::global_param::replicas::LogicalPageKey>,
    /// True once any wave in this stream carried `commit=true`. Stored on the
    /// stream buffer so out-of-order stage/commit arrival across concurrent
    /// TP/PP/async-stream senders still publishes as soon as the final wave
    /// makes `all_written() == true`.
    commit_seen: bool,
    /// True after an earlier stage in this stream dropped speculative
    /// reservation under capacity pressure or foreground takeover so follow-up
    /// stages of the same stream skip redundant `prepare_incoming` + `reclaim_group`
    /// churn and defer cleanly to full post-publish / foreground demand.
    skipped: bool,
    last_updated: Instant,
}
struct Phase {
    protected:HashSet<crate::global_param::replicas::LogicalPageKey>,
    force_fallback:bool,
    sources:std::collections::BTreeMap<PageIdentity,Vec<crate::global_param::metadata::redis::PublishedReplica>>,
    remote_blocks:std::collections::BTreeMap<String,usize>,
    version:u64,
    staged:Option<super::preload_protocol::StagedUpdateMeta>,
    staged_reservation:Option<Arc<Mutex<crate::global_param::replicas::StagedIncomingReservation>>>,
    commit_reservation_on_done:bool,
    macro_mount_targets:Vec<(PageIdentity,ReplicaKey)>,
    targets:VecDeque<(PageIdentity,ReplicaKey)>,
    pages:Vec<SequencePageTarget>,
    readers:Vec<RedisReadLease>,
    metadata_bytes:usize,
    prepared:Option<PreparedMaterialization>,
}
pub(super) struct PreloadWork {
    scope:Arc<RequestScope>,pub(super) control:Arc<Commands>,bindings:Vec<PreloadBinding>,metadata:Arc<RedisMetadata>,materializer:Arc<dyn SequenceMaterializer>,
    phase:omni_native_runtime::io::AsyncMutex<Option<Phase>>,events:std::sync::OnceLock<Arc<native_fence::NativeFence>>,retry:Mutex<Option<Instant>>,
    max_metadata_bytes:usize,binding_bytes:usize,session:Option<String>,required:bool,
    pub admitted_bytes:std::sync::atomic::AtomicUsize,
    phase_started_ns:std::sync::atomic::AtomicU64,
    staged_streams:Mutex<BTreeMap<u64, StagedStreamBuffer>>,
}
struct WatchedIo {control:Arc<Commands>,inner:Box<dyn SequenceMaterialization>}
impl SequenceMaterialization for WatchedIo {
    fn detach_initiator(&mut self) {self.inner.detach_initiator();}
    fn poll(&mut self)->Poll<ReadOutcome> {if self.control.poll().is_err() {self.inner.cancel();}self.inner.poll()}
    fn poll_with(&mut self, cx: &mut crate::memory::PollContext<'_>) -> Poll<ReadOutcome> {if self.control.poll().is_err() {self.inner.cancel();}self.inner.poll_with(cx)}
    fn cancel(&mut self) {self.control.cancel();self.inner.cancel();}
    fn finish(&mut self)->super::sequence_materializer::MaterializerFuture<'_,()> {self.inner.finish()}
    fn advance(&mut self)->super::sequence_materializer::MaterializerFuture<'_,bool> {self.inner.advance()}
}
impl PreloadBinding {
    pub(super) fn matches(&self,page:&PageIdentity)->bool {
        (self.parameter.as_str(),self.revision.as_str(),self.schema.as_str(),self.component.as_str())
            ==(page.parameter.as_ref(),page.revision.as_ref(),page.schema.as_ref(),page.component.as_ref())
    }
    pub(super) fn owns_logical_index(&self, page_index: Option<u32>) -> bool {
        let Some(stripe) = self.page_stripe.filter(|s| !s.is_full()) else {
            return true;
        };
        match page_index {
            Some(idx) => stripe.owns(idx as usize),
            None => true,
        }
    }
}
/// The wire assignments contain flat page identities, not physical slot
/// groups. Stream and assigned commands share this one target projection.
/// Sorting by logical slot makes its components contiguous; it preserves the
/// component order and each component's declared binding order without a
/// second map of cloned resource keys. These are scheduling rows, never owners.
fn project_targets(
    pages: Vec<PageIdentity>,
    bindings: &[PreloadBinding],
    metadata_bytes: &mut usize,
    max_metadata_bytes: usize,
) -> Result<Vec<(PageIdentity, ReplicaKey)>> {
    project_targets_indexed(pages, &BTreeMap::new(), bindings, metadata_bytes, max_metadata_bytes)
}
fn project_targets_indexed(mut pages:Vec<PageIdentity>,page_indices:&BTreeMap<PageIdentity,u32>,bindings:&[PreloadBinding],metadata_bytes:&mut usize,
    max_metadata_bytes:usize)->Result<Vec<(PageIdentity,ReplicaKey)>> {
    pages.sort_unstable_by(|a,b|(&a.parameter,&a.revision,&a.schema,a.page_id,&a.component)
        .cmp(&(&b.parameter,&b.revision,&b.schema,b.page_id,&b.component)));
    if pages.windows(2).any(|pair|pair[0]==pair[1]) {return Err(DataFlowError::Invalid("duplicate preload page".into()));}
    let mut by_component:HashMap<(&str,&str,&str,&str),Vec<usize>,ahash::RandomState>=HashMap::default();
    let mut known_schemas:HashSet<(&str,&str,&str),ahash::RandomState>=HashSet::default();
    for (index,binding) in bindings.iter().enumerate() {
        by_component.entry((binding.parameter.as_str(),binding.revision.as_str(),binding.schema.as_str(),binding.component.as_str()))
            .or_default().push(index);
        known_schemas.insert((binding.parameter.as_str(),binding.revision.as_str(),binding.schema.as_str()));
    }
    let mut targets=Vec::with_capacity(pages.len());
    for page in pages {
        let key=(page.parameter.as_ref(),page.revision.as_ref(),page.schema.as_ref(),page.component.as_ref());
        let logical_idx = page_indices.get(&page).copied();
        if let Some(indices)=by_component.get(&key) {
            for &index in indices {
                let binding=&bindings[index];
                if !binding.owns_logical_index(logical_idx) {
                    continue;
                }
                // Keep the existing conservative accounting, including selected
                // target/fallback descriptors and later materializer projections.
                *metadata_bytes=metadata_bytes.checked_add(4*(super::preload_protocol::page_bytes(&page)
                    +key_bytes(&binding.target).max(binding.fallback.as_ref().map_or(0,key_bytes))+128))
                    .filter(|bytes|*bytes<=max_metadata_bytes)
                    .ok_or_else(||DataFlowError::Exhausted("preload expanded target metadata budget".into()))?;
                targets.push((page.clone(),binding.target.clone()));
            }
        } else if !known_schemas.contains(&(page.parameter.as_ref(),page.revision.as_ref(),page.schema.as_ref())) {
            return Err(DataFlowError::Invalid("preload page outside registered target binding".into()));
        }
        // Other PP stages can own different components in the same schema.
        // Expand only this MM's declared bindings; never infer missing members.
    }
    Ok(targets)
}

/// Returns true when any non-background foreground transfer job (excluding this
/// preload receiver itself) is queued or executing in the scheduler, unless
/// this preload was explicitly demand-boosted for an active foreground request.
fn foreground_active_for_preload(shared:&Shared,self_id:u64)->bool {
    let state=shared.state.lock();
    if state.jobs.get(&self_id).is_some_and(|job|job.preload_demand_boost) {
        return false;
    }
    let non_background_pending=state.queue.iter().any(|id| {
        *id!=self_id && state.jobs.get(id).is_some_and(|job| {
            !job.cancelled()
                && !job.preload_demand_boost
                && !job.shutdown_owned
                && !job.cleanup
                && job.pending.as_ref().is_some_and(|pending|!pending.plan.background())
        })
    });
    if non_background_pending {return true;}
    state.executing_ids.iter().any(|id| {
        *id!=self_id && state.jobs.get(id).is_some_and(|job| {
            !job.cancelled()
                && !job.shutdown_owned
                && !job.cleanup
                && job.preload.is_none()
                && job.preload_receiver.is_none()
        })
    })
}

fn select_preload_sources(
    store:&ReplicaStore,
    page:&PageIdentity,
    target:&ReplicaKey,
    target_bytes:usize,
    sources:&[crate::global_param::metadata::redis::PublishedReplica],
)->Result<Option<Vec<crate::global_param::metadata::redis::PublishedReplica>>> {
    let selected=store.select_reshard_sources(page,target,sources)?;
    // Schemas without a TP LayoutSpec require exact layout/extent.
    let target_id = crate::global_param::metadata::redis::PublishedReplica::id_for(target)?;
    let target_epoch = target.location.epoch.to_string();
    Ok(selected.or_else(|| {
        sources.iter()
            .find(|source| {
                source.layout == target.layout
                    && source.bytes.parse::<usize>().ok() == Some(target_bytes)
                    && !(source.id == target_id
                        && source.provider == target.location.endpoint
                        && source.epoch == target_epoch)
            })
            .cloned()
            .map(|row|vec![row])
    }))
}

fn reorder_local_first(
    endpoint:&str,
    local_rows:&[crate::global_param::metadata::redis::PublishedReplica],
    sources:&mut Vec<crate::global_param::metadata::redis::PublishedReplica>,
) {
    if local_rows.is_empty() && !sources.iter().any(|row|row.provider==endpoint) {
        return;
    }
    let mut ordered=Vec::with_capacity(local_rows.len()+sources.len());
    for row in local_rows {
        if !ordered.contains(row) {ordered.push(row.clone());}
    }
    for row in sources.iter() {
        if row.provider==endpoint && !ordered.contains(row) {ordered.push(row.clone());}
    }
    for row in sources.drain(..) {
        if !ordered.contains(&row) {ordered.push(row);}
    }
    *sources=ordered;
}

fn same_logical_page(a:&PageIdentity,b:&PageIdentity)->bool {
    (&a.parameter,&a.revision,&a.schema,a.page_id)==(&b.parameter,&b.revision,&b.schema,b.page_id)
}

/// Revoke batches for the same session/target, or intersecting exact content
/// and targets across sessions where a speculative canonical claim can block.
/// This local scheduler step never waits while owning a worker. The demand
/// retries after original preload jobs finish their physical drain.
pub(super) fn demand_ready<'a,P:std::borrow::Borrow<PageIdentity>>(shared:&Shared,scope:&RequestScope,
    pages:impl Iterator<Item=(P,&'a ReplicaKey)>+Clone)->Result<bool> {
    // A compatible in-flight cache fill is joined by its actual slot. Do not
    // cancel its original preload before the demand can register a consumer.
    // A batch cannot be partly cancelled, so preserve it if any requested page
    // uses that same receiver's fill; private/cold capacity takeover is separate.
    if shared.state.lock().preload_receivers.is_empty() {scope.check()?;return Ok(true);}
    let materialized:Vec<(PageIdentity,&'a ReplicaKey)>=pages.map(|(page,target)|(page.borrow().clone(),target)).collect();
    if materialized.is_empty() {scope.check()?;return Ok(true);}
    let mut unique_targets:Vec<&'a ReplicaKey>=Vec::new();
    for &(_,target) in &materialized {
        if !unique_targets.contains(&target) {unique_targets.push(target);}
    }
    let shareable:Vec<&(PageIdentity,&'a ReplicaKey)>=materialized.iter()
        .filter(|(page,target)|shared.store.shared_copy(page,target).is_some()).collect();
    demand_ready_matching(shared,scope,|control| {
        if !control.touches_targets(&unique_targets) {return false;}
        if !shareable.is_empty() && control.conflicts(shareable.iter().map(|(page,target)|(page,*target))) {return false;}
        control.conflicts(materialized.iter().map(|(page,target)|(page,*target)))
            || control.conflicts_targets(scope.session_id(),unique_targets.iter().copied())
    },|control,available|control.conflicts(materialized.iter().map(|(page,target)|(page,*target))) && control.can_join(&shared.store,available))
}
/// Cold/private allocation has no published page keys. Use the original
/// session and actual physical target pools, never a model or backend label.
pub(super) fn demand_targets_ready<'a>(shared:&Shared,scope:&RequestScope,
    targets:impl Iterator<Item=&'a ReplicaKey>+Clone)->Result<bool> {
    demand_ready_matching(shared,scope,|control|control.conflicts_targets(scope.session_id(),targets.clone()),|_,_|false)
}
fn demand_ready_matching(shared:&Shared,scope:&RequestScope,matches:impl Fn(&Commands)->bool,
    join:impl Fn(&Commands,usize)->bool)->Result<bool> {
    scope.check()?;
    let (candidates,available)={let state=shared.state.lock();
        (state.preload_receivers.iter().filter_map(|id| {
            let job=&state.jobs[id];
            if job.releasable() {return None;}
            let preparing=match job.pending.as_ref().map(|pending|&pending.plan) {
                Some(WorkPlan::Preload(work))=>work.events().is_none(),
                // The original worker owns the moving Pending while it runs.
                None=>true,_=>false,
            };
            job.preload_receiver.as_ref().and_then(std::sync::Weak::upgrade).map(|control|(*id,control,preparing))
        }).collect::<Vec<_>>(),state.bytes.available(shared.limits.max_active_bytes))};
    // Pool observations and publication roster scans never own the scheduler
    // lock. Recheck the original jobs before committing cancellation below.
    let selected=candidates.into_iter().filter(|(_,control,_)|matches(control))
        .map(|(id,control,preparing)| {let joining=preparing && join(&control,available);
            if crate::util::ttft_diagnostics_enabled() {
                eprintln!("[ttft.v2.preload.demand] request={} operation={id:?} preparing={preparing} joining={joining} available_bytes={available}",scope.request());
            }
            (id,control,joining)}).collect::<Vec<_>>();
    let mut state=shared.state.lock();scope.check()?;
    let mut controls=Vec::new();let mut uncertain=false;
    let mut waiting=false;
    let mut boosted=Vec::new();
    // Validate the complete selection before cancelling any original job.
    // Iterate only the derived receiver index, never all unrelated requests.
    for (id,control,joining) in selected {
        let Some(job)=state.jobs.get(&id) else {continue};
        if job.releasable() {continue;}
        if job.binding.is_some_and(|binding|binding.owner==scope.owner().id && binding.request==scope.request()) {
            return Err(DataFlowError::Invalid("preload takeover requires a separate speculative request scope".into()));
        }
        uncertain|=job.progress()==Progress::Quarantined;
        waiting=true;
        if !joining {controls.push((id,control));} else {boosted.push(id);}
    }
    for (id,_) in &controls {state.jobs.get_mut(id).unwrap().cancel();}
    for id in boosted {state.jobs.get_mut(&id).unwrap().preload_demand_boost=true;}
    drop(state);
    let ready=!waiting;
    for (_,control) in controls {control.cancel();}
    if !ready {shared.events.notify();}
    if uncertain {return Err(DataFlowError::Transfer("preload takeover physical IO remains unconfirmed".into()));}
    Ok(ready)
}
impl PhysicalTransfers {
    pub fn submit_preload_receiver(&self,owner:OwnerToken,request:u64,operation:u64,bindings:Vec<PreloadBinding>,
        metadata:Arc<RedisMetadata>,materializer:Arc<dyn SequenceMaterializer>,channel:TcpStream,
        max_pages:usize,max_metadata_bytes:usize,on_close:Box<dyn Fn()+Send+Sync>)->Result<Vec<OperationReport>> {
        self.submit_preload_receiver_session(owner,request,operation,bindings,metadata,materializer,channel,max_pages,max_metadata_bytes,on_close,None)
    }
    pub fn submit_preload_receiver_session(&self,owner:OwnerToken,request:u64,operation:u64,bindings:Vec<PreloadBinding>,
        metadata:Arc<RedisMetadata>,materializer:Arc<dyn SequenceMaterializer>,channel:TcpStream,
        max_pages:usize,max_metadata_bytes:usize,on_close:Box<dyn Fn()+Send+Sync>,session:Option<String>)->Result<Vec<OperationReport>> {
        self.submit_preload_receiver_session_timeout(owner,request,operation,bindings,metadata,materializer,channel,
            max_pages,max_metadata_bytes,on_close,session,crate::global_param::limits::PRELOAD_DEFAULT_IDLE_TIMEOUT)
    }
    pub fn submit_preload_receiver_session_timeout(&self,owner:OwnerToken,request:u64,operation:u64,bindings:Vec<PreloadBinding>,
        metadata:Arc<RedisMetadata>,materializer:Arc<dyn SequenceMaterializer>,channel:TcpStream,
        max_pages:usize,max_metadata_bytes:usize,on_close:Box<dyn Fn()+Send+Sync>,session:Option<String>,collection_timeout:Duration)->Result<Vec<OperationReport>> {
        self.submit_preload_receiver_channels(owner,request,operation,bindings,metadata,materializer,vec![channel],
            max_pages,max_metadata_bytes,on_close,session,collection_timeout,None,None)
    }
    /// The allocator supplies the complete authenticated source connection set.
    /// This one-shot batch uses this original owner/request/operation as its
    /// identity. Remote roster installation and demand routing must retain it.
    pub fn submit_preload_batch_receiver(&self,owner:OwnerToken,request:u64,operation:u64,bindings:Vec<PreloadBinding>,
        metadata:Arc<RedisMetadata>,materializer:Arc<dyn SequenceMaterializer>,mut assigned:Vec<(PreloadSourceAssignment,TcpStream)>,
        max_pages:usize,max_metadata_bytes:usize,on_close:Box<dyn Fn()+Send+Sync>,session:Option<String>,collection_timeout:Duration)->Result<Vec<OperationReport>> {
        if assigned.is_empty() || assigned.len()>64 {return Err(DataFlowError::Invalid("preload assigned connection bound".into()));}
        for (member,_) in &assigned {member.validate()?;}
        assigned.sort_unstable_by(|a,b|a.0.source.participant.cmp(&b.0.source.participant));
        if assigned.windows(2).any(|pair|pair[0].0.source.participant==pair[1].0.source.participant) {
            return Err(DataFlowError::Invalid("duplicate assigned preload source".into()));
        }
        let (members,channels):(Vec<_>,Vec<_>)=assigned.into_iter().unzip();
        self.submit_preload_receiver_channels(owner,request,operation,bindings,metadata,materializer,channels,
            max_pages,max_metadata_bytes,on_close,session,collection_timeout,Some(members),None)
    }
    /// Install the allocator's immutable roster before any source connects.
    /// The original request/operation ledger owns collection, expiry and IO.
    /// RPC installation supplies the wire target; in-process bindings may omit
    /// it, but such an operation cannot accept a wire attachment with a target.
    pub fn install_preload_batch_receiver(&self,owner:OwnerToken,request:u64,operation:u64,bindings:Vec<PreloadBinding>,
        metadata:Arc<RedisMetadata>,materializer:Arc<dyn SequenceMaterializer>,mut members:Vec<PreloadSourceAssignment>,
        max_pages:usize,max_metadata_bytes:usize,on_close:Box<dyn Fn()+Send+Sync>,session:Option<String>,collection_timeout:Duration,target:Option<PreloadTarget>)->Result<Vec<OperationReport>> {
        if let Some(target)=&target {target.validate()?;}
        members.sort_unstable_by(|a,b|a.source.participant.cmp(&b.source.participant));
        // Freeze the unordered projection before hashing the operation, not
        // only inside Batch::install after admission has already been checked.
        for member in &mut members {member.pages.sort_unstable();}
        self.submit_preload_receiver_channels(owner,request,operation,bindings,metadata,materializer,vec![],
            max_pages,max_metadata_bytes,on_close,session,collection_timeout,Some(members),target)
    }
    /// Attach to the original installed operation. No lookup by session, host
    /// count or newly arrived source is allowed to create another generation.
    pub fn attach_preload_batch_source(&self,owner:OwnerToken,request:u64,operation:u64,member:&PreloadSourceMember,channel:TcpStream)->Result<()> {
        self.attach_preload_batch_source_owned(owner,request,operation,member,channel,None,None,Box::new(||{}))
    }
    pub fn attach_preload_batch_source_owned(&self,owner:OwnerToken,request:u64,operation:u64,member:&PreloadSourceMember,channel:TcpStream,
        session:Option<&str>,target:Option<&PreloadTarget>,close:Box<dyn Fn()+Send+Sync>)->Result<()> {
        let state=self.shared.state.lock();self.check_owner(&state,owner)?;
        if state.stopping {return Err(DataFlowError::Stopping);}
        let id=requests::operation_job(&state,owner,request,operation)?;let job=&state.jobs[&id];
        if job.cancelled() || job.releasable() || job.progress()==Progress::Quarantined {
            return Err(DataFlowError::Stale("preload operation no longer accepts sources".into()));
        }
        let control=job.preload_receiver.as_ref().and_then(std::sync::Weak::upgrade)
            .ok_or_else(||DataFlowError::Stale("original preload receiver absent".into()))?;
        // Serialize this local attachment with the original job's cancellation.
        // attach performs no callbacks, remote handshake or physical IO.
        control.attach(member,channel,session,target,close)?;drop(state);self.shared.events.notify();Ok(())
    }
    fn submit_preload_receiver_channels(&self,owner:OwnerToken,request:u64,operation:u64,bindings:Vec<PreloadBinding>,
        metadata:Arc<RedisMetadata>,materializer:Arc<dyn SequenceMaterializer>,mut channels:Vec<TcpStream>,
        max_pages:usize,max_metadata_bytes:usize,on_close:Box<dyn Fn()+Send+Sync>,session:Option<String>,collection_timeout:Duration,members:Option<Vec<PreloadSourceAssignment>>,target:Option<PreloadTarget>)->Result<Vec<OperationReport>> {
        if bindings.is_empty() || bindings.len()>4096 {return Err(DataFlowError::Invalid("preload binding bound".into()));}
        let binding_bytes=bindings.iter().map(|b|std::mem::size_of::<PreloadBinding>()+b.parameter.capacity()+b.revision.capacity()+b.schema.capacity()+b.component.capacity()+key_bytes(&b.target)+b.fallback.as_ref().map_or(0,key_bytes)).sum::<usize>();
        // Assigned commands retain an immutable target projection for demand
        // takeover even while the worker owns its phase outside the job slot.
        let binding_bytes=if members.is_some() {binding_bytes.saturating_mul(2)} else {binding_bytes};
        // The installed wire manifest is retained by the same job, so account
        // for it alongside the immutable binding projection.
        let binding_bytes=binding_bytes.saturating_add(target.as_ref().map_or(0,|target|
            std::mem::size_of::<PreloadTarget>()+target.role.capacity()+target.endpoint.capacity()+target.revision.capacity()
                +target.parameters.capacity()*std::mem::size_of::<String>()
                +target.parameters.iter().map(String::capacity).sum::<usize>()));
        if binding_bytes>max_metadata_bytes/4 {return Err(DataFlowError::Capacity("preload binding metadata budget".into()));}
        for binding in &bindings {if binding.bytes==0 {return Err(DataFlowError::Invalid("preload page bytes".into()));}binding.target.validate()?;if let Some(fallback)=&binding.fallback {fallback.validate()?;}PageIdentity {parameter:binding.parameter.clone().into(),revision:binding.revision.clone().into(),schema:binding.schema.clone().into(),component:binding.component.clone().into(),page_id:0}.validate()?;}
        if let Some(members)=&members {
            for member in members {
                member.validate()?;
                for page in &member.pages {
                    if !bindings.iter().any(|binding|
                        (binding.parameter.as_str(),binding.revision.as_str(),binding.schema.as_str(),binding.component.as_str())==
                        (page.parameter.as_ref(),page.revision.as_ref(),page.schema.as_ref(),page.component.as_ref())) {
                        return Err(DataFlowError::Invalid("assigned preload page outside target binding".into()));
                    }
                }
            }
        }
        self.submit_request_work_with_scope(owner,request,"preload_receiver",Vec::new(),false,vec![(operation,(bindings,members,session,target))],|mut plans,existing_scope| {
            let (bindings,members,session,target)=plans.pop().unwrap().1;
            let scope=match existing_scope {
                Some(scope)=>scope,
                None=>self.request_scopes(&[(owner,request)])?.remove(0),
            };
            if let Some(session)=session.as_deref() {scope.bind_session(session)?;}
            let required=members.is_some();
            let control=Arc::new(if required {Commands::Batch(if channels.is_empty() {
                Batch::install(members.unwrap(),scope.clone(),max_pages,max_metadata_bytes,collection_timeout,on_close)?
            } else {Batch::new(channels,members.unwrap(),scope.clone(),max_pages,max_metadata_bytes,collection_timeout,on_close)?},bindings.clone(),target)}
                else {Commands::Stream(Control::new(channels.pop().unwrap(),scope.clone(),max_pages,max_metadata_bytes,collection_timeout,on_close)?)});
            Ok(vec![Pending {plan:WorkPlan::Preload(PreloadWork {scope,control,bindings,metadata,materializer,max_metadata_bytes,binding_bytes,session,required,
                phase:omni_native_runtime::io::AsyncMutex::new(None),events:std::sync::OnceLock::new(),retry:Mutex::new(None),admitted_bytes:std::sync::atomic::AtomicUsize::new(0),
                phase_started_ns:std::sync::atomic::AtomicU64::new(0),
                staged_streams:Mutex::new(BTreeMap::new())}),bytes:0,waiting_for:None,after:vec![],frontier:vec![]}])
        })
    }
}
impl PreloadWork {
    pub(crate) fn scheduler_rank(&self) -> u8 {
        self.control
            .target()
            .map_or(1, PreloadTarget::scheduler_rank)
    }

    pub(super) fn active_phase_elapsed(&self)->Option<Duration> {
        let started=self.phase_started_ns.load(Ordering::Acquire);
        if started==0 {return None;}
        let now=crate::util::monotonic_ns();
        Some(Duration::from_nanos(now.saturating_sub(started)))
    }
    pub(super) fn has_active_staged_streams(&self) -> bool {
        let ttl = crate::global_param::replicas::staged_stream_ttl();
        let now = Instant::now();
        let streams = self.staged_streams.lock();
        streams.values().any(|buf| {
            now.saturating_duration_since(buf.last_updated) < ttl
                && buf.reservation.as_ref().is_none_or(|res| {
                    let guard = res.lock();
                    guard.is_safe() && !guard.takeover_requested()
                })
        })
    }
    pub(super) fn diagnostic_descriptor_leases(&self)->Option<usize> {
        self.phase.try_lock().ok().map(|phase|phase.as_ref().map_or(0,|phase|
            phase.readers.iter().map(|lease|lease.descriptors().len()).sum()))
    }
    pub fn events(&self)->Option<&Arc<native_fence::NativeFence>> {self.events.get()}
    pub fn retry_at(&self)->Option<Instant> {*self.retry.lock()}
    pub fn capacity_tickets(&self,events:&CapacityEvents)->Option<Vec<CapacityTicket>> {
        self.phase.try_lock().ok()?.as_ref().and_then(|phase|if phase.prepared.is_some() || self.events().is_some_and(|events|events.has_sequence()) {None} else {self.materializer.capacity_tickets(events,&phase.pages)})
    }
    pub fn target_locations(&self)->Vec<crate::memory::Location> {
        self.bindings.iter().flat_map(|binding|std::iter::once(&binding.target).chain(binding.fallback.iter())).map(|key|key.location.clone()).collect::<BTreeSet<_>>().into_iter().collect()
    }
    async fn release_readers(&self,phase:&mut Phase)->Result<()> {
        while let Some(reader)=phase.readers.last() {self.metadata.release(reader).await?;phase.readers.pop();}Ok(())
    }
    // Retry only an unstarted wave whose primary has a registered first cold
    // tier. Re-resolve sources because the cold tier may use a canonical layout.
    // Cold capacity is reclaimed in place; it never causes a tier traversal.
    async fn retry_cold(&self,phase:&mut Phase)->Result<bool> {
        if !phase.pages.iter().any(|page|self.bindings.iter().any(|b|
            b.matches(&page.page) && b.target==page.target && b.fallback.is_some())) {return Ok(false);}
        phase.prepared.take();self.release_readers(phase).await?;
        for page in phase.pages.drain(..).rev() {phase.targets.push_front((page.page,page.target));}
        phase.force_fallback=true;
        self.admitted_bytes.store(0,Ordering::Release);
        *self.retry.lock()=Some(Instant::now());
        Ok(true)
    }
    async fn retry_reclaim(&self,shared:&Shared,phase:&mut Phase)->Result<bool> {
        self.scope.check()?;
        // Eviction can need the same sources. Drop this attempt's descriptor
        // leases first; protected content IDs survive until the version ends.
        phase.prepared.take();self.release_readers(phase).await?;
        let targets=phase.pages.iter().map(|page|page.target.clone()).collect::<Vec<_>>();
        if !worker::reclaim_preload_capacity(shared,&targets,&phase.protected).await? {return Ok(false);}
        self.scope.check()?;
        for page in phase.pages.drain(..).rev() {phase.targets.push_front((page.page,page.target));}
        self.admitted_bytes.store(0,Ordering::Release);
        *self.retry.lock()=Some(Instant::now());
        Ok(true)
    }
    fn expire_stale_staged_streams(&self, shared: &Shared, now: Instant) {
        let ttl = crate::global_param::replicas::staged_stream_ttl();
        shared.store.expire_staged_reservations(ttl);
        let mut streams = self.staged_streams.lock();
        if streams.is_empty() {
            return;
        }
        streams.retain(|&_sid, buf| {
            // If foreground Decode already adopted this reservation, it was removed
            // from `store.staged_reservations` and is now owned solely by Decode's
            // request lifecycle (never governed by preload TTL).
            if let Some(reg_id) = buf.registry_id {
                if !shared.store.has_live_staged_reservation(reg_id) {
                    return false;
                }
            }
            if buf.reservation.as_ref().is_some_and(|r| r.lock().takeover_requested()) {
                return false;
            }
            now.saturating_duration_since(buf.last_updated) < ttl
        });
    }
    async fn ensure_staged_reservation(
        &self,
        shared: &Shared,
        stream_id: u64,
        logical_pages: &HashSet<crate::global_param::replicas::LogicalPageKey>,
        logical_indices: &HashMap<crate::global_param::replicas::LogicalPageKey, u32, ahash::RandomState>,
        force_fallback: bool,
    ) -> Result<Option<Arc<Mutex<crate::global_param::replicas::StagedIncomingReservation>>>> {
        let existing_state = {
            let streams = self.staged_streams.lock();
            streams.get(&stream_id).map(|s| (s.skipped, s.registry_id, s.reservation.clone()))
        };
        if let Some((true, _, _)) = existing_state {
            return Ok(None);
        }
        if let Some((_, reg_id, Some(existing))) = existing_state {
            let usable = {
                let guard = existing.lock();
                guard.is_safe() && !guard.takeover_requested()
            };
            if usable && reg_id.is_none_or(|id| shared.store.has_live_staged_reservation(id)) {
                return Ok(Some(existing));
            }
            if let Some(entry) = self.staged_streams.lock().get_mut(&stream_id) {
                entry.reservation = None;
                entry.registry_id = None;
                entry.skipped = true;
            }
            return Ok(None);
        }
        // Cross-IP PP single-flight: serialize concurrent PP stages arriving for
        // the exact same logical pages so the leader runs reclaim + prepare_incoming
        // + register_staged_reservation once and followers share it without TOCTOU.
        let _reservation_leader = match shared
            .store
            .acquire_staged_reservation_slot(logical_pages)
            .await
        {
            crate::global_param::replicas::StagedReservationSlot::Existing(reg_id, existing) => {
                let mut streams = self.staged_streams.lock();
                if let Some(entry) = streams.get_mut(&stream_id) {
                    entry.reservation = Some(existing.clone());
                    entry.registry_id = Some(reg_id);
                    entry.last_updated = Instant::now();
                }
                return Ok(Some(existing));
            }
            crate::global_param::replicas::StagedReservationSlot::Leader(guard) => guard,
        };
        let mut rows: Vec<(PageIdentity, ReplicaKey, usize)> = Vec::new();
        let mut seen = HashSet::new();
        for logical in logical_pages {
            let mut group_targets: Vec<(PageIdentity, ReplicaKey, usize)> = Vec::new();
            let logical_idx = logical_indices.get(logical).copied();
            for binding in &self.bindings {
                if binding.parameter.as_str() == logical.0.as_ref()
                    && binding.revision.as_str() == logical.1.as_ref()
                    && binding.schema.as_str() == logical.2.as_ref()
                    && binding.owns_logical_index(logical_idx)
                {
                    let target = if force_fallback {
                        binding.fallback.clone().unwrap_or_else(|| binding.target.clone())
                    } else {
                        binding.target.clone()
                    };
                    let page = PageIdentity {
                        parameter: logical.0.clone(),
                        revision: logical.1.clone(),
                        schema: logical.2.clone(),
                        component: Arc::from(binding.component.as_str()),
                        page_id: logical.3,
                    };
                    if seen.insert((page.clone(), target.clone())) {
                        group_targets.push((page, target, binding.bytes));
                    }
                }
            }
            if group_targets.is_empty() {
                continue;
            }
            let probe: Vec<(PageIdentity, ReplicaKey)> = group_targets.iter().map(|(p, k, _)| (p.clone(), k.clone())).collect();
            let local = shared.store.acquire_available_batch(&probe)?;
            // Skip any logical page that already has ANY locally-available
            // replica on the target pool: passing a partially-populated aligned
            // logical page into `prepare_incoming` would promote already-Ready
            // components into leases while allocating only the remaining ones,
            // violating aligned-slot coverage invariants. Post-publish or
            // foreground demand handles partially-cached logical pages safely.
            if local.iter().any(|l| l.is_some()) {
                continue;
            }
            rows.extend(group_targets);
        }
        if rows.is_empty() {
            return Ok(None);
        }
        // Never allow speculative background staged pre-allocation to steal
        // hot GPU slots from foreground Prefix/Allocation waiters currently
        // experiencing capacity pressure on the same target pools.
        let mut counts: HashMap<crate::memory::Location, (ReplicaKey, usize)> = HashMap::new();
        for (_, key, _) in &rows {
            counts
                .entry(key.location.clone())
                .and_modify(|(_, count)| *count += 1)
                .or_insert_with(|| (key.clone(), 1));
        }
        if !force_fallback {
            let target_locs: HashSet<crate::memory::Location> = counts.keys().cloned().collect();
            if shared.has_foreground_capacity_pressure(&target_locs) {
                return Ok(None);
            }
            // Keep a single speculative staged reservation from monopolizing a
            // tiny hot pool (e.g. <= 8 slots): never let one request
            // claim more than half the pool capacity. When idle CPU/SSD-backed
            // warm-cache pages occupy the pool (`available < needed`), let
            // `prepare_incoming` below trigger safe `backed_only` reclamation
            // rather than disabling forward layer-wise preload on steady-state
            // pools.
            let exceeds_tight_hot_budget = counts.iter().any(|(loc, (_, needed))| {
                shared.store.pool_usage(loc).is_ok_and(|u| {
                    matches!(loc.storage, crate::memory::StorageMedium::Device { .. })
                        && u.capacity > 0
                        && u.capacity <= 8
                        && (*needed * 2 > u.capacity)
                })
            });
            if exceeds_tight_hot_budget {
                return Ok(None);
            }
        }
        let incoming = match shared.store.prepare_incoming(&rows) {
            Ok(incoming) => incoming,
            Err(DataFlowError::Capacity(_)) => {
                // Reclaim only already-backed (CPU/SSD mirrored) idle pages on
                // the target pool when no foreground capacity pressure exists,
                // so forward layer-wise staged preload stays active under steady-state
                // warm-cache saturation without ever dropping unbacked last copies.
                let target_locs: HashSet<crate::memory::Location> = counts.keys().cloned().collect();
                if !force_fallback && shared.has_foreground_capacity_pressure(&target_locs) {
                    return Ok(None);
                }
                let reclaim_targets: Vec<(ReplicaKey, usize, usize)> = counts
                    .into_values()
                    .filter(|(key, needed)| {
                        shared.store.pool_usage(&key.location).is_ok_and(|u| u.available < *needed)
                    })
                    .map(|(key, needed)| (key, needed, needed))
                    .collect();
                if !reclaim_targets.is_empty() {
                    let _ = worker::reclaim_capacity(shared, &reclaim_targets, logical_pages, true).await;
                }
                shared.store.prepare_incoming(&rows)?
            }
            Err(err) => return Err(err),
        };
        let reservation = Arc::new(Mutex::new(crate::global_param::replicas::StagedIncomingReservation::new(incoming)));
        let reg_id = shared.store.register_staged_reservation(reservation.clone());
        let mut streams = self.staged_streams.lock();
        if let Some(entry) = streams.get_mut(&stream_id) {
            entry.reservation = Some(reservation.clone());
            entry.registry_id = Some(reg_id);
            entry.last_updated = Instant::now();
        }
        Ok(Some(reservation))
    }
    fn adopt_matching_staged_reservation(
        &self,
        shared: &Shared,
        logical_pages: &HashSet<crate::global_param::replicas::LogicalPageKey>,
    ) -> Option<Arc<Mutex<crate::global_param::replicas::StagedIncomingReservation>>> {
        // Exact-match fast path on this connection's staged stream; if the
        // incoming post-publish batch covers a superset (e.g. trailing seam
        // page) or came from another connection, leave the reservation in
        // `store.staged_reservations` so `MaterializationTargets::prepare`
        // performs unified subset/slice adoption with automatic capacity rollback.
        let mut streams = self.staged_streams.lock();
        let matched_id = streams.iter().find_map(|(&sid, buf)| {
            let res = buf.reservation.as_ref()?;
            let guard = res.lock();
            (guard.is_safe()
                && guard.in_flight_waves() == 0
                && !guard.takeover_requested()
                && !buf.logical_pages.is_empty()
                && buf.logical_pages == *logical_pages)
            .then_some(sid)
        });
        if let Some(matched_id) = matched_id {
            let buf = streams.remove(&matched_id)?;
            if let Some(reg_id) = buf.registry_id {
                if !shared.store.has_live_staged_reservation(reg_id) {
                    return None;
                }
                shared.store.remove_staged_reservation(reg_id);
            }
            return buf.reservation;
        }
        drop(streams);
        // Cross-connection handover: assigned post-publish `Notice::Batch` arrives
        // on a fresh Batch receiver connection while pre-publish staged waves ran
        // on the stream connection. Adopt the matching store-registered reservation
        // directly if idle so already-written layers are reused instead of re-copied.
        if let Some((reg_id, res)) = shared.store.find_staged_reservation_for_pages(logical_pages) {
            let can_adopt = {
                let guard = res.lock();
                guard.is_safe() && guard.in_flight_waves() == 0 && !guard.takeover_requested()
            };
            if can_adopt {
                shared.store.remove_staged_reservation(reg_id);
                return Some(res);
            }
        }
        None
    }
    async fn step(&self,shared:&Shared,id:u64)->Result<()> {
        self.expire_stale_staged_streams(shared, Instant::now());
        {
            let mut guard=self.phase.lock().await;
            if let Some(phase)=guard.as_mut() {
                if let Some(events)=self.events().filter(|events|events.has_sequence()) {
                    // Inspect the real result before EOF/cancel: a control
                    // disconnect cannot turn an Unknown DMA into a safe abort.
                    if !events.advance_sequence().await.map_err(copy_error)? {return Ok(());}
                    self.release_readers(phase).await?;
                    events.retire_materialization()?;phase.pages.clear();
                    if let Some(meta) = &phase.staged {
                        let reg_id = if let Some(buf) = self.staged_streams.lock().get_mut(&meta.stream_id) {
                            buf.last_updated = Instant::now();
                            buf.registry_id
                        } else {
                            None
                        };
                        if let Some(reg_id) = reg_id {
                            shared.store.touch_staged_reservation(reg_id);
                        }
                    }
                    self.admitted_bytes.store(0,Ordering::Release);
                }
            }
        }
        let control_has_more=self.control.poll()?;
        let mut guard=self.phase.lock().await;
        if guard.is_none() {
            if let Some(desired)=self.control.take()? {
                // Pre-register any complete macro-block templates piggybacked on
                // the preload control frame BEFORE `IncomingReplicas::publish`
                // (or fallback discovery), closing the macro-mount + `:gb:`
                // publication loop for reverse, forward, staged, PP, and DCP.
                let had_macro_hints = !desired.macro_blocks.is_empty();
                if shared.store.macro_page_policy().enabled() && had_macro_hints {
                    let macro_dir = shared.store.macro_directory();
                    for hint in &desired.macro_blocks {
                        let ns = crate::global_param::replicas::macro_page::MacroNamespace {
                            parameter: Arc::from(hint.parameter.as_str()),
                            revision: Arc::from(hint.revision.as_str()),
                            schema: Arc::from(hint.schema.as_str()),
                        };
                        if hint.is_complete {
                            macro_dir.register_full_block_template(
                                &ns,
                                hint.macro_page_id,
                                hint.fine_page_ids.clone(),
                                hint.macro_index,
                            );
                        } else {
                            macro_dir.register_incomplete_block_template(
                                &ns,
                                hint.macro_page_id,
                                hint.fine_page_ids.clone(),
                                hint.macro_index,
                                hint.valid_tokens,
                            );
                        }
                    }
                }
                let empty_assignment=desired.pages.is_empty();
                let staged = desired.staged.clone();
                let protected: HashSet<crate::global_param::replicas::LogicalPageKey> =
                    desired.pages.iter().map(PageIdentity::logical_key).collect();
                let mut logical_indices: HashMap<crate::global_param::replicas::LogicalPageKey, u32, ahash::RandomState> = HashMap::default();
                for (p, &idx) in &desired.page_indices {
                    logical_indices.entry(p.logical_key()).or_insert(idx);
                }
                let mut staged_reservation: Option<Arc<Mutex<crate::global_param::replicas::StagedIncomingReservation>>> = None;
                let mut commit_reservation_on_done = false;
                if let Some(meta) = &staged {
                    self.control.set_staged_active(true);
                    meta.validate()?;
                    if meta.abort {
                        if let Some(buf) = self.staged_streams.lock().remove(&meta.stream_id) {
                            if let Some(reg_id) = buf.registry_id {
                                if let Some(res) = buf.reservation {
                                    shared.store.remove_staged_reservation_if_unshared(reg_id, &res);
                                } else {
                                    shared.store.remove_staged_reservation(reg_id);
                                }
                            }
                        }
                        self.control.ready(desired.version)?;
                        self.control.poll()?;
                        *self.retry.lock() = Some(Instant::now());
                        return Ok(());
                    }
                    {
                        let mut streams = self.staged_streams.lock();
                        let entry = streams.entry(meta.stream_id).or_insert_with(|| StagedStreamBuffer {
                            total_stages: meta.total_stages,
                            received_stages: std::collections::BTreeSet::new(),
                            reservation: None,
                            registry_id: None,
                            logical_pages: protected.clone(),
                            commit_seen: false,
                            skipped: false,
                            last_updated: Instant::now(),
                        });
                        if entry.total_stages != meta.total_stages {
                            streams.remove(&meta.stream_id);
                            return Err(DataFlowError::Invalid("staged preload total_stages changed mid-stream".into()));
                        }
                        entry.received_stages.insert(meta.stage_id);
                        entry.commit_seen |= meta.commit;
                        entry.logical_pages.extend(protected.iter().cloned());
                        entry.last_updated = Instant::now();
                    }
                    if let Some(reg_id) = self.staged_streams.lock().get(&meta.stream_id).and_then(|b| b.registry_id) {
                        shared.store.touch_staged_reservation(reg_id);
                    }
                    staged_reservation = match self.ensure_staged_reservation(shared, meta.stream_id, &protected, &logical_indices, false).await {
                        Ok(res) => res,
                        Err(
                            DataFlowError::Capacity(_)
                            | DataFlowError::DeviceCapacity(_)
                            | DataFlowError::Busy(_),
                        ) => {
                            // Backpressure fallback: drop speculative partial staged stream
                            // cleanly so foreground work is never starved; full post-publish
                            // preload or on-demand pull will deliver all pages.
                            if meta.commit {
                                self.staged_streams.lock().remove(&meta.stream_id);
                            } else if let Some(entry) = self.staged_streams.lock().get_mut(&meta.stream_id) {
                                entry.reservation = None;
                                entry.registry_id = None;
                                entry.skipped = true;
                                entry.last_updated = Instant::now();
                            }
                            self.control.ready(desired.version)?;
                            self.control.poll()?;
                            *self.retry.lock() = Some(Instant::now());
                            return Ok(());
                        }
                        Err(error) => return Err(error),
                    };
                    // A staged wave must NEVER fall through into unreserved
                    // `prepare_speculative` (which would submit a partial layer
                    // subset to `prepare_incoming` and fail aligned-slot
                    // coverage checks). When `ensure_staged_reservation` yields
                    // `None` (foreground capacity pressure, already-local page,
                    // or an empty commit tail after reservation cleanup), ack
                    // cleanly and let full post-publish or demand pull finish.
                    if staged_reservation.is_none() {
                        if meta.commit {
                            self.staged_streams.lock().remove(&meta.stream_id);
                        } else if let Some(entry) = self.staged_streams.lock().get_mut(&meta.stream_id) {
                            entry.skipped = true;
                            entry.last_updated = Instant::now();
                        }
                        self.control.ready(desired.version)?;
                        self.control.poll()?;
                        *self.retry.lock() = Some(Instant::now());
                        return Ok(());
                    }
                    commit_reservation_on_done = meta.commit
                        || self.staged_streams.lock().get(&meta.stream_id).is_some_and(|s| s.commit_seen);
                    if let Some(res) = &staged_reservation {
                        let mut g = res.lock();
                        g.merge_hint_sources(&desired.sources);
                        g.merge_page_valid_tokens(&meta.page_valid_tokens);
                    }
                } else if let Some(adopted) = self.adopt_matching_staged_reservation(shared, &protected) {
                    let covers_all_logical = {
                        let guard = adopted.lock();
                        desired.pages.iter().all(|p| {
                            let logical_idx = desired.page_indices.get(p).copied();
                            self.bindings.iter()
                                .filter(|b| b.matches(p) && b.owns_logical_index(logical_idx))
                                .all(|b| guard.contains_target(p, &b.target))
                        })
                    };
                    adopted.lock().merge_hint_sources(&desired.sources);
                    if covers_all_logical {
                        staged_reservation = Some(adopted);
                        commit_reservation_on_done = true;
                        self.control.set_staged_active(true);
                    } else {
                        shared.store.restore_staged_reservation(adopted);
                    }
                }
                let mut metadata_bytes=self.binding_bytes+desired.sources.iter().map(|(page,rows)|
                    super::preload_protocol::page_bytes(page)+rows.iter().map(super::preload_protocol::replica_bytes).sum::<usize>()+128).sum::<usize>();
                if metadata_bytes>self.max_metadata_bytes {return Err(DataFlowError::Capacity("preload source metadata budget".into()));}
                let has_striped_bindings = self.bindings.iter().any(|b| b.page_stripe.is_some_and(|s| !s.is_full()));
                let targets=project_targets_indexed(desired.pages,&desired.page_indices,&self.bindings,&mut metadata_bytes,self.max_metadata_bytes)?;
                let macro_mount_targets: Vec<(PageIdentity, ReplicaKey)> = if had_macro_hints
                    && shared.store.macro_page_policy().enabled()
                    && staged.as_ref().is_none_or(|m| m.commit)
                {
                    if !targets.is_empty() {
                        targets.clone()
                    } else {
                        // Staged `commit=true` frame carries no pages of its own:
                        // collect boundary probes from `desired.macro_blocks` against
                        // receiver bindings so already-local fine pages mount cleanly.
                        let mut probes = Vec::new();
                        for hint in &desired.macro_blocks {
                            for binding in &self.bindings {
                                if binding.parameter == hint.parameter
                                    && binding.revision == hint.revision
                                    && binding.schema == hint.schema
                                {
                                    probes.push((
                                        PageIdentity {
                                            parameter: Arc::from(binding.parameter.as_str()),
                                            revision: Arc::from(binding.revision.as_str()),
                                            schema: Arc::from(binding.schema.as_str()),
                                            component: Arc::from(binding.component.as_str()),
                                            page_id: hint.macro_page_id,
                                        },
                                        binding.target.clone(),
                                    ));
                                }
                            }
                        }
                        probes
                    }
                } else {
                    Vec::new()
                };
                if self.required {
                    if targets.is_empty() && !empty_assignment && !has_striped_bindings {return Err(DataFlowError::Invalid("assigned preload batch has no target pages".into()));}
                    // A fully empty allocation still has real logical members.
                    // Collection has joined every explicit empty command; the
                    // ordinary zero-copy completion path acknowledges them.
                    // Bindings describe supported placements, not an allocated
                    // fragment manifest. Independent components may use different
                    // content IDs or be absent from this request. Validate each
                    // announced page's source/layout coverage below; exact expected
                    // pages must come from the allocation, never from registration.
                }
                let mut remote_blocks=std::collections::BTreeMap::<String,usize>::new();
                for group in targets.chunk_by(|(a,_),(b,_)|same_logical_page(a,b)) {
                    let local=shared.store.acquire_available_batch(group)?;
                    let mut remote=false;
                    for ((page,target),lease) in group.iter().zip(local) {
                        if lease.is_some() {continue;}
                        let held=shared.store.acquire_ready_candidates(page)?;
                        let rows=held.iter().map(|(_,row,_)|row.clone()).collect::<Vec<_>>();
                        let bytes=self.bindings.iter().find(|b|b.parameter.as_str()==page.parameter.as_ref() && b.revision.as_str()==page.revision.as_ref()
                            && b.schema.as_str()==page.schema.as_ref() && b.component.as_str()==page.component.as_ref() && b.target==*target).unwrap().bytes;
                        if shared.store.select_reshard_sources(page,target,&rows)?.is_none()
                            && !rows.iter().any(|row|row.layout==target.layout && row.bytes.parse::<usize>().ok()==Some(bytes)) {remote=true;break;}
                    }
                    if remote {*remote_blocks.entry(group[0].0.parameter.to_string()).or_default()+=1;}
                }
                *guard=Some(Phase {protected,force_fallback:false,sources:desired.sources,remote_blocks,version:desired.version,staged,staged_reservation,commit_reservation_on_done,macro_mount_targets,targets:targets.into(),pages:vec![],readers:vec![],metadata_bytes,prepared:None});
                self.phase_started_ns.store(crate::util::monotonic_ns().max(1),Ordering::Release);
            } else {
                let poll_delay = if self.has_active_staged_streams() {
                    Duration::from_millis(2)
                } else {
                    crate::global_param::limits::FAST_POLL_INTERVAL
                };
                *self.retry.lock()=Some(if control_has_more {Instant::now()} else {Instant::now()+poll_delay});
                return Ok(());
            }
        }
        let phase=guard.as_mut().unwrap();
        if !phase.pages.is_empty() {
            if phase.prepared.is_none() {
                let prepared = if let Some(reservation) = &phase.staged_reservation {
                    self.materializer.clone().prepare_deferred(self.scope.clone(), phase.pages.clone(), reservation.clone())?
                } else {
                    // Preload replicas are not request-protected on the receiver until
                    // foreground Decode runs `kv_prepare_lease_async`; keep source
                    // handoff protection intact during preload (both assigned and
                    // background) so concurrent receiver GPU eviction cannot leave a
                    // request with neither receiver nor source copy.
                    self.materializer.clone().prepare_speculative(self.scope.clone(), phase.pages.clone())?
                };
                let bytes=prepared.initial_bytes();self.admitted_bytes.store(bytes,Ordering::Release);phase.prepared=Some(prepared);
                if shared.state.lock().jobs[&id].reserved_bytes()!=bytes {return Ok(());}
            }
            let prepared=phase.prepared.as_mut().unwrap();
            if !prepared.ready_or_watch(self.scope.clone(),&self.events,Some(self.control.clone())).await? {*self.retry.lock()=None;return Ok(());}
            if shared.state.lock().jobs[&id].reserved_bytes()!=prepared.bytes() {
                self.admitted_bytes.store(prepared.bytes(),Ordering::Release);return Ok(());
            }
            // Keep byte demand on admission failure so the original capacity
            // ticket can park this job; only successful IO takes the charge.
            let prepared=phase.prepared.take().unwrap();
            let (io,charge)=match prepared.start_admitted_io(shared,id).await {
                Ok(io)=>{self.admitted_bytes.store(0,Ordering::Release);io},
                Err(error @ (DataFlowError::Capacity(_)|DataFlowError::DeviceCapacity(_)))=>{
                    // Do not `retry_cold` when writing into a pre-allocated
                    // whole-slot staged reservation (its slots are pinned to the
                    // primary pool). On transient Host staging / device capacity
                    // saturation during a speculative staged wave, preserve all
                    // already-written layers in the reservation and ack cleanly
                    // instead of tearing down the persistent stream receiver.
                    if phase.staged_reservation.is_none()
                        && (self.retry_cold(phase).await? || self.retry_reclaim(shared,phase).await?)
                    {
                        return Ok(());
                    }
                    if phase.staged.is_some() {
                        phase.pages.clear();
                        phase.targets.clear();
                        self.admitted_bytes.store(0,Ordering::Release);
                        self.control.ready(phase.version)?;
                        self.control.poll()?;
                        *guard = None;
                        self.phase_started_ns.store(0,Ordering::Release);
                        *self.retry.lock() = Some(Instant::now());
                        return Ok(());
                    }
                    return Err(error);
                },
                Err(error)=>return Err(copy_error(error)),
            };
            let io=SequenceFence::with_admission(Box::new(WatchedIo {control:self.control.clone(),inner:io}),charge);
            // One fence for the original background job. Only its physical
            // wave changes; scheduler observers always borrow the same owner.
            let mut next=Some(io);
            let events=self.events.get_or_init(||native_fence::NativeFence::sequence(self.scope.clone(),next.take().unwrap()));
            if let Some(io)=next {events.reset_sequence(io)?;}
            *self.retry.lock()=None;return Ok(());
        }
        let mut rows=Vec::new();
        while let Some((first,_))=phase.targets.front() {
            let width=phase.targets.iter().take_while(|(page,_)|same_logical_page(first,page)).count();
            // Never split a logical page across target placement decisions,
            // even when that page alone exceeds the usual scheduling window.
            if !rows.is_empty() && rows.len()+width>crate::global_param::limits::REMOTE_SOURCE_MAX_PAGES {break;}
            let group=phase.targets.drain(..width).collect::<Vec<_>>();
            let mut selected=Vec::new();
            let mut counts=HashMap::new();
            let local=shared.store.acquire_available_batch(&group)?;
            for ((_,key),lease) in group.iter().zip(&local) {
                if lease.is_none() {*counts.entry(&key.location).or_insert(0usize)+=1;}
            }
            // When writing into a pre-allocated whole-slot staged reservation,
            // target slots are already reserved inside `phase.staged_reservation`.
            // Never switch target to a cold fallback pool (which is NOT in the
            // reservation and would cause `contains_target` to drop every layer!).
            let fallback = if phase.staged_reservation.is_some() {
                false
            } else {
                counts.iter().try_fold(phase.force_fallback,|full,(location,count)|->Result<bool> {
                    let prior=rows.iter().filter(|(_,key):&&(PageIdentity,ReplicaKey)|&key.location==*location).count();
                    Ok(full || shared.store.pool_usage(location)?.available<prior+count)
                })?
            };
            for ((page,target),lease) in group.into_iter().zip(local) {
                if lease.is_some() {continue;}
                let binding=self.bindings.iter().find(|b|b.matches(&page) && b.target==target);
                let target=if fallback {binding.and_then(|b|b.fallback.clone()).unwrap_or(target)} else {target};
                if let Some(reservation) = &phase.staged_reservation {
                    let res = reservation.lock();
                    if res.takeover_requested() {
                        // Foreground Decode has requested takeover of this whole-slot
                        // reservation; stop scheduling further background waves so
                        // Decode adopts immediately with zero contention.
                        continue;
                    }
                    if res.is_written(&page, &target) {
                        continue;
                    }
                    if !res.contains_target(&page, &target) {
                        continue;
                    }
                }
                if !selected.contains(&(page.clone(),target.clone())) {selected.push((page,target));}
            }
            rows.extend(selected);
        }
        if rows.is_empty() {
            if phase.commit_reservation_on_done {
                if let Some(meta) = &phase.staged {
                    // Atomic commit across multi-rank TP/CP/PP streams: only
                    // remove and publish the shared reservation once EVERY
                    // aligned component/shard is written. If a sibling rank or
                    // PP stage is still in flight, keep `staged_streams` alive
                    // so the final finishing rank's `commit=True` (or full
                    // post-publish / foreground Decode takeover) commits cleanly.
                    let ready_stream = {
                        let mut streams = self.staged_streams.lock();
                        let (all_done, taken_over) = streams
                            .get(&meta.stream_id)
                            .and_then(|s| s.reservation.as_ref())
                            .map(|r| {
                                let g = r.lock();
                                (g.all_written(), g.takeover_requested())
                            })
                            .unwrap_or((false, false));
                        if all_done {
                            streams.remove(&meta.stream_id)
                        } else if taken_over {
                            // Foreground Decode requested takeover: detach from
                            // this stream cleanly without extending TTL.
                            streams.remove(&meta.stream_id);
                            None
                        } else {
                            if let Some(buf) = streams.get_mut(&meta.stream_id) {
                                buf.last_updated = Instant::now();
                                if let Some(reg_id) = buf.registry_id {
                                    shared.store.touch_staged_reservation(reg_id);
                                }
                            }
                            None
                        }
                    };
                    if let Some(stream) = ready_stream {
                        if let Some(reservation) = stream.reservation {
                            let incoming = if let Some(reg_id) = stream.registry_id {
                                shared.store.take_completed_staged_reservation(reg_id, &reservation)
                            } else {
                                let mut guard = reservation.lock();
                                if guard.is_safe() && guard.in_flight_waves() == 0 && guard.all_written() {
                                    guard.take_incoming()
                                } else {
                                    None
                                }
                            };
                            if let Some(mut incoming) = incoming {
                                incoming.publish().await?;
                                if crate::util::ttft_diagnostics_enabled() {
                                    eprintln!(
                                        "[ttft.v2.preload.staged_commit] stream_id={} stages={}/{}",
                                        meta.stream_id,
                                        stream.received_stages.len(),
                                        stream.total_stages
                                    );
                                }
                            }
                        }
                    }
                } else if let Some(reservation) = phase.staged_reservation.take() {
                    let all_written = reservation.lock().all_written();
                    let incoming = reservation.lock().take_incoming();
                    if let Some(mut incoming) = incoming {
                        if all_written {
                            incoming.publish().await?;
                            if crate::util::ttft_diagnostics_enabled() {
                                eprintln!("[ttft.v2.preload.staged_adopt] published_via_full_fallback=true");
                            }
                        }
                    }
                }
            }
            if !phase.macro_mount_targets.is_empty() && shared.store.macro_page_policy().enabled() {
                shared
                    .store
                    .try_mirror_mount_and_publish_for_pages(&phase.macro_mount_targets)
                    .await;
                phase.macro_mount_targets.clear();
            }
            self.control.ready(phase.version)?;self.control.poll()?;
            *guard=None;self.phase_started_ns.store(0,Ordering::Release);*self.retry.lock()=Some(Instant::now());return Ok(());
        }
        let mut local=Vec::new();
        for group in rows.chunks(crate::global_param::limits::DEFAULT_WIRE_BATCH_ROWS) {local.extend(shared.store.acquire_available_batch(group)?);}
        let missing:Vec<_>=rows.into_iter().zip(local).filter_map(|(row,lease)|lease.is_none().then_some(row)).collect();
        // Yield speculative device preload (including local CPU/SSD -> GPU
        // upload) while active foreground work is running in the scheduler so
        // background preload does not contend with foreground GPU DMA/slots.
        // Never yield active forward layer-wise staged preload streams: they
        // hold whole-slot incoming reservations for an in-flight PD request and
        // must finish promptly so Decode hits or takes over with zero stall.
        if !self.required
            && phase.staged.is_none()
            && phase.staged_reservation.is_none()
            && !missing.is_empty()
            && missing.iter().any(|(_,target)|matches!(target.location.storage,crate::memory::StorageMedium::Device {..}))
            && self.active_phase_elapsed().is_none_or(|elapsed|elapsed<Duration::from_secs(2))
            && foreground_active_for_preload(shared,id)
        {
            for item in missing.into_iter().rev() {phase.targets.push_front(item);}
            *self.retry.lock()=Some(Instant::now()+crate::global_param::limits::FAST_POLL_INTERVAL);
            return Ok(());
        }
        let mut resolved_local_leases:Vec<crate::global_param::replicas::ReplicaLease>=Vec::new();
        let mut wave_metadata_bytes=0usize;
        let mut deferred_targets:Vec<(PageIdentity,ReplicaKey)>=Vec::new();
        let mut budget_reached=false;
        for group in missing.chunks(crate::global_param::limits::DEFAULT_WIRE_BATCH_ROWS) {
            if budget_reached {
                deferred_targets.extend(group.iter().cloned());
                continue;
            }
            // Check local tiers (Device -> Host -> File/SSD, never external_kv/3FS)
            // first so pages already resident on local CPU/SSD upload locally
            // instead of fetching over the network, while preserving explicit
            // generation/assigned validation when wire source hints are given.
            let mut resolved_local:Vec<Option<Vec<crate::global_param::metadata::redis::PublishedReplica>>>=vec![None;group.len()];
            let mut local_candidates:Vec<Vec<crate::global_param::metadata::redis::PublishedReplica>>=vec![Vec::new();group.len()];
            let mut remote_indices=Vec::new();
            for (idx,(page,target)) in group.iter().enumerate() {
                let target_bytes=shared.store.pool_usage(&target.location)?.page_bytes;
                let wire_hints=phase.sources.get(page).map(Vec::as_slice).unwrap_or(&[]);
                // Only short-circuit with local tiers when the wire command is
                // not asserting a specific local-endpoint generation (which must
                // still be validated verbatim) and not an assigned batch.
                let local_hint_pinned=wire_hints.iter().any(|hint|hint.provider==target.location.endpoint);
                if !self.required && !local_hint_pinned {
                    let held=shared.store.acquire_ready_candidates(page)?;
                    if !held.is_empty() {
                        let mut rows=Vec::with_capacity(held.len());
                        let mut leases=Vec::with_capacity(held.len());
                        for (_,row,lease) in held {rows.push(row);leases.push(lease);}
                        if let Some(selected)=select_preload_sources(&shared.store,page,target,target_bytes,&rows)? {
                            for (row,lease) in rows.into_iter().zip(leases) {
                                if selected.contains(&row) {resolved_local_leases.push(lease);}
                            }
                            resolved_local[idx]=Some(selected);
                            continue;
                        }
                        local_candidates[idx]=rows;
                        resolved_local_leases.extend(leases);
                    }
                }
                remote_indices.push(idx);
            }
            let mut remote_rows:HashMap<usize,Vec<crate::global_param::metadata::redis::PublishedReplica>,ahash::RandomState>=HashMap::default();
            if !remote_indices.is_empty() {
                let pages:Vec<_>=remote_indices.iter().map(|&idx|group[idx].0.clone()).collect();
                // Assigned membership is the publication owner's immutable source
                // projection. Session routing is for unassigned discovery, not a
                // second roster which can replace or invalidate those exact proofs.
                // Keep current descriptor/withdrawal checks and the exact assigned
                // intersection below; session still fences target demand takeover.
                let discovery_session=if self.required {None} else {self.session.as_deref()};
                let wire_hint_rows: Vec<Vec<crate::global_param::metadata::redis::PublishedReplica>> = pages.iter().map(|page| {
                    if let Some(res) = &phase.staged_reservation {
                        let merged = res.lock().merged_hints_for(page);
                        if !merged.is_empty() { return merged; }
                    }
                    phase.sources.get(page).cloned().unwrap_or_default()
                }).collect();
                let mut rows=match self.metadata.resolve_ready_sources(discovery_session,&pages,wire_hint_rows.clone()).await {
                    Ok(rows)=>rows,
                    Err(error) if !self.required && remote_indices.iter().all(|&idx|self.metadata.optional_match_failure(&group[idx].0.parameter,&error))=>vec![Vec::new();remote_indices.len()],
                    Err(error)=>return Err(error),
                };
                // Pre-publish forward staged waves intentionally omit Ready
                // directory publication until terminal commit. Retain explicit
                // staged source hints in both local and Redis modes without
                // relaxing authoritative resolution for ordinary published pages.
                if phase.staged.is_some() {
                    for (resolved, hints) in rows.iter_mut().zip(wire_hint_rows) {
                        for hint in hints {
                            if !resolved.contains(&hint) { resolved.push(hint); }
                        }
                    }
                }
                let layout_pairs:Vec<_>=remote_indices.iter().zip(&rows).map(|(&idx,s)|(&group[idx].0,s.as_slice())).collect();
                shared.store.ensure_source_layouts(&layout_pairs).await?;
                for (idx,rows) in remote_indices.into_iter().zip(rows) {
                    remote_rows.insert(idx,rows);
                }
            }
            let mut first_pass: Vec<Option<Vec<crate::global_param::metadata::redis::PublishedReplica>>> = vec![None; group.len()];
            let mut fallback_indices: Vec<usize> = Vec::new();
            let mut fallback_base: Vec<Vec<crate::global_param::metadata::redis::PublishedReplica>> = Vec::new();
            let mut assigned_augment_indices: Vec<usize> = Vec::new();
            let mut assigned_augment_base: Vec<Vec<crate::global_param::metadata::redis::PublishedReplica>> = Vec::new();
            for (idx,(page,target)) in group.iter().enumerate() {
                let target_bytes=shared.store.pool_usage(&target.location)?.page_bytes;
                if let Some(local_selected)=resolved_local[idx].take() {
                    first_pass[idx]=Some(local_selected);
                } else {
                    let mut sources=remote_rows.remove(&idx).unwrap_or_default();
                    if self.required {
                        retain_assigned_sources(&mut sources,phase.sources.get(page).map(Vec::as_slice).unwrap_or(&[]))?;
                    } else {
                        let wire_hints=phase.sources.get(page).map(Vec::as_slice).unwrap_or(&[]);
                        if !wire_hints.iter().any(|hint|hint.provider==target.location.endpoint) {
                            reorder_local_first(&target.location.endpoint,&local_candidates[idx],&mut sources);
                        }
                    }
                    if let Some(selected)=select_preload_sources(&shared.store,page,target,target_bytes,&sources)? {
                        first_pass[idx]=Some(selected);
                    } else if !sources.is_empty() && self.required {
                        // Cross-node TP reduction (e.g. 2-node TP=16 Prefill pushing
                        // per-MM batches to a lower-TP Decode rank that spans shards
                        // across both producer nodes): keep the verified assigned shard
                        // and allow complementary shards from peer providers to finish
                        // the exact cover without ever substituting the assigned proof.
                        assigned_augment_indices.push(idx);
                        assigned_augment_base.push(sources);
                    } else if !self.required {
                        fallback_indices.push(idx);
                        fallback_base.push(sources);
                    }
                }
            }
            if !assigned_augment_indices.is_empty() {
                let augment_pages: Vec<PageIdentity> = assigned_augment_indices.iter().map(|&idx| group[idx].0.clone()).collect();
                let discovered = self.metadata.query_current_ready(None, &augment_pages).await?;
                let layout_pairs: Vec<_> = assigned_augment_indices.iter().zip(&discovered).map(|(&idx, rows)| (&group[idx].0, rows.as_slice())).collect();
                shared.store.ensure_source_layouts(&layout_pairs).await?;
                for ((idx, assigned_verified), extra) in assigned_augment_indices.into_iter().zip(assigned_augment_base).zip(discovered) {
                    let (page, target) = &group[idx];
                    let target_bytes = shared.store.pool_usage(&target.location)?.page_bytes;
                    let mut combined = assigned_verified.clone();
                    for row in extra {
                        if !assigned_verified.iter().any(|a| a.provider == row.provider && a.id == row.id)
                            && !combined.contains(&row)
                        {
                            combined.push(row);
                        }
                    }
                    if let Some(selected) = select_preload_sources(&shared.store, page, target, target_bytes, &combined)? {
                        if selected.iter().any(|row| assigned_verified.contains(row)) {
                            first_pass[idx] = Some(selected);
                        }
                    }
                }
            }
            if !fallback_indices.is_empty() {
                let mut discovered: Vec<Vec<crate::global_param::metadata::redis::PublishedReplica>> =
                    vec![Vec::new(); fallback_indices.len()];
                // Under macro-page mode, unhinted fine pages belonging to known
                // macro templates are indexed ONLY by their boundary page in Redis:
                // probe macro boundaries FIRST (avoiding an all-empty fine-page
                // Redis RTT) and fall back to fine-page lookup only for pages
                // without macro hits.
                let mut macro_boundary_queries: Vec<(usize, PageIdentity)> = Vec::new();
                if shared.store.macro_page_policy().enabled() {
                    for (pos, &idx) in fallback_indices.iter().enumerate() {
                        let page = &group[idx].0;
                        if shared.store.effective_macro_pages_for(page) <= 1 {
                            continue;
                        }
                        let ns = crate::global_param::replicas::macro_page::MacroNamespace::from_page(page);
                        for boundary_id in shared.store.macro_directory().template_boundaries_for_fine_page(&ns, page.page_id) {
                            let mut bpage = page.clone();
                            bpage.page_id = boundary_id;
                            macro_boundary_queries.push((pos, bpage));
                        }
                    }
                }
                if !macro_boundary_queries.is_empty() {
                    let bpages: Vec<PageIdentity> = macro_boundary_queries.iter().map(|(_, p)| p.clone()).collect();
                    if let Ok(brows) = self.metadata.query_current_ready(self.session.as_deref(), &bpages).await {
                        for ((pos, _), rows) in macro_boundary_queries.into_iter().zip(brows) {
                            for mut row in rows {
                                row.generation = "0".into();
                                row.slot = "0".into();
                                if !discovered[pos].iter().any(|existing| existing.id == row.id && existing.provider == row.provider) {
                                    discovered[pos].push(row);
                                }
                            }
                        }
                    }
                }
                let fine_positions: Vec<usize> = (0..fallback_indices.len())
                    .filter(|&pos| discovered[pos].is_empty())
                    .collect();
                if !fine_positions.is_empty() {
                    let fine_pages: Vec<PageIdentity> = fine_positions
                        .iter()
                        .map(|&pos| group[fallback_indices[pos]].0.clone())
                        .collect();
                    let fine_rows = match self.metadata.query_current_ready(self.session.as_deref(), &fine_pages).await {
                        Ok(rows) => rows,
                        Err(error) if fine_positions.iter().all(|&pos| self.metadata.optional_match_failure(group[fallback_indices[pos]].0.parameter.as_ref(), &error)) => vec![Vec::new(); fine_positions.len()],
                        Err(error) => return Err(error),
                    };
                    for (pos, rows) in fine_positions.into_iter().zip(fine_rows) {
                        discovered[pos] = rows;
                    }
                }
                let layout_pairs: Vec<_> = fallback_indices.iter().zip(&discovered).map(|(&idx, rows)| (&group[idx].0, rows.as_slice())).collect();
                shared.store.ensure_source_layouts(&layout_pairs).await?;
                for ((idx, mut combined), extra) in fallback_indices.into_iter().zip(fallback_base).zip(discovered) {
                    let (page, target) = &group[idx];
                    let target_bytes = shared.store.pool_usage(&target.location)?.page_bytes;
                    for row in extra { if !combined.contains(&row) { combined.push(row); } }
                    if !phase.sources.get(page).is_some_and(|hints| hints.iter().any(|hint| hint.provider == target.location.endpoint)) {
                        reorder_local_first(&target.location.endpoint, &local_candidates[idx], &mut combined);
                    }
                    first_pass[idx] = select_preload_sources(&shared.store, page, target, target_bytes, &combined)?;
                }
            }
            for (idx,(page,target)) in group.iter().enumerate() {
                let sources = {
                    let Some(sources)=first_pass[idx].take() else {
                        if !self.required && (phase.staged.is_some() || !self.metadata.match_policy(page.parameter.as_ref()).require_complete) {continue;}
                        return Err(DataFlowError::NotFound("required preload source coverage no longer Ready".into()));
                    };
                    let policy=self.metadata.match_policy(page.parameter.as_ref());
                    if !self.required && !policy.require_complete
                        && sources.iter().any(|row|row.provider!=target.location.endpoint)
                        && phase.remote_blocks.get(page.parameter.as_ref()).copied().unwrap_or(0)<=policy.remote_min_blocks {continue;}
                    sources
                };
                let bytes=sources.iter().map(|row|row.retained_bytes()+super::preload_protocol::page_bytes(page)).sum::<usize>();
                // Redis lease, materializer source map, native wave and query
                // handoff each retain descriptors until the same real fence.
                let wave_bytes=wave_metadata_bytes.saturating_add(bytes.saturating_mul(16));
                if phase.metadata_bytes.checked_add(wave_bytes).is_none_or(|n|n>self.max_metadata_bytes) {
                    let mut rollback = Vec::new();
                    while phase.pages.last().is_some_and(|prev| same_logical_page(&prev.page, page)) {
                        let removed = phase.pages.pop().unwrap();
                        rollback.push((removed.page, removed.target));
                    }
                    if phase.pages.is_empty() {
                        return Err(DataFlowError::Exhausted("preload exact reader metadata budget".into()));
                    }
                    rollback.reverse();
                    budget_reached=true;
                    deferred_targets.extend(rollback);
                    deferred_targets.extend(group[idx..].iter().cloned());
                    break;
                }
                wave_metadata_bytes=wave_bytes;
                let valid_tokens_bound = phase
                    .staged
                    .as_ref()
                    .and_then(|meta| meta.valid_tokens_for_page(page.page_id))
                    .or_else(|| {
                        phase
                            .staged_reservation
                            .as_ref()
                            .and_then(|res| res.lock().valid_tokens_for_page(page.page_id))
                    });
                let valid_bytes = valid_tokens_bound
                    .and_then(|(page_size, valid_tokens)| {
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
                    });
                phase.pages.push(SequencePageTarget {page:page.clone(),sources,target:target.clone(),valid_bytes});
            }
        }
        if !deferred_targets.is_empty() {
            for item in deferred_targets.into_iter().rev() {phase.targets.push_front(item);}
        }
        if phase.pages.is_empty() {*self.retry.lock()=Some(Instant::now());return Ok(());}
        // Speculative IO must not pin source descriptors while its destination
        // has no room. Demand allocations may need to retire those sources.
        // Even for assigned (`self.required`) preload receivers, preloaded pages
        // are not request-protected on the receiver until foreground Decode runs
        // `kv_prepare_lease_async`; keep source handoff protection intact via
        // `prepare_speculative` so single-wave (e.g. 1-page partial tail) preload
        // never strips Prefill's pin before foreground Decode consumes.
        phase.prepared = Some(if let Some(reservation) = &phase.staged_reservation {
            self.materializer.clone().prepare_deferred(self.scope.clone(), phase.pages.clone(), reservation.clone())?
        } else {
            self.materializer.clone().prepare_speculative(self.scope.clone(), phase.pages.clone())?
        });
        drop(resolved_local_leases);
        // When writing into an already-allocated whole-slot staged reservation,
        // destination slots are pre-owned inside `reservation` — do NOT demand
        // a second set of free slots or fail with false `Capacity` exhaustion!
        if phase.staged_reservation.is_none() {
            let mut needed=HashMap::new();
            for page in &phase.pages {
                if shared.store.shared_copy(&page.page,&page.target).is_none() {*needed.entry(page.target.location.clone()).or_insert(0usize)+=1;}
            }
            let mut insufficient=false;
            for (location,count) in &needed {
                if shared.store.pool_usage(location)?.available<*count {insufficient=true;break;}
            }
            if insufficient {
                if self.retry_cold(phase).await? {return Ok(());}
                let targets=phase.pages.iter().map(|page|page.target.clone()).collect::<Vec<_>>();
                for _ in 0..3 {
                    self.scope.check()?;
                    if worker::reclaim_preload_capacity(shared,&targets,&phase.protected).await? {
                        insufficient=false;
                        for (location,count) in &needed {
                            if shared.store.pool_usage(location)?.available<*count {insufficient=true;break;}
                        }
                        if !insufficient {break;}
                    }
                }
                if insufficient {
                    return Err(DataFlowError::Capacity("preload destination has insufficient free pages".into()));
                }
            }
        }
        let bytes=phase.prepared.as_ref().unwrap().bytes();
        if bytes>shared.limits.max_active_bytes {return Err(DataFlowError::Exhausted("preload physical wave exceeds active byte budget".into()));}
        self.admitted_bytes.store(phase.prepared.as_ref().unwrap().initial_bytes(),Ordering::Release);*self.retry.lock()=Some(Instant::now());Ok(())
    }
    async fn cleanup(&self, shared: &Shared, failed: bool)->Result<()> {
        self.control.cancel();
        self.phase_started_ns.store(0,Ordering::Release);
        // The same retirement gate as foreground loads owns physical safety.
        // Never release source subscriptions while a wave is pending/unknown.
        if let Some(events)=self.events() {events.retire_materialization()?;}
        let mut publish_err: Option<DataFlowError> = None;
        let mut phase_guard = self.phase.lock().await;
        if let Some(phase) = phase_guard.as_mut() {
            if let Some(res) = phase.staged_reservation.take() {
                if phase.staged.is_none() {
                    let (completed_incoming, preserve) = if !failed {
                        let mut guard = res.lock();
                        let safe_idle = guard.is_safe() && guard.in_flight_waves() == 0;
                        if safe_idle && phase.commit_reservation_on_done && guard.all_written() {
                            (guard.take_incoming(), false)
                        } else {
                            (None, safe_idle && guard.written_count() > 0)
                        }
                    } else {
                        (None, false)
                    };
                    if let Some(mut incoming) = completed_incoming {
                        match incoming.publish().await {
                            Ok(()) => {
                                if crate::util::ttft_diagnostics_enabled() {
                                    eprintln!("[ttft.v2.preload.staged_adopt] published_on_cleanup=true");
                                }
                                if !phase.macro_mount_targets.is_empty() && shared.store.macro_page_policy().enabled() {
                                    shared
                                        .store
                                        .try_mirror_mount_and_publish_for_pages(&phase.macro_mount_targets)
                                        .await;
                                    phase.macro_mount_targets.clear();
                                }
                            }
                            Err(err @ DataFlowError::Quarantined(_)) => {
                                publish_err = Some(err);
                            }
                            Err(err) => {
                                if crate::util::ttft_diagnostics_enabled() {
                                    eprintln!("[ttft.v2.preload.staged_adopt] cleanup_publish_err={err}");
                                }
                            }
                        }
                    } else if preserve {
                        shared.store.restore_staged_reservation(res);
                    }
                }
            }
        }
        // Retain any safe partially-written staged reservation in
        // `store.staged_reservations` (bounded by sliding 3s TTL) so an
        // immediately arriving post-publish batch or foreground Decode takeover
        // can adopt already-transferred layers instead of discarding them when
        // the stream receiver closes cleanly on Notice::Batch handover or request
        // end. If a committed stream already finished writing all targets before
        // cancellation and has not been adopted by Decode, publish it directly
        // before releasing readers. On transfer/protocol failure, drop unshared
        // reservations immediately so Decode never adopts a broken transfer path.
        let streams: Vec<StagedStreamBuffer> = {
            let mut map = self.staged_streams.lock();
            std::mem::take(&mut *map).into_values().collect()
        };
        for buf in streams {
            if let Some(res) = buf.reservation {
                if !failed && buf.commit_seen {
                    let completed_incoming = if let Some(reg_id) = buf.registry_id {
                        shared.store.take_completed_staged_reservation(reg_id, &res)
                    } else {
                        let mut guard = res.lock();
                        if guard.is_safe() && guard.in_flight_waves() == 0 && guard.all_written() {
                            guard.take_incoming()
                        } else {
                            None
                        }
                    };
                    if let Some(mut incoming) = completed_incoming {
                        match incoming.publish().await {
                            Ok(()) => {
                                if crate::util::ttft_diagnostics_enabled() {
                                    eprintln!(
                                        "[ttft.v2.preload.staged_commit] published_on_cleanup=true stages={}/{}",
                                        buf.received_stages.len(),
                                        buf.total_stages
                                    );
                                }
                                if let Some(phase) = phase_guard.as_mut() {
                                    if !phase.macro_mount_targets.is_empty() && shared.store.macro_page_policy().enabled() {
                                        shared
                                            .store
                                            .try_mirror_mount_and_publish_for_pages(&phase.macro_mount_targets)
                                            .await;
                                        phase.macro_mount_targets.clear();
                                    }
                                }
                            }
                            Err(err @ DataFlowError::Quarantined(_)) => {
                                if publish_err.is_none() {
                                    publish_err = Some(err);
                                }
                            }
                            Err(err) => {
                                if crate::util::ttft_diagnostics_enabled() {
                                    eprintln!("[ttft.v2.preload.staged_commit] cleanup_publish_err={err}");
                                }
                            }
                        }
                        drop(res);
                        continue;
                    }
                }
                let preserve_for_adoption = !failed && {
                    let guard = res.lock();
                    guard.is_safe() && guard.written_count() > 0
                };
                if let Some(reg_id) = buf.registry_id {
                    if !preserve_for_adoption {
                        shared.store.remove_staged_reservation_if_unshared(reg_id, &res);
                    } else {
                        shared.store.touch_staged_reservation(reg_id);
                    }
                }
                drop(res);
            }
        }
        if let Some(phase) = phase_guard.as_mut() {
            self.release_readers(phase).await?;
        }
        drop(phase_guard);
        self.control.set_staged_active(false);
        if let Some(err) = publish_err {
            return Err(err);
        }
        Ok(())
    }
}
// Cache matching may elect not to preload a page. Once selected for copying,
// however, failure must stop the original intent, never skip a failed page or
// replay a source export through the control-channel backpressure retry path.
fn copy_error(error:DataFlowError)->DataFlowError {
    match error {
        DataFlowError::RemoteBusy(reason)=>DataFlowError::Transfer(format!("preload source rejected copy: {reason}")),
        error=>error,
    }
}
/// Discovery validates liveness, but cannot change an installed generation's
/// physical source set. Replacing a failed shard with another provider or a
/// newer generation would escape the collected commands and their fences.
fn retain_assigned_sources(rows:&mut Vec<crate::global_param::metadata::redis::PublishedReplica>,
    assigned:&[crate::global_param::metadata::redis::PublishedReplica])->Result<()> {
    rows.retain(|row|assigned.contains(row));
    if rows.is_empty() {return Err(DataFlowError::NotFound("assigned preload sources no longer Ready".into()));}
    Ok(())
}

#[cfg(test)]
mod assigned_source_tests {
    use super::*;
    use crate::global_param::metadata::redis::PublishedReplica;
    fn replica()->PublishedReplica {PublishedReplica {
        id:"original".into(),provider:"source".into(),epoch:"1".into(),layout:"whole".into(),
        generation:"1".into(),slot:"0".into(),bytes:"8".into(),state:"ready".into(),
    }}
    #[test]
    fn assigned_preload_cannot_substitute_discovered_source_generation() {
        let original=replica();
        let mut newer=original.clone();newer.generation="2".into();
        let mut other=original.clone();other.provider="other".into();
        let mut restarted=original.clone();restarted.epoch="2".into();
        let mut moved=original.clone();moved.slot="9".into();
        let mut rows=vec![newer.clone(),other.clone(),original.clone(),restarted.clone(),moved.clone()];
        retain_assigned_sources(&mut rows,std::slice::from_ref(&original)).unwrap();
        assert_eq!(rows,vec![original.clone()]);
        for substitute in [newer,other,restarted,moved] {
            let mut rows=vec![substitute];
            assert!(retain_assigned_sources(&mut rows,std::slice::from_ref(&original)).is_err());
            assert!(rows.is_empty());
        }
        assert!(retain_assigned_sources(&mut vec![original],&[]).is_err());
    }
}
fn key_bytes(key:&ReplicaKey)->usize {
    std::mem::size_of::<ReplicaKey>()+key.layout.capacity()+key.location.endpoint.capacity()+key.location.pool.capacity()
        +match &key.location.storage {crate::memory::StorageMedium::File {volume}=>volume.capacity(),_=>0}
}
pub(super) async fn run(shared:&Shared,mut wave:Vec<(u64,Pending)>)->worker::Finished {
    let (id,pending)=wave.pop().unwrap();let WorkPlan::Preload(work)=&pending.plan else {unreachable!()};
    let result=omni_native_runtime::task::catch_unwind(work.step(shared,id)).await
        .unwrap_or_else(|_|Err(DataFlowError::Quarantined("preload phase unwound".into())));
    let (event,outcome)=match result {
        Ok(())=>(Event::CapacityUnavailable,None),
        Err(DataFlowError::RemoteBusy(_))=>{*work.retry.lock()=Some(Instant::now()+crate::global_param::limits::PRELOAD_REMOTE_BUSY_RETRY);(Event::CapacityUnavailable,None)},
        Err(error)=>{
            if crate::util::ttft_diagnostics_enabled() {
                eprintln!("[ttft.v2.preload.receiver_stop] request={} error={error}",work.scope.request());
            }
            let io_started=work.events().is_some_and(|events|events.has_sequence());
            let failed = !matches!(error, DataFlowError::Cancelled | DataFlowError::Stopping);
            let error=if matches!(error,DataFlowError::Quarantined(_)) {
                if !io_started {let _=work.cleanup(shared, true).await;}
                error
            } else {
                work.cleanup(shared, failed).await.err().map(|e|DataFlowError::Quarantined(format!("preload cleanup unconfirmed: {e}"))).unwrap_or(error)
            };
            (if matches!(error,DataFlowError::Quarantined(_)) {Event::CompletionUnknown}else{Event::AbortConfirmed},Some(Outcome::from_error(error)))
        },
    };vec![(id,pending,event,outcome)]
}

#[cfg(test)]
mod target_projection_tests {
    use super::*;
    fn page(component:&str,id:u64)->PageIdentity {PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:component.into(),page_id:id}}
    fn binding(component:&str,pool:&str,bytes:usize)->PreloadBinding {
        PreloadBinding {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:component.into(),bytes,
            target:ReplicaKey {layout:pool.into(),location:crate::memory::Location {endpoint:"local".into(),epoch:1,pool:pool.into(),
                storage:crate::memory::StorageMedium::Host {numa:None,pinned:false}}},fallback:None,page_stripe:None}
    }
    #[test]
    fn flat_projection_preserves_whole_slots_binding_order_and_partial_component_coverage() {
        let bindings=vec![binding("v","v0",16),binding("k","k1",8),binding("k","k0",32)];
        // Wire order is arbitrary. Independent components can have different
        // content IDs; a foreign PP component is omitted from this MM's rows.
        let mut bytes=0;
        let groups=project_targets(vec![page("v",2),page("k",1),page("foreign",1),page("k",2)],&bindings,&mut bytes,usize::MAX).unwrap();
        assert_eq!(groups,vec![(page("k",1),bindings[1].target.clone()),(page("k",1),bindings[2].target.clone()),
            (page("k",2),bindings[1].target.clone()),(page("k",2),bindings[2].target.clone()),(page("v",2),bindings[0].target.clone())]);
        assert_eq!(groups.chunk_by(|(a,_),(b,_)|same_logical_page(a,b)).map(<[_]>::len).collect::<Vec<_>>(),vec![2,3]);
        assert!(bytes>0);
        // Targets remain attached to the original component/layout declaration;
        // projection never zips independently sorted source/target byte arrays.
        for (page,target) in &groups {
            assert_eq!(bindings.iter().filter(|binding|binding.matches(page) && binding.target==*target).count(),1);
        }
    }
    #[test]
    fn projection_keeps_resource_revision_and_schema_separate_and_rejects_invalid_inputs() {
        let base=page("k",1);let first=binding("k","first",8);
        let mut pages=vec![base.clone()];let mut bindings=vec![first.clone()];
        for field in 0..3 {
            let mut page=base.clone();let mut binding=first.clone();
            match field {
                0=>{page.parameter="other".into();binding.parameter="other".into();},
                1=>{page.revision="other".into();binding.revision="other".into();},
                _=>{page.schema="other".into();binding.schema="other".into();},
            }
            pages.push(page);bindings.push(binding);
        }
        let mut bytes=0;
        let groups=project_targets(pages,&bindings,&mut bytes,usize::MAX).unwrap();
        assert_eq!(groups.len(),4);assert_eq!(groups.chunk_by(|(a,_),(b,_)|same_logical_page(a,b)).count(),4);
        let mut bytes=0;
        assert!(matches!(project_targets(vec![base.clone(),base.clone()],&bindings,&mut bytes,usize::MAX),Err(DataFlowError::Invalid(_))));
        let mut outside=base.clone();outside.parameter="unregistered".into();
        assert!(matches!(project_targets(vec![outside],&bindings,&mut bytes,usize::MAX),Err(DataFlowError::Invalid(_))));
        assert!(matches!(project_targets(vec![base],&bindings,&mut bytes,0),Err(DataFlowError::Exhausted(_))));
        assert!(project_targets(vec![],&bindings,&mut 0,0).unwrap().is_empty());
    }
    #[test]
    fn reorder_local_first_prioritizes_local_tiers_ahead_of_remote_hints() {
        use crate::global_param::metadata::redis::PublishedReplica;
        let replica=|id:&str,provider:&str|PublishedReplica {
            id:id.into(),provider:provider.into(),epoch:"1".into(),layout:"whole".into(),
            generation:"1".into(),slot:"0".into(),bytes:"8".into(),state:"ready".into(),
        };
        let remote_a=replica("aaa-remote","10.0.0.2:9000");
        let local_host=replica("zzz-host","10.0.0.1:9000");
        let local_ssd=replica("mmm-ssd","10.0.0.1:9000");
        let mut sources=vec![remote_a.clone(),local_ssd.clone()];
        reorder_local_first("10.0.0.1:9000",&[local_host.clone(),local_ssd.clone()],&mut sources);
        assert_eq!(sources,vec![local_host,local_ssd,remote_a]);
    }
    #[test]
    fn preload_prefers_local_host_or_ssd_upload_over_remote_and_never_touches_external_kv() {
        use std::{io::{BufRead,BufReader,Write},net::{TcpListener,TcpStream}};
        use crate::{
            global_param::{
                local_transport::LocalTransport,
                metadata::redis::{MatchingConfig,MatchPolicy,PublishedReplica},
                replicas::ReplicaStore,
            },
            memory::{ExternalKvConfig,ExternalKvDriver,ExternalKvStore,ExternalKvWritePolicy,FileDurability,Location,StorageMedium},
            service::remote::{RemoteConfig,RemoteMaterializer},
        };
        let dir=tempfile::tempdir().unwrap();
        let transport=Arc::new(LocalTransport::for_endpoint("127.0.0.1:9100",1).unwrap());
        let host_source=ReplicaKey {layout:"whole".into(),location:Location {endpoint:"127.0.0.1:9100".into(),epoch:1,pool:"cpu".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let ssd_source=ReplicaKey {layout:"whole".into(),location:Location {endpoint:"127.0.0.1:9100".into(),epoch:1,pool:"ssd".into(),storage:StorageMedium::File {volume:"ssd".into()}}};
        let target=ReplicaKey {layout:"whole".into(),location:Location {endpoint:"127.0.0.1:9100".into(),epoch:1,pool:"target".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        transport.register_location(host_source.location.clone(),4,8).unwrap();
        transport.register_temporary_file_location(ssd_source.location.clone(),dir.path(),4,8,FileDurability::Buffered).unwrap();
        transport.register_location(target.location.clone(),4,8).unwrap();
        let store=Arc::new(ReplicaStore::new(transport));
        let ext_dir=tempfile::tempdir().unwrap();
        let external=ExternalKvStore::open("preload-no-3fs".into(),ExternalKvConfig {
            sub_path:Some("ns".into()),
            driver:ExternalKvDriver::Posix,
            usrbio_entries:16,
            usrbio_buffer_bytes:1024*1024,
            usrbio_timeout_ms:5000,
            write_policy:ExternalKvWritePolicy::OnEvict,
            write_workers:1,
            write_queue_capacity:32,
            gc_interval_ms:0,
            tmp_grace_secs:60,
            touch_interval_secs:0,
            ..ExternalKvConfig::default_for_root(ext_dir.path().to_path_buf())
        }).unwrap();
        store.bind_external_kv(external.clone()).unwrap();
        let p_host=page("k",1);
        let p_ssd=page("k",2);
        let p_ext_only=page("k",3);
        omni_native_runtime::task::block_on(async {
            drop(store.initialize(&p_host,&host_source,&111u64.to_le_bytes()).await.unwrap());
            drop(store.initialize(&p_ssd,&ssd_source,&222u64.to_le_bytes()).await.unwrap());
        });
        let metadata=Arc::new(RedisMetadata::with_domain("redis://127.0.0.1:1/","preload-local-first","shared",1,Duration::from_millis(50)).unwrap());
        metadata.set_matching(MatchingConfig {parameters:HashMap::from([
            ("kv".into(),MatchPolicy {require_complete:false,remote_min_blocks:0,..Default::default()})]),..Default::default()}).unwrap();
        let remote_key=ReplicaKey {layout:"whole".into(),location:Location {endpoint:"127.0.0.2:1".into(),epoch:1,pool:"remote".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let remote_hint=PublishedReplica {
            id:PublishedReplica::id_for(&remote_key).unwrap(),provider:"127.0.0.2:1".into(),epoch:"1".into(),layout:"whole".into(),
            generation:"1".into(),slot:"0".into(),bytes:"8".into(),state:"ready".into(),
        };
        let secret="OMNI_PRELOAD_LOCAL_FIRST_SECRET";
        std::env::set_var(secret,"0123456789abcdef0123456789abcdef");
        // Peer allowlist excludes 127.0.0.1:1 so any attempt to fetch remotely fails immediately.
        let config=RemoteConfig {preload_collection_timeout_ms:300_000,preload_max_metadata_bytes:1<<20,
            bind:"127.0.0.1:9100".parse().unwrap(),namespace:"preload-local-first".into(),token_env:secret.into(),
            allowed_peers:vec!["127.0.0.1".parse().unwrap()],max_connections:4,handshake_ms:1000,staging_pool:None};
        let materializer=Arc::new(RemoteMaterializer::new(store.clone(),&config,1<<20).unwrap());
        let scheduler=PhysicalTransfers::new(1,store.clone(),TransferLimits {workers:2,capacity:16,reserved_demand:1,max_records:64,max_active_bytes:1<<20,aging_ms:100}).unwrap();
        let owner=scheduler.open_owner().unwrap();
        let listener=TcpListener::bind("127.0.0.1:0").unwrap();
        let mut channel=TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        channel.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let receiver=listener.accept().unwrap().0;
        scheduler.submit_preload_receiver(owner,1,1,vec![PreloadBinding {
            fallback:None,parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"k".into(),bytes:8,target:target.clone(),page_stripe:None,
        }],metadata,materializer,receiver,16,1<<20,Box::new(||{})).unwrap();
        let mut notice=serde_json::to_vec(&serde_json::json!({
            "version":1,"offset":0,
            "pages":[p_host.clone(),p_ssd.clone(),p_ext_only.clone()],
            "sources":[[remote_hint.clone()],[remote_hint.clone()],[]],
            "complete":true
        })).unwrap();
        notice.push(b'\n');
        channel.write_all(&notice).unwrap();
        let mut ack=String::new();
        let mut reader=BufReader::new(channel.try_clone().unwrap());
        let deadline=Instant::now()+Duration::from_secs(5);
        while ack.is_empty() && Instant::now()<deadline {
            match reader.read_line(&mut ack) {
                Ok(0)=>{
                    std::thread::sleep(Duration::from_millis(20));
                    panic!("preload receiver closed unexpectedly: {:?}",scheduler.poll_request(owner,1));
                }
                Ok(_)=>break,
                Err(err) if err.kind()==std::io::ErrorKind::WouldBlock=>std::thread::sleep(Duration::from_millis(5)),
                Err(err)=>panic!("read_line failed: {err}; reports={:?}",scheduler.poll_request(owner,1)),
            }
        }
        assert!(!ack.is_empty(),"preload receiver timed out: {:?}",scheduler.poll_request(owner,1));
        assert_eq!(serde_json::from_str::<serde_json::Value>(&ack).unwrap()["state"],"ready");
        assert_eq!(store.acquire(&p_host,&target).unwrap().read().unwrap(),111u64.to_le_bytes());
        assert_eq!(store.acquire(&p_ssd,&target).unwrap().read().unwrap(),222u64.to_le_bytes());
        assert!(store.acquire(&p_ext_only,&target).is_err(),"preload must not pull missing pages from 3FS/external_kv");
        assert_eq!(external.stats().read_hits,0);
        scheduler.release_request(owner,1).unwrap();
        scheduler.close_owner(owner).unwrap();
    }

    #[test]
    fn assigned_preload_receiver_preserves_source_handoff_protection() {
        use crate::{
            global_param::{
                local_transport::LocalTransport,
                metadata::redis::PublishedReplica,
            },
            memory::{Location, StorageMedium},
            service::remote::RemoteMaterializer,
        };
        use std::{io::{BufRead, BufReader, Write}, net::{TcpListener, TcpStream}};

        let backend = Arc::new(LocalTransport::default());
        let src_key = ReplicaKey {
            layout: "whole".into(),
            location: Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "prefill_src".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            },
        };
        let dst_key = ReplicaKey {
            layout: "whole".into(),
            location: Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "decode_dst".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            },
        };
        backend.register_location(src_key.location.clone(), 4, 8).unwrap();
        backend.register_location(dst_key.location.clone(), 4, 8).unwrap();
        let p0 = page("k", 1);
        let metadata = Arc::new(RedisMetadata::new_local("preload-assigned-handoff").unwrap());
        omni_native_runtime::task::block_on(
            metadata.configure(&p0, vec!["whole".into()], vec![vec!["whole".into()]])
        ).unwrap();
        omni_native_runtime::task::block_on(
            metadata.heartbeat(&p0, "local", 1, 60_000)
        ).unwrap();
        let store = Arc::new(ReplicaStore::with_metadata(backend, Some(metadata.clone())));
        let lease = omni_native_runtime::task::block_on(store.initialize(&p0, &src_key, &42u64.to_le_bytes())).unwrap();
        let src_desc = PublishedReplica::from_allocation(&src_key, lease.allocation()).unwrap();
        drop(lease);
        let owner_tok = OwnerToken { epoch: 1, id: 7 };
        store.protect_handoff_pages(Some((owner_tok, 99)), std::slice::from_ref(&p0), 1).unwrap();
        assert!(store.has_active_handoff_protections());

        let materializer = Arc::new(RemoteMaterializer::local(store.clone(), 1 << 20).unwrap());
        let scheduler = PhysicalTransfers::new(
            1,
            store.clone(),
            TransferLimits { workers: 2, capacity: 16, reserved_demand: 1, max_records: 64, max_active_bytes: 1 << 20, aging_ms: 100 },
        ).unwrap();
        let owner = scheduler.open_owner().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut channel = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        channel.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let receiver = listener.accept().unwrap().0;
        let assignment = PreloadSourceAssignment {
            source: PreloadSourceMember {
                participant: "p0".into(),
                provider: "local".into(),
                epoch: 1,
            },
            pages: vec![p0.clone()],
        };
        scheduler.submit_preload_batch_receiver(
            owner,
            1,
            1,
            vec![PreloadBinding {
                fallback: None,
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                component: "k".into(),
                bytes: 8,
                target: dst_key.clone(),
                page_stripe: None,
            }],
            metadata,
            materializer,
            vec![(assignment, receiver)],
            16,
            1 << 20,
            Box::new(|| {}),
            Some("sess-assigned".into()),
            Duration::from_secs(30),
        ).unwrap();
        let mut notice = serde_json::to_vec(&serde_json::json!({
            "version": 1,
            "offset": 0,
            "pages": [p0.clone()],
            "sources": [[src_desc]],
            "complete": true
        })).unwrap();
        notice.push(b'\n');
        channel.write_all(&notice).unwrap();
        let mut ack = String::new();
        let mut reader = BufReader::new(channel.try_clone().unwrap());
        let deadline = Instant::now() + Duration::from_secs(5);
        while ack.is_empty() && Instant::now() < deadline {
            match reader.read_line(&mut ack) {
                Ok(0) => panic!("preload receiver closed unexpectedly"),
                Ok(_) => break,
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => std::thread::sleep(Duration::from_millis(5)),
                Err(err) => panic!("read_line failed: {err}"),
            }
        }
        assert_eq!(serde_json::from_str::<serde_json::Value>(&ack).unwrap()["state"], "ready");
        assert_eq!(store.acquire(&p0, &dst_key).unwrap().read().unwrap(), 42u64.to_le_bytes());
        assert!(
            store.has_active_handoff_protections(),
            "assigned preload receiver must keep source handoff protection intact until foreground Decode consumes"
        );
        scheduler.release_request(owner, 1).unwrap();
        scheduler.close_owner(owner).unwrap();
    }

    #[test]
    fn preload_macro_blocks_hint_auto_mounts_and_publishes_for_reverse_incremental_pp_and_dcp() {
        use crate::{
            global_param::{
                local_transport::LocalTransport,
                metadata::redis::PublishedReplica,
                replicas::macro_page::{MacroPagePolicy, MacroScope},
            },
            memory::{Location, StorageMedium},
            service::remote::RemoteMaterializer,
            transport::Transport,
        };
        use std::{io::{BufRead, BufReader, Write}, net::{TcpListener, TcpStream}};

        let backend = Arc::new(LocalTransport::default());
        let mk_loc = |pool: &str| Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: pool.into(),
            storage: StorageMedium::Host { numa: None, pinned: false },
        };
        let mk_key = |pool: &str| ReplicaKey {
            layout: "whole".into(),
            location: mk_loc(pool),
        };
        // Source aligned group (2 layers) + PP=2 receiver aligned groups (stage0: l0,l1; stage1: l2,l3).
        let src_locs = [mk_loc("src_l0"), mk_loc("src_l1"), mk_loc("src_l2"), mk_loc("src_l3")];
        let pp0_locs = [mk_loc("pp0_l0"), mk_loc("pp0_l1")];
        let pp1_locs = [mk_loc("pp1_l2"), mk_loc("pp1_l3")];
        for loc in src_locs.iter().chain(pp0_locs.iter()).chain(pp1_locs.iter()) {
            backend.register_location(loc.clone(), 16, 8).unwrap();
        }
        backend.bind_aligned_group(&pp0_locs).unwrap();
        backend.bind_aligned_group(&pp1_locs).unwrap();

        let comps = ["l0", "l1", "l2", "l3"];
        let sample = page("l0", 1);
        let metadata = Arc::new(RedisMetadata::new_local("preload-macro-hint-closure").unwrap());
        omni_native_runtime::task::block_on(
            metadata.configure(&sample, vec!["whole".into()], vec![vec!["whole".into()]])
        ).unwrap();
        omni_native_runtime::task::block_on(metadata.heartbeat(&sample, "local", 1, 60_000)).unwrap();
        metadata.register_aligned_pool_group(&pp0_locs);
        metadata.register_aligned_pool_group(&pp1_locs);

        let store = Arc::new(ReplicaStore::with_metadata(backend.clone(), Some(metadata.clone())));
        store.set_macro_page_policy(MacroPagePolicy::with_macro_pages(4).unwrap());

        // Seed source pages 1..=4 across all 4 layers.
        let mut src_descs = std::collections::BTreeMap::<PageIdentity, PublishedReplica>::new();
        for pid in 1..=4u64 {
            for (idx, comp) in comps.iter().enumerate() {
                let p = page(comp, pid);
                let key = mk_key(&src_locs[idx].pool);
                let lease = omni_native_runtime::task::block_on(
                    store.initialize(&p, &key, &(pid * 10 + idx as u64).to_le_bytes())
                ).unwrap();
                src_descs.insert(p, PublishedReplica::from_allocation(&key, lease.allocation()).unwrap());
            }
        }
        // Pre-populate pages 1..=3 on PP stage 0 (simulating incremental Decode->Prefill boundary crossing
        // where only boundary page 4 arrives in this preload batch). PP stage 1 receives all 1..=4 cold.
        for pid in 1..=3u64 {
            let group: Vec<_> = pp0_locs.iter().map(|l| (l.clone(), 8usize, 1usize)).collect();
            let allocs: Vec<_> = backend.allocate_aligned_group(&group).unwrap().into_iter().map(|mut v| v.remove(0)).collect();
            let rows: Vec<_> = comps[..2].iter().zip(&pp0_locs).zip(allocs)
                .map(|((c, loc), alloc)| (page(c, pid), ReplicaKey { layout: "whole".into(), location: loc.clone() }, alloc))
                .collect();
            omni_native_runtime::task::block_on(store.adopt_completed_local(&rows, |_| {})).unwrap();
        }

        // Receiver starts with ZERO templates in MacroDirectory!
        let pp0_scope = MacroScope {
            parameter: "kv".into(),
            revision: "r".into(),
            schema: "s".into(),
            anchor_location: pp0_locs[0].clone(),
        };
        let pp1_scope = MacroScope {
            parameter: "kv".into(),
            revision: "r".into(),
            schema: "s".into(),
            anchor_location: pp1_locs[0].clone(),
        };
        assert!(store.macro_directory().get_block(&pp0_scope, 4).is_none());
        assert!(store.macro_directory().get_block(&pp1_scope, 4).is_none());

        let materializer = Arc::new(RemoteMaterializer::local(store.clone(), 1 << 20).unwrap());
        let scheduler = PhysicalTransfers::new(
            1,
            store.clone(),
            TransferLimits { workers: 2, capacity: 32, reserved_demand: 1, max_records: 128, max_active_bytes: 1 << 20, aging_ms: 100 },
        ).unwrap();
        let owner = scheduler.open_owner().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut channel = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        channel.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let receiver = listener.accept().unwrap().0;

        // Build pages to push: page 4 for PP0 (incremental!) and pages 1..=4 for PP1 (cold!).
        let mut push_pages = Vec::new();
        let mut push_sources = Vec::new();
        for comp in &comps[..2] {
            let p = page(comp, 4);
            push_sources.push(vec![src_descs[&p].clone()]);
            push_pages.push(p);
        }
        for pid in 1..=4u64 {
            for comp in &comps[2..] {
                let p = page(comp, pid);
                push_sources.push(vec![src_descs[&p].clone()]);
                push_pages.push(p);
            }
        }
        let bindings: Vec<PreloadBinding> = comps.iter().zip(pp0_locs.iter().chain(pp1_locs.iter()))
            .map(|(comp, loc)| PreloadBinding {
                fallback: None,
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                component: (*comp).into(),
                bytes: 8,
                target: ReplicaKey { layout: "whole".into(), location: loc.clone() },
                page_stripe: None,
            })
            .collect();
        let assignment = PreloadSourceAssignment {
            source: PreloadSourceMember { participant: "p0".into(), provider: "local".into(), epoch: 1 },
            pages: push_pages.clone(),
        };
        scheduler.submit_preload_batch_receiver(
            owner, 1, 1, bindings, metadata.clone(), materializer,
            vec![(assignment, receiver)], 64, 1 << 20, Box::new(|| {}), Some("sess-macro-hint".into()), Duration::from_secs(30),
        ).unwrap();

        let mut notice = serde_json::to_vec(&serde_json::json!({
            "version": 1,
            "offset": 0,
            "pages": push_pages,
            "sources": push_sources,
            "complete": true,
            "macro_blocks": [{
                "parameter": "kv",
                "revision": "r",
                "schema": "s",
                "macro_page_id": 4,
                "macro_index": 0,
                "fine_page_ids": [1, 2, 3, 4]
            }]
        })).unwrap();
        notice.push(b'\n');
        channel.write_all(&notice).unwrap();
        let mut ack = String::new();
        let mut reader = BufReader::new(channel.try_clone().unwrap());
        let deadline = Instant::now() + Duration::from_secs(5);
        while ack.is_empty() && Instant::now() < deadline {
            match reader.read_line(&mut ack) {
                Ok(0) => panic!("preload receiver closed unexpectedly"),
                Ok(_) => break,
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => std::thread::sleep(Duration::from_millis(5)),
                Err(err) => panic!("read_line failed: {err}"),
            }
        }
        assert_eq!(serde_json::from_str::<serde_json::Value>(&ack).unwrap()["state"], "ready");

        // Both independent PP aligned groups must automatically mount macro block 4!
        let pp0_block = store.macro_directory().get_block(&pp0_scope, 4)
            .expect("PP stage 0 incremental boundary arrival must auto-mount macro block");
        assert_eq!(pp0_block.fine_page_ids, vec![1, 2, 3, 4]);
        let pp1_block = store.macro_directory().get_block(&pp1_scope, 4)
            .expect("PP stage 1 cold arrival must auto-mount macro block");
        assert_eq!(pp1_block.fine_page_ids, vec![1, 2, 3, 4]);

        scheduler.release_request(owner, 1).unwrap();
        scheduler.close_owner(owner).unwrap();
    }

    fn make_cleanup_test_work(
        store: Arc<ReplicaStore>,
        metadata: Arc<RedisMetadata>,
        owner: OwnerToken,
        request: u64,
        phase: Option<Phase>,
        staged_streams: BTreeMap<u64, StagedStreamBuffer>,
    ) -> (PreloadWork, std::net::TcpStream) {
        use std::net::{TcpListener, TcpStream};
        use crate::service::remote::RemoteMaterializer;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let peer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let receiver = listener.accept().unwrap().0;
        let scope = Arc::new(RequestScope::new(owner, request, Arc::new(std::sync::atomic::AtomicBool::new(false))));
        let control = Arc::new(Commands::Stream(
            Control::new(receiver, scope.clone(), 16, 1 << 20, Duration::from_secs(30), Box::new(|| {})).unwrap(),
        ));
        let materializer: Arc<dyn SequenceMaterializer> = Arc::new(RemoteMaterializer::local(store, 1 << 20).unwrap());
        let work = PreloadWork {
            scope,
            control,
            bindings: Vec::new(),
            metadata,
            materializer,
            phase: omni_native_runtime::io::AsyncMutex::new(phase),
            events: std::sync::OnceLock::new(),
            retry: Mutex::new(None),
            max_metadata_bytes: 1 << 20,
            binding_bytes: 0,
            session: None,
            required: false,
            admitted_bytes: std::sync::atomic::AtomicUsize::new(0),
            phase_started_ns: std::sync::atomic::AtomicU64::new(0),
            staged_streams: Mutex::new(staged_streams),
        };
        (work, peer)
    }

    fn make_empty_phase(
        staged: Option<super::preload_protocol::StagedUpdateMeta>,
        staged_reservation: Option<Arc<Mutex<crate::global_param::replicas::StagedIncomingReservation>>>,
        commit_reservation_on_done: bool,
    ) -> Phase {
        Phase {
            protected: HashSet::default(),
            force_fallback: false,
            sources: BTreeMap::new(),
            remote_blocks: BTreeMap::new(),
            version: 1,
            staged,
            staged_reservation,
            commit_reservation_on_done,
            macro_mount_targets: Vec::new(),
            targets: VecDeque::new(),
            pages: Vec::new(),
            readers: Vec::new(),
            metadata_bytes: 0,
            prepared: None,
        }
    }

    #[test]
    fn cleanup_publishes_completed_adopted_staged_reservation_on_cancel() {
        use crate::{
            global_param::{
                local_transport::LocalTransport,
                replicas::{ReplicaStore, StagedIncomingReservation},
            },
            memory::{Location, StorageMedium},
        };
        omni_native_runtime::task::block_on(async {
            let backend = Arc::new(LocalTransport::default());
            let dst = ReplicaKey {
                layout: "whole".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "dst".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            backend.register_location(dst.location.clone(), 4, 8).unwrap();
            let store = Arc::new(ReplicaStore::new(backend.clone()));
            let metadata = Arc::new(RedisMetadata::new_local("preload-cleanup-publish").unwrap());
            let scheduler = PhysicalTransfers::new(
                1,
                store.clone(),
                TransferLimits { workers: 1, capacity: 8, reserved_demand: 1, max_records: 32, max_active_bytes: 1 << 20, aging_ms: 100 },
            ).unwrap();
            let owner = scheduler.open_owner().unwrap();
            let p0 = page("l0", 1);
            let p1 = page("l1", 1);
            let rows = vec![(p0.clone(), dst.clone(), 8usize), (p1.clone(), dst.clone(), 8usize)];

            let incoming = store.prepare_incoming(&rows).unwrap();
            let res = Arc::new(Mutex::new(StagedIncomingReservation::new(incoming)));
            {
                let mut g = res.lock();
                g.arm().unwrap();
                g.fenced();
                g.mark_written([(p0.clone(), dst.clone()), (p1.clone(), dst.clone())]);
                assert!(g.all_written());
            }
            // Still Writing prior to cleanup.
            assert!(store.acquire_available_batch(&[(p0.clone(), dst.clone()), (p1.clone(), dst.clone())]).unwrap().iter().all(Option::is_none));

            let phase = make_empty_phase(None, Some(res), true);
            let (work, _peer) = make_cleanup_test_work(store.clone(), metadata, owner, 1, Some(phase), BTreeMap::new());
            work.cleanup(&scheduler.shared, false).await.unwrap();

            // Must be immediately Ready locally and NOT left in staged_reservations.
            let leases = store.acquire_available_batch(&[(p0.clone(), dst.clone()), (p1.clone(), dst.clone())]).unwrap();
            assert!(leases.iter().all(Option::is_some), "completed adopted reservation must publish Ready on cancel cleanup");
            assert!(store.adopt_staged_reservation_for_rows(&rows).is_none());
            drop(leases);
            scheduler.close_owner(owner).unwrap();
        });
    }

    #[test]
    fn cleanup_preserves_partial_and_drops_failed_staged_reservation() {
        use crate::{
            global_param::{
                local_transport::LocalTransport,
                replicas::{ReplicaStore, StagedIncomingReservation},
            },
            memory::{Location, StorageMedium},
            transport::Transport,
        };
        omni_native_runtime::task::block_on(async {
            let backend = Arc::new(LocalTransport::default());
            let dst = ReplicaKey {
                layout: "whole".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "dst".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            backend.register_location(dst.location.clone(), 4, 8).unwrap();
            let store = Arc::new(ReplicaStore::new(backend.clone()));
            let metadata = Arc::new(RedisMetadata::new_local("preload-cleanup-partial-failed").unwrap());
            let scheduler = PhysicalTransfers::new(
                1,
                store.clone(),
                TransferLimits { workers: 1, capacity: 8, reserved_demand: 1, max_records: 32, max_active_bytes: 1 << 20, aging_ms: 100 },
            ).unwrap();
            let owner = scheduler.open_owner().unwrap();
            let p0 = page("l0", 1);
            let p1 = page("l1", 1);
            let rows = vec![(p0.clone(), dst.clone(), 8usize), (p1.clone(), dst.clone(), 8usize)];

            // Case 1: Partially written + cancelled (failed=false) => restored for foreground takeover, not published.
            {
                let incoming = store.prepare_incoming(&rows).unwrap();
                let res = Arc::new(Mutex::new(StagedIncomingReservation::new(incoming)));
                {
                    let mut g = res.lock();
                    g.arm().unwrap();
                    g.fenced();
                    g.mark_written([(p0.clone(), dst.clone())]);
                    assert!(!g.all_written());
                }
                let phase = make_empty_phase(None, Some(res), true);
                let (work, _peer) = make_cleanup_test_work(store.clone(), metadata.clone(), owner, 1, Some(phase), BTreeMap::new());
                work.cleanup(&scheduler.shared, false).await.unwrap();

                assert!(store.acquire_available_batch(&[(p0.clone(), dst.clone())]).unwrap()[0].is_none());
                let adopted = store.adopt_staged_reservation_for_rows(&rows)
                    .expect("partial cancelled reservation must remain adoptable by foreground");
                assert_eq!(adopted.lock().written_count(), 1);
                drop(adopted);
            }
            assert_eq!(backend.pool_usage(&dst.location).unwrap().available, 4);

            // Case 2: Fully written + failed (failed=true) => neither published nor restored, slots freed.
            {
                let incoming = store.prepare_incoming(&rows).unwrap();
                let res = Arc::new(Mutex::new(StagedIncomingReservation::new(incoming)));
                {
                    let mut g = res.lock();
                    g.arm().unwrap();
                    g.fenced();
                    g.mark_written([(p0.clone(), dst.clone()), (p1.clone(), dst.clone())]);
                    assert!(g.all_written());
                }
                let phase = make_empty_phase(None, Some(res), true);
                let (work, _peer) = make_cleanup_test_work(store.clone(), metadata, owner, 2, Some(phase), BTreeMap::new());
                work.cleanup(&scheduler.shared, true).await.unwrap();

                assert!(store.acquire_available_batch(&[(p0.clone(), dst.clone()), (p1.clone(), dst.clone())]).unwrap().iter().all(Option::is_none));
                assert!(store.adopt_staged_reservation_for_rows(&rows).is_none());
            }
            assert_eq!(backend.pool_usage(&dst.location).unwrap().available, 4);
            scheduler.close_owner(owner).unwrap();
        });
    }

    #[test]
    fn cleanup_publishes_committed_staged_stream_and_respects_foreground_adoption() {
        use crate::{
            global_param::{
                local_transport::LocalTransport,
                replicas::{ReplicaStore, StagedIncomingReservation},
            },
            memory::{Location, StorageMedium},
        };
        omni_native_runtime::task::block_on(async {
            let backend = Arc::new(LocalTransport::default());
            let dst = ReplicaKey {
                layout: "whole".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "dst".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            backend.register_location(dst.location.clone(), 8, 8).unwrap();
            let store = Arc::new(ReplicaStore::new(backend));
            let metadata = Arc::new(RedisMetadata::new_local("preload-cleanup-stream").unwrap());
            let scheduler = PhysicalTransfers::new(
                1,
                store.clone(),
                TransferLimits { workers: 1, capacity: 8, reserved_demand: 1, max_records: 32, max_active_bytes: 1 << 20, aging_ms: 100 },
            ).unwrap();
            let owner = scheduler.open_owner().unwrap();

            // Case 1: Committed & fully written staged stream not yet adopted => published on cancel cleanup.
            {
                let p0 = page("l0", 1);
                let p1 = page("l1", 1);
                let rows = vec![(p0.clone(), dst.clone(), 8usize), (p1.clone(), dst.clone(), 8usize)];
                let incoming = store.prepare_incoming(&rows).unwrap();
                let res = Arc::new(Mutex::new(StagedIncomingReservation::new(incoming)));
                let reg_id = store.register_staged_reservation(res.clone());
                {
                    let mut g = res.lock();
                    g.arm().unwrap();
                    g.fenced();
                    g.mark_written([(p0.clone(), dst.clone()), (p1.clone(), dst.clone())]);
                }
                let mut streams = BTreeMap::new();
                streams.insert(10, StagedStreamBuffer {
                    total_stages: 2,
                    received_stages: [0, 1].into_iter().collect(),
                    reservation: Some(res.clone()),
                    registry_id: Some(reg_id),
                    logical_pages: [p0.logical_key()].into_iter().collect(),
                    commit_seen: true,
                    skipped: false,
                    last_updated: Instant::now(),
                });
                let (work, _peer) = make_cleanup_test_work(store.clone(), metadata.clone(), owner, 1, None, streams);
                work.cleanup(&scheduler.shared, false).await.unwrap();

                assert!(!store.has_live_staged_reservation(reg_id));
                let leases = store.acquire_available_batch(&[(p0.clone(), dst.clone()), (p1.clone(), dst.clone())]).unwrap();
                assert!(leases.iter().all(Option::is_some), "committed complete staged stream must publish on cancel cleanup");
            }

            // Case 2: Foreground Decode ALREADY adopted the staged reservation before cleanup => cleanup must NOT steal it.
            {
                let p0 = page("l0", 2);
                let p1 = page("l1", 2);
                let rows = vec![(p0.clone(), dst.clone(), 8usize), (p1.clone(), dst.clone(), 8usize)];
                let incoming = store.prepare_incoming(&rows).unwrap();
                let res = Arc::new(Mutex::new(StagedIncomingReservation::new(incoming)));
                let reg_id = store.register_staged_reservation(res.clone());
                {
                    let mut g = res.lock();
                    g.arm().unwrap();
                    g.fenced();
                    g.mark_written([(p0.clone(), dst.clone()), (p1.clone(), dst.clone())]);
                }
                // Foreground Decode adopts BEFORE preload cleanup runs.
                let adopted = store.adopt_staged_reservation_for_rows(&rows).expect("Decode adopts reservation");
                assert!(!store.has_live_staged_reservation(reg_id));

                let mut streams = BTreeMap::new();
                streams.insert(20, StagedStreamBuffer {
                    total_stages: 2,
                    received_stages: [0, 1].into_iter().collect(),
                    reservation: Some(res),
                    registry_id: Some(reg_id),
                    logical_pages: [p0.logical_key()].into_iter().collect(),
                    commit_seen: true,
                    skipped: false,
                    last_updated: Instant::now(),
                });
                let (work, _peer) = make_cleanup_test_work(store.clone(), metadata, owner, 2, None, streams);
                work.cleanup(&scheduler.shared, false).await.unwrap();

                // Decode still owns the uncommitted IncomingReplicas and can publish it itself.
                assert!(store.acquire_available_batch(&[(p0.clone(), dst.clone())]).unwrap()[0].is_none());
                let mut inc = adopted.lock().take_incoming().expect("cleanup must not steal Decode-adopted IncomingReplicas");
                inc.publish().await.unwrap();
                let leases = store.acquire_available_batch(&[(p0.clone(), dst.clone()), (p1.clone(), dst.clone())]).unwrap();
                assert!(leases.iter().all(Option::is_some));
            }
            scheduler.close_owner(owner).unwrap();
        });
    }

    #[test]
    fn cleanup_does_not_restore_untracked_staged_phase_reservation_adopted_by_decode() {
        use crate::{
            global_param::{
                local_transport::LocalTransport,
                replicas::{ReplicaStore, StagedIncomingReservation},
            },
            memory::{Location, StorageMedium},
        };
        omni_native_runtime::task::block_on(async {
            let backend = Arc::new(LocalTransport::default());
            let dst = ReplicaKey {
                layout: "whole".into(),
                location: Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "dst".into(),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                },
            };
            backend.register_location(dst.location.clone(), 4, 8).unwrap();
            let store = Arc::new(ReplicaStore::new(backend));
            let metadata = Arc::new(RedisMetadata::new_local("preload-cleanup-no-restore-adopted").unwrap());
            let scheduler = PhysicalTransfers::new(
                1,
                store.clone(),
                TransferLimits { workers: 1, capacity: 8, reserved_demand: 1, max_records: 32, max_active_bytes: 1 << 20, aging_ms: 100 },
            ).unwrap();
            let owner = scheduler.open_owner().unwrap();
            let p0 = page("l0", 3);
            let p1 = page("l1", 3);
            let rows = vec![(p0.clone(), dst.clone(), 8usize), (p1.clone(), dst.clone(), 8usize)];
            let incoming = store.prepare_incoming(&rows).unwrap();
            let res = Arc::new(Mutex::new(StagedIncomingReservation::new(incoming)));
            let reg_id = store.register_staged_reservation(res.clone());
            {
                let mut guard = res.lock();
                guard.arm().unwrap();
                guard.fenced();
                guard.mark_written([(p0.clone(), dst.clone())]);
            }
            let adopted = store.adopt_staged_reservation_for_rows(&rows).expect("Decode adopts reservation");
            assert!(!store.has_live_staged_reservation(reg_id));
            let staged_meta = super::preload_protocol::StagedUpdateMeta {
                stream_id: 30,
                stage_id: 0,
                total_stages: 2,
                commit: false,
                abort: false,
                page_valid_tokens: Vec::new(),
            };
            let phase = make_empty_phase(Some(staged_meta), Some(res), false);
            let (work, _peer) = make_cleanup_test_work(store.clone(), metadata, owner, 3, Some(phase), BTreeMap::new());
            work.cleanup(&scheduler.shared, false).await.unwrap();
            assert!(!store.has_live_staged_reservation(reg_id));
            assert!(store.adopt_staged_reservation_for_rows(&rows).is_none());
            assert!(adopted.lock().take_incoming().is_some());
            scheduler.close_owner(owner).unwrap();
        });
    }
}
