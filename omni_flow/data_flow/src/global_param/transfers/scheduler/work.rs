//! Payload and scheduling properties; all operations use the existing Job reducer.
use super::*;
use crate::{global_param::request_refs::GlobalRequestRefs,lifecycle::RequestScope};

pub(super) struct AllocationWork {
    pub plan: crate::global_param::session_allocation::AllocationSubmission,
    pub refs: Arc<GlobalRequestRefs>,
    pub scope: Arc<RequestScope>,
    pub operation: u64,
    pub preload_retry:Mutex<Option<Instant>>,
    pub wait_override: Option<Duration>,
}
impl AllocationWork {
    pub(super) fn effective_wait(&self) -> Option<Duration> {
        self.wait_override.or_else(|| self.scope.allocation_wait())
    }
}
pub(super) struct TierGroup {
    pub anchor:TransferPlan,
    pub routes:Vec<(ReplicaKey,ReplicaKey)>,
    pub merge:Option<super::super::replicas::ReshardRequest>,
    pub source_anchors:Vec<ReplicaKey>,
    pub capacity_retry:Mutex<Option<Instant>>,
}
pub(super) enum WorkPlan { MetadataSync(metadata_sync::MetadataSync), NativeOperation(Arc<native_operation::NativeOperationWork>), ProducerGroup(producer_group::GroupWork), Landing(landing::LandingWork), Computation(Arc<requests::serving_computation::ComputationWork>), Cleanup(Arc<dyn request_cleanup::RequestCleanup>), Copy(TransferPlan), RemoteSource(reader_remote::RemoteSourceWork), TierGroup(TierGroup), Reshard(super::super::replicas::ReshardRequest), Allocation(AllocationWork), PrepareAllocation(deferred_allocation::PrepareAllocationWork), DeferredProducer(deferred_allocation::DeferredProducerWork), Producer(Arc<producer::ProducerWork>), Reader(reader::ReaderWork), Prefix(prefix::PrefixWork), Preload(preload::PreloadWork), PreloadSource(preload_source::SourceWork), Tensor(tensor_resources::TensorWork) }
// Scheduling compatibility is physical. Resource, component, layout and pool
// identities remain on each Copy plan and retain independent admission/commit.
// Different peers, device ordinals, NUMA/pinning modes and file volumes never
// share a wave merely because they have the same priority.
#[derive(PartialEq,Eq)]
pub(super) struct CopyEndpoint {
    endpoint:String,epoch:u64,storage:crate::memory::StorageMedium,
}
impl CopyEndpoint {
    fn of(key:&ReplicaKey)->Self {
        let location=&key.location;
        Self {endpoint:location.endpoint.clone(),epoch:location.epoch,storage:location.storage.clone()}
    }
}
#[derive(PartialEq,Eq)]
pub(super) struct TierGroupRoute {
    source:ReplicaKey,
    target:ReplicaKey,
    parameter:Arc<str>,
    revision:Arc<str>,
    schema:Arc<str>,
    components:usize,
    merge:bool,
}
#[derive(PartialEq,Eq)]
pub(super) enum Route { MetadataSync, NativeOperation, ProducerGroup, Computation, Cleanup, Copy(CopyEndpoint,CopyEndpoint), TierGroup(Option<TierGroupRoute>), Reshard, Allocation, PrepareAllocation, Producer, Reader, Sequence, Tensor }
impl TierGroupRoute {
    pub(super) fn max_wave(&self)->usize {
        (crate::global_param::replicas::MAX_EVICTION_ROWS / self.components.max(1)).max(1)
    }
}
impl WorkPlan {
    pub fn diagnostic_kind(&self)->&'static str {
        match self {
            Self::MetadataSync(_)=>"metadata_sync",
            Self::NativeOperation(_)=>"native_schema_operation",
            Self::Preload(_)=>"preload",
            Self::Allocation(_)=>"allocation",
            Self::PrepareAllocation(_)=>"prepare_allocation",
            Self::DeferredProducer(_)=>"deferred_producer",
            Self::Prefix(_)=>"prefix",
            Self::Copy(_)=>"copy",
            Self::RemoteSource(_)=>"remote_source",
            Self::TierGroup(_)=>"tier_group",
            Self::Reshard(_)=>"reshard",
            Self::Producer(_)=>"producer",
            Self::Reader(_)=>"reader",
            Self::PreloadSource(_)=>"preload_source",
            Self::Tensor(_)=>"tensor",
            Self::Cleanup(_)=>"request_cleanup",
            Self::Computation(_)=>"serving_computation",
            Self::Landing(_)=>"request_landing",
            Self::ProducerGroup(_)=>"native_producer_group",
        }
    }
    pub fn native_ready(&self) -> bool {
        if let Self::Producer(work)=self {
            return work.events.ready() && (work.pages.get().is_some() || work.scope.check().is_err() || !work.events.publishable());
        }
        self.native_events_ref().is_none_or(|events|events.ready())
    }
    // Every job installs its original fence once. Inspection borrows it;
    // only a watcher which outlives this call needs another owning reference.
    fn native_events_ref(&self)->Option<&Arc<native_fence::NativeFence>> {
        match self {
            Self::Computation(work)=>Some(&work.events),Self::Producer(work)=>Some(&work.events),Self::Reader(work)=>Some(&work.events),
            Self::Landing(work)=>work.events.get(),Self::RemoteSource(work)=>work.events.get(),Self::Tensor(work)=>work.events.get(),
            Self::Prefix(work)=>work.events.get(),
            Self::Preload(work)=>work.events(),_=>None,
        }
    }
    pub fn native_events(&self) -> Option<Arc<native_fence::NativeFence>> {
        self.native_events_ref().cloned()
    }

pub fn retry_at(&self)->Option<Instant> {match self {Self::Allocation(work)=>*work.preload_retry.lock(),Self::TierGroup(work)=>*work.capacity_retry.lock(),Self::Tensor(work)=>work.retry_at(),Self::Prefix(work)=>work.retry_at(),Self::Preload(work)=>work.retry_at(),Self::PreloadSource(work)=>work.retry_at(),Self::Producer(work)=>work.retry_at(),_=>None}}
    pub fn owns_producer(&self) -> bool { self.native_events_ref().is_some() || matches!(self,Self::Prefix(_)|Self::Preload(_)|Self::PreloadSource(_)) }
    pub fn page(&self)->Option<&PageIdentity> {
        match self {Self::Copy(plan)=>Some(&plan.page),Self::TierGroup(work)=>Some(&work.anchor.page),Self::Reshard(plan)=>plan.sources.first().map(|(page,_)|page),_=>None}
    }
    pub fn capacity_tickets(&self,events:&CapacityEvents)->Option<Vec<CapacityTicket>> {
        let include_reclaim = match self {
            Self::Copy(plan) => plan.retire_source || plan.kind == TransferKind::Demand,
            Self::TierGroup(work) => work.anchor.retire_source,
            Self::Reshard(_) => true,
            _ => false,
        };
        let locations=match self {
            Self::Copy(plan)=>vec![&plan.target.location],
            Self::RemoteSource(work)=>if work.events.get().is_some() {return None;} else {work.staging.iter().collect()},
            Self::TierGroup(work)=>work.routes.iter().map(|(_,target)|&target.location).collect(),
            Self::Reshard(plan)=>plan.targets.iter().map(|(_,key)|&key.location).collect(),
            Self::Allocation(work)=>work.plan.write_locations(),
            Self::Tensor(work)=>return work.capacity_tickets(events),
            Self::Prefix(work)=>return work.capacity_tickets(events),
            Self::Preload(work)=>return work.capacity_tickets(events),
            Self::MetadataSync(_)|Self::PrepareAllocation(_)|Self::NativeOperation(_)|Self::Landing(_)|Self::Computation(_)|Self::Cleanup(_)|Self::DeferredProducer(_)|Self::Producer(_)|Self::ProducerGroup(_)|Self::Reader(_)|Self::PreloadSource(_)=>return None,
        };
        if locations.is_empty() {return None;}
        let mut tickets = Vec::with_capacity(locations.len() * if include_reclaim { 2 } else { 1 });
        for location in locations {
            tickets.push(events.ticket(location)?);
            if include_reclaim {
                if let Some(reclaim) = events.reclaim_ticket(location) {
                    tickets.push(reclaim);
                }
            }
        }
        CapacityTicket::coalesce(&mut tickets);Some(tickets)
    }
    pub fn residency_target(&self)->Option<(PageIdentity,ReplicaKey)> {
        match self {Self::Copy(plan)=>Some((plan.page.clone(),plan.target.clone())),Self::TierGroup(work)=>Some((work.anchor.page.clone(),work.anchor.target.clone())),_=>None}
    }
    pub fn background(&self)->bool {
        matches!(self,Self::MetadataSync(_)) || matches!(self,Self::Copy(plan) if plan.kind!=TransferKind::Demand) || matches!(self,Self::TierGroup(_)|Self::Preload(_)|Self::PreloadSource(_))
    }
    pub fn rank(&self)->u8 {
// Reporting also renews session ownership and relieves announcement capacity.
// Share allocation's priority so continuous demand cannot starve that progress.
match self {Self::MetadataSync(_)=>5,Self::Copy(plan)=>plan.kind.rank(),Self::TierGroup(work)=>work.anchor.kind.rank(),Self::Allocation(_)|Self::PrepareAllocation(_)=>NativeOperationPriority::ResourceAdmission.rank(),Self::NativeOperation(work)=>work.operation.priority().rank(),Self::Preload(work)=>work.scheduler_rank(),Self::PreloadSource(work)=>work.mailbox.target().scheduler_rank(),Self::Landing(_)|Self::Computation(_)|Self::Cleanup(_)|Self::RemoteSource(_)|Self::Reshard(_)|Self::DeferredProducer(_)|Self::Producer(_)|Self::ProducerGroup(_)|Self::Reader(_)|Self::Prefix(_)|Self::Tensor(_)=>4}
    }
    pub fn is_fast_foreground(&self)->bool {
        matches!(self,
            Self::Prefix(_)
            | Self::Allocation(_)
            | Self::PrepareAllocation(_)
            | Self::DeferredProducer(_)
            | Self::NativeOperation(_)
            | Self::Producer(_)
            | Self::ProducerGroup(_)
            | Self::Reader(_)
            | Self::Cleanup(_))
            || matches!(self, Self::Tensor(work) if work.is_local_fast())
    }
    pub fn timeout(&self)->Option<Duration> {
        match self {Self::Copy(plan)=>plan.queue_timeout,
            // Retained owners cannot queue forever behind other idle owners.
            Self::Allocation(work)=>work.effective_wait().filter(|wait|!wait.is_zero()),_=>None}
    }
    pub fn route(&self)->Route {
match self {Self::MetadataSync(_)=>Route::MetadataSync,Self::NativeOperation(_)=>Route::NativeOperation,Self::Computation(_)=>Route::Computation,Self::Cleanup(_)=>Route::Cleanup,Self::Copy(plan)=>Route::Copy(CopyEndpoint::of(&plan.source),CopyEndpoint::of(&plan.target)),Self::TierGroup(work)=>Route::TierGroup(Some(TierGroupRoute {source:work.anchor.source.clone(),target:work.anchor.target.clone(),parameter:work.anchor.page.parameter.clone(),revision:work.anchor.page.revision.clone(),schema:work.anchor.page.schema.clone(),components:work.routes.len().max(work.merge.as_ref().map_or(0,|req|req.targets.len())),merge:work.merge.is_some()})),Self::Reshard(_)=>Route::Reshard,Self::Allocation(_)=>Route::Allocation,Self::PrepareAllocation(_)|Self::DeferredProducer(_)=>Route::PrepareAllocation,Self::Producer(_)=>Route::Producer,Self::ProducerGroup(_)=>Route::ProducerGroup,Self::Landing(_)|Self::Reader(_)|Self::RemoteSource(_)=>Route::Reader,Self::Prefix(_)|Self::Preload(_)|Self::PreloadSource(_)=>Route::Sequence,Self::Tensor(_)=>Route::Tensor}
    }
}

#[cfg(test)]
mod copy_route_tests {
    use super::*;
    #[test]
    fn copy_compatibility_keeps_peer_epoch_medium_and_device_boundaries() {
        use crate::memory::{Location,StorageMedium};
        let base=ReplicaKey {layout:"first".into(),location:Location {endpoint:"local".into(),epoch:1,
            pool:"first".into(),storage:StorageMedium::Device {device:0}}};
        let mut other=base.clone();other.layout="second".into();other.location.pool="second".into();
        assert!(CopyEndpoint::of(&base)==CopyEndpoint::of(&other));
        for location in [
            Location {endpoint:"peer".into(),..base.location.clone()},
            Location {epoch:2,..base.location.clone()},
            Location {storage:StorageMedium::Device {device:1},..base.location.clone()},
            Location {storage:StorageMedium::Host {numa:None,pinned:false},..base.location.clone()},
        ] {assert!(CopyEndpoint::of(&base)!=CopyEndpoint::of(&ReplicaKey {location,..base.clone()}));}
        let file=ReplicaKey {location:Location {storage:StorageMedium::File {volume:"ssd-a".into()},..base.location.clone()},..base.clone()};
        let mut other=file.clone();other.location.storage=StorageMedium::File {volume:"ssd-b".into()};
        assert!(CopyEndpoint::of(&file)!=CopyEndpoint::of(&other));
    }
}
