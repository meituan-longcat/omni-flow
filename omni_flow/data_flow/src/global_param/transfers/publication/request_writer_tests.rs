use super::*;
use crate::{Transport,global_param::{local_transport::LocalTransport,replicas::AllocationPlan},
    memory::{Completion,Location,StorageMedium,ImportedHostWrite}};
use std::{sync::Arc,time::{Instant,Duration}};

struct Fixture {
    backend:Arc<LocalTransport>, store:Arc<ReplicaStore>, scheduler:PhysicalTransfers,
    refs:Arc<GlobalRequestRefs>, owner:OwnerToken, target:ReplicaKey}
impl Fixture {
    fn new()->Self {Self::with_pages(4)}
    fn with_pages(pages:usize)->Self {Self::with_budget(pages,4096)}
    fn with_budget(pages:usize,max_active_bytes:usize)->Self {Self::with_managed_budget(pages,max_active_bytes,false)}
    fn with_managed_budget(pages:usize,max_active_bytes:usize,managed:bool)->Self {Self::with_record_limit(pages,max_active_bytes,managed,64)}
    fn with_record_limit(pages:usize,max_active_bytes:usize,managed:bool,max_records:usize)->Self {
        let backend=Arc::new(LocalTransport::default());
        let target=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"request".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        if managed {
            backend.register_master_backing(target.location.clone(),pages*2,8,crate::memory::PhysicalPoolConfig::Host,
                crate::memory::CopyBackingBinding {deployment_id:"d".into(),group_id:"g".into(),layout_id:"rows".into(),master_endpoint:"local".into(),master_epoch:1}).unwrap();
        } else {backend.register_location(target.location.clone(),pages*2,8).unwrap();}
        let store=Arc::new(ReplicaStore::new(backend.clone()));let refs=Arc::new(GlobalRequestRefs::new_with_reference_limit(1,(pages*2).max(64),(pages*2).max(32),store.clone()).unwrap());
        let scheduler=PhysicalTransfers::new(1,store.clone(),TransferLimits {workers:1,capacity:32,reserved_demand:1,max_records,max_active_bytes,aging_ms:100}).unwrap();
        let owner=scheduler.open_owner().unwrap();scheduler.bind_global_references(owner,refs.clone()).unwrap();
        scheduler.submit_allocation_request(owner,1,vec![(1,AllocationPlan {target:target.clone(),page_bytes:8,read_pages:vec![].into(),cow_sources:vec![],scratch_pages:pages, cow_copy_bytes: Vec::new()})],refs.clone()).unwrap();
        let f=Self {backend,store,scheduler,refs,owner,target};f.wait(1,|s|matches!(s,TransferStatus::Prepared {..}));f
    }
    fn wait(&self,operation:u64,ready:impl Fn(&TransferStatus)->bool) {
        let until=Instant::now()+Duration::from_secs(5);
        loop {
            let reports=self.scheduler.poll_request(self.owner,1).unwrap();
            if reports.iter().any(|r|r.operation==operation && ready(&r.status)) {
                self.scheduler.shared.state.lock().assert_execution_partition();return;
            }
            assert!(Instant::now()<until,"operation {operation}: {reports:?}");std::thread::yield_now();
        }
    }
    fn plan(&self,a:Vec<usize>,b:Vec<usize>)->ProducerPlan {
        ProducerPlan {allocation_operation:1,pages:vec![],ranks:vec![
            RankSelection {participant:RankComponent {rank:0,component:0},branch:0,indices:a},
            RankSelection {participant:RankComponent {rank:1,component:0},branch:0,indices:b}]}
    }
    fn attach(&self,operation:u64,rank:u32)->ImportedHostWrite {
        let (server,client)=UnixStream::pair().unwrap();
        let descriptor=self.scheduler.export_native_host(self.owner,1,operation,RankComponent {rank,component:0},server).unwrap();
        assert_eq!(descriptor.fence_protocol,1);assert!(descriptor.views.is_empty());
        unsafe {ImportedHostWrite::open(descriptor,client)}.unwrap()
    }
fn attach_native_producer(&self,operation:u64,rank:u32)->ImportedHostWrite {
    let (server,client)=UnixStream::pair().unwrap();
    let descriptor=self.scheduler.export_native_host(self.owner,1,operation,RankComponent {rank,component:0},server).unwrap();
    assert_eq!(descriptor.fence_protocol,0,"direct producer carries its original native grant protocol");
    assert!(!descriptor.views.is_empty(),"direct producer exposes its actual physical views");
    unsafe {ImportedHostWrite::open(descriptor,client)}.unwrap()
}
    fn writer(&self) {
        self.scheduler.submit_request_writer(self.owner,1,2,self.plan(vec![0,1],vec![2,3]),self.refs.clone(),false).unwrap();
    }
}
fn frozen_target(slot:LandingSlot)->FrozenLandingTarget {
    FrozenLandingTarget {slot,sources:vec![FrozenSourceIndex {source:0,range:0}],
        layout:serde_json::from_value(serde_json::json!({"version":2,"sub_axes":[["k"]],"slice_axes":[["v"]],
            "tensor":{"page_size":8,"mid_shape":[],"post_shape":[],"dtype":"u8","dummy_prefix_rows":0,"sliding_window":null},"codec":{"kind":"l1_block"}})).unwrap()}
}
fn page(id:u64)->PageIdentity {PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"k".into(),page_id:id}}

#[test]
fn completed_child_stays_parked_until_publication_or_transfer_seal() {
    for freeze in [false,true] {
        let f=Fixture::new();f.writer();let mut parent0=f.attach(2,0);let mut parent1=f.attach(2,1);
        f.scheduler.submit_publication_fence(f.owner,1,3,2,f.plan(vec![0],vec![2]),f.refs.clone(),false).unwrap();
        let mut first=f.attach(3,0);let mut second=f.attach(3,1);
        unsafe {first.close().unwrap();second.close().unwrap();}
        let (id,events)={let state=f.scheduler.shared.state.lock();
            let id=requests::operation_job(&state,f.owner,1,3).unwrap();
            (id,state.jobs[&id].pending.as_ref().unwrap().plan.native_events().unwrap())};
        let deadline=Instant::now()+Duration::from_secs(5);
        while !events.ready() {events.poll(false);assert!(Instant::now()<deadline);std::thread::yield_now();}
        native_ready::poll_ready(&f.scheduler.shared,[id].into_iter().collect(),false,&mut Default::default());
        {let state=f.scheduler.shared.state.lock();
            assert!(state.queue.native.contains(&id),"physical completion alone cannot make an unsealed producer executable");
            assert!(!state.queue.runnable.contains(&id));}
        if freeze {
            f.scheduler.seal_native_ranges_for_transfer(f.owner,1,3).unwrap();
            f.wait(3,|s|matches!(s,TransferStatus::NativeRangesFrozen {..}));
        }else{
            f.scheduler.seal_native_producer(f.owner,1,3,vec![page(30),page(31)]).unwrap();
            f.wait(3,|s|matches!(s,TransferStatus::NativeProduced {..}));
        }
        f.scheduler.seal_native_producer_subset(f.owner,1,2,vec![],vec![]).unwrap();
        unsafe {parent0.close().unwrap();parent1.close().unwrap();}
        f.wait(2,|s|matches!(s,TransferStatus::NativeProduced {..}));
        drop(events);
        f.scheduler.release_request(f.owner,1).unwrap();
        omni_native_runtime::task::block_on(f.scheduler.wait_request_released(f.owner,1)).unwrap();
        f.scheduler.close_owner(f.owner).unwrap();
        assert_eq!(f.refs.private_reserved_pages(),0);assert_eq!(f.refs.private_quarantined_pages(),0);
    }
}

#[test]
#[ignore="explicit completed-but-unsealed producer dispatch A/B; no model inference"]
fn completed_unsealed_dispatch_abba() {
    let f=Fixture::new();f.writer();let mut parent0=f.attach(2,0);let mut parent1=f.attach(2,1);
    let mut ids=Vec::new();
    for operation in 3..59 {
        f.scheduler.submit_publication_fence(f.owner,1,operation,2,f.plan(vec![0],vec![2]),f.refs.clone(),false).unwrap();
        let mut first=f.attach(operation,0);let mut second=f.attach(operation,1);
        unsafe {first.close().unwrap();second.close().unwrap();}
        let (id,events)={let state=f.scheduler.shared.state.lock();
            let id=requests::operation_job(&state,f.owner,1,operation).unwrap();
            (id,state.jobs[&id].pending.as_ref().unwrap().plan.native_events().unwrap())};
        let deadline=Instant::now()+Duration::from_secs(5);
        while !events.ready() {events.poll(false);assert!(Instant::now()<deadline);std::thread::yield_now();}
        native_ready::poll_ready(&f.scheduler.shared,[id].into_iter().collect(),false,&mut Default::default());ids.push(id);
    }
    {let mut state=f.scheduler.shared.state.lock();
        for parked in [false,true,true,false] {
            for &id in &ids {if parked {state.park_native(id);}else{state.clear_native(id);}}
            let begin=Instant::now();
            for _ in 0..2000 {assert!(std::hint::black_box(worker::candidates(&state,Instant::now(),100)).is_empty());}
            eprintln!("completed_unsealed jobs={} parked={parked} dispatch_ns={}",ids.len(),begin.elapsed().as_nanos()/2000);
        }
        for id in ids {state.park_native(id);}
    }
    unsafe {parent0.close().unwrap();parent1.close().unwrap();}
    f.scheduler.release_request(f.owner,1).unwrap();
    omni_native_runtime::task::block_on(f.scheduler.wait_request_released(f.owner,1)).unwrap();
    f.scheduler.close_owner(f.owner).unwrap();assert_eq!(f.refs.private_quarantined_pages(),0);
}

#[test]
fn request_writer_completion_fence_allows_original_master_copy_without_second_writer_pin() {
    let f=Fixture::with_managed_budget(4,4096,true);f.writer();
    let mut parent0=f.attach(2,0);let mut parent1=f.attach(2,1);
    let scope=f.scheduler.request_scopes(&[(f.owner,1)]).unwrap().remove(0);
    let allocation=f.refs.borrow_allocation(&scope,1).unwrap();let rows=allocation.allocations().unwrap().to_vec();
    let source_page=page(9);
    drop(omni_native_runtime::task::block_on(f.store.initialize(&source_page,&f.target,&[71;8])).unwrap());
    let source_scope=f.scheduler.request_scopes(&[(f.owner,2)]).unwrap().remove(0);
    f.refs.acquire_batch(&source_scope,&[(source_page.clone(),f.target.clone())]).unwrap();
    f.scheduler.submit_allocation_request(f.owner,2,vec![(10,AllocationPlan {target:f.target.clone(),page_bytes:8,
        read_pages:vec![source_page.clone()].into(),cow_sources:vec![],scratch_pages:0, cow_copy_bytes: Vec::new()})],f.refs.clone()).unwrap();
    omni_native_runtime::task::block_on(f.scheduler.wait_request_selected(f.owner,2,&[10])).unwrap();
    let source=f.refs.borrow_allocation_group(&source_scope,10).unwrap().retain_read_ranges(&[RankSelection {
        participant:RankComponent {rank:0,component:0},branch:0,indices:vec![0]}]).unwrap();
    let slots=[LandingSlot {participant:RankComponent {rank:0,component:0},branch:0,index:0,readonly:false}];
    let projected=f.scheduler.describe_request_landing_targets(f.owner,1,1,2,&slots,f.refs.clone()).unwrap();
    assert!(projected[0].allocation.matches(&rows[0]));
    struct LocalOnly;
    impl MasterCopyDispatch for LocalOnly {
        fn identity(&self)->Result<serde_json::Value> {Ok(serde_json::json!({"local_only":true}))}
        fn dispatch(&self,_batch:crate::memory::CopyMemberBatch)->std::pin::Pin<Box<dyn std::future::Future<Output=Completion>+Send+'_>> {
            Box::pin(async {panic!("master-local copy must not dispatch remotely")})
        }
    }
    let mut invalid=slots[0].clone();invalid.participant.rank=1;
    assert!(unsafe {f.scheduler.submit_writer_master_copy(f.owner,1,3,1,2,source.clone(),vec![0],vec![invalid],f.refs.clone(),Arc::new(LocalOnly))}.is_err());
    let mut invalid=slots[0].clone();invalid.index=1;
    assert!(unsafe {f.scheduler.submit_writer_master_copy(f.owner,1,3,1,2,source.clone(),vec![0],vec![invalid],f.refs.clone(),Arc::new(LocalOnly))}.is_err());
    let mut invalid=slots[0].clone();invalid.readonly=true;
    assert!(unsafe {f.scheduler.submit_writer_master_copy(f.owner,1,3,1,2,source.clone(),vec![0],vec![invalid],f.refs.clone(),Arc::new(LocalOnly))}.is_err());
    unsafe {f.scheduler.submit_writer_master_copy(f.owner,1,3,1,2,source.clone(),vec![0],slots.to_vec(),f.refs.clone(),Arc::new(LocalOnly))}.unwrap();
    f.wait(3,|status|matches!(status,TransferStatus::NativeOperation {..}));
    assert_eq!(f.backend.read_replica(&rows[0]).unwrap(),vec![71;8]);
    // Copy completion cannot publish a page or complete either original writer.
    assert_eq!(f.store.snapshot(&source_page).unwrap().len(),1);
    assert!(matches!(f.backend.write_replica(&rows[0],&[72;8]),Completion::Complete));
    unsafe {f.scheduler.submit_writer_master_copy(f.owner,1,3,1,2,source.clone(),vec![0],slots.to_vec(),f.refs.clone(),Arc::new(LocalOnly))}.unwrap();
    assert_eq!(f.backend.read_replica(&rows[0]).unwrap(),vec![72;8],"replay must not copy again");
    drop(source);
    f.scheduler.release_request(f.owner,2).unwrap();
    omni_native_runtime::task::block_on(f.scheduler.wait_request_released(f.owner,2)).unwrap();
    f.scheduler.cancel_request(f.owner,1).unwrap();
    assert!(!f.scheduler.release_request(f.owner,1).unwrap());
    unsafe {parent0.close().unwrap();parent1.close().unwrap();}drop(allocation);
    let deadline=Instant::now()+Duration::from_secs(5);
    while !f.scheduler.release_request(f.owner,1).unwrap() {assert!(Instant::now()<deadline);std::thread::yield_now();}
}

#[test]
fn request_landing_uses_original_writer_and_rejects_forged_coverage() {
    let f=Fixture::new();f.writer();let mut parent0=f.attach(2,0);let mut parent1=f.attach(2,1);
    let scope=f.scheduler.request_scopes(&[(f.owner,1)]).unwrap().remove(0);
    let allocation=f.refs.borrow_allocation(&scope,1).unwrap();
    let rows=allocation.allocations().unwrap().to_vec();
    let slot=LandingSlot {participant:RankComponent {rank:0,component:0},branch:0,index:1,readonly:false};
    let projected=f.scheduler.describe_request_landing_targets(f.owner,1,1,2,&[slot.clone()],f.refs.clone()).unwrap();
    assert!(projected[0].allocation.matches(&rows[1]));assert_eq!(projected[0].replica,f.target);
    assert!(f.scheduler.describe_request_landing_targets(f.owner,1,1,2,&[slot.clone(),slot.clone()],f.refs.clone()).is_err());
    let mut wrong=slot;wrong.participant.rank=1;
    assert!(f.scheduler.describe_request_landing_targets(f.owner,1,1,2,&[wrong],f.refs.clone()).is_err());
    let mut source=f.target.clone();source.location.pool="pd-source".into();
    f.backend.register_location(source.location.clone(),1,8).unwrap();
    let held=omni_native_runtime::task::block_on(f.store.initialize(&page(9),&source,&[91;8])).unwrap();
    let published=crate::global_param::metadata::redis::PublishedReplica::from_allocation(&source,held.allocation()).unwrap();
    let materializer=Arc::new(crate::service::remote::RemoteMaterializer::local(f.store.clone(),4096).unwrap());
    let plan=LandingPlan {allocation_operation:1,writer_operation:2,copies:vec![LandingCopy {
        page:page(9),sources:vec![published],participant:RankComponent {rank:0,component:0},
        branch:0,index:1,byte_offset:0,byte_length:8}]};
    let mut invalid=plan.clone();invalid.copies[0].participant.rank=1;
    assert!(f.scheduler.submit_request_landing(f.owner,1,3,invalid,f.refs.clone(),materializer.clone()).is_err());
    let mut invalid=plan.clone();invalid.copies[0].byte_length=7;
    assert!(f.scheduler.submit_request_landing(f.owner,1,3,invalid,f.refs.clone(),materializer.clone()).is_err());
    let mut invalid=plan.clone();invalid.writer_operation=1;
    assert!(f.scheduler.submit_request_landing(f.owner,1,3,invalid,f.refs.clone(),materializer.clone()).is_err());
    f.scheduler.submit_request_landing(f.owner,1,3,plan.clone(),f.refs.clone(),materializer.clone()).unwrap();
    f.wait(3,|status|matches!(status,TransferStatus::NativeRead {cancel_requested:false}));
    assert_eq!(f.backend.read_replica(&rows[1]).unwrap(),vec![91;8]);
    assert!(f.store.acquire(&page(9),&f.target).is_err(),"D landing must stay private");
    // Identical replay observes the original operation; it cannot issue IO
    // again after the model has begun updating its destination.
    assert!(matches!(f.backend.write_replica(&rows[1],&[92;8]),Completion::Complete));
    f.scheduler.submit_request_landing(f.owner,1,3,plan,f.refs.clone(),materializer).unwrap();
    assert_eq!(f.backend.read_replica(&rows[1]).unwrap(),vec![92;8]);
    assert_eq!(f.scheduler.retire_native_operations(f.owner,1,vec![3]).unwrap(),1);
    assert_eq!(f.scheduler.retire_native_operations(f.owner,1,vec![3]).unwrap(),0);
    assert!(f.scheduler.private_native_producer_retired(f.owner,1,3).is_err(),
        "a completed landing cannot stand in for its parent producer");
    f.scheduler.seal_native_producer_subset(f.owner,1,2,vec![],vec![]).unwrap();
    unsafe {parent0.close().unwrap();parent1.close().unwrap();}
    f.wait(2,|status|matches!(status,TransferStatus::NativeProduced {..}));
    drop(allocation);f.scheduler.close_owner(f.owner).unwrap();
    assert_eq!(f.refs.private_quarantined_pages(),0);
}

#[test]
fn request_landing_reports_budget_held_by_live_writer() {
    let f=Fixture::with_budget(4,32);f.writer();
    let mut parent0=f.attach(2,0);let mut parent1=f.attach(2,1);
    let mut source=f.target.clone();source.location.pool="pd-source".into();
    f.backend.register_location(source.location.clone(),1,8).unwrap();
    let held=omni_native_runtime::task::block_on(f.store.initialize(&page(9),&source,&[91;8])).unwrap();
    let published=crate::global_param::metadata::redis::PublishedReplica::from_allocation(&source,held.allocation()).unwrap();
    let materializer=Arc::new(crate::service::remote::RemoteMaterializer::local(f.store.clone(),4096).unwrap());
    f.scheduler.submit_request_landing(f.owner,1,3,LandingPlan {allocation_operation:1,writer_operation:2,copies:vec![LandingCopy {
        page:page(9),sources:vec![published],participant:RankComponent {rank:0,component:0},
        branch:0,index:1,byte_offset:0,byte_length:8}]},f.refs.clone(),materializer).unwrap();
    let status=f.scheduler.allocation_diagnostics();
    assert_eq!(status["active_bytes"],32);
    assert_eq!(status["max_active_bytes"],32);
    assert_eq!(status["available_bytes"],0);
    assert_eq!(status["pending_waits"]["active_byte_budget"],1);
    assert_eq!(status["pending_kinds"]["request_landing"],1);
    // A parked producer holds byte admission even with no executing worker.
    // Only its real completion releases that charge and permits landing IO.
    f.scheduler.seal_native_producer_subset(f.owner,1,2,vec![],vec![]).unwrap();
    unsafe {parent0.close().unwrap();parent1.close().unwrap();}
    f.wait(2,|status|matches!(status,TransferStatus::NativeProduced {..}));
    f.wait(3,|status|matches!(status,TransferStatus::NativeRead {cancel_requested:false}));
    assert!(f.scheduler.allocation_diagnostics()["pending_waits"].get("active_byte_budget").is_none());
    f.scheduler.close_owner(f.owner).unwrap();
    assert_eq!(f.refs.private_quarantined_pages(),0);
}

// A controllable native completion source tests the original reducer rather
// than treating cancellation/observer loss as evidence that DMA has stopped.
struct DelayedLanding {
    started:Arc<AtomicBool>, release:Arc<AtomicBool>, unknown:bool}
struct DelayedLandingIo {
    targets:crate::global_param::request_refs::RequestLandingTargets,
    release:Arc<AtomicBool>, unknown:bool, cancelled:bool}
impl SequenceMaterializer for DelayedLanding {
    fn prepare_frozen(self:Arc<Self>,scope:Arc<crate::lifecycle::RequestScope>,_sources:Vec<crate::service::remote::FrozenRemoteSelector>,_bindings:Vec<FrozenLandingTarget>,
        targets:crate::global_param::request_refs::RequestLandingTargets)->Result<PreparedMaterialization> {
        let bytes=targets.physical_targets().map(|(_,allocation)|allocation.bytes).sum();
        assert!(targets.targets().is_err(),"private receive must have no synthetic canonical page");
        Ok(PreparedMaterialization::new(bytes,Box::pin(async move {self.begin_into(scope,vec![],targets).await})))
    }
    fn begin(&self,_scope:Arc<crate::lifecycle::RequestScope>,_pages:Vec<SequencePageTarget>)
        ->sequence_materializer::MaterializerFuture<'_,Box<dyn SequenceMaterialization>> {
        Box::pin(async {Err(DataFlowError::Invalid("test requires original destinations".into()))})
    }
    fn begin_into(&self,_scope:Arc<crate::lifecycle::RequestScope>,_pages:Vec<SequencePageTarget>,
        mut targets:crate::global_param::request_refs::RequestLandingTargets)
        ->sequence_materializer::MaterializerFuture<'_,Box<dyn SequenceMaterialization>> {
        Box::pin(async move {
            targets.arm()?;
            self.started.store(true,Ordering::Release);
            Ok(Box::new(DelayedLandingIo {targets,release:self.release.clone(),unknown:self.unknown,cancelled:false}) as Box<dyn SequenceMaterialization>)
        })
    }
}
impl SequenceMaterialization for DelayedLandingIo {
    fn cancel(&mut self) {self.cancelled=true;}
    fn poll(&mut self)->std::task::Poll<crate::memory::ReadOutcome> {
        use crate::memory::ReadOutcome;
        if !self.release.load(Ordering::Acquire) {return std::task::Poll::Pending;}
        if self.unknown {return std::task::Poll::Ready(ReadOutcome::Unknown("unconfirmed native receive".into()));}
        self.targets.fenced();
        std::task::Poll::Ready(if self.cancelled {ReadOutcome::Cancelled} else {ReadOutcome::Complete})
    }
    fn finish(&mut self)->sequence_materializer::MaterializerFuture<'_,()> {
        Box::pin(async move {self.targets.finish()})
    }
}
#[test]
fn request_landing_cancel_waits_for_original_io_and_unknown_stays_quarantined() {
    run_landing_cancel(false);
}
#[test]
fn frozen_preparation_waits_for_admission_and_cancels_without_starting_io() {
    let f=Fixture::with_budget(4,32);f.writer();let mut parent0=f.attach(2,0);let mut parent1=f.attach(2,1);
    let scope=f.scheduler.request_scopes(&[(f.owner,1)]).unwrap().remove(0);
    let allocation=f.refs.borrow_allocation(&scope,1).unwrap();
    let physical=allocation.allocations().unwrap()[0].clone();drop(allocation);
    let source=crate::service::remote::FrozenRemoteSelector {components:None,owner:f.owner,request:1,operation:99,ranges:vec![
        crate::service::remote::FrozenRangeDescriptor {participant:RankComponent {rank:0,component:0},branch:0,index:0,
            canonical_position:None,immutable_identity:None,replica:f.target.clone(),allocation:TensorAllocationDescriptor {
                location:physical.location,slot:physical.slot,generation:physical.generation,bytes:physical.bytes}}]};
    let started=Arc::new(AtomicBool::new(false));
    let materializer=Arc::new(DelayedLanding {started:started.clone(),release:Arc::new(AtomicBool::new(false)),unknown:false});
    f.scheduler.submit_frozen_request_landing(f.owner,1,3,FrozenLandingPlan {allocation_operation:1,writer_operation:2,
        sources:vec![source],targets:vec![frozen_target(LandingSlot {
            participant:RankComponent {rank:0,component:0},branch:0,index:1,readonly:false})]},f.refs.clone(),materializer).unwrap();
    assert_eq!(f.scheduler.allocation_diagnostics()["pending_waits"]["active_byte_budget"],1);
    assert!(!started.load(Ordering::Acquire),"preparing an owned future must not submit IO");
    f.scheduler.cancel_request(f.owner,1).unwrap();
    unsafe {parent0.close().unwrap();parent1.close().unwrap();}
    f.wait(3,|status|matches!(status,TransferStatus::Cancelled));
    f.scheduler.close_owner(f.owner).unwrap();
    assert!(!started.load(Ordering::Acquire),"cancelled queued work must never start IO");
    let deadline=Instant::now()+Duration::from_secs(5);
    while f.refs.private_reserved_pages()!=0 {
        assert!(Instant::now()<deadline,"cancelled unpolled future retained original slots");
        std::thread::yield_now();
    }
    assert_eq!(f.refs.private_quarantined_pages(),0);
}
#[test]
fn frozen_landing_cancel_waits_for_original_io_and_unknown_stays_quarantined() {
    run_landing_cancel(true);
}
fn run_landing_cancel(frozen:bool) {
    for unknown in [false,true] {
        let f=Fixture::new();f.writer();let mut parent0=f.attach(2,0);let mut parent1=f.attach(2,1);
        let scope=f.scheduler.request_scopes(&[(f.owner,1)]).unwrap().remove(0);
        let allocation=f.refs.borrow_allocation(&scope,1).unwrap();
        let rows=allocation.allocations().unwrap().to_vec();drop(allocation);
        let source=crate::global_param::metadata::redis::PublishedReplica::from_allocation(&f.target,&rows[0]).unwrap();
        let started=Arc::new(AtomicBool::new(false));let release=Arc::new(AtomicBool::new(false));
        let materializer=Arc::new(DelayedLanding {started:started.clone(),release:release.clone(),unknown});
        if frozen {
            let allocation=&rows[0];
            let source=crate::service::remote::FrozenRemoteSelector {components:None,owner:f.owner,request:1,operation:99,ranges:vec![
                crate::service::remote::FrozenRangeDescriptor {participant:RankComponent {rank:0,component:0},branch:0,index:0,canonical_position:None,immutable_identity:None,
                    replica:f.target.clone(),allocation:TensorAllocationDescriptor {location:allocation.location.clone(),slot:allocation.slot,
                        generation:allocation.generation,bytes:allocation.bytes}}]};
            f.scheduler.submit_frozen_request_landing(f.owner,1,3,FrozenLandingPlan {allocation_operation:1,writer_operation:2,
                sources:vec![source],targets:vec![frozen_target(LandingSlot {participant:RankComponent {rank:0,component:0},branch:0,index:1,readonly:false})]},f.refs.clone(),materializer).unwrap();
        } else {
            f.scheduler.submit_request_landing(f.owner,1,3,LandingPlan {allocation_operation:1,writer_operation:2,
                copies:vec![LandingCopy {page:page(9),sources:vec![source],participant:RankComponent {rank:0,component:0},
                    branch:0,index:1,byte_offset:0,byte_length:8}]},f.refs.clone(),materializer).unwrap();
        }
        let deadline=Instant::now()+Duration::from_secs(5);
        while !started.load(Ordering::Acquire) {assert!(Instant::now()<deadline);std::thread::yield_now();}
        f.scheduler.cancel_request(f.owner,1).unwrap();
        unsafe {parent0.close().unwrap();parent1.close().unwrap();}
        f.wait(2,|s|matches!(s,TransferStatus::Cancelled));
        let pending=f.scheduler.poll_request_selected(f.owner,1,Some(&[3])).unwrap();
        assert!(!pending[0].status.has_result(),"writer drain cannot replace the receive IO fence");
        assert!(f.backend.free_replicas(&rows).is_err(),"cancelled destinations remain physically retained");
        release.store(true,Ordering::Release);
        f.wait(3,|s|if unknown {matches!(s,TransferStatus::Failed {quarantined:true,..})} else {matches!(s,TransferStatus::Cancelled)});
        f.scheduler.close_owner(f.owner).unwrap();
        if unknown {
            assert!(f.backend.free_replicas(&rows).is_err(),"unknown receive must not return target slots");
            assert!(f.refs.private_reserved_pages()>0 || f.refs.private_quarantined_pages()>0);
        } else {
            let deadline=Instant::now()+Duration::from_secs(5);
            while f.refs.private_reserved_pages()!=0 {assert!(Instant::now()<deadline,"confirmed receive did not release original allocation");std::thread::yield_now();}
            assert_eq!(f.refs.private_quarantined_pages(),0);
        }
    }
}

#[test]
fn private_transfer_freeze_is_distinct_from_cache_publication_and_empty_completion() {
    let f=Fixture::new();f.writer();let mut parent0=f.attach(2,0);let mut parent1=f.attach(2,1);
    assert!(f.scheduler.seal_native_ranges_for_transfer(f.owner,1,2).is_err(),"cannot convert whole-request writer into a child snapshot");
    f.scheduler.submit_publication_fence(f.owner,1,3,2,f.plan(vec![0],vec![2]),f.refs.clone(),false).unwrap();
    let mut first=f.attach(3,0);let mut second=f.attach(3,1);
    f.scheduler.seal_native_ranges_for_transfer(f.owner,1,3).unwrap();
    assert!(f.scheduler.borrow_native_frozen_ranges(f.owner,1,3).is_err());
    unsafe {first.close().unwrap();}
    assert!(f.scheduler.borrow_native_frozen_ranges(f.owner,1,3).is_err());
    unsafe {second.close().unwrap();}
    f.wait(3,|s|matches!(s,TransferStatus::NativeRangesFrozen {ranges,cancel_requested:false} if ranges.len()==2));
    f.scheduler.seal_native_ranges_for_transfer(f.owner,1,3).unwrap();
    assert!(f.scheduler.borrow_native_produced(f.owner,1,3).is_err(),"private frozen bytes are not published pages");
    assert!(f.scheduler.seal_native_producer_subset(f.owner,1,3,vec![],vec![]).is_err());
    let frozen=f.scheduler.borrow_native_frozen_ranges(f.owner,1,3).unwrap();
    assert_eq!(frozen.row(0).unwrap().index,0);assert_eq!(frozen.row(1).unwrap().index,2);
    let mut read=frozen.retain(&[1]).unwrap();read.arm().unwrap();
    let physical=read.rows().next().unwrap().allocation.clone();
    assert_eq!(f.scheduler.retire_native_operations(f.owner,1,vec![3]).unwrap(),1);
    assert!(f.scheduler.private_native_producer_retired(f.owner,1,3).is_err(),"frozen receipt is not ordinary empty completion");
    assert!(f.backend.free_replicas(&[physical.clone()]).is_err());
    // An ordinary child with no published pages cannot later become readable.
    f.scheduler.submit_publication_fence(f.owner,1,4,2,f.plan(vec![1],vec![3]),f.refs.clone(),false).unwrap();
    let mut empty0=f.attach(4,0);let mut empty1=f.attach(4,1);
    f.scheduler.seal_native_producer_subset(f.owner,1,4,vec![],vec![]).unwrap();
    unsafe {empty0.close().unwrap();empty1.close().unwrap();}
    f.wait(4,|s|matches!(s,TransferStatus::NativeProduced {pages,..} if pages.is_empty()));
    assert!(f.scheduler.seal_native_ranges_for_transfer(f.owner,1,4).is_err());
    f.scheduler.seal_native_producer_subset(f.owner,1,2,vec![],vec![]).unwrap();
    unsafe {parent0.close().unwrap();parent1.close().unwrap();}
    f.wait(2,|s|matches!(s,TransferStatus::NativeProduced {..}));
    // The synchronous native Host read below is its actual completion proof.
    f.backend.read_replica(&physical).unwrap();read.fenced();drop(read);drop(frozen);
    f.scheduler.close_owner(f.owner).unwrap();
    let deadline=Instant::now()+Duration::from_secs(5);
    while f.refs.private_reserved_pages()!=0 {assert!(Instant::now()<deadline);std::thread::yield_now();}
    assert_eq!(f.refs.private_quarantined_pages(),0);
}

#[test]
fn producer_receipt_preserves_empty_allocation_members_and_selected_page_order() {
    let f=Fixture::new();f.writer();let mut first=f.attach(2,0);let mut second=f.attach(2,1);
    // Publish only a selected row from the second member. The first member
    // remains part of the original writer even though it has no published row.
    f.scheduler.seal_native_producer_subset(f.owner,1,2,vec![page(9)],vec![3]).unwrap();
    unsafe {first.close().unwrap();second.close().unwrap();}
    f.wait(2,|s|matches!(s,TransferStatus::NativeProduced {..}));
    let full=f.scheduler.poll_request_selected(f.owner,1,Some(&[2])).unwrap();
    let TransferStatus::NativeProduced {pages,allocation_operation,allocation_members,..}=&full[0].status else {panic!("missing producer receipt")};
    assert_eq!(*allocation_operation,1);
    assert_eq!(pages.len(),1);assert_eq!(pages[0].page,page(9));
    assert_eq!(allocation_members.len(),2);
    assert_eq!(allocation_members[0].participant,RankComponent {rank:0,component:0});
    assert!(allocation_members[0].page_indices.is_empty());
    assert_eq!(allocation_members[1].participant,RankComponent {rank:1,component:0});
    assert_eq!(allocation_members[1].page_indices,vec![0]);
    assert!(allocation_members.iter().all(|member|member.replica==f.target));
    let receipt=serde_json::to_value(&full[0].status).unwrap();
    let declared=[RankComponent {rank:0,component:0},RankComponent {rank:1,component:0}];
    let project=|receipt:&serde_json::Value|crate::sdk::preload::produced_source_assignments(f.owner,1,2,&declared,receipt);
    let projected=project(&receipt).unwrap();
    assert_eq!(projected.len(),2);assert!(projected[0].1.pages.is_empty());
    assert_eq!(projected[1].1.pages,vec![page(9)]);
    assert_ne!(projected[0].1.source.participant,projected[1].1.source.participant);
    for case in 0..6 {
        let mut bad=receipt.clone();
        match case {
            0=>{bad["allocation_members"].as_array_mut().unwrap().remove(0);},
            1=>bad["allocation_members"][1]["participant"]=bad["allocation_members"][0]["participant"].clone(),
            2=>bad["allocation_members"][0]["page_indices"]=serde_json::json!([0]),
            3=>bad["allocation_members"][1]["page_indices"]=serde_json::json!([]),
            4=>bad["pages"][0]["replica"]["location"]["epoch"]=serde_json::json!(99),
            _=>bad["cancel_requested"]=serde_json::json!(true)}
        assert!(project(&bad).is_err(),"invalid full producer projection {case}");
    }
    let mut other=receipt.clone();
    for member in other["allocation_members"].as_array_mut().unwrap() {
        member["replica"]["location"]["endpoint"]=serde_json::json!("another-MM");
    }
    other["pages"][0]["replica"]["location"]["endpoint"]=serde_json::json!("another-MM");
    assert_ne!(project(&other).unwrap()[0].1.source.participant,projected[0].1.source.participant);
    let proof=f.scheduler.borrow_native_produced(f.owner,1,2).unwrap();
    assert_eq!(proof.allocation_operation().unwrap(),1);
    assert_eq!(proof.allocated_members().unwrap().len(),2);
    assert!(proof.allocated_member_pages(RankComponent {rank:0,component:0}).unwrap().is_empty());
    assert_eq!(proof.allocated_member_pages(RankComponent {rank:1,component:0}).unwrap(),vec![page(9)]);
    assert!(proof.preload_member_sources(declared[0]).unwrap().is_empty());
    let sources=proof.preload_member_sources(declared[1]).unwrap();
    assert_eq!(sources.len(),1);
    let (_,replica,allocation)=&proof.rows[0];
    assert_eq!(sources[&page(9)],vec![crate::global_param::metadata::redis::PublishedReplica::from_allocation(replica,allocation).unwrap()]);
    assert!(proof.preload_member_sources(RankComponent {rank:2,component:0}).is_err());
    let producer=crate::global_param::transfers::PreloadProducer {request:1,operation:2,allocation_operation:1,group_operation:None,
        participant:RankComponent {rank:1,component:0}};
    let assignment=crate::global_param::transfers::PreloadSourceAssignment {
        source:crate::global_param::transfers::PreloadSourceMember {participant:"member".into(),provider:"local".into(),epoch:1},
        pages:vec![page(9)]};
    proof.validate_preload_projection(&producer,&assignment).unwrap();
    for index in 0..5 {
        let mut bad_producer=producer.clone();let mut bad_assignment=assignment.clone();
        match index {0=>bad_producer.allocation_operation=99,1=>bad_producer.request=99,
            2=>bad_assignment.pages=vec![page(10)],3=>bad_assignment.source.epoch=2,
            _=>bad_assignment.source.provider="another-provider".into()}
        assert!(proof.validate_preload_projection(&bad_producer,&bad_assignment).is_err());
    }
    let mut empty_producer=producer.clone();empty_producer.participant.rank=0;
    let mut empty_assignment=assignment.clone();empty_assignment.pages.clear();
    proof.validate_preload_projection(&empty_producer,&empty_assignment).unwrap();
    assert!(proof.validate_preload_projection(&empty_producer,&assignment).is_err());
    f.scheduler.begin_request_children(f.owner,1,&[(10,"session".into())]).unwrap();
    let retained=f.scheduler.borrow_preload_producer(f.owner,10,"session",&producer,&assignment).unwrap();
    assert!(Arc::ptr_eq(&retained,&proof));
    assert!(f.scheduler.borrow_preload_producer(f.owner,1,"session",&producer,&assignment).is_err());
    assert!(f.scheduler.borrow_preload_producer(f.owner,11,"session",&producer,&assignment).is_err());
    assert!(f.scheduler.borrow_preload_producer(f.owner,10,"other-session",&producer,&assignment).is_err());
    let mut wrong=producer.clone();wrong.operation=1;
    assert!(f.scheduler.borrow_preload_producer(f.owner,10,"session",&wrong,&assignment).is_err());
    drop(retained);
    let compact=f.scheduler.poll_request_projection(f.owner,1,Some(&[2]),true).unwrap();
    let wire=serde_json::to_value(&compact[0].status).unwrap();
    assert_eq!(wire["page_count"],1);assert!(wire.get("allocation_members").is_none());
    f.scheduler.cancel_request(f.owner,1).unwrap();
    assert!(proof.allocation_operation().is_err());
    assert!(proof.allocated_members().is_err());
    assert!(proof.preload_member_sources(declared[1]).is_err());
    assert!(proof.validate_preload_projection(&producer,&assignment).is_err());
    assert!(f.scheduler.borrow_preload_producer(f.owner,10,"session",&producer,&assignment).is_err());
    drop(proof);
    f.scheduler.close_owner(f.owner).unwrap();
}

#[test]
fn request_writer_publishes_twice_while_original_reservation_stays_live() {
    let f=Fixture::new();f.writer();let mut parent0=f.attach(2,0);let mut parent1=f.attach(2,1);
    let scope=f.scheduler.request_scopes(&[(f.owner,1)]).unwrap().remove(0);
    let allocation=f.refs.borrow_allocation(&scope,1).unwrap();let rows=allocation.allocations().unwrap().to_vec();
    for (operation,a,b) in [(3,0,2),(4,1,3)] {
        for index in [a,b] {assert!(matches!(f.backend.write_replica(&rows[index],&[index as u8+1;8]),Completion::Complete));}
        f.scheduler.submit_publication_fence(f.owner,1,operation,2,f.plan(vec![a],vec![b]),f.refs.clone(),false).unwrap();
        let mut first=f.attach(operation,0);let mut second=f.attach(operation,1);
        f.scheduler.seal_native_producer(f.owner,1,operation,vec![page(a as u64+1),page(b as u64+1)]).unwrap();
        unsafe {first.close().unwrap();}
        assert!(!f.scheduler.poll_request(f.owner,1).unwrap().iter().any(|r|r.operation==operation && matches!(r.status,TransferStatus::NativeProduced {..})));
        let pending=f.scheduler.poll_request_projection(f.owner,1,Some(&[operation]),true).unwrap();
        assert!(!pending[0].status.has_result(),"compact receipt cannot bypass the second rank fence");
        unsafe {second.close().unwrap();}
        f.wait(operation,|s|matches!(s,TransferStatus::NativeProduced {..}));
        let compact=omni_native_runtime::task::block_on(
            f.scheduler.wait_request_projection(f.owner,1,&[operation],true)).unwrap();
        assert!(matches!(compact[0].status,TransferStatus::NativeProducedSummary {page_count:2,cancel_requested:false}));
        let wire=serde_json::to_value(&compact[0].status).unwrap();
        assert_eq!(wire["state"],"native_produced");assert_eq!(wire["page_count"],2);
        assert!(wire.get("pages").is_none());
        let full=f.scheduler.poll_request_selected(f.owner,1,Some(&[operation])).unwrap();
        assert!(matches!(&full[0].status,TransferStatus::NativeProduced {pages,..} if pages.len()==2));
        let proof=f.scheduler.borrow_native_produced(f.owner,1,operation).unwrap();
        assert_eq!(proof.allocation_operation().unwrap(),1,"publication children retain the original reservation identity");
        for index in [a,b] {assert_eq!(f.store.acquire(&page(index as u64+1),&f.target).unwrap().read().unwrap(),vec![index as u8+1;8]);}
        assert!(f.backend.free_replicas(&rows).is_err(),"request reservation must survive partial publication");
    }
    assert_eq!(f.store.acquire(&page(1),&f.target).unwrap().read().unwrap(),vec![1;8]);
    f.scheduler.seal_native_producer_subset(f.owner,1,2,vec![],vec![]).unwrap();
    unsafe {parent0.close().unwrap();parent1.close().unwrap();}
    f.wait(2,|s|matches!(s,TransferStatus::NativeProduced {..}));
    let full=f.scheduler.poll_request_selected(f.owner,1,Some(&[2])).unwrap();
    let TransferStatus::NativeProduced {pages,allocation_members,..}=&full[0].status else {panic!("missing empty producer receipt")};
    assert!(pages.is_empty());
    assert_eq!(allocation_members.len(),2);
    assert!(allocation_members.iter().all(|member|member.page_indices.is_empty() && member.replica==f.target));
    drop(allocation);f.scheduler.close_owner(f.owner).unwrap();
    assert_eq!(f.refs.private_quarantined_pages(),0);
}
#[test]
fn publication_fence_cannot_expand_or_impersonate_the_request_writer() {
    let f=Fixture::new();f.writer();
    for plan in [f.plan(vec![2],vec![3]),f.plan(vec![0],vec![0])] {
        assert!(f.scheduler.submit_publication_fence(f.owner,1,3,2,plan,f.refs.clone(),false).is_err());
    }
    assert!(f.scheduler.submit_publication_fence(f.owner,1,3,1,f.plan(vec![0],vec![2]),f.refs.clone(),false).is_err());
    assert!(f.scheduler.submit_publication_fence(f.owner,1,3,2,f.plan(vec![0],vec![2]),f.refs.clone(),true).is_err());
    f.scheduler.cancel_request(f.owner,1).unwrap();
    f.scheduler.close_owner(f.owner).unwrap();
}

#[test]
fn distributed_child_validation_uses_original_parent_and_exact_participants() {
    let f=Fixture::new();f.writer();
    f.scheduler.submit_request_writer(f.owner,1,4,f.plan(vec![0,1],vec![2,3]),f.refs.clone(),false).unwrap();
    f.scheduler.submit_publication_fence(f.owner,1,3,2,f.plan(vec![0],vec![2]),f.refs.clone(),false).unwrap();
    let participants=vec![RankComponent {rank:0,component:0},RankComponent {rank:1,component:0}];
    f.scheduler.validate_publication_fence(f.owner,1,1,2,3,&participants).unwrap();
    assert!(f.scheduler.validate_publication_fence(f.owner,1,1,4,3,&participants).is_err());
    assert!(f.scheduler.validate_publication_fence(f.owner,1,1,2,4,&participants).is_err());
    assert!(f.scheduler.validate_publication_fence(f.owner,1,7,2,3,&participants).is_err());
    assert!(f.scheduler.validate_publication_fence(f.owner,1,1,2,3,&participants[..1]).is_err());
    assert!(f.scheduler.validate_publication_fence(f.owner,1,1,2,3,&[participants[0],participants[0]]).is_err());
    let mut first=f.attach(3,0);let mut second=f.attach(3,1);
    f.scheduler.seal_native_producer_subset(f.owner,1,3,vec![],vec![]).unwrap();
    unsafe {first.close().unwrap();second.close().unwrap();}
    f.wait(3,|status|matches!(status,TransferStatus::NativeProduced {..}));
    f.scheduler.retire_native_operations(f.owner,1,vec![3]).unwrap();
    assert!(f.scheduler.validate_publication_fence(f.owner,1,1,2,3,&participants).is_err());
    f.scheduler.cancel_request(f.owner,1).unwrap();
    f.scheduler.close_owner(f.owner).unwrap();
}

#[test]
fn distributed_child_cancelled_receipt_does_not_retire_parent_writer() {
    let f=Fixture::new();f.writer();
    let mut parent0=f.attach(2,0);let mut parent1=f.attach(2,1);
    f.scheduler.submit_publication_fence(f.owner,1,3,2,f.plan(vec![0],vec![2]),f.refs.clone(),false).unwrap();
    let mut child0=f.attach(3,0);
    f.scheduler.cancel_request(f.owner,1).unwrap();
    assert!(f.scheduler.retire_native_operations(f.owner,1,vec![3]).is_err());
    unsafe {child0.close().unwrap();}
    f.wait(3,|status|matches!(status,TransferStatus::Cancelled));
    // A cancelled child is physically drained, never a successful private ACK.
    assert!(f.scheduler.retire_native_operations(f.owner,1,vec![3]).is_err());
    assert!(!f.scheduler.private_native_producer_retired(f.owner,1,3).unwrap());
    assert!(f.scheduler.retire_native_operations(f.owner,1,vec![2]).is_err());
    assert_eq!(f.refs.private_reserved_pages(),4);
    unsafe {parent0.close().unwrap();parent1.close().unwrap();}
    f.wait(2,|status|matches!(status,TransferStatus::Cancelled));
    f.scheduler.close_owner(f.owner).unwrap();
    assert_eq!(f.refs.private_quarantined_pages(),0);
}

#[test]
fn distributed_child_unknown_channel_never_becomes_frozen_source() {
    let f=Fixture::new();f.writer();
    f.scheduler.submit_publication_fence(f.owner,1,3,2,f.plan(vec![0],vec![2]),f.refs.clone(),false).unwrap();
    let (server,client)=UnixStream::pair().unwrap();
    f.scheduler.export_native_host(f.owner,1,3,RankComponent {rank:0,component:0},server).unwrap();
    let mut healthy=f.attach(3,1);
    f.scheduler.seal_native_ranges_for_transfer(f.owner,1,3).unwrap();
    drop(client); // Real exported producer channel disappears without a fence.
    f.scheduler.cancel_request(f.owner,1).unwrap();
    assert!(!f.scheduler.poll_request(f.owner,1).unwrap().iter().any(|report|
        report.operation==3 && matches!(report.status,TransferStatus::Failed {..})),
        "lost rank cannot abandon the other rank's physical completion");
    unsafe {healthy.close().unwrap();}
    f.wait(3,|status|matches!(status,TransferStatus::Failed {quarantined:true,..}));
    assert!(f.scheduler.borrow_native_frozen_ranges(f.owner,1,3).is_err());
    assert!(f.scheduler.retire_native_operations(f.owner,1,vec![3]).is_err());
    assert_eq!(f.backend.pool_usage(&f.target.location).unwrap().available,4,
        "unknown exported IO must retain all original private slots");
    f.scheduler.close_owner(f.owner).unwrap();
    assert_eq!(f.refs.private_reserved_pages(),4);
}

#[test]
fn request_writer_groups_channels_but_preserves_every_logical_range() {
    let f=Fixture::new();
    let a=RankComponent {rank:0,component:0};let b=RankComponent {rank:0,component:1};
    let c=RankComponent {rank:1,component:0};
    let ranks=vec![RankSelection {participant:a,branch:0,indices:vec![0]},
        RankSelection {participant:b,branch:0,indices:vec![1]},
        RankSelection {participant:c,branch:0,indices:vec![2,3]}];
    f.scheduler.submit_request_writer(f.owner,1,2,ProducerPlan {allocation_operation:1,ranks,pages:vec![]},f.refs.clone(),false).unwrap();
    assert_eq!(f.scheduler.producer_participants(f.owner,1,2).unwrap(),vec![a,c]);
    let (server,_client)=UnixStream::pair().unwrap();
    assert!(f.scheduler.export_native_host(f.owner,1,2,b,server).is_err(),"a grouped logical member must not obtain a second channel");
    let mut first=f.attach(2,0);let mut second=f.attach(2,1);
    let scope=f.scheduler.request_scopes(&[(f.owner,1)]).unwrap().remove(0);
    let allocation=f.refs.borrow_allocation(&scope,1).unwrap();let rows=allocation.allocations().unwrap().to_vec();
    assert!(matches!(f.backend.write_replica(&rows[1],&[17;8]),Completion::Complete));
    // Publication authority still includes the non-canonical component.
    f.scheduler.submit_publication_fence(f.owner,1,3,2,ProducerPlan {allocation_operation:1,
        ranks:vec![RankSelection {participant:b,branch:0,indices:vec![1]}],pages:vec![]},f.refs.clone(),false).unwrap();
    let (server,client)=UnixStream::pair().unwrap();
    let descriptor=f.scheduler.export_native_host(f.owner,1,3,b,server).unwrap();
    let mut publication=unsafe {ImportedHostWrite::open(descriptor,client)}.unwrap();
    f.scheduler.seal_native_producer(f.owner,1,3,vec![page(17)]).unwrap();
    unsafe {publication.close().unwrap();}
    f.wait(3,|s|matches!(s,TransferStatus::NativeProduced {..}));
    assert_eq!(f.store.acquire(&page(17),&f.target).unwrap().read().unwrap(),vec![17;8]);
    assert!(f.backend.free_replicas(&rows).is_err(),"publication cannot retire the parent retention");
    f.scheduler.seal_native_producer_subset(f.owner,1,2,vec![],vec![]).unwrap();
    unsafe {first.close().unwrap();}
    assert!(!f.scheduler.poll_request(f.owner,1).unwrap().iter().any(|r|r.operation==2 && matches!(r.status,TransferStatus::NativeProduced {..})));
    unsafe {second.close().unwrap();}
    f.wait(2,|s|matches!(s,TransferStatus::NativeProduced {..}));
    drop(allocation);f.scheduler.close_owner(f.owner).unwrap();
    assert_eq!(f.refs.private_quarantined_pages(),0);
}

#[test]
fn cancelled_grouped_writer_drains_other_rank_before_releasing_all_ranges() {
    let f=Fixture::new();
    let mut plan=f.plan(vec![0],vec![2,3]);
    plan.ranks.push(RankSelection {participant:RankComponent {rank:0,component:1},branch:0,indices:vec![1]});
    f.scheduler.submit_request_writer(f.owner,1,2,plan,f.refs.clone(),false).unwrap();
    let mut first=f.attach(2,0);let mut second=f.attach(2,1);
    f.scheduler.cancel_request(f.owner,1).unwrap();
    unsafe {first.close().unwrap();}
    assert!(!f.scheduler.poll_request(f.owner,1).unwrap().iter().any(|r|r.operation==2 && matches!(r.status,TransferStatus::Cancelled)));
    unsafe {second.close().unwrap();}
    f.wait(2,|s|matches!(s,TransferStatus::Cancelled));
    f.scheduler.close_owner(f.owner).unwrap();
    assert_eq!(f.refs.private_quarantined_pages(),0);
}

#[test]
fn lost_grouped_channel_quarantines_all_its_ranges_but_drains_other_rank() {
    let f=Fixture::new();let mut plan=f.plan(vec![0],vec![2,3]);
    plan.ranks.push(RankSelection {participant:RankComponent {rank:0,component:1},branch:0,indices:vec![1]});
    f.scheduler.submit_request_writer(f.owner,1,2,plan,f.refs.clone(),false).unwrap();
    let scope=f.scheduler.request_scopes(&[(f.owner,1)]).unwrap().remove(0);
    let allocation=f.refs.borrow_allocation(&scope,1).unwrap();
    let rows=allocation.allocations().unwrap().to_vec();drop(allocation);
    let (server,client)=UnixStream::pair().unwrap();
    f.scheduler.export_native_host(f.owner,1,2,RankComponent {rank:0,component:0},server).unwrap();
    let mut healthy=f.attach(2,1);
    drop(client); // No Host close proof for either range in rank 0's group.
    f.scheduler.cancel_request(f.owner,1).unwrap();
    assert!(!f.scheduler.poll_request(f.owner,1).unwrap().iter().any(|r|r.operation==2 && matches!(r.status,TransferStatus::Failed {..})),
        "an unknown rank cannot abandon a different rank's physical drain");
    unsafe {healthy.close().unwrap();}
    f.wait(2,|s|matches!(s,TransferStatus::Failed {quarantined:true,..}));
    f.scheduler.close_owner(f.owner).unwrap();
    // Quarantined work retains the canonical reservation rather than dropping
    // its owner. Neither request cancellation nor peer EOF makes it reusable.
    assert_eq!(f.refs.private_reserved_pages(),4);
    assert!(f.backend.free_replicas(&rows).is_err());
}

#[test]
#[ignore = "local receipt projection benchmark; run separately from model CI"]
fn completed_receipt_projection_preserves_count_without_descriptors() {
    let f=Fixture::with_pages(256);
    let plan=||f.plan((0..128).collect(),(128..256).collect());
    f.scheduler.submit_request_writer(f.owner,1,2,plan(),f.refs.clone(),false).unwrap();
    let mut parent0=f.attach(2,0);let mut parent1=f.attach(2,1);
    let scope=f.scheduler.request_scopes(&[(f.owner,1)]).unwrap().remove(0);
    let allocation=f.refs.borrow_allocation(&scope,1).unwrap();
    for row in allocation.allocations().unwrap() {
        assert!(matches!(f.backend.write_replica(row,&[7;8]),Completion::Complete));
    }
    f.scheduler.submit_publication_fence(f.owner,1,3,2,plan(),f.refs.clone(),false).unwrap();
    let mut first=f.attach(3,0);let mut second=f.attach(3,1);
    f.scheduler.seal_native_producer(f.owner,1,3,(1..=256).map(page).collect()).unwrap();
    unsafe {first.close().unwrap();second.close().unwrap();}
    f.wait(3,|s|matches!(s,TransferStatus::NativeProduced {..}));
    for trial in 0..3 {for compact in [false,true] {
        let begin=Instant::now();let mut bytes=0;
        for _ in 0..128 {
            let reports=f.scheduler.poll_request_projection(f.owner,1,Some(&[3]),compact).unwrap();
            let wire=serde_json::to_vec(&reports).unwrap();bytes+=std::hint::black_box(wire.len());
            assert!(matches!(&reports[0].status,TransferStatus::NativeProduced {pages,..} if pages.len()==256)
                || matches!(reports[0].status,TransferStatus::NativeProducedSummary {page_count:256,..}));
        }
        eprintln!("receipt_projection trial={trial} compact={compact} count=128 mean_us={:.3} bytes_per_call={}",
            begin.elapsed().as_secs_f64()*1e6/128.0,bytes/128);
    }}
    f.scheduler.seal_native_producer_subset(f.owner,1,2,vec![],vec![]).unwrap();
    unsafe {parent0.close().unwrap();parent1.close().unwrap();}
    f.wait(2,|s|matches!(s,TransferStatus::NativeProduced {..}));
    f.scheduler.close_owner(f.owner).unwrap();
}

#[test]
fn sealed_request_writer_rejects_new_child_but_replays_admitted_child() {
    let f=Fixture::new();f.writer();let mut parent0=f.attach(2,0);let mut parent1=f.attach(2,1);
    f.scheduler.submit_publication_fence(f.owner,1,3,2,f.plan(vec![0],vec![2]),f.refs.clone(),false).unwrap();
    let mut child0=f.attach(3,0);let mut child1=f.attach(3,1);
    f.scheduler.seal_native_producer_subset(f.owner,1,3,vec![],vec![]).unwrap();
    f.scheduler.seal_native_producer_subset(f.owner,1,2,vec![],vec![]).unwrap();
    assert!(f.scheduler.submit_publication_fence(f.owner,1,4,2,f.plan(vec![1],vec![3]),f.refs.clone(),false).is_err());
    f.scheduler.submit_publication_fence(f.owner,1,3,2,f.plan(vec![0],vec![2]),f.refs.clone(),false).unwrap();
    unsafe {parent0.close().unwrap();parent1.close().unwrap();child0.close().unwrap();child1.close().unwrap();}
    f.wait(3,|s|matches!(s,TransferStatus::NativeProduced {..}));
    f.wait(2,|s|matches!(s,TransferStatus::NativeProduced {..}));
    f.scheduler.close_owner(f.owner).unwrap();assert_eq!(f.refs.private_quarantined_pages(),0);
}

#[test]
fn terminal_request_writer_joins_original_child_physical_fence() {
    let f=Fixture::new();f.writer();let mut parent0=f.attach(2,0);let mut parent1=f.attach(2,1);
    f.scheduler.submit_publication_fence(f.owner,1,3,2,f.plan(vec![0],vec![2]),f.refs.clone(),false).unwrap();
    let mut child0=f.attach(3,0);let mut child1=f.attach(3,1);
    f.scheduler.seal_native_producer_subset(f.owner,1,3,vec![],vec![]).unwrap();
    f.scheduler.seal_native_producer_subset(f.owner,1,2,vec![],vec![]).unwrap();
    let parent_events={let state=f.scheduler.shared.state.lock();
        let parent=super::requests::operation_job(&state,f.owner,1,2).unwrap();
        let child=super::requests::operation_job(&state,f.owner,1,3).unwrap();
        let pending=state.jobs[&parent].pending.as_ref().unwrap();
        assert!(pending.after.contains(&child),"parent must use the original child scheduler dependency");
        pending.plan.native_events().unwrap().clone()};
    unsafe {parent0.close().unwrap();parent1.close().unwrap();}
    let until=Instant::now()+Duration::from_secs(5);
    while !parent_events.ready() {assert!(Instant::now()<until,"parent physical fence did not complete");std::thread::yield_now();}
    assert!(!f.scheduler.poll_request(f.owner,1).unwrap().iter().any(|r|r.operation==2 && r.status.has_result()),"parent receipt cannot outrun child IO");
    unsafe {child0.close().unwrap();}
    assert!(!f.scheduler.poll_request(f.owner,1).unwrap().iter().any(|r|r.operation==2 && r.status.has_result()),"second child rank still owns physical IO");
    unsafe {child1.close().unwrap();}
    f.wait(3,|s|matches!(s,TransferStatus::NativeProduced {..}));
    f.wait(2,|s|matches!(s,TransferStatus::NativeProduced {..}));
    f.scheduler.close_owner(f.owner).unwrap();assert_eq!(f.refs.private_quarantined_pages(),0);
}

#[test]
fn child_successful_retirement_discharges_parent_dependency() {
    let f=Fixture::new();f.writer();let mut parent0=f.attach(2,0);let mut parent1=f.attach(2,1);
    f.scheduler.submit_publication_fence(f.owner,1,3,2,f.plan(vec![0],vec![2]),f.refs.clone(),false).unwrap();
    let mut child0=f.attach(3,0);let mut child1=f.attach(3,1);
    f.scheduler.seal_native_producer_subset(f.owner,1,3,vec![],vec![]).unwrap();
    unsafe {child0.close().unwrap();child1.close().unwrap();}
    f.wait(3,|s|matches!(s,TransferStatus::NativeProduced {..}));
    assert_eq!(f.scheduler.retire_native_operations(f.owner,1,vec![3]).unwrap(),1);
    assert_eq!(f.scheduler.retire_native_operations(f.owner,1,vec![3]).unwrap(),0);
    f.scheduler.seal_native_producer_subset(f.owner,1,2,vec![],vec![]).unwrap();
    unsafe {parent0.close().unwrap();parent1.close().unwrap();}
    f.wait(2,|s|matches!(s,TransferStatus::NativeProduced {..}));
    f.scheduler.close_owner(f.owner).unwrap();assert_eq!(f.refs.private_quarantined_pages(),0);
}

#[test]
fn publication_replay_includes_the_original_parent_identity() {
    let f=Fixture::new();f.writer();let mut a0=f.attach(2,0);let mut a1=f.attach(2,1);
    f.scheduler.submit_request_writer(f.owner,1,5,f.plan(vec![0,1],vec![2,3]),f.refs.clone(),false).unwrap();
    let mut b0=f.attach(5,0);let mut b1=f.attach(5,1);
    f.scheduler.submit_publication_fence(f.owner,1,3,2,f.plan(vec![0],vec![2]),f.refs.clone(),false).unwrap();
    assert!(f.scheduler.submit_publication_fence(f.owner,1,3,5,f.plan(vec![0],vec![2]),f.refs.clone(),false).is_err(),"replay cannot move an existing child to a different parent");
    let mut c0=f.attach(3,0);let mut c1=f.attach(3,1);
    for operation in [3,2,5] {f.scheduler.seal_native_producer_subset(f.owner,1,operation,vec![],vec![]).unwrap();}
    unsafe {a0.close().unwrap();a1.close().unwrap();b0.close().unwrap();b1.close().unwrap();c0.close().unwrap();c1.close().unwrap();}
    for operation in [3,2,5] {f.wait(operation,|s|matches!(s,TransferStatus::NativeProduced {..}));}
    f.scheduler.close_owner(f.owner).unwrap();assert_eq!(f.refs.private_quarantined_pages(),0);
}

#[test]
fn racing_child_admission_and_seal_preserve_one_terminal_boundary() {
    for _ in 0..32 {
        let f=Fixture::new();f.writer();let mut parent0=f.attach(2,0);let mut parent1=f.attach(2,1);
        let accepted=std::thread::scope(|threads| {
            let submit=threads.spawn(||f.scheduler.submit_publication_fence(f.owner,1,3,2,f.plan(vec![0],vec![2]),f.refs.clone(),false));
            let seal=threads.spawn(||f.scheduler.seal_native_producer_subset(f.owner,1,2,vec![],vec![]));
            let accepted=submit.join().unwrap().is_ok();seal.join().unwrap().unwrap();accepted
        });
        assert!(f.scheduler.submit_publication_fence(f.owner,1,4,2,f.plan(vec![1],vec![3]),f.refs.clone(),false).is_err());
        if accepted {
            let mut child0=f.attach(3,0);let mut child1=f.attach(3,1);
            f.scheduler.seal_native_producer_subset(f.owner,1,3,vec![],vec![]).unwrap();
            unsafe {child0.close().unwrap();child1.close().unwrap();}
            f.wait(3,|s|matches!(s,TransferStatus::NativeProduced {..}));
        }
        unsafe {parent0.close().unwrap();parent1.close().unwrap();}
        f.wait(2,|s|matches!(s,TransferStatus::NativeProduced {..}));
        f.scheduler.close_owner(f.owner).unwrap();assert_eq!(f.refs.private_quarantined_pages(),0);
    }
}

#[test]
fn unknown_child_prevents_successful_parent_retirement() {
    let f=Fixture::new();f.writer();let mut parent0=f.attach(2,0);let mut parent1=f.attach(2,1);
    f.scheduler.submit_publication_fence(f.owner,1,3,2,f.plan(vec![0],vec![2]),f.refs.clone(),false).unwrap();
    let child0=f.attach(3,0);let mut child1=f.attach(3,1);
    for operation in [3,2] {f.scheduler.seal_native_producer_subset(f.owner,1,operation,vec![],vec![]).unwrap();}
    unsafe {parent0.close().unwrap();parent1.close().unwrap();}
    drop(child0); // EOF is uncertain physical completion, never a success ACK.
    unsafe {child1.close().unwrap();}
    f.wait(3,|s|matches!(s,TransferStatus::Failed {quarantined:true,..}));
    f.wait(2,|s|matches!(s,TransferStatus::Failed {..}));
    assert!(f.scheduler.retire_native_operations(f.owner,1,vec![2,3]).is_err());
    f.scheduler.close_owner(f.owner).unwrap();
    assert_eq!(f.refs.private_reserved_pages(),4,"unknown child retains original allocation ownership");
}

#[test]
fn invalid_batch_tail_does_not_seal_earlier_producers() {
    for failure in [0,1,2] {
        let f=Fixture::new();f.writer();
        f.scheduler.submit_publication_fence(f.owner,1,3,2,f.plan(vec![1],vec![3]),f.refs.clone(),false).unwrap();
        if failure==2 {f.scheduler.seal_native_producer_subset(f.owner,1,3,vec![page(30)],vec![0]).unwrap();}
        let last=match failure {
            0=>(999,vec![page(31)],vec![0]),
            1=>(3,vec![page(31)],vec![99]),
            _=>(3,vec![page(31)],vec![0])};
        assert!(f.scheduler.seal_native_producer_batch(f.owner,1,vec![(2,vec![page(20)],vec![0]),last]).is_err());
        // A rejected batch must not bind page 20 to the first producer.
        // A different identity is legal because nothing was sealed there.
        f.scheduler.seal_native_producer_subset(f.owner,1,2,vec![page(21)],vec![0]).unwrap();
        f.scheduler.close_owner(f.owner).unwrap();
    }
}

#[test]
fn producer_batch_replay_is_order_independent_and_duplicate_is_rejected_before_seal() {
    let f=Fixture::new();f.writer();
    f.scheduler.submit_publication_fence(f.owner,1,3,2,f.plan(vec![1],vec![3]),f.refs.clone(),false).unwrap();
    assert!(f.scheduler.seal_native_producer_batch(f.owner,1,vec![
        (2,vec![page(20)],vec![0]),(2,vec![page(20)],vec![0])]).is_err());
    let barrier=std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        let threads=(0..2).map(|order| {
            let f=&f;let barrier=&barrier;
            scope.spawn(move || {
                let mut batch=vec![(2,vec![page(21)],vec![0]),(3,vec![page(31)],vec![0])];
                if order==1 {batch.reverse();}
                barrier.wait();f.scheduler.seal_native_producer_batch(f.owner,1,batch).unwrap();
            })
        }).collect::<Vec<_>>();
        for thread in threads {thread.join().unwrap();}
    });
    f.scheduler.seal_native_producer_subset(f.owner,1,2,vec![page(21)],vec![0]).unwrap();
    f.scheduler.seal_native_producer_subset(f.owner,1,3,vec![page(31)],vec![0]).unwrap();
    f.scheduler.close_owner(f.owner).unwrap();
}

#[test]
fn pending_producer_cannot_hide_an_uncertain_roster_member() {
    let f=Fixture::new();f.writer();
    for (operation,a,b) in [(3,0,2),(4,1,3)] {
        f.scheduler.submit_publication_fence(f.owner,1,operation,2,f.plan(vec![a],vec![b]),f.refs.clone(),false).unwrap();
    }
    f.scheduler.collect_native_producers(f.owner,1,5,1,vec![3,4]).unwrap();
    let lost=f.attach(4,0);let mut healthy=f.attach(4,1);
    f.scheduler.seal_native_producer_subset(f.owner,1,4,vec![],vec![]).unwrap();
    drop(lost); // Real EOF without a physical completion proof.
    unsafe {healthy.close().unwrap();}
    f.wait(4,|status|matches!(status,TransferStatus::Failed {quarantined:true,..}));
    f.wait(5,|status|matches!(status,TransferStatus::Failed {..}));
    assert!(f.scheduler.borrow_native_producer_group(f.owner,1,5).is_err());
    f.scheduler.close_owner(f.owner).unwrap();
}

#[test]
fn native_producer_group_retains_early_receipt_until_empty_member_finishes() {
    let f=Fixture::new();f.writer();let mut parent0=f.attach(2,0);let mut parent1=f.attach(2,1);
    for (operation,a,b) in [(3,0,2),(4,1,3)] {
        f.scheduler.submit_publication_fence(f.owner,1,operation,2,f.plan(vec![a],vec![b]),f.refs.clone(),false).unwrap();
    }
    assert!(f.scheduler.collect_native_producers(f.owner,99,5,1,vec![3,4]).is_err());
    assert!(f.scheduler.existing_request_scope(f.owner,99).is_err(),"invalid group must not admit an unknown request");
    assert!(f.scheduler.collect_native_producers(f.owner,1,5,1,vec![3,3]).is_err());
    assert!(f.scheduler.collect_native_producers(f.owner,1,5,1,vec![3,999]).is_err());
    assert!(f.scheduler.collect_native_producers(f.owner,1,5,99,vec![3,4]).is_err());
    f.scheduler.collect_native_producers(f.owner,1,5,1,vec![3,4]).unwrap();
    f.scheduler.collect_native_producers(f.owner,1,5,1,vec![4,3]).unwrap();
    assert!(f.scheduler.collect_native_producers(f.owner,1,6,1,vec![3]).is_err(),
        "a producer cannot notify two independent publication batches");
    assert!(f.scheduler.collect_native_producers(f.owner,1,6,1,vec![2,3]).is_err(),
        "failed group admission must not claim its earlier ungrouped member");
    f.scheduler.collect_native_producers(f.owner,1,6,1,vec![2]).unwrap();
    assert!(f.scheduler.collect_native_producers(f.owner,1,5,1,vec![3]).is_err());
    let mut a=f.attach(3,0);let mut b=f.attach(3,1);
    f.scheduler.seal_native_producer_subset(f.owner,1,3,vec![page(11)],vec![0]).unwrap();
    unsafe {a.close().unwrap();b.close().unwrap();}
    f.wait(3,|s|matches!(s,TransferStatus::NativeProduced {..}));
    let original=f.scheduler.borrow_native_produced(f.owner,1,3).unwrap();
    let notices=vec![preload_source::Notice::Produced(original.clone()),preload_source::Notice::Produced(original.clone())];
    let projected=preload_source::retained_produced_sources(&notices,&[page(11),page(999)]).unwrap();
    assert_eq!(projected.len(),1,"sequence-only pages must not acquire fabricated producer proofs");
    assert_eq!(projected[&page(11)],vec![crate::global_param::metadata::redis::PublishedReplica::from_allocation(
        &original.rows[0].1,&original.rows[0].2).unwrap()],"duplicate notices preserve exactly the original physical descriptor");
    f.scheduler.retire_native_operations(f.owner,1,vec![3]).unwrap();
    assert!(f.scheduler.borrow_native_producer_group(f.owner,1,5).is_err());
    let mut a=f.attach(4,0);let mut b=f.attach(4,1);
    f.scheduler.seal_native_producer_subset(f.owner,1,4,vec![],vec![]).unwrap();
    unsafe {a.close().unwrap();b.close().unwrap();}
    f.wait(5,|s|matches!(s,TransferStatus::NativeProducerGroup {..}));
    let group=f.scheduler.borrow_native_producer_group(f.owner,1,5).unwrap();
    let proofs=group.producers().unwrap();assert_eq!(proofs.len(),2);
    assert!(Arc::ptr_eq(&original,&proofs[0].1));assert!(proofs[1].1.rows.is_empty());
    assert_eq!(proofs[1].1.allocated_members.len(),2);
    f.scheduler.retire_native_operations(f.owner,1,vec![4,5]).unwrap();
    assert!(f.scheduler.borrow_native_producer_group(f.owner,1,5).is_err(),"retired group must not be reconstructed from retained proofs");
    assert!(group.producers().is_ok(),"borrowed original proofs survive receipt ACK");
    f.scheduler.seal_native_producer_subset(f.owner,1,2,vec![],vec![]).unwrap();
    unsafe {parent0.close().unwrap();parent1.close().unwrap();}
    f.wait(2,|s|matches!(s,TransferStatus::NativeProduced {..}));
    assert!(preload_source::check_producer_proofs(&notices).is_ok());
    f.scheduler.cancel_request(f.owner,1).unwrap();assert!(group.producers().is_err());
    assert!(matches!(preload_source::check_producer_proofs(&notices),Err(DataFlowError::Cancelled)),
        "retained flight must recheck publisher cancellation independently of subscriber owner");
    assert!(preload_source::retained_produced_sources(&notices,&[page(11)]).is_err());
    drop(notices);drop(group);drop(original);f.scheduler.close_owner(f.owner).unwrap();
}

#[test]
fn producer_group_keeps_tail_proof_after_early_ack_and_waits_for_head() {
    let f=Fixture::new();f.writer();let mut parent0=f.attach(2,0);let mut parent1=f.attach(2,1);
    for (operation,a,b) in [(3,0,2),(4,1,3)] {
        f.scheduler.submit_publication_fence(f.owner,1,operation,2,f.plan(vec![a],vec![b]),f.refs.clone(),false).unwrap();
    }
    f.scheduler.collect_native_producers(f.owner,1,5,1,vec![3,4]).unwrap();
    // The dependency tail completes and is ACKed before the head has a fence.
    let mut a=f.attach(4,0);let mut b=f.attach(4,1);
    f.scheduler.seal_native_producer_subset(f.owner,1,4,vec![],vec![]).unwrap();
    unsafe {a.close().unwrap();b.close().unwrap();}
    f.wait(4,|s|matches!(s,TransferStatus::NativeProduced {..}));
    f.scheduler.retire_native_operations(f.owner,1,vec![4]).unwrap();
    assert!(f.scheduler.borrow_native_producer_group(f.owner,1,5).is_err());
    let mut a=f.attach(3,0);let mut b=f.attach(3,1);
    f.scheduler.seal_native_producer_subset(f.owner,1,3,vec![page(11)],vec![0]).unwrap();
    unsafe {a.close().unwrap();b.close().unwrap();}
    f.wait(5,|s|matches!(s,TransferStatus::NativeProducerGroup {..}));
    let group=f.scheduler.borrow_native_producer_group(f.owner,1,5).unwrap();
    let rows=group.producers().unwrap();assert_eq!(rows.len(),2);
    assert_eq!(rows[0].0,3);assert_eq!(rows[0].1.rows.len(),1);assert_eq!(rows[0].1.rows[0].0,page(11));
    assert_eq!(rows[1].0,4);assert!(rows[1].1.rows.is_empty());
    f.scheduler.retire_native_operations(f.owner,1,vec![3,5]).unwrap();
    assert!(group.producers().is_ok(),"original tail proof survives both ACKs");
    f.scheduler.seal_native_producer_subset(f.owner,1,2,vec![],vec![]).unwrap();
    unsafe {parent0.close().unwrap();parent1.close().unwrap();}
    f.wait(2,|s|matches!(s,TransferStatus::NativeProduced {..}));
    f.scheduler.cancel_request(f.owner,1).unwrap();assert!(group.producers().is_err());
    drop(group);f.scheduler.close_owner(f.owner).unwrap();
}

#[test]
fn preload_proof_rejects_unpublished_staging_before_receiver_install() {
    let f=Fixture::new();
    f.scheduler.submit_request_writer(f.owner,1,2,f.plan(vec![0,1],vec![2,3]),f.refs.clone(),true).unwrap();
    let mut parent0=f.attach(2,0);let mut parent1=f.attach(2,1);
    f.scheduler.submit_publication_fence(f.owner,1,3,2,f.plan(vec![0],vec![2]),f.refs.clone(),true).unwrap();
    f.scheduler.collect_native_producers(f.owner,1,4,1,vec![3]).unwrap();
    let mut a=f.attach(3,0);let mut b=f.attach(3,1);
    f.scheduler.seal_native_producer_subset(f.owner,1,3,vec![page(51)],vec![0]).unwrap();
    unsafe {a.close().unwrap();b.close().unwrap();}
    f.wait(4,|s|matches!(s,TransferStatus::NativeProducerGroup {..}));
    let proof=f.scheduler.borrow_native_produced(f.owner,1,3).unwrap();
    assert!(proof.staging.is_some());
    assert!(preload_source::retained_produced_sources(&[preload_source::Notice::Produced(proof.clone())],&[page(51)]).is_err());
    let participant=RankComponent {rank:0,component:0};
    let binding=PreloadProducer {request:1,operation:3,allocation_operation:1,group_operation:Some(4),participant};
    let assignment=PreloadSourceAssignment {source:PreloadSourceMember::from_producer(f.owner,1,3,participant,&f.target).unwrap(),pages:vec![page(51)]};
    assert!(matches!(proof.validate_preload_projection(&binding,&assignment),Err(DataFlowError::Busy(_))),
        "source admission must reject unpublished staging without a separate describe RPC");
    // Exercise the same canonical promotion used by managed Confirm. The
    // immutable producer nonce remains provenance and must not block preload.
    f.store.promote_staged(&proof.rows,proof.staging.as_ref().unwrap()).unwrap();
    assert!(proof.staging.is_some());
    proof.validate_preload_projection(&binding,&assignment).unwrap();
    let sources=preload_source::retained_produced_sources(&[preload_source::Notice::Produced(proof.clone())],&[page(51)]).unwrap();
    assert_eq!(sources[&page(51)].len(),1);
    f.scheduler.seal_native_producer_subset(f.owner,1,2,vec![],vec![]).unwrap();
    unsafe {parent0.close().unwrap();parent1.close().unwrap();}
    f.wait(2,|s|matches!(s,TransferStatus::NativeProduced {..}));
    drop(proof);f.scheduler.close_owner(f.owner).unwrap();
}

#[test]
fn publication_batch_rejects_late_declaration_without_claiming_other_members() {
    let f=Fixture::new();f.writer();
    let mut parent0=f.attach(2,0);let mut parent1=f.attach(2,1);
    for (operation,a,b) in [(3,0,2),(4,1,3)] {
        f.scheduler.submit_publication_fence(f.owner,1,operation,2,f.plan(vec![a],vec![b]),f.refs.clone(),false).unwrap();
    }
    let mut a=f.attach(3,0);let mut b=f.attach(3,1);
    f.scheduler.seal_native_producer_subset(f.owner,1,3,vec![page(61)],vec![0]).unwrap();
    assert!(matches!(f.scheduler.collect_native_producers(f.owner,1,5,1,vec![4,3]),Err(DataFlowError::Stale(_))),
        "even a sealed producer with unfinished physical IO is too late to group");
    f.scheduler.collect_native_producers(f.owner,1,5,1,vec![4]).unwrap();
    unsafe {a.close().unwrap();b.close().unwrap();}
    f.wait(3,|s|matches!(s,TransferStatus::NativeProduced {..}));
    assert!(matches!(f.scheduler.collect_native_producers(f.owner,1,6,1,vec![3]),Err(DataFlowError::Stale(_))),
        "a completed producer cannot be retroactively grouped");
    let mut a=f.attach(4,0);let mut b=f.attach(4,1);
    f.scheduler.seal_native_producer_subset(f.owner,1,4,vec![],vec![]).unwrap();
    unsafe {a.close().unwrap();b.close().unwrap();}
    f.wait(5,|s|matches!(s,TransferStatus::NativeProducerGroup {..}));
    f.scheduler.collect_native_producers(f.owner,1,5,1,vec![4]).unwrap();
    f.scheduler.seal_native_producer_subset(f.owner,1,2,vec![],vec![]).unwrap();
    unsafe {parent0.close().unwrap();parent1.close().unwrap();}
    f.wait(2,|s|matches!(s,TransferStatus::NativeProduced {..}));
    f.scheduler.close_owner(f.owner).unwrap();
}

#[test]
fn producer_batch_replay_survives_group_ack_without_recreating_proofs() {
    let f=Fixture::new();f.writer();
    for (operation,a,b) in [(3,0,2),(4,1,3)] {
        f.scheduler.submit_publication_fence(f.owner,1,operation,2,f.plan(vec![a],vec![b]),f.refs.clone(),false).unwrap();
    }
    f.scheduler.collect_native_producers(f.owner,1,5,1,vec![3,4]).unwrap();
    let replay=f.scheduler.collect_native_producers(f.owner,1,6,1,vec![4,3]).unwrap();
    assert_eq!(replay[0].operation,5);
    assert!(f.scheduler.poll_request_operation(f.owner,1,Some(6)).unwrap().is_empty());
    for operation in [3,4] {
        let mut a=f.attach(operation,0);let mut b=f.attach(operation,1);
        f.scheduler.seal_native_producer_subset(f.owner,1,operation,vec![],vec![]).unwrap();
        unsafe {a.close().unwrap();b.close().unwrap();}
    }
    f.wait(5,|s|matches!(s,TransferStatus::NativeProducerGroup {..}));
    let group=f.scheduler.borrow_native_producer_group(f.owner,1,5).unwrap();
    let weak=Arc::downgrade(&group);drop(group);
    f.scheduler.retire_native_operations(f.owner,1,vec![5]).unwrap();
    assert!(weak.upgrade().is_none(),"binding must not retain group or physical proofs");
    for operation in [5,6] {
        let replay=f.scheduler.collect_native_producers(f.owner,1,operation,1,vec![4,3]).unwrap();
        assert_eq!(replay[0].operation,5);
        assert!(matches!(replay[0].status,TransferStatus::NativeProducerGroup {page_count:0,cancel_requested:false,..}));
        assert!(f.scheduler.borrow_native_producer_group(f.owner,1,5).is_err());
        f.scheduler.retire_native_operations(f.owner,1,vec![5]).unwrap();
    }
    assert!(f.scheduler.collect_native_producers(f.owner,1,6,1,vec![3]).is_err());
    assert!(f.scheduler.collect_native_producers(f.owner,1,2,1,vec![3,4]).is_err(),"candidate ID cannot alias other live work");
    f.scheduler.cancel_request(f.owner,1).unwrap();
    assert!(f.scheduler.collect_native_producers(f.owner,1,6,1,vec![3,4]).is_err());
    f.scheduler.close_owner(f.owner).unwrap();
}

#[test]
fn planned_publication_replay_survives_parent_retirement_and_rejects_changed_contract() {
    let f=Fixture::new();f.writer();let mut parent0=f.attach(2,0);let mut parent1=f.attach(2,1);
    std::thread::scope(|threads| {
        let submissions=(0..4).map(|_|threads.spawn(||
            f.scheduler.submit_publication_fence(f.owner,1,3,2,f.plan(vec![0],vec![2]),f.refs.clone(),false).unwrap()
        )).collect::<Vec<_>>();
        for submission in submissions {assert_eq!(submission.join().unwrap()[0].operation,3);}
    });
    let mut child0=f.attach(3,0);let mut child1=f.attach(3,1);
    for operation in [3,2] {f.scheduler.seal_native_producer_subset(f.owner,1,operation,vec![],vec![]).unwrap();}
    unsafe {parent0.close().unwrap();parent1.close().unwrap();child0.close().unwrap();child1.close().unwrap();}
    for operation in [3,2] {f.wait(operation,|s|matches!(s,TransferStatus::NativeProduced {..}));}
    f.scheduler.retire_native_operations(f.owner,1,vec![2]).unwrap();
    let replay=f.scheduler.submit_publication_fence(f.owner,1,3,2,f.plan(vec![0],vec![2]),f.refs.clone(),false).unwrap();
    assert!(matches!(replay[0].status,TransferStatus::NativeProduced {..}));
    for (parent,staging,a,b) in [(2,true,vec![0],vec![2]),(5,false,vec![0],vec![2]),(2,false,vec![1],vec![3])] {
        assert!(f.scheduler.submit_publication_fence(f.owner,1,3,parent,f.plan(a,b),f.refs.clone(),staging).is_err());
    }
    f.scheduler.retire_native_operations(f.owner,1,vec![3]).unwrap();
    assert!(f.scheduler.submit_publication_fence(f.owner,1,3,2,f.plan(vec![0],vec![2]),f.refs.clone(),false).is_err());
    f.scheduler.close_owner(f.owner).unwrap();assert_eq!(f.refs.private_quarantined_pages(),0);
}

#[test]
fn prepared_source_replay_keeps_original_producer_identity() {
    let f=Fixture::new();f.writer();let mut parent0=f.attach(2,0);let mut parent1=f.attach(2,1);
    f.scheduler.submit_publication_fence(f.owner,1,3,2,f.plan(vec![0],vec![2]),f.refs.clone(),false).unwrap();
    let mut child0=f.attach(3,0);let mut child1=f.attach(3,1);
    f.scheduler.seal_native_ranges_for_transfer(f.owner,1,3).unwrap();
    unsafe {child0.close().unwrap();child1.close().unwrap();}
    f.wait(3,|status|matches!(status,TransferStatus::NativeRangesFrozen {..}));
    // Keep the source task queued without exposing IO, so replay checks cannot
    // be confused with completion or another producer's physical side effects.
    let occupied=f.backend.allocate_replicas(&f.target.location,8,4).unwrap();
    let metadata=Arc::new(crate::global_param::metadata::redis::RedisMetadata::new_local("source-replay").unwrap());
    let submit=|producer| {
        let (allocation,source)=f.scheduler.prepare_frozen_remote_source(f.owner,1,3,&[0]).unwrap();
        assert_eq!(allocation,1);
        f.scheduler.submit_prepared_remote_source(f.owner,1,4,allocation,producer,source,
            metadata.clone(),Some(f.target.location.clone()),false)
    };
    submit(Some(3)).unwrap();submit(Some(3)).unwrap();
    assert!(submit(Some(5)).is_err(),"another producer cannot replay the same physical range as this task");
    assert!(submit(None).is_err(),"a private producer source cannot replay as a cached prefix");
    f.scheduler.cancel_request(f.owner,1).unwrap();
    unsafe {parent0.close().unwrap();parent1.close().unwrap();}
    f.backend.free_replicas(&occupied).unwrap();
    f.scheduler.release_request(f.owner,1).unwrap();
    omni_native_runtime::task::block_on(f.scheduler.wait_request_released(f.owner,1)).unwrap();
    assert_eq!(f.backend.pool_usage(&f.target.location).unwrap().available,8);
}

#[test]
fn landing_selection_borrows_original_slots_through_cancel_and_physical_drain() {
    for unknown in [false,true] {
        let f=Fixture::new();
        let scope=f.scheduler.request_scopes(&[(f.owner,1)]).unwrap().remove(0);
        let group=f.refs.borrow_allocation_group(&scope,1).unwrap();
        let mut targets=group.prepare_private_landing_targets(&scope,&[(0,3),(0,1)]).unwrap();
        let branch=&group.branches().unwrap()[0].1;
        for ((key,allocation),index) in targets.physical_targets().zip([3,1]) {
            assert!(std::ptr::eq(key,branch.target().unwrap()));
            assert!(std::ptr::eq(allocation,&branch.allocations().unwrap()[index]));
        }
        let selected=targets.physical_targets().map(|(_,a)|a.clone()).collect::<Vec<_>>();
        targets.arm().unwrap();
        f.scheduler.cancel_request(f.owner,1).unwrap();drop(group);
        assert!(targets.arm().is_err(),"cancelled scope cannot authorize new IO");
        assert!(targets.physical_targets().zip(&selected).all(|((_,a),expected)|a==expected),
            "in-flight drain still borrows the original immutable descriptors after cancellation");
        assert_eq!(f.backend.pool_usage(&f.target.location).unwrap().available,4);
        if !unknown {targets.fenced();}
        drop(targets);
        f.scheduler.release_request(f.owner,1).unwrap();
        omni_native_runtime::task::block_on(f.scheduler.wait_request_released(f.owner,1)).unwrap();
        assert_eq!(f.backend.pool_usage(&f.target.location).unwrap().available,if unknown {4}else{8});
        assert_eq!(f.refs.private_quarantined_pages(),if unknown {4}else{0});
    }
}

#[test]
fn activation_fence_atomic_serving_rejection_and_replay() {
    let f=Fixture::new();f.writer();
    f.scheduler.register_serving(f.owner,10,ServingDeclaration {revision:"r".into(),participants:vec![0,1],bundle:vec!["engine".into()]}).unwrap();
    let borrow=ServingBorrow {serving_owner:f.owner,serving_request:10,epoch:1};
    let submit=|id,plan,binding|f.scheduler.submit_publication_fence_with_serving(f.owner,1,id,2,plan,f.refs.clone(),false,true,Some(binding));
    assert!(submit(3,f.plan(vec![99],vec![]),borrow).is_err());
    assert_eq!(f.scheduler.serving_status(f.owner,10).unwrap()["active_activations"],0);
    assert!(submit(3,f.plan(vec![0],vec![2]),ServingBorrow {epoch:99,..borrow}).is_err());
    assert_eq!(f.scheduler.serving_status(f.owner,10).unwrap()["active_activations"],0);
    submit(3,f.plan(vec![0],vec![2]),borrow).unwrap();
    assert_eq!(f.scheduler.serving_status(f.owner,10).unwrap()["active_activations"],1);
    f.scheduler.begin_serving_drain(f.owner,10,1,100).unwrap();
    submit(3,f.plan(vec![0],vec![2]),borrow).unwrap();
    assert!(submit(3,f.plan(vec![0],vec![2]),ServingBorrow {epoch:2,..borrow}).is_err());
    assert!(submit(4,f.plan(vec![1],vec![3]),borrow).is_err());
    assert_eq!(f.scheduler.serving_status(f.owner,10).unwrap()["active_activations"],1);
    f.scheduler.cancel_request(f.owner,1).unwrap();
}

#[test]
fn activation_fence_preserves_reserved_borrow_and_rejects_closed_worker() {
    let f=Fixture::new();f.writer();
    f.scheduler.register_serving(f.owner,10,ServingDeclaration {revision:"r".into(),participants:vec![0],bundle:vec!["engine".into()]}).unwrap();
    let worker=f.scheduler.open_owner().unwrap();
    f.scheduler.bind_serving_participants(f.owner,10,vec![ServingParticipant {participant:0,owner:worker}]).unwrap();
    let borrow=ServingBorrow {serving_owner:f.owner,serving_request:10,epoch:1};
    f.scheduler.admit_serving_operation(f.owner,1,3,borrow).unwrap();
    f.scheduler.close_owner(worker).unwrap();
    // Already reserved operation remains admissible; new reservations must
    // reject the closed original worker without leaving a borrow behind.
    f.scheduler.submit_publication_fence_with_serving(f.owner,1,3,2,f.plan(vec![0],vec![2]),f.refs.clone(),false,true,Some(borrow)).unwrap();
    assert!(f.scheduler.submit_publication_fence_with_serving(f.owner,1,4,2,f.plan(vec![1],vec![3]),f.refs.clone(),false,true,Some(borrow)).is_err());
    assert_eq!(f.scheduler.serving_status(f.owner,10).unwrap()["active_activations"],1);
    f.scheduler.cancel_request(f.owner,1).unwrap();
    assert!(f.scheduler.submit_publication_fence_with_serving(f.owner,1,5,2,f.plan(vec![1],vec![3]),f.refs.clone(),false,true,Some(borrow)).is_err());
}

fn publication_context_fixture(f:&Fixture,id:u64)->PublicationContextRef {
    let scope=f.scheduler.request_scopes(&[(f.owner,1)]).unwrap().remove(0);
    let domains=(0..2).map(|rank|PublicationDomain {kind:PublicationKind::Kv,resource:"kv".into(),component:"k".into(),rank,
        identity:Some(PublicationIdentity::Request {owner_id:f.owner.id,owner_epoch:f.owner.epoch,request:1,context:id})}).collect::<Vec<_>>();
    let declaration=PublicationContextDeclaration {lanes:vec![PublicationLane {lane:0,domains:domains.clone()},
        PublicationLane {lane:1,domains:vec![domains[0].clone()]},PublicationLane {lane:2,domains:vec![domains[1].clone()]}],
        allocations:vec![PublicationAllocation {request:1,operation:1}]};
    f.scheduler.register_publication_context(scope,id,declaration).unwrap().reference()
}
#[test]
fn sealed_lane_does_not_close_unrelated_preparation_geometry() {
    let f=Fixture::new();f.writer();let reference=publication_context_fixture(&f,100);
    let declaration=f.scheduler.publication_context_declaration(reference).unwrap();
    let domains=&declaration.lanes[0].domains;
    let range=|rank:usize|PublicationSlotRange {
        allocation:PublicationAllocation {request:1,operation:1},
        participant:RankComponent {rank:rank as u32,component:0},branch:0,
        index:rank*2,range:PublicationRange {domain:domains[rank].clone(),start:0,end:2}};
    f.scheduler.seal_publication_lane(reference,1,false).unwrap();
    assert!(f.scheduler.bind_preparation_slot_ranges(f.owner,1,reference,vec![range(0)]).is_err());
    f.scheduler.bind_preparation_slot_ranges(f.owner,1,reference,vec![range(1)]).unwrap();
    f.scheduler.seal_publication_lane(reference,2,false).unwrap();
    assert!(f.scheduler.bind_preparation_slot_ranges(f.owner,1,reference,vec![range(1)]).is_err());
}
#[test]
fn publication_context_tp_replay_and_close_are_one_original_admission() {
    let f=Fixture::new();f.writer();let reference=publication_context_fixture(&f,100);
    let submit=|lane|f.scheduler.submit_publication_fence_with_context(f.owner,1,3,2,f.plan(vec![0],vec![2]),
        f.refs.clone(),false,false,None,Some(PublicationContextLane {owner:f.owner,request:1,context:100,lane}));
    submit(1).unwrap();submit(2).unwrap();
    let id={let state=f.scheduler.shared.state.lock();requests::operation_job(&state,f.owner,1,3).unwrap()};
    assert!(f.scheduler.shared.state.lock().jobs[&id].publication_context.is_some());
    f.scheduler.seal_publication_lane(reference,1,false).unwrap();
    submit(2).unwrap(); // exact original replay is still observational
    assert!(f.scheduler.submit_publication_fence_with_context(f.owner,1,4,2,f.plan(vec![1],vec![3]),
        f.refs.clone(),false,false,None,Some(PublicationContextLane {owner:f.owner,request:1,context:100,lane:2})).is_err());
    let state=f.scheduler.shared.state.lock();assert!(requests::operation_job(&state,f.owner,1,4).is_err());
}
#[test]
fn publication_context_rejects_undeclared_lane_without_job() {
    let f=Fixture::new();f.writer();publication_context_fixture(&f,101);
    let rejected=f.scheduler.submit_publication_fence_with_context(f.owner,1,3,2,f.plan(vec![0],vec![2]),
        f.refs.clone(),false,false,None,Some(PublicationContextLane {owner:f.owner,request:1,context:101,lane:99}));
    assert!(rejected.is_err());let state=f.scheduler.shared.state.lock();assert!(requests::operation_job(&state,f.owner,1,3).is_err());
}
#[test]
fn publication_context_finish_checks_independent_expected_and_bounds_lifetime() {
    let f=Fixture::new();
    for context in 100..240 {
        let reference=publication_context_fixture(&f,context);
        let declaration=f.scheduler.publication_context_declaration(reference).unwrap();
        let mut domains=declaration.lanes.into_iter().flat_map(|lane|lane.domains).collect::<Vec<_>>();domains.sort();domains.dedup();
        let expected=domains.into_iter().map(|domain|PublicationRange {domain,start:0,end:0}).collect::<Vec<_>>();
        let result=omni_native_runtime::task::block_on(f.scheduler.finish_publications(reference,expected.clone(),false)).unwrap();
        assert!(result.published && result.drained);
        let mut changed=expected;changed[0].end=1;
        assert!(omni_native_runtime::task::block_on(f.scheduler.finish_publications(reference,changed,false)).is_err());
    }
    // 140 contexts exceed the fixture's 64-record quota; old completed context
    // replay fails closed after reclamation instead of retaining a growing map.
    assert!(f.scheduler.publication_context_declaration(PublicationContextRef {owner:f.owner,request:1,context:100}).is_err());
}

#[test]
fn context_select_publish_waits_real_group_and_retains_acked_coverage() {
    let f=Fixture::new();f.writer();let reference=publication_context_fixture(&f,100);
    let declaration=f.scheduler.publication_context_declaration(reference).unwrap();
    let domains=declaration.lanes[0].domains.clone();
    f.scheduler.bind_preparation_slot_ranges(f.owner,1,reference,domains.iter().enumerate().map(|(rank,domain)|PublicationSlotRange {
        allocation:PublicationAllocation {request:1,operation:1},participant:RankComponent {rank:rank as u32,component:0},branch:0,
        index:rank*2,range:PublicationRange {domain:domain.clone(),start:0,end:8}}).collect()).unwrap();
    f.scheduler.submit_publication_fence_with_context(f.owner,1,3,2,f.plan(vec![0,1],vec![2,3]),f.refs.clone(),false,false,None,
        Some(PublicationContextLane {owner:f.owner,request:1,context:100,lane:1})).unwrap();
    let mut first=f.attach(3,0);let mut second=f.attach(3,1);
    let selected=f.plan(vec![0],vec![2]).ranks;
    assert!(f.scheduler.submit_context_publication(reference,0,1,5,selected.clone(),vec![page(31)],0,7,false).is_err());
    {let state=f.scheduler.shared.state.lock();assert!(requests::operation_job(&state,f.owner,1,5).is_err());}
    f.scheduler.submit_context_publication(reference,0,1,5,selected,vec![page(31),page(32)],0,7,false).unwrap();
    unsafe {first.close().unwrap();second.close().unwrap();}
    f.wait(5,|status|matches!(status,TransferStatus::NativeProducerGroup {..}));
    // Original ACK folds only genuinely committed producer ranges. The final
    // query has no caller receipt list and cannot count the unused eighth row.
    f.scheduler.retire_native_operations(f.owner,1,vec![3,5]).unwrap();
    let expected=domains.into_iter().map(|domain|PublicationRange {domain,start:0,end:7}).collect();
    let result=omni_native_runtime::task::block_on(f.scheduler.finish_publications(reference,expected,false)).unwrap();
    assert!(result.published && result.drained);
}

fn context_domains_and_slots(f:&Fixture,reference:PublicationContextRef,slots:&[(u32,usize,u64,u64)])->Vec<PublicationDomain> {
    let domains=f.scheduler.publication_context_declaration(reference).unwrap().lanes[0].domains.clone();
    f.scheduler.bind_preparation_slot_ranges(f.owner,1,reference,slots.iter().map(|(rank,index,start,end)|PublicationSlotRange {
        allocation:PublicationAllocation {request:1,operation:1},participant:RankComponent {rank:*rank,component:0},branch:0,index:*index,
        range:PublicationRange {domain:domains[*rank as usize].clone(),start:*start,end:*end}}).collect()).unwrap();domains
}
fn publish_context_child(f:&Fixture,reference:PublicationContextRef,operation:u64,group:u64,a:Vec<usize>,b:Vec<usize>,start:u64,end:u64) {
    let plan=f.plan(a,b);let count=plan.ranks.iter().map(|rank|rank.indices.len()).sum::<usize>();
    f.scheduler.submit_publication_fence_with_context(f.owner,1,operation,2,plan.clone(),f.refs.clone(),false,false,None,
        Some(PublicationContextLane {owner:f.owner,request:1,context:reference.context,lane:0})).unwrap();
    let mut first=f.attach(operation,0);let mut second=f.attach(operation,1);
    f.scheduler.submit_context_publication(reference,0,1,group,plan.ranks,(0..count).map(|index|page(operation*10+index as u64)).collect(),start,end,false).unwrap();
    unsafe {first.close().unwrap();second.close().unwrap();}
    f.wait(group,|status|matches!(status,TransferStatus::NativeProducerGroup {..}));
}
#[test]
fn context_completion_rejects_prefill_gap_and_interior_hole_after_real_ack() {
    for interior in [false,true] {
        let f=Fixture::new();f.writer();let reference=publication_context_fixture(&f,100);
        let slots=if interior {vec![(0,0,0,2),(1,2,0,2),(0,1,4,8),(1,3,4,8)]}else{vec![(0,0,4,8),(1,2,4,8)]};
        let domains=context_domains_and_slots(&f,reference,&slots);
        if interior {
            publish_context_child(&f,reference,3,5,vec![0],vec![2],0,2);
            publish_context_child(&f,reference,4,6,vec![1],vec![3],4,8);
            f.scheduler.retire_native_operations(f.owner,1,vec![3,4,5,6]).unwrap();
        }else {
            publish_context_child(&f,reference,3,5,vec![0],vec![2],4,8);
            f.scheduler.retire_native_operations(f.owner,1,vec![3,5]).unwrap();
        }
        let expected=domains.into_iter().map(|domain|PublicationRange {domain,start:0,end:8}).collect();
        assert!(matches!(omni_native_runtime::task::block_on(f.scheduler.finish_publications(reference,expected,false)),Err(DataFlowError::Stale(_))));
    }
}
#[test]
fn context_one_producer_cannot_publish_second_subset_after_immutable_seal() {
    let f=Fixture::new();f.writer();let reference=publication_context_fixture(&f,100);
    context_domains_and_slots(&f,reference,&[(0,0,0,4),(0,1,4,8),(1,2,0,4),(1,3,4,8)]);
    f.scheduler.submit_publication_fence_with_context(f.owner,1,3,2,f.plan(vec![0,1],vec![2,3]),f.refs.clone(),false,false,None,
        Some(PublicationContextLane {owner:f.owner,request:1,context:100,lane:0})).unwrap();
    let mut first=f.attach(3,0);let mut second=f.attach(3,1);
    f.scheduler.submit_context_publication(reference,0,1,5,f.plan(vec![0],vec![2]).ranks,vec![page(31),page(32)],0,4,false).unwrap();
    unsafe {first.close().unwrap();second.close().unwrap();}
    f.wait(5,|status|matches!(status,TransferStatus::NativeProducerGroup {..}));
    assert!(f.scheduler.submit_context_publication(reference,0,1,6,f.plan(vec![1],vec![3]).ranks,vec![page(33),page(34)],4,8,false).is_err());
    let state=f.scheduler.shared.state.lock();assert!(requests::operation_job(&state,f.owner,1,6).is_err());
}
#[test]
fn context_failed_finish_waits_exported_physical_fences() {
    let f=Fixture::new();f.writer();let reference=publication_context_fixture(&f,100);
    let domains=context_domains_and_slots(&f,reference,&[(0,0,0,8),(1,2,0,8)]);
    f.scheduler.submit_publication_fence_with_context(f.owner,1,3,2,f.plan(vec![0],vec![2]),f.refs.clone(),false,false,None,
        Some(PublicationContextLane {owner:f.owner,request:1,context:100,lane:0})).unwrap();
    let mut first=f.attach(3,0);let mut second=f.attach(3,1);
    let done=std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        let waiter=scope.spawn(|| {
            let expected=domains.into_iter().map(|domain|PublicationRange {domain,start:0,end:8}).collect();
            let result=omni_native_runtime::task::block_on(f.scheduler.finish_publications(reference,expected,true));
            done.store(true,std::sync::atomic::Ordering::Release);result
        });
        let until=Instant::now()+Duration::from_secs(5);
        loop {let cancelled={let state=f.scheduler.shared.state.lock();let id=requests::operation_job(&state,f.owner,1,3).unwrap();state.jobs[&id].cancelled()};
            if cancelled {break;}assert!(Instant::now()<until);std::thread::yield_now();}
        assert!(!done.load(std::sync::atomic::Ordering::Acquire));
        unsafe {first.close().unwrap();second.close().unwrap();}
        let result=waiter.join().unwrap().unwrap();assert!(!result.published && result.drained);
    });
}
#[test]
fn context_unknown_physical_completion_never_reports_drained() {
    let f=Fixture::new();f.writer();let reference=publication_context_fixture(&f,100);
    let domains=context_domains_and_slots(&f,reference,&[(0,0,0,8),(1,2,0,8)]);
    f.scheduler.submit_publication_fence_with_context(f.owner,1,3,2,f.plan(vec![0],vec![2]),f.refs.clone(),false,false,None,
        Some(PublicationContextLane {owner:f.owner,request:1,context:100,lane:0})).unwrap();
    let lost=f.attach(3,0);let mut healthy=f.attach(3,1);f.scheduler.seal_native_producer_subset(f.owner,1,3,vec![],vec![]).unwrap();drop(lost);unsafe {healthy.close().unwrap();}
    f.wait(3,|status|matches!(status,TransferStatus::Failed {quarantined:true,..}));
    let expected=domains.into_iter().map(|domain|PublicationRange {domain,start:0,end:8}).collect();
    assert!(matches!(omni_native_runtime::task::block_on(f.scheduler.finish_publications(reference,expected,true)),Err(DataFlowError::Quarantined(_))));
}
#[test]
fn context_completion_requires_every_declared_rank() {
    let f=Fixture::new();f.writer();let reference=publication_context_fixture(&f,100);
    let domains=context_domains_and_slots(&f,reference,&[(0,0,0,8)]);
    let plan=ProducerPlan {allocation_operation:1,pages:vec![],ranks:vec![RankSelection {
        participant:RankComponent {rank:0,component:0},branch:0,indices:vec![0]}]};
    f.scheduler.submit_publication_fence_with_context(f.owner,1,3,2,plan.clone(),f.refs.clone(),false,false,None,
        Some(PublicationContextLane {owner:f.owner,request:1,context:100,lane:1})).unwrap();
    let mut writer=f.attach(3,0);
    f.scheduler.submit_context_publication(reference,0,1,5,plan.ranks,vec![page(31)],0,8,false).unwrap();
    unsafe {writer.close().unwrap();}
    f.wait(5,|status|matches!(status,TransferStatus::NativeProducerGroup {..}));
    let expected=domains.into_iter().map(|domain|PublicationRange {domain,start:0,end:8}).collect();
    assert!(matches!(omni_native_runtime::task::block_on(f.scheduler.finish_publications(reference,expected,false)),Err(DataFlowError::Stale(_))));
}

#[test]
fn context_rebind_keeps_original_geometry_bounded_and_producer_snapshot_immutable() {
    let f=Fixture::new();f.writer();
    add_unrelated_context_index_jobs(&f,40);
    let first=publication_context_fixture(&f,100);
    context_domains_and_slots(&f,first,&[(0,0,8,10),(0,0,12,16),(1,2,8,16)]);
    f.scheduler.submit_publication_fence_with_context(f.owner,1,3,2,f.plan(vec![0],vec![2]),f.refs.clone(),false,false,None,
        Some(PublicationContextLane {owner:f.owner,request:1,context:100,lane:0})).unwrap();
    // The new invocation changes identity, never the held allocation origin.
    let second=publication_context_fixture(&f,101);
    f.scheduler.rebind_existing_slot_ranges(f.owner,1,second,&[PublicationAllocation {request:1,operation:1}]).unwrap();
    context_domains_and_slots(&f,second,&[(0,0,20,22),(0,0,24,26)]);
    let state=f.scheduler.shared.state.lock();
    let allocation=requests::operation_job(&state,f.owner,1,1).unwrap();
    let rows=&state.jobs[&allocation].publication_slots;
    assert_eq!(rows.len(),3);
    assert!(rows.iter().all(|row|row.range.domain.identity.is_none()));
    assert_eq!(rows.iter().filter(|row|row.participant.rank==0).map(|row|(row.range.start,row.range.end)).collect::<Vec<_>>(),vec![(20,22),(24,26)]);
    let producer=requests::operation_job(&state,f.owner,1,3).unwrap();
    let captured=&state.jobs[&producer].publication_context.as_ref().unwrap().slots;
    assert_eq!(captured.iter().filter(|row|row.participant.rank==0).map(|row|(row.range.start,row.range.end)).collect::<Vec<_>>(),vec![(8,10),(12,16)]);
    assert!(captured.iter().all(|row|matches!(&row.range.domain.identity,Some(PublicationIdentity::Request {context:100,..}))));
}

#[test]
fn preparation_growth_origin_uses_original_all_domains_without_context() {
    let f=Fixture::new();
    let domains=(0..2).map(|rank|PublicationDomain {kind:PublicationKind::Kv,resource:"kv".into(),component:"k".into(),rank,identity:None}).collect::<Vec<_>>();
    let allocation=PublicationAllocation {request:1,operation:1};
    let rows=|rank:u32,intervals:&[(u64,u64)]|intervals.iter().map(|(start,end)|PublicationSlotRange {
        allocation,participant:RankComponent {rank,component:0},branch:0,index:rank as usize*2,
        range:PublicationRange {domain:domains[rank as usize].clone(),start:*start,end:*end}}).collect::<Vec<_>>();
    assert!(f.scheduler.preparation_extension_origin(f.owner,1,allocation,&domains,8).is_err());
    let mut geometry=rows(0,&[(8,16),(16,24)]);geometry.extend(rows(1,&[(8,24)]));
    f.scheduler.bind_preparation_geometry(f.owner,1,geometry).unwrap();
    assert_eq!(f.scheduler.preparation_extension_origin(f.owner,1,allocation,&domains,8).unwrap(),24);
    f.scheduler.bind_preparation_geometry(f.owner,1,rows(0,&[(8,12),(16,24)])).unwrap();
    assert!(f.scheduler.preparation_extension_origin(f.owner,1,allocation,&domains,8).is_err());
    f.scheduler.bind_preparation_geometry(f.owner,1,rows(0,&[(8,32)])).unwrap();
    assert!(f.scheduler.preparation_extension_origin(f.owner,1,allocation,&domains,8).is_err());
    assert!(f.scheduler.preparation_extension_origin(f.owner,2,allocation,&domains,8).is_err());
}

#[test]
fn preparation_extension_uses_immutable_extent_without_writable_slot_geometry() {
    let f=Fixture::new();let allocation=PublicationAllocation {request:1,operation:1};
    let domains=(0..2).map(|rank|PublicationDomain {kind:PublicationKind::Kv,resource:"kv".into(),component:"k".into(),rank,identity:None}).collect::<Vec<_>>();
    let extents=domains.iter().map(|domain|PublicationRange {domain:domain.clone(),start:0,end:16}).collect::<Vec<_>>();
    f.scheduler.bind_preparation_extents(f.owner,1,allocation,extents.clone()).unwrap();
    f.scheduler.bind_preparation_extents(f.owner,1,allocation,extents.clone()).unwrap();
    assert_eq!(f.scheduler.preparation_extension_origin(f.owner,1,allocation,&domains,8).unwrap(),16);
    let mut changed=extents;changed[0].end=24;
    assert!(f.scheduler.bind_preparation_extents(f.owner,1,allocation,changed).is_err());
    let state=f.scheduler.shared.state.lock();let id=requests::operation_job(&state,f.owner,1,1).unwrap();
    assert!(state.jobs[&id].publication_slots.is_empty());
    assert!(state.jobs[&id].publication_context.is_none());
}

#[test]
fn context_cancel_disposition_is_distinct_from_submission_failure() {
    for failed in [false,true] {
        let f=Fixture::new();let reference=publication_context_fixture(&f,100);
        let expected=f.scheduler.publication_context_declaration(reference).unwrap().lanes[0].domains.iter()
            .map(|domain|PublicationRange {domain:domain.clone(),start:0,end:8}).collect::<Vec<_>>();
        let result=omni_native_runtime::task::block_on(f.scheduler.finish_publications_with_cancel(reference,expected.clone(),failed,true)).unwrap();
        assert!(result.cancelled && result.drained && !result.published);
        assert_eq!(result.failed_lanes.is_empty(),!failed);assert!(result.failed_operations.is_empty());
        // Neither successful replay nor a second cancellation erases failure.
        let replay=omni_native_runtime::task::block_on(f.scheduler.finish_publications(reference,expected,false)).unwrap();
        assert_eq!(replay.failed_lanes,result.failed_lanes);assert!(replay.cancelled);
    }
}
#[test]
fn context_gap_is_cached_terminal_failure_and_reclaims_across_long_session() {
    let f=Fixture::new();
    for id in 100..240 {
        let reference=publication_context_fixture(&f,id);
        let expected=f.scheduler.publication_context_declaration(reference).unwrap().lanes[0].domains.iter()
            .map(|domain|PublicationRange {domain:domain.clone(),start:0,end:8}).collect::<Vec<_>>();
        let first=omni_native_runtime::task::block_on(f.scheduler.finish_publications(reference,expected.clone(),false)).unwrap_err();
        let second=omni_native_runtime::task::block_on(f.scheduler.finish_publications_with_cancel(reference,expected,true,true)).unwrap_err();
        assert!(matches!(first,DataFlowError::Stale(_)));assert_eq!(first.to_string(),second.to_string());
    }
    assert!(f.scheduler.publication_context_declaration(PublicationContextRef {owner:f.owner,request:1,context:100}).is_err());
}

#[test]
fn context_cancel_wakes_queued_waiters_but_waits_original_exported_fence() {
    use std::{future::Future,pin::Pin,task::{Context,Poll,Wake,Waker}};
    struct Noop;
    impl Wake for Noop {fn wake(self:Arc<Self>) {}}
    struct Queued {
        scope:Arc<crate::lifecycle::RequestScope>}
    impl NativeRequestOperation for Queued {
        fn scope(&self)->&Arc<crate::lifecycle::RequestScope> {&self.scope}
        fn identity(&self)->Result<serde_json::Value> {Ok(serde_json::json!({"queued_cancel_test":true}))}
        fn dependencies(&self)->Vec<u64> {vec![3]}
        fn retirement_owner(&self)->Option<u64> {Some(3)}
        fn execute(&self)->Pin<Box<dyn Future<Output=Result<serde_json::Value>>+Send+'_>> {
            Box::pin(async {panic!("cancelled queued work must not execute")})
        }
    }
    let f=Fixture::new();f.writer();let reference=publication_context_fixture(&f,100);
    let domains=context_domains_and_slots(&f,reference,&[(0,0,0,8),(1,2,0,8)]);
    f.scheduler.submit_publication_fence_with_context(f.owner,1,3,2,f.plan(vec![0],vec![2]),f.refs.clone(),false,false,None,
        Some(PublicationContextLane {owner:f.owner,request:1,context:100,lane:0})).unwrap();
    let mut first=f.attach(3,0);let mut second=f.attach(3,1);
    let scope=f.scheduler.request_scopes(&[(f.owner,1)]).unwrap().remove(0);
    f.scheduler.submit_owned_native_io(f.owner,1,4,Arc::new(Queued {scope})).unwrap();
    let observed=f.scheduler.shared.events.observe();
    let mut changed=Box::pin(f.scheduler.shared.events.wait_changed_async(observed));
    let waker=Waker::from(Arc::new(Noop));let mut cx=Context::from_waker(&waker);
    let expected=domains.into_iter().map(|domain|PublicationRange {domain,start:0,end:8}).collect();
    let mut finish=Box::pin(f.scheduler.finish_publications_with_cancel(reference,expected,false,true));
    assert!(matches!(finish.as_mut().poll(&mut cx),Poll::Pending));
    assert!(matches!(changed.as_mut().poll(&mut cx),Poll::Ready(_)),"queued cancellation must notify shared waiters");
    {
        let state=f.scheduler.shared.state.lock();let queued=requests::operation_job(&state,f.owner,1,4).unwrap();
        assert!(state.jobs[&queued].releasable());assert!(state.jobs[&queued].cancelled());
        let producer=requests::operation_job(&state,f.owner,1,3).unwrap();assert!(!state.jobs[&producer].releasable());
    }
    // A repeated poll must still retain the actual exported writes.
    assert!(matches!(finish.as_mut().poll(&mut cx),Poll::Pending));
    unsafe {first.close().unwrap();second.close().unwrap();}
    let result=omni_native_runtime::task::block_on(finish).unwrap();
    assert!(result.cancelled && result.drained && !result.published);
    assert!(result.failed_operations.is_empty() && result.failed_lanes.is_empty());
}

fn add_unrelated_context_index_jobs(f:&Fixture,count:u64) {
    struct Ready(Arc<crate::lifecycle::RequestScope>);
    impl NativeRequestOperation for Ready {
        fn scope(&self)->&Arc<crate::lifecycle::RequestScope> {&self.0}
        fn identity(&self)->Result<serde_json::Value> {Ok(serde_json::json!({"index_fixture":true}))}
        fn execute(&self)->std::pin::Pin<Box<dyn std::future::Future<Output=Result<serde_json::Value>>+Send+'_>> {
            Box::pin(async {Ok(serde_json::json!({"ready":true}))})
        }
    }
    for request in 2..count+2 {
        let scope=f.scheduler.request_scopes(&[(f.owner,request)]).unwrap().remove(0);
        f.scheduler.submit_owned_native_io(f.owner,request,1,Arc::new(Ready(scope))).unwrap();
        omni_native_runtime::task::block_on(f.scheduler.wait_request_selected(f.owner,request,&[1])).unwrap();
    }
}
#[test]
fn context_request_index_ignores_unrelated_jobs_and_preserves_retired_coverage() {
    let f=Fixture::new();f.writer();let reference=publication_context_fixture(&f,100);
    let domains=context_domains_and_slots(&f,reference,&[(0,0,0,8),(1,2,0,8)]);
    add_unrelated_context_index_jobs(&f,40);
    publish_context_child(&f,reference,3,5,vec![0],vec![2],0,8);
    {
        let state=f.scheduler.shared.state.lock();
        let indexed=requests::publication_context::context_operation_jobs(&state,reference).unwrap().collect::<Vec<_>>();
        let mut global=state.jobs.iter().filter_map(|(id,job)|job.publication_context.as_ref()
            .filter(|attachment|attachment.belongs_to(reference)).map(|_|*id)).collect::<Vec<_>>();global.sort_unstable();
        let mut actual=indexed.iter().map(|(_,id)|*id).collect::<Vec<_>>();actual.sort_unstable();
        assert_eq!(actual,global);assert_eq!(indexed.len(),2);assert!(state.jobs.len()>=44);
    }
    f.scheduler.retire_native_operations(f.owner,1,vec![3,5]).unwrap();
    {let state=f.scheduler.shared.state.lock();assert!(requests::publication_context::context_operation_jobs(&state,reference).unwrap().next().is_none());}
    let expected=domains.into_iter().map(|domain|PublicationRange {domain,start:0,end:8}).collect();
    let result=omni_native_runtime::task::block_on(f.scheduler.finish_publications(reference,expected,false)).unwrap();
    assert!(result.published && result.drained);
    for request in 2..42 {
        assert!(matches!(f.scheduler.poll_request_operation(f.owner,request,Some(1)).unwrap()[0].status,TransferStatus::NativeOperation {..}));
    }
    // Reclaim original completed context even while unrelated jobs remain live.
    publication_context_fixture(&f,101);
    assert!(f.scheduler.publication_context_declaration(reference).is_err());
}

#[test]
#[ignore="phase benchmark; run serially after correctness, compare identical original Job membership"]
fn context_request_index_stage_ab_benchmark() {
    for unrelated in [0,40,1024,4096] {
        let f=Fixture::with_record_limit(4,4096,false,8192);f.writer();let reference=publication_context_fixture(&f,100);
        context_domains_and_slots(&f,reference,&[(0,0,0,8),(1,2,0,8)]);
        publish_context_child(&f,reference,3,5,vec![0],vec![2],0,8);
        if unrelated>0 {add_unrelated_context_index_jobs(&f,unrelated);}
        let state=f.scheduler.shared.state.lock();
        let baseline=|| {let mut ids=state.jobs.iter().filter_map(|(id,job)|job.publication_context.as_ref()
            .filter(|attachment|attachment.belongs_to(reference)).map(|_|*id)).collect::<Vec<_>>();ids.sort_unstable();ids};
        let indexed=|| {let mut ids=requests::publication_context::context_operation_jobs(&state,reference).unwrap()
            .into_iter().map(|(_,id)|id).collect::<Vec<_>>();ids.sort_unstable();ids};
        assert_eq!(baseline(),indexed());
for (round,(a,b)) in requests::publication_context::benchmark_context_membership_same_authority(&state,reference).unwrap().into_iter().enumerate() {
    eprintln!("context_index_same_authority unrelated={unrelated} jobs={} round={round} iterations=10000 global_ns={a} request_ns={b}",state.jobs.len());
}

        for round in 0..6 {
            let run=|use_index:bool| {let start=Instant::now();for _ in 0..10000 {std::hint::black_box(if use_index {indexed()}else{baseline()});}start.elapsed()};
            let (a,b)=if round%2==0 {let a=run(false);(a,run(true))}else {let b=run(true);(run(false),b)};
            eprintln!("context_index_phase unrelated={unrelated} jobs={} round={round} iterations=10000 global_ns={} request_ns={}",state.jobs.len(),a.as_nanos(),b.as_nanos());
        }
    }
}

#[test]
fn existing_prefix_original_receipt_authority_and_ack() {
    let f=Fixture::new();
    let templates=vec![(PageIdentity {parameter:"kv".into(),revision:"revision".into(),schema:"fields".into(),component:"keys".into(),page_id:0},f.target.clone())];
    let ids=vec![71,72];
    let metadata=Arc::new(crate::global_param::metadata::redis::RedisMetadata::new_local("existing-prefix-authority").unwrap());
    f.scheduler.submit_prefix_match_compact(f.owner,1,2,templates.clone(),ids.clone(),f.refs.clone(),metadata,None).unwrap();
    omni_native_runtime::task::block_on(f.scheduler.wait_request_selected(f.owner,1,&[2])).unwrap();
    let proof=f.scheduler.prepare_prefix_source_validation(f.owner,1,2,&templates,&ids).unwrap();
    {
        let state=f.scheduler.shared.state.lock();
        f.scheduler.validate_prefix_source_admission_locked(&state,f.owner,1,&proof).unwrap();
        assert!(f.scheduler.validate_prefix_source_admission_locked(&state,f.owner,2,&proof).is_err());
    }
    assert!(f.scheduler.prepare_prefix_source_validation(f.owner,2,2,&templates,&ids).is_err());
    let other=f.scheduler.open_owner().unwrap();
    assert!(f.scheduler.prepare_prefix_source_validation(other,1,2,&templates,&ids).is_err());
    let mut changed=templates.clone();changed[0].1.layout="changed".into();
    assert!(f.scheduler.prepare_prefix_source_validation(f.owner,1,2,&changed,&ids).is_err());
    assert!(f.scheduler.prepare_prefix_source_validation(f.owner,1,2,&templates,&ids[..1]).is_err());
    assert_eq!(f.scheduler.retire_native_operations(f.owner,1,vec![2]).unwrap(),1);
    {
        let state=f.scheduler.shared.state.lock();
        assert!(f.scheduler.validate_prefix_source_admission_locked(&state,f.owner,1,&proof).is_err(),"an owned descriptor Arc cannot authorize an ACKed operation");
    }
    assert!(f.scheduler.prepare_prefix_source_validation(f.owner,1,2,&templates,&ids).is_err());
}

#[test]
fn context_native_writer_joins_original_fences_replay_and_final_coverage() {
    let f=Fixture::new();let reference=publication_context_fixture(&f,100);
    let domains=context_domains_and_slots(&f,reference,&[(0,0,0,8),(1,2,0,8)]);
    let lane=PublicationContextLane {owner:f.owner,request:1,context:100,lane:0};
    let submit=||f.scheduler.submit_context_native_producer(f.owner,1,3,f.plan(vec![0],vec![2]),f.refs.clone(),false,None,lane);
    submit().unwrap();submit().unwrap();
    let mut first=f.attach_native_producer(3,0);let mut second=f.attach_native_producer(3,1);
    f.scheduler.submit_context_publication(reference,0,1,5,f.plan(vec![0],vec![2]).ranks,vec![page(71),page(72)],0,8,false).unwrap();
    unsafe {first.close().unwrap();second.close().unwrap();}
    f.wait(5,|status|matches!(status,TransferStatus::NativeProducerGroup {..}));
    f.scheduler.retire_native_operations(f.owner,1,vec![3,5]).unwrap();
    let expected=domains.into_iter().map(|domain|PublicationRange {domain,start:0,end:8}).collect();
    let completed=omni_native_runtime::task::block_on(f.scheduler.finish_publications(reference,expected,false)).unwrap();
    assert!(completed.published && completed.drained && !completed.cancelled);
    assert!(f.scheduler.submit_context_native_producer(f.owner,1,6,f.plan(vec![1],vec![3]),f.refs.clone(),false,None,lane).is_err());
    let state=f.scheduler.shared.state.lock();assert!(requests::operation_job(&state,f.owner,1,6).is_err());
}

#[test]
fn context_independent_worker_lane_admission_and_shared_engine_publication() {
    let f=Fixture::new();f.writer();let reference=publication_context_fixture(&f,100);
    let domains=context_domains_and_slots(&f,reference,&[(0,0,0,8),(1,2,0,8)]);
    let lane=|lane|PublicationContextLane {owner:f.owner,request:1,context:100,lane};
    let plan=|rank,index|ProducerPlan {allocation_operation:1,pages:vec![],ranks:vec![RankSelection {
        participant:RankComponent {rank,component:0},branch:0,indices:vec![index]}]};
    let submit=|operation,rank,index,caller|f.scheduler.submit_publication_fence_with_context(f.owner,1,operation,2,
        plan(rank,index),f.refs.clone(),false,false,None,Some(lane(caller)));
    submit(3,0,0,1).unwrap();
    f.scheduler.seal_publication_lane(reference,1,false).unwrap();
    submit(4,1,2,2).unwrap(); // another worker remains able to submit its own work
    submit(3,0,0,1).unwrap(); // exact original replay survives its lane closure
    assert!(submit(3,0,0,2).is_err(),"another worker cannot reinterpret this producer");
    assert!(submit(3,0,0,0).is_err(),"engine authority is a different immutable producer admission");
    assert!(submit(6,99,1,2).is_err(),"an undeclared rank cannot hide beside a valid caller");
    let mut mixed=plan(1,3);mixed.ranks.push(RankSelection {participant:RankComponent {rank:99,component:0},branch:0,indices:vec![1]});
    assert!(f.scheduler.submit_publication_fence_with_context(f.owner,1,7,2,mixed,f.refs.clone(),false,false,None,Some(lane(2))).is_err());
    let mut first=f.attach(3,0);let mut second=f.attach(4,1);
    f.scheduler.seal_publication_lane(reference,2,false).unwrap();
    // Worker submission closure does not close the controller's content phase.
    f.scheduler.submit_context_publication(reference,0,1,5,f.plan(vec![0],vec![2]).ranks,vec![page(81),page(82)],0,8,false).unwrap();
    unsafe {first.close().unwrap();second.close().unwrap();}
    f.wait(5,|status|matches!(status,TransferStatus::NativeProducerGroup {..}));
    f.scheduler.retire_native_operations(f.owner,1,vec![3,4,5]).unwrap();
    let expected=domains.into_iter().map(|domain|PublicationRange {domain,start:0,end:8}).collect();
    assert!(omni_native_runtime::task::block_on(f.scheduler.finish_publications(reference,expected,false)).unwrap().published);
    let state=f.scheduler.shared.state.lock();
    for operation in [6,7] {assert!(requests::operation_job(&state,f.owner,1,operation).is_err());}
}

#[test]
fn context_engine_direct_writer_does_not_invent_worker_participants() {
    let f=Fixture::new();let reference=publication_context_fixture(&f,100);
    // A separately admitted invocation with the same registered geometry and
    // explicit engine-only ownership, as used by direct native guards.
    let mut declaration=f.scheduler.publication_context_declaration(reference).unwrap();
    declaration.lanes.retain(|lane|lane.lane==0);
    for domain in &mut declaration.lanes[0].domains {domain.identity=Some(PublicationIdentity::Request {owner_id:f.owner.id,owner_epoch:f.owner.epoch,request:1,context:101});}
    let scope=f.scheduler.request_scopes(&[(f.owner,1)]).unwrap().remove(0);
    let reference=f.scheduler.register_publication_context(scope,101,declaration).unwrap().reference();
    let domains=context_domains_and_slots(&f,reference,&[(0,0,0,8),(1,2,0,8)]);
    let lane=PublicationContextLane {owner:f.owner,request:1,context:101,lane:0};
    f.scheduler.submit_context_native_producer(f.owner,1,3,f.plan(vec![0],vec![2]),f.refs.clone(),false,None,lane).unwrap();
    let mut first=f.attach_native_producer(3,0);let mut second=f.attach_native_producer(3,1);
    f.scheduler.submit_context_publication(reference,0,1,5,f.plan(vec![0],vec![2]).ranks,vec![page(91),page(92)],0,8,false).unwrap();
    unsafe {first.close().unwrap();second.close().unwrap();}
    f.wait(5,|status|matches!(status,TransferStatus::NativeProducerGroup {..}));
    let expected=domains.into_iter().map(|domain|PublicationRange {domain,start:0,end:8}).collect();
    assert!(omni_native_runtime::task::block_on(f.scheduler.finish_publications(reference,expected,false)).unwrap().published);
}

fn materialized_reader_fixture()->(Fixture,Arc<crate::global_param::metadata::redis::RedisMetadata>) {
    let f=Fixture::with_budget(2,16);
    for id in [71,72] {drop(omni_native_runtime::task::block_on(f.store.initialize(&page(id),&f.target,&[id as u8;8])).unwrap());}
    let metadata=Arc::new(crate::global_param::metadata::redis::RedisMetadata::new_local("reader-dag").unwrap());
    f.scheduler.submit_prefix_match_compact(f.owner,1,2,vec![(page(0),f.target.clone())],vec![71,72],f.refs.clone(),metadata.clone(),None).unwrap();
    f.wait(2,|s|matches!(s,TransferStatus::PrefixMatched {pages:2,cancel_requested:false}));
    (f,metadata)
}
fn attach_prepared_reader(f:&Fixture,operation:u64)->crate::memory::ImportedHostRead {
    let (server,client)=UnixStream::pair().unwrap();
    let descriptor=f.scheduler.export_native_host(f.owner,1,operation,RankComponent {rank:0,component:0},server).unwrap();
    assert!(descriptor.read_only);assert!(!descriptor.views.is_empty());
    unsafe {crate::memory::ImportedHostRead::open(descriptor,client).unwrap()}
}
#[test]
fn materialized_reader_original_byte_wait_recovers_and_cancel_preserves_physical_reader() {
    for cancel in [false,true] {
        let (f,metadata)=materialized_reader_fixture();
        let pages=vec![(page(71),f.target.clone()),(page(72),f.target.clone())];
        f.scheduler.submit_native_reader(f.owner,1,3,pages.clone(),f.refs.clone()).unwrap();
        let mut blocking=attach_prepared_reader(&f,3);
        f.scheduler.submit_materialized_readers(f.owner,1,2,11,vec![(10,vec![(page(0),f.target.clone())],vec![71,72])],
            vec![(12,pages,16)],json!({"kind":"reader_ready"}),f.refs.clone(),metadata,None).unwrap();
        f.wait(10,|s|matches!(s,TransferStatus::PrefixMatched {pages:2,..}));
        {
            let state=f.scheduler.shared.state.lock();let ready=requests::operation_job(&state,f.owner,1,11).unwrap();
            assert_eq!(state.jobs[&ready].progress(),Progress::WaitingCapacity);
            let reader=requests::operation_job(&state,f.owner,1,12).unwrap();
            assert!(state.jobs[&reader].pending.as_ref().unwrap().plan.native_events().is_none());
            assert_eq!(state.bytes.active(),16);
        }
        if cancel {
            f.scheduler.cancel_request(f.owner,1).unwrap();
            f.wait(11,|s|matches!(s,TransferStatus::Cancelled));
            let state=f.scheduler.shared.state.lock();let original=requests::operation_job(&state,f.owner,1,3).unwrap();
            assert!(!state.jobs[&original].releasable(),"cancel does not close exported original reader");
        }
        unsafe {blocking.close().unwrap();}
        if cancel {f.wait(3,|s|matches!(s,TransferStatus::Cancelled));}
        else {
            f.wait(11,|s|matches!(s,TransferStatus::NativeOperation {cancel_requested:false,..}));
            let mut reader=attach_prepared_reader(&f,12);
            {let state=f.scheduler.shared.state.lock();assert_eq!(state.bytes.active(),16,"readiness charge moved to original reader");}
            unsafe {reader.close().unwrap();}
            f.wait(12,|s|matches!(s,TransferStatus::NativeRead {cancel_requested:false}));
            f.scheduler.retire_native_operations(f.owner,1,vec![10,11,12]).unwrap();
        }
    }
}
#[test]
fn materialized_reader_missing_page_never_installs_a_grant() {
    let (f,metadata)=materialized_reader_fixture();
    f.scheduler.submit_materialized_readers(f.owner,1,2,11,vec![(10,vec![(page(0),f.target.clone())],vec![71,99])],
        vec![(12,vec![(page(71),f.target.clone()),(page(99),f.target.clone())],16)],json!({"kind":"reader_ready"}),f.refs.clone(),metadata,None).unwrap();
    f.wait(11,|s|matches!(s,TransferStatus::Failed {..}));
    let state=f.scheduler.shared.state.lock();let reader=requests::operation_job(&state,f.owner,1,12).unwrap();
    assert!(state.jobs[&reader].pending.as_ref().is_none_or(|pending|pending.plan.native_events().is_none()));
}
#[test]
fn materialized_reader_lost_host_close_is_not_cancelled_completion() {
    let (f,metadata)=materialized_reader_fixture();
    f.scheduler.submit_materialized_readers(f.owner,1,2,11,vec![(10,vec![(page(0),f.target.clone())],vec![71,72])],
        vec![(12,vec![(page(71),f.target.clone()),(page(72),f.target.clone())],16)],json!({"kind":"reader_ready"}),f.refs.clone(),metadata,None).unwrap();
    f.wait(11,|s|matches!(s,TransferStatus::NativeOperation {cancel_requested:false,..}));
    let reader=attach_prepared_reader(&f,12);f.scheduler.cancel_request(f.owner,1).unwrap();drop(reader);
    f.wait(12,|s|matches!(s,TransferStatus::Failed {quarantined:true,..}));
    let state=f.scheduler.shared.state.lock();let id=requests::operation_job(&state,f.owner,1,12).unwrap();
    assert!(!state.jobs[&id].releasable());
}

#[test]
fn materialized_reader_declared_replay_does_not_reacquire_retired_read() {
    let (f,metadata)=materialized_reader_fixture();
    let identity=json!({"read":2,"receipt":11,"operations":[10,12],"fields":["original"]});
    f.scheduler.submit_materialized_readers_declared(f.owner,1,2,11,vec![10,12,11],1,identity.clone(),|| {
        Ok((vec![(10,vec![(page(0),f.target.clone())],vec![71,72])],
            vec![(12,vec![(page(71),f.target.clone()),(page(72),f.target.clone())],16)],json!({"kind":"reader_ready"})))
    },f.refs.clone(),metadata.clone(),None).unwrap();
    f.wait(11,|s|matches!(s,TransferStatus::NativeOperation {cancel_requested:false,..}));
    let mut reader=attach_prepared_reader(&f,12);
    unsafe {reader.close().unwrap();}
    f.wait(12,|s|matches!(s,TransferStatus::NativeRead {cancel_requested:false}));
    f.scheduler.retire_native_operations(f.owner,1,vec![2]).unwrap();
    let replay=f.scheduler.submit_materialized_readers_declared(f.owner,1,2,11,vec![10,12,11],1,identity.clone(),|| {
        panic!("exact replay must not resolve the retired read")
    },f.refs.clone(),metadata.clone(),None).unwrap();
    assert_eq!(replay.iter().map(|report|report.operation).collect::<Vec<_>>(),vec![10,12,11]);
    let mut changed=identity;changed["fields"]=json!(["changed"]);
    assert!(f.scheduler.submit_materialized_readers_declared(f.owner,1,2,11,vec![10,12,11],1,changed,|| {
        panic!("changed declaration must fail before source acquisition")
    },f.refs.clone(),metadata,None).is_err());
    f.scheduler.retire_native_operations(f.owner,1,vec![10,11,12]).unwrap();
}

struct DeferredNativeFixture {
    scope:Arc<crate::lifecycle::RequestScope>,resolved:bool,bytes:usize,panic:bool,
    preparations:Arc<std::sync::atomic::AtomicUsize>,executions:Arc<std::sync::atomic::AtomicUsize>}
impl NativeRequestOperation for DeferredNativeFixture {
    fn scope(&self)->&Arc<crate::lifecycle::RequestScope> {&self.scope}
    fn identity(&self)->Result<Value> {Ok(json!({"kind":"deferred_native_test","bytes":self.bytes,"panic":self.panic}))}
    fn dependencies(&self)->Vec<u64> {vec![2]}
    fn active_bytes(&self)->usize {if self.resolved {self.bytes}else{0}}
    fn prepare_execution(&self)->Result<Option<Arc<dyn NativeRequestOperation>>> {
        if self.resolved {return Ok(None);}
        self.preparations.fetch_add(1,std::sync::atomic::Ordering::SeqCst);
        assert!(!self.panic,"injected CPU resolution panic");
        Ok(Some(Arc::new(Self {scope:self.scope.clone(),resolved:true,bytes:self.bytes,panic:false,
            preparations:self.preparations.clone(),executions:self.executions.clone()})))
    }
    fn execute(&self)->std::pin::Pin<Box<dyn std::future::Future<Output=Result<Value>>+Send+'_>> {
        Box::pin(async move {
            assert!(self.resolved,"placeholder cannot execute IO");
            self.executions.fetch_add(1,std::sync::atomic::Ordering::SeqCst);
            Ok(json!({"kind":"deferred_native_ready"}))
        })
    }
}
#[test]
fn deferred_native_exact_bytes_wait_in_original_queue_and_cancel_never_executes() {
    for cancel in [false,true] {
        let (f,_metadata)=materialized_reader_fixture();
        let pages=vec![(page(71),f.target.clone()),(page(72),f.target.clone())];
        f.scheduler.submit_native_reader(f.owner,1,3,pages,f.refs.clone()).unwrap();
        let mut blocking=attach_prepared_reader(&f,3);
        let preparations=Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let executions=Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let operation=Arc::new(DeferredNativeFixture {scope:f.scheduler.existing_request_scope(f.owner,1).unwrap(),
            resolved:false,bytes:16,panic:false,preparations:preparations.clone(),executions:executions.clone()});
        f.scheduler.submit_owned_native_io(f.owner,1,11,operation.clone()).unwrap();
        // Exact byte admission has no physical-pool ticket (publicly Queued).
        // Observe the resolved original plan and reducer under the same lock;
        // a prepare callback counter alone precedes installation of that plan.
        let until=Instant::now()+Duration::from_secs(5);
        loop {
            let resolved={let state=f.scheduler.shared.state.lock();
                let id=requests::operation_job(&state,f.owner,1,11).unwrap();let job=&state.jobs[&id];
                job.progress()==Progress::WaitingCapacity && job.pending.as_ref().is_some_and(|pending|pending.bytes==16)};
            if resolved {break;}
            assert!(Instant::now()<until,"exact native byte demand did not reenter original capacity queue");
            std::thread::yield_now();
        }
        assert_eq!(preparations.load(std::sync::atomic::Ordering::SeqCst),1);
        assert_eq!(executions.load(std::sync::atomic::Ordering::SeqCst),0);
        {let state=f.scheduler.shared.state.lock();assert_eq!(state.bytes.active(),16);}
        f.scheduler.submit_owned_native_io(f.owner,1,11,operation).unwrap();
        if cancel {
            f.scheduler.cancel_request(f.owner,1).unwrap();
            f.wait(11,|status|matches!(status,TransferStatus::Cancelled));
            let state=f.scheduler.shared.state.lock();let id=requests::operation_job(&state,f.owner,1,3).unwrap();
            assert!(!state.jobs[&id].releasable(),"cancel cannot drop the original exported reader fence");
        }
        unsafe {blocking.close().unwrap();}
        if !cancel {f.wait(11,|status|matches!(status,TransferStatus::NativeOperation {cancel_requested:false,..}));}
        assert_eq!(preparations.load(std::sync::atomic::Ordering::SeqCst),1);
        assert_eq!(executions.load(std::sync::atomic::Ordering::SeqCst),usize::from(!cancel));
    }
}
#[test]
fn deferred_native_panic_and_impossible_demand_abort_before_io() {
    for (bytes,panic) in [(17,false),(8,true)] {
        let (f,_metadata)=materialized_reader_fixture();
        let executions=Arc::new(std::sync::atomic::AtomicUsize::new(0));
        f.scheduler.submit_owned_native_io(f.owner,1,11,Arc::new(DeferredNativeFixture {
            scope:f.scheduler.existing_request_scope(f.owner,1).unwrap(),resolved:false,bytes,panic,
            preparations:Arc::new(std::sync::atomic::AtomicUsize::new(0)),executions:executions.clone()})).unwrap();
        f.wait(11,|status|matches!(status,TransferStatus::Failed {quarantined:false,..}));
        assert_eq!(executions.load(std::sync::atomic::Ordering::SeqCst),0);
        let state=f.scheduler.shared.state.lock();let id=requests::operation_job(&state,f.owner,1,11).unwrap();
        assert!(state.jobs[&id].releasable());
    }
}

#[test]
fn deferred_native_available_capacity_executes_without_another_io_notification() {
    for bytes in [0,8] {
        let (f,_metadata)=materialized_reader_fixture();
        let executions=Arc::new(std::sync::atomic::AtomicUsize::new(0));
        f.scheduler.submit_owned_native_io(f.owner,1,11,Arc::new(DeferredNativeFixture {
            scope:f.scheduler.existing_request_scope(f.owner,1).unwrap(),resolved:false,bytes,panic:false,
            preparations:Arc::new(std::sync::atomic::AtomicUsize::new(0)),executions:executions.clone()})).unwrap();
        // No blocker is released and no additional job is submitted here.
        f.wait(11,|status|matches!(status,TransferStatus::NativeOperation {cancel_requested:false,..}));
        assert_eq!(executions.load(std::sync::atomic::Ordering::SeqCst),1);
    }
}

struct ChangedNativeAuthority {
    scope:Arc<crate::lifecycle::RequestScope>,next:Option<Arc<dyn NativeRequestOperation>>,after:Vec<u64>,retirement:Option<u64>}
impl NativeRequestOperation for ChangedNativeAuthority {
    fn scope(&self)->&Arc<crate::lifecycle::RequestScope> {&self.scope}
    fn identity(&self)->Result<Value> {Ok(json!({"kind":"changed_native_authority"}))}
    fn dependencies(&self)->Vec<u64> {self.after.clone()}
    fn retirement_owner(&self)->Option<u64> {self.retirement}
    fn prepare_execution(&self)->Result<Option<Arc<dyn NativeRequestOperation>>> {Ok(self.next.clone())}
    fn execute(&self)->std::pin::Pin<Box<dyn std::future::Future<Output=Result<Value>>+Send+'_>> {
        Box::pin(async {panic!("changed authority must never reach physical execution")})
    }
}
#[test]
fn deferred_native_cannot_replace_scope_dependency_or_retirement_owner() {
    for changed in 0..3 {
        let (f,_metadata)=materialized_reader_fixture();
        let scope=f.scheduler.existing_request_scope(f.owner,1).unwrap();
        let next=Arc::new(ChangedNativeAuthority {
            scope:if changed==0 {f.scheduler.request_scopes(&[(f.owner,2)]).unwrap().remove(0)}else{scope.clone()},
            next:None,after:if changed==1 {vec![1]}else{vec![2]},retirement:(changed==2).then_some(1)});
        f.scheduler.submit_owned_native_io(f.owner,1,11,Arc::new(ChangedNativeAuthority {
            scope,next:Some(next),after:vec![2],retirement:None})).unwrap();
        f.wait(11,|status|matches!(status,TransferStatus::Failed {quarantined:false,..}));
        let state=f.scheduler.shared.state.lock();let id=requests::operation_job(&state,f.owner,1,11).unwrap();
        assert!(state.jobs[&id].releasable());
    }
}

struct AllocationReleaseProbe {
    scope:Arc<crate::lifecycle::RequestScope>,scheduler:std::sync::Weak<PhysicalTransfers>,
    refs:Arc<GlobalRequestRefs>,allocations:Vec<u64>}
impl NativeRequestOperation for AllocationReleaseProbe {
    fn scope(&self)->&Arc<crate::lifecycle::RequestScope>{&self.scope}
    fn identity(&self)->Result<serde_json::Value>{Ok(serde_json::json!({"allocations":self.allocations}))}
    fn closing_allocations(&self)->Vec<u64>{self.allocations.clone()}
    fn allocation_release_retry(&self)->bool {!self.allocations.is_empty()}
    fn execute(&self)->std::pin::Pin<Box<dyn std::future::Future<Output=Result<serde_json::Value>>+Send+'_>> {
        Box::pin(async move {
            for allocation in &self.allocations {
                self.scheduler.upgrade().unwrap().release_prepared_allocation_retry(
                    self.scope.owner(),self.scope.request(),*allocation,&self.refs)?;
                self.scheduler.upgrade().unwrap().retire_native_operations(self.scope.owner(),self.scope.request(),vec![*allocation])?;
            }
            Ok(serde_json::json!({"released":!self.allocations.is_empty()}))
        })
    }
}
#[test]
fn exhausted_allocation_waits_old_host_writer_and_borrow_without_occupying_worker() {
    let f=Fixture::new();
    let scope=f.scheduler.request_scopes(&[(f.owner,1)]).unwrap().remove(0);
    let held=f.refs.borrow_allocation_group(&scope,1).unwrap();
    f.scheduler.submit_native_producer(f.owner,1,3,f.plan(vec![0],vec![2]),f.refs.clone()).unwrap();
    let mut a=f.attach_native_producer(3,0);let mut b=f.attach_native_producer(3,1);
    f.scheduler.seal_native_producer_subset(f.owner,1,3,vec![],vec![]).unwrap();
    let scheduler=Arc::new(f.scheduler);
    let probe=|release|Arc::new(AllocationReleaseProbe {scope:scope.clone(),scheduler:Arc::downgrade(&scheduler),refs:f.refs.clone(),allocations:if release {vec![1]} else {vec![]}}) as Arc<dyn NativeRequestOperation>;
    scheduler.submit_owned_native_io(f.owner,1,4,probe(true)).unwrap();
    scheduler.submit_owned_native_io(f.owner,1,5,probe(false)).unwrap();
    omni_native_runtime::task::block_on(scheduler.wait_request_selected(f.owner,1,&[5])).unwrap();
    assert!(matches!(scheduler.poll_request_operation(f.owner,1,Some(4)).unwrap()[0].status,TransferStatus::WaitingDependencies));
    assert!(scheduler.submit_native_producer(f.owner,1,6,ProducerPlan {allocation_operation:1,pages:vec![],ranks:vec![RankSelection {participant:RankComponent {rank:0,component:0},branch:0,indices:vec![1]}]},f.refs.clone()).is_err());
    unsafe {a.close().unwrap();b.close().unwrap();}
    omni_native_runtime::task::block_on(scheduler.wait_request_selected(f.owner,1,&[3])).unwrap();
    // A separate original allocation borrow is not a producer fence. D must
    // park on its exact revision, leaving the sole worker available again.
    scheduler.submit_owned_native_io(f.owner,1,7,probe(false)).unwrap();
    omni_native_runtime::task::block_on(scheduler.wait_request_selected(f.owner,1,&[7])).unwrap();
    assert!(!matches!(scheduler.poll_request_operation(f.owner,1,Some(4)).unwrap()[0].status,TransferStatus::NativeOperation {..}));
    drop(held);
    let reports=omni_native_runtime::task::block_on(scheduler.wait_request_selected(f.owner,1,&[4])).unwrap();
    assert!(matches!(reports[0].status,TransferStatus::NativeOperation {..}));
    assert_eq!(f.refs.private_reserved_pages(),0);
    scheduler.close_owner(f.owner).unwrap();
}

#[test]
fn allocation_completion_cancel_or_unknown_never_releases_open_host_fence() {
    for unknown in [false,true] {
        let f=Fixture::new();let scope=f.scheduler.request_scopes(&[(f.owner,1)]).unwrap().remove(0);
        f.scheduler.submit_native_producer(f.owner,1,3,f.plan(vec![0],vec![2]),f.refs.clone()).unwrap();
        let mut a=f.attach_native_producer(3,0);let mut b=f.attach_native_producer(3,1);
        f.scheduler.seal_native_producer_subset(f.owner,1,3,vec![],vec![]).unwrap();
        let scheduler=Arc::new(f.scheduler);
        let release=Arc::new(AllocationReleaseProbe {scope:scope.clone(),scheduler:Arc::downgrade(&scheduler),refs:f.refs.clone(),allocations:vec![1]});
        scheduler.submit_owned_native_io(f.owner,1,4,release).unwrap();
        scheduler.cancel_request(f.owner,1).unwrap();
        assert!(f.refs.private_reserved_pages()>0,"cancel signal is not physical release");
        if unknown {
            drop(a);drop(b);
            let until=Instant::now()+Duration::from_secs(5);
            loop {
                let status=scheduler.poll_request_operation(f.owner,1,Some(3)).unwrap().remove(0).status;
                if matches!(status,TransferStatus::Failed {quarantined:true,..}) {break;}
                assert!(Instant::now()<until,"unknown Host fence not retained: {status:?}");std::thread::yield_now();
            }
            assert!(matches!(scheduler.release_prepared_allocation(f.owner,1,1,&f.refs),Err(DataFlowError::Quarantined(_))));
            assert!(f.refs.private_reserved_pages()>0);
        } else {
            unsafe {a.close().unwrap();b.close().unwrap();}
            // A multi-operation observation returns on the first failed/cancelled
            // member. Observe each accepted physical job before releasing allocation.
            for operation in [3,4] {
                omni_native_runtime::task::block_on(scheduler.wait_request_selected(f.owner,1,&[operation])).unwrap();
            }
            {let state=scheduler.shared.state.lock();
                for operation in [3,4] {let id=requests::operation_job(&state,f.owner,1,operation).unwrap();
                    assert!(state.jobs[&id].releasable(),"original cancelled job must physically drain");}}
            scheduler.release_prepared_allocation(f.owner,1,1,&f.refs).unwrap();
            assert_eq!(f.refs.private_reserved_pages(),0);
        }
        scheduler.close_owner(f.owner).unwrap();
    }
}

#[test]
fn checkpoint_prefix_source_reads_original_receipt_and_rejects_unconfirmed_or_retired_source() {
    let (f,_metadata)=materialized_reader_fixture();
    let source=f.scheduler.native_prefix_source(f.owner,1,2,4).unwrap();
    assert_eq!(source.matched_rows().unwrap(),8);
    assert_eq!(source.operation(),2);
    assert!(Arc::ptr_eq(source.scope(),&f.scheduler.existing_request_scope(f.owner,1).unwrap()));
    assert!(f.scheduler.native_prefix_source(f.owner,1,2,0).is_err());
    assert!(f.scheduler.native_prefix_source(f.owner,1,0,4).is_err());
    // A source may be constructed before atomic admission, but it cannot
    // fabricate readiness or interpret an allocation receipt as a prefix.
    assert!(f.scheduler.native_prefix_source(f.owner,1,3,4).unwrap().matched_rows().is_err());
    assert!(f.scheduler.native_prefix_source(f.owner,1,1,4).unwrap().matched_rows().is_err());
    assert!(f.scheduler.native_prefix_source(f.owner,1,2,usize::MAX).unwrap().matched_rows().is_err());
    f.scheduler.retire_native_operations(f.owner,1,vec![2]).unwrap();
    assert!(source.matched_rows().is_err());
}

#[test]
fn multi_allocation_completion_replays_retired_first_after_second_borrow_returns() {
    let f=Fixture::new();let scope=f.scheduler.request_scopes(&[(f.owner,1)]).unwrap().remove(0);
    f.scheduler.submit_allocation_request(f.owner,1,vec![(8,AllocationPlan {target:f.target.clone(),page_bytes:8,
        read_pages:vec![].into(),cow_sources:vec![],scratch_pages:4, cow_copy_bytes: Vec::new()})],f.refs.clone()).unwrap();
    f.wait(8,|status|matches!(status,TransferStatus::Prepared {..}));
    let held=f.refs.borrow_allocation_group(&scope,8).unwrap();
    let scheduler=Arc::new(f.scheduler);
    let release=Arc::new(AllocationReleaseProbe {scope:scope.clone(),scheduler:Arc::downgrade(&scheduler),refs:f.refs.clone(),allocations:vec![1,8]});
    scheduler.submit_owned_native_io(f.owner,1,9,release).unwrap();
    let until=Instant::now()+Duration::from_secs(5);
    loop {
        let status=scheduler.poll_request_operation(f.owner,1,Some(9)).unwrap().remove(0).status;
        if matches!(status,TransferStatus::WaitingCapacity) {break;}
        assert!(Instant::now()<until,"second allocation did not park: {status:?}");std::thread::yield_now();
    }
    assert!(scheduler.poll_request_operation(f.owner,1,Some(1)).unwrap().is_empty(),"first allocation already ACKed");
    assert_eq!(f.refs.private_reserved_pages(),4,"only second allocation remains physically owned");
    let noop=Arc::new(AllocationReleaseProbe {scope:scope.clone(),scheduler:Arc::downgrade(&scheduler),refs:f.refs.clone(),allocations:vec![]});
    scheduler.submit_owned_native_io(f.owner,1,10,noop).unwrap();
    omni_native_runtime::task::block_on(scheduler.wait_request_selected(f.owner,1,&[10])).unwrap();
    drop(held);
    let reports=omni_native_runtime::task::block_on(scheduler.wait_request_selected(f.owner,1,&[9])).unwrap();
    assert!(matches!(reports[0].status,TransferStatus::NativeOperation {..}));
    assert!(scheduler.poll_request_operation(f.owner,1,Some(8)).unwrap().is_empty());
    assert_eq!(f.refs.private_reserved_pages(),0);
    scheduler.close_owner(f.owner).unwrap();
}

#[test]
fn allocation_release_races_original_request_close_without_missing_record_panic() {
    for _ in 0..64 {
        let f=Fixture::new();let scheduler=Arc::new(f.scheduler);
        let start=std::sync::Barrier::new(2);
        std::thread::scope(|threads| {
            let release=threads.spawn(|| {start.wait();scheduler.release_prepared_allocation(f.owner,1,1,&f.refs)});
            let close=threads.spawn(|| {start.wait();scheduler.release_request(f.owner,1)});
            let result=release.join().expect("allocation release must not panic on retired request");
            // Two-phase retirement may still own detached payloads. Busy is
            // the existing retry contract; missing identity is never valid.
            assert!(matches!(result,Ok(())|Err(DataFlowError::Busy(_))),"{result:?}");
            close.join().expect("original request close must not panic").unwrap();
        });
        omni_native_runtime::task::block_on(scheduler.wait_request_released(f.owner,1)).unwrap();
        assert_eq!(f.refs.private_reserved_pages(),0);
        // Only the original exact retired request makes this replay succeed.
        scheduler.release_prepared_allocation(f.owner,1,1,&f.refs).unwrap();
        scheduler.close_owner(f.owner).unwrap();
    }
}

#[test]
fn preparation_unknown_host_stage_waits_other_host_and_aborts_unstarted_receipts() {
    use std::{future::Future,pin::Pin,task::{Context,Waker}};
    struct Stage {scope:Arc<crate::lifecycle::RequestScope>,parent:Option<u64>,after:Vec<u64>}
    impl NativeRequestOperation for Stage {
        fn scope(&self)->&Arc<crate::lifecycle::RequestScope> {&self.scope}
        fn identity(&self)->Result<Value> {Ok(json!({"parent":self.parent,"after":self.after}))}
        fn preparation_parent(&self)->Option<u64> {self.parent}
        fn dependencies(&self)->Vec<u64> {self.after.clone()}
        fn execute(&self)->Pin<Box<dyn Future<Output=Result<Value>>+Send+'_>> {
            Box::pin(async {Ok(json!({"stage_ready":true}))})
        }
    }
    let f=Fixture::new();let scope=f.scheduler.request_scopes(&[(f.owner,1)]).unwrap().remove(0);
    f.scheduler.submit_resource_preparation(f.owner,1,vec![(9,PreparationSource::Empty)],f.refs.clone(),vec![],vec![],vec![],None,10,
        Arc::new(Stage {scope:scope.clone(),parent:None,after:vec![9]})).unwrap();
    f.wait(10,|status|matches!(status,TransferStatus::NativeOperation {..}));
    for (producer,receipt,index) in [(12,13,0),(14,15,1)] {
        let stage=Arc::new(Stage {scope:scope.clone(),parent:Some(10),after:vec![10,producer]});
        let declaration=json!({"producer":producer,"receipt":receipt,"index":index,"parent":10});
        f.scheduler.submit_request_work_with_context(f.owner,1,"host_preparation_stage",vec![],vec![],None,receipt,vec![],
            vec![(producer,declaration.clone()),(receipt,declaration)],|_| {
                let mut writer=f.scheduler.prepare_staged_producer_work(f.owner,1,ProducerPlan {
                    allocation_operation:1,pages:vec![],ranks:vec![RankSelection {participant:RankComponent {rank:0,component:0},branch:0,indices:vec![index]}]},f.refs.clone())?;
                writer.after=vec![10];
                Ok(vec![writer,Pending {plan:WorkPlan::NativeOperation(Arc::new(native_operation::NativeOperationWork {operation:stage})),
                    bytes:0,waiting_for:None,after:vec![10,producer],frontier:vec![]}])
            }).unwrap();
    }
    let lost=f.attach_native_producer(12,0);let mut live=f.attach_native_producer(14,0);
    f.scheduler.seal_native_producer_subset(f.owner,1,12,vec![],vec![]).unwrap();
    f.scheduler.seal_native_producer_subset(f.owner,1,14,vec![],vec![]).unwrap();
    // Both are actual exported Host grants. Only the first loses its channel;
    // the second remains a real known fence, not a synthetic sleep or flag.
    drop(lost);
    f.wait(12,|status|matches!(status,TransferStatus::Failed {quarantined:true,..}));
    let mut cancel=Box::pin(f.scheduler.cancel_resource_preparation_and_wait(f.owner,1,10,&f.refs));
    assert!(cancel.as_mut().poll(&mut Context::from_waker(Waker::noop())).is_pending(),
        "unknown sibling must not return while a known Host grant is open");
    assert!(f.refs.private_reserved_pages()>0);
    unsafe {live.close().unwrap();}
    assert!(matches!(omni_native_runtime::task::block_on(cancel),Err(DataFlowError::Quarantined(_))));
    let state=f.scheduler.shared.state.lock();
    for operation in [13,14,15] {
        let id=requests::operation_job(&state,f.owner,1,operation).unwrap();
        assert!(state.jobs[&id].releasable(),"known Host and unstarted dependent receipts must drain: {operation}");
    }
    let unknown=requests::operation_job(&state,f.owner,1,12).unwrap();
    assert_eq!(state.jobs[&unknown].progress(),Progress::Quarantined);
    assert!(!state.jobs[&unknown].releasable());
    drop(state);scope.check().unwrap();
    assert!(f.refs.private_reserved_pages()>0,"unknown stage must retain original allocation");
}

#[test]
fn context_two_allocations_require_each_branch_before_and_after_original_ack() {
    for ack in [false,true] {for publish_second in [false,true] {
        let f=Fixture::new();
        f.scheduler.submit_allocation_request(f.owner,1,vec![(20,AllocationPlan {target:f.target.clone(),page_bytes:8,
            read_pages:vec![].into(),cow_sources:vec![],scratch_pages:4, cow_copy_bytes: Vec::new()})],f.refs.clone()).unwrap();
        f.wait(20,|status|matches!(status,TransferStatus::Prepared {..}));
        let scope=f.scheduler.request_scopes(&[(f.owner,1)]).unwrap().remove(0);
        let domains=(0..2).map(|rank|PublicationDomain {kind:PublicationKind::Kv,resource:"kv".into(),component:"k".into(),rank,
            identity:Some(PublicationIdentity::Request {owner_id:f.owner.id,owner_epoch:f.owner.epoch,request:1,context:100})}).collect::<Vec<_>>();
        let allocations=vec![PublicationAllocation {request:1,operation:1},PublicationAllocation {request:1,operation:20}];
        let declaration=PublicationContextDeclaration {lanes:vec![PublicationLane {lane:0,domains:domains.clone()}],allocations:allocations.clone()};
        let reference=f.scheduler.register_publication_context(scope,100,declaration).unwrap().reference();
        let lane=PublicationContextLane {owner:f.owner,request:1,context:100,lane:0};
        for (index,allocation) in allocations.iter().enumerate() {
            f.scheduler.bind_preparation_slot_ranges(f.owner,1,reference,[(0,0),(1,2)].into_iter().map(|(rank,index)|PublicationSlotRange {
                allocation:*allocation,participant:RankComponent {rank,component:0},branch:0,index,
                range:PublicationRange {domain:domains[rank as usize].clone(),start:0,end:8}}).collect()).unwrap();
            let operation=30+index as u64*2;let group=operation+1;
            let mut plan=f.plan(vec![0],vec![2]);plan.allocation_operation=allocation.operation;
            f.scheduler.submit_context_native_producer(f.owner,1,operation,plan.clone(),f.refs.clone(),false,None,lane).unwrap();
            let mut first=f.attach_native_producer(operation,0);let mut second=f.attach_native_producer(operation,1);
            let publish=index==0 || publish_second;
            if publish {
                f.scheduler.submit_context_publication(reference,0,allocation.operation,group,plan.ranks,
                    vec![page(operation*10),page(operation*10+1)],0,8,false).unwrap();
            }else {f.scheduler.seal_native_producer_subset(f.owner,1,operation,vec![],vec![]).unwrap();}
            unsafe {first.close().unwrap();second.close().unwrap();}
            if publish {
                f.wait(group,|status|matches!(status,TransferStatus::NativeProducerGroup {..}));
                if ack {f.scheduler.retire_native_operations(f.owner,1,vec![operation,group]).unwrap();}
            }else {
                f.wait(operation,|status|matches!(status,TransferStatus::NativeProduced {..}));
                if ack {f.scheduler.retire_native_operations(f.owner,1,vec![operation]).unwrap();}
            }
        }
        let expected=domains.iter().cloned().map(|domain|PublicationRange {domain,start:0,end:8}).collect::<Vec<_>>();
        let scoped=allocations.into_iter().map(|allocation|PublicationAllocationExpectation {allocation,ranges:expected.clone()}).collect();
        let result=omni_native_runtime::task::block_on(f.scheduler.finish_publications_with_allocation_expectations(reference,expected,scoped,false,false));
        if publish_second {assert!(result.unwrap().published);}else {assert!(matches!(result,Err(DataFlowError::Stale(_))),"ack={ack}: {result:?}");}
    }}
}

#[test]
fn context_unknown_first_still_awaits_known_original_host_sibling() {
    use std::{future::Future,task::{Context,Poll,Wake,Waker}};
    struct Noop;impl Wake for Noop {fn wake(self:Arc<Self>) {}}
    for failed in [false,true] {
    eprintln!("context Unknown sibling: failed={failed}, admission");
    let f=Arc::new(Fixture::new());f.writer();let reference=publication_context_fixture(&f,100);
    let domains=context_domains_and_slots(&f,reference,&[(0,0,0,4),(1,2,0,4),(0,1,4,8),(1,3,4,8)]);
    let lane=PublicationContextLane {owner:f.owner,request:1,context:100,lane:0};
    for (operation,a,b) in [(3,0,2),(4,1,3)] {
        f.scheduler.submit_publication_fence_with_context(f.owner,1,operation,2,f.plan(vec![a],vec![b]),f.refs.clone(),false,false,None,Some(lane)).unwrap();
    }
    let lost=f.attach(3,0);let mut healthy=f.attach(3,1);
    let mut pending0=f.attach(4,0);let mut pending1=f.attach(4,1);
// The original group is accepted before its producer becomes Unknown.
    // Normal finish(false) must rely on the scheduler's dependency rejection,
    // not cancellation of every context member, to abort this unexecutable job.
    f.scheduler.submit_context_publication(reference,0,1,5,f.plan(vec![0],vec![2]).ranks,
        vec![page(300),page(301)],0,4,false).unwrap();
    f.scheduler.seal_native_producer_subset(f.owner,1,4,vec![],vec![]).unwrap();
    drop(lost);unsafe {healthy.close().unwrap();}
    f.wait(3,|status|matches!(status,TransferStatus::Failed {quarantined:true,..}));
    let expected=domains.into_iter().map(|domain|PublicationRange {domain,start:0,end:8}).collect();
    // A scheduler bug may spin within one poll, so a Future-local timeout is
    // insufficient. The observer is external and can terminate this test while
    // the owned worker retains the original scope/fences on timeout.
    let (sender,receiver)=std::sync::mpsc::channel();let (polled_sender,polled_receiver)=std::sync::mpsc::channel();let owned=f.clone();
    let waiter=std::thread::spawn(move || {
let mut finish=Box::pin(owned.scheduler.finish_publications(reference,expected,failed));
        let waker=Waker::from(Arc::new(Noop));let mut cx=Context::from_waker(&waker);
        let first=finish.as_mut().poll(&mut cx);
        let _=polled_sender.send(matches!(&first,Poll::Pending));
        let result=match first {Poll::Ready(result)=>result,Poll::Pending=>omni_native_runtime::task::block_on(finish)};
        let _=sender.send(result);
    });
    eprintln!("context Unknown sibling: failed={failed}, finish waiting with both Host ranks");
assert_eq!(polled_receiver.recv_timeout(Duration::from_secs(5)).expect("first finish poll must return; potential cancellation notification busy loop"),true,
        "first finish poll must await both accepted Host ranks");
    unsafe {pending0.close().unwrap();}
    assert!(matches!(receiver.recv_timeout(Duration::from_millis(20)),Err(std::sync::mpsc::RecvTimeoutError::Timeout)),"remaining Host rank must drain");
    unsafe {pending1.close().unwrap();}
    eprintln!("context Unknown sibling: failed={failed}, both Host ranks closed");
    let result=receiver.recv_timeout(Duration::from_secs(5)).unwrap_or_else(|error| {
let states=f.scheduler.shared.state.try_lock().map(|state|[3,4,5].into_iter().map(|operation| {
            let status=requests::operation_job(&state,f.owner,1,operation).ok().map(|id| {
                let job=&state.jobs[&id];(job.progress(),job.releasable(),job.pending.is_some())
            });(operation,status)
        }).collect::<Vec<_>>());
        panic!("context finish failed={failed}: {error}; producer3/producer4/group5 (progress,releasable,pending), None means scheduler lock busy: {states:?}")
    });
    waiter.join().unwrap();
    assert!(matches!(result,Err(DataFlowError::Quarantined(_))));
    let state=f.scheduler.shared.state.lock();
    let lost=requests::operation_job(&state,f.owner,1,3).unwrap();let drained=requests::operation_job(&state,f.owner,1,4).unwrap();
    assert_eq!(state.jobs[&lost].progress(),Progress::Quarantined);
    assert!(!state.jobs[&lost].releasable());assert!(state.jobs[&drained].releasable());
    let group=requests::operation_job(&state,f.owner,1,5).unwrap();
    assert!(state.jobs[&group].releasable(),"Unknown ancestor must abort the queued original group");
    assert!(matches!(state.jobs[&group].progress(),Progress::Failed|Progress::Cancelled));
    }
}

#[test]
fn request_retirement_waits_for_original_cleanup_payload_drop() {
    use crate::global_param::transfers::request_cleanup::RequestCleanup;
    use std::{future::Future,pin::Pin,sync::mpsc,task::{Context,Poll,Wake,Waker}};
    struct WakeOnly;
    impl Wake for WakeOnly {fn wake(self:Arc<Self>) {}}
    struct HeldCleanup {
        scope:Arc<crate::lifecycle::RequestScope>,
        _allocation:Box<dyn Send+Sync>,
        close_entered:mpsc::Sender<()>,
        close_gate:std::sync::Mutex<Option<tokio::sync::oneshot::Receiver<()>>>,
        entered:mpsc::Sender<()>,
        release:std::sync::Mutex<mpsc::Receiver<()>>}
    impl RequestCleanup for HeldCleanup {
        fn scope(&self)->&Arc<crate::lifecycle::RequestScope> {&self.scope}
        fn identity(&self)->Result<serde_json::Value> {Ok(serde_json::json!({"test_original_disposal":true}))}
        fn close(&self)->Pin<Box<dyn Future<Output=Result<()>>+Send+'_>> {
            let gate=self.close_gate.lock().unwrap().take().unwrap();
            self.close_entered.send(()).unwrap();
            Box::pin(async move {gate.await.unwrap();Ok(())})
        }
    }
    impl Drop for HeldCleanup {
        fn drop(&mut self) {
            self.entered.send(()).unwrap();
            self.release.lock().unwrap().recv_timeout(Duration::from_secs(5)).unwrap();
            // The original allocation guard is dropped only after this barrier.
        }
    }
    let f=Fixture::new();f.writer();
    let mut parent0=f.attach(2,0);let mut parent1=f.attach(2,1);
    let scope=f.scheduler.request_scopes(&[(f.owner,1)]).unwrap().remove(0);
    let allocation=f.refs.borrow_allocation_group(&scope,1).unwrap();
    let (close_tx,close_rx)=mpsc::channel();let (allow_close,close_gate)=tokio::sync::oneshot::channel();
    let (entered_tx,entered_rx)=mpsc::channel();let (release_tx,release_rx)=mpsc::channel();
    f.scheduler.submit_request_cleanup(f.owner,1,5,Arc::new(HeldCleanup {
        scope,_allocation:Box::new(allocation),close_entered:close_tx,close_gate:std::sync::Mutex::new(Some(close_gate)),entered:entered_tx,release:std::sync::Mutex::new(release_rx)})).unwrap();
    unsafe {parent0.close().unwrap();parent1.close().unwrap();}
    {
        // Cleanup is noncancellable (Job::accepts_cancellation excludes it).
        // Hold its close Future until release intent has definitely committed.
        assert!(!f.scheduler.release_request(f.owner,1).unwrap());
        close_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        allow_close.send(()).unwrap();
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let status=f.scheduler.request_release_status(f.owner,1);
        let mut wait=Box::pin(f.scheduler.wait_request_released(f.owner,1));
        let waker=Waker::from(Arc::new(WakeOnly));let mut cx=Context::from_waker(&waker);
        let first=matches!(wait.as_mut().poll(&mut cx),Poll::Pending);
        f.scheduler.shared.events.notify();
        let after_unrelated=matches!(wait.as_mut().poll(&mut cx),Poll::Pending);
        let allocation_release=f.scheduler.release_prepared_allocation(f.owner,1,1,&f.refs);
        // Always unblock the real disposer before asserting, including on the
        // broken implementation; no scheduler worker is abandoned by a panic.
        release_tx.send(()).unwrap();
        omni_native_runtime::task::block_on(wait).unwrap();
        assert_eq!(status.unwrap(),false,"retirement visible while original allocation still owned");
        assert!(first && after_unrelated,"observer must await disposal, not merely notification");
        assert!(matches!(allocation_release,Err(DataFlowError::Busy(_))),"detached original ownership must not become missing or completed: {allocation_release:?}");
    }
    f.scheduler.release_prepared_allocation(f.owner,1,1,&f.refs).unwrap();
    assert_eq!(f.backend.pool_usage(&f.target.location).unwrap().available,8);
    assert_eq!(f.refs.private_quarantined_pages(),0);
}

#[test]
fn context_publication_seals_full_selection_above_wire_batch_bound() {
    // Two ordinary bounded producers, each below the wire limit, form one
    // logical publication above it. No model identity or fake completion.
    let ranks=33usize;
    let per_rank=512usize;
    let f=Fixture::with_budget(ranks*per_rank,4*1024*1024);
    let scope=f.scheduler.request_scopes(&[(f.owner,1)]).unwrap().remove(0);
    let domains=(0..ranks).map(|rank|PublicationDomain {kind:PublicationKind::Kv,
        resource:"kv".into(),component:"k".into(),rank:rank as u32,
        identity:Some(PublicationIdentity::Request {owner_id:f.owner.id,owner_epoch:f.owner.epoch,request:1,context:100})}).collect::<Vec<_>>();
    let allocation=PublicationAllocation {request:1,operation:1};
    let reference=f.scheduler.register_publication_context(scope,100,PublicationContextDeclaration {
        lanes:vec![PublicationLane {lane:0,domains:domains.clone()}],allocations:vec![allocation]}).unwrap().reference();
    f.scheduler.bind_preparation_slot_ranges(f.owner,1,reference,domains.iter().enumerate().flat_map(|(rank,domain)| {
        (0..per_rank).map(move |index|PublicationSlotRange {allocation,
            participant:RankComponent {rank:rank as u32,component:0},branch:0,index:rank*per_rank+index,
            range:PublicationRange {domain:domain.clone(),start:index as u64,end:index as u64+1}})
    }).collect()).unwrap();
    let mut guards=Vec::new();
    for part in 0..2 {
        let operation=2+part as u64;
        let plan=ProducerPlan {allocation_operation:1,pages:vec![],ranks:(0..ranks).map(|rank|RankSelection {
            participant:RankComponent {rank:rank as u32,component:0},branch:0,
            indices:(rank*per_rank+part*256..rank*per_rank+(part+1)*256).collect()}).collect()};
        f.scheduler.submit_context_native_producer(f.owner,1,operation,plan,f.refs.clone(),false,None,
            PublicationContextLane {owner:f.owner,request:1,context:100,lane:0}).unwrap();
        for rank in 0..ranks {guards.push(f.attach_native_producer(operation,rank as u32));}
    }
    // Multi-allocation joints collect independently selected parts. A foreign
    // context in a later part must not partially seal the earlier producer.
    let select_parts=|| (0..2).map(|part| {
        let selected=(0..ranks).map(|rank|RankSelection {
            participant:RankComponent {rank:rank as u32,component:0},branch:0,
            indices:(rank*per_rank+part*256..rank*per_rank+(part+1)*256).collect()}).collect::<Vec<_>>();
        let pages=(0..ranks).flat_map(|rank|(part*256..(part+1)*256)
            .map(move |index|page((rank*per_rank+index) as u64+1))).collect::<Vec<_>>();
        f.scheduler.select_context_publication(reference,1,None,&selected,&pages,
            (part*256) as u64,((part+1)*256) as u64).unwrap()
    }).collect::<Vec<_>>();
    let mut invalid=select_parts();invalid[1].reference.context+=1;
    assert!(matches!(f.scheduler.seal_context_publications(invalid),Err(DataFlowError::Invalid(_))));
    {
        let state=f.scheduler.shared.state.lock();
        for operation in [2,3] {
            let id=requests::operation_job(&state,f.owner,1,operation).unwrap();
            let WorkPlan::Producer(work)=&state.jobs[&id].pending.as_ref().unwrap().plan else {panic!("original producer absent")};
            assert!(work.pages.get().is_none(),"invalid joint partially sealed a producer");
        }
    }
    // The normal submission below declares its batch before sealing. The
    // rejected aggregate must leave that original admission path usable.
    let selected=(0..ranks).map(|rank|RankSelection {participant:RankComponent {rank:rank as u32,component:0},
        branch:0,indices:(rank*per_rank..(rank+1)*per_rank).collect()}).collect();
    f.scheduler.submit_context_publication(reference,0,1,5,selected,
        (0..ranks*per_rank).map(|index|page(index as u64+1)).collect(),0,per_rank as u64,false).unwrap();
    for guard in &mut guards {unsafe {guard.close().unwrap();}}
    f.wait(5,|status|matches!(status,TransferStatus::NativeProducerGroup {..}));
    let expected=domains.into_iter().map(|domain|PublicationRange {domain,start:0,end:per_rank as u64}).collect();
    let result=omni_native_runtime::task::block_on(f.scheduler.finish_publications(reference,expected,false)).unwrap();
    assert!(result.published && result.drained);
    f.scheduler.release_request(f.owner,1).unwrap();
    omni_native_runtime::task::block_on(f.scheduler.wait_request_released(f.owner,1)).unwrap();
    assert_eq!(f.refs.private_reserved_pages(),0);
}

#[test]
#[ignore="exclusive CPU: real registry receipt projection and canonical reuse, no IO claims"]
fn publication_receipt_canonical_reuse_local_matrix() {
    use std::hint::black_box;
    let f=Fixture::new();
    for (ordinal,width) in [2usize,27,96].into_iter().enumerate() {
        let id=100+ordinal as u64;
        let scope=f.scheduler.request_scopes(&[(f.owner,1)]).unwrap().remove(0);
        let mut domains=(0..width).map(|i|PublicationDomain {
            kind:if i%3==0 {PublicationKind::History}else{PublicationKind::Kv},
            resource:format!("registered-resource-{i}"),component:format!("component-{i}"),rank:(i%2) as u32,
            identity:Some(PublicationIdentity::Request {owner_id:f.owner.id,owner_epoch:f.owner.epoch,request:1,context:id})}).collect::<Vec<_>>();
        domains.sort();
        let declaration=PublicationContextDeclaration {lanes:vec![PublicationLane {lane:0,domains}],
            allocations:vec![PublicationAllocation {request:1,operation:1}]};
        let reference=f.scheduler.register_publication_context(scope,id,declaration.clone()).unwrap().reference();
        let expected=serde_json::to_value(&declaration).unwrap();
        for round in 0..7 {
            for reuse in if round%2==0 {[false,true]}else{[true,false]} {
                let begin=Instant::now();let n=2000;
                for _ in 0..n {
                    let first=f.scheduler.publication_context_declaration(reference).unwrap();
                    let wire=serde_json::to_value(&first).unwrap();
                    let canonical=if reuse {first}else{f.scheduler.publication_context_declaration(reference).unwrap()};
                    black_box((&wire,&canonical));
                    assert_eq!(wire,expected);assert_eq!(canonical,declaration);
                }
                println!("receipt_canonical_reuse width={width} round={round} reuse={reuse} ns_per_call={}",begin.elapsed().as_nanos()/n);
            }
        }
    }
    f.scheduler.release_request(f.owner,1).unwrap();
    omni_native_runtime::task::block_on(f.scheduler.wait_request_released(f.owner,1)).unwrap();
    f.scheduler.close_owner(f.owner).unwrap();
}
