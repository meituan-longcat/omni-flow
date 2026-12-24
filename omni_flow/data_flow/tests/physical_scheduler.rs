//! Real CPU copies with bounded gates/fault injection, not simulated DMA evidence.
#[path = "physical_scheduler/requests.rs"] mod requests;
#[path = "physical_scheduler/dependencies.rs"] mod dependencies;
use omni_flow_data_flow_v2::{Transport, types::{Result,TransferKind},
    global_param::{local_transport::LocalTransport,replicas::*,transfers::*}};
use parking_lot::{Mutex,Condvar};
use std::{sync::{Arc,atomic::{AtomicU8,AtomicUsize,Ordering}},time::{Instant,Duration},thread};
fn page(id:u64)->PageIdentity {PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"data".into(),page_id:id}}
fn key(pool:&str)->ReplicaKey {ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}}}
struct Backend {cpu:Arc<LocalTransport>,blocked:Mutex<bool>,wake:Condvar,entered:AtomicUsize,mode:AtomicU8,order:Mutex<Vec<u32>>,
    free_on_capacity:Mutex<Vec<Allocation>>,
    batches:Mutex<Vec<usize>>, allocations:Mutex<Vec<usize>>, frees:Mutex<Vec<usize>>}
impl Backend {
    fn release(&self) {*self.blocked.lock()=false;self.wake.notify_all();}
    fn wait_entered(&self,n:usize) {let until=Instant::now()+Duration::from_secs(2);while self.entered.load(Ordering::SeqCst)<n {assert!(Instant::now()<until);thread::sleep(Duration::from_millis(1));}}
}
impl Transport for Backend {
    fn pool_usage(&self,location:&Location)->Result<omni_flow_data_flow_v2::memory::PoolUsage> {self.cpu.pool_usage(location)}
    fn capacity_events(&self)->Option<Arc<omni_flow_data_flow_v2::memory::CapacityEvents>> {self.cpu.capacity_events()}
    fn allocate_replica(&self,l:&Location,b:usize)->Result<Allocation> {self.cpu.allocate_replica(l,b)}
    fn free_group(&self,allocations:&[Allocation])->Result<()> {self.frees.lock().push(allocations.len());self.cpu.free_group(allocations)}
    fn free_replica(&self,a:&Allocation)->Result<()> {self.cpu.free_replica(a)}
    fn allocate_replicas(&self,l:&Location,b:usize,n:usize)->Result<Vec<Allocation>> {self.allocations.lock().push(n);self.cpu.allocate_replicas(l,b,n)}
    fn allocate_requests(&self,l:&Location,b:usize,counts:&[usize])->Result<Vec<Result<Vec<Allocation>>>> {
        self.allocations.lock().push(counts.iter().sum());
        if self.mode.load(Ordering::SeqCst) == 3 {
            return Ok(counts.iter().map(|_| Err(omni_flow_data_flow_v2::DataFlowError::Exhausted("permanent exhaustion".into()))).collect());
        }
        let results = self.cpu.allocate_requests(l,b,counts)?;
        if results.iter().any(|result| matches!(result, Err(omni_flow_data_flow_v2::DataFlowError::Capacity(_)))) {
            let held = std::mem::take(&mut *self.free_on_capacity.lock());
            if !held.is_empty() { self.cpu.free_replicas(&held)?; }
        }
        Ok(results)
    }
    fn free_replicas(&self,a:&[Allocation])->Result<()> {self.frees.lock().push(a.len());self.cpu.free_replicas(a)}
    fn write_replica(&self,a:&Allocation,b:&[u8])->Completion {self.cpu.write_replica(a,b)}
    fn read_replica(&self,a:&Allocation)->Result<Vec<u8>> {self.cpu.read_replica(a)}
    fn copy_replicas_async(self:Arc<Self>,copies:Vec<(Allocation,Allocation)>)->std::pin::Pin<Box<dyn std::future::Future<Output=Completion>+Send>> {
        Box::pin(async move {
            self.batches.lock().push(copies.len());
            self.order.lock().extend(copies.iter().map(|(a,_)|a.slot));self.entered.fetch_add(copies.len(),Ordering::SeqCst);
            let owner=self.clone();let ready=omni_native_runtime::io::submit_blocking(move || {
                let until=Instant::now()+Duration::from_secs(2);let mut blocked=owner.blocked.lock();
                while *blocked {let now=Instant::now();if now>=until {return false;}owner.wake.wait_for(&mut blocked,until-now);}true
            }).unwrap().await.expect("test gate completion");
            if !ready {return Completion::FailedSafe("test gate deadline".into());}
            match self.mode.load(Ordering::SeqCst) {
                1=>Completion::FailedSafe("injected".into()),
                2=>Completion::Unknown("injected uncertain completion".into()),
                _=>self.cpu.clone().copy_replicas_async(copies).await}
        })
    }
}
fn fixture(workers:usize,bytes:usize)->(Arc<Backend>,Arc<ReplicaStore>,PhysicalTransfers) {
    fixture_with_metadata(workers,bytes,None)
}
fn fixture_with_metadata(workers:usize,bytes:usize,metadata:Option<Arc<dyn omni_flow_data_flow_v2::global_param::metadata::ReplicaMetadata>>)
    ->(Arc<Backend>,Arc<ReplicaStore>,PhysicalTransfers) {
    let cpu=Arc::new(LocalTransport::default());for pool in ["a","b","c"] {cpu.register_location(key(pool).location,16,8).unwrap();}
    let backend=Arc::new(Backend {cpu,blocked:Mutex::new(false),wake:Condvar::new(),entered:AtomicUsize::new(0),mode:AtomicU8::new(0),order:Mutex::new(Vec::new()),
        batches:Mutex::new(Vec::new()),allocations:Mutex::new(Vec::new()),frees:Mutex::new(Vec::new()),free_on_capacity:Mutex::new(Vec::new())});
    let store=Arc::new(ReplicaStore::with_metadata(backend.clone(),metadata));for id in 1..=4 {drop(omni_native_runtime::task::block_on(store.initialize(&page(id),&key("a"),&[id as u8;8])).unwrap());}
    let scheduler=PhysicalTransfers::new(3,store.clone(),TransferLimits {workers,capacity:3,reserved_demand:1,max_records:8,max_active_bytes:bytes,aging_ms:1000}).unwrap();
    (backend,store,scheduler)
}
fn plan(id:u64,kind:TransferKind)->TransferPlan {TransferPlan {page:page(id),source:key("a"),target:key("b"),kind,retire_source:false,queue_timeout:None}}
#[test]
fn canonical_waiters_share_real_copy_and_cancel_only_their_own_interest() {
    for cancel in [false,true] {
        let (backend,store,s)=fixture(2,32);*backend.blocked.lock()=true;
        let canonical=s.submit(plan(1,TransferKind::Preload)).unwrap();backend.wait_entered(1);
        let waiter=s.submit(plan(1,TransferKind::Demand)).unwrap();
        if cancel {s.cancel(waiter).unwrap();}
        backend.release();assert!(matches!(done(&s,canonical),TransferStatus::Complete {..}));
        assert!(if cancel {matches!(done(&s,waiter),TransferStatus::Cancelled)} else {matches!(done(&s,waiter),TransferStatus::Complete {..})});
        assert_eq!(backend.entered.load(Ordering::SeqCst),1,"canonical waiter must not duplicate physical IO");
        assert_eq!(store.acquire(&page(1),&key("b")).unwrap().read().unwrap(),vec![1;8]);
    }
}
#[test]
fn demand_promotes_queued_canonical_preload_without_duplicate_copy() {
    let (backend,store,original)=fixture(1,64);drop(original);
    let scheduler=PhysicalTransfers::new(3,store.clone(),TransferLimits {workers:1,capacity:8,reserved_demand:1,max_records:16,max_active_bytes:64,aging_ms:1000}).unwrap();
    *backend.blocked.lock()=true;let running=scheduler.submit(plan(1,TransferKind::Demand)).unwrap();backend.wait_entered(1);
    let older=scheduler.submit(plan(2,TransferKind::Preload)).unwrap();
    let preload=scheduler.submit(plan(3,TransferKind::Preload)).unwrap();let demand=scheduler.submit(plan(3,TransferKind::Demand)).unwrap();
    let promoted_slot=store.acquire(&page(3),&key("a")).unwrap().allocation().slot;
    backend.release();
    for token in [running,older,preload,demand] {assert!(matches!(done(&scheduler,token),TransferStatus::Complete {..}));}
    assert_eq!(backend.order.lock()[1],promoted_slot);assert_eq!(backend.entered.load(Ordering::SeqCst),3);
}
#[test]
fn cancelled_canonical_does_not_cancel_independent_waiter() {
    let (backend,store,s)=fixture(2,32);*backend.blocked.lock()=true;
    let canonical=s.submit(plan(1,TransferKind::Preload)).unwrap();backend.wait_entered(1);
    let waiter=s.submit(plan(1,TransferKind::Demand)).unwrap();s.cancel(canonical).unwrap();
    backend.release();assert!(matches!(done(&s,canonical),TransferStatus::Cancelled));
    assert!(matches!(done(&s,waiter),TransferStatus::Complete {..}));
    assert_eq!(store.acquire(&page(1),&key("b")).unwrap().read().unwrap(),vec![1;8]);
}
#[test]
fn unknown_canonical_quarantines_only_actual_io_not_unstarted_waiters() {
    let (backend,_,scheduler)=fixture(2,32);*backend.blocked.lock()=true;backend.mode.store(2,Ordering::SeqCst);
    let canonical=scheduler.submit(plan(1,TransferKind::Preload)).unwrap();backend.wait_entered(1);
    let waiter=scheduler.submit(plan(1,TransferKind::Demand)).unwrap();backend.release();
    assert!(matches!(done(&scheduler,canonical),TransferStatus::Failed {quarantined:true,..}));
    assert!(matches!(done(&scheduler,waiter),TransferStatus::Failed {quarantined:false,..}));
    assert_eq!(scheduler.quarantined_bytes(),8);assert_eq!(backend.entered.load(Ordering::SeqCst),1);
    backend.mode.store(0,Ordering::SeqCst);let independent=scheduler.submit(plan(2,TransferKind::Demand)).unwrap();
    assert!(matches!(done(&scheduler,independent),TransferStatus::Complete {..}));
}
#[test]
fn batch_admission_is_atomic_and_failed_batch_releases_all_pins() {
    let (backend,store,s)=fixture(1,8);*backend.blocked.lock()=true;
    let running=s.submit(plan(1,TransferKind::Demand)).unwrap();backend.wait_entered(1);
    assert!(s.submit_batch(vec![plan(2,TransferKind::Demand),plan(3,TransferKind::Demand),plan(4,TransferKind::Demand)]).is_err());
    assert!(s.submit_batch(vec![plan(2,TransferKind::Demand),plan(2,TransferKind::Demand)]).is_err());
    omni_native_runtime::task::block_on(store.evict(&page(2),&key("a"))).unwrap();
    assert_eq!(backend.entered.load(Ordering::SeqCst),1);
    let tokens=s.submit_batch(vec![plan(3,TransferKind::Demand),plan(4,TransferKind::Demand)]).unwrap();
    assert!(s.status_batch(&tokens).unwrap().iter().all(|v|matches!(v,TransferStatus::Queued)));
    assert!(s.cancel_batch(&[tokens[0],TransferToken {epoch:3,id:u64::MAX}]).is_err());
    assert!(s.status_batch(&tokens).unwrap().iter().all(|v|matches!(v,TransferStatus::Queued)));
    assert!(s.cancel_batch(&tokens).unwrap().iter().all(|v|matches!(v,TransferStatus::Cancelled)));
    backend.release();done(&s,running);
}

#[test]
fn batch_cancel_waits_for_active_io_and_no_deadline_jobs_remain_pollable() {
    let (backend,store,s)=fixture(1,8);*backend.blocked.lock()=true;
    let running=s.submit(plan(1,TransferKind::Demand)).unwrap();backend.wait_entered(1);
    let queued=s.submit(plan(2,TransferKind::Demand)).unwrap();
    thread::sleep(Duration::from_millis(20));
    assert!(matches!(s.status(queued).unwrap(),TransferStatus::Queued));
    let status=s.cancel_batch(&[running,queued]).unwrap();
    assert!(matches!(status[0],TransferStatus::CancelRequested));
    assert!(matches!(status[1],TransferStatus::Cancelled));
    assert!(s.forget(running).is_err());assert!(omni_native_runtime::task::block_on(store.evict(&page(1),&key("a"))).is_err());
    omni_native_runtime::task::block_on(store.evict(&page(2),&key("a"))).unwrap();
    backend.release();
    assert!(matches!(done(&s,running),TransferStatus::Cancelled));
    assert!(store.acquire(&page(1),&key("b")).is_err());
    s.forget(running).unwrap();s.forget(queued).unwrap();
}

#[test]
fn cancelled_unknown_completion_still_quarantines_physical_ownership() {
    let (backend,store,s)=fixture(1,8);*backend.blocked.lock()=true;backend.mode.store(2,Ordering::SeqCst);
    let token=s.submit(plan(1,TransferKind::Demand)).unwrap();backend.wait_entered(1);
    assert!(matches!(s.cancel_batch(&[token]).unwrap()[0],TransferStatus::CancelRequested));
    backend.release();assert!(matches!(done(&s,token),TransferStatus::Failed {quarantined:true,..}));
    assert!(omni_native_runtime::task::block_on(store.evict(&page(1),&key("a"))).is_err());assert!(s.forget(token).is_err());assert_eq!(s.quarantined_bytes(),8);
    assert!(matches!(s.status(token).unwrap(),TransferStatus::Failed {quarantined:true,..}));
}
fn done(s:&PhysicalTransfers,t:TransferToken)->TransferStatus {
    let until=Instant::now()+Duration::from_secs(3);
    loop {let status=s.status(t).unwrap();if !matches!(status,TransferStatus::Queued|TransferStatus::WaitingCapacity|TransferStatus::Running|TransferStatus::CancelRequested) {return status;}
        assert!(Instant::now()<until);thread::sleep(Duration::from_millis(1));}
}
#[test]
fn queued_records_do_not_pin_sources_and_reserved_demand_capacity() {
    let (backend,store,s)=fixture(1,8);*backend.blocked.lock()=true;
    let first=s.submit(plan(1,TransferKind::Preload)).unwrap();backend.wait_entered(1);
    let second=s.submit(plan(2,TransferKind::Preload)).unwrap();
    assert!(s.submit(plan(3,TransferKind::Offload)).is_err());
    let demand=s.submit(plan(3,TransferKind::Demand)).unwrap();
    assert!(s.submit(plan(4,TransferKind::Demand)).is_err());
    omni_native_runtime::task::block_on(store.evict(&page(2),&key("a"))).unwrap();
    assert!(!s.cancel(first).unwrap());assert!(s.forget(first).is_err());
    assert!(s.cancel(second).unwrap());assert!(matches!(s.status(second).unwrap(),TransferStatus::Cancelled));
    backend.release();assert!(matches!(done(&s,first),TransferStatus::Cancelled));assert!(matches!(done(&s,demand),TransferStatus::Complete {..}));
    s.forget(second).unwrap();assert!(s.status(second).is_err());
    assert!(s.status(TransferToken {epoch:4,id:first.id}).is_err());
}
#[test]
fn active_byte_budget_serializes_otherwise_independent_pages() {
    let (backend,_,s)=fixture(2,8);*backend.blocked.lock()=true;
    let a=s.submit(plan(1,TransferKind::Demand)).unwrap();backend.wait_entered(1);
    let b=s.submit(plan(2,TransferKind::Demand)).unwrap();
    assert!(matches!(s.status(b).unwrap(),TransferStatus::Queued));
    let waiter=s.submit(plan(1,TransferKind::Demand)).unwrap();
    assert!(matches!(s.status(waiter).unwrap(),TransferStatus::Queued));
    assert_eq!(backend.entered.load(Ordering::SeqCst),1);
    backend.release();assert!(matches!(done(&s,a),TransferStatus::Complete {..}));assert!(matches!(done(&s,b),TransferStatus::Complete {..}));
    assert!(matches!(done(&s,waiter),TransferStatus::Complete {..}));assert_eq!(backend.entered.load(Ordering::SeqCst),2);
}
#[test]
fn workers_overlap_independent_pages_when_budget_allows() {
    let (backend,_,s)=fixture(2,16);*backend.blocked.lock()=true;
    let a=s.submit(plan(1,TransferKind::Demand)).unwrap();let b=s.submit(plan(2,TransferKind::Demand)).unwrap();
    backend.wait_entered(2);backend.release();
    assert!(matches!(done(&s,a),TransferStatus::Complete {..}));assert!(matches!(done(&s,b),TransferStatus::Complete {..}));
}
#[test]
fn queue_deadline_releases_pin_without_copying() {
    let (backend,store,s)=fixture(1,8);*backend.blocked.lock()=true;
    let a=s.submit(plan(1,TransferKind::Demand)).unwrap();backend.wait_entered(1);
    let mut queued=plan(2,TransferKind::Demand);queued.queue_timeout=Some(Duration::from_millis(5));
    let b=s.submit(queued).unwrap();thread::sleep(Duration::from_millis(15));backend.release();
    done(&s,a);assert!(matches!(done(&s,b),TransferStatus::Expired));
    assert_eq!(backend.entered.load(Ordering::SeqCst),1);omni_native_runtime::task::block_on(store.evict(&page(2),&key("a"))).unwrap();
}
#[test]
fn idle_workers_expire_waiters_before_blocked_io_completes_and_resume_after_release() {
    let (backend,_,scheduler)=fixture(4,8);*backend.blocked.lock()=true;
    let active=scheduler.submit(plan(1,TransferKind::Demand)).unwrap();
    backend.wait_entered(1);
    let mut queued=plan(2,TransferKind::Demand);
    queued.queue_timeout=Some(Duration::from_millis(20));
    // No completion/capacity notification may be needed for the idle workers
    // to notice this deadline. The first transfer still owns the byte budget.
    assert!(matches!(done(&scheduler,scheduler.submit(queued).unwrap()),TransferStatus::Expired));
    assert_eq!(backend.entered.load(Ordering::SeqCst),1);
    backend.release();assert!(matches!(done(&scheduler,active),TransferStatus::Complete {..}));
    assert!(matches!(done(&scheduler,scheduler.submit(plan(2,TransferKind::Demand)).unwrap()),TransferStatus::Complete {..}));
}
#[test]
fn offload_retirement_waits_for_readers_and_keeps_completed_copy() {
    let (_,store,s)=fixture(1,8);let reader=store.acquire(&page(1),&key("a")).unwrap();
    let mut offload=plan(1,TransferKind::Offload);offload.retire_source=true;
    let id=s.submit(offload).unwrap();
    assert!(matches!(done(&s,id),TransferStatus::Complete {source_retired:false,retirement_error:Some(_),..}));
    assert_eq!(store.acquire(&page(1),&key("b")).unwrap().read().unwrap(),vec![1;8]);
    drop(reader);let mut offload=plan(1,TransferKind::Offload);offload.retire_source=true;
    assert!(matches!(done(&s,s.submit(offload).unwrap()),TransferStatus::Complete {source_retired:true,..}));
    assert!(store.acquire(&page(1),&key("a")).is_err());
}
#[test]
fn unknown_completion_retains_source_and_scheduler_byte_reservation() {
    let (backend,store,s)=fixture(1,8);backend.mode.store(2,Ordering::SeqCst);
    let id=s.submit(plan(1,TransferKind::Demand)).unwrap();
    assert!(matches!(done(&s,id),TransferStatus::Failed {quarantined:true,..}));
    assert_eq!(s.quarantined_bytes(),8);assert!(s.active());
    assert!(omni_native_runtime::task::block_on(store.evict(&page(1),&key("a"))).is_err());
    assert!(s.forget(id).is_err());assert_eq!(s.quarantined_bytes(),8);
    let mut next=plan(2,TransferKind::Demand);next.queue_timeout=Some(Duration::from_millis(5));
    assert!(matches!(done(&s,s.submit(next).unwrap()),TransferStatus::Expired));
    assert_eq!(backend.entered.load(Ordering::SeqCst),1);
}
#[test]
fn safe_failure_returns_budget_and_preserves_source() {
    let (backend,store,s)=fixture(1,8);backend.mode.store(1,Ordering::SeqCst);
    let id=s.submit(plan(1,TransferKind::Demand)).unwrap();
    assert!(matches!(done(&s,id),TransferStatus::Failed {quarantined:false,..}));assert!(!s.active());
    assert_eq!(s.quarantined_bytes(),0);backend.mode.store(0,Ordering::SeqCst);
    assert!(matches!(done(&s,s.submit(plan(1,TransferKind::Demand)).unwrap()),TransferStatus::Complete {..}));
    assert_eq!(store.acquire(&page(1),&key("b")).unwrap().read().unwrap(),vec![1;8]);
}

#[test]
fn demand_precedes_younger_background_work_and_records_require_acknowledgement() {
    let (backend,store,s)=fixture(1,8);*backend.blocked.lock()=true;
    let first=s.submit(plan(1,TransferKind::Preload)).unwrap();backend.wait_entered(1);
    let background=s.submit(plan(2,TransferKind::Preload)).unwrap();
    let demand=s.submit(plan(3,TransferKind::Demand)).unwrap();
    let demand_slot=store.acquire(&page(3),&key("a")).unwrap().allocation().slot;
    backend.release();done(&s,first);done(&s,background);done(&s,demand);
    assert_eq!(backend.order.lock()[1],demand_slot);
    for _ in 0..5 {done(&s,s.submit(plan(4,TransferKind::Demand)).unwrap());}
    assert!(s.submit(plan(4,TransferKind::Demand)).is_err());
    s.forget(first).unwrap();assert!(matches!(done(&s,s.submit(plan(4,TransferKind::Demand)).unwrap()),TransferStatus::Complete {..}));
}
#[test]
fn same_page_different_destinations_do_not_execute_together() {
    let (backend,_,s)=fixture(2,16);*backend.blocked.lock()=true;
    let first=s.submit(plan(1,TransferKind::Demand)).unwrap();backend.wait_entered(1);
    let mut second=plan(1,TransferKind::Demand);second.target=key("c");let second=s.submit(second).unwrap();
    assert!(matches!(s.status(second).unwrap(),TransferStatus::Queued));backend.release();
    assert!(matches!(done(&s,first),TransferStatus::Complete {..}));assert!(matches!(done(&s,second),TransferStatus::Complete {..}));
}

#[test]
fn admitted_pages_use_one_allocation_and_copy_wave_without_batch_fill_delay() {
    let (backend, store, scheduler) = fixture(1, 24);
    let tokens = scheduler.submit_batch((1..=3).map(|id| plan(id, TransferKind::Demand)).collect()).unwrap();
    for (id, token) in (1..=3).zip(&tokens) {
        assert!(matches!(done(&scheduler, *token), TransferStatus::Complete { .. }));
        assert_eq!(store.acquire(&page(id), &key("b")).unwrap().read().unwrap(), vec![id as u8; 8]);
    }
    assert_eq!(*backend.allocations.lock(), vec![3]);
    assert_eq!(*backend.batches.lock(), vec![3]);
    assert!(scheduler.forget_batch(&[tokens[0], TransferToken { epoch: 3, id: 999 }]).is_err());
    assert!(scheduler.status(tokens[0]).is_ok(), "invalid batch ACK cannot partially delete records");
    scheduler.forget_batch(&tokens).unwrap();
    assert!(scheduler.status(tokens[0]).is_err());
}

#[test]
fn compatible_physical_routes_batch_distinct_resources_and_preserve_cancellation() {
    for cancel in [false,true] {
        let (backend,store,scheduler)=fixture(1,24);
        let mut other_page=page(5);other_page.parameter="history".into();
        let mut other_source=key("a");other_source.layout="other-layout".into();
        let mut other_target=key("c");other_target.layout="other-layout".into();
        drop(omni_native_runtime::task::block_on(store.initialize(&other_page,&other_source,&[9;8])).unwrap());
        *backend.blocked.lock()=true;
        let other=TransferPlan {page:other_page.clone(),source:other_source,target:other_target.clone(),
            kind:TransferKind::Demand,retire_source:false,queue_timeout:None};
        let tokens=scheduler.submit_batch(vec![plan(1,TransferKind::Demand),other]).unwrap();
        backend.wait_entered(2);
        if cancel {scheduler.cancel(tokens[0]).unwrap();assert!(matches!(scheduler.status(tokens[0]).unwrap(),TransferStatus::CancelRequested));}
        assert!(store.acquire(&other_page,&other_target).is_err(),"no publication before physical completion");
        backend.release();
        let first=done(&scheduler,tokens[0]);
        if cancel {assert!(matches!(first,TransferStatus::Cancelled));}
        else {assert!(matches!(first,TransferStatus::Complete {..}));}
        assert!(matches!(done(&scheduler,tokens[1]),TransferStatus::Complete {..}));
        assert_eq!(store.acquire(&other_page,&other_target).unwrap().read().unwrap(),vec![9;8]);
        assert_eq!(*backend.batches.lock(),vec![2],"different layouts/pools use one compatible physical submission");
        scheduler.forget_batch(&tokens).unwrap();
    }
}

#[test]
fn mixed_pool_wave_does_not_wait_for_an_unrelated_full_destination() {
    let (backend,store,scheduler)=fixture(1,24);
    let held=backend.cpu.allocate_replicas(&key("b").location,8,16).unwrap();
    let mut other=plan(2,TransferKind::Demand);other.target=key("c");
    let tokens=scheduler.submit_batch(vec![plan(1,TransferKind::Demand),other]).unwrap();
    assert!(matches!(done(&scheduler,tokens[1]),TransferStatus::Complete {..}));
    wait_capacity(&scheduler,tokens[0]);
    assert_eq!(store.acquire(&page(2),&key("c")).unwrap().read().unwrap(),vec![2;8]);
    backend.cpu.free_replicas(&held).unwrap();
    assert!(matches!(done(&scheduler,tokens[0]),TransferStatus::Complete {..}));
    scheduler.forget_batch(&tokens).unwrap();
}

#[test]
fn one_wave_with_three_requests_and_two_slots_completes_two_requests() {
    let (backend, store, scheduler) = fixture(1, 24);
    let held = backend.cpu.allocate_replicas(&key("b").location, 8, 14).unwrap();
    let tokens = scheduler.submit_batch((1..=3).map(|id| plan(id, TransferKind::Demand)).collect()).unwrap();
    assert!(matches!(done(&scheduler, tokens[0]), TransferStatus::Complete { .. }));
    assert!(matches!(done(&scheduler, tokens[1]), TransferStatus::Complete { .. }));
    wait_capacity(&scheduler, tokens[2]);
    assert_eq!(*backend.batches.lock(), vec![2]);
    assert!(scheduler.forget(tokens[2]).is_err());
    backend.cpu.free_replicas(&held).unwrap();
    assert!(matches!(done(&scheduler, tokens[2]), TransferStatus::Complete { .. }));
    assert_eq!(store.acquire(&page(3), &key("b")).unwrap().read().unwrap(), vec![3;8]);
    assert_eq!(*backend.batches.lock(), vec![2,1]);
}

fn wait_capacity(scheduler: &PhysicalTransfers, token: TransferToken) {
    let until = Instant::now() + Duration::from_secs(3);
    while !matches!(scheduler.status(token).unwrap(), TransferStatus::WaitingCapacity) {
        assert!(Instant::now() < until, "capacity wait was not reached");
        thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn full_pool_wait_does_not_spin_or_block_other_routes_and_cancel_releases_admission() {
    let (backend, store, scheduler) = fixture(2, 24);
    let held = backend.cpu.allocate_replicas(&key("b").location, 8, 16).unwrap();
    let waiting = scheduler.submit(plan(1, TransferKind::Preload)).unwrap();
    wait_capacity(&scheduler, waiting);
    let attempts = backend.allocations.lock().len();
    for _ in 0..100 { assert!(matches!(scheduler.status(waiting).unwrap(), TransferStatus::WaitingCapacity)); }
    let mut other = plan(2, TransferKind::Demand); other.target = key("c");
    assert!(matches!(done(&scheduler, scheduler.submit(other).unwrap()), TransferStatus::Complete { .. }));
    omni_native_runtime::task::block_on(store.evict(&page(2), &key("c"))).unwrap(); // unrelated pool free must not retry b
    thread::sleep(Duration::from_millis(30));
    assert_eq!(backend.allocations.lock().len(), attempts + 1);
    assert!(scheduler.active());
    assert!(scheduler.cancel(waiting).unwrap());
    omni_native_runtime::task::block_on(store.evict(&page(1), &key("a"))).unwrap(); // no source pin survives waiting
    assert!(!scheduler.active());
    scheduler.forget(waiting).unwrap();
    backend.cpu.free_replicas(&held).unwrap();
}

#[test]
fn free_between_failed_reservation_and_wait_registration_is_not_lost() {
    let (backend, store, scheduler) = fixture(1, 8);
    *backend.free_on_capacity.lock() = backend.cpu.allocate_replicas(&key("b").location, 8, 16).unwrap();
    let token = scheduler.submit(plan(1, TransferKind::Demand)).unwrap();
    assert!(matches!(done(&scheduler, token), TransferStatus::Complete { .. }));
    assert_eq!(*backend.allocations.lock(), vec![1,1]);
    assert_eq!(*backend.batches.lock(), vec![1]);
    assert_eq!(store.acquire(&page(1), &key("b")).unwrap().read().unwrap(), vec![1;8]);
}

#[test]
fn one_batch_free_wakes_all_schedulers_sharing_the_same_pool_authority() {
    let (backend, store, first) = fixture(1, 8);
    let second = PhysicalTransfers::new(4, store.clone(), TransferLimits { workers: 1, capacity: 3,
        reserved_demand: 1, max_records: 8, max_active_bytes: 8, aging_ms: 1000 }).unwrap();
    let held = backend.cpu.allocate_replicas(&key("b").location, 8, 16).unwrap();
    let a = first.submit(plan(1, TransferKind::Demand)).unwrap();
    let b = second.submit(plan(2, TransferKind::Demand)).unwrap();
    wait_capacity(&first, a); wait_capacity(&second, b);
    backend.cpu.free_replicas(&held).unwrap();
    assert!(matches!(done(&first, a), TransferStatus::Complete { .. }));
    assert!(matches!(done(&second, b), TransferStatus::Complete { .. }));
    for id in [1,2] { assert_eq!(store.acquire(&page(id), &key("b")).unwrap().read().unwrap(), vec![id as u8;8]); }
    assert_eq!(backend.allocations.lock().len(), 4); // one failed + one resumed reservation per scheduler
}

#[test]
fn permanent_exhaustion_is_not_a_capacity_wait() {
    let (backend, _, scheduler) = fixture(1, 8);
    backend.mode.store(3, Ordering::SeqCst);
    let token = scheduler.submit(plan(1, TransferKind::Demand)).unwrap();
    assert!(matches!(done(&scheduler, token), TransferStatus::Failed { quarantined: false, .. }));
    assert_eq!(*backend.allocations.lock(), vec![1]);
    assert!(!scheduler.active());
}

#[test]
fn explicit_queue_deadline_and_shutdown_end_capacity_wait_without_free() {
    let (backend, store, scheduler) = fixture(1, 8);
    let held = backend.cpu.allocate_replicas(&key("b").location, 8, 16).unwrap();
    let mut timed = plan(1, TransferKind::Demand); timed.queue_timeout = Some(Duration::from_millis(80));
    assert!(matches!(done(&scheduler, scheduler.submit(timed).unwrap()), TransferStatus::Expired));
    let token = scheduler.submit(plan(2, TransferKind::Demand)).unwrap();
    wait_capacity(&scheduler, token);
    drop(scheduler);
    omni_native_runtime::task::block_on(store.evict(&page(2), &key("a"))).unwrap();
    backend.cpu.free_replicas(&held).unwrap();
}

#[test]
fn different_routes_are_not_forced_into_the_same_completion_wave() {
    let directory=tempfile::tempdir().unwrap();
    let (backend, store, scheduler) = fixture(1, 24);
    let mut file=key("file");file.location.storage=StorageMedium::File {volume:"ssd".into()};
    backend.cpu.register_file_location(file.location.clone(),&directory.path().join("pages"),16,8,
        omni_flow_data_flow_v2::memory::FileDurability::SyncData).unwrap();
    let mut other = plan(2, TransferKind::Demand); other.target = file.clone();
    let tokens = scheduler.submit_batch(vec![plan(1, TransferKind::Demand), other, plan(3, TransferKind::Demand)]).unwrap();
    for token in tokens { assert!(matches!(done(&scheduler, token), TransferStatus::Complete { .. })); }
    assert_eq!(*backend.batches.lock(), vec![2, 1]);
    assert_eq!(store.acquire(&page(2),&file).unwrap().read().unwrap(),vec![2;8]);
}

#[test]
fn cancel_after_commit_admission_cannot_undo_a_confirmed_publication() {
    use omni_flow_data_flow_v2::global_param::metadata::{Publication, ReplicaMetadata};
    struct Metadata { entered:Mutex<bool>, released:Mutex<bool>, changed:Condvar }
    #[async_trait::async_trait]
    impl ReplicaMetadata for Metadata {
        async fn publish(&self,_:&PageIdentity,_:&ReplicaKey,_:&Allocation)->Result<()> { Ok(()) }
        async fn withdraw(&self,_:&PageIdentity,_:&ReplicaKey,_:&Allocation)->Result<()> { Ok(()) }
        async fn publish_batch(&self,_:&[(PageIdentity,ReplicaKey,Allocation)])->Result<()> { panic!("independent requests must not be merged into one commit") }
        async fn publish_requests(&self, requests:&[Publication])->Result<Vec<Result<()>>> {
            *self.entered.lock()=true; self.changed.notify_all();
            let deadline=Instant::now()+Duration::from_secs(3); let mut released=self.released.lock();
            while !*released { assert!(Instant::now()<deadline); self.changed.wait_for(&mut released,Duration::from_millis(10)); }
            assert!(requests.iter().all(|request| request.pages.len()==1));
            Ok(requests.iter().map(|_| Ok(())).collect())
        }
    }
    for owned in [false, true] {
        let metadata=Arc::new(Metadata {entered:Mutex::new(false),released:Mutex::new(false),changed:Condvar::new()});
        let (_,store,scheduler)=fixture_with_metadata(1,24,Some(metadata.clone()));
        let owner = scheduler.open_owner().unwrap();
        let token = if owned {
            scheduler.submit_request(owner, 1, vec![(1, plan(1,TransferKind::Demand))]).unwrap(); None
        } else { Some(scheduler.submit(plan(1,TransferKind::Demand)).unwrap()) };
        let deadline=Instant::now()+Duration::from_secs(3); let mut entered=metadata.entered.lock();
        while !*entered { assert!(Instant::now()<deadline); metadata.changed.wait_for(&mut entered,Duration::from_millis(10)); }
        drop(entered);
        if let Some(token) = token { scheduler.cancel(token).unwrap(); }
        else { assert!(!scheduler.release_request(owner, 1).unwrap()); }
        *metadata.released.lock()=true; metadata.changed.notify_all();
        if let Some(token) = token {
            assert!(matches!(done(&scheduler,token),TransferStatus::Complete {cancel_requested:true,..}));
        } else {
            while scheduler.poll_request(owner, 1).is_ok() {
                assert!(Instant::now()<deadline); thread::sleep(Duration::from_millis(1));
            }
        }
        assert_eq!(store.acquire(&page(1),&key("b")).unwrap().read().unwrap(),vec![1;8]);
    }
}

#[test]
fn cancel_one_member_of_a_running_wave_does_not_publish_it_or_cancel_other_members() {
    let (backend, store, scheduler) = fixture(1, 24); *backend.blocked.lock() = true;
    let tokens = scheduler.submit_batch((1..=3).map(|id| plan(id, TransferKind::Demand)).collect()).unwrap();
    backend.wait_entered(3);
    scheduler.cancel(tokens[1]).unwrap();
    assert!(omni_native_runtime::task::block_on(store.evict(&page(2), &key("a"))).is_err());
    backend.release();
    assert!(matches!(done(&scheduler, tokens[0]), TransferStatus::Complete { .. }));
    assert!(matches!(done(&scheduler, tokens[1]), TransferStatus::Cancelled));
    assert!(matches!(done(&scheduler, tokens[2]), TransferStatus::Complete { .. }));
    assert!(store.acquire(&page(2), &key("b")).is_err());
    omni_native_runtime::task::block_on(store.evict(&page(2), &key("a"))).unwrap();
    assert_eq!(*backend.batches.lock(), vec![3]);
    // The cancelled destination and explicit source retirement each free one slot.
    assert_eq!(*backend.frees.lock(), vec![1, 1]);
}

#[test]
fn safe_wave_failure_reclaims_one_batch_and_all_items_remain_retryable() {
    let (backend, _, scheduler) = fixture(1, 24); backend.mode.store(1, Ordering::SeqCst);
    let tokens = scheduler.submit_batch((1..=3).map(|id| plan(id, TransferKind::Demand)).collect()).unwrap();
    for token in &tokens { assert!(matches!(done(&scheduler, *token), TransferStatus::Failed { quarantined: false, .. })); }
    assert_eq!(*backend.frees.lock(), vec![3]); assert!(!scheduler.active());
    scheduler.forget_batch(&tokens).unwrap(); backend.mode.store(0, Ordering::SeqCst);
    let tokens = scheduler.submit_batch((1..=3).map(|id| plan(id, TransferKind::Demand)).collect()).unwrap();
    for token in tokens { assert!(matches!(done(&scheduler, token), TransferStatus::Complete { .. })); }
}

#[test]
fn evicted_queued_source_fails_only_its_item_and_does_not_hold_capacity() {
    let (backend, store, scheduler) = fixture(1, 24); *backend.blocked.lock() = true;
    let first = scheduler.submit(plan(1, TransferKind::Demand)).unwrap(); backend.wait_entered(1);
    let tokens = scheduler.submit_batch(vec![plan(2, TransferKind::Demand), plan(3, TransferKind::Demand)]).unwrap();
    omni_native_runtime::task::block_on(store.evict(&page(2), &key("a"))).unwrap(); backend.release(); done(&scheduler, first);
    assert!(matches!(done(&scheduler, tokens[0]), TransferStatus::Failed { quarantined: false, .. }));
    assert!(matches!(done(&scheduler, tokens[1]), TransferStatus::Complete { .. }));
    assert_eq!(*backend.batches.lock(), vec![1, 1]); assert!(!scheduler.active());
}

#[test]
fn mixed_release_cannot_forget_a_neighbor_of_unresolved_io() {
    let (backend, store, scheduler) = fixture(1, 24);
    let ready = scheduler.submit(plan(1, TransferKind::Demand)).unwrap();
    assert!(matches!(done(&scheduler, ready), TransferStatus::Complete { .. }));
    backend.mode.store(2, Ordering::SeqCst);
    let unknown = scheduler.submit(plan(2, TransferKind::Demand)).unwrap();
    assert!(matches!(done(&scheduler, unknown), TransferStatus::Failed { quarantined: true, .. }));
    assert!(scheduler.forget_batch(&[ready, unknown]).is_err());
    assert!(matches!(scheduler.status(ready).unwrap(), TransferStatus::Complete { .. }));
    for _ in 0..10 {
        assert!(!scheduler.cancel(unknown).unwrap());
        assert!(matches!(scheduler.status(unknown).unwrap(), TransferStatus::Failed { quarantined: true, .. }));
    }
    scheduler.forget(ready).unwrap();
    assert_eq!(scheduler.quarantined_bytes(), 8);
    assert!(omni_native_runtime::task::block_on(store.evict(&page(2), &key("a"))).is_err());
    assert_eq!(*backend.batches.lock(), vec![1, 1]);
}

#[test]
fn safe_failure_after_cancel_is_drained_cancellation_not_a_retry() {
    let (backend, store, scheduler) = fixture(1, 8);
    *backend.blocked.lock() = true; backend.mode.store(1, Ordering::SeqCst);
    let token = scheduler.submit(plan(1, TransferKind::Demand)).unwrap();
    backend.wait_entered(1); scheduler.cancel(token).unwrap();
    assert!(scheduler.forget(token).is_err());
    backend.release();
    assert!(matches!(done(&scheduler, token), TransferStatus::Cancelled));
    scheduler.forget(token).unwrap();
    assert!(!scheduler.active()); assert_eq!(scheduler.quarantined_bytes(), 0);
    omni_native_runtime::task::block_on(store.evict(&page(1), &key("a"))).unwrap();
    assert!(store.acquire(&page(1), &key("b")).is_err());
    // The cancelled destination and explicit source retirement each free one slot.
    assert_eq!(*backend.frees.lock(), vec![1, 1]);
}

#[test]
fn cache_hit_uses_the_same_commit_boundary_without_recopying_bytes() {
    let (backend, store, scheduler) = fixture(1, 8);
    for _ in 0..3 {
        let token = scheduler.submit(plan(1, TransferKind::Demand)).unwrap();
        assert!(matches!(done(&scheduler, token), TransferStatus::Complete { cancel_requested: false, .. }));
        // A completed receipt stays committed; a late cancel cannot invent an
        // abort, nor can releasing the receipt evict the cached replica.
        assert!(!scheduler.cancel(token).unwrap());
        assert!(matches!(scheduler.status(token).unwrap(), TransferStatus::Complete { .. }));
        scheduler.forget(token).unwrap();
    }
    assert_eq!(*backend.batches.lock(), vec![1]);
    assert_eq!(*backend.allocations.lock(), vec![1]);
    assert_eq!(store.acquire(&page(1), &key("b")).unwrap().read().unwrap(), vec![1;8]);
}

#[test]
fn synchronous_unknown_outcome_keeps_its_unresolved_execution_record() {
    let (backend, store, scheduler) = fixture(1, 8);
    backend.mode.store(2, Ordering::SeqCst);
    assert!(omni_native_runtime::task::block_on(scheduler.copy(plan(1, TransferKind::Demand))).is_err());
    let token = TransferToken { epoch: 3, id: 1 };
    assert!(matches!(scheduler.status(token).unwrap(), TransferStatus::Failed { quarantined: true, .. }));
    assert!(scheduler.forget(token).is_err());
    assert!(scheduler.active()); assert_eq!(scheduler.quarantined_bytes(), 8);
    assert!(omni_native_runtime::task::block_on(store.evict(&page(1), &key("a"))).is_err());
}

#[test]
fn unconfirmed_publication_keeps_only_its_own_execution_unresolved() {
    use omni_flow_data_flow_v2::{DataFlowError, global_param::metadata::{Publication, ReplicaMetadata}};
    struct Metadata;
    #[async_trait::async_trait]
    impl ReplicaMetadata for Metadata {
        async fn publish(&self, _: &PageIdentity, _: &ReplicaKey, _: &Allocation) -> Result<()> { Ok(()) }
        async fn withdraw(&self, _: &PageIdentity, _: &ReplicaKey, _: &Allocation) -> Result<()> { Ok(()) }
        async fn publish_batch(&self, _: &[(PageIdentity, ReplicaKey, Allocation)]) -> Result<()> {
            panic!("independent requests must use independent publication outcomes")
        }
        async fn publish_requests(&self, requests: &[Publication]) -> Result<Vec<Result<()>>> {
            Ok(requests.iter().map(|request| if request.pages[0].0.page_id == 2 {
                Err(DataFlowError::Metadata("unconfirmed reply".into()))
            } else { Ok(()) }).collect())
        }
    }
    let (backend, store, scheduler) = fixture_with_metadata(1, 24, Some(Arc::new(Metadata)));
    let tokens = scheduler.submit_batch((1..=3).map(|id| plan(id, TransferKind::Demand)).collect()).unwrap();
    assert!(matches!(done(&scheduler, tokens[0]), TransferStatus::Complete { .. }));
    assert!(matches!(done(&scheduler, tokens[1]), TransferStatus::Failed { quarantined: true, .. }));
    assert!(matches!(done(&scheduler, tokens[2]), TransferStatus::Complete { .. }));
    assert!(scheduler.forget_batch(&tokens).is_err());
    scheduler.forget_batch(&[tokens[0], tokens[2]]).unwrap();
    assert!(store.acquire(&page(2), &key("b")).is_err());
    assert!(omni_native_runtime::task::block_on(store.evict(&page(2), &key("a"))).is_err());
    assert_eq!(scheduler.quarantined_bytes(), 8);
    assert_eq!(*backend.batches.lock(), vec![3]);
}

#[test]
fn full_last_tier_reclaims_backed_pages_only_for_real_offload() {
    let (_backend,store,scheduler)=fixture(1,64);
    // Bind b -> c as a downstream tier route so b is an intermediate tier
    // whose offload reclaim preserves unbacked pages (backed_only=true).
    let tiers=Arc::new(TierMaintenance::new(vec![TierPolicy {watermark_enabled:true,source:key("b"),target:key("c"),
        high_percent:90,low_percent:50,batch_pages:4}]).unwrap());
    scheduler.bind_tier_maintenance(&tiers);
    for id in 5..21 {drop(omni_native_runtime::task::block_on(store.initialize(&page(id),&key("b"),&[id as u8;8])).unwrap());}
    drop(omni_native_runtime::task::block_on(store.copy(&page(20),&key("b"),&key("c"))).unwrap());
    let speculative=scheduler.submit(plan(1,TransferKind::Offload)).unwrap();
    let deadline=Instant::now()+Duration::from_secs(5);
    while !matches!(scheduler.status(speculative).unwrap(),TransferStatus::WaitingCapacity) {
        assert!(Instant::now()<deadline);thread::sleep(Duration::from_millis(1));
    }
    for id in 5..21 {assert!(store.acquire(&page(id),&key("b")).is_ok());}
    scheduler.cancel(speculative).unwrap();assert!(matches!(done(&scheduler,speculative),TransferStatus::Cancelled));
    scheduler.forget(speculative).unwrap();
    let mut offload=plan(1,TransferKind::Offload);offload.retire_source=true;
    assert!(matches!(done(&scheduler,scheduler.submit(offload).unwrap()),TransferStatus::Complete {source_retired:true,..}));
    assert!(store.acquire(&page(1),&key("a")).is_err());
    assert_eq!(store.acquire(&page(1),&key("b")).unwrap().read().unwrap(),vec![1;8]);
    assert!(store.acquire(&page(20),&key("b")).is_err());
    assert_eq!(store.acquire(&page(20),&key("c")).unwrap().read().unwrap(),vec![20;8]);
    for id in 5..20 {assert!(store.acquire(&page(id),&key("b")).is_ok());}
}
