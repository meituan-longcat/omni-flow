use super::*;
use crate::memory::{DeviceWrite, ProducerOutcome, backends::device::{tests::fake, faults::{self, Counts}}};
use std::task::Poll;
fn fixture() -> (Arc<MemoryPools>, Location, Vec<Allocation>) {
    faults::reset(Counts::default()); let pools = Arc::new(MemoryPools::default());
    let location = Location { endpoint: "local".into(), epoch: 1, pool: "producer".into(), storage: StorageMedium::Device { device: 0 } };
    pools.register(location.clone(), 4, 64, || {
        let mut backing=fake(0,4,64);backing.set_events(pools.capacity_events());Ok(Box::new(backing))
    }).unwrap();
    let pages = pools.allocate_batch(&location, 64, 2).unwrap(); (pools, location, pages)
}
#[test]
fn native_readers_share_pins_but_exclude_writes_and_cannot_promote_descriptors() {
    use std::{io::Write,os::unix::net::UnixStream};
    let (pools,_,pages)=fixture();let mut first=pools.prepare_device_read(&pages).unwrap();let mut second=pools.prepare_device_read(&pages).unwrap();
    assert!(pools.prepare_device_write(&pages).is_err());
    let (local,mut remote)=UnixStream::pair().unwrap();let descriptor=first.export_ipc(local).unwrap();
    assert!(descriptor.read_only);
    assert!(unsafe {crate::memory::ImportedDeviceWrite::open(descriptor,0,UnixStream::pair().unwrap().0)}.is_err());
    first.cancel();remote.write_all(b"RD").unwrap();assert_eq!(first.poll(),Poll::Ready(ProducerOutcome::Cancelled));
    assert!(pools.free_batch(&pages).is_err());second.cancel();assert_eq!(crate::memory::await_poll(||second.poll()),ProducerOutcome::Cancelled);
    let mut writer=pools.prepare_device_write(&pages).unwrap();let descriptor=writer.export_ipc(UnixStream::pair().unwrap().0).unwrap();
    assert!(!descriptor.read_only);
    assert!(unsafe {crate::memory::ImportedDeviceRead::open(descriptor,0,UnixStream::pair().unwrap().0)}.is_err());
    assert!(matches!(writer.poll(),Poll::Ready(ProducerOutcome::Unknown(_))));
}

#[test]
fn reader_preflight_and_unexposed_cancel_leave_slots_reusable() {
    let (pools,_,pages)=fixture();assert!(pools.prepare_device_read(&[]).is_err());
    faults::reset(Counts {fail_event_create:true,..Counts::default()});assert!(pools.prepare_device_read(&pages).is_err());
    faults::reset(Counts::default());let mut read=pools.prepare_device_read(&pages).unwrap();read.cancel();
    assert_eq!(read.poll(),Poll::Ready(ProducerOutcome::Cancelled));pools.free_batch(&pages).unwrap();
}
#[test]
fn unrecorded_event_never_proves_completion_and_unexposed_cancel_releases_all_pins() {
    let (pools, _, pages) = fixture();
    let mut write = pools.prepare_device_write(&pages).unwrap();
    assert!(unsafe { write.record_completion(2usize as _) }.is_err());
    for _ in 0..100 { assert_eq!(write.poll(), Poll::Pending); }
    assert_eq!(faults::counts().event_queries, 0);
    assert!(pools.free_batch(&pages).is_err()); write.cancel();
    assert_eq!(write.poll(), Poll::Ready(ProducerOutcome::Cancelled));
    assert!(unsafe { write.views() }.is_err()); pools.free_batch(&pages).unwrap();
}
#[test]
fn pending_event_keeps_exclusive_pins_and_cancel_requires_real_completion() {
    let (pools, loc, pages) = fixture();
    let mut write = pools.prepare_device_write(&pages).unwrap();
    assert_eq!(unsafe { write.views() }.unwrap().len(), 2);
    faults::reset(Counts { event_pending: true, ..Counts::default() });
    unsafe { write.record_completion(2usize as _) }.unwrap();
    assert!(unsafe { write.views() }.is_err());
    assert!(unsafe { write.record_completion(2usize as _) }.is_err());
    write.cancel(); for _ in 0..20 { assert_eq!(write.poll(), Poll::Pending); }
    assert_eq!(faults::counts().fences, 0, "poll must not synchronize a stream");
    assert!(pools.free_batch(&pages).is_err()); assert!(pools.read(&pages[0]).is_err());
    let other = pools.allocate_batch(&loc, 64, 2).unwrap(); pools.free_batch(&other).unwrap();
    faults::reset(Counts::default());
    assert_eq!(write.poll(), Poll::Ready(ProducerOutcome::Cancelled));
    pools.free_batch(&pages).unwrap(); drop(write); assert_eq!(faults::counts().event_frees, 1);
}
#[test]
fn record_query_and_foreign_stream_failures_are_sticky_unknown_not_safe_release() {
    for mode in 0..3 {
        let (pools, _, pages) = fixture(); let mut write = pools.prepare_device_write(&pages).unwrap();
        unsafe { write.views() }.unwrap();
        faults::reset(Counts { fail_event_record: mode == 0, fail_event_query: mode == 1,
            foreign_stream: mode == 2, ..Counts::default() });
        let result = unsafe { write.record_completion(2usize as _) };
        assert_eq!(result.is_ok(), mode == 1);
        let outcome = write.poll(); assert!(matches!(outcome, Poll::Ready(ProducerOutcome::Unknown(_))));
        faults::reset(Counts::default()); write.cancel(); assert_eq!(write.poll(), outcome);
        assert!(unsafe { write.record_completion(2usize as _) }.is_err()); drop(write);
        assert!(matches!(pools.free_batch(&pages), Err(DataFlowError::Quarantined(_))));
    }
}
#[test]
fn default_stream_records_an_actual_event_in_the_entered_primary_context() {
    let (pools,_,pages)=fixture();let mut write=pools.prepare_device_write(&pages).unwrap();
    unsafe {write.views().unwrap();write.record_completion(std::ptr::null_mut()).unwrap();}
    assert_eq!(faults::counts().event_records,1);
    assert_eq!(write.poll(),Poll::Ready(ProducerOutcome::Complete));pools.free_batch(&pages).unwrap();
}
#[test]
fn abandoning_exposed_or_recorded_write_never_reuses_slots() {
    for record in [false, true] {
        let (pools, _, pages) = fixture(); let mut write = pools.prepare_device_write(&pages).unwrap();
        unsafe { write.views() }.unwrap();
        if record { unsafe { write.record_completion(2usize as _) }.unwrap(); }
        drop(write); assert!(matches!(pools.free_batch(&pages), Err(DataFlowError::Quarantined(_))));
        drop(pools); assert_eq!(faults::counts().device_frees, 0);
    }
}
#[test]
fn producer_preflight_errors_do_not_pin_a_partial_batch() {
    let (pools, _, pages) = fixture();
    assert!(pools.prepare_device_write(&[]).is_err());
    assert!(pools.prepare_device_write(&[pages[0].clone(), pages[0].clone()]).is_err());
    faults::reset(Counts { fail_event_create: true, ..Counts::default() });
    assert!(pools.prepare_device_write(&pages).is_err());
    faults::reset(Counts::default());
    let other = Location { endpoint: "local".into(), epoch: 1, pool: "foreign".into(), storage: StorageMedium::Device { device: 1 } };
    pools.register(other.clone(), 1, 64, || Ok(Box::new(fake(1, 1, 64)))).unwrap();
    let peer = pools.allocate_batch(&other, 64, 1).unwrap();
    assert!(pools.prepare_device_write(&[pages[0].clone(), peer[0].clone()]).is_err());
    pools.free_batch(&peer).unwrap(); pools.free_batch(&pages).unwrap();
}

#[test]
fn ipc_requires_ordered_record_mapping_close_and_actual_event_not_socket_claim() {
    use std::{io::Write,os::unix::net::UnixStream};
    for mode in ["success","cancel","eof","bad_order","query_failure"] {
        let (pools,_,pages)=fixture();let mut write=pools.prepare_device_write(&pages).unwrap();
        let (local,mut remote)=UnixStream::pair().unwrap();
        let descriptor=write.export_ipc(local).unwrap();
        let encoded=serde_json::to_string(&descriptor).unwrap();
        assert!(!encoded.contains("address"));
        assert!(unsafe {write.views()}.is_err());
        assert!(write.export_ipc(UnixStream::pair().unwrap().0).is_err());
        assert_eq!(write.poll(),Poll::Pending);assert_eq!(faults::counts().event_queries,0);
        if mode=="eof" {drop(remote);
            // Nonblocking socket readiness may lag the peer close under a
            // parallel test load; pending is not a completion assertion.
            let deadline=std::time::Instant::now()+std::time::Duration::from_secs(1);
            loop {match write.poll() {
                Poll::Ready(ProducerOutcome::Unknown(_))=>break,
                Poll::Pending=>{assert!(std::time::Instant::now()<deadline);std::thread::yield_now();},
                other=>panic!("EOF falsely completed: {other:?}")}}
        }
        else if mode=="bad_order" {remote.write_all(b"D").unwrap();assert!(matches!(crate::memory::await_poll(||write.poll()),ProducerOutcome::Unknown(_)));}
        else {
            remote.write_all(b"R").unwrap();assert_eq!(write.poll(),Poll::Pending);
            if mode=="cancel" {write.cancel();}
            remote.write_all(b"D").unwrap();
            faults::reset(Counts {event_pending:true,..Counts::default()});
            crate::memory::await_poll(|| {
                assert_eq!(write.poll(),Poll::Pending);
                if faults::counts().event_queries>0 {Poll::Ready(())} else {Poll::Pending}
            });assert!(pools.free_batch(&pages).is_err());
            faults::reset(Counts {fail_event_query:mode=="query_failure",..Counts::default()});
            let result=write.poll();
            if mode=="query_failure" {assert!(matches!(result,Poll::Ready(ProducerOutcome::Unknown(_))));}
            else {assert_eq!(result,Poll::Ready(if mode=="cancel" {ProducerOutcome::Cancelled} else {ProducerOutcome::Complete}));}
        }
        drop(write);
        if matches!(mode,"success"|"cancel") {pools.free_batch(&pages).unwrap();}
        else {assert!(matches!(pools.free_batch(&pages),Err(DataFlowError::Quarantined(_))));}
    }
}

use crate::{Transport, global_param::{replicas::{ReplicaStore, ReplicaKey, AllocationPlan},
        request_refs::{GlobalRequestRefs, PreparedAllocation}, transfers::{PhysicalTransfers, TransferLimits}},
    lifecycle::{OwnerToken, RequestScope}};
struct Backend(Arc<MemoryPools>);
impl Transport for Backend {
    fn capacity_events(&self) -> Option<Arc<super::super::CapacityEvents>> { Some(self.0.capacity_events()) }
    fn allocate_replicas(&self, l: &Location, b: usize, n: usize) -> Result<Vec<Allocation>> { self.0.allocate_batch(l, b, n) }
    fn allocate_replica(&self, l:&Location,b:usize)->Result<Allocation> {Ok(self.0.allocate_batch(l,b,1)?.remove(0))}
    fn allocate_group(&self,r:&[(Location,usize,usize)])->Result<Vec<Vec<Allocation>>> {self.0.allocate_group(r)}
    fn allocate_requests(&self,l:&Location,b:usize,c:&[usize])->Result<Vec<Result<Vec<Allocation>>>> {self.0.allocate_requests(l,b,c)}
    fn free_group(&self,a:&[Allocation])->Result<()> {self.0.free_group(a)}
    fn write_replica(&self,a:&Allocation,b:&[u8])->Completion {self.0.write(a,b)}
    fn copy_replicas_async(self:std::sync::Arc<Self>,copies:Vec<(Allocation,Allocation)>)->std::pin::Pin<Box<dyn std::future::Future<Output=Completion>+Send>> {
        Box::pin(async move {self.0.copy_batch_async(&copies).await})
    }
    fn free_replicas(&self, a: &[Allocation]) -> Result<()> { self.0.free_batch(a) }
    fn free_replica(&self, a: &Allocation) -> Result<()> {self.0.free_batch(std::slice::from_ref(a))}
    fn read_replica(&self, a: &Allocation) -> Result<Vec<u8>> {self.0.read(a)}
    fn prepare_device_write(&self, a: &[Allocation]) -> Result<DeviceWrite> { self.0.prepare_device_write(a) }
    fn prepare_device_read(&self,a:&[Allocation])->Result<crate::memory::DeviceRead> {self.0.prepare_device_read(a)}
}
struct CloseRefs(Arc<GlobalRequestRefs>, OwnerToken);
impl crate::global_param::transfers::OwnerResources for CloseRefs {
    fn release_request(&self,request:u64)->Result<()> {self.0.release_request(self.1,request)}
}
impl Drop for CloseRefs { fn drop(&mut self) { self.0.close_owner(self.1).unwrap(); } }
struct RequestFixture {
    store: Arc<ReplicaStore>,
    pools: Arc<MemoryPools>, location: Location, refs: Arc<GlobalRequestRefs>, scheduler: PhysicalTransfers,
    owner: OwnerToken, scope: Arc<RequestScope>}
impl RequestFixture {
    fn group(&self)->crate::global_param::request_refs::AllocationBorrow<crate::global_param::request_refs::PreparedAllocationGroup> {
        self.refs.prepare_allocation_group(&self.scope,1,AllocationPlan {
            target:ReplicaKey {location:self.location.clone(),layout:"full".into()},
            page_bytes:64,read_pages:vec![].into(),cow_sources:vec![],scratch_pages:4, cow_copy_bytes: Vec::new()
        }.into()).unwrap()
    }
    fn wait_free(&self) {
        let until = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while self.refs.private_reserved_pages() != 0 {
            assert!(std::time::Instant::now() < until, "request drain did not return private quota");
            std::thread::yield_now();
        }
        assert_eq!(self.refs.private_quarantined_pages(), 0);
    }
    fn new() -> Self {
        let (pools, location, pages) = fixture(); pools.free_batch(&pages).unwrap();
        Self::with_pools(pools, location)
    }
    fn with_pools(pools: Arc<MemoryPools>, location: Location) -> Self {
        let store = Arc::new(ReplicaStore::new(Arc::new(Backend(pools.clone()))));
        let refs = Arc::new(GlobalRequestRefs::new(1, 16, store.clone()).unwrap());
        let scheduler = PhysicalTransfers::new(1, store.clone(), TransferLimits { workers: 1, capacity: 8,
            reserved_demand: 1, max_records: 16, max_active_bytes: 1024, aging_ms: 100 }).unwrap();
        let owner = scheduler.open_owner().unwrap();
        scheduler.bind_owner_resources(owner, |closed| {
            refs.bind_owner(owner, closed)?; Ok(Arc::new(CloseRefs(refs.clone(), owner)))
        }).unwrap();
        let scope = scheduler.request_scopes(&[(owner, 1)]).unwrap().remove(0);
        Self { pools, location, refs, scheduler, owner, scope, store }
    }
    fn allocation(&self) -> crate::global_param::request_refs::AllocationBorrow<PreparedAllocation> {
        self.refs.prepare_allocation(&self.scope, 1, AllocationPlan {
            target: ReplicaKey { location: self.location.clone(), layout: "full".into() },
            page_bytes: 64, read_pages: vec![].into(), cow_sources: vec![], scratch_pages: 4, cow_copy_bytes: Vec::new()
        }).unwrap()
    }
    fn cancel(&self, mode: &str) {
        match mode {
            "eof" => self.scheduler.close_owner(self.owner).unwrap(),
            "release" => { self.scheduler.release_request(self.owner, 1).unwrap(); self.refs.release_request(self.owner, 1).unwrap(); }
            _ => { self.scheduler.cancel_request(self.owner, 1).unwrap(); self.refs.release_request(self.owner, 1).unwrap(); }
        }
    }
}

#[test]
fn request_reader_abandonment_retains_backing_and_reference_charge_until_exit() {
    use std::{io::Write,os::unix::net::UnixStream};
    use crate::global_param::replicas::PageIdentity;
    for mode in ["unexposed","complete","pending","unknown"] {
        let f=RequestFixture::new();let page=PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:1};
        let key=ReplicaKey {location:f.location.clone(),layout:"full".into()};
        drop(omni_native_runtime::task::block_on(f.store.initialize(&page,&key,&[9;64])).unwrap());
        let mut read=f.refs.prepare_device_read(&f.scope,&[(page.clone(),key.clone())]).unwrap();
        let (local,mut remote)=UnixStream::pair().unwrap();
        if mode!="unexposed" {read.export(local).unwrap();}
        f.cancel("cancel");assert_eq!(f.refs.held_references(),1);
        if mode=="complete" {
            remote.write_all(b"RD").unwrap();assert_eq!(read.poll(),Poll::Ready(ProducerOutcome::Cancelled));
        } else if mode=="unknown" {
            drop(remote);
            // Peer EOF is asynchronous under parallel load. Only Unknown is
            // acceptable; Pending must retain both the backing and its charge.
            let deadline=std::time::Instant::now()+std::time::Duration::from_secs(1);
            loop {match read.poll() {
                Poll::Ready(ProducerOutcome::Unknown(_))=>break,
                Poll::Pending=>{
                    assert_eq!(f.refs.held_references(),1);
                    assert_eq!(f.store.snapshot(&page).unwrap()[0].readers,1);
                    assert!(std::time::Instant::now()<deadline);
                    std::thread::yield_now();
                },
                other=>panic!("reader EOF falsely completed: {other:?}")}}
        }
        drop(read);
        if matches!(mode,"pending"|"unknown") {
            assert_eq!(f.refs.held_references(),1);assert_eq!(f.store.snapshot(&page).unwrap()[0].readers,1);
            assert!(omni_native_runtime::task::block_on(f.store.evict(&page,&key)).is_err());
        } else {
            assert_eq!(f.refs.held_references(),0);omni_native_runtime::task::block_on(f.store.evict(&page,&key)).unwrap();
            let all=f.pools.allocate_batch(&f.location,64,4).unwrap();f.pools.free_batch(&all).unwrap();
        }
    }
}

#[test]
fn fixed_rank_fan_in_retains_pins_until_zero_copy_immutable_handoff() {
    use crate::global_param::request_refs::{RankComponent,RankSelection};
    use crate::global_param::replicas::PageIdentity;
    let f=RequestFixture::new();let group=f.group();let participant=|rank|RankComponent {rank,component:0};
    let mut ranks=group.prepare_rank_writes(vec![
        RankSelection {participant:participant(0),branch:0,indices:vec![0,1]},
        RankSelection {participant:participant(1),branch:0,indices:vec![2,3]},
    ]).unwrap();
    let allocation=group.branches().unwrap()[0].1.clone();let physical=allocation.allocations().unwrap().to_vec();
    let pages:Vec<_>=(0..4).map(|id|PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:id}).collect();
    for rank in 0..2 {
        for view in unsafe {ranks.views(participant(rank))}.unwrap() {
            unsafe {std::ptr::write_bytes(view.address as *mut u8,31+rank as u8,view.bytes);}
        }
        unsafe {ranks.record_completion(participant(rank),2usize as _)}.unwrap();
        if rank==0 {
            assert_eq!(ranks.poll(),Poll::Pending);
            assert!(omni_native_runtime::task::block_on(ranks.stage(&f.store,pages.clone())).is_err());
            assert!(f.pools.read(&physical[0]).is_err(),"completed rank still held through fan-in");
        }
    }
    assert_eq!(ranks.poll(),Poll::Ready(ProducerOutcome::Complete));
    let staged=omni_native_runtime::task::block_on(ranks.stage(&f.store,pages.clone())).unwrap();
    assert!(omni_native_runtime::task::block_on(ranks.stage(&f.store,pages.clone())).is_err());
    assert!(allocation.prepare_device_write(&[0]).is_err());
    drop(allocation);drop(group);drop(ranks);f.cancel("release");f.wait_free();
    assert!(f.pools.allocate_batch(&f.location,64,1).is_err(),"immutable pages not freed with request");
    let key=ReplicaKey {location:f.location.clone(),layout:"full".into()};
    for (i,page) in pages.iter().enumerate() {
        assert_eq!(f.store.acquire(page,&key).unwrap().read().unwrap(),vec![31+(i/2) as u8;64]);
        assert!(omni_native_runtime::task::block_on(f.store.evict(page,&key)).is_err());
    }
    drop(staged);
    for page in pages {omni_native_runtime::task::block_on(f.store.evict(&page,&key)).unwrap();}
    let all=f.pools.allocate_batch(&f.location,64,4).unwrap();f.pools.free_batch(&all).unwrap();
}

#[test]
fn rank_cancel_and_missing_rank_cannot_become_complete_or_publish() {
    use crate::global_param::request_refs::{RankComponent,RankSelection};
    for mode in ["cancel","release","eof"] {
        let f=RequestFixture::new();let group=f.group();
        let a=RankComponent {rank:0,component:0};let b=RankComponent {rank:1,component:0};
        let mut ranks=group.prepare_rank_writes(vec![RankSelection {participant:a,branch:0,indices:vec![0,1]},RankSelection {participant:b,branch:0,indices:vec![2,3]}]).unwrap();
        unsafe {ranks.views(a)}.unwrap();unsafe {ranks.record_completion(a,2usize as _)}.unwrap();
        assert_eq!(ranks.poll(),Poll::Pending);f.cancel(mode);
        assert_eq!(ranks.poll(),Poll::Ready(ProducerOutcome::Cancelled));
        assert!(omni_native_runtime::task::block_on(ranks.stage(&f.store,vec![])).is_err());
        drop(ranks);drop(group);f.wait_free();
    }
}

#[test]
fn staging_pressure_releases_worker_and_waits_only_for_execution_capacity() {
    use crate::global_param::{replicas::PageIdentity,transfers::{TransferPlan,TransferStatus}};
    use crate::types::TransferKind;
    let f=RequestFixture::new();let host=Location {pool:"host".into(),storage:StorageMedium::Host {numa:None,pinned:false},..f.location.clone()};
    let other=Location {pool:"other".into(),..host.clone()};
    f.pools.register_host(host.clone(),4,64).unwrap();f.pools.register_host(other.clone(),4,64).unwrap();
    let key=|location:&Location|ReplicaKey {location:location.clone(),layout:"full".into()};
    let page=|id|PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:id};
    for id in 1..=3 {drop(omni_native_runtime::task::block_on(f.store.initialize(&page(id),&key(&host),&[id as u8;64])).unwrap());}
    let pool=f.pools.pool(&f.location).unwrap();let device=pool.physical.storage.device_io().unwrap();
    let mut held:Vec<_>=(0..crate::memory::backends::device::DEVICE_WAVE_LANES).map(|_|device.wave(0).unwrap()).collect();
    let plan=|id,target:&Location|TransferPlan {page:page(id),source:key(&host),target:key(target),kind:TransferKind::Demand,retire_source:false,queue_timeout:None};
    let pending=f.scheduler.submit(plan(1,&f.location)).unwrap();
    let wait=|token,predicate:fn(&TransferStatus)->bool| {
        let until=std::time::Instant::now()+std::time::Duration::from_secs(3);
        loop {let status=f.scheduler.status(token).unwrap();if predicate(&status) {break;}
            assert!(std::time::Instant::now()<until,"unexpected status {status:?}");std::thread::yield_now();}
    };
    wait(pending,|s|matches!(s,TransferStatus::WaitingCapacity));
    let revision=f.pools.events.pool_revision(&f.location).unwrap();
    // The one worker still serves unrelated work; rollback's physical free and
    // unrelated scheduler notifications must NOT trigger a retry spin.
    let independent=f.scheduler.submit(plan(2,&other)).unwrap();
    wait(independent,|s|matches!(s,TransferStatus::Complete {..}));
    assert_eq!(f.pools.events.pool_revision(&f.location),Some(revision));
    let cancelled=f.scheduler.submit(plan(3,&f.location)).unwrap();
    wait(cancelled,|s|matches!(s,TransferStatus::WaitingCapacity));
    f.scheduler.cancel(cancelled).unwrap();
    drop(held.pop());wait(pending,|s|matches!(s,TransferStatus::Complete {..}));
    assert_eq!(f.store.acquire(&page(1),&key(&f.location)).unwrap().read().unwrap(),vec![1;64]);
    assert!(!matches!(f.scheduler.status(cancelled).unwrap(),TransferStatus::Complete {..}));
    drop(held);
}
#[test]
fn request_cancel_release_and_eof_drain_without_early_quota_return() {
    for mode in ["cancel", "release", "eof"] {
        let f = RequestFixture::new(); let allocation = f.allocation();
        let mut write = allocation.prepare_device_write(&[3, 1]).unwrap();
        unsafe { write.views() }.unwrap(); drop(allocation);
        f.cancel(mode);
        assert!(unsafe { write.views() }.is_err()); assert_eq!(f.refs.private_reserved_pages(), 4);
        faults::reset(Counts { event_pending: true, ..Counts::default() });
        // It is legal and necessary to record outstanding work after cancel.
        unsafe { write.record_completion(2usize as _) }.unwrap();
        assert_eq!(write.poll(), Poll::Pending); assert_eq!(f.refs.private_quarantined_pages(), 0);
        assert!(f.pools.allocate_batch(&f.location, 64, 1).is_err());
        faults::reset(Counts::default()); assert_eq!(write.poll(), Poll::Ready(ProducerOutcome::Cancelled));
        drop(write); f.wait_free();
        let all = f.pools.allocate_batch(&f.location, 64, 4).unwrap(); f.pools.free_batch(&all).unwrap();
    }
}
#[test]
fn request_abandoned_unknown_producer_preserves_private_charge_and_backing() {
    for mode in ["drop", "query", "unwind"] {
        let f = RequestFixture::new(); let allocation = f.allocation();
        let mut write = allocation.prepare_device_write(&[0]).unwrap(); unsafe { write.views() }.unwrap();
        drop(allocation); f.cancel("cancel");
        if mode == "query" {
            faults::reset(Counts { fail_event_query: true, ..Counts::default() });
            unsafe { write.record_completion(2usize as _) }.unwrap();
            assert!(matches!(write.poll(), Poll::Ready(ProducerOutcome::Unknown(_))));
        }
        if mode == "unwind" {
            assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                let _active = write; panic!("injected producer exit");
            })).is_err());
        } else { drop(write); }
        assert_eq!(f.refs.private_reserved_pages(), 4); assert_eq!(f.refs.private_quarantined_pages(), 4);
        assert!(f.pools.allocate_batch(&f.location, 64, 1).is_err());
    }
}
#[test]
fn unexposed_request_selection_cancel_and_event_failure_return_whole_reservation() {
    let f = RequestFixture::new(); let allocation = f.allocation();
    for indices in [vec![], vec![4], vec![0, 0]] { assert!(allocation.prepare_device_write(&indices).is_err()); }
    faults::reset(Counts { fail_event_create: true, ..Counts::default() });
    assert!(allocation.prepare_device_write(&[0, 1]).is_err());
    faults::reset(Counts::default()); let mut write = allocation.prepare_device_write(&[0, 1]).unwrap();
    drop(allocation); f.cancel("eof"); assert_eq!(write.poll(), Poll::Ready(ProducerOutcome::Cancelled));
    drop(write); f.wait_free();
}

#[cfg(feature = "native-device-tests")]
#[path = "../../../tests/support/cuda_producer.rs"]
mod producer_support;

#[cfg(feature = "native-device-tests")]
#[test]
fn real_request_device_producer_cancel_release_eof_drain_then_reuse_all_slots() {
    if !producer_support::isolated("memory::pool::producer_tests::real_request_device_producer_cancel_release_eof_drain_then_reuse_all_slots") { return; }
    let device = std::env::var("OMNI_FLOW_V2_CUDA_DEVICE").expect("explicit CUDA device").parse().unwrap();
    for mode in ["cancel", "release", "eof"] {
        let pools = Arc::new(MemoryPools::default());
        let location = Location { endpoint: "local".into(), epoch: 1, pool: "producer".into(), storage: StorageMedium::Device { device } };
        pools.register_device(location.clone(), 4, 64).unwrap();
        let f = RequestFixture::with_pools(pools, location);
        let allocation = f.allocation(); let old = allocation.allocations().unwrap().to_vec();
        let mut write = allocation.prepare_device_write(&[0, 1, 2, 3]).unwrap();
        let mut stream = producer_support::Stream::new(device); stream.block();
        for view in unsafe { write.views() }.unwrap() { unsafe { stream.fill(view.address, 39, view.bytes); } }
        drop(allocation); f.cancel(mode);
        assert!(unsafe { write.views() }.is_err());
        unsafe { write.record_completion(stream.stream) }.unwrap();
        for _ in 0..20 { assert_eq!(write.poll(), Poll::Pending); }
        assert_eq!(f.refs.private_reserved_pages(), 4); assert_eq!(f.refs.private_quarantined_pages(), 0);
        assert!(f.pools.allocate_batch(&f.location, 64, 1).is_err());
        stream.open(); assert_eq!(producer_support::ready(|| write.poll()), ProducerOutcome::Cancelled);
        // The consumer handle still owns the original private reservation.
        for page in &old { assert_eq!(f.pools.read(page).unwrap(), vec![39; 64]); }
        drop(write); f.wait_free();
        let all = f.pools.allocate_batch(&f.location, 64, 4).unwrap();
        assert!(f.pools.read(&old[0]).is_err()); f.pools.free_batch(&all).unwrap();
    }
}

#[test]
fn joined_device_participants_require_independent_completion_channels() {
    use std::{io::Write,os::unix::net::UnixStream};
    let (pools,_,pages)=fixture();let mut first=pools.prepare_device_write(&pages).unwrap();
    let mut second=first.joined_participant().unwrap();
    let (local,mut one)=UnixStream::pair().unwrap();let a=first.export_ipc(local).unwrap();
    let (local,mut two)=UnixStream::pair().unwrap();let b=second.export_ipc(local).unwrap();
    assert_eq!(serde_json::to_value(&a).unwrap()["shared_event"],false);assert_eq!(serde_json::to_value(&b).unwrap()["shared_event"],false);assert!(first.joined_participant().is_err());
    one.write_all(b"RD").unwrap();assert_eq!(first.poll(),Poll::Ready(ProducerOutcome::Complete));
    assert!(pools.free_batch(&pages).is_err());assert!(pools.prepare_device_write(&pages).is_err());
    second.cancel();two.write_all(b"R").unwrap();assert_eq!(second.poll(),Poll::Pending);
    two.write_all(b"D").unwrap();assert_eq!(crate::memory::await_poll(||second.poll()),ProducerOutcome::Cancelled);
    pools.free_batch(&pages).unwrap();
}
#[test]
fn joined_device_event_creation_failure_leaves_original_grant_usable() {
    let (pools,_,pages)=fixture();let mut first=pools.prepare_device_write(&pages).unwrap();
    faults::reset(Counts {fail_event_create:true,..Counts::default()});assert!(first.joined_participant().is_err());
    faults::reset(Counts::default());first.cancel();assert_eq!(first.poll(),Poll::Ready(ProducerOutcome::Cancelled));
    pools.free_batch(&pages).unwrap();
}
