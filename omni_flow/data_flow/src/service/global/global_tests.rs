//! Deterministic read/cancel fault boundaries over real Host and File pools.
use super::*;
use crate::{Transport, global_param::{local_transport::LocalTransport, replicas::*, transfers::TransferLimits}};
use crossbeam_channel::{bounded, Receiver, Sender};
use std::{sync::atomic::{AtomicUsize,Ordering}, time::Duration};

struct ReadGate {
    local: LocalTransport, entered: Sender<()>, resume: Receiver<()>, calls: AtomicUsize, fail: bool}
impl Transport for ReadGate {
    fn capacity_events(&self)->Option<Arc<crate::memory::CapacityEvents>> {self.local.capacity_events()}
    fn allocate_replica(&self,l:&Location,b:usize)->Result<Allocation> {self.local.allocate_replica(l,b)}
    fn free_group(&self,allocations:&[Allocation])->Result<()> {self.local.free_group(allocations)}
    fn free_replica(&self,a:&Allocation)->Result<()> {self.local.free_replica(a)}
    fn write_replica(&self,a:&Allocation,b:&[u8])->Completion {self.local.write_replica(a,b)}
    fn read_replica(&self,a:&Allocation)->Result<Vec<u8>> {
        if self.calls.fetch_add(1,Ordering::AcqRel)==0 {
            self.entered.send(()).unwrap();
            self.resume.recv_timeout(Duration::from_secs(5)).expect("read gate watchdog");
            if self.fail {return Err(DataFlowError::Transfer("injected synchronous read failure".into()));}
        }
        self.local.read_replica(a)
    }
}
fn page(id:u64)->PageIdentity {PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:id}}
fn key(file:bool)->ReplicaKey {ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,
    pool:"pool".into(),storage:if file {StorageMedium::File {volume:"test".into()}} else {StorageMedium::Host {numa:None,pinned:false}}}}}
fn wire(owner:OwnerToken,operation:&str)->GlobalRequest {
    let items=[1,2].map(|id|json!({"resource":"kv","component":"kv","page_id":id,"pool":"pool"}));
    serde_json::from_value(json!({"owner":owner,"request":1,"operation":operation,"items":
        items})).unwrap()
}

#[test]
fn slow_read_cancel_release_and_owner_eof_release_every_pin_after_real_completion() {
    for file in [false,true] {for fail in [false,true] {for end in ["cancel","release","owner","observer"] {
        if end=="observer" && !file {continue;}
        let dir=tempfile::tempdir().unwrap();let local=LocalTransport::default();let key=key(file);
        if file {local.register_temporary_file_location(key.location.clone(),dir.path(),4,8,crate::global_param::FileDurability::SyncData).unwrap();}
        else {local.register_location(key.location.clone(),4,8).unwrap();}
        let (entered,wait)=bounded(1);let (resume,gate)=bounded(1);
        let backend=Arc::new(ReadGate {local,entered,resume:gate,calls:AtomicUsize::new(0),fail});
        let store=Arc::new(ReplicaStore::new(backend.clone()));for id in [1,2] {drop(omni_native_runtime::task::block_on(store.initialize(&page(id),&key,&[id as u8;8])).unwrap());}
        let scheduler=PhysicalTransfers::new(1,store.clone(),TransferLimits {workers:1,capacity:4,reserved_demand:1,
            max_records:8,max_active_bytes:32,aging_ms:100}).unwrap();
        let refs=Arc::new(GlobalRequestRefs::new(1,8,store.clone()).unwrap());
        let owner=scheduler.open_owner().unwrap();
        scheduler.bind_global_references(owner,refs.clone()).unwrap();
        let other=scheduler.open_owner().unwrap();
        scheduler.bind_global_references(other,refs.clone()).unwrap();
        let call=|owner,op|omni_native_runtime::task::block_on(dispatch(&refs,&scheduler,wire(owner,op),4096,|item|Ok((page(item.page_id),key.clone()))));
        call(owner,"acquire").unwrap();
        let (polled, first_poll)=bounded(1);
        std::thread::scope(|threads| {
            let reader=threads.spawn(|| {
                if !file {return call(owner,"read");}
                use std::{future::Future,task::{Context,Wake,Waker}};
                struct Noop;impl Wake for Noop {fn wake(self:Arc<Self>) {}}
                let waker=Waker::from(Arc::new(Noop));let mut cx=Context::from_waker(&waker);
                let mut future=Box::pin(dispatch(&refs,&scheduler,wire(owner,"read"),4096,|item|Ok((page(item.page_id),key.clone()))));
                assert!(future.as_mut().poll(&mut cx).is_pending(),"File read must yield before physical completion");
                polled.send(()).unwrap();
                if end=="observer" {drop(future);return Err(DataFlowError::Cancelled);}
                omni_native_runtime::task::block_on(future)
            });
            if file {first_poll.recv_timeout(Duration::from_secs(2)).expect("slow File IO blocked the polling worker");}
            wait.recv_timeout(Duration::from_secs(2)).unwrap();
            match end {
                "cancel"|"observer"=>{scheduler.cancel_request(owner,1).unwrap();}
                "release"=>{assert!(scheduler.release_request(owner,1).unwrap());}
                _=>{scheduler.close_owner(owner).unwrap();
                    let deadline=std::time::Instant::now()+Duration::from_secs(2);
                    while scheduler.poll_request(owner,1).is_ok() {assert!(std::time::Instant::now()<deadline);std::thread::yield_now();}
                }
            }
            // Current CPU IO is still live, so both borrowed batch pins and
            // their charges remain. Neither cancellation nor quota lies about it.
            assert_eq!(refs.held_references(),2);
            for id in [1,2] {assert_eq!(store.snapshot(&page(id)).unwrap()[0].readers,1);assert!(omni_native_runtime::task::block_on(store.evict(&page(id),&key)).is_err());}
            // An unrelated request can acquire and release while the read is
            // deliberately blocked: no owner/store/scheduler lock spans IO.
            call(other,"acquire").unwrap();assert_eq!(refs.held_references(),4);
            assert!(scheduler.release_request(other,1).unwrap());
            assert_eq!(refs.held_references(),2);
            resume.send(()).unwrap();let outcome=reader.join().unwrap();
            if fail && end!="observer" {assert!(matches!(outcome,Err(DataFlowError::Transfer(_))));}
            else {assert!(matches!(outcome,Err(DataFlowError::Cancelled)|Err(DataFlowError::Stale(_))));}
        });
        // Owner drain detaches off-lock, so wait for its destructor too.
        let deadline=std::time::Instant::now()+Duration::from_secs(2);
        while refs.held_references()!=0 {assert!(std::time::Instant::now()<deadline);std::thread::yield_now();}
        assert_eq!(backend.calls.load(Ordering::Acquire),1,"cancel must not read the second page");
        for id in [1,2] {assert_eq!(store.snapshot(&page(id)).unwrap()[0].readers,0);omni_native_runtime::task::block_on(store.evict(&page(id),&key)).unwrap();}
        // Real slots, not just reference counters, must be reusable.
        for id in [3,4,5,6] {drop(omni_native_runtime::task::block_on(store.initialize(&page(id),&key,&[id as u8;8])).unwrap());}
    }}}
}


#[test]
fn owned_file_read_keeps_lease_after_observer_drop_and_propagates_errors() {
    use std::{future::Future,task::{Context,Wake,Waker}};
    struct Noop;impl Wake for Noop {fn wake(self:Arc<Self>) {}}
    for abandon in [false,true] {for fail in [false,true] {
        let directory=tempfile::tempdir().unwrap();let local=LocalTransport::default();let key=key(true);
        local.register_temporary_file_location(key.location.clone(),directory.path(),4,8,crate::global_param::FileDurability::Buffered).unwrap();
        let (entered,wait)=bounded(1);let (resume,gate)=bounded(1);
        let backend=Arc::new(ReadGate {local,entered,resume:gate,calls:AtomicUsize::new(0),fail});
        let store=Arc::new(ReplicaStore::new(backend));let lease=omni_native_runtime::task::block_on(store.initialize(&page(1),&key,&[7;8])).unwrap();
        let mut pending=Box::pin(lease.read_owned());
        let waker=Waker::from(Arc::new(Noop));let mut cx=Context::from_waker(&waker);
        assert!(pending.as_mut().poll(&mut cx).is_pending());
        wait.recv_timeout(Duration::from_secs(2)).unwrap();
        let pending=if abandon {drop(pending);None}else{Some(pending)};
        assert_eq!(store.snapshot(&page(1)).unwrap()[0].readers,1);
        assert!(omni_native_runtime::task::block_on(store.evict(&page(1),&key)).is_err());
        resume.send(()).unwrap();
        if let Some(pending)=pending {
            let result=omni_native_runtime::task::block_on(pending);
            if fail {assert!(matches!(result,Err(DataFlowError::Transfer(_))));}
            else {assert_eq!(result.unwrap(),vec![7;8]);}
        }
        let deadline=std::time::Instant::now()+Duration::from_secs(2);
        while store.snapshot(&page(1)).unwrap()[0].readers!=0 {
            assert!(std::time::Instant::now()<deadline);std::thread::yield_now();
        }
        omni_native_runtime::task::block_on(store.evict(&page(1),&key)).unwrap();
    }}
}
