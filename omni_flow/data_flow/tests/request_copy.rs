//! Real Host/File copy through the production request scheduler and reducer.
//! Gates establish IO/publication ordering; they are not GPU completion proofs.
use omni_flow_data_flow_v2::{Transport, lifecycle::OwnerToken, types::{DataFlowError, Result, TransferKind}, memory::FileDurability,
    global_param::{local_transport::LocalTransport, replicas::*,
        metadata::{Publication, ReplicaMetadata}, transfers::{PhysicalTransfers,TransferLimits,TransferPlan,TransferStatus,OperationReport}}};
use parking_lot::Mutex;
use crossbeam_channel::{Sender, Receiver};
use std::{sync::{Arc, atomic::{AtomicUsize, Ordering}}, thread, time::{Duration,Instant}};

type GatePair = (Sender<()>, Arc<omni_native_runtime::io::Notify>);
#[derive(Default)]
struct Gate(Mutex<Option<GatePair>>);
struct Ticket { entered: Receiver<()>, release: Arc<omni_native_runtime::io::Notify> }
impl Gate {
    fn arm(&self) -> Ticket {
        let (entered_tx, entered) = crossbeam_channel::bounded(1);
        let release=Arc::new(omni_native_runtime::io::Notify::new());let release_rx=release.clone();
        *self.0.lock() = Some((entered_tx, release_rx)); Ticket { entered, release }
    }
    async fn wait(&self) {
        let pair = self.0.lock().take();
        if let Some((entered, release)) = pair {
            entered.send(()).unwrap(); release.notified().await;
        }
    }
}
impl Ticket { fn entered(&self) { self.entered.recv_timeout(Duration::from_secs(3)).unwrap(); } }
impl Drop for Ticket { fn drop(&mut self) { self.release.notify_one(); } }
struct Backend { cpu: Arc<LocalTransport>, gate: Gate, mode: AtomicUsize, waves: Mutex<Vec<usize>> }
impl Transport for Backend {
    fn capacity_events(&self)->Option<Arc<omni_flow_data_flow_v2::memory::CapacityEvents>> {self.cpu.capacity_events()}
    fn allocate_replica(&self, l: &Location, b: usize) -> Result<Allocation> { self.cpu.allocate_replica(l,b) }
    fn allocate_replicas(&self, l: &Location, b: usize, n: usize) -> Result<Vec<Allocation>> { self.cpu.allocate_replicas(l,b,n) }
    fn allocate_requests(&self, l: &Location, b: usize, n: &[usize]) -> Result<Vec<Result<Vec<Allocation>>>> { self.cpu.allocate_requests(l,b,n) }
    fn free_group(&self,allocations:&[Allocation])->Result<()> {self.cpu.free_group(allocations)}
    fn free_replica(&self, a: &Allocation) -> Result<()> { self.cpu.free_replica(a) }
    fn free_replicas(&self, a: &[Allocation]) -> Result<()> { self.cpu.free_replicas(a) }
    fn write_replica(&self, a: &Allocation, b: &[u8]) -> Completion { self.cpu.write_replica(a,b) }
    fn read_replica(&self, a: &Allocation) -> Result<Vec<u8>> { self.cpu.read_replica(a) }
    fn copy_replicas_async(self:Arc<Self>,copies:Vec<(Allocation,Allocation)>)->std::pin::Pin<Box<dyn std::future::Future<Output=Completion>+Send>> {
        Box::pin(async move {
            self.waves.lock().push(copies.len());
            self.gate.wait().await;
            match self.mode.load(Ordering::Acquire) {
                1=>Completion::FailedSafe("injected safe copy failure".into()),
                2=>Completion::Unknown("injected unknown IO".into()),
                _=>self.cpu.clone().copy_replicas_async(copies).await}
        })
    }
}
#[derive(Default)]
struct Metadata { gate: Gate, fail_page: AtomicUsize, calls: AtomicUsize }
#[async_trait::async_trait]
impl ReplicaMetadata for Metadata {
    async fn publish(&self, _: &PageIdentity, _: &ReplicaKey, _: &Allocation) -> Result<()> { Ok(()) }
    async fn withdraw(&self, _: &PageIdentity, _: &ReplicaKey, _: &Allocation) -> Result<()> { Ok(()) }
    async fn publish_batch(&self, _: &[(PageIdentity, ReplicaKey, Allocation)]) -> Result<()> { Ok(()) }
    async fn publish_requests(&self, requests: &[Publication]) -> Result<Vec<Result<()>>> {
        self.calls.fetch_add(1, Ordering::AcqRel); self.gate.wait().await;
        Ok(requests.iter().map(|r| {
            if r.pages[0].0.page_id as usize == self.fail_page.load(Ordering::Acquire) {
                Err(DataFlowError::Metadata("injected ambiguous publication".into()))
            } else { Ok(()) }
        }).collect())
    }
}
fn page(id: u64) -> PageIdentity {
    PageIdentity { parameter: "kv".into(), revision: "r".into(), schema: "s".into(), component: "kv".into(), page_id: id }
}
fn key(pool: &str, file: bool) -> ReplicaKey {
    ReplicaKey { layout: "tp1".into(), location: Location { endpoint: "local".into(), epoch: 1, pool: pool.into(),
        storage: if file { StorageMedium::File { volume: "test".into() } } else { StorageMedium::Host { numa: None, pinned: false } } } }
}
struct Fixture {
    _dir: tempfile::TempDir, backend: Arc<Backend>, metadata: Arc<Metadata>,
    store: Arc<ReplicaStore>, target: ReplicaKey}
impl Fixture {
    fn new(slots: usize, file: bool) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let cpu = Arc::new(LocalTransport::default()); cpu.register_location(key("a", false).location, 4, 8).unwrap();
        let target = key("b", file);
        if file { cpu.register_file_location(target.location.clone(), &dir.path().join("pages"), slots, 8, FileDurability::SyncData).unwrap(); }
        else { cpu.register_location(target.location.clone(), slots, 8).unwrap(); }
        let backend = Arc::new(Backend { cpu, gate: Gate::default(), mode: AtomicUsize::new(0), waves: Mutex::new(Vec::new()) });
        let metadata = Arc::new(Metadata::default());
        let store = Arc::new(ReplicaStore::with_metadata(backend.clone(), Some(metadata.clone())));for id in 1..=4 { drop(omni_native_runtime::task::block_on(store.initialize(&page(id), &key("a",false), &[id as u8;8])).unwrap()); }
        Self { _dir: dir, backend, metadata, store, target }
    }
    fn scheduler(&self,epoch:u64)->PhysicalTransfers {
        PhysicalTransfers::new(epoch,self.store.clone(),limits()).unwrap()
    }
    fn ops(&self,ids:&[u64])->Vec<(u64,TransferPlan)> {
        ids.iter().map(|&id|(id,TransferPlan {page:page(id),source:key("a",false),target:self.target.clone(),
            kind:TransferKind::Demand,retire_source:false,queue_timeout:None})).collect()
    }
}
fn limits()->TransferLimits {TransferLimits {workers:2,capacity:16,reserved_demand:2,max_records:256,max_active_bytes:4096,aging_ms:1000}}
fn wait(scheduler:&PhysicalTransfers,owner:OwnerToken,request:u64,predicate:impl Fn(&[OperationReport])->bool)->Vec<OperationReport> {
    let deadline=Instant::now()+Duration::from_secs(5);
    loop {
        let reports=scheduler.poll_request(owner,request).unwrap();
        if predicate(&reports) {return reports;}
        assert!(Instant::now()<deadline,"request did not reach expected state: {reports:?}");thread::yield_now();
    }
}
fn done(scheduler:&PhysicalTransfers,owner:OwnerToken,request:u64)->Vec<OperationReport> {
    wait(scheduler,owner,request,|rows|!rows.is_empty() && rows.iter().all(|r|matches!(r.status,
        TransferStatus::Complete {..}|TransferStatus::Failed {..}|TransferStatus::Cancelled|TransferStatus::Expired)))
}
fn complete(report:&OperationReport)->bool {matches!(report.status,TransferStatus::Complete {..})}

#[test]
fn batch_bytes_results_and_retries_are_process_local() {
    let f=Fixture::new(4,true);let scheduler=f.scheduler(1);let owner=scheduler.open_owner().unwrap();
    scheduler.submit_request(owner,1,f.ops(&[1,2,3])).unwrap();assert!(done(&scheduler,owner,1).iter().all(complete));
    for id in 1..=3 {assert_eq!(f.store.acquire(&page(id),&f.target).unwrap().read().unwrap(),vec![id as u8;8]);}
    assert_eq!(*f.backend.waves.lock(),[3]);assert_eq!(f.metadata.calls.load(Ordering::Acquire),1);
    for _ in 0..5 {assert!(scheduler.submit_request(owner,1,f.ops(&[1,2,3])).unwrap().iter().all(complete));}
    let mut changed=f.ops(&[1,2,3]);changed[0].1.target.layout="other".into();changed[0].1.source.layout="other".into();
    assert!(scheduler.submit_request(owner,1,changed).is_err());
    assert_eq!(*f.backend.waves.lock(),[3]);
    let empty=Arc::new(ReplicaStore::new(f.backend.clone()));
    let fresh=PhysicalTransfers::new(2,empty.clone(),limits()).unwrap();
    assert!(fresh.poll_request(owner,1).is_err());assert!(empty.acquire(&page(1),&f.target).is_err());
    scheduler.close_owner(owner).unwrap();
    let files:Vec<_>=std::fs::read_dir(f._dir.path()).unwrap().map(|f|f.unwrap().file_name()).collect();
    assert_eq!(files,["pages"],"no second owner journal or WAL");
}
#[test]
fn request_release_does_not_release_cached_replica_leases_or_allow_reexecution() {
    let f=Fixture::new(4,true);let scheduler=f.scheduler(1);let owner=scheduler.open_owner().unwrap();
    scheduler.submit_request(owner,1,f.ops(&[1])).unwrap();done(&scheduler,owner,1);
    let lease=f.store.acquire(&page(1),&f.target).unwrap();
    assert!(scheduler.release_request(owner,1).unwrap());
    assert!(omni_native_runtime::task::block_on(f.store.evict(&page(1),&f.target)).is_err());
    assert!(scheduler.submit_request(owner,1,f.ops(&[1])).is_err());
    assert_eq!(lease.read().unwrap(),vec![1;8]);assert_eq!(*f.backend.waves.lock(),[1]);
    scheduler.close_owner(owner).unwrap();
}
#[test]
fn unknown_result_prevents_request_release_and_keeps_source_protected() {
    let f=Fixture::new(4,false);let scheduler=f.scheduler(1);let owner=scheduler.open_owner().unwrap();
    scheduler.submit_request(owner,1,f.ops(&[1])).unwrap();done(&scheduler,owner,1);
    f.backend.mode.store(2,Ordering::Release);
    scheduler.submit_request(owner,1,f.ops(&[2])).unwrap();let rows=done(&scheduler,owner,1);
    assert!(complete(&rows[0]));assert!(matches!(rows[1].status,TransferStatus::Failed {quarantined:true,..}));
    assert!(!scheduler.release_request(owner,1).unwrap());
    assert!(omni_native_runtime::task::block_on(f.store.evict(&page(2),&key("a",false))).is_err());
}
#[test]
fn waiting_cancel_and_cancel_before_submit_never_launch_io() {
    let f=Fixture::new(1,false);let scheduler=f.scheduler(1);let owner=scheduler.open_owner().unwrap();
    scheduler.cancel_request(owner,1).unwrap();assert!(scheduler.submit_request(owner,1,f.ops(&[1])).is_err());
    let held=omni_native_runtime::task::block_on(f.store.initialize(&page(99),&f.target,&[9;8])).unwrap();
    scheduler.submit_request(owner,2,f.ops(&[2])).unwrap();
    wait(&scheduler,owner,2,|rows|matches!(rows[0].status,TransferStatus::WaitingCapacity));
    assert_eq!(f.store.snapshot(&page(2)).unwrap()[0].readers,0);
    scheduler.cancel_request(owner,2).unwrap();
    assert!(matches!(done(&scheduler,owner,2)[0].status,TransferStatus::Cancelled));
    assert!(f.backend.waves.lock().is_empty());assert_eq!(f.metadata.calls.load(Ordering::Acquire),0);
    drop(held);scheduler.close_owner(owner).unwrap();
}
#[test]
fn inflight_replay_and_cancel_or_close_drain_real_io_and_preserve_other_requests() {
    for close in [false,true] {
        let f=Fixture::new(4,false);let scheduler=f.scheduler(1);let owner=scheduler.open_owner().unwrap();
        let ticket=f.backend.gate.arm();scheduler.submit_request(owner,1,f.ops(&[1,2])).unwrap();ticket.entered();
        for _ in 0..4 {scheduler.submit_request(owner,1,f.ops(&[1,2])).unwrap();}
        scheduler.submit_request(owner,2,f.ops(&[3])).unwrap();assert!(complete(&done(&scheduler,owner,2)[0]));
        if close {scheduler.close_owner(owner).unwrap();} else {scheduler.cancel_request(owner,1).unwrap();}
        assert!(omni_native_runtime::task::block_on(f.store.evict(&page(1),&key("a",false))).is_err());
        drop(ticket);
        if close {
            let deadline=Instant::now()+Duration::from_secs(5);
            while !scheduler.request_release_status(owner,1).unwrap() {assert!(Instant::now()<deadline);thread::yield_now();}
        } else {assert!(done(&scheduler,owner,1).iter().all(|r|matches!(r.status,TransferStatus::Cancelled)));}
        assert!(f.store.acquire(&page(1),&f.target).is_err());
        assert_eq!(f.store.acquire(&page(3),&f.target).unwrap().read().unwrap(),vec![3;8]);
        assert_eq!(*f.backend.waves.lock(),[2,1]);assert_eq!(f.metadata.calls.load(Ordering::Acquire),1);
    }
}
#[test]
fn closed_owner_keeps_release_evidence_while_another_request_drains() {
    let f=Fixture::new(4,false);let scheduler=f.scheduler(1);let owner=scheduler.open_owner().unwrap();
    scheduler.submit_request(owner,1,f.ops(&[3])).unwrap();done(&scheduler,owner,1);
    let ticket=f.backend.gate.arm();
    scheduler.submit_request(owner,2,f.ops(&[1,2])).unwrap();ticket.entered();
    scheduler.close_owner(owner).unwrap();
    let deadline=Instant::now()+Duration::from_secs(5);
    while !scheduler.request_release_status(owner,1).unwrap() {
        assert!(Instant::now()<deadline);thread::yield_now();
    }
    assert!(!scheduler.request_release_status(owner,2).unwrap(),"inflight IO must retain its record and fence");
    assert!(omni_native_runtime::task::block_on(f.store.evict(&page(1),&key("a",false))).is_err());
    drop(ticket);
    while !scheduler.request_release_status(owner,2).unwrap() {
        assert!(Instant::now()<deadline);thread::yield_now();
    }
    assert!(f.store.acquire(&page(1),&f.target).is_err());
    assert_eq!(f.store.acquire(&page(3),&f.target).unwrap().read().unwrap(),vec![3;8]);
    assert_eq!(*f.backend.waves.lock(),[1,2]);
    assert_eq!(f.metadata.calls.load(Ordering::Acquire),1);
}
#[test]
fn cancellation_after_commit_admission_preserves_confirmed_publication() {
    let f=Fixture::new(4,false);let scheduler=f.scheduler(1);let owner=scheduler.open_owner().unwrap();
    let ticket=f.metadata.gate.arm();scheduler.submit_request(owner,1,f.ops(&[1])).unwrap();ticket.entered();
    scheduler.cancel_request(owner,1).unwrap();drop(ticket);
    assert!(matches!(done(&scheduler,owner,1)[0].status,TransferStatus::Complete {cancel_requested:true,..}));
    assert_eq!(f.store.acquire(&page(1),&f.target).unwrap().read().unwrap(),vec![1;8]);scheduler.close_owner(owner).unwrap();
}
#[test]
fn unknown_io_is_not_retried_by_replay_or_poll() {
    let f=Fixture::new(4,false);f.backend.mode.store(2,Ordering::Release);let scheduler=f.scheduler(1);let owner=scheduler.open_owner().unwrap();
    scheduler.submit_request(owner,1,f.ops(&[1])).unwrap();
    assert!(matches!(done(&scheduler,owner,1)[0].status,TransferStatus::Failed {quarantined:true,..}));
    for _ in 0..4 {scheduler.submit_request(owner,1,f.ops(&[1])).unwrap();scheduler.poll_request(owner,1).unwrap();}
    assert_eq!(*f.backend.waves.lock(),[1]);assert_eq!(f.metadata.calls.load(Ordering::Acquire),0);
    assert!(omni_native_runtime::task::block_on(f.store.evict(&page(1),&key("a",false))).is_err());
}
#[test]
fn mixed_publication_outcomes_do_not_rollback_successful_neighbors() {
    let f=Fixture::new(4,false);f.metadata.fail_page.store(2,Ordering::Release);let scheduler=f.scheduler(1);let owner=scheduler.open_owner().unwrap();
    scheduler.submit_request(owner,1,f.ops(&[1,2])).unwrap();let reports=done(&scheduler,owner,1);
    assert!(complete(&reports[0]));assert!(matches!(reports[1].status,TransferStatus::Failed {quarantined:true,..}));
    assert_eq!(f.store.acquire(&page(1),&f.target).unwrap().read().unwrap(),vec![1;8]);
    assert!(f.store.acquire(&page(2),&f.target).is_err());assert!(omni_native_runtime::task::block_on(f.store.evict(&page(2),&key("a",false))).is_err());
    scheduler.cancel_request(owner,1).unwrap();assert!(complete(&scheduler.poll_request(owner,1).unwrap()[0]));
    assert_eq!(*f.backend.waves.lock(),[2]);assert_eq!(f.metadata.calls.load(Ordering::Acquire),1);
}
#[test]
fn capacity_event_wakes_the_original_job_without_resubmission() {
    let f=Fixture::new(1,false);let scheduler=f.scheduler(1);let owner=scheduler.open_owner().unwrap();
    let held=omni_native_runtime::task::block_on(f.store.initialize(&page(99),&f.target,&[9;8])).unwrap();
    scheduler.submit_request(owner,1,f.ops(&[1])).unwrap();
    wait(&scheduler,owner,1,|rows|matches!(rows[0].status,TransferStatus::WaitingCapacity));
    for _ in 0..5 {scheduler.poll_request(owner,1).unwrap();}
    assert!(f.backend.waves.lock().is_empty());assert_eq!(f.store.snapshot(&page(1)).unwrap()[0].readers,0);
    drop(held);omni_native_runtime::task::block_on(f.store.evict(&page(99),&f.target)).unwrap();
    assert!(complete(&done(&scheduler,owner,1)[0]));assert_eq!(*f.backend.waves.lock(),[1]);scheduler.close_owner(owner).unwrap();
}
#[test]
fn safe_failure_and_bad_batches_never_publish_or_partially_register() {
    let f=Fixture::new(4,false);let scheduler=f.scheduler(1);let owner=scheduler.open_owner().unwrap();
    assert!(scheduler.submit_request(owner,1,f.ops(&[1,1])).is_err());
    let mut invalid=f.ops(&[1,2]);invalid[1].1.page.parameter="".into();
    assert!(scheduler.submit_request(owner,1,invalid).is_err());assert!(matches!(scheduler.poll_request(owner,1),Err(DataFlowError::NotFound(_))));
    f.backend.mode.store(1,Ordering::Release);scheduler.submit_request(owner,1,f.ops(&[1])).unwrap();
    assert!(matches!(done(&scheduler,owner,1)[0].status,TransferStatus::Failed {quarantined:false,..}));
    assert_eq!(f.metadata.calls.load(Ordering::Acquire),0);
    omni_native_runtime::task::block_on(f.store.evict(&page(1),&key("a",false))).unwrap();
    scheduler.submit_request(owner,1,f.ops(&[1])).unwrap();assert_eq!(*f.backend.waves.lock(),[1]);scheduler.close_owner(owner).unwrap();
}
