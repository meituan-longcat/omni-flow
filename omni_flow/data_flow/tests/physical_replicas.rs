use omni_native_runtime::task::block_on;
use omni_flow_data_flow_v2::Transport;
use omni_flow_data_flow_v2::global_param::{local_transport::LocalTransport, replicas::*};
use omni_flow_data_flow_v2::types::Result;
use std::sync::{Arc, Barrier, atomic::{AtomicU8, AtomicUsize, Ordering}};
use std::thread;

fn identity(page_id: u64) -> PageIdentity {
    PageIdentity { parameter: "kv".into(), revision: "weights-v1".into(), schema: "mla-v1".into(),
        component: "latent".into(), page_id }
}
fn key(pool: &str) -> ReplicaKey {
    ReplicaKey { location: Location { endpoint: "local".into(), epoch: 1, pool: pool.into(),
        storage: StorageMedium::Host { numa: None, pinned: false } }, layout: "tp1".into() }
}
fn transport(slots: usize) -> Arc<LocalTransport> {
    let transport = Arc::new(LocalTransport::default());
    for name in ["a", "b", "c"] { transport.register_location(key(name).location, slots, 8).unwrap(); }
    transport
}
fn store(transport: Arc<dyn Transport>) -> Arc<ReplicaStore> {
    let store = Arc::new(ReplicaStore::new(transport));store
}

#[test]
fn independent_destination_slots_and_three_simultaneous_replicas() {
    let store = store(transport(4)); let id = identity(1);
    // Occupying a destination slot forces the page to use different slot IDs.
    let occupied = block_on(store.initialize(&identity(9), &key("b"), &[9; 8])).unwrap();
    let a = block_on(store.initialize(&id, &key("a"), &[1,2,3,4,5,6,7,8])).unwrap();
    let b = block_on(store.copy(&id, &key("a"), &key("b"))).unwrap();
    let c = block_on(store.copy(&id, &key("b"), &key("c"))).unwrap();
    assert_ne!(a.allocation().slot, b.allocation().slot);
    assert_eq!(a.read().unwrap(), b.read().unwrap());
    assert_eq!(a.read().unwrap(), c.read().unwrap());
    assert_eq!(store.snapshot(&id).unwrap().len(), 3);
    assert!(block_on(store.evict(&id, &key("a"))).is_err());
    drop(a); block_on(store.evict(&id, &key("a"))).unwrap();
    assert_eq!(b.read().unwrap(), vec![1,2,3,4,5,6,7,8]);
    assert_eq!(occupied.read().unwrap(), vec![9; 8]);
}

#[test]
fn revision_and_component_identity_prevent_aliasing() {
    let store = store(transport(4));
    let id = identity(1); let mut revised = id.clone(); revised.revision = "weights-v2".into();
    let mut component = id.clone(); component.component = "rope".into();
    let a = block_on(store.initialize(&id, &key("a"), &[1; 8])).unwrap();
    let b = block_on(store.initialize(&revised, &key("a"), &[2; 8])).unwrap();
    let c = block_on(store.initialize(&component, &key("a"), &[3; 8])).unwrap();
    assert_ne!(a.allocation().slot, b.allocation().slot);
    assert_eq!(c.read().unwrap(), vec![3; 8]);
    assert!(block_on(store.initialize(&id, &key("b"), &[9; 8])).is_err());
}

#[test]
fn exhausted_destination_rolls_back_intent_and_source_reference() {
    let store = store(transport(1)); let id = identity(1);
    drop(block_on(store.initialize(&id, &key("a"), &[1; 8])).unwrap());
    drop(block_on(store.initialize(&identity(2), &key("b"), &[2; 8])).unwrap());
    assert!(block_on(store.copy(&id, &key("a"), &key("b"))).is_err());
    let snapshot = store.snapshot(&id).unwrap();
    assert_eq!(snapshot.len(), 1); assert_eq!(snapshot[0].readers, 0);
    block_on(store.evict(&identity(2), &key("b"))).unwrap();
    assert_eq!(block_on(store.copy(&id, &key("a"), &key("b"))).unwrap().read().unwrap(), vec![1; 8]);
}

struct FaultTransport {
    cpu: Arc<LocalTransport>, mode: AtomicU8, copies: AtomicUsize,
    barriers: Option<(Arc<Barrier>, Arc<Barrier>)>}
impl Transport for FaultTransport {
    fn allocate_replica(&self, location: &Location, bytes: usize) -> Result<Allocation> { self.cpu.allocate_replica(location, bytes) }
    fn free_group(&self,allocations:&[Allocation])->Result<()> {self.cpu.free_group(allocations)}
    fn free_replica(&self, allocation: &Allocation) -> Result<()> { self.cpu.free_replica(allocation) }
    fn allocate_replicas(&self, location: &Location, bytes: usize, count: usize) -> Result<Vec<Allocation>> { self.cpu.allocate_replicas(location, bytes, count) }
    fn allocate_requests(&self, location: &Location, bytes: usize, counts: &[usize]) -> Result<Vec<Result<Vec<Allocation>>>> {
        self.cpu.allocate_requests(location, bytes, counts)
    }
    fn free_replicas(&self, allocations: &[Allocation]) -> Result<()> { self.cpu.free_replicas(allocations) }
    fn write_replica(&self, allocation: &Allocation, bytes: &[u8]) -> Completion { self.cpu.write_replica(allocation, bytes) }
    fn read_replica(&self, allocation: &Allocation) -> Result<Vec<u8>> { self.cpu.read_replica(allocation) }
    fn copy_replicas_async(self:Arc<Self>,copies:Vec<(Allocation,Allocation)>)->std::pin::Pin<Box<dyn std::future::Future<Output=Completion>+Send>> {
        Box::pin(async move {
            self.copies.fetch_add(1,Ordering::SeqCst);
            let owner=self.clone();omni_native_runtime::io::submit_blocking(move || {
                if let Some((entered,release))=&owner.barriers {entered.wait();release.wait();}
            }).unwrap().await.expect("test gate completion");
            match self.mode.load(Ordering::SeqCst) {
                1=>Completion::FailedSafe("injected safe failure".into()),
                2=>Completion::Unknown("injected missing fence".into()),
                _=>self.cpu.clone().copy_replicas_async(copies).await}
        })
    }
}

#[test]
fn safe_copy_failure_keeps_source_and_frees_destination() {
    let transport = Arc::new(FaultTransport { cpu: transport(1), mode: AtomicU8::new(1),
        copies: AtomicUsize::new(0), barriers: None });
    let store = store(transport.clone()); let id = identity(1);
    drop(block_on(store.initialize(&id, &key("a"), &[4; 8])).unwrap());
    assert!(block_on(store.copy(&id, &key("a"), &key("b"))).is_err());
    assert_eq!(store.snapshot(&id).unwrap().len(), 1);
    assert_eq!(store.acquire(&id, &key("a")).unwrap().read().unwrap(), vec![4; 8]);
    transport.mode.store(0, Ordering::SeqCst);
    assert_eq!(block_on(store.copy(&id, &key("a"), &key("b"))).unwrap().read().unwrap(), vec![4; 8]);
}

#[test]
fn unknown_completion_quarantines_target_and_retains_source() {
    let transport = Arc::new(FaultTransport { cpu: transport(1), mode: AtomicU8::new(2),
        copies: AtomicUsize::new(0), barriers: None });
    let store = store(transport); let id = identity(1);
    drop(block_on(store.initialize(&id, &key("a"), &[4; 8])).unwrap());
    assert!(block_on(store.copy(&id, &key("a"), &key("b"))).is_err());
    assert!(store.acquire(&id, &key("b")).is_err());
    assert!(block_on(store.evict(&id, &key("a"))).is_err());
    assert!(block_on(store.evict(&id, &key("b"))).is_err());
    let snapshot = store.snapshot(&id).unwrap();
    assert_eq!(snapshot.iter().find(|s| s.key == key("a")).unwrap().readers, 1);
    assert_eq!(snapshot.iter().find(|s| s.key == key("b")).unwrap().phase, ReplicaPhase::Quarantined);
}

#[test]
fn pending_copy_has_one_target_and_does_not_hold_metadata_lock() {
    let entered = Arc::new(Barrier::new(2)); let release = Arc::new(Barrier::new(2));
    let transport = Arc::new(FaultTransport { cpu: transport(4), mode: AtomicU8::new(0),
        copies: AtomicUsize::new(0), barriers: Some((entered.clone(), release.clone())) });
    let store = store(transport.clone()); let id = identity(1);
    drop(block_on(store.initialize(&id, &key("a"), &[5; 8])).unwrap());
    let worker = store.clone();
    let join = thread::spawn(move || block_on(worker.copy(&identity(1), &key("a"), &key("b"))));
    entered.wait();
    assert!(block_on(store.copy(&id, &key("a"), &key("b"))).is_err());
    assert!(store.acquire(&id, &key("b")).is_err());
    assert!(block_on(store.evict(&id, &key("a"))).is_err());
    assert_eq!(store.acquire(&id, &key("a")).unwrap().read().unwrap(), vec![5; 8]);
    drop(block_on(store.initialize(&identity(2), &key("c"), &[6; 8])).unwrap());
    release.wait();
    assert_eq!(join.join().unwrap().unwrap().read().unwrap(), vec![5; 8]);
    drop(block_on(store.copy(&id, &key("a"), &key("b"))).unwrap());
    assert_eq!(transport.copies.load(Ordering::SeqCst), 1);
}

#[test]
fn stale_native_allocation_cannot_read_or_free_reused_slot() {
    let transport = transport(1); let store = store(transport.clone());
    let lease = block_on(store.initialize(&identity(1), &key("a"), &[1; 8])).unwrap();
    let old = lease.allocation().clone(); drop(lease);
    block_on(store.evict(&identity(1), &key("a"))).unwrap();
    let new = block_on(store.initialize(&identity(2), &key("a"), &[2; 8])).unwrap();
    assert_eq!(old.slot, new.allocation().slot);
    assert_ne!(old.generation, new.allocation().generation);
    assert!(transport.read_replica(&old).is_err()); assert!(transport.free_replica(&old).is_err());
    assert_eq!(new.read().unwrap(), vec![2; 8]);
}

#[test]
fn unsupported_layout_and_remote_are_not_silently_simulated() {
    let transport = transport(1); let store = store(transport.clone());
    drop(block_on(store.initialize(&identity(1), &key("a"), &[1; 8])).unwrap());
    let mut changed = key("b"); changed.layout = "tp2".into();
    assert!(block_on(store.copy(&identity(1), &key("a"), &changed)).is_err());
    let mut remote = key("b"); remote.location.endpoint = "remote".into();
    assert!(transport.register_location(remote.location.clone(), 1, 8).is_err());
    assert!(block_on(store.copy(&identity(1), &key("a"), &remote)).is_err());
    assert_eq!(store.snapshot(&identity(1)).unwrap().len(), 1);
}

#[test]
fn opposite_direction_concurrent_copies_and_eviction_preserve_bytes() {
    let store = store(transport(32));
    let joins: Vec<_> = (0..8).map(|worker| {
        let store = store.clone();
        thread::spawn(move || {
            let (source, target) = if worker % 2 == 0 { (key("a"), key("b")) } else { (key("b"), key("a")) };
            for n in 0..100 {
                let id = identity(worker * 100 + n); let bytes = [worker as u8; 8];
                let a = block_on(store.initialize(&id, &source, &bytes)).unwrap();
                let b = block_on(store.copy(&id, &source, &target)).unwrap();
                assert_eq!(a.read().unwrap(), b.read().unwrap());
                drop(a); drop(b);
                block_on(store.evict(&id, &source)).unwrap();
                block_on(store.evict(&id, &target)).unwrap();
            }
        })
    }).collect();
    for join in joins { join.join().unwrap(); }
    assert_eq!(store.collect_empty(), 800);
}
